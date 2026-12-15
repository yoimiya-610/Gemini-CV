"""Human-review queue, decisions, and audit trail for HTS results.

The pipeline writes one JSON record per formulation that needs attention. A
reviewer edits `review_decisions.json` (never the original record), and
`apply_review_decisions` merges the decision back into a new result with a full
audit trail. The original acquisition data and the pipeline's own output are
never overwritten.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

from .models import HtsFormulationResult, PipelineStatus, RoutingDestination


class ReviewDecision(StrEnum):
    """What a reviewer may decide about a queued formulation."""

    APPROVE_AS_IS = "APPROVE_AS_IS"
    SELECT_FC_CANDIDATE = "SELECT_FC_CANDIDATE"
    OVERRIDE_BOUNDARY = "OVERRIDE_BOUNDARY"
    REJECT_TO_RETEST = "REJECT_TO_RETEST"


class ReviewStatus(StrEnum):
    """Lifecycle of one review-queue entry."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    SUPERSEDED = "SUPERSEDED"


@dataclass(frozen=True, slots=True)
class ReviewEntry:
    """One formulation's review-queue record."""

    formulation_id: str
    pipeline_status: PipelineStatus
    routing_destination: RoutingDestination
    reasons: tuple[str, ...]
    candidates: tuple[dict, ...]
    warnings: tuple[str, ...]
    status: ReviewStatus = ReviewStatus.PENDING
    decision: ReviewDecision | None = None
    reviewer: str | None = None
    reviewed_at: datetime | None = None
    review_note: str | None = None
    selected_pair_id: str | None = None
    override_reduction_v: float | None = None
    override_oxidation_v: float | None = None

    def __post_init__(self) -> None:
        if self.status is ReviewStatus.PENDING and self.decision is not None:
            raise ValueError("a pending entry cannot carry a decision")
        if self.status is not ReviewStatus.PENDING and self.decision is None:
            raise ValueError("a decided entry must carry a decision")
        if self.decision is ReviewDecision.SELECT_FC_CANDIDATE and not self.selected_pair_id:
            raise ValueError("SELECT_FC_CANDIDATE requires selected_pair_id")
        if self.decision is ReviewDecision.OVERRIDE_BOUNDARY:
            if self.override_reduction_v is None and self.override_oxidation_v is None:
                raise ValueError("OVERRIDE_BOUNDARY requires at least one overridden boundary")


@dataclass(frozen=True, slots=True)
class ReviewDecisionFile:
    """The editable decisions file a reviewer maintains."""

    path: Path
    decisions: tuple[ReviewEntry, ...]

    def by_formulation(self, formulation_id: str) -> ReviewEntry | None:
        return next((item for item in self.decisions if item.formulation_id == formulation_id), None)


def _entry_to_dict(entry: ReviewEntry) -> dict:
    payload = {
        "formulation_id": entry.formulation_id,
        "pipeline_status": entry.pipeline_status.value,
        "routing_destination": entry.routing_destination.value,
        "reasons": list(entry.reasons),
        "candidates": list(entry.candidates),
        "warnings": list(entry.warnings),
        "status": entry.status.value,
    }
    if entry.decision is not None:
        payload["decision"] = entry.decision.value
    if entry.reviewer is not None:
        payload["reviewer"] = entry.reviewer
    if entry.reviewed_at is not None:
        payload["reviewed_at"] = entry.reviewed_at.isoformat()
    if entry.review_note is not None:
        payload["review_note"] = entry.review_note
    if entry.selected_pair_id is not None:
        payload["selected_pair_id"] = entry.selected_pair_id
    if entry.override_reduction_v is not None:
        payload["override_reduction_v"] = entry.override_reduction_v
    if entry.override_oxidation_v is not None:
        payload["override_oxidation_v"] = entry.override_oxidation_v
    return payload


def _entry_from_dict(data: dict) -> ReviewEntry:
    status = ReviewStatus(data.get("status", "PENDING"))
    decision = None
    if "decision" in data and data["decision"] is not None:
        decision = ReviewDecision(data["decision"])
    reviewed_at = None
    if data.get("reviewed_at") is not None:
        reviewed_at = datetime.fromisoformat(data["reviewed_at"])
    return ReviewEntry(
        formulation_id=data["formulation_id"],
        pipeline_status=PipelineStatus(data["pipeline_status"]),
        routing_destination=RoutingDestination(data["routing_destination"]),
        reasons=tuple(data.get("reasons", ())),
        candidates=tuple(data.get("candidates", ())),
        warnings=tuple(data.get("warnings", ())),
        status=status,
        decision=decision,
        reviewer=data.get("reviewer"),
        reviewed_at=reviewed_at,
        review_note=data.get("review_note"),
        selected_pair_id=data.get("selected_pair_id"),
        override_reduction_v=data.get("override_reduction_v"),
        override_oxidation_v=data.get("override_oxidation_v"),
    )


def write_review_queue(results: tuple[HtsFormulationResult, ...], path: Path) -> Path:
    """Write the review-queue JSON for all results that need human attention."""
    entries = []
    for result in results:
        if not result.routing.copy_to_review and result.pipeline_status not in {
            PipelineStatus.NEEDS_HUMAN_REVIEW, PipelineStatus.NEEDS_RETEST,
            PipelineStatus.PROVISIONAL,
        }:
            continue
        candidates = tuple(
            {
                "pair_id": c.pair_id, "e_pa_v": c.e_pa_v, "e_pc_v": c.e_pc_v,
                "e_mid_v": c.e_mid_v, "delta_ep_v": c.delta_ep_v, "score": c.score,
                "selected": c.selected,
            }
            for c in result.fc_candidates
        )
        entries.append(ReviewEntry(
            formulation_id=result.formulation_id,
            pipeline_status=result.pipeline_status,
            routing_destination=result.routing.destination,
            reasons=result.review_reasons,
            candidates=candidates,
            warnings=result.warnings,
        ))
    payload = {"entries": [_entry_to_dict(e) for e in entries]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_review_decisions(path: Path) -> ReviewDecisionFile:
    """Load a reviewer's decisions file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = tuple(_entry_from_dict(item) for item in data.get("entries", ()))
    return ReviewDecisionFile(path, entries)


def apply_review_decisions(
    results: tuple[HtsFormulationResult, ...],
    decisions_path: Path,
) -> tuple[HtsFormulationResult, ...]:
    """Merge reviewer decisions back into results, preserving the audit trail.

    The original result is never modified; a new result is returned with
    `is_human_reviewed=True` and the decision recorded in `diagnostics`.
    """
    decisions = load_review_decisions(decisions_path)
    updated = []
    for result in results:
        entry = decisions.by_formulation(result.formulation_id)
        if entry is None or entry.status is ReviewStatus.PENDING:
            updated.append(result)
            continue
        diagnostics = dict(result.diagnostics)
        diagnostics["review"] = {
            "decision": entry.decision.value if entry.decision else None,
            "reviewer": entry.reviewer,
            "reviewed_at": entry.reviewed_at.isoformat() if entry.reviewed_at else None,
            "review_note": entry.review_note,
            "selected_pair_id": entry.selected_pair_id,
            "override_reduction_v": entry.override_reduction_v,
            "override_oxidation_v": entry.override_oxidation_v,
        }
        updated.append(replace(result, is_human_reviewed=True, diagnostics=diagnostics))
    return tuple(updated)
