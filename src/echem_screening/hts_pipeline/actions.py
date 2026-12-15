"""Complementary experiment suggestions, aggregated and deduplicated.

The AESW module reports its recommendation as free text; the Fc module reports a
structured action. This module maps the AESW text onto the same action codes the
Fc module uses, keeps the original sentence as `source_text` when no mapping
exists, and merges both modules' suggestions into one priority-ordered list per
formulation. It only writes structured suggestions for a scheduler to read; it
never addresses an instrument.
"""

from __future__ import annotations

import re

from ..aesw.models import AESWResult, Status
from ..fc.models import FcResult, RecommendedAction
from .models import AggregatedAction, FormulationBundle

# Lower numbers run first: data problems must be fixed before new samples are
# measured, otherwise the additional work is built on invalid data. The order
# mirrors the Fc module's own priority table.
PRIORITY = {
    "FIX_METADATA": 0,
    "AESW_FC_CONTAMINATION": 1,
    "ACQUIRE_BLANK": 10,
    "ADDITIONAL_CONCENTRATION_CV": 20,
    "ADDITIONAL_SCAN_RATE_SERIES": 25,
    "REDUCE_SCAN_RATE": 30,
    "WIDEN_WINDOW": 40,
    "OPTIMIZE_WINDOW": 42,
    "INSPECT_OVERLAP": 45,
    "CHECK_SIGNAL_CHAIN": 50,
    "REPEAT_MEASUREMENT": 55,
    "REVIEW_CANDIDATES": 60,
    "PROVIDE_ELECTRODE_AREA": 5,
    "EXTEND_SCAN_WINDOW": 42,
    "COMPLETE": 99,
}

# Read-only mapping from the AESW module's fixed recommendation sentences to the
# action codes above. The mapping is by leading phrase, not by file name or
# content similarity.
_AESW_TEXT_RULES: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = (
    ("Provide the measured electrode area", "PROVIDE_ELECTRODE_AREA", ()),
    ("Use the operational boundaries", "COMPLETE", ()),
    ("Review the candidate boundaries", "REVIEW_CANDIDATES", ()),
    ("Verify the acquisition", "REPEAT_MEASUREMENT", ()),
    ("Report the one-sided limit", "EXTEND_SCAN_WINDOW", ()),
)


def _aesw_action(result: AESWResult) -> AggregatedAction:
    """Map one AESW recommendation sentence onto a structured action."""
    text = result.recommended_action
    for prefix, code, parameters in _AESW_TEXT_RULES:
        if text.startswith(prefix):
            return AggregatedAction(
                formulation_id="", priority=PRIORITY.get(code, 80), source_module="aesw",
                action=code, reason=text, suggested_parameters=parameters,
            )
    return AggregatedAction(
        formulation_id="", priority=PRIORITY.get("REVIEW_CANDIDATES", 80), source_module="aesw",
        action="UNMAPPED_RECOMMENDATION", reason=text, source_text=text,
    )


def _fc_action(result: FcResult) -> AggregatedAction | None:
    action = result.recommended_action
    if action is None:
        return None
    return AggregatedAction(
        formulation_id="", priority=action.priority, source_module="fc",
        action=action.action, reason=action.reason,
        suggested_parameters=action.parameters,
        source_text=None,
    )


def collect_actions(
    formulation_id: str,
    aesw_results: tuple[AESWResult, ...],
    fc_results: tuple[FcResult, ...],
) -> tuple[AggregatedAction, ...]:
    """Merge both modules' suggestions for one formulation, deduplicated by action."""
    found: list[AggregatedAction] = []
    for result in aesw_results:
        item = _aesw_action(result)
        found.append(AggregatedAction(
            formulation_id, item.priority, item.source_module, item.action, item.reason,
            item.suggested_parameters, item.source_text,
        ))
    for result in fc_results:
        item = _fc_action(result)
        if item is None:
            continue
        found.append(AggregatedAction(
            formulation_id, item.priority, item.source_module, item.action, item.reason,
            item.suggested_parameters, item.source_text,
        ))

    # Deduplicate on (source_module, action): the same suggestion from two
    # acquisitions of one formulation is one task, not two.
    seen: dict[tuple[str, str], AggregatedAction] = {}
    for item in found:
        key = (item.source_module, item.action)
        if key not in seen or item.priority < seen[key].priority:
            seen[key] = item
    return tuple(sorted(seen.values(), key=lambda item: (item.priority, item.source_module, item.action)))


def recommended_actions_json(actions: tuple[AggregatedAction, ...]) -> list[dict]:
    """The machine-readable form written to `recommended_actions.json`."""
    return [item.as_dict() for item in actions]
