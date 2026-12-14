"""The five-level pipeline status and its routing destination.

Rules are evaluated top to bottom and the first match wins; every rule that
would also have matched is recorded so a reviewer can see what else was true.
All thresholds come from `HtsConfig`; nothing here hard-codes a number.
"""

from __future__ import annotations

from ..aesw.models import AESWResult, ReactionClass, Status
from ..fc.models import FcResult, FcStatus
from .config import HtsConfig
from .models import (
    CalibratedWindow, ComparabilityReport, HtsFormulationResult, PipelineStatus,
    RoutingDecision, RoutingDestination,
)


def _aesw_worst(results: tuple[AESWResult, ...]) -> Status | None:
    if not results:
        return None
    order = {Status.PASS: 0, Status.OUT_OF_RANGE: 1, Status.REVIEW: 2, Status.FAIL: 3}
    return max((result.status for result in results), key=lambda status: order[status])


def _fc_worst(results: tuple[FcResult, ...]) -> FcStatus | None:
    if not results:
        return None
    order = {FcStatus.PASS: 0, FcStatus.PROVISIONAL: 1, FcStatus.AMBIGUOUS: 2,
             FcStatus.FAIL: 3, FcStatus.DATA_ERROR: 4}
    return max((result.status for result in results), key=lambda status: order[status])


def _has_overlap(results: tuple[AESWResult, ...]) -> bool:
    return any(
        "OVERLAPPED" in warning
        for result in results
        for warning in result.warnings
    )


def _method_disagreement(results: tuple[AESWResult, ...], tolerance_v: float) -> bool:
    for result in results:
        for cycle in result.cycles:
            for branch in cycle.branches:
                for methods in (branch.first_method_results, branch.sustained_method_results):
                    potentials = [item.potential_v for item in methods.values() if item.potential_v is not None]
                    if len(potentials) >= 2 and max(potentials) - min(potentials) > tolerance_v + 1e-12:
                        return True
    return False


def _low_confidence(aesw: tuple[AESWResult, ...], fc: tuple[FcResult, ...],
                    config: HtsConfig) -> bool:
    aesw_scores = [result.confidence_score.score for result in aesw]
    if aesw_scores and min(aesw_scores) < config.routing.aesw_confidence_min:
        return True
    fc_scores = [result.confidence_score for result in fc if result.confidence_score is not None]
    if fc_scores and min(fc_scores) * 100.0 < config.routing.fc_confidence_min:
        return True
    return False


def _comparability_warnings(reports: tuple[ComparabilityReport, ...]) -> tuple[str, ...]:
    return tuple(
        f"{item.code}: {item.message}"
        for report in reports
        for item in report.warnings
    )


def _blocking(reports: tuple[ComparabilityReport, ...]) -> tuple[str, ...]:
    return tuple(
        f"{item.code}: {item.message}"
        for report in reports
        for item in report.blocking
    )


def route(
    formulation_id: str,
    aesw_results: tuple[AESWResult, ...],
    fc_results: tuple[FcResult, ...],
    windows: tuple[CalibratedWindow | None, ...],
    comparability: tuple[ComparabilityReport, ...],
    bundle_blocking: tuple[str, ...],
    config: HtsConfig,
) -> RoutingDecision:
    """Evaluate the routing rules in order and return the first match."""
    reasons: list[str] = []
    matched: list[str] = []

    def hit(rule: str, reason: str) -> RoutingDecision:
        matched.append(rule)
        reasons.append(reason)
        return RoutingDecision(
            _STATUS_BY_RULE[rule], _DESTINATION_BY_RULE[rule], rule,
            tuple(reasons), tuple(matched[1:]),
            copy_to_review=_copy_to_review(rule, config),
        )

    aesw_status = _aesw_worst(aesw_results)
    fc_status = _fc_worst(fc_results)

    # Rule 1: DATA_ERROR — blocking gates, missing required metadata, contamination.
    if bundle_blocking:
        return hit("DATA_ERROR", "; ".join(bundle_blocking))
    if any(report.blocking for report in comparability):
        return hit("DATA_ERROR", "; ".join(_blocking(comparability)))
    if aesw_status is Status.FAIL and not aesw_results:
        return hit("DATA_ERROR", "no AESW result could be produced")
    if not aesw_results:
        return hit("DATA_ERROR", "the formulation has no AESW acquisition")

    # Rule 2: NEEDS_RETEST — explicit retest conditions.
    if aesw_status is Status.OUT_OF_RANGE and config.routing.out_of_range_needs_retest:
        return hit("NEEDS_RETEST", "the AESW scan did not cover the reaction window")
    if aesw_status is Status.FAIL:
        return hit("NEEDS_RETEST", "the AESW analysis failed")
    if fc_status is FcStatus.FAIL:
        return hit("NEEDS_RETEST", "the Fc attribution failed")
    if fc_status is FcStatus.DATA_ERROR:
        return hit("NEEDS_RETEST", "the Fc acquisition is unusable")

    # Rule 3: NEEDS_HUMAN_REVIEW — low confidence, ambiguity, overlap, drift.
    if aesw_status is Status.REVIEW:
        return hit("NEEDS_HUMAN_REVIEW", "the AESW status is REVIEW")
    if _has_overlap(aesw_results):
        return hit("NEEDS_HUMAN_REVIEW", "an AESW event overlaps the terminal reaction")
    if _method_disagreement(aesw_results, config.routing.method_disagreement_v):
        return hit("NEEDS_HUMAN_REVIEW", "the AESW onset methods disagree beyond the tolerance")
    if _low_confidence(aesw_results, fc_results, config):
        return hit("NEEDS_HUMAN_REVIEW", "a module confidence is below the configured threshold")
    if fc_status is FcStatus.AMBIGUOUS:
        return hit("NEEDS_HUMAN_REVIEW", "the Fc attribution is ambiguous")
    if any(item.code == "QRE_DRIFT_RISK" for report in comparability for item in report.warnings):
        return hit("NEEDS_HUMAN_REVIEW", "a quasi-reference drift risk was flagged")

    # Rule 4: PROVISIONAL — usable but not publishable.
    if fc_status is FcStatus.PROVISIONAL:
        return hit("PROVISIONAL", "the Fc attribution is provisional")
    if fc_results and min(int(result.evidence_level) for result in fc_results) <= 1:
        return hit("PROVISIONAL", "the Fc evidence level is 0 or 1")
    if any(report.warnings for report in comparability):
        return hit("PROVISIONAL", "non-blocking comparability warnings are present")

    # Rule 5: READY_FOR_MODELING — everything passed.
    if aesw_status is Status.PASS and fc_status is FcStatus.PASS:
        return hit("READY_FOR_MODELING", "both modules passed and calibration is formal")

    # Fallback: anything not covered above is provisional rather than publishable.
    return hit("PROVISIONAL", "no rule matched; the result is usable but not publishable")


_STATUS_BY_RULE = {
    "DATA_ERROR": PipelineStatus.DATA_ERROR,
    "NEEDS_RETEST": PipelineStatus.NEEDS_RETEST,
    "NEEDS_HUMAN_REVIEW": PipelineStatus.NEEDS_HUMAN_REVIEW,
    "PROVISIONAL": PipelineStatus.PROVISIONAL,
    "READY_FOR_MODELING": PipelineStatus.READY_FOR_MODELING,
}

_DESTINATION_BY_RULE = {
    "DATA_ERROR": RoutingDestination.ERROR_LOG,
    "NEEDS_RETEST": RoutingDestination.RETEST_QUEUE,
    "NEEDS_HUMAN_REVIEW": RoutingDestination.REVIEW_QUEUE,
    "PROVISIONAL": RoutingDestination.PROVISIONAL_POOL,
    "READY_FOR_MODELING": RoutingDestination.MODELING,
}


def _copy_to_review(rule: str, config: HtsConfig) -> bool:
    if rule == "NEEDS_HUMAN_REVIEW":
        return True
    if rule == "PROVISIONAL":
        return config.routing.copy_provisional_to_review
    if rule == "NEEDS_RETEST":
        return config.routing.copy_retest_to_review
    return False
