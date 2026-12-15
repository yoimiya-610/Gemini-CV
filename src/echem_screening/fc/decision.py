"""Machine-readable next-experiment recommendation.

The pipeline only writes a structured suggestion. It never sends a command to
an instrument.
"""

from .config import FcConfig
from .models import EvidenceLevel, FcStatus, RecommendedAction

# Lower numbers run first: data problems must be fixed before new samples are
# measured, otherwise the additional work is built on invalid data.
PRIORITY = {
    "FIX_METADATA": 0,
    "ACQUIRE_BLANK": 10,
    "ADDITIONAL_CONCENTRATION_CV": 20,
    "ADDITIONAL_SCAN_RATE_SERIES": 25,
    "REDUCE_SCAN_RATE": 30,
    "CHECK_REFERENCE": 35,
    "VERIFY_IR_COMPENSATION": 36,
    "WIDEN_WINDOW": 40,
    "OPTIMIZE_WINDOW": 42,
    "INSPECT_OVERLAP": 45,
    "CHECK_SIGNAL_CHAIN": 50,
    "REPEAT_MEASUREMENT": 55,
    "REVIEW_CANDIDATES": 60,
    "COMPLETE": 99,
}


def _action(code: str, reason: str, **kwargs) -> RecommendedAction:
    return RecommendedAction(code, reason, PRIORITY.get(code, 80), **kwargs)


def recommend(
    *,
    status: FcStatus,
    level: EvidenceLevel,
    config: FcConfig,
    has_blank: bool,
    has_concentration_series: bool,
    has_scan_rate_series: bool,
    ambiguous: bool,
    large_separation: bool,
    low_snr: bool,
    overlap: bool,
    drift: bool,
    single_channel: bool = False,
) -> RecommendedAction:
    """Choose the single most useful next step for this formulation."""
    if status is FcStatus.DATA_ERROR:
        return _action("FIX_METADATA", "The metadata or the acquisition does not support a calibration.")
    if not has_blank and not has_concentration_series:
        return _action(
            "ACQUIRE_BLANK",
            "A blank without Fc is the cheapest independent attribution evidence and is missing.",
        )
    if ambiguous:
        return _action(
            "ADDITIONAL_CONCENTRATION_CV",
            "Several candidate pairs remain plausible; a concentration series separates them.",
            fc_concentration_mm=config.additional_fc_concentration_mm,
        )
    if not has_concentration_series:
        return _action(
            "ADDITIONAL_CONCENTRATION_CV",
            "The current candidate pair is not yet supported by a concentration response.",
            fc_concentration_mm=config.additional_fc_concentration_mm,
        )
    if large_separation:
        return _action(
            "REDUCE_SCAN_RATE",
            "The corrected peak separation is large; a lower scan rate distinguishes kinetic broadening from iR drop.",
            parameters=(("scan_rate_v_s", f"{config.scan_rate.diffusion_target:.2f}"),),
        )
    if low_snr:
        return _action("CHECK_SIGNAL_CHAIN", "The peak signal-to-noise ratio is below the target.")
    if drift:
        return _action("CHECK_REFERENCE", "The background or reference drifts during the acquisition.")
    if overlap:
        return _action("INSPECT_OVERLAP", "The candidate pair overlaps a neighbouring feature.")
    if status is FcStatus.PASS:
        return _action("COMPLETE", "Attribution and reference quality both passed; no further Fc work is required.")
    if not has_scan_rate_series and level < EvidenceLevel.CONCENTRATION_AND_SCAN_RATE:
        return _action(
            "ADDITIONAL_SCAN_RATE_SERIES",
            "A scan-rate series confirms diffusive control for the assigned pair.",
        )
    return _action("REVIEW_CANDIDATES", "Inspect the ranked candidates before deciding the next measurement.")
