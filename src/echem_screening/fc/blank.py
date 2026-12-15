"""Blank-versus-spiked comparability, difference CV and anomaly classification.

Nine conditions are audited before any subtraction is attempted. The difference
is computed only on the measured common potential interval, never extrapolated,
and a potential-axis shift is applied only when an independent drift bound is
supplied for that trace.

A difference signal is the change caused by adding Fc. It is not, by itself,
proof that the changed current belongs to Fc/Fc⁺.
"""

from dataclasses import dataclass

import numpy as np

from ..io.models import FloatArray
from ..preprocess import ScanDirection
from .config import FcConfig
from .models import (
    BlankComparison, DifferenceResult, FcMetadata, PreparedBranch, QCFlag, Severity,
)


@dataclass(frozen=True, slots=True)
class _Field:
    name: str
    label: str


_FIELDS = (
    _Field("formulation", "electrolyte formulation"),
    _Field("reference", "reference electrode"),
    _Field("electrode", "working electrode and surface state"),
    _Field("scan_rate", "scan rate"),
    _Field("temperature", "temperature"),
    _Field("window", "potential scan window"),
    _Field("cycle", "cycle number"),
    _Field("history", "electrochemical pretreatment and history"),
    _Field("composition", "dilution and solvent composition"),
)


def _close(left: float | None, right: float | None, tolerance: float, *, scale: float | None = None) -> bool:
    if left is None or right is None:
        return left is right
    if scale is not None:
        return abs(left - right) <= tolerance * max(abs(scale), 1e-12)
    return abs(left - right) <= tolerance


def _reference_key(label: str | None) -> str | None:
    if label is None:
        return None
    return " ".join(label.casefold().split())


def comparability(
    spiked: PreparedBranch,
    blank: PreparedBranch,
    spiked_meta: FcMetadata,
    blank_meta: FcMetadata,
    spiked_label: str,
    blank_label: str,
    config: FcConfig,
    *,
    spiked_drift_bound_v: float | None = None,
    blank_drift_bound_v: float | None = None,
) -> BlankComparison:
    """Audit the nine comparability conditions and report every failed field."""
    settings = config.blank
    passed: list[str] = []
    failed: list[str] = []
    reasons: list[str] = []
    flags: list[QCFlag] = []

    def check(name: str, ok: bool, reason: str) -> None:
        if ok:
            passed.append(name)
        else:
            failed.append(name)
            reasons.append(reason)

    spiked_formulation = spiked_meta.formulation_id
    blank_formulation = blank_meta.formulation_id
    check(
        "formulation",
        _reference_key(spiked_formulation) == _reference_key(blank_formulation),
        f"electrolyte formulation differs ({spiked_formulation!r} vs {blank_formulation!r})",
    )

    check(
        "reference",
        _reference_key(spiked.metadata.reference_electrode) == _reference_key(blank.metadata.reference_electrode),
        f"reference electrode differs ({spiked.metadata.reference_electrode!r} vs {blank.metadata.reference_electrode!r})",
    )

    check(
        "electrode",
        _reference_key(spiked_meta.electrode_preparation) == _reference_key(blank_meta.electrode_preparation)
        and _close(spiked.metadata.electrode_area_cm2, blank.metadata.electrode_area_cm2, settings.density_tolerance),
        "working electrode area or surface preparation differs",
    )
    check(
        "scan_rate",
        _close(spiked.measured_scan_rate_v_s, blank.measured_scan_rate_v_s, settings.scan_rate_tolerance),
        f"measured scan rates differ ({spiked.measured_scan_rate_v_s:.5g} vs {blank.measured_scan_rate_v_s:.5g} V/s)",
    )
    check(
        "temperature",
        _close(spiked_meta.temperature_k, blank_meta.temperature_k, settings.temperature_tolerance_k),
        "temperatures differ by more than the configured tolerance",
    )
    spiked_window = (float(np.min(spiked.potential_v)), float(np.max(spiked.potential_v)))
    blank_window = (float(np.min(blank.potential_v)), float(np.max(blank.potential_v)))
    check(
        "window",
        abs(spiked_window[0] - blank_window[0]) <= settings.potential_window_tolerance_v
        and abs(spiked_window[1] - blank_window[1]) <= settings.potential_window_tolerance_v,
        f"potential scan windows differ ({spiked_window} vs {blank_window})",
    )
    check(
        "cycle",
        spiked.raw.cycle == blank.raw.cycle,
        f"cycle numbers differ ({spiked.raw.cycle} vs {blank.raw.cycle})",
    )
    check(
        "history",
        spiked.raw.index_in_cycle == blank.raw.index_in_cycle,
        "branch order within the cycle differs, so the reaction history is not matched",
    )
    check(
        "composition",
        _close(spiked_meta.dilution_fraction, blank_meta.dilution_fraction, settings.dilution_tolerance)
        and _reference_key(spiked_meta.solvent_id) == _reference_key(blank_meta.solvent_id),
        "dilution fraction or solvent composition differs",
    )

    # Reference drift is only actionable with an independent bound.
    shift = None
    shift_uncertainty = None
    if spiked_drift_bound_v is not None or blank_drift_bound_v is not None:
        bound = max(value for value in (spiked_drift_bound_v, blank_drift_bound_v, 0.0) if value is not None)
        if bound > settings.maximum_reference_shift_v:
            shift = 0.0
            shift_uncertainty = bound
            flags.append(QCFlag(
                "REFERENCE_DRIFT",
                f"An independent bound allows up to {bound * 1e3:.1f} mV of reference drift.",
                Severity.WARNING, bound, "V",
            ))

    comparable = not failed
    if not comparable:
        flags.append(QCFlag(
            "BLANK_NOT_COMPARABLE",
            "The blank cannot be subtracted: " + "; ".join(reasons) + ".",
            Severity.ERROR,
        ))
    return BlankComparison(
        comparable, tuple(reasons), tuple(passed), tuple(failed), shift, shift_uncertainty, tuple(flags),
    )


def _common(branch_a: PreparedBranch, branch_b: PreparedBranch) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the common potential interval and both signals resampled onto it.

    The interval is selected by absolute potential, so a reduction branch whose
    samples run from high to low voltage is handled exactly like an oxidation
    branch.
    """
    low = max(float(np.min(branch_a.potential_v)), float(np.min(branch_b.potential_v)))
    high = min(float(np.max(branch_a.potential_v)), float(np.max(branch_b.potential_v)))
    if high <= low:
        return np.empty(0), np.empty(0), np.empty(0)
    keep = (branch_a.potential_v >= low) & (branch_a.potential_v <= high)
    points = branch_a.potential_v[keep]
    if points.size == 0:
        return np.empty(0), np.empty(0), np.empty(0)

    def sample(branch: PreparedBranch) -> FloatArray:
        order = np.argsort(branch.potential_v)
        return np.interp(points, branch.potential_v[order], branch.signed_signal[order])

    return points, sample(branch_a), sample(branch_b)


def difference(
    spiked: dict[ScanDirection, PreparedBranch],
    blank: dict[ScanDirection, PreparedBranch],
    comparison: BlankComparison,
    config: FcConfig,
) -> DifferenceResult:
    """Subtract the blank from the spiked signal on the common potential interval."""
    if not comparison.comparable:
        return DifferenceResult(None, None, None, None, comparison.reference_shift_v, None,
                                tuple(comparison.flags))
    settings = config.blank
    flags: list[QCFlag] = []
    oxidation = reduction = None
    potential_oxidation = potential_reduction = None
    width = None
    for direction in ScanDirection:
        a = spiked.get(direction)
        b = blank.get(direction)
        if a is None or b is None:
            continue
        points, first, second = _common(a, b)
        if points.size < settings.minimum_points:
            flags.append(QCFlag(
                "DIFFERENCE_INSUFFICIENT_OVERLAP",
                f"{direction.value}: the common potential interval holds too few samples.",
                Severity.WARNING,
            ))
            continue
        span = float(np.ptp(points))
        if span < settings.minimum_common_width_v:
            flags.append(QCFlag(
                "DIFFERENCE_INSUFFICIENT_OVERLAP",
                f"{direction.value}: the common interval is only {span * 1e3:.1f} mV wide.",
                Severity.WARNING,
            ))
            continue
        values = first - second
        width = span if width is None else min(width, span)
        if direction is ScanDirection.OXIDATION:
            oxidation, potential_oxidation = values, points
        else:
            reduction, potential_reduction = values, points
    return DifferenceResult(
        oxidation, reduction, potential_oxidation, potential_reduction,
        comparison.reference_shift_v, width, tuple(flags),
    )


def anomaly_flags(
    spiked: dict[ScanDirection, PreparedBranch],
    blank: dict[ScanDirection, PreparedBranch],
    difference_result: DifferenceResult,
    config: FcConfig,
) -> tuple[QCFlag, ...]:
    """Classify the six anomaly families the protocol calls out."""
    settings = config.blank
    flags: list[QCFlag] = []

    # 1. Background level changed materially, checked only on the forward
    #    sweep. The switched branch always carries the diffusion tail of the
    #    preceding oxidation when Fc is present, so its start is a real Fc
    #    effect rather than an anomaly.
    direction = ScanDirection.OXIDATION
    a, b = spiked.get(direction), blank.get(direction)
    if a is not None and b is not None:
        level_a = float(np.median(a.smoothed[: max(1, len(a.smoothed) // 10)]))
        level_b = float(np.median(b.smoothed[: max(1, len(b.smoothed) // 10)]))
        scale = max(float(np.ptp(a.smoothed)), 1e-12)
        if abs(level_a - level_b) > settings.background_shift_fraction * scale:
            flags.append(QCFlag(
                "BLANK_BACKGROUND_SHIFT",
                f"The blank and spiked background levels differ by {abs(level_a - level_b):.4g} "
                "in signal units.",
                Severity.WARNING, abs(level_a - level_b),
            ))

    # 2. Reference drift requires the independent bound recorded by comparability.
    if difference_result.reference_shift_v is not None:
        flags.append(QCFlag(
            "REFERENCE_DRIFT",
            "The potential axis carries an independently bounded reference drift.",
            Severity.WARNING, difference_result.reference_shift_v, "V",
        ))

    # 3. An existing blank feature moved between the two acquisitions.
    for direction in ScanDirection:
        a, b = spiked.get(direction), blank.get(direction)
        if a is None or b is None:
            continue
        moved = _feature_shift(a, b, config)
        if moved is not None:
            flags.append(moved)

    # 4. Electrode state inconsistency is already a comparability failure.
    #    Surface change is reported when the difference baseline tilts strongly.
    drift = _difference_tilt(difference_result)
    if drift is not None:
        flags.append(drift)

    # 5. A new coupled reaction shows up as a difference feature that is larger
    #    than the Fc-like region and unbalanced across directions.
    coupled = _coupled_reaction(difference_result, config)
    if coupled is not None:
        flags.append(coupled)

    # 6. Non-physical residual: the difference is compared against the measured
    #    excursions; a residual larger than either trace cannot be physical.
    residual = _nonphysical_residual(spiked, blank, difference_result, config)
    if residual is not None:
        flags.append(residual)
    return tuple(flags)


def _feature_shift(spiked: PreparedBranch, blank: PreparedBranch, config: FcConfig) -> QCFlag | None:
    """Report an existing blank feature that moved when Fc was added.

    A feature that is present without Fc must sit at the same potential in both
    acquisitions. Two thresholds are needed: `artifact_match_v` decides whether
    two excursions are the same feature at all, and
    `maximum_reference_shift_v` decides how far it may move before the
    subtraction stops being trustworthy.
    """
    from scipy.signal import find_peaks

    a_peaks, _ = find_peaks(spiked.signed_signal, prominence=max(6.0 * spiked.noise_sigma, 1e-9))
    b_peaks, _ = find_peaks(blank.signed_signal, prominence=max(6.0 * blank.noise_sigma, 1e-9))
    if a_peaks.size == 0 or b_peaks.size == 0:
        return None
    a_positions = spiked.potential_v[a_peaks]
    b_positions = blank.potential_v[b_peaks]
    shifts = []
    for position in b_positions:
        nearest = a_positions[np.argmin(np.abs(a_positions - position))]
        if abs(nearest - position) > config.blank.artifact_match_v:
            continue
        shifts.append(abs(nearest - position))
    if not shifts:
        return None
    worst = float(max(shifts))
    if worst <= config.blank.maximum_reference_shift_v:
        return None
    return QCFlag(
        "BLANK_PEAK_SHIFT",
        f"A reaction present in both acquisitions moved by {worst * 1e3:.1f} mV; the difference is less trustworthy.",
        Severity.WARNING, worst, "V",
    )


def _difference_tilt(result: DifferenceResult) -> QCFlag | None:
    """Detect a background-level change from the difference before any Fc onset.

    A reversible couple must leave the difference near zero at potentials well
    before its oxidation peak. A large offset there means the two acquisitions
    did not share a background, which is an electrode or solution change rather
    than Fc chemistry. Looking only at the pre-peak region avoids calling the
    genuine diffusion tail a drift.
    """
    if result.oxidation is None or result.potential_oxidation_v is None or result.oxidation.size < 20:
        return None
    x = result.potential_oxidation_v
    y = result.oxidation
    amplitude = float(np.max(y) - np.min(y))
    if amplitude <= 0:
        return None
    peak = float(x[int(np.argmax(y))])
    pre = x < peak - 0.05
    if np.count_nonzero(pre) < 10:
        return None
    offset = float(np.median(y[pre]))
    if abs(offset) < 0.20 * amplitude:
        return None
    return QCFlag(
        "DIFFERENCE_BASELINE_TILT",
        f"The difference is offset by {offset:.4g} well before the peak, which means the "
        "backgrounds did not match.",
        Severity.WARNING, offset,
    )


def _coupled_reaction(result: DifferenceResult, config: FcConfig) -> QCFlag | None:
    if result.oxidation is None or result.reduction is None:
        return None
    a = float(np.max(np.abs(result.oxidation)))
    b = float(np.max(np.abs(result.reduction)))
    if a == 0 or b == 0:
        return None
    imbalance = abs(a - b) / max(a, b)
    if imbalance <= config.blank.artifact_balance_fraction:
        return None
    return QCFlag(
        "FC_COUPLED_REACTION_POSSIBLE",
        f"The oxidation and reduction differences are unbalanced ({imbalance:.2f}), "
        "which suggests Fc addition perturbed another reaction.",
        Severity.WARNING, imbalance,
    )


def _nonphysical_residual(
    spiked: dict[ScanDirection, PreparedBranch],
    blank: dict[ScanDirection, PreparedBranch],
    result: DifferenceResult,
    config: FcConfig,
) -> QCFlag | None:
    for direction, values, points in (
        (ScanDirection.OXIDATION, result.oxidation, result.potential_oxidation_v),
        (ScanDirection.REDUCTION, result.reduction, result.potential_reduction_v),
    ):
        a, b = spiked.get(direction), blank.get(direction)
        if values is None or points is None or a is None or b is None:
            continue
        bound = float(np.max(np.abs(a.signed_signal))) + float(np.max(np.abs(b.signed_signal)))
        if bound <= 0:
            continue
        peak = float(np.max(np.abs(values)))
        if peak > bound:
            return QCFlag(
                "DIFFERENCE_NONPHYSICAL",
                f"{direction.value}: the difference exceeds the measured signal range; the subtraction is invalid.",
                Severity.ERROR, peak,
            )
        scale = max(float(np.ptp(a.smoothed)), 1e-12)
        if peak > config.blank.artifact_excursion_fraction * scale and float(np.std(values)) > 0.9 * peak:
            return QCFlag(
                "DIFFERENCE_ARTIFACT",
                f"{direction.value}: the difference is dominated by broadband structure rather than a peak.",
                Severity.WARNING, float(np.std(values)),
            )
    return None
