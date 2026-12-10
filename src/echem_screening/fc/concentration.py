"""Concentration-dependent evidence for a candidate peak pair.

Two independent views are produced:

1. Peak current against concentration, `I_p ∝ C`, fitted separately for the
   oxidation and the reduction branch.
2. A point-wise regression `I(E, C) = a(E) + b(E) C` on a common potential
   grid, whose slope curve `b(E)` should show a peak wherever the current
   responds to Fc concentration.

Two concentration levels never count as sufficient linear evidence, however
high the formal `R²` is: two points always lie on a line.
"""

import numpy as np

from ..io.models import FloatArray
from ..preprocess import ScanDirection
from .config import FcConfig
from .models import ConcentrationEvidence, CyclePeak, EvidenceState, PointwiseResponse, PreparedBranch


def linear_fit(x: FloatArray, y: FloatArray) -> tuple[float, float, float, float, int]:
    """Return slope, intercept, R², RMSE and the number of levels."""
    if x.size < 2 or np.ptp(x) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), x.size
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    sse = float(residual @ residual)
    variance = float(np.var(y))
    r_squared = 1.0 - sse / variance if variance > 0 else float("nan")
    rmse = float(np.sqrt(sse / x.size))
    return float(slope), float(intercept), float(r_squared), rmse, int(x.size)


def concentration_evidence(
    levels_mm: tuple[float, ...],
    currents: tuple[float, ...],
    *,
    direction: ScanDirection,
    config: FcConfig,
) -> ConcentrationEvidence:
    """Fit the peak current of one branch against Fc concentration."""
    settings = config.concentration
    nonzero = sum(1 for value in levels_mm if value > 0)
    span = max(levels_mm, default=0.0) - min(levels_mm, default=0.0)
    common = dict(n_levels=len(levels_mm), nonzero_levels=nonzero, span_mm=span,
                  anodic=direction is ScanDirection.OXIDATION)
    if len(levels_mm) < 2:
        return ConcentrationEvidence(None, None, None, None, state=EvidenceState.NOT_PROVIDED,
                                     reason="fewer than two concentration levels", **common)
    x = np.asarray(levels_mm, dtype=float)
    y = np.asarray(currents, dtype=float)
    slope, intercept, r_squared, rmse, _ = linear_fit(x, y)
    if len(levels_mm) < settings.minimum_levels or nonzero < settings.minimum_nonzero_levels:
        return ConcentrationEvidence(
            slope, intercept, r_squared, rmse, state=EvidenceState.UNUSABLE,
            reason=f"only {len(levels_mm)} level(s) with {nonzero} nonzero; "
                   f"{settings.minimum_levels} levels and {settings.minimum_nonzero_levels} nonzero are required",
            **common)
    if span < settings.minimum_span_mm:
        return ConcentrationEvidence(
            slope, intercept, r_squared, rmse, state=EvidenceState.UNUSABLE,
            reason=f"the concentration span {span:.3f} mmol/L is below the configured minimum", **common)
    if not np.isfinite(r_squared) or r_squared < settings.minimum_r_squared:
        return ConcentrationEvidence(
            slope, intercept, r_squared, rmse, state=EvidenceState.CONTRADICTED,
            reason="the peak current does not follow concentration closely enough", **common)
    scale = float(np.max(np.abs(y))) if y.size else 0.0
    if scale > 0 and rmse > settings.maximum_residual_fraction * scale:
        return ConcentrationEvidence(
            slope, intercept, r_squared, rmse, state=EvidenceState.CONTRADICTED,
            reason="the concentration residuals are large relative to the peak current", **common)
    if abs(slope) < settings.minimum_response_ma:
        return ConcentrationEvidence(
            slope, intercept, r_squared, rmse, state=EvidenceState.CONTRADICTED,
            reason="the fitted concentration response is indistinguishable from zero", **common)
    return ConcentrationEvidence(slope, intercept, r_squared, rmse, state=EvidenceState.SUPPORTED, **common)


def two_level_cap(evidence: ConcentrationEvidence, config: FcConfig) -> float:
    """Ceiling applied when only two levels exist, however good the fit looks."""
    if evidence.n_levels <= 2:
        return config.concentration.two_level_r_squared_cap
    return 1.0


def match_peaks_across_levels(
    reference: CyclePeak,
    candidates: tuple[tuple[float, CyclePeak], ...],
    tolerance_v: float,
) -> tuple[tuple[float, CyclePeak], ...]:
    """Keep candidates of the same direction within the potential tolerance."""
    matched = []
    for level, peak in candidates:
        if peak.direction is not reference.direction:
            continue
        if abs(peak.potential_v - reference.potential_v) > tolerance_v:
            continue
        matched.append((level, peak))
    return tuple(sorted(matched, key=lambda item: item[0]))


def pointwise_regression(
    levels: tuple[tuple[float, PreparedBranch], ...],
    config: FcConfig,
    *,
    direction: ScanDirection,
) -> PointwiseResponse | None:
    """Regress current on concentration at every common potential.

    The slope curve `b(E)` isolates the part of the signal that grows with Fc
    and is therefore the cleanest place to look for a concentration-driven
    peak. It is compared with the simple two-curve difference elsewhere.
    """
    settings = config.concentration
    usable = [(level, branch) for level, branch in levels if branch.direction is direction]
    if len(usable) < 2:
        return None
    usable.sort(key=lambda item: item[0])
    low = max(float(np.min(branch.potential_v)) for _, branch in usable)
    high = min(float(np.max(branch.potential_v)) for _, branch in usable)
    if high <= low:
        return None
    order = direction.sign
    grid = np.linspace(low, high, settings.pointwise_grid_points)
    concentrations = np.array([level for level, _ in usable], dtype=float)
    if np.ptp(concentrations) == 0:
        return None
    matrix = np.empty((len(usable), grid.size))
    for row, (_, branch) in enumerate(usable):
        sorted_x = np.sort(order * branch.potential_v)
        sorted_y = branch.signed_signal[np.argsort(order * branch.potential_v)]
        matrix[row] = np.interp(order * grid, sorted_x, sorted_y)
    design = np.column_stack((np.ones_like(concentrations), concentrations))
    solution, *_ = np.linalg.lstsq(design, matrix, rcond=None)
    intercept, slope = solution[0], solution[1]
    residual = matrix - design @ solution
    dof = max(len(usable) - 2, 1)
    sigma = np.sqrt(np.sum(residual**2, axis=0) / dof)
    positive = float(np.max(np.abs(slope))) if slope.size else 0.0
    usable_fraction = sigma / positive if positive > 0 else np.zeros_like(sigma)
    from scipy.signal import find_peaks

    prominence = settings.pointwise_minimum_prominence_fraction * positive
    peaks, _ = find_peaks(slope, prominence=max(prominence, 1e-12))
    potentials = tuple(float(grid[index]) for index in peaks)
    if len(usable) < config.concentration.minimum_levels:
        state, reason = EvidenceState.UNUSABLE, "too few concentration levels for a point-wise regression"
    elif len(potentials) == 0:
        state, reason = EvidenceState.CONTRADICTED, "the concentration-response curve shows no resolved peak"
    else:
        state, reason = EvidenceState.SUPPORTED, None
    return PointwiseResponse(grid, intercept, slope, sigma, usable_fraction, potentials, state, reason)


def blank_difference_agreement(
    difference: FloatArray, potential: FloatArray, slope_potentials: tuple[float, ...], tolerance_v: float,
) -> bool:
    """Check that the two-curve difference peaks where the slope curve does."""
    from scipy.signal import find_peaks

    if difference.size == 0:
        return False
    peaks, _ = find_peaks(difference, prominence=max(float(np.max(np.abs(difference))) * 0.1, 1e-12))
    if peaks.size == 0:
        return False
    positions = potential[peaks]
    return any(float(np.min(np.abs(positions - target))) <= tolerance_v for target in slope_potentials)
