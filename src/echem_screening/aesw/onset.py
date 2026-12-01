"""Three independent operational onset definitions for a prepared branch."""

from math import isfinite
from numbers import Real

import numpy as np

from ..preprocess.signals import fit_line, mad_sigma
from .config import AESWConfig
from .intervals import Interval, intersect, section, threshold_intervals
from .models import (
    Method, MethodCandidate, MethodResult, MethodStatus, PotentialSpan, PreparedBranch, TangentDiagnostics,
)
from .preprocess import current_derivative


def effective_threshold(branch: PreparedBranch, config: AESWConfig, absolute: float | None = None) -> float:
    if branch.mode is not config.mode:
        raise ValueError("configuration mode must match the prepared branch signal unit")
    absolute = config.absolute_threshold if absolute is None else absolute
    if isinstance(absolute, bool) or not isinstance(absolute, Real) or not isfinite(absolute) or absolute <= 0:
        raise ValueError("absolute threshold must be finite and positive in the branch signal unit")
    return max(float(absolute), config.threshold.noise_multiplier * branch.background_fit.noise_sigma)


def _search_domain(branch: PreparedBranch, potential_range_v: tuple[float, float] | None) -> Interval:
    if potential_range_v is None:
        return 0.0, float(branch.progress_v[-1])
    if not np.all(np.isfinite(potential_range_v)) or len(potential_range_v) != 2:
        raise ValueError("potential_range_v must contain two finite potentials")
    lo, hi = sorted(branch.to_progress(v) for v in potential_range_v)
    return max(0.0, lo), min(float(branch.progress_v[-1]), hi)


def _candidates(
    branch: PreparedBranch, intervals: tuple[Interval, ...], domain: Interval, width_v: float
) -> tuple[MethodCandidate, ...]:
    candidates = []
    for interval in intervals:
        clipped = intersect(interval, domain)
        if clipped is None or not domain[0] - 1e-12 <= interval[0] <= domain[1] + 1e-12:
            continue
        span = PotentialSpan(branch.to_potential(clipped[0]), branch.to_potential(clipped[1]))
        candidates.append(MethodCandidate(branch.to_potential(interval[0]), span,
                                          clipped[1] - clipped[0] >= width_v - 1e-12))
    return tuple(candidates)


def detect_threshold(
    branch: PreparedBranch,
    config: AESWConfig,
    *,
    absolute_threshold: float | None = None,
    potential_range_v: tuple[float, float] | None = None,
) -> MethodResult:
    """Method A. An above-threshold scan start is censored and has no measurable onset."""
    absolute = config.absolute_threshold if absolute_threshold is None else absolute_threshold
    level = effective_threshold(branch, config, absolute)
    signed = branch.signed_signal
    intervals = threshold_intervals(branch.progress_v, signed, level)
    candidates = _candidates(branch, intervals, _search_domain(branch, potential_range_v), config.threshold.min_width_v)
    censored = bool(candidates and candidates[0].potential_v == branch.raw.potential_v[0] and signed[0] > level)
    selected = next((item for item in candidates if item.meets_width), None)
    if censored:
        selected = None
    reason = None
    if selected is None:
        reason = ("the scan starts above the effective threshold" if censored
                  else "no threshold crossing met the configured continuous width")
    return MethodResult(
        Method.THRESHOLD, MethodStatus.AVAILABLE if selected else MethodStatus.UNAVAILABLE,
        None if selected is None else selected.potential_v, reason, candidates,
        float(absolute), level, branch.mode.signal_unit,
    )


def detect_derivative(
    branch: PreparedBranch, config: AESWConfig, *, potential_range_v: tuple[float, float] | None = None
) -> MethodResult:
    """Method B. For reduction, both the scan and expected current change are negative."""
    effective = effective_threshold(branch, config)
    x = branch.progress_v
    derivative = current_derivative(branch)
    stable = branch.background_fit.potential_span
    left, right = sorted((branch.to_progress(stable.start_v), branch.to_progress(stable.end_v)))
    margin = branch.smoothing_width_v / 2
    sample = derivative[section(x, left + margin, right - margin)]
    if len(sample) < 3:
        return MethodResult(Method.DERIVATIVE, MethodStatus.UNAVAILABLE, reason="insufficient stable-region derivatives")

    median = float(np.median(sample))
    sigma = mad_sigma(sample)
    config_b = config.derivative
    floor = config_b.floor_fraction * effective / config.threshold.min_width_v
    level = max(0.0, median) + max(config_b.noise_multiplier * sigma, floor)
    lo, hi = _search_domain(branch, potential_range_v)
    domain = (max(lo, right), hi)
    intervals = threshold_intervals(x, derivative, level)
    candidates = _candidates(branch, intervals, domain, config_b.min_width_v)
    selected = next((item for item in candidates if item.meets_width), None)
    diagnostics = dict(effective_threshold=level, threshold_unit=f"{branch.mode.signal_unit}/V",
                       derivative_background_median=median, derivative_background_sigma=sigma, candidates=candidates)
    if selected is None:
        return MethodResult(Method.DERIVATIVE, MethodStatus.UNAVAILABLE,
                            reason="no derivative increase met the adaptive height and width criteria", **diagnostics)
    onset_x = branch.to_progress(selected.potential_v)
    peak_span = section(x, onset_x, branch.to_progress(selected.extent.end_v))
    return MethodResult(
        Method.DERIVATIVE, MethodStatus.AVAILABLE, selected.potential_v,
        derivative_at_onset=float(np.interp(onset_x, x, derivative)),
        derivative_peak=float(np.max(np.r_[derivative[peak_span], np.interp(onset_x, x, derivative)])), **diagnostics,
    )


def detect_tangent(
    branch: PreparedBranch, config: AESWConfig, *, potential_range_v: tuple[float, float] | None = None
) -> MethodResult:
    """Method C. Search for the earliest credible growth segment and fit its tangent."""
    settings = config.tangent
    background = branch.background_fit
    lo, hi = _search_domain(branch, potential_range_v)
    lo = max(lo, branch.stable_end_progress_v)
    x, y = branch.progress_v, branch.signed_signal
    step = max(settings.search_stride_v, (hi - lo) / settings.max_starts)
    starts = np.unique(np.searchsorted(x, np.arange(lo, hi, step)))
    target_rise = settings.min_rise_fraction * effective_threshold(branch, config)
    accepted = []
    first_fit_start = None
    for left in starts:
        if first_fit_start is not None and x[left] - first_fit_start > settings.fit_refine_span_v:
            break
        for width in settings.fit_widths_v:
            right_x = x[left] + width
            if right_x > hi + 1e-12:
                continue
            right = int(np.searchsorted(x, right_x, side="right"))
            if right - left < settings.min_points:
                continue
            if y[right - 1] - y[left] < target_rise:
                continue
            indices = np.linspace(left, right - 1, min(right - left, settings.max_fit_points), dtype=np.intp)
            fit_x, fit_y = x[indices], y[indices]
            corrected = fit_line(fit_x, fit_y)
            rise = corrected.slope * (fit_x[-1] - fit_x[0])
            if (rise < target_rise or corrected.r_squared < settings.min_r_squared
                    or corrected.rmse > settings.max_rmse_to_rise * rise):
                continue
            growth = fit_line(branch.potential_v[indices], branch.smoothed[indices])
            slope_delta = growth.slope - background.fit.slope
            if slope_delta <= 0:
                continue
            intersection = (background.fit.intercept - growth.intercept) / slope_delta
            cross = branch.to_progress(intersection)
            if (cross < lo - 1e-12 or cross > fit_x[-1]
                    or abs(cross - fit_x[0]) > settings.max_extrapolation_v):
                continue
            if first_fit_start is None:
                first_fit_start = x[left]
            accepted.append(TangentDiagnostics(
                background.fit, background.potential_span, growth,
                PotentialSpan(branch.to_potential(fit_x[0]), branch.to_potential(fit_x[-1])),
                corrected.r_squared, float(intersection),
            ))
    if accepted:
        best = max(accepted, key=lambda item: (round(item.corrected_growth_r_squared, 12), item.growth_span.width_v))
        return MethodResult(Method.TANGENT, MethodStatus.AVAILABLE, best.intersection_v, tangent=best)
    return MethodResult(Method.TANGENT, MethodStatus.UNAVAILABLE,
                        reason="no credible linear growth interval and in-range tangent intersection")
