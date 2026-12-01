"""Continuous peak refinement and independent evidence for a peak on a wall."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks, peak_widths

from ..io.models import FloatArray, IndexArray
from ..preprocess.signals import fit_line, mad_sigma
from .config import EventConfig
from .intervals import Interval, section
from .models import OverlapEvidence, PeakFeatures, PotentialSpan, PreparedBranch
from .preprocess import current_derivative


def reaction_charge(branch: PreparedBranch, lo: float, hi: float) -> float:
    """Integrate raw background-corrected current with interpolated event endpoints."""
    grid_endpoints = np.interp([lo, hi], branch.progress_v, branch.time_s)
    t0, t1 = grid_endpoints
    times, values = branch.raw.time_s, branch.raw_corrected
    if hi == branch.progress_v[-1]:
        # 终端等电位采样仍属于积分时间，即使电位网格只保留首次到达的样本。
        t1 = times[-1]
    left = int(np.searchsorted(times, t0, side="right"))
    right = int(np.searchsorted(times, t1, side="left"))
    event_times = np.r_[t0, times[left:right], t1]
    event_values = np.r_[np.interp(t0, times, values), values[left:right], np.interp(t1, times, values)]
    return float(np.trapezoid(event_values, x=event_times))


def _refine_vertex(
    x: FloatArray, y: FloatArray, peak: int, prominence: float, settings: EventConfig
) -> tuple[float | None, float | None, float | None, str | None]:
    cutoff = y[peak] - (1.0 - settings.peak_fit_top_fraction) * prominence
    center = x[peak]
    left, right = peak, peak + 1
    while left > 0 and center - x[left - 1] <= settings.peak_fit_radius_v and y[left - 1] >= cutoff:
        left -= 1
    while right < len(x) and x[right] - center <= settings.peak_fit_radius_v and y[right] >= cutoff:
        right += 1
    if right - left < 3 or left == peak or right == peak + 1:
        if peak == 0 or peak + 1 == len(x) or max(center - x[peak - 1], x[peak + 1] - center) > settings.peak_fit_radius_v:
            return None, None, None, "sampling does not bracket the peak within its refinement radius"
        left, right = peak - 1, peak + 2
    spread = max(center - x[left], x[right - 1] - center)
    offset = (x[left:right] - center) / spread
    target = y[left:right] - y[peak]
    coefficients = np.polynomial.polynomial.polyfit(offset, target, 2)
    constant, slope, curvature = coefficients
    if curvature >= 0:
        return None, None, None, "peak-top fit does not have a local maximum"
    vertex = -slope / (2 * curvature)
    progress = float(center + spread * vertex)
    if not x[peak - 1] <= progress <= x[peak + 1]:
        return None, None, None, "peak-top fit places the vertex outside the neighboring samples"
    residual = target - np.polynomial.polynomial.polyval(offset, coefficients)
    variance = float(np.var(target))
    r_squared = float(1.0 - np.mean(residual**2) / variance) if variance > 0 else None
    height = float(y[peak] + constant + slope * vertex + curvature * vertex**2)
    return progress, height, r_squared, None


def _peak_features(
    branch: PreparedBranch,
    peak: int,
    prominence: float,
    half_height: Interval,
    shape: Interval,
    settings: EventConfig,
    *,
    envelope_residual: FloatArray | None = None,
    offset: int = 0,
    charge: float | None = None,
) -> PeakFeatures:
    x = branch.progress_v
    y = branch.signed_signal
    fit_x, fit_y = (x, y) if envelope_residual is None else (x[offset:offset + len(envelope_residual)], envelope_residual)
    refined, fitted, r_squared, reason = _refine_vertex(fit_x, fit_y, peak - offset, prominence, settings)
    height = fitted
    if envelope_residual is not None and refined is not None:
        height = float(np.interp(refined, x, y))
    return PeakFeatures(
        None if refined is None else branch.to_potential(refined),
        None if height is None else branch.sign * height,
        int(branch.original_indices[peak]), peak, float(branch.potential_v[peak]), float(branch.corrected[peak]),
        prominence, half_height[1] - half_height[0], shape[1] - shape[0],
        branch.to_potential(shape[0]), branch.to_potential(shape[1]), r_squared,
        reaction_charge(branch, *shape) if charge is None else charge,
        reason, fitted if envelope_residual is not None else None,
    )


def resolved_peaks(
    branch: PreparedBranch, settings: EventConfig, level: float
) -> tuple[IndexArray, dict[str, FloatArray], FloatArray, FloatArray]:
    y = branch.signed_signal
    prominence = max(settings.peak_prominence_fraction * level,
                     settings.peak_noise_multiplier * branch.background_fit.noise_sigma)
    indices, properties = find_peaks(y, height=level, prominence=prominence)
    prominence_data = (properties["prominences"], properties["left_bases"], properties["right_bases"])
    full = peak_widths(y, indices, rel_height=settings.peak_width_rel_height, prominence_data=prominence_data)
    half = peak_widths(y, indices, rel_height=0.5, prominence_data=prominence_data)
    sample = np.arange(len(y))
    shape = np.column_stack((np.interp(full[2], sample, branch.progress_v), np.interp(full[3], sample, branch.progress_v)))
    fwhm = np.column_stack((np.interp(half[2], sample, branch.progress_v), np.interp(half[3], sample, branch.progress_v)))
    return indices, properties, shape, fwhm


def event_peaks(
    branch: PreparedBranch,
    settings: EventConfig,
    resolved: tuple[IndexArray, dict[str, FloatArray], FloatArray, FloatArray],
    lo: float,
    hi: float,
) -> tuple[PeakFeatures, ...]:
    indices, properties, shapes, fwhms = resolved
    positions = branch.progress_v[indices]
    selected = section(positions, lo, hi)
    return tuple(_peak_features(branch, int(index), float(prominence), tuple(half), tuple(shape), settings)
                 for index, prominence, half, shape in zip(indices[selected], properties["prominences"][selected],
                                                           fwhms[selected], shapes[selected]))


@dataclass(frozen=True, slots=True)
class WallOverlap:
    evidence: OverlapEvidence
    interval: slice
    envelope: FloatArray


def detect_wall_overlaps(
    branch: PreparedBranch,
    settings: EventConfig,
    level: float,
    wall_start_v: float,
) -> tuple[WallOverlap, ...]:
    """Require a curvature shoulder, a closed envelope excess, and a segmented fit gain."""
    x, y = branch.progress_v, branch.signed_signal
    derivative = current_derivative(branch)
    curvature = np.gradient(derivative, x, edge_order=2)
    stable = branch.background_fit.potential_span
    margin = branch.smoothing_width_v / 2
    background = section(x, branch.to_progress(stable.start_v) + margin, branch.stable_end_progress_v - margin)
    if background.stop - background.start < 3:
        return ()
    sigma = mad_sigma(curvature[background])
    physical_floor = settings.overlap_curvature_floor_fraction * level / max(settings.overlap_half_widths_v)**2
    floor = max(settings.overlap_curvature_noise_multiplier * sigma, physical_floor)
    indices, _ = find_peaks(-curvature, height=floor)
    allowed = (x[indices] >= max(branch.stable_end_progress_v, wall_start_v - settings.overlap_lookback_v)) & (y[indices] >= level)
    candidates = indices[allowed]
    candidates = candidates[np.argsort(curvature[candidates])[:settings.overlap_max_candidates]]
    overlaps = []
    for index in candidates:
        center = x[index]
        if any(x[item.interval.start] <= center <= x[item.interval.stop - 1] for item in overlaps):
            continue
        for width in settings.overlap_half_widths_v:
            result = _fit_shoulder(branch, settings, level, curvature, sigma, int(index), width)
            if result is not None:
                overlaps.append(result)
                break
    return tuple(sorted(overlaps, key=lambda item: item.interval.start))


def _fit_shoulder(
    branch: PreparedBranch,
    settings: EventConfig,
    level: float,
    curvature: FloatArray,
    sigma: float,
    index: int,
    width: float,
) -> WallOverlap | None:
    x, y = branch.progress_v, branch.signed_signal
    center = x[index]
    if center - width < branch.stable_end_progress_v or center + width > x[-1]:
        return None
    interval = section(x, center - width, center + width)
    xx, yy, cc = x[interval], y[interval], curvature[interval]
    offset = (xx - center) / width
    left = offset <= -settings.overlap_flank_inner_fraction
    right = offset >= settings.overlap_flank_inner_fraction
    if min(np.count_nonzero(left), np.count_nonzero(right)) < 3:
        return None
    # 单边弯曲的墙起始段不足以构成峰。肩部两侧都要有曲率回升。
    rebound = (1.0 - settings.overlap_curvature_rebound_fraction) * curvature[index]
    if min(np.max(cc[left]), np.max(cc[right])) <= rebound:
        return None
    flanks = left | right
    fit = fit_line(xx[flanks], yy[flanks], huber_delta=1.5)
    base = fit.predict(xx)
    if fit.slope <= 0 or min(base[-1], yy[-1]) <= level:
        return None
    min_flank_slope = settings.overlap_min_flank_slope_fraction * fit.slope
    if min(fit_line(xx[left], yy[left]).slope, fit_line(xx[right], yy[right]).slope) <= min_flank_slope:
        return None
    # 峰肩之后仍要有可见的增长背景，平台上的短暂波动单独保留在阈值事件中。
    next_end = min(x[-1], xx[-1] + settings.overlap_context_width_v)
    if next_end - xx[-1] < settings.overlap_context_width_v / 2:
        return None
    context = section(x, xx[-1], next_end)
    if context.stop - context.start < 3:
        return None
    context_fit = fit_line(x[context], y[context], huber_delta=1.5)
    if context_fit.slope * (next_end - xx[-1]) < settings.overlap_context_rise_fraction * level:
        return None
    residual = yy - base
    offset_level = float(np.quantile(residual[flanks], settings.overlap_envelope_quantile))
    envelope = base + offset_level
    excess = yy - envelope
    minimum = max(settings.overlap_height_fraction * level,
                  settings.overlap_flank_fit_ratio * fit.rmse,
                  settings.overlap_context_noise_multiplier * context_fit.residual_sigma,
                  settings.peak_noise_multiplier * branch.background_fit.noise_sigma)
    peak_indices, properties = find_peaks(excess, prominence=minimum, height=minimum)
    if not len(peak_indices):
        return None
    position = int(np.argmax(properties["prominences"]))
    peak = int(peak_indices[position])
    if abs(offset[peak]) >= settings.overlap_flank_inner_fraction:
        return None
    # 与仅含直线的包络模型比较，中间弧形段在两侧回到同一背景线。
    radius = settings.overlap_flank_inner_fraction
    basis = np.maximum(0.0, 1.0 - ((offset - offset[peak]) / radius)**2)
    delta = max(0.0, float(np.dot(excess, basis) / np.dot(basis, basis)))
    gain = 1.0 - float(np.dot(excess - delta * basis, excess - delta * basis) / np.dot(excess, excess))
    if gain < settings.overlap_segment_gain:
        return None
    sample = np.arange(len(xx))
    peak_array = np.array([peak])
    half = peak_widths(excess, peak_array, rel_height=0.5)
    full = peak_widths(excess, peak_array, rel_height=settings.peak_width_rel_height)
    half_span = tuple(np.interp([half[2][0], half[3][0]], sample, xx))
    shape_span = tuple(np.interp([full[2][0], full[3][0]], sample, xx))
    shape_t = branch.time_s[interval]
    clipped = (xx > shape_span[0]) & (xx < shape_span[1])
    t0, t1 = np.interp(shape_span, xx, shape_t)
    endpoint_excess = np.interp(shape_span, xx, excess)
    peak_charge = branch.sign * float(np.trapezoid(np.r_[endpoint_excess[0], excess[clipped], endpoint_excess[1]],
                                                  x=np.r_[t0, shape_t[clipped], t1]))
    featured = _peak_features(branch, interval.start + peak, float(properties["prominences"][position]),
                              half_span, shape_span, settings, envelope_residual=excess,
                              offset=interval.start, charge=peak_charge)
    wall_x = (level - fit.intercept - offset_level) / fit.slope
    flank_span = PotentialSpan(branch.to_potential(xx[0]), branch.to_potential(xx[-1]))
    evidence = OverlapEvidence(
        featured, branch.to_potential(wall_x) if xx[0] <= wall_x <= xx[-1] else None,
        flank_span, float(curvature[index]), sigma, float(excess[peak]), gain,
    )
    return WallOverlap(evidence, interval, envelope)
