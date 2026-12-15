"""Shared numerical primitives re-used by the Fc kernel.

`mad_sigma`, `fit_line`, `uniform_grid` and `smooth_over_potential` stay in
`preprocess.signals` as the single implementations. Two helpers here cover
quantities those functions do not express, and both are deliberately free of
electrochemical assumptions so AESW could adopt them without changing output.
"""

import numpy as np
from scipy.ndimage import minimum_filter1d, maximum_filter1d
from scipy.signal import savgol_filter

from ..io.models import FloatArray, IndexArray


def bounded_linear_fit(
    x: FloatArray, y: FloatArray, *, huber_delta: float | None = None, max_iterations: int = 30
) -> tuple[float, float, FloatArray]:
    """Return intercept, slope and residuals of a robust straight line.

    Identical in spirit to `preprocess.signals.fit_line` but returns residuals
    from the final weights so callers can inspect structure without refitting.
    """
    if len(x) < 2 or np.ptp(x) <= 0 or x.shape != y.shape:
        raise ValueError("a line requires at least two distinct x values and paired samples")
    builder = LinearFitBuilder(x, y, huber_delta=huber_delta, max_iterations=max_iterations)
    return builder.intercept, builder.slope, builder.residual


class LinearFitBuilder:
    """Small helper that keeps the scaled design matrix for residual reporting."""

    __slots__ = ("slope", "intercept", "residual")

    def __init__(self, x: FloatArray, y: FloatArray, *, huber_delta: float | None, max_iterations: int) -> None:
        center_x, center_y = float(np.mean(x)), float(np.median(y))
        scale = float(np.ptp(x))
        design = np.column_stack(((x - center_x) / scale, np.ones(len(x))))
        centred = y - center_y
        params = np.linalg.lstsq(design, centred, rcond=None)[0]
        floor = max(np.finfo(float).eps * float(np.max(np.abs(y))), np.finfo(float).tiny)
        if huber_delta is not None:
            for _ in range(max_iterations):
                residual = centred - design @ params
                sigma = float(1.4826 * np.median(np.abs(residual - np.median(residual))))
                cutoff = huber_delta * max(sigma, floor)
                weights = np.sqrt(np.minimum(1.0, cutoff / np.maximum(np.abs(residual), floor)))
                updated = np.linalg.lstsq(design * weights[:, None], centred * weights, rcond=None)[0]
                converged = np.max(np.abs(updated - params)) <= 1e-9 * max(np.max(np.abs(params)), floor)
                params = updated
                if converged:
                    break
        self.residual = centred - design @ params
        self.slope = float(params[0] / scale)
        self.intercept = float(center_y + params[1] - center_x * self.slope)


def local_extremum_refinement(
    x: FloatArray,
    y: FloatArray,
    peak: int,
    height: float,
    prominence: float,
    *,
    top_fraction: float,
    radius_v: float,
) -> tuple[float | None, float | None, float | None, str | None]:
    """Fit a local quadratic to the peak top and return a continuous vertex.

    The fit uses samples within `radius_v` of the discrete maximum whose value
    stays above the prominence cutoff. The vertex is accepted when it falls
    inside the fitted span, which is the range the quadratic actually
    describes. Returning `None` keeps the discrete index as the only defensible
    estimate instead of extrapolating.

    Mirrors `aesw.peaks._refine_vertex`; both can later share one
    implementation without changing either module's public results.
    """
    cutoff = y[peak] - (1.0 - top_fraction) * prominence
    center = float(x[peak])
    left, right = peak, peak + 1
    while left > 0 and center - x[left - 1] <= radius_v and y[left - 1] >= cutoff:
        left -= 1
    while right < len(x) and x[right] - center <= radius_v and y[right] >= cutoff:
        right += 1
    if right - left < 3 or left == peak or right == peak + 1:
        if peak == 0 or peak + 1 == len(x) or max(center - x[peak - 1], x[peak + 1] - center) > radius_v:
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
    # A quadratic describes its data span, not beyond it.
    if not float(x[left]) - 1e-12 <= progress <= float(x[right - 1]) + 1e-12:
        return None, None, None, "peak-top fit places the vertex outside the fitted span"
    fitted = float(y[peak] + constant + slope * vertex + curvature * vertex**2)
    residual = target - np.polynomial.polynomial.polyval(offset, coefficients)
    variance = float(np.var(target))
    r_squared = float(1.0 - np.mean(residual**2) / variance) if variance > 0 else None
    return progress, fitted, r_squared, None


def bounded_curve_maxima(
    x: FloatArray, y: FloatArray, width_v: float, polyorder: int
) -> tuple[FloatArray, FloatArray]:
    """Smooth and clip to the local measured range, returning values and envelope."""
    step = float(np.median(np.diff(x)))
    points = int(np.floor(min(len(x) - 1, width_v / step + 1e-10))) + 1
    points -= 1 - points % 2
    if points <= polyorder or points < 3:
        return y.copy(), y.copy()
    smoothed = savgol_filter(y, points, polyorder, mode="interp")
    low = minimum_filter1d(y, size=points, mode="nearest")
    high = maximum_filter1d(y, size=points, mode="nearest")
    return np.clip(smoothed, low, high), high


def crossing(fraction: float, start_value: float, end_value: float) -> float:
    """Linear interpolation fraction where a linearly varying segment crosses."""
    span = end_value - start_value
    if span == 0:
        return 0.0
    return float(np.clip((-start_value) / span, 0.0, 1.0))


def relative_area(x: FloatArray, y: FloatArray) -> float:
    """Trapezoidal area without trapezoid deprecation concerns."""
    return float(np.trapezoid(y, x=x))


def argnearest(x: FloatArray, value: float) -> int:
    """Index of the sample nearest to `value`."""
    return int(np.argmin(np.abs(x - value)))


def strict_monotone(x: FloatArray, tolerance: float) -> IndexArray:
    """Indices whose value strictly exceeds every earlier value plus tolerance."""
    running = np.maximum.accumulate(x)
    keep = np.r_[True, x[1:] > running[:-1] + tolerance]
    return np.flatnonzero(keep)
