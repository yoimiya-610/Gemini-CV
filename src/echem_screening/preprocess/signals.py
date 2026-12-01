"""Numerical signal primitives without assumptions about current sign or units."""

from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import savgol_filter

from ..io.models import FloatArray, IndexArray

_Array = TypeVar("_Array", FloatArray, IndexArray)


def mad_sigma(values: FloatArray) -> float:
    """MAD scaled to match the Gaussian standard deviation for Gaussian noise."""
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def readonly(values: _Array) -> _Array:
    values.setflags(write=False)
    return values


@dataclass(frozen=True, slots=True)
class LinearFit:
    slope: float
    intercept: float
    r_squared: float
    rmse: float
    residual_sigma: float
    n_points: int

    def predict(self, x: FloatArray) -> FloatArray:
        return self.slope * x + self.intercept


def fit_line(
    x: FloatArray,
    y: FloatArray,
    *,
    huber_delta: float | None = None,
    max_iterations: int = 30,
) -> LinearFit:
    """Least squares or Huber iteratively reweighted least squares for y = ax + b."""
    if len(x) < 2 or np.ptp(x) <= 0 or x.shape != y.shape:
        raise ValueError("a line requires at least two distinct x values and paired samples")
    center_x, center_y = float(np.mean(x)), float(np.median(y))
    x_scale = float(np.ptp(x))
    design = np.column_stack(((x - center_x) / x_scale, np.ones(len(x))))
    centered_y = y - center_y
    params = np.linalg.lstsq(design, centered_y, rcond=None)[0]
    floor = max(np.finfo(float).eps * float(np.max(np.abs(y))), np.finfo(float).tiny)
    if huber_delta is not None:
        for _ in range(max_iterations):
            residual = centered_y - design @ params
            cutoff = huber_delta * max(mad_sigma(residual), floor)
            weights = np.sqrt(np.minimum(1.0, cutoff / np.maximum(np.abs(residual), floor)))
            updated = np.linalg.lstsq(design * weights[:, None], centered_y * weights, rcond=None)[0]
            converged = np.max(np.abs(updated - params)) <= 1e-9 * max(np.max(np.abs(params)), floor)
            params = updated
            if converged:
                break
    residual = centered_y - design @ params
    mse = float(np.mean(residual**2))
    variance = float(np.var(centered_y))
    roundoff = (8 * floor)**2
    r_squared = 1.0 - mse / variance if variance > roundoff else float(mse <= roundoff)
    slope = float(params[0] / x_scale)
    return LinearFit(slope, float(center_y + params[1] - center_x * slope), r_squared,
                     float(np.sqrt(mse)), mad_sigma(residual), len(x))


def monotone_progress_indices(x: FloatArray) -> IndexArray:
    """Retain the first acquisition at each advancing potential, without sorting time."""
    tolerance = 8 * np.finfo(float).eps * max(float(np.max(np.abs(x))), 1.0)
    running_max = np.maximum.accumulate(x)
    indices = np.flatnonzero(np.r_[True, x[1:] > running_max[:-1] + tolerance])
    return indices


def nearest_indices(x: FloatArray, query: FloatArray) -> IndexArray:
    right = np.clip(np.searchsorted(x, query), 1, len(x) - 1)
    left = right - 1
    return np.where(query - x[left] <= x[right] - query, left, right)


def uniform_grid(
    x: FloatArray, spacing_tolerance: float, max_points: int
) -> tuple[FloatArray, bool]:
    steps = np.diff(x)
    median_step = float(np.median(steps))
    if len(x) <= max_points and np.max(np.abs(steps - median_step)) <= spacing_tolerance * median_step:
        return x.copy(), False
    estimated = (x[-1] - x[0]) / median_step
    intervals = max(1, round(float(min(estimated, max_points - 1))))
    return np.linspace(x[0], x[-1], intervals + 1), True


def smooth_over_potential(
    x: FloatArray, values: FloatArray, width_v: float, polyorder: int
) -> tuple[FloatArray, int, float]:
    """Apply SG within the requested width, bounded by the local raw signal range."""
    step = float(np.median(np.diff(x)))
    points = int(np.floor(min(len(x) - 1, width_v / step + 1e-10))) + 1
    points -= 1 - points % 2
    if points <= polyorder or points < 3:
        return values.copy(), 1, 0.0
    smoothed = savgol_filter(values, points, polyorder, mode="interp")
    # SG 的负权重在换向突变处可能振铃。限制到局部实测范围可抑制异号假峰。
    low = minimum_filter1d(values, size=points, mode="nearest")
    high = maximum_filter1d(values, size=points, mode="nearest")
    return np.clip(smoothed, low, high), points, (points - 1) * step
