"""Piecewise-linear crossings and interval operations in scan coordinates."""

import numpy as np

from ..io.models import FloatArray

Interval = tuple[float, float]


def threshold_intervals(x: FloatArray, y: FloatArray, level: float) -> tuple[Interval, ...]:
    """Find positive-width intervals above a level, interpolating each crossing."""
    mask = y > level
    if not np.any(mask):
        return ()
    edges = np.flatnonzero(mask[1:] != mask[:-1])
    crossing = x[edges] + (x[edges + 1] - x[edges]) * (level - y[edges]) / (y[edges + 1] - y[edges])
    bounds = np.r_[x[0] if mask[0] else [], crossing, x[-1] if mask[-1] else []]
    return tuple((float(left), float(right)) for left, right in bounds.reshape(-1, 2) if right > left)


def intersect(a: Interval, b: Interval) -> Interval | None:
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return (lo, hi) if hi > lo else None


def background_intervals(x: FloatArray, y: FloatArray, tolerance: float) -> tuple[Interval, ...]:
    """Find intervals inside a symmetric band on the piecewise-linear signal."""
    outside = sorted((*threshold_intervals(x, y, tolerance), *threshold_intervals(x, -y, tolerance)))
    inside = []
    start = float(x[0])
    for lo, hi in outside:
        if lo > start:
            inside.append((start, lo))
        start = max(start, hi)
    if start < x[-1]:
        inside.append((start, float(x[-1])))
    return tuple(inside)


def width_within(intervals: tuple[Interval, ...], domain: Interval) -> float:
    lo, hi = domain
    return sum(max(0.0, min(hi, end) - max(lo, start)) for start, end in intervals)


def section(x: FloatArray, lo: float, hi: float) -> slice:
    return slice(int(np.searchsorted(x, lo, side="left")), int(np.searchsorted(x, hi, side="right")))
