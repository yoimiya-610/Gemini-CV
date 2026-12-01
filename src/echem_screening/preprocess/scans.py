"""Identify scan branches in acquisition order, with hysteresis at CV vertices."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from numbers import Integral, Real

import numpy as np

from ..io.models import ElectrochemData, FloatArray, IndexArray


class ScanDirection(StrEnum):
    OXIDATION = "oxidation"
    REDUCTION = "reduction"

    @property
    def sign(self) -> int:
        return 1 if self is ScanDirection.OXIDATION else -1


@dataclass(frozen=True, slots=True)
class ScanSplitConfig:
    reversal_width_v: float = 0.012
    reversal_confirm_samples: int = 2

    def __post_init__(self) -> None:
        width, samples = self.reversal_width_v, self.reversal_confirm_samples
        if isinstance(width, bool) or not isinstance(width, Real) or not isfinite(width) or width <= 0:
            raise ValueError("reversal_width_v must be finite and positive")
        if isinstance(samples, bool) or not isinstance(samples, Integral) or samples < 1:
            raise ValueError("reversal_confirm_samples must be a positive integer")


@dataclass(frozen=True, slots=True, eq=False)
class ScanBranch:
    branch_index: int
    cycle: int
    cycle_inferred: bool
    index_in_cycle: int
    direction: ScanDirection
    time_s: FloatArray
    potential_v: FloatArray
    current_a: FloatArray
    raw_indices: IndexArray


def _branch_bounds(e: FloatArray, config: ScanSplitConfig) -> list[tuple[int, int, int]]:
    """Return inclusive bounds and direction signs for one acquisition block."""
    if len(e) < 2:
        return []

    # 平台电位及小回摆不构成反转。反转确认后回填到实际极值处。
    low = high = 0
    for i in range(1, len(e)):
        if e[i] <= e[low]:
            low = i
        if e[i] >= e[high]:
            high = i
        if e[high] - e[low] >= config.reversal_width_v:
            sign = 1 if high > low else -1
            vertex = high if sign == 1 else low
            break
    else:
        if e[high] == e[low]:
            return []
        return [(0, len(e) - 1, 1 if high > low else -1)]

    bounds = []
    start = 0
    excursion_vertex = vertex
    confirmed = 0
    for i in range(i + 1, len(e)):
        step_from_vertex = sign * (e[i] - e[vertex])
        if step_from_vertex >= 0:
            vertex = excursion_vertex = i
            confirmed = 0
        else:
            if sign * (e[i] - e[excursion_vertex]) < 0:
                excursion_vertex = i
            if step_from_vertex <= -config.reversal_width_v:
                confirmed += 1
                if confirmed == config.reversal_confirm_samples:
                    bounds.append((start, vertex, sign))
                    start, vertex = vertex, excursion_vertex
                    sign *= -1
                    confirmed = 0
            else:
                confirmed = 0
    if len(e) - 1 > start:
        bounds.append((start, len(e) - 1, sign))
    return bounds


def split_scan_branches(
    data: ElectrochemData, config: ScanSplitConfig = ScanSplitConfig()
) -> tuple[ScanBranch, ...]:
    """Split each explicit cycle, or group successive opposite directions in pairs.

    A vertex at a confirmed reversal belongs to both adjoining branches within
    the same block. Inferred cycle 1 starts with the first observed direction.
    """
    implicit = data.cycle is None
    if implicit:
        blocks = [(0, len(data.time_s), 1)]
    else:
        edges = np.r_[0, np.flatnonzero(data.cycle[1:] != data.cycle[:-1]) + 1, len(data.cycle)]
        blocks = [(int(start), int(end), int(data.cycle[start])) for start, end in zip(edges[:-1], edges[1:])]

    branches = []
    for start, stop, cycle in blocks:
        for order, (left, right, sign) in enumerate(_branch_bounds(data.potential_v[start:stop], config)):
            indices = np.arange(start + left, start + right + 1, dtype=np.intp)
            indices.setflags(write=False)
            selection = slice(indices[0], indices[-1] + 1)
            branches.append(ScanBranch(
                branch_index=len(branches), cycle=(order // 2 + 1) if implicit else cycle,
                cycle_inferred=implicit, index_in_cycle=(order % 2) if implicit else order,
                direction=ScanDirection.OXIDATION if sign == 1 else ScanDirection.REDUCTION,
                time_s=data.time_s[selection], potential_v=data.potential_v[selection],
                current_a=data.current_a[selection], raw_indices=indices,
            ))
    return tuple(branches)
