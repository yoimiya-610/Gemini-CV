"""Synthetic Data only. Signal amplitudes here are in mA/cm² unless specified."""

from collections.abc import Callable

import numpy as np

from echem_screening.io import ElectrochemData, ExperimentMetadata
from echem_screening.io.models import FloatArray
from echem_screening.preprocess import ScanDirection

Signal = Callable[[FloatArray], FloatArray]
AREA_CM2 = 0.37
SCAN_RATE_V_S = 0.1
REFERENCE = "Li/Li+ (synthetic reference)"
WALL_START_V = 0.76
WALL_SLOPE = 4.0
PEAK_CENTER_V = 0.38337
PEAK_SIGMA_V = 0.024
PEAK_HEIGHT = 0.72


def wall(x: FloatArray, start: float = WALL_START_V, slope: float = WALL_SLOPE) -> FloatArray:
    return slope * np.maximum(x - start, 0.0)


def gaussian(x: FloatArray, center: float = PEAK_CENTER_V, sigma: float = PEAK_SIGMA_V,
             height: float = PEAK_HEIGHT) -> FloatArray:
    return height * np.exp(-0.5 * ((x - center) / sigma)**2)


def lsv(
    signal: Signal = wall,
    *,
    direction: ScanDirection = ScanDirection.OXIDATION,
    stop_v: float = 1.30,
    step_v: float = 0.002,
    origin_v: float = 0.8,
    baseline: float = 0.008,
    drift_per_v: float = 0.055,
    noise: float = 0.0,
    irregular: bool = False,
    area_cm2: float | None = AREA_CM2,
    seed: int = 8215,
) -> ElectrochemData:
    rng = np.random.default_rng(seed)
    points = round(stop_v / step_v) + 1
    x = np.linspace(0, stop_v, points)
    if irregular:
        increments = rng.uniform(0.45, 1.55, points - 1)
        x = np.r_[0.0, np.cumsum(increments)]
        x *= stop_v / x[-1]
    potential = origin_v + direction.sign * x
    density = baseline + drift_per_v * (potential - origin_v) + direction.sign * signal(x)
    density += rng.normal(0, noise, points)
    # 即使模拟元数据省略面积，生成电流仍使用已知的模拟电极面积。
    amperes = density * AREA_CM2 / 1000 if area_cm2 is None else density * area_cm2 / 1000
    return ElectrochemData(x / SCAN_RATE_V_S, potential, amperes,
                           metadata=ExperimentMetadata(SCAN_RATE_V_S, area_cm2, REFERENCE))


def cv(
    *,
    peak_heights: tuple[float, ...] = (0.72, 0.28),
    peak_centers: tuple[float, ...] = (0.48337, 0.49137),
    wall_starts: tuple[float, ...] = (0.95, 1.015),
    wall_slopes: tuple[float, ...] = (4.0, 2.5),
    reverse_rate: float = SCAN_RATE_V_S,
    reversal_tail: bool = False,
    explicit: bool = True,
    reference: str | None = REFERENCE,
) -> ElectrochemData:
    x = np.linspace(0.0, 1.6, 801)
    electrical_origin = 0.3
    time, potential, current, cycles = [], [], [], []
    elapsed = 0.0
    prev_terminal = 0.0
    for i, (height, center, start, slope) in enumerate(zip(peak_heights, peak_centers, wall_starts, wall_slopes)):
        number = 7 + 2 * i
        e_ox = electrical_origin + x
        e_red = electrical_origin + x[-1] - x
        ox_wall = wall(x, start, slope)
        red_wall = wall(x, 1.03, 3.6)
        ox = 0.018 + 0.027 * e_ox + gaussian(x, center, height=height) + ox_wall
        red = -0.016 + 0.027 * e_red - red_wall
        if reversal_tail:
            ox -= prev_terminal * np.exp(-x / 0.040)
            red += ox_wall[-1] * np.exp(-x / 0.040)
        prev_terminal = red_wall[-1]

        # 模拟仪器在顶点换向，顶点采样由相邻分支共享。
        dt = 0.002 / SCAN_RATE_V_S if explicit or i == 0 else 0.0
        t_ox = elapsed + dt + x / SCAN_RATE_V_S
        t_red = t_ox[-1] + x / reverse_rate
        start_at = 0 if explicit or i == 0 else 1
        time.extend(np.r_[t_ox[start_at:], t_red[1:]])
        potential.extend(np.r_[e_ox[start_at:], e_red[1:]])
        current.extend(np.r_[ox[start_at:], red[1:]] * AREA_CM2 / 1000)
        cycles.extend([number] * (len(x) - start_at + len(x) - 1))
        elapsed = t_red[-1]
    return ElectrochemData(time, potential, current, cycles if explicit else None,
                           ExperimentMetadata(SCAN_RATE_V_S, AREA_CM2, reference))
