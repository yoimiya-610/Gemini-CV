"""Scan-rate dependence of a candidate peak.

`I_p ∝ v^0.5` indicates diffusion control and `I_p ∝ v` indicates a surface
process. The fitted exponent, its interval and the `√v` fit determine the
reported control mode.

Scan-rate dependence is corroborating evidence only. It cannot, on its own,
identify a peak as Fc/Fc⁺.
"""

import numpy as np

from ..io.models import FloatArray
from .config import FcConfig
from .models import ControlMode, EvidenceState, ScanRateEvidence


def _fit(x: FloatArray, y: FloatArray) -> tuple[float, float, int]:
    if x.size < 2 or np.ptp(x) == 0:
        return float("nan"), float("nan"), int(x.size)
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept), int(x.size)


def _r_squared(x: FloatArray, y: FloatArray, slope: float, intercept: float) -> float:
    residual = y - (slope * x + intercept)
    sse = float(residual @ residual)
    variance = float(np.var(y))
    return 1.0 - sse / variance if variance > 0 else float("nan")


def scan_rate_evidence(
    rates_v_s: tuple[float, ...],
    currents: tuple[float, ...],
    config: FcConfig,
) -> ScanRateEvidence:
    """Fit `I_p` against `√v` and against `v`, and report the control mode."""
    settings = config.scan_rate
    if len(rates_v_s) < 2 or len(rates_v_s) != len(currents):
        return ScanRateEvidence(None, None, None, len(rates_v_s), None, ControlMode.INSUFFICIENT,
                                EvidenceState.NOT_PROVIDED, "fewer than two scan rates")
    rates = np.asarray(sorted(rates_v_s), dtype=float)
    order = {rate: value for rate, value in zip(rates_v_s, currents)}
    values = np.asarray([abs(order[rate]) for rate in rates], dtype=float)
    span = float(rates[-1] / rates[0]) if rates[0] > 0 else None
    root = np.sqrt(rates)

    slope_root, intercept_root, _ = _fit(root, values)
    diffusion_r2 = _r_squared(root, values, slope_root, intercept_root)
    if np.any(values <= 0):
        return ScanRateEvidence(None, None, diffusion_r2, len(rates), span, ControlMode.INSUFFICIENT,
                                EvidenceState.UNUSABLE, "a nonpositive peak current prevents a log fit")
    log_slope, log_intercept, _ = _fit(np.log(rates), np.log(values))
    log_residual = np.log(values) - (log_slope * np.log(rates) + log_intercept)
    dof = max(rates.size - 2, 1)
    standard_error = float(np.sqrt(float(log_residual @ log_residual) / dof))
    denominator = float(np.sqrt(np.sum((np.log(rates) - np.mean(np.log(rates))) ** 2)))
    uncertainty = float(standard_error / denominator) if denominator > 0 else None
    exponent = float(log_slope)

    if rates.size < settings.minimum_scan_rates or (span is not None and span < settings.minimum_span_ratio):
        return ScanRateEvidence(
            exponent, uncertainty, diffusion_r2, len(rates), span, ControlMode.INSUFFICIENT,
            EvidenceState.UNUSABLE,
            f"{rates.size} scan rates spanning {span:.2f}×; "
            f"{settings.minimum_scan_rates} rates and {settings.minimum_span_ratio:.1f}× are required",
        )
    if not np.isfinite(diffusion_r2) or diffusion_r2 < settings.minimum_r_squared:
        return ScanRateEvidence(
            exponent, uncertainty, diffusion_r2, len(rates), span, ControlMode.INSUFFICIENT,
            EvidenceState.CONTRADICTED, "the peak current does not follow the square root of scan rate closely enough",
        )
    distance_diffusion = abs(exponent - settings.diffusion_target)
    distance_surface = abs(exponent - settings.surface_target)
    if distance_diffusion <= settings.exponent_tolerance:
        mode = ControlMode.DIFFUSION
    elif distance_surface <= settings.exponent_tolerance:
        mode = ControlMode.SURFACE
    elif distance_diffusion < distance_surface:
        mode = ControlMode.MIXED
    else:
        mode = ControlMode.MIXED
    return ScanRateEvidence(exponent, uncertainty, diffusion_r2, len(rates), span, mode,
                            EvidenceState.SUPPORTED, None)


def scan_rate_score(evidence: ScanRateEvidence, config: FcConfig) -> float:
    """Closeness of the fitted exponent to diffusion control, in [0, 1]."""
    if evidence.state is not EvidenceState.SUPPORTED or evidence.exponent is None:
        return 0.0
    distance = abs(evidence.exponent - config.scan_rate.diffusion_target)
    return float(np.exp(-0.5 * (distance / max(config.scan_rate.exponent_tolerance, 1e-12)) ** 2))
