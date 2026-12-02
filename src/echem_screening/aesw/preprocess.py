"""Prepare a direction-specific branch on its original potential reference scale."""

import numpy as np

from ..io import ExperimentMetadata
from ..io.models import FloatArray
from ..preprocess import ScanBranch, ScanDirection
from ..preprocess.signals import (
    fit_line, mad_sigma, monotone_progress_indices, nearest_indices, readonly,
    smooth_over_potential, uniform_grid,
)
from .config import AESWConfig, CurrentMode, PreprocessConfig
from .models import BackgroundFit, PotentialSpan, PreparedBranch


class BranchPreparationError(ValueError):
    """The branch cannot support the requested preprocessing."""


def current_derivative(branch: PreparedBranch) -> FloatArray:
    """Return the derivative of the corrected signal with respect to measured voltage."""
    # 在还原分支中，扫描坐标与电流各反号，两个符号在一阶导数中相消。
    return np.gradient(branch.signed_signal, branch.progress_v, edge_order=2)


def _terminal_hold_samples(branch: ScanBranch, last_advance: int) -> int:
    tail = branch.potential_v[last_advance + 1:]
    terminal = float(branch.potential_v[last_advance])
    tolerance = 8 * np.finfo(float).eps * max(abs(terminal), 1.0)
    return len(tail) if np.all(np.abs(tail - terminal) <= tolerance) else 0


def _background_interval(
    x: FloatArray, y: FloatArray, branch: ScanBranch, config: AESWConfig
) -> tuple[float, float, bool, bool]:
    settings = config.preprocess
    sign = branch.direction.sign
    stable = (settings.oxidation_stable_range_v if branch.direction is ScanDirection.OXIDATION
              else settings.reduction_stable_range_v)
    if stable is not None:
        lo, hi = sorted(sign * (v - branch.potential_v[0]) for v in stable)
        return max(0.0, lo), min(x[-1], hi), False, False

    lo = settings.auto_stable_skip_v
    end_limit = settings.auto_stable_end_fraction * x[-1]
    hi = min(lo + settings.auto_stable_width_v, end_limit)
    late_lo = end_limit - settings.auto_stable_width_v
    if branch.branch_index == 0 or late_lo <= lo:
        return lo, hi, True, False

    # 用后续低反应区检查换向后的异号尾流，只在存在明显反转拖尾时移动背景窗。
    early = (x >= lo) & (x < min(hi, lo + settings.min_background_width_v))
    late = (x >= late_lo) & (x <= end_limit)
    if np.count_nonzero(early) < 3 or np.count_nonzero(late) < settings.min_background_points:
        return lo, hi, True, False
    line = fit_line(x[late], sign * y[late], huber_delta=settings.huber_delta,
                    max_iterations=settings.huber_max_iterations)
    delta = max(config.absolute_threshold, config.threshold.noise_multiplier * line.residual_sigma)
    early_level = float(np.median(sign * y[early]))
    deficit = float(np.median(sign * y[early] - line.predict(x[early])))
    if early_level < -delta and deficit < -delta and float(np.median(sign * y[late])) <= delta:
        return late_lo, end_limit, True, True
    return lo, hi, True, False


def _fit_background(
    x: FloatArray,
    potential: FloatArray,
    signal: FloatArray,
    settings: PreprocessConfig,
    threshold: float,
    lo: float,
    hi: float,
    automatic: bool,
    shifted: bool,
) -> BackgroundFit:
    edge_tolerance = 8 * np.finfo(float).eps * max(float(np.max(np.abs(potential))), 1.0)
    stable = (x >= lo - edge_tolerance) & (x <= hi + edge_tolerance)
    stable_e, stable_y = potential[stable], signal[stable]
    if len(stable_e) < settings.min_background_points or np.ptp(stable_e) + edge_tolerance < settings.min_background_width_v:
        raise BranchPreparationError("stable background interval has insufficient potential width or samples")
    line = fit_line(stable_e, stable_y, huber_delta=settings.huber_delta,
                    max_iterations=settings.huber_max_iterations)
    residual = stable_y - line.predict(stable_e)
    noise = mad_sigma(residual)
    # 低频结构与随机噪声分开评估。平坦背景即使 R² 很小也可能适用。
    systematic = max(abs(float(np.median(section))) for section in np.array_split(residual, 3))
    centered = stable_e - np.mean(stable_e)
    distance = max(abs(potential[0] - np.mean(stable_e)), abs(potential[-1] - np.mean(stable_e)))
    prediction_sigma = float(noise * np.sqrt(1.0 / len(stable_e) + distance**2 / np.dot(centered, centered)))
    reliable = (systematic <= settings.background_systematic_fraction * threshold
                and prediction_sigma <= settings.background_prediction_sigma_fraction * threshold)
    return BackgroundFit(
        line, PotentialSpan(float(stable_e[0]), float(stable_e[-1])), automatic, shifted,
        noise, systematic, prediction_sigma, reliable,
    )


def prepare_branch(branch: ScanBranch, metadata: ExperimentMetadata, config: AESWConfig) -> PreparedBranch:
    """Return raw and analysis-grid signals with explicit current units and diagnostics."""
    settings = config.preprocess
    area = metadata.electrode_area_cm2
    if config.mode is CurrentMode.CURRENT_DENSITY and area is None:
        raise BranchPreparationError("electrode area is required in current_density mode; provide cm² or configure current mode")
    warnings = []
    raw_signal = branch.current_a
    if config.mode is CurrentMode.CURRENT_DENSITY:
        with np.errstate(over="ignore", invalid="ignore"):
            raw_signal = raw_signal / area * 1_000.0
    else:
        warnings.append("CURRENT_MODE: current and charge are expressed in A and C; no area normalization was applied.")

    raw_x = branch.direction.sign * (branch.potential_v - branch.potential_v[0])
    advancing = monotone_progress_indices(raw_x)
    x = raw_x[advancing]
    if len(x) < settings.min_branch_points or np.ptp(x) < settings.min_branch_span_v:
        raise BranchPreparationError("scan branch has insufficient advancing samples or potential span")
    if not np.all(np.isfinite(raw_signal)):
        raise BranchPreparationError("current normalization produced nonfinite samples")
    discarded_fraction = 1.0 - len(x) / len(raw_x)
    hold_samples = _terminal_hold_samples(branch, int(advancing[-1]))
    scan_discarded_fraction = 1.0 - len(x) / (len(raw_x) - hold_samples)
    if scan_discarded_fraction > settings.max_discarded_fraction:
        raise BranchPreparationError("too many repeated or backward potential samples in the scan branch")
    if discarded_fraction:
        warnings.append("NONADVANCING_POTENTIAL: repeated or backward samples were excluded from the potential grid and retained for time integration.")
    raw_step = np.diff(x)
    max_gap = float(np.max(raw_step))
    if max_gap > settings.max_sampling_gap_v:
        raise BranchPreparationError(f"potential sampling gap {max_gap:.4g} V exceeds the configured limit")
    advancing_t = branch.time_s[advancing]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        measured_rate = float(np.median(raw_step / np.diff(advancing_t)))
    if not np.isfinite(measured_rate) or measured_rate <= 0:
        raise BranchPreparationError("could not determine a finite positive scan rate from the acquisition")
    potential = branch.potential_v[advancing]
    signal = raw_signal[advancing]
    lo, hi, automatic, shifted = _background_interval(x, signal, branch, config)
    fit = _fit_background(x, potential, signal, settings, config.absolute_threshold, lo, hi, automatic, shifted)
    if automatic:
        warnings.append("AUTO_BACKGROUND: the stable interval was selected from early scan coverage.")
    if shifted:
        warnings.append("REVERSAL_TRANSIENT: the automatic background interval was shifted after an opposite-sign tail.")
    if not fit.reliable:
        warnings.append("BACKGROUND_UNCERTAIN: the stable interval residuals or background extrapolation exceed quality limits.")

    grid, resampled = uniform_grid(x, settings.spacing_tolerance, settings.max_grid_points)
    grid_e = branch.potential_v[0] + branch.direction.sign * grid
    grid_t = np.interp(grid, x, advancing_t) if resampled else advancing_t
    grid_signal = np.interp(grid, x, signal) if resampled else signal
    grid_indices = branch.raw_indices[advancing[nearest_indices(x, grid)]] if resampled else branch.raw_indices[advancing]
    smoothed, points, width = smooth_over_potential(grid, grid_signal, settings.smoothing_width_v, settings.smoothing_polyorder)
    if points == 1:
        warnings.append("SMOOTHING_BYPASSED: sample spacing is too coarse for the requested Savitzky–Golay width.")
    grid_background = fit.fit.predict(grid_e)
    raw_corrected = raw_signal - fit.fit.predict(branch.potential_v)
    corrected = smoothed - grid_background
    signed_signal = corrected if branch.direction is ScanDirection.OXIDATION else -corrected
    return PreparedBranch(
        branch, metadata, config.mode, readonly(grid), readonly(grid_e), readonly(grid_t),
        readonly(grid_indices), readonly(advancing), readonly(raw_signal), readonly(raw_corrected),
        readonly(grid_signal), readonly(smoothed), readonly(grid_background), readonly(corrected), readonly(signed_signal),
        fit, resampled, points, width, max_gap, discarded_fraction, measured_rate, tuple(warnings),
    )
