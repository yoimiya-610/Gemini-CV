"""Branch preparation shared by every Fc curve.

Reuses `preprocess.split_scan_branches`, `preprocess.signals.uniform_grid`,
`preprocess.signals.smooth_over_potential` and `preprocess.signals.mad_sigma`.
Nothing here changes those functions or the AESW analysis path.

Two baseline families are used, matching the physics of each scan direction:

* An **oxidation** branch starts from rest, so its background is a robust
  straight line through an early quiescent window.
* A **reduction** branch begins where the oxidation stopped. Its current is
  dominated by the diffusive tail of that oxidation, which decays as
  `(t - t0)^-1/2`. A straight line cannot describe it, so the background is a
  Cottrell decay (with an exponential decay as a numerical fallback) fitted in
  the window immediately after the switching vertex, before any reduction
  feature appears.
"""

from dataclasses import replace

import numpy as np

from ..io import ElectrochemData, ExperimentMetadata, IRCompensationStatus
from ..io.models import FloatArray, IndexArray
from ..preprocess import ScanBranch, ScanDirection, split_scan_branches
from ..preprocess.signals import fit_line, mad_sigma, nearest_indices, smooth_over_potential, uniform_grid
from ..preprocess.signals import LinearFit
from .config import CurrentMode, FcConfig
from .models import BaselineModel, PreparedBranch, QCFlag, ReverseBaseline, Severity, VertexFit
from .numerics import local_extremum_refinement


class BranchPreparationError(ValueError):
    """The branch cannot support the requested preprocessing."""


def ir_status(metadata: ExperimentMetadata) -> IRCompensationStatus:
    status = metadata.ir_compensation_status
    return IRCompensationStatus.UNKNOWN if status is None else status


def ir_gate(metadata: ExperimentMetadata) -> tuple[float | None, tuple[QCFlag, ...]]:
    """Return the resistance that may be used for the analytic correction.

    The gate is strict on purpose. Applying a second compensation biases the
    peak separation in exactly the direction that would fake better
    reversibility, so unknown or partial states are reported, never corrected.

    The reported potential axis is left untouched. The ohmic drop is removed
    analytically when the corrected separation is computed, so a value can be
    traced back to the measured peak positions.
    """
    resistance = metadata.uncompensated_resistance_ohm
    status = ir_status(metadata)
    if resistance is None or resistance == 0:
        return None, ()
    if status is IRCompensationStatus.APPLIED:
        return None, (QCFlag(
            "IR_ALREADY_COMPENSATED",
            "The instrument reports applied iR compensation; no further correction was applied.",
            Severity.INFO,
        ),)
    if status is not IRCompensationStatus.NONE:
        return None, (QCFlag(
            "IR_COMPENSATION_UNCERTAIN",
            f"iR compensation status is {status.value!r}; the reported potential is used unchanged.",
        ),)
    return float(resistance), ()


def _signal_in_mode(current_a: FloatArray, metadata: ExperimentMetadata, mode: CurrentMode) -> FloatArray:
    if mode is CurrentMode.CURRENT:
        return current_a * 1_000.0
    area = metadata.electrode_area_cm2
    if area is None:
        raise BranchPreparationError(
            "electrode area is required in current_density mode; provide cm² or select current mode"
        )
    return current_a / area * 1_000.0


def _check_rate(measured: float, metadata: ExperimentMetadata, tolerance: float) -> QCFlag | None:
    declared = metadata.scan_rate_v_s
    if declared is None or abs(measured - declared) <= tolerance * max(measured, declared):
        return None
    return QCFlag(
        "SCAN_RATE_MISMATCH",
        f"Measured scan rate {measured:.5g} V/s differs from the declared {declared:.5g} V/s.",
    )


def _monotone(x: FloatArray) -> IndexArray:
    tolerance = 8 * np.finfo(float).eps * max(float(np.max(np.abs(x))), 1.0)
    running = np.maximum.accumulate(x)
    return np.flatnonzero(np.r_[True, x[1:] > running[:-1] + tolerance])


def prepare_branch(
    branch: ScanBranch,
    metadata: ExperimentMetadata,
    config: FcConfig,
    *,
    potential: FloatArray | None = None,
) -> PreparedBranch:
    """Return a prepared branch on the reference scale already applied to `potential`."""
    settings = config.preprocess
    flags: list[QCFlag] = []
    if potential is None:
        potential = branch.potential_v
    elif len(potential) != len(branch.potential_v):
        # The caller supplied the whole acquisition; select this branch's rows.
        potential = potential[branch.raw_indices]
    time = branch.time_s
    signal_full = _signal_in_mode(branch.current_a, metadata, config.mode)

    raw_x = branch.direction.sign * (potential - potential[0])
    advancing = _monotone(raw_x)
    x = raw_x[advancing]
    if len(x) < settings.min_branch_points or float(np.ptp(x)) < settings.min_branch_span_v:
        raise BranchPreparationError("scan branch has insufficient advancing samples or potential span")
    discarded = 1.0 - len(x) / len(raw_x)
    if discarded > settings.max_discarded_fraction:
        raise BranchPreparationError("too many repeated or backward potential samples in the scan branch")
    steps = np.diff(x)
    if steps.size and float(np.max(steps)) > settings.max_sampling_gap_v:
        raise BranchPreparationError(
            f"potential sampling gap {float(np.max(steps)):.4g} V exceeds the configured limit"
        )
    advancing_time = time[advancing]
    with np.errstate(divide="ignore", invalid="ignore"):
        measured_rate = float(np.median(steps / np.diff(advancing_time)))
    if not np.isfinite(measured_rate) or measured_rate <= 0:
        raise BranchPreparationError("could not determine a finite positive scan rate from the acquisition")
    rate_flag = _check_rate(measured_rate, metadata, config.blank.scan_rate_tolerance)
    if rate_flag is not None:
        flags.append(rate_flag)

    grid, resampled = uniform_grid(x, settings.spacing_tolerance, settings.max_grid_points)
    grid_potential = potential[advancing[0]] + branch.direction.sign * (grid - x[0])
    grid_time = np.interp(grid, x, advancing_time) if resampled else advancing_time
    grid_signal = np.interp(grid, x, signal_full[advancing]) if resampled else signal_full[advancing]
    original = branch.raw_indices[advancing[nearest_indices(x, grid)]] if resampled else branch.raw_indices[advancing]
    smoothed, points, width = smooth_over_potential(grid, grid_signal, settings.smoothing_width_v, settings.smoothing_polyorder)
    if points == 1:
        flags.append(QCFlag("SMOOTHING_BYPASSED", "Sample spacing is too coarse for the requested filter width.", Severity.INFO))

    tau = grid_time - grid_time[0]
    reverse = None
    if branch.direction is ScanDirection.OXIDATION:
        background, span_start, span_end = _forward_background(grid, grid_signal, config)
        predicted = background.predict(grid)
        noise = mad_sigma(grid_signal[(grid >= span_start) & (grid <= span_end)] - predicted[(grid >= span_start) & (grid <= span_end)])
        model = BaselineModel.LINEAR
    else:
        reverse, span_start, span_end = _reverse_background(grid, tau, grid_signal, config)
        predicted = reverse.predict_seconds(tau)
        window = (grid >= span_start) & (grid <= span_end)
        noise = mad_sigma(grid_signal[window] - predicted[window])
        background = None
        model = reverse.model
        if reverse.r_squared is not None and reverse.r_squared < config.baseline.cottrell_minimum_r_squared:
            flags.append(QCFlag(
                "REVERSE_BASELINE_POOR",
                f"The diffusion-tail baseline explains only R²={reverse.r_squared:.3f} of the switched current.",
            ))
        if "BASELINE_ORIGIN_AT_BOUND" in reverse.alternatives:
            flags.append(QCFlag(
                "BASELINE_ORIGIN_AT_BOUND",
                "The fitted Cottrell time origin sits on its search bound; the extrapolation is less certain.",
            ))
        if "BASELINE_MODEL_SENSITIVE" in reverse.alternatives:
            flags.append(QCFlag(
                "BASELINE_MODEL_SENSITIVE",
                "Cottrell and exponential tails disagree materially; the tail correction is uncertain.",
            ))

    corrected_values = smoothed - predicted
    signed = corrected_values if branch.direction is ScanDirection.OXIDATION else -corrected_values

    return PreparedBranch(
        raw=branch, metadata=metadata, mode=config.mode, progress_v=_readonly(grid),
        potential_v=_readonly(grid_potential), time_s=_readonly(grid_time), original_indices=_readonly(original),
        signal=_readonly(grid_signal), smoothed=_readonly(smoothed),
        corrected=_readonly(corrected_values), signed_signal=_readonly(signed), noise_sigma=float(noise),
        background=background, reverse_baseline=reverse, baseline_model=model,
        background_span_start_v=float(grid_potential[0] + branch.direction.sign * (span_start - grid[0])),
        background_span_end_v=float(grid_potential[0] + branch.direction.sign * (span_end - grid[0])),
        resampled=resampled, smoothing_points=points, smoothing_width_v=width,
        discarded_fraction=discarded, measured_scan_rate_v_s=measured_rate,
        flags=tuple(flags),
    )


def _readonly(values: FloatArray) -> FloatArray:
    values.setflags(write=False)
    return values


def _forward_background(
    grid: FloatArray, signal: FloatArray, config: FcConfig
) -> tuple[LinearFit, float, float]:
    """Robust line through an early window that stops before any strong excursion."""
    settings = config.baseline
    span = float(grid[-1])
    start = min(0.10 * settings.forward_window_v, 0.05 * span)
    stop = min(start + settings.forward_window_v, span)
    scale = max(mad_sigma(signal), settings.minimum_noise_floor)
    loud = np.flatnonzero(np.abs(signal - np.median(signal)) > 6.0 * scale)
    if loud.size:
        stop = min(stop, float(grid[loud[0]]) - 0.005)
    if stop - start < settings.forward_minimum_width_v:
        start, stop = 0.0, min(span, settings.forward_minimum_width_v)
    selection = (grid >= start) & (grid <= stop)
    if np.count_nonzero(selection) < settings.minimum_points:
        raise BranchPreparationError("the forward background window holds too few samples")
    return fit_line(grid[selection], signal[selection], huber_delta=settings.huber_delta,
                    max_iterations=settings.huber_max_iterations), start, stop


def _reverse_background(
    grid: FloatArray, tau: FloatArray, signal: FloatArray, config: FcConfig
) -> tuple[ReverseBaseline, float, float]:
    """Fit the decay that follows the switching vertex, before any reduction feature."""
    settings = config.baseline
    span = float(grid[-1])
    start = 0.0
    stop = min(settings.cottrell_minimum_width_v, 0.5 * span)
    window = grid <= stop
    fit = _best_reverse(tau[window], signal[window], tau[0], config, stop)
    # Extend while the decay model keeps explaining the data; stop at the first
    # clear departure, which is where a reduction feature begins.
    for _ in range(24):
        candidate_stop = min(span, stop + settings.cottrell_minimum_width_v)
        if candidate_stop <= stop:
            break
        window = grid <= candidate_stop
        if np.count_nonzero(window) < settings.minimum_points + 4:
            break
        trial = _best_reverse(tau[window], signal[window], tau[0], config, candidate_stop)
        if trial.r_squared is None or fit.r_squared is None:
            break
        if trial.r_squared < fit.r_squared - 0.02:
            break
        fit, stop = trial, candidate_stop
    if np.count_nonzero(grid <= stop) < settings.minimum_points:
        raise BranchPreparationError("the reverse background window holds too few samples")
    return fit, start, stop


def _best_reverse(
    tau: FloatArray, y: FloatArray, target: float, config: FcConfig, stop: float
) -> ReverseBaseline:
    candidates = []
    for builder in (_fit_cottrell, _fit_exponential):
        try:
            candidates.append(builder(tau, y, target, config))
        except BranchPreparationError:
            continue
    if not candidates:
        raise BranchPreparationError("neither reverse baseline model could be fitted")
    candidates.sort(key=lambda item: (item.r_squared is None, -(item.r_squared or 0.0)))
    chosen = candidates[0]
    notes = []
    if len(candidates) > 1:
        other = candidates[1]
        notes.append(f"{other.model.value}:{other.baseline_at_peak:.6g}")
        if abs(chosen.baseline_at_peak - other.baseline_at_peak) > config.baseline.model_sensitivity_v:
            notes.append("BASELINE_MODEL_SENSITIVE")
    if chosen.origin_hit_bound:
        notes.append("BASELINE_ORIGIN_AT_BOUND")
    # `fit_span` is reported in seconds, like every other time in the model.
    return replace(chosen, alternatives=tuple(notes), fit_span=(float(tau[0]), float(tau[-1])))


def _fit_cottrell(tau: FloatArray, y: FloatArray, target: float, config: FcConfig) -> ReverseBaseline:
    settings = config.baseline
    low, high = settings.cottrell_time_origin_bounds_s
    best: tuple[float, float, float, float] | None = None
    prior, weight = settings.cottrell_origin_prior_s, settings.cottrell_origin_prior_weight
    for origin in np.linspace(low, high, settings.cottrell_time_origin_grid_points):
        shifted = tau + origin
        if np.any(shifted <= 0):
            continue
        design = np.column_stack((np.ones_like(shifted), shifted ** -0.5))
        coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y - design @ coefficients
        cost = float(residual @ residual) * (1.0 + weight * (origin / prior) ** 2)
        if best is None or cost < best[0]:
            best = (cost, float(origin), float(coefficients[0]), float(coefficients[1]))
    if best is None:
        raise BranchPreparationError("no admissible Cottrell time origin")
    _, origin, intercept, coefficient = best
    at_peak = intercept + coefficient * (target + origin) ** -0.5
    residual = y - (intercept + coefficient * (tau + origin) ** -0.5)
    sse = float(residual @ residual)
    variance = float(np.var(y))
    r_squared = 1.0 - sse / variance if variance > 0 else None
    hit_bound = bool(np.isclose(origin, low, atol=max(abs(low) * 1e-6, 1e-9))
                     or np.isclose(origin, high, atol=max(abs(high) * 1e-6, 1e-9)))
    return ReverseBaseline(
        BaselineModel.COTTRELL, intercept, coefficient, origin, None, (float(tau[0]), float(tau[-1])),
        r_squared, float(np.sqrt(sse / max(len(tau) - 2, 1))), mad_sigma(residual), len(tau), float(at_peak),
        (), hit_bound,
    )


def _fit_exponential(tau: FloatArray, y: FloatArray, target: float, config: FcConfig) -> ReverseBaseline:
    settings = config.baseline
    low, high = settings.exponential_time_bounds_s
    best: tuple[float, float, float, float] | None = None
    for lifetime in np.geomspace(low, high, settings.exponential_grid_points):
        design = np.column_stack((np.ones_like(tau), np.exp(-tau / lifetime)))
        coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y - design @ coefficients
        cost = float(residual @ residual)
        if best is None or cost < best[0]:
            best = (cost, float(lifetime), float(coefficients[0]), float(coefficients[1]))
    if best is None:
        raise BranchPreparationError("no admissible exponential decay lifetime")
    _, lifetime, intercept, coefficient = best
    at_peak = intercept + coefficient * np.exp(-target / lifetime)
    residual = y - (intercept + coefficient * np.exp(-tau / lifetime))
    sse = float(residual @ residual)
    variance = float(np.var(y))
    r_squared = 1.0 - sse / variance if variance > 0 else None
    return ReverseBaseline(
        BaselineModel.EXPONENTIAL, intercept, coefficient, None, lifetime, (float(tau[0]), float(tau[-1])),
        r_squared, float(np.sqrt(sse / max(len(tau) - 2, 1))), mad_sigma(residual), len(tau), float(at_peak),
    )


def split_traces(
    data: ElectrochemData, metadata: ExperimentMetadata, config: FcConfig
) -> tuple[tuple[ScanBranch, ...], FloatArray, tuple[QCFlag, ...], float | None]:
    """Split an acquisition into branches and report the iR gate once."""
    resistance, flags = ir_gate(metadata)
    branches = split_scan_branches(data, config.preprocess.scan)
    return branches, data.potential_v, flags, resistance


def refine_vertex(prepared: PreparedBranch, index: int, prominence: float, config: FcConfig) -> VertexFit:
    """Continuous peak top on the corrected signal, falling back to the discrete sample."""
    height = float(prepared.signed_signal[index])
    vertex, signal, r_squared, reason = local_extremum_refinement(
        prepared.progress_v, prepared.signed_signal, index, height, prominence,
        top_fraction=config.peaks.peak_top_fraction, radius_v=config.peaks.peak_fit_radius_v,
    )
    if vertex is None:
        return VertexFit(None, None, None, reason, index)
    return VertexFit(float(prepared.to_potential(vertex)), signal, r_squared, None, index)
