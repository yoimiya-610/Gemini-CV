"""Candidate peak detection and continuous peak-top extraction.

The detector is `scipy.signal.find_peaks`, used on the signed background-
corrected signal so oxidation and reduction share one convention: a peak is a
positive excursion of `s * (I - background)`.

A discrete sample index is never reported as the final peak potential. Every
candidate carries a quadratic-refined vertex plus the fit residual, and the
discrete value is kept alongside so the refinement can be audited.
"""

import warnings

import numpy as np
from scipy.signal import find_peaks, peak_prominences

from ..io.models import FloatArray, IndexArray
from ..preprocess import ScanDirection
from .config import FcConfig
from .models import CyclePeak, PreparedBranch, QCFlag, Severity
from .numerics import local_extremum_refinement, relative_area
from .prepare import refine_vertex


def detection_prominence(prepared: PreparedBranch, config: FcConfig) -> float:
    """Absolute prominence floor combining the configured and noise-relative terms."""
    settings = config.peaks
    return max(
        settings.minimum_absolute_prominence,
        settings.minimum_noise_multiplier * prepared.noise_sigma,
    )


def _absolute_current(signal: float, metadata, mode) -> float:
    """Convert a mode-dependent signal value to amperes.

    Ohmic drop is a physical current times a resistance, so it must be built
    from amperes and never from a normalised density.
    """
    if mode.value == "current_density":
        area = metadata.electrode_area_cm2
        return signal * area / 1_000.0 if area is not None else float("nan")
    return signal / 1_000.0


def _prominence_table(prepared: PreparedBranch, indices: IndexArray) -> dict:
    """Prominences and bases for the candidate indices.

    `peak_prominences` warns when a candidate has zero prominence, which happens
    for a peak exactly at a signal maximum. The value is still well defined, so
    that one warning is dropped and the entry is removed by the caller's
    threshold rather than by raising. SciPy keeps the warning class private, so
    it is matched by name and every other warning is re-issued untouched.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prominences, left, right = peak_prominences(prepared.signed_signal, indices)
    for item in caught:
        if item.category.__name__ != "PeakPropertyWarning":
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    return {"prominences": np.asarray(prominences), "left_bases": np.asarray(left), "right_bases": np.asarray(right)}


def _potential_widths(prepared: PreparedBranch, properties: dict) -> FloatArray:
    x = prepared.potential_v
    sample = np.arange(len(x))
    left = np.interp(properties["left_bases"], sample, x)
    right = np.interp(properties["right_bases"], sample, x)
    return np.abs(right - left)


def _detrended_proposals(
    prepared: PreparedBranch, prominence: float, existing: tuple[int, ...], config: FcConfig
) -> tuple[int, ...]:
    """Propose peaks hidden on a sloping background via a symmetric local chord."""
    settings = config.peaks
    x = prepared.progress_v
    y = prepared.signed_signal
    radius = settings.detrended_window_v / 2
    inside = (x >= x[0] + radius) & (x <= x[-1] - radius)
    indices = np.flatnonzero(inside)
    if indices.size < 3:
        return ()
    coordinate = x[indices]
    chord = (np.interp(coordinate - radius, x, y) + np.interp(coordinate + radius, x, y)) / 2
    local, _ = find_peaks(y[indices] - chord, prominence=prominence * settings.detrended_prominence_multiplier)
    proposals = []
    for position in local:
        absolute = int(indices[position])
        if coordinate[position] - coordinate[0] < settings.minimum_width_v:
            continue
        if coordinate[-1] - coordinate[position] < settings.minimum_width_v:
            continue
        if any(abs(x[absolute] - x[other]) <= settings.merge_tolerance_v for other in existing):
            continue
        proposals.append(absolute)
    return tuple(proposals)


def _half_width(prepared: PreparedBranch, index: int, height: float) -> float | None:
    """Distance from the rising half-height crossing to the peak maximum."""
    if height <= 0:
        return None
    x = prepared.progress_v
    y = prepared.signed_signal
    target = 0.5 * height
    left = index
    while left > 0 and y[left - 1] >= target:
        left -= 1
    if left == 0:
        return None
    span = y[left - 1] - y[left]
    if span == 0:
        return None
    crossing = x[left - 1] + (y[left - 1] - target) / span * (x[left] - x[left - 1])
    width = abs(x[index] - crossing)
    return float(width) if width > 0 else None


def _symmetry(prepared: PreparedBranch, index: int, height: float) -> float | None:
    """Ratio of falling to rising half-width; near one for a symmetric peak."""
    if height <= 0:
        return None
    x = prepared.progress_v
    y = prepared.signed_signal
    target = 0.5 * height
    left = index
    while left > 0 and y[left - 1] >= target:
        left -= 1
    right = index
    while right < len(x) - 1 and y[right + 1] >= target:
        right += 1
    if left == 0 or right == len(x) - 1 or left == index or right == index:
        return None
    rising = abs(x[index] - x[left])
    if rising <= 0:
        return None
    return float(abs(x[right] - x[index]) / rising)


def _position_sensitivity(
    prepared: PreparedBranch, index: int, prominence: float, config: FcConfig
) -> tuple[float | None, tuple[QCFlag, ...]]:
    """Largest shift of the vertex when the near-top fit window is rescaled."""
    settings = config.peaks
    height = float(prepared.signed_signal[index])
    reference, _, _, reason = local_extremum_refinement(
        prepared.progress_v, prepared.signed_signal, index, height, prominence,
        top_fraction=settings.peak_top_fraction, radius_v=settings.peak_fit_radius_v,
    )
    if reference is None or reason is not None:
        return None, ()
    shifts = []
    for factor in settings.fit_window_factors:
        alternative, _, _, alt_reason = local_extremum_refinement(
            prepared.progress_v, prepared.signed_signal, index, height, prominence,
            top_fraction=settings.peak_top_fraction, radius_v=settings.peak_fit_radius_v * factor,
        )
        if alternative is not None and alt_reason is None:
            shifts.append(abs(alternative - reference))
    if not shifts:
        return None, ()
    sensitivity = float(max(shifts))
    if sensitivity > settings.maximum_position_sensitivity_v:
        return sensitivity, (QCFlag(
            "PEAK_FIT_WINDOW_SENSITIVE",
            f"Peak location moves by {sensitivity * 1e3:.2f} mV when the near-top fit width changes.",
            Severity.WARNING, sensitivity, "V",
        ),)
    return sensitivity, ()


def _overlap(prepared: PreparedBranch, index: int, peers: tuple[int, ...], config: FcConfig) -> bool:
    """Flag a candidate whose support interval is shared with a neighbour."""
    settings = config.peaks
    x = prepared.progress_v
    y = prepared.signed_signal
    for other in peers:
        if other == index:
            continue
        spacing = abs(x[other] - x[index])
        if spacing > settings.overlap_width_fraction * settings.peak_fit_radius_v * 2:
            continue
        left, right = sorted((other, index))
        dip = min(y[left], y[right]) - float(np.min(y[left:right + 1]))
        if dip < settings.overlap_width_fraction * settings.minimum_absolute_prominence:
            return True
    return False


def _build_peak(
    prepared: PreparedBranch,
    index: int,
    prominence: float,
    width_v: float,
    role: str,
    trace_id: str,
    overlap: bool,
    config: FcConfig,
) -> tuple[CyclePeak, tuple[QCFlag, ...]]:
    flags: list[QCFlag] = []
    height = float(prepared.signed_signal[index])
    vertex = refine_vertex(prepared, index, prominence, config)
    sensitivity, sensitivity_flags = _position_sensitivity(prepared, index, prominence, config)
    flags.extend(sensitivity_flags)
    if vertex.potential_v is None:
        flags.append(QCFlag(
            "PEAK_REFINEMENT_FAILED",
            vertex.reason or "Continuous peak position is unsupported; the discrete sample is reported.",
        ))
    noise = prepared.noise_sigma
    snr = None if noise <= 0 else float(height / noise)
    reverse = prepared.reverse_baseline
    if prepared.direction is ScanDirection.REDUCTION:
        if reverse is None:
            flags.append(QCFlag(
                "REVERSE_BASELINE_UNAVAILABLE",
                "No diffusion-tail baseline could be fitted; the reverse peak current is uncorrected.",
            ))
        else:
            if reverse.r_squared is not None and reverse.r_squared < config.baseline.cottrell_minimum_r_squared:
                flags.append(QCFlag(
                    "REVERSE_BASELINE_POOR",
                    f"Diffusion-tail fit explains only R²={reverse.r_squared:.3f} of the switched current.",
                ))
            if "BASELINE_MODEL_SENSITIVE" in reverse.alternatives:
                flags.append(QCFlag(
                    "BASELINE_MODEL_SENSITIVE",
                    "Cottrell and exponential tails differ materially at the peak potential.",
                ))
    if overlap:
        flags.append(QCFlag("PEAK_OVERLAP", "Neighbouring candidates share the apparent peak interval."))
    discrete = float(prepared.to_potential(prepared.progress_v[index]))
    refined = discrete if vertex.potential_v is None else float(vertex.potential_v)
    half = _half_width(prepared, index, height)
    return CyclePeak(
        peak_id=f"{trace_id or prepared.raw.direction.value}@{int(prepared.original_indices[index])}",
        trace_id=trace_id,
        cycle=prepared.raw.cycle,
        branch_index=prepared.raw.branch_index,
        direction=prepared.direction,
        curve_role=role,
        potential_v=refined,
        raw_potential_v=discrete,
        discrete_potential_v=discrete,
        source_index=int(prepared.original_indices[index]),
        raw_current=float(prepared.signal[index]),
        corrected_current=float(height),
        corrected_signal=float(height),
        corrected_current_a=_absolute_current(height, prepared.metadata, prepared.mode),
        prominence=prominence,
        width_v=max(width_v, config.peaks.minimum_width_v * 0.5),
        half_width_v=half,
        half_potential_offset_v=half,
        area=relative_area(prepared.progress_v, prepared.signed_signal),
        signal_unit=prepared.signal_unit,
        charge_unit="mC/cm²" if prepared.mode.value == "current_density" else "mC",
        snr=snr,
        symmetry=_symmetry(prepared, index, height),
        overlap=overlap,
        vertex=vertex,
        position_sensitivity_v=sensitivity,
        baseline=prepared.background,
        reverse_baseline=reverse,
        qc_flags=tuple(flags),
    ), tuple(flags)


def detect_peaks(
    prepared: PreparedBranch,
    config: FcConfig,
    *,
    trace_id: str = "",
    role: str = "spiked",
) -> tuple[tuple[CyclePeak, ...], tuple[QCFlag, ...]]:
    """Return every candidate peak with continuous vertices and audit fields."""
    prominence = detection_prominence(prepared, config)
    indices, _ = find_peaks(prepared.signed_signal, prominence=prominence)
    detected = tuple(int(item) for item in indices)
    for proposal in _detrended_proposals(prepared, prominence, detected, config):
        detected = (*detected, proposal)
    ordered = tuple(sorted(set(detected)))
    if not ordered:
        return (), ()
    table = _prominence_table(prepared, np.asarray(ordered, dtype=np.intp))
    keep = [position for position, value in enumerate(table["prominences"]) if value >= prominence]
    if not keep:
        return (), ()
    selected = tuple(ordered[position] for position in keep)
    table = {
        "prominences": table["prominences"][keep],
        "left_bases": table["left_bases"][keep],
        "right_bases": table["right_bases"][keep],
    }
    widths = _potential_widths(prepared, table)
    peaks = []
    flags: list[QCFlag] = []
    for position, index in enumerate(selected):
        peak, peak_flags = _build_peak(
            prepared, index, float(table["prominences"][position]), float(widths[position]),
            role, trace_id, _overlap(prepared, index, selected, config), config,
        )
        peaks.append(peak)
        flags.extend(peak_flags)
    return tuple(peaks), tuple(flags)
