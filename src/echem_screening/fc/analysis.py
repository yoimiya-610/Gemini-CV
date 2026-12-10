"""Top-level Fc/Fc⁺ analysis for one formulation.

The pipeline is deliberately linear and inspectable:

1. Split every acquisition into scan branches and prepare them.
2. Detect candidate peaks on each branch.
3. Pair oxidation with reduction peaks and rank the pairs.
4. Collect concentration and scan-rate evidence for each ranked pair.
5. Score the pairs, decide a status and recommend the next experiment.

Each step records what it did, so a reviewer can retrace the decision.
"""

from dataclasses import dataclass, replace

import numpy as np

from ..io import ElectrochemData, ExperimentMetadata, InputReport
from ..io.models import MetadataConflictError
from ..preprocess import ScanDirection
from .blank import anomaly_flags, comparability, difference
from .concentration import concentration_evidence, pointwise_regression
from .config import FcConfig
from .decision import recommend
from .models import (
    BlankComparison, CandidateScore, ConcentrationEvidence, CyclePeak, EvidenceLevel, EvidenceState,
    FcDataset, FcMetadata, FcResult, FcStatus, FcTrace, PeakPair, PreparedBranch, QCFlag, ScanRateEvidence,
    ScoreBreakdown, Severity, UncertaintyBudget,
)
from .pairing import corrected_peak_potential, make_pairs, pairing_quality
from .peaks import detect_peaks
from .prepare import BranchPreparationError, prepare_branch, split_traces
from .reference import li_reference_midpoint
from .scanrate import scan_rate_evidence, scan_rate_score
from .scoring import overlap_fraction, score, signal_quality_score

GAS = 8.314462618
FARADAY = 96485.33212


@dataclass(frozen=True, slots=True)
class _Trace:
    """One evaluated acquisition: prepared branches and detected peaks per direction."""

    trace: FcTrace
    branches: dict[ScanDirection, PreparedBranch]
    peaks: dict[ScanDirection, tuple[CyclePeak, ...]]
    flags: tuple[QCFlag, ...]
    cycle: int | None
    resistance_ohm: float | None = None


def _as_dataset(data: FcDataset | ElectrochemData, fc: FcMetadata | None, config: FcConfig) -> FcDataset:
    if isinstance(data, FcDataset):
        return data
    if isinstance(data, ElectrochemData):
        formulation = "unspecified" if fc is None or fc.formulation_id is None else fc.formulation_id
        metadata = fc if fc is not None else FcMetadata(formulation_id=formulation)
        trace = FcTrace("in-memory", data, metadata)
        return FcDataset(formulation, (trace,), sample_id=metadata.sample_id)
    raise TypeError("analyze_fc_peaks requires FcDataset or ElectrochemData")


def _select_branches(branches, config: FcConfig) -> tuple[dict[ScanDirection, object], int | None]:
    """Pick one branch per direction, preferring a complete cycle."""
    best: dict[ScanDirection, object] = {}
    cycles = sorted({branch.cycle for branch in branches})
    requested = config.cycle_index
    ordered = [cycle for cycle in cycles if requested is None or cycle == requested]
    if config.prefer_second_cycle and requested is None:
        complete = [cycle for cycle in cycles if _complete(branches, cycle)]
        if len(complete) >= 2:
            ordered = [complete[1], complete[0], *ordered]
        elif complete:
            ordered = [complete[0], *ordered]
    seen = set()
    for cycle in ordered:
        if cycle in seen:
            continue
        seen.add(cycle)
        chosen = {}
        for branch in branches:
            if branch.cycle != cycle:
                continue
            chosen.setdefault(branch.direction, branch)
        for direction, branch in chosen.items():
            best.setdefault(direction, branch)
        if len(best) == 2:
            break
    cycle = next((branch.cycle for branch in best.values()), None)
    return best, cycle


def _complete(branches, cycle: int) -> bool:
    directions = {branch.direction for branch in branches if branch.cycle == cycle}
    return len(directions) == 2


def _evaluate(trace: FcTrace, metadata: ExperimentMetadata, config: FcConfig) -> _Trace:
    branches, potential, ir_flags, resistance = split_traces(trace.data, metadata, config)
    if not branches:
        raise BranchPreparationError("no scan branches with changing potential were found")
    selected, cycle = _select_branches(branches, config)
    prepared: dict[ScanDirection, PreparedBranch] = {}
    flags: list[QCFlag] = list(ir_flags)
    for direction, branch in selected.items():
        try:
            item = prepare_branch(branch, metadata, config, potential=potential)
        except BranchPreparationError as error:
            flags.append(QCFlag(
                f"BRANCH_UNUSABLE_{direction.value.upper()}",
                str(error), Severity.ERROR,
            ))
            continue
        prepared[direction] = item
        flags.extend(item.flags)
    if not prepared:
        # No branch survived preparation, so nothing can be analysed. That is a
        # setup or data problem, never a failed screen.
        detail = "; ".join(dict.fromkeys(flag.message for flag in flags)) or "no scan branch could be prepared"
        raise BranchPreparationError(detail)
    peaks: dict[ScanDirection, tuple[CyclePeak, ...]] = {}
    for direction, item in prepared.items():
        detected, peak_flags = detect_peaks(item, config, trace_id=trace.trace_id, role="spiked")
        peaks[direction] = detected
        flags.extend(peak_flags)
    return _Trace(trace, prepared, peaks, tuple(dict.fromkeys(flags)), cycle, resistance)


def _temperature(trace: FcTrace, config: FcConfig) -> tuple[float, QCFlag | None]:
    value = trace.fc.temperature_k
    if value is not None:
        return value, None
    return config.default_temperature_k, QCFlag(
        "FC_TEMPERATURE_ASSUMED",
        f"No temperature was supplied; {config.default_temperature_k:.2f} K is used for reference features.",
        Severity.INFO, config.default_temperature_k, "K",
    )


def _match_pairs_across(
    reference: PeakPair, traces: tuple[_Trace, ...], tolerance_v: float, scan_rate_v_s: float | None
) -> dict[float, tuple[CyclePeak, CyclePeak] | None]:
    """Find the same pair in every comparable acquisition, by potential and direction.

    Only traces measured at the same scan rate are matched. Mixing scan rates
    into one concentration regression would make a perfectly linear
    concentration response look curved, because the peak current also scales
    with the square root of scan rate.
    """
    matched: dict[float, tuple[CyclePeak, CyclePeak] | None] = {}
    for item in traces:
        level = item.trace.fc.fc_concentration_mm
        if level is None:
            continue
        if scan_rate_v_s is not None and item.trace.metadata.scan_rate_v_s != scan_rate_v_s:
            continue
        anodic = _nearest(item.peaks.get(ScanDirection.OXIDATION, ()), reference.anodic, tolerance_v)
        cathodic = _nearest(item.peaks.get(ScanDirection.REDUCTION, ()), reference.cathodic, tolerance_v)
        matched[level] = None if anodic is None or cathodic is None else (anodic, cathodic)
    return matched


def _nearest(peaks: tuple[CyclePeak, ...], reference: CyclePeak, tolerance_v: float) -> CyclePeak | None:
    candidates = [peak for peak in peaks if abs(peak.potential_v - reference.potential_v) <= tolerance_v]
    if not candidates:
        return None
    return min(candidates, key=lambda peak: abs(peak.potential_v - reference.potential_v))


def _concentration_for(
    reference: PeakPair, matched, config: FcConfig, direction: ScanDirection
) -> ConcentrationEvidence:
    levels = []
    currents = []
    for level, pair in sorted(matched.items()):
        if pair is None:
            continue
        peak = pair[0] if direction is ScanDirection.OXIDATION else pair[1]
        levels.append(level)
        currents.append(abs(peak.corrected_current))
    return concentration_evidence(tuple(levels), tuple(currents), direction=direction, config=config)


def _scan_rate_for(
    reference: PeakPair, traces: tuple[_Trace, ...], config: FcConfig, direction: ScanDirection,
    concentration: float | None,
) -> ScanRateEvidence:
    """Collect the scan-rate series for the concentration that actually has one.

    The primary acquisition is the most concentrated spiked trace, but the
    scan-rate series is often measured at a single, lower dose. Rather than
    report "insufficient" because the primary trace has one rate, the series is
    taken from the concentration that carries the most rates, and the primary
    concentration is preferred whenever it has at least two.
    """
    def series(level: float) -> tuple[list[float], list[float]]:
        rates: list[float] = []
        currents: list[float] = []
        for item in traces:
            if item.trace.fc.fc_concentration_mm != level:
                continue
            rate = item.trace.metadata.scan_rate_v_s
            if rate is None:
                continue
            peak = _nearest(
                item.peaks.get(direction, ()),
                reference.anodic if direction is ScanDirection.OXIDATION else reference.cathodic,
                config.pairing.match_tolerance_v,
            )
            if peak is None:
                continue
            rates.append(rate)
            currents.append(abs(peak.corrected_current))
        return rates, currents

    candidates = [value for value in traces if value.trace.fc.fc_concentration_mm not in (None,)]
    available = sorted({item.trace.fc.fc_concentration_mm for item in candidates})
    preferred = concentration if concentration in available else None
    ordered = [preferred, *[value for value in available if value != preferred]] if preferred is not None else available
    best = ((), ())
    for level in ordered:
        rates, currents = series(level)
        if len(rates) >= 2:
            return scan_rate_evidence(tuple(rates), tuple(currents), config)
        if len(rates) > len(best[0]):
            best = (tuple(rates), tuple(currents))
    return scan_rate_evidence(*best, config)


def _uncertainty(
    pair: PeakPair, traces: tuple[_Trace, ...], config: FcConfig,
    primary: _Trace,
) -> UncertaintyBudget:
    sensitivities = [value for value in (
        pair.anodic.position_sensitivity_v, pair.cathodic.position_sensitivity_v,
    ) if value is not None]
    window = max(sensitivities, default=None)
    sampling = None
    for direction in ScanDirection:
        item = primary.branches.get(direction)
        if item is not None and len(item.potential_v) > 1:
            step = float(np.median(np.abs(np.diff(np.sort(item.potential_v)))))
            sampling = step if sampling is None else max(sampling, step)
    replicate = None
    same = [
        item for item in traces
        if item.trace.fc.fc_concentration_mm == primary.trace.fc.fc_concentration_mm
        and item.trace.metadata.scan_rate_v_s == primary.trace.metadata.scan_rate_v_s
        and item.trace.trace_id != primary.trace.trace_id
    ]
    if same:
        mids = []
        for item in same:
            peak_a = _nearest(item.peaks.get(ScanDirection.OXIDATION, ()), pair.anodic,
                              config.pairing.match_tolerance_v)
            peak_c = _nearest(item.peaks.get(ScanDirection.REDUCTION, ()), pair.cathodic,
                              config.pairing.match_tolerance_v)
            if peak_a is not None and peak_c is not None:
                mids.append((peak_a.potential_v + peak_c.potential_v) / 2.0)
        if len(mids) >= 1:
            replicate = float(np.ptp(np.append(mids, pair.midpoint_raw_v)))
    unquantified = ["aesw_boundary_uncertainty"]
    if window is None:
        unquantified.append("peak_window_sensitivity")
    if replicate is None:
        unquantified.append("independent_replicate")
    status = "partial" if any(value is not None for value in (window, sampling, replicate)) else "unavailable"
    return UncertaintyBudget(
        fc_midpoint_v=window,
        peak_window_sensitivity_v=window,
        sampling_resolution_v=sampling,
        replicate_span_v=replicate,
        unquantified_sources=tuple(unquantified),
        status=status,
    )


def _structural_error(pair: PeakPair) -> bool:
    """A pair that violates a rule no score may override."""
    return any(flag.severity is Severity.ERROR for flag in pair.flags)


def _status(
    pair: PeakPair | None, breakdown: ScoreBreakdown | None, ambiguous: bool, config: FcConfig
) -> FcStatus:
    if pair is None or breakdown is None:
        return FcStatus.FAIL
    if ambiguous:
        return FcStatus.AMBIGUOUS
    value = breakdown.score
    if value + 1e-12 >= config.scoring.pass_threshold and pair.evidence_level >= EvidenceLevel.CONCENTRATION_SERIES:
        return FcStatus.PASS
    if value + 1e-12 >= config.scoring.provisional_threshold:
        return FcStatus.PROVISIONAL
    return FcStatus.FAIL


def _ambiguity(ranked: tuple[tuple[PeakPair, ScoreBreakdown, ConcentrationEvidence, ConcentrationEvidence], ...],
               config: FcConfig) -> bool:
    if len(ranked) < 2:
        return False
    top_pair, top_score, top_ox, top_red = ranked[0]
    for pair, breakdown, ox, red in ranked[1:]:
        if any(flag.severity is Severity.ERROR for flag in pair.flags):
            continue
        gap = top_score.score - breakdown.score
        if gap >= config.scoring.ambiguity_margin:
            continue
        distinguishes = (
            (top_ox.state is EvidenceState.SUPPORTED and ox.state is EvidenceState.CONTRADICTED)
            or (top_red.state is EvidenceState.SUPPORTED and red.state is EvidenceState.CONTRADICTED)
        )
        if distinguishes:
            continue
        return True
    return False


def analyze_fc_peaks(
    data: "FcDataset | ElectrochemData",
    config: FcConfig = FcConfig(),
    *,
    fc_metadata: FcMetadata | None = None,
) -> FcResult:
    """Analyse one formulation and return an explainable Fc result."""
    if not isinstance(config, FcConfig):
        raise TypeError("config must be FcConfig")
    dataset = _as_dataset(data, fc_metadata, config)
    warnings: list[QCFlag] = []
    reports: list[InputReport] = []

    primary_trace = _select_primary(dataset, config)
    if primary_trace is None:
        return _failed(dataset, config, "no trace carries a positive Fc concentration", warnings,
                       FcStatus.DATA_ERROR)

    metadata = primary_trace.metadata.with_defaults(config.metadata)
    try:
        primary = _evaluate(primary_trace, metadata, config)
    except BranchPreparationError as error:
        return _failed(dataset, config, str(error), [QCFlag("INVALID_DATA", str(error), Severity.ERROR)],
                       FcStatus.DATA_ERROR)
    except MetadataConflictError as error:
        return _failed(dataset, config, str(error), [QCFlag("INVALID_METADATA", str(error), Severity.ERROR)],
                       FcStatus.DATA_ERROR)
    temperature, temperature_flag = _temperature(primary_trace, config)
    if temperature_flag is not None:
        warnings.append(temperature_flag)
    warnings.extend(primary.flags)

    if metadata.reference_electrode is None:
        warnings.append(QCFlag(
            "REFERENCE_UNSPECIFIED",
            "The acquisition does not identify a potential reference, so no calibration can be published.",
            Severity.ERROR,
        ))

    evaluated: list[_Trace] = [primary]
    for trace in dataset.traces:
        if trace.trace_id == primary_trace.trace_id:
            continue
        try:
            evaluated.append(_evaluate(trace, trace.metadata.with_defaults(config.metadata), config))
        except BranchPreparationError as error:
            warnings.append(QCFlag(
                f"TRACE_UNUSABLE:{trace.trace_id}", str(error), Severity.WARNING,
            ))
    traces = tuple(evaluated)

    level = dataset.evidence_level()
    if level is EvidenceLevel.SINGLE_CURVE:
        warnings.append(QCFlag(
            "LEVEL0_ATTRIBUTION_LIMITED",
            "Only one acquisition without a blank or concentration series is available; "
            "peak shape and separation cannot establish chemical identity.",
            Severity.WARNING,
        ))
    anodic = primary.peaks.get(ScanDirection.OXIDATION, ())
    cathodic = primary.peaks.get(ScanDirection.REDUCTION, ())
    pairs, pair_flags = make_pairs(
        anodic, cathodic, level=level, resistance_ohm=primary.resistance_ohm,
        temperature_k=temperature, config=config,
    )
    warnings.extend(pair_flags)

    blank_trace = dataset.blank_trace
    blank_comparison, difference_result = _blank_evidence(primary, dataset, traces, config, warnings)

    primary_rate = primary_trace.metadata.scan_rate_v_s
    primary_concentration = primary_trace.fc.fc_concentration_mm
    drift_spike = any(flag.code == "BLANK_BACKGROUND_SHIFT" for flag in warnings)
    drift_reference = any(flag.code in {"REFERENCE_DRIFT", "QRE_DRIFT_RISK"} for flag in warnings)

    def evaluate_pair(pair: PeakPair, gap_v: float | None):
        matched = _match_pairs_across(pair, traces, config.pairing.match_tolerance_v, primary_rate)
        ox = _concentration_for(pair, matched, config, ScanDirection.OXIDATION)
        red = _concentration_for(pair, matched, config, ScanDirection.REDUCTION)
        rate = _scan_rate_for(pair, traces, config, ScanDirection.OXIDATION, primary_concentration)
        rate_red = _scan_rate_for(pair, traces, config, ScanDirection.REDUCTION, primary_concentration)
        pair_quality, pair_reason = pairing_quality(pair, config)
        snr_values = [value for value in (pair.anodic.snr, pair.cathodic.snr) if value is not None]
        quality = signal_quality_score(
            min(snr_values) if snr_values else None,
            pair.anodic.symmetry, pair.anodic.overlap or pair.cathodic.overlap, config,
        )
        breakdown = score(
            concentration=_concentration_state(ox, red, config),
            blank=_blank_state(blank_comparison, difference_result, pair, config),
            pairing=(EvidenceState.SUPPORTED, pair_quality, pair_reason),
            signal_quality=(EvidenceState.SUPPORTED, quality, None),
            repeatability=_repeat_state(pair, traces, config, primary_concentration, primary_rate),
            scan_rate=_scan_rate_state(rate, rate_red, config),
            level=level,
            config=config,
            gap_v=gap_v,
            overlap=overlap_fraction((pair.anodic, pair.cathodic), config),
            quality=quality,
            spike_drift=drift_spike,
            reference_drift=drift_reference,
        )
        return breakdown, ox, red, rate, rate_red

    ranked = []
    for pair in pairs:
        breakdown, ox, red, rate, rate_red = evaluate_pair(pair, None)
        ranked.append([pair, breakdown, ox, red, rate, rate_red])

    if not ranked:
        return _failed(dataset, config, "no oxidation/reduction pair is compatible", warnings)

    # A pair that breaks a structural rule — a nonpositive separation, mixed
    # polarity — cannot be the answer, whatever its score. It is kept in the
    # report so the reviewer can see it was considered and why it lost.
    viable = [item for item in ranked if not _structural_error(item[0])]
    rejected = [item for item in ranked if _structural_error(item[0])]
    if not viable:
        return _failed(
            dataset, config,
            "every candidate pair has a nonpositive separation or inconsistent polarity", warnings,
        )
    ranked = viable

    # Re-score with the realised gap: competition only exists once the
    # alternatives are known, so the first pass cannot apply that deduction.
    ranked.sort(key=lambda item: item[1].score, reverse=True)
    if len(ranked) > 1:
        gap = ranked[0][1].score - ranked[1][1].score
        breakdown, ox, red, rate, rate_red = evaluate_pair(ranked[0][0], gap)
        ranked[0] = [ranked[0][0], breakdown, ox, red, rate, rate_red]
        ranked.sort(key=lambda item: item[1].score, reverse=True)

    ambiguous = _ambiguity(tuple((item[0], item[1], item[2], item[3]) for item in ranked), config)
    best_pair, best_score, best_ox, best_red, best_rate, best_rate_red = ranked[0]
    status = _status(best_pair, best_score, ambiguous, config)
    ranked = ranked + sorted(rejected, key=lambda item: item[1].score, reverse=True)

    uncertainty = _uncertainty(best_pair, traces, config, primary)
    released = status is FcStatus.PASS
    e_half = best_pair.midpoint_corrected_v if best_pair.midpoint_corrected_v is not None else best_pair.midpoint_raw_v
    # The lithium-referenced value is published only with the midpoint it belongs
    # to, so a withheld midpoint never leaves a bare conversion behind.
    lithium = li_reference_midpoint(
        e_half if released else None, metadata.reference_electrode, dataset.reference_calibration, config,
    )
    warnings.extend(lithium.flags)
    if lithium.uncertainty_v is not None:
        uncertainty = replace(uncertainty, reference_calibration_v=lithium.uncertainty_v, status="partial")
    minimum_snr = min((value for value in (best_pair.anodic.snr, best_pair.cathodic.snr) if value is not None),
                      default=None)
    action = recommend(
        status=status, level=level, config=config,
        has_blank=blank_trace is not None,
        has_concentration_series=len(dataset.concentrations_mm) >= 2,
        has_scan_rate_series=len(dataset.scan_rates_v_s) >= 2,
        ambiguous=ambiguous,
        large_separation=best_pair.delta_ep_v > config.pairing.warning_high_v,
        low_snr=minimum_snr is not None and minimum_snr < 5.0,
        overlap=best_pair.anodic.overlap or best_pair.cathodic.overlap,
        drift=any(flag.code in {"BLANK_BACKGROUND_SHIFT", "REFERENCE_DRIFT"} for flag in warnings),
    )

    pointwise = None
    if len([item for item in traces if item.trace.fc.fc_concentration_mm not in (None, 0.0)]) >= 2:
        levels = []
        for item in traces:
            concentration = item.trace.fc.fc_concentration_mm
            branch = item.branches.get(ScanDirection.OXIDATION)
            if concentration is None or branch is None:
                continue
            levels.append((concentration, branch))
        pointwise = pointwise_regression(tuple(levels), config, direction=ScanDirection.OXIDATION)

    return FcResult(
        sample_id=dataset.sample_id or "",
        formulation_id=dataset.formulation_id,
        status=status,
        evidence_level=level,
        confidence_score=best_score.score,
        warnings=tuple(dict.fromkeys(flag.message for flag in warnings)),
        flags=tuple(dict.fromkeys(warnings)),
        recommended_action=action,
        reference_electrode=metadata.reference_electrode,
        analysis_config=config,
        e_pa_raw_v=best_pair.anodic.potential_v,
        e_pc_raw_v=best_pair.cathodic.potential_v,
        e_pa_corr_v=corrected_peak_potential(best_pair.anodic, primary.resistance_ohm),
        e_pc_corr_v=corrected_peak_potential(best_pair.cathodic, primary.resistance_ohm),
        e_pa_v=best_pair.anodic.potential_v,
        e_pc_v=best_pair.cathodic.potential_v,
        e_mid_candidate_v=best_pair.midpoint_candidate_v,
        e_half_v=e_half if released else None,
        delta_ep_raw_v=best_pair.delta_ep_raw_v,
        delta_ep_corr_v=best_pair.delta_ep_corr_v,
        delta_ep_v=best_pair.delta_ep_v,
        current_ratio=best_pair.current_ratio,
        i_pa=best_pair.anodic.corrected_current,
        i_pc=best_pair.cathodic.corrected_current,
        peak_half_width_v=(best_pair.anodic.half_width_v, best_pair.cathodic.half_width_v),
        uncertainty=uncertainty,
        score_breakdown=best_score,
        candidate_scores=tuple(
            CandidateScore(rank, item[0], item[1]) for rank, item in enumerate(ranked, start=1)
        ),
        top_candidates=tuple(item[0] for item in ranked[:3]),
        all_candidates=tuple(item[0] for item in ranked),
        concentration_fit_results=(best_ox, best_red),
        pointwise_response=pointwise,
        scan_rate_fit_results=(best_rate, best_rate_red),
        blank_comparison=blank_comparison,
        difference=difference_result,
        native_peaks=tuple(peak for direction in primary.peaks.values() for peak in direction),
        prepared=tuple(primary.branches.values()),
        diagnostics={"ranked": [(item[0].pair_id, item[1].score) for item in ranked]},
        reference_calibration=dataset.reference_calibration,
        e_li_vs_fc_v=lithium.value_v,
        li_referenced_calibration_uncertainty_v=lithium.uncertainty_v,
    )


def _select_primary(dataset: FcDataset, config: FcConfig) -> FcTrace | None:
    if dataset.primary_trace_id is not None:
        return next(item for item in dataset.traces if item.trace_id == dataset.primary_trace_id)
    spiked = [item for item in dataset.spiked_traces if item.fc.fc_concentration_mm is not None]
    if not spiked:
        return None
    return max(spiked, key=lambda item: (item.fc.fc_concentration_mm or 0.0))


def _blank_evidence(
    primary: _Trace, dataset: FcDataset, traces: tuple[_Trace, ...], config: FcConfig,
    warnings: list[QCFlag],
) -> tuple[BlankComparison | None, None]:
    """Compare the spiked acquisition with the blank of the same formulation."""
    blank_trace = dataset.blank_trace
    if blank_trace is None:
        return None, None
    blank_item = next((item for item in traces if item.trace.trace_id == blank_trace.trace_id), None)
    if blank_item is None:
        return None, None
    direction = ScanDirection.OXIDATION
    a = primary.branches.get(direction)
    b = blank_item.branches.get(direction)
    if a is None or b is None:
        return None, None
    comparison = comparability(
        a, b, primary.trace.fc, blank_trace.fc, primary.trace.trace_id, blank_trace.trace_id, config,
        spiked_drift_bound_v=primary.trace.reference_drift_bound_v,
        blank_drift_bound_v=blank_trace.reference_drift_bound_v,
    )
    warnings.extend(comparison.flags)
    spiked_map = {key: value for key, value in primary.branches.items()}
    blank_map = {key: value for key, value in blank_item.branches.items()}
    result = difference(spiked_map, blank_map, comparison, config)
    warnings.extend(result.flags)
    warnings.extend(anomaly_flags(spiked_map, blank_map, result, config))
    return comparison, result


def _concentration_state(
    ox: ConcentrationEvidence, red: ConcentrationEvidence, config: FcConfig
) -> tuple[EvidenceState, float | None, str | None]:
    states = {ox.state, red.state}
    if not states & {EvidenceState.SUPPORTED, EvidenceState.CONTRADICTED}:
        return EvidenceState.NOT_PROVIDED, None, ox.reason or red.reason
    if EvidenceState.CONTRADICTED in states:
        return EvidenceState.CONTRADICTED, 0.0, ox.reason or red.reason
    scores = [evidence_score(item) for item in (ox, red)]
    return EvidenceState.SUPPORTED, float(np.mean(scores)), None


def evidence_score(evidence: ConcentrationEvidence) -> float:
    if evidence.r_squared is None:
        return 0.0
    return float(np.clip(evidence.r_squared, 0.0, 1.0))


def _blank_state(
    comparison: BlankComparison | None, result, pair: PeakPair, config: FcConfig
) -> tuple[EvidenceState, float | None, str | None]:
    if comparison is None:
        return EvidenceState.NOT_PROVIDED, None, "no blank acquisition"
    if not comparison.comparable:
        return EvidenceState.UNUSABLE, None, "; ".join(comparison.reasons)
    if result is None:
        return EvidenceState.UNUSABLE, None, "the difference could not be computed"
    matched = False
    for values, potentials in ((result.oxidation, result.potential_oxidation_v),
                               (result.reduction, result.potential_reduction_v)):
        if values is None or potentials is None:
            continue
        target = pair.anodic.potential_v if values is result.oxidation else pair.cathodic.potential_v
        nearest = float(potentials[int(np.argmin(np.abs(potentials - target)))])
        if abs(nearest - target) <= config.pairing.match_tolerance_v and float(np.max(values)) > 0:
            matched = True
    if matched:
        return EvidenceState.SUPPORTED, 1.0, None
    return EvidenceState.CONTRADICTED, 0.0, "the difference shows no feature at the candidate potential"


def _repeat_state(
    pair: PeakPair, traces: tuple[_Trace, ...], config: FcConfig, concentration: float | None,
    scan_rate_v_s: float | None,
) -> tuple[EvidenceState, float | None, str | None]:
    """Cycle-to-cycle or replicate stability of the pair midpoint.

    Only acquisitions at the same concentration and scan rate are comparable;
    mixing conditions would report a concentration or rate effect as
    irreproducibility.
    """
    midpoints = []
    for item in traces:
        if concentration is not None and item.trace.fc.fc_concentration_mm != concentration:
            continue
        if scan_rate_v_s is not None and item.trace.metadata.scan_rate_v_s != scan_rate_v_s:
            continue
        peak_a = _nearest(item.peaks.get(ScanDirection.OXIDATION, ()), pair.anodic,
                          config.pairing.match_tolerance_v)
        peak_c = _nearest(item.peaks.get(ScanDirection.REDUCTION, ()), pair.cathodic,
                          config.pairing.match_tolerance_v)
        if peak_a is not None and peak_c is not None:
            midpoints.append((peak_a.potential_v + peak_c.potential_v) / 2.0)
    if len(midpoints) < 2:
        return EvidenceState.NOT_PROVIDED, None, "no comparable repeated or cyclic measurement"
    span = float(np.ptp(midpoints))
    target = config.pairing.midpoint_stability_target_v
    value = float(np.exp(-0.5 * (span / max(target, 1e-12)) ** 2))
    return EvidenceState.SUPPORTED, value, None


def _scan_rate_state(
    ox: ScanRateEvidence, red: ScanRateEvidence, config: FcConfig
) -> tuple[EvidenceState, float | None, str | None]:
    states = {ox.state, red.state}
    if not states & {EvidenceState.SUPPORTED, EvidenceState.CONTRADICTED}:
        return EvidenceState.NOT_PROVIDED, None, ox.reason or red.reason
    if EvidenceState.CONTRADICTED in states:
        return EvidenceState.CONTRADICTED, 0.0, ox.reason or red.reason
    return EvidenceState.SUPPORTED, float(np.mean((scan_rate_score(ox, config), scan_rate_score(red, config)))), None


def _failed(
    dataset: FcDataset, config: FcConfig, reason: str, warnings: list[QCFlag],
    status: FcStatus = FcStatus.FAIL,
) -> FcResult:
    flags = tuple(dict.fromkeys(warnings)) if warnings else (
        QCFlag("FC_ANALYSIS_ABORTED", reason, Severity.ERROR),
    )
    return FcResult(
        sample_id=dataset.sample_id or "",
        formulation_id=dataset.formulation_id,
        status=status,
        evidence_level=dataset.evidence_level(),
        confidence_score=None,
        warnings=tuple(flag.message for flag in flags),
        flags=flags,
        recommended_action=None,
        reference_electrode=None,
        analysis_config=config,
    )
