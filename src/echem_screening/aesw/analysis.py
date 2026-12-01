"""In-memory AESW orchestration, with independently traceable directional bounds."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from ..io import ElectrochemData, ExperimentMetadata
from ..preprocess import ScanBranch, ScanDirection, split_scan_branches
from .config import AESWConfig, CurrentMode
from .cycles import compare_cycles, make_cycle
from .events import classify_events
from .models import (
    AESWResult, Boundary, BranchResult, Method, MethodResult, MethodStatus, PotentialLimit, PreparedBranch,
    ReactionClass, ReactionEvent, SensitivityResult, StabilityWindow, Status,
)
from .onset import detect_derivative, detect_tangent, detect_threshold
from .preprocess import BranchPreparationError, prepare_branch
from .quality import aggregate_status, method_agreement, recommended_action, score_acquisition, score_quality


def _unavailable(reason: str) -> dict[Method, MethodResult]:
    return {method: MethodResult(method, MethodStatus.UNAVAILABLE, reason=reason) for method in Method}


def _global_methods(branch: PreparedBranch, config: AESWConfig) -> dict[Method, MethodResult]:
    return {Method.THRESHOLD: detect_threshold(branch, config), Method.DERIVATIVE: detect_derivative(branch, config),
            Method.TANGENT: detect_tangent(branch, config)}


def _event_methods(
    branch: PreparedBranch, event: ReactionEvent | None, events: tuple[ReactionEvent, ...], config: AESWConfig,
    *, absolute: float | None = None, auxiliary: bool = True,
) -> dict[Method, MethodResult]:
    if event is None:
        return _unavailable("no matching threshold event")
    start = branch.to_progress(event.span.start_v)
    end = branch.to_progress(event.span.end_v)
    earliest = branch.stable_end_progress_v
    if event.index:
        previous = events[event.index - 1]
        previous_clear = previous.recovery_interval.start_v if previous.recovery_interval else previous.span.end_v
        earliest = max(earliest, branch.to_progress(previous_clear))
    growth_end = min(end, start + config.quality.crosscheck_growth_v)
    if event.classification is ReactionClass.LOCAL_PEAK and event.peaks:
        growth_end = min(growth_end, branch.to_progress(event.peaks[0].discrete_potential_v))
    first_a = detect_threshold(branch, config, absolute_threshold=absolute,
                               potential_range_v=(event.span.start_v, event.span.end_v))
    methods = {Method.THRESHOLD: first_a}
    if auxiliary:
        span = (branch.to_potential(earliest), branch.to_potential(growth_end))
        methods[Method.DERIVATIVE] = detect_derivative(branch, config, potential_range_v=span)
        methods[Method.TANGENT] = detect_tangent(branch, config, potential_range_v=span)
    return methods


def _observed_limit(
    branch: PreparedBranch, config: AESWConfig, threshold: float, *, sustained: bool,
) -> Boundary:
    reason = ("no sustained reaction was resolved within the scan at the effective threshold" if sustained else
              "no reaction exceeded the effective threshold within the scan")
    quality = score_quality(branch, config, threshold=threshold)
    if not branch.background_fit.reliable:
        return Boundary(Status.REVIEW, reason="uncertain background prevents a defensible one-sided limit",
                        confidence_score=quality)
    minimum = config.events.sustained_tail_width_v if sustained else config.threshold.min_width_v
    if branch.progress_v[-1] - branch.stable_end_progress_v < minimum:
        quality = score_quality(branch, config, threshold=threshold, observation_fraction=0.0)
        return Boundary(Status.REVIEW, reason="insufficient scan coverage beyond the background for a one-sided limit",
                        confidence_score=quality)
    limit = PotentialLimit(">" if branch.direction is ScanDirection.OXIDATION else "<", float(branch.potential_v[-1]))
    return Boundary(Status.OUT_OF_RANGE, limit=limit, reason=reason, confidence_score=quality)


def _event_boundary(
    branch: PreparedBranch, event: ReactionEvent, methods: dict[Method, MethodResult], config: AESWConfig,
    threshold: float, *, sustained: bool, auxiliary: bool,
) -> Boundary:
    primary = methods[Method.THRESHOLD]
    agreement = method_agreement(methods, config.quality.method_disagreement_v) if auxiliary else None
    ambiguous = event.classification is ReactionClass.AMBIGUOUS and (sustained or not event.terminal_dropout)
    if ambiguous:
        span = (float(branch.progress_v[-1]) - branch.to_progress(event.span.start_v) if sustained else
                event.post_peak_observation_v or event.span.width_v)
        target = config.events.sustained_tail_width_v if sustained else config.events.min_recovery_width_v
        observation = min(0.75, span / target)
    else:
        observation = 1.0
    quality = score_quality(branch, config, event=event, threshold=threshold, agreement=agreement,
                            observation_fraction=observation)
    reason = None
    candidate = event.onset_v
    if sustained and event.wall_onset_candidate_v is not None:
        candidate = event.wall_onset_candidate_v
    background = branch.background_fit
    stable_start = branch.to_progress(background.potential_span.start_v)
    stable_end = branch.stable_end_progress_v
    event_start = branch.to_progress(event.span.start_v)
    event_end = branch.to_progress(event.span.end_v)
    if event.starts_above_threshold:
        reason, candidate = "the reaction was already above threshold at the scan start", None
    elif event.classification is ReactionClass.OVERLAPPED:
        reason = "a local peak overlaps the terminal reaction wall"
    elif ambiguous:
        reason = ("the scan ends below the recovery level after a sustained excursion" if event.terminal_dropout
                  else "the event has insufficient evidence for a reliable reaction classification")
    elif not background.reliable:
        reason = "the background fit is uncertain"
    elif event_start <= stable_end and (background.auto_selected or event_end >= stable_start):
        reason = "the event occurs before or overlaps the inferred background, or overlaps the configured stable interval"
    elif primary.potential_v is None:
        reason = "the event has no threshold crossing that meets the continuous width requirement"
    elif not sustained and abs(primary.potential_v - event.onset_v) > 1e-10:
        reason = "the event begins with a short threshold crossing before Method A can confirm an onset"
    elif agreement is not None and agreement.spread_v is not None and agreement.spread_v > config.quality.method_disagreement_v + 1e-12:
        reason = agreement.reason
    elif quality.score + 1e-10 < 100.0 * config.quality.pass_score:
        reason = "boundary quality is below the configured PASS score"
    if reason is not None:
        return Boundary(Status.REVIEW, candidate_v=candidate, reason=reason, event_index=event.index,
                        confidence_score=quality)
    return Boundary(Status.PASS, primary.potential_v, primary.potential_v, event_index=event.index, confidence_score=quality)


def _resolve_bounds(
    branch: PreparedBranch, events: tuple[ReactionEvent, ...], primary_method: MethodResult, config: AESWConfig,
    *, auxiliary: bool,
) -> tuple[Boundary, Boundary, dict[Method, MethodResult], dict[Method, MethodResult]]:
    level = primary_method.effective_threshold
    assert level is not None
    first_event = events[0] if events else None
    terminal_event = next((item for item in reversed(events)
                           if item.classification in {ReactionClass.SUSTAINED_REACTION, ReactionClass.OVERLAPPED}), None)
    if terminal_event is None:
        terminal_event = next((item for item in reversed(events) if item.terminal_dropout), None)
    if terminal_event is None:
        terminal_event = next((item for item in events if item.classification is ReactionClass.AMBIGUOUS
                               or item.starts_above_threshold), None)
    first_methods = _event_methods(branch, first_event, events, config, absolute=primary_method.absolute_threshold,
                                   auxiliary=auxiliary)
    sustained_methods = first_methods if terminal_event is first_event else _event_methods(
        branch, terminal_event, events, config, absolute=primary_method.absolute_threshold, auxiliary=auxiliary
    )

    first = (_observed_limit(branch, config, level, sustained=False) if first_event is None else
             _event_boundary(branch, first_event, first_methods, config, level, sustained=False, auxiliary=auxiliary))
    sustained = (_observed_limit(branch, config, level, sustained=True) if terminal_event is None else
                 _event_boundary(branch, terminal_event, sustained_methods, config, level, sustained=True, auxiliary=auxiliary))
    return first, sustained, first_methods, sustained_methods


def _analyze_branch(raw: ScanBranch, metadata: ExperimentMetadata, config: AESWConfig) -> BranchResult:
    try:
        branch = prepare_branch(raw, metadata, config)
    except BranchPreparationError as error:
        reason = str(error)
        failed = Boundary(Status.FAIL, reason=reason, confidence_score=score_quality(None, config, failure=reason))
        return BranchResult(raw, None, failed, failed, (), _unavailable(reason), _unavailable(reason),
                            _unavailable(reason), (), Status.FAIL, (f"BRANCH_UNUSABLE: {reason}.",))

    methods = _global_methods(branch, config)
    events = classify_events(branch, config)
    first, sustained, first_methods, sustained_methods = _resolve_bounds(
        branch, events, methods[Method.THRESHOLD], config, auxiliary=True
    )
    sensitivities = []
    for absolute in config.sensitivity_thresholds:
        if absolute == config.absolute_threshold:
            sensitivities.append(SensitivityResult(absolute, branch.mode.signal_unit, methods[Method.THRESHOLD], first, sustained))
            continue
        alternative = detect_threshold(branch, config, absolute_threshold=absolute)
        alternative_events = classify_events(branch, config, absolute_threshold=absolute)
        alt_first, alt_sustained, _, _ = _resolve_bounds(branch, alternative_events, alternative, config, auxiliary=False)
        sensitivities.append(SensitivityResult(absolute, branch.mode.signal_unit, alternative, alt_first, alt_sustained))

    warnings = list(branch.warnings)
    if any(item.classification is ReactionClass.OVERLAPPED for item in events):
        warnings.append("OVERLAPPED: curvature, envelope, and peak shape suggest overlap with terminal reaction.")
    for label, boundary in (("FIRST", first), ("SUSTAINED", sustained)):
        if boundary.status is Status.REVIEW:
            warnings.append(f"{label}_BOUNDARY_REVIEW: {boundary.reason}.")
    for matching in (first_methods, sustained_methods):
        agreement = method_agreement(matching, config.quality.method_disagreement_v)
        if agreement.spread_v is not None and agreement.spread_v > config.quality.method_disagreement_v + 1e-12:
            warnings.append(f"METHOD_DISAGREEMENT: {agreement.reason}.")

    declared = metadata.scan_rate_v_s
    if declared is not None and abs(branch.measured_scan_rate_v_s - declared) > (
        config.cycles.max_scan_rate_relative_difference * max(branch.measured_scan_rate_v_s, declared)
    ):
        warnings.append("SCAN_RATE_MISMATCH: the measured branch scan rate differs from the supplied metadata.")
    return BranchResult(raw, branch, first, sustained, events, methods, first_methods, sustained_methods,
                        tuple(sensitivities), aggregate_status((first.status, sustained.status)), tuple(dict.fromkeys(warnings)))


def _with_history_warning(previous: BranchResult, current: BranchResult, config: AESWConfig) -> BranchResult:
    branch = current.prepared
    if branch is None or previous.raw.direction is current.raw.direction or (
        abs(previous.raw.potential_v[-1] - current.raw.potential_v[0]) > config.preprocess.scan.reversal_width_v
    ):
        return current
    early = branch.progress_v <= config.cycles.history_lookahead_v
    threshold = current.method_results[Method.THRESHOLD].effective_threshold
    opposite_tail = np.median(branch.signed_signal[early]) < -config.cycles.history_signal_factor * threshold
    preceding_wall = any(event.classification in {ReactionClass.SUSTAINED_REACTION, ReactionClass.OVERLAPPED}
                         for event in previous.events)
    if opposite_tail or preceding_wall or branch.background_fit.shifted_after_reversal:
        return replace(current, warnings=current.warnings + (
            "SCAN_HISTORY: the branch follows a reactive reversal or contains an opposite-sign transient. Interpret the directions separately.",
        ))
    return current


def analyze_esw(data: ElectrochemData, config: AESWConfig = AESWConfig()) -> AESWResult:
    """Analyze one canonical acquisition and return its operational AESW results."""
    if not isinstance(data, ElectrochemData) or not isinstance(config, AESWConfig):
        raise TypeError("analyze_esw requires ElectrochemData and AESWConfig")
    metadata = data.metadata.with_defaults(config.metadata)
    branches_by_cycle = defaultdict(list)
    warnings = []
    if config.mode is CurrentMode.CURRENT:
        warnings.append("CURRENT_MODE: analysis used A and C with an explicit current threshold and no area normalization.")
    if metadata.reference_electrode is None:
        warnings.append("REFERENCE_UNSPECIFIED: the acquisition has no identified potential reference.")
    if metadata.uncompensated_resistance_ohm is not None or metadata.ir_compensation_status is not None:
        warnings.append("IR_METADATA: results use the instrument-reported potential scale without applying software iR correction.")

    previous = None
    for raw in split_scan_branches(data, config.preprocess.scan):
        branch = _analyze_branch(raw, metadata, config)
        if previous is not None:
            branch = _with_history_warning(previous, branch, config)
        branches_by_cycle[raw.cycle].append(branch)
        warnings.extend(branch.warnings)
        previous = branch
    cycles = tuple(make_cycle(number, tuple(branches), config.cycles) for number, branches in branches_by_cycle.items())
    comparisons = compare_cycles(cycles, config)
    warnings.extend(warning for cycle in cycles for warning in cycle.warnings)
    if data.cycle is None and len(cycles) > 1:
        warnings.append("CYCLES_INFERRED: cycle numbers start with the first observed scan direction.")
    for comparison in comparisons:
        for direction in comparison.directions:
            if not direction.comparable:
                warnings.append(f"CYCLE_COMPARISON: cycle {comparison.later_cycle}, {direction.direction.value}: {direction.reason}.")
            for behavior in direction.behaviors:
                warnings.append(f"{behavior}: cycle {comparison.later_cycle}, {direction.direction.value}; interpretation is phenomenological.")

    report = config.cycles.report_cycle
    selected = next((item for item in cycles if report is None or item.cycle == report), None)
    local_peaks = tuple(event for cycle in cycles for branch in cycle.branches for event in branch.events
                        if event.classification is ReactionClass.LOCAL_PEAK or event.overlaps)
    if selected is None:
        reason = "no scan branches with changing potential" if not cycles else f"requested report cycle {report} is absent"
        first = sustained = StabilityWindow(None, None, None, reason)
        quality = score_quality(None, config, failure=reason)
        status = Status.FAIL
        methods = {}
        warnings.append(f"NO_REPORT_CYCLE: {reason}.")
    else:
        first, sustained = selected.first_window, selected.sustained_window
        status = aggregate_status(tuple(item.status for item in selected.branches))
        paired = {selected.oxidation_branch_index, selected.reduction_branch_index}
        methods = {item.raw.direction: item.method_results for item in selected.branches if item.raw.branch_index in paired}
        scores = tuple(boundary.confidence_score for branch in selected.branches for boundary in (branch.first, branch.sustained))
        limiting = min(scores, key=lambda score: score.score)
        consistencies = [item.consistency for comparison in comparisons
                         if selected.cycle in {comparison.initial_cycle, comparison.later_cycle}
                         for item in comparison.directions if item.comparable and item.consistency is not None]
        repeatability = float(np.mean(consistencies)) if consistencies else None
        quality = score_acquisition(limiting, repeatability, config)
        incomplete_pair = len(selected.branches) > 1 and (first.width_v is None or sustained.width_v is None)
        if status is Status.PASS and (incomplete_pair or metadata.reference_electrode is None
                                      or quality.score + 1e-10 < 100.0 * config.quality.pass_score):
            status = Status.REVIEW

    action = recommended_action(status)
    if config.mode is CurrentMode.CURRENT_DENSITY and metadata.electrode_area_cm2 is None:
        action = "Provide the measured electrode area in cm², or explicitly configure current mode with an A threshold."
        warnings.append("ELECTRODE_AREA_REQUIRED: current density cannot be determined without electrode area.")

    return AESWResult(first, sustained, local_peaks, methods, quality, status, tuple(dict.fromkeys(warnings)),
                      action, metadata.reference_electrode, config, metadata, config.mode, config.mode.signal_unit,
                      config.mode.charge_unit, None if selected is None else selected.cycle, cycles, comparisons,
                      raw_data=data)
