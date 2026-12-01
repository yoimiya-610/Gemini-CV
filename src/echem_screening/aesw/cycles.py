"""Compare like-direction scans and evaluate whether two boundaries form a window."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..preprocess import ScanDirection
from .config import AESWConfig, CycleConfig
from .models import (
    BranchResult, CycleComparison, CycleResult, DirectionComparison, PeakChange, PeakFeatures, PreparedBranch,
    ReactionClass, ReactionEvent, StabilityWindow, Status,
)


def comparison_problem(left: PreparedBranch | None, right: PreparedBranch | None, config: CycleConfig) -> str | None:
    if left is None or right is None:
        return "one or both branches could not be prepared"
    if left.metadata.reference_electrode is None or right.metadata.reference_electrode is None:
        return "the potential reference is unspecified"
    if left.metadata.reference_electrode != right.metadata.reference_electrode:
        return "potential references differ"
    if left.mode is not right.mode:
        return "current modes differ"
    if left.metadata.electrode_area_cm2 != right.metadata.electrode_area_cm2:
        return "electrode areas differ"
    if left.metadata.ir_compensation_status != right.metadata.ir_compensation_status:
        return "instrument iR compensation states differ"
    rate_l, rate_r = left.measured_scan_rate_v_s, right.measured_scan_rate_v_s
    if abs(rate_l - rate_r) > config.max_scan_rate_relative_difference * max(rate_l, rate_r):
        return "measured scan rates differ beyond the configured tolerance"
    return None


def make_cycle(cycle: int, branches: tuple[BranchResult, ...], config: CycleConfig) -> CycleResult:
    reductions = tuple(branch for branch in branches if branch.raw.direction is ScanDirection.REDUCTION)
    oxidations = tuple(branch for branch in branches if branch.raw.direction is ScanDirection.OXIDATION)
    reduction = reductions[0] if len(reductions) == 1 else None
    oxidation = oxidations[0] if len(oxidations) == 1 else None
    if len(oxidations) > 1 or len(reductions) > 1:
        problem = "multiple branches of one direction in this cycle prevent unambiguous pairing"
    elif reduction is None or oxidation is None:
        problem = "the cycle has only one measured scan direction"
    else:
        problem = comparison_problem(reduction.prepared, oxidation.prepared, config)
    warnings = () if problem is None else (f"WINDOW_CONDITIONS: {problem}.",)

    def window(name: str) -> StabilityWindow:
        red = getattr(reduction, name) if reduction is not None else None
        ox = getattr(oxidation, name) if oxidation is not None else None
        reason = problem
        width = None
        if reason is None and (red.status is not Status.PASS or ox.status is not Status.PASS):
            reason = "both directional boundaries must have PASS status"
        elif reason is None and (red.potential_v is None or ox.potential_v is None):
            reason = "one or both boundaries have no resolved onset"
        elif reason is None:
            width = ox.potential_v - red.potential_v
            if width <= 0:
                width, reason = None, "oxidation and reduction boundaries do not enclose a positive interval"
        return StabilityWindow(red, ox, width, reason)

    return CycleResult(
        cycle, branches, None if oxidation is None else oxidation.raw.branch_index,
        None if reduction is None else reduction.raw.branch_index, window("first"), window("sustained"), warnings,
    )


def _local_peaks(branch: BranchResult, limits: tuple[float, float]) -> tuple[tuple[ReactionEvent, PeakFeatures], ...]:
    return tuple((event, peak) for event in branch.events if event.classification is ReactionClass.LOCAL_PEAK
                 for peak in event.peaks if peak.potential_v is not None and limits[0] <= peak.potential_v <= limits[1])


def _peak_changes(
    initial: BranchResult, later: BranchResult, domain: tuple[float, float], tolerance: float,
) -> tuple[tuple[PeakChange, ...], int, int]:
    first_peaks, later_peaks = _local_peaks(initial, domain), _local_peaks(later, domain)
    if not first_peaks or not later_peaks:
        return (), len(first_peaks), len(later_peaks)
    first_e = np.array([peak.potential_v for _, peak in first_peaks])
    later_e = np.array([peak.potential_v for _, peak in later_peaks])
    differences = np.abs(first_e[:, None] - later_e[None, :])
    invalid_cost = tolerance * (min(differences.shape) + 1)
    rows, cols = linear_sum_assignment(np.where(differences <= tolerance, differences, invalid_cost))
    changes = []
    for row, col in zip(rows, cols):
        if differences[row, col] > tolerance:
            continue
        first_event, first_peak = first_peaks[row]
        later_event, later_peak = later_peaks[col]
        changes.append(PeakChange(
            first_event.index, later_event.index, first_peak, later_peak,
            later_peak.potential_v - first_peak.potential_v,
            abs(later_peak.signal_at_peak / first_peak.signal_at_peak),
            abs(later_peak.charge / first_peak.charge) if first_peak.charge != 0 else None,
        ))
    return tuple(changes), len(first_peaks) - len(changes), len(later_peaks) - len(changes)


def _sustained_signals(initial: BranchResult, later: BranchResult, domain: tuple[float, float], width: float) -> float | None:
    direction = initial.raw.direction.sign
    domain_lo, domain_hi = sorted(direction * potential for potential in domain)
    start = max(domain_lo, domain_hi - width,
                direction * initial.sustained.potential_v, direction * later.sustained.potential_v)
    if domain_hi - start < width / 2:
        return None
    grid = np.linspace(start, domain_hi, 33)
    responses = [float(np.median(np.interp(grid, direction * item.prepared.potential_v, item.prepared.signed_signal)))
                 for item in (initial, later)]
    return responses[1] / responses[0] if min(responses) > 0 else None


def _direction_comparison(
    initial: BranchResult | None, later: BranchResult | None, direction: ScanDirection, config: AESWConfig,
) -> DirectionComparison:
    settings = config.cycles
    if initial is None or later is None:
        return DirectionComparison(direction, False, "missing or duplicate branch for this direction")
    problem = comparison_problem(initial.prepared, later.prepared, settings)
    if problem is not None:
        return DirectionComparison(direction, False, problem)
    first_grid, later_grid = initial.prepared.potential_v, later.prepared.potential_v
    domain = (max(float(np.min(first_grid)), float(np.min(later_grid))),
              min(float(np.max(first_grid)), float(np.max(later_grid))))
    if domain[1] - domain[0] < config.preprocess.min_background_width_v:
        return DirectionComparison(direction, False, "insufficient common potential coverage")
    if not initial.prepared.background_fit.reliable or not later.prepared.background_fit.reliable:
        return DirectionComparison(direction, False, "one or both comparisons have uncertain background fits")

    changes, unmatched_initial, unmatched_later = _peak_changes(initial, later, domain, settings.peak_match_tolerance_v)
    behaviors = []
    ratios = []
    for change in changes:
        ratios.append(min(change.signal_magnitude_ratio, 1.0 / change.signal_magnitude_ratio))
        ratio = change.charge_magnitude_ratio
        if ratio is not None:
            ratios.append(min(ratio, 1.0 / ratio) if ratio else 0.0)
        ratios.append(float(np.exp(-abs(change.potential_change_v) / settings.peak_match_tolerance_v)))
    if any(change.signal_magnitude_ratio < 1.0 - settings.decay_fraction and
           (change.charge_magnitude_ratio is None or change.charge_magnitude_ratio < 1.0 - settings.decay_fraction)
           for change in changes):
        behaviors.append("FIRST_CYCLE_PEAK_DECAY")
    if unmatched_initial:
        behaviors.append("INITIAL_PEAK_UNMATCHED")
    if unmatched_later:
        behaviors.append("LATER_PEAK_UNMATCHED")
    ratios.extend([0.0] * (unmatched_initial + unmatched_later))

    onset_change = None
    signal_ratio = None
    first_onset, later_onset = initial.sustained.potential_v, later.sustained.potential_v
    if (first_onset is not None and later_onset is not None
            and all(domain[0] <= onset <= domain[1] for onset in (first_onset, later_onset))):
        onset_change = later_onset - first_onset
        ratios.append(float(np.exp(-abs(onset_change) / settings.onset_shift_v)))
        signal_ratio = _sustained_signals(initial, later, domain, config.events.sustained_tail_width_v)
        if signal_ratio is not None:
            ratios.append(min(signal_ratio, 1.0 / signal_ratio))
        behaviors.append("PERSISTENT_SUSTAINED_RESPONSE")
        if (signal_ratio is not None and signal_ratio < 1.0 - settings.decay_fraction
                and direction.sign * onset_change >= settings.onset_shift_v):
            behaviors.append("POSSIBLE_PASSIVATION")
    elif first_onset is not None and later.sustained.status is Status.OUT_OF_RANGE:
        if later.sustained.limit is not None and direction.sign * (later.sustained.limit.potential_v - first_onset) >= config.events.sustained_tail_width_v:
            behaviors.append("INITIAL_SUSTAINED_RESPONSE_UNRESOLVED_LATER")
            ratios.append(0.0)
    return DirectionComparison(
        direction, True, None, changes, unmatched_initial, unmatched_later, onset_change, signal_ratio,
        tuple(behaviors), float(np.mean(ratios)) if ratios else None,
    )


def compare_cycles(cycles: tuple[CycleResult, ...], config: AESWConfig) -> tuple[CycleComparison, ...]:
    """Compare each later cycle to the first acquisition cycle on common potential coverage."""
    if len(cycles) < 2:
        return ()
    first = cycles[0]
    comparisons = []
    for later in cycles[1:]:
        directions = []
        for direction in ScanDirection:
            attr = f"{direction.value}_branch_index"
            initial_branch = next((item for item in first.branches if item.raw.branch_index == getattr(first, attr)), None)
            later_branch = next((item for item in later.branches if item.raw.branch_index == getattr(later, attr)), None)
            if initial_branch is not None or later_branch is not None:
                directions.append(_direction_comparison(initial_branch, later_branch, direction, config))
        first_width = _width_change(first.first_window, later.first_window, directions)
        sustained_width = _width_change(first.sustained_window, later.sustained_window, directions)
        comparisons.append(CycleComparison(first.cycle, later.cycle, tuple(directions), first_width, sustained_width))
    return tuple(comparisons)


def _width_change(initial: StabilityWindow, later: StabilityWindow, directions: list[DirectionComparison]) -> float | None:
    if initial.width_v is None or later.width_v is None or len(directions) != 2 or not all(item.comparable for item in directions):
        return None
    return later.width_v - initial.width_v
