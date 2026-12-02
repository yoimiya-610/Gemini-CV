"""Segment all above-threshold reactions and test for sustained terminal departure."""

from dataclasses import replace

import numpy as np

from ..io.models import FloatArray
from ..preprocess.signals import fit_line
from .config import AESWConfig, EventConfig
from .intervals import Interval, background_intervals, intersect, section, threshold_intervals, width_within
from .models import PeakFeatures, PotentialSpan, PreparedBranch, ReactionClass, ReactionEvent, Trend
from .onset import effective_threshold
from .peaks import detect_wall_overlaps, event_peaks, reaction_charge, resolved_peaks
from .preprocess import _terminal_hold_samples


def _span(branch: PreparedBranch, interval: Interval) -> PotentialSpan:
    return PotentialSpan(branch.to_potential(interval[0]), branch.to_potential(interval[1]))


def _group_intervals(intervals: tuple[Interval, ...], max_gap_v: float) -> list[tuple[Interval, ...]]:
    if not intervals:
        return []
    groups = [[intervals[0]]]
    for interval in intervals[1:]:
        if interval[0] - groups[-1][-1][1] <= max_gap_v:
            groups[-1].append(interval)
        else:
            groups.append([interval])
    return [tuple(group) for group in groups]


def _terminal_evidence(
    above: tuple[Interval, ...], above_recovery: tuple[Interval, ...], end: float, settings: EventConfig
) -> tuple[float, float, float | None]:
    domain = (max(0.0, end - settings.sustained_tail_width_v), end)
    width = domain[1] - domain[0]
    fraction = min(1.0, width_within(above, domain) / width)
    recovery_fraction = min(1.0, width_within(above_recovery, domain) / width)
    if (not above or fraction < settings.min_tail_above_threshold_fraction
            or recovery_fraction < settings.min_tail_above_recovery_fraction
            or end - above[-1][1] > settings.max_bridged_dip_v):
        return fraction, recovery_fraction, None

    # 从扫描极值端向背景回溯。长回落将上游反应与终端分解壁分开。
    anchor = above[-1][0]
    for lo, hi in reversed(above[:-1]):
        if anchor - hi > settings.max_bridged_dip_v:
            break
        anchor = lo
    if end - anchor < settings.sustained_tail_width_v - 1e-12:
        return fraction, recovery_fraction, None
    return fraction, recovery_fraction, anchor


def _still_falling(
    x: FloatArray, y: FloatArray, hi: float, peak_x: float, peak_y: float, settings: EventConfig, *, late: bool = False,
) -> bool:
    if not late and hi - peak_x < settings.decline_width_v:
        return False
    window = section(x, max(peak_x, hi - settings.decline_width_v), hi)
    xx, yy = x[window], y[window]
    if len(xx) < 3:
        return False
    terminal_level = float(np.median(yy[-max(2, len(yy) // 4):]))
    falling_fraction = np.dot(np.diff(xx), np.diff(yy) < 0) / (xx[-1] - xx[0])
    drop = settings.late_peak_drop_fraction if late else settings.decline_peak_drop_fraction
    return (terminal_level < (1.0 - drop) * peak_y
            and falling_fraction >= settings.decline_step_fraction)


def _trend(
    x: FloatArray, y: FloatArray, lo: float, hi: float, level: float, settings: EventConfig, sign: int
) -> tuple[Trend, float | None]:
    selected = section(x, lo, hi)
    xx, yy = x[selected], y[selected]
    if len(xx) < 3:
        return Trend.INSUFFICIENT, None
    fit = fit_line(xx, yy)
    change = fit.slope * (xx[-1] - xx[0])
    limit = settings.trend_change_fraction * level
    trend = Trend.RISING if change > limit else Trend.FALLING if change < -limit else Trend.FLAT
    return trend, fit.slope * sign


def _shapes_overlap(branch: PreparedBranch, peaks: tuple[PeakFeatures, ...]) -> bool:
    supports = sorted((branch.to_progress(peak.shape_left_v), branch.to_progress(peak.shape_right_v)) for peak in peaks)
    return any(left[1] > right[0] for left, right in zip(supports, supports[1:]))


def _event_overlaps(branch: PreparedBranch, events: list[ReactionEvent]) -> tuple[ReactionEvent, ...]:
    ranges = []
    for event in events:
        lo = min(branch.to_progress(span) for span in (event.span.start_v, *(peak.shape_left_v for peak in event.peaks)))
        hi = max(branch.to_progress(span) for span in (event.span.end_v, *(peak.shape_right_v for peak in event.peaks)))
        ranges.append((lo, hi, event.index))
    active = []
    overlaps = [[] for _ in events]
    for lo, hi, index in sorted(ranges):
        active = [(end, other) for end, other in active if end > lo]
        for _, other in active:
            overlaps[other].append(index)
            overlaps[index].append(other)
        active.append((hi, index))
    return tuple(replace(item, overlapping_event_indices=tuple(sorted(related))) if related else item
                 for item, related in zip(events, overlaps))


def classify_events(
    branch: PreparedBranch, config: AESWConfig, *, absolute_threshold: float | None = None,
) -> tuple[ReactionEvent, ...]:
    """Classify all reaction episodes, retaining each raw threshold interval and short dip."""
    settings = config.events
    x, y = branch.progress_v, branch.signed_signal
    end = float(x[-1])
    level = effective_threshold(branch, config, absolute_threshold)
    recovery_level = max(settings.recovery_fraction * level,
                         settings.recovery_noise_multiplier * branch.background_fit.noise_sigma)
    above = threshold_intervals(x, y, level)
    if not above:
        return ()

    at_background = background_intervals(x, y, recovery_level)
    recovery_ends = np.array([hi for _, hi in at_background])
    above_recovery = threshold_intervals(x, y, recovery_level)
    terminal, terminal_recovery, anchor = _terminal_evidence(above, above_recovery, end, settings)
    # The potential grid retains the first arrival at a held voltage. Use the
    # final measured current as additional evidence at a constant-potential tail.
    hold_samples = _terminal_hold_samples(branch.raw, int(branch.advancing_indices[-1]))
    hold_dropout = hold_samples > 0 and branch.sign * branch.raw_corrected[-1] < recovery_level
    terminal_dropout = bool(anchor is not None and (y[-1] < recovery_level or hold_dropout))
    groups = _group_intervals(above, settings.max_bridged_dip_v)
    resolved = resolved_peaks(branch, settings, level)
    overlaps = () if anchor is None else detect_wall_overlaps(branch, settings, level, anchor)
    adjusted_anchor = anchor
    if overlaps:
        envelope_signal = y.copy()
        for overlap in overlaps:
            envelope_signal[overlap.interval] = np.minimum(envelope_signal[overlap.interval], overlap.envelope)
        adjusted = threshold_intervals(x, envelope_signal, level)
        # 有叠加时优先保留包络上由终端连通超阈段支持的墙脚候选。
        _, _, adjusted_anchor = _terminal_evidence(adjusted, above_recovery, end, settings)

    events = []
    for index, group in enumerate(groups):
        lo, hi = group[0][0], group[-1][1]
        next_start = groups[index + 1][0][0] if index + 1 < len(groups) else end
        peak_features = event_peaks(branch, settings, resolved, lo, hi)
        attached = tuple(item.evidence for item in overlaps
                         if lo <= x[item.evidence.peak.grid_index] <= hi)
        if attached:
            peak_features = tuple(
                peak for peak in peak_features
                if not any(branch.to_progress(evidence.flank_span.start_v) <= x[peak.grid_index]
                           <= branch.to_progress(evidence.flank_span.end_v) for evidence in attached)
            ) + tuple(evidence.peak for evidence in attached)
            peak_features = tuple(sorted(peak_features, key=lambda peak: peak.grid_index))
        terminal_group = anchor is not None and index == len(groups) - 1
        ends_during_dropout = terminal_group and terminal_dropout
        persistent_tail = terminal_group and not terminal_dropout
        last_peak = peak_features[-1] if peak_features else None
        last_peak_x = float(x[last_peak.grid_index]) if last_peak is not None else None
        observation_end = end if terminal_group else next_start
        observation = None if last_peak_x is None else observation_end - last_peak_x
        truncated_peak = (last_peak_x is not None and observation < settings.min_recovery_width_v and (
            last_peak_x - lo < settings.sustained_tail_width_v
            or _still_falling(x, y, observation_end, last_peak_x, y[last_peak.grid_index], settings, late=True)
        ))
        recovery = None
        if last_peak is not None and next_start > hi:
            recovery_start = int(np.searchsorted(recovery_ends, hi, side="right"))
            for offset in range(recovery_start, len(at_background)):
                region = at_background[offset]
                if region[0] >= next_start:
                    break
                common = intersect(region, (hi, next_start))
                if common is not None and common[1] - common[0] >= settings.min_recovery_width_v - 1e-12:
                    recovery = common
                    break

        censored = lo == 0.0 and y[0] > level
        wall_candidate = None
        if attached or (terminal_group and overlaps):
            classification = ReactionClass.OVERLAPPED
            reasons = ("curvature, robust envelope and segmented fits support a local peak on terminal growth",)
            if adjusted_anchor is not None:
                wall_candidate = branch.to_potential(adjusted_anchor)
        elif ends_during_dropout:
            classification = ReactionClass.AMBIGUOUS
            reasons = ()
        elif recovery is not None:
            classification = ReactionClass.LOCAL_PEAK
            reasons = ("a resolved peak is followed by sustained return near background",)
        elif persistent_tail and not truncated_peak and (
            last_peak_x is None or not _still_falling(x, y, end, last_peak_x, y[last_peak.grid_index], settings)
        ) and not censored:
            classification = ReactionClass.SUSTAINED_REACTION
            wall_candidate = branch.to_potential(lo)
            reasons = ("terminal current occupancy and reverse backtracking support sustained departure",)
        else:
            classification = ReactionClass.AMBIGUOUS
            reasons = ("insufficient post-peak recovery or terminal persistence to classify the event",)
            if truncated_peak:
                reasons += ("a late peak has insufficient post-peak coverage",)
            elif terminal_group and last_peak_x is not None:
                reasons += ("the signal is still decaying over the terminal observation interval",)
        if censored:
            reasons += ("the reaction is already above threshold at the scan start",)
        if ends_during_dropout:
            endpoint = "the constant-potential hold" if hold_dropout else "the scan"
            reasons = (f"the current drops below the recovery level at the end of {endpoint}", *reasons)

        event_end = end if persistent_tail else hi
        trend_start, trend_end = (max(lo, end - settings.trend_width_v), end) if persistent_tail else (
            hi, min(next_start, hi + settings.trend_width_v)
        )
        trend, slope = _trend(x, y, trend_start, trend_end, level, settings, branch.sign)
        recovered_fraction = None
        if last_peak is not None and observation_end > last_peak_x:
            maximum = float(y[last_peak.grid_index])
            post_peak = np.r_[y[section(x, last_peak_x, observation_end)],
                             np.interp(observation_end, x, y)]
            closest = max(0.0, float(np.min(post_peak)), -float(np.max(post_peak)))
            recovered_fraction = float(np.clip(1.0 - closest / maximum, 0.0, 1.0))

        events.append(ReactionEvent(
            index, branch.raw.branch_index, branch.raw.cycle, branch.direction, classification,
            _span(branch, (lo, event_end)), tuple(_span(branch, interval) for interval in group),
            sum(stop - start for start, stop in group), None if censored else branch.to_potential(lo),
            wall_candidate, bool(censored), peak_features, float(np.max(y[section(x, lo, hi)])),
            reaction_charge(branch, lo, event_end), branch.mode.signal_unit, branch.mode.charge_unit,
            recovered_fraction, None if recovery is None else _span(branch, recovery), observation, trend, slope,
            terminal if index == len(groups) - 1 else None, terminal_recovery if index == len(groups) - 1 else None,
            attached, _shapes_overlap(branch, peak_features), reasons, terminal_dropout=ends_during_dropout,
        ))
    return _event_overlaps(branch, events)
