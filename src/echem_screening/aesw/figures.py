"""Grayscale diagnostic figures rendered from completed AESW results."""

from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from textwrap import shorten, wrap
from typing import TYPE_CHECKING

import numpy as np

from ..io._paths import atomic_output_path, check_output_path
from ..io.models import FloatArray
from ..plotting.style import figure_label, publication_style
from ..preprocess import ScanDirection
from .config import CurrentMode, PlotConfig, PlotFormat
from .models import AESWResult, Boundary, BranchResult, Method, MethodResult, ReactionClass
from .preprocess import current_derivative

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class PlotKind(StrEnum):
    SUMMARY = "summary"
    RAW = "raw"
    SMOOTHING = "smoothing"
    BACKGROUND = "background"
    THRESHOLD = "threshold"
    DERIVATIVE = "derivative"
    TANGENT = "tangent"
    EVENTS = "events"
    WINDOWS = "windows"
    CYCLES = "cycles"
    SENSITIVITY = "sensitivity"


_INDIVIDUAL = tuple(kind for kind in PlotKind if kind is not PlotKind.SUMMARY)
_DIRECTION_STYLE = {ScanDirection.OXIDATION: ("Ox", "-", "0.10"), ScanDirection.REDUCTION: ("Red", "--", "0.37")}
_EVENT_STYLE = {
    ReactionClass.LOCAL_PEAK: ("Local peak", "o", ""),
    ReactionClass.SUSTAINED_REACTION: ("Sustained reaction", "s", ""),
    ReactionClass.OVERLAPPED: ("Overlap", "D", "///"),
    ReactionClass.AMBIGUOUS: ("Ambiguous", "x", "..."),
}
_TITLES = {
    PlotKind.RAW: "Raw CV / LSV",
    PlotKind.SMOOTHING: "Raw and smoothed signal",
    PlotKind.BACKGROUND: "Background fit and correction",
    PlotKind.THRESHOLD: "Method A · effective threshold",
    PlotKind.DERIVATIVE: "Method B · first derivative",
    PlotKind.TANGENT: "Method C · double tangent",
    PlotKind.EVENTS: "Reaction events and boundaries",
    PlotKind.WINDOWS: "First and sustained windows",
    PlotKind.CYCLES: "Cycle comparison",
    PlotKind.SENSITIVITY: "Threshold sensitivity",
}


def _report_branches(result: AESWResult) -> tuple[BranchResult, ...]:
    return next((cycle.branches for cycle in result.cycles if cycle.cycle == result.report_cycle), ())


def _sample_name(result: AESWResult) -> str:
    if result.input_report is not None:
        return result.input_report.source_path.name
    return "In-memory acquisition"


def _reference(result: AESWResult) -> str:
    return shorten(result.reference_electrode or "unspecified reference", width=72)


def _potential_axis(ax: "Axes", result: AESWResult, y_label: str | None = None) -> None:
    label, properties = figure_label(f"Potential (V vs {_reference(result)})")
    ax.set_xlabel(label, wrap=True, **properties)
    if y_label is not None:
        ax.set_ylabel(y_label)
    ax.grid(axis="y", color="0.91", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8)


def _legend(ax: "Axes", *, columns: int = 2) -> None:
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if unique:
        ax.legend(unique.values(), unique.keys(), loc="best", fontsize=7, ncol=columns, labelspacing=0.25,
                  handlelength=1.8, columnspacing=0.9, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)


def _empty(ax: "Axes", message: str) -> None:
    ax.text(0.5, 0.5, "\n".join(wrap(message, 46)), transform=ax.transAxes, ha="center", va="center", color="0.40")


def _short_direction(branch: BranchResult) -> str:
    return _DIRECTION_STYLE[branch.raw.direction][0]


def _raw(ax: "Axes", result: AESWResult, *, all_cycles: bool = False) -> None:
    branches = tuple(branch for cycle in result.cycles for branch in cycle.branches) if all_cycles else _report_branches(result)
    _potential_axis(ax, result, "Measured current (A)")
    if all_cycles and len(result.cycles) > 1 and result.raw_data is not None:
        ax.plot(result.raw_data.potential_v, result.raw_data.current_a, color="0.26", label="Acquisition")
    elif branches:
        for branch in branches:
            raw = branch.raw
            name, dash, color = _DIRECTION_STYLE[raw.direction]
            ax.plot(raw.potential_v, raw.current_a, linestyle=dash, color=color, label=name)
    elif result.raw_data is not None:
        ax.plot(result.raw_data.potential_v, result.raw_data.current_a, color="0.25", label="Acquisition")
    else:
        _empty(ax, "No raw acquisition samples available.")
    _legend(ax)


def _background(ax: "Axes", result: AESWResult) -> None:
    _potential_axis(ax, result, f"Signal ({result.signal_unit})")
    shown = False
    for branch in _report_branches(result):
        prepared = branch.prepared
        if prepared is None:
            continue
        shown = True
        name = _short_direction(branch)
        span = prepared.background_fit.potential_span
        ax.axvspan(span.start_v, span.end_v, color="0.91", linewidth=0, label="Stable fit region")
        _, dash, color = _DIRECTION_STYLE[branch.raw.direction]
        ax.plot(prepared.potential_v, prepared.smoothed, color="0.48", linestyle=dash, linewidth=0.85, label=f"{name} smoothed")
        fit_label = f"{name} fit · σMAD {prepared.background_fit.noise_sigma:.2g}"
        ax.plot(prepared.potential_v, prepared.background, color="0.55", linestyle=":", label=fit_label)
        ax.plot(prepared.potential_v, prepared.corrected, color=color, linestyle=dash, label=f"{name} corrected")
    if shown:
        ax.axhline(0, color="0.78", linewidth=0.65, zorder=0)
    else:
        _empty(ax, "Background correction is unavailable for the report cycle.")
    _legend(ax)


def _smoothing(ax: "Axes", result: AESWResult) -> None:
    _potential_axis(ax, result, f"Signal ({result.signal_unit})")
    shown = False
    for branch in _report_branches(result):
        prepared = branch.prepared
        if prepared is None:
            continue
        shown = True
        name, dash, color = _DIRECTION_STYLE[branch.raw.direction]
        ax.plot(branch.raw.potential_v, prepared.raw_signal, color="0.65", linestyle=dash, linewidth=0.9, label=f"{name} raw")
        label = f"{name} SG {prepared.smoothing_width_v * 1000:.0f} mV" if prepared.smoothing_points > 1 else f"{name} SG bypassed"
        ax.plot(prepared.potential_v, prepared.smoothed, color=color, linestyle=dash, label=label)
    if not shown:
        _empty(ax, "Smoothing is unavailable for the report cycle.")
    _legend(ax)


def _threshold(ax: "Axes", result: AESWResult) -> None:
    _potential_axis(ax, result, f"Corrected ({result.signal_unit})")
    shown = False
    for branch in _report_branches(result):
        prepared = branch.prepared
        if prepared is None:
            continue
        method = branch.method_results[Method.THRESHOLD]
        name, dash, color = _DIRECTION_STYLE[branch.raw.direction]
        shown = True
        ax.plot(prepared.potential_v, prepared.corrected, color=color, linestyle=dash, label=f"{name} corrected")
        if method.effective_threshold is not None:
            level = prepared.sign * method.effective_threshold
            ax.axhline(level, color="0.37", linestyle=":", label=f"{name} threshold {level:.3g}")
        for event in branch.events:
            for interval in event.threshold_intervals:
                ax.axvspan(interval.start_v, interval.end_v, color="0.87", linewidth=0, label="Above threshold", zorder=0)
        for label, item in _event_method_results(branch, Method.THRESHOLD):
            if item.effective_threshold is not None:
                ax.plot(item.potential_v, prepared.sign * item.effective_threshold, marker="s" if label == "sustained" else "o",
                        markersize=4.5, color=color, linestyle="none", label=f"{name} {label} A")
    if not shown:
        _empty(ax, "The current threshold could not be evaluated.")
    _legend(ax)


def _event_method_results(branch: BranchResult, method: Method) -> Iterable[tuple[str, MethodResult]]:
    first, sustained = branch.first_method_results[method], branch.sustained_method_results[method]
    if first.potential_v is not None and first == sustained:
        yield "both", first
        return
    for label, item in (("first", first), ("sustained", sustained)):
        if item.potential_v is not None:
            yield label, item
    if first.potential_v is None and sustained.potential_v is None:
        scan = branch.method_results[method]
        if scan.potential_v is not None:
            yield "scan", scan


def _derivative(ax: "Axes", result: AESWResult, *, overview: bool = False) -> None:
    symbol = "j" if result.mode is CurrentMode.CURRENT_DENSITY else "I"
    _potential_axis(ax, result, f"d{symbol}/dE ({result.signal_unit}/V)")
    traces = []
    scales = []
    for branch in _report_branches(result):
        prepared = branch.prepared
        if prepared is None:
            continue
        name, dash, color = _DIRECTION_STYLE[branch.raw.direction]
        derivative = current_derivative(prepared)
        ax.plot(prepared.potential_v, derivative, linestyle=dash, color=color, label=name)
        traces.append((prepared.potential_v, derivative, color))
        stable_start = prepared.to_progress(prepared.background_fit.potential_span.start_v)
        in_analysis = prepared.progress_v >= stable_start + prepared.smoothing_width_v / 2
        scales.append(float(np.max(np.abs(derivative[in_analysis]))) if np.any(in_analysis) else 0.0)
        method = branch.method_results[Method.DERIVATIVE]
        if method.effective_threshold is not None:
            scales.append(method.effective_threshold)
            ax.axhline(method.effective_threshold, color=color, linestyle=":", linewidth=0.85,
                       label=f"{name} level {method.effective_threshold:.3g}")
        for label, item in _event_method_results(branch, Method.DERIVATIVE):
            scales.append(abs(item.derivative_at_onset))
            ax.plot(item.potential_v, item.derivative_at_onset, marker="s" if label == "sustained" else "o",
                    linestyle="none", markerfacecolor="white", color=color, label=f"{name} {label} B")
    if not traces:
        _empty(ax, "First-derivative analysis is unavailable.")
    elif overview:
        scale = max(scales, default=0.0)
        extreme = max(float(np.max(np.abs(values))) for _, values, _ in traces)
        if scale > 0 and extreme > scale * result.analysis_config.plotting.summary_derivative_clip_ratio:
            _limit_derivative_view(ax, traces, scale * 1.17)
    _legend(ax)


def _limit_derivative_view(ax: "Axes", traces: list[tuple[FloatArray, FloatArray, str]], level: float) -> None:
    ax.set_ylim(-level, level)
    for voltage, derivative, color in traces:
        for direction, marker in ((1, "^"), (-1, "v")):
            beyond = np.flatnonzero(direction * derivative > level)
            if not len(beyond):
                continue
            for group in np.split(beyond, np.flatnonzero(np.diff(beyond) > 1) + 1):
                extreme = group[np.argmax(direction * derivative[group])]
                ax.plot(voltage[extreme], direction * level * 0.96, marker=marker, color=color, markersize=4,
                        linestyle="none", clip_on=False)
    ax.text(0.98, 0.04, "Edge extremes marked · full scale in derivative plot", transform=ax.transAxes,
            fontsize=6.7, color="0.32", ha="right", va="bottom",
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 1.5})


def _tangent(ax: "Axes", result: AESWResult) -> None:
    _potential_axis(ax, result, f"Signal ({result.signal_unit})")
    diagnostics = []
    domains = []
    for branch in _report_branches(result):
        prepared = branch.prepared
        if prepared is None:
            continue
        name, dash, color = _DIRECTION_STYLE[branch.raw.direction]
        ax.plot(prepared.potential_v, prepared.smoothed, color="0.63", linestyle=dash, linewidth=0.8, label=f"{name} smoothed")
        for label, method in _event_method_results(branch, Method.TANGENT):
            tangent = method.tangent
            if tangent is None:
                continue
            cross = tangent.intersection_v
            for fit, span, kind, style in ((tangent.background_fit, tangent.background_span, "background", ":"),
                                          (tangent.growth_fit, tangent.growth_span, "growth", dash)):
                endpoints = np.array([span.start_v, span.end_v])
                axial = np.array([min(cross, *endpoints), max(cross, *endpoints)])
                domains.extend(axial)
                ax.plot(axial, fit.predict(axial), color=color, linestyle=":", alpha=0.55, linewidth=0.9)
                ax.plot(endpoints, fit.predict(endpoints), color=color, linestyle=style,
                        linewidth=1.65, label=f"{name} {kind} fit")
            y_cross = float(tangent.background_fit.predict(np.array([cross]))[0])
            ax.plot(cross, y_cross, marker="s" if label == "sustained" else "o", linestyle="none",
                    markerfacecolor="white", color=color, markersize=4.5, label=f"{name} {label} C")
            diagnostics.append(f"{name} {label}: {cross:.3f} V, R² {tangent.growth_fit.r_squared:.3f}")

    if domains:
        low, high = min(domains), max(domains)
        pad = max(0.015, (high - low) * 0.055)
        ax.set_xlim(low - pad, high + pad)
        # 已绘制整条平滑曲线供比较，按拟合域设置 y 轴便于检查局部交点。
        values = []
        for line in ax.lines:
            x, y = np.atleast_1d(line.get_xdata()), np.atleast_1d(line.get_ydata())
            values.extend(y[(x >= low) & (x <= high)])
        if len(values) > 1 and max(values) > min(values):
            delta = (max(values) - min(values)) * 0.13
            ax.set_ylim(min(values) - delta, max(values) + 2 * delta)
        ax.text(0.02, 0.03, "\n".join(diagnostics[:4]), transform=ax.transAxes, va="bottom", fontsize=7,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 2})
    else:
        _empty(ax, "No credible linear-growth tangent was available.")
    _legend(ax)


def _events(ax: "Axes", result: AESWResult, *, annotations: bool = False) -> None:
    _potential_axis(ax, result, f"Corrected ({result.signal_unit})")
    shown = False
    annotated = 0
    for branch in _report_branches(result):
        prepared = branch.prepared
        if prepared is None:
            continue
        shown = True
        name, dash, color = _DIRECTION_STYLE[branch.raw.direction]
        ax.plot(prepared.potential_v, prepared.corrected, color=color, linestyle=dash, label=name)
        for event in branch.events:
            label, marker, hatch = _EVENT_STYLE[event.classification]
            shade = "0.93" if event.classification is ReactionClass.LOCAL_PEAK else "0.88"
            ax.axvspan(event.span.start_v, event.span.end_v, facecolor=shade, edgecolor="0.70",
                       hatch=hatch if event.classification is ReactionClass.AMBIGUOUS else "", linewidth=0, label=label, zorder=0)
            for overlap in event.overlaps:
                flank = overlap.flank_span
                ax.axvspan(flank.start_v, flank.end_v, facecolor="none", edgecolor="0.55", hatch=hatch,
                           linewidth=0, label="Overlap fit region", zorder=0)
            for peak in event.peaks:
                if peak.potential_v is None or peak.signal_at_peak is None:
                    continue
                ax.plot(peak.potential_v, peak.signal_at_peak, marker=marker, linestyle="none", markersize=5,
                        markeredgewidth=1, markerfacecolor="white", color=color, label=f"{label} apex")
                if annotations and annotated < 8:
                    ax.annotate(f"{peak.potential_v:.4f} V", (peak.potential_v, peak.signal_at_peak),
                                xytext=(4, 7), textcoords="offset points", fontsize=7)
                    annotated += 1
        for scope, boundary, style in (("First", branch.first, "--"), ("Sustained", branch.sustained, "-.")):
            if boundary.potential_v is not None:
                ax.axvline(boundary.potential_v, linestyle=style, color="0.19", linewidth=0.9, label=f"{scope} onset")
            elif boundary.candidate_v is not None:
                ax.axvline(boundary.candidate_v, linestyle=":", color="0.35", linewidth=1.0, label=f"{scope} candidate")
    if not shown:
        _empty(ax, "No prepared branches are available for event classification.")
    _legend(ax, columns=2)


def _coverage(result: AESWResult) -> tuple[float, float] | None:
    branches = _report_branches(result)
    if branches:
        return (min(float(np.min(branch.raw.potential_v)) for branch in branches),
                max(float(np.max(branch.raw.potential_v)) for branch in branches))
    if result.raw_data is not None:
        return float(np.min(result.raw_data.potential_v)), float(np.max(result.raw_data.potential_v))
    return None


def _boundary_caption(boundary: Boundary | None) -> str:
    if boundary is None:
        return "unmeasured"
    if boundary.potential_v is not None:
        return f"{boundary.potential_v:.3f} V"
    if boundary.limit is not None:
        return f"{boundary.limit.operator}{boundary.limit.potential_v:.3f} V"
    if boundary.candidate_v is not None:
        return f"{boundary.candidate_v:.3f} V (candidate)"
    return boundary.status.value


def _windows(ax: "Axes", result: AESWResult) -> None:
    _potential_axis(ax, result)
    ax.set_yticks([1, 0], ["First", "Sustained"])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.53, 1.58)
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    observed = _coverage(result)
    if observed is None:
        _empty(ax, "No voltage coverage for a window or a one-sided bound.")
        return
    low, high = observed
    pad = max(0.025, (high - low) * 0.12)
    ax.set_xlim(low - 1.4 * pad, high + 1.4 * pad)
    for y, window in ((1, result.first_window), (0, result.sustained_window)):
        ax.hlines(y, low, high, color="0.86", linewidth=1.4, zorder=0)
        if window.width_v is not None:
            ax.hlines(y, window.reduction.potential_v, window.oxidation.potential_v, color="0.18", linewidth=3.0)
        for direction, boundary in ((-1, window.reduction), (1, window.oxidation)):
            if boundary is None:
                continue
            if boundary.potential_v is not None:
                ax.plot(boundary.potential_v, y, "|", color="0.12", markersize=10, markeredgewidth=1.4)
            elif boundary.candidate_v is not None:
                ax.plot(boundary.candidate_v, y, "D", markerfacecolor="white", color="0.25", markersize=5)
            elif boundary.limit is not None:
                position = boundary.limit.potential_v
                ax.annotate("", xy=(position + direction * pad * 0.79, y), xytext=(position, y),
                            arrowprops={"arrowstyle": "->", "color": "0.22", "linewidth": 1.1})
        top = f"Width {window.width_v:.3f} V" if window.width_v is not None else "Width unavailable"
        if window.width_v is None and all(bound is not None and bound.potential_v is not None for bound in (window.reduction, window.oxidation)):
            top += " (see report)"
        caption = f"Red {_boundary_caption(window.reduction)}   |   Ox {_boundary_caption(window.oxidation)}"
        ax.text(0.50, y + 0.21, top, ha="center", va="center", fontsize=8, weight="bold",
                transform=ax.get_yaxis_transform())
        ax.text(0.50, y - 0.20, caption, ha="center", va="center", fontsize=7,
                transform=ax.get_yaxis_transform())


def _cycles(ax: "Axes", result: AESWResult) -> None:
    _potential_axis(ax, result, f"Corrected ({result.signal_unit})")
    if len(result.cycles) < 2:
        _empty(ax, "Cycle comparison requires two or more CV cycles.")
        return
    styles = (("-", "--"), ("-.", ":"))
    indices = np.unique(np.linspace(0, len(result.cycles) - 1, min(len(result.cycles), 8), dtype=int))
    shown = False
    labels = {int(index): rank for rank, index in enumerate(indices)}
    cycle_order = sorted(range(len(result.cycles)), key=labels.__contains__)
    for position in cycle_order:
        cycle = result.cycles[position]
        rank = labels.get(position)
        shade = str(0.08 + 0.10 * rank) if rank is not None else "0.81"
        for branch_number, branch in enumerate(cycle.branches):
            prepared = branch.prepared
            if prepared is None:
                continue
            shown = True
            style = styles[position % 2][branch.raw.direction is ScanDirection.REDUCTION]
            label = f"Cycle {cycle.cycle} {_short_direction(branch)}" if rank is not None and branch_number < 2 else "_nolegend_"
            ax.plot(prepared.potential_v, prepared.corrected, linestyle=style, color=shade, label=label)
    if not shown:
        _empty(ax, "Cycle branches could not be prepared.")
    if len(labels) < len(result.cycles):
        ax.text(0.02, 0.04, f"{len(result.cycles)} cycles · {len(labels)} labeled", transform=ax.transAxes, fontsize=7)
    _legend(ax, columns=3)


def _sensitivity(ax: "Axes", result: AESWResult) -> None:
    ax.set_xlabel(f"Configured absolute threshold ({result.signal_unit})")
    label, properties = figure_label(f"Onset or limit (V vs {_reference(result)})")
    ax.set_ylabel(label, wrap=True, **properties)
    ax.grid(axis="y", color="0.91", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.set_xscale("log")
    shown = False
    has_values = False
    for branch in _report_branches(result):
        rows = sorted(branch.sensitivity, key=lambda item: item.threshold)
        if not rows:
            continue
        shown = True
        name, dash, color = _DIRECTION_STYLE[branch.raw.direction]
        x = [row.threshold for row in rows]
        for scope, marker in (("first", "o"), ("sustained", "s")):
            boundaries = [getattr(row, scope) for row in rows]
            y = [np.nan if item.potential_v is None else item.potential_v for item in boundaries]
            if np.any(np.isfinite(y)):
                has_values = True
                ax.plot(x, y, color=color, linestyle=dash, marker=marker, markersize=4.5, label=f"{name} {scope}")
            for level, boundary in zip(x, boundaries):
                if boundary.candidate_v is not None and boundary.potential_v is None:
                    has_values = True
                    ax.plot(level, boundary.candidate_v, "D", color=color, markerfacecolor="white",
                            markersize=4.5, label="Candidate")
                elif boundary.limit is not None:
                    has_values = True
                    sign = "^" if boundary.limit.operator == ">" else "v"
                    ax.plot(level, boundary.limit.potential_v, sign, color=color, markerfacecolor="white",
                            markersize=5, label="One-sided limit")
    if not shown or not has_values:
        message = "No sensitivity thresholds were configured or evaluable." if not shown else "No onsets or one-sided limits were available."
        _empty(ax, message)
    _legend(ax)


_DRAW = {
    PlotKind.RAW: _raw, PlotKind.SMOOTHING: _smoothing, PlotKind.BACKGROUND: _background,
    PlotKind.THRESHOLD: _threshold, PlotKind.DERIVATIVE: _derivative, PlotKind.TANGENT: _tangent,
    PlotKind.EVENTS: _events, PlotKind.WINDOWS: _windows, PlotKind.CYCLES: _cycles, PlotKind.SENSITIVITY: _sensitivity,
}
_SUMMARY_PANELS = (PlotKind.RAW, PlotKind.BACKGROUND, PlotKind.THRESHOLD, PlotKind.DERIVATIVE,
                   PlotKind.TANGENT, PlotKind.EVENTS, PlotKind.WINDOWS)
_ROUTINE_WARNING_CODES = {"AUTO_BACKGROUND", "CYCLES_INFERRED", "IR_METADATA", "METADATA_COLUMN_EMPTY"}


def _status_line(result: AESWResult) -> str:
    cycle = f"Cycle {result.report_cycle}" if result.report_cycle is not None else "Report cycle unavailable"
    rate = result.metadata.scan_rate_v_s
    area = result.metadata.electrode_area_cm2
    conditions = [cycle, "Current density" if result.mode is CurrentMode.CURRENT_DENSITY else "Current mode",
                  f"A abs. {result.analysis_config.absolute_threshold:.3g} {result.signal_unit}",
                  f"A min. width {1_000 * result.analysis_config.threshold.min_width_v:.0f} mV"]
    if rate is not None:
        conditions.append(f"Scan {rate:.3g} V/s")
    if area is not None:
        conditions.append(f"Area {area:.3g} cm²")
    if any(branch.prepared is not None and branch.prepared.resampled for branch in _report_branches(result)):
        conditions.append("Resampled")
    return "  |  ".join(conditions)


def _warnings(result: AESWResult) -> str | None:
    alerts = [warning for warning in result.warnings if warning.split(":", 1)[0] not in _ROUTINE_WARNING_CODES]
    if not alerts:
        return None
    priority = {"ELECTRODE_AREA_REQUIRED": 0, "NO_REPORT_CYCLE": 0, "OVERLAPPED": 1, "METHOD_DISAGREEMENT": 1,
                "BACKGROUND_UNCERTAIN": 1, "BRANCH_UNUSABLE": 1, "MISSING_ROWS_DROPPED": 2, "FIRST_BOUNDARY_REVIEW": 2,
                "SUSTAINED_BOUNDARY_REVIEW": 2, "SCAN_HISTORY": 2, "CURRENT_MODE": 4}
    alerts.sort(key=lambda warning: priority.get(warning.split(":", 1)[0], 3))
    details = [shorten(message.replace("_", " "), width=142) for message in alerts[:2]]
    remaining = f"  (+{len(alerts) - 2} in report)" if len(alerts) > 2 else ""
    return "\n".join(details) + remaining


def _quality_panel(ax: "Axes", result: AESWResult) -> None:
    quality = result.confidence_score
    ax.set_axis_off()
    ax.set_title("Quality and evidence", loc="left", fontweight="bold")
    ax.text(0.01, 0.90, f"{result.status.value}    {quality.score:.0f} / 100", transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top")
    ax.text(0.01, 0.77, "Heuristic quality score", transform=ax.transAxes, fontsize=8, color="0.32", va="top")
    for index, part in enumerate(quality.components):
        y = 0.65 - index * 0.075
        name = {"signal_to_noise": "Signal to noise", "background_fit": "Background fit",
                "method_agreement": "Method agreement"}.get(part.name, part.name.capitalize())
        ax.text(0.01, y, name, transform=ax.transAxes, va="center", fontsize=8)
        ax.plot([0.42, 0.78], [y, y], color="0.90", linewidth=4.2, transform=ax.transAxes, linestyle="-", solid_capstyle="butt")
        ax.plot([0.42, 0.42 + 0.36 * part.fraction], [y, y], color="0.25", linewidth=4.2,
                transform=ax.transAxes, linestyle="-", solid_capstyle="butt")
        ax.text(0.98, y, f"{part.points:.1f}/{part.max_points:.1f}", transform=ax.transAxes, va="center", ha="right", fontsize=8)
    if quality.deductions:
        first = shorten(quality.deductions[0], width=106)
        remaining = f" (+{len(quality.deductions) - 1} in report)" if len(quality.deductions) > 1 else ""
        label, properties = figure_label("\n".join(wrap(first + remaining, 57)))
        ax.text(0.01, 0.105, label, transform=ax.transAxes, fontsize=7.5, va="center", color="0.32", **properties)


def _header(figure: "Figure", result: AESWResult, title: str, *, compact: bool) -> None:
    sample, props = figure_label(shorten(_sample_name(result), width=86 if compact else 110))
    figure.text(0.068, 0.971, title, fontsize=14 if compact else 18, fontweight="bold", va="top")
    figure.text(0.941, 0.968 if compact else 0.971, f"{result.status.value} · {result.confidence_score.score:.0f}/100",
                ha="right", va="top", fontsize=9 if compact else 10,
                bbox={"facecolor": "0.93", "edgecolor": "none", "boxstyle": "round,pad=0.35"})
    figure.text(0.068, 0.915 if compact else 0.939, sample, fontsize=9, color="0.29", va="top", wrap=True, **props)
    line = _status_line(result)
    if compact:
        line = "\n".join(wrap(line, 101, break_long_words=False))
    figure.text(0.068, 0.885 if compact else 0.916, line, fontsize=7.5, va="top", color="0.29")
    if (alerts := _warnings(result)) is not None:
        if compact:
            alerts = "\n".join(piece for original in alerts.splitlines() for piece in wrap(original, 101))
        label, properties = figure_label(alerts)
        figure.text(0.068, 0.045 if compact else 0.022, label, fontsize=7.5, va="bottom", color="0.30", **properties)


def plot_esw(result: AESWResult, kind: PlotKind | str = PlotKind.SUMMARY, *, dpi: int | None = None) -> "Figure":
    """Build a standalone Matplotlib figure. The caller owns the returned figure."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    selected = PlotKind(kind)
    resolution = result.analysis_config.plotting.dpi if dpi is None else PlotConfig(dpi=dpi).dpi
    with publication_style():
        if selected is PlotKind.SUMMARY:
            figure = Figure(figsize=(12.6, 13.1), dpi=resolution, facecolor="white")
            FigureCanvasAgg(figure)
            axes = figure.subplots(4, 2).ravel()
            figure.subplots_adjust(left=0.085, right=0.955, top=0.876, bottom=0.080, wspace=0.29, hspace=0.74)
            for axis, panel in zip(axes, _SUMMARY_PANELS):
                axis.set_title(_TITLES[panel], loc="left", fontsize=9.5, fontweight="bold")
                if panel is PlotKind.DERIVATIVE:
                    _derivative(axis, result, overview=True)
                else:
                    _DRAW[panel](axis, result)
            _quality_panel(axes[-1], result)
            _header(figure, result, "AESW diagnostic overview", compact=False)
        else:
            figure = Figure(figsize=(8.3, 5.5), dpi=resolution, facecolor="white")
            FigureCanvasAgg(figure)
            axis = figure.subplots()
            figure.subplots_adjust(left=0.14, right=0.95, top=0.792, bottom=0.225)
            if selected is PlotKind.RAW:
                _raw(axis, result, all_cycles=True)
            elif selected is PlotKind.EVENTS:
                _events(axis, result, annotations=True)
            else:
                _DRAW[selected](axis, result)
            _header(figure, result, _TITLES[selected], compact=True)
    return figure


def export_esw_plots(
    result: AESWResult,
    output_directory: str | Path,
    *,
    plots: PlotKind | str | Iterable[PlotKind | str] | None = None,
    formats: PlotFormat | str | Iterable[PlotFormat | str] | None = None,
) -> tuple[Path, ...]:
    """Export selected figures. Explicit selections may be used independently of report settings."""
    config = result.analysis_config.plotting
    if plots is None:
        selected = (PlotKind.SUMMARY, *_INDIVIDUAL) if config.export_individual_plots else (PlotKind.SUMMARY,)
    else:
        selection = (plots,) if isinstance(plots, str) else plots
        selected = tuple(dict.fromkeys(PlotKind(item) for item in selection))
        if not selected:
            raise ValueError("select at least one plot")
    if formats is None:
        file_formats = config.formats
    else:
        options = (formats,) if isinstance(formats, str) else formats
        file_formats = PlotConfig(formats=tuple(options)).formats

    directory = Path(output_directory)
    protected = {result.input_report.source_path.resolve()} if result.input_report is not None else set()
    for kind in selected:
        for fmt in file_formats:
            check_output_path(directory / f"{kind.value}.{fmt.value}", protected)
    artifacts = []
    with publication_style():
        for kind in selected:
            figure = plot_esw(result, kind)
            try:
                for fmt in file_formats:
                    path = directory / f"{kind.value}.{fmt.value}"
                    metadata = {} if fmt is PlotFormat.PNG else {"Date": None} if fmt is PlotFormat.SVG else {"CreationDate": None}
                    with atomic_output_path(path) as temporary:
                        figure.savefig(temporary, format=fmt.value, dpi=config.dpi, metadata=metadata)
                    artifacts.append(path)
            finally:
                figure.clear()
    return tuple(artifacts)
