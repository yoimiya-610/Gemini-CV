"""Diagnostic figures for a completed Fc analysis.

The figure is a review aid, not evidence: it shows the measured, background and
corrected signal the verdict was computed from, so a reader can see whether the
baseline and the candidate peaks are plausible. Rendering goes through the
shared `plotting.style` so the typography and the grayscale palette match the
AESW figures, and it uses an Agg canvas directly rather than pyplot.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from ..io._paths import atomic_output_path, check_output_path
from ..plotting.style import figure_label, publication_style
from ..preprocess import ScanDirection
from .config import PlotFormat
from .models import FcResult

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_DIRECTION_STYLE = {ScanDirection.OXIDATION: ("Oxidation", "-", "0.10"), ScanDirection.REDUCTION: ("Reduction", "--", "0.40")}


def _as_formats(formats) -> tuple[PlotFormat, ...]:
    if formats is None:
        return ()
    selection = (formats,) if isinstance(formats, (str, PlotFormat)) else formats
    result = []
    for item in selection:
        value = PlotFormat(item)
        if value not in result:
            result.append(value)
    return tuple(result)


def _summary_header(figure: "Figure", result: FcResult) -> None:
    label, properties = figure_label(f"{result.formulation_id} · Fc/Fc⁺ internal standard")
    figure.text(0.048, 0.955, label, fontsize=13, fontweight="bold", va="top", **properties)
    score = "score n/a" if result.confidence_score is None else f"score {result.confidence_score:.2f}"
    figure.text(0.952, 0.955, f"{result.status.value} · {score} · level {int(result.evidence_level)}",
                ha="right", va="top", fontsize=8.5, color="0.25")
    detail = (
        f"reference {result.reference_electrode or 'unspecified'} · "
        f"E_mid candidate {_millivolt(result.e_mid_candidate_v)} · "
        f"score is a rule-based evidence score, not a probability"
    )
    label, properties = figure_label(detail)
    figure.text(0.048, 0.912, label, fontsize=7.5, color="0.35", va="top", **properties)


def _millivolt(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 1e3:+.2f} mV"


def _signal_panel(axis: "Axes", result: FcResult) -> None:
    """Measured, baseline and corrected signal on the reference scale."""
    if not result.prepared:
        axis.text(0.5, 0.5, "no prepared branch", transform=axis.transAxes, ha="center", va="center",
                  fontsize=8, color="0.4")
        return
    for branch in result.prepared:
        name, style, colour = _DIRECTION_STYLE[branch.direction]
        axis.plot(branch.potential_v, branch.signal, color=colour, linestyle=":", linewidth=0.9,
                  label=f"{name} measured")
        axis.plot(branch.potential_v, branch.signal - branch.corrected, color=colour, linestyle="--",
                  linewidth=0.9, label=f"{name} baseline")
        axis.plot(branch.potential_v, branch.signed_signal, color=colour, linestyle=style, linewidth=1.25,
                  label=f"{name} corrected")
    for index, peak in enumerate(result.native_peaks):
        axis.plot([peak.potential_v], [peak.corrected_signal], marker="o", markersize=4,
                  markerfacecolor="white", markeredgecolor="0.1", markeredgewidth=0.8, linestyle="none",
                  label="candidate peak" if index == 0 else None)
    axis.axvline(0.0, color="0.85", linewidth=0.7, zorder=0)
    axis.set_xlabel("Potential / V vs reported reference")
    axis.set_ylabel(f"Signal / {result.prepared[0].signal_unit}")
    axis.set_title("Background and corrected signal", loc="left", fontsize=9, fontweight="bold")
    axis.legend(fontsize=6.2, ncol=2, loc="upper left")


def _difference_panel(axis: "Axes", result: FcResult) -> None:
    """The blank-subtracted current, with the ranked candidates marked."""
    difference = result.difference
    if difference is None or difference.oxidation is None:
        axis.text(0.5, 0.5, "no comparable blank", transform=axis.transAxes, ha="center", va="center",
                  fontsize=8, color="0.4")
        axis.set_title("Blank difference", loc="left", fontsize=9, fontweight="bold")
        return
    axis.plot(difference.potential_oxidation_v, difference.oxidation, color="0.10", linewidth=1.2,
              label="spiked − blank")
    if difference.reduction is not None and difference.potential_reduction_v is not None:
        axis.plot(difference.potential_reduction_v, -difference.reduction, color="0.40", linestyle="--",
                  linewidth=1.0, label="blank − spiked")
    for candidate in result.candidate_scores[:3]:
        pair = candidate.pair
        axis.axvline(pair.anodic.potential_v, color="0.55", linestyle=":", linewidth=0.7)
        axis.annotate(f"#{candidate.rank}", (pair.anodic.potential_v, 0.0), fontsize=6.5, color="0.35",
                      rotation=90, va="bottom", ha="right")
    axis.axhline(0.0, color="0.85", linewidth=0.7, zorder=0)
    axis.set_xlabel("Potential / V vs reported reference")
    axis.set_ylabel(f"Difference / {result.prepared[0].signal_unit if result.prepared else ''}")
    axis.set_title("Blank difference", loc="left", fontsize=9, fontweight="bold")
    axis.legend(fontsize=6.2, loc="upper left")


def plot_fc(result: FcResult, *, dpi: int | None = None) -> "Figure":
    """Build the diagnostic figure. The caller owns the returned figure."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    resolution = result.analysis_config.plotting.dpi if dpi is None else int(dpi)
    with publication_style():
        figure = Figure(figsize=(10.4, 4.9), dpi=resolution, facecolor="white")
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, 2)
        figure.subplots_adjust(left=0.075, right=0.972, top=0.845, bottom=0.145, wspace=0.24)
        _signal_panel(axes[0], result)
        _difference_panel(axes[1], result)
        _summary_header(figure, result)
    return figure


def export_fc_plots(
    result: FcResult, output_directory: str | Path, *, formats: PlotFormat | str | Iterable[PlotFormat | str] | None = None,
) -> tuple[Path, ...]:
    """Write the diagnostic figure.

    Explicit `formats` are honoured independently of the report setting, so a
    caller can request a figure for one run without changing the configuration.
    """
    settings = result.analysis_config.plotting
    selected = _as_formats(formats) if formats is not None else (settings.formats if settings.enabled else ())
    if not selected:
        return ()
    directory = Path(output_directory)
    dpi = settings.dpi
    written = []
    with publication_style():
        figure = plot_fc(result, dpi=dpi)
    try:
        for item in selected:
            destination = directory / f"fc_summary.{item.value}"
            check_output_path(destination, set())
            with atomic_output_path(destination) as temporary:
                figure.savefig(temporary, format=item.value, dpi=dpi, facecolor="white")
            written.append(destination)
    finally:
        figure.clear()
    return tuple(written)
