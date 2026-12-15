"""Batch-level overview figures for the HTS pipeline.

Three figure types, all in the publication-ready grayscale style from
`plotting/style.py`:

1. ``window_panorama`` — ESW intervals for all formulations on the Fc/Fc⁺ scale.
2. ``routing_distribution`` — pipeline-status frequency bar chart.
3. ``confidence_scatter`` — AESW vs Fc confidence scatter with routing thresholds.

Each function returns a list of paths that were written, one per requested
format.  None of these functions modify any result object.
"""

from __future__ import annotations

from pathlib import Path

from .models import HtsFormulationResult, PipelineStatus


_STATUS_ORDER = [
    PipelineStatus.READY_FOR_MODELING,
    PipelineStatus.PROVISIONAL,
    PipelineStatus.NEEDS_HUMAN_REVIEW,
    PipelineStatus.NEEDS_RETEST,
    PipelineStatus.DATA_ERROR,
]

_STATUS_LABEL = {
    PipelineStatus.READY_FOR_MODELING: "Ready",
    PipelineStatus.PROVISIONAL: "Provisional",
    PipelineStatus.NEEDS_HUMAN_REVIEW: "Human review",
    PipelineStatus.NEEDS_RETEST: "Needs retest",
    PipelineStatus.DATA_ERROR: "Data error",
}

_STATUS_HATCH = {
    PipelineStatus.READY_FOR_MODELING: "",
    PipelineStatus.PROVISIONAL: "//",
    PipelineStatus.NEEDS_HUMAN_REVIEW: "xx",
    PipelineStatus.NEEDS_RETEST: "..",
    PipelineStatus.DATA_ERROR: "\\\\",
}


def window_panorama(
    results: tuple[HtsFormulationResult, ...],
    output_dir: Path,
    formats: tuple[str, ...] = ("png",),
    *,
    dpi: int = 180,
) -> list[Path]:
    """Stability-window interval chart on the Fc/Fc⁺ scale."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        from ..plotting.style import figure_label, publication_style
    except ModuleNotFoundError:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # Collect plot-ready items.
    items: list[dict] = []
    for result in results:
        label = result.formulation_id
        status = result.pipeline_status

        # First formal window.
        ox_first = result.formal_value("oxidation", sustained=False)
        red_first = result.formal_value("reduction", sustained=False)
        ox_first_p = result.provisional_value("oxidation", sustained=False)
        red_first_p = result.provisional_value("reduction", sustained=False)

        # Sustained formal window.
        ox_sus = result.formal_value("oxidation", sustained=True)
        red_sus = result.formal_value("reduction", sustained=True)

        # OUT_OF_RANGE one-sided limits from raw.
        ox_raw = result.first_window.raw.oxidation if result.first_window else None
        red_raw = result.first_window.raw.reduction if result.first_window else None

        items.append({
            "label": label, "status": status,
            "ox_first": ox_first, "red_first": red_first,
            "ox_first_p": ox_first_p, "red_first_p": red_first_p,
            "ox_sus": ox_sus, "red_sus": red_sus,
            "ox_raw": ox_raw, "red_raw": red_raw,
        })

    if not items:
        return written

    with publication_style():
        fig, ax = plt.subplots(figsize=(8, max(3, len(items) * 0.6)))

        y_ticks, y_labels = [], []
        for y_pos, item in enumerate(reversed(items)):
            label = item["label"]
            status = item["status"]
            hatch = _STATUS_HATCH[status]

            # Draw formal sustained window if available.
            if item["ox_sus"] is not None and item["red_sus"] is not None:
                ax.barh(y_pos, item["ox_sus"] - item["red_sus"], left=item["red_sus"],
                        height=0.5, hatch=hatch, edgecolor="0.0",
                        facecolor="0.85" if hatch else "0.75")

            # Draw first formal window on top (narrower bar).
            if item["ox_first"] is not None and item["red_first"] is not None:
                ax.barh(y_pos, item["ox_first"] - item["red_first"], left=item["red_first"],
                        height=0.3, edgecolor="0.0", facecolor="0.3")

            # Draw provisional with dashed outline.
            if item["ox_first_p"] is not None and item["red_first_p"] is not None:
                ax.barh(y_pos, item["ox_first_p"] - item["red_first_p"],
                        left=item["red_first_p"], height=0.3,
                        edgecolor="0.4", facecolor="0.6", linestyle="--", linewidth=0.6)

            # One-sided arrow for OUT_OF_RANGE boundaries.
            if item["red_raw"] is not None and item["red_raw"].limit is not None:
                ax.annotate("", xy=(item["red_raw"].limit.potential_v - 0.05, y_pos),
                            xytext=(item["red_raw"].limit.potential_v + 0.1, y_pos),
                            arrowprops=dict(arrowstyle="->", color="0.3"))
            if item["ox_raw"] is not None and item["ox_raw"].limit is not None:
                ax.annotate("", xy=(item["ox_raw"].limit.potential_v + 0.05, y_pos),
                            xytext=(item["ox_raw"].limit.potential_v - 0.1, y_pos),
                            arrowprops=dict(arrowstyle="->", color="0.3"))

            y_ticks.append(y_pos)
            flabel, fprops = figure_label(label)
            y_labels.append(flabel)

        ax.set_yticks(y_ticks)
        ax.set_yticklabels(y_labels, fontsize=7)
        xlabel, xprops = figure_label("Potential vs. Fc/Fc\u207a (V)")
        ax.set_xlabel(xlabel, **xprops)
        title, tprops = figure_label("Electrochemical Stability Window (ESW) Overview\n(Synthetic Data)")
        ax.set_title(title, fontsize=9, **tprops)
        ax.axvline(0, color="0.4", linewidth=0.5, linestyle="--")
        fig.tight_layout()

        for fmt in formats:
            path = output_dir / f"window_panorama.{fmt}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            written.append(path)
        plt.close(fig)

    return written


def routing_distribution(
    results: tuple[HtsFormulationResult, ...],
    output_dir: Path,
    formats: tuple[str, ...] = ("png",),
    *,
    dpi: int = 180,
) -> list[Path]:
    """Bar chart of how many formulations reached each pipeline status."""
    try:
        import matplotlib.pyplot as plt
        from ..plotting.style import figure_label, publication_style
    except ModuleNotFoundError:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)

    counts = {status: 0 for status in _STATUS_ORDER}
    for result in results:
        counts[result.pipeline_status] = counts.get(result.pipeline_status, 0) + 1
    statuses = [s for s in _STATUS_ORDER if counts[s] > 0]
    values = [counts[s] for s in statuses]
    labels = [_STATUS_LABEL[s] for s in statuses]
    hatches = [_STATUS_HATCH[s] for s in statuses]

    written: list[Path] = []
    if not statuses:
        return written

    with publication_style():
        fig, ax = plt.subplots(figsize=(6, 3))
        bars = ax.bar(range(len(statuses)), values, edgecolor="0.0", facecolor="0.75")
        for bar, hatch in zip(bars, hatches):
            bar.set_hatch(hatch)
        ax.set_xticks(range(len(statuses)))
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ylabel, yprops = figure_label("Number of formulations")
        ax.set_ylabel(ylabel, **yprops)
        title, tprops = figure_label("Pipeline Status Distribution\n(Synthetic Data)")
        ax.set_title(title, fontsize=9, **tprops)
        for i, v in enumerate(values):
            ax.text(i, v + 0.05, str(v), ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        for fmt in formats:
            path = output_dir / f"routing_distribution.{fmt}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            written.append(path)
        plt.close(fig)

    return written


def confidence_scatter(
    results: tuple[HtsFormulationResult, ...],
    output_dir: Path,
    formats: tuple[str, ...] = ("png",),
    *,
    aesw_threshold: float = 75.0,
    fc_threshold: float = 75.0,
    dpi: int = 180,
) -> list[Path]:
    """AESW vs Fc confidence scatter, coloured by pipeline status."""
    try:
        import matplotlib.pyplot as plt
        from ..plotting.style import figure_label, publication_style
    except ModuleNotFoundError:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    aesw_scores, fc_scores, statuses, levels = [], [], [], []
    for result in results:
        aesw_c = result.aesw_confidence
        fc_c = result.fc_confidence
        if aesw_c is None or fc_c is None:
            continue
        aesw_scores.append(aesw_c)
        fc_scores.append(fc_c)
        statuses.append(result.pipeline_status)
        levels.append(result.fc_evidence_level or 0)

    if not aesw_scores:
        return written

    # Map status to marker shape.
    markers = {
        PipelineStatus.READY_FOR_MODELING: "o",
        PipelineStatus.PROVISIONAL: "s",
        PipelineStatus.NEEDS_HUMAN_REVIEW: "^",
        PipelineStatus.NEEDS_RETEST: "v",
        PipelineStatus.DATA_ERROR: "x",
    }
    gray = {
        PipelineStatus.READY_FOR_MODELING: "0.1",
        PipelineStatus.PROVISIONAL: "0.4",
        PipelineStatus.NEEDS_HUMAN_REVIEW: "0.2",
        PipelineStatus.NEEDS_RETEST: "0.5",
        PipelineStatus.DATA_ERROR: "0.7",
    }

    with publication_style():
        fig, ax = plt.subplots(figsize=(5, 5))
        for x, y, status, level in zip(aesw_scores, fc_scores, statuses, levels):
            ax.scatter(x, y, marker=markers[status], c=gray[status],
                       s=30 + 10 * level, edgecolors="none", alpha=0.85)
        ax.axvline(aesw_threshold, color="0.4", linewidth=0.6, linestyle="--", label=f"AESW ≥ {aesw_threshold}")
        ax.axhline(fc_threshold, color="0.4", linewidth=0.6, linestyle=":", label=f"Fc ≥ {fc_threshold}")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        xlabel, xprops = figure_label("AESW confidence (0–100)")
        ylabel, yprops = figure_label("Fc confidence (0–100)")
        ax.set_xlabel(xlabel, **xprops)
        ax.set_ylabel(ylabel, **yprops)
        title, tprops = figure_label("Confidence Joint Distribution\n(Synthetic Data)")
        ax.set_title(title, fontsize=9, **tprops)

        from matplotlib.lines import Line2D
        handles = [
            Line2D([0], [0], marker=markers[s], color="w", markerfacecolor=gray[s],
                   markersize=6, label=_STATUS_LABEL[s])
            for s in _STATUS_ORDER
        ]
        ax.legend(handles=handles, fontsize=7, loc="lower right")
        fig.tight_layout()
        for fmt in formats:
            path = output_dir / f"confidence_scatter.{fmt}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            written.append(path)
        plt.close(fig)

    return written


def export_batch_figures(
    results: tuple[HtsFormulationResult, ...],
    output_dir: Path,
    formats: tuple[str, ...] = ("png",),
    *,
    aesw_threshold: float = 75.0,
    fc_threshold: float = 75.0,
    dpi: int = 180,
) -> list[Path]:
    """Generate all three overview figures in one call."""
    all_written: list[Path] = []
    all_written.extend(window_panorama(results, output_dir, formats, dpi=dpi))
    all_written.extend(routing_distribution(results, output_dir, formats, dpi=dpi))
    all_written.extend(confidence_scatter(results, output_dir, formats,
                                          aesw_threshold=aesw_threshold,
                                          fc_threshold=fc_threshold, dpi=dpi))
    return all_written
