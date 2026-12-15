"""Generate a minimal HTS pipeline flowchart — largest possible fonts."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from echem_screening.plotting.style import figure_label, publication_style

BG = "#FFFFFF"
EDGE = "#333333"

COLORS = {
    "input": "#E8F0FE",
    "gate": "#FDECEA",
    "module": "#E8F5E9",
    "calib": "#FFF4E0",
    "route": "#F3E8FD",
    "out": "#E0F2F1",
}


def _text(ax, x, y, s, *, ha="center", va="top", **kwargs):
    label, font_kwargs = figure_label(s)
    return ax.text(x, y, label, ha=ha, va=va, **{**font_kwargs, **kwargs})


def box(ax, x, y, w, h, title, lines, color, fs=14, tfs=16):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.02",
        linewidth=2.0, edgecolor=EDGE, facecolor=color,
    )
    ax.add_patch(patch)
    _text(ax, x + w / 2, y + h - 0.08, title, va="top",
          fontsize=tfs, fontweight="bold", color="#111111")
    for i, line in enumerate(lines):
        _text(ax, x + w / 2, y + h - 0.20 - i * 0.10, line,
              va="top", fontsize=fs, color="#222222")
    return patch


def arrow(ax, x1, y1, x2, y2, color=EDGE, lw=2.5, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=20,
        linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=3, shrinkB=3,
    ))


def main(out_path):
    with publication_style({"font.size": 14}):
        fig, ax = plt.subplots(figsize=(8, 10), dpi=200)
        ax.set_xlim(0, 8)
        ax.set_ylim(0, 10)
        ax.axis("off")
        fig.patch.set_facecolor(BG)

        _text(ax, 4.0, 9.85, "HTS 筛选流水线", va="top",
              fontsize=22, fontweight="bold")
        _text(ax, 4.0, 9.50, "AESW × Fc/Fc⁺", va="top",
              fontsize=16, color="#555555")

        # Vertical flow
        box(ax, 2.5, 8.6, 3.0, 0.55, "批次清单",
            ["CSV / JSON / YAML"], COLORS["input"], fs=12, tfs=14)
        arrow(ax, 4.0, 8.6, 4.0, 8.28)

        box(ax, 2.5, 7.8, 3.0, 0.55, "分组",
            ["formulation_id"], COLORS["input"], fs=12, tfs=14)
        arrow(ax, 4.0, 7.8, 4.0, 7.48)

        box(ax, 1.5, 6.6, 5.0, 0.7, "门控检查",
            ["阻断：无AESW/污染/不匹配  警告：无Fc/温度/漂移"],
            COLORS["gate"], fs=12)
        arrow(ax, 4.0, 7.48, 4.0, 7.32)

        # Two modules
        y_mod = 5.0
        box(ax, 0.8, y_mod, 3.0, 1.2, "AESW 模块",
            ["analyze_esw()", "StabilityWindow", "PASS/REVIEW/FAIL"],
            COLORS["module"], fs=12, tfs=14)
        box(ax, 4.2, y_mod, 3.0, 1.2, "Fc 模块",
            ["analyze_fc_peaks()", "e_half_v", "evidence 0–3"],
            COLORS["module"], fs=12, tfs=14)
        arrow(ax, 3.0, 6.6, 2.3, y_mod + 1.2, rad=0.2)
        arrow(ax, 5.0, 6.6, 5.7, y_mod + 1.2, rad=-0.2)

        # Calibration
        y_cal = 3.6
        box(ax, 1.5, y_cal, 5.0, 1.0, "电位标定",
            ["E_vs_Fc = E − E_mid 或 E − E_Fc_vs_Li", "σ_cal = √(σ_AESW² + σ_Fc²)"],
            COLORS["calib"], fs=12)
        arrow(ax, 2.3, y_mod, 3.0, y_cal + 1.0, rad=0.15)
        arrow(ax, 5.7, y_mod, 5.0, y_cal + 1.0, rad=-0.15)

        # Routing
        y_rt = 2.2
        box(ax, 1.5, y_rt, 5.0, 1.1, "五级路由",
            ["READY_FOR_MODELING → 建模", "PROVISIONAL → 暂定", "NEEDS_REVIEW → 复核", "NEEDS_RETEST → 补测", "DATA_ERROR → 错误"],
            COLORS["route"], fs=11)
        arrow(ax, 4.0, y_cal, 4.0, y_rt + 1.1)

        # Output
        box(ax, 1.5, 0.6, 5.0, 1.2, "输出",
            ["export_batch → CSV/JSON/XLSX", "review_queue → 人工复核"],
            COLORS["out"], fs=12, tfs=14)
        arrow(ax, 4.0, y_rt, 4.0, 1.8)

        _text(ax, 4.0, 0.3,
              "缺失数据→unavailable，绝不编造",
              va="top", fontsize=12, color="#555555", style="italic")

        fig.savefig(out_path, bbox_inches="tight", facecolor=BG)
        plt.close(fig)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "hts_pipeline_flow.png"
    main(out)
