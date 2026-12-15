"""Generate a minimal, readable HTS pipeline flowchart."""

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
    "note": "#ECEFF1",
}


def _text(ax, x, y, s, *, ha="center", va="top", **kwargs):
    label, font_kwargs = figure_label(s)
    return ax.text(x, y, label, ha=ha, va=va, **{**font_kwargs, **kwargs})


def box(ax, x, y, w, h, title, lines, color, fs=12, tfs=14):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.02",
        linewidth=1.5, edgecolor=EDGE, facecolor=color,
    )
    ax.add_patch(patch)
    _text(ax, x + w / 2, y + h - 0.05, title, va="top",
          fontsize=tfs, fontweight="bold", color="#111111")
    for i, line in enumerate(lines):
        _text(ax, x + w / 2, y + h - 0.14 - i * 0.08, line,
              va="top", fontsize=fs, color="#222222")
    return patch


def arrow(ax, x1, y1, x2, y2, color=EDGE, lw=2.0, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=18,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=3, shrinkB=3,
    ))


def main(out_path):
    with publication_style({"font.size": 12}):
        fig, ax = plt.subplots(figsize=(10, 12), dpi=200)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 12)
        ax.axis("off")
        fig.patch.set_facecolor(BG)

        _text(ax, 5.0, 11.85, "HTS 筛选流水线", va="top",
              fontsize=20, fontweight="bold")
        _text(ax, 5.0, 11.55, "AESW × Fc/Fc⁺ 双模块联调",
              va="top", fontsize=13, color="#555555")

        # ---- Vertical flow, centered ----
        box(ax, 3.5, 10.6, 3.0, 0.6, "批次清单",
            ["CSV / JSON / YAML"], COLORS["input"], fs=11, tfs=13)
        arrow(ax, 5.0, 10.6, 5.0, 10.25)

        box(ax, 3.5, 9.7, 3.0, 0.6, "分组 FormulationBundle",
            ["formulation_id + calibration_group_id"], COLORS["input"], fs=11, tfs=13)
        arrow(ax, 5.0, 9.7, 5.0, 9.35)

        box(ax, 1.5, 8.3, 7.0, 0.9, "Phase 1 · 门控检查",
            ["阻断：无AESW / 污染 / 配方或参比不匹配", "警告：无Fc / 温度差 / QRE漂移"],
            COLORS["gate"], fs=11)
        arrow(ax, 5.0, 9.35, 5.0, 8.75)

        # ---- Two modules side by side ----
        y_mod = 6.5
        box(ax, 0.8, y_mod, 4.0, 1.4, "AESW 模块",
            ["analyze_esw()", "StabilityWindow", "PASS/REVIEW/FAIL/OUT_OF_RANGE"],
            COLORS["module"], fs=11, tfs=13)
        box(ax, 5.2, y_mod, 4.0, 1.4, "Fc 模块",
            ["analyze_fc_peaks()", "e_half_v / e_li_vs_fc_v", "evidence_level 0–3"],
            COLORS["module"], fs=11, tfs=13)
        arrow(ax, 4.0, 8.3, 2.8, y_mod + 1.4, rad=0.15)
        arrow(ax, 6.0, 8.3, 7.2, y_mod + 1.4, rad=-0.15)

        _text(ax, 5.0, y_mod - 0.12,
              "Fc 证据：0=单曲线 · 1=含空白 · 2=浓度梯度 · 3=浓度+扫速",
              va="top", fontsize=10, color="#7A5C00",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFDE7",
                        edgecolor="#E0C060", lw=0.8))

        # ---- Calibration ----
        y_cal = 4.8
        box(ax, 1.5, y_cal, 7.0, 1.3, "Phase 3 · 电位标定",
            ["同参比: E−E_mid ｜ Li/Li⁺: E−E_Fc_vs_Li ｜ 其他: unavailable",
             "reference_calibration_* → e_li_vs_fc_v",
             "σ_cal = √(σ_AESW² + σ_Fc²)"],
            COLORS["calib"], fs=11)
        arrow(ax, 2.8, y_mod, 3.5, y_cal + 1.3, rad=0.1)
        arrow(ax, 7.2, y_mod, 6.5, y_cal + 1.3, rad=-0.1)

        # ---- Routing ----
        y_rt = 3.0
        box(ax, 1.5, y_rt, 7.0, 1.4, "Phase 4 · 五级路由",
            ["DATA_ERROR → 错误日志    NEEDS_RETEST → 补测",
             "NEEDS_HUMAN_REVIEW → 复核    PROVISIONAL → 暂定",
             "READY_FOR_MODELING → 建模"],
            COLORS["route"], fs=11)
        arrow(ax, 5.0, y_cal, 5.0, y_rt + 1.4)

        # ---- Outputs ----
        y_out = 1.0
        box(ax, 1.5, y_out, 7.0, 1.4, "输出与复核",
            ["export_batch → CSV/JSON/Parquet/XLSX", "export_modeling_ready → ML/BO",
             "review_queue → decisions → apply_review_decisions"],
            COLORS["out"], fs=11)
        arrow(ax, 5.0, y_rt, 5.0, y_out + 1.4)

        _text(ax, 5.0, 0.6,
              "缺失数据→unavailable，绝不编造；阈值可配，须实测标定",
              va="top", fontsize=11, color="#555555", style="italic")

        fig.savefig(out_path, bbox_inches="tight", facecolor=BG)
        plt.close(fig)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "hts_pipeline_flow.png"
    main(out)
