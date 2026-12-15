"""Generate the HTS screening pipeline flowchart as a publication-style figure."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from echem_screening.plotting.style import figure_label, publication_style

# ---------------------------------------------------------------- style

BG = "#FAFAFA"
EDGE = "#333333"

COLORS = {
    "input": "#E8F0FE",      # manifest / bundle
    "gate": "#FDECEA",       # gates (blocking = red tint)
    "module": "#E8F5E9",     # AESW / Fc analysis
    "calib": "#FFF4E0",      # calibration
    "route": "#F3E8FD",      # routing
    "out": "#E0F2F1",        # export / review
    "loop": "#FFF9C4",       # review loop
}


def _text(ax, x, y, s, *, ha="center", va="top", **kwargs):
    label, font_kwargs = figure_label(s)
    return ax.text(x, y, label, ha=ha, va=va, **{**font_kwargs, **kwargs})


def box(ax, x, y, w, h, title, lines, color, fs=9.5, tfs=10.5):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.015",
        linewidth=1.4, edgecolor=EDGE, facecolor=color,
        mutation_aspect=1.0,
    )
    ax.add_patch(patch)
    _text(ax, x + w / 2, y + h - 0.035, title, va="top",
          fontsize=tfs, fontweight="bold", color="#111111")
    for i, line in enumerate(lines):
        _text(ax, x + w / 2, y + h - 0.10 - i * 0.045, line,
              va="top", fontsize=fs, color="#222222")
    return patch


def arrow(ax, x1, y1, x2, y2, color=EDGE, lw=1.6, ls="-", rad=0.0):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=14,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2, shrinkB=2,
    )
    ax.add_patch(a)


def main(out_path):
    with publication_style({"font.size": 9}):
        fig, ax = plt.subplots(figsize=(11.5, 15.5), dpi=200)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 15.5)
        ax.axis("off")
        fig.patch.set_facecolor(BG)

        _text(ax, 5.0, 15.25, "HTS 双模块筛选流水线（AESW × Fc/Fc⁺）",
              va="top", fontsize=15, fontweight="bold")
        _text(ax, 5.0, 14.95, "数据流：清单 → 门控 → 模块分析 → 标定 → 路由 → 输出 → 复核闭环",
              va="top", fontsize=9.5, color="#555555")

        # ---------------- Stage 1: input ----------------
        box(ax, 3.4, 13.9, 3.2, 0.85, "批次清单 Manifest",
            ["CSV / JSON / YAML 三格式", "manifest.py：路径逃逸保护、", "角色校验、浓度一致性校验"],
            COLORS["input"])
        box(ax, 3.4, 12.75, 3.2, 0.85, "FormulationBundle",
            ["仅按 formulation_id +", "calibration_group_id 分组", "禁止文件名相似度配对"],
            COLORS["input"])
        arrow(ax, 5.0, 13.9, 5.0, 13.62)

        # ---------------- Stage 2: gates ----------------
        box(ax, 1.2, 11.55, 7.6, 0.95, "Phase 1 · 结构门控与可比性检查  gates.py",
            ["check_bundle：NO_AESW(阻断) / NO_FC(警告) / AESW_FC_CONTAMINATION(阻断) / DUPLICATE_ROLE(阻断)",
             "compare_pair：FORMULATION/REFERENCE_MISMATCH(阻断) · WORKING_ELECTRODE(阻断可配) · TEMPERATURE/QRE_DRIFT(警告)"],
            COLORS["gate"], fs=9.0)
        arrow(ax, 5.0, 12.75, 5.0, 12.52)

        # ---------------- Stage 3: modules ----------------
        y_mod = 9.9
        box(ax, 0.9, y_mod, 4.0, 1.35, "AESW 模块  analyze_esw()",
            ["StabilityWindow（first / sustained）", "local_peaks 局部峰",
             "status：PASS / REVIEW / FAIL / OUT_OF_RANGE", "confidence_score（0–100）"],
            COLORS["module"])
        box(ax, 5.1, y_mod, 4.0, 1.35, "Fc/Fc⁺ 模块  analyze_fc_peaks()",
            ["e_half_v / e_li_vs_fc_v 中点", "evidence_level 0–3（单曲线/空白/浓度梯度/浓度+扫速）",
             "confidence_score（0–1→×100）", "candidate_scores 峰对候选及评分明细"],
            COLORS["module"])
        arrow(ax, 3.6, 11.55, 2.4, y_mod + 1.35)
        arrow(ax, 6.4, 11.55, 7.6, y_mod + 1.35)

        _text(ax, 5.0, y_mod - 0.12,
              "Fc 证据等级：0=单曲线(上限0.55永不PASS) · 1=含空白 · 2=浓度梯度(≥2非零浓度) · 3=浓度+扫速序列(≥2扫速)",
              va="top", fontsize=8.5, color="#7A5C00",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFDE7", edgecolor="#E0C060", lw=0.8))

        # ---------------- Stage 4: calibration ----------------
        y_cal = 8.1
        box(ax, 1.4, y_cal, 7.2, 1.35, "Phase 3 · 电位标定  calibration.py",
            ["convert_potential：同参比 E−E_mid ｜ AESW=Li/Li⁺ 用 E−E_Fc_vs_Li ｜ 其他参比→unavailable",
             "reference_calibration_*：清单声明实测参比标定 → Fc 模块发布 e_li_vs_fc_v",
             "σ_cal = √(σ_AESW² + σ_Fc²)；缺分量→partial/unavailable，不编造",
             "Fc PASS→*_vs_fc 正式值 ｜ PROVISIONAL→*_vs_fc_provisional ｜ 阻断→置空保留 raw"],
            COLORS["calib"], fs=9.0)
        arrow(ax, 2.9, y_mod, 4.0, y_cal + 1.35)
        arrow(ax, 7.1, y_mod, 6.0, y_cal + 1.35)

        # ---------------- Stage 5: routing ----------------
        y_rt = 5.6
        box(ax, 0.9, y_rt, 8.2, 1.55, "Phase 4 · 五级状态路由  routing.py（自上而下首匹配）",
            ["DATA_ERROR ─ 阻断门控/无AESW → error_log        NEEDS_RETEST ─ OUT_OF_RANGE/FAIL → retest_queue",
             "NEEDS_HUMAN_REVIEW ─ REVIEW/OVERLAPPED/方法分歧/低置信/AMBIGUOUS/QRE漂移 → review_queue",
             "PROVISIONAL ─ Fc暂定/证据≤1/非阻断警告 → provisional_pool        READY_FOR_MODELING ─ 全通过 → modeling",
             "阈值可配：aesw/fc_confidence_min=75 · method_disagreement_v=0.100 · out_of_range_needs_retest"],
            COLORS["route"], fs=9.0)
        arrow(ax, 5.0, y_cal, 5.0, y_rt + 1.55)

        # ---------------- Stage 6: outputs ----------------
        y_out = 3.6
        box(ax, 0.9, y_out, 4.0, 1.15, "导出与图表",
            ["export_batch → CSV/JSON/Parquet/XLSX", "export_modeling_ready（仅READY+已批准）",
             "export_recommended_actions.json", "figures.py 3类总览图（grayscale出版样式）"],
            COLORS["out"], fs=9.0)
        box(ax, 5.1, y_out, 4.0, 1.15, "人工复核闭环  review.py",
            ["write_review_queue → review_decisions.json", "APPROVE_AS_IS / SELECT_FC_CANDIDATE /",
             "OVERRIDE_BOUNDARY / REJECT_TO_RETEST", "apply_review_decisions：原始结果不覆盖，审计入diagnostics"],
            COLORS["out"], fs=9.0)
        arrow(ax, 3.4, y_rt, 2.9, y_out + 1.15)
        arrow(ax, 6.6, y_rt, 7.1, y_out + 1.15)

        # review loop back (dashed, right side)
        arrow(ax, 9.05, y_out + 0.55, 9.35, y_out + 0.55)
        arrow(ax, 9.35, y_out + 0.55, 9.35, 10.4, ls=(0, (4, 3)), color="#B8860B", lw=1.4)
        arrow(ax, 9.35, 10.4, 9.05, 10.4, ls=(0, (4, 3)), color="#B8860B", lw=1.4)
        _text(ax, 9.62, 8.4, "复核决策回灌\n（重新路由）", ha="left", va="center",
              fontsize=8.5, color="#B8860B", rotation=90)

        # ---------------- bottom notes ----------------
        y_note = 2.55
        box(ax, 0.9, y_note, 8.2, 0.8, "下游分流结果",
            ["READY_FOR_MODELING → 正式库 / ML·BO 平台（*_vs_fc_v + σ_cal 完整）",
             "PROVISIONAL → 暂定观察池（*_vs_fc_provisional_v，可作先验不发布）",
             "NEEDS_HUMAN_REVIEW → 复核队列 ｜ NEEDS_RETEST → 补测清单 ｜ DATA_ERROR → 错误日志"],
            "#ECEFF1", fs=9.0)
        arrow(ax, 2.9, y_out, 2.9, y_note + 0.8)
        arrow(ax, 7.1, y_out, 7.1, y_note + 0.8)

        _text(ax, 5.0, 2.15,
              "铁律：缺失数据一律 unavailable/withheld，绝不编造；所有阈值经 configs/hts.example.yaml 可调，须以实测批次重新标定",
              va="top", fontsize=8.8, color="#555555", style="italic")

        fig.savefig(out_path, bbox_inches="tight", facecolor=BG)
        plt.close(fig)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "hts_pipeline_flow.png"
    main(out)
