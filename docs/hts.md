# HTS 双模块联调流水线

Gemini-CV HTS 流水线将 AESW 表观稳定窗口分析与 Fc/Fc⁺ 内标电位标定结合为一个批量流程，自动输出可对接下游机器学习（ML）或贝叶斯优化（BO）的平台级汇总表，并将疑难样品分流至人工复核队列。

> **注意** 本文档中所有示例数据均由模拟器生成（Synthetic Data）。模拟结果仅用于验证算法行为，不能替代真实电化学实验；配置阈值为工程起始值，须以实测数据重新标定。

---

## 目录

1. [数据流与模块结构](#数据流与模块结构)
2. [快速开始](#快速开始)
3. [清单 Schema](#清单-schema)
4. [配置参考](#配置参考)
5. [五级状态路由](#五级状态路由)
6. [电位标定规则](#电位标定规则)
7. [人工复核流程](#人工复核流程)
8. [汇总表字段数据字典](#汇总表字段数据字典)
9. [CLI 命令](#cli-命令)
10. [Python API](#python-api)
11. [已知限制](#已知限制)

---

## 数据流与模块结构

```
批次清单（CSV / JSON / YAML）
   ↓ manifest.py 解析，路径校验，角色校验
FormulationBundle（按 formulation_id 分组）
   ↓
  AESW 分析 ─────── AESWResult（边界、质量分、状态）
  Fc 分析 ───────── FcResult（E_mid、证据等级、置信度）
   ↓ gates.py 可比性门控
  标定（calibration.py）─── CalibratedWindow（Fc 标尺电位）
   ↓ routing.py 状态路由
  HtsFormulationResult（pipeline_status + 完整记录）
   ↓
  review.py ──── review_queue/      （人工复核队列）
  export.py ──── summary.csv/json/parquet/xlsx
  figures.py ─── batch_overview/    （3 类总览图）
```

**模块一览**

| 模块 | 职责 |
|---|---|
| `manifest.py` | CSV/JSON/YAML 清单解析，Schema 校验，路径逃逸保护 |
| `bundle.py` | 按 `formulation_id` 分组，读取数据文件 |
| `gates.py` | 防 Fc 污染、可比性核查（参比/温度/QRE 漂移/工作电极）|
| `calibration.py` | `convert_potential`，`calibrate_window`，`FcCalibration` 适配器 |
| `routing.py` | 五级状态机，首匹配规则 + 全匹配记录 |
| `actions.py` | AESW 文本→动作码映射，Fc 动作聚合，去重排序 |
| `pipeline.py` | `run_hts_formulation` 单配方编排 |
| `review.py` | 复核队列写入、决策加载、`apply_review_decisions` |
| `export.py` | CSV/JSON/Parquet/XLSX 批量导出 |
| `figures.py` | 3 类批次总览图（复用 `plotting/style.py`）|
| `cli.py` | `hts run-batch` / `hts apply-review` |

---

## 快速开始

```bash
# 准备好清单文件后，一条命令完成批量分析与导出
uv run hts run-batch batch/manifest.json \
    --export results/summary.csv \
    --review-queue results/review_queue.json

# 人工编辑 review_decisions.json 后回灌
uv run hts apply-review batch/manifest.json \
    --decisions results/review_decisions.json \
    --export results/summary_reviewed.csv
```

---

## 清单 Schema

清单文件支持 CSV、JSON 和 YAML 三种格式，共用同一套字段定义。JSON/YAML 须在顶层包含 `entries` 键，值为条目列表。

| 字段 | 必填 | 说明 |
|---|---|---|
| `file_path` | 是 | 相对清单所在目录的路径，禁止 `../` 逃逸 |
| `formulation_id` | 是 | 配方标识，仅用于分组，不做模糊匹配 |
| `sample_id` | 是 | 样品标识 |
| `batch_id` | 是 | 批次标识 |
| `measurement_role` | 是 | 见下表 |
| `reference_electrode` | 是 | 与文件内声明冲突时报 `METADATA_CONFLICT` |
| `working_electrode` | 是 | 参与可比性核查 |
| `temperature_c` | 是 | 温度（℃） |
| `measurement_timestamp` | 是 | ISO 8601 字符串（如 `2026-01-15T14:30:00`）|
| `fc_concentration_mm` | 角色相关 | `fc_spiked` 须 > 0；`fc_blank` 须 = 0；AESW 角色须缺省或 = 0 |
| `calibration_group_id` | 否 | 缺省时全配方共享同一组标定 |
| `electrode_area_cm2` | 否 | 覆盖文件内声明（冲突时报错）|
| `scan_rate_v_s` | 否 | 覆盖文件内声明（冲突时报错）|
| `aesw_boundary_sigma_v` | 否 | 来自重复实验的 AESW 边界不确定度（V）|
| `reference_calibration_potential_vs_li_v` | 否 | Fc 参比相对 Li/Li⁺ 的实测电位（V）；仅 `fc_spiked`/`fc_blank` 行有效 |
| `reference_calibration_uncertainty_v` | 否 | 参比标定不确定度（V）；缺省为 0 |
| `reference_calibration_basis` | 否 | 标定依据说明（如 "measured vs Li foil in EC/DMC"）|

**`measurement_role` 合法值**

| 值 | 含义 |
|---|---|
| `aesw_anodic` | 阳极 LSV/CV（AESW 分析） |
| `aesw_cathodic` | 阴极 LSV/CV（AESW 分析） |
| `aesw_full_cv` | 完整 CV（AESW 分析，双向） |
| `fc_blank` | Fc 空白（无 Fc 体系，`fc_concentration_mm = 0`）|
| `fc_spiked` | Fc 加标（`fc_concentration_mm > 0`）|

**JSON 清单示例**

```json
{
  "entries": [
    {
      "file_path": "data/F1_anodic.csv",
      "formulation_id": "F1",
      "sample_id": "S1",
      "batch_id": "B2026",
      "measurement_role": "aesw_anodic",
      "reference_electrode": "Ag/Ag+",
      "working_electrode": "glassy_carbon",
      "temperature_c": 25.0,
      "measurement_timestamp": "2026-01-15T10:00:00",
      "calibration_group_id": "G1"
    },
    {
      "file_path": "data/F1_fc_spiked.csv",
      "formulation_id": "F1",
      "sample_id": "S1",
      "batch_id": "B2026",
      "measurement_role": "fc_spiked",
      "reference_electrode": "Ag/Ag+",
      "working_electrode": "glassy_carbon",
      "temperature_c": 25.0,
      "measurement_timestamp": "2026-01-15T10:30:00",
      "fc_concentration_mm": 1.0,
      "calibration_group_id": "G1",
      "reference_calibration_potential_vs_li_v": 3.42,
      "reference_calibration_uncertainty_v": 0.005,
      "reference_calibration_basis": "measured vs Li foil in EC/DMC"
    }
  ]
}
```

---

## 配置参考

默认配置直接使用 `HtsConfig()`，或通过 YAML 文件按需覆盖：

```yaml
routing:
  aesw_confidence_min: 75   # AESW 最低置信度（0-100），低于此值进复核
  fc_confidence_min: 75     # Fc 最低置信度（0-100），低于此值进复核
  method_disagreement_v: 0.100  # AESW 方法分歧阈值（V）
  out_of_range_needs_retest: true  # OUT_OF_RANGE 是否进入补测队列

comparability:
  temperature_tolerance_c: 2.0   # 温度允差（℃）
  qre_drift_hours: 24.0           # QRE 漂移风险时间差（h）
  block_on_working_electrode_mismatch: true  # 工作电极不一致时阻断标定

calibration:
  allow_provisional_as_formal: false  # 是否允许 PROVISIONAL 写入正式字段
  minimum_window_v: 0.0               # 最小有效窗口宽度（V）
```

---

## 五级状态路由

规则按优先级**自上而下首匹配**，每条命中的规则及所有也命中的规则均记录在 `routing.reasons` 中。

| `pipeline_status` | 触发条件（先命中先停） | 分流目标 |
|---|---|---|
| `DATA_ERROR` | 阻断门控（污染/缺少必填字段/配方不匹配/参比不一致）；无 AESW 结果 | 错误日志 |
| `NEEDS_RETEST` | AESW `OUT_OF_RANGE` 或 `FAIL`；Fc `FAIL` 或 `DATA_ERROR` | 补测清单 |
| `NEEDS_HUMAN_REVIEW` | AESW `REVIEW` / `OVERLAPPED` / 方法分歧超阈值；任一模块置信度低于阈值；Fc `AMBIGUOUS`；QRE 漂移风险 | 人工复核队列 |
| `PROVISIONAL` | Fc `PROVISIONAL`；证据等级 ≤ 1；非阻断可比性预警 | 暂定观察池 |
| `READY_FOR_MODELING` | AESW `PASS` + Fc `PASS` + 双置信度 ≥ 阈值 + 可比性通过 | 正式库 / ML-BO |

---

## 电位标定规则

**换算语义**（`convert_potential`）：

| AESW 参比 | Fc 参比 | 换算路径 |
|---|---|---|
| 相同参比 | 相同 | `E_vs_Fc = E − E_mid` |
| Li/Li⁺ | 任意（Fc 有 `e_li_vs_fc_v`）| `E_vs_Fc = E − E_Fc_vs_Li` |
| 其他 | 不同 | 拒绝，记录原因，`calibration_state = unavailable` |

**参比标定（`reference_calibration_*`）**：当 AESW 与 Fc 使用不同参比且均非 Li/Li⁺ 时，须在 `fc_spiked` 或 `fc_blank` 行声明 `reference_calibration_potential_vs_li_v`（V）与 `reference_calibration_uncertainty_v`（V）。Fc 模块据此计算 `e_li_vs_fc_v`，HTS 流水线再用它完成换算。缺失时标定结果为 `unavailable`，不会假设偏移值。

**字段写入规则**：

- Fc `PASS` 且可比性通过 → 写 `*_vs_fc`（正式）
- Fc `PROVISIONAL` → 只写 `*_vs_fc_provisional`，正式字段置空
- Fc `AMBIGUOUS/FAIL/DATA_ERROR` / 可比性阻断 → 全部置空，保留原始电位和 `reference_electrode`

**不确定度**：σ_cal = √(σ_AESW² + σ_Fc²)，任一分量缺失则标 `partial/unavailable`，不编造占位值。

---

## 人工复核流程

1. **生成队列**：`hts run-batch` 加 `--review-queue queue.json`，或 Python 调用 `write_review_queue(results, path)`。
2. **编辑决策**：复制 `queue.json` 为 `review_decisions.json`，逐条填写：

```json
{
  "entries": [
    {
      "formulation_id": "F1",
      "pipeline_status": "NEEDS_HUMAN_REVIEW",
      "routing_destination": "review_queue",
      "reasons": ["a module confidence is below the configured threshold"],
      "candidates": [],
      "warnings": [],
      "status": "APPROVED",
      "decision": "APPROVE_AS_IS",
      "reviewer": "researcher@lab.example",
      "reviewed_at": "2026-01-15T16:00:00",
      "review_note": "peak shape confirmed by visual inspection"
    }
  ]
}
```

3. **回灌**：`hts apply-review manifest.json --decisions review_decisions.json --export summary_reviewed.csv`

**决策动作**

| `decision` | 含义 |
|---|---|
| `APPROVE_AS_IS` | 确认算法结果可用 |
| `SELECT_FC_CANDIDATE` | 指定 `selected_pair_id`，重新标定 |
| `OVERRIDE_BOUNDARY` | 手动填写 `override_reduction_v`/`override_oxidation_v` |
| `REJECT_TO_RETEST` | 退回重测 |

原始记录**永不覆盖**；决策保留在结果的 `diagnostics["review"]` 中。

---

## 汇总表字段数据字典

以下所有电位单位为 V；置信度为 0–100；窗口宽度为 V。

### 溯源与状态字段

| 字段 | 说明 |
|---|---|
| `formulation_id` | 配方标识 |
| `pipeline_status` | 五级状态（`READY_FOR_MODELING` / `PROVISIONAL` / `NEEDS_HUMAN_REVIEW` / `NEEDS_RETEST` / `DATA_ERROR`）|
| `calibration_mode` | `shared`（共享标定）/ `split_anodic_cathodic`（阳/阴极独立标定）/ `none` |
| `calibration_state` | `formal`（已正式标定）/ `provisional`（暂定）/ `blocked`（门控阻断）/ `unavailable` |
| `aesw_status` | AESW 模块状态（`PASS/REVIEW/FAIL/OUT_OF_RANGE`）|
| `aesw_confidence` | AESW 置信度（0–100） |
| `fc_status` | Fc 模块状态（`PASS/PROVISIONAL/AMBIGUOUS/FAIL/DATA_ERROR`）|
| `fc_confidence` | Fc 置信度（0–100，Fc 模块原值乘 100）|
| `fc_evidence_level` | Fc 证据等级（0=单曲线，1=含空白，2=浓度梯度，3=浓度+扫速）|
| `reference_electrode` | 仪器报告的参比电极标签 |
| `is_human_reviewed` | 是否已经人工复核（`True/False`）|

### 电位与窗口字段

列名约定：`*_raw` 为原始仪器参比标尺，`*_vs_fc` 为 Fc 标尺正式值，`*_vs_fc_provisional` 为暂定值。

| 字段 | 说明 |
|---|---|
| `first_reduction_raw_v` | 首次反应阴极边界（原始参比，V） |
| `first_reduction_vs_fc_v` | 首次反应阴极边界（Fc 标尺，V；仅正式标定时填充）|
| `first_reduction_vs_fc_provisional_v` | 首次反应阴极边界（Fc 标尺暂定值，V）|
| `first_oxidation_raw_v` | 首次反应阳极边界（原始参比，V） |
| `first_oxidation_vs_fc_v` | 首次反应阳极边界（Fc 标尺，V）|
| `first_oxidation_vs_fc_provisional_v` | 首次反应阳极边界（Fc 标尺暂定值，V）|
| `sustained_reduction_raw_v` | 持续反应阴极边界（同上）|
| `sustained_reduction_vs_fc_v` | 持续反应阴极边界（Fc 标尺）|
| `sustained_oxidation_raw_v` | 持续反应阳极边界（同上）|
| `sustained_oxidation_vs_fc_v` | 持续反应阳极边界（Fc 标尺）|
| `window_width_vs_fc_v` | 首次窗口宽度（Fc 标尺，V）|
| `window_width_vs_fc_provisional_v` | 首次窗口宽度（Fc 标尺暂定值，V）|
| `e_li_vs_fc_v` | Fc 对 Li/Li⁺ 的参比换算值（V；需 `e_li_vs_fc_v` 已由 Fc 模块发布）|

### 不确定度字段

| 字段 | 说明 |
|---|---|
| `sigma_cal_v` | 合成标定不确定度 σ_cal（V；缺一分量则为 None）|
| `uncertainty_status` | `complete`（两个分量均可用）/ `partial`（仅一个）/ `unavailable` |

### 诊断与动作字段

| 字段 | 说明 |
|---|---|
| `review_reasons` | 触发当前路由状态的具体规则（分号分隔）|
| `warnings` | AESW 与 Fc 模块产生的全部警告（分号分隔）|
| `actions` | 聚合后的补测建议（`动作码:原因` 格式，分号分隔）|

---

## CLI 命令

```bash
# 批量分析 + 导出 + 生成复核队列
hts run-batch manifest.json \
    --export results/summary.csv \
    --format csv \
    --review-queue results/queue.json

# 回灌人工决策
hts apply-review manifest.json \
    --decisions results/decisions.json \
    --export results/summary_reviewed.csv
```

CLI 退出码：`0` 正常完成，`1` 有文件读取错误，`2` 配置或参数错误。

---

## Python API

```python
from echem_screening.hts_pipeline import (
    HtsConfig, load_hts_config, load_bundles, run_hts_formulation,
    write_review_queue, apply_review_decisions, export_batch,
)
from echem_screening.hts_pipeline.figures import export_batch_figures

# 加载配置
config = load_hts_config("configs/hts.yaml")  # 或直接 HtsConfig()

# 加载清单与数据
loaded = load_bundles("batch/manifest.json")

# 单配方分析
result = run_hts_formulation(loaded.bundles[0], config)
print(result.pipeline_status, result.aesw_status, result.fc_status)
print(result.formal_value("oxidation", sustained=True))

# 批量分析
results = tuple(run_hts_formulation(b, config) for b in loaded.bundles)

# 导出
export_batch(results, "results/summary.csv", "csv")
write_review_queue(results, "results/queue.json")

# 生成总览图
export_batch_figures(results, "results/figures/", ("png", "svg"))

# 回灌复核决策
updated = apply_review_decisions(results, "results/decisions.json")
```

---

## 已知限制

- **模拟数据不替代真实实验**：所有单元测试和示例均使用 `tests/fc_simulator.py` 生成的合成 CV 曲线。阈值（置信度、温度、QRE 漂移时间等）均为工程起始值，须以实测批次数据重新标定。
- **σ_AESW 通道**：AESW 模块本身不输出边界不确定度，须通过清单的 `aesw_boundary_sigma_v` 字段手动提供重复实验数据；缺失时标定不确定度为 `partial`。
- **不同参比无自动换算**：若 AESW 与 Fc 使用了不同且均非 Li/Li⁺ 的参比电极，流水线不会假设任何偏移值，标定结果置 `unavailable`；须在清单中声明 `reference_calibration_potential_vs_li_v` 等字段，由 Fc 模块发布 `e_li_vs_fc_v` 后方可完成换算。
- **证据等级上限**：Fc 证据等级 2（浓度梯度）和 3（浓度+扫速）要求至少两个非零浓度的 `fc_spiked` 条目和至少两个不同 `scan_rate_v_s` 的条目。单浓度单扫速的配方最高只能到等级 1（含空白），置信度上限受限。
- **Parquet 导出**：需要可选依赖 `pyarrow`，安装命令：`uv add pyarrow`。
- **Windows 控制台**：在中文编码（GBK/CP936）的 Windows 终端中运行时，请在脚本开头设置 `sys.stdout.reconfigure(encoding="utf-8")`，或将终端切换到 UTF-8 代码页（`chcp 65001`）。
- **人工决策的再标定**：`SELECT_FC_CANDIDATE` 目前记录 `selected_pair_id` 并保留在审计轨迹中；以指定峰对重新计算标定值需要在 `apply_review_decisions` 中扩展换算逻辑（阶段三 roadmap 项）。
