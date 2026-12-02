# AESW Python API

应用入口位于 `echem_screening.aesw`，共享数据结构和读取器位于 `echem_screening.io`。

## 内存数据

```python
from echem_screening.aesw import analyze_esw, load_config
from echem_screening.io import ElectrochemData, ExperimentMetadata

# time_s、potential_v、current_a 来自同一次采集。
data = ElectrochemData(
    time_s=time_s,
    potential_v=potential_v,
    current_a=current_a,
    cycle=cycle_labels,  # 可省略
    metadata=ExperimentMetadata(
        electrode_area_cm2=0.37,
        scan_rate_v_s=0.1,
        reference_electrode="Li/Li+",
    ),
)
config = load_config("configs/aesw.default.yaml")
result = analyze_esw(data, config)
print(result.status, result.E_ox_first, result.E_ox_sustained)
```

`ElectrochemData` 接收同长度的一维实数序列，时间严格递增。`ExperimentMetadata` 使用 s、V、A、V/s、cm² 和 Ω 对应的规范量纲。输入样本以只读数组保留。每次调用处理一个采集对象，每个分支分别做背景校正。

## 文件、批量和导出

```python
from echem_screening.aesw import (
    analyze_esw_batch, analyze_esw_file, export_esw_batch,
    export_esw_result, load_config, run_esw_batch,
)

config = load_config("configs/aesw.default.yaml")
result = analyze_esw_file("examples/data/01_Synthetic_Data_CV.csv", config)
files = export_esw_result(result, "reports/cv", formats=("json", "xlsx"))

batch = analyze_esw_batch("examples/data", config)
for item in batch.items:
    print(item.source_path.name, item.status, item.error)
exported = export_esw_batch(batch, "reports/all", formats=("json", "csv"))

# 按文件分析后立即导出，可用于较大的批次。
streamed = run_esw_batch("examples/data", config, "reports/streamed", formats="csv")
print(streamed.file_count, streamed.failed_count)
```

| 函数 | 返回值与行为 |
|---|---|
| `analyze_esw(data, config)` | `AESWResult`。使用规范内存数据 |
| `analyze_esw_file(file_path, config)` | `AESWResult`。输入契约错误抛出含 `.code` 的 `DataReadError`。已读入但缺面积、扫描不足等情况返回数值分析状态 |
| `analyze_esw_batch(directory, config)` | `BatchResult`。`items` 中的每个条目包含 `AESWResult` 或 `FileError` |
| `export_esw_result(result, output_directory, formats=...)` | 生成文件的 `Path` 元组，包含配置启用的图件 |
| `export_esw_batch(batch, output_directory, formats=...)` | `BatchExportResult`，包含报告路径、文件数、失败数和错误数 |
| `run_esw_batch(directory, config, output_directory, formats=...)` | `BatchExportResult`。边分析边导出，内存中保留汇总数据 |
| `read_electrochem_file(file_path, config=InputConfig())` | `ReadResult`，包含 `data` 和 `report`。供 Fc/Fc⁺ 等其他分析使用 |

单样品的图件与报告先写入临时目录。批次的汇总文件和 `errors.jsonl` 也作为一组暂存。覆盖已有文件前会备份，发布中途失败时恢复已替换的文件并移除本次新增的文件。如果回滚也遇到文件锁，错误会指出备份目录。

批量导出的单个样品失败时，程序清理该样品新分配的目录，并在汇总中记录 `export_stage`。`failed_count` 含所有 `FAIL`，`error_count` 统计带错误码的流程异常。批量输出目录与输入目录分开使用。重复运行时分配新的样品子目录，并保留既有样品报告。CLI 检查配置文件与最终输出路径是否冲突。Python 调用者可通过 `export_esw_result` 或 `run_esw_batch` 的 `protected_paths` 指定额外的受保护路径。

XLSX 按名称或零基索引选择数据工作表。指定图表页时返回 `INVALID_SHEET`，并列出可选的数据工作表。

### 查看结果

```python
import json
from pathlib import Path

print(result.E_red_first, result.E_ox_first, result.ESW_first)
print(result.E_red_sustained, result.E_ox_sustained, result.ESW_sustained)
for cycle in result.cycles:
    for branch in cycle.branches:
        print(branch.raw.direction, branch.first, branch.sustained)
        for event in branch.events:
            print(event.classification, event.onset_v, event.charge, event.charge_unit)
        for method, estimate in branch.method_results.items():
            print(method, estimate.potential_v, estimate.status)

report = json.loads(Path("reports/cv/report.json").read_text(encoding="utf-8"))
print(report["schema_version"], report["figures"])
```

主要字段包括 `first_window`、`sustained_window`、`local_peaks`、`method_results`、`confidence_score`、`status`、`warnings`、`recommended_action`、`reference_electrode`、`analysis_config`。`cycles` 保留每个分支的预处理序列及 `first_method_results`、`sustained_method_results`，`cycle_comparisons` 记录跨圈变化。边界对象分别记录确认值 `potential_v`、复核候选 `candidate_v` 和单侧 `limit`。JSON 以 `null` 表示无确定值，CSV 和 XLSX 对应为空单元格。

事件保留 `threshold_intervals` 和独立的 `wall_onset_candidate_v`。`terminal_dropout` 记录已具备持续观测宽度但在扫描或恒电位保持末端低于恢复阈值的事件。保持阶段的末次采样用于检查持续反应，首次起点仍依据电位扫描。`max_discarded_fraction` 应用于恒电位保持以前的扫描点。末端掉流时持续边界留空，并保留方向诊断与可确认的首次起点。

`raw_data` 和 `BranchResult.prepared` 在 Python 对象中提供原始采集与诊断数组。结构化文件侧重结果和拟合诊断，输入文件报告及峰表包含源文件和对应原始行号。CSV 一览为 `report.csv`，明细分表包括 `events.csv`、`peaks.csv`、`methods.csv`、`quality.csv`、`sensitivity.csv`、`cycles.csv` 和 `cycle_comparisons.csv` 等；XLSX 将同类表写入独立工作表。

## 独立数值步骤

```python
from echem_screening.aesw import (
    classify_events, detect_derivative, detect_tangent, detect_threshold, prepare_branch,
)
from echem_screening.preprocess import split_scan_branches

branch = split_scan_branches(data, config.preprocess.scan)[0]
metadata = data.metadata.with_defaults(config.metadata)
prepared = prepare_branch(branch, metadata, config)

a = detect_threshold(prepared, config)
b = detect_derivative(prepared, config, potential_range_v=(0.9, 1.6))
c = detect_tangent(prepared, config, potential_range_v=(0.9, 1.6))
events = classify_events(prepared, config)
```

`potential_range_v` 使用仪器参比的 V。A 法可用 `absolute_threshold=` 传入该分支信号单位下的阈值。`BranchPreparationError` 表示选定分支的覆盖、采样或归一化条件不足。共享 `preprocess.signals` 另提供 `uniform_grid()`、`smooth_over_potential()`、`fit_line()` 和 `mad_sigma()`。

## 绘图接口

```python
from echem_screening.aesw import PlotKind, export_esw_plots, plot_esw

figure = plot_esw(result, PlotKind.EVENTS, dpi=300)
try:
    figure.savefig("events.png")
finally:
    figure.clear()

figures = export_esw_plots(
    result,
    "paper_figures",
    plots=("events", "tangent", "sensitivity"),
    formats=("png", "svg", "pdf"),
)
```

`PlotKind` 接受 `summary` 和 10 个分图名称。`plot_esw()` 返回独立的 Matplotlib `Figure`，调用方持有该对象并负责生命周期。`export_esw_plots()` 可直接复用已有结果。省略 `plots` 时使用配置中的总览或总览加全套分图。`echem_screening.plotting.publication_style()` 是供其他模块使用的局部灰阶样式上下文。 [分图清单](../README.md#图件与导出)
