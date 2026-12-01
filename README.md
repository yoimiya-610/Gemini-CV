# AESW 表观电化学稳定窗口分析

Gemini-CV 从 CV 或 LSV 曲线提取首次反应与持续反应的电位边界，适用于锂电池电解液的高通量筛选。每个扫描分支单独处理。报告提供反应事件、A/B/C 三种起点、多循环比较、质量评分和诊断图。

## 安装与快速运行

需要 Python 3.11 或更高版本，以及 [uv](https://docs.astral.sh/uv/)。以下命令从仓库根目录运行。

```bash
uv sync --locked --python 3.11
uv run aesw file examples/data/01_Synthetic_Data_CV.csv -c configs/aesw.default.yaml -o reports/cv
uv run aesw batch examples/data -c configs/aesw.default.yaml -o reports/batch
```

单文件默认写入 `<原文件名>.aesw/`。批量默认写入输入目录下的 `aesw_results/`，按文件名顺序处理直接子文件。`--format json`、`--format csv` 和 `--format xlsx` 可重复指定，默认输出三种报告。CLI 退出码 `0` 表示批次已处理且无 `FAIL`，`1` 表示至少一个样品失败，`2` 表示配置、路径或运行入口错误。`REVIEW` 与 `OUT_OF_RANGE` 各有诊断含义，均可正常生成报告。

## 输入与参数

| 字段 | 内部单位 | 要求 |
|---|---|---|
| `time` | s | 必需，按采集顺序严格递增 |
| `potential` | V | 必需，沿用仪器参比标尺 |
| `current` | A | 必需，使用带符号的电流 |
| `cycle` | 整数 | 可选，同一编号的记录须连续 |
| `scan_rate` | V/s | 可选，可与分支实测速率核对 |
| `electrode_area` | cm² | 电流密度模式必需，使用工作电极有效几何面积 |
| `reference_electrode` | 文本 | 计算双侧窗口时需明确参比 |
| `ocp`、`uncompensated_resistance` | V、Ω | 可选实验元数据 |
| `ir_compensation_status` | 文本 | `unknown`、`none`、`partial` 或 `applied` |

CSV/TXT 自动识别逗号、分号、制表符、竖线和空白分隔。支持 UTF BOM、UTF-8、GB18030 和显式编码。XLSX 默认读取第一张工作表，可按名称或从零开始的索引选择。表头可写成 `Time (ms)`、`Ewe/mV`、`<I>/µA`。无单位提示时使用规范单位并记录警告。元数据可在列中只填一次，也可通过 YAML 提供。文件与配置同时提供的值需一致。

多词仪器表头可以与空白分隔一起使用。`Potential (mV vs Li/Li+)` 同时声明电位单位和参比。空的可选循环列允许从扫描推断圈号。部分缺失的循环列按 `missing_policy` 处理。

```yaml
metadata:
  electrode_area_cm2: 0.37  # 示例值，分析真实样品时填写实测面积。
  reference_electrode: Li/Li+  # 填写实际参比电极。
input:
  columns: {time: clock, potential: voltage, current: response}
  units: {time: ms, potential: mV, current: µA}
  missing_policy: error
preprocess:
  oxidation_stable_range_v: null
  reduction_stable_range_v: null
```

有少量缺测时，可显式设置 `input.missing_policy: drop` 和 `input.max_missing_fraction`。报告记录被丢弃的原始行；剩余电位缺口仍需通过采样完整性检查。缺少面积时，默认模式返回 `FAIL`。可明确选择电流模式，并提供以 A 表示的自定阈值。

```yaml
mode: current
threshold:
  current_threshold_a: 0.000037
  sensitivity_current_a: [0.00001, 0.000037, 0.0001]
```

上述数值用于说明配置写法。电流模式输出 A 和 C，电流密度模式输出 mA/cm² 和 mC/cm²。iR 电阻和补偿状态随结果保留，计算始终使用仪器报出的电位。

## 起点、反应事件与窗口

- **A 法**使用背景校正信号，默认有效阈值为 `max(0.1 mA/cm², 5σMAD)`，要求连续跨阈至少 30 mV。窗口以 A 法为主判据。
- **B 法**使用背景区一阶导数的中位数和 MAD，确定导数显著增加的位置。**C 法**根据稳定背景与可信线性增长段的两条切线交点给出起点。各方法独立留档，电位差超出默认 100 mV 时触发复核。
- **事件分割**保留每个跨阈区间。`LOCAL_PEAK` 有明确峰后恢复，`SUSTAINED_REACTION` 有末端持续偏离及反向回溯证据。`OVERLAPPED` 表示曲率、包络和拟合提示局部峰叠加在持续反应上。`AMBIGUOUS` 表示现有观测不足以可靠分类。
- **峰形与电荷**使用峰顶部的局部二次拟合估计连续峰位，保存离散索引、突出度、宽度和恢复信息。事件电荷在原采样时间上积分，保留氧化与还原的符号。普通峰宽按突出度的相对高度计算，FWHM 取半突出度。

短间断前的反向回溯起点保存在事件的 `wall_onset_candidate_v` 中。确认边界使用满足连续宽度的 A 法起点。长持续反应在末端掉到恢复阈值以下时，持续边界进入 `REVIEW`，满足 A 法与质量要求的首次起点仍可报告。

| 概念 | 本项目中的含义 |
|---|---|
| 热力学电化学稳定窗口 | 由电解液组分和反应平衡决定，需要独立的热力学证据 |
| 首次反应限制窗口 | 两侧最早可确认的反应跨阈电位之间的区间，可受局部峰限制 |
| 持续反应限制窗口 | 两侧持续反应边界之间的区间，依赖有效阈值和末端观测 |
| 电极钝化及动力学限制 | 电流、峰和起点可随扫速、电极、表面状态及反应历史变化，跨圈衰减仅提供行为线索 |

窗口宽度为 `E_ox − E_red`。只有两侧边界均可靠、实验条件可比较且宽度为正，才填写 `ESW_first` 或 `ESW_sustained`。单向 LSV 只报告实测方向。边界超出有效扫描范围时，`OUT_OF_RANGE` 附带 `> E_max` 或 `< E_min`；`candidate_v` 保存供复核的候选电位。

AESW 是给定实验条件下的操作性表观指标。局部峰、持续反应和跨圈衰减均为曲线行为证据。反应物种、添加剂反应、SEI 机理和保护膜形成需要独立实验确认。0–100 质量分是启发式评分，汇总背景、信噪比、方法一致性、峰后观察、分类及可用重复性证据。将分值用于概率解释需要另行统计校准。

## 图件与导出

每个可读取的样品默认输出一张 `figures/summary.png`。总览包含原始曲线、背景校正、A/B/C、事件、双窗口与质量评分。总览中的导数纵轴可在换向极值过大时缩放并用三角符号标出超界值，独立导数图使用完整纵轴。窗口图的实线、空心菱形和箭头分别对应已确认窗口或边界、候选值和单侧限制。XLSX/CSV/JSON 报告中的 `figures` 列出图件相对路径。读取失败的样品有错误报告，已读取但分析失败的样品仍可显示原始曲线。

```yaml
plotting:
  enabled: true
  export_individual_plots: true
  formats: [png, svg, pdf]
  dpi: 300
```

10 项分图为 `raw`、`smoothing`、`background`、`threshold`、`derivative`、`tangent`、`events`、`windows`、`cycles`、`sensitivity`。设 `plotting.enabled: false` 可在批处理中只写结构化报告，绘图 API 可随后独立调用。批量根目录的 `summary.*` 包含样品报告位置，`errors.jsonl` 记录读取、分析及导出失败。

![两个模拟 CV 循环的 AESW 组合诊断总览](examples/results/batch/samples/0001/figures/summary.png)

## 项目结构与验证

```text
configs/                 默认 YAML
src/echem_screening/
  io/                    共享读取器、单位转换和数据结构
  preprocess/            共享扫描分支和数值预处理
  plotting/style.py      共享科研绘图样式
  aesw/                  AESW 数值算法、绘图、批量 API 与 CLI
tests/                   数值、文件、批处理和图件测试
docs/                    API 文档
examples/                模拟数据、生成脚本与示例结果
```

```bash
uv run --locked --python 3.11 pytest -q
uv run --locked --python 3.13 pytest -q
```

合成验收覆盖要求的 14 类场景，包括独立峰、峰壁重叠、噪声、短扫描和非法输入。验收数据目录包含每个用例的输入文件、对应 YAML 和预期结果。模拟结果用于检验已知真值下的数值行为。真实体系需要按电极、参比、扫速、温度和重复实验条件验证阈值与分类。自动背景可能把从扫描开始就缓慢增长的信号归入漂移，已知稳定区或独立空白对照可帮助约束背景。连续峰位的可用精度受采样密度、噪声和峰形影响。CV 反向分支会继承上一分支的反应历史，相关提示保留在报告中。 [验收用例清单](examples/acceptance_data/configs/manifest.yaml)

共享输入的运行方式及两仓库数值对照见 [GPT-CV 合成交叉验证](https://github.com/yoimiya-610/GPT-CV/blob/5d7b9e5e02af6729a9b461b72ca35362524db48e/docs/cross_validation.md)。

[Python API](docs/api.md) · [模拟数据与示例分析报告](examples/analysis_report.md) · [默认配置](configs/aesw.default.yaml)
