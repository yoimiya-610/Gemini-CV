# AESW 表观电化学稳定窗口分析

Gemini-CV 从 CV 或 LSV 曲线提取首次反应与持续反应的电位边界，适用于锂电池电解液的高通量筛选。每个扫描分支单独处理。报告提供反应事件、A/B/C 三种起点、多循环比较、质量评分和诊断图。

[查看数据筛选与分析流程](#数据筛选与分析流程)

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

## 数据筛选与分析流程

每次采集按原始时间顺序分析。程序先检验文件与分支是否可用，再分别判定各方向能否给出首次反应起点和持续反应起点。以下数值均为仓库默认设置。 [默认配置](configs/aesw.default.yaml)

```mermaid
flowchart TD
    Input["读取一次采集"] --> Valid{"输入与单位有效"}
    Valid -->|否| Error["记录输入错误"]
    Valid -->|是| Split["按采集顺序分圈和分支"]
    Split --> Ready{"分支可预处理"}
    Ready -->|否| Fail["保留分支及 FAIL 原因"]
    Ready -->|是| Signal["拟合背景、建立电位网格并平滑"]
    Signal --> Events["提取 A/B/C 候选并分类反应事件"]
    Events --> Bounds["分别判定首次与持续方向边界"]
    Bounds --> Aggregate["计算同圈窗口和跨圈对照"]
    Fail --> Aggregate
    Aggregate --> Report["导出状态、原因与诊断"]
    Error --> Report
```

### 1. 输入校验与缺测处理

- 用表头和 `input.columns` 确定列，将时间、电位和带符号的总电流换算为 s、V、A。无单位声明时使用规范单位并记录 `INPUT_UNITS_DEFAULTED`。缺必需列、列匹配歧义、非法单位或配置与表头声明冲突时，读入失败。YAML 的 `metadata` 用于补齐缺项，参比等信息同时出现时须一致。XLSX 的索引只对工作表计数，跳过图表页。
- 默认 `missing_policy: error` 拒绝缺少必需值的采集。显式设为 `drop` 时，可以剔除缺测行，缺测比例须不超过 `max_missing_fraction`（默认 5%），并记录被剔除的源行。格式错误的数值，以及保留行中重复或倒序的时间，均触发输入错误。`cycle` 整列为空时由扫描序列推断，部分缺失时按同一缺测规则处理。明确给出的圈号须为非负整数，同一圈的记录须连续。
- 默认 `current_density` 模式用实测工作电极几何面积将总电流换算为 mA/cm²。缺面积的分支返回 `FAIL`。`current` 模式保留 A，须配置 `threshold.current_threshold_a`。两个模式都沿用仪器电位标尺，iR 和 OCP 元数据随报告保存。 [读取器](src/echem_screening/io/readers.py)

### 2. 分圈、分支与采样质控

有显式 `cycle` 时先按圈号分块，再在各块内识别电位上升的氧化分支和电位下降的还原分支。无圈号时，从实际观测到的第一个方向开始，将相邻的正反分支配对成圈，末圈可以只有一个方向。默认反向偏离扫描极值至少 12 mV，且连续 2 个样本达到这一偏离量，才确认换向。相邻分支可共享该极值点。

以分支起点为零，令扫描进度 `x = s × (E − E_start)`，氧化取 `s = +1`，还原取 `s = −1`。按采集顺序挑出推进到更远电位的点。重复电位和小回摆从电位分析网格排除，原采样仍可用于时间积分。

| 分支检查 | 默认要求 |
|---|---|
| 有效采样与覆盖 | 至少 25 个前进点，电位跨度至少 120 mV |
| 相邻前进点的最大电位间隔 | 不超过 45 mV。即使文件允许删除缺测行，剩余间隔仍须通过这一项 |
| 非前进样本比例 | 扫描段内不超过 25%，用于识别重复或回摆过多的扫描。符合末端恒电位保持判据的样本从这一项中排除 |
| 实测扫速 | 相邻前进点 `Δx/Δt` 的中位数须为有限正值。与声明扫速的差超过两者较大值的 20% 时记录 `SCAN_RATE_MISMATCH` |

任一预处理必要条件不满足时，该分支记录 `FAIL` 和 `BRANCH_UNUSABLE` 原因。同一采集的其他分支仍单独判定。 [分支识别](src/echem_screening/preprocess/scans.py) · [分支预处理](src/echem_screening/aesw/preprocess.py)

### 3. 拟合背景与建立分析信号

已有实验确定的静默区时，可用 `preprocess.oxidation_stable_range_v` 或 `preprocess.reduction_stable_range_v` 按原参比电位指定。自动模式从扫描进度 24 mV 处开始取最多 160 mV 的背景段，结束位置限制在分支进度的前 28%。后续分支存在明显异号拖尾且后方有合适的低反应区时，允许后移背景段。用于拟合的区间须至少有 9 个前进点且跨度至少 40 mV。

在未平滑的背景采样上做 Huber 稳健直线拟合。对残差 `r` 计算 `σMAD = 1.4826 × median(|r − median(r)|)`，用于后续阈值。程序还检查背景残差中的系统偏差和拟合外推至分支端点的噪声影响，默认两项均须不超过绝对阈值的 45%。背景能够拟合但可靠性不足时，方向边界进入复核。

采样步长偏离中位步长超过 5% 或点数超过网格上限时，在已通过覆盖检查的范围内线性重采样，最多 50,001 点。Savitzky–Golay 平滑的目标电位宽度为 20 mV，多项式阶数为 2，结果限制在局部输入信号范围内。采样太粗时跳过平滑并记警告。用于事件检测的信号是 `y = s × (平滑信号 − 背景拟合值)`，两种方向的目标反应在该坐标下都表现为正向偏离。报告中的电位沿用原参比，事件电荷沿用原电流符号。

### 4. 寻找跨阈点并识别反应事件

| 方法 | 筛选逻辑 |
|---|---|
| **A 法（主判据）** | 有效阈值 `T = max(绝对阈值, 5 × σMAD)`。密度模式的默认绝对阈值是 0.10 mA/cm²。对分析网格上的阈值交点做分段线性插值，选取首个连续超阈至少 30 mV 的区间起点。分支起始已经超阈时，起点未被观测到 |
| **B 法（导数）** | 在稳定区估计一阶导数的中位数 `m_D` 和 MAD 噪声 `σ_D`。默认斜率门槛为 `max(0, m_D) + max(5 × σ_D, 0.03 × T / (0.030 V))`，要求稳定区之后的导数连续越阈至少 12 mV |
| **C 法（双切线）** | 在背景段之后搜索可信的增长段，默认拟合宽度为 45、70、100 mV，至少 8 个点。扣背景后的拟合增幅至少为 `0.35 × T`，`R²` 至少 0.96，RMSE 不超过拟合增幅的 12%。增长线与背景线的交点须落在允许范围内，距拟合段起点不超过 140 mV |

程序记录全分支方法结果，也在选中的事件附近重新核对 A/B/C。确认值始终来自 A 法。对于同一事件，可用方法的起点最大相差超过默认 100 mV 时，边界进入 `REVIEW`。 [起点实现](src/echem_screening/aesw/onset.py)

以 `T` 切分所有超阈区间。相邻区间之间的回落不超过 22 mV 时，可归为同一事件。A 法使用各段 `threshold_intervals` 的连续宽度。恢复阈值 `T_rec = max(0.25 × T, 2 × σMAD)` 用于判定信号是否回到背景附近。持续反应的末端检查要求最后 120 mV 中至少 **65% 的电位宽度高于 `T`**，至少 **86% 高于 `T_rec`**。末端距最后一段超阈区间最多 22 mV。回溯时逐段跨越不超过 22 mV 的回落，且回溯起点到末端至少跨越 120 mV。符合这些条件并在末端维持响应的平台也可形成持续边界。

| 事件分类 | 数值证据与后续处理 |
|---|---|
| `LOCAL_PEAK` | 超阈区内有峰，峰突出度达到 `max(0.45 × T, 3 × σMAD)`。本事件结束后，在下个事件前或扫描结束前，有至少 55 mV 的区间落在 `±T_rec` 的背景带内。该事件可能形成首次反应边界 |
| `SUSTAINED_REACTION` | 末端占比和反向回溯达标，端点仍达到恢复阈值。有峰时还核对是否存在明显的末端衰减或峰后截断。满足 A 法和质量检查后报告持续反应起点 |
| `OVERLAPPED` | 峰肩曲率及两侧回升、稳健包络上的局部凸起、峰后继续增长和分段拟合改善共同支持峰壁重叠。保留肩峰与可能的持续起点供复核 |
| `AMBIGUOUS` | 末端掉流、峰后观测被截断或恢复证据不足，使事件无法可靠分类。保留原因供相关边界复核 |

反向回溯或包络调整得到的持续起点候选可保存在 `wall_onset_candidate_v`。若同一事件由一段过短的超阈响应开始，首次起点仍待复核。之后满足连续宽度和末端要求的 A 法交点可成为持续边界。分辨出的峰可用局部二次拟合估计连续峰位，并保留离散峰位、来源行、突出度和按半突出度估计的半高宽。事件电荷在原采样时间上对未平滑的扣背景信号做梯形积分。 [事件分类](src/echem_screening/aesw/events.py) · [峰形和积分](src/echem_screening/aesw/peaks.py)

末端掉流先看电位分析网格的终点。若最后一个前进点之后的样本都保持在同一电位（仅允许浮点舍入误差），还会取保持段的最后一个实测电流，扣除背景并统一方向后复核。扫描已形成持续反应候选，且任一末端信号低于 `T_rec` 时，持续边界进入 `REVIEW`。首次边界按自身证据判定，已有峰壁重叠诊断仍保留。 [恒电位保持判据](https://github.com/yoimiya-610/Gemini-CV/commit/fe34651dae510cb33254a81b5484183389ce89b0)

### 5. 确认边界与解释状态

首次边界评估沿扫描顺序出现的第一个事件。持续边界优先评估与扫描末端有关的反应。背景须可靠，反应起点须可辨，A 法须有连续超阈证据，同时检查事件分类及方法一致性。事件出现在自动背景区内或之前、或与显式配置的背景区重叠时，边界进入复核。

通过上述检查后，还需达到默认 **75/100** 的质量门槛。质量分按适用证据加权，默认权重为信噪比 20、背景 20、方法一致性 15、观测覆盖 15、事件分类 25。样品分以报告圈最低的方向边界分为基础，可计算跨圈一致性时再加入权重为 10 的一致性分项。分值用于评价观测证据的质量。若要将分值解释为概率，需要用独立数据做统计校准。 [评分实现](src/echem_screening/aesw/quality.py)

| 方向边界状态 | 报告内容 |
|---|---|
| `PASS` | `potential_v` 为确认的 A 法起点 |
| `REVIEW` | `potential_v` 留空。`candidate_v` 在有证据时保留可能的起点，`reason` 说明背景、覆盖、末端掉流、重叠或方法分歧等原因 |
| `OUT_OF_RANGE` | 缺少相应的候选事件，且可靠背景之后的覆盖充分。首次和持续边界分别要求背景区终点之后至少有 30 mV 和 120 mV 的观测。`limit` 给出氧化 `> E_max` 或还原 `< E_min` |
| `FAIL` | 分支无法分析，查看 `warnings` 和边界失败原因。文件读取失败可查 `error_code` |

首次和持续状态分别保留。例如清晰局部峰后充分恢复，首次边界可为 `PASS`，在后续覆盖充分时，持续边界可为 `OUT_OF_RANGE`。程序先汇总每个分支的两类边界状态，再汇总报告圈的各分支状态。状态一致时沿用，状态混合时记为 `REVIEW`。样品汇总原为 `PASS` 时，参比缺失、样品分低于门槛，或多分支采集中任一窗口无法形成，都会将样品转入 `REVIEW`。报告仍保留已确认的方向边界。 [判定实现](src/echem_screening/aesw/analysis.py)

### 6. 同圈窗口、跨圈比较与结果追溯

对首次和持续边界分别计算 `E_ox − E_red`。同一圈须恰有一个氧化和一个还原分支，本项两侧边界均为 `PASS`，参比相同且已声明，电流模式、电极面积、仪器 iR 状态一致，实测扫速差不超过两者较大值的 20%，所得宽度为正，才填写对应的 `ESW_first` 或 `ESW_sustained`。单向 LSV 的窗口留空，保留实测方向的边界或限制。

总览默认选首个观测圈，也可用 `cycles.report_cycle` 指定实际圈号。后续各圈与首圈的同方向分支在共同电位区间内比较，要求可比条件、可靠背景和至少 40 mV 的重叠覆盖。局部峰默认在 75 mV 容差内做一对一匹配，记录峰位、峰电流、峰电荷和持续反应变化。 [跨圈与窗口实现](src/echem_screening/aesw/cycles.py)

密度模式默认按 0.01、0.05、0.10、0.50 mA/cm² 做阈值敏感性检查。对备选阈值重新应用噪声抬升规则和 A 法，重判首次与持续事件，结果保存在 `sensitivity`。主阈值对应项沿用含 B/C 核对的完整分析。 [判定实现](src/echem_screening/aesw/analysis.py)

复核时可由汇总中的方向状态和原因定位到 `branches`，在 `methods` 中查有效阈值，在 `events` 和 `peaks` 中查区间与源行，在 `quality` 中查扣分。仓库的两圈合成 CV 在第 7 圈先观测到约 0.9323 V 的局部氧化起点，之后在 1.2750 V 形成持续氧化起点。两个还原边界均约为 0.8422 V，因此首次窗口约为 0.0901 V，持续窗口约为 0.4328 V。AESW 由具体扫描条件和阈值定义，热力学稳定性、反应物种和保护膜机制需由独立实验判断。 [合成样品与结果](examples/analysis_report.md)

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

单样品的报告和图件先在临时目录写齐，再成组发布。批量汇总文件与 `errors.jsonl` 也成组发布。替换失败时，程序还原这一组已替换的旧文件并移除新增文件。若还原受阻，程序保留 `.aesw-publication` 下的恢复文件并在错误中给出路径。 [导出实现](src/echem_screening/aesw/export.py)

![两个模拟 CV 循环的 AESW 组合诊断总览](examples/results/batch/samples/0001/figures/summary.png)

## HTS 高通量筛选流水线

HTS 流水线将 AESW 与 Fc/Fc⁺ 内标模块联调为批量筛选流程：按清单分组 → 结构门控 → 双模块分析 → 电位标定 → 五级状态路由 → 导出与人工复核闭环。完整细节见 [docs/hts.md](docs/hts.md)。

```mermaid
flowchart TD
    Manifest["批次清单<br/>CSV / JSON / YAML"] --> Bundle["FormulationBundle<br/>formulation_id + calibration_group_id"]
    Bundle --> Gates{"Phase 1 · 门控检查"}
    Gates -->|阻断| Error["DATA_ERROR → 错误日志"]
    Gates -->|通过/警告| Modules{"Phase 2 · 双模块分析"}
    Modules --> AESW["AESW 模块<br/>analyze_esw()<br/>StabilityWindow<br/>PASS/REVIEW/FAIL/OUT_OF_RANGE"]
    Modules --> FC["Fc 模块<br/>analyze_fc_peaks()<br/>e_half_v / e_li_vs_fc_v<br/>evidence_level 0–3"]
    AESW --> Calib["Phase 3 · 电位标定<br/>E_vs_Fc = E − E_mid 或 E − E_Fc_vs_Li<br/>σ_cal = √(σ_AESW² + σ_Fc²)"]
    FC --> Calib
    Calib --> Route{"Phase 4 · 五级路由"}
    Route -->|READY_FOR_MODELING| Model["正式库 / ML·BO"]
    Route -->|PROVISIONAL| Prov["暂定观察池"]
    Route -->|NEEDS_HUMAN_REVIEW| Review["人工复核队列"]
    Route -->|NEEDS_RETEST| Retest["补测清单"]
    Route -->|DATA_ERROR| ErrLog["错误日志"]
    Review --> Export["export_batch → CSV/JSON/Parquet/XLSX<br/>export_modeling_ready → ML/BO<br/>review_queue → decisions → apply_review_decisions"]
```

```bash
# 批量分析 + 导出 + 生成复核队列
uv run hts run-batch batch/manifest.json \
    --export results/summary.csv \
    --review-queue results/queue.json

# 回灌人工决策
uv run hts apply-review batch/manifest.json \
    --decisions results/decisions.json \
    --export results/summary_reviewed.csv
```

清单支持 CSV/JSON/YAML 三格式，详见 [docs/hts.md](docs/hts.md) 的 Schema 与数据字典。示例配置：`configs/hts.example.yaml`。

## 项目结构与验证

```text
configs/                 默认 YAML
src/echem_screening/
  io/                    共享读取器、单位转换和数据结构
  preprocess/            共享扫描分支和数值预处理
  plotting/style.py      共享科研绘图样式
  aesw/                  AESW 数值算法、绘图、批量 API 与 CLI
  fc/                    Fc/Fc⁺ 内标归属与中点提取
  hts_pipeline/          HTS 双模块联调流水线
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
