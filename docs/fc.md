# Fc/Fc⁺ 内标 Python API

应用入口位于 `echem_screening.fc`。共享的 `ElectrochemData`、`ExperimentMetadata`、文件读取器和绘图样式继续复用 `echem_screening.io`、`echem_screening.preprocess` 与 `echem_screening.plotting.style`，AESW 的公共 API 与配置契约不受影响。

Fc 分析的对象是**一组同配方的采集**，不只是一条曲线：只有空白、浓度梯度或扫速序列才能把“峰形像 Fc”变成有依据的归属。

## 内存数据

```python
from echem_screening.fc import FcConfig, FcDataset, FcMetadata, FcTrace, analyze_fc_peaks

trace = FcTrace(
    "c10",
    data,  # ElectrochemData，电位轴保持仪器报告标尺
    FcMetadata(
        formulation_id="F1",
        fc_concentration_mm=1.0,   # 0 表示空白
        temperature_k=298.15,
        solvent_id="EC-DMC",
        dilution_fraction=0.005,
        electrode_preparation="polished",
    ),
)
result = analyze_fc_peaks(FcDataset("F1", (blank_trace, trace), sample_id="S1"), FcConfig())
print(result.status, result.e_mid_candidate_v, result.e_half_v)
```

| 等级 | 具备的证据 | 评分上限 |
|---|---|---|
| 0 | 单条曲线 | 0.55，永远达不到 PASS |
| 1 | 空白或至少两个扫速 | 0.70 |
| 2 | 至少两个**非零**浓度 | 0.88 |
| 3 | 浓度序列 + 扫速序列 + 空白 | 1.00 |

## 清单与命令行

`fcstd` 读取 YAML 清单；相对路径按清单所在目录解析。

```yaml
formulation_id: F1
sample_id: S1
primary_trace_id: c10
metadata:                 # 导出文件里没有的采集元数据
  electrode_area_cm2: 0.0707
  reference_electrode: Ag/Ag+
reference_calibration:    # 可选；缺失时不给出 Li/Li⁺ 参考值
  reference_electrode: Ag/Ag+
  potential_vs_li_v: 3.24
  uncertainty_v: 0.05
defaults:                 # 可选；逐条 trace 可覆盖
  temperature_k: 298.15
  solvent_id: EC-DMC
traces:
  - path: data/blank.csv
    id: blank
    fc_concentration_mm: 0.0
  - path: data/fc_1mm.csv
    id: c10
    fc_concentration_mm: 1.0
```

```bash
fcstd analyze manifest.yaml                 # 生成 manifest.fc.json
fcstd analyze manifest.yaml -o report.json --figures
fcstd analyze manifest.yaml -o -            # 报告写到标准输出
fcstd config -o configs/fc.default.yaml     # 导出完整默认配置
```

退出码：`0` 完成，`1` 结果为 `DATA_ERROR`，`2` 清单、配置或读取失败。

## 状态与字段

`status` 取值 `PASS`、`PROVISIONAL`、`AMBIGUOUS`、`FAIL`、`DATA_ERROR`。

- `e_mid_candidate_v` 始终给出，供比较；`e_half_v` 仅在 `PASS` 时发布，其余状态为 `None`。
- `e_li_vs_fc_v` 只在两个前提下出现：采集本来就在 Li/Li⁺ 标尺上，或提供了对应的已测标定。**Fc vs Li/Li⁺ 电位不是常数**，缺失标定时该字段为 `None` 并给出 `FC_LI_REFERENCE_UNAVAILABLE`。
- `confidence_score` 是 `[0, 1]` 的规则化证据分：六项加权、按证据等级设上限、缺项不重分配权重。它**不是统计概率**，报告中同时声明这一点。
- `candidate_scores` 列出全部候选峰对及其逐项依据（状态、权重、贡献、扣分），不只给第一名。
- `flags` 是结构化的 `QCFlag`，`warnings` 是同一批消息的文本形式。

## 物理约定

- 电位轴保持仪器报告值；欧姆降按 `E_true = E_reported − I·R` 解析修正，且只在 `ir_compensation_status` 为 `NONE` 时使用 `uncompensated_resistance_ohm`。电流一律用安培与欧姆相乘。
- 峰顶用二次顶点细化，离散索引同时保留；位置随拟合窗变化的可疑峰会被标记。
- 氧化分支背景用稳健直线；还原分支背景用换向顶点后的衰减尾（有界时间原点 Cottrell，指数衰减为备选），模型间差异并入 `uncertainty`。
- 峰值电流比定义为 `|I_pc / I_pa|`，使用背景校正后的电流。
- 匹配和回归只在同浓度、同扫速之间进行，避免把浓度或扫速效应误读成曲率。

## 限制

测试与文档中的全部曲线都由 `tests/fc_simulator.py` 生成，属于**模拟数据（Synthetic Data）**。它们证明数值行为与所建的模型一致，不能替代真实电化学实验验证；配置阈值是工程起点值，必须用实测证据重新标定并记录。
