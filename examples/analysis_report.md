# AESW 模拟数据分析报告

**Synthetic Data／模拟数据。** 三份采集由解析函数和固定的采样规则生成。参比标签、面积和扫速均为模拟设定。下列结果验证软件能否按操作性定义区分峰、持续反应和受扫描范围限制的结果。

## 结果摘要

电位均以 V 表示，参比为 `Li/Li+ (synthetic reference)`。默认绝对阈值为 `0.1 mA/cm²`，最小连续跨阈宽度为 `30 mV`。

| 模拟采集 | 状态 | 首次反应边界和窗口 | 持续反应边界和窗口 | 启发式质量分 |
|---|---|---|---|---:|
| 两圈 CV | `PASS` | 还原 0.8422，氧化 0.9323，窗口 0.0901 | 还原 0.8422，氧化 1.2750，窗口 0.4328 | 97.53 |
| 峰壁重叠 LSV | `REVIEW` | 氧化候选 1.5011 | 氧化候选 1.5011 | 78.95 |
| 平坦还原 LSV | `OUT_OF_RANGE` | 还原限制 `< −0.2000` | 还原限制 `< −0.2000` | 100.00 |

- **两圈 CV。** 首圈局部氧化峰位于 0.9800 V，第二圈位于 0.9900 V。第二圈的峰电流和峰电荷均约为首圈的 38.89%，持续氧化起点正移 80.0 mV。报告用 `POSSIBLE_PASSIVATION` 标注电流衰减和起点偏移这一行为组合。 [样品报告](results/batch/samples/0001/report.json) · [诊断总览](results/batch/samples/0001/figures/summary.png)
- **峰壁重叠 LSV。** 模拟肩峰中心为 1.5967 V，连续拟合得到 1.59658 V，与合成真值相差约 0.12 mV。曲率、稳健包络和分段拟合共同支持 `OVERLAPPED`，触发分类扣分。氧化边界以候选值留档，双侧窗口为空。 [样品报告](results/batch/samples/0002/report.json) · [诊断总览](results/batch/samples/0002/figures/summary.png)
- **平坦还原 LSV。** 扫描覆盖 0.8000 V 至 −0.2000 V。扫描范围内未跨阈，两个还原边界均以单侧限制表达。这里的 100 分对应已观测数据对这一限制的质量支持。 [样品报告](results/batch/samples/0003/report.json) · [诊断总览](results/batch/samples/0003/figures/summary.png)

已知模拟真值和文件往返均纳入自动化验收。真实实验还需检验局部峰与持续反应的可辨识性、参比漂移、iR 残差、重复性和表面历史效应，并结合独立实验验证电化学机理。 [14 类场景测试](../tests/test_file_scenarios.py)

## 数据、汇总与分图

- [两圈 CV 数据（CSV）](data/01_Synthetic_Data_CV.csv) · [重叠 LSV 数据（TXT）](data/02_Synthetic_Data_OVERLAPPED.txt) · [平坦 LSV 数据（XLSX）](data/03_Synthetic_Data_OUT_OF_RANGE.xlsx)
- [批量汇总（JSON）](results/batch/summary.json) · [简表（CSV）](results/batch/summary.csv) · [CV 全套分图及路径清单](results/research/report.json)
- [双切线分图（SVG）](results/research/figures/tangent.svg) · [多循环分图（PDF）](results/research/figures/cycles.pdf) · [阈值敏感性分图（PNG）](results/research/figures/sensitivity.png)

## 重现

直接分析随仓库提供的数据，输出完整的 JSON、CSV、Excel 报告与一张总览图。

```bash
uv run aesw batch examples/data -c configs/aesw.default.yaml -o reports/batch
```

从解析曲线重新生成输入、批量报告和 CV 的全部分图。使用独立的输出目录即可保留已分发的样品与报告。

```bash
uv run python -m examples.generate_synthetic --data-dir reports/synthetic/data --config configs/aesw.default.yaml --report-dir reports/synthetic/batch --research-dir reports/synthetic/research
```

可用 `--published-dir` 生成与此处同结构的便携示例。报告中的 `data/...` 相对于配套示例目录，图件路径相对于各自报告所在目录。每张分图支持 PNG、SVG 和 PDF。

### 14 类验收数据

验收数据覆盖 18 个物理文件和 19 个运行用例。带噪声、电流数量级、缺测和显式电流模式的用例使用各自的 YAML。清单给出每个用例的预期状态、分类、起点与峰位真值，文件和配置路径以验收数据目录为起点。缺面积文件在默认配置下返回 `FAIL`，使用 `current_mode.yaml` 时按安培阈值运行。 [验收清单](acceptance_data/configs/manifest.yaml)

```bash
uv run python -m examples.acceptance --output reports/synthetic_acceptance
```
