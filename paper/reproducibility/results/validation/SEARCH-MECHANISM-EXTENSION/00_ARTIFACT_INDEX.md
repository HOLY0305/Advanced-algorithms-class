# 搜索机制扩展研究：最终交付索引

**当前状态：** `FINAL_RELEASE_PASS`。最新中文论文和17页A4 PDF已完成，k=3离线端点评价与共同配置分析已纳入正文。本轮没有新增智能体模型推理、修改产品源码、提交或推送Git。详见[最终发布报告](FINAL_RELEASE_REPORT.md)。

## 最终论文

- [中文论文正文](../../../src/paper/mechanism_reconstruction_v1/paper_zh.md)
- [正式论文PDF（17页，A4）](../../../src/paper/mechanism_reconstruction_v1/paper_final.pdf)
- [PDF排版源码](../../../src/paper/mechanism_reconstruction_v1/paper_final.tex)与[构建脚本](../../../src/paper/mechanism_reconstruction_v1/build_paper_pdf.py)
- [论文README与复现说明](../../../src/paper/mechanism_reconstruction_v1/README.md)
- [九幅正式图表](../../../src/paper/mechanism_reconstruction_v1/figures/)
- [最终发布报告](FINAL_RELEASE_REPORT.md)
- [上一阶段收口报告](FINAL_CLOSURE_REPORT.md)与[修改记录](FINAL_CHANGELOG.md)

## 阶段证据

| 阶段 | 实际状态 | 核心交付 |
|---|---|---|
| M1 关键统计与实现核查 | 完成 | [核查报告](M1_关键统计与实现核查.md)、[7棵差异树逐层记录](data/m1-seven-tree-trace.csv) |
| M2 共享树端点官方评价 | 45/48棵树可完整评价 | [分析报告](M2_共享搜索树全叶评价与收益损失分析.md)、[候选评分明细](data/m2-full-leaf-evaluation-semantic/candidate-evaluations.jsonl)、[终选损失表](data/m2-full-leaf-evaluation-semantic/policy-regret.csv) |
| M3 终选规则与估值分析 | 完成 | [消融报告](M3_终选规则与估值机制消融.md)、[逐树结果](data/m3-selection-rule-ablation.csv) |
| M4 独立/共享协议对照 | 95/96个有效评分，1个原始技术异常 | [报告](M4_匹配任务下的独立与共享协议对照.md)、[逐单元CSV](data/m4-analysis/m4-cell-results.csv) |
| M5 候选槽与束宽交互 | 48/48共享树；44棵完成k=3离线端点分解 | [报告](M5_候选槽数与束宽交互机制研究.md)、[k=3端点评价与损失分解](T2_k3端点评价与损失分解.md)、[全部k=3离线明细与脚本](../../../src/paper/mechanism_reconstruction_v1/README.md#k=3离线端点评价复现) |
| M6 任务覆盖扩展 | 24/24共享树；未进行跨模型验证 | [报告](M6_研究发现适用范围验证.md)、[逐树CSV](data/m6-analysis/m6-extension-tree-results.csv) |
| M7 证据整合与相关工作 | 完成 | [证据矩阵](M7_研究发现与证据矩阵.md)、[文献定位](M7_相关文献与创新定位.md)、[写作结构分析](M7_实证论文写作蒸馏.md) |
| M8 论文重构与图片 | 9章、9图 | [论文与图表](../../../src/paper/mechanism_reconstruction_v1/)、[绘图源码](../../../src/paper/mechanism_reconstruction_v1/figures/source/generate_figures.py) |
| M9 最终一致性检查 | 完成 | [最终研究报告](FINAL_RESEARCH_REPORT.md)、[最终发布报告](FINAL_RELEASE_REPORT.md) |

## 冻结历史材料

- [286场景历史主对照](../COURSE12-FINAL/metrics-and-goals.md)
- [140次参数矩阵](../COURSE12-FINAL/parameter-analysis.md)
- [72次固定状态估值复评](../COURSE12-FINAL/value-noise-analysis.md)
- [ToolSandbox固定版本与任务清单](../../../src/configs/exp09-fixed-12-subset.yaml)

## 最终检查与Git状态

- PDF使用Pandoc与XeLaTeX生成，A4单栏、17页；全部页面已渲染成预览并检查，重点复核公式、配置表、损失分解表、图6/图9及结论页。
- 论文Markdown本地图片和证据路径共33个，均可定位；九幅图、九个Markdown表格、九条参考文献、九章。
- 最近一次完整测试：**134 passed in 163.62s**，为最终收口前已完成记录；本轮未重跑全量测试。
- Git分支：`feat/course12-final-closure`；HEAD：`cbf805849e82bffec7712945af52a45878afe83a`。本轮未提交、合并或推送；此前已有的未提交工作区变更继续保留。
