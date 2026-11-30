# COURSE-12 最终交付索引

本目录是《高级算法》课程选题十二最终材料的唯一入口。教师原始要求优先；原有 EXP-08/09 数据保持原样，课程目标标签和新增实验单独登记。

## 依据、固定版本与状态

- 教师原文：[课程要求_选题十二_原文.md](../../../docs/课程要求_选题十二_原文.md)
- 执行任务书：[COURSE-12-final-closure-workorder.md](../../../docs/Spec/COURSE-12-final-closure-workorder.md)
- 分支：`feat/course12-final-closure`；固定实验源码：`6d442f8dc48b87ef441c5cb983d8a402263c16dc`（起点 `b7cca1453444ec7033d760aa002b3847b879380f`）。未合并、未推送。
- Apple ToolSandbox：`c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`
- 最终状态：`COURSE12_COMPLETE`；附加实验`EXP09_COMPLETE`。完整回归与一次独立只读审查均通过；仍等待ChatGPT外部验收。

## 实验结果索引

| 数据组 | 实际结果 | 证据 |
|---|---|---|
| EXP-08历史主对照 | 964 Run；963个有效官方评分、1个技术异常；原始文件只读 | [PROJECT-RECOVERY登记与材料](../PROJECT-RECOVERY/00_ARTIFACT_INDEX.md)、[课程基线复算](metrics-and-goals.md)、[统一步数与成本](baseline-steps-costs.csv) |
| COURSE-12参数矩阵 | 140/140真实Run均有官方评分；7条件×10任务×2 Seed | [冻结协议](parameter-protocol.md)、[矩阵](parameter-matrix.csv)、[Run登记](parameter-run-registry.csv)、[分析](parameter-analysis.md)、[逐层成本](layer-budget-breakdown.csv)、[真实案例](parameter-cases.md) |
| 真实估值复核 | 24个公开中间状态×3 Seed=72次模型请求，无工具执行 | [方法与结果](value-noise-analysis.md)、[逐次结果](value-rescoring.csv)、[状态选择](value-state-selection.csv) |
| EXP-09共享候选池 | 48/48正式共享池；96/96官方策略评价；旧两棵试点不计入正式数 | [完成报告](exp09-completion.md)、[池登记](exp09-pool-registry.csv)、[汇总](exp09-summary.json)、[分任务结果](exp09-by-scenario.csv)、[原始池](../EXP-09/pools/) |

ToolSandbox 返回连续 `similarity`，其 `task_success` 为 null。本文分别报告官方平均分、官方严格满分率及十个冻结任务上的课程自定义 SUCCESS/FAIL/UNKNOWN；不把相似度当二元成功率。EXP-09 Beam−Greedy均值差为−0.0037，任务级bootstrap区间跨零，不支持Beam普遍更优的结论。

## 方法、失败案例与课程要求

- [教师要求覆盖矩阵](course-coverage.md)
- [冻结实验协议](protocol-frozen.md)
- [形式化模型与算法](formal-model-and-algorithms.md)
- [目标判据](goal-rubric.md)及[全目标标签](goal-outcomes.csv)
- [失败轨迹与异常分类](failure-cases.md)
- [场景准备核验](scenario-readiness.md)
- [任务集和代码复现说明](taskset-and-code-guide.md)
- [五分钟汇报提纲](presentation-outline.md)

## 论文和图表

- [中文课程论文 Markdown](course-paper.md)
- [中文课程论文 PDF](course-paper.pdf)
- [历史基线图](figures/fig_baseline_metrics.pdf) / [PNG](figures/fig_baseline_metrics.png)
- [参数敏感性图](figures/fig_parameter_sensitivity.pdf) / [PNG](figures/fig_parameter_sensitivity.png)

## 验收和复现

- 最终自检：[self-check.md](self-check.md)
- 独立审查：[independent-review.md](independent-review.md)
- 最终交接：[final-handoff.md](final-handoff.md)
- 复算与绘图脚本在 [`scripts/`](scripts/)；正式Run四文件在 [`runs/`](runs/)；48棵共享池原始材料位于上表链接的EXP-09目录。


## ChatGPT 外部独立验收（2026-11-23）

- [`external-acceptance.md`](external-acceptance.md)：以教师五项要求为最高标准，外部独立逐条核算140条参数正式Run的配置/事件/官方分数/成本、48棵固定候选池的离线路径及逻辑成本、72次实际模型估值，定向测试11/11通过。**课程实验PASS；正式论文须定向修复一处ToolSandbox参考文献：ACL URL返回404及Haoping Bai作者姓名缩写错误。** 课程目标率只在10个冻结场景有定义，140条参数Run中43条UNKNOWN；Apple历史Table5不可直接排名。
