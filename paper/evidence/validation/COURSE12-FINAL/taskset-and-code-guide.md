# 任务集与代码说明

## 数据范围

- 历史主对照：CORE53与EXT233合计286个场景，配对统计使用285个三方法均有官方评分的场景；运行登记见[CORE53](../PROJECT-RECOVERY/core53-run-registry.csv)和[EXT233](../PROJECT-RECOVERY/extended233-run-registry.csv)。场景列表见[CORE53清单](../PROJECT-RECOVERY/core53.csv)与[EXT233清单](../PROJECT-RECOVERY/extended233.csv)。
- 参数实验：10个固定任务、7种单因素配置、Seeds 17/23，共140个计划运行；[参数矩阵](parameter-matrix.csv)、[运行登记](parameter-run-registry.csv)和[结果分析](parameter-analysis.md)可交叉核对。
- 共享池实验：12个固定任务、Seeds 17/23/31/47，共48棵共享树和96份策略评价；[池登记](exp09-pool-registry.csv)、[逐任务结果](exp09-by-scenario.csv)与[汇总](exp09-summary.json)提供总体记录。原始池公开范围限于附录表14中的七棵路径分歧树。

## 源码入口

项目源码位于仓库根目录，核心实现包括：

- [Python依赖和打包配置](../../../../pyproject.toml)
- [单任务工作流](../../../../agent_eval/workflow.py)、[Greedy](../../../../agent_eval/planning/greedy.py)、[Beam](../../../../agent_eval/planning/beam.py)
- [ToolSandbox适配器](../../../../agent_eval/environments/toolsandbox.py)、[共享池实现](../../../../agent_eval/shared_pool.py)
- [搜索基线配置](../../../../configs/course12-search-base.yaml)、[共享池配置](../../../../configs/exp09-shared-pool.yaml)

## 可复核结果

- [历史主对照与课程标签](metrics-and-goals.md)、[公开目标判据](goal-rubric.md)、[配对结果](baseline-paired-valid-triple.csv)。
- [参数协议](parameter-protocol.md)、[参数统计](parameter-analysis.md)、[层级成本表](layer-budget-breakdown.csv)。
- [估值复评方法](value-noise-analysis.md)、[状态选择表](value-state-selection.csv)、[复评记录](value-rescoring.csv)。
- [共享池报告](exp09-completion.md)、[共享池设计](../EXP-09/shared-pool-design.md)。
- 论文逐项引用的案例轨迹、估值数据和池文件链接见[附录A-3至A-5](../../../../paper/appendix/README.md)。

公开材料包含论文统计所需的配置、登记表、汇总表和被论文引用的案例证据，不包含全部历史运行目录、模型凭据、虚拟环境或模型文件。