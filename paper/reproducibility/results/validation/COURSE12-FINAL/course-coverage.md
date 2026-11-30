# 教师选题十二要求覆盖矩阵

教师原始要求逐字依据：[课程要求_选题十二_原文.md](../../../docs/课程要求_选题十二_原文.md)。矩阵按课程原文五项任务和成果展示逐项列出实际材料；独立审查逐项给出PASS，报告见[独立审查报告](independent-review.md)。

| 教师要求 | 事实与方法 | 实际实验/证据 | 论文位置 | 状态 |
|---|---|---|---|---|
| 1. 可验证任务集；形式化状态、动作与目标判定 | 固定Apple ToolSandbox官方场景；形式化`S,A,T,G,h,g,G_goal`，隐藏评价信息不暴露给Agent | 964条历史Run登记；冻结的10场景Rubric与140条新Run；有事件证据和三态标签 | 第3、5节；[Rubric](goal-rubric.md)、[标签](goal-outcomes.csv) | 完成；目标率仅覆盖可判定的冻结10场景 |
| 2. 至少两种规划策略且工具接口一致 | Direct单路径工具调用与ToT-BFS工具状态树使用同一环境接口；Greedy=b1、Beam=b2属于同一搜索家族；Direct不称严格ReAct | EXP-08三策略对照、140条参数Run、48棵共享树与96份策略评价 | 第4–6、9节；[共享池报告](exp09-completion.md) | 完成；Greedy/Beam是宽度变体 |
| 3. 估值函数及噪声/偏差 | 公开轨迹启发式`h(s)`与执行前候选门禁`g(a,s)`分别定义 | 24个真实状态×3 Seed=72次估值请求；真实排序变化与终态差异 | 第8节；[估值分析](value-noise-analysis.md)、[逐次数据](value-rescoring.csv) | 完成；中间状态无隐藏官方真值，结论限于抽样状态 |
| 4. 相同预算下比较成功率、步数、成本、失败 | 官方`similarity`、严格满分率与公开Rubric目标判定分开；统一用所选路径实际工具动作数；全探索成本单列 | 964条历史主对照、140条新Run、失败案例和技术异常分母 | 第6–10节；[基线指标](metrics-and-goals.md)、[失败案例](failure-cases.md) | 完成；官方`task_success`为null；课程目标率限于十场景并保留UNKNOWN |
| 5. 分支因子、深度、预算分配与适用条件 | 冻结K1/K3/D2/D6/B12/B24对BASE的单因素实验 | 140/140个ToolSandbox正式槽、七配置配对分析与逐层成本 | 第7、10、11节；[参数分析](parameter-analysis.md)、[逐层账本](layer-budget-breakdown.csv) | 完成；结论按有限子集证据作条件性判断 |
| 成果展示：形式化、算法与预算分析 | 以实际源码与ToT作者算法映射为依据 | 可编辑论文、形式化说明及复算数据 | 第3–5、7节；[形式化模型](formal-model-and-algorithms.md) | 完成 |
| 成果展示：实验结果、步数、成本、失败案例 | 不将similarity写成官方二元成功；保留UNKNOWN与技术异常 | Run ID、事件序号、成本CSV和对照表 | 第6–10节；[失败案例](failure-cases.md) | 完成 |
| 成果展示：代码与任务集说明 | 只列当前仓库可核实的文件、命令和数据路径 | ToolSandbox场景、配置、Adapter、运行和复算入口 | 论文与[任务集/代码指南](taskset-and-code-guide.md) | 完成 |
