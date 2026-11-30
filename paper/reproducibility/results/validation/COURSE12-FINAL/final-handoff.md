# COURSE-12 最终交接

## 当前状态

**COURSE12_COMPLETE；附加实验EXP09_COMPLETE。** 实验、中文论文Markdown/PDF、复现说明及独立只读审查均完成。独立审查逐项PASS；仍待ChatGPT外部验收。

## 固定版本与分支

- 源码仓库：`F:\CLASS\高级算法\src`
- 分支：`feat/course12-final-closure`
- 基线：`b7cca1453444ec7033d760aa002b3847b879380f`
- 冻结实验及最终代码SHA：`6d442f8dc48b87ef441c5cb983d8a402263c16dc`
- 阶段提交链：`895c7e7243dce5558ef887c2cc67510f7b5f7b33` → `ec6760e868b7e6e9ae03288ee634d38a0c4a5199` → `6d442f8dc48b87ef441c5cb983d8a402263c16dc`
- 工作区干净；未合并main、未推送。实验和论文材料位于项目根`results/validation/COURSE12-FINAL/`。

## 教师要求对应结果

1. **任务集与形式化：** 固定ToolSandbox commit `c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`；在论文和形式化文档定义状态、动作、转移、启发式、候选门禁、目标判定，并用真实`remove_contact_by_phone`工具轨迹说明公开查询结果如何进入后续动作参数。
2. **两种规划策略：** 复用同一ToolSandbox工具接口的Direct单路径Agent与ToT-BFS状态搜索；Greedy/Beam为宽度1/2。保留964条历史主对照，以及48棵固定候选共享池上的96份策略评分。
3. **价值估计与误差：** 从24个真实公开状态进行72次Qwen纯估值复核；报告Seed变动、排序差异和h与官方终态评分的定义差异，不读取隐藏评价给模型或规划器。
4. **目标、步数、成本、失败：** 对964条历史Run复算官方指标、统一选中路径工具步数和全探索成本；官方task_success=null。十任务按冻结公开Rubric标SUCCESS/FAIL/UNKNOWN，并提供真实失败轨迹和技术异常分母。
5. **分支、深度、预算：** 完成140/140个真实Qwen/ToolSandbox参数Run（7配置×10任务×2 Seed），提供任务级配对统计、逐层资源账本、候选和预算分析及具体真实案例。

成果展示包含完整中文论文Markdown、生成的A4 PDF、任务集与代码指南、五分钟汇报提纲，以及由数据CSV绘制的基线与参数图。

## 结果摘要

- **历史主对照：** 964 Run，963个有效官方评分、1个技术异常。Direct / ToT-Greedy / ToT-Beam官方similarity均值为0.4710 / 0.5859 / 0.6115。官方严格满分数14/285、21/286、26/286；十任务可判定课程目标率分别50.0%、66.7%、57.1%，UNKNOWN另列。
- **140参数Run：** 每个槽均有评分。K1相对BASE任务配对差−0.1215，D2为−0.1937；K3、D6、B24均值差接近零。B12 5/20触及请求上限。结论限于冻结的十个任务和两个Seed。
- **EXP-09：** 48/48共享池和96/96官方评价均完成并回放核验。Greedy均值0.6450，Beam 0.6412；Beam−Greedy为−0.0037，胜/平/负2/42/4，12任务簇bootstrap区间[−0.0982,+0.0972]。Beam没有普遍优势证据。
- **估值复核：** 72次请求、33,024已知token；同状态估值存在小幅波动及少量兄弟节点排序变化，不能视为真实成功概率。

## 验证与复现证据

- 完整回归：`.venv\Scripts\python.exe -m pytest -q`，退出码0，133 passed。
- 编译：`.venv\Scripts\python.exe -m compileall -q agent_eval probes tests`，退出码0。
- Git：`git diff --check`退出码0；工作区干净。
- 参数和共享池的逐行文件/评分核对方法及输出摘要见[最终自检](self-check.md)。
- 参数矩阵可由`src/probes/course12_parameter_runner.py`基于登记增量复现；EXP-09池生成与分析命令见[exp09-completion.md](exp09-completion.md)和[taskset-and-code-guide.md](taskset-and-code-guide.md)。复跑会产生真实模型调用，需从用户已配置的本地凭据启动。
- 唯一交付入口为[00_ARTIFACT_INDEX.md](00_ARTIFACT_INDEX.md)。

## 限制

ToolSandbox在这些Run中的`task_success`为空，因此官方similarity和官方严格满分数不能替代官方二元成功率。课程自定义目标判定仅覆盖事前冻结的十任务，不能外推到完整286或1,032场景。实验不满足Apple论文原始用户模拟器和模型协议，不与Table 5作严格同协议排名。Qwen服务别名不验证服务端权重文件哈希。上述界限已在论文、指标文档和代码指南中说明。

## 独立审查

独立审查报告：[independent-review.md](independent-review.md)。总体PASS；审查前发现并修正的具体问题为估值并列排序统计和参数图右轴裁切，复核后无未解决的课程验收阻断。ChatGPT外部验收尚未执行。
