# 课程选题十二：形式化模型与启发式估值审查

> 本文按教师原文、固定源码、EXP-08原始Run及本轮72次真实同状态估值复测整理。工具任务模型和Agent可见输入不包含ToolSandbox隐藏评分或隐藏数据库。估值seed复测的实际结果和统计见[`value-noise-analysis.md`](value-noise-analysis.md)及[`value-rescoring.csv`](value-rescoring.csv)；本文仍不把未评估的中间状态称为官方真值。

## 1. 来源及术语边界

教师把工具调用问题描述为不确定环境中的状态空间搜索，要求形式化状态、动作和目标判定，比较至少两种规划策略，讨论中间评估函数的噪声/偏差，并报告成功率、步骤、成本和失败模式。教师的 ReAct、ToT、MCTS 是问题背景和策略示例；本项目实际交付的策略是 **Direct 单路径 Agent** 和 **Tree-of-Thoughts 风格的工具状态 BFS**。ToT 中宽度 1 与宽度 2 是同一算法族的宽度设置；Direct 不应改称严格 ReAct，宽度 1 也不应改称 Direct。

证据位置：教师原文 `docs/课程要求_选题十二_原文.md`；`src/agent_eval/workflow.py` 中 `run_workflow`、`_run_search_workflow`；`src/agent_eval/planning/beam.py`；共享候选树实现 `src/agent_eval/shared_pool.py`。

## 2. 状态空间

在一条搜索路径的深度 (t)，定义公开任务实例 (x) 与隐藏的真实工具环境 (e_t)，Agent 可见消息序列 (m_t)，动作父路径 (p_t=(a_0,o_0,\ldots,a_{t-1},o_{t-1}))，以及累计成本向量 (c_t=(q_t,\tau_t,u_t))：

\[
s_t=(e_t,m_t,p_t,c_t),\qquad c_t=(\text{LLM请求数},\text{已知token数},\text{实际工具执行数}).
\]

这里 (e_t) 是 ToolSandbox 环境内部的实际状态/分支句柄；模型只接收 (m_t) 中的用户任务、暴露的工具 schema、已执行工具调用及其公开观察。代码保存环境快照用于分支隔离和复现，但不会把隐藏评分器、隐藏 milestone 映射或隐藏数据库作为模型输入。遇到用量未知时，token 成本标记未知，而不是记为零。

一次 Run 的根状态由 `EnvironmentAdapter.reset(task, seed)` 建立。搜索候选的环境分支通过 `environment.fork(parent.handle)` 创建；Agent 的路径消息也从父消息深拷贝后追加模型 tool call 和公开工具观察。每个分支节点携带 `parent_id`、深度、状态快照、路径成本和估值，见 `workflow.py:_SearchNode` 及 `shared_pool.py:_Node`。

### 2.1 动作、生成和转移

令 (A(s_t)) 为当前环境适配器暴露的函数工具 schema 所允许的参数化工具动作，以及模型以普通文本结束的 `finish`。工具动作由标准 `tool_calls` 解析，不把自由文本推理伪装成工具结果。对工具调用，参数须为 JSON 对象、工具名须在本次请求的 allowlist 内，并经 `environment.validate_action` 校验。`schema_only` 门禁只要求工具/参数 schema 合法；它不保证该动作与用户目标相关。`evidence_v2` 是额外的执行前公开证据过滤器，不是价值函数，也不是官方成功判定。本轮敏感性矩阵冻结使用 `schema_only`。

候选生成器记为

\[
G_{\theta,k}(s_t,A(s_t))=(\tilde a_{t,1},\ldots,\tilde a_{t,k}),
\]

其中 θ 表示固定模型路由、提示和解码配置，(k) 是每个扩展父节点实际尝试的生成槽数，而不是成功的不同动作数。`candidate_method=independent` 时，每个槽从同一父节点的公开消息与工具 schema 独立请求模型；重复动作、schema 拒绝和技术异常都可能出现。动作签名去重发生在同一父节点内。因而“配置 (k=3)”只保证最多尝试三个槽，不保证有三个不同子状态。

通过门禁的动作由真实环境执行，转移函数可写为

\[
T(s_t,a_t)=s_{t+1}=(e_{t+1},m_t\Vert(a_t,o_t),p_t\Vert(a_t,o_t),c_{t+1}),
\]

其中 (o_t) 是 ToolSandbox 实际返回的观察、状态错误或连接异常。不同动作参数对隐藏世界状态的影响由真实 ToolSandbox 工具决定；官方评价器不参与生成、门禁、扩展或估值。`finish` 不执行工具，不增加工具动作深度，但该节点仍可由最终评价器评分。

## 3. 公开目标与官方分数是不同量

定义课程操作化目标 (G_{\text{goal}}(s)\in\{\text{SUCCESS},\text{FAIL},\text{UNKNOWN}\})，只根据用户公开任务文字、可见工具调用/观察和可复核终态状态，按“目标必需条件全部成立”为 SUCCESS、反证目标的条件成立为 FAIL、保存证据不足为 UNKNOWN。判据由阶段 1 的 `goal-rubric.md` 在分析新参数 Run 分数前冻结；它不作为搜索输入。

Apple ToolSandbox 评价器输出的连续官方 `similarity` 记作 (S_{\text{official}}(s)∈[0,1])。本项目记录中的 `task_success` 对 ToolSandbox 是 `null`，官方连续分数小于 1 也不能自动解释为公开任务未完成。课程应分别报告：

- 官方 `similarity` 均值；
- `similarity == 1` 的“官方严格满分率”（不是官方二元成功率）；
- 按公开任务 rubric 判定的课程二元目标达成率，另报 UNKNOWN 数和可判定分母。

不得将官方隐藏 milestone 用于规划，不得以 (S_{\text{official}}\ge c) 的事后阈值替代 (G_{\text{goal}})。

## 4. Direct 与 ToT-BFS 算法

### 4.1 Direct 单路径

`run_workflow` 在 `config.branch_factor is None` 时走 Direct Agent 的 LangGraph 流程。每个模型轮次使用一个环境句柄、一个消息历史和一个 Run 级预算；模型响应为工具调用时校验并执行，工具观察追加到下一轮可见消息；普通文本结束、预算耗尽或技术异常后进入终态评价/收尾。Direct 不生成显式前沿、不保留候选兄弟节点、不调用独立的 (h(s)) 评分。它是一个单路径观察—决策—工具执行循环；由于提示与实现没有要求每轮显式输出独立的 thought trace，论文中不称为严格复现的 ReAct。

Direct 与 ToT 运行复用同一 ToolSandbox EnvironmentAdapter 和工具 schema，但 Direct 的消息提示和搜索机制与 ToT 不完全相同；这应在比较限制中说明，不能只凭同模型和预算上限声称两者除搜索方式外所有变量相同。

### 4.2 ToT 工具状态级 BFS

令 (F_0=\{s_0\}) 为当前层前沿。对深度 (t<d_{\max})，对每个父节点生成至多 (k) 个候选；经过协议/schema 门禁的每个工具动作在隔离分支中执行，之后模型根据任务文本与 Agent 可见历史计算 (h(s'))。将本层所有已评分后继按 (h(s')) 降序、再按节点创建序升序稳定排序，宽度 (b) 保留前 (b) 个；finish 节点与达到最大工具深度的节点进入终态，其余成为下一层前沿：

\[
C_t=\bigcup_{s\in F_t}\{T(s,a): a\in G_{\theta,k}(s),\; g(a,s)=1\},
\]
\[
R_t=\operatorname{TopB}_{(-h(s'),\,creation\_index)}(C_t),\qquad
F_{t+1}=\{s'\in R_t:s'\text{ 未 finish 且 }depth(s')<d_{\max}\}.
\]

代码中的 `effective_width` 对 `planner_type=greedy` 设为 1，对 Beam 取配置束宽；两者调用相同的候选生成、环境转移和 value 接口。`rank_nodes` 按 `(-score, creation_index)` 稳定排序；`retain_beam` 取 top-(b)。所有已发生探索分支的请求、token 和工具成本在预算中保留，即使该节点随后剪枝。run 完成或预算/错误终止后，仅对所选终态/路径的真实环境 fork 调用官方 evaluator。

EXP-09 `shared_pool.py` 是该比较的共享树实现：策略各有独立 width/frontier/`BudgetManager`，若同一个节点仍对两策略开放，则共享同一候选请求、工具观察和 (h) 响应；节点记录 `visible_by`、`available_by`、`scored_by` 以指明消费者。该实现将“同一个外层 Seed”升级为同一份候选与观察证据；不是两个策略各自向模型取样后仅比较 Seed 数值。

### 4.3 成本上界与参数含义

在最大工具深度 (d)、每个父节点最多 (k) 槽、每层最多保留 (b) 节点的简化上界下，若根只扩展一次、后续最多扩展 (b) 个父节点，则候选生成槽数满足

\[
N_{\text{slots}}\le k[1+b(d-1)].
\]

该式不含 finish、预算提前停止、无效候选、重复和实际候选父数不足等影响。每个通过门禁并形成可估值子节点的候选还可能触发独立的 value 调用；因此 LLM 请求数上限不能简单等于候选槽数。增大 (k) 增加同父候选机会，也会增加重复响应和估值请求的机会；增大 (b) 保留更多并行状态、扩大后续层候选量和工具状态成本；增大 (d) 提供更多前置条件修复机会，但只在尚有预算且模型能产生有依据的不同动作时有用。估值噪声会通过 top-(b) 选择放大：若两个节点的 h 差小于估值扰动，排序可能改变；当前系统未显式累计路径分数，而是按当前层节点分数选前沿，因此不能将 (h) 解释为已证明的全路径价值。

## 5. h 的实际定义及可能误差

`_HEURISTIC_SYSTEM_PROMPT` 把 (h(s')) 定义为公开轨迹的进展估值：输入是任务文本及截取的 Agent 可见历史；输出 JSON `score∈[0,1]` 与 rationale。该模型看不到隐藏 milestone / evaluator。它不是已校准的完成概率，也不是官方分数的预测器；代码只在节点同层排序时把它当启发式排序值。候选门禁 (g(a,s)) 在工具动作执行前决定接受或拒绝，与 (h(s')) 在状态转移后的进展估值分工不同。

### 5.1 现有 Run 中可观测的差异（描述性，不是误差标签）

1. Run `43fff3b032c1481389321988ce24da4b`，场景 `find_days_till_holiday_wifi_off_10_distraction_tools`。同一根节点两条不同后继：`search_holiday` 因 Wi-Fi 关闭失败的节点 `n0001` 在 trajectory sequence 20 得到 (h=0.0)；读取当前时间的 `n0002` 在 sequence 38 得到 (h=0.5)。之后工具路径恢复 Wi-Fi 并得到 holiday timestamp，但被选中的 `n0007` sequence 209 估值 (h=0.8)，该终态官方 similarity 为 0.4（sequence 210）。这显示模型把“拿到输入数据、只缺计算”评为高进展，而官方 scorer 仍给部分分。两量目标不同，不能据此把 0.8 判为数学误差；但这是公开证据支持的估值—终态分数分离案例。

2. Run `abfd52f6fe19490e8bf3bfe7a76d8aee`，场景 `add_reminder_content_and_week_delta_and_time`。所选节点 `n0006` 的 (h=1.0)（sequence 141），模型 rationale 认为提醒已设置；同一选中路径由官方 ToolSandbox evaluator 给出 similarity 0.5（sequence 180）。真实 trajectory 还显示提醒参数时间不一致于公开请求/该任务语义。这个例子说明 value 的“完成”判断可能比官方评分的终态对应关系乐观；仍不把隐藏 milestone 用作运行时目标或把 similarity 当作唯一真实目标判据。

3. 可作补充排序敏感案例：Run `e64d85b5609f447e945000d6d962ae29` 的 `search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled` 中，同一父节点 `n0003` 的两个不同后继在 step 4 分别收到 (h=0.0) 与 (h=1.0)（sequence 104/122附近）。这是实际 sibling 排序间距，不是同一状态的重复评分；官方评价只给最终选中的 `n0005`，similarity 0.6667。未选中的兄弟没有自己的官方最终真值，禁止为其补造分数。

以上例子只能支持“h 与官方 similarity 定义/尺度不同，而且可出现明显数值落差”；未被重复评分的状态无法估计采样方差，未被官方评价的节点无法测量估值准确率或排序正确率。

### 5.2 四种机制需分开

- **模型采样噪声**：同一固定公开状态重发不同 seed 后的 (h) 变化。本轮在24个固定状态上以seeds 17/23/31完成72次纯文本旁路复评；24状态的样本标准差均值0.01323、最大0.28868；12个兄弟对中2对出现跨seed排序变化。统计与局限见[`value-noise-analysis.md`](value-noise-analysis.md)，不可外推为估值器整体错误率。
- **候选重复**：同一父节点重复产生同一动作签名，是 (G) 的多样性问题。EXP-08 B-S 平均重复动作比例约 0.397；重复动作不是 (h) 噪声。
- **执行前门禁过拒**：`evidence_v2` 可能在模型动作尚未运行前拒绝候选。CORE53 中 G-E/B-E 均有 29/53 Run 零接受候选、31/53 零工具执行，拒绝是门禁对公开证据的判断，不应归咎于 h。
- **估值排序偏差**：即使候选和工具状态合法，(h) 可能偏好表面上更完整/可讲述的路径，错误排序直接影响 top-(b)。只有固定状态复评分、已评分 sibling 的排序翻转，或终态实证对照能给这一机制更多证据；单凭低 official similarity 无法倒推出中间 h 错误。

### 5.3 固定状态复评抽样清单

`value-state-selection.csv` 用只读脚本 `select_h_states.py` 从 964 条基线注册表中、只取完整 B-S 轨迹，按预先固定类别顺序（`STATE_DEPENDENCY`、`TEN_DISTRACTION_TOOLS`、工具名/描述扰动、参数描述/类型扰动）在每类按 scenario ID 排序取前两个未重复场景；每个场景取 trajectory 中最早的一个“同父节点、同层且至少两个已评分 sibling”的组，再按事件序取两个状态。选择不查看任何官方分数或成功状态。

结果为12个场景、24个公开状态；[`value-state-selection.csv`](value-state-selection.csv)包含原始Run ID、节点/父节点/深度、`heuristic_score`事件序号、对应`model_context`序号、原h/说明、原上下文seed和完全重建评分所需的公开messages。固定同一messages及`_HEURISTIC_SYSTEM_PROMPT`、三个seed共72次，72/72成功；没有执行工具，也未改变规划路径。实际usage见[`value-rescoring.csv`](value-rescoring.csv)。

## 6. 与论文/作者代码的关系

- Yao 等提出 ToT：在连贯 thought/state 单元上生成多分支、逐候选估值，再由 BFS/DFS 系统扩展和回溯。Princeton 作者实现 `src/tot/methods/bfs.py:49-88` 展示 BFS：保留当前集合 `ys`；按配置 sample/propose 生成 `new_ys`；value/vote 估值；greedy/value 降序选 `n_select_sample`；重复运行至 task.steps。论文强调不同任务可选不同的 thoughts、生成、估值和搜索算法。
- 本项目对齐的是 **generate → execute as a tool-state transition → evaluate public successor → top-b selection → next frontier** 的结构；动作从文本 thought 具体化为标准工具调用，环境 fork/真实工具副作用、token/请求/工具成本、多协议门禁和官方终态评分是项目/工具基准的适配。它不是作者 Game24、Creative Writing 或 Crossword 任务实验的复刻，也不是 token-level language beam decoding。
- ReAct 原论文的核心是模型生成 reasoning traces 与 task actions 的交错过程；此项目 Direct 的公开系统提示并未要求独立 reasoning trace，故准确名称为 Direct 单路径 Agent。可以在相关工作中把 ReAct 作为教师所举范例介绍，但不称实现复刻。
- ToolSandbox 论文说明其核心是 stateful execution、隐式 state dependency、对话用户模拟器及动态里程碑评价。本课程实验复用 Apple 官方状态化环境/工具和评价器，但选用现有可执行的单轮离线场景子集；它不是原论文 1,032 场景、在线用户模拟器或 Table 5 完整协议的同协议复现。

### 主要原始文献与代码

1. Yao, S. et al. (2023). *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*. NeurIPS 2023. [NeurIPS 论文](https://proceedings.neurips.cc/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract.html), [作者 BFS 源码（固定 commit `8050e67d0e3a0fddc424d7fa5801538722a4c4cc`）](https://github.com/princeton-nlp/tree-of-thought-llm/blob/8050e67d0e3a0fddc424d7fa5801538722a4c4cc/src/tot/methods/bfs.py)。本地副本与 MIT 许可证见 `results/validation/EXP-07/references/tree-of-thought-llm/`。
2. Yao, S. et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. ICLR 2023. [OpenReview 论文](https://openreview.net/forum?id=WE_vluYUL-X)。此处仅用于准确界定相关工作，不声称本项目复现其推理提示协议。
3. Lu, J. et al. (2025). *ToolSandbox: A Stateful, Conversational, Interactive Evaluation Benchmark for LLM Tool Use Capabilities*. Findings of NAACL 2025, 1160–1183. [ACL Anthology 论文](https://aclanthology.org/2025.findings-naacl.65/), [Apple 官方代码](https://github.com/apple/ToolSandbox)。本地实验固定上游提交 `c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`。

## 7. 目前尚不能支持的结论

1. 24状态×3 seeds是有限抽样，不能代表所有任务、所有状态或提供高精度估值器误差率。
2. 不声称 (h=1) 表示课程目标已达成，不声称它经过概率校准。
3. 对未被官方 evaluator 评分的剪枝 sibling 不赋予官方 similarity。
4. 该纯文本复评只证明当前配置路由在指定消息和seed上的真实响应；底层权重/量化文件身份仍无法由别名证明。
5. `mean absolute difference from original h`是跨seed/调用的分数变化，不是对隐藏或独立目标真值的误差。
