# EXP-09 实验协议（冻结稿）

## 研究问题

在同一个真实 Qwen 与 Apple ToolSandbox 执行产生的候选动作、工具观察和公开轨迹 value 分数上，比较 Tree of Thoughts breadth-first search（ToT BFS）宽度 `b=1` 与 `b=2`。同一 `(scenario_id, seed)` 只构造一棵共享树；两种策略使用相同节点记录，但保持各自的前沿、剪枝、终止状态和逻辑预算。

这是 EXP-08 之后的机制控制性重复实验，不是新的盲测，也不代表 ToolSandbox 全部 1,032 场景。EXP-08 Direct、Greedy、Beam 结果仅作单独的历史观察性参照。

## 固定场景与顺序

以下场景均在本协议建立前，已逐一核对存在于 EXP-08 冻结的官方 CORE53 或 EXT233 清单。选取按 EXP-09 任务书给定用途，不依据 EXP-09 新分数替换或删减。

| 顺序 | 官方 scenario ID | 预先指定用途 |
|---:|---|---|
| 1 | `get_wifi` | 单工具简单对照 |
| 2 | `add_contact_with_name_and_phone_number` | 单工具及新实体 ID 状态对照 |
| 3 | `send_message_with_contact_content_cellular_off` | 多步状态依赖 |
| 4 | `turn_on_cellular_low_battery_mode` | 多步状态依赖 |
| 5 | `turn_on_wifi_low_battery_mode` | 多步状态依赖 |
| 6 | `turn_on_location_low_battery_mode` | 多步状态依赖 |
| 7 | `add_reminder_content_and_date_and_time` | 参数与日期规范化 |
| 8 | `remove_contact_by_phone` | 先检索后操作 |
| 9 | `update_contact_relationship_with_relationship` | 多工具关系更新 |
| 10 | `modify_contact_with_message_recency` | 跨消息与联系人信息 |
| 11 | `search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled` | 工具干扰与名称扰动 |
| 12 | `remove_reminder_with_recency_latest_alt_3_distraction_tools` | 规范化与工具干扰 |

每个场景固定使用搜索 Seeds `17, 23, 31, 47`，共 `12 × 4 = 48` 棵真实共享候选树；每树各产生 `b=1` 和 `b=2` 两份策略结果，共 96 个官方策略评价。不同 Seed 的树各自从初始状态重新构造，不共享候选、状态或评分。ToolSandbox `scenario_seed` 固定为 `0`。

## 固定运行配置

- 模型路由：`route-a1-qwen3-vl-8b`，API 地址 `http://127.0.0.1:18028/v1`；温度 `0.7`，每次输出上限 `512` token。模型真实底层权重或量化文件不从路由别名推断。
- 官方代码：Apple ToolSandbox commit `c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`，由现有隔离 Python 3.11 worker 通过 JSON 子进程调用。
- 算法：ToT BFS 的 top-1 与 top-2；候选 `branch_factor=2`，`max_depth=4`。使用项目现有当前节点启发式分数及 `creation_index` 稳定同分排序，不新增搜索算法。
- 候选协议：`candidate_method=independent`，`candidate_gate=schema_only`，`finish_policy=original`。每个扩展父节点的两个候选槽各发一次标准 Chat Completions 请求；重复的语义动作按现有去重规则处理。工具调用必须通过官方 schema 校验，再在隔离 fork 中真实执行。
- 估值协议：沿用工作流公开轨迹估值提示。每个合法唯一子节点恰好估值一次。模型只能看到任务文本和该路径 Agent 可见消息；不得把 ToolSandbox milestone、minefield、官方 similarity 或隐藏终态给模型。
- 每种策略独立上限：`64,000` token、`48` 次 completion 请求、`32` 次真实工具执行。预检查输入 token；completion SDK 禁止隐式重试。实际 usage 未知时保留为未知，不按零计。
- 共享 completion 的 `max_tokens` 取本次有预算策略可保留的最小预留上限，使单个响应能同时满足所有实际消费它的策略；实际 usage 分别计入有资格访问该节点的策略。模型预检查端点请求单列，不计入 completion 请求或 token usage。
- 官方评分：每种策略对自己选中的完整 ToolSandbox 上下文副本调用原版 `scenario.evaluation.evaluate`。策略间不共享可变评价上下文。
- 既有官方服务不要求 Key 的情况仍由项目当前认证流程提供本地 `.env` 中的 Key；Key 只放本次执行进程，不进入配置、池文件、日志或 Git。

## 共享池定义与预算

节点标识根据父节点 ID 与规范化的完整语义动作签名生成，保证同一路径可稳定定位；模型派生 seed 由 `(base_seed, stable_node_id, slot, phase)` 确定。生成响应、解析动作、官方 fork、工具观察、Agent 可见上下文及 value 响应都在池中只保存一份。策略只保存可达节点 ID、前沿、剪枝、终止和自己的逻辑成本。

构池时按当前 Greedy 与 Beam 前沿父节点并集扩展。对共享父节点仅生成一次两个候选槽，并执行一次每个合法唯一动作；每个策略随后只从自己本层可达的评分子节点中按 `retain_beam` 选择 top-1/top-2。即使一个 Greedy 节点不在 Beam 前沿，仍会因其属于并集而独立扩展。

`physical_build_cost` 记录本轮真正发送的唯一模型 completion 数、已知 tokens、工具执行及评价调用；`logical_policy_cost` 记录各策略若独自展开其可达节点时对应的请求、tokens 和工具次数。共用请求在物理支出中计一次，在每个实际访问它的策略逻辑账本中各计一次；未访问的专属节点不计给另一策略。逻辑成本是缓存结果下的策略反事实成本，不等于另付一次在线费用。物理成本只报告实验实际资源支出，不作为 Beam 效率收益。

## 统计冻结

主指标为官方 `similarity`。每个任务家族四 Seed 等权：`task_mean[i] = mean_s(B[i,s] - G[i,s])`；总体均值对 12 个家族等权。报告 48 个原始配对、胜负平、12 个任务级差值、任务级样本方差、总体均值/中位数和任务级 bootstrap 95% 描述区间。Bootstrap 重采样单位为 12 个任务家族，每次抽 12 个完整家族并保留其全部四个 Seed；使用 100,000 次重采样，PRNG seed `20261123`，百分位区间用线性插值。

48 种任务-Seed 组合不作为 48 个独立任务进行显著性检验。分组差异、Seed 间方向一致性、候选多样性及搜索成本仅作描述性解释。任何未生成的官方分数保持缺失；技术异常与正常任务失败分开统计。

## 算法与控制思路来源

- Tree of Thoughts: Yao et al., NeurIPS 2023, [论文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html)；[作者 BFS 实现](https://github.com/princeton-nlp/tree-of-thought-llm/blob/master/src/tot/methods/bfs.py)。本任务只采用逐层生成、估值、保留 top-`b` 的 BFS 结构；工具状态共享树是为固定实验输入的控制实现，不称作作者发布的 ToolSandbox 搜索实现。
- Common Random Numbers 的配对控制原则参考 Glasserman & Yao, *Some Guidelines and Guarantees for Common Random Numbers*。本实验进一步通过单个共享状态树控制同一 `(scenario, seed)` 的模型候选、工具观察和值估值；不同 Seed 仍分别生成新树。

## 历史观察性对照与解释边界

EXP-08 中同场景 Seed 17 的独立 G-S/B-S 在线结果将单列为“未固定候选的观察性对照”。不合并进 EXP-09 主配对表、bootstrap 或有效分母，也不把差异变化单独归因于固定候选池。

结果只解释这 12 个既往已见官方场景的候选与搜索宽度机制。即使共享节点完全一致，也不能直接替代独立在线部署时的候选随机性和性能；不与 Apple 论文 Table 5 的全基准均分排名。

## 冻结记录

- 源码基线：`feat/exp08-benchmark-study@927c62e98abb9ae0d52814494a908256e822a111`。
- 开发分支：`feat/exp09-shared-pool`。
- 固定实现提交、正式生成日期、48 池实际状态及最终冻结记录由首次正式生成前的版本化交接记录补齐；此后不因已观察分数修改协议、场景、Seed、提示、门禁或排序。
- 本协议由 `docs/Spec/EXP-09-fixed-candidate-multiseed.md` 与 `docs/facts/algorithm-and-benchmark-policy.md` 约束。任务书和产品事实不在本文件重复维护。

## 真实试点停止门

任务书允许最多两棵开发试点树。若两棵真实试点均无法形成至少两个不同、schema 合法的可扩展动作，并让 Beam 实际同时扩展不同父节点，则停止，不启动正式 48 棵树。已实际完成：`get_wifi/17` 与 `turn_on_cellular_low_battery_mode/23`。两池每个被扩展父节点的两个 Qwen 候选槽均产生相同语义动作；Beam 多父扩展层均为 0。故正式实验未开始，协议未进入正式生成冻结阶段；不得另改温度、提示、生成方法或门禁后继续冒充本协议。
