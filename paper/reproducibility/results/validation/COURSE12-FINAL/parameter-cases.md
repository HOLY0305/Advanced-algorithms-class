# 参数矩阵中的真实轨迹案例

所有分数来自 ToolSandbox 固定提交 `c8571d7854316d2e1c5f288e59fe1e34e53f6dd1` 的官方 `scenario.evaluation.evaluate`；Run 的候选、工具观察、终止和实际成本可在所列目录的四个原始文件复核。下面只描述观察到的轨迹，不把相关性写成因果证明。

## 分支因子 k：候选数增加并不保证有效分叉

在 `remove_contact_by_phone / seed 17` 上，`K1` Run `4a8aaa84bd204b68a71d8f4034657dd3` 仅生成 1 个工具候选。模型把电话号码 `+12453344098` 直接作为 `person_id` 调用 `remove_contact`，公开工具返回 `NoDataError`；官方 similarity 为 0.2195，公开目标判为 FAIL。`BASE` Run `64d364c9f72242998515049aaa608ec5` 先按号码公开查询到唯一 `person_id`，随后删除该 ID，官方 similarity 为 0.9885，公开目标判为 SUCCESS。`K3` Run `88675667d6924b9ebde104af6ce48811` 官方 similarity 同为 0.9885，生成 6 个候选槽、3 个不同工具动作，17 次模型请求、9,432 tokens；该 Run 没有多父扩展。

跨全部 20 个配对 Run，K1 平均 2.00 个不同工具动作、每个工具候选槽平均 1.00；K3 分别为 3.50 与 7.90，平均候选唯一率 39.5%，而 BASE 为 55.9%。K3 的多父扩展只出现在 3/20 Run。由此可见 k=3 增加了采样和总成本，但不少新增槽是重复动作或未成为多父搜索；在该小任务集里，未观察到总体收益（K3−BASE 平均 similarity −0.0010，任务级 95% bootstrap 区间 [−0.0036, 0.0007]）。

## 搜索深度 d：长依赖可能需要更深，但额外深度有成本

在 `search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled / seed 17` 上，`D2` Run `81294f367fbf4d0fb81a49412f7e5edf` 在深度限制处终止，官方 similarity 为 0.3333，使用 6 次模型请求、4,927 tokens 和 2 次全探索工具动作。`D6` Run `9928e4ccae54460aafb628f36667f558` 执行到第 4 层并完成，官方 similarity 为 1.0，使用 23 次模型请求、26,998 tokens 和 8 次全探索工具动作，发生 1 次剪枝。其公开轨迹仍不足以满足课程目标 rubric 的“取得完整无过滤消息集合”条件，因此二元标签为 UNKNOWN；官方满分不能自动替代课程目标判定。

配对到 10 个任务后，D6−BASE 的平均 similarity 差为 −0.0072，任务级区间 [−0.1147, 0.0965]，没有总体改善证据。D2 的平均实际深度为 1.60，12/20 Run 以 `max_depth` 终止；D6 平均实际深度 2.55，只有 2/20 到达深度上限。更深上限在个别依赖轨迹中允许后续动作，但模型也会提前结束或停滞，不能把最大深度直接解释成实际有效规划长度。

## 请求预算：低上限会截断部分搜索

在 `remove_contact_by_phone / seed 17` 上，`B12` Run `bf2a4c49d5e341e99630c75239ee090e` 因 `budget_llm_request_limit` 终止，使用 12 次请求、6,415 tokens，公开目标已通过号码到 person ID 的可见映射及无错误删除判为 SUCCESS，官方 similarity 为 0.6667。相同场景的 `B24` Run `ca3ad92d01ab43ecb98552b3876b1cd4` 正常结束，13 次请求、7,072 tokens，目标同为 SUCCESS，official similarity 为 0.9885。此例显示课程二元目标与连续官方分数可以不同，也显示请求预算截断可能改变官方轨迹分数，但不能凭单个场景断言一般效果。

在整个矩阵中，B12 有 5/20 Run 因请求上限停止；B24 为 0/20。两者平均官方 similarity 分别是 0.7028 和 0.7291，任务级配对差为 −0.0261，95% 区间 [−0.0627, 0.0002]。所有条件的平均请求数都显著低于各自上限；预算主要影响触及边界的少数 Run，而不是把总预算全部消耗完。

## 实际分支、剪枝和成本的边界

`modify_contact_with_message_recency / seed 23` 的 `BASE` Run `86c63a17ed9a4f7883b3a296a5116f63` 确有多父扩展和 2 个剪枝节点：24 次全探索模型请求、20,495 tokens、10 次全探索工具动作，官方 similarity 0.4。`D6` Run `ac86919c66dd434eb46369c5faefe5bf` 也出现多父扩展，36 次请求、34,864 tokens、14 次工具动作，官方 similarity 仍为 0.4；`B12` Run `304cda5db70f4f8eb4923fe86c631ebd` 在请求上限处停止，官方 similarity 0.2。三条公开轨迹都未能唯一确认当前用户最新已发送消息及其收件人，因此公开二元目标保持 UNKNOWN。

该案例证明树搜索和剪枝在真实运行中并非完全缺席，但多父扩展在七条件各自仅约 0–3/20 Run，频率不足以支持“Beam 总能利用有效分支”的概括。所有成本均采用完整搜索账本；选中路径实际工具步数与未选分支探索成本分别报告。

## 汇总结果位置

每个 Run 的完整 `config.yaml`、`metadata.json`、`trajectory.jsonl`、`result.json` 位于 [`runs/`](runs/)。140 槽的状态、Run ID 和成本见 [`parameter-run-registry.csv`](parameter-run-registry.csv)；条件汇总及配对 bootstrap 见 [`parameter-analysis.md`](parameter-analysis.md) 和 [`parameter-summary.json`](parameter-summary.json)。公开目标标签及事件证据见 [`goal-outcomes-parameter.csv`](goal-outcomes-parameter.csv)。
