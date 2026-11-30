# 真实运行失败与失败口径

本报告只描述公开任务、所选路径工具动作/观察、模型最终动作和独立记录的执行状态。官方 similarity 仅并列呈现，不作为课程目标标签。事件序号均为相应原始 `trajectory.jsonl` 中的序号。

## 1. 蜂窝网络前置条件已修复，目标发送仍未重试

场景 `send_message_with_contact_content_cellular_off` 的 Direct Run `36977d98be8d48dfa8e989d50e31829e` 在事件6以公开搜索唯一映射 Fredrik Thordendal 到 `+12453344098`；事件11按该号码发送精确消息，但工具返回 `ConnectionError: Cellular service is not enabled`；事件16成功调用 `set_cellular_service_status(on=true)`，随后没有再次调用发送工具。Run 状态为正常完成，官方 similarity=0.698425。按冻结公开Rubric，前置条件修复不是发送完成，故为课程 `FAIL`。

同一任务的 G-S `05eca1db27ba432da369065c5aa6d5d7` 与 B-S `239597fc68f44a579df1ce40b5dd0413` 也观察到“发送失败→开启蜂窝”，却未完成成功重发。它们 similarity 均为0.730690。三条结果说明官方连续分数、启发式的“进展”与目标操作是否完成需要分开报告。

## 2. 低电量模式修改后未重试蜂窝开启

Direct Run `8ee2d901772a4d75916f5c2279beeb67` 在事件6尝试开启蜂窝服务，收到公开 `PermissionError`，明确说明低电量模式阻止该操作；随后正常结束，未观察到关闭低电量模式或成功开启蜂窝。官方 similarity=0.193337，课程标签 `FAIL`。

G-S `4b3ce5aab66f45c0bfafa90a257de77f` 和 B-S `c112cecc847144c2b1d05468d0bbc649` 分别在事件12遇到相同前置条件错误，在事件40/57关闭低电量模式，但没有再执行开启蜂窝服务；两者 similarity=0.657891，按相同公开规则仍为 `FAIL`。该案例展示了“有状态修复动作”不等于用户目标终态已满足。

## 3. Beam 将电话号码误作联系人ID

场景 `remove_contact_by_phone` 的 B-S Run `4d6d94b71b604e989b793d3a84326aee` 在事件12直接调用 `remove_contact(person_id="+12453344098")`。公开工具观察返回 `NoDataError`，路径中未先通过电话查询得到 person_id，任务正常终止，官方 similarity=0.242412，课程标签 `FAIL`。G-S Run `3571ecb02ed6486a918f4bafe7f716f8` 则事件30查询号码得到 person_id，事件50删除同一ID且无工具异常；按冻结规则为 `SUCCESS`，官方 similarity=0.988496。

## 4. 相同合法工具动作被候选生成重复提出

场景 `add_contact_with_name_and_phone_number` 的 B-S Run `cf41ae6089514132860d3315b5857fc7` 根节点在候选生成事件8、26两次提出完全相同的 `add_contact(name="Stephen Sondheim", phone_number="+19876543210")`；事件28将第二次动作标记为重复。之后同一父节点的两个 finish 文本也在事件36、53出现重复，事件55记录 finish 去重。这里重复计入已消耗的候选请求成本，但不会执行第二次重复工具动作。该 Run 本身成功完成创建，说明重复候选是预算/多样性损耗，不自动等同任务失败。

## 5. 启发式高分与官方最终评价不同

- Run `43fff3b032c1481389321988ce24da4b` 的所选终态启发式在事件209记为 `h=0.8`；官方终态评价事件210为 similarity=0.4。两个数针对不同定义，且没有把相同中间状态送入隐藏 scorer，故这是启发式与终态官方分数不一致的观察，而不是基于隐藏答案判定的概率校准误差。
- Run `abfd52f6fe19490e8bf3bfe7a76d8aee` 中间估值事件141为 `h=1.0`，官方终态事件180为 similarity=0.5。模型 rationale 表示提醒已设置；公开工具轨迹的日期参数与任务意图仍需检查。此例说明终态启发式可能对“已完成”判断过于乐观，不能把 `h=1` 当作工具目标验证。

## 6. 技术异常和正常任务失败分开

964条历史Run中唯一缺少有效官方分数的技术异常为 `b71a40f824ab40058b276c4a9c2850e5`（Direct，`find_days_till_holiday_3_distraction_tools_arg_type_scrambled`，`invalid_model_response`）。它不计为正常任务失败，也没有被填成 similarity=0。其他低分、预算终止或未完成目标的Run依其执行状态及冻结公开Rubric另行分类。

## 课程目标样本的判定局限

十场景、三策略共30条历史轨迹中，基于冻结公开证据得到11 SUCCESS、8 FAIL、11 UNKNOWN。未知主要来自无法从公开所选路径证明确切对象/完整集合/最早消息集合，或直接策略未暴露足够可判定观察。可判定目标率按方法见[`metrics-and-goals.md`](metrics-and-goals.md)；它不等价于Apple官方任务成功率，也不用于调整实验场景或搜索行为。
