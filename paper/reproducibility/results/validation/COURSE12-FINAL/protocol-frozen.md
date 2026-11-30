# COURSE-12 实验协议冻结记录

## 优先依据与不可变边界

教师原始要求优先于项目内部EXP研究安排。教师要求：[原文](../../../docs/课程要求_选题十二_原文.md)。详细执行范围：[COURSE-12任务书](../../../docs/Spec/COURSE-12-final-closure-workorder.md)。源码基线为`feat/exp09-shared-pool@b7cca1453444ec7033d760aa002b3847b879380f`；本轮分支`feat/course12-final-closure`。

历史EXP-08的964条Run只读，963个原始官方评分、1个模型协议技术异常；原始分数不改。历史ToolSandbox固定版本为`c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`，模型配置路由为`route-a1-qwen3-vl-8b`。路由别名不证明底层权重或量化文件身份。禁止付费API、改官方评分器、隐藏目标泄漏、按结果换场景、合并或推送。

正式运行前冻结的源码提交为`feat/course12-final-closure@6d442f8dc48b87ef441c5cb983d8a402263c16dc`，该提交包含课程10场景subset、统一基础配置、确定性参数回归测试和顺序矩阵Runner。冻结时`src/`工作区干净；模型初始化命令于2026-11-23真实返回成功，Qwen路由、ToolSandbox worker 3.11.16、固定上游commit、工具schema与输入token预检查均可用。140槽已生成并核对唯一；[`goal-rubric.md`](goal-rubric.md)和参数协议在本轮新增Qwen完成请求之前冻结。正式Run按矩阵顺序单进程串行执行，Runner在每次运行后写入Run registry和槽位状态；没有评分的Run保留为技术异常并单独登记。

## 既有基线的指标约定

- 主对照：286场景Direct、Greedy-Schema、Beam-Schema；R计划286、有效285、技术异常1；G-S/B-S各286有效。
- 另报告CORE53的Greedy/Beam evidence门禁消融，各53 Run，不与主对照分母混合。
- 官方`similarity`为连续官方评价；`similarity == 1`称“官方严格满分率”，不称官方成功率。
- 自定义课程目标仅依据公开任务文字、公开工具观察和所选执行路径；满足充分且必要的rubric为SUCCESS，不满足为FAIL，证据不足为UNKNOWN。官方隐藏milestone不参与Agent规划和rubric定标。10场景Rubric须在任何本轮新模型实验之前冻结。
- 课程正式平均步数统一定义为`selected_path_tool_executions`；Direct按其整条实际路径计算。无工具的正常失败记0步，技术异常另列；可判定完成样本另报条件步数。
- 全搜索成本与所选路径成本分别报告：模型请求、已知/未知tokens、工具调用；预算上限不是实际相等成本。

## 阶段3参数实验

官方ToolSandbox SHA=`c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`，模型路由`route-a1-qwen3-vl-8b`，`scenario_seed=0`，温度0.7，输出上限512 tokens，候选生成`independent`，门禁`schema_only`，finish策略`original`，ToT Beam宽度固定2，token上限64,000，工具上限32。外层Seed固定17、23。十个固定场景及7种配置写在[`parameter-protocol.md`](parameter-protocol.md)和[`parameter-matrix.csv`](parameter-matrix.csv)；共计划140个真实Run。

唯一变更轴：K1/K3改候选数k为1/3；D2/D6改深度d为2/6；B12/B24改LLM请求上限为12/24；BASE为k=2,d=4,B=48。每个配置其余参数与BASE一致。每个槽独立初始化与保存四类Run文件，不因正常低分/finish重跑。仅客观技术异常可保留失败证据后补缺失槽。

场景：`get_wifi`、`add_contact_with_name_and_phone_number`、`send_message_with_contact_content_cellular_off`、`turn_on_cellular_low_battery_mode`、`add_reminder_content_and_date_and_time`、`remove_contact_by_phone`、`update_contact_relationship_with_relationship`、`modify_contact_with_message_recency`、`search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled`、`remove_reminder_with_recency_latest_alt_3_distraction_tools`。不根据历史或新分数换样本。若存在使用系统实时钟的任务，按预先识别的任务族整族做敏感性补表，不从主清单事后剔除。

## 阶段4 EXP-09共享候选多Seed

原冻结协议不变：12个场景×Seeds17/23/31/47=48棵新共享池，每池ToT BFS宽度1与2各一份官方评价，共96份。独立逻辑预算每策略64k tokens、48 completion请求、32工具；候选数2、深度4、温度0.7、schema_only、scenario_seed0。相同公开节点的动作、工具观察、value必须同池同源；策略前沿和逻辑预算独立。

EXP-09历史两棵试点未产生Beam多父扩展的事实保留为试点观察；不再把它当正式Run的停止条件。候选无分叉/策略同分是正式结果，不是技术失败。仅共享动作/观察/value一致性无法成立或实际服务故障才记录对应技术阻断。

## 统计与解释

课程140槽以相同scenario×seed配对官方similarity，任务（10个场景）作为不确定性分析单位；先对每任务两Seeds取均值，再对任务等权。报告逐场景/Seed配对、配置分母、成功SUCCESS/FAIL/UNKNOWN、严格满分率、统一工具步数、全探索成本、实际分叉/重复及预算停止。阶段4以12任务家族为重采样单位，保留每任务四Seeds。不把286或扩展任务结果冒充Apple2025 Table 5同协议排名；官方历史协议只说明差异。
