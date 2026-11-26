# EXP-09 固定候选池 × 多 Seed 正式结果

固定源码 SHA：`6d442f8dc48b87ef441c5cb983d8a402263c16dc`。登记 48/48 池；通过完整状态、两份官方分数、回放核对的池 48/48；官方策略评价 96/96。

| 指标 | Greedy top-1 | Beam top-2 |
|---|---:|---:|
| 官方 similarity 均值 | 0.6450 | 0.6412 |
| 逻辑 LLM 请求总数 | 439 | 538 |
| 逻辑 token 总数 | 277352 | 371845 |
| 逻辑工具执行总数 | 119 | 147 |

B−G 的48池配对 similarity 均值差为 -0.0037；Beam胜/同/负为 2/42/4。按12个场景聚类、每任务4个Seed先取均值的10,000次百分位bootstrap区间为 [-0.0982, +0.0972]。这只描述冻结的12任务子集。

真实多父扩展 8/48 池；Greedy/Beam选中节点序列不同 7/48，官方分数不同 6/48。跨池有342个候选响应槽，其中146个是去重重复槽；48池内 `candidate_id` 重复数为0。根层工具候选有53槽且53个动作均不同。280个候选响应槽标记为两策略可见，其中159个是带数值value的唯一候选、121个是复用既有身份的重复槽；两策略共有119条已执行的工具观察。共享候选/轨迹实际保存在池的同一对象中，策略只根据各自前沿选择；运行后48/48池的离线回放路径和逻辑成本计数一致。

共享建树的物理成本为538次模型请求、371,845个已知tokens、147次工具执行，未知token请求为0。策略逻辑成本仍分开核算：Greedy为439次请求、277,352 tokens、119次工具执行；Beam为538次请求、371,845 tokens、147次工具执行。物理共享建树开销与两策略逻辑记账含义不同，不能据此声称Beam部署成本更低。

跨48池共有 342 个候选响应槽（含 146 个去重重复槽）；池内 candidate_id 重复数为 0。其中 280 个响应槽标记为两策略可见，包含 159 个共享且有数值value的唯一候选、121 个复用既有候选的重复槽，以及 119 条已执行的共享工具观察。候选清单在池内只存一份，公共响应按同一 candidate_id 复用；两策略私有前沿产生的节点仅对相应策略可见。

## 逐任务四 Seed 对照

| 官方场景 | Greedy均值 | Beam均值 | B−G | 多父扩展池 |
|---|---:|---:|---:|---:|
| add_contact_with_name_and_phone_number | 0.9271 | 0.9271 | +0.0000 | 0/4 |
| add_reminder_content_and_date_and_time | 1.0000 | 1.0000 | +0.0000 | 0/4 |
| get_wifi | 0.8997 | 0.8997 | +0.0000 | 0/4 |
| modify_contact_with_message_recency | 0.2500 | 0.2500 | +0.0000 | 4/4 |
| remove_contact_by_phone | 0.7800 | 0.4019 | -0.3780 | 0/4 |
| remove_reminder_with_recency_latest_alt_3_distraction_tools | 0.1667 | 0.5833 | +0.4167 | 1/4 |
| search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled | 0.6667 | 0.6667 | +0.0000 | 2/4 |
| send_message_with_contact_content_cellular_off | 0.7280 | 0.7280 | +0.0000 | 1/4 |
| turn_on_cellular_low_battery_mode | 0.6579 | 0.6579 | +0.0000 | 0/4 |
| turn_on_location_low_battery_mode | 0.9079 | 0.8246 | -0.0833 | 0/4 |
| turn_on_wifi_low_battery_mode | 0.6483 | 0.6483 | +0.0000 | 0/4 |
| update_contact_relationship_with_relationship | 0.1073 | 0.1073 | +0.0000 | 0/4 |

逐任务四 Seed 配对结果见 [`exp09-by-scenario.csv`](exp09-by-scenario.csv)；48 池的完整登记、Run 目录及回放核验见 [`exp09-pool-registry.csv`](exp09-pool-registry.csv)，原始 pool、paired result 与轨迹位于 `../EXP-09/pools/`。每个单池两个官方分数均由固定版本 ToolSandbox 评价器生成。

此机制实验中，若两策略在同一共享树上得分不同，反映各自从相同候选/观察/value 图中选择了不同路径；不代表两种算法使用了相同的逻辑成本。物理建树调用由候选树构造共享，逻辑预算仍分策略核算。

## 可复核的路径差异

- `remove_contact_by_phone / seed 17`：Greedy路径先按电话号码 `+12453344098` 查询唯一联系人ID，再使用该ID删除，官方 similarity `0.9885`；Beam选取了把电话号码误当 `person_id` 的调用，工具返回 `NoDataError` 后结束，官方 similarity `0.2424`。两条路径都来自 `course12_remove_contact_by_phone__seed17/pool.json` 中同一份候选树和观察。
- `remove_reminder_with_recency_latest_alt_3_distraction_tools / seed 17`：Greedy从根节点直接finish，官方 similarity `0.0`；Beam选择公开查询当前时间、查询提醒、删除目标提醒的路径，官方 similarity `1.0`。该池说明相同共享候选允许策略选择差异路径，也显示宽度2的收益不保证跨Seed或跨任务普遍出现。
- `turn_on_location_low_battery_mode / seed 17`：两策略共享了“关闭低电量模式”的公开观察；Greedy继续开启位置服务，得分 `0.9912`，Beam在此前状态finish，得分 `0.6579`。这表明策略差异可以来自对相同节点后续候选的保留/选择，而非不同环境或不同候选请求。

完整实际命令为：`python results/validation/COURSE12-FINAL/scripts/run_formal_exp09_pools.py`，脚本退出码0。统计复算命令为：`python results/validation/COURSE12-FINAL/scripts/analyze_exp09_pools.py`，退出码0；两者均使用项目 `.venv` 的 Python 3.11。该机制样本的 ToolSandbox `official_evaluation.success` 字段仍为 `null`，因此本报告只给官方连续 similarity 和所选路径证据，不将其改称官方二元成功率。历史两棵EXP-09试点保留在 `../EXP-09/pilots/`，未混入这48池。
