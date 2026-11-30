# 试点机制案例与正式案例状态

本文件只报告已执行的两棵开发试点。正式 48 池没有启动，因而不从试点外推正式机制频率。

## 已观察：候选槽语义重复导致树退化

- Pool `get_wifi__seed17`，父节点 `root`：slot 0 与 slot 1 都调用 `get_wifi_status`，参数均为 `{}`；slot 0 的官方观察为 `True`，slot 1 在工具执行前按相同动作签名去重。该父节点只产生 1 个工具状态子节点。Greedy 与 Beam 最终都选 `root → nb48181c7e35a35cc → nd90dd5ea1c8baf6c`，官方 similarity 均为 `0.8815714096235379`。
- Pool `turn_on_cellular_low_battery_mode__seed23`，父节点 `root`：两个槽都提出 `set_cellular_service_status(on=true)`。ToolSandbox 实际返回 `PermissionError: Cellular service cannot be turned on in low battery mode`。错误返回后，模型另行提出关闭低电量模式；两个槽仍重复此动作。再下一节点的两个槽都以普通结束响应终止。整棵树是一条路径，官方分数为 `0.6578906288788461`。
- 该池所有实际扩展父节点的 Beam 宽度均未达到 2 个不同后继。Beam 多父扩展层为 0，剪枝为 0；最终路径与 Greedy 相同。分数、错误和观察均来自保存的官方轨迹，没有用 milestone 反馈给模型或筛选路径。

## 未观察到的正式目标机制

本轮没有观察到：宽度 2 保留多个不同父节点、不同根候选最终同分、Beam 多父扩展提升官方分数、Beam 多父扩展增加成本但未改进、Greedy 专属父节点不在 Beam 前沿后仍由并集继续扩展。这些状态记录为“未观察到”，不能当作反例已被实验验证。

## 停止理由

两个开发试点在不同任务类型下都出现同样的候选塌缩。任务书限制试点最多两棵，并要求真实 Beam 无法扩展至少两条有效路径时停止正式实验。故未运行额外 Qwen 探针，也未运行正式场景/Seed。
