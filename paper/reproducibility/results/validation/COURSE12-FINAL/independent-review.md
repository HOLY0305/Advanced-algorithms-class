# COURSE-12 最终独立只读审查

审查日期：2026-11-23。依据为[教师原文](../../../docs/课程要求_选题十二_原文.md)及[最终闭环任务书](../../../docs/Spec/COURSE-12-final-closure-workorder.md)。只读检查原始Run、注册表、参数配置、共享池、论文/PDF、代码指南与Git状态；本报告是本次审查唯一写入文件。

## 总体结论

**PASS｜覆盖证据支持 COURSE12_COMPLETE。** 五项教师任务均有对应论文、真实结果和复核入口；本轮发现的估值排序统计与图表右边距问题已由交付者修正，并对最终文件复查通过。没有遗留的课程验收阻断。

Qwen服务记录能核实请求使用的路由别名及提示/响应/用量表，不能独立证明后端权重文件身份；论文和代码指南已如实限定这一点。远端当前没有 feat/course12-final-closure 引用，但本地状态不能证明一个已删除的历史远端引用从未存在。

## 教师要求逐项状态

| 教师要求 | 状态 | 独立核验 |
|---|---|---|
| 1. 可验证任务集；形式化状态、动作与目标 | **PASS** | ToolSandbox固定commit、286个历史场景、10场景预注册子集及状态/动作/转移/公开目标形式化均有文件和源码入口。Rubric仅用公开工具证据；其文件时间早于首个参数Run。 |
| 2. 至少两种规划策略、共用工具接口 | **PASS** | Direct单路径与ToT-BFS搜索均复用ToolSandbox Adapter；论文没有把Direct称作严格ReAct，也没有把Greedy/Beam误称为不同算法家族。基线登记和共享池原件可追溯。 |
| 3. 估值函数及噪声/偏差 | **PASS** | 24个公开状态各有Seed 17/23/31三条重评分记录，共72条，全部ok，分数在[0,1]；重评分脚本调用ModelAdapter.complete，使用冻结的公开消息和估值提示、tool_choice=none，未执行工具。输入中未发现hidden/milestone/minefield/similarity/gold/evaluator词项。独立复算样本标准差均值0.013231、最大值0.288675、最大极差0.50；12对中2对跨Seed排序变化。 |
| 4. 同预算比较目标、步数、成本和失败 | **PASS** | 964个历史Run原件全部可读且与登记分数及工具成本一致；963个有官方分数，Direct有1个invalid_model_response技术异常（Run b71a40f824ab40058b276c4a9c2850e5）。task_success保持null；官方连续similarity、similarity=1严格满分率与公开Rubric的SUCCESS/FAIL/UNKNOWN分开。 |
| 5. 分支、深度、预算与适用条件 | **PASS** | 140/140槽各有唯一Run ID、官方评分和实际config.yaml、metadata.json、trajectory.jsonl、result.json；逐配置对比确认相对BASE只改一个轴。重新从原始result.json算得BASE均分0.728900、K1为0.607380、D2为0.535247；均与汇总吻合。 |

### 关键复算结果

- 历史286场景主对照（均从两个PROJECT-RECOVERY注册表关联原始result.json复算）：Direct/G-S/B-S官方similarity均值为 **0.470990 / 0.585915 / 0.611456**；严格满分为 **14/285 / 21/286 / 26/286**。统一选中路径实际工具动作均值为 **1.759 / 2.238 / 2.276**，全探索已知token均值为 **2,480.9 / 7,773.1 / 10,343.8**。三策略共同有效的285场景上，G-S−R、B-S−R、B-S−G-S配对均值分别为 **+0.114517 / +0.140857 / +0.026339**；最后一项采用三方法共同有效的285场景，胜/平/负为31/231/23。
- goal-outcomes.csv有170条唯一Run记录：30条历史十场景标签和140条新参数标签；参数Run全部匹配，记录中的官方二元task_success为空值，标签与官方similarity分列。新参数各条件的SUCCESS/FAIL/UNKNOWN与参数分析表一致。
- 对48个正式EXP-09原始池逐一比较注册表、pool.json与paired-result.json：池ID唯一且均不同于pilots/下两棵旧试点；48个池状态完成，两个官方评价各一份，共96份，原始官方分数与登记值相同。独立调用保存池的replay_pool两次后，48/48回放确定性一致，96条策略选择路径、逻辑成本和已存分数均与paired结果吻合，未产生模型或工具调用。重算B−G均值 **−0.003726**，胜/平/负 **2/42/4**；物理成本 **538次请求、371,845 tokens、147次工具执行**；Greedy逻辑成本 **439/277,352/119**，Beam为 **538/371,845/147**（请求/token/工具）。
- 文稿中的估值排序数字曾将同分关系与实际稳定排序混用。交付者已修改分析器，对原评分和复评分统一按节点创建顺序打破并列；最终汇总、分析和论文均为 **2/36** 个Seed比较相对原稳定次序改变。最终分析器和汇总JSON相符。
- 独立读取基线图、参数图和表格数值后，图中均值与CSV/JSON汇总一致。初审时参数图最右侧y轴标注被裁切；交付者调整边距并重新生成图片及PDF，现标注完整。PDF为8页，页面文本框均落在A4页面范围内，主要结果、图表和参考文献页均存在。

## 提交物和Git检查

- 任务集/代码指南中的38个Markdown链接全部解析到现存文件或目录；Python解释器、官方worker、固定场景配置、Adapter、Runner和代表性Run/Pool路径均存在。
- 源码Git根 F:\CLASS\高级算法\src 当前分支为 feat/course12-final-closure，HEAD为 **6d442f8dc48b87ef441c5cb983d8a402263c16dc**；git status --short --branch干净，HEAD为单父提交，本地main未包含此分支提交（main..HEAD为11）；git ls-remote --heads origin feat/course12-final-closure没有当前远端引用。没有本地合并或当前远端分支推送的证据。

审查使用的只读命令/方法包括：Get-Content读取教师原文、任务书及成果；git -C 'F:\CLASS\高级算法\src' status --short --branch、rev-parse HEAD、branch --merged main、rev-list --count main..HEAD、ls-remote --heads origin feat/course12-final-closure；Python标准库/PyYAML逐项读取基线注册表与原始结果、参数注册表与四类Run文件、配置和共享池JSON；在src虚拟环境中对48个保存池重复调用agent_eval.shared_pool.replay_pool；PyMuPDF检查PDF页面文本边界；只读Markdown链接路径解析。没有运行模型、创建Run或修改实验原件。

## 失败案例抽查

对[失败案例](failure-cases.md)所列原始Run抽查了对应trajectory.jsonl事件及result.json：蜂窝网络修复后未重试发送的事件6/11/16和分数0.698425；低电量下开启蜂窝遭PermissionError；Beam以电话号码误作person_id触发NoDataError、以及Greedy查询后删除对应ID的事件30/50；候选重复事件8/26/28；唯一技术异常Run的result.json为error且无官方分数。所述事件、公开观察、终止状态和分数与原件相符。

