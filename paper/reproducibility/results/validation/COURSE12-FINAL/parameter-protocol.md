# 课程单因素参数实验协议

**状态：预注册协议已执行。** 下方140槽矩阵和[`goal-rubric.md`](goal-rubric.md)均在本轮参数实验的任何Qwen completion之前冻结。源码冻结为`feat/course12-final-closure@6d442f8dc48b87ef441c5cb983d8a402263c16dc`（2026-11-23，工作区干净）；先前72次估值复核是独立纯文本请求，不执行Agent任务。正式Run前Qwen/ToolSandbox `init` 返回成功。场景公开提示与tool allowlist由固定ToolSandbox只读加载核验，见[`scenario-readiness.md`](scenario-readiness.md)。实际矩阵140/140槽全部完成且均有官方评分，实际登记见[`parameter-run-registry.csv`](parameter-run-registry.csv)，分析见[`parameter-analysis.md`](parameter-analysis.md)。

## 固定变量

- ToolSandbox官方commit：`c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`，隔离Python 3.11.16 worker；`scenario_seed=0`。
- 模型路由：`route-a1-qwen3-vl-8b`；基础地址`http://127.0.0.1:18028/v1`；temperature=0.7；每请求输出上限512 tokens。
- 任务方法：`planner=beam`，ToT工具状态搜索，beam width=2；候选method=`independent`，candidate gate=`schema_only`，finish=`original`。
- 除测试轴外：最大token=64,000、最大工具执行=32；request cap由condition分别设12/24/48。
- 每个场景×Seed×condition创建全新独立Run和环境初始状态。Seeds为17、23。
- 场景、顺序、条件值、预算、成功Rubric在新Qwen结果生成前冻结；若性能低、正常finish、零候选或重复动作，不重试、不替换场景、不改提示。只可对客观技术错误保留原Run后补缺失槽，并单独记重试关系。

## 预注册条件

| condition | k | d | B：LLM请求上限 | 相对BASE唯一变化 |
|---|---:|---:|---:|---|
| BASE | 2 | 4 | 48 | 基线 |
| K1 | 1 | 4 | 48 | k=1 |
| K3 | 3 | 4 | 48 | k=3 |
| D2 | 2 | 2 | 48 | d=2 |
| D6 | 2 | 6 | 48 | d=6 |
| B12 | 2 | 4 | 12 | 请求预算12 |
| B24 | 2 | 4 | 24 | 请求预算24 |

十个场景按固定课程workorder顺序，每个场景Seeds17/23相邻，每个`(scenario,seed)`依次运行七个condition，七条件尽量相近时间完成。计划总数 `10 × 2 × 7 = 140`。详细槽位和可执行顺序见[`parameter-matrix.csv`](parameter-matrix.csv)；该CSV由[`scripts/make_parameter_matrix.py`](scripts/make_parameter_matrix.py)生成。

## 指标和分母

每个Run独立保存`config.yaml`、`metadata.json`、`trajectory.jsonl`、`result.json`。主对照从同一scenario、同一Seed的BASE配对K1/K3/D2/D6/B12/B24。官方similarity原始连续值，不替换为目标成功；另报告官方严格满分率、Rubric SUCCESS/FAIL/UNKNOWN、执行状态/技术错误、正常任务失败、选中路径实际工具执行数、全搜索总请求/tokens/工具、候选有效唯一数、重复/拒绝、BFS多父层/剪枝、预算停止和逐层资源。

比较均按计划槽展示`有效评分/技术异常/未执行`分母；UNKNOWN不视为FAIL或SUCCESS。目标达成率同时报告`SUCCESS/(SUCCESS+FAIL)`和总计划槽内UNKNOWN数。成本如有token未知值保持未知，不当零。平均工具步数使用`selected_path_tool_executions`；未选择路径的探索工具成本另计。

不确定性只作描述：每场景两Seed均值后按10个任务等权的配对差。若生成bootstrap区间，以任务为重采样单位、10个任务及2Seed限制明示；不将20 Run当作20个独立任务，不声称全ToolSandbox 1,032场景显著性。

## Clock-relative 敏感性

主分母保持所有10场景。`modify_contact_with_message_recency`和`remove_reminder_with_recency_latest_alt_3_distraction_tools`事先归入Clock-relative组；另提供整组剔除后8任务的描述性表。绝不按单条新结果决定是否剔除。其余绝对日期任务保留在主矩阵和敏感性结果。

## 启动与复现边界

基础Run配置：[src/configs/course12-search-base.yaml](../../../src/configs/course12-search-base.yaml)。十场景Subset：[src/configs/course12-official-10-subset.yaml](../../../src/configs/course12-official-10-subset.yaml)。阶段0初始检查10/10可加载，`agent-eval init` token preflight可用。正式矩阵Runner命令为`python probes/course12_parameter_runner.py`，实跑退出码0；140个Run原件和注册表可复查。复跑工具会读取当前注册表跳过已登记槽；技术错误追加attempt，不会重跑低分或正常finish。此目录报告对应冻结源码SHA `6d442f8dc48b87ef441c5cb983d8a402263c16dc`。
