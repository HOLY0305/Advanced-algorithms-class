# COURSE-12 实验协议

## 固定环境

- 官方 ToolSandbox 源码提交：`c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`。
- 模型服务路由：`route-a1-qwen3-vl-8b`，通过 OpenAI 兼容接口调用；路由记录不能核验底层权重哈希。
- ToolSandbox worker 使用独立 Python 3.11.16 环境；项目源码和依赖配置见[任务集与代码说明](taskset-and-code-guide.md)。
- 官方工具与评分器保持固定版本；论文使用官方连续 `similarity`，课程目标标签单独按冻结判据统计。

## 实验矩阵

- 历史主对照覆盖286个场景、964个计划运行，其中Direct有1次模型协议技术异常；三方法共同有效场景为285个。
- 参数矩阵为10个固定任务、7个单因素条件、2个Seed，共140个运行；Seed为17、23，`scenario_seed=0`，温度0.7，候选输出上限512 tokens。
- 共享候选池为12个固定任务×4个Seed，共48棵树、96份策略评价；Seed为17、23、31、47。两种策略共享各节点候选、工具观察和估值，分别采用宽度1与2。
- 参数实验使用 `schema_only` 候选检查、`candidate_method=independent`、`finish_policy=original`；共享池与历史协议以对应冻结配置为准。
- BASE搜索参数为`k=2, b=2, d_max=4`，请求上限48；每Run另有64,000 token和32次工具执行限制。共享池每策略逻辑预算为64,000 tokens、48次模型请求和32次工具执行。

## 冻结配置和数据

- [历史对照指标](metrics-and-goals.md)、[参数矩阵协议](parameter-protocol.md)、[共享池报告](exp09-completion.md)。
- [搜索基线配置](../../../../configs/course12-search-base.yaml)、[共享池配置](../../../../configs/exp09-shared-pool.yaml)。
- [ToolSandbox版本与执行框架源码](../../../../agent_eval/environments/toolsandbox.py)、[工作流](../../../../agent_eval/workflow.py)、[Beam排序](../../../../agent_eval/planning/beam.py)、[候选检查](../../../../agent_eval/planning/candidates.py)、[共享池实现](../../../../agent_eval/shared_pool.py)。