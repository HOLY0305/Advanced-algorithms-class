# EXP-09 最终交接（停止于试点分支门）

## 结论

共享候选池构建、独立 ToT BFS 前沿、真实官方工具执行、官方评价、物理/逻辑预算记录与离线策略重放均已实现并由自动化测试验证。真实 Qwen/ToolSandbox 两棵开发试点都发生双槽候选重复，Beam 没有获得第二个不同合法候选，也没有出现多父扩展。根据 SPEC 与用户指令，正式 48 棵共享池和 96 份正式策略评价没有启动；本任务不能标为完整。

**交付状态：`PARTIAL_BLOCKED`。** 阻断具体为本轮冻结的 Qwen `independent` 两槽生成在两种不同任务试点中均重复同一动作，无法建立 Beam 多路径真实性；没有用提示、温度、候选过滤或任务名单调整绕开该条件。

## 固定源码与验证

- 分支：`feat/exp09-shared-pool`
- 首个实现提交：`126c6bac494e38510d5ad2b0cca76abb34c01083`
- 当前固定源码 SHA：`b7cca1453444ec7033d760aa002b3847b879380f`
- 研发自检：[`self-check.md`](self-check.md)
- 独立审查：[`independent-review.md`](independent-review.md)（当前 SHA 的代码/测试复审通过；整体因 Beam 停止门为 `PARTIAL_BLOCKED`）
- 场景成员核对：[`scenario-membership.csv`](scenario-membership.csv)
- 两棵真实开发池及评分：[`pilots/`](pilots/)
- 试点结论：[`pilot-report.md`](pilot-report.md)
- 运行协议：[`experiment-protocol.md`](experiment-protocol.md)
- 共享树设计：[`shared-pool-design.md`](shared-pool-design.md)
- 复现：[`reproduce.md`](reproduce.md)

## 规模与统计状态

- 计划正式：48 棵共享树、96 个宽度策略评价。
- 实际正式：0 棵池、0 份正式策略评价。
- 实际开发试点：2 棵池、4 份官方策略评分。
- 12 任务×4 Seed 的正式配对表、任务级 bootstrap、正式机制案例和成本比较没有生成。
- 原课程论文没有修改；没有生成假装含有正式结果的 `course-paper-with-exp09.md`。试点论文增补边界见 [`paper-addendum.md`](paper-addendum.md)。

## 权限边界

没有改动 `main`、合并、推送、启动额外模型实验、增加付费 API 或修改 Apple 工具/评价器。模型服务和 Key 配置保持原样。后续如需解决候选重复并重开正式研究，需要先确认新的候选多样性控制方案和对应实验协议，再执行新一轮试点。

## 本次源码文件

- `src/agent_eval/shared_pool.py`
- `src/configs/exp09-fixed-12-subset.yaml`
- `src/configs/exp09-shared-pool.yaml`
- `src/tests/test_shared_pool.py`

## 后续修订

首次独立审查发现预算和异常边界测试不足。当前提交补充了 token/工具预算、模型传输异常、环境执行异常及未知成本重放测试，并修复了异常工具调用的逻辑成本重放。最新定向测试 10 passed、完整 pytest 132 passed、编译和 `git diff --check` 均退出码 0。两棵原始试点没有重跑，正式池仍为 0；停止原因仍是 Beam 未形成多路径。

新的隔离上下文已对最终 SHA 独立复核：代码与新增测试通过；重放验证两池均确定、无 Beam 多父扩展，正式池目录为 0。独立完整 pytest 为 132 passed，编译和基线到提交的差异检查均退出码 0。详细命令、验收边界及限制见 [`independent-review.md`](independent-review.md)。
