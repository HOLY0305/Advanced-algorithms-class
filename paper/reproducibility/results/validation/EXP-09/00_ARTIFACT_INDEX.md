# EXP-09 交付索引

**状态：`PARTIAL_BLOCKED`。** 共享树实现、确定性测试与两棵真实开发试点已完成；试点触发任务书规定的 Beam 多分支停止门，正式 48 棵共享树和 96 份正式策略评价未运行。首次审查发现的预算/异常测试覆盖缺口已修复；针对最终提交的隔离复审通过代码、测试与试点停止门检查。该结果不是完整 EXP-09 正式研究。

## 固定代码与依据

- 项目根：`F:\CLASS\高级算法`
- 源码分支：`feat/exp09-shared-pool`
- 固定源码起点：`927c62e98abb9ae0d52814494a908256e822a111`
- 首个实现提交：`126c6bac494e38510d5ad2b0cca76abb34c01083`
- 当前固定源码提交：`b7cca1453444ec7033d760aa002b3847b879380f`
- 源码文件：`src/agent_eval/shared_pool.py`、`src/configs/exp09-fixed-12-subset.yaml`、`src/configs/exp09-shared-pool.yaml`、`src/tests/test_shared_pool.py`
- ToolSandbox 官方 commit：`c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`
- 场景/Seed 计划：12 个任务 × Seeds 17、23、31、47；正式计划 48 池/96 评价。
- 已核实场景成员：[scenario-membership.csv](scenario-membership.csv)
- 算法及运行协议：[experiment-protocol.md](experiment-protocol.md)
- 共享树和双账本设计：[shared-pool-design.md](shared-pool-design.md)

## 真实运行数量

| 数据类型 | 计划 | 实际 | 说明 |
|---|---:|---:|---|
| 正式共享池 | 48 | 0 | 两棵试点未产生 Beam 多路径，按停止条件未启动 |
| 正式策略评价 | 96 | 0 | 不填补、不伪造分数 |
| 开发试点共享池 | 最多 2 | 2 | `get_wifi/17`、`turn_on_cellular_low_battery_mode/23` |
| 开发试点官方策略评价 | 4 | 4 | 每棵池分别对宽度1/2官方评价 |

两个试点均出现每个父节点两个候选槽语义重复；两池 Beam 多父扩展层均为 0。细节见 [pilot-report.md](pilot-report.md) 与 [mechanism-cases.md](mechanism-cases.md)。

## 交付材料

- [试点报告](pilot-report.md)
- [试点池文件](pilots/)，每池含 `pool.json` 与 `paired-result.json`
- [试点策略登记](pilot-run-registry.csv)（4 条策略结果；标记为非正式试点）
- [共享响应/观察/value 审计表](pilot-shared-equality.csv)
- [试点审计摘要](pilot-audit-summary.json)
- [实际机制案例](mechanism-cases.md)
- [正式分析状态](analysis-report.md)
- [课程论文增补状态](paper-addendum.md)；原论文未改，未生成 `course-paper-with-exp09.md`
- [复现方法](reproduce.md) 与离线重放脚本 `scripts/replay_saved_pool.py`
- 场景核对脚本 `scripts/audit_scenarios.py`；试点复核脚本 `scripts/audit_pilots.py`
- [研发自检](self-check.md)
- [独立审查](independent-review.md)（最终 SHA 代码、测试与停止门复审通过；正式实验按要求阻断未运行）
- [最终交接](final-handoff.md)

## 验收状态

- 真实服务与 token 预检查：已通过初始化命令，实际模型响应字段与路由为 `route-a1-qwen3-vl-8b`。
- 共享候选/观察/value：两棵试点以单份节点记录被两个策略引用；15 条共享证据记录，离线重放两次一致且不调用模型/工具。
- 确定性测试：10 项共享池测试通过；完整项目 pytest 132 passed；compileall 与 `git diff --check` 通过。具体命令与退出码见 [self-check.md](self-check.md)。
- 真实 Beam 分支门：未通过（0 个试点多父扩展层）；按用户要求立即停止正式池。
- 独立复审：最终 SHA 的离线复核通过，复审者实测定向测试 10 passed、完整 pytest 132 passed、编译与差异检查退出码 0。正式结果仍为 BLOCKED/NOT RUN。
- `main`、远端和历史 EXP-08 数据未改动；没有合并或推送。

## ChatGPT 外部独立验收（2026-11-23）

- [external-acceptance.md](external-acceptance.md)：复核两棵真实共享候选树、4份官方试点评价、原始主SPEC与衍生协议的停止条件，并独立执行共享池10项定向测试；**代码及试点PASS，正式研究0/48，Work额外增设“无多父分叉即停止”门槛不符合原始任务书**。明确指出Greedy b=1／Beam b=2是同一ToT BFS算法族的两种宽度策略，尚无教师原始必选算法清单的可核证资料。
