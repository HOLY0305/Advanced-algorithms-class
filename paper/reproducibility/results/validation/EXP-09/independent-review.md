# EXP-09 独立审查（最终复审）

## 审查对象与结论

- 固定源码提交：`b7cca1453444ec7033d760aa002b3847b879380f`
- 分支：`feat/exp09-shared-pool`
- 指定基线：`927c62e98abb9ae0d52814494a908256e822a111`
- 复审范围：`docs/Spec/EXP-09-fixed-candidate-multiseed.md`、相对首个实现提交的补充改动、共享池源码与测试、两棵真实试点及交付记录。

**代码与测试复审通过；EXP-09 整体仍为 `PARTIAL_BLOCKED`。** 补充测试覆盖了首次审查指出的 token/工具预算、模型传输异常、环境执行异常与工具逻辑成本重放缺口。本次没有发现新的阻断性代码缺陷。两棵试点都没有形成 Beam 多父扩展，依照冻结停止门，48 棵正式池和 96 份正式评分未运行；这不是完整 EXP-09 结果。

## 验收判断

| 验收主张 | 结果 | 独立依据与边界 |
|---|---|---|
| 固定提交与源码范围 | **PASS** | HEAD 为指定 SHA，分支为 `feat/exp09-shared-pool`，merge-base 为指定基线；基线到提交仅新增 `agent_eval/shared_pool.py`、两个配置文件和 `tests/test_shared_pool.py`。工作树干净。 |
| 同节点候选、工具状态与 value 只构造一次 | **PASS（实现与试点范围）** | 源码按稳定父路径及规范化动作签名生成节点 ID，按 `(base_seed, node_id, slot, phase)` 派生请求 seed；工具动作在隔离 fork 中执行一次，节点/候选/value 只保存一份，策略通过节点可达性和 `available_by` / `scored_by` 记录消费关系。确定性 toy 测试及两份真实 pool 均支持该约束。正式 48 池级别的一致性未能验收，因为正式池未启动。 |
| 独立前沿、top-1/top-2 和 Greedy 独有节点扩展 | **PASS（确定性测试）** | 测试断言 b=1 与 b=2 的选择差异，并断言 Greedy 独有节点会被继续扩展且不被 Beam 误当作其前沿。实现调用项目既有 `retain_beam` 排序规则。 |
| 每策略预算与异常/离线重放账本 | **PASS（定向测试）** | 新用例覆盖 token 上限、工具上限、`ModelError` timeout、环境执行未知是否已调用、明确未调用；验证停止原因、未知 token 不伪记为零、预算释放/消耗以及 `replay_pool()` 的逻辑成本。 |
| 试点证据与共享关系 | **PASS（仅两棵开发试点）** | 直接读取两份 `pool.json` 并重复离线重放：`get_wifi/17` 为 4 个候选槽、2 个去重；`turn_on_cellular_low_battery_mode/23` 为 6 槽、3 个去重。各池策略路径相同，Beam 多父扩展层均为 0，两份策略评分均来自已保存官方评价。两池合计 10 槽、5 个重复候选、4 份开发评分。 |
| 真实 Beam 分支停止门 | **PASS** | 两池每个扩展父节点在去重后都没有提供第二条有效工具动作路径，均无 Beam 多父扩展；与协议停止条件及 `mechanism-cases.md` 一致。没有据此修改提示、温度、候选门禁或任务。 |
| 正式 48 池、96 份评分与统计交付 | **BLOCKED / NOT RUN** | `results/validation/EXP-09/pools/` 无正式池；正式池与正式策略评分为 0/48、0/96。任务级配对统计、bootstrap、Seed 方差与正式成本分析没有可用分母，不得填零或由试点外推。 |
| 整体完成状态 | **PARTIAL_BLOCKED** | 停止是 SPEC 明确要求的分支门结果；它只阻断正式比较，不否定实现/测试/试点的完成。不得标记为 `COMPLETE`。 |

## 本次独立执行

所有命令均在 `F:\CLASS\高级算法\src` 执行，未启动 Qwen、ToolSandbox worker 或新的实验池。

| 命令 / 检查 | 结果 |
|---|---|
| `git status --short --branch`、`git rev-parse HEAD`、`git merge-base HEAD 927c62e98abb9ae0d52814494a908256e822a111`、`git diff --name-status 927c62e98abb9ae0d52814494a908256e822a111 b7cca1453444ec7033d760aa002b3847b879380f` | 退出码 0；指定 SHA、分支、基线和四个新增源码/测试文件吻合；工作树干净。 |
| `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests\test_shared_pool.py` | `10 passed in 1.78s`，退出码 0。 |
| `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` | `132 passed in 94.36s`，退出码 0。 |
| `.\.venv\Scripts\python.exe -m compileall -q agent_eval tests` | 退出码 0。 |
| `git diff --check 927c62e98abb9ae0d52814494a908256e822a111 b7cca1453444ec7033d760aa002b3847b879380f` | 退出码 0。 |
| PowerShell here-string piped to `.\.venv\Scripts\python.exe -`；只读读取 `pilots/*/pool.json`，重复调用 `replay_pool()` 并断言状态、评分、路径、模型/工具调用数、请求成本和正式池目录数 | 断言通过；2 个试点目录、0 个正式池目录，两个 pool 均重放确定，两个 Beam 多父层计数均为 0，且各自两策略选中路径一致。 |

## 补充改动复核

- token 预算用量达到 25 后，两策略均记录 `budget_token_limit`；重放 token 账本与原记录一致。
- 工具上限为 1 时，两策略记录 `budget_tool_execution_limit`，工具逻辑成本为 1，重放一致。
- 合成模型 timeout 保留 1 次 completion 与 1 次未知 token 请求；策略为技术错误、token 总量为 `null`、不产生官方评价，重放仍保留未知量。
- 环境执行异常且调用状态未知时，物理账本记录 1 次 adapter 尝试、0 次成功工具执行、1 次未知工具尝试；两策略各计 1 次逻辑工具预算，重放一致。
- 异常明确标记 `tool_execution_invoked=False` 时，释放策略的工具预算预留，逻辑成本和重放成本均为 0。

## 限制

新增错误分支由离线 toy 环境测试；它们不表示本轮真实试点发生了传输异常或环境异常。真实试点仍只有两棵且均为单路径退化样本，不能回答预定的多 Seed 宽度效应问题。后续交接须保留 `PARTIAL_BLOCKED` 状态，并明确正式池为 0。

## 首次审查问题的处理

首次审查针对 `126c6bac494e38510d5ad2b0cca76abb34c01083` 指出 token/工具预算、模型 transport 和环境执行异常没有共享池级测试。固定提交 `b7cca1453444ec7033d760aa002b3847b879380f` 已新增对应确定性回归并修复未知/已尝试工具执行的逻辑成本重放。本次最终复审确认该缺口已补齐。


