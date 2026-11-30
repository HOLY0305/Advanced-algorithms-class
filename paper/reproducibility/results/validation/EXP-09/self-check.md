# EXP-09 研发自检记录

## 固定 Git 状态

- 分支：`feat/exp09-shared-pool`
- 基线：`927c62e98abb9ae0d52814494a908256e822a111`
- 首个实现提交：`126c6bac494e38510d5ad2b0cca76abb34c01083`
- 当前固定源码提交：`b7cca1453444ec7033d760aa002b3847b879380f`
- 提交后工作区：干净（`git status --short --branch` 仅显示当前分支，无文件差异）。
- `main` 未改动；没有合并或推送。
- 源码范围限于共享候选树入口、冻结场景/运行配置和定向自动测试。

## 环境检查

- 项目虚拟环境：Python 3.11；官方 ToolSandbox worker：Python 3.11.16，固定 commit `c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`。
- `agent-eval init --config configs/exp09-shared-pool.yaml`：退出码 `0`。模型服务返回配置路由 `route-a1-qwen3-vl-8b`，`127.0.0.1:18028/v1`，ToolSandbox 工具 schema 读取成功，token 预检查返回 149 输入 tokens。真实 Qwen 请求的响应模型字段也记录为该路由 alias。
- `scripts/audit_scenarios.py`：退出码 `0`，12/12 个冻结 ID 各自恰好存在于 EXP-08 的 CORE53 或 EXT233 清单中；见 [`scenario-membership.csv`](scenario-membership.csv)。
- 两个开发池命令均退出码 `0`；完整轨迹和结果在 [`pilots/`](pilots/)，汇总见 [`pilot-report.md`](pilot-report.md)。

## 首个实现提交的自动化检查（历史记录）

| 检查 | 命令 | 结果 | 退出码 |
|---|---|---:|---:|
| M1～M6 与既有实验完整项目回归（含 EXP-09 新增定向测试） | `src/.venv/Scripts/python.exe -m pytest -q` | 128 passed | 0 |
| 全源码/测试编译 | `src/.venv/Scripts/python.exe -m compileall -q agent_eval tests` | 完成 | 0 |
| 新共享池定向测试（本轮修复预算终止离线重放分支后） | `src/.venv/Scripts/python.exe -m pytest -q tests/test_shared_pool.py` | 6 passed | 0 |
| Git 差异空白检查 | `git diff --check` | 通过 | 0 |
| 试点候选/共享节点审计与统计重生成 | `src/.venv/Scripts/python.exe results/validation/EXP-09/scripts/audit_pilots.py` | 2 pools / 4 策略评价 / 15 条共享证据 | 0 |

完整 pytest 实际耗时 91.61 秒。执行时无其他 pytest/Python 测试进程，约 3.6 GB 可用物理内存；未关闭用户虚拟机或其他程序。

## 真实试点结果与停止

真实完成 2 棵开发试点共享池，共 4 份策略官方评分；正式池为 0、正式策略评价为 0。两池所有已扩展父节点的双候选槽都在语义动作层面重复，Beam 多父扩展层均为 0。按 SPEC 的真实 Beam 分支停止门，未运行后续 48 棵正式共享池。

此处没有把试点成绩标成正式统计，也没有创建缺失成绩为 0 的正式配对表。分析限制和论文交付状态见 [`analysis-report.md`](analysis-report.md)、[`paper-addendum.md`](paper-addendum.md) 与 [`final-handoff.md`](final-handoff.md)。

## 清理与凭据

- 模型 Key 仅在每条 PowerShell 运行进程中从 `.env` 载入，并在命令结束时移除；没有写入任何结果文件或 Git。
- 对 EXP-09 目录 23 个交付文件进行 Key 字符串扫描，命中数为 0；`src/.env` 未被 Git 跟踪。
- 两次 ToolSandbox CLI 调用结束后，检查到残留 `toolsandbox_runtime_worker.py` 进程数为 0；测试进程数为 0。没有修改 Windows 持久环境变量或用户服务。
- `src/.env` 未加入 Git。

## 独立审查后续验证

首次独立审查指出，共享池调度层尚未用测试覆盖 token 预算耗尽、工具预算耗尽、模型传输异常和环境工具执行异常。后续修订保持任务范围不变，增加了对应的离线测试，并修复了一个成本重放缺口：工具执行异常时，若底层是否已调用工具未知，策略预算会按保守规则计入该次尝试；共享池记录现在明确哪些策略消耗了工具预算，`replay_pool()` 可重现此逻辑成本。若异常明确标记工具从未调用，则释放预算预留，并在轨迹记录为空消耗。

- 新固定提交：`b7cca1453444ec7033d760aa002b3847b879380f`，仍在 `feat/exp09-shared-pool`。
- 定向测试：`src/.venv/Scripts/python.exe -m pytest -q tests/test_shared_pool.py`，10 passed，退出码 0，1.83 秒。
- 完整回归：`src/.venv/Scripts/python.exe -m pytest -q`，132 passed，退出码 0，92.01 秒。
- 编译：`src/.venv/Scripts/python.exe -m compileall -q agent_eval tests`，退出码 0。
- 差异检查：`git diff --check`，退出码 0。
- 新增用例覆盖 token 与工具预算终止、模型超时及未知 token 用量、工具执行异常下的未知成本、明确未调用时的预算释放，并核对离线重放成本。
- 未重新调用 Qwen 或生成 ToolSandbox 试点/正式池；原有两棵真实试点及其分数不变。
