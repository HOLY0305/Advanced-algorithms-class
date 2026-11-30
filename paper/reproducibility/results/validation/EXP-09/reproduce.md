# EXP-09 复现说明（已完成试点）

## 环境与版本

- 源码分支：`feat/exp09-shared-pool`，开发起点 `927c62e98abb9ae0d52814494a908256e822a111`；最终固定源码提交见 [00_ARTIFACT_INDEX.md](00_ARTIFACT_INDEX.md)。
- 项目 Python：`src/.venv`；官方 ToolSandbox Python 3.11 worker、代码 commit 与依赖在 `results/validation/M2-DEV-01/` 既有隔离目录。
- ToolSandbox commit：`c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`。
- 模型路由：`route-a1-qwen3-vl-8b`，温度 `0.7`。凭据只从项目 `.env` 临时读入当前执行进程，未写入本文件或池数据。

## 实际试点命令

以下命令是在 `F:\CLASS\高级算法\src` 执行。PowerShell 进程先按项目已确认的方法从 `.env` 载入 `AGENT_EVAL_MODEL_API_KEY`，执行后清除该进程变量；没有执行 `setx`。每个输出目录为新建的，不覆盖历史材料。

```powershell
.\.venv\Scripts\python.exe -m agent_eval.shared_pool --config configs\exp09-shared-pool.yaml --task-id get_wifi --seed 17 --output-dir ..\results\validation\EXP-09\pilots\get_wifi__seed17
.\.venv\Scripts\python.exe -m agent_eval.shared_pool --config configs\exp09-shared-pool.yaml --task-id turn_on_cellular_low_battery_mode --seed 23 --output-dir ..\results\validation\EXP-09\pilots\turn_on_cellular_low_battery_mode__seed23
```

两条命令实际退出码均为 `0`。它们不是正式 48 池。

## 离线重放

无需 `.env`、Qwen 服务或 ToolSandbox worker；脚本从源码的 `replay_pool` 只读取固定候选和 value，不调用模型或工具：

```powershell
F:\CLASS\高级算法\src\.venv\Scripts\python.exe F:\CLASS\高级算法\results\validation\EXP-09\scripts\replay_saved_pool.py F:\CLASS\高级算法\results\validation\EXP-09\pilots\get_wifi__seed17\pool.json
```

可将路径换成第二个试点池。脚本连续重放两次并验证选择路径/逻辑成本一致；输出的 `model_calls` 和 `tool_calls` 均为 0。运行 `scripts/audit_pilots.py` 可从全部已保存试点重新生成 registry、共享记录 SHA 和摘要 CSV/JSON。

## 账本复算

- 物理成本直接由每池 `physical_build_cost` 汇总；每个实际 completion 的模型 usage 在 `model_requests[].response.usage`。
- 逻辑请求/token 从 `model_requests[].logical_policies` 和同一 usage 重算；未知 usage 单独计数，不当作 0。
- 逻辑工具数从合法动作节点的策略消费者和实际 `executed` 记录重算。
- 每份 `paired-result.json` 保存实际调用原版 ToolSandbox 评价器的原始 `similarity`、milestone/minefield 输出与选中路径。

EXP-09正式48池、统计和论文增补未运行，故不存在对应的复现命令或实验结果。
