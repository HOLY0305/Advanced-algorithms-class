# 任务集与代码使用说明

本说明对应教师《高级算法》选题十二；教师原文为课程口径依据：[课程要求_选题十二_原文.md](../../../docs/课程要求_选题十二_原文.md)。只列当前仓库和既有记录中可核实的文件、命令及数据路径。模型命令会创建新Run；除非复现实验，不要把它们当作只读检查。

## 1. 任务集与固定版本

### ToolSandbox官方任务集

Apple ToolSandbox官方源码固定在commit `c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`。官方总场景数为1,032；本项目既有EXP-08冻结了可离线执行的286个单轮场景：CORE53（53项）与EXT233（233项）。固定名单和运行前就存在的成员核对见：

- [CORE53场景清单](../PROJECT-RECOVERY/core53.csv)
- [EXT233场景清单](../PROJECT-RECOVERY/extended233.csv)
- [286场景运行准备表](../PROJECT-RECOVERY/runtime-readiness.csv)
- [EXP-08 Run注册表](../PROJECT-RECOVERY/core53-run-registry.csv)、[EXT233 Run注册表](../PROJECT-RECOVERY/extended233-run-registry.csv)

EXP-08结果的主要复算入口见第5节。R/G-S/B-S主比较各覆盖286场景；Direct有1个模型协议技术异常，其余285个有分数；两个ToT条件各有286个评分。CORE53另有G-E/B-E门禁消融。EXP-08原始Run保存在`F:\CLASS\高级算法\results\runs\<run_id>\`，Batch清单在`F:\CLASS\高级算法\results\batches\<batch_id>\manifest.json`；各注册表保留Run ID、方法和路径。

### COURSE-12参数实验的10个场景

当前冻结的任务集文件是[`src/configs/course12-official-10-subset.yaml`](../../../src/configs/course12-official-10-subset.yaml)，与原始任务书的十个场景一致：

1. `get_wifi`
2. `add_contact_with_name_and_phone_number`
3. `send_message_with_contact_content_cellular_off`
4. `turn_on_cellular_low_battery_mode`
5. `add_reminder_content_and_date_and_time`
6. `remove_contact_by_phone`
7. `update_contact_relationship_with_relationship`
8. `modify_contact_with_message_recency`
9. `search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled`
10. `remove_reminder_with_recency_latest_alt_3_distraction_tools`

每项都在固定ToolSandbox官方版本中核对过官方ID、公开任务文字和Agent工具allowlist，核对结果见[scenario-readiness.md](scenario-readiness.md)。参数矩阵使用Seeds 17、23与BASE/K1/K3/D2/D6/B12/B24七个单因素条件，共140个计划槽；当前矩阵与登记为[parameter-matrix.csv](parameter-matrix.csv)和[parameter-run-registry.csv](parameter-run-registry.csv)。10场景的公开目标判据见[goal-rubric.md](goal-rubric.md)，三态标签见[goal-outcomes.csv](goal-outcomes.csv)。这项课程子集是有意分层抽样，不能描述为随机抽取的ToolSandbox全量代表样本。

### EXP-09共享候选池子集

EXP-09固定的12个官方场景见[`src/configs/exp09-fixed-12-subset.yaml`](../../../src/configs/exp09-fixed-12-subset.yaml)，Seeds为17、23、31、47，共48个正式场景-Seed池；每池分别评价宽度1/2，共96份官方策略结果。原两棵开发试点保存在[EXP-09/pilots](../EXP-09/pilots/)；它们不占48池正式槽。新正式池原始文件保存在`F:\CLASS\高级算法\results\validation\EXP-09\pools\course12_<scenario>__seed<seed>\`；48条登记及回放状态见[exp09-pool-registry.csv](exp09-pool-registry.csv)，聚合结果见[exp09-completion.md](exp09-completion.md)。

## 2. 工具、模型与环境

- 模型调用：项目`ModelAdapter`通过OpenAI兼容Chat Completions接口访问本地转发`http://127.0.0.1:18028/v1`，配置alias为`route-a1-qwen3-vl-8b`。别名用于核对路由；不能据此推断服务端实际权重/量化文件身份。
- 凭据：`src/.env`中存在`AGENT_EVAL_MODEL_API_KEY`。项目CLI不会自动加载`.env`；运行CLI前需由调用进程按既定安全流程临时提供该环境变量。课程参数Runner与EXP-09顺序Runner读取`.env`中的值。不要将值放进命令行、配置、Run、日志或Git；运行完成后清除临时进程环境变量。不要设置Windows持久用户/系统变量。
- 项目Python：`F:\CLASS\高级算法\src\.venv\Scripts\python.exe`，已核验Python 3.11.16。依赖声明在[`src/pyproject.toml`](../../../src/pyproject.toml)：Python `>=3.11,<3.12`，LangGraph 1.2.22、OpenAI Python SDK 3.52.0、PyYAML 6.0.3；pytest、matplotlib分别列在test/analysis可选依赖中。
- 官方环境：[`ToolSandboxEnvironmentAdapter`](../../../src/agent_eval/environments/toolsandbox.py)经独立JSON stdin/stdout worker调用官方ToolSandbox，不把官方依赖装进项目`.venv`。worker Python路径为`F:\CLASS\高级算法\results\validation\M2-DEV-01\toolsandbox-venv\Scripts\python.exe`，官方checkout为`F:\CLASS\高级算法\results\validation\M2-DEV-01\vendor\ToolSandbox`，脚本为`src/probes/toolsandbox_runtime_worker.py`。三个路径当前均存在；M2记录固定commit、Python版本与依赖检查。
- 场景初始化和工具schema由Adapter加载；官方状态变更、工具返回和官方评价都在此官方环境中执行。Agent只接收暴露工具及可见观察；隐藏官方milestone/minefield不作为目标判据或规划输入。
- 初始化检查：本轮阶段0记录`init`成功，模型路由、token预检查、十个官方场景载入和ToolSandbox worker版本均已验证；该命令不发起Agent任务completion，也不执行目标动作。

## 3. 代码入口与运行数据

| 工作 | 当前文件/入口 | 数据位置 |
|---|---|---|
| Direct与ToT工作流 | [`agent_eval/workflow.py`](../../../src/agent_eval/workflow.py)的`run_workflow()`；无`branch_factor`走Direct单路径流程，有搜索参数则进入`_run_search_workflow()` | 每个Run的`config.yaml`、`metadata.json`、`trajectory.jsonl`、`result.json` |
| 模型和环境 | [`agent_eval/model.py`](../../../src/agent_eval/model.py)、[`agent_eval/environments/toolsandbox.py`](../../../src/agent_eval/environments/toolsandbox.py) | ToolSandbox原始版本在独立worker目录 |
| ToT单因素矩阵 | [`probes/course12_parameter_runner.py`](../../../src/probes/course12_parameter_runner.py)逐行读取冻结CSV，依据基础配置建立独立Run；只将正常完成/停止或技术错误记录到Run登记，不覆盖已登记的正常结果 | `COURSE12-FINAL/parameter-run-registry.csv`；Run目录在`COURSE12-FINAL/runs/<run_id>/` |
| 固定候选共享池 | `agent_eval.shared_pool`中的`build_shared_pool()`、`save_shared_pool()`、`replay_pool()`；课程顺序运行入口为[`run_formal_exp09_pools.py`](scripts/run_formal_exp09_pools.py) | 按历史协议保留在`EXP-09/pools/`，课程索引链接该目录与池登记 |
| 预算、成本和步数 | [`agent_eval/analysis/metrics.py`](../../../src/agent_eval/analysis/metrics.py)提供`selected_path_tool_executions`、`all_exploration_tool_executions`及模型请求/token统计 | 基线见[baseline-steps-costs.csv](baseline-steps-costs.csv)；参数层级账本由参数分析生成 |
| 公开目标判据 | [`label_public_goals.py`](scripts/label_public_goals.py)，按rubric从CSV输入生成三态目标标签；输出路径必须另行指定 | `goal-rubric.md`、`goal-outcomes.csv` |
| 参数复算 | [`analyze_parameter_runs.py`](scripts/analyze_parameter_runs.py)，只读每个Run四文件和参数登记，写课程参数汇总 | `parameter-analysis.md`、`layer-budget-breakdown.csv`及汇总JSON |
| 估值重评分 | [`rescore_value_states.py`](scripts/rescore_value_states.py)使用原公开状态发起纯估值请求，不执行工具；[`analyze_value_rescoring.py`](scripts/analyze_value_rescoring.py)做离线统计 | `value-state-selection.csv`、`value-rescoring.csv`及其汇总 |
| EXP-09复算 | [`analyze_exp09_pools.py`](scripts/analyze_exp09_pools.py)读取48个原始共享池和策略评价，复算配对分数、任务级bootstrap、候选共享、分支及物理/逻辑成本 | `exp09-summary.json`、`exp09-by-scenario.csv`、`exp09-completion.md` |

参数Runner读取`src/configs/course12-search-base.yaml`，把CSV中的条件覆盖到k、深度、请求预算，然后调用本项目既有`_execute_task`流程；每槽有独立配置快照、结果ID及四类Run文件。共享池Runner按固定场景/Seed顺序调用`python -m agent_eval.shared_pool`，正式池与两棵试点区分登记。并非同Seed就有固定候选：只有同一共享池节点被两策略共同引用的动作、观察与value才是同一来源。

## 4. 可用命令

以下命令均以PowerShell在`F:\CLASS\高级算法\src`为工作目录。项目解释器、CLI帮助、参数Runner帮助和EXP-09 Runner帮助已核验；EXP-08批次命令与统计命令在原自检/复现记录中有实际执行记录。带`init`以外的模型运行命令会真实请求Qwen，并新建Run。

### 环境及CLI检查

```powershell
Set-Location 'F:\CLASS\高级算法\src'
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m agent_eval.cli --help
.\.venv\Scripts\python.exe -m agent_eval.cli init --config configs\course12-search-base.yaml
```

已确认Python版本为3.11.16；`init`返回服务/工具初始化及token preflight信息，不执行任务动作。CLI进程必须已安全获得`AGENT_EVAL_MODEL_API_KEY`，因为它不会自动读取`.env`。不要把API key打印到控制台或写入输出。

### 单次Direct与Greedy ToT调用

当前CLI接受`init`、`run`、`batch`、`analyze`、`replay`。单次run参数可用`--task-id`、`--seed`、`--max-total-tokens`、`--max-llm-requests`、`--max-tool-executions`、`--max-steps`及`--max-depth`。例如：

```powershell
.\.venv\Scripts\python.exe -m agent_eval.cli run --config configs\exp08-core-base-r.yaml --task-id get_wifi --seed 17
.\.venv\Scripts\python.exe -m agent_eval.cli run --config configs\exp08-core-base-search-schema.yaml --task-id get_wifi --seed 17
```

第一条是Direct单路径配置，第二条是ToT搜索配置；当前第二份基础配置的planner为Greedy。`run`CLI没有planner-type覆盖参数；需复现Beam时使用明确标成`beam`的batch配置或固定参数runner，不要把Greedy配置称为Beam。上述模板会新建Run，并非读取历史结果。

### EXP-08 Direct / Greedy / Beam Batch复现入口

以下正式批次命令及配置已在EXP-08复现记录中列出，原Run与Batch ID登记可核对。重新执行会产生新Batch和Qwen Run：

```powershell
.\.venv\Scripts\python.exe -m agent_eval.cli batch --config configs\exp08-core-r-batch.yaml
.\.venv\Scripts\python.exe -m agent_eval.cli batch --config configs\exp08-core-g-s-batch.yaml
.\.venv\Scripts\python.exe -m agent_eval.cli batch --config configs\exp08-core-b-s-batch.yaml
```

`R`为Direct；`G-S`/`B-S`为同一ToT工具动作搜索和schema-only候选门禁中的宽度1/2策略。每份Batch配置当前存在；历史执行和Run关联见[PROJECT-RECOVERY/reproduce.md](../PROJECT-RECOVERY/reproduce.md)。这些命令不是COURSE-12的140槽矩阵，不要拿单Seed历史Batch填充新矩阵。

### COURSE-12参数矩阵

矩阵文件和Runner已存在。其帮助形式已检查；当前矩阵由该Runner根据登记跳过已记槽，默认运行剩余槽。`--max-slots N`用于限制本次连续运行数量；`--retry-technical`只把前次技术错误槽作为新attempt，不会因正常低分或提前finish而重试。

```powershell
.\.venv\Scripts\python.exe probes\course12_parameter_runner.py --help
.\.venv\Scripts\python.exe probes\course12_parameter_runner.py --max-slots 1
.\.venv\Scripts\python.exe probes\course12_parameter_runner.py
```

以上后两条会真实调用模型。若要继续冻结矩阵，应按当前`parameter-run-registry.csv`检查剩余未执行/技术失败槽，避免并行启动第二个Runner；不能从头覆盖登记。完整参数结果的离线分析入口为：

```powershell
.\.venv\Scripts\python.exe ..\results\validation\COURSE12-FINAL\scripts\analyze_parameter_runs.py
```

该脚本读取课程目录中的矩阵、登记和Run轨迹，更新课程参数分析文件，不调用Qwen或ToolSandbox。矩阵生成脚本[`make_parameter_matrix.py`](scripts/make_parameter_matrix.py)会将矩阵重写为planned状态；它只适合在新副本中复现，不得在含实际Run ID的当前目录上运行。

### EXP-09共享池

已核验顺序Runner路径和帮助参数。以下完整命令已实际执行一次、退出码0，产生48/48池与96/96官方评价；重新调用时，Runner会检测已登记槽并显示无待运行项，不覆盖已存在证据：

```powershell
.\.venv\Scripts\python.exe ..\results\validation\COURSE12-FINAL\scripts\run_formal_exp09_pools.py --help
.\.venv\Scripts\python.exe ..\results\validation\COURSE12-FINAL\scripts\run_formal_exp09_pools.py --max-pools 1
.\.venv\Scripts\python.exe ..\results\validation\COURSE12-FINAL\scripts\run_formal_exp09_pools.py
```

Runner会真实调用Qwen及官方工具，把新池保存至历史EXP-09结果目录；遇到已存在目录时保留证据，不覆盖。完整运行实际退出码为0。共享池离线重放入口为`EXP-09/scripts/replay_saved_pool.py`，只读既有pool，验证选择路径和逻辑成本，不请求模型或执行工具。课程报告复算命令为：

```powershell
.\.venv\Scripts\python.exe ..\results\validation\COURSE12-FINAL\scripts\analyze_exp09_pools.py
```

该分析器实际退出码为0；其输出从48个Pool JSON读取，不从论文表格反向填写结果。

## 5. 统计与原始Run复算

### 既有964 Run

历史直接指标表、目标标签和失败案例见：

- [metrics-and-goals.md](metrics-and-goals.md)
- [baseline-steps-costs.csv](baseline-steps-costs.csv)
- [goal-rubric.md](goal-rubric.md)、[goal-outcomes.csv](goal-outcomes.csv)
- [failure-cases.md](failure-cases.md)

上述文件指回EXP-08原注册表和`results/runs/<run_id>/`原件。EXP-08既有复算器`PROJECT-RECOVERY/scripts/analyze_exp08.py`目前仍存在并有退出码0的历史自检记录，但它会写回PROJECT-RECOVERY的分析/论文派生文件；不要在课程目录以外运行它来覆盖历史交付。课程标签脚本以给定输入/输出CSV作为显式参数，适合输出到新文件；运行前应先检查当前rubric版本与输入文件路径。

### COURSE-12新增Run

参数Run原件在`results/validation/COURSE12-FINAL/runs/<run_id>/`。每个Run目录保存实际配置、metadata、trajectory及result；登记CSV保留槽位状态、source SHA和Run ID。对每个数值应沿`run_id`从登记CSV找到原件，再从result/trajectory读取。

课程用步数统一采用`selected_path_tool_executions`。所有候选分支工具执行、所有搜索请求与token都读`all_exploration_*`或trajectory完整事件；不能用最终路径成本替代搜索总成本。ToolSandbox的`task_success`在Adapter结果中为null：需要阅读goal-rubric并使用SUCCESS/FAIL/UNKNOWN标签；官方similarity仍是官方连续分数，`similarity==1`只称“官方严格满分”，两者不能混写。

课程汇总脚本调用形式：

```powershell
.\.venv\Scripts\python.exe ..\results\validation\COURSE12-FINAL\scripts\label_public_goals.py --input ..\results\validation\COURSE12-FINAL\goal-outcomes-baseline.csv --output ..\results\validation\COURSE12-FINAL\goal-outcomes.csv
.\.venv\Scripts\python.exe ..\results\validation\COURSE12-FINAL\scripts\analyze_parameter_runs.py
```

第一条会覆盖指定输出文件；复算前应确认输入已合并完整的历史与新增Run，并把输出写到新目标文件或先保留当前原件。第二条会更新parameter-analysis及逐层成本表。仅当输入及结果已完整、Runner不再并发写入时运行。

### 解释限制

- 历史官方分数是原Run当时的`scenario.evaluation.evaluate`输出，不能用更晚重放值覆盖。ToolSandbox某些任务使用系统实时时钟；独立复放可能出现27/963个值差异，详见[official-score-reaudit.md](../PROJECT-RECOVERY/official-score-reaudit.md)。
- 这里复用的286个场景是无付费服务的离线子集，不等于官方1,032场景全量在线实验；不与Apple 2025 Table 5作同协议排名。
- 货币费用没有可核验账单，不从tokens估算美元成本。报告请求数、已知/未知tokens和工具操作数。
- 运行结果中的Qwen alias仅表明模型服务路由名，不能独立证明后端模型权重。
