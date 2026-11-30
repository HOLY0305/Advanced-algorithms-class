# 阶段 0：基线、输入与实验冻结检查

## Git 与变更边界

- 初始分支及SHA：`feat/exp09-shared-pool@b7cca1453444ec7033d760aa002b3847b879380f`；开始时工作区干净。
- 已创建本轮分支：`feat/course12-final-closure`。未合并、未推送；`main`未修改。
- 当前实验冻结源码：`feat/course12-final-closure@6d442f8dc48b87ef441c5cb983d8a402263c16dc`；冻结时工作区干净。
- 冻结提交只新增课程10场景subset、基础配置、参数toy测试和顺序矩阵Runner；未修改M1～M6通用业务算法或ToolSandbox上游代码。
- 历史EXP-08及EXP-09原始Run保持原位，EXP-09正式登记仍为0/48。

## 外部运行条件

已用项目Python执行：

```powershell
.\.venv\Scripts\python.exe -m agent_eval.cli init --config configs/course12-search-base.yaml
```

实际结果：退出码0；返回`status=initialized`、模型别名`route-a1-qwen3-vl-8b`、服务地址`http://127.0.0.1:18028/v1`、ToolSandbox worker Python `3.11.16`、官方固定commit `c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`、工具schema已加载、`token_preflight_available=true`、探针输入149 tokens。该初始化不执行模型completion或任务工具。

凭据来自`src/.env`，只供初始化/运行子进程使用，未打印、写入配置、日志或Git。Windows用户/系统持久环境变量未修改。

## 官方场景与矩阵

- 十个冻结场景在固定官方worker上只读加载为10/10；每个场景的公开任务文字和agent工具allowlist记录于[`scenario-readiness.md`](scenario-readiness.md)。
- 冻结参数表生成140个唯一槽，即10场景×2 Seeds（17、23）×7条件。按场景、Seed、条件顺序串行运行。
- 条件为BASE、K1、K3、D2、D6、B12、B24；唯一变化轴分别为候选槽数、最大搜索深度、模型请求预算。token、工具预算、模型路由、温度、工具环境和官方场景种子不变。
- 新Qwen completion开始前已冻结[`goal-rubric.md`](goal-rubric.md)、[`parameter-protocol.md`](parameter-protocol.md)、[`parameter-matrix.csv`](parameter-matrix.csv)及源码SHA。

## 本地离线检查

- 确定性toy参数测试：`python -m pytest -q tests/test_course12_parameter_matrix.py`，1 passed。覆盖k=1/2/3、d=2/4/6及B=12/24/48配置实际进入搜索运行器、预算停止和四类Run文件。
- Runner编译检查：`python -m py_compile probes/course12_parameter_runner.py`，退出码0。
- Runner入口：`python probes/course12_parameter_runner.py --help`，退出码0；矩阵定位检查实际读取140槽且报告冻结SHA。

## 阶段 0 状态

项目输入、分支、模型初始化、官方场景和预注册矩阵已核实；在冻结材料完成前没有执行Qwen completion或正式实验。阶段1历史指标复算、阶段2真实估值重评、阶段3的140 Run、阶段4的48棵池仍按后续阶段推进。
