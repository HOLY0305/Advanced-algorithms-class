# EXP-09｜ChatGPT 外部独立验收（2026-11-23）

**裁决：工程实现与两棵真实试点 PASS；48棵正式共享树及96份评价 NOT RUN。Work提出的“两个试点均无Beam多父扩展即必须停止”的解释与原始主SPEC不一致，因此不认可将其作为不可修复的客观阻断。整体研究为 INCOMPLETE / EARLY STOP（代码和数据保留），不是 EXP-09 正式 COMPLETE。**

## 1. 独立实读和复验

- 分支 `feat/exp09-shared-pool`，HEAD `b7cca1453444ec7033d760aa002b3847b879380f`，基线 `927c62e98abb9ae0d52814494a908256e822a111`；`git status` 干净，`git diff --check` 退出0。相对基线新增 `agent_eval/shared_pool.py`、两个配置和 `tests/test_shared_pool.py`（共4文件）。
- 读取 `pilots/get_wifi__seed17/pool.json` 和 `paired-result.json`：物理 6 completion /1437 tokens/1工具；G和B选中同一路径，独立官方评分均 `0.8815714096235379`，原始官方 evaluator 为 `scenario.evaluation.evaluate`。
- 读取 `pilots/turn_on_cellular_low_battery_mode__seed23/pool.json` 和 `paired-result.json`：物理9 completion/3929tokens/2工具；G和B同一路径，官方评分均 `0.6578906288788461`。工具曾返回低电量权限错误，后续关闭低电量模式，但没有重试目标动作；分数是milestone similarity，不能解读为二元任务成功。
- 两棵池共同10个候选槽，5个重复；两算法共享节点、环境观察、value和真实物理模型响应。检视两份pool的policy frontier记录，确实没有多父扩展；正式pool目录0个，正式评价0/96。
- ChatGPT本人使用固定代码当前项目虚拟环境运行 `python -m pytest -q -p no:cacheprovider tests/test_shared_pool.py`，**10 passed in8.45s，退出码0**；Work与其隔离审查报告完整`132 passed`，本次外部**没有重跑完整132项**，不能混同。
- 测试及现有两棵真实池支持代码机制有效，但不能因两棵池同分就外推未来46个任务-Seed会同分。

## 2. 关键问题：Work对试点“停止门”另行加码

**原始主任务书**：`docs/Spec/EXP-09-fixed-candidate-multiseed.md` 的 D2 规定最多两棵试点用于检验实际Qwen/官方工具/value/共享与重放；D3 明确**仅当框架实际上无法保证“同一状态共享动作、工具观察和值评分”时停止正式实验**，否则试点后冻结并继续。其结尾明确“不能以只完成两棵试点池、测试PASS替代48棵正式池”，且机制未观察到须如实写“未观察到”。

**Work新增的衍生协议**：`results/validation/EXP-09/experiment-protocol.md` 最后一节“真实试点停止门”额外规定：若两棵试点均无Beam实际多父扩展即停止。这不是原任务书的必要停止条件。固定候选池本来就是要观测多Seed下的分叉率和同分机制：**分叉不足是一项待测量的研究结果，不是共享池技术无效。**

**外部验收判定**：Work正确汇报实际数据，且尊重自己补写的子协议，但擅自将子协议的更严要求升级成主任务的硬阻断，导致研究未完成。并没有证据显示48池无法实施。若续跑，应保留已冻结的12任务和4种Seed、不更换提示/温度/候选算法，不必为“产生Beam优势”调整参数，只需撤销自行加的非分叉硬停止门；技术故障仍按原SPEC真实处理。不能宣称已获得正式多Seed结论。

## 3. 两算法在学科中的准确地位

- 算法来源：Yao et al., `Tree of Thoughts`，NeurIPS2023；作者BFS的逐层生成→启发式评价→top-b选择。本项目的Greedy=b1、Beam=b2，都是**启发式/宽度受限的状态空间树搜索**；Greedy采取局部top1决策，Beam保留top2，是**同一个ToT-BFS搜索框架的两种宽度策略**，而非两种完全不同的算法范式。
- 不能将其误称为LLM的token级贪心解码/beam decoding；也**不是**有上下界证明的分支限界、A*最短路或保证全局最优的搜索。
- EXP-08还测试了基线R（无树搜索的Direct tool-calling Qwen），286场景中285个有官方评分，平均`similarity=0.4710`；G-S`0.5859`、B-S`0.6115`。Direct仍包含工具调用和环境交互，不是没有任何Agent封装的纯LLM。Direct与ToT提示和生成过程也不同，属于系统基线而非纯宽度消融。
- 对本课程**教师原始考核说明中的必选算法类别**：本机`F:\CLASS\高级算法`文档和可检索的用户已有课程报告只有项目自拟的`Greedy vs Beam`要求，没有发现教师原始作业通知或强制算法清单。故**不能声称任课教师必选Greedy和Beam、或两者必然算两种独立课程算法**。项目文档`docs/facts/algorithm-and-benchmark-policy.md`是项目内部用户认可的研究约定，**不是教学大纲**。若教师要求不同算法范式，b=1与b=2可能被视为同一种beam搜索算法的两组参数，需要依据教师正式要求再判断。

## 4. 后续必要动作（仅建议，未由ChatGPT执行）

保留固定代码和试点，修订 EXP-09 衍生协议中不当硬门，按主SPEC继续完成12×4=48棵真实共享池与96策略官方评价；如果模型实际仍高度重复，也应给出完整真实分母下的负结果而不是停止。不要自动增加新算法、替换任务、改模型或重新运行EXP-08大矩阵。正式结果存在后再做12任务×4Seed的任务级配对与成本分析。

本次仅增加外部验收报告并登记索引；**没有修改源码、原始池、官方分数、Git分支或启动新模型实验**。
