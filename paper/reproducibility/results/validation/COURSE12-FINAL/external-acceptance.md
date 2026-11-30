# COURSE12-FINAL｜ChatGPT 外部独立验收

日期：2026-11-23。验收优先依据：`F:\CLASS\高级算法\docs\课程要求_选题十二_原文.md`（教师原始截图转录），其次为课程总任务书。验收对象为 `F:\CLASS\高级算法\results\validation\COURSE12-FINAL` 及固定源码 `feat/course12-final-closure@6d442f8dc48b87ef441c5cb983d8a402263c16dc`。本验收直接读取本地原始Run/池/论文/配置，**并非直接接受Work的PASS**。

## 一、总体结论

**课程实验内容和工程闭环：PASS；最终论文正式交付：PASS WITH MINOR CORRECTION（参考文献必须定向勘误）。**

教师五项要求各有真实源码/数据/论文对应证据。新增参数矩阵140/140份真实官方评分；共享池48/48、96份策略评分可离线重复回放；24个公开状态72次纯模型估值有原始记录。主要结论与原始统计相符，不要求Beam优于Greedy。正确区别了连续官方similarity、严格满分率以及在10任务上自定义可判定目标成功率。仍有**43/140条新参数Run为UNKNOWN**，不允许把这些样本合并成全286场景的二元成功率，也不能把 Apple 2025 Table5 当同协议排名。

**明确需要修改的一项文献错误**：最终 `course-paper.md` 参考文献第3项目前将ToolSandbox的ACL链接写成 `https://aclanthology.org/2025.naacl-findings.65/`（实际返回404），正确是 `https://aclanthology.org/2025.findings-naacl.65/`；同时第3项作者顺序中的 `Bai, F.` 是错误缩写，正确作者是 **Haoping Bai，应写`Bai, H.`**。依据ACL权威页 `https://aclanthology.org/2025.findings-naacl.65/`。第4项 `https://github.com/apple/ToolSandbox` 目前自动重定向到官方 `https://github.com/apple-aiml-research/ToolSandbox`，不是坏链，但建议改成项目canonical链接。**更正引用后只需重新生成PDF并检查该参考文献页，不需新实验或改原分数。**

## 二、教师要求覆盖情况

| 原始具体任务 | 外部结论 | 支持材料和必要限制 |
|---|---|---|
| 1. 可验证任务集、状态/动作/目标形式化 | PASS | 286个Apple官方离线单轮场景历史主对照、冻结10场景课程判据、形式化`s=(e,m,p,c)`、动作/转移/目标；官方隐藏评价器不进入模型规划 |
| 2. 至少两种规划策略，同工具接口 | PASS | R Direct单路径工具调用与ToT-BFS工具状态树共用ToolSandbox；搜索内Greedy top1/Beam top2是**同一ToT算法族的两个宽度变体**。Direct不是有显式Thought轨迹的完整ReAct，论文命名准确 |
| 3. 启发式估值与噪声、偏差 | PASS | `h(s)`、执行前gate分离；24真实公开状态×3Seed=72次实际模型估值，mean sample SD 0.01323094、最大0.288675、2/12同层兄弟对跨Seed排序变化；只是值波动和可能偏差，不冒称官方中间状态真值 |
| 4. 相同上限下任务成功/步数/成本/失败 | PASS WITH SCOPE LIMIT | 历史R/G/B都设64k token、48 LLM请求、32工具调用上限，实际消耗不同；官方similarity与严格满分率分开。课程SUCCESS/FAIL/UNKNOWN只对冻结的10场景操作化判定，不是官方task_success，也不是286场景总体成功率；步骤统一为最终选中路径实际工具动作，未选分支成本单列；原始失败/技术异常可追 |
| 5. 分支、深度、预算分配/适用条件 | PASS | 7配置单因素`K1/K3/D2/D6/B12/B24`对BASE，10场景×2Seed×7=140独立正式Run，各条件20，全部拥有官方真实评分与同一环境来源，逐层资源账本441行；提供真实配对、预算截断与条件性建议。样本10个任务不是整个1032场景的最优参数证明 |

## 三、独立重读140个参数Run：原始事件级PASS

ChatGPT在Windows项目虚拟环境执行只读一次性核算代码，逐条读取 `COURSE12-FINAL/parameter-run-registry.csv`、`parameter-matrix.csv`、`runs/<run_id>/config.yaml`、`metadata.json`、`result.json`、`trajectory.jsonl` 与公开Rubric标签。核对：
- 140个唯一slot和Run ID、10个任务×2 seeds（17/23）×7条件；
- 每条件的planner均beam宽度2、候选策略independent、gate schema_only、温度0.7、官方版本`c8571d7...`、`scenario_seed=0`、总token/工具预算64k/32；
- **每个配置相对BASE只改变k、d、请求上限中的一个**：BASE(2/4/48)、K1(1/4/48)、K3(3/4/48)、D2(2/2/48)、D6(2/6/48)、B12(2/4/12)、B24(2/4/24)；
- 原始事件sequence连贯、请求/响应/usage对应、Token与真实tool observation执行数同登记/结果一致、`scenario.evaluation.evaluate`原始similarity一致、没有隐藏任务成功值被编造；
- **140/140 PASS**；135`completed`、5`stopped`，5个停止均为B12的请求预算上限；0技术错误。
- 官方均值复算分别为 BASE **0.7288995069**、K1 **0.6073797871**、K3 **0.7279382549**、D2 **0.5352473521**、D6 **0.7216815913**、B12 **0.7027846345**、B24 **0.7291491546**。
- 一轮全部140正式Run实际消耗汇总可从 `parameter-run-registry.csv` 重算，按条件实际token总数分别为 BASE154489、K1 70767、K3 227572、D2 76193、D6 202419、B12 128749、B24 152890；全部请求数为214/112/302/127/251/186/212，工具执行数为59/40/70/37/70/48/57。
- 课程rubric标签按条件S/F/U：BASE 10/4/6，K1 8/5/7，K3 10/4/6，D2 8/6/6，D6 9/5/6，B12 10/4/6，B24 10/4/6。**UNKNOWN总计43/140（30.7%）**，因此主表的课程成功率是可判定样本内`SUCCESS/(SUCCESS+FAIL)`，各条件分母13或14而非20。不能将未知简单当失败，也不能用这些比率推断全286个场景。

**方法层面的评价：** K1相对BASE得分降0.1215、Token减少约54%；K3增大每父候选至3但均分无实质改变、Token增加约47%；D2得分降0.1937、Token减少约51%；D6均分未改善而增加约31% Token；B12 5/20达到请求预算停止，B24与BASE接近。冻结同一个seed不能保证模型随机解码候选字节级一致，故单因素配置差可以归于**实验处理差异**，但小规模/模型采样仍限制“独立某个参数必然导致分数变化”的严格因果解释。论文的描述性措辞基本恰当。

## 四、独立离线重放48棵共享池：PASS

直接使用当前`agent_eval.shared_pool.replay_pool(pool)`对全部48份`EXP-09/pools/course12_<scenario>__seed<seed>/pool.json`离线重放（**不调用模型和工具**），将Greedy和Beam的选择路径、逻辑成本与每池`paired-result.json`、`COURSE12-FINAL/exp09-pool-registry.csv`逐条对账：
- **48/48池重放通过**，每池两份有效官方策略结果，合计96/96，12任务×4 seeds；
- 官方原始对照 `Beam−Greedy=-0.003726056619`，胜2／同42／负4，不能认为Beam普遍占优；
- 8/48池实际发生多父节点扩展；真实差异集中于少数任务，负向与正向案例俱有；
- 共享物理构建费用**538模型请求、371,845已知tokens、147工具执行**；Greedy逻辑成本439/277,352/119，Beam538/371,845/147（请求/token/工具）。同池缓存复用的物理费用和假设独立策略访问节点的逻辑费用分列正确。

## 五、价值估值、源码测试、论文检查

- 独立核对`value-rescoring.csv`：72/72状态响应为ok、24个唯一状态、各3个seed17/23/31，合计**33,024 tokens**，24状态的样本标准差均值`0.0132309437`、最大`0.2886751346`，与论文一致。
- ChatGPT独立在当前固定源码运行 `pytest -q -p no:cacheprovider tests/test_course12_parameter_matrix.py tests/test_shared_pool.py`：**11 passed in15.71s，退出码0**；Work与其隔离独立审查报告的完整回归为133 passed，本次外部**没有重复执行133项全套**。`git diff --check b7cca145 HEAD`退出0，工作区仅分支名、无未提交改动，未自动合并或推送。
- 中文课程论文`course-paper.md`已逐章读取，覆盖课程形式化、两策略、估值/噪声、基线、k/d/B参数和EXP09、结论限制。PDF实际文件存在，Work隔离审查报告其为**8页A4、无明显文本出界**；ChatGPT本轮主要核查数据与引用，**未独立全页渲染审阅版式**，不冒称完成整份PDF视觉精审。
- 论文中的ToolSandbox第3参考文献ACL链接有实际404和Bai作者缩写错误，必须做一处**局部文献勘误**。Apple仓库GitHub链接会重定向，改用canonical URL即可，无须改图/模型/实验统计。
- 既有286场景的R/G-S/B-S官方均值0.470990/0.585915/0.611456，1个Direct真实技术异常，均有此前独立964/964原始审计作为基础；本轮没有为重复证明历史数据再重跑964条。
- Apple 2025 Table5历史同协议`BLOCKED`是已知外部条件，教师原题**不要求**重跑那13个模型，不属于本课程未完成的技术任务。

## 六、验收结论及仅需修复的地方

1. **五项课程核心任务的实验和方法证据：PASS**，正式参数实验与共享池原始数据都可信，且负结果如实报告。
2. **研究解释：PASS WITH QUALIFICATION**，课程二元成功率只覆盖10任务且43/140 UNKNOWN；相关变体、有限任务数、模型采样噪声与时间敏感性限制泛化，不应写模型或束搜索普遍更优。
3. **论文参考文献：ONE TARGETED FIX REQUIRED**，请仅将ACL URL修正为`2025.findings-naacl.65`、`Bai, F.`改为`Bai, H.`，建议将重定向Github链接改成官方canonical，更新PDF并检查参考文献页。**不必重跑实验，不必重写研究、不需要再次扩大矩阵。**
4. 当前状态建议为`COURSE12_EXPERIMENTS_PASS; COURSE12_PAPER_MINOR_FIX`；完成文献勘误后即可视为课程资料最终交付完成，依然无需历史Table5同协议。

本次外部审查仅在成果目录写入本验收报告及索引入口；没有修改SRC、课程论文或已冻结Run、共享池/新Qwen实验，保留Git当前固定SHA。
