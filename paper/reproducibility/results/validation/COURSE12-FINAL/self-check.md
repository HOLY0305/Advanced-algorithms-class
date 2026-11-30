# COURSE-12 最终自检记录

## 结论状态

源码固定为 `feat/course12-final-closure@6d442f8dc48b87ef441c5cb983d8a402263c16dc`，HEAD与阶段冻结SHA一致。当前分支未合并或推送，源码工作区干净。此记录只包含实际执行的检查；独立只读审查见 [independent-review.md](independent-review.md)。

## 实验与证据核对

- EXP-08历史主对照：登记964 Run，官方有效评分963，技术异常1；原始Run未修改。基线指标、步数与成本复算见 [metrics-and-goals.md](metrics-and-goals.md) 和 [baseline-steps-costs.csv](baseline-steps-costs.csv)。
- COURSE-12参数实验：冻结7条件×10场景×2 Seed=140槽；140个唯一Run均为 `scored`，每个目录均存在 `config.yaml`、`metadata.json`、`trajectory.jsonl`、`result.json`，且 `result.json` 中官方 `native_score` 非空。目标标签表覆盖全部140个参数Run。
- 估值复核：24个状态×3 Seed=72条模型复评分记录；累计已知token 33,024；没有工具执行，结果只来自公开状态输入。
- EXP-09：新增正式共享池48/48，登记的96/96策略评分均非空；48池均标记回放验证通过。原两棵试点没有计入正式结果。
- 关键复算结果：EXP-09 Greedy均分0.6449586，Beam均分0.6412325，配对差−0.0037261，胜/平/负2/42/4；按12个任务聚类的bootstrap区间为[−0.0982,+0.0972]。

## 实际检查命令和结果

工作目录：`F:\CLASS\高级算法\src`；Python：项目 `.venv`，Python 3.11.16。

| 检查 | 实际命令/方法 | 结果 |
|---|---|---|
| 完整自动化回归 | `.\.venv\Scripts\python.exe -m pytest -q` | 退出码0；133 passed（136.93秒） |
| Python编译检查 | `.\.venv\Scripts\python.exe -m compileall -q agent_eval probes tests` | 退出码0 |
| 源码差异空白检查 | `git diff --check` | 退出码0 |
| 参数Run文件与评分核验 | 对140行注册表逐行检查唯一slot/Run ID、四文件、Run ID关联和非空官方评分 | 140/140通过 |
| 共享池登记核验 | 对48行池登记检查唯一Pool ID、完成状态、双策略评分、回放状态和原始池文件 | 48/48通过；96份评分 |
| PDF生成 | `pandoc course-paper.md -o course-paper.pdf --pdf-engine=xelatex`（资源路径指向本目录） | 退出码0；A4、8页。MiKTeX模板提示LaTeX发布日期不匹配，但PDF已生成且可读取 |

生成PDF过程中曾发现并修复Markdown数学公式分隔符及参考文献长SHA换行问题；最终产物为当前 `course-paper.md` 和 `course-paper.pdf`。表格已拆分为易读的三张窄表。首次统计脚本将同分视为零差异；独立审查发现这与算法的稳定创建序打破并列不一致。现已在分析脚本中对原分数和重评分统一应用稳定规则，复算由5/36改为2/36，论文与估值报告均已更正。参数图最右轴说明曾贴近图缘；现已调整为图内右轴刻度并将比例含义放入图注，重新生成图表与论文PDF。

## Git状态

- 分支：`feat/course12-final-closure`
- HEAD：`6d442f8dc48b87ef441c5cb983d8a402263c16dc`
- `git status --short --branch`：只有分支标题，没有未提交变更
- 未合并 `main`，未推送远端
- 实验报告、课程论文与Run副本保存在项目根 `results/validation/COURSE12-FINAL/`，不改变源仓库边界

## 指标口径

ToolSandbox `task_success` 为 null。官方连续 `similarity`、`similarity=1`严格满分数、课程Rubric的SUCCESS/FAIL/UNKNOWN与技术异常分开呈现。课程目标达成率只按可判定的SUCCESS/(SUCCESS+FAIL)计算，并同时保留UNKNOWN数；全探索请求/token/工具成本不由最终选中路径成本替代。


## 独立审查结论

[独立审查报告](independent-review.md)逐项判定教师五项要求PASS；独立抽查复算964条基线、140条参数Run、72条估值记录、48个共享池/96份评价，并确认更正后的2/36排序数字与报告一致。PDF正文、图表和参考文献页已复核。源码分支、SHA和干净状态复核通过。审查员解析任务集/代码指南38/38个本地链接；最终目录20份Markdown的本地交叉引用扫描为0个失效链接。PDF文字边界在A4页面内。