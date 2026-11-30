from pathlib import Path
p=Path(r'F:\CLASS\高级算法\results\validation\SEARCH-MECHANISM-EXTENSION\M1_关键统计与实现核查.md')
s=p.read_text(encoding='utf-8')
addition='''

## 其他已知统计与论文定位核查

### 多父扩展交叉表更正

以每层不同的实际候选生成父节点为准，48棵树的交叉表为：

| 多父扩展 | 路径相同且同分 | 路径不同但同分 | 路径不同且评分不同 | 合计 |
|---|---:|---:|---:|---:|
| 否 | 33 | 0 | 4 | 37 |
| 是 | 8 | 1 | 2 | 11 |
| 合计 | 41 | 1 | 6 | 48 |

因此，原论文表12中的8/48与分歧树分类表中“6棵评分变化树均无多父扩展”都需在新稿中更正。三棵原归为无多父的联系人树（种子17、31、47）应改归多父；其中17、31是评分变化树，47同分且路径相同。对7棵路径差异树逐层展开表见 `data/m1-seven-tree-trace.csv`。

### 最高估值并列与种子23

按原实现 `selectable_nodes` 的终选集合定义，96份策略评价中12份存在最终最高h并列，均为Beam；在7棵路径差异树中有4份。Reminder种子23中，Greedy选中的深度4节点在Beam终止集合内，并未被Top-2剪枝；其h=0，与Beam集合中更早创建的根finish并列，原稳定创建顺序选择根finish。由此可解释该例的评分差异，不能将其写作“Greedy节点被Beam剪枝”。

### 固定状态复评与上下文差异

24个状态中有3个复评均值与原值不同；三者原始模型消息与复评输入消息逐字相同：

| 场景 / Run / 节点 | 原始h | Seeds 17/23/31 | 复评均值 | 上下文 |
|---|---:|---|---:|---|
| `find_days_till_holiday_wifi_off_alt_3_distraction_tools_arg_type_scrambled` / `0e31557b05554f009a3821576a545c11` / `n0004` | 0.95 | 0.75 / 0.75 / 0.75 | 0.75 | 消息相同 |
| `add_reminder_content_and_week_delta_and_time_3_distraction_tools_tool_name_scrambled` / `c04e47e2117840368005b1022b5f9ee8` / `n0002` | 1.00 | 1.00 / 1.00 / 0.95 | 0.9833 | 消息相同 |
| `add_reminder_content_and_week_delta_and_time_3_distraction_tools_tool_description_scrambled` / `584ccfd21596483683459ac3fbdad6b4` / `n0002` | 0.50 | 0.00 / 0.50 / 0.50 | 0.3333 | 消息相同 |

上下文相同但生成分数变化，支持“估值输出存在跨请求波动”；不能据此将原值或均值判定为真值，也不能直接称为准确率变化。

### 58条无heuristic_score记录

对CORE53中106条 `evidence_v2` 运行逐一读取原始轨迹：58条未出现 `heuristic_score` 事件，且全部为 `execution_status=completed`、`termination_reason=no_candidates`、`selected_path_steps=0`、官方similarity=0。58条的候选响应都被 `evidence_v2` 拒绝，只有根节点 `n0000`，工作流按现有规则结束并评价该根状态；这不是轨迹漏记或模型请求异常。将这58条排除后再报告启发式值分布，会把分析条件化在“至少一个候选通过检查”的运行上，可能产生候选门控后的选择偏差；应单列此失败机制，或在描述性总表中保留根节点/无估值类别，不将根节点h补为0。

### 参数预算对照中的一条分数变化

BASE与B24的20个相同任务/Seed配对中，19对评分相同，1对 `update_contact_relationship_with_relationship/seed17` 不同：BASE为0.142684、B24为0.147677；两者均实际使用3次请求，均未触及B24的24次上限。两次运行的候选/估值请求种子及模型温度相同，但第一次自然语言finish响应文本不同；官方相似度差来自对应milestone mapping中的连续值差异。该证据说明相同传入seed没有保证采样响应逐字一致，因此不能把这一微小分差归因于请求预算上限。

### 当前论文的定位问题

现有 `src/paper/paper.md` 仍含旧8/48交叉表和“6棵评分变化树均无多父扩展”的陈述；其正文引用表14、表15，但当前文件中只有表13的表题，表14/15表体缺失。第8章标题为“8 讨论与结论”，下一节直接是8.2，缺少8.1编号。另有第7.4节对不同并列机制的分类需要按终选集合实际计算口径说明。旧论文按任务约定保持不改，以上事实作为重构新稿的修订项。

'''
if '## 其他已知统计与论文定位核查' not in s:s+=addition
p.write_text(s,encoding='utf-8')