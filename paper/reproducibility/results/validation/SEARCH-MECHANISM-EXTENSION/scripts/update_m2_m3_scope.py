from pathlib import Path
p=Path(r'F:\CLASS\高级算法\results\validation\SEARCH-MECHANISM-EXTENSION\M2_共享搜索树全叶评价与收益损失分析.md')
s=p.read_text(encoding='utf-8')
marker='## 指标定义\n'
insert='''## 自然finish与深度截断状态的区分

65个目标节点由49个真实模型finish节点和16个深度截断状态组成。ToolSandbox官方评价器可以对执行上下文前缀返回similarity，但深度截断节点没有自然finish响应；这类值是前缀状态评分，不代表完整任务终态。以下策略集合分析沿用原运行实际允许参与选路的端点，涉及深度截断状态时称为“端点评分/端点Oracle”，不将其解释为完成任务的结果。仅对真实finish节点另行计算finish-only结果。

49个finish节点分布于41棵具有完整finish评分集合的树；在45棵端点评分集合完整的树中，5棵没有生成finish节点，因此只有40棵可计算完整finish-only池内最优值。38棵树的Greedy与Beam最终集合都含有已评分finish节点：Beam可访问的finish最高分在4棵高于Greedy、34棵相同、0棵更低。4棵中，Beam实际选中最高finish分数的有2棵；另2棵已包含更高finish候选，但最终选中其他finish节点。全池finish-only最优值在这38棵里都被Beam最终集合包含；Greedy集合有4棵没有包含该值，平均差距为0.0615。这里的finish-only差距覆盖有限的已生成树，不是完整任务空间的Oracle。

'''
if marker not in s: raise SystemExit('marker missing')
s=s.replace(marker,insert+marker,1)
old='''对策略终选集合 (Z_\\pi)，策略内可获得分数为 (S^*_\\pi=\\max_{z\\in Z_\\pi}S(z))，实际分数为 (S(\\hat z_\\pi))，终选损失为 (R_{select}=S^*_\\pi-S(\\hat z_\\pi))。共享树内可评价停止结果集合记为 (Z_{pool})，并以其已观测最大值作为有限树Oracle参考。可获得性差距为 (R_{access}=S^*_{pool}-S^*_\\pi)，树内总差距为 (R_{total}=S^*_{pool}-S(\\hat z_\\pi))。最高h集合为 (H_\\pi)，排序差距为 (R_{ranking}=S^*_\\pi-\\max_{z\\in H_\\pi}S(z))，并列差距为 (R_{tie}=\\max_{z\\in H_\\pi}S(z)-S(\\hat z_\\pi))。45棵完整树中原算法选中均位于最高h集合内，且分解恒等式成立。这里的 (Z_{pool}) 只覆盖有限已生成树，不是全任务空间的最优解。'''
new='''对策略最终允许参与选择的搜索端点集合记为 \\(Z_\\pi\\)。端点最高分为 \\(S^*_\\pi=\\max_{z\\in Z_\\pi}S(z)\\)，原策略分数为 \\(S(\\hat z_\\pi)\\)，端点选择差为 \\(R_{select}=S^*_\\pi-S(\\hat z_\\pi)\\)。这里的端点评分可能来自深度截断前缀，不等同于完整任务终态。有限共享树中全部可评价端点集合记为 \\(Z_{endpoint}\\)，其最高端点评分为 \\(S^*_{endpoint}\\)；对应端点可获得性差为 \\(R_{access}=S^*_{endpoint}-S^*_\\pi\\)，总端点差为 \\(R_{total}=S^*_{endpoint}-S(\\hat z_\\pi)\\)。自然finish集合另记为 \\(Z_{finish}\\)，仅用于上节finish-only分析。最高h集合为 \\(H_\\pi\\)，估值排序差为 \\(R_{ranking}=S^*_\\pi-\\max_{z\\in H_\\pi}S(z)\\)，并列选择差为 \\(R_{tie}=\\max_{z\\in H_\\pi}S(z)-S(\\hat z_\\pi)\\)。45棵端点完整树中原算法选中均位于最高h集合内，且端点损失分解恒等式成立。\\(Z_{endpoint}\\)只覆盖有限已生成树，不是全任务空间的最优解。'''
if old not in s: raise SystemExit('formula paragraph missing')
s=s.replace(old,new,1)
s=s.replace('共享池Oracle均值为0.7013。','共享树可评价端点最高分均值为0.7013（含深度截断状态的前缀评分；自然finish-only统计见本节上文）。',1)
s=s.replace('完整逐候选结果：','逐候选结果（含自然finish与深度截断端点）：',1)
p.write_text(s,encoding='utf-8')

p=Path(r'F:\CLASS\高级算法\results\validation\SEARCH-MECHANISM-EXTENSION\M3_终选规则与估值机制消融.md')
s=p.read_text(encoding='utf-8')
old='固定每棵共享树的候选、工具观察、节点估值和策略最终候选集合，仅重算终选规则。45棵树的所有相关候选都有本次官方评价或原始选中评价；另外3棵不进入规则对照。未调用模型，也未改变中间Top-b剪枝。'
new='固定每棵共享树的候选、工具观察、节点估值和策略最终搜索端点集合，仅重算终选规则。45棵树的相关端点都有本次官方评价或原始选中评价；另外3棵不进入规则对照。端点中包含深度截断前缀，其similarity不称为完整任务终态分数；本表正并列损失的6个Beam原始选择均为真实finish节点。未调用模型，也未改变中间Top-b剪枝。'
if old not in s: raise SystemExit('M3 opening missing')
s=s.replace(old,new,1)
p.write_text(s,encoding='utf-8')