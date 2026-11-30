from __future__ import annotations

import json
import math
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[4]
VALIDATION = REPO.parent / "results" / "validation" / "SEARCH-MECHANISM-EXTENSION"
PAPER_DIR = Path(__file__).resolve().parents[2]
FIG_DIR = PAPER_DIR / "figures"
M2_DATA = VALIDATION / "data" / "m2-full-leaf-evaluation-semantic"

SEA = ["#397FA8", "#4BA7A7", "#73BFA5", "#A2D4BE", "#2F6078"]
INK = "#263B45"
GRID = "#DCE8E8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 160,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
})


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.svg", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.png", facecolor="white", dpi=300)
    plt.close(fig)


def figure3_protocol_effects() -> None:
    m4 = read_json(VALIDATION / "data" / "m4-analysis" / "m4-summary.json")
    shared = m4["width_effects_beam_minus_greedy"]["shared"]
    independent = m4["width_effects_beam_minus_greedy"]["independent"]
    effects = [
        ("历史主对照", 0.026339, 0.0038, 0.0493, 1.3307, 285),
        ("独立生成（M4）", independent["mean_of_task_seed_means"], *independent["task_cluster_bootstrap_95_ci"], 7096.229166666667 / 5781.541666666667, independent["n_pairs"]),
        ("共享候选池（M4）", shared["mean_of_task_seed_means"], *shared["task_cluster_bootstrap_95_ci"], 7746.770833333333 / 5778.166666666667, shared["n_pairs"]),
    ]
    fig, (ax, cost_ax) = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw={"width_ratios": [1.45, 1]})
    y = np.arange(len(effects))[::-1]
    for pos, (label, mean, low, high, ratio, n) in zip(y, effects):
        color = SEA[1] if "独立" in label else SEA[0] if "历史" in label else SEA[2]
        ax.errorbar(mean, pos, xerr=[[mean-low], [high-mean]], fmt="o", color=color, ecolor=color,
                    capsize=3.5, markersize=6, linewidth=1.8)
        ax.text(high + 0.009, pos, f"n={n}", va="center", fontsize=8, color=INK)
    ax.axvline(0, color="#71858A", linewidth=1, linestyle="--")
    ax.set_yticks(y, [row[0] for row in effects])
    ax.set_xlabel("Beam − Greedy 官方 similarity")
    ax.set_title("宽度差与95%区间")
    ax.grid(axis="x", color=GRID, linewidth=.7)
    ax.set_xlim(-.13, .14)
    labels = [row[0] for row in effects]
    ratios = [row[4] for row in effects]
    bars = cost_ax.barh(y, ratios, height=.48, color=[SEA[0], SEA[1], SEA[2]], edgecolor="white")
    cost_ax.axvline(1, color="#71858A", linewidth=1, linestyle="--")
    cost_ax.set_yticks(y, ["历史", "独立生成", "共享池"])
    cost_ax.set_xlabel("Beam / Greedy 平均探索token")
    cost_ax.set_title("相对token成本")
    cost_ax.grid(axis="x", color=GRID, linewidth=.7)
    cost_ax.set_xlim(.8, 1.55)
    for bar, value in zip(bars, ratios):
        cost_ax.text(value + .018, bar.get_y()+bar.get_height()/2, f"{value:.2f}×", va="center", fontsize=8)
    fig.suptitle("搜索宽度的结果依赖候选生成协议", y=1.03)
    fig.tight_layout()
    save(fig, "fig3_protocol_effects_and_cost")


def figure4_branching() -> None:
    m5 = read_json(VALIDATION / "data" / "m5-analysis" / "m5-k3-summary.json")
    m6 = read_json(VALIDATION / "data" / "m6-analysis" / "m6-extension-summary.json")
    k2 = m5["candidate_and_branch_summary"]["k2_exp09_comparison"]
    k3 = m5["candidate_and_branch_summary"]
    groups = ["k=2 原12任务", "k=3 原12任务", "k=2 扩展12任务"]
    dup_rates = [k2["duplicate_rate"], k3["deduplicated_slot_rate"], m6["duplicate_candidate_rate"]]
    multi_rates = [k2["trees_with_beam_multi_parent_layer"]/48,
                   k3["trees_with_beam_multi_parent_expansion"]/48,
                   m6["trees_with_beam_multi_parent_expansion"]/24]
    score_changed = [6/48, 5/48, 0/24]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2), sharey=False)
    panels = [
        ("重复候选槽", dup_rates, "比例", "#"),
        ("Beam多父扩展树", multi_rates, "树比例", "#"),
        ("评分不同的策略对", score_changed, "树比例", "#"),
    ]
    for ax, (title, values, ylabel, _) in zip(axes, panels):
        bars = ax.bar(np.arange(3), values, color=SEA[:3], width=.62, edgecolor="white")
        ax.set_xticks(np.arange(3), groups, rotation=25, ha="right", fontsize=7.5)
        ax.set_ylim(0, max(values) * 1.32 + .03)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", color=GRID, linewidth=.7)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, value+.012, f"{value*100:.1f}%", ha="center", fontsize=8)
    fig.suptitle("候选容量、有效分支与终态变化并不等同", y=1.04)
    fig.tight_layout()
    save(fig, "fig4_candidate_branching")


def figure5_potential() -> None:
    m2 = read_json(VALIDATION / "data" / "m2-m3-analysis-summary.json")["m2"]
    k3 = read_json(VALIDATION / "data" / "m5-k3-full-leaf-replay" / "analysis-summary.json")["k3_complete_endpoint_trees"]
    configs = [
        ("k=2 Greedy", m2["policy_means_and_regrets"]["greedy"], m2["mean_shared_pool_oracle_similarity"], SEA[0], 45),
        ("k=2 Beam", m2["policy_means_and_regrets"]["beam"], m2["mean_shared_pool_oracle_similarity"], SEA[1], 45),
        ("k=3 Greedy", {
            "actual": k3["mean_greedy_actual"], "policy_oracle": k3["mean_greedy_policy_oracle"],
            "access_gap": k3["mean_greedy_access_gap"], "selection_regret": k3["mean_greedy_selection_regret"],
        }, k3["mean_pool_oracle"], SEA[0], 44),
        ("k=3 Beam", {
            "actual": k3["mean_beam_actual"], "policy_oracle": k3["mean_beam_policy_oracle"],
            "access_gap": k3["mean_beam_access_gap"], "selection_regret": k3["mean_beam_selection_regret"],
        }, k3["mean_pool_oracle"], SEA[1], 44),
    ]
    fig, (ax, loss_ax) = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"width_ratios": [1.65, 1]})
    y = np.arange(len(configs))[::-1]
    for pos, (label, values, pool_oracle, color, n) in zip(y, configs):
        actual = float(values["actual"])
        policy = float(values["policy_oracle"])
        ax.plot([actual, policy], [pos, pos], color=color, alpha=.5, linewidth=2.5, zorder=1)
        ax.scatter([actual], [pos], marker="o", s=54, color=color, edgecolor="white", linewidth=.7, zorder=3)
        ax.scatter([policy], [pos], marker="o", s=55, facecolor="white", edgecolor=color, linewidth=1.7, zorder=4)
        ax.scatter([pool_oracle], [pos], marker="D", s=50, color=INK, edgecolor="white", linewidth=.6, zorder=5)
        ax.text(.758, pos, f"n={n}", va="center", fontsize=7.8, color=INK)
    ax.set_yticks(y, [item[0] for item in configs])
    ax.set_xlim(.59, .78)
    ax.set_xlabel("官方 similarity")
    ax.set_title("实际评分、策略内Oracle与共享池Oracle")
    ax.grid(axis="x", color=GRID, linewidth=.7)
    ax.scatter([], [], marker="o", s=48, color=SEA[0], label="实际评分")
    ax.scatter([], [], marker="o", s=48, facecolor="white", edgecolor=SEA[0], linewidth=1.5, label="策略内Oracle")
    ax.scatter([], [], marker="D", s=44, color=INK, label="共享池Oracle")
    # Put the marker key in the figure caption area; the data panel is dense.
    access = [float(item[1]["access_gap"]) for item in configs]
    selection = [float(item[1]["selection_regret"]) for item in configs]
    loss_ax.barh(y, access, height=.48, color=SEA[2], label="端点可获得性差距")
    loss_ax.barh(y, selection, height=.48, left=access, color=SEA[4], label="终选损失")
    loss_ax.set_yticks(y, [item[0] for item in configs])
    loss_ax.set_xlim(0, .085)
    loss_ax.set_xlabel("相对共享池Oracle的差距")
    loss_ax.set_title("损失分解")
    loss_ax.grid(axis="x", color=GRID, linewidth=.7)
    for pos, a, s in zip(y, access, selection):
        loss_ax.text(a+s+.002, pos, f"{a+s:.3f}", va="center", fontsize=7.5)
    fig.suptitle("有限共享树中的搜索潜力与实际选择", y=1.02)
    fig.text(.01, .01, "k=2为45棵完整树；k=3为44棵完整树。两组树分别生成，端点评分含深度截断前缀。", fontsize=8, color="#5D7177")
    fig.legend(
        handles=[
            plt.Line2D([], [], marker="o", linestyle="none", color=SEA[0], label="实际评分"),
            plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=SEA[0], label="策略内Oracle"),
            plt.Line2D([], [], marker="D", linestyle="none", color=INK, label="共享池Oracle"),
            plt.Rectangle((0, 0), 1, 1, facecolor=SEA[2], label="端点可获得性差距"),
            plt.Rectangle((0, 0), 1, 1, facecolor=SEA[4], label="终选损失"),
        ],
        loc="upper center", bbox_to_anchor=(.55, .95), ncol=5, frameon=False, fontsize=7.5,
    )
    fig.tight_layout(rect=[0, .05, 1, .90])
    save(fig, "fig5_search_potential_and_selection")


def figure6_heuristic() -> None:
    rows = [json.loads(line) for line in (M2_DATA / "candidate-evaluations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = []
    for row in rows:
        score = (row.get("evaluation") or {}).get("score")
        if score is None:
            score = row.get("recorded_selected_score")
        if score is not None and row.get("h") is not None:
            scored.append((float(row["h"]), float(score), row["candidate_kind"]))
    rng = np.random.default_rng(20261127)
    x = np.array([r[0] for r in scored])
    y = np.array([r[1] for r in scored])
    colors = [SEA[0] if r[0] < .8 else SEA[2] if r[2] == "finish_response" else SEA[3] for r in scored]
    x_vis = x + rng.uniform(-.006, .006, size=len(x))
    fig, ax = plt.subplots(figsize=(6.7, 4.3))
    ax.scatter(x_vis, y, s=48, c=colors, alpha=.8, edgecolors="white", linewidths=.5)
    ax.axvline(.8, color=SEA[4], linestyle="--", linewidth=1.2, label="$h=0.8$阈值")
    ax.set_xlim(-.04, 1.04)
    ax.set_ylim(-.04, 1.04)
    ax.set_xlabel("公开状态启发式估值 $h$")
    ax.set_ylabel("官方 similarity")
    ax.set_title("可评分端点的估值与官方分数")
    ax.grid(color=GRID, linewidth=.65)
    ax.legend(frameon=False, loc="lower right")
    ax.text(.01, -.18, "n=62个唯一端点；h≥0.8子集n=45，Spearman ρ=0.358（平均秩）。横向微扰仅用于重叠点显示。", transform=ax.transAxes, fontsize=7.6, color="#5D7177")
    fig.tight_layout()
    save(fig, "fig6_heuristic_and_official_score")


def figure7_selection_rules() -> None:
    rows = read_csv(VALIDATION / "data" / "final-closure-rule-effects.csv")
    rules = ["Reverse", "Random_exact_expectation", "Evidence_aware", "Tie_Oracle", "Full_Oracle"]
    names = ["反向创建顺序", "并列均匀选择（期望）", "工具异常证据辅助", "Tie-Oracle†", "Full-Oracle†"]
    beam = {row["rule"]: row for row in rows if row["policy"] == "beam"}
    greedy = {row["rule"]: row for row in rows if row["policy"] == "greedy"}
    y = np.arange(len(rules))[::-1]
    fig, (ax, detail_ax) = plt.subplots(1, 2, figsize=(10.0, 4.6), gridspec_kw={"width_ratios": [1.55, 1]})
    colors = [SEA[0], SEA[2], SEA[1], SEA[4], SEA[4]]
    for pos, rule, label, color in zip(y, rules, names, colors):
        row = beam[rule]
        mean = float(row["mean_paired_delta_vs_original"])
        low = float(row["ci95_low_task_bootstrap"])
        high = float(row["ci95_high_task_bootstrap"])
        ax.errorbar(mean, pos, xerr=[[mean-low], [high-mean]], fmt="o", color=color, ecolor=color,
                    capsize=3.5, markersize=6, linewidth=1.6, zorder=3)
        gmean = float(greedy[rule]["mean_paired_delta_vs_original"])
        ax.scatter([gmean], [pos-.17], marker="s", s=24, color=SEA[3], edgecolor="white", linewidth=.5, zorder=2)
        counts = f"{row['improved_trees']}/{row['equal_trees']}/{row['worsened_trees']}"
        if rule == "Random_exact_expectation":
            outcome_counts = "/".join(f"{float(row[key]):.0f}" for key in (
                "random_expected_improved_outcomes",
                "random_expected_equal_outcomes",
                "random_expected_worsened_outcomes",
            ))
            counts = f"{counts} → {outcome_counts}"
        nodes = "—" if rule == "Random_exact_expectation" else row["nodes_changed"]
        detail_ax.text(.02, pos, f"{counts}  ·  节点变化 {nodes}", va="center", fontsize=8, color=INK)
    ax.axvline(0, color="#71858A", linewidth=1, linestyle="--")
    ax.set_yticks(y, names)
    ax.set_xlim(-.02, .14)
    ax.set_xlabel("相对Original的配对评分变化")
    ax.set_title("Beam直接干预效应及95%任务bootstrap区间")
    ax.grid(axis="x", color=GRID, linewidth=.7)
    detail_ax.set_xlim(0, 1)
    detail_ax.set_ylim(-1.8, len(rules)-.5)
    detail_ax.axis("off")
    detail_ax.text(.02, len(rules)-.2, "改善 / 相同 / 下降；Random：逐树方向 → 次数期望", fontsize=7.7, fontweight="semibold", color=INK)
    detail_ax.text(.02, len(rules)-.75, "圆点：Beam　方块：Greedy", fontsize=7.7, color="#5D7177", va="bottom")
    detail_ax.text(.02, -1.65, "Greedy：45棵树的五种规则均与Original同分。\nBeam：45棵可评价树；†为读取官方评分的离线Oracle。\n区间按12个任务重采样10,000次；规则比较未作多重校正。", fontsize=7.4, color="#5D7177", va="bottom")
    fig.suptitle("固定终选集合下，各规则相对原始规则的变化", y=1.02)
    fig.tight_layout(rect=[0, .02, 1, .96])
    save(fig, "fig7_terminal_selection_ablation")


def write_diagrams() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig1 = '''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="470" viewBox="0 0 1200 470"><rect width="1200" height="470" fill="#fff"/><style>text{font-family:Arial,'Microsoft YaHei',sans-serif;fill:#263b45}.title{font-size:26px;font-weight:700}.label{font-size:18px;font-weight:600}.small{font-size:14px}.box{stroke:#397fa8;stroke-width:2;rx:16}.arrow{stroke:#55747b;stroke-width:3;fill:none;marker-end:url(#a)}</style><defs><marker id="a" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#55747b"/></marker></defs><text x="600" y="45" text-anchor="middle" class="title">状态化工具智能体中的搜索收益转化链</text><g><rect class="box" x="35" y="130" width="130" height="90" fill="#eaf3f8"/><text x="100" y="168" text-anchor="middle" class="label">搜索计算</text><text x="100" y="195" text-anchor="middle" class="small">请求 / token / 工具</text><rect class="box" x="205" y="130" width="140" height="90" fill="#e2f1f0"/><text x="275" y="168" text-anchor="middle" class="label">候选生成</text><text x="275" y="195" text-anchor="middle" class="small">工具调用 / finish</text><rect class="box" x="385" y="130" width="140" height="90" fill="#e9f4eb"/><text x="455" y="168" text-anchor="middle" class="label">真实转移</text><text x="455" y="195" text-anchor="middle" class="small">观察与分支状态</text><rect class="box" x="565" y="130" width="140" height="90" fill="#eef5e9"/><text x="635" y="168" text-anchor="middle" class="label">状态估值</text><text x="635" y="195" text-anchor="middle" class="small">h(s)与前沿排序</text><rect class="box" x="745" y="130" width="140" height="90" fill="#e2f1f0"/><text x="815" y="168" text-anchor="middle" class="label">可选端点</text><text x="815" y="195" text-anchor="middle" class="small">finish / 深度截断</text><rect class="box" x="925" y="130" width="115" height="90" fill="#eaf3f8"/><text x="982" y="168" text-anchor="middle" class="label">终选</text><text x="982" y="195" text-anchor="middle" class="small">最高h及并列规则</text><rect class="box" x="1070" y="130" width="105" height="90" fill="#dcefee"/><text x="1122" y="168" text-anchor="middle" class="label">官方</text><text x="1122" y="195" text-anchor="middle" class="small">similarity</text></g><path class="arrow" d="M165 175H200 M345 175H380 M525 175H560 M705 175H740 M885 175H920 M1040 175H1065"/><g><rect x="205" y="285" width="140" height="66" rx="12" fill="#f4f8f7" stroke="#b9d8d2"/><text x="275" y="312" text-anchor="middle" class="small">重复 / 不可用候选</text><text x="275" y="335" text-anchor="middle" class="small">有效分支受限</text><rect x="565" y="285" width="140" height="66" rx="12" fill="#f4f8f7" stroke="#b9d8d2"/><text x="635" y="312" text-anchor="middle" class="small">估值集中或波动</text><text x="635" y="335" text-anchor="middle" class="small">排序信号受限</text><rect x="925" y="285" width="115" height="66" rx="12" fill="#f4f8f7" stroke="#b9d8d2"/><text x="982" y="312" text-anchor="middle" class="small">最高h并列</text><text x="982" y="335" text-anchor="middle" class="small">选择结果改变</text></g><path d="M275 220V280 M635 220V280 M982 220V280" stroke="#73a7a1" stroke-width="2" stroke-dasharray="6 5"/><text x="600" y="415" text-anchor="middle" class="small">本文分析计算资源经过候选、扩展、估值与终选后如何转化为真实环境表现</text></svg>'''
    fig2 = '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="600" viewBox="0 0 1280 600"><rect width="1280" height="600" fill="#fff"/><style>text{font-family:Arial,\'Microsoft YaHei\',sans-serif;fill:#263b45}.t{font-size:25px;font-weight:700}.h{font-size:18px;font-weight:700}.l{font-size:15px;font-weight:600}.s{font-size:13px}.b{stroke:#397fa8;stroke-width:2;rx:14}.a{stroke:#55747b;stroke-width:2.5;fill:none;marker-end:url(#m)}</style><defs><marker id="m" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#55747b"/></marker></defs><text x="640" y="42" text-anchor="middle" class="t">共享候选树按Greedy与Beam联合可达前沿构建</text><rect class="b" x="35" y="225" width="160" height="100" fill="#eaf3f8"/><text x="115" y="263" text-anchor="middle" class="h">任务与根状态</text><text x="115" y="291" text-anchor="middle" class="s">同一场景与Seed</text><rect class="b" x="245" y="82" width="415" height="388" fill="#f3f8f7"/><text x="452" y="116" text-anchor="middle" class="h">共享树构建器</text><rect class="b" x="285" y="150" width="335" height="105" fill="#e2f1f0"/><text x="452" y="181" text-anchor="middle" class="l">联合活动前沿</text><text x="452" y="209" text-anchor="middle" class="s">Greedy活动节点 ∪ Beam活动节点</text><text x="452" y="235" text-anchor="middle" class="s">扩展任一策略可达的活动节点</text><rect class="b" x="285" y="292" width="335" height="128" fill="#e9f4eb"/><text x="452" y="324" text-anchor="middle" class="l">每个共享节点只生成一次</text><text x="452" y="354" text-anchor="middle" class="s">候选响应 → 真实工具观察</text><text x="452" y="381" text-anchor="middle" class="s">→ 状态与启发式估值 h(s)</text><text x="452" y="405" text-anchor="middle" class="s">物理请求及工具成本记一次</text><rect class="b" x="735" y="90" width="330" height="155" fill="#e2f1f0"/><text x="900" y="125" text-anchor="middle" class="h">Greedy策略回放</text><text x="900" y="158" text-anchor="middle" class="l">独立前沿，宽度 b=1</text><text x="900" y="188" text-anchor="middle" class="s">自身Top-1保留、停止与终选</text><text x="900" y="218" text-anchor="middle" class="s">计算Greedy逻辑可达成本</text><rect class="b" x="735" y="320" width="330" height="155" fill="#dcefee"/><text x="900" y="355" text-anchor="middle" class="h">Beam策略回放</text><text x="900" y="388" text-anchor="middle" class="l">独立前沿，宽度 b=2</text><text x="900" y="418" text-anchor="middle" class="s">自身Top-2保留、停止与终选</text><text x="900" y="448" text-anchor="middle" class="s">计算Beam逻辑可达成本</text><rect class="b" x="1110" y="205" width="145" height="150" fill="#eef5e9"/><text x="1182" y="244" text-anchor="middle" class="h">官方评分</text><text x="1182" y="277" text-anchor="middle" class="s">策略各自选中</text><text x="1182" y="303" text-anchor="middle" class="s">原始树分支</text><text x="1182" y="333" text-anchor="middle" class="s">ToolSandbox</text><path class="a" d="M195 275H240 M660 188C696 188 700 168 730 168 M660 365C698 365 700 397 730 397 M1065 168C1090 168 1080 244 1105 258 M1065 397C1090 397 1080 316 1105 304"/><text x="640" y="535" text-anchor="middle" class="l">共享：同一节点候选、观察与 h(s)；独立：策略前沿、剪枝、终止集合与选路</text><text x="640" y="566" text-anchor="middle" class="s">共享建树物理成本不等于两策略逻辑成本；未生成节点不进入离线评价</text></svg>'
    fig8 = '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="650" viewBox="0 0 1180 650"><rect width="1180" height="650" fill="#fff"/><style>text{font-family:Arial,\'Microsoft YaHei\',sans-serif;fill:#263b45}.t{font-size:24px;font-weight:700}.l{font-size:16px;font-weight:600}.s{font-size:13px}.n{stroke:#5e8792;stroke-width:2;rx:14}.e{stroke:#78979b;stroke-width:2.5;fill:none;marker-end:url(#a)}</style><defs><marker id="a" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#78979b"/></marker></defs><text x="590" y="42" text-anchor="middle" class="t">联系人删除（Seed 17）：两个深度1节点均被扩展，最高 h 并列改变终选</text><rect class="n" x="400" y="72" width="380" height="68" fill="#eaf3f8"/><text x="590" y="101" text-anchor="middle" class="l">根节点：remove_contact_by_phone</text><text x="590" y="124" text-anchor="middle" class="s">同层生成两个工具动作后继</text><rect class="n" x="55" y="190" width="445" height="100" fill="#f4f8f7"/><text x="277" y="221" text-anchor="middle" class="l">深度1：直接以电话号码删除，h=0.0</text><text x="277" y="249" text-anchor="middle" class="s">工具返回 NoDataError；失败观察仍被保留</text><text x="277" y="274" text-anchor="middle" class="s">该深度1节点实际继续生成候选</text><rect class="n" x="680" y="190" width="445" height="100" fill="#e2f1f0"/><text x="902" y="221" text-anchor="middle" class="l">深度1：search_contacts，h=0.5</text><text x="902" y="249" text-anchor="middle" class="s">工具返回匹配联系人ID</text><text x="902" y="274" text-anchor="middle" class="s">该深度1节点实际继续生成候选</text><rect class="n" x="55" y="365" width="445" height="90" fill="#f9eee8" stroke="#c68162"/><text x="277" y="398" text-anchor="middle" class="l">错误分支：自然 finish，h=1.0</text><text x="277" y="427" text-anchor="middle" class="s">Beam终选：similarity = 0.2424</text><rect class="n" x="680" y="365" width="445" height="90" fill="#e4f2ee"/><text x="902" y="398" text-anchor="middle" class="l">正确分支：remove_contact(ID)，h=1.0</text><text x="902" y="427" text-anchor="middle" class="s">随后自然 finish；Greedy、Beam均生成</text><path class="e" d="M500 140C440 166 370 170 300 185 M680 140C740 166 810 170 880 185 M277 290V360 M902 290V360"/><rect x="55" y="510" width="445" height="82" rx="12" fill="#f9eee8" stroke="#c68162" stroke-width="2"/><text x="277" y="541" text-anchor="middle" class="l">Beam：两个终点的最高估值同为1.0</text><text x="277" y="570" text-anchor="middle" class="s">稳定创建顺序选中较早的错误 finish</text><rect x="680" y="510" width="445" height="82" rx="12" fill="#e4f2ee" stroke="#6ba99b" stroke-width="2"/><text x="902" y="541" text-anchor="middle" class="l">Greedy：沿查询结果执行删除并 finish</text><text x="902" y="570" text-anchor="middle" class="s">最终 similarity = 0.9885</text><text x="590" y="625" text-anchor="middle" class="s">多父扩展指不同父节点在同层实际执行候选生成；工具失败节点仍可能被扩展。</text></svg>'
    (FIG_DIR / "fig1_search_utility_chain.svg").write_text(fig1, encoding="utf-8")
    (FIG_DIR / "fig2_shared_candidate_protocol.svg").write_text(fig2, encoding="utf-8")
    (FIG_DIR / "fig8_contact_failure_case.svg").write_text(fig8, encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure3_protocol_effects()
    figure4_branching()
    figure5_potential()
    figure6_heuristic()
    figure7_selection_rules()
    write_diagrams()
    print(f"generated={len(list(FIG_DIR.glob('fig*.svg')))} svg, {len(list(FIG_DIR.glob('fig*.png')))} png")


if __name__ == "__main__":
    main()
