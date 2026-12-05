"""Generate the nine independent data figures for the final CjC paper.

Inputs are frozen project summaries/records.  Outputs are editable-text SVG,
vector PDF, and 360-dpi PNG under this directory's ``figures`` subdirectory.
Run with ``python generate_data_figures.py`` from any working directory.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
RESULTS = next(
    parent / "results" / "validation"
    for parent in HERE.parents
    if (parent / "results" / "validation" / "SEARCH-MECHANISM-EXTENSION").is_dir()
)
MECHANISM_DATA = RESULTS / "SEARCH-MECHANISM-EXTENSION" / "data"
OUTPUT = HERE / "figures"

BLUE = "#1F77B4"
RED = "#D62728"
GREEN = "#2E8B57"
INK = "#242831"
GRID = "#D4D8DC"
MUTED = "#5D6268"
NEUTRAL = "#60666D"
COLORS = (RED, BLUE, GREEN)

matplotlib.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 9.0,
    "axes.linewidth": 1.0,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.axisbelow": True,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.alpha": 1.0,
    "lines.linewidth": 1.7,
    "lines.markersize": 5.5,
    "legend.frameon": True,
    "legend.fancybox": False,
    "legend.framealpha": 1.0,
    "legend.facecolor": "white",
    "legend.edgecolor": INK,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "stix",
    "savefig.facecolor": "white",
    "axes.unicode_minus": False,
})


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def decorate_axis(ax, grid_axis: str = "both") -> None:
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6, linestyle="-")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(INK)
        spine.set_linewidth(1.0)
    ax.tick_params(direction="out", length=3.4, width=0.8, colors=INK, pad=4)


def save_figure(fig, stem: str, *, tight: bool = True) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for text in fig.findobj(match=Text):
        family = "SimSun" if any("\u3400" <= char <= "\u9fff" for char in text.get_text()) else "Times New Roman"
        text.set_fontfamily(family)
    for suffix, options in (("svg", {}), ("pdf", {}), ("png", {"dpi": 360})):
        fig.savefig(
            OUTPUT / f"{stem}.{suffix}",
            bbox_inches="tight" if tight else None,
            pad_inches=0.04,
            facecolor="white",
            **options,
        )
    plt.close(fig)


def figure_search_width_effect() -> dict:
    m4 = read_json(MECHANISM_DATA / "m4-analysis" / "m4-summary.json")
    independent = m4["width_effects_beam_minus_greedy"]["independent"]
    shared = m4["width_effects_beam_minus_greedy"]["shared"]
    rows = [
        {"name": "历史主对照", "mean": 0.026339, "low": 0.0038,
         "high": 0.0493, "n": 285},
        {"name": "独立生成", "mean": float(independent["mean_of_task_seed_means"]),
         "low": float(independent["task_cluster_bootstrap_95_ci"][0]),
         "high": float(independent["task_cluster_bootstrap_95_ci"][1]),
         "n": int(independent["n_pairs"])},
        {"name": "共享候选池", "mean": float(shared["mean_of_task_seed_means"]),
         "low": float(shared["task_cluster_bootstrap_95_ci"][0]),
         "high": float(shared["task_cluster_bootstrap_95_ci"][1]),
         "n": int(shared["n_pairs"])},
    ]
    assert [row["n"] for row in rows] == [285, 47, 48]
    assert all(row["low"] <= row["mean"] <= row["high"] for row in rows)

    fig, ax = plt.subplots(figsize=(3.12, 2.50))
    decorate_axis(ax)
    x = np.arange(3)
    for i, (row, color, marker) in enumerate(zip(rows, COLORS, ("o", "s", "^"))):
        ax.errorbar(
            x[i], row["mean"],
            yerr=np.array([[row["mean"] - row["low"]], [row["high"] - row["mean"]]]),
            fmt=marker, color=color, markerfacecolor="white", markeredgecolor=color,
            markeredgewidth=1.25, markersize=5.5, elinewidth=1.25,
            capsize=3.5, capthick=1.0, zorder=3,
        )
    ax.axhline(0, color=NEUTRAL, linewidth=1.0, linestyle="--", zorder=1)
    ax.set_xticks(x, [row["name"] for row in rows])
    ax.set_xlim(-0.52, 2.52)
    ax.set_ylim(-0.12, 0.12)
    ax.set_yticks(np.arange(-0.10, 0.101, 0.05))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.set_xlabel("实验协议")
    ax.set_ylabel("Beam $-$ Greedy 评分差")
    fig.subplots_adjust(left=0.24, right=0.98, top=0.95, bottom=0.25)
    save_figure(fig, "search_width_effect", tight=False)
    return {"rows": rows, "intervals": "历史场景级；独立与共享协议为任务级"}


def figure_relative_token_cost() -> dict:
    m4 = read_json(MECHANISM_DATA / "m4-analysis" / "m4-summary.json")
    costs = m4["scored_run_means_and_costs"]
    independent = costs["independent"]
    shared = costs["shared"]
    ratios = [
        1.3307,
        float(independent["beam"]["mean_total_tokens"]) / float(independent["greedy"]["mean_total_tokens"]),
        float(shared["beam"]["mean_total_tokens"]) / float(shared["greedy"]["mean_total_tokens"]),
    ]
    assert abs(ratios[1] - 1.2274) < 0.001
    assert abs(ratios[2] - 1.3403) < 0.001
    names = ["历史主对照", "独立生成", "共享候选池"]
    fig, ax = plt.subplots(figsize=(3.12, 2.50))
    decorate_axis(ax)
    x = np.arange(3)
    for i, (name, ratio, color, marker) in enumerate(zip(names, ratios, COLORS, ("o", "s", "^"))):
        ax.plot([x[i], x[i]], [1.0, ratio], color=color, linewidth=1.35,
                linestyle=("-", "--", ":")[i], zorder=2)
        ax.plot(x[i], ratio, marker=marker, markersize=5.5, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=1.25, linestyle="none", zorder=3)
        ax.annotate(f"{ratio:.2f}", (x[i], ratio), xytext=(0, 7),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=9.0, color=INK)
    ax.axhline(1.0, color=NEUTRAL, linewidth=1.0, linestyle="--", zorder=1)
    ax.set_xticks(x, names)
    ax.set_xlim(-0.52, 2.52)
    ax.set_ylim(0.9, 1.5)
    ax.set_yticks(np.arange(0.9, 1.501, 0.1))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.set_xlabel("实验协议")
    ax.set_ylabel("Beam / Greedy Token")
    fig.subplots_adjust(left=0.24, right=0.98, top=0.95, bottom=0.25)
    save_figure(fig, "relative_token_cost", tight=False)
    return {"names": names, "ratios": ratios,
            "source": "M4全探索token均值；历史主对照为冻结主对照统计"}


PARAMETER_ORDER = ["K1", "BASE", "K3", "D2", "BASE", "D6", "B12", "B24", "BASE"]
PARAMETER_TICKS = ["1", "2", "3", "2", "4", "6", "12", "24", "48"]
PARAMETER_X = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10], dtype=float)
PARAMETER_GROUPS = [
    ("候选槽数 k", ["K1", "BASE", "K3"], RED, "o"),
    ("最大搜索深度 $d_{\\max}$", ["D2", "BASE", "D6"], BLUE, "s"),
    ("模型请求上限 B", ["B12", "B24", "BASE"], GREEN, "^"),
]


def parameter_data() -> tuple[dict, dict[str, int]]:
    frozen = RESULTS / "COURSE12-FINAL"
    summary = read_json(frozen / "parameter-summary.json")
    outcomes = read_csv(frozen / "goal-outcomes-parameter.csv")
    if len(summary["runs"]) != 140 or len(outcomes) != 140:
        raise ValueError("Expected 140 parameter runs and official-score records")
    outcome_by_id = {row["run_id"]: float(row["official_similarity"]) for row in outcomes}
    if len(outcome_by_id) != len(outcomes):
        raise ValueError("Duplicate run_id in official-score records")
    conditions = summary["conditions"]
    valid_n: dict[str, int] = {}
    for name, item in conditions.items():
        runs = [row for row in summary["runs"] if row["condition"] == name]
        if len(runs) != 20:
            raise ValueError(f"Expected 20 scoring runs for {name}; found {len(runs)}")
        for run in runs:
            score = outcome_by_id.get(run["run_id"])
            if score is None or abs(score - float(run["native_score"])) > 1e-12:
                raise ValueError(f"Official-score mismatch for run {run['run_id']}")
        mean = sum(float(run["native_score"]) for run in runs) / len(runs)
        if abs(mean - float(item["official_similarity_mean"])) > 1e-12:
            raise ValueError(f"Official-score mean mismatch for {name}")
        valid_rates = [float(run["candidate_unique_rate"]) for run in runs
                       if run["candidate_unique_rate"] is not None]
        if not valid_rates:
            raise ValueError(f"No valid unique-action-rate runs for {name}")
        rate_mean = sum(valid_rates) / len(valid_rates)
        if abs(rate_mean - float(item["candidate_unique_rate_mean"])) > 1e-12:
            raise ValueError(f"Unique-action-rate mean mismatch for {name}")
        valid_n[name] = len(valid_rates)
    if any(valid_n[name] != (17 if name == "K1" else 18) for name in conditions):
        raise ValueError(f"Unexpected unique-action-rate run counts: {valid_n}")
    return conditions, valid_n


def draw_parameter_metric(conditions: dict, metric: str, ylabel: str,
                          stem: str, percent: bool = False) -> dict:
    # Categorical positions: compare discrete settings within each parameter group.
    fig, ax = plt.subplots(figsize=(6.15, 2.45))
    decorate_axis(ax, "y")
    values = [float(conditions[name][metric]) for name in PARAMETER_ORDER]
    baseline = float(conditions["BASE"][metric])
    ax.axhline(baseline, color=NEUTRAL, linewidth=0.9, linestyle="--", zorder=1)
    for group_index, (start, (label, names, color, marker)) in enumerate(
            zip((0, 3, 6), PARAMETER_GROUPS)):
        local_x = PARAMETER_X[start:start + 3]
        local_values = values[start:start + 3]
        ax.plot(local_x, local_values, color=color, linewidth=1.5,
                linestyle=("-", "--", ":")[group_index], zorder=2,
                marker=marker, markerfacecolor="white", markeredgecolor=color,
                markeredgewidth=1.25, markersize=5.5)
    ax.set_xticks(PARAMETER_X, PARAMETER_TICKS)
    ax.set_xlim(-0.65, 10.65)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("参数取值")
    ax.set_ylim(0, 1.04)
    ax.set_yticks(np.linspace(0, 1, 5))
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    else:
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    for x in (3, 7):
        ax.axvline(x, color=GRID, linewidth=0.9, linestyle="--", zorder=1)
    handles = [Line2D([], [], color=color, marker=marker, markerfacecolor="white",
                      markeredgecolor=color, markeredgewidth=1.2, linestyle=linestyle,
                      label=label, markersize=5.5)
               for (label, _, color, marker), linestyle in zip(PARAMETER_GROUPS, ("-", "--", ":"))]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.035),
              ncol=3, frameon=True, borderpad=0.35, handlelength=1.7,
              columnspacing=1.2)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.79, bottom=0.23)
    save_figure(fig, stem, tight=False)
    return {name: float(conditions[name][metric]) for name in sorted(set(PARAMETER_ORDER))}


def figures_parameters() -> dict:
    conditions, valid_n = parameter_data()
    score = draw_parameter_metric(conditions, "official_similarity_mean",
                                  "官方 similarity 均值", "parameter_official_score")
    rate = draw_parameter_metric(conditions, "candidate_unique_rate_mean",
                                 "唯一合法工具动作率",
                                 "parameter_unique_action_rate", percent=True)
    return {"official_score_mean": score, "unique_action_rate_mean": rate,
            "score_runs_per_condition": 20, "unique_action_rate_valid_runs": valid_n,
            "base_is_shared_reference": True}


def candidate_branch_data() -> dict:
    m5 = read_json(MECHANISM_DATA / "m5-analysis" / "m5-k3-summary.json")
    m6 = read_json(MECHANISM_DATA / "m6-analysis" / "m6-extension-summary.json")
    m5_summary = m5["candidate_and_branch_summary"]
    k2_summary = m5_summary["k2_exp09_comparison"]
    k2_rows = m5_summary["k2_exp09_per_tree_comparison"]
    k3_rows = read_csv(MECHANISM_DATA / "m5-analysis" / "m5-k3-tree-results.csv")
    extra_rows = read_csv(MECHANISM_DATA / "m6-analysis" / "m6-extension-tree-results.csv")
    records = [
        {"name": "k=2 原12任务", "slots": sum(int(r["candidate_slots"]) for r in k2_rows),
         "duplicates": sum(int(r["duplicates"]) for r in k2_rows),
         "trees": len(k2_rows),
         "multi": sum(int(r["beam_multi_parent_layers"]) > 0 for r in k2_rows),
         "changed": sum(float(r["greedy_score"]) != float(r["beam_score"]) for r in k2_rows)},
        {"name": "k=3 原12任务", "slots": sum(int(r["candidate_slots"]) for r in k3_rows),
         "duplicates": sum(int(r["duplicate_slots"]) for r in k3_rows),
         "trees": len(k3_rows),
         "multi": sum(int(r["beam_multi_parent_layers"]) > 0 for r in k3_rows),
         "changed": sum(float(r["greedy_score"]) != float(r["beam_score"]) for r in k3_rows)},
        {"name": "k=2 新增12任务", "slots": sum(int(r["candidate_slots"]) for r in extra_rows),
         "duplicates": sum(int(r["duplicate_slots"]) for r in extra_rows),
         "trees": len(extra_rows),
         "multi": sum(int(r["beam_multi_parent_layers"]) > 0 for r in extra_rows),
         "changed": sum(float(r["greedy_score"]) != float(r["beam_score"]) for r in extra_rows)},
    ]
    assert records[0]["slots"] == int(k2_summary["candidate_slots"])
    assert records[0]["duplicates"] == int(k2_summary["duplicates"])
    assert records[0]["multi"] == int(k2_summary["trees_with_beam_multi_parent_layer"])
    assert records[1]["slots"] == int(m5_summary["candidate_slots_total"])
    assert records[1]["duplicates"] == int(m5_summary["deduplicated_slots_total"])
    assert records[1]["multi"] == int(m5_summary["trees_with_beam_multi_parent_expansion"])
    assert records[2]["slots"] == int(m6["candidate_slots"])
    assert records[2]["duplicates"] == int(m6["duplicate_candidate_slots"])
    assert records[2]["multi"] == int(m6["trees_with_beam_multi_parent_expansion"])
    expected = [(342, 146, 48, 11, 6), (528, 306, 48, 14, 5), (184, 79, 24, 7, 0)]
    for row, values in zip(records, expected):
        if tuple(row[key] for key in ("slots", "duplicates", "trees", "multi", "changed")) != values:
            raise ValueError(f"Candidate-branch record mismatch: {row}")
    return {"records": records}


def figure_candidate_branching() -> dict:
    records = candidate_branch_data()["records"]
    metrics = [
        ("候选槽\n重复率", "duplicates", "slots"),
        ("Beam多父\n扩展树比例", "multi", "trees"),
        ("策略评分\n差异比例", "changed", "trees"),
    ]
    fig, ax = plt.subplots(figsize=(5.12, 2.60))
    decorate_axis(ax, "y")
    centers = np.arange(3)
    hatches = ("", "/", ".")
    fills = ("#FCEBEC", "#EAF3FA", "#EAF5EF")
    for group_index, row in enumerate(records):
        values = [row[num] / row[den] for _, num, den in metrics]
        xs = centers + (group_index - 1) * 0.235
        ax.bar(xs, values, width=0.19, facecolor=fills[group_index],
               edgecolor=COLORS[group_index], linewidth=1.05,
               hatch=hatches[group_index], zorder=2)
        for x, v in zip(xs, values):
            ax.annotate(f"{v * 100:.1f}%", (x, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=8.5, color=INK, zorder=3)
    ax.set_xticks(centers, [m[0] for m in metrics])
    ax.set_xlim(-0.53, 2.53)
    ax.set_ylim(0, 0.70)
    ax.set_yticks(np.arange(0, 0.71, 0.10))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("比例")
    handles = [Patch(facecolor=fills[i], edgecolor=COLORS[i], hatch=hatches[i],
                     linewidth=1.0, label=row["name"]) for i, row in enumerate(records)]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.035),
              ncol=3, borderpad=0.35, handlelength=1.45, columnspacing=0.85,
              fontsize=8.5)
    fig.subplots_adjust(left=0.135, right=0.98, top=0.80, bottom=0.22)
    save_figure(fig, "candidate_branching", tight=False)
    return {"records": records,
            "denominators": "candidate duplicate rates use response slots; other rates use trees"}


def endpoint_records() -> dict[str, dict[str, float | int]]:
    m2_root = read_json(MECHANISM_DATA / "m2-m3-analysis-summary.json")
    k3_root = read_json(MECHANISM_DATA / "m5-k3-full-leaf-replay" / "analysis-summary.json")
    m2 = m2_root["m2"]
    k3 = k3_root["k3_complete_endpoint_trees"]
    n2, n3 = int(m2["complete_pools"]), int(k3["n_trees"])
    if (n2, n3) != (45, 44):
        raise ValueError(f"Unexpected complete-tree counts: k2={n2}, k3={n3}")
    pool2 = float(m2["mean_shared_pool_oracle_similarity"])
    pg = m2["policy_means_and_regrets"]["greedy"]
    pb = m2["policy_means_and_regrets"]["beam"]
    records = {
        "k=2 Greedy": {"n": n2, "actual": float(pg["actual"]),
                       "policy": float(pg["policy_oracle"]), "pool": pool2,
                       "access": float(pg["access_gap"]), "selection": float(pg["selection_regret"])},
        "k=2 Beam": {"n": n2, "actual": float(pb["actual"]),
                     "policy": float(pb["policy_oracle"]), "pool": pool2,
                     "access": float(pb["access_gap"]), "selection": float(pb["selection_regret"])},
        "k=3 Greedy": {"n": n3, "actual": float(k3["mean_greedy_actual"]),
                       "policy": float(k3["mean_greedy_policy_oracle"]),
                       "pool": float(k3["mean_pool_oracle"]),
                       "access": float(k3["mean_greedy_access_gap"]),
                       "selection": float(k3["mean_greedy_selection_regret"])},
        "k=3 Beam": {"n": n3, "actual": float(k3["mean_beam_actual"]),
                     "policy": float(k3["mean_beam_policy_oracle"]),
                     "pool": float(k3["mean_pool_oracle"]),
                     "access": float(k3["mean_beam_access_gap"]),
                     "selection": float(k3["mean_beam_selection_regret"])},
    }
    for name, row in records.items():
        if not (row["actual"] <= row["policy"] + 1e-10
                and row["policy"] <= row["pool"] + 1e-10):
            raise ValueError(f"Oracle ordering failed for {name}: {row}")
        if not math.isclose(float(row["policy"]) - float(row["actual"]),
                            float(row["selection"]), abs_tol=1e-10):
            raise ValueError(f"Selection-loss identity failed for {name}")
        if not math.isclose(float(row["pool"]) - float(row["policy"]),
                            float(row["access"]), abs_tol=1e-10):
            raise ValueError(f"Access-gap identity failed for {name}")
        if not math.isclose(float(row["pool"]) - float(row["actual"]),
                            float(row["access"]) + float(row["selection"]), abs_tol=1e-10):
            raise ValueError(f"Total-loss identity failed for {name}")
    return records


def figure_search_potential_scores() -> dict:
    records = endpoint_records()
    fig, ax = plt.subplots(figsize=(6.25, 3.55))
    decorate_axis(ax, "x")
    rows = [("k=2 Greedy", 3.0), ("k=2 Beam", 2.0),
            ("k=3 Greedy", 0.8), ("k=3 Beam", -0.2)]
    metrics = (("actual", "实际评分", "o"),
               ("policy", "策略内Oracle", "s"),
               ("pool", "共享池Oracle", "^") )
    y_offsets = {"actual": 0.20, "policy": 0.0, "pool": -0.20}
    strategy_color = {"Greedy": BLUE, "Beam": RED}
    for name, y in rows:
        row = records[name]
        # Thin connectors show the two score gaps; the horizontal coordinates
        # remain the exact frozen scores and the vertical offsets only separate
        # markers for scores that are genuinely equal.
        ax.plot([row["actual"], row["policy"]],
                [y + y_offsets["actual"], y + y_offsets["policy"]], color=INK,
                linewidth=0.8, linestyle="-", zorder=1)
        ax.plot([row["policy"], row["pool"]],
                [y + y_offsets["policy"], y + y_offsets["pool"]], color=NEUTRAL,
                linewidth=0.8, linestyle="--", zorder=1)
        color = strategy_color["Greedy" if "Greedy" in name else "Beam"]
        for key, label, marker in metrics:
            ax.plot(row[key], y + y_offsets[key], marker=marker, linestyle="none",
                    markersize=6.0, markerfacecolor="white", markeredgecolor=color,
                    markeredgewidth=1.25, zorder=3)
    ax.axhline(1.4, color=GRID, linewidth=0.9, linestyle="--", zorder=0)
    ax.set_yticks([y for _, y in rows],
                  [f"{name} (n={records[name]['n']})" for name, _ in rows])
    ax.set_ylim(-0.65, 3.45)
    ax.set_xlim(0.62, 0.745)
    ax.set_xlabel("官方 similarity 均值")
    ax.set_ylabel("配置与策略")
    score_handles = [Line2D([], [], marker=marker, linestyle="none", markersize=6,
                            markerfacecolor="white", markeredgecolor=INK,
                            markeredgewidth=1.2, label=label)
                     for _, label, marker in metrics]
    strategy_handles = [Line2D([], [], marker="o", linestyle="none", markersize=6,
                               markerfacecolor="white", markeredgecolor=color,
                               markeredgewidth=1.3, label=label)
                        for label, color in (("Greedy", BLUE), ("Beam", RED))]
    legend = ax.legend(handles=score_handles + strategy_handles, loc="upper right",
                       ncol=1, borderpad=0.4, borderaxespad=0.55,
                       handlelength=1.0, handletextpad=0.4, labelspacing=0.35,
                       fontsize=9.0)
    fig.subplots_adjust(left=0.27, right=0.98, top=0.95, bottom=0.16)
    save_figure(fig, "search_potential_scores")
    return records


def figure_endpoint_loss() -> dict:
    records = endpoint_records()
    names = ["k=2 Greedy", "k=2 Beam", "k=3 Greedy", "k=3 Beam"]
    x = np.array([0.0, 1.0, 2.3, 3.3])
    fig, ax = plt.subplots(figsize=(5.12, 2.60))
    decorate_axis(ax, "y")
    for i, name in enumerate(names):
        row = records[name]
        access, selection = float(row["access"]), float(row["selection"])
        if access > 0:
            ax.bar(x[i], access, width=0.42, facecolor="#EAF3FA",
                   edgecolor=BLUE, linewidth=1.15, hatch="/", zorder=2)
        if selection > 0:
            ax.bar(x[i], selection, width=0.42, bottom=access, facecolor="#FCEBEC",
                   edgecolor=RED, linewidth=1.15, hatch=".", zorder=2)
        total = access + selection
        ax.annotate(f"{total:.4f}", (x[i], total), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=9.0, color=INK)
    ax.axvline(1.65, color=GRID, linewidth=0.9, linestyle="--", zorder=1)
    ax.set_xticks(x, [f"{name}\n(n={records[name]['n']})" for name in names])
    ax.set_xlim(-0.60, 3.90)
    ax.set_ylim(0, 0.078)
    ax.set_yticks(np.arange(0, 0.071, 0.01))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.set_ylabel("端点损失（similarity差）")
    handles = [
        Patch(facecolor="#EAF3FA", edgecolor=BLUE, hatch="/", linewidth=1.1,
              label="端点可获得性差距"),
        Patch(facecolor="#FCEBEC", edgecolor=RED, hatch=".", linewidth=1.1,
              label="终选损失"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.035),
              ncol=2, borderpad=0.35, handlelength=1.5, columnspacing=1.2)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.80, bottom=0.22)
    save_figure(fig, "endpoint_loss_decomposition", tight=False)
    return records


def figure_heuristic_score() -> dict:
    path = MECHANISM_DATA / "m2-full-leaf-evaluation-semantic" / "candidate-evaluations.jsonl"
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for record in raw:
        evaluation = record.get("evaluation") or {}
        score = evaluation.get("score")
        source = "official" if score is not None else "recorded"
        if score is None:
            score = record.get("recorded_selected_score")
        if score is None or record.get("h") is None:
            continue
        rows.append({"h": float(record["h"]), "score": float(score),
                     "kind": record.get("candidate_kind"), "source": source})
    if len(rows) != 62:
        raise ValueError(f"Expected 62 scored endpoints; found {len(rows)}")
    high = [row for row in rows if row["h"] >= 0.8]
    if len(high) != 45:
        raise ValueError(f"Expected 45 high-h endpoints; found {len(high)}")
    # Discrete h groups; keep every score at its exact vertical coordinate.
    levels = sorted({row["h"] for row in rows})
    counts = [sum(row["h"] == h for row in rows) for h in levels]
    # Give the crowded h=1 group a little more horizontal space.
    centers = np.array([0., 1., 2., 3., 4., 5.25])
    fig, ax = plt.subplots(figsize=(6.15, 3.10))
    decorate_axis(ax, "both")
    ax.set_xlim(-0.58, 5.95)
    ax.set_ylim(-0.045, 1.045)
    ax.set_xticks(centers, [f"{h:.1f}\n(n={n})" for h, n in zip(levels, counts)])
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_xlabel("公开状态启发式估值 $h$（离散分组）")
    ax.set_ylabel("官方 similarity")
    ax.axvline(2.5, color=NEUTRAL, linewidth=1.0, linestyle="--", zorder=1)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.94, bottom=0.25)
    fig.canvas.draw()
    # Deterministic beeswarm in physical display coordinates. Use a
    # conservative square collision envelope for both circles and squares.
    pitch = 5.0 * fig.dpi / 72.0
    placed = []
    xvis = np.empty(len(rows))
    for group, (h, center) in enumerate(zip(levels, centers)):
        indices = sorted((i for i, row in enumerate(rows) if row["h"] == h),
                         key=lambda i: (rows[i]["score"], rows[i]["kind"], rows[i]["source"], i))
        left = ax.get_xlim()[0] if group == 0 else (centers[group-1] + center)/2
        right = ax.get_xlim()[1] if group == len(levels)-1 else (center + centers[group+1])/2
        left_px, right_px = ax.transData.transform([(left, 0), (right, 0)])[:, 0]
        for i in indices:
            cx, py = ax.transData.transform((center, rows[i]["score"]))
            for j in range(1 + 2 * len(rows)):
                offset = 0 if j == 0 else ((j+1)//2) * (1 if j%2 else -1)
                px = cx + offset*pitch
                if px-pitch/2 < left_px or px+pitch/2 > right_px:
                    continue
                if all(abs(px-qx) >= pitch-1e-6 or abs(py-qy) >= pitch-1e-6 for qx,qy in placed):
                    xvis[i] = ax.transData.inverted().transform((px, py))[0]
                    placed.append((px, py))
                    break
            else:
                raise ValueError(f"Insufficient swarm space for h={h}")
    score = np.asarray([row["score"] for row in rows])
    for kind, color, marker in (
        ("finish_response", RED, "o"),
        ("depth_cutoff_state", BLUE, "s"),
    ):
        for source, filled in (("official", True), ("recorded", False)):
            indices = [i for i, row in enumerate(rows)
                       if row["kind"] == kind and row["source"] == source]
            if indices:
                ax.scatter(xvis[indices], score[indices], marker=marker, s=16,
                           facecolors=color if filled else "white", edgecolors=color,
                           linewidths=0.8, zorder=3)
    handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=5.8,
               markerfacecolor=RED, markeredgecolor=RED, markeredgewidth=1.0,
               label="自然 finish"),
        Line2D([], [], linestyle="none", marker="s", markersize=5.8,
               markerfacecolor=BLUE, markeredgecolor=BLUE, markeredgewidth=1.0,
               label="深度截断"),
        Line2D([], [], linestyle="none", marker="o", markersize=5.8,
               markerfacecolor=INK, markeredgecolor=INK, markeredgewidth=1.0,
               label="官方复评（实心）"),
        Line2D([], [], linestyle="none", marker="o", markersize=5.8,
               markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.0,
               label="原记录评分（空心）"),
    ]
    ax.legend(handles=[handles[0], handles[2], handles[1], handles[3]],
              loc="upper left", ncol=2, borderpad=0.4, borderaxespad=0.55,
              handlelength=1.0, handletextpad=0.35, columnspacing=0.85,
              labelspacing=0.4, fontsize=8.8)
    save_figure(fig, "heuristic_official_score", tight=False)
    return {"n_scored": len(rows), "n_high_h": len(high),
            "h_counts": {str(h): n for h, n in zip(levels, counts)},
            "distinct_coordinates": len({(row["h"], row["score"]) for row in rows}),
            "display": "discrete h groups, deterministic horizontal beeswarm; exact score coordinates",
            "n_plotted": len(placed)}


RULES = [
    ("Reverse", "反向创建\n顺序"),
    ("Random_exact_expectation", "并列均匀\n选择"),
    ("Evidence_aware", "证据辅助\n规则"),
    ("Tie_Oracle", "Tie-Oracle"),
    ("Full_Oracle", "Full-Oracle"),
]


def rule_data() -> tuple[dict, dict]:
    """Read paired effects and tree-weighted task-cluster intervals."""
    path = MECHANISM_DATA / "final-closure-rule-effects.csv"
    records = read_csv(path)
    if len(records) != 10:
        raise ValueError(f"Expected ten rule records, found {len(records)}")
    keyed = {policy: {} for policy in ("greedy", "beam")}
    for row in records:
        policy, rule = row["policy"], row["rule"]
        if policy not in keyed or rule not in {key for key, _ in RULES}:
            raise ValueError(f"Unexpected policy/rule: {policy}/{rule}")
        keyed[policy][rule] = row
    if any(set(keyed[policy]) != {key for key, _ in RULES} for policy in keyed):
        raise ValueError("Missing one or more rule/policy rows")
    for rule, _ in RULES:
        greedy = keyed["greedy"][rule]
        if any(float(greedy[field]) != 0.0 for field in (
                "mean_paired_delta_vs_original", "ci95_low_task_bootstrap",
                "ci95_high_task_bootstrap")):
            raise ValueError(f"Greedy change should be zero for {rule}")
        beam = keyed["beam"][rule]
        if not float(beam["ci95_low_task_bootstrap"]) <= float(beam["mean_paired_delta_vs_original"]) <= float(beam["ci95_high_task_bootstrap"]):
            raise ValueError(f"Invalid Beam interval for {rule}")
    return keyed["beam"], keyed["greedy"]


def figure_terminal_rule_effect() -> dict:
    beam, greedy = rule_data()
    fig, ax = plt.subplots(figsize=(5.76, 3.00))
    decorate_axis(ax, "y")
    x = np.arange(len(RULES))
    legend = {}
    for i, (rule, _) in enumerate(RULES):
        row = beam[rule]
        mean = float(row["mean_paired_delta_vs_original"])
        low = float(row["ci95_low_task_bootstrap"])
        high = float(row["ci95_high_task_bootstrap"])
        offline = row["offline_only"].lower() == "true"
        color = NEUTRAL if offline else RED
        label = "Beam（离线Oracle）" if offline else "Beam（一般规则）"
        point = ax.errorbar(i - 0.075, mean, yerr=[[mean - low], [high - mean]],
                            fmt="o", color=color, markerfacecolor="white" if offline else color,
                            markeredgecolor=color, markeredgewidth=1.25, markersize=5.5,
                            elinewidth=1.25, capsize=3.5, capthick=1.0, zorder=3)
        square, = ax.plot(i + 0.075, float(greedy[rule]["mean_paired_delta_vs_original"]),
                          marker="s", linestyle="none", markersize=5.5,
                          markerfacecolor="white", markeredgecolor=BLUE,
                          markeredgewidth=1.25, zorder=4)
        legend.setdefault(label, point)
        legend.setdefault("Greedy", square)
    ax.axhline(0, color=NEUTRAL, linewidth=1.0, linestyle="--", zorder=2)
    ax.axvline(2.5, color=GRID, linewidth=0.9, linestyle="--", zorder=1)
    ax.set_xticks(x, [label for _, label in RULES])
    ax.set_xlim(-0.5, len(RULES) - 0.5)
    ax.set_ylim(-0.01, 0.14)
    ax.set_yticks(np.arange(8) * 0.02, [f"{i * 0.02:.2f}" for i in range(8)])
    ax.set_xlabel("终选规则")
    ax.set_ylabel("相对 Original 的配对评分变化")
    fig.legend(list(legend.values()), list(legend), loc="upper center",
               bbox_to_anchor=(0.5, 0.99), ncol=3, borderpad=0.45,
               handlelength=1.4, columnspacing=1.1, handletextpad=0.5)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.83, bottom=0.27)
    save_figure(fig, "terminal_rule_effect", tight=False)
    return {"beam": beam, "greedy_zero": True}


def main() -> None:
    summaries = {
        "search_width_effect": figure_search_width_effect(),
        "relative_token_cost": figure_relative_token_cost(),
        "parameter_figures": figures_parameters(),
        "candidate_branching": figure_candidate_branching(),
        "search_potential_scores": figure_search_potential_scores(),
        "endpoint_loss_decomposition": figure_endpoint_loss(),
        "heuristic_official_score": figure_heuristic_score(),
        "terminal_rule_effect": figure_terminal_rule_effect(),
    }
    expected = {
        "search_width_effect", "relative_token_cost", "parameter_official_score",
        "parameter_unique_action_rate", "candidate_branching", "search_potential_scores",
        "endpoint_loss_decomposition", "heuristic_official_score", "terminal_rule_effect",
    }
    outputs = {path.stem for path in OUTPUT.glob("*.pdf")}
    if not expected.issubset(outputs):
        raise RuntimeError(f"Missing expected figure outputs: {expected - outputs}")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print(f"Wrote {len(expected)} independent figures and SVG/PDF/PNG outputs to {OUTPUT}")


if __name__ == "__main__":
    main()
