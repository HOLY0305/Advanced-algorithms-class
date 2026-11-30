from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parents[1]
FIGURES = HERE / "figures"
PALETTE = {"R": "#0072B2", "G-S": "#E69F00", "B-S": "#009E73"}
CONDITION_COLOR = {"BASE": "#264653", "K1": "#0072B2", "K3": "#56B4E9", "D2": "#E69F00", "D6": "#F4A261", "B12": "#009E73", "B24": "#E76F51"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "figure.dpi": 160, "savefig.dpi": 300,
    "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.18, "grid.linestyle": "-",
})


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGURES / f"{stem}.pdf")
    fig.savefig(FIGURES / f"{stem}.png", dpi=300)
    plt.close(fig)


def baseline_figure() -> None:
    rows = {row["condition"]: row for row in csv_rows(HERE / "baseline-steps-costs.csv") if row["cohort"] == "ALL286"}
    methods = ("R", "G-S", "B-S")
    labels = ("Direct", "ToT Greedy", "ToT Beam")
    colors = [PALETTE[item] for item in methods]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0))
    series = [
        ("official_similarity_mean", "官方 similarity 均值", (0, 0.8), 3),
        ("selected_path_tool_executions_mean", "选中路径工具动作均值", None, 2),
        ("all_exploration_known_tokens_mean", "全探索已知 token 均值", None, 0),
    ]
    for ax, (key, title, ylim, digits) in zip(axes, series):
        values = [float(rows[m][key]) for m in methods]
        bars = ax.bar(labels, values, color=colors, width=0.65)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=15)
        if ylim:
            ax.set_ylim(*ylim)
        pad = max(values) * 0.025 if max(values) else 0.02
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + pad,
                    f"{value:.{digits}f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("既有 286 场景主对照：官方分数、统一工具步数与全探索 token", y=1.04, fontsize=11)
    fig.tight_layout()
    save(fig, "fig_baseline_metrics")


def parameter_figure() -> None:
    data = json.loads((HERE / "parameter-summary.json").read_text(encoding="utf-8"))
    summaries = data["conditions"]
    panels = [
        ("分支因子 k", ("K1", "BASE", "K3"), "branch factor"),
        ("最大深度 d", ("D2", "BASE", "D6"), "max depth"),
        ("LLM 请求上限", ("B12", "BASE", "B24"), "request cap"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.4))
    for ax, (title, order, xlabel) in zip(axes, panels):
        x = np.arange(len(order))
        scores = [summaries[k]["official_similarity_mean"] for k in order]
        unique = [summaries[k]["candidate_unique_rate_mean"] for k in order]
        bars = ax.bar(x, scores, color=[CONDITION_COLOR[k] for k in order], width=0.58, label="official similarity")
        ax.set_xticks(x, order)
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.set_ylabel("官方 similarity 均值")
        ax.set_xlabel(xlabel)
        for bar, value in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width()/2, value + 0.025, f"{value:.3f}", ha="center", fontsize=7.5)
        twin = ax.twinx()
        twin.plot(x, unique, color="#6A3D9A", marker="o", linestyle="--", linewidth=1.6, label="unique actions / action slots")
        twin.set_ylim(0, 1.05)
        if ax is not axes[-1]:
            twin.set_yticklabels([])
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = twin.get_legend_handles_labels()
        ax.legend(handles1 + handles2, labels1 + labels2, loc="lower right", frameon=False, fontsize=6.5)
    fig.suptitle("140 个参数 Run：单因素对照与候选多样性", y=1.04, fontsize=11)
    fig.text(0.5, -0.02, "每条件 20 Run（10 场景 × 2 Seeds）；紫线使用右轴，表示唯一合法工具动作/工具候选槽比例。", ha="center", fontsize=8)
    fig.tight_layout(rect=(0.02, 0.06, 0.86, 0.90))
    save(fig, "fig_parameter_sensitivity")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    baseline_figure()
    parameter_figure()
    print("generated fig_baseline_metrics and fig_parameter_sensitivity from frozen CSV/JSON inputs")


if __name__ == "__main__":
    main()
