from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


HERE = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[4]
REGISTRY = HERE / "parameter-run-registry.csv"
OUT_SUMMARY = HERE / "parameter-summary.json"
OUT_LAYERS = HERE / "layer-budget-breakdown.csv"
OUT_ANALYSIS = HERE / "parameter-analysis.md"
EXPECTED_CONDITIONS = {"BASE", "K1", "K3", "D2", "D6", "B12", "B24"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def run_dir(row: dict[str, str]) -> Path:
    path = Path(row["run_path"])
    return path if path.is_absolute() else HERE / path


def event_layer(row: dict[str, str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    run = run_dir(row)
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (run / "trajectory.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    layers: dict[int, dict[str, Any]] = defaultdict(lambda: {
        "model_requests": 0, "candidate_requests": 0, "heuristic_requests": 0,
        "input_tokens": 0, "output_tokens": 0, "known_total_tokens": 0, "unknown_token_requests": 0,
        "candidate_slots": 0, "candidate_tool_action_slots": 0, "accepted_candidates": 0, "candidate_duplicates": 0,
        "executed_tool_actions": 0, "pruned_nodes": 0, "expanded_parent_ids": set(),
    })
    parent_actions: dict[str, set[str]] = defaultdict(set)
    candidate_slots = 0
    unique_candidates = 0
    for event in events:
        depth = int(event.get("step") or 0)
        bucket = layers[depth]
        kind = event.get("event_type")
        payload = event.get("payload") or {}
        if kind == "model_request":
            bucket["model_requests"] += 1
            if payload.get("phase") == "candidate":
                bucket["candidate_requests"] += 1
            elif payload.get("phase") == "heuristic":
                bucket["heuristic_requests"] += 1
        elif kind == "model_usage":
            usage = event.get("usage") or {}
            if usage.get("known") and all(type(usage.get(key)) is int for key in ("input_tokens", "output_tokens", "total_tokens")):
                bucket["input_tokens"] += usage["input_tokens"]
                bucket["output_tokens"] += usage["output_tokens"]
                bucket["known_total_tokens"] += usage["total_tokens"]
            else:
                bucket["unknown_token_requests"] += 1
        elif kind == "candidate_generation":
            bucket["candidate_slots"] += 1
            candidate_slots += 1
            calls = payload.get("tool_calls") or []
            if calls:
                bucket["candidate_tool_action_slots"] += 1
                call = calls[0]
                raw_args = call.get("arguments_raw") or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = raw_args
                signature = json.dumps([call.get("name"), args], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                parent_actions[str(event.get("node_id"))].add(signature)
        elif kind == "candidate_assessment" and payload.get("accepted") is True and payload.get("reason") == "schema_valid":
            bucket["accepted_candidates"] += 1
        elif kind == "candidate_deduplicated":
            bucket["candidate_duplicates"] += 1
        elif kind == "tool_observation" and payload.get("executed") is True:
            bucket["executed_tool_actions"] += 1
        elif kind == "node_created" and payload.get("action") is not None:
            bucket["expanded_parent_ids"].add(str(event.get("parent_node_id")))
        elif kind == "node_pruned":
            bucket["pruned_nodes"] += 1
    unique_candidates = sum(len(items) for items in parent_actions.values())
    layer_rows = []
    for depth, bucket in sorted(layers.items()):
        layer_rows.append({
            "run_id": row["run_id"], "slot_id": row["slot_id"], "scenario_id": row["scenario_id"],
            "condition": row["condition"], "seed": row["seed"], "depth": depth,
            "model_requests": bucket["model_requests"], "candidate_requests": bucket["candidate_requests"],
            "heuristic_requests": bucket["heuristic_requests"], "input_tokens": bucket["input_tokens"],
            "output_tokens": bucket["output_tokens"], "known_total_tokens": bucket["known_total_tokens"],
            "unknown_token_requests": bucket["unknown_token_requests"], "candidate_slots": bucket["candidate_slots"],
            "candidate_tool_action_slots": bucket["candidate_tool_action_slots"],
            "accepted_candidates": bucket["accepted_candidates"], "candidate_duplicates": bucket["candidate_duplicates"],
            "executed_tool_actions": bucket["executed_tool_actions"], "distinct_expanded_parents": len(bucket["expanded_parent_ids"]),
            "pruned_nodes": bucket["pruned_nodes"],
        })
    search = result.get("search_metrics") or {}
    all_cost = search.get("all_exploration_cost") or {}
    selected_cost = search.get("selected_path_cost") or {}
    run_record = {
        "slot_id": row["slot_id"], "scenario_id": row["scenario_id"], "condition": row["condition"],
        "seed": int(row["seed"]), "run_id": row["run_id"], "run_path": row["run_path"],
        "execution_status": result.get("execution_status"), "termination_reason": result.get("termination_reason"),
        "native_score": result.get("native_score"), "strict_full_score": result.get("native_score") == 1.0,
        "task_success_field": result.get("task_success"),
        "selected_path_tool_executions": selected_cost.get("tool_executions", (result.get("metrics") or {}).get("tool_executions")),
        "all_exploration_llm_requests": all_cost.get("llm_requests", (result.get("metrics") or {}).get("llm_requests")),
        "all_exploration_tokens": all_cost.get("tokens", ((result.get("metrics") or {}).get("tokens") or {}).get("total")),
        "all_exploration_tool_executions": all_cost.get("tool_executions", (result.get("metrics") or {}).get("tool_executions")),
        "actual_max_depth": (result.get("metrics") or {}).get("steps"),
        "candidate_slots": search.get("candidate_slots_generated", candidate_slots),
        "candidate_tool_action_slots": sum(1 for event in events if event.get("event_type") == "candidate_generation" and (event.get("payload") or {}).get("tool_calls")),
        "candidate_nodes_created": search.get("candidate_nodes_created"),
        "candidate_duplicates": search.get("candidate_duplicates"),
        "candidate_unique_tool_actions": unique_candidates,
        "candidate_unique_rate": unique_candidates / sum(1 for event in events if event.get("event_type") == "candidate_generation" and (event.get("payload") or {}).get("tool_calls")) if any(event.get("event_type") == "candidate_generation" and (event.get("payload") or {}).get("tool_calls") for event in events) else None,
        "nodes_expanded": search.get("nodes_expanded"), "nodes_pruned": search.get("nodes_pruned"),
        "budget_stop": str(result.get("termination_reason") or "").startswith("budget_"),
        "multi_parent_depths": sorted(depth for depth, bucket in layers.items() if len(bucket["expanded_parent_ids"]) >= 2),
        "multi_parent_expansion": any(len(bucket["expanded_parent_ids"]) >= 2 for bucket in layers.values()),
    }
    return layer_rows, run_record


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty values")
    index = (len(ordered) - 1) * q
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def mean_known(items: list[dict[str, Any]], key: str) -> float | None:
    values = [float(item[key]) for item in items if item.get(key) is not None]
    return mean(values) if values else None


def fmt(value: float | None, digits: int = 2) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def task_bootstrap(differences: dict[str, list[float]], seed: int = 20261123, draws: int = 10000) -> dict[str, dict[str, float]]:
    tasks = sorted(differences)
    rng = random.Random(seed)
    result = {}
    for condition, task_values in differences.items():
        observed = mean(mean(values) for values in task_values.values() if values)
        task_means = {task: mean(values) for task, values in task_values.items() if values}
        if len(task_means) < 2:
            result[condition] = {"task_count": len(task_means), "mean_difference": observed, "ci_low": float("nan"), "ci_high": float("nan")}
            continue
        samples = []
        available = sorted(task_means)
        for _ in range(draws):
            samples.append(mean(task_means[rng.choice(available)] for _ in available))
        result[condition] = {"task_count": len(task_means), "mean_difference": observed,
                             "ci_low": percentile(samples, 0.025), "ci_high": percentile(samples, 0.975)}
    return result


def main() -> int:
    registry = read_csv(REGISTRY)
    latest: dict[str, dict[str, str]] = {}
    for row in registry:
        latest[row["slot_id"]] = row
    rows = list(latest.values())
    if len(rows) != 140 or {row["condition"] for row in rows} != EXPECTED_CONDITIONS:
        raise SystemExit(f"expected 140 unique matrix slots across 7 conditions; got {len(rows)}")
    invalid_statuses = sorted({row["status"] for row in rows} - {"scored", "technical_error"})
    if invalid_statuses:
        raise SystemExit(f"matrix has unfinished or unsupported slot statuses: {invalid_statuses}")

    layer_rows: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    for row in rows:
        artifact_dir = run_dir(row) if row.get("run_path") else None
        if (row.get("run_id") and artifact_dir is not None
                and (artifact_dir / "result.json").is_file()
                and (artifact_dir / "trajectory.jsonl").is_file()):
            layers, run_record = event_layer(row)
            layer_rows.extend(layers)
        else:
            run_record = {
                "slot_id": row["slot_id"], "scenario_id": row["scenario_id"], "condition": row["condition"],
                "seed": int(row["seed"]), "run_id": row.get("run_id") or None, "run_path": row.get("run_path") or None,
                "execution_status": "technical_error", "termination_reason": row.get("error_type") or "no_run_artifact",
                "native_score": None, "strict_full_score": False, "task_success_field": None,
                "selected_path_tool_executions": None, "all_exploration_llm_requests": None,
                "all_exploration_tokens": None, "all_exploration_tool_executions": None,
                "actual_max_depth": None, "candidate_slots": None, "candidate_tool_action_slots": None,
                "candidate_nodes_created": None, "candidate_duplicates": None,
                "candidate_unique_tool_actions": None, "candidate_unique_rate": None,
                "nodes_expanded": None, "nodes_pruned": None, "budget_stop": False,
                "multi_parent_depths": [], "multi_parent_expansion": None,
            }
        runs.append(run_record)

    goal_path = HERE / "goal-outcomes.csv"
    goal_rows = read_csv(goal_path)
    goal_by_run = {row["run_id"]: row for row in goal_rows}
    for run in runs:
        goal = goal_by_run.get(run["run_id"])
        run["goal_label"] = goal.get("goal_label", "UNKNOWN") if goal else "UNKNOWN"

    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    paired: dict[str, dict[tuple[str, int], float]] = defaultdict(dict)
    for run in runs:
        by_condition[run["condition"]].append(run)
        if run["native_score"] is not None:
            paired[run["condition"]][(run["scenario_id"], run["seed"])] = float(run["native_score"])
    baseline_scores = paired["BASE"]
    difference_task: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    summary = {}
    for condition, items in by_condition.items():
        labels = Counter(item["goal_label"] for item in items)
        decidable = labels["SUCCESS"] + labels["FAIL"]
        scores = [float(item["native_score"]) for item in items if item["native_score"] is not None]
        for item in items:
            if condition != "BASE" and (item["scenario_id"], item["seed"]) in baseline_scores and item["native_score"] is not None:
                diff = float(item["native_score"]) - baseline_scores[(item["scenario_id"], item["seed"])]
                difference_task[condition][item["scenario_id"]].append(diff)
        summary[condition] = {
            "planned_slots": len(items), "scored_runs": len(scores), "technical_errors": sum(row["status"] == "technical_error" for row in rows if row["condition"] == condition),
            "official_similarity_mean": mean(scores) if scores else None,
            "official_strict_full_count": sum(item["native_score"] == 1.0 for item in items),
            "goal_success": labels["SUCCESS"], "goal_fail": labels["FAIL"], "goal_unknown": labels["UNKNOWN"],
            "goal_success_rate_decidable": labels["SUCCESS"] / decidable if decidable else None,
            "selected_path_tool_steps_mean": mean_known(items, "selected_path_tool_executions"),
            "all_exploration_requests_mean": mean_known(items, "all_exploration_llm_requests"),
            "all_exploration_tokens_mean": mean_known(items, "all_exploration_tokens"),
            "all_exploration_tools_mean": mean_known(items, "all_exploration_tool_executions"),
            "actual_max_depth_mean": mean_known(items, "actual_max_depth"),
            "candidate_slots_mean": mean_known(items, "candidate_slots"),
            "candidate_unique_tool_actions_mean": mean_known(items, "candidate_unique_tool_actions"),
            "candidate_tool_action_slots_mean": mean_known(items, "candidate_tool_action_slots"),
            "candidate_unique_rate_mean": mean_known(items, "candidate_unique_rate"),
            "multi_parent_run_count": sum(item["multi_parent_expansion"] is True for item in items),
            "multi_parent_observed_runs": sum(item["multi_parent_expansion"] is not None for item in items),
            "nodes_pruned_mean": mean_known(items, "nodes_pruned"),
            "budget_stop_count": sum(bool(item["budget_stop"]) for item in items),
            "termination_counts": dict(Counter(str(item["termination_reason"]) for item in items)),
        }

    bootstrap = task_bootstrap(difference_task)
    clock_scenarios = {
        "modify_contact_with_message_recency",
        "remove_reminder_with_recency_latest_alt_3_distraction_tools",
    }
    clock_difference_task: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    clock_summary = {}
    for condition, items in by_condition.items():
        kept = [item for item in items if item["scenario_id"] not in clock_scenarios]
        labels = Counter(item["goal_label"] for item in kept)
        scores = [float(item["native_score"]) for item in kept if item["native_score"] is not None]
        for item in kept:
            if condition != "BASE" and (item["scenario_id"], item["seed"]) in baseline_scores and item["native_score"] is not None:
                diff = float(item["native_score"]) - baseline_scores[(item["scenario_id"], item["seed"])]
                clock_difference_task[condition][item["scenario_id"]].append(diff)
        decidable = labels["SUCCESS"] + labels["FAIL"]
        clock_summary[condition] = {
            "excluded_scenarios": sorted(clock_scenarios), "remaining_tasks": len({item["scenario_id"] for item in kept}),
            "planned_slots": len(kept), "scored_runs": len(scores),
            "official_similarity_mean": mean(scores) if scores else None,
            "goal_success": labels["SUCCESS"], "goal_fail": labels["FAIL"], "goal_unknown": labels["UNKNOWN"],
            "goal_success_rate_decidable": labels["SUCCESS"] / decidable if decidable else None,
        }
    clock_bootstrap = task_bootstrap(clock_difference_task, seed=20261124)
    report = {
        "source_sha": rows[0]["source_sha"], "planned_slots": 140, "unique_slots": len(rows),
        "scored_slots": sum(row["status"] == "scored" for row in rows), "conditions": summary,
        "paired_similarity_differences_vs_base": bootstrap,
        "clock_relative_sensitivity_excluding_frozen_task_family": clock_summary,
        "clock_relative_paired_differences_vs_base": clock_bootstrap,
        "bootstrap_method": "10,000 percentile resamples; 10 scenario IDs sampled as clusters; two seeds averaged within each selected task",
        "runs": runs,
    }
    OUT_SUMMARY.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    layer_fields = list(layer_rows[0]) if layer_rows else []
    with OUT_LAYERS.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=layer_fields)
        writer.writeheader()
        writer.writerows(layer_rows)

    lines = [
        "# k / 深度 / 请求预算单因素实验",
        "",
        f"源码提交：`{report['source_sha']}`。正式矩阵计划与登记槽位：{len(rows)}/140；未获官方评分的技术异常保留在分母说明中，不补分。",
        "",
        "官方连续 similarity 与公开课程目标标签分开列出。严格满分率是官方 similarity=1 的比例，不是官方任务成功率。课程成功率使用SUCCESS/(SUCCESS+FAIL)，UNKNOWN单列。工具步数是所选路径真实工具动作；成本是所有探索分支总计。",
        "",
        "| 条件 | k / d / 请求上限 | 评分Run | similarity均值 | 官方严格满分 | 课程SUCCESS / FAIL / UNKNOWN | 可判定目标率 | 所选工具步数均值 | 全探索请求 / tokens / 工具均值 | 唯一合法工具动作/工具候选槽 | 多父扩展Run | 剪枝均值 | 预算停止 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    dims = {"BASE": "2/4/48", "K1": "1/4/48", "K3": "3/4/48", "D2": "2/2/48", "D6": "2/6/48", "B12": "2/4/12", "B24": "2/4/24"}
    for condition in ("BASE", "K1", "K3", "D2", "D6", "B12", "B24"):
        item = summary[condition]
        lines.append(
            f"| {condition} | {dims[condition]} | {item['scored_runs']}/20 | {fmt(item['official_similarity_mean'], 4)} | "
            f"{item['official_strict_full_count']} | {item['goal_success']} / {item['goal_fail']} / {item['goal_unknown']} | "
            f"{fmt(item['goal_success_rate_decidable'] * 100 if item['goal_success_rate_decidable'] is not None else None, 1)}% | {fmt(item['selected_path_tool_steps_mean'])} | "
            f"{fmt(item['all_exploration_requests_mean'])} / {fmt(item['all_exploration_tokens_mean'], 0)} / {fmt(item['all_exploration_tools_mean'])} | "
            f"{fmt(item['candidate_unique_tool_actions_mean'])}/{fmt(item['candidate_tool_action_slots_mean'])} | "
            f"{item['multi_parent_run_count']}/{item['multi_parent_observed_runs']} | {fmt(item['nodes_pruned_mean'])} | {item['budget_stop_count']}/20 |"
        )
    lines.extend(["", "## 相对BASE的任务配对差", "", "每个场景先对Seeds17/23的同场景、同seed差值取均值，再对10个任务ID等权。区间以10个任务为重采样单位（10,000次百分位bootstrap），只作小样本描述，不表示对全ToolSandbox 1,032场景的显著性。", "", "| 条件 | 任务数 | similarity均值差 vs BASE | 95%任务bootstrap区间 |", "|---|---:|---:|---:|"])
    for condition in ("K1", "K3", "D2", "D6", "B12", "B24"):
        item = bootstrap[condition]
        lines.append(f"| {condition} | {item['task_count']} | {fmt(item['mean_difference'],4)} | [{fmt(item['ci_low'],4)}, {fmt(item['ci_high'],4)}] |")
    lines.extend(["", "## 预先冻结的实时钟任务族敏感性（排除整组2个任务）", "", "主结果仍保留全部10个场景。按冻结协议整组排除 `modify_contact_with_message_recency` 与 `remove_reminder_with_recency_latest_alt_3_distraction_tools` 后，剩余8个场景、每条件16个Run；没有按结果挑选单个任务。", "", "| 条件 | 场景数 / Run | similarity均值 | SUCCESS / FAIL / UNKNOWN | 可判定目标率 | 与BASE配对均值差 | 95%任务bootstrap区间 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for condition in ("BASE", "K1", "K3", "D2", "D6", "B12", "B24"):
        item = clock_summary[condition]
        diff = clock_bootstrap.get(condition, {"mean_difference": None, "ci_low": None, "ci_high": None, "task_count": 0})
        rate = item["goal_success_rate_decidable"]
        lines.append(f"| {condition} | {item['remaining_tasks']} / {item['scored_runs']} | {fmt(item['official_similarity_mean'],4)} | {item['goal_success']} / {item['goal_fail']} / {item['goal_unknown']} | {fmt(rate*100 if rate is not None else None,1)}% | {fmt(diff['mean_difference'],4)} | [{fmt(diff['ci_low'],4)}, {fmt(diff['ci_high'],4)}] |")
    lines.extend(["", "## 逐层成本和事件", "", f"逐Run、逐深度真实资源和分支事件见[`layer-budget-breakdown.csv`](layer-budget-breakdown.csv)（共{len(layer_rows)}行）；逐条件复算数据见[`parameter-summary.json`](parameter-summary.json)。没有把未选分支工具成本并入平均路径步数，也没有从全搜索成本中扣除被剪枝节点已经发生的资源消耗。", ""])
    OUT_ANALYSIS.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"slots": len(rows), "scored": report["scored_slots"], "layers": len(layer_rows), "summary": summary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
