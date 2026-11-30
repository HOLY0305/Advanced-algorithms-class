from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
POOL_ROOT = DATA / "m6-extension-pools-runs"
REGISTRY = DATA / "m6-extension-run-registry.jsonl"
OUT = DATA / "m6-analysis"
SCENARIOS = [
    "cellular_off",
    "find_thanksgiving_timestamp",
    "search_phone_number_with_name",
    "add_reminder_content_and_week_delta_and_time",
    "find_days_till_holiday_wifi_off",
    "send_message_with_contact_content_cellular_off_alt",
    "turn_on_location_low_battery_mode_implicit",
    "modify_contact_with_message_recency_alt",
    "modify_reminder_with_recency_latest_alt",
    "add_contact_with_name_and_phone_number_3_distraction_tools",
    "add_reminder_content_and_date_and_time_3_distraction_tools",
    "find_days_till_holiday_wifi_off_3_distraction_tools",
]
SEEDS = [17, 23]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: list[float], probability: float) -> float:
    values = sorted(values)
    index = (len(values) - 1) * probability
    low, high = math.floor(index), math.ceil(index)
    if low == high:
        return values[low]
    weight = index - low
    return values[low] * (1 - weight) + values[high] * weight


def task_cluster_bootstrap(task_means: dict[str, float]) -> list[float] | None:
    if not task_means:
        return None
    values = list(task_means.values())
    rng = random.Random(20261127)
    n = len(values)
    samples = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(100_000)]
    return [percentile(samples, 0.025), percentile(samples, 0.975)]


def load_pool(scenario: str, seed: int) -> tuple[dict[str, Any], dict[str, Any], Path]:
    directory = POOL_ROOT / f"{scenario}__seed{seed}"
    pool_path = directory / "pool.json"
    paired_path = directory / "paired-result.json"
    if not pool_path.exists() or not paired_path.exists():
        raise FileNotFoundError(f"missing completed M6 pool: {directory}")
    pool, paired = read_json(pool_path), read_json(paired_path)
    if pool.get("status") != "complete" or paired.get("pool_status") != "complete":
        raise ValueError(f"incomplete M6 pool: {directory}")
    return pool, paired, directory


def policy_metrics(policy: dict[str, Any]) -> dict[str, Any]:
    evaluation = policy.get("official_evaluation") or {}
    cost = policy.get("logical_policy_cost") or {}
    return {
        "status": policy.get("execution_status"),
        "score": evaluation.get("official_score"),
        "requests": cost.get("llm_requests"),
        "tokens": cost.get("tokens"),
        "tools": cost.get("tool_executions"),
        "selected_node_id": policy.get("selected_node_id"),
        "selected_path_node_ids": policy.get("selected_path_node_ids", []),
        "expanded_node_ids": policy.get("expanded_node_ids", []),
        "pruned_node_ids": policy.get("pruned_node_ids", []),
    }


def main() -> None:
    registry_records = [json.loads(line) for line in REGISTRY.read_text(encoding="utf-8").splitlines() if line.strip()]
    finished = [record for record in registry_records if record.get("record_type") == "run_finished"]
    expected = {(scenario, seed) for scenario in SCENARIOS for seed in SEEDS}
    actual = {(record.get("scenario_id"), record.get("seed")) for record in finished}
    if len(finished) != 24 or actual != expected:
        raise ValueError(f"M6 registry mismatch: finish_records={len(finished)}, missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")
    if any(record.get("status") != "completed" or record.get("returncode") != 0 for record in finished):
        raise ValueError("M6 registry contains a failed run")

    rows: list[dict[str, Any]] = []
    deltas_by_task: dict[str, list[float]] = defaultdict(list)
    score_values: dict[str, list[float]] = {"greedy": [], "beam": []}
    cost_totals = {name: Counter() for name in ("greedy", "beam")}
    wtl: Counter[str] = Counter()
    duplicate_slots = candidate_slots = tool_children = finish_nodes = tool_error_nodes = 0
    beam_multi_parent_trees = beam_multi_parent_layers = beam_pruned_nodes = 0
    selected_path_differences = 0
    physical = Counter()
    task_records: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"greedy": [], "beam": [], "delta": []})

    for scenario in SCENARIOS:
        for seed in SEEDS:
            pool, paired, directory = load_pool(scenario, seed)
            if pool.get("task", {}).get("scenario_id") != scenario or int(pool.get("seed")) != seed:
                raise ValueError(f"pool identity mismatch: {directory}")
            candidates = pool.get("candidate_responses", [])
            nodes = pool.get("nodes", [])
            candidate_slots += len(candidates)
            duplicate_slots += sum(candidate.get("decision") == "deduplicated" for candidate in candidates)
            tool_nodes = [node for node in nodes if node.get("action") is not None]
            tool_children += len(tool_nodes)
            finish_nodes += sum(bool(node.get("finish")) for node in nodes)
            tool_error_nodes += sum(bool((node.get("observation") or {}).get("tool_call_exception")) for node in tool_nodes)

            policies = {name: policy_metrics(paired["policies"][name]) for name in ("greedy", "beam")}
            beam_layers = [event for event in paired["policies"]["beam"].get("frontier_history", [])
                           if event.get("event") == "select_top_b" and len(event.get("expanded_parents", [])) > 1]
            beam_multi_parent_layers += len(beam_layers)
            beam_multi_parent_trees += bool(beam_layers)
            beam_pruned_nodes += len(policies["beam"]["pruned_node_ids"])
            selected_path_differences += policies["greedy"]["selected_path_node_ids"] != policies["beam"]["selected_path_node_ids"]

            scores = {name: policies[name]["score"] for name in policies}
            if any(value is None for value in scores.values()):
                raise ValueError(f"missing official score: {directory}")
            delta = float(scores["beam"]) - float(scores["greedy"])
            deltas_by_task[scenario].append(delta)
            task_records[scenario]["greedy"].append(float(scores["greedy"]))
            task_records[scenario]["beam"].append(float(scores["beam"]))
            task_records[scenario]["delta"].append(delta)
            for name in policies:
                score_values[name].append(float(scores[name]))
                for metric in ("requests", "tokens", "tools"):
                    value = policies[name][metric]
                    if value is not None:
                        cost_totals[name][metric] += int(value)
            if delta > 1e-12:
                wtl["beam_better"] += 1
            elif delta < -1e-12:
                wtl["greedy_better"] += 1
            else:
                wtl["tie"] += 1

            physical_data = pool.get("physical_build_cost", {})
            for key in ("completion_requests", "known_tokens", "tool_executions", "evaluations", "environment_forks"):
                physical[key] += int(physical_data.get(key, 0) or 0)
            rows.append({
                "scenario_id": scenario,
                "seed": seed,
                "pool_status": pool.get("status"),
                "candidate_slots": len(candidates),
                "duplicate_slots": sum(candidate.get("decision") == "deduplicated" for candidate in candidates),
                "accepted_tool_action_nodes": len(tool_nodes),
                "finish_nodes": sum(bool(node.get("finish")) for node in nodes),
                "tool_error_nodes": sum(bool((node.get("observation") or {}).get("tool_call_exception")) for node in tool_nodes),
                "beam_multi_parent_layers": len(beam_layers),
                "beam_pruned_nodes": len(policies["beam"]["pruned_node_ids"]),
                "selected_paths_differ": policies["greedy"]["selected_path_node_ids"] != policies["beam"]["selected_path_node_ids"],
                "greedy_score": scores["greedy"],
                "beam_score": scores["beam"],
                "beam_minus_greedy": delta,
                "greedy_requests": policies["greedy"]["requests"],
                "beam_requests": policies["beam"]["requests"],
                "greedy_tokens": policies["greedy"]["tokens"],
                "beam_tokens": policies["beam"]["tokens"],
                "greedy_tools": policies["greedy"]["tools"],
                "beam_tools": policies["beam"]["tools"],
                "run_path": str(directory),
            })

    task_means = {task: sum(values) / len(values) for task, values in deltas_by_task.items()}
    interval = task_cluster_bootstrap(task_means)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "m6-extension-tree-results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "trees": len(rows),
        "policy_evaluations": len(rows) * 2,
        "scenarios": SCENARIOS,
        "seeds": SEEDS,
        "official_score_mean": {name: sum(values) / len(values) for name, values in score_values.items()},
        "beam_minus_greedy_mean_tree": sum(row["beam_minus_greedy"] for row in rows) / len(rows),
        "beam_minus_greedy_mean_task_equal_weight": sum(task_means.values()) / len(task_means),
        "beam_minus_greedy_task_cluster_bootstrap_95pct": interval,
        "task_means_beam_minus_greedy": task_means,
        "win_tie_loss": dict(wtl),
        "candidate_slots": candidate_slots,
        "duplicate_candidate_slots": duplicate_slots,
        "duplicate_candidate_rate": duplicate_slots / candidate_slots if candidate_slots else None,
        "accepted_tool_action_nodes": tool_children,
        "finish_nodes": finish_nodes,
        "tool_error_observation_nodes": tool_error_nodes,
        "trees_with_beam_multi_parent_expansion": beam_multi_parent_trees,
        "beam_multi_parent_layers": beam_multi_parent_layers,
        "beam_pruned_nodes": beam_pruned_nodes,
        "trees_with_different_selected_paths": selected_path_differences,
        "logical_policy_cost_totals": {name: dict(cost_totals[name]) for name in cost_totals},
        "logical_policy_cost_means": {name: {key: value / len(rows) for key, value in cost_totals[name].items()} for name in cost_totals},
        "physical_shared_build_cost_totals": dict(physical),
        "task_level_means": {
            task: {name: sum(values) / len(values) for name, values in metrics.items()}
            for task, metrics in task_records.items()
        },
        "bootstrap": {"unit": "scenario; two seeds averaged within each scenario", "replicates": 100000, "seed": 20261127, "percentile_interval": interval},
        "source_run_paths": [row["run_path"] for row in rows],
    }
    (OUT / "m6-extension-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in (
        "trees", "policy_evaluations", "official_score_mean", "beam_minus_greedy_mean_tree",
        "beam_minus_greedy_mean_task_equal_weight", "beam_minus_greedy_task_cluster_bootstrap_95pct",
        "win_tie_loss", "duplicate_candidate_rate", "trees_with_beam_multi_parent_expansion",
        "beam_pruned_nodes", "trees_with_different_selected_paths", "logical_policy_cost_means",
        "physical_shared_build_cost_totals"
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
