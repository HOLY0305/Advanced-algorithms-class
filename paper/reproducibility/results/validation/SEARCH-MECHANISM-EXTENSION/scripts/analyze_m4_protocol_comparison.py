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
M4_ROOT = DATA / "m4-independent-runs"
SHARED_ROOT = Path(r"F:\CLASS\高级算法\results\validation\EXP-09\pools")
OUT = DATA / "m4-analysis"
EXPECTED_SCENARIOS = [
    "get_wifi",
    "add_contact_with_name_and_phone_number",
    "send_message_with_contact_content_cellular_off",
    "turn_on_cellular_low_battery_mode",
    "turn_on_wifi_low_battery_mode",
    "turn_on_location_low_battery_mode",
    "add_reminder_content_and_date_and_time",
    "remove_contact_by_phone",
    "update_contact_relationship_with_relationship",
    "modify_contact_with_message_recency",
    "search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled",
    "remove_reminder_with_recency_latest_alt_3_distraction_tools",
]
SEEDS = [17, 23, 31, 47]
ALGORITHMS = ["greedy", "beam"]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def action_signature(run_dir: Path, result: dict[str, Any]) -> list[str]:
    node_actions: dict[str, dict[str, Any] | None] = {}
    trajectory = run_dir / "trajectory.jsonl"
    for line in trajectory.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("event_type") == "node_created":
            payload = event.get("payload") or {}
            action = payload.get("action")
            if action:
                action = {
                    "tool_name": action.get("tool_name"),
                    "arguments": action.get("arguments") or {},
                }
            node_actions[event["node_id"]] = action
    return [
        json.dumps(node_actions.get(node_id), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        for node_id in result.get("selected_path", [])
        if node_actions.get(node_id) is not None
    ]


def read_independent() -> tuple[dict[tuple[str, int, str], dict[str, Any]], dict[str, Any]]:
    manifests = []
    for path in (M4_ROOT / "batches").glob("*/manifest.json"):
        manifest = load_json(path)
        if manifest.get("planned_item_count") in (2, 88, 6):
            manifests.append((path, manifest))
    found: dict[tuple[str, int, str], dict[str, Any]] = {}
    manifest_summary = []
    for path, manifest in manifests:
        status_counts = Counter(item.get("status") for item in manifest.get("items", []))
        manifest_summary.append({
            "batch_id": manifest.get("batch_id"),
            "planned_item_count": manifest.get("planned_item_count"),
            "status": manifest.get("status"),
            "item_status_counts": dict(status_counts),
            "manifest": str(path.relative_to(ROOT)),
        })
        for item in manifest.get("items", []):
            key = (item["task_id"], int(item["seed"]), item["algorithm"])
            if key in found:
                raise ValueError(f"duplicate independent matrix cell: {key}")
            run_id = item.get("run_id")
            if not run_id:
                found[key] = {"status": item.get("status"), "item": item}
                continue
            run_dir = M4_ROOT / "runs" / run_id
            result_path = run_dir / "result.json"
            if not result_path.exists():
                found[key] = {"status": "missing_result", "item": item, "run_dir": run_dir}
                continue
            result = load_json(result_path)
            metadata = load_json(run_dir / "metadata.json")
            found[key] = {
                "status": item.get("status"),
                "item": item,
                "run_id": run_id,
                "run_dir": run_dir,
                "result": result,
                "metadata": metadata,
                "score": result.get("native_score"),
                "execution_status": result.get("execution_status"),
                "termination_reason": result.get("termination_reason"),
                "metrics": result.get("metrics", {}),
                "search_metrics": result.get("search_metrics", {}),
                "path": action_signature(run_dir, result) if result_path.exists() else [],
            }
    return found, {"batches": manifest_summary, "matrix_cells": len(found)}


def read_shared() -> dict[tuple[str, int, str], dict[str, Any]]:
    found: dict[tuple[str, int, str], dict[str, Any]] = {}
    for scenario in EXPECTED_SCENARIOS:
        for seed in SEEDS:
            path = SHARED_ROOT / f"course12_{scenario}__seed{seed}" / "paired-result.json"
            if not path.exists():
                continue
            pair = load_json(path)
            for algorithm in ALGORITHMS:
                policy = pair["policies"][algorithm]
                score = (policy.get("official_evaluation") or {}).get("official_score")
                cost = policy.get("logical_policy_cost") or {}
                found[(scenario, seed, algorithm)] = {
                    "status": policy.get("execution_status"),
                    "execution_status": policy.get("execution_status"),
                    "score": score,
                    "termination_reason": policy.get("termination_reason"),
                    "metrics": {
                        "llm_requests": cost.get("llm_requests"),
                        "tool_executions": cost.get("tool_executions"),
                        "tokens": {"total": cost.get("tokens"), "unknown_requests": cost.get("unknown_token_requests")},
                    },
                    "path": policy.get("selected_path_node_ids", []),
                    "pool_path": path,
                }
    return found


def valid_score(item: dict[str, Any] | None) -> bool:
    return bool(item and item.get("execution_status") == "completed" and isinstance(item.get("score"), (int, float)) and math.isfinite(item["score"]))


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(sorted_values: list[float], fraction: float) -> float:
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def task_bootstrap(task_means: dict[str, float], *, seed: int = 20261127, draws: int = 20000) -> list[float] | None:
    values = list(task_means.values())
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    samples = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws)]
    samples.sort()
    return [percentile(samples, 0.025), percentile(samples, 0.975)]


def paired_stats(differences: dict[tuple[str, int], float]) -> dict[str, Any]:
    by_task: dict[str, list[float]] = defaultdict(list)
    wtl = Counter()
    for (scenario, _seed), difference in differences.items():
        by_task[scenario].append(difference)
        if difference > 1e-12:
            wtl["beam_better"] += 1
        elif difference < -1e-12:
            wtl["greedy_better"] += 1
        else:
            wtl["tie"] += 1
    task_means = {task: mean(values) for task, values in by_task.items()}
    task_means = {task: value for task, value in task_means.items() if value is not None}
    values = list(differences.values())
    return {
        "n_pairs": len(values),
        "tasks": len(task_means),
        "mean_pair_difference": mean(values),
        "mean_of_task_seed_means": mean(list(task_means.values())),
        "task_means": task_means,
        "task_cluster_bootstrap_95_ci": task_bootstrap(task_means),
        "win_tie_loss": dict(wtl),
    }


def cost_stats(records: dict[tuple[str, int, str], dict[str, Any]], algorithm: str) -> dict[str, Any]:
    selected = [
        value for (scenario, seed, algo), value in records.items()
        if algo == algorithm and value.get("metrics")
    ]
    def metric_list(name: str) -> list[float]:
        result = []
        for item in selected:
            value = item.get("metrics", {}).get(name)
            if name == "tokens" and isinstance(value, dict):
                value = value.get("total")
            if isinstance(value, (int, float)):
                result.append(float(value))
        return result
    return {
        "n_runs_with_cost_record": len(selected),
        "n_scored_runs": sum(1 for item in selected if valid_score(item)),
        "mean_llm_requests": mean(metric_list("llm_requests")),
        "mean_total_tokens": mean(metric_list("tokens")),
        "mean_tool_executions": mean(metric_list("tool_executions")),
        "sum_llm_requests": sum(metric_list("llm_requests")),
        "sum_total_tokens": sum(metric_list("tokens")),
        "sum_tool_executions": sum(metric_list("tool_executions")),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    independent, manifest_info = read_independent()
    shared = read_shared()
    expected = {(scenario, seed, algo) for scenario in EXPECTED_SCENARIOS for seed in SEEDS for algo in ALGORITHMS}
    if set(independent) != expected:
        raise ValueError(f"independent matrix mismatch: missing={sorted(expected-set(independent))}; extra={sorted(set(independent)-expected)}")
    if set(shared) != expected:
        raise ValueError(f"shared matrix mismatch: missing={sorted(expected-set(shared))}; extra={sorted(set(shared)-expected)}")

    rows: list[dict[str, Any]] = []
    for protocol, records in (("independent", independent), ("shared", shared)):
        for (scenario, seed, algorithm), item in sorted(records.items()):
            rows.append({
                "protocol": protocol,
                "scenario_id": scenario,
                "seed": seed,
                "algorithm": algorithm,
                "status": item.get("status"),
                "execution_status": item.get("execution_status", item.get("status")),
                "termination_reason": item.get("termination_reason"),
                "score": item.get("score"),
                "run_id": item.get("run_id"),
                "run_path": str(item.get("run_dir", "")),
                "llm_requests": item.get("metrics", {}).get("llm_requests"),
                "tokens": (item.get("metrics", {}).get("tokens") or {}).get("total"),
                "tool_executions": item.get("metrics", {}).get("tool_executions"),
                "candidate_slots": item.get("search_metrics", {}).get("candidate_slots_generated"),
                "unique_candidate_nodes": item.get("search_metrics", {}).get("candidate_nodes_created"),
                "duplicate_candidates": item.get("search_metrics", {}).get("candidate_duplicates"),
                "selected_action_sequence": json.dumps(item.get("path", []), ensure_ascii=False),
            })
    with (OUT / "m4-cell-results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    diffs: dict[str, dict[tuple[str, int], float]] = {"independent": {}, "shared": {}, "protocol_interaction": {}}
    path_diff = {"independent": 0, "shared": 0}
    matched_path_n = {"independent": 0, "shared": 0}
    for scenario in EXPECTED_SCENARIOS:
        for seed in SEEDS:
            ig, ib = independent.get((scenario, seed, "greedy")), independent.get((scenario, seed, "beam"))
            sg, sb = shared.get((scenario, seed, "greedy")), shared.get((scenario, seed, "beam"))
            if valid_score(ig) and valid_score(ib):
                diffs["independent"][(scenario, seed)] = float(ib["score"] - ig["score"])
                matched_path_n["independent"] += 1
                path_diff["independent"] += ig.get("path") != ib.get("path")
            if valid_score(sg) and valid_score(sb):
                diffs["shared"][(scenario, seed)] = float(sb["score"] - sg["score"])
                matched_path_n["shared"] += 1
                path_diff["shared"] += sg.get("path") != sb.get("path")
            if valid_score(ig) and valid_score(ib) and valid_score(sg) and valid_score(sb):
                diffs["protocol_interaction"][(scenario, seed)] = diffs["independent"][(scenario, seed)] - diffs["shared"][(scenario, seed)]

    errors = []
    status_counts = Counter()
    execution_counts = Counter()
    for key, item in independent.items():
        status_counts[str(item.get("status"))] += 1
        execution_counts[str(item.get("execution_status", item.get("status")))] += 1
        if item.get("status") != "completed" or not valid_score(item):
            errors.append({
                "scenario_id": key[0], "seed": key[1], "algorithm": key[2],
                "batch_status": item.get("status"), "run_id": item.get("run_id"),
                "execution_status": item.get("execution_status"),
                "termination_reason": item.get("termination_reason"),
                "error": item.get("result", {}).get("error") if item.get("result") else item.get("item", {}).get("error_type"),
                "error_phase": item.get("item", {}).get("error_phase"),
            })

    summary = {
        "design": {
            "scenarios": EXPECTED_SCENARIOS,
            "seeds": SEEDS,
            "expected_cells_per_protocol": len(expected),
            "independent_protocol": "independent candidate generation and independent workflow per strategy",
            "shared_protocol": "same EXP-09 stored candidate/state/value pool, separate width-1/width-2 policy records",
            "model_alias": "route-a1-qwen3-vl-8b",
            "temperature": 0.7,
            "branch_factor": 2,
            "widths": [1, 2],
            "max_depth": 4,
            "budget": {"tokens": 64000, "llm_requests": 48, "tool_executions": 32},
            "scenario_seed": 0,
        },
        "independent_matrix": manifest_info,
        "independent_item_status_counts": dict(status_counts),
        "independent_execution_status_counts": dict(execution_counts),
        "independent_unscored_or_failed_cells": errors,
        "scored_run_means_and_costs": {
            protocol: {
                algorithm: {
                    "mean_score": mean([float(value["score"]) for (scenario, seed, algo), value in records.items() if algo == algorithm and valid_score(value)]),
                    **cost_stats(records, algorithm),
                }
                for algorithm in ALGORITHMS
            }
            for protocol, records in (("independent", independent), ("shared", shared))
        },
        "width_effects_beam_minus_greedy": {
            protocol: paired_stats(values) for protocol, values in diffs.items()
        },
        "within_protocol_selected_action_path_difference": {
            protocol: {"different_paths": path_diff[protocol], "matched_pairs": matched_path_n[protocol]}
            for protocol in ("independent", "shared")
        },
        "candidate_generation_independent": {
            algorithm: {
                "runs_with_metrics": sum(1 for (scenario, seed, algo), value in independent.items() if algo == algorithm and value.get("search_metrics")),
                "candidate_slots_total": sum(int(value.get("search_metrics", {}).get("candidate_slots_generated", 0) or 0) for (scenario, seed, algo), value in independent.items() if algo == algorithm and value.get("search_metrics")),
                "unique_candidate_nodes_total": sum(int(value.get("search_metrics", {}).get("candidate_nodes_created", 0) or 0) for (scenario, seed, algo), value in independent.items() if algo == algorithm and value.get("search_metrics")),
                "duplicate_candidates_total": sum(int(value.get("search_metrics", {}).get("candidate_duplicates", 0) or 0) for (scenario, seed, algo), value in independent.items() if algo == algorithm and value.get("search_metrics")),
            }
            for algorithm in ALGORITHMS
        },
        "bootstrap": {"unit": "scenario/task family; average available seed-level paired differences within task first", "resamples": 20000, "prng_seed": 20261127, "interval": "percentile 95%; linear interpolation"},
        "interpretation_boundary": "Independent versus stored shared-pool results compare complete protocols. Base seeds match, but independent workflow and shared-pool generation use different request-seed derivations and differ in candidate sampling; this is not a one-factor causal estimate of sharing alone.",
    }
    (OUT / "m4-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "independent_status_counts": summary["independent_item_status_counts"],
        "errors": errors,
        "means_costs": summary["scored_run_means_and_costs"],
        "effects": {key: {k: v for k, v in value.items() if k != "task_means"} for key, value in summary["width_effects_beam_minus_greedy"].items()},
        "path_differences": summary["within_protocol_selected_action_path_difference"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
