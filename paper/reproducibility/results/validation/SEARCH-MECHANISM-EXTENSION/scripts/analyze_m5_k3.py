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
POOL_ROOT = DATA / "m5-k3-pools"
EXP09_POOL_ROOT = Path(r"F:\CLASS\高级算法\results\validation\EXP-09\pools")
OUT = DATA / "m5-analysis"
SCENARIOS = [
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


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: list[float], probability: float) -> float:
    index = (len(values) - 1) * probability
    low, high = math.floor(index), math.ceil(index)
    if low == high:
        return values[low]
    weight = index - low
    return values[low] * (1 - weight) + values[high] * weight


def bootstrap_task_means(task_means: dict[str, float]) -> list[float]:
    values = list(task_means.values())
    rng = random.Random(20261123)
    n = len(values)
    samples = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(100_000)]
    samples.sort()
    return [percentile(samples, .025), percentile(samples, .975)]


def action_path(pool: dict[str, Any], policy_name: str) -> list[str]:
    node_map = {node["node_id"]: node for node in pool["nodes"]}
    path = pool["policies"][policy_name].get("selected_path_node_ids", [])
    actions = []
    for node_id in path:
        action = (node_map.get(node_id) or {}).get("action")
        if action is None:
            continue
        normalized = {
            "tool_name": action.get("tool_name"),
            "arguments": action.get("arguments") or {},
        }
        actions.append(json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return actions


def process_pool(pool_path: Path) -> dict[str, Any]:
    pool = read_json(pool_path)
    paired = read_json(pool_path.parent / "paired-result.json")
    candidates = pool["candidate_responses"]
    decisions = Counter(candidate.get("decision") for candidate in candidates)
    tool_slots = [candidate for candidate in candidates if (candidate.get("parsed") or {}).get("action")]
    finish_slots = [candidate for candidate in candidates if (candidate.get("parsed") or {}).get("finish")]
    tool_duplicates = [candidate for candidate in tool_slots if candidate.get("decision") == "deduplicated"]
    finish_duplicates = [candidate for candidate in finish_slots if candidate.get("decision") == "deduplicated"]
    nodes = pool["nodes"]
    tool_nodes = [node for node in nodes if node.get("action") is not None]
    tool_errors = [node for node in tool_nodes if (node.get("observation") or {}).get("tool_call_exception")]
    beam_history = paired["policies"]["beam"].get("frontier_history", [])
    multi_parent_layers = [
        event for event in beam_history
        if event.get("event") == "select_top_b" and len(event.get("expanded_parents", [])) > 1
    ]
    expanded = {
        "greedy": paired["policies"]["greedy"].get("expanded_node_ids", []),
        "beam": paired["policies"]["beam"].get("expanded_node_ids", []),
    }
    actions = {name: action_path(pool, name) for name in ("greedy", "beam")}
    policy_values = {}
    for name in ("greedy", "beam"):
        policy = paired["policies"][name]
        evaluation = policy.get("official_evaluation") or {}
        cost = policy.get("logical_policy_cost") or {}
        policy_values[name] = {
            "status": policy.get("execution_status"),
            "termination_reason": policy.get("termination_reason"),
            "score": evaluation.get("official_score"),
            "requests": cost.get("llm_requests"),
            "tokens": cost.get("tokens"),
            "tools": cost.get("tool_executions"),
            "selected_path_actions": len(actions[name]),
            "selected_node_id": policy.get("selected_node_id"),
            "expanded_node_ids": expanded[name],
            "pruned_node_ids": policy.get("pruned_node_ids", []),
        }
    return {
        "scenario_id": pool["task"]["scenario_id"],
        "seed": int(pool["seed"]),
        "pool_status": pool.get("status"),
        "paired_pool_status": paired.get("pool_status"),
        "candidate_slots": len(candidates),
        "decision_counts": dict(decisions),
        "tool_response_slots": len(tool_slots),
        "finish_response_slots": len(finish_slots),
        "tool_action_duplicates": len(tool_duplicates),
        "finish_duplicates": len(finish_duplicates),
        "accepted_tool_nodes": len(tool_nodes),
        "accepted_finish_nodes": sum(1 for node in nodes if node.get("finish")),
        "tool_error_nodes": len(tool_errors),
        "multi_parent_layers_beam": len(multi_parent_layers),
        "multi_parent_layer_depths_beam": [event.get("depth") for event in multi_parent_layers],
        "beam_expanded_parent_count": len(expanded["beam"]),
        "greedy_expanded_parent_count": len(expanded["greedy"]),
        "beam_pruned_node_count": len(paired["policies"]["beam"].get("pruned_node_ids", [])),
        "greedy_pruned_node_count": len(paired["policies"]["greedy"].get("pruned_node_ids", [])),
        "selected_paths_differ": actions["greedy"] != actions["beam"],
        "physical_cost": pool["physical_build_cost"],
        "policies": policy_values,
        "source_path": str(pool_path.parent),
    }


def k2_summary() -> dict[str, Any]:
    records = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            path = EXP09_POOL_ROOT / f"course12_{scenario}__seed{seed}" / "pool.json"
            if not path.exists():
                continue
            pool = read_json(path)
            paired = read_json(path.parent / "paired-result.json")
            node_count = Counter(node.get("status") for node in pool.get("nodes", []))
            records.append({
                "scenario_id": scenario,
                "seed": seed,
                "candidate_slots": len(pool.get("candidate_responses", [])),
                "duplicates": sum(1 for c in pool.get("candidate_responses", []) if c.get("decision") == "deduplicated"),
                "tool_action_child_nodes": sum(1 for node in pool.get("nodes", []) if node.get("action") is not None),
                "finish_nodes": sum(1 for node in pool.get("nodes", []) if node.get("finish")),
                "tool_error_nodes": sum(1 for node in pool.get("nodes", []) if node.get("action") is not None and (node.get("observation") or {}).get("tool_call_exception")),
                "beam_multi_parent_layers": sum(1 for e in paired["policies"]["beam"].get("frontier_history", []) if e.get("event") == "select_top_b" and len(e.get("expanded_parents", [])) > 1),
                "greedy_score": (paired["policies"]["greedy"].get("official_evaluation") or {}).get("official_score"),
                "beam_score": (paired["policies"]["beam"].get("official_evaluation") or {}).get("official_score"),
                "greedy_cost": paired["policies"]["greedy"].get("logical_policy_cost", {}),
                "beam_cost": paired["policies"]["beam"].get("logical_policy_cost", {}),
                "candidate_responses": pool.get("candidate_responses", []),
            })
    return {
        "trees": len(records),
        "candidate_slots": sum(item["candidate_slots"] for item in records),
        "duplicates": sum(item["duplicates"] for item in records),
        "duplicate_rate": sum(item["duplicates"] for item in records) / sum(item["candidate_slots"] for item in records) if records else None,
        "tool_action_child_nodes": sum(item["tool_action_child_nodes"] for item in records),
        "finish_nodes": sum(item["finish_nodes"] for item in records),
        "tool_error_nodes": sum(item["tool_error_nodes"] for item in records),
        "trees_with_beam_multi_parent_layer": sum(item["beam_multi_parent_layers"] > 0 for item in records),
        "records": records,
    }


def semantic_candidate_signature(candidate: dict[str, Any]) -> str:
    parsed = candidate.get("parsed") or {}
    if parsed.get("finish"):
        value = {"finish": True, "content": parsed.get("content", "")}
    else:
        action = parsed.get("action") or {}
        value = {"finish": False, "tool_name": action.get("name"), "arguments": action.get("arguments") or {}}
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pools = [process_pool(path) for path in sorted(POOL_ROOT.glob("*/pool.json"))]
    keys = {(item["scenario_id"], item["seed"]) for item in pools}
    expected = {(scenario, seed) for scenario in SCENARIOS for seed in SEEDS}
    if keys != expected:
        raise ValueError(f"k=3 matrix mismatch: missing={sorted(expected-keys)}, extra={sorted(keys-expected)}")
    if len(pools) != 48 or any(item["pool_status"] != "complete" or item["paired_pool_status"] != "complete" for item in pools):
        raise ValueError("all 48 pools and paired evaluations must be complete before final analysis")

    score_diffs: dict[tuple[str, int], float] = {}
    task_differences: dict[str, list[float]] = defaultdict(list)
    wtl = Counter()
    rows = []
    for item in pools:
        greedy = item["policies"]["greedy"]
        beam = item["policies"]["beam"]
        if greedy["status"] == "completed" and beam["status"] == "completed" and greedy["score"] is not None and beam["score"] is not None:
            difference = float(beam["score"] - greedy["score"])
            score_diffs[(item["scenario_id"], item["seed"])] = difference
            task_differences[item["scenario_id"]].append(difference)
            if difference > 1e-12:
                wtl["beam_better"] += 1
            elif difference < -1e-12:
                wtl["greedy_better"] += 1
            else:
                wtl["tie"] += 1
        rows.append({
            "scenario_id": item["scenario_id"],
            "seed": item["seed"],
            "pool_status": item["pool_status"],
            "candidate_slots": item["candidate_slots"],
            "tool_response_slots": item["tool_response_slots"],
            "finish_response_slots": item["finish_response_slots"],
            "duplicate_slots": item["decision_counts"].get("deduplicated", 0),
            "tool_action_duplicates": item["tool_action_duplicates"],
            "finish_duplicates": item["finish_duplicates"],
            "accepted_tool_action_child_nodes": item["accepted_tool_nodes"],
            "finish_nodes": item["accepted_finish_nodes"],
            "tool_error_nodes": item["tool_error_nodes"],
            "beam_multi_parent_layers": item["multi_parent_layers_beam"],
            "beam_expanded_parent_count": item["beam_expanded_parent_count"],
            "beam_pruned_node_count": item["beam_pruned_node_count"],
            "selected_paths_differ": item["selected_paths_differ"],
            "greedy_score": greedy["score"],
            "beam_score": beam["score"],
            "beam_minus_greedy": beam["score"] - greedy["score"] if greedy["score"] is not None and beam["score"] is not None else None,
            "greedy_logical_requests": greedy["requests"],
            "beam_logical_requests": beam["requests"],
            "greedy_logical_tokens": greedy["tokens"],
            "beam_logical_tokens": beam["tokens"],
            "greedy_logical_tools": greedy["tools"],
            "beam_logical_tools": beam["tools"],
            "physical_requests": item["physical_cost"].get("completion_requests"),
            "physical_tokens": item["physical_cost"].get("known_tokens"),
            "physical_tools": item["physical_cost"].get("tool_executions"),
            "source_path": item["source_path"],
        })
    with (OUT / "m5-k3-tree-results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    task_means = {task: mean(values) for task, values in task_differences.items()}
    task_means = {task: float(value) for task, value in task_means.items() if value is not None}
    duplicate_total = sum(item["decision_counts"].get("deduplicated", 0) for item in pools)
    candidate_total = sum(item["candidate_slots"] for item in pools)
    accepted_tool_total = sum(item["accepted_tool_nodes"] for item in pools)
    finish_total = sum(item["accepted_finish_nodes"] for item in pools)
    multi_parent_tree_count = sum(item["multi_parent_layers_beam"] > 0 for item in pools)
    multi_parent_layer_total = sum(item["multi_parent_layers_beam"] for item in pools)
    model_request_physical = sum(item["physical_cost"].get("completion_requests", 0) for item in pools)
    token_physical = sum(item["physical_cost"].get("known_tokens", 0) for item in pools)
    tool_physical = sum(item["physical_cost"].get("tool_executions", 0) for item in pools)
    evaluation_calls = sum(item["physical_cost"].get("evaluations", 0) for item in pools)

    policy_costs = {}
    for name in ("greedy", "beam"):
        values = [item["policies"][name] for item in pools]
        policy_costs[name] = {
            "n_policy_evaluations": len(values),
            "mean_logical_requests": mean([float(v["requests"] or 0) for v in values]),
            "sum_logical_requests": sum(int(v["requests"] or 0) for v in values),
            "mean_logical_tokens": mean([float(v["tokens"] or 0) for v in values]),
            "sum_logical_tokens": sum(int(v["tokens"] or 0) for v in values),
            "mean_logical_tool_executions": mean([float(v["tools"] or 0) for v in values]),
            "sum_logical_tool_executions": sum(int(v["tools"] or 0) for v in values),
            "mean_selected_path_tool_steps": mean([float(v["selected_path_actions"]) for v in values]),
        }

    delta_values = list(score_diffs.values())
    k2 = k2_summary()

    k2_by_cell = {(item["scenario_id"], item["seed"]): item for item in k2["records"]}
    k3_by_cell = {(item["scenario_id"], item["seed"]): item for item in pools}
    k_differences: dict[str, dict[tuple[str, int], float]] = {"greedy_k3_minus_k2": {}, "beam_k3_minus_k2": {}, "width_effect_interaction": {}}
    overlap_counts = Counter()
    overlap_by_depth: dict[int, Counter[str]] = defaultdict(Counter)
    slot2_decisions = Counter()
    for cell, k3_item in k3_by_cell.items():
        k2_item = k2_by_cell[cell]
        for strategy in ("greedy", "beam"):
            k3_score = k3_item["policies"][strategy]["score"]
            k2_score = k2_item[f"{strategy}_score"]
            if k3_score is not None and k2_score is not None:
                k_differences[f"{strategy}_k3_minus_k2"][cell] = float(k3_score - k2_score)
        if cell in k_differences["greedy_k3_minus_k2"] and cell in k_differences["beam_k3_minus_k2"]:
            k3_width = k3_item["policies"]["beam"]["score"] - k3_item["policies"]["greedy"]["score"]
            k2_width = k2_item["beam_score"] - k2_item["greedy_score"]
            k_differences["width_effect_interaction"][cell] = float(k3_width - k2_width)

        k3_pool = read_json(Path(k3_item["source_path"]) / "pool.json")
        k2_pool_path = EXP09_POOL_ROOT / f"course12_{cell[0]}__seed{cell[1]}" / "pool.json"
        k2_pool = read_json(k2_pool_path)
        k2_node_depth = {node["node_id"]: int(node.get("depth", -1)) for node in k2_pool.get("nodes", [])}
        k2_candidates = {(item.get("parent_id"), int(item.get("slot", -1))): item for item in k2_item["candidate_responses"] if int(item.get("slot", -1)) in (0, 1)}
        k3_candidates = {(item.get("parent_id"), int(item.get("slot", -1))): item for item in k3_pool.get("candidate_responses", []) if int(item.get("slot", -1)) in (0, 1)}
        for key in set(k2_candidates).intersection(k3_candidates):
            overlap_counts["common_parent_slots"] += 1
            depth = k2_node_depth.get(key[0], -1)
            if semantic_candidate_signature(k2_candidates[key]) == semantic_candidate_signature(k3_candidates[key]):
                overlap_counts["same_semantic_response"] += 1
                overlap_by_depth[depth]["same"] += 1
            else:
                overlap_counts["different_semantic_response"] += 1
                overlap_by_depth[depth]["different"] += 1
        for candidate in k3_pool.get("candidate_responses", []):
            if int(candidate.get("slot", -1)) == 2:
                slot2_decisions[candidate.get("decision", "missing")] += 1
                parsed = candidate.get("parsed") or {}
                if parsed.get("action"):
                    slot2_decisions["tool_action_slots"] += 1
                elif parsed.get("finish"):
                    slot2_decisions["finish_slots"] += 1
                if candidate.get("decision") == "accepted" and parsed.get("action"):
                    slot2_decisions["accepted_tool_action_slots"] += 1
                elif candidate.get("decision") == "accepted" and parsed.get("finish"):
                    slot2_decisions["accepted_finish_slots"] += 1
    summary = {
        "experiment": "M5 k=3 shared candidate/state/value tree; ToT BFS widths 1 and 2",
        "matrix": {"scenario_count": len(SCENARIOS), "seeds": SEEDS, "trees_planned": 48, "trees_complete": len(pools), "policy_evaluations": 2 * len(pools), "unique_cells": len(keys)},
        "protocol": {
            "tool_sandbox_commit": "c8571d7854316d2e1c5f288e59fe1e34e53f6dd1",
            "model_alias": "route-a1-qwen3-vl-8b",
            "temperature": 0.7,
            "candidate_slots_per_expanded_parent": 3,
            "beam_widths": [1, 2],
            "max_depth": 4,
            "budget_per_policy": {"tokens": 64000, "llm_requests": 48, "tool_executions": 32},
            "official_task_success_field": "null; official similarity retained as continuous outcome",
        },
        "candidate_and_branch_summary": {
            "candidate_slots_total": candidate_total,
            "deduplicated_slots_total": duplicate_total,
            "deduplicated_slot_rate": duplicate_total / candidate_total,
            "tool_action_response_slots": sum(item["tool_response_slots"] for item in pools),
            "finish_response_slots": sum(item["finish_response_slots"] for item in pools),
            "deduplicated_tool_action_slots": sum(item["tool_action_duplicates"] for item in pools),
            "deduplicated_finish_slots": sum(item["finish_duplicates"] for item in pools),
            "accepted_tool_action_child_nodes": accepted_tool_total,
            "accepted_finish_nodes": finish_total,
            "tool_error_observation_nodes": sum(item["tool_error_nodes"] for item in pools),
            "trees_with_beam_multi_parent_expansion": multi_parent_tree_count,
            "beam_multi_parent_expansion_layers": multi_parent_layer_total,
            "mean_distinct_beam_expanded_parents": mean([float(item["beam_expanded_parent_count"]) for item in pools]),
            "beam_pruned_nodes_total": sum(item["beam_pruned_node_count"] for item in pools),
            "trees_where_selected_paths_differ": sum(item["selected_paths_differ"] for item in pools),
            "k2_exp09_comparison": {key: value for key, value in k2.items() if key != "records"},
            "k2_exp09_per_tree_comparison": [
                {key: value for key, value in item.items() if key not in ("candidate_responses", "greedy_cost", "beam_cost")}
                for item in k2["records"]
            ],
            "k3_slot2_response_summary": dict(slot2_decisions),
            "k2_k3_common_parent_slot_overlap": dict(overlap_counts),
            "k2_k3_common_parent_slot_overlap_by_depth": {str(depth): dict(counts) for depth, counts in sorted(overlap_by_depth.items())},
            "comparison_note": "k=3 adds one generation slot per expanded parent. The paired k=3 versus k=2 score comparison uses the same task/Seed cells but separately generated trees. The semantic response overlap for common parent slots 0 and 1 is reported above; it measures realized overlap, not an assumption of identical candidate pools.",
        },
        "scores": {
            "greedy_mean_official_similarity": mean([float(item["policies"]["greedy"]["score"]) for item in pools]),
            "beam_mean_official_similarity": mean([float(item["policies"]["beam"]["score"]) for item in pools]),
            "beam_minus_greedy_mean_paired_difference": mean(delta_values),
            "beam_minus_greedy_median_paired_difference": percentile(sorted(delta_values), 0.5),
            "paired_trees": len(delta_values),
            "beam_greedy_win_tie_loss": dict(wtl),
            "task_means_of_four_seed_differences": task_means,
            "task_cluster_bootstrap_95_ci": bootstrap_task_means(task_means),
            "bootstrap": {"unit": "12 scenario families; each resampled family retains all four seeds", "draws": 100000, "prng_seed": 20261123, "percentile_interpolation": "linear"},
        },
        "k2_to_k3_matched_cell_comparison": {
            name: {
                "n_cells": len(values),
                "mean_paired_difference": mean(list(values.values())),
                "mean_of_task_seed_means": mean([mean([v for (task, seed), v in values.items() if task == scenario]) for scenario in SCENARIOS if any(task == scenario for task, _ in values)]),
                "task_means": {scenario: mean([value for (task, seed), value in values.items() if task == scenario]) for scenario in SCENARIOS if any(task == scenario for task, _ in values)},
                "task_cluster_bootstrap_95_ci": bootstrap_task_means({scenario: float(mean([value for (task, seed), value in values.items() if task == scenario])) for scenario in SCENARIOS if any(task == scenario for task, _ in values)}),
            }
            for name, values in k_differences.items()
        },
        "logical_policy_costs": policy_costs,
        "physical_build_cost": {
            "completion_requests": model_request_physical,
            "known_tokens": token_physical,
            "tool_executions": tool_physical,
            "official_evaluation_calls": evaluation_calls,
            "preflight_requests": sum(item["physical_cost"].get("preflight_requests", 0) for item in pools),
            "unknown_token_requests": sum(item["physical_cost"].get("unknown_token_requests", 0) for item in pools),
        },
        "all_tree_rows": rows,
        "data_sources": {
            "k3_pools": str(POOL_ROOT),
            "k2_exp09_pools": str(EXP09_POOL_ROOT),
            "tree_csv": str(OUT / "m5-k3-tree-results.csv"),
        },
    }
    (OUT / "m5-k3-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidate_and_branch_summary": summary["candidate_and_branch_summary"],
        "scores": {k: v for k, v in summary["scores"].items() if k not in ("task_means_of_four_seed_differences", "bootstrap")},
        "ci": summary["scores"]["task_cluster_bootstrap_95_ci"],
        "logical_policy_costs": policy_costs,
        "physical_build_cost": summary["physical_build_cost"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
