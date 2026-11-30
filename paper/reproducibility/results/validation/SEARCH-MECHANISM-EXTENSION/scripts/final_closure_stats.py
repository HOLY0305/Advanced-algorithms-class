from __future__ import annotations

import csv
import importlib.util
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(r"F:\CLASS\高级算法\results\validation\SEARCH-MECHANISM-EXTENSION")
DATA = ROOT / "data"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_bootstrap():
    source = ROOT / "scripts" / "analyze_m2_m3.py"
    spec = importlib.util.spec_from_file_location("analyze_m2_m3", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load bootstrap implementation: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.bootstrap_task_ci


def main() -> None:
    rule_rows = read_csv(DATA / "m3-selection-rule-ablation.csv")
    bootstrap_task_ci = load_bootstrap()
    by_pool_policy_rule = {
        (row["pool_id"], row["policy"], row["rule"]): row for row in rule_rows
    }
    paired_pool_ids = {
        pool_id
        for pool_id, policy, rule in by_pool_policy_rule
        if policy == "greedy" and rule == "Original"
    } & {
        pool_id
        for pool_id, policy, rule in by_pool_policy_rule
        if policy == "beam" and rule == "Original"
    }
    rules = ["Reverse", "Random_exact_expectation", "Evidence_aware", "Tie_Oracle", "Full_Oracle"]
    effects: list[dict[str, Any]] = []
    for policy in ("greedy", "beam"):
        for rule in rules:
            paired: list[dict[str, Any]] = []
            for (pool_id, row_policy, row_rule), row in by_pool_policy_rule.items():
                if pool_id not in paired_pool_ids or row_policy != policy or row_rule != rule:
                    continue
                original = by_pool_policy_rule.get((pool_id, policy, "Original"))
                if original is None or not row["score"] or not original["score"]:
                    continue
                paired.append({
                    "pool_id": pool_id,
                    "scenario_id": row["pool_id"].removeprefix("course12_").rsplit("__seed", 1)[0],
                    "seed": int(row["seed"]),
                    "score": float(row["score"]),
                    "original_score": float(original["score"]),
                    "delta": float(row["score"]) - float(original["score"]),
                    "node_changed": row["selected_node_changed"].lower() == "true",
                    "score_changed": row["score_changed"].lower() == "true",
                    "selected_node_id": row["selected_node_id"],
                    "offline_only": row["offline_only"].lower() == "true",
                })
            if not paired:
                raise ValueError(f"no paired rows for {policy}/{rule}")
            mean_delta = statistics.mean(row["delta"] for row in paired)
            ci_low, ci_high, task_count = bootstrap_task_ci(paired, lambda row: row["delta"])
            random_outcome_expectation = {
                "random_expected_improved_outcomes": None,
                "random_expected_equal_outcomes": None,
                "random_expected_worsened_outcomes": None,
            }
            if policy == "beam" and rule == "Random_exact_expectation":
                outcome_counts = [0.0, 0.0, 0.0]
                for row in paired:
                    source = by_pool_policy_rule[(row["pool_id"], policy, rule)]
                    tie_scores = [float(value) for value in json.loads(source["top_h_scores"])]
                    original_score = float(row["original_score"])
                    denominator = len(tie_scores)
                    if denominator == 0:
                        raise ValueError(f"empty highest-h tie for {row['pool_id']}")
                    outcome_counts[0] += sum(score > original_score + 1e-12 for score in tie_scores) / denominator
                    outcome_counts[1] += sum(abs(score - original_score) <= 1e-12 for score in tie_scores) / denominator
                    outcome_counts[2] += sum(score < original_score - 1e-12 for score in tie_scores) / denominator
                random_outcome_expectation = {
                    "random_expected_improved_outcomes": outcome_counts[0],
                    "random_expected_equal_outcomes": outcome_counts[1],
                    "random_expected_worsened_outcomes": outcome_counts[2],
                }
            effects.append({
                "policy": policy,
                "rule": rule,
                "n_trees": len(paired),
                "n_tasks": task_count,
                "mean_rule_score": statistics.mean(row["score"] for row in paired),
                "mean_paired_delta_vs_original": mean_delta,
                "ci95_low_task_bootstrap": ci_low,
                "ci95_high_task_bootstrap": ci_high,
                "improved_trees": sum(row["delta"] > 1e-12 for row in paired),
                "equal_trees": sum(abs(row["delta"]) <= 1e-12 for row in paired),
                "worsened_trees": sum(row["delta"] < -1e-12 for row in paired),
                **random_outcome_expectation,
                "nodes_changed": None if rule == "Random_exact_expectation" else sum(row["node_changed"] for row in paired),
                "score_changed_trees": sum(row["score_changed"] for row in paired),
                "additional_online_model_requests": 0,
                "additional_online_tool_executions": 0,
                "offline_only": all(row["offline_only"] for row in paired),
                "bootstrap_seed": 20261127,
                "bootstrap_replicates": 10000,
            })

    write_csv(DATA / "final-closure-rule-effects.csv", effects)

    m2_jsonl = DATA / "m2-full-leaf-evaluation-semantic" / "candidate-evaluations.jsonl"
    m2 = [json.loads(line) for line in m2_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    offline_replay_actions = sum(int(row.get("replayed_tool_actions", 0)) for row in m2)
    summary: dict[str, Any] = {
        "rule_effects": effects,
        "m2_offline_replay": {
            "target_node_records": len(m2),
            "replayed_original_tool_actions_across_target_replays": offline_replay_actions,
            "new_agent_model_calls": 0,
            "additional_official_evaluation_calls": sum(row.get("evaluation") is not None for row in m2),
        },
    }
    regret_rows = read_csv(DATA / "m2-full-leaf-evaluation-semantic" / "policy-regret.csv")
    positive_beam = [
        row for row in regret_rows
        if row["policy"] == "beam" and row["final_set_complete"].lower() == "true"
        and row["selection_regret"] and float(row["selection_regret"]) > 1e-12
    ]
    task_loss = defaultdict(float)
    for row in positive_beam:
        task_loss[row["scenario_id"]] += float(row["selection_regret"])
    total_beam_loss = sum(
        float(row["selection_regret"]) for row in regret_rows
        if row["policy"] == "beam" and row["final_set_complete"].lower() == "true" and row["selection_regret"]
    )
    contact_loss = task_loss.get("remove_contact_by_phone", 0.0)
    non_contact_rows = [
        row for row in regret_rows
        if row["policy"] == "beam" and row["final_set_complete"].lower() == "true"
        and row["scenario_id"] != "remove_contact_by_phone" and row["selection_regret"]
    ]
    summary["m2_beam_regret_concentration"] = {
        "complete_policy_tree_count": sum(row["policy"] == "beam" and row["final_set_complete"].lower() == "true" for row in regret_rows),
        "positive_regret_tree_count": len(positive_beam),
        "positive_regret_task_count": len(task_loss),
        "mean_positive_regret_trees": statistics.mean(float(row["selection_regret"]) for row in positive_beam) if positive_beam else None,
        "total_regret_across_complete_beam_trees": total_beam_loss,
        "contact_task_total_regret": contact_loss,
        "contact_share_of_total_regret": contact_loss / total_beam_loss if total_beam_loss else None,
        "complete_trees_excluding_contact_task": len(non_contact_rows),
        "mean_regret_excluding_contact_task": statistics.mean(float(row["selection_regret"]) for row in non_contact_rows) if non_contact_rows else None,
        "positive_regret_by_task": dict(task_loss),
        "positive_regret_cases": [
            {"scenario_id": row["scenario_id"], "seed": int(row["seed"]), "selection_regret": float(row["selection_regret"])}
            for row in positive_beam
        ],
    }

    case_path = DATA / "m2-m3-analysis-summary.json"
    if case_path.exists():
        m2m3 = json.loads(case_path.read_text(encoding="utf-8"))
        summary["m2_m3_frozen_metrics"] = m2m3

    k3_dir = DATA / "m5-k3-full-leaf-replay"
    k3_summary = k3_dir / "summary.json"
    if k3_summary.exists():
        summary["k3_full_leaf"] = json.loads(k3_summary.read_text(encoding="utf-8"))
    (DATA / "final-closure-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"rule_effects": effects, "m2_offline_replay": summary["m2_offline_replay"], "k3_full_leaf_present": k3_summary.exists()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
