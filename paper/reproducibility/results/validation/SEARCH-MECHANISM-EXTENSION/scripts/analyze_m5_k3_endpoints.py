from __future__ import annotations

import csv
import importlib.util
import json
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(r"F:\CLASS\高级算法\results\validation\SEARCH-MECHANISM-EXTENSION")
DATA = ROOT / "data"
K2 = Path(r"F:\CLASS\高级算法\results\validation\EXP-09\pools")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_bootstrap():
    source = ROOT / "scripts" / "analyze_m2_m3.py"
    spec = importlib.util.spec_from_file_location("analyze_m2_m3", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load task-bootstrap implementation: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.bootstrap_task_ci


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty analysis: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric_row(pool: dict[str, Any], config: str) -> dict[str, Any] | None:
    if config == "k3":
        if not pool["all_target_scores_complete"]:
            return None
        strategies = pool["policy_results"]
        policy_oracle = {key: strategies[key]["policy_oracle_similarity"] for key in ("greedy", "beam")}
        actual = {key: strategies[key]["actual_similarity"] for key in ("greedy", "beam")}
        access = {
            key: pool["pool_oracle_similarity"] - policy_oracle[key]
            for key in ("greedy", "beam")
        }
        regret = {key: strategies[key]["selection_regret"] for key in ("greedy", "beam")}
        ranking = {key: strategies[key]["ranking_regret"] for key in ("greedy", "beam")}
        tie = {key: strategies[key]["tie_regret"] for key in ("greedy", "beam")}
        pool_oracle = pool["pool_oracle_similarity"]
        complete_ids = {key: strategies[key]["final_set_complete"] for key in ("greedy", "beam")}
    else:
        if not pool["all_target_scores_complete"]:
            return None
        strategies = pool["policy_candidates"]
        policy_oracle = {key: strategies[key]["policy_oracle_similarity"] for key in ("greedy", "beam")}
        actual = {key: strategies[key]["actual_similarity"] for key in ("greedy", "beam")}
        access = {key: pool["pool_oracle_similarity"] - policy_oracle[key] for key in ("greedy", "beam")}
        regret = {key: strategies[key]["selection_regret"] for key in ("greedy", "beam")}
        ranking = {key: strategies[key]["ranking_regret"] for key in ("greedy", "beam")}
        tie = {key: strategies[key]["tie_regret"] for key in ("greedy", "beam")}
        pool_oracle = pool["pool_oracle_similarity"]
        complete_ids = {key: strategies[key]["final_set_complete"] for key in ("greedy", "beam")}
    if not all(complete_ids.values()) or any(v is None for v in [*policy_oracle.values(), pool_oracle, *actual.values(), *regret.values(), *ranking.values(), *tie.values()]):
        return None
    row: dict[str, Any] = {
        "scenario_id": pool["scenario_id"],
        "seed": int(pool["seed"]),
        "pool_id": pool["pool_id"],
        "config": config,
        "pool_oracle": float(pool_oracle),
    }
    for policy in ("greedy", "beam"):
        row[f"{policy}_actual"] = float(actual[policy])
        row[f"{policy}_policy_oracle"] = float(policy_oracle[policy])
        row[f"{policy}_access_gap"] = float(access[policy])
        row[f"{policy}_selection_regret"] = float(regret[policy])
        row[f"{policy}_ranking_regret"] = float(ranking[policy])
        row[f"{policy}_tie_regret"] = float(tie[policy])
        row[f"{policy}_total_regret"] = float(pool_oracle) - float(actual[policy])
        if abs(row[f"{policy}_selection_regret"] - row[f"{policy}_ranking_regret"] - row[f"{policy}_tie_regret"]) > 1e-9:
            raise AssertionError(f"selection identity failed for {pool['pool_id']} {policy}")
        if abs(row[f"{policy}_total_regret"] - row[f"{policy}_access_gap"] - row[f"{policy}_selection_regret"]) > 1e-9:
            raise AssertionError(f"total regret identity failed for {pool['pool_id']} {policy}")
        if not (pool_oracle + 1e-9 >= policy_oracle[policy] >= actual[policy] - 1e-9):
            raise AssertionError(f"score ordering failed for {pool['pool_id']} {policy}")
    row["actual_beam_minus_greedy"] = row["beam_actual"] - row["greedy_actual"]
    row["oracle_beam_minus_greedy"] = row["beam_policy_oracle"] - row["greedy_policy_oracle"]
    return row


def aggregate(rows: list[dict[str, Any]], bootstrap_task_ci) -> dict[str, Any]:
    result: dict[str, Any] = {"n_trees": len(rows), "n_tasks": len({row["scenario_id"] for row in rows})}
    fields = [
        "greedy_actual", "beam_actual", "actual_beam_minus_greedy",
        "greedy_policy_oracle", "beam_policy_oracle", "pool_oracle",
        "greedy_access_gap", "beam_access_gap",
        "greedy_selection_regret", "beam_selection_regret",
        "greedy_ranking_regret", "beam_ranking_regret",
        "greedy_tie_regret", "beam_tie_regret",
        "greedy_total_regret", "beam_total_regret", "oracle_beam_minus_greedy",
    ]
    for field in fields:
        result[f"mean_{field}"] = statistics.mean(float(row[field]) for row in rows)
    for field in ("actual_beam_minus_greedy", "oracle_beam_minus_greedy", "beam_selection_regret", "beam_tie_regret"):
        low, high, tasks = bootstrap_task_ci(rows, lambda row, key=field: row[key])
        result[f"{field}_task_bootstrap_95ci"] = [low, high]
        result[f"{field}_bootstrap_tasks"] = tasks
    result["beam_positive_selection_regret_trees"] = sum(row["beam_selection_regret"] > 1e-12 for row in rows)
    result["beam_positive_ranking_regret_trees"] = sum(row["beam_ranking_regret"] > 1e-12 for row in rows)
    result["beam_positive_tie_regret_trees"] = sum(row["beam_tie_regret"] > 1e-12 for row in rows)
    result["beam_policy_oracle_better_than_greedy_trees"] = sum(row["beam_policy_oracle"] > row["greedy_policy_oracle"] + 1e-12 for row in rows)
    result["beam_policy_oracle_equal_greedy_trees"] = sum(abs(row["beam_policy_oracle"] - row["greedy_policy_oracle"]) <= 1e-12 for row in rows)
    return result


def main() -> None:
    k3_root = DATA / "m5-k3-full-leaf-replay"
    if not (k3_root / "summary.json").is_file():
        raise SystemExit("M5 k=3 full-leaf scorer has not completed")
    k3_summary_rows = load_json(k3_root / "pool-summary.json")
    k2_summary_rows = load_json(DATA / "m2-full-leaf-evaluation-semantic" / "pool-summary.json")
    k3_by_id = {row["pool_id"].removeprefix("course12_"): row for row in k3_summary_rows}
    k2_by_id = {row["pool_id"].removeprefix("course12_"): row for row in k2_summary_rows}
    k3_rows = [row for pool in k3_summary_rows if (row := metric_row(pool, "k3")) is not None]
    shared_ids = set(k3_by_id) & set(k2_by_id)
    common_rows: list[dict[str, Any]] = []
    for pool_id in sorted(shared_ids):
        k2row = metric_row(k2_by_id[pool_id], "k2")
        k3row = metric_row(k3_by_id[pool_id], "k3")
        if k2row is None or k3row is None:
            continue
        common_rows.append({
            "scenario_id": k3row["scenario_id"],
            "seed": k3row["seed"],
            "pool_id": pool_id,
            **{f"k2_{key}": value for key, value in k2row.items() if key not in {"scenario_id", "seed", "pool_id", "config"}},
            **{f"k3_{key}": value for key, value in k3row.items() if key not in {"scenario_id", "seed", "pool_id", "config"}},
            "delta_k3_minus_k2_actual_beam": k3row["beam_actual"] - k2row["beam_actual"],
            "delta_k3_minus_k2_actual_greedy": k3row["greedy_actual"] - k2row["greedy_actual"],
            "delta_k3_minus_k2_pool_oracle": k3row["pool_oracle"] - k2row["pool_oracle"],
            "delta_k3_minus_k2_beam_policy_oracle": k3row["beam_policy_oracle"] - k2row["beam_policy_oracle"],
            "delta_k3_minus_k2_greedy_policy_oracle": k3row["greedy_policy_oracle"] - k2row["greedy_policy_oracle"],
            "delta_k3_minus_k2_beam_selection_regret": k3row["beam_selection_regret"] - k2row["beam_selection_regret"],
            "delta_k3_minus_k2_width_effect": k3row["actual_beam_minus_greedy"] - k2row["actual_beam_minus_greedy"],
            "delta_k3_minus_k2_oracle_width_effect": k3row["oracle_beam_minus_greedy"] - k2row["oracle_beam_minus_greedy"],
        })
    bootstrap_task_ci = load_bootstrap()
    k2_common_rows = [metric_row(k2_by_id[row["pool_id"]], "k2") for row in common_rows]
    k3_common_rows = [metric_row(k3_by_id[row["pool_id"]], "k3") for row in common_rows]
    assert all(row is not None for row in [*k2_common_rows, *k3_common_rows])
    k2_common_rows = [row for row in k2_common_rows if row is not None]
    k3_common_rows = [row for row in k3_common_rows if row is not None]
    comparison_fields = {
        "greedy_actual": "delta_k3_minus_k2_actual_greedy",
        "beam_actual": "delta_k3_minus_k2_actual_beam",
        "pool_oracle": "delta_k3_minus_k2_pool_oracle",
        "beam_policy_oracle": "delta_k3_minus_k2_beam_policy_oracle",
        "greedy_policy_oracle": "delta_k3_minus_k2_greedy_policy_oracle",
        "beam_selection_regret": "delta_k3_minus_k2_beam_selection_regret",
        "actual_width_effect": "delta_k3_minus_k2_width_effect",
        "oracle_width_effect": "delta_k3_minus_k2_oracle_width_effect",
    }
    paired_comparison = {"n_trees": len(common_rows), "n_tasks": len({row["scenario_id"] for row in common_rows})}
    for metric, delta_key in comparison_fields.items():
        vals = [float(row[delta_key]) for row in common_rows]
        low, high, tasks = bootstrap_task_ci(common_rows, lambda row, key=delta_key: row[key])
        paired_comparison[metric] = {
            "mean_k3_minus_k2": statistics.mean(vals),
            "ci95_task_bootstrap": [low, high],
            "bootstrap_tasks": tasks,
        }
    incomplete = []
    for pool in k3_summary_rows:
        if pool["all_target_scores_complete"]:
            continue
        incomplete.append({
            "pool_id": pool["pool_id"],
            "scenario_id": pool["scenario_id"],
            "seed": pool["seed"],
            "target_count": pool["target_count"],
            "scored_target_count": pool["scored_target_count"],
            "mismatch_kinds": pool["mismatch_kinds"],
            "greedy_missing_final_node_scores": pool["policy_results"]["greedy"]["missing_final_node_scores"],
            "beam_missing_final_node_scores": pool["policy_results"]["beam"]["missing_final_node_scores"],
        })
    out_dir = DATA / "m5-k3-full-leaf-replay"
    candidate_rows = [json.loads(line) for line in (out_dir / "candidate-evaluations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {
        "source": "frozen k=2/k=3 shared trees; official endpoint scores from M2 and offline k=3 endpoint replay; no model inference",
        "k3_scorer_summary": load_json(k3_root / "summary.json"),
        "k3_offline_diagnostic_cost": {
            "endpoint_target_records": len(candidate_rows),
            "recorded_original_tool_actions_replayed_across_targets": sum(int(row.get("replayed_tool_actions", 0)) for row in candidate_rows),
            "new_agent_model_calls": 0,
            "official_evaluator_calls": sum(row.get("evaluation") is not None for row in candidate_rows),
        },
        "k3_complete_endpoint_trees": aggregate(k3_rows, bootstrap_task_ci),
        "k3_incomplete_endpoint_trees": incomplete,
        "k2_k3_common_complete_comparison": paired_comparison,
        "k2_k3_common_complete_pairs": aggregate([
            {
                "scenario_id": row["scenario_id"], "seed": row["seed"], "pool_id": row["pool_id"],
                "greedy_actual": row["k3_greedy_actual"], "beam_actual": row["k3_beam_actual"],
                "actual_beam_minus_greedy": row["k3_actual_beam_minus_greedy"],
                "greedy_policy_oracle": row["k3_greedy_policy_oracle"], "beam_policy_oracle": row["k3_beam_policy_oracle"],
                "pool_oracle": row["k3_pool_oracle"], "greedy_access_gap": row["k3_greedy_access_gap"],
                "beam_access_gap": row["k3_beam_access_gap"], "greedy_selection_regret": row["k3_greedy_selection_regret"],
                "beam_selection_regret": row["k3_beam_selection_regret"], "greedy_ranking_regret": row["k3_greedy_ranking_regret"],
                "beam_ranking_regret": row["k3_beam_ranking_regret"], "greedy_tie_regret": row["k3_greedy_tie_regret"],
                "beam_tie_regret": row["k3_beam_tie_regret"], "greedy_total_regret": row["k3_greedy_total_regret"],
                "beam_total_regret": row["k3_beam_total_regret"], "oracle_beam_minus_greedy": row["k3_oracle_beam_minus_greedy"],
            } for row in common_rows
        ], bootstrap_task_ci),
    }
    write_csv(out_dir / "endpoint-scores.csv", candidate_rows)
    k3_tree_rows = []
    for pool in k3_summary_rows:
        row = metric_row(pool, "k3")
        if row is not None:
            k3_tree_rows.append(row)
    if k3_tree_rows:
        write_csv(out_dir / "k3-tree-loss-decomposition.csv", k3_tree_rows)
    if common_rows:
        write_csv(out_dir / "k2-k3-common-complete-pairs.csv", common_rows)
    (out_dir / "analysis-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
