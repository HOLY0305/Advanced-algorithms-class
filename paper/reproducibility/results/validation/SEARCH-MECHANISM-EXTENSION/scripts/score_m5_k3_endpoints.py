from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT = Path(r"F:\CLASS\高级算法")
SRC = PROJECT / "src"
OUT_ROOT = PROJECT / "results" / "validation" / "SEARCH-MECHANISM-EXTENSION"
POOL_ROOT = OUT_ROOT / "data" / "m5-k3-pools"
SUBSET_CONFIG = "configs/exp09-fixed-12-subset.yaml"

import sys

sys.path.insert(0, str(SRC))
from agent_eval.environments.toolsandbox import ToolSandboxEnvironmentAdapter  # noqa: E402

SCORE_MODULE_PATH = OUT_ROOT / "scripts" / "score_shared_pool_outcomes_semantic.py"
spec = importlib.util.spec_from_file_location("m2_semantic_scorer", SCORE_MODULE_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load existing M2 scorer: {SCORE_MODULE_PATH}")
m2_scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m2_scorer)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def score_pool(pool_path: Path, stream: Any, env: Any, task: Any) -> dict[str, Any]:
    pool = read_json(pool_path)
    pool_id = pool_path.parent.name
    scenario_id = str(pool["task"]["scenario_id"])
    seed = int(pool["seed"])
    nodes = {str(node["node_id"]): node for node in pool["nodes"]}
    final_sets = {
        name: m2_scorer.policy_final_set(policy)
        for name, policy in pool["policies"].items()
    }
    targets = set().union(*final_sets.values()) | {
        node_id for node_id, node in nodes.items() if node.get("finish")
    }
    selected_scores: dict[str, float] = {}
    for policy in pool["policies"].values():
        node_id = str(policy.get("selected_node_id", "root"))
        score = (policy.get("official_evaluation") or {}).get("official_score")
        if score is not None:
            score = float(score)
            previous = selected_scores.get(node_id)
            if previous is not None and previous != score:
                raise ValueError(f"inconsistent original selected score: {pool_id}:{node_id}")
            selected_scores[node_id] = score

    rows = []
    for node_id in sorted(targets, key=lambda item: (int(nodes[item].get("creation_index", 0)), item)):
        result = m2_scorer.evaluate_candidate(env, task, pool, nodes, node_id)
        recorded = selected_scores.get(node_id)
        result.update({"pool_id": pool_id, "scenario_id": scenario_id, "seed": seed})
        result["recorded_selected_score"] = recorded
        if result["evaluation"] is not None:
            result["evaluation_source"] = (
                "exact_replay_official_evaluator"
                if result["exact_state_match"]
                else "semantic_replay_runtime_address_normalized_official_evaluator"
            )
            result["replay_score_matches_recorded"] = (
                None if recorded is None else abs(float(result["evaluation"]["score"]) - recorded) <= 1e-12
            )
        elif recorded is not None:
            result["evaluation_source"] = "original_pool_selected_node_only"
            result["replay_score_matches_recorded"] = None
        else:
            result["evaluation_source"] = None
            result["replay_score_matches_recorded"] = None
        stream.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        rows.append(result)

    scores: dict[str, float] = {}
    for row in rows:
        if row["evaluation"] is not None:
            scores[row["node_id"]] = float(row["evaluation"]["score"])
        elif row["recorded_selected_score"] is not None:
            scores[row["node_id"]] = float(row["recorded_selected_score"])

    policy_results = {}
    for name, policy in pool["policies"].items():
        final_set = final_sets[name]
        missing = sorted(node_id for node_id in final_set if node_id not in scores)
        selected_node = str(policy.get("selected_node_id", "root"))
        selected_score = (policy.get("official_evaluation") or {}).get("official_score")
        actual = float(selected_score) if selected_score is not None else scores.get(selected_node)
        complete = not missing
        policy_oracle = max((scores[node_id] for node_id in final_set), default=None) if complete else None
        h_values = [(node_id, nodes[node_id].get("score")) for node_id in final_set if node_id in nodes]
        h_complete = bool(h_values) and all(isinstance(value, (int, float)) for _, value in h_values)
        highest_h_ids: list[str] = []
        ranking = tie = None
        if complete and h_complete:
            max_h = max(float(value) for _, value in h_values)
            highest_h_ids = [node_id for node_id, value in h_values if float(value) == max_h]
            highest_h_score = max(scores[node_id] for node_id in highest_h_ids)
            ranking = float(policy_oracle) - highest_h_score
            if selected_node in highest_h_ids and actual is not None:
                tie = highest_h_score - actual
        selection = float(policy_oracle) - actual if complete and policy_oracle is not None and actual is not None else None
        pool_scores_complete = all(node_id in scores for node_id in targets)
        policy_results[name] = {
            "selected_node_id": selected_node,
            "actual_similarity": actual,
            "final_set_node_ids": sorted(final_set),
            "final_set_complete": complete,
            "missing_final_node_scores": missing,
            "policy_oracle_similarity": policy_oracle,
            "highest_h_node_ids": highest_h_ids,
            "highest_h_tie_size": len(highest_h_ids),
            "ranking_regret": ranking,
            "tie_regret": tie,
            "selection_regret": selection,
        }

    return {
        "pool_id": pool_id,
        "scenario_id": scenario_id,
        "seed": seed,
        "target_count": len(targets),
        "scored_target_count": len(scores),
        "all_target_scores_complete": all(node_id in scores for node_id in targets),
        "pool_oracle_similarity": max(scores.values()) if targets and all(node_id in scores for node_id in targets) else None,
        "finish_candidate_count": sum(bool(nodes[node_id].get("finish")) for node_id in targets),
        "exact_replay_count": sum(row["exact_state_match"] for row in rows),
        "semantic_replay_count": sum(row["semantic_state_match"] for row in rows),
        "mismatch_kinds": dict(Counter(m["kind"] for row in rows for m in row["mismatches"])),
        "policy_results": policy_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline official endpoint scoring for frozen M5 k=3 pools.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pool-id", action="append", default=[])
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"Refusing to overwrite evidence directory: {out}")
    out.mkdir(parents=True)
    pools = sorted(POOL_ROOT.glob("*/pool.json"))
    if args.pool_id:
        requested = set(args.pool_id)
        pools = [path for path in pools if path.parent.name in requested]
        if {path.parent.name for path in pools} != requested:
            raise SystemExit("one or more requested M5 pool IDs were not found")
    detail_path = out / "candidate-evaluations.jsonl"
    grouped: dict[str, list[Path]] = {}
    for path in pools:
        scenario = str(read_json(path)["task"]["scenario_id"])
        grouped.setdefault(scenario, []).append(path)
    summaries = []
    with detail_path.open("x", encoding="utf-8") as stream:
        for scenario_id, scenario_pools in sorted(grouped.items()):
            env = ToolSandboxEnvironmentAdapter(
                subset_config=SUBSET_CONFIG,
                diagnostic_dir=out / "worker-logs",
            )
            try:
                task = env.load_task(scenario_id)
                for path in scenario_pools:
                    summaries.append(score_pool(path, stream, env, task))
            finally:
                env.shutdown()
    summary = {
        "source": "frozen M5 k=3 pools; replay of recorded tool actions only; official ToolSandbox evaluator; no model calls or new actions",
        "pools": len(summaries),
        "targets": sum(row["target_count"] for row in summaries),
        "all_target_scores_complete": sum(row["all_target_scores_complete"] for row in summaries),
        "fully_scored_greedy_final_sets": sum(row["policy_results"]["greedy"]["final_set_complete"] for row in summaries),
        "fully_scored_beam_final_sets": sum(row["policy_results"]["beam"]["final_set_complete"] for row in summaries),
        "exact_replay_count": sum(row["exact_replay_count"] for row in summaries),
        "semantic_replay_count": sum(row["semantic_replay_count"] for row in summaries),
        "mismatch_kinds": dict(Counter(kind for row in summaries for kind, count in row["mismatch_kinds"].items() for _ in range(count))),
        "output_files": ["candidate-evaluations.jsonl", "pool-summary.json", "summary.json"],
    }
    (out / "pool-summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
