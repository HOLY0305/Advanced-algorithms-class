from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT = Path(r"F:\CLASS\高级算法")
SRC = PROJECT / "src"
sys.path.insert(0, str(SRC))

from agent_eval.environments.toolsandbox import ToolSandboxEnvironmentAdapter  # noqa: E402
from agent_eval.schemas import ToolAction  # noqa: E402

REGISTRY = PROJECT / "results" / "validation" / "COURSE12-FINAL" / "exp09-pool-registry.csv"
POOL_ROOT = PROJECT / "results" / "validation" / "EXP-09" / "pools"
DEFAULT_OUT = PROJECT / "results" / "validation" / "SEARCH-MECHANISM-EXTENSION" / "data" / "m2-full-leaf-evaluation"
SUBSET_CONFIG = "configs/exp09-fixed-12-subset.yaml"


def read_registry() -> list[dict[str, str]]:
    with REGISTRY.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def path_to(nodes: dict[str, dict[str, Any]], target: str) -> list[dict[str, Any]]:
    path: list[dict[str, Any]] = []
    current = nodes[target]
    seen: set[str] = set()
    while current["node_id"] != "root":
        if current["node_id"] in seen:
            raise ValueError("cycle in stored tree")
        seen.add(current["node_id"])
        path.append(current)
        parent_id = current.get("parent_id")
        if not isinstance(parent_id, str) or parent_id not in nodes:
            raise ValueError(f"broken parent link for {current['node_id']}")
        current = nodes[parent_id]
    return list(reversed(path))


def policy_final_set(policy: dict[str, Any]) -> set[str]:
    events = [event for event in policy.get("frontier_history", []) if event.get("event") == "select_top_b"]
    result: set[str] = {str(policy.get("selected_node_id", "root"))}
    if events:
        result.update(map(str, events[-1].get("terminal", [])))
        result.update(map(str, events[-1].get("next_frontier", [])))
    for event in policy.get("frontier_history", []):
        if event.get("event") == "stop_replay":
            result.update(map(str, event.get("partial", [])))
    return result


def contains_runtime_error_address(value: Any) -> bool:
    return "polars.exceptions.NoDataError" in canonical_json(value)


def normalize_runtime_address(value: Any) -> Any:
    if isinstance(value, str):
        return re.sub(r"0x[0-9a-fA-F]{6,}", "<runtime-address>", value)
    if isinstance(value, list):
        return [normalize_runtime_address(item) for item in value]
    if isinstance(value, dict):
        return {key: normalize_runtime_address(item) for key, item in value.items()}
    return value


def same_with_runtime_address_normalized(expected: Any, actual: Any) -> bool:
    return (
        contains_runtime_error_address(expected)
        and contains_runtime_error_address(actual)
        and canonical_json(normalize_runtime_address(expected)) == canonical_json(normalize_runtime_address(actual))
    )


def match_snapshot(actual: dict[str, Any], expected: dict[str, Any] | None) -> tuple[list[str], list[str]]:
    if not isinstance(expected, dict):
        return ["stored_snapshot_missing"], []
    fields = ("scenario_id", "scenario_seed", "agent_messages", "state_summary")
    mismatches: list[str] = []
    normalized: list[str] = []
    for field in fields:
        if canonical_json(actual.get(field)) == canonical_json(expected.get(field)):
            continue
        if same_with_runtime_address_normalized(expected.get(field), actual.get(field)):
            normalized.append(field)
        else:
            mismatches.append(field)
    return mismatches, normalized


def evaluate_candidate(environment: Any, task: Any, pool: dict[str, Any], nodes: dict[str, dict[str, Any]], node_id: str) -> dict[str, Any]:
    target = nodes[node_id]
    path = path_to(nodes, node_id)
    handle = environment.reset(task, pool.get("seed", 0))
    mismatches: list[dict[str, Any]] = []
    normalizations: list[dict[str, Any]] = []
    action_replays = 0
    finish_applied = False
    try:
        root_actual = environment.snapshot(handle)
        root_mismatch, root_normalized = match_snapshot(root_actual, nodes["root"].get("state_snapshot"))
        if root_normalized:
            normalizations.append({"node_id": "root", "kind": "runtime_object_address", "fields": root_normalized})
        if root_mismatch:
            mismatches.append({"node_id": "root", "kind": "snapshot", "fields": root_mismatch})
        if not mismatches:
            for node in path:
                if node.get("finish"):
                    if node["node_id"] != node_id:
                        mismatches.append({"node_id": node["node_id"], "kind": "unexpected_finished_ancestor"})
                        break
                    candidate = next((item for item in pool.get("candidate_responses", []) if item.get("node_id") == node_id), None)
                    if candidate is None:
                        mismatches.append({"node_id": node_id, "kind": "finish_candidate_record_missing"})
                        break
                    content = (candidate.get("response") or {}).get("content")
                    environment.finish(handle, content)
                    finish_applied = True
                else:
                    action = node.get("action")
                    if not isinstance(action, dict):
                        mismatches.append({"node_id": node["node_id"], "kind": "tool_action_record_missing"})
                        break
                    try:
                        observation = environment.execute(
                            handle,
                            ToolAction(
                                call_id=str(action["tool_call_id"]),
                                name=str(action["tool_name"]),
                                arguments=action["arguments"],
                                arguments_raw=str(action["arguments_raw"]),
                            ),
                        ).value
                    except Exception as exc:
                        mismatches.append({"node_id": node["node_id"], "kind": "replay_exception", "error_type": type(exc).__name__, "message": str(exc)[:500]})
                        break
                    action_replays += 1
                    expected_observation = node.get("observation")
                    if canonical_json(observation) != canonical_json(expected_observation):
                        if same_with_runtime_address_normalized(expected_observation, observation):
                            normalizations.append({"node_id": node["node_id"], "kind": "runtime_object_address"})
                        else:
                            mismatches.append({"node_id": node["node_id"], "kind": "observation", "expected": expected_observation, "actual": observation})
                            break
                snapshot = environment.snapshot(handle)
                snapshot_mismatch, snapshot_normalized = match_snapshot(snapshot, node.get("state_snapshot"))
                if snapshot_normalized:
                    normalizations.append({"node_id": node["node_id"], "kind": "runtime_object_address", "fields": snapshot_normalized})
                if snapshot_mismatch:
                    mismatches.append({"node_id": node["node_id"], "kind": "snapshot", "fields": snapshot_mismatch})
                    break
        semantic_match = not mismatches
        exact = semantic_match and not normalizations
        evaluation = None
        if semantic_match:
            result = environment.evaluate(handle)
            evaluation = {"score": float(result.score), "evaluator": result.evaluator_id, "raw_result": result.raw_result}
        return {
            "node_id": node_id,
            "candidate_kind": "finish_response" if target.get("finish") else ("depth_cutoff_state" if int(target.get("depth", 0)) >= int(pool["planner"]["max_depth"]) else "policy_stop_state"),
            "depth": int(target.get("depth", 0)),
            "h": target.get("score"),
            "creation_index": int(target.get("creation_index", 0)),
            "finish": bool(target.get("finish")),
            "path_node_ids": ["root", *[item["node_id"] for item in path]],
            "replayed_tool_actions": action_replays,
            "finish_applied": finish_applied,
            "exact_state_match": exact,
            "semantic_state_match": semantic_match,
            "normalizations": normalizations,
            "mismatches": mismatches,
            "evaluation": evaluation,
        }
    finally:
        environment.close(handle)

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pool-id", action="append", default=[])
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"Refusing to overwrite evidence directory: {args.out}")
    args.out.mkdir(parents=True)
    raw_path = args.out / "candidate-evaluations.jsonl"
    selected_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    run_rows = [row for row in read_registry() if not args.pool_id or row["pool_id"] in set(args.pool_id)]
    if args.pool_id and {row["pool_id"] for row in run_rows} != set(args.pool_id):
        raise SystemExit("one or more requested pool IDs were not found in the frozen registry")
    written = 0

    with raw_path.open("x", encoding="utf-8") as stream:
        for scenario_id in sorted({row["scenario_id"] for row in run_rows}):
            env = ToolSandboxEnvironmentAdapter(
                subset_config=SUBSET_CONFIG,
                diagnostic_dir=args.out / "worker-logs",
            )
            try:
                task = env.load_task(scenario_id)
                for row in run_rows:
                    if row["scenario_id"] != scenario_id:
                        continue
                    pool_path = POOL_ROOT / row["pool_id"] / "pool.json"
                    if not pool_path.is_file():
                        pool_path = Path(row["pool_path"]) / "pool.json"
                    pool = json.loads(pool_path.read_text(encoding="utf-8"))
                    nodes = {node["node_id"]: node for node in pool["nodes"]}
                    final_sets = {name: policy_final_set(policy) for name, policy in pool["policies"].items()}
                    union = set().union(*final_sets.values())
                    # Every actual finish response is an admissible finished candidate even if beam pruning removed it.
                    targets = union | {node_id for node_id, node in nodes.items() if node.get("finish")}
                    score_from_original: dict[str, dict[str, Any]] = {}
                    for policy_name, policy in pool["policies"].items():
                        selected_node = str(policy.get("selected_node_id", "root"))
                        official = policy.get("official_evaluation") or {}
                        if official.get("official_score") is not None:
                            record = {"score": float(official["official_score"]), "source": "original_pool_policy_evaluation", "evaluator": official.get("evaluator"), "raw_result": official.get("raw_result")}
                            old = score_from_original.get(selected_node)
                            if old is not None and old["score"] != record["score"]:
                                raise ValueError(f"same selected node has inconsistent recorded scores: {row['pool_id']} {selected_node}")
                            score_from_original[selected_node] = record
                    pool_results = []
                    for node_id in sorted(targets, key=lambda item: (int(nodes[item].get("creation_index", 0)), item)):
                        result = evaluate_candidate(env, task, pool, nodes, node_id)
                        result["pool_id"] = row["pool_id"]
                        result["scenario_id"] = scenario_id
                        result["seed"] = int(row["seed"])
                        result["recorded_selected_score"] = score_from_original.get(node_id, {}).get("score")
                        if result["evaluation"] is not None:
                            result["evaluation_source"] = "exact_replay_official_evaluator" if result["exact_state_match"] else "semantic_replay_runtime_address_normalized_official_evaluator"
                            recorded = result.get("recorded_selected_score")
                            result["replay_score_matches_recorded"] = None if recorded is None else abs(float(recorded) - float(result["evaluation"]["score"])) <= 1e-12
                        elif node_id in score_from_original:
                            result["evaluation_source"] = "original_pool_selected_node_only"
                            result["replay_score_matches_recorded"] = None
                        else:
                            result["evaluation_source"] = None
                            result["replay_score_matches_recorded"] = None
                        pool_results.append(result)
                        stream.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
                        stream.flush()
                        written += 1
                    lookup = {item["node_id"]: item for item in pool_results}
                    scores: dict[str, float] = {}
                    sources: dict[str, str] = {}
                    for item in pool_results:
                        if item["evaluation"] is not None:
                            scores[item["node_id"]] = float(item["evaluation"]["score"])
                            sources[item["node_id"]] = item["evaluation_source"]
                        elif item["recorded_selected_score"] is not None:
                            scores[item["node_id"]] = float(item["recorded_selected_score"])
                            sources[item["node_id"]] = item["evaluation_source"]
                    z_pool_complete = all(node_id in scores for node_id in targets)
                    pool_oracle = max((scores[node_id] for node_id in targets if node_id in scores), default=None) if z_pool_complete else None
                    policy_rows: dict[str, dict[str, Any]] = {}
                    for name, policy in pool["policies"].items():
                        final_set = final_sets[name]
                        missing = sorted(node_id for node_id in final_set if node_id not in scores)
                        complete = not missing
                        actual_node = str(policy.get("selected_node_id", "root"))
                        original_actual = (policy.get("official_evaluation") or {}).get("official_score")
                        actual = float(original_actual) if original_actual is not None else scores.get(actual_node)
                        maximum_score = max((scores[node_id] for node_id in final_set if node_id in scores), default=None) if complete else None
                        h_values = [(node_id, nodes[node_id].get("score")) for node_id in final_set if node_id in nodes]
                        h_complete = bool(h_values) and all(isinstance(value, (int, float)) for _, value in h_values)
                        top_h_ids: list[str] = []
                        ranking_regret = tie_regret = None
                        if complete and h_complete:
                            max_h = max(float(value) for _, value in h_values)
                            top_h_ids = [node_id for node_id, value in h_values if float(value) == max_h]
                            top_h_oracle = max(scores[node_id] for node_id in top_h_ids)
                            if maximum_score is not None:
                                ranking_regret = maximum_score - top_h_oracle
                            if actual is not None and actual_node in top_h_ids:
                                tie_regret = top_h_oracle - actual
                        selection_regret = maximum_score - actual if maximum_score is not None and actual is not None else None
                        access_gap = pool_oracle - maximum_score if pool_oracle is not None and maximum_score is not None else None
                        total_gap = pool_oracle - actual if pool_oracle is not None and actual is not None else None
                        policy_rows[name] = {
                            "width": policy.get("width"), "selected_node_id": actual_node,
                            "selected_kind": lookup.get(actual_node, {}).get("candidate_kind", "recorded_original_selection"),
                            "actual_similarity": actual, "final_set_node_ids": sorted(final_set),
                            "final_set_complete": complete, "missing_final_node_scores": missing,
                            "policy_oracle_similarity": maximum_score,
                            "selection_regret": selection_regret, "ranking_regret": ranking_regret,
                            "tie_regret": tie_regret, "highest_h_node_ids": top_h_ids,
                            "highest_h_tie_size": len(top_h_ids),
                            "evaluation_sources": {node_id: sources.get(node_id) for node_id in sorted(final_set)},
                        }
                    row_result = {
                        "pool_id": row["pool_id"], "scenario_id": scenario_id, "seed": int(row["seed"]),
                        "source_sha": row["source_sha"], "target_node_ids": sorted(targets),
                        "all_target_scores_complete": z_pool_complete, "pool_oracle_similarity": pool_oracle,
                        "finish_candidate_count": sum(bool(nodes[node_id].get("finish")) for node_id in targets),
                        "policy_candidates": policy_rows,
                        "exact_replay_candidates": sum(item["exact_state_match"] for item in pool_results),
                        "normalized_semantic_replay_candidates": sum(item.get("semantic_state_match") is True and item.get("exact_state_match") is False for item in pool_results),
                        "mismatched_replays": sum(not item.get("semantic_state_match", False) for item in pool_results),
                        "replay_score_mismatches": sum(item.get("replay_score_matches_recorded") is False for item in pool_results),
                        "mismatch_kinds": dict(Counter(m["kind"] for item in pool_results for m in item["mismatches"])),
                    }
                    selected_rows.append(row_result)
                    for name, metrics in policy_rows.items():
                        replay_rows.append({"pool_id": row["pool_id"], "scenario_id": scenario_id, "seed": int(row["seed"]), "policy": name, **metrics})
            finally:
                env.shutdown()

    with (args.out / "policy-regret.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        fields = list(replay_rows[0]) if replay_rows else []
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(replay_rows)
    with (args.out / "pool-summary.json").open("x", encoding="utf-8") as stream:
        json.dump(selected_rows, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    policy_totals: dict[str, dict[str, Any]] = {}
    for name in ("greedy", "beam"):
        complete_rows = [row["policy_candidates"][name] for row in selected_rows if row["policy_candidates"][name]["final_set_complete"]]
        diffs = [row["policy_candidates"]["beam"]["actual_similarity"] - row["policy_candidates"]["greedy"]["actual_similarity"] for row in selected_rows]
        policy_totals[name] = {
            "analyzable_pools": len(complete_rows),
            "actual_mean_recorded_similarity": sum(float(row["actual_similarity"]) for row in complete_rows) / len(complete_rows) if complete_rows else None,
            "mean_policy_oracle_similarity": sum(float(row["policy_oracle_similarity"]) for row in complete_rows) / len(complete_rows) if complete_rows else None,
            "mean_selection_regret": sum(float(row["selection_regret"]) for row in complete_rows if row["selection_regret"] is not None) / max(1, sum(row["selection_regret"] is not None for row in complete_rows)),
            "positive_selection_regret_pools": sum(float(row["selection_regret"] or 0) > 1e-12 for row in complete_rows),
            "mean_ranking_regret": sum(float(row["ranking_regret"]) for row in complete_rows if row["ranking_regret"] is not None) / max(1, sum(row["ranking_regret"] is not None for row in complete_rows)),
            "positive_ranking_regret_pools": sum(float(row["ranking_regret"] or 0) > 1e-12 for row in complete_rows),
            "mean_tie_regret": sum(float(row["tie_regret"]) for row in complete_rows if row["tie_regret"] is not None) / max(1, sum(row["tie_regret"] is not None for row in complete_rows)),
            "positive_tie_regret_pools": sum(float(row["tie_regret"] or 0) > 1e-12 for row in complete_rows),
        }
    actual_beam_better = sum(float(row["policy_candidates"]["beam"]["actual_similarity"]) > float(row["policy_candidates"]["greedy"]["actual_similarity"]) for row in selected_rows)
    actual_greedy_better = sum(float(row["policy_candidates"]["beam"]["actual_similarity"]) < float(row["policy_candidates"]["greedy"]["actual_similarity"]) for row in selected_rows)
    actual_tied = len(selected_rows) - actual_beam_better - actual_greedy_better
    oracle_comparison_complete = [row for row in selected_rows if row["policy_candidates"]["beam"]["final_set_complete"] and row["policy_candidates"]["greedy"]["final_set_complete"]]
    oracle_beam_better = sum(float(row["policy_candidates"]["beam"]["policy_oracle_similarity"]) > float(row["policy_candidates"]["greedy"]["policy_oracle_similarity"]) for row in oracle_comparison_complete)
    oracle_tied = sum(float(row["policy_candidates"]["beam"]["policy_oracle_similarity"]) == float(row["policy_candidates"]["greedy"]["policy_oracle_similarity"]) for row in oracle_comparison_complete)
    oracle_greedy_better = len(oracle_comparison_complete) - oracle_beam_better - oracle_tied
    summary = {
        "source": "48 frozen EXP-09 shared pools; no model calls; official ToolSandbox environment/evaluator replay only",
        "pools": len(selected_rows), "candidate_nodes_evaluated_or_replay_checked": written,
        "exact_replay_candidate_count": sum(row["exact_replay_candidates"] for row in selected_rows),
        "normalized_semantic_replay_candidate_count": sum(row["normalized_semantic_replay_candidates"] for row in selected_rows),
        "semantic_replay_mismatches": sum(row["mismatched_replays"] for row in selected_rows),
        "normalized_runtime_address_replays": sum(item.get("semantic_state_match") is True and item.get("exact_state_match") is False for line in raw_path.open(encoding="utf-8") for item in [json.loads(line)]),
        "replay_official_score_vs_original_selected_score_mismatches": sum(row["replay_score_mismatches"] for row in selected_rows),
        "official_policy_evaluations_original": 2 * len(selected_rows),
        "finished_candidate_nodes": sum(row["finish_candidate_count"] for row in selected_rows),
        "pools_with_complete_pool_oracle": sum(row["all_target_scores_complete"] for row in selected_rows),
        "pools_with_complete_greedy_final_set": sum(row["policy_candidates"]["greedy"]["final_set_complete"] for row in selected_rows),
        "pools_with_complete_beam_final_set": sum(row["policy_candidates"]["beam"]["final_set_complete"] for row in selected_rows),
        "actual_beam_greedy_win_tie_loss": {"beam_better": actual_beam_better, "tie": actual_tied, "greedy_better": actual_greedy_better},
        "policy_oracle_beam_greedy_win_tie_loss_on_complete": {"beam_better": oracle_beam_better, "tie": oracle_tied, "greedy_better": oracle_greedy_better, "n": len(oracle_comparison_complete)},
        "policy_totals": policy_totals,
        "all_mismatch_kinds": dict(Counter(kind for row in selected_rows for kind, count in row["mismatch_kinds"].items() for _ in range(count))),
        "output_files": ["candidate-evaluations.jsonl", "policy-regret.csv", "pool-summary.json"],
    }
    with (args.out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())