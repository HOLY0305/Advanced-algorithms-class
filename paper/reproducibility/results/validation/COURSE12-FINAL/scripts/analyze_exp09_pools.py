from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any


HERE = Path(__file__).resolve().parents[1]
REGISTRY = HERE / "exp09-pool-registry.csv"
OUT_JSON = HERE / "exp09-summary.json"
OUT_BY_SCENARIO = HERE / "exp09-by-scenario.csv"
OUT_MD = HERE / "exp09-completion.md"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def action_signature(candidate: dict[str, Any]) -> str | None:
    action = candidate.get("action") or {}
    name = action.get("tool_name") or ((candidate.get("parsed") or {}).get("call") or {}).get("name")
    args = action.get("arguments")
    if not name or not isinstance(args, dict):
        return None
    return json.dumps([name, args], ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def analyze_pool(row: dict[str, str]) -> dict[str, Any]:
    pool_dir = Path(row["pool_path"])
    pool = json.loads((pool_dir / "pool.json").read_text(encoding="utf-8"))
    policies = pool["policies"]
    candidates = pool.get("candidate_responses") or []
    root_candidates = [c for c in candidates if c.get("parent_id") == "root" and action_signature(c) is not None]
    signatures = [action_signature(c) for c in root_candidates]
    root_unique = len(set(signatures))
    physical = pool.get("physical_build_cost") or {}
    greedy = policies["greedy"]
    beam = policies["beam"]
    scores = {
        name: (policies[name].get("official_evaluation") or {}).get("official_score")
        for name in ("greedy", "beam")
    }
    nodes = pool.get("nodes") or []
    shared_candidates = sum({"greedy", "beam"}.issubset(set(c.get("visible_by") or [])) for c in candidates)
    shared_scored_nodes = sum({"greedy", "beam"}.issubset(set(n.get("scored_by") or [])) for n in nodes)
    return {
        "scenario_id": row["scenario_id"], "seed": int(row["seed"]), "pool_id": row["pool_id"],
        "pool_path": str(pool_dir), "source_sha": row["source_sha"], "status": row["status"],
        "score_greedy": scores["greedy"], "score_beam": scores["beam"],
        "paired_difference_beam_minus_greedy": (float(scores["beam"]) - float(scores["greedy"])) if all(v is not None for v in scores.values()) else None,
        "greedy_execution_status": greedy.get("execution_status"), "beam_execution_status": beam.get("execution_status"),
        "greedy_path_nodes": greedy.get("selected_path_node_ids") or [], "beam_path_nodes": beam.get("selected_path_node_ids") or [],
        "selected_paths_differ": (greedy.get("selected_path_node_ids") or []) != (beam.get("selected_path_node_ids") or []),
        "greedy_logical_requests": (greedy.get("logical_policy_cost") or {}).get("llm_requests"),
        "beam_logical_requests": (beam.get("logical_policy_cost") or {}).get("llm_requests"),
        "greedy_logical_tokens": (greedy.get("logical_policy_cost") or {}).get("tokens"),
        "beam_logical_tokens": (beam.get("logical_policy_cost") or {}).get("tokens"),
        "greedy_logical_tool_executions": (greedy.get("logical_policy_cost") or {}).get("tool_executions"),
        "beam_logical_tool_executions": (beam.get("logical_policy_cost") or {}).get("tool_executions"),
        "physical_requests": physical.get("completion_requests"), "physical_known_tokens": physical.get("known_tokens"),
        "physical_unknown_token_requests": physical.get("unknown_token_requests"), "physical_tool_executions": physical.get("tool_executions"),
        "candidate_slots": len(candidates), "candidate_duplicates": sum(c.get("decision") == "deduplicated" for c in candidates),
        "root_action_slots": len(root_candidates), "root_unique_actions": root_unique,
        "root_duplicate_actions": len(root_candidates) - root_unique,
        "root_unique_action_rate": root_unique / len(root_candidates) if root_candidates else None,
        "unique_nodes": len(nodes), "shared_candidates_visible_by_both": shared_candidates,
        "shared_nodes_scored_by_both": shared_scored_nodes,
        "multi_parent_expansion": row.get("multi_parent_expansion", "False").lower() == "true",
        "replay_verified": row.get("replay_verified", "False").lower() == "true",
        "official_evaluations": sum(bool((policies[name].get("official_evaluation") or {}).get("raw_result")) for name in ("greedy", "beam")),
    }


def main() -> int:
    registry = read_csv(REGISTRY)
    latest = {(row["scenario_id"], int(row["seed"])): row for row in registry}
    rows = [analyze_pool(row) for row in latest.values()]
    complete = [r for r in rows if r["status"] == "complete" and r["replay_verified"] and r["official_evaluations"] == 2 and r["score_greedy"] is not None and r["score_beam"] is not None]
    diffs = [float(r["paired_difference_beam_minus_greedy"]) for r in complete]
    wins = sum(d > 1e-12 for d in diffs)
    losses = sum(d < -1e-12 for d in diffs)
    ties = len(diffs) - wins - losses
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in complete:
        by_task[row["scenario_id"]].append(row)
    task_differences = {task: mean(float(r["paired_difference_beam_minus_greedy"]) for r in values) for task, values in by_task.items()}
    rng = random.Random(20261123)
    task_ids = sorted(task_differences)
    bootstrap = []
    if task_ids:
        for _ in range(10000):
            bootstrap.append(mean(task_differences[rng.choice(task_ids)] for _ in task_ids))
    source_shas = sorted({r["source_sha"] for r in rows})
    pool_objects = [json.loads((Path(row["pool_path"]) / "pool.json").read_text(encoding="utf-8")) for row in registry]
    within_pool_candidate_id_duplicates = 0
    shared_visible_candidate_slots = 0
    shared_accepted_scored_candidates = 0
    shared_deduplicated_slots = 0
    shared_executed_observations = 0
    for pool in pool_objects:
        candidates = pool.get("candidate_responses") or []
        ids = [candidate.get("candidate_id") for candidate in candidates]
        within_pool_candidate_id_duplicates += len(ids) - len(set(ids))
        for candidate in candidates:
            visible = {"greedy", "beam"}.issubset(set(candidate.get("visible_by") or []))
            if not visible:
                continue
            shared_visible_candidate_slots += 1
            if candidate.get("decision") == "accepted" and isinstance(candidate.get("score"), (int, float)):
                shared_accepted_scored_candidates += 1
            if candidate.get("decision") == "deduplicated":
                shared_deduplicated_slots += 1
            if candidate.get("executed") is True and candidate.get("observation") is not None:
                shared_executed_observations += 1
    by_scenario_rows = []
    for task in sorted(by_task):
        members = by_task[task]
        gd = [float(r["score_greedy"]) for r in members]
        bd = [float(r["score_beam"]) for r in members]
        by_scenario_rows.append({
            "scenario_id": task, "paired_seeds": len(members), "greedy_mean": mean(gd), "beam_mean": mean(bd),
            "beam_minus_greedy": mean(float(r["paired_difference_beam_minus_greedy"]) for r in members),
            "greedy_seed_sd": stdev(gd) if len(gd) > 1 else None, "beam_seed_sd": stdev(bd) if len(bd) > 1 else None,
            "multi_parent_pools": sum(r["multi_parent_expansion"] for r in members),
        })
    summary = {
        "planned_pools": 48, "registered_pools": len(rows), "complete_verified_pools": len(complete),
        "official_policy_evaluations": sum(r["official_evaluations"] for r in rows),
        "source_shas": source_shas,
        "all_scores_present": all(r["score_greedy"] is not None and r["score_beam"] is not None for r in complete),
        "all_replay_verified": len(complete) == len(rows) and all(r["replay_verified"] for r in rows),
        "greedy_similarity_mean": mean(float(r["score_greedy"]) for r in complete) if complete else None,
        "beam_similarity_mean": mean(float(r["score_beam"]) for r in complete) if complete else None,
        "beam_minus_greedy_paired_mean": mean(diffs) if diffs else None,
        "paired_wins_ties_losses": {"beam_wins": wins, "ties": ties, "beam_losses": losses},
        "task_cluster_bootstrap": {
            "unit": "scenario ID; four seeds averaged within scenario",
            "task_count": len(task_ids), "resamples": len(bootstrap),
            "ci_low": percentile(bootstrap, .025) if bootstrap else None,
            "ci_high": percentile(bootstrap, .975) if bootstrap else None,
        },
        "multi_parent_expansion_pools": sum(r["multi_parent_expansion"] for r in rows),
        "pools_with_different_selected_paths": sum(r["selected_paths_differ"] for r in rows),
        "within_pool_duplicate_candidate_ids": within_pool_candidate_id_duplicates,
        "shared_visible_candidate_slots": shared_visible_candidate_slots,
        "shared_accepted_candidates_with_numeric_value": shared_accepted_scored_candidates,
        "shared_deduplicated_slots_reusing_candidate_identity": shared_deduplicated_slots,
        "shared_executed_observations": shared_executed_observations,
        "root_candidate_action_slots": sum(r["root_action_slots"] for r in rows),
        "root_unique_actions": sum(r["root_unique_actions"] for r in rows),
        "root_duplicate_actions": sum(r["root_duplicate_actions"] for r in rows),
        "root_action_unique_rate": (sum(r["root_unique_actions"] for r in rows) / sum(r["root_action_slots"] for r in rows)) if sum(r["root_action_slots"] for r in rows) else None,
        "candidate_slots": sum(r["candidate_slots"] for r in rows), "candidate_duplicates": sum(r["candidate_duplicates"] for r in rows),
        "physical_completion_requests_sum": sum(int(r["physical_requests"] or 0) for r in rows),
        "physical_known_tokens_sum": sum(int(r["physical_known_tokens"] or 0) for r in rows),
        "physical_unknown_token_requests": sum(int(r["physical_unknown_token_requests"] or 0) for r in rows),
        "physical_tool_executions_sum": sum(int(r["physical_tool_executions"] or 0) for r in rows),
        "logical_cost_sums": {
            name: {
                "llm_requests": sum(int(r[f"{name}_logical_requests"] or 0) for r in rows),
                "tokens": sum(int(r[f"{name}_logical_tokens"] or 0) for r in rows),
                "tool_executions": sum(int(r[f"{name}_logical_tool_executions"] or 0) for r in rows),
            } for name in ("greedy", "beam")
        },
        "run_records": rows,
        "by_scenario": by_scenario_rows,
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if by_scenario_rows:
        with OUT_BY_SCENARIO.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(by_scenario_rows[0]))
            writer.writeheader()
            writer.writerows(by_scenario_rows)
    md = [
        "# EXP-09 固定候选池 × 多 Seed 正式结果",
        "",
        f"固定源码 SHA：`{', '.join(summary['source_shas'])}`。登记 {len(rows)}/48 池；通过完整状态、两份官方分数、回放核对的池 {len(complete)}/48；官方策略评价 {summary['official_policy_evaluations']}/96。",
        "",
        "| 指标 | Greedy top-1 | Beam top-2 |",
        "|---|---:|---:|",
        f"| 官方 similarity 均值 | {summary['greedy_similarity_mean']:.4f} | {summary['beam_similarity_mean']:.4f} |",
        f"| 逻辑 LLM 请求总数 | {summary['logical_cost_sums']['greedy']['llm_requests']} | {summary['logical_cost_sums']['beam']['llm_requests']} |",
        f"| 逻辑 token 总数 | {summary['logical_cost_sums']['greedy']['tokens']} | {summary['logical_cost_sums']['beam']['tokens']} |",
        f"| 逻辑工具执行总数 | {summary['logical_cost_sums']['greedy']['tool_executions']} | {summary['logical_cost_sums']['beam']['tool_executions']} |",
        "",
        f"B−G 的48池配对 similarity 均值差为 {summary['beam_minus_greedy_paired_mean']:+.4f}；Beam胜/同/负为 {wins}/{ties}/{losses}。按12个场景聚类、每任务4个Seed先取均值的10,000次百分位bootstrap区间为 [{summary['task_cluster_bootstrap']['ci_low']:+.4f}, {summary['task_cluster_bootstrap']['ci_high']:+.4f}]。这只描述冻结的12任务子集。",
        "",
        f"真实多父扩展 {summary['multi_parent_expansion_pools']}/48 池；Greedy/Beam选中节点序列不同 {summary['pools_with_different_selected_paths']}/48；根层工具候选动作 {summary['root_unique_actions']}/{summary['root_candidate_action_slots']} 个为不同动作。共享构树物理成本为 {summary['physical_completion_requests_sum']} 次模型请求、{summary['physical_known_tokens_sum']} 个已知 token、{summary['physical_tool_executions_sum']} 次工具执行，未知 token 请求 {summary['physical_unknown_token_requests']} 次。物理共享构树开销与两策略逻辑记账分开列示，不能据此声称 Beam 部署成本更低。",
        "",
        f"跨48池共有 {summary['candidate_slots']} 个候选响应槽（含 {summary['candidate_duplicates']} 个去重重复槽）；池内 candidate_id 重复数为 {summary['within_pool_duplicate_candidate_ids']}。其中 {summary['shared_visible_candidate_slots']} 个响应槽标记为两策略可见，包含 {summary['shared_accepted_candidates_with_numeric_value']} 个共享且有数值value的唯一候选、{summary['shared_deduplicated_slots_reusing_candidate_identity']} 个复用既有候选的重复槽，以及 {summary['shared_executed_observations']} 条已执行的共享工具观察。候选清单在池内只存一份，公共响应按同一 candidate_id 复用；两策略私有前沿产生的节点仅对相应策略可见。",
        "",
        "## 逐任务四 Seed 对照",
        "",
        "| 官方场景 | Greedy均值 | Beam均值 | B−G | 多父扩展池 |",
        "|---|---:|---:|---:|---:|",
        *[f"| {row['scenario_id']} | {row['greedy_mean']:.4f} | {row['beam_mean']:.4f} | {row['beam_minus_greedy']:+.4f} | {row['multi_parent_pools']}/4 |" for row in by_scenario_rows],
        "",
        "逐任务四 Seed 配对结果见 [`exp09-by-scenario.csv`](exp09-by-scenario.csv)；48 池的完整登记、Run 目录及回放核验见 [`exp09-pool-registry.csv`](exp09-pool-registry.csv)，原始 pool、paired result 与轨迹位于 `../EXP-09/pools/`。每个单池两个官方分数均由固定版本 ToolSandbox 评价器生成。",
        "",
        "此机制实验中，若两策略在同一共享树上得分不同，反映各自从相同候选/观察/value 图中选择了不同路径；不代表两种算法使用了相同的逻辑成本。物理建树调用由候选树构造共享，逻辑预算仍分策略核算。",
        "",
    ]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"run_records", "by_scenario"}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
