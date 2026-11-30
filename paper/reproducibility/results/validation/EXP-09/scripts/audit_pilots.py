from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def main() -> int:
    result_root = Path(__file__).resolve().parents[1]
    project_root = result_root.parents[2]
    sys.path.insert(0, str(project_root / "src"))
    from agent_eval.shared_pool import replay_pool

    pool_dirs = sorted(path for path in (result_root / "pilots").iterdir() if path.is_dir())
    registry: list[dict[str, Any]] = []
    equality: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for pool_dir in pool_dirs:
        pool = json.loads((pool_dir / "pool.json").read_text(encoding="utf-8"))
        first = replay_pool(pool)
        second = replay_pool(pool)
        if first != second:
            raise SystemExit(f"offline replay mismatch: {pool_dir.name}")
        if pool.get("status") != "complete":
            raise SystemExit(f"pilot pool is not complete: {pool_dir.name}")
        scene = pool["task"]["scenario_id"]
        seed = pool["seed"]
        candidate_rows = pool["candidate_responses"]
        duplicate_count = sum(row.get("decision") == "deduplicated" for row in candidate_rows)
        accepted = [row for row in candidate_rows if row.get("decision") == "accepted"]
        shared_candidate_count = 0
        for row in candidate_rows:
            if set(row.get("visible_by", [])) == {"greedy", "beam"}:
                shared_candidate_count += 1
                equality.append({
                    "equality_kind": "candidate_response",
                    "pool_id": pool_dir.name,
                    "parent_node_id": row["parent_id"],
                    "candidate_id": row["candidate_id"],
                    "response_sha256": digest(row["response"]),
                    "node_id": "",
                    "observation_sha256": "",
                    "value_response_sha256": "",
                    "value_score": "",
                    "consumers": "greedy|beam",
                    "same_stored_response": True,
                })
        shared_nodes = [node for node in pool["nodes"] if set(node.get("scored_by", [])) == {"greedy", "beam"}]
        for node in shared_nodes:
            parent_candidate = next((row for row in candidate_rows if row.get("node_id") == node["node_id"]), None)
            if parent_candidate is None or node.get("value_request") is None:
                raise SystemExit(f"shared node lacks linked candidate/value evidence: {pool_dir.name}/{node['node_id']}")
            equality.append({
                "equality_kind": "shared_node",
                "pool_id": pool_dir.name,
                "parent_node_id": node["parent_id"],
                "candidate_id": parent_candidate["candidate_id"],
                "response_sha256": digest(parent_candidate["response"]),
                "node_id": node["node_id"],
                "observation_sha256": digest(node.get("observation")),
                "value_response_sha256": digest(node["value_request"]["response"]),
                "value_score": node["score"],
                "consumers": "greedy|beam",
                "same_stored_response": True,
            })
        multi_parent_layers = {
            name: sum(
                row.get("event") == "select_top_b" and len(row.get("expanded_parents", [])) > 1
                for row in policy["frontier_history"]
            )
            for name, policy in pool["policies"].items()
        }
        for name, policy in pool["policies"].items():
            cost = policy["logical_policy_cost"]
            evaluation = policy.get("official_evaluation") or {}
            registry.append({
                "pool_id": pool_dir.name,
                "scenario_id": scene,
                "seed": seed,
                "result_type": "development_pilot_not_formal",
                "policy": name,
                "width": policy["width"],
                "execution_status": policy["execution_status"],
                "termination_reason": policy["termination_reason"],
                "official_similarity": evaluation.get("official_score"),
                "selected_node_id": policy.get("selected_node_id"),
                "selected_path_node_ids": json.dumps(policy.get("selected_path_node_ids"), ensure_ascii=False),
                "logical_llm_requests": cost["llm_requests"],
                "logical_tokens": cost["tokens"],
                "logical_tool_executions": cost["tool_executions"],
                "beam_multi_parent_layers": multi_parent_layers[name],
                "pool_physical_requests": pool["physical_build_cost"]["completion_requests"],
                "pool_physical_tokens": pool["physical_build_cost"]["known_tokens"],
                "pool_physical_tool_executions": pool["physical_build_cost"]["tool_executions"],
            })
        summary.append({
            "pool_id": pool_dir.name,
            "scenario_id": scene,
            "seed": seed,
            "model_ids": sorted({row.get("response", {}).get("model") for row in pool["model_requests"] if row.get("response", {}).get("model")}),
            "candidate_slots": len(candidate_rows),
            "accepted_unique_actions": len(accepted),
            "deduplicated_candidates": duplicate_count,
            "duplicate_rate": duplicate_count / len(candidate_rows) if candidate_rows else None,
            "shared_candidate_responses": shared_candidate_count,
            "shared_scored_nodes": len(shared_nodes),
            "beam_multi_parent_layers": multi_parent_layers["beam"],
            "greedy_similarity": pool["policies"]["greedy"].get("official_evaluation", {}).get("official_score"),
            "beam_similarity": pool["policies"]["beam"].get("official_evaluation", {}).get("official_score"),
            "selected_paths_equal": pool["policies"]["greedy"]["selected_path_node_ids"] == pool["policies"]["beam"]["selected_path_node_ids"],
            "replay_twice_equal": first == second,
            "replay_model_calls": 0,
            "replay_tool_calls": 0,
        })

    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(result_root / "pilot-run-registry.csv", registry)
    write_csv(result_root / "pilot-shared-equality.csv", equality)
    (result_root / "pilot-audit-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"pilot_pools": len(summary), "policy_evaluations": len(registry), "shared_evidence_rows": len(equality), "formal_pools": 0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
