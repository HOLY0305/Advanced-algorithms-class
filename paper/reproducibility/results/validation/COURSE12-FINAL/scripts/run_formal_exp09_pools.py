from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "src"
OUTPUT_ROOT = ROOT / "results" / "validation" / "EXP-09" / "pools"
REGISTRY = Path(__file__).resolve().parents[1] / "exp09-pool-registry.csv"
SEED_SET = (17, 23, 31, 47)
SCENARIOS = (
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
)
FIELDS = [
    "scenario_id", "seed", "source_sha", "pool_id", "pool_path", "status", "cli_exit_code",
    "score_greedy", "score_beam", "greedy_execution_status", "beam_execution_status",
    "physical_completion_requests", "physical_known_tokens", "physical_unknown_token_requests",
    "physical_tool_executions", "candidate_slots", "candidate_duplicates", "unique_nodes",
    "shared_candidates_visible_by_both", "shared_nodes_scored_by_both", "multi_parent_expansion",
    "replay_verified", "error_type", "completed_at_utc",
]


def read_key(name: str) -> str:
    for line in (SRC / ".env").read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip() == name:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if value:
                return value
    raise RuntimeError(f"{name} not found or empty in src/.env")


def frozen_source_sha() -> str:
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=SRC, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=SRC, text=True).strip()
    if branch != "feat/course12-final-closure" or dirty:
        raise RuntimeError("EXP-09 pools require a clean feat/course12-final-closure worktree")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SRC, text=True).strip()


def csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def comparable_cost(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    # replay_pool recomputes realized usage, while the stored policy record also
    # carries the configured budget. Compare only the realized counters.
    fields = ("llm_requests", "input_tokens", "output_tokens", "tokens", "known_tokens", "unknown_token_requests", "tool_executions")
    return {key: value.get(key) for key in fields}


def save_registry(rows: list[dict[str, Any]]) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def pool_record(scenario: str, seed: int, source_sha: str, pool_dir: Path, exit_code: int, error_type: str = "") -> dict[str, Any]:
    pool_file = pool_dir / "pool.json"
    if not pool_file.is_file():
        return {
            "scenario_id": scenario, "seed": seed, "source_sha": source_sha,
            "pool_id": f"course12_{scenario}__seed{seed}", "pool_path": str(pool_dir),
            "status": "technical_error", "cli_exit_code": exit_code, "score_greedy": "", "score_beam": "",
            "greedy_execution_status": "", "beam_execution_status": "", "physical_completion_requests": "",
            "physical_known_tokens": "", "physical_unknown_token_requests": "", "physical_tool_executions": "",
            "candidate_slots": "", "candidate_duplicates": "", "unique_nodes": "",
            "shared_candidates_visible_by_both": "", "shared_nodes_scored_by_both": "", "multi_parent_expansion": "",
            "replay_verified": False, "error_type": error_type or "MissingPoolJson", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    pool = json.loads(pool_file.read_text(encoding="utf-8"))
    paired_path = pool_dir / "paired-result.json"
    paired = json.loads(paired_path.read_text(encoding="utf-8")) if paired_path.is_file() else {}
    policies = pool.get("policies") or {}
    scores = {}
    statuses = {}
    for name in ("greedy", "beam"):
        evaluation = (policies.get(name) or {}).get("official_evaluation") or {}
        scores[name] = evaluation.get("official_score", "")
        statuses[name] = (policies.get(name) or {}).get("execution_status", "")
    nodes = pool.get("nodes") or []
    node_ids = [node.get("node_id") for node in nodes]
    if len(node_ids) != len(set(node_ids)):
        error_type = "DuplicateNodeId"
    scored_both = sum(set(node.get("scored_by") or []) == {"greedy", "beam"} for node in nodes)
    candidates = pool.get("candidate_responses") or []
    visible_candidates_both = sum(set(candidate.get("visible_by") or []) == {"greedy", "beam"} for candidate in candidates)
    layer_parents: dict[int, set[str]] = {}
    for node in nodes:
        if node.get("parent_id") and node.get("action") is not None:
            layer_parents.setdefault(int(node.get("depth", 0)), set()).add(str(node["parent_id"]))
    multi_parent = any(len(parents) >= 2 for parents in layer_parents.values())
    duplicates = sum(candidate.get("decision") == "deduplicated" for candidate in candidates)
    candidate_slots = len(candidates)
    physical = pool.get("physical_build_cost") or {}
    status = pool.get("status", "unknown")
    replay_ok = False
    try:
        from agent_eval.shared_pool import replay_pool
        replay = replay_pool(pool)
        replay_ok = all(
            replay[name].get("selected_path_node_ids") == (policies.get(name) or {}).get("selected_path_node_ids")
            and comparable_cost(replay[name].get("logical_policy_cost"))
            == comparable_cost((policies.get(name) or {}).get("logical_policy_cost"))
            for name in ("greedy", "beam")
        )
    except Exception as exc:
        error_type = type(exc).__name__
    complete_scores = scores["greedy"] is not None and scores["greedy"] != "" and scores["beam"] is not None and scores["beam"] != ""
    if exit_code != 0 or status != "complete" or not complete_scores:
        status = "technical_error" if status == "complete" else status
    elif not replay_ok:
        status = "replay_mismatch"
        error_type = error_type or "ReplayMismatch"
    return {
        "scenario_id": scenario, "seed": seed, "source_sha": source_sha,
        "pool_id": f"course12_{scenario}__seed{seed}", "pool_path": str(pool_dir), "status": status,
        "cli_exit_code": exit_code, "score_greedy": scores["greedy"], "score_beam": scores["beam"],
        "greedy_execution_status": statuses["greedy"], "beam_execution_status": statuses["beam"],
        "physical_completion_requests": physical.get("completion_requests", ""),
        "physical_known_tokens": physical.get("known_tokens", ""),
        "physical_unknown_token_requests": physical.get("unknown_token_requests", ""),
        "physical_tool_executions": physical.get("tool_executions", ""), "candidate_slots": candidate_slots,
        "candidate_duplicates": duplicates, "unique_nodes": len(nodes),
        "shared_candidates_visible_by_both": visible_candidates_both, "shared_nodes_scored_by_both": scored_both,
        "multi_parent_expansion": multi_parent, "replay_verified": replay_ok,
        "error_type": error_type, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all frozen EXP-09 12-scenario × 4-seed shared pools sequentially.")
    parser.add_argument("--max-pools", type=int, help="limit this invocation while retaining frozen order")
    args = parser.parse_args()
    if args.max_pools is not None and args.max_pools <= 0:
        raise SystemExit("--max-pools must be positive")
    source_sha = frozen_source_sha()
    prior = csv_rows(REGISTRY)
    latest = {(row["scenario_id"], int(row["seed"])): row for row in prior}
    pending = [(scenario, seed) for scenario in SCENARIOS for seed in SEED_SET if (scenario, seed) not in latest]
    if args.max_pools is not None:
        pending = pending[:args.max_pools]
    if not pending:
        print(json.dumps({"pending": 0, "message": "all 48 frozen slots are registered"}))
        return 0

    sys.path.insert(0, str(SRC))
    from agent_eval.config import load_config
    config = load_config(SRC / "configs" / "exp09-shared-pool.yaml")
    key = read_key(config.api_key_env)
    env = os.environ.copy()
    env[config.api_key_env] = key
    try:
        records = list(prior)
        for scenario, seed in pending:
            pool_id = f"course12_{scenario}__seed{seed}"
            pool_dir = OUTPUT_ROOT / pool_id
            if pool_dir.exists() and any(pool_dir.iterdir()):
                record = pool_record(scenario, seed, source_sha, pool_dir, 0, "ExistingEvidenceNotOverwritten")
                if record["status"] == "technical_error":
                    record["error_type"] = "ExistingEvidenceNotOverwritten"
                records.append(record)
                save_registry(records)
                print(json.dumps({"slot": pool_id, "status": record["status"], "recovered_existing": True}, ensure_ascii=False), flush=True)
                continue
            command = [
                str(SRC / ".venv" / "Scripts" / "python.exe"), "-m", "agent_eval.shared_pool",
                "--config", "configs/exp09-shared-pool.yaml", "--task-id", scenario,
                "--seed", str(seed), "--output-dir", str(pool_dir),
            ]
            completed = subprocess.run(command, cwd=SRC, env=env, text=True, capture_output=True, check=False)
            error_type = ""
            summary_line = ""
            for line in reversed(completed.stdout.splitlines()):
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if parsed.get("scenario_id") == scenario:
                    summary_line = line
                    break
            if completed.returncode != 0 and not (pool_dir / "pool.json").exists():
                pool_dir.mkdir(parents=True, exist_ok=True)
                error_type = "CliExitWithoutPool"
                safe_stderr = completed.stderr.replace(key, "[REDACTED]").strip()
                (pool_dir / "failure.json").write_text(json.dumps({
                    "scenario_id": scenario, "seed": seed, "source_sha": source_sha,
                    "exit_code": completed.returncode, "error_type": error_type,
                    "stderr_redacted": safe_stderr,
                }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            record = pool_record(scenario, seed, source_sha, pool_dir, completed.returncode, error_type)
            records.append(record)
            save_registry(records)
            print(json.dumps({"slot": pool_id, "status": record["status"], "exit_code": completed.returncode,
                              "scores": [record["score_greedy"], record["score_beam"]],
                              "physical_requests": record["physical_completion_requests"],
                              "multi_parent": record["multi_parent_expansion"], "replay_verified": record["replay_verified"],
                              "summary": summary_line}, ensure_ascii=False), flush=True)
    finally:
        env.pop(config.api_key_env, None)
        key = ""
        os.environ.pop(config.api_key_env, None)
    print(json.dumps({"registered_slots": len(csv_rows(REGISTRY)), "registered_runs": str(REGISTRY)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
