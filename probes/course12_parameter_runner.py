from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_ROOT))

from agent_eval.cli import _execute_task
from agent_eval.config import load_config


COURSE_DIR = SRC_ROOT.parent / "results" / "validation" / "COURSE12-FINAL"
BASE_CONFIG = SRC_ROOT / "configs" / "course12-search-base.yaml"
MATRIX = COURSE_DIR / "parameter-matrix.csv"
REGISTRY = COURSE_DIR / "parameter-run-registry.csv"
REGISTRY_FIELDS = [
    "slot_id", "attempt", "source_sha", "scenario_id", "condition", "seed", "run_id", "run_path",
    "status", "execution_status", "termination_reason", "error_type", "error_phase", "native_score",
    "task_success", "selected_path_tool_executions", "selected_path_tokens", "all_exploration_llm_requests",
    "all_exploration_tokens", "all_exploration_tool_executions", "candidate_slots_generated",
    "candidate_nodes_created", "candidate_duplicates", "nodes_expanded", "nodes_pruned", "actual_max_depth",
    "finished_at_utc",
]


def key_from_env_file(config_key_name: str) -> str:
    for line in (SRC_ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        if name.strip() == config_key_name:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"\"", "'"}:
                value = value[1:-1]
            if value:
                return value
    raise RuntimeError(f"{config_key_name} not found or empty in src/.env")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, content: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(content)
        stream.flush()
        os.fsync(stream.fileno())


def update_matrix(matrix_rows: list[dict[str, str]]) -> None:
    fields = list(matrix_rows[0])
    write_rows(MATRIX, matrix_rows, fields)


def frozen_source_sha() -> str:
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=SRC_ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=SRC_ROOT, text=True).strip()
    if branch != "feat/course12-final-closure" or dirty:
        raise RuntimeError("formal matrix requires a clean feat/course12-final-closure worktree")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SRC_ROOT, text=True).strip()


def load_run(run_id: str | None, run_path: str | None, results_root: Path) -> dict[str, Any]:
    if not run_id or not run_path:
        return {}
    path = results_root / run_path / "result.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def run_row(slot: dict[str, str], attempt: int, source_sha: str, config, api_key: str) -> dict[str, Any]:
    execution = _execute_task(config, api_key)
    result = load_run(execution.run_id, execution.run_path, config.results_root)
    search = result.get("search_metrics") or {}
    all_cost = search.get("all_exploration_cost") or {}
    selected_cost = search.get("selected_path_cost") or {}
    metrics = result.get("metrics") or {}
    if execution.native_score is not None:
        status = "scored"
    elif execution.execution_status == "error":
        status = "technical_error"
    else:
        status = "unscored"
    return {
        "slot_id": slot["slot_id"],
        "attempt": attempt,
        "source_sha": source_sha,
        "scenario_id": slot["scenario_id"],
        "condition": slot["condition"],
        "seed": slot["seed"],
        "run_id": execution.run_id or "",
        "run_path": execution.run_path or "",
        "status": status,
        "execution_status": execution.execution_status,
        "termination_reason": execution.termination_reason or "",
        "error_type": execution.error_type or "",
        "error_phase": execution.error_phase or "",
        "native_score": "" if execution.native_score is None else execution.native_score,
        "task_success": "" if execution.task_success is None else execution.task_success,
        "selected_path_tool_executions": selected_cost.get("tool_executions", metrics.get("tool_executions", "")),
        "selected_path_tokens": selected_cost.get("tokens", ""),
        "all_exploration_llm_requests": all_cost.get("llm_requests", metrics.get("llm_requests", "")),
        "all_exploration_tokens": all_cost.get("tokens", (metrics.get("tokens") or {}).get("total", "")),
        "all_exploration_tool_executions": all_cost.get("tool_executions", metrics.get("tool_executions", "")),
        "candidate_slots_generated": search.get("candidate_slots_generated", ""),
        "candidate_nodes_created": search.get("candidate_nodes_created", ""),
        "candidate_duplicates": search.get("candidate_duplicates", ""),
        "nodes_expanded": search.get("nodes_expanded", ""),
        "nodes_pruned": search.get("nodes_pruned", ""),
        "actual_max_depth": metrics.get("steps", ""),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the frozen COURSE-12 parameter matrix sequentially.")
    parser.add_argument("--max-slots", type=int, help="run at most this many currently eligible slots")
    parser.add_argument("--retry-technical", action="store_true", help="add a new attempt only for prior technical-error slots")
    args = parser.parse_args()
    if args.max_slots is not None and args.max_slots <= 0:
        raise SystemExit("--max-slots must be positive")

    matrix_rows = rows(MATRIX)
    if len(matrix_rows) != 140 or len({row["slot_id"] for row in matrix_rows}) != 140:
        raise SystemExit("the frozen matrix must contain exactly 140 unique slots")
    prior = rows(REGISTRY) if REGISTRY.exists() else []
    latest: dict[str, dict[str, str]] = {}
    attempts: dict[str, int] = {}
    for record in prior:
        latest[record["slot_id"]] = record
        attempts[record["slot_id"]] = max(attempts.get(record["slot_id"], 0), int(record["attempt"]))

    eligible = []
    for slot in matrix_rows:
        previous = latest.get(slot["slot_id"])
        if previous is None:
            eligible.append(slot)
        elif args.retry_technical and previous["status"] == "technical_error":
            eligible.append(slot)
    if args.max_slots is not None:
        eligible = eligible[:args.max_slots]
    if not eligible:
        print(json.dumps({"eligible_slots": 0, "message": "no unrun or explicitly retryable slots"}))
        return 0

    base = load_config(BASE_CONFIG)
    api_key = key_from_env_file(base.api_key_env)
    source_sha = frozen_source_sha()
    current_records = list(prior)
    completed_here = 0
    consecutive_connection_errors = 0
    for slot in eligible:
        condition = slot["condition"]
        config = replace(
            base,
            task_id=slot["scenario_id"],
            seed=int(slot["seed"]),
            branch_factor=int(slot["branch_factor"]),
            beam_width=int(slot["beam_width"]),
            max_depth=int(slot["max_depth"]),
            max_steps=int(slot["max_depth"]),
            max_total_tokens=int(slot["max_total_tokens"]),
            max_llm_requests=int(slot["max_llm_requests"]),
            max_tool_executions=int(slot["max_tool_executions"]),
        )
        attempt = attempts.get(slot["slot_id"], 0) + 1
        record = run_row(slot, attempt, source_sha, config, api_key)
        current_records.append(record)
        attempts[slot["slot_id"]] = attempt
        latest[slot["slot_id"]] = {key: str(value) for key, value in record.items()}
        slot["status"] = record["status"]
        slot["run_id"] = record["run_id"]
        update_matrix(matrix_rows)
        write_rows(REGISTRY, current_records, REGISTRY_FIELDS)
        completed_here += 1
        if record["termination_reason"] == "model_connection_error":
            consecutive_connection_errors += 1
        else:
            consecutive_connection_errors = 0
        print(json.dumps({"slot": slot["slot_id"], "run_id": record["run_id"], "status": record["status"],
                          "score": record["native_score"], "termination_reason": record["termination_reason"]}, ensure_ascii=False), flush=True)
        if consecutive_connection_errors >= 3:
            print("stopping after three consecutive model connection errors", flush=True)
            break
    api_key = ""
    print(json.dumps({"attempts_added": completed_here, "total_attempts": len(current_records), "registry": str(REGISTRY)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
