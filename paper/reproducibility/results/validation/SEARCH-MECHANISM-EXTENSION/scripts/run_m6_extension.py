from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


SRC = Path(r"F:\CLASS\高级算法\src")
ROOT = Path(r"F:\CLASS\高级算法\results\validation\SEARCH-MECHANISM-EXTENSION")
CONFIG = ROOT / "data" / "configs" / "m6-extension-k2-run-base.yaml"
OUTPUT_ROOT = ROOT / "data" / "m6-extension-pools-runs"
REGISTRY = ROOT / "data" / "m6-extension-run-registry.jsonl"
SCENARIOS = [
    "cellular_off",
    "find_thanksgiving_timestamp",
    "search_phone_number_with_name",
    "add_reminder_content_and_week_delta_and_time",
    "find_days_till_holiday_wifi_off",
    "send_message_with_contact_content_cellular_off_alt",
    "turn_on_location_low_battery_mode_implicit",
    "modify_contact_with_message_recency_alt",
    "modify_reminder_with_recency_latest_alt",
    "add_contact_with_name_and_phone_number_3_distraction_tools",
    "add_reminder_content_and_date_and_time_3_distraction_tools",
    "find_days_till_holiday_wifi_off_3_distraction_tools",
]
SEEDS = [17, 23]


def append_record(record: dict[str, object]) -> None:
    with REGISTRY.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    if not os.environ.get("AGENT_EVAL_MODEL_API_KEY", "").strip():
        raise RuntimeError("AGENT_EVAL_MODEL_API_KEY must be present in this process")
    if not CONFIG.exists():
        raise FileNotFoundError(CONFIG)
    if REGISTRY.exists():
        raise FileExistsError("refusing to append over an existing M6 output registry")
    if OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()):
        raise FileExistsError("refusing to overwrite an existing M6 pool")
    OUTPUT_ROOT.mkdir(parents=True)
    planned = [(scenario, seed) for scenario in SCENARIOS for seed in SEEDS]
    if len(planned) != 24 or len(set(planned)) != 24:
        raise ValueError("M6 plan must contain 24 unique scenario-seed cells")
    append_record({
        "record_type": "plan",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(CONFIG),
        "scenario_ids": SCENARIOS,
        "seeds": SEEDS,
        "trees_planned": len(planned),
        "model_api_key_value_recorded": False,
    })
    errors = 0
    for index, (scenario, seed) in enumerate(planned, start=1):
        output_dir = OUTPUT_ROOT / f"{scenario}__seed{seed}"
        log_path = ROOT / "data" / f"m6-extension-{scenario}__seed{seed}.stdout.log"
        if output_dir.exists():
            raise FileExistsError(f"refusing to overwrite pool: {output_dir}")
        append_record({
            "record_type": "run_started",
            "index": index,
            "scenario_id": scenario,
            "seed": seed,
            "output_dir": str(output_dir),
            "started_at": datetime.now(timezone.utc).isoformat(),
        })
        command = [
            sys.executable,
            "-m",
            "agent_eval.shared_pool",
            "--config",
            str(CONFIG),
            "--task-id",
            scenario,
            "--seed",
            str(seed),
            "--output-dir",
            str(output_dir),
        ]
        result = subprocess.run(
            command,
            cwd=SRC,
            env=os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        log_path.write_text(result.stdout, encoding="utf-8")
        pair_path = output_dir / "paired-result.json"
        record: dict[str, object] = {
            "record_type": "run_finished",
            "index": index,
            "scenario_id": scenario,
            "seed": seed,
            "output_dir": str(output_dir),
            "stdout_path": str(log_path),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "returncode": result.returncode,
            "paired_result_exists": pair_path.exists(),
        }
        if pair_path.exists():
            paired = json.loads(pair_path.read_text(encoding="utf-8"))
            record["pool_status"] = paired.get("pool_status")
            record["policy_statuses"] = {name: policy.get("execution_status") for name, policy in paired.get("policies", {}).items()}
            record["scores"] = {name: (policy.get("official_evaluation") or {}).get("official_score") for name, policy in paired.get("policies", {}).items()}
        record["status"] = "completed" if result.returncode == 0 and pair_path.exists() else "error"
        errors += record["status"] == "error"
        append_record(record)
        print(json.dumps({"index": index, "planned": len(planned), "scenario_id": scenario, "seed": seed, "status": record["status"], "returncode": result.returncode}, ensure_ascii=False), flush=True)
    print(json.dumps({"planned": len(planned), "errors": errors, "registry": str(REGISTRY)}, ensure_ascii=False), flush=True)
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
