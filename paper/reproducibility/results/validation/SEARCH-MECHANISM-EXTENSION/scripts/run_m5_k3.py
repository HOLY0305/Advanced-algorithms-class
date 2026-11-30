from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


SRC = Path(r"F:\CLASS\高级算法\src")
ROOT = Path(r"F:\CLASS\高级算法\results\validation\SEARCH-MECHANISM-EXTENSION")
CONFIG = ROOT / "data" / "configs" / "m5-k3-run-base.yaml"
OUTPUT_ROOT = ROOT / "data" / "m5-k3-pools"
REGISTRY = ROOT / "data" / "m5-k3-run-registry.jsonl"
SCENARIO_CONFIG = SRC / "configs" / "exp09-fixed-12-subset.yaml"
SEEDS = [17, 23, 31, 47]


def scenarios_from_frozen_config() -> list[str]:
    import yaml

    payload = yaml.safe_load(SCENARIO_CONFIG.read_text(encoding="utf-8"))
    return [item["id"] for item in payload["scenarios"]]


def append_registry(record: dict[str, object]) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    if not os.environ.get("AGENT_EVAL_MODEL_API_KEY", "").strip():
        raise RuntimeError("AGENT_EVAL_MODEL_API_KEY must be present in this process")
    if not CONFIG.exists():
        raise FileNotFoundError(CONFIG)
    if not SCENARIO_CONFIG.exists():
        raise FileNotFoundError(SCENARIO_CONFIG)
    if REGISTRY.exists():
        raise FileExistsError(f"refusing to append over an existing registry: {REGISTRY}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    scenarios = scenarios_from_frozen_config()
    planned = [(scenario, seed) for scenario in scenarios for seed in SEEDS]
    if len(planned) != 48 or len(set(planned)) != 48:
        raise ValueError("frozen k=3 plan must contain 48 unique scenario-seed cells")
    planned_record = {
        "record_type": "plan",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(CONFIG),
        "scenario_source": str(SCENARIO_CONFIG),
        "scenario_ids": scenarios,
        "seeds": SEEDS,
        "planned_trees": len(planned),
        "model_api_key_value_recorded": False,
    }
    append_registry(planned_record)

    failed = 0
    for index, (scenario, seed) in enumerate(planned, start=1):
        output_dir = OUTPUT_ROOT / f"{scenario}__seed{seed}"
        if output_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing pool: {output_dir}")
        stdout_path = ROOT / "data" / f"m5-k3-{scenario}__seed{seed}.stdout.log"
        started = datetime.now(timezone.utc).isoformat()
        append_registry({
            "record_type": "run_started",
            "index": index,
            "scenario_id": scenario,
            "seed": seed,
            "output_dir": str(output_dir),
            "started_at": started,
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
        stdout_path.write_text(result.stdout, encoding="utf-8")
        paired_path = output_dir / "paired-result.json"
        run_record: dict[str, object] = {
            "record_type": "run_finished",
            "index": index,
            "scenario_id": scenario,
            "seed": seed,
            "output_dir": str(output_dir),
            "stdout_path": str(stdout_path),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "returncode": result.returncode,
            "paired_result_exists": paired_path.exists(),
        }
        if paired_path.exists():
            pair = json.loads(paired_path.read_text(encoding="utf-8"))
            run_record["pool_status"] = pair.get("pool_status")
            run_record["policy_statuses"] = {
                name: policy.get("execution_status") for name, policy in pair.get("policies", {}).items()
            }
            run_record["scores"] = {
                name: (policy.get("official_evaluation") or {}).get("official_score")
                for name, policy in pair.get("policies", {}).items()
            }
        if result.returncode != 0 or not paired_path.exists():
            failed += 1
            run_record["status"] = "error"
        else:
            run_record["status"] = "completed"
        append_registry(run_record)
        print(json.dumps({
            "index": index,
            "planned": len(planned),
            "scenario_id": scenario,
            "seed": seed,
            "status": run_record["status"],
            "returncode": result.returncode,
        }, ensure_ascii=False), flush=True)

    print(json.dumps({"planned": len(planned), "failed": failed, "registry": str(REGISTRY)}, ensure_ascii=False), flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
