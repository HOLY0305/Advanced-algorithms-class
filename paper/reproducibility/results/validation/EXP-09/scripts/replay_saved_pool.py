from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline replay of saved EXP-09 strategy frontiers")
    parser.add_argument("pool_json", type=Path)
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(project_root / "src"))
    from agent_eval.shared_pool import replay_pool

    pool = json.loads(args.pool_json.read_text(encoding="utf-8"))
    first = replay_pool(pool)
    second = replay_pool(pool)
    if first != second:
        print("offline replay was not deterministic", file=sys.stderr)
        return 1
    if pool.get("status") not in {"complete", "completed_with_errors"}:
        print(f"pool is not finalized: {pool.get('status')}", file=sys.stderr)
        return 2
    report = {
        "pool": str(args.pool_json.resolve()),
        "scenario_id": pool["task"]["scenario_id"],
        "seed": pool["seed"],
        "model_calls": 0,
        "tool_calls": 0,
        "repeated_replay_equal": True,
        "policies": {
            name: {
                "selected_node_id": value["selected_node_id"],
                "selected_path_node_ids": value["selected_path_node_ids"],
                "logical_policy_cost": value["logical_policy_cost"],
                "recorded_official_evaluation": value["recorded_official_evaluation"],
            }
            for name, value in first.items()
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
