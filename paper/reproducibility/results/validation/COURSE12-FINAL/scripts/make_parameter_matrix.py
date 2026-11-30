from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / "results" / "validation" / "COURSE12-FINAL" / "parameter-matrix.csv"
SCENARIOS = [
    "get_wifi",
    "add_contact_with_name_and_phone_number",
    "send_message_with_contact_content_cellular_off",
    "turn_on_cellular_low_battery_mode",
    "add_reminder_content_and_date_and_time",
    "remove_contact_by_phone",
    "update_contact_relationship_with_relationship",
    "modify_contact_with_message_recency",
    "search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled",
    "remove_reminder_with_recency_latest_alt_3_distraction_tools",
]
SEEDS = [17, 23]
CONDITIONS = [
    ("BASE", 2, 4, 48),
    ("K1", 1, 4, 48),
    ("K3", 3, 4, 48),
    ("D2", 2, 2, 48),
    ("D6", 2, 6, 48),
    ("B12", 2, 4, 12),
    ("B24", 2, 4, 24),
]


def rows():
    index = 0
    for scenario_id in SCENARIOS:
        for seed in SEEDS:
            for condition, branch_factor, max_depth, max_requests in CONDITIONS:
                index += 1
                yield {
                    "slot_index": index,
                    "slot_id": f"{condition}__{scenario_id}__seed{seed}",
                    "condition": condition,
                    "scenario_id": scenario_id,
                    "seed": seed,
                    "planner": "beam",
                    "branch_factor": branch_factor,
                    "beam_width": 2,
                    "max_depth": max_depth,
                    "max_total_tokens": 64000,
                    "max_llm_requests": max_requests,
                    "max_tool_executions": 32,
                    "model_alias": "route-a1-qwen3-vl-8b",
                    "temperature": 0.7,
                    "scenario_seed": 0,
                    "candidate_method": "independent",
                    "candidate_gate": "schema_only",
                    "finish_policy": "original",
                    "status": "planned",
                    "run_id": "",
                }


def main() -> int:
    items = list(rows())
    if len(items) != 140 or len({item["slot_id"] for item in items}) != 140:
        raise SystemExit("frozen parameter matrix is not 140 unique slots")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    print(f"planned_slots={len(items)} path={OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
