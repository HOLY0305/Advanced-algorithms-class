from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


PROJECT = Path(r"F:\CLASS\高级算法")
RECOVERY = PROJECT / "results" / "validation" / "PROJECT-RECOVERY"
OUTPUT = Path(__file__).resolve().parents[1] / "value-state-selection.csv"

# This fixed stratum order is independent of run scores and h outputs.
STRATA = (
    "STATE_DEPENDENCY",
    "TEN_DISTRACTION_TOOLS",
    "TOOL_NAME_SCRAMBLED",
    "TOOL_DESCRIPTION_SCRAMBLED",
    "ARG_DESCRIPTION_SCRAMBLED",
    "ARG_TYPE_SCRAMBLED",
)


def load_registry() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for filename in ("core53-run-registry.csv", "extended233-run-registry.csv"):
        with (RECOVERY / filename).open(encoding="utf-8-sig", newline="") as stream:
            rows.extend(
                row
                for row in csv.DictReader(stream)
                if row.get("condition") == "B-S" and row.get("run_id")
            )
    return rows


def siblings_for(row: dict[str, str]) -> tuple[list[dict], dict[str, dict]]:
    trajectory = Path(row["run_path"]) / "trajectory.jsonl"
    events = [json.loads(line) for line in trajectory.open(encoding="utf-8")]
    scores = [event for event in events if event.get("event_type") == "heuristic_score"]
    grouped: dict[tuple[str | None, int | None], list[dict]] = defaultdict(list)
    for event in scores:
        grouped[(event.get("parent_node_id"), event.get("step"))].append(event)
    candidate_groups = sorted(
        (items for items in grouped.values() if len(items) >= 2),
        key=lambda items: min(int(event["sequence"]) for event in items),
    )
    contexts = {
        event.get("node_id"): event
        for event in events
        if event.get("event_type") == "model_context"
        and event.get("payload", {}).get("phase") == "heuristic"
    }
    if not candidate_groups:
        return [], contexts
    return sorted(candidate_groups[0], key=lambda event: int(event["sequence"]))[:2], contexts


def main() -> None:
    registry = load_registry()
    cache: dict[str, tuple[list[dict], dict[str, dict]]] = {}
    eligible: list[dict[str, str]] = []
    for row in sorted(registry, key=lambda item: item["scenario_id"]):
        pair, _ = cache.setdefault(row["run_id"], siblings_for(row))
        if len(pair) == 2:
            eligible.append(row)

    selected: list[tuple[str, dict[str, str]]] = []
    used_scenarios: set[str] = set()
    for stratum in STRATA:
        count = 0
        for row in eligible:
            if count == 2:
                break
            if stratum not in row.get("categories", "").split("|"):
                continue
            if row["scenario_id"] in used_scenarios:
                continue
            selected.append((stratum, row))
            used_scenarios.add(row["scenario_id"])
            count += 1
    if len(selected) != 12:
        raise SystemExit(f"fixed strata selected {len(selected)} scenarios, expected 12")

    columns = (
        "stratum",
        "scenario_id",
        "run_id",
        "parent_node_id",
        "depth",
        "node_id",
        "heuristic_event_sequence",
        "model_context_sequence",
        "original_h",
        "original_rationale",
        "original_context_seed",
        "public_messages_json",
    )
    out: list[dict[str, object]] = []
    for stratum, row in selected:
        pair, contexts = siblings_for(row)
        if len(pair) != 2:
            raise SystemExit(f"selected sibling pair disappeared: {row['scenario_id']}")
        for score_event in pair:
            context = contexts.get(score_event.get("node_id"))
            if context is None:
                raise SystemExit(f"missing public heuristic model_context: {row['run_id']}/{score_event.get('node_id')}")
            payload = score_event.get("payload", {})
            context_payload = context.get("payload", {})
            out.append(
                {
                    "stratum": stratum,
                    "scenario_id": row["scenario_id"],
                    "run_id": row["run_id"],
                    "parent_node_id": score_event.get("parent_node_id"),
                    "depth": score_event.get("step"),
                    "node_id": score_event.get("node_id"),
                    "heuristic_event_sequence": score_event["sequence"],
                    "model_context_sequence": context["sequence"],
                    "original_h": payload.get("score"),
                    "original_rationale": payload.get("rationale"),
                    "original_context_seed": context_payload.get("seed"),
                    "public_messages_json": json.dumps(
                        context_payload.get("messages", []),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                }
            )

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(out)
    print(json.dumps({"selected_scenarios": len(selected), "selected_states": len(out), "output": str(OUTPUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
