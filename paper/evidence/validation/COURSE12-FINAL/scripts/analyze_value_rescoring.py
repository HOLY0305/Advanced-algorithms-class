from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
INPUT = HERE / "value-rescoring.csv"
OUTPUT = HERE / "value-rescoring-summary.json"
EXPECTED_SEEDS = {"17", "23", "31"}


def sign(value: float) -> int:
    return 1 if value > 0 else -1 if value < 0 else 0


def stable_order(first: float, second: float) -> int:
    """Return preference for first vs second, retaining creation order on ties."""
    difference = sign(first - second)
    return difference if difference else 1


def main() -> int:
    with INPUT.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 72 or any(row["status"] != "ok" for row in rows):
        raise SystemExit(f"expected 72 successful rescoring calls, found {len(rows)} rows")
    by_state: dict[tuple[str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    pair_states: dict[tuple[str, str, str], list[tuple[str, str]]] = defaultdict(list)
    costs = {"requests": len(rows), "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for row in rows:
        key = (row["run_id"], row["node_id"])
        by_state[key][row["rescore_seed"]] = row
        pair_states[(row["run_id"], row["parent_node_id"], row["depth"])].append(key)
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            if row[field]:
                costs[field] += int(row[field])
    if len(by_state) != 24 or any(set(seed_rows) != EXPECTED_SEEDS for seed_rows in by_state.values()):
        raise SystemExit("the rescoring set is not 24 states with seeds 17/23/31")

    state_summaries = []
    absolute_deviations = []
    for (run_id, node_id), seed_rows in by_state.items():
        values = [float(seed_rows[seed]["rescore_h"]) for seed in sorted(EXPECTED_SEEDS, key=int)]
        original = float(seed_rows["17"]["original_h"])
        absolute_deviations.extend(abs(value - original) for value in values)
        state_summaries.append({
            "run_id": run_id,
            "scenario_id": seed_rows["17"]["scenario_id"],
            "parent_node_id": seed_rows["17"]["parent_node_id"],
            "node_id": node_id,
            "depth": int(seed_rows["17"]["depth"]),
            "event_sequence": int(seed_rows["17"]["heuristic_event_sequence"]),
            "original_h": original,
            "seed_scores": {seed: float(seed_rows[seed]["rescore_h"]) for seed in sorted(EXPECTED_SEEDS, key=int)},
            "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values),
            "range": max(values) - min(values),
        })

    pairs = []
    pair_flip_count = 0
    seed_original_disagreement_count = 0
    for (run_id, parent_id, depth), keys in pair_states.items():
        unique = sorted(
            set(keys),
            key=lambda key: int(key[1].removeprefix("n")),
        )
        if len(unique) != 2:
            raise SystemExit(f"expected a sibling pair, got {len(unique)} states for {run_id}/{parent_id}")
        first, second = unique
        first_rows, second_rows = by_state[first], by_state[second]
        original_sign = stable_order(
            float(first_rows["17"]["original_h"]),
            float(second_rows["17"]["original_h"]),
        )
        signs = {
            seed: stable_order(float(first_rows[seed]["rescore_h"]), float(second_rows[seed]["rescore_h"]))
            for seed in sorted(EXPECTED_SEEDS, key=int)
        }
        flip = len(set(signs.values())) > 1
        pair_flip_count += int(flip)
        seed_original_disagreement_count += sum(value != original_sign for value in signs.values())
        pairs.append({
            "run_id": run_id,
            "scenario_id": first_rows["17"]["scenario_id"],
            "parent_node_id": parent_id,
            "depth": int(depth),
            "nodes": [first[1], second[1]],
            "original_order_sign": original_sign,
            "seed_order_signs": signs,
            "order_varied_across_seeds": flip,
        })

    report = {
        "states": state_summaries,
        "pairs": pairs,
        "state_count": len(state_summaries),
        "pair_count": len(pairs),
        "successful_rescoring_requests": costs["requests"],
        "token_cost": costs,
        "mean_state_sample_sd": statistics.mean(row["sample_sd"] for row in state_summaries),
        "max_state_sample_sd": max(row["sample_sd"] for row in state_summaries),
        "max_state_range": max(row["range"] for row in state_summaries),
        "mean_absolute_difference_from_original_h": statistics.mean(absolute_deviations),
        "sibling_pairs_with_seed_order_variation": pair_flip_count,
        "seed_pair_order_disagreements_from_original": seed_original_disagreement_count,
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"states", "pairs"}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
