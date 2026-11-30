from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INPUT = DATA / "m2-full-leaf-evaluation-semantic" / "candidate-evaluations.jsonl"
OUT = DATA / "m2-full-leaf-evaluation-semantic" / "estimate-distribution.json"


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = ((start + 1) + end) / 2
        for position in range(start, end):
            ranks[order[position]] = average
        start = end
    return ranks


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2:
        return None
    mx, my = sum(x) / len(x), sum(y) / len(y)
    dx, dy = [v - mx for v in x], [v - my for v in y]
    denominator = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    return sum(a * b for a, b in zip(dx, dy)) / denominator if denominator else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = []
    for row in rows:
        score = (row.get("evaluation") or {}).get("score")
        source = row.get("evaluation_source")
        if score is None:
            score = row.get("recorded_selected_score")
        if score is None or row.get("h") is None:
            continue
        scored.append({**row, "score_used": float(score), "score_source": source or "unavailable"})
    high = [row for row in scored if float(row["h"]) >= 0.8]
    high_spearman = pearson(average_ranks([float(row["h"]) for row in high]), average_ranks([float(row["score_used"]) for row in high]))
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        groups[row["score_source"]].append(row)
    kind_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        kind_groups[row["candidate_kind"]].append(row)

    def detail(sample: list[dict[str, Any]]) -> dict[str, Any]:
        values = [float(row["score_used"]) for row in sample]
        high_values = [row for row in sample if float(row["h"]) >= 0.8]
        high_scores = [float(row["score_used"]) for row in high_values]
        return {
            "scored_nodes": len(sample),
            "high_h_nodes": len(high_values),
            "high_h_score_eq_1_count": sum(value == 1.0 for value in high_scores),
            "high_h_score_eq_1_rate": sum(value == 1.0 for value in high_scores) / len(high_scores) if high_scores else None,
            "high_h_score_lt_0_5_count": sum(value < 0.5 for value in high_scores),
            "high_h_score_lt_0_5_rate": sum(value < 0.5 for value in high_scores) / len(high_scores) if high_scores else None,
            "high_h_score_mean": sum(high_scores) / len(high_scores) if high_scores else None,
            "high_h_spearman_average_ranks": pearson(average_ranks([float(row["h"]) for row in high_values]), average_ranks(high_scores)) if len(high_values) >= 2 else None,
        }

    return {
        "candidate_endpoint_rows": len(rows),
        "scored_unique_endpoint_nodes": len(scored),
        "unscored_endpoint_nodes": len(rows) - len(scored),
        "scored_by_source": {key: detail(value) for key, value in groups.items()},
        "scored_by_candidate_kind": {key: detail(value) for key, value in kind_groups.items()},
        "all_scored": detail(scored),
        "high_h_subset": {
            "definition": "h >= 0.8",
            "n": len(high),
            "official_similarity_eq_1_count": sum(float(row["score_used"]) == 1.0 for row in high),
            "official_similarity_eq_1_rate": sum(float(row["score_used"]) == 1.0 for row in high) / len(high) if high else None,
            "official_similarity_lt_0_5_count": sum(float(row["score_used"]) < 0.5 for row in high),
            "official_similarity_lt_0_5_rate": sum(float(row["score_used"]) < 0.5 for row in high) / len(high) if high else None,
            "official_similarity_mean": sum(float(row["score_used"]) for row in high) / len(high) if high else None,
            "spearman_average_ranks": high_spearman,
            "rank_tie_note": "Spearman is Pearson correlation of average ranks; tied h and official scores receive average ranks.",
        },
        "provenance_note": "A node score comes from exact/normalized replay official evaluation or its original recorded score when that node was selected. The 62 scored rows are unique terminal endpoints across 45 complete trees, not independent task samples; 3 endpoints remain unscored because exact replay did not match.",
    }


def main() -> None:
    rows = [json.loads(line) for line in INPUT.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = summarize(rows)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
