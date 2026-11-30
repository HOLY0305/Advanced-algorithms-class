from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


def main() -> int:
    result_root = Path(__file__).resolve().parents[1]
    project_root = result_root.parents[2]
    config_root = project_root / "src" / "configs"
    selected = yaml.safe_load((config_root / "exp09-fixed-12-subset.yaml").read_text(encoding="utf-8"))
    frozen_sources = {
        name: yaml.safe_load((config_root / name).read_text(encoding="utf-8"))
        for name in ("exp08-core53-subset.yaml", "exp08-extended233-subset.yaml")
    }
    memberships = {
        name: {row["id"] for row in document["scenarios"]}
        for name, document in frozen_sources.items()
    }
    rows = []
    for scenario in selected["scenarios"]:
        scenario_id = scenario["id"]
        matched = [name for name, ids in memberships.items() if scenario_id in ids]
        if len(matched) != 1:
            raise SystemExit(f"scenario must appear in exactly one frozen EXP-08 manifest: {scenario_id}")
        rows.append({
            "scenario_id": scenario_id,
            "source_manifest": matched[0],
            "official_source_commit": selected["source"]["commit"],
            "official_scenario_seed": selected["scenario_seed"],
            "membership": "verified",
        })
    out = result_root / "scenario-membership.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"selected_scenarios": len(rows), "verified_memberships": len(rows), "source_commit": selected["source"]["commit"], "output": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
