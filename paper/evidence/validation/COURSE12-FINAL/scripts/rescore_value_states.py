from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from agent_eval.config import load_config
from agent_eval.model import ModelAdapter, ModelError
from agent_eval.planning.candidates import HeuristicResponseError, parse_heuristic
from agent_eval.workflow import _HEURISTIC_SYSTEM_PROMPT


OUT = Path(__file__).resolve().parents[1] / "value-rescoring.csv"
SELECTION = Path(__file__).resolve().parents[1] / "drafts" / "formalization" / "value-state-selection.csv"


def load_key(env_name: str) -> str:
    env_file = SRC / ".env"
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        if line.lstrip().startswith(env_name + "=") or line.strip().startswith(env_name + " ="):
            key, value = line.split("=", 1)
            if key.strip() == env_name:
                return value.strip().strip("\"'")
    raise RuntimeError("configured API key was not found in src/.env")


def main() -> int:
    config = load_config(SRC / "configs" / "course12-search-base.yaml")
    key = load_key(config.api_key_env)
    if not key:
        raise RuntimeError("configured API key is empty")
    os.environ[config.api_key_env] = key
    model = ModelAdapter(config.base_url, config.model_alias, key, config.timeout_seconds, config.temperature)
    columns = [
        "scenario_id", "run_id", "parent_node_id", "node_id", "depth", "heuristic_event_sequence",
        "original_h", "original_rationale", "rescore_seed", "status", "rescore_h", "rescore_rationale",
        "preflight_input_tokens", "input_tokens", "output_tokens", "total_tokens", "error_category",
    ]
    records = []
    try:
        with SELECTION.open(encoding="utf-8-sig", newline="") as stream:
            states = list(csv.DictReader(stream))
        if len(states) != 24:
            raise RuntimeError(f"expected the frozen 24-state sibling sample, found {len(states)}")
        for state in states:
            messages = json.loads(state["public_messages_json"])
            if not messages or messages[0] != {"role": "system", "content": _HEURISTIC_SYSTEM_PROMPT}:
                raise RuntimeError(f"state prompt differs from the frozen heuristic prompt: {state['node_id']}")
            for seed in (17, 23, 31):
                row = {key: state[key] for key in (
                    "scenario_id", "run_id", "parent_node_id", "node_id", "depth",
                    "heuristic_event_sequence", "original_h", "original_rationale",
                )}
                row.update({"rescore_seed": seed, "status": "error", "rescore_h": "", "rescore_rationale": "",
                            "preflight_input_tokens": "", "input_tokens": "", "output_tokens": "", "total_tokens": "", "error_category": ""})
                try:
                    preflight = model.count_input_tokens(messages, [], seed, tool_choice="none", parallel_tool_calls=False)
                    response = model.complete(messages, [], 256, seed, tool_choice="none", parallel_tool_calls=False)
                    if response.finish_reason != "stop" or response.tool_calls:
                        raise HeuristicResponseError("heuristic returned a non-text response")
                    score, rationale = parse_heuristic(response.content)
                    row.update({
                        "status": "ok",
                        "rescore_h": score,
                        "rescore_rationale": rationale,
                        "preflight_input_tokens": preflight,
                        "input_tokens": response.usage.input_tokens if response.usage else "",
                        "output_tokens": response.usage.output_tokens if response.usage else "",
                        "total_tokens": response.usage.total_tokens if response.usage else "",
                    })
                except ModelError as exc:
                    row["error_category"] = exc.category
                except HeuristicResponseError:
                    row["error_category"] = "invalid_heuristic_response"
                records.append(row)
                with OUT.open("w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=columns)
                    writer.writeheader()
                    writer.writerows(records)
                print(json.dumps({"state": state["node_id"], "seed": seed, "status": row["status"], "error_category": row["error_category"]}, ensure_ascii=False), flush=True)
    finally:
        os.environ.pop(config.api_key_env, None)
        key = ""
    successes = sum(row["status"] == "ok" for row in records)
    print(json.dumps({"requests": len(records), "successful": successes, "failed": len(records) - successes, "output": str(OUT)}, ensure_ascii=False))
    return 0 if len(records) == 72 else 2


if __name__ == "__main__":
    raise SystemExit(main())
