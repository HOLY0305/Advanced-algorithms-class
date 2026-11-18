from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ReadIssue:
    run_id: str | None
    path: str
    code: str
    message: str
    line: int | None = None
    sequence: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "path": self.path,
            "line": self.line,
            "sequence": self.sequence,
            "issue_type": self.code,
            "message": self.message,
        }


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    run_dir: Path
    config: dict[str, Any]
    metadata: dict[str, Any]
    events: tuple[dict[str, Any], ...]
    result: dict[str, Any]


class RunReader:
    """Strictly load and validate the four persisted files for one Run."""

    REQUIRED_FILES = ("config.yaml", "metadata.json", "trajectory.jsonl", "result.json")

    def read(self, run_dir: str | Path) -> RunRecord | ReadIssue:
        directory = Path(run_dir).resolve()
        run_id = directory.name
        paths = {name: directory / name for name in self.REQUIRED_FILES}
        for name, path in paths.items():
            if not path.is_file():
                return ReadIssue(run_id, str(path), "missing_file", f"required Run file is missing: {name}")

        try:
            config = yaml.safe_load(paths["config.yaml"].read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            return ReadIssue(run_id, str(paths["config.yaml"]), "invalid_config", f"cannot parse YAML ({type(exc).__name__})")
        if not isinstance(config, dict):
            return ReadIssue(run_id, str(paths["config.yaml"]), "invalid_config", "config.yaml must contain a mapping")
        for key in ("model", "environment", "task", "planner", "budget", "run"):
            if not isinstance(config.get(key), dict):
                return ReadIssue(run_id, str(paths["config.yaml"]), "invalid_config", f"config field {key!r} must be a mapping")
        for section, field in (("model", "alias"), ("environment", "type"), ("task", "task_id"), ("planner", "type")):
            if not isinstance(config[section].get(field), str) or not config[section][field]:
                return ReadIssue(run_id, str(paths["config.yaml"]), "invalid_config", f"config field {section}.{field} must be a non-empty string")
        if type(_nested(config, "run", "seed")) is not int:
            return ReadIssue(run_id, str(paths["config.yaml"]), "invalid_config", "config run.seed must be an integer")
        for field in ("max_total_tokens", "max_llm_requests", "max_tool_executions"):
            value = config["budget"].get(field)
            if type(value) is not int or value <= 0:
                return ReadIssue(run_id, str(paths["config.yaml"]), "invalid_config", f"config budget.{field} must be a positive integer")

        metadata = self._read_json(paths["metadata.json"], run_id)
        if isinstance(metadata, ReadIssue):
            return metadata
        result = self._read_json(paths["result.json"], run_id)
        if isinstance(result, ReadIssue):
            return result
        for label, value, path in (
            ("metadata", metadata, paths["metadata.json"]),
            ("result", result, paths["result.json"]),
        ):
            if not isinstance(value, dict):
                return ReadIssue(run_id, str(path), f"invalid_{label}", f"{label} must contain a JSON object")
            if value.get("run_id") != run_id:
                return ReadIssue(run_id, str(path), "run_id_mismatch", f"{label} run_id does not match its directory")

        for field in ("task_id", "environment", "model_version"):
            if not isinstance(metadata.get(field), str) or not metadata[field]:
                return ReadIssue(run_id, str(paths["metadata.json"]), "invalid_metadata", f"metadata field {field!r} must be a non-empty string")
        if type(metadata.get("seed")) is not int:
            return ReadIssue(run_id, str(paths["metadata.json"]), "invalid_metadata", "metadata seed must be an integer")
        if metadata.get("environment") != config["environment"].get("type"):
            return ReadIssue(run_id, str(paths["metadata.json"]), "field_mismatch", "metadata environment does not match config.yaml")
        if metadata.get("task_id") != config["task"].get("task_id"):
            return ReadIssue(run_id, str(paths["metadata.json"]), "field_mismatch", "metadata task_id does not match config.yaml")

        required_result = ("execution_status", "termination_reason", "task_success", "native_score", "metrics", "error")
        missing = [key for key in required_result if key not in result]
        if missing:
            return ReadIssue(run_id, str(paths["result.json"]), "invalid_result", f"result is missing field {missing[0]!r}")
        if result["execution_status"] not in {"running", "completed", "stopped", "error"}:
            return ReadIssue(run_id, str(paths["result.json"]), "invalid_result", "execution_status has an unsupported value")
        if not isinstance(result["metrics"], dict):
            return ReadIssue(run_id, str(paths["result.json"]), "invalid_result", "metrics must be an object")
        if result["task_success"] is not None and type(result["task_success"]) is not bool:
            return ReadIssue(run_id, str(paths["result.json"]), "invalid_result", "task_success must be a boolean or null")
        if result["native_score"] is not None and (isinstance(result["native_score"], bool) or not isinstance(result["native_score"], (int, float))):
            return ReadIssue(run_id, str(paths["result.json"]), "invalid_result", "native_score must be numeric or null")
        if result.get("evaluation") is not None and not isinstance(result.get("evaluation"), dict):
            return ReadIssue(run_id, str(paths["result.json"]), "invalid_result", "evaluation must be an object or null")
        if result.get("error") is not None and not isinstance(result.get("error"), dict):
            return ReadIssue(run_id, str(paths["result.json"]), "invalid_result", "error must be an object or null")

        events: list[dict[str, Any]] = []
        sequences: set[int] = set()
        last_sequence = 0
        try:
            with paths["trajectory.jsonl"].open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError as exc:
                        return ReadIssue(run_id, str(paths["trajectory.jsonl"]), "invalid_jsonl", f"invalid JSON at column {exc.colno}", line=line_number)
                    if not isinstance(event, dict):
                        return ReadIssue(run_id, str(paths["trajectory.jsonl"]), "invalid_event", "event must be a JSON object", line=line_number)
                    required_event = ("run_id", "sequence", "event_type", "node_id", "payload")
                    absent = next((key for key in required_event if key not in event), None)
                    if absent:
                        return ReadIssue(run_id, str(paths["trajectory.jsonl"]), "invalid_event", f"event is missing {absent!r}", line=line_number)
                    if event["run_id"] != run_id:
                        return ReadIssue(run_id, str(paths["trajectory.jsonl"]), "run_id_mismatch", "event run_id does not match its directory", line=line_number)
                    sequence = event["sequence"]
                    if type(sequence) is not int or sequence <= 0:
                        return ReadIssue(run_id, str(paths["trajectory.jsonl"]), "invalid_sequence", "event sequence must be a positive integer", line=line_number)
                    if sequence in sequences:
                        return ReadIssue(run_id, str(paths["trajectory.jsonl"]), "duplicate_sequence", "event sequence is duplicated", line=line_number, sequence=sequence)
                    if sequence <= last_sequence:
                        return ReadIssue(run_id, str(paths["trajectory.jsonl"]), "unordered_sequence", "event sequence must increase", line=line_number, sequence=sequence)
                    if not isinstance(event["event_type"], str) or not isinstance(event["node_id"], str) or not isinstance(event["payload"], dict):
                        return ReadIssue(run_id, str(paths["trajectory.jsonl"]), "invalid_event", "event_type, node_id, or payload has an invalid type", line=line_number, sequence=sequence)
                    sequences.add(sequence)
                    last_sequence = sequence
                    events.append(event)
        except (OSError, UnicodeError) as exc:
            return ReadIssue(run_id, str(paths["trajectory.jsonl"]), "unreadable_jsonl", f"cannot read trajectory ({type(exc).__name__})")

        node_ids = {event.get("node_id") for event in events if event.get("event_type") == "node_created"}
        search_trace = bool(node_ids)
        for event in events:
            node = event["node_id"]
            parent = event.get("parent_node_id")
            if search_trace and node not in node_ids:
                return ReadIssue(run_id, str(paths["trajectory.jsonl"]), "unresolved_node", f"event references unknown node {node!r}", sequence=event["sequence"])
            if parent is not None and (not isinstance(parent, str) or (search_trace and parent not in node_ids)):
                return ReadIssue(run_id, str(paths["trajectory.jsonl"]), "unresolved_parent", "event parent_node_id cannot be resolved", sequence=event["sequence"])

        return RunRecord(run_id, directory, config, metadata, tuple(events), result)

    @staticmethod
    def _read_json(path: Path, run_id: str) -> dict[str, Any] | ReadIssue:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return ReadIssue(run_id, str(path), "invalid_json", f"cannot parse JSON ({type(exc).__name__})")

    def read_batch(self, manifest_path: str | Path) -> tuple[list[str], list[ReadIssue]]:
        """Read run IDs from a batch manifest without assuming one M6 row spelling."""
        path = Path(manifest_path).resolve()
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return [], [ReadIssue(None, str(path), "invalid_manifest", f"cannot parse manifest ({type(exc).__name__})")]
        if not isinstance(manifest, dict):
            return [], [ReadIssue(None, str(path), "invalid_manifest", "manifest must be a JSON object")]
        raw_runs = manifest.get("runs", manifest.get("items", manifest.get("entries", manifest.get("run_ids"))))
        if not isinstance(raw_runs, list):
            return [], [ReadIssue(None, str(path), "invalid_manifest", "manifest must contain a runs/items/entries/run_ids list")]
        run_ids: list[str] = []
        issues: list[ReadIssue] = []
        for index, item in enumerate(raw_runs):
            if isinstance(item, str) and item:
                run_id = item
            elif isinstance(item, dict) and isinstance(item.get("run_id"), str) and item["run_id"]:
                run_id = item["run_id"]
            else:
                issues.append(ReadIssue(None, str(path), "invalid_manifest_entry", f"entry {index} has no run_id"))
                continue
            if run_id not in run_ids:
                run_ids.append(run_id)
        return run_ids, issues


def _nested(mapping: dict[str, Any], *keys: str) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value
