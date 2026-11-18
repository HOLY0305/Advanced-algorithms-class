from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from agent_eval.schemas import RunConfig, RunResult, TaskSpec, TraceEvent


class RecordingError(OSError):
    """A run could not be recorded reliably."""


@dataclass(frozen=True)
class RunContext:
    run_id: str
    run_dir: Path


class RunRecorder:
    def __init__(self, results_root: Path) -> None:
        self.results_root = results_root
        self.run_id: str | None = None
        self.run_dir: Path | None = None
        self.sequence = 0
        self._created_at: str | None = None

    def create(
        self,
        config: RunConfig,
        task: TaskSpec,
        *,
        metadata_extra: dict[str, Any] | None = None,
    ) -> RunContext:
        run_parent = self.results_root / "runs"
        try:
            run_parent.mkdir(parents=True, exist_ok=True)
            while True:
                run_id = uuid.uuid4().hex
                run_dir = run_parent / run_id
                try:
                    run_dir.mkdir(exist_ok=False)
                    break
                except FileExistsError:
                    continue

            created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            config_path = run_dir / "config.yaml"
            metadata_path = run_dir / "metadata.json"
            trajectory_path = run_dir / "trajectory.jsonl"
            result_path = run_dir / "result.json"

            config_path.write_text(
                yaml.safe_dump(config.snapshot(), allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            metadata = {
                "format_version": 1,
                "run_id": run_id,
                "batch_id": None,
                "source_run_id": None,
                "task_id": task.task_id,
                "environment": task.environment_type,
                "task_version": task.task_version,
                "task_source": task.task_source,
                "model_version": config.model_alias,
                "created_at": created_at,
                "seed": config.seed,
            }
            metadata.update(task.metadata)
            if metadata_extra:
                metadata.update(metadata_extra)
            metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            trajectory_path.open("x", encoding="utf-8").close()
            initial_result = {
                "format_version": 1,
                "run_id": run_id,
                "execution_status": "running",
                "termination_reason": None,
                "selected_node_id": None,
                "task_success": None,
                "native_score": None,
                "evaluation": None,
                "metrics": {},
                "error": None,
            }
            result_path.write_text(json.dumps(initial_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            raise RecordingError("could not create the Run directory and initial files") from exc

        self.run_id = run_id
        self.run_dir = run_dir
        self._created_at = created_at
        self.sequence = 0
        return RunContext(run_id=run_id, run_dir=run_dir)

    def append(
        self,
        event_type: str,
        step: int,
        payload: dict[str, Any],
        usage: dict[str, Any] | None = None,
        *,
        node_id: str = "main",
        parent_node_id: str | None = None,
    ) -> None:
        if self.run_id is None or self.run_dir is None:
            raise RecordingError("RunRecorder has not created a Run")
        self.sequence += 1
        event = TraceEvent(
            run_id=self.run_id,
            sequence=self.sequence,
            timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            event_type=event_type,
            step=step,
            node_id=node_id,
            parent_node_id=parent_node_id,
            payload=payload,
            usage=usage,
        )
        try:
            with (self.run_dir / "trajectory.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(event.as_json(), ensure_ascii=False, separators=(",", ":")) + "\n")
                stream.flush()
        except OSError as exc:
            raise RecordingError("could not append a trajectory event") from exc

    def finalize(self, result: RunResult) -> None:
        if self.run_dir is None or self.run_id is None:
            raise RecordingError("RunRecorder has not created a Run")
        if result.run_id != self.run_id:
            raise RecordingError("Run result ID does not match the active Run")

        target = self.run_dir / "result.json"
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                prefix=".result-",
                suffix=".tmp",
                dir=self.run_dir,
                delete=False,
            ) as stream:
                temporary = stream.name
                json.dump(result.as_json(), stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
            temporary = None
        except OSError as exc:
            raise RecordingError("could not finalize result.json") from exc
        finally:
            if temporary is not None:
                try:
                    Path(temporary).unlink(missing_ok=True)
                except OSError:
                    pass
