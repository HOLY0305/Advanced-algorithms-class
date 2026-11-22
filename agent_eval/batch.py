from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Callable, Literal

import yaml

from agent_eval.config import ConfigError, RunConfig, load_config


class BatchError(ValueError):
    """A batch could not be configured or its manifest could not be maintained."""


@dataclass(frozen=True)
class BatchCombination:
    index: int
    combination_id: str
    config: RunConfig
    planner_parameters: dict[str, int]
    budget: dict[str, int]


@dataclass(frozen=True)
class BatchSpec:
    source_config: dict[str, str]
    dimensions: dict[str, object]
    results_root: Path
    combinations: tuple[BatchCombination, ...]


@dataclass(frozen=True)
class RunExecution:
    execution_status: Literal["completed", "stopped", "error"]
    run_id: str | None
    run_path: str | None
    termination_reason: str | None
    error_type: str | None = None
    error_phase: str | None = None
    task_success: bool | None = None
    native_score: float | None = None
    unexpected_exception: bool = False


@dataclass(frozen=True)
class BatchResult:
    batch_id: str
    manifest_path: Path
    status: Literal["completed", "partial", "error"]
    stop_reason: str | None


def _mapping(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise BatchError(f"{field} must be a YAML mapping")
    return value


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BatchError(f"{field} must be a non-empty string")
    return value.strip()


def _positive_int(value: object, field: str) -> int:
    if type(value) is not int or value <= 0:
        raise BatchError(f"{field} must be a positive integer")
    return value


def _integer(value: object, field: str) -> int:
    if type(value) is not int:
        raise BatchError(f"{field} must be an integer")
    return value


def _unique(values: list[object], field: str, *, key: Callable[[object], str] | None = None) -> None:
    keys = [key(value) if key else json.dumps(value, sort_keys=True, ensure_ascii=False) for value in values]
    if len(keys) != len(set(keys)):
        raise BatchError(f"{field} must not contain duplicates")


def load_batch_spec(path: str | Path, *, project_root: str | Path | None = None) -> BatchSpec:
    config_path = Path(path).resolve()
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BatchError(f"cannot read batch config: {config_path}") from exc
    except yaml.YAMLError as exc:
        raise BatchError(f"invalid YAML in batch config: {config_path}") from exc
    top = _mapping(raw, "config")
    if set(top) != {"batch", "base_config"}:
        raise BatchError("config must contain exactly batch and base_config")
    batch = _mapping(top["batch"], "batch")
    required = {
        "schema_version", "tasks", "algorithms", "planner_parameter_sets", "budgets", "seeds", "results_root"
    }
    if set(batch) != required:
        missing = sorted(required - set(batch))
        unknown = sorted(set(batch) - required)
        if missing:
            raise BatchError(f"missing batch field: batch.{missing[0]}")
        raise BatchError(f"unknown batch field: batch.{unknown[0]}")
    if _positive_int(batch["schema_version"], "batch.schema_version") != 1:
        raise BatchError("batch.schema_version must be 1")

    task_values = batch["tasks"]
    if not isinstance(task_values, list) or not task_values:
        raise BatchError("batch.tasks must be a non-empty list")
    tasks = [_string(item, "batch.tasks[]") for item in task_values]
    _unique(tasks, "batch.tasks")

    algorithm_values = batch["algorithms"]
    if not isinstance(algorithm_values, list) or not algorithm_values:
        raise BatchError("batch.algorithms must be a non-empty list")
    algorithms = [_string(item, "batch.algorithms[]") for item in algorithm_values]
    if any(item not in {"direct", "greedy", "beam"} for item in algorithms):
        raise BatchError("batch.algorithms values must be direct, greedy, or beam")
    _unique(algorithms, "batch.algorithms")

    parameter_values = batch["planner_parameter_sets"]
    if not isinstance(parameter_values, list) or not parameter_values:
        raise BatchError("batch.planner_parameter_sets must be a non-empty list")
    planner_parameters: list[dict[str, int]] = []
    planner_keys = {"branch_factor", "beam_width", "max_depth"}
    for index, value in enumerate(parameter_values):
        item = _mapping(value, f"batch.planner_parameter_sets[{index}]")
        if set(item) != planner_keys:
            raise BatchError(f"batch.planner_parameter_sets[{index}] must contain branch_factor, beam_width, and max_depth")
        planner_parameters.append({key: _positive_int(item[key], f"batch.planner_parameter_sets[{index}].{key}") for key in sorted(planner_keys)})
    _unique(planner_parameters, "batch.planner_parameter_sets")

    budget_values = batch["budgets"]
    if not isinstance(budget_values, list) or not budget_values:
        raise BatchError("batch.budgets must be a non-empty list")
    budgets: list[dict[str, int]] = []
    budget_keys = {"max_total_tokens", "max_llm_requests", "max_tool_executions"}
    for index, value in enumerate(budget_values):
        item = _mapping(value, f"batch.budgets[{index}]")
        if set(item) != budget_keys:
            raise BatchError(f"batch.budgets[{index}] must contain max_total_tokens, max_llm_requests, and max_tool_executions")
        budgets.append({key: _positive_int(item[key], f"batch.budgets[{index}].{key}") for key in sorted(budget_keys)})
    _unique(budgets, "batch.budgets")

    seed_values = batch["seeds"]
    if not isinstance(seed_values, list) or not seed_values:
        raise BatchError("batch.seeds must be a non-empty list")
    seeds = [_integer(item, "batch.seeds[]") for item in seed_values]
    _unique(seeds, "batch.seeds")

    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[1]
    base_config_name = _string(top["base_config"], "base_config")
    base_config_path = Path(base_config_name)
    if not base_config_path.is_absolute():
        base_config_path = (config_path.parent / base_config_path).resolve()
    results_root_value = _string(batch["results_root"], "batch.results_root")
    try:
        base = load_config(base_config_path, project_root=root)
    except ConfigError as exc:
        raise BatchError(f"base Run config is invalid: {exc}") from exc
    if base.branch_factor is None and any(item != "direct" for item in algorithms):
        raise BatchError("search algorithms require M3 branch_factor/beam_width/max_depth planner fields")
    results_root_value_path = Path(results_root_value).expanduser()
    results_root = (root / results_root_value_path).resolve() if not results_root_value_path.is_absolute() else results_root_value_path.resolve()

    dimensions: dict[str, object] = {
        "tasks": tasks,
        "algorithms": algorithms,
        "planner_parameter_sets": planner_parameters,
        "budgets": budgets,
        "seeds": seeds,
    }
    combinations: list[BatchCombination] = []
    for index, (task_id, algorithm, params, budget, seed) in enumerate(
        product(tasks, algorithms, planner_parameters, budgets, seeds), start=1
    ):
        direct = algorithm == "direct"
        resolved = RunConfig(
            **{
                **base.__dict__,
                "task_id": task_id,
                "planner_type": algorithm,
                "branch_factor": None if direct else params["branch_factor"],
                "beam_width": None if direct else params["beam_width"],
                "max_depth": None if direct else params["max_depth"],
                "candidate_gate": "none" if direct else base.candidate_gate,
                "max_steps": params["max_depth"],
                "max_total_tokens": budget["max_total_tokens"],
                "max_llm_requests": budget["max_llm_requests"],
                "max_tool_executions": budget["max_tool_executions"],
                "seed": seed,
                "results_root_value": results_root_value,
                "results_root": results_root,
            }
        )
        combinations.append(
            BatchCombination(index, f"combo-{index:06d}", resolved, dict(params), dict(budget))
        )
    return BatchSpec(
        source_config={"batch_config": config_path.name, "base_config": base_config_path.name},
        dimensions=dimensions,
        results_root=results_root,
        combinations=tuple(combinations),
    )


class BatchRunner:
    def __init__(self, spec: BatchSpec, run_one: Callable[[RunConfig, str], RunExecution]) -> None:
        self.spec = spec
        self.run_one = run_one

    def run(self) -> BatchResult:
        batches_root = self.spec.results_root / "batches"
        try:
            batches_root.mkdir(parents=True, exist_ok=True)
            while True:
                batch_id = uuid.uuid4().hex
                batch_dir = batches_root / batch_id
                try:
                    batch_dir.mkdir(exist_ok=False)
                    break
                except FileExistsError:
                    continue
        except OSError as exc:
            raise BatchError("batch result directory could not be created") from exc
        manifest_path = batch_dir / "manifest.json"
        items = [
            {
                "index": combination.index,
                "combination_id": combination.combination_id,
                "task_id": combination.config.task_id,
                "algorithm": combination.config.planner_type,
                "planner_parameters": combination.planner_parameters,
                "budget": combination.budget,
                "seed": combination.config.seed,
                "status": "not_started",
                "run_id": None,
                "run_path": None,
                "termination_reason": None,
                "error_type": None,
                "error_phase": None,
            }
            for combination in self.spec.combinations
        ]
        manifest = {
            "schema_version": 1,
            "batch_id": batch_id,
            "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "status": "running",
            "stop_reason": None,
            "source_config": self.spec.source_config,
            "dimensions": self.spec.dimensions,
            "planned_item_count": len(items),
            "items": items,
        }
        try:
            self._write_manifest(manifest_path, manifest)
        except OSError as exc:
            raise BatchError("initial batch manifest could not be written") from exc
        current_index: int | None = None
        try:
            for item_index, combination in enumerate(self.spec.combinations):
                current_index = item_index
                item = items[item_index]
                item["status"] = "running"
                self._write_manifest(manifest_path, manifest)
                try:
                    outcome = self.run_one(combination.config, batch_id)
                    if outcome.execution_status not in {"completed", "stopped", "error"}:
                        raise BatchError("Run callback returned a non-terminal execution status")
                    item.update(
                        status=outcome.execution_status,
                        run_id=outcome.run_id,
                        run_path=outcome.run_path,
                        termination_reason=outcome.termination_reason,
                        error_type=outcome.error_type,
                        error_phase=outcome.error_phase,
                    )
                except KeyboardInterrupt:
                    item.update(status="interrupted", error_type="KeyboardInterrupt", error_phase="run")
                    for later in items[item_index + 1 :]:
                        later["status"] = "not_started"
                    manifest["status"] = "partial"
                    manifest["stop_reason"] = "interrupted"
                    self._write_manifest(manifest_path, manifest)
                    return BatchResult(batch_id, manifest_path, "partial", "interrupted")
                except Exception as exc:
                    item.update(
                        status="error",
                        error_type=type(exc).__name__,
                        error_phase="run_item",
                    )
                self._write_manifest(manifest_path, manifest)
                current_index = None
            manifest["status"] = "completed"
            self._write_manifest(manifest_path, manifest)
            return BatchResult(batch_id, manifest_path, "completed", None)
        except OSError as exc:
            manifest["status"] = "error"
            manifest["stop_reason"] = f"manifest_{type(exc).__name__}"
            if current_index is not None and items[current_index]["status"] == "running":
                items[current_index].update(
                    status="error", error_type=type(exc).__name__, error_phase="manifest_update"
                )
            try:
                self._write_manifest(manifest_path, manifest)
            except OSError:
                pass
            raise BatchError("batch manifest could not be updated") from exc

    @staticmethod
    def _write_manifest(path: Path, manifest: dict[str, object]) -> None:
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n", prefix=".manifest-", suffix=".tmp",
                dir=path.parent, delete=False,
            ) as stream:
                temporary = stream.name
                json.dump(manifest, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            for attempt in range(3):
                try:
                    os.replace(temporary, path)
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.05 * (attempt + 1))
                else:
                    break
            temporary = None
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)
