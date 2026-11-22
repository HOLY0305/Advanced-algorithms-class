from __future__ import annotations

import copy
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

import yaml

from agent_eval.schemas import RunConfig


class ConfigError(ValueError):
    """A user-correctable configuration error with a safe message."""


_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ConfigError(f"{field} must be a YAML mapping")
    return value


def _exact_keys(value: dict[str, Any], required: set[str], field: str) -> None:
    missing = sorted(required - value.keys())
    unknown = sorted(value.keys() - required)
    if missing:
        raise ConfigError(f"missing configuration field: {field}.{missing[0]}")
    if unknown:
        raise ConfigError(f"unknown configuration field: {field}.{unknown[0]}")


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field} must be a non-empty string")
    return value.strip()


def _positive_int(value: Any, field: str) -> int:
    if type(value) is not int or value <= 0:
        raise ConfigError(f"{field} must be a positive integer")
    return value


def _integer(value: Any, field: str) -> int:
    if type(value) is not int:
        raise ConfigError(f"{field} must be an integer")
    return value


def _finite_number(value: Any, field: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{field} must be a number between {low} and {high}")
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise ConfigError(f"{field} must be a number between {low} and {high}")
    return result


def _resolve_results_root(value: str, project_root: Path) -> Path:
    path = Path(value).expanduser()
    return (project_root / path).resolve() if not path.is_absolute() else path.resolve()


def load_config(
    path: str | Path,
    overrides: Mapping[str, Any] | None = None,
    *,
    project_root: str | Path | None = None,
) -> RunConfig:
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read config file: {config_path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in config file: {config_path}") from exc

    data = _mapping(raw, "config")
    data = copy.deepcopy(data)
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[1]

    allowed_overrides = {
        "task_id": ("task", "task_id"),
        "seed": ("run", "seed"),
        "results_root": ("run", "results_root"),
        "max_total_tokens": ("budget", "max_total_tokens"),
        "max_llm_requests": ("budget", "max_llm_requests"),
        "max_tool_executions": ("budget", "max_tool_executions"),
        "max_steps": ("planner", "max_steps"),
        "max_depth": ("planner", "max_depth"),
    }
    if overrides:
        for name, value in overrides.items():
            if name not in allowed_overrides or value is None:
                continue
            section, key = allowed_overrides[name]
            target = _mapping(data.get(section), section)
            if name == "max_depth" and key not in target and "max_steps" in target:
                key = "max_steps"
            target[key] = value

    _exact_keys(data, {"schema_version", "model", "environment", "task", "planner", "budget", "run"}, "config")
    schema_version = _positive_int(data["schema_version"], "schema_version")
    if schema_version != 1:
        raise ConfigError("schema_version must be 1")

    model = _mapping(data["model"], "model")
    _exact_keys(
        model,
        {"base_url", "alias", "api_key_env", "timeout_seconds", "max_output_tokens_per_request", "temperature"},
        "model",
    )
    base_url = _string(model["base_url"], "model.base_url").rstrip("/")
    parts = urlsplit(base_url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ConfigError("model.base_url must be an HTTP(S) URL without credentials, query, or fragment")
    model_alias = _string(model["alias"], "model.alias")
    api_key_env = _string(model["api_key_env"], "model.api_key_env")
    if not _ENV_NAME.fullmatch(api_key_env):
        raise ConfigError("model.api_key_env must be an environment variable name")
    timeout_seconds = model["timeout_seconds"]
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(float(timeout_seconds)) or timeout_seconds <= 0:
        raise ConfigError("model.timeout_seconds must be a positive finite number")
    max_output = _positive_int(model["max_output_tokens_per_request"], "model.max_output_tokens_per_request")
    temperature = _finite_number(model["temperature"], "model.temperature", 0.0, 2.0)

    environment = _mapping(data["environment"], "environment")
    environment_type = _string(environment["type"], "environment.type")
    toolsandbox_subset_config = None
    if environment_type == "mini":
        _exact_keys(environment, {"type"}, "environment")
        scenario_seed = None
    elif environment_type == "toolsandbox":
        if set(environment) - {"type", "scenario_seed", "subset_config"}:
            unknown = sorted(set(environment) - {"type", "scenario_seed", "subset_config"})[0]
            raise ConfigError(f"unknown configuration field: environment.{unknown}")
        if "type" not in environment or "scenario_seed" not in environment:
            raise ConfigError("environment.type and environment.scenario_seed are required for ToolSandbox")
        scenario_seed = _integer(environment["scenario_seed"], "environment.scenario_seed")
        if scenario_seed != 0:
            raise ConfigError("environment.scenario_seed must be 0 for the frozen M4 scenario")
        if "subset_config" in environment:
            toolsandbox_subset_config = _string(environment["subset_config"], "environment.subset_config")
            subset_path = Path(toolsandbox_subset_config)
            if subset_path.is_absolute() or ".." in subset_path.parts or subset_path.suffix.lower() not in {".yaml", ".yml"}:
                raise ConfigError("environment.subset_config must be a YAML file path inside configs/")
            if len(subset_path.parts) != 2 or subset_path.parts[0] != "configs":
                raise ConfigError("environment.subset_config must name a YAML file directly under configs/")
    else:
        raise ConfigError("environment.type must be 'mini' or 'toolsandbox'")

    task = _mapping(data["task"], "task")
    _exact_keys(task, {"task_id"}, "task")
    task_id = _string(task["task_id"], "task.task_id")

    planner = _mapping(data["planner"], "planner")
    planner_keys = set(planner)
    legacy_planner = planner_keys == {"type", "max_paths", "max_steps"}
    search_base_keys = {"type", "branch_factor", "beam_width", "max_depth"}
    search_planner = search_base_keys <= planner_keys and planner_keys <= search_base_keys | {"candidate_method", "candidate_gate", "finish_policy"}
    if not (legacy_planner or search_planner):
        raise ConfigError("planner must use the M1 max_paths/max_steps fields or the M3 branch_factor/beam_width/max_depth fields")
    planner_type = _string(planner["type"], "planner.type")
    if legacy_planner:
        if planner_type not in {"greedy", "direct"}:
            raise ConfigError("planner.type must be 'greedy' or 'direct' in single-path mode")
        max_paths = _positive_int(planner["max_paths"], "planner.max_paths")
        if max_paths != 1:
            raise ConfigError("planner.max_paths must be 1 in M1")
        max_steps = _positive_int(planner["max_steps"], "planner.max_steps")
        branch_factor = beam_width = max_depth = None
        candidate_method = "independent"
        candidate_gate = "none" if planner_type == "direct" else "legacy"
        finish_policy = "original"
    else:
        if planner_type not in {"greedy", "beam"}:
            raise ConfigError("search planner.type must be 'greedy' or 'beam'")
        branch_factor = _positive_int(planner["branch_factor"], "planner.branch_factor")
        beam_width = _positive_int(planner["beam_width"], "planner.beam_width")
        max_depth = _positive_int(planner["max_depth"], "planner.max_depth")
        candidate_method = _string(planner.get("candidate_method", "independent"), "planner.candidate_method")
        if candidate_method not in {"independent", "diversified"}:
            raise ConfigError("planner.candidate_method must be 'independent' or 'diversified'")
        candidate_gate = _string(planner.get("candidate_gate", "legacy"), "planner.candidate_gate")
        if candidate_gate not in {"legacy", "none", "schema_only", "evidence_v2"}:
            raise ConfigError("planner.candidate_gate must be legacy, none, schema_only, or evidence_v2")
        if planner_type == "direct" and candidate_gate not in {"legacy", "none"}:
            raise ConfigError("planner.candidate_gate must be none for the direct baseline")
        finish_policy = _string(planner.get("finish_policy", "original"), "planner.finish_policy")
        if finish_policy not in {"original", "public_error_recheck_once"}:
            raise ConfigError("planner.finish_policy must be 'original' or 'public_error_recheck_once'")
        max_paths = 1
        max_steps = max_depth

    budget = _mapping(data["budget"], "budget")
    _exact_keys(budget, {"max_total_tokens", "max_llm_requests", "max_tool_executions"}, "budget")
    max_total_tokens = _positive_int(budget["max_total_tokens"], "budget.max_total_tokens")
    max_llm_requests = _positive_int(budget["max_llm_requests"], "budget.max_llm_requests")
    max_tool_executions = _positive_int(budget["max_tool_executions"], "budget.max_tool_executions")

    run = _mapping(data["run"], "run")
    _exact_keys(run, {"seed", "results_root"}, "run")
    seed = _integer(run["seed"], "run.seed")
    results_root_value = _string(run["results_root"], "run.results_root")

    return RunConfig(
        schema_version=schema_version,
        base_url=base_url,
        model_alias=model_alias,
        api_key_env=api_key_env,
        timeout_seconds=float(timeout_seconds),
        max_output_tokens_per_request=max_output,
        temperature=temperature,
        environment_type=environment_type,
        task_id=task_id,
        planner_type=planner_type,
        max_paths=max_paths,
        max_steps=max_steps,
        max_total_tokens=max_total_tokens,
        max_llm_requests=max_llm_requests,
        max_tool_executions=max_tool_executions,
        seed=seed,
        results_root_value=results_root_value,
        results_root=_resolve_results_root(results_root_value, root),
        scenario_seed=scenario_seed,
        branch_factor=branch_factor,
        beam_width=beam_width,
        max_depth=max_depth,
        candidate_method=candidate_method,
        candidate_gate=candidate_gate,
        finish_policy=finish_policy,
        toolsandbox_subset_config=toolsandbox_subset_config,
    )


def resolve_api_key(config: RunConfig) -> str:
    value = os.environ.get(config.api_key_env)
    if not value:
        raise ConfigError(f"required environment variable is missing: {config.api_key_env}")
    return value
