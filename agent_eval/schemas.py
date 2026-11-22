from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


JsonObject = dict[str, Any]


@dataclass(frozen=True)
class RunConfig:
    schema_version: int
    base_url: str
    model_alias: str
    api_key_env: str
    timeout_seconds: float
    max_output_tokens_per_request: int
    temperature: float
    environment_type: str
    task_id: str
    planner_type: str
    max_paths: int
    max_steps: int
    max_total_tokens: int
    max_llm_requests: int
    max_tool_executions: int
    seed: int
    results_root_value: str
    results_root: Path
    scenario_seed: int | None = None
    branch_factor: int | None = None
    beam_width: int | None = None
    max_depth: int | None = None
    candidate_method: str = "independent"
    candidate_gate: str = "legacy"
    finish_policy: str = "original"
    toolsandbox_subset_config: str | None = None

    def snapshot(self) -> JsonObject:
        snapshot = {
            "schema_version": self.schema_version,
            "model": {
                "base_url": self.base_url,
                "alias": self.model_alias,
                "api_key_env": self.api_key_env,
                "timeout_seconds": self.timeout_seconds,
                "max_output_tokens_per_request": self.max_output_tokens_per_request,
                "temperature": self.temperature,
            },
            "environment": {"type": self.environment_type},
            "task": {"task_id": self.task_id},
            "planner": {
                "type": self.planner_type,
                "max_paths": self.max_paths,
                "max_steps": self.max_steps,
            },
            "budget": {
                "max_total_tokens": self.max_total_tokens,
                "max_llm_requests": self.max_llm_requests,
                "max_tool_executions": self.max_tool_executions,
            },
            "run": {"seed": self.seed, "results_root": self.results_root_value},
        }
        if self.scenario_seed is not None:
            snapshot["environment"]["scenario_seed"] = self.scenario_seed
        if self.toolsandbox_subset_config is not None:
            snapshot["environment"]["subset_config"] = self.toolsandbox_subset_config
        if self.branch_factor is not None:
            snapshot["planner"] = {
                "type": self.planner_type,
                "branch_factor": self.branch_factor,
                "beam_width": self.beam_width,
                "max_depth": self.max_depth,
                "candidate_method": self.candidate_method,
                "finish_policy": self.finish_policy,
            }
            if self.candidate_gate != "legacy":
                snapshot["planner"]["candidate_gate"] = self.candidate_gate
        return snapshot


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: JsonObject

    def as_openai_tool(self) -> JsonObject:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    task_version: str
    environment_type: str
    task_text: str
    tools: tuple[ToolSpec, ...]
    task_source: str
    task_instance_id: str | None = None
    template_id: str | None = None
    metadata: JsonObject = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    call_type: str
    name: str
    arguments_raw: str


@dataclass(frozen=True)
class ToolAction:
    call_id: str
    name: str
    arguments: JsonObject
    arguments_raw: str


@dataclass(frozen=True)
class ModelUsage:
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None

    @property
    def is_complete(self) -> bool:
        return (
            self.input_tokens is not None
            and self.output_tokens is not None
            and self.total_tokens is not None
        )


@dataclass(frozen=True)
class ModelResponse:
    content: str | None
    finish_reason: str | None
    tool_calls: tuple[ToolCall, ...]
    usage: ModelUsage | None
    model: str | None = None
    request_id: str | None = None


@dataclass(frozen=True)
class ToolObservation:
    value: JsonObject


@dataclass(frozen=True)
class EvaluationResult:
    success: bool | None
    score: float
    failure_reasons: tuple[str, ...] = ()
    evaluator_id: str = "mini.v1"
    raw_result: JsonObject | None = None


@dataclass(frozen=True)
class SearchNode:
    node_id: str = "main"
    parent_id: str | None = None
    depth: int = 0
    environment_state_ref: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class TraceEvent:
    run_id: str
    sequence: int
    timestamp: str
    event_type: str
    step: int
    node_id: str
    parent_node_id: str | None
    payload: JsonObject
    usage: JsonObject | None = None

    def as_json(self) -> JsonObject:
        return {
            "run_id": self.run_id,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "step": self.step,
            "node_id": self.node_id,
            "parent_node_id": self.parent_node_id,
            "payload": self.payload,
            "usage": self.usage,
        }


@dataclass(frozen=True)
class RunResult:
    run_id: str
    execution_status: Literal["running", "completed", "stopped", "error"]
    termination_reason: str | None
    selected_node_id: str | None
    task_success: bool | None
    native_score: float | None
    evaluation: JsonObject | None
    metrics: JsonObject
    error: JsonObject | None = None
    selected_path: list[str] | None = None
    search_metrics: JsonObject | None = None

    def as_json(self) -> JsonObject:
        result = {
            "format_version": 1,
            "run_id": self.run_id,
            "execution_status": self.execution_status,
            "termination_reason": self.termination_reason,
            "selected_node_id": self.selected_node_id,
            "task_success": self.task_success,
            "native_score": self.native_score,
            "evaluation": self.evaluation,
            "metrics": self.metrics,
            "error": self.error,
        }
        if self.selected_path is not None:
            result["selected_path"] = self.selected_path
        if self.search_metrics is not None:
            result["search_metrics"] = self.search_metrics
        return result
