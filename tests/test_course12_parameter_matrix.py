from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from agent_eval.config import load_config
from agent_eval.planning.greedy import GreedyPlanner
from agent_eval.recording import RunRecorder
from agent_eval.schemas import EvaluationResult, ModelResponse, ModelUsage, TaskSpec, ToolAction, ToolCall, ToolObservation, ToolSpec
from agent_eval.workflow import run_workflow


class _Handle:
    def __init__(self, path: tuple[str, ...] = (), history: list[dict[str, Any]] | None = None):
        self.path = path
        self.history = list(history or [])


class _ParameterTreeEnvironment:
    def __init__(self):
        labels = [f"d{depth}s{slot}" for depth in range(1, 7) for slot in range(3)]
        self._tool = ToolSpec(
            "step",
            "Apply a public deterministic step in the test tree",
            {"type": "object", "properties": {"label": {"type": "string", "enum": labels}}, "required": ["label"]},
        )
        self.task: TaskSpec | None = None

    def load_task(self, task_id: str) -> TaskSpec:
        self.task = TaskSpec(task_id, "1", "toolsandbox", "Advance through the deterministic toy tree", (self._tool,), "test")
        return self.task

    def reset(self, task: TaskSpec, seed: int) -> _Handle:
        del seed
        self.task = task
        return _Handle()

    def fork(self, handle: _Handle) -> _Handle:
        return copy.deepcopy(handle)

    def tool_specs(self) -> list[ToolSpec]:
        return [self._tool]

    def validate_action(self, action: ToolAction) -> dict[str, Any] | None:
        if action.name != "step" or action.arguments.get("label") not in self._tool.parameters["properties"]["label"]["enum"]:
            return {"code": "invalid_arguments", "message": "label is outside the toy schema", "retryable": False}
        return None

    def execute(self, handle: _Handle, action: ToolAction) -> ToolObservation:
        label = action.arguments["label"]
        handle.path = (*handle.path, label)
        value = {"path": list(handle.path), "label": label}
        handle.history.append({"role": "tool", "tool_call_id": action.call_id, "name": action.name, "content": json.dumps(value)})
        return ToolObservation(value=value)

    def agent_messages(self, handle: _Handle) -> list[dict[str, Any]]:
        assert self.task is not None
        return [{"role": "user", "content": self.task.task_text}, *copy.deepcopy(handle.history)]

    def snapshot(self, handle: _Handle) -> dict[str, Any]:
        return {"path": list(handle.path)}

    def finish(self, handle: _Handle, content: str | None) -> None:
        handle.history.append({"role": "assistant", "content": content or ""})

    def evaluate(self, handle: _Handle) -> EvaluationResult:
        return EvaluationResult(None, min(len(handle.path) / 6, 1.0), evaluator_id="course12.toy", raw_result={"path": list(handle.path)})

    def close(self, handle: _Handle) -> None:
        del handle


class _ParameterTreeModel:
    def __init__(self):
        self.candidate_slots: dict[tuple[str, ...], int] = {}
        self.requests: list[dict[str, Any]] = []

    @staticmethod
    def _path(messages: list[dict[str, Any]]) -> tuple[str, ...]:
        for message in reversed(messages):
            if message.get("role") != "tool":
                continue
            try:
                value = json.loads(message["content"])
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(value, dict) and isinstance(value.get("path"), list):
                return tuple(value["path"])
        return ()

    def count_input_tokens(self, messages, tools, seed, **kwargs):
        del messages, tools, seed, kwargs
        return 10

    def complete(self, messages, tools, max_output_tokens, seed, **kwargs):
        del tools, max_output_tokens
        self.requests.append({"phase": kwargs.get("tool_choice"), "seed": seed})
        path = self._path(messages)
        if kwargs.get("tool_choice") == "none":
            content = json.dumps({"score": min(0.5 + 0.05 * len(path), 0.8), "rationale": "deterministic public toy progress"})
            return ModelResponse(content, "stop", (), ModelUsage(10, 3, 13), "toy-model", f"req-{len(self.requests)}")
        slot = self.candidate_slots.get(path, 0)
        self.candidate_slots[path] = slot + 1
        depth = len(path) + 1
        if depth > 6:
            return ModelResponse("done", "stop", (), ModelUsage(10, 2, 12), "toy-model", f"req-{len(self.requests)}")
        label = f"d{depth}s{slot}"
        call = ToolCall(f"call-{len(path)}-{slot}", "function", "step", json.dumps({"label": label}))
        return ModelResponse(None, "tool_calls", (call,), ModelUsage(10, 2, 12), "toy-model", f"req-{len(self.requests)}")


def _run(run_config, tmp_path: Path, *, branch_factor: int, max_depth: int, max_requests: int):
    base = load_config(Path(__file__).resolve().parents[1] / "configs" / "course12-search-base.yaml")
    config = replace(
        base,
        task_id="course12.toy.parameter-tree",
        branch_factor=branch_factor,
        beam_width=2,
        max_depth=max_depth,
        max_steps=max_depth,
        max_total_tokens=64000,
        max_llm_requests=max_requests,
        max_tool_executions=32,
        seed=17,
        results_root_value=str(tmp_path),
        results_root=tmp_path,
    )
    environment = _ParameterTreeEnvironment()
    task = environment.load_task(config.task_id)
    recorder = RunRecorder(config.results_root)
    context = recorder.create(config, task, metadata_extra={"algorithm": "beam", "evaluator_id": "course12.toy"})
    model = _ParameterTreeModel()
    result = run_workflow(config, context.run_id, task, environment, GreedyPlanner(model), recorder)
    events = [json.loads(line) for line in (context.run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    return result, model, events, context.run_dir


def test_course12_k_depth_and_request_conditions_reach_the_search_runner(run_config, tmp_path):
    base, _, base_events, base_dir = _run(run_config, tmp_path / "base", branch_factor=2, max_depth=4, max_requests=48)
    k1, _, k1_events, k1_dir = _run(run_config, tmp_path / "k1", branch_factor=1, max_depth=4, max_requests=48)
    k3, _, k3_events, k3_dir = _run(run_config, tmp_path / "k3", branch_factor=3, max_depth=4, max_requests=48)
    d2, _, d2_events, d2_dir = _run(run_config, tmp_path / "d2", branch_factor=2, max_depth=2, max_requests=48)
    d6, _, d6_events, d6_dir = _run(run_config, tmp_path / "d6", branch_factor=2, max_depth=6, max_requests=48)
    b12, _, b12_events, b12_dir = _run(run_config, tmp_path / "b12", branch_factor=2, max_depth=4, max_requests=12)
    b24, _, b24_events, b24_dir = _run(run_config, tmp_path / "b24", branch_factor=2, max_depth=4, max_requests=24)

    def root_candidate_slots(events):
        return sum(
            event["event_type"] == "candidate_assessment" and event["node_id"] == "n0000"
            for event in events
        )

    assert [root_candidate_slots(events) for events in (base_events, k1_events, k3_events)] == [2, 1, 3]
    assert base.metrics["steps"] == 4
    assert d2.metrics["steps"] == 2
    assert d6.metrics["steps"] == 6
    assert b12.search_metrics["all_exploration_cost"]["llm_requests"] <= 12
    assert b24.search_metrics["all_exploration_cost"]["llm_requests"] <= 24
    assert b24.search_metrics["all_exploration_cost"]["llm_requests"] > b12.search_metrics["all_exploration_cost"]["llm_requests"]
    assert b12.termination_reason == "budget_llm_request_limit"
    assert base.execution_status == k1.execution_status == k3.execution_status == "completed"
    for run_dir in (base_dir, k1_dir, k3_dir, d2_dir, d6_dir, b12_dir, b24_dir):
        assert (run_dir / "config.yaml").is_file()
        assert (run_dir / "metadata.json").is_file()
        assert (run_dir / "trajectory.jsonl").is_file()
        assert (run_dir / "result.json").is_file()
