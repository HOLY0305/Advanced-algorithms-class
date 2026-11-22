from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml
from agent_eval.model import ModelError
from agent_eval.schemas import EvaluationResult, ModelResponse, ModelUsage, TaskSpec, ToolAction, ToolCall, ToolObservation, ToolSpec
from agent_eval.shared_pool import build_shared_pool, replay_pool


_ACTIONS = {
    (): ["x", "y"],
    ("x",): ["x1", "x2"],
    ("y",): ["y1", "y2"],
    ("x", "x1"): ["xa", "xb"],
    ("y", "y1"): ["ya", "yb"],
    ("y", "y2"): ["yc", "yd"],
    ("x", "xa"): ["xa1", "xa2"],
    ("y", "ya"): ["ya1", "ya2"],
    ("y", "yb"): ["yb1", "yb2"],
}
_SCORES = {
    ("x",): 0.90,
    ("y",): 0.80,
    ("x", "x1"): 0.95,
    ("x", "x2"): 0.70,
    ("y", "y1"): 0.94,
    ("y", "y2"): 0.60,
    ("x", "x1", "xa"): 0.51,
    ("x", "x1", "xb"): 0.40,
    ("y", "y1", "ya"): 0.99,
    ("y", "y1", "yb"): 0.98,
    ("y", "y2", "yc"): 0.30,
    ("y", "y2", "yd"): 0.20,
    ("x", "x1", "xa", "xa1"): 0.55,
    ("x", "x1", "xa", "xa2"): 0.20,
    ("y", "y1", "ya", "ya1"): 0.91,
    ("y", "y1", "ya", "ya2"): 0.70,
    ("y", "y1", "yb", "yb1"): 0.89,
    ("y", "y1", "yb", "yb2"): 0.60,
}


class _ToyHandle:
    def __init__(self, branch_id: str, path: tuple[str, ...] = (), history: list[dict[str, Any]] | None = None):
        self.branch_id = branch_id
        self.path = path
        self.history = list(history or [])


class _ToyEnvironment:
    def __init__(self, *, create_uuid: bool = False):
        self.create_uuid = create_uuid
        self.task: TaskSpec | None = None
        self.next_branch = 0
        self.next_uuid = 0
        self.execute_count = 0
        self.execution_paths: list[tuple[str, ...]] = []
        self._tool = ToolSpec(
            "step",
            "Advance one toy task step",
            {"type": "object", "properties": {"label": {"type": "string", "enum": ["x", "y", "x1", "x2", "y1", "y2", "xa", "xb", "ya", "yb", "yc", "yd", "xa1", "xa2", "ya1", "ya2", "yb1", "yb2", "create", "bad"]}}, "required": ["label"]},
        )

    def reset(self, task: TaskSpec, seed: int) -> _ToyHandle:
        self.task = task
        self.next_branch += 1
        return _ToyHandle(f"branch-{self.next_branch}")

    def fork(self, handle: _ToyHandle) -> _ToyHandle:
        self.next_branch += 1
        clone = copy.deepcopy(handle)
        clone.branch_id = f"branch-{self.next_branch}"
        return clone

    def tool_specs(self) -> list[ToolSpec]:
        return [self._tool]

    def validate_action(self, action: ToolAction) -> dict[str, Any] | None:
        label = action.arguments.get("label")
        if action.name != "step" or not isinstance(label, str) or label == "bad":
            return {"code": "invalid_arguments", "message": "invalid toy action", "retryable": False}
        return None

    def execute(self, handle: _ToyHandle, action: ToolAction) -> ToolObservation:
        self.execute_count += 1
        label = action.arguments["label"]
        handle.path = (*handle.path, label)
        observation: dict[str, Any] = {"path": list(handle.path), "label": label}
        if self.create_uuid:
            self.next_uuid += 1
            observation["generated_id"] = f"uuid-{self.next_uuid}"
        content = json.dumps(observation, ensure_ascii=False, sort_keys=True)
        handle.history.append({"role": "tool", "tool_call_id": action.call_id, "name": action.name, "content": content})
        self.execution_paths.append(handle.path)
        return ToolObservation({"content": content, **observation})

    def finish(self, handle: _ToyHandle, content: str | None) -> None:
        handle.history.append({"role": "assistant", "content": content or ""})

    def agent_messages(self, handle: _ToyHandle) -> list[dict[str, Any]]:
        assert self.task is not None
        return [{"role": "user", "content": self.task.task_text}, *copy.deepcopy(handle.history)]

    def snapshot(self, handle: _ToyHandle) -> dict[str, Any]:
        return {"branch_id": handle.branch_id, "path": list(handle.path), "history": copy.deepcopy(handle.history)}

    def evaluate(self, handle: _ToyHandle) -> EvaluationResult:
        score = _SCORES.get(handle.path, 0.0)
        return EvaluationResult(None, score, evaluator_id="toy.fixture", raw_result={"similarity": score, "path": list(handle.path)})

    def close(self, handle: _ToyHandle) -> None:
        del handle


class _TreeModel:
    def __init__(self, actions: dict[tuple[str, ...], list[str]] | None = None, scores: dict[tuple[str, ...], float] | None = None):
        self.actions = actions or _ACTIONS
        self.scores = scores or _SCORES
        self.candidate_slots: dict[tuple[str, ...], int] = {}
        self.requests: list[dict[str, Any]] = []

    @staticmethod
    def _path(messages: list[dict[str, Any]]) -> tuple[str, ...]:
        contents: list[str] = []
        for message in messages:
            if message.get("role") == "tool" and isinstance(message.get("content"), str):
                contents.append(message["content"])
        if not contents and messages and messages[-1].get("role") == "user":
            try:
                prompt = json.loads(messages[-1]["content"])
            except (TypeError, json.JSONDecodeError):
                prompt = None
            for message in prompt.get("visible_history", []) if isinstance(prompt, dict) else []:
                if message.get("role") == "tool" and isinstance(message.get("content"), str):
                    contents.append(message["content"])
        path: tuple[str, ...] = ()
        for content in contents:
            try:
                value = json.loads(content)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and isinstance(value.get("path"), list):
                path = tuple(value["path"])
        return path

    def count_input_tokens(self, messages, tools, seed, **kwargs):
        return 10

    def complete(self, messages, tools, max_output_tokens, seed, **kwargs):
        self.requests.append({"messages": copy.deepcopy(messages), "seed": seed, "tool_choice": kwargs.get("tool_choice")})
        if kwargs.get("tool_choice") == "none":
            path = self._path(messages)
            score = self.scores.get(path, 0.1)
            content = json.dumps({"score": score, "rationale": "score from public toy path"})
            return ModelResponse(content, "stop", (), ModelUsage(10, 3, 13), "toy-model", f"request-{len(self.requests)}")
        path = self._path(messages)
        slot = self.candidate_slots.get(path, 0)
        self.candidate_slots[path] = slot + 1
        choices = self.actions.get(path, ["finish", "finish"])
        label = choices[slot] if slot < len(choices) else "finish"
        if label == "finish":
            return ModelResponse("done", "stop", (), ModelUsage(10, 2, 12), "toy-model", f"request-{len(self.requests)}")
        call = ToolCall(f"call-{'-'.join(path) or 'root'}-{slot}", "function", "step", json.dumps({"label": label}))
        return ModelResponse(None, "tool_calls", (call,), ModelUsage(10, 2, 12), "toy-model", f"request-{len(self.requests)}")


def _task(environment: _ToyEnvironment) -> TaskSpec:
    return TaskSpec("toy-tree", "1", "toolsandbox", "Find a public path in the toy fixture", tuple(environment.tool_specs()), "test", metadata={})


def _config(
    run_config,
    *,
    seed: int = 17,
    max_depth: int = 4,
    max_requests: int = 48,
    max_tokens: int = 64000,
    max_tools: int = 32,
):
    return replace(
        run_config,
        model_alias="toy-model",
        environment_type="toolsandbox",
        task_id="toy-tree",
        planner_type="greedy",
        branch_factor=2,
        beam_width=2,
        max_depth=max_depth,
        candidate_method="independent",
        candidate_gate="schema_only",
        finish_policy="original",
        max_total_tokens=max_tokens,
        max_llm_requests=max_requests,
        max_tool_executions=max_tools,
        seed=seed,
        scenario_seed=0,
    )


def test_shared_tree_matches_tot_top1_top2_and_expands_greedy_only_node(run_config):
    environment = _ToyEnvironment()
    model = _TreeModel()
    pool = build_shared_pool(_config(run_config), _task(environment), environment, model)
    greedy = pool["policies"]["greedy"]
    beam = pool["policies"]["beam"]
    by_path = {tuple(node["state_snapshot"]["path"]): node for node in pool["nodes"]}

    assert by_path[("x",)]["score"] == 0.90
    assert by_path[("y",)]["score"] == 0.80
    assert by_path[("x", "x1")]["score"] == 0.95
    assert by_path[("y", "y1")]["score"] == 0.94
    assert tuple(by_path[("x",)]["state_snapshot"]["path"]) == ("x",)
    greedy_only = next(
        node["node_id"]
        for node in pool["nodes"]
        if node["action"] and node["action"]["arguments"].get("label") == "xa"
    )
    assert greedy_only in greedy["expanded_node_ids"]
    assert greedy_only not in beam["expanded_node_ids"]
    assert beam["selected_node_id"] != greedy["selected_node_id"]
    assert len(beam["pruned_node_ids"]) > len(greedy["pruned_node_ids"])
    assert environment.execute_count == pool["physical_build_cost"]["tool_executions"]


def test_shared_nodes_have_one_candidate_observation_and_value_and_replay_offline(run_config):
    environment = _ToyEnvironment()
    model = _TreeModel()
    pool = build_shared_pool(_config(run_config), _task(environment), environment, model)
    shared_nodes = [node for node in pool["nodes"] if set(node["scored_by"]) == {"greedy", "beam"}]
    assert shared_nodes
    for node in shared_nodes:
        value_calls = [request for request in pool["model_requests"] if request["phase"] == "heuristic" and request["node_id"] == node["node_id"]]
        assert len(value_calls) == 1
        assert node["value_request"]["response"] == value_calls[0]["response"]
        assert set(node["scored_by"]) == {"greedy", "beam"}
    assert len(model.requests) == pool["physical_build_cost"]["completion_requests"]
    assert pool["physical_build_cost"]["completion_requests"] == len(pool["model_requests"])
    assert pool["physical_build_cost"]["known_tokens"] == sum(
        request["response"]["usage"]["total_tokens"]
        for request in pool["model_requests"]
        if request.get("response", {}).get("usage", {}).get("known") is True
    )
    first = replay_pool(pool)
    second = replay_pool(pool)
    assert first == second
    for name in ("greedy", "beam"):
        assert first[name]["selected_node_id"] == pool["policies"][name]["selected_node_id"]
        assert first[name]["selected_path_node_ids"] == pool["policies"][name]["selected_path_node_ids"]
        assert first[name]["logical_policy_cost"]["llm_requests"] == pool["policies"][name]["logical_policy_cost"]["llm_requests"]
        assert first[name]["logical_policy_cost"]["tokens"] == pool["policies"][name]["logical_policy_cost"]["tokens"]
        assert first[name]["logical_policy_cost"]["tool_executions"] == pool["policies"][name]["logical_policy_cost"]["tool_executions"]
    assert first["greedy"]["model_calls"] == first["beam"]["model_calls"] == 0
    assert first["greedy"]["tool_calls"] == first["beam"]["tool_calls"] == 0
    assert all("similarity" not in _canonical(request["messages"]).lower() for request in pool["model_requests"])
    root_requests = [request for request in pool["model_requests"] if request["node_id"] == "root" and request["phase"] == "candidate"]
    assert len(root_requests) == 2
    assert all(set(request["logical_policies"]) == {"greedy", "beam"} for request in root_requests)


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def test_exp09_scenario_manifest_is_the_frozen_official_twelve():
    source_root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((source_root / "configs" / "exp09-fixed-12-subset.yaml").read_text(encoding="utf-8"))
    scenario_ids = [item["id"] for item in config["scenarios"]]
    assert config["source"]["commit"] == "c8571d7854316d2e1c5f288e59fe1e34e53f6dd1"
    assert len(scenario_ids) == 12
    assert len(set(scenario_ids)) == 12
    assert scenario_ids[0] == "get_wifi"
    assert scenario_ids[-1] == "remove_reminder_with_recency_latest_alt_3_distraction_tools"


def test_shared_dynamic_tool_output_is_executed_once_and_siblings_are_isolated(run_config):
    environment = _ToyEnvironment(create_uuid=True)
    actions = {(): ["create", "create"], ("create",): ["x", "y"]}
    model = _TreeModel(actions, {("create",): 0.8, ("create", "x"): 0.7, ("create", "y"): 0.6})
    pool = build_shared_pool(_config(run_config, max_depth=2), _task(environment), environment, model)
    created = [node for node in pool["nodes"] if node["action"] and node["action"]["arguments"].get("label") == "create"]
    assert len(created) == 1
    assert created[0]["observation"]["generated_id"] == "uuid-1"
    assert created[0]["scored_by"] == ["beam", "greedy"]
    children = [node for node in pool["nodes"] if node["parent_id"] == created[0]["node_id"]]
    assert {tuple(node["state_snapshot"]["path"]) for node in children} == {("create", "x"), ("create", "y")}
    assert all(tuple(node["state_snapshot"]["path"])[:1] == ("create",) for node in children)
    assert environment.execute_count == 3


def test_schema_rejection_finish_and_depth_limit_keep_search_semantics(run_config):
    environment = _ToyEnvironment()
    model = _TreeModel({(): ["bad", "x"], ("x",): ["finish", "finish"]}, {("x",): 0.8})
    pool = build_shared_pool(_config(run_config, max_depth=1), _task(environment), environment, model)
    root_rows = [item for item in pool["candidate_responses"] if item["parent_id"] == "root"]
    assert root_rows[0]["rejection_reason"] == "schema_rejected"
    assert pool["policies"]["greedy"]["termination_reason"] == "max_depth"
    assert pool["policies"]["beam"]["termination_reason"] == "max_depth"
    assert pool["policies"]["greedy"]["official_evaluation"] is not None

    finish_env = _ToyEnvironment()
    finish_model = _TreeModel({(): ["finish", "finish"]}, {(): 0.75})
    finish_pool = build_shared_pool(_config(run_config, max_depth=2), _task(finish_env), finish_env, finish_model)
    assert finish_pool["policies"]["greedy"]["termination_reason"] == "agent_finished"
    assert sum(row.get("finish") is True for row in finish_pool["nodes"]) == 1


def test_invalid_response_and_budget_exhaustion_are_not_normal_task_failures(run_config):
    class InvalidModel(_TreeModel):
        def complete(self, messages, tools, max_output_tokens, seed, **kwargs):
            if kwargs.get("tool_choice") != "none":
                self.requests.append({"messages": copy.deepcopy(messages), "seed": seed, "tool_choice": kwargs.get("tool_choice")})
                calls = (
                    ToolCall("bad-a", "function", "step", '{"label":"x"}'),
                    ToolCall("bad-b", "function", "step", '{"label":"y"}'),
                )
                return ModelResponse(None, "tool_calls", calls, ModelUsage(10, 2, 12), "toy-model", "bad")
            return super().complete(messages, tools, max_output_tokens, seed, **kwargs)

    env = _ToyEnvironment()
    bad = InvalidModel()
    bad_pool = build_shared_pool(_config(run_config), _task(env), env, bad)
    assert bad_pool["status"] == "completed_with_errors"
    assert bad_pool["policies"]["greedy"]["execution_status"] == "error"
    assert bad_pool["policies"]["greedy"]["termination_reason"] == "invalid_model_response"
    assert bad_pool["policies"]["greedy"]["official_evaluation"] is None

    budget_env = _ToyEnvironment()
    budget_model = _TreeModel({(): ["x", "y"]}, {("x",): 0.9})
    budget_pool = build_shared_pool(_config(run_config, max_depth=1, max_requests=1), _task(budget_env), budget_env, budget_model)
    replay = replay_pool(budget_pool)
    for name in ("greedy", "beam"):
        result = budget_pool["policies"][name]
        assert result["execution_status"] == "stopped"
        assert result["termination_reason"] == "budget_llm_request_limit"
        assert result["logical_policy_cost"]["llm_requests"] == 1
        assert result["logical_policy_cost"]["tool_executions"] == 1
        assert result["official_evaluation"] is not None
        assert replay[name]["selected_path_node_ids"] == result["selected_path_node_ids"]
        assert replay[name]["logical_policy_cost"]["llm_requests"] == result["logical_policy_cost"]["llm_requests"]
        assert replay[name]["logical_policy_cost"]["tool_executions"] == result["logical_policy_cost"]["tool_executions"]


def test_token_and_tool_budget_stops_are_recorded_and_replayable(run_config):
    token_env = _ToyEnvironment()
    token_model = _TreeModel({(): ["x", "y"]}, {("x",): 0.9})
    token_pool = build_shared_pool(
        _config(run_config, max_depth=1, max_tokens=25),
        _task(token_env),
        token_env,
        token_model,
    )
    token_replay = replay_pool(token_pool)
    for name in ("greedy", "beam"):
        policy = token_pool["policies"][name]
        assert policy["execution_status"] == "stopped"
        assert policy["termination_reason"] == "budget_token_limit"
        assert policy["logical_policy_cost"]["tokens"] == 25
        assert token_replay[name]["logical_policy_cost"]["tokens"] == 25

    tool_env = _ToyEnvironment()
    tool_model = _TreeModel({(): ["x", "y"]}, {("x",): 0.9})
    tool_pool = build_shared_pool(
        _config(run_config, max_depth=1, max_tools=1),
        _task(tool_env),
        tool_env,
        tool_model,
    )
    tool_replay = replay_pool(tool_pool)
    for name in ("greedy", "beam"):
        policy = tool_pool["policies"][name]
        assert policy["execution_status"] == "stopped"
        assert policy["termination_reason"] == "budget_tool_execution_limit"
        assert policy["logical_policy_cost"]["tool_executions"] == 1
        assert tool_replay[name]["logical_policy_cost"]["tool_executions"] == 1


def test_model_transport_error_is_technical_and_unknown_usage_is_not_zero(run_config):
    class TimeoutModel(_TreeModel):
        def complete(self, messages, tools, max_output_tokens, seed, **kwargs):
            self.requests.append({"messages": copy.deepcopy(messages), "seed": seed, "tool_choice": kwargs.get("tool_choice")})
            raise ModelError("model_timeout", "synthetic timeout")

    environment = _ToyEnvironment()
    pool = build_shared_pool(_config(run_config), _task(environment), environment, TimeoutModel())
    replay = replay_pool(pool)
    assert pool["status"] == "completed_with_errors"
    assert pool["physical_build_cost"]["completion_requests"] == 1
    assert pool["physical_build_cost"]["unknown_token_requests"] == 1
    for name in ("greedy", "beam"):
        policy = pool["policies"][name]
        assert policy["execution_status"] == "error"
        assert policy["termination_reason"] == "model_timeout"
        assert policy["logical_policy_cost"]["tokens"] is None
        assert policy["logical_policy_cost"]["unknown_token_requests"] == 1
        assert policy["official_evaluation"] is None
        assert replay[name]["logical_policy_cost"]["tokens"] is None


def test_environment_execution_error_preserves_charged_and_unknown_tool_cost(run_config):
    class UncertainToolEnvironment(_ToyEnvironment):
        def execute(self, handle: _ToyHandle, action: ToolAction) -> ToolObservation:
            raise RuntimeError("synthetic execution failure")

    environment = UncertainToolEnvironment()
    model = _TreeModel({(): ["x", "y"]})
    pool = build_shared_pool(_config(run_config), _task(environment), environment, model)
    replay = replay_pool(pool)
    assert pool["status"] == "completed_with_errors"
    assert pool["physical_build_cost"]["tool_adapter_attempts"] == 1
    assert pool["physical_build_cost"]["tool_executions"] == 0
    assert pool["physical_build_cost"]["unknown_tool_execution_attempts"] == 1
    failed = next(row for row in pool["candidate_responses"] if row.get("tool_execution_invoked") is None)
    assert failed["tool_budget_consumed_by"] == ["beam", "greedy"]
    for name in ("greedy", "beam"):
        policy = pool["policies"][name]
        assert policy["execution_status"] == "error"
        assert policy["termination_reason"] == "environment_error"
        assert policy["logical_policy_cost"]["tool_executions"] == 1
        assert policy["official_evaluation"] is None
        assert replay[name]["logical_policy_cost"]["tool_executions"] == 1


def test_confirmed_uninvoked_tool_failure_releases_budget_reservation(run_config):
    class NotInvokedError(RuntimeError):
        tool_execution_invoked = False

    class NotInvokedEnvironment(_ToyEnvironment):
        def execute(self, handle: _ToyHandle, action: ToolAction) -> ToolObservation:
            raise NotInvokedError("tool adapter rejected before invocation")

    environment = NotInvokedEnvironment()
    pool = build_shared_pool(_config(run_config), _task(environment), environment, _TreeModel({(): ["x", "y"]}))
    replay = replay_pool(pool)
    failed = next(row for row in pool["candidate_responses"] if row.get("tool_execution_invoked") is False)
    assert failed["tool_budget_consumed_by"] == []
    for name in ("greedy", "beam"):
        assert pool["policies"][name]["logical_policy_cost"]["tool_executions"] == 0
        assert replay[name]["logical_policy_cost"]["tool_executions"] == 0
