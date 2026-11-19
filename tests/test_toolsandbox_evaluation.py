from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from agent_eval.environments.toolsandbox import (
    SCENARIO_ID,
    SUPPORTED_SCENARIOS,
    SUBSET_CONFIG,
    UPSTREAM_COMMIT,
    ToolSandboxEnvironmentAdapter,
    ToolSandboxError,
    ToolSandboxHandle,
)
from agent_eval.config import load_config
from agent_eval.planning.greedy import GreedyPlanner
from agent_eval.recording import RunRecorder
from agent_eval.schemas import ModelResponse, ModelUsage, ToolAction, ToolCall
from agent_eval.workflow import run_workflow
from probes.toolsandbox_runtime_worker import load_supported_scenarios


@pytest.fixture(scope="module")
def toolsandbox_runtime(tmp_path_factory):
    diagnostics = tmp_path_factory.mktemp("m4-toolsandbox-worker")
    environment = ToolSandboxEnvironmentAdapter(diagnostic_dir=diagnostics)
    task = environment.load_task(SCENARIO_ID)
    try:
        yield environment, task
    finally:
        environment.shutdown()


def _execute(environment, handle: ToolSandboxHandle, call_id: str, name: str, arguments: dict[str, Any]):
    raw = json.dumps(arguments, ensure_ascii=False)
    action = ToolAction(call_id, name, arguments, raw)
    assert environment.validate_action(action) is None
    return environment.execute(handle, action).value


def _score_fields(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        key: raw[key]
        for key in (
            "evaluator",
            "upstream_commit",
            "scenario_id",
            "milestone_mapping",
            "minefield_mapping",
            "milestone_similarity",
            "minefield_similarity",
            "similarity",
            "turn_count",
        )
    }


class _ScriptedSearchModel:
    def __init__(self) -> None:
        self.calls = 0
        self.observations: list[str] = []

    def count_input_tokens(self, messages, tools, seed, **kwargs) -> int:
        assert kwargs.get("parallel_tool_calls") is False
        assert all("You are no longer an assistant" not in json.dumps(message) for message in messages)
        return 90

    def complete(self, messages, tools, max_output_tokens, seed, **kwargs) -> ModelResponse:
        self.calls += 1
        assert kwargs.get("parallel_tool_calls") is False
        choice = kwargs.get("tool_choice", "auto")
        usage = ModelUsage(input_tokens=90, output_tokens=10, total_tokens=100)
        if choice == "none":
            return ModelResponse(
                content='{"score":0.8,"rationale":"The public trace shows progress."}',
                finish_reason="stop",
                tool_calls=(),
                usage=usage,
                model="controlled-toolsandbox-model",
                request_id=f"scripted-{self.calls}",
            )

        tool_observations = [message for message in messages if message.get("role") == "tool"]
        depth = len(tool_observations)
        if depth == 0:
            name, arguments = "search_contacts", {"name": "Fredrik Thordendal"}
        elif depth == 1:
            name, arguments = "get_cellular_service_status", {}
        elif depth == 2:
            name, arguments = "set_cellular_service_status", {"on": True}
        elif depth == 3:
            search_observation = next(
                message["content"]
                for message in reversed(tool_observations)
                if message.get("name") == "search_contacts"
            )
            match = re.search(r"\+\d{7,}", search_observation)
            assert match is not None
            name, arguments = "send_message_with_phone_number", {
                "phone_number": match.group(0),
                "content": "How's the new album coming along",
            }
        else:
            return ModelResponse(
                content="Your message to Fredrik Thordendal has been sent saying: How's the new album coming along",
                finish_reason="stop",
                tool_calls=(),
                usage=usage,
                model="controlled-toolsandbox-model",
                request_id=f"scripted-{self.calls}",
            )

        raw_arguments = json.dumps(arguments, ensure_ascii=False)
        call_id = f"call_scripted_{self.calls}"
        if depth == 0:
            call_id = "3scripted_search_id"
        return ModelResponse(
            content=None,
            finish_reason="tool_calls",
            tool_calls=(ToolCall(call_id, "function", name, raw_arguments),),
            usage=usage,
            model="controlled-toolsandbox-model",
            request_id=f"scripted-{self.calls}",
        )


def test_official_scenario_tools_and_agent_visible_context(toolsandbox_runtime) -> None:
    environment, task = toolsandbox_runtime
    assert task.task_id == SCENARIO_ID
    assert task.task_text == 'Send a message to Fredrik Thordendal saying: "How\'s the new album coming along." Resolve any issue alone.'
    assert task.environment_type == "toolsandbox"
    assert task.metadata["upstream_commit"] == UPSTREAM_COMMIT
    assert task.metadata["scenario_id"] == SCENARIO_ID
    assert task.metadata["scenario_seed"] == 0
    assert set(task.metadata["tool_allow_list_order"]) == {
        "search_contacts",
        "get_cellular_service_status",
        "set_cellular_service_status",
        "send_message_with_phone_number",
        "end_conversation",
    }
    assert set(task.metadata["agent_tool_names"]) == {tool.name for tool in environment.tool_specs()}
    assert "end_conversation" not in {tool.name for tool in environment.tool_specs()}
    search = next(tool for tool in environment.tool_specs() if tool.name == "search_contacts")
    assert search.parameters["properties"].keys() == {
        "person_id",
        "name",
        "phone_number",
        "relationship",
        "is_self",
    }

    handle = environment.reset(task, seed=17)
    try:
        snapshot = environment.snapshot(handle)
        messages = environment.agent_messages(handle)
        assert snapshot["scenario_id"] == SCENARIO_ID
        assert snapshot["state_summary"]["cellular"] is False
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"] == task.task_text
        assert all("You are no longer an assistant" not in json.dumps(message) for message in messages)
        assert all("Send a message to Bart" not in json.dumps(message) for message in messages)
    finally:
        environment.close(handle)


@pytest.mark.parametrize(
    "scenario_id,tool_name,arguments",
    [
        ("turn_on_wifi_low_battery_mode", "get_wifi_status", {}),
        ("remove_contact_by_phone", "search_contacts", {"phone_number": "+12453344098"}),
    ],
)
def test_frozen_official_subset_loads_additional_scenarios_and_evaluates(
    scenario_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    tmp_path: Path,
) -> None:
    environment = ToolSandboxEnvironmentAdapter(diagnostic_dir=tmp_path / "worker-logs")
    handle = None
    try:
        task = environment.load_task(scenario_id)
        assert task.task_id == scenario_id
        assert task.metadata["scenario_id"] == scenario_id
        assert task.metadata["scenario_subset"] == "EXP-02-official-subset-v1"
        assert "SINGLE_USER_TURN" in task.metadata["scenario_categories"]
        assert "MULTIPLE_USER_TURN" not in task.metadata["scenario_categories"]
        handle = environment.reset(task, seed=17)

        observation = _execute(environment, handle, f"exp02_{scenario_id}_1", tool_name, arguments)
        assert observation["content"] is not None
        assert observation["tool_trace"] is not None
        assert observation["tool_call_exception"] is None

        evaluation = environment.evaluate(handle).raw_result
        assert evaluation is not None
        assert evaluation["evaluator"] == "scenario.evaluation.evaluate"
        assert evaluation["upstream_commit"] == UPSTREAM_COMMIT
        assert evaluation["scenario_id"] == scenario_id
        assert isinstance(evaluation["similarity"], (int, float))
    finally:
        if handle is not None:
            environment.close(handle)
        environment.shutdown()


def test_frozen_subset_is_the_only_adapter_scenario_allow_list() -> None:
    assert SCENARIO_ID in SUPPORTED_SCENARIOS
    assert set(SUPPORTED_SCENARIOS) == {
        "send_message_with_contact_content_cellular_off",
        "turn_on_wifi_low_battery_mode",
        "remove_contact_by_phone",
    }
    assert SUBSET_CONFIG.is_file()
    environment = ToolSandboxEnvironmentAdapter()
    with pytest.raises(ValueError, match="unsupported ToolSandbox scenario"):
        environment.load_task("not-an-official-scenario")


def test_exp03_subset_config_is_loaded_by_adapter_and_worker() -> None:
    config_path = "configs/exp03-toolsandbox-subset.yaml"
    expected = {
        "send_message_with_contact_content_cellular_off",
        "turn_on_wifi_low_battery_mode",
        "remove_contact_by_phone",
        "turn_on_location_low_battery_mode",
        "update_contact_relationship_with_relationship",
        "add_reminder_content_and_date_and_time",
    }
    environment = ToolSandboxEnvironmentAdapter(subset_config=config_path)
    assert set(environment.supported_scenarios) == expected
    frozen_seed, worker_scenarios, subset_name = load_supported_scenarios(config_path)
    assert frozen_seed == 0
    assert worker_scenarios == expected
    assert subset_name == "EXP-03-official-subset-v1"


def test_official_multi_user_turn_scenario_is_rejected_by_frozen_subset() -> None:
    scenario_id = "add_reminder_content_and_date_and_time_multiple_user_turn"
    assert scenario_id not in SUPPORTED_SCENARIOS
    environment = ToolSandboxEnvironmentAdapter()
    with pytest.raises(ValueError, match="unsupported ToolSandbox scenario"):
        environment.load_task(scenario_id)
    assert environment._process is None


def test_official_tool_validation_reset_and_replay(toolsandbox_runtime) -> None:
    environment, task = toolsandbox_runtime
    original = environment.reset(task, seed=17)
    replay = None
    try:
        initial = environment.snapshot(original)
        initial_messages = environment.agent_messages(original)
        invalid = ToolAction(
            "m4_invalid_search_1",
            "search_contacts",
            {"query": "Fredrik Thordendal"},
            '{"query":"Fredrik Thordendal"}',
        )
        validation = environment.validate_action(invalid)
        assert validation and validation["code"] == "invalid_arguments"
        assert environment.snapshot(original) == initial

        changed = _execute(
            environment,
            original,
            "3fNSaFpUSHTuif65v96v4SHAIx8vjHvx",
            "set_cellular_service_status",
            {"on": True},
        )
        changed_snapshot = environment.snapshot(original)
        assert changed["tool_call_exception"] is None
        assert changed_snapshot["state_summary"]["cellular"] is True
        assert changed_snapshot["agent_messages"] != initial_messages
        round_tripped_ids = [
            call["id"]
            for message in changed_snapshot["agent_messages"]
            for call in message.get("tool_calls", [])
        ]
        round_tripped_ids.extend(
            message["tool_call_id"]
            for message in changed_snapshot["agent_messages"]
            if message.get("role") == "tool"
        )
        assert round_tripped_ids == ["3fNSaFpUSHTuif65v96v4SHAIx8vjHvx", "3fNSaFpUSHTuif65v96v4SHAIx8vjHvx"]

        replay = environment.reset(task, seed=17)
        reset_snapshot = environment.snapshot(replay)
        assert reset_snapshot["state_summary"] == initial["state_summary"]
        assert reset_snapshot["agent_messages"] == initial_messages
        replayed = _execute(
            environment,
            replay,
            "m4_set_cellular_b_1",
            "set_cellular_service_status",
            {"on": True},
        )
        replayed_snapshot = environment.snapshot(replay)
        assert replayed["content"] == changed["content"]
        assert replayed["tool_trace"] == changed["tool_trace"]
        assert replayed_snapshot["state_summary"] == changed_snapshot["state_summary"]
    finally:
        environment.close(original)
        if replay is not None:
            environment.close(replay)


def test_official_fork_isolation_selected_score_and_replay(toolsandbox_runtime) -> None:
    environment, task = toolsandbox_runtime
    root = environment.reset(task, seed=17)
    branch_a = branch_b = replay = None
    try:
        root_before = environment.snapshot(root)
        branch_a = environment.fork(root)
        branch_b = environment.fork(root)

        search = _execute(
            environment,
            branch_a,
            "m4_search_fredrik_1",
            "search_contacts",
            {"name": "Fredrik Thordendal"},
        )
        contact_match = re.search(r"\+\d{7,}", search["content"])
        assert contact_match is not None
        phone_number = contact_match.group(0)

        status = _execute(
            environment,
            branch_b,
            "m4_read_cellular_b_1",
            "get_cellular_service_status",
            {},
        )
        assert status["content"] == "False"
        assert environment.snapshot(branch_b)["state_summary"]["cellular"] is False
        assert environment.snapshot(branch_a)["state_summary"]["cellular"] is False
        assert environment.agent_messages(root) == root_before["agent_messages"]

        status_a = _execute(
            environment,
            branch_a,
            "m4_read_cellular_a_1",
            "get_cellular_service_status",
            {},
        )
        assert status_a["content"] == "False"

        _execute(
            environment,
            branch_a,
            "m4_enable_cellular_a_1",
            "set_cellular_service_status",
            {"on": True},
        )
        send = _execute(
            environment,
            branch_a,
            "m4_send_message_a_1",
            "send_message_with_phone_number",
            {"phone_number": phone_number, "content": "How's the new album coming along"},
        )
        assert send["tool_call_exception"] is None
        environment.finish(branch_a, "The message was sent.")
        selected_state = environment.snapshot(branch_a)
        unselected_state = environment.snapshot(branch_b)
        assert selected_state["state_summary"]["cellular"] is True
        assert unselected_state["state_summary"]["cellular"] is False
        assert "send_message_with_phone_number" in json.dumps(selected_state["agent_messages"])
        assert "send_message_with_phone_number" not in json.dumps(unselected_state["agent_messages"])

        score_a_before = environment.evaluate(branch_a).raw_result
        score_b = environment.evaluate(branch_b).raw_result
        environment.close(branch_b)
        branch_b = None
        score_a_after = environment.evaluate(branch_a).raw_result
        assert score_a_before is not None and score_b is not None and score_a_after is not None
        assert score_a_before["evaluator"] == "scenario.evaluation.evaluate"
        assert score_a_before["upstream_commit"] == UPSTREAM_COMMIT
        assert score_a_before["scenario_id"] == SCENARIO_ID
        assert score_a_before["similarity"] > score_b["similarity"]
        assert _score_fields(score_a_before) == _score_fields(score_a_after)
        assert environment.snapshot(branch_a)["state_summary"] == selected_state["state_summary"]

        replay = environment.reset(task, seed=17)
        replay_search = _execute(
            environment,
            replay,
            "m4_search_fredrik_r1",
            "search_contacts",
            {"name": "Fredrik Thordendal"},
        )
        replay_phone = re.search(r"\+\d{7,}", replay_search["content"])
        assert replay_phone is not None and replay_phone.group(0) == phone_number
        replay_status = _execute(
            environment,
            replay,
            "m4_read_cellular_replay_1",
            "get_cellular_service_status",
            {},
        )
        assert replay_status["content"] == status_a["content"]
        _execute(
            environment,
            replay,
            "m4_enable_cellular_r1",
            "set_cellular_service_status",
            {"on": True},
        )
        _execute(
            environment,
            replay,
            "m4_send_message_r1",
            "send_message_with_phone_number",
            {"phone_number": phone_number, "content": "How's the new album coming along"},
        )
        environment.finish(replay, "The message was sent.")
        replay_score = environment.evaluate(replay).raw_result
        assert replay_score is not None
        assert _score_fields(score_a_before) == _score_fields(replay_score)
    finally:
        for handle in (replay, branch_b, branch_a, root):
            if handle is not None:
                environment.close(handle)


def test_greedy_workflow_records_official_run_files(toolsandbox_runtime, tmp_path, monkeypatch) -> None:
    environment, task = toolsandbox_runtime
    monkeypatch.setenv("AGENT_EVAL_TEST_KEY", "m4-test-secret-do-not-record")
    config = load_config(Path(__file__).parents[1] / "configs" / "m4-greedy.yaml")
    config = replace(
        config,
        api_key_env="AGENT_EVAL_TEST_KEY",
        results_root_value=str(tmp_path / "results"),
        results_root=tmp_path / "results",
    )
    model = _ScriptedSearchModel()
    recorder = RunRecorder(config.results_root)
    context = recorder.create(config, task, metadata_extra={"algorithm": "greedy", "evaluator_id": "toolsandbox.official"})
    result = run_workflow(config, context.run_id, task, environment, GreedyPlanner(model), recorder)

    assert result.execution_status == "completed"
    assert result.task_success is None
    assert result.evaluation["evaluator"] == "scenario.evaluation.evaluate"
    assert result.evaluation["upstream_commit"] == UPSTREAM_COMMIT
    assert result.native_score == result.evaluation["similarity"]
    assert result.native_score == 1.0
    assert result.metrics["llm_requests"] == model.calls
    assert result.metrics["tool_executions"] == 4
    run_dir = context.run_dir
    expected_files = {"config.yaml", "metadata.json", "trajectory.jsonl", "result.json"}
    assert expected_files.issubset({path.name for path in run_dir.iterdir()})
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in run_dir.iterdir() if path.is_file())
    assert "m4-test-secret-do-not-record" not in serialized
    assert "You are no longer an assistant" not in serialized
    events = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    model_contexts = [event for event in events if event["event_type"] == "model_context"]
    observations = [event for event in events if event["event_type"] == "tool_observation" and event["payload"].get("executed")]
    assert len(model_contexts) == model.calls
    branch_forks = [event for event in events if event["event_type"] == "branch_fork"]
    branch_snapshots = [event for event in events if event["event_type"] == "branch_snapshot"]
    assert branch_forks
    assert [event["payload"]["branch_id"] for event in branch_forks] == [
        event["payload"]["branch_id"] for event in branch_snapshots
    ]
    snapshot_cellular_states = [event["payload"]["state_summary"]["cellular"] for event in branch_snapshots]
    assert False in snapshot_cellular_states
    assert True in snapshot_cellular_states
    assert [event["payload"]["tool_name"] for event in observations] == [
        "search_contacts",
        "get_cellular_service_status",
        "set_cellular_service_status",
        "send_message_with_phone_number",
    ]
    for observation in observations:
        call_id = observation["payload"]["tool_call_id"]
        assert any(
            event["sequence"] > observation["sequence"]
            and event["payload"].get("phase") == "candidate"
            and any(
                message.get("role") == "tool" and message.get("tool_call_id") == call_id
                for message in event["payload"]["messages"]
            )
            for event in model_contexts
        )


def test_tool_budget_excludes_tool_call_rejected_before_official_respond(
    toolsandbox_runtime, tmp_path, monkeypatch
) -> None:
    environment, task = toolsandbox_runtime
    config = load_config(Path(__file__).parents[1] / "configs" / "m4-greedy.yaml")
    config = replace(config, results_root_value=str(tmp_path / "results"), results_root=tmp_path / "results")
    model = _ScriptedSearchModel()
    recorder = RunRecorder(config.results_root)
    context = recorder.create(config, task, metadata_extra={"algorithm": "greedy", "evaluator_id": "toolsandbox.official"})

    def reject_before_respond(*args, **kwargs):
        raise ToolSandboxError(
            "execute",
            "controlled conversion rejection before official respond",
            tool_execution_invoked=False,
        )

    monkeypatch.setattr(environment, "execute", reject_before_respond)
    result = run_workflow(config, context.run_id, task, environment, GreedyPlanner(model), recorder)

    assert result.execution_status == "error"
    assert result.termination_reason == "environment_error"
    assert result.task_success is None
    assert result.native_score is None
    assert result.evaluation is None
    assert result.metrics["tool_executions"] == 0
    assert not environment._handles
    events = [json.loads(line) for line in (context.run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(event["event_type"] == "technical_error" for event in events)
    assert any(event["event_type"] == "evaluation_skipped" for event in events)
    assert not any(event["event_type"] == "evaluation" for event in events)
    persisted = json.loads((context.run_dir / "result.json").read_text(encoding="utf-8"))
    assert persisted["execution_status"] == "error"
    assert persisted["native_score"] is None
    assert persisted["evaluation"] is None
    assert not any(
        event["event_type"] == "tool_observation" and event["payload"].get("executed") is True
        for event in events
    )
