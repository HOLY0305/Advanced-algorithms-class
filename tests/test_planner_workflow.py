from __future__ import annotations

import json

from agent_eval.environments.mini import MiniEnvironmentAdapter
from agent_eval.model import ModelError
from agent_eval.planning.greedy import GreedyPlanner
from agent_eval.recording import RunRecorder
from agent_eval.schemas import ModelUsage
from agent_eval.workflow import run_workflow

from tests._support import FakeModel, response


def _run(config, responses):
    environment = MiniEnvironmentAdapter()
    task = environment.load_task(config.task_id)
    recorder = RunRecorder(config.results_root)
    context = recorder.create(config, task)
    model = FakeModel(responses)
    result = run_workflow(config, context.run_id, task, environment, GreedyPlanner(model), recorder)
    return result, context.run_dir, model


def _success_script():
    return [
        response(tool="lookup_contacts", arguments='{"query":"林可"}', call_id="c1"),
        response(tool="get_network_status", call_id="c2"),
        response(tool="enable_network", call_id="c3"),
        response(
            tool="send_simulated_message",
            arguments='{"contact_id":"contact-001","text":"我已到楼下，请下楼。"}',
            call_id="c4",
        ),
        response(finish_reason="stop", content="完成。"),
    ]


def test_multi_step_tool_observations_return_to_model(run_config) -> None:
    result, run_dir, model = _run(run_config, _success_script())
    assert result.execution_status == "completed"
    assert result.termination_reason == "agent_finished"
    assert result.task_success is True
    assert result.metrics["tool_executions"] == 4
    assert len(model.requests) == 5
    final_messages = model.requests[-1]["messages"]
    tool_messages = [message for message in final_messages if message["role"] == "tool"]
    assert len(tool_messages) == 4
    assert all(message["tool_call_id"] == f"c{index}" for index, message in enumerate(tool_messages, 1))
    model_visible = json.dumps(final_messages, ensure_ascii=False)
    assert "target_contact_id" not in model_visible
    assert "failure_reasons" not in model_visible
    assert json.loads((run_dir / "result.json").read_text(encoding="utf-8"))["task_success"] is True


def test_agent_normal_failure_is_not_a_technical_error(run_config) -> None:
    result, _, _ = _run(run_config, [response(finish_reason="stop", content="完成。")])
    assert result.execution_status == "completed"
    assert result.task_success is False
    assert result.error is None


def test_llm_request_budget_stops_before_next_completion(run_config) -> None:
    limited = run_config.__class__(**{**run_config.__dict__, "max_llm_requests": 1})
    result, _, model = _run(limited, _success_script())
    assert result.execution_status == "stopped"
    assert result.termination_reason == "budget_llm_request_limit"
    assert result.metrics["llm_requests"] == 1
    assert len(model.requests) == 1


def test_tool_budget_stops_without_fabricating_tool_result(run_config) -> None:
    limited = run_config.__class__(**{**run_config.__dict__, "max_tool_executions": 1})
    result, run_dir, model = _run(
        limited,
        [
            response(tool="lookup_contacts", arguments='{"query":"林可"}', call_id="c1"),
            response(tool="get_network_status", call_id="c2"),
        ],
    )
    assert result.execution_status == "stopped"
    assert result.termination_reason == "budget_tool_execution_limit"
    assert result.metrics["tool_executions"] == 1
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(event["event_type"] == "tool_skipped_budget" for event in trace)
    assert len(model.requests) == 2
    returned_tool_ids = [
        message["tool_call_id"]
        for message in model.requests[1]["messages"]
        if message["role"] == "tool"
    ]
    assert returned_tool_ids == ["c1"]


def test_token_preflight_and_actual_usage_limits(run_config) -> None:
    too_small = run_config.__class__(**{**run_config.__dict__, "max_total_tokens": 10})
    result, _, model = _run(too_small, _success_script())
    assert result.execution_status == "stopped"
    assert result.termination_reason == "budget_token_limit"
    assert not model.requests

    overrun_response = response(
        tool="lookup_contacts",
        arguments='{"query":"林可"}',
        usage=ModelUsage(10, 3, 13),
    )
    limited = run_config.__class__(**{**run_config.__dict__, "max_total_tokens": 12})
    result, _, model = _run(limited, [overrun_response])
    assert result.execution_status == "error"
    assert result.termination_reason == "token_budget_overrun"
    assert result.metrics["tool_executions"] == 0
    assert len(model.requests) == 1


def test_unknown_usage_and_model_timeout_are_technical_errors(run_config) -> None:
    result, _, model = _run(
        run_config,
        [response(tool="lookup_contacts", arguments='{"query":"林可"}', usage=None)],
    )
    assert result.execution_status == "error"
    assert result.termination_reason == "token_usage_unknown"
    assert result.metrics["tokens"]["total"] is None
    assert result.metrics["tokens"]["unknown_requests"] == 1
    assert result.metrics["tool_executions"] == 0

    result, _, _ = _run(run_config, [ModelError("model_timeout", "model completion request timed out")])
    assert result.execution_status == "error"
    assert result.termination_reason == "model_timeout"
    assert result.metrics["tokens"]["total"] is None
    assert result.task_success is False


def test_invalid_arguments_are_observations_not_environment_actions(run_config) -> None:
    result, run_dir, model = _run(
        run_config,
        [
            response(tool="get_network_status", arguments='{"extra":true}', call_id="c1"),
            response(finish_reason="stop"),
        ],
    )
    assert result.execution_status == "completed"
    assert result.metrics["tool_executions"] == 0
    tool_feedback = [message for message in model.requests[1]["messages"] if message["role"] == "tool"]
    assert json.loads(tool_feedback[0]["content"])["error"]["code"] == "invalid_arguments"
    assert "evaluator" not in (run_dir / "config.yaml").read_text(encoding="utf-8")


def test_duplicate_tool_call_ids_are_protocol_errors(run_config) -> None:
    duplicate = response(tool="get_network_status", call_id="reused")
    result, _, _ = _run(run_config, [duplicate, response(tool="get_network_status", call_id="reused")])
    assert result.execution_status == "error"
    assert result.termination_reason == "invalid_model_response"
