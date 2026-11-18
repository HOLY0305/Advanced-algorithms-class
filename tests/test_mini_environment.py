from __future__ import annotations

import pytest

from agent_eval.environments.mini import MiniEnvironmentAdapter
from agent_eval.schemas import ToolAction


@pytest.fixture
def mini():
    environment = MiniEnvironmentAdapter()
    task = environment.load_task("m1.contact-network-message.v1")
    state = environment.reset(task, seed=17)
    return environment, task, state


def _execute(environment, state, name, arguments):
    action = ToolAction("test-call", name, arguments, "{}")
    assert environment.validate_action(action) is None
    return environment.execute(state, action).value


def _successful_prefix(environment, state):
    assert _execute(environment, state, "lookup_contacts", {"query": "林可"})["contacts"][0]["contact_id"] == "contact-001"
    assert _execute(environment, state, "get_network_status", {})["enabled"] is False
    assert _execute(environment, state, "enable_network", {})["enabled"] is True


def test_fixed_task_resets_and_successful_message(mini) -> None:
    environment, task, state = mini
    assert task.task_text.startswith("请在模拟环境中查找联系人")
    assert [tool.name for tool in task.tools] == [
        "lookup_contacts",
        "get_network_status",
        "enable_network",
        "send_simulated_message",
    ]
    _successful_prefix(environment, state)
    sent = _execute(
        environment,
        state,
        "send_simulated_message",
        {"contact_id": "contact-001", "text": "我已到楼下，请下楼。"},
    )
    assert sent["ok"] is True
    assert sent["message"]["message_id"] == "sim-0001"
    assert environment.evaluate(state).success is True
    reset_state = environment.reset(task, seed=17)
    assert reset_state.network_enabled is False
    assert reset_state.outbox == []


@pytest.mark.parametrize(
    ("contact_id", "text", "expected_reason"),
    [
        ("contact-002", "我已到楼下，请下楼。", "wrong_recipient"),
        ("contact-001", "其他消息", "wrong_message"),
    ],
)
def test_wrong_recipient_or_text_fails(mini, contact_id, text, expected_reason) -> None:
    environment, _, state = mini
    _successful_prefix(environment, state)
    _execute(environment, state, "send_simulated_message", {"contact_id": contact_id, "text": text})
    result = environment.evaluate(state)
    assert result.success is False
    assert expected_reason in result.failure_reasons


def test_offline_send_is_rejected_and_recorded(mini) -> None:
    environment, _, state = mini
    result = _execute(
        environment,
        state,
        "send_simulated_message",
        {"contact_id": "contact-001", "text": "我已到楼下，请下楼。"},
    )
    assert result["ok"] is False
    assert result["error"]["code"] == "network_disabled"
    evaluation = environment.evaluate(state)
    assert "send_attempted_while_offline" in evaluation.failure_reasons
    assert state.outbox == []


def test_extra_message_fails_and_parameters_are_strict(mini) -> None:
    environment, _, state = mini
    _successful_prefix(environment, state)
    arguments = {"contact_id": "contact-001", "text": "我已到楼下，请下楼。"}
    _execute(environment, state, "send_simulated_message", arguments)
    _execute(environment, state, "send_simulated_message", arguments)
    assert "duplicate_or_extra_message" in environment.evaluate(state).failure_reasons

    invalid = ToolAction("bad", "get_network_status", {"extra": True}, "{\"extra\":true}")
    assert environment.validate_action(invalid)["code"] == "invalid_arguments"
