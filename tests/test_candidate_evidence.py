from __future__ import annotations

import json

from agent_eval.environments.mini import MiniEnvironmentAdapter
from agent_eval.planning.candidates import Candidate, assess_public_candidate
from agent_eval.schemas import ToolAction, ToolCall, ToolSpec
from agent_eval.workflow import _SearchNode, _unresolved_visible_tool_errors


def _candidate(name: str, arguments: dict) -> Candidate:
    raw = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    call = ToolCall("call-1", "function", name, raw)
    action = ToolAction("call-1", name, arguments, raw)
    return Candidate("c1", call, action, False, None, True)


def test_public_candidate_gate_uses_task_and_tool_observations_only() -> None:
    environment = MiniEnvironmentAdapter()
    task = environment.load_task("m3.multi-step.dependency-001")
    visible = [
        {"role": "system", "content": "hidden target contact_id=contact-secret"},
        {"role": "user", "content": task.task_text},
    ]
    query = _candidate("lookup_contacts", {"query": "周宁"})
    accepted = assess_public_candidate(query, list(task.tools), visible)
    assert accepted.accepted is True
    assert accepted.evidence["arguments"]["arguments.query"]["role"] == "user"

    send_with_unknown_id = _candidate(
        "send_simulated_message",
        {"contact_id": "contact-999", "text": "我已到门口。"},
    )
    rejected = assess_public_candidate(send_with_unknown_id, list(task.tools), visible)
    assert rejected.accepted is False
    assert rejected.reason == "unsupported_parameter"
    assert rejected.evidence["path"] == "arguments.contact_id"

    visible.append(
        {
            "role": "tool",
            "content": '{"ok":true,"contacts":[{"contact_id":"contact-101","name":"周宁"}]}',
        }
    )
    send_with_observed_id = _candidate(
        "send_simulated_message",
        {"contact_id": "contact-101", "text": "我已到门口。"},
    )
    accepted_after_observation = assess_public_candidate(send_with_observed_id, list(task.tools), visible)
    assert accepted_after_observation.accepted is True
    assert accepted_after_observation.evidence["arguments"]["arguments.contact_id"]["role"] == "tool"

    enum_tool = ToolSpec(
        name="set_relationship",
        description="Update contact relationship",
        parameters={
            "type": "object",
            "properties": {"relationship": {"type": "string", "enum": ["friend", "family"]}},
            "required": ["relationship"],
        },
    )
    enum_candidate = _candidate("set_relationship", {"relationship": "friend"})
    enum_assessment = assess_public_candidate(
        enum_candidate,
        [enum_tool],
        [{"role": "user", "content": "Update this contact relationship"}],
    )
    assert enum_assessment.accepted is True
    assert enum_assessment.evidence["arguments"]["arguments.relationship"]["source"] == "official_schema_enum"


def test_candidate_gate_rejects_unrelated_tools_and_grounds_toggle_values() -> None:
    environment = MiniEnvironmentAdapter()
    tool = next(spec for spec in environment.tool_specs() if spec.name == "enable_network")
    unrelated = [
        {"role": "user", "content": "查找联系人周宁"},
    ]
    candidate = _candidate("enable_network", {})
    assessment = assess_public_candidate(candidate, [tool], unrelated)
    assert assessment.accepted is False
    assert assessment.reason == "not_task_relevant"

    wifi_tool = ToolSpec(
        name="set_wifi_status",
        description="Enable / Disable wifi",
        parameters={
            "type": "object",
            "properties": {"on": {"type": "boolean", "description": "If we want to turn on wifi"}},
            "required": ["on"],
        },
    )
    turn_on = _candidate("set_wifi_status", {"on": True})
    grounded = assess_public_candidate(turn_on, [wifi_tool], [{"role": "user", "content": "Turn on wifi"}])
    assert grounded.accepted is True
    assert grounded.evidence["arguments"]["arguments.on"]["rule"] == "public_positive_intent"

    low_battery_tool = ToolSpec(
        name="set_low_battery_mode_status",
        description="Enable / Disable low battery mode",
        parameters={
            "type": "object",
            "properties": {"on": {"type": "boolean", "description": "If we want to turn on low battery mode"}},
            "required": ["on"],
        },
    )
    disable_blocker = _candidate("set_low_battery_mode_status", {"on": False})
    public_error = [
        {"role": "user", "content": "Turn on wifi"},
        {"role": "tool", "content": "PermissionError: Wifi cannot be turned on in low battery mode"},
    ]
    blocker_assessment = assess_public_candidate(disable_blocker, [low_battery_tool], public_error)
    assert blocker_assessment.accepted is True
    assert blocker_assessment.evidence["arguments"]["arguments.on"]["rule"] == "visible_blocking_precondition"


def test_finish_recheck_requires_the_same_tool_and_normalized_arguments_to_succeed() -> None:
    environment = MiniEnvironmentAdapter()
    task = environment.load_task("m3.multi-step.dependency-001")
    root = _SearchNode("n0000", None, 0, None, [], 0)
    failed_observation = {"ok": False, "error": {"code": "offline"}}
    failed_text = json.dumps(failed_observation, ensure_ascii=False, separators=(",", ":"))
    failed = _SearchNode(
        "n0001", root.node_id, 1, None,
        [{"role": "tool", "content": failed_text}], 1,
        action={"tool_name": "send_simulated_message", "arguments": {"contact_id": "contact-101", "text": "msg"}},
        observation=failed_observation,
    )
    other_success = _SearchNode(
        "n0002", failed.node_id, 2, None,
        [
            {"role": "tool", "content": failed_text},
            {"role": "tool", "content": '{"ok":true}'},
        ], 2,
        action={"tool_name": "send_simulated_message", "arguments": {"contact_id": "contact-102", "text": "msg"}},
        observation={"ok": True},
    )
    nodes = {item.node_id: item for item in (root, failed, other_success)}
    unresolved = _unresolved_visible_tool_errors(other_success, nodes, task)
    assert unresolved == [
        {"tool_name": "send_simulated_message", "arguments": {"contact_id": "contact-101", "text": "msg"}}
    ]

    retry_success = _SearchNode(
        "n0003", other_success.node_id, 3, None,
        [
            {"role": "tool", "content": failed_text},
            {"role": "tool", "content": '{"ok":true}'},
            {"role": "tool", "content": '{"ok":true,"message":"sent"}'},
        ], 3,
        action={"tool_name": "send_simulated_message", "arguments": {"text": "msg", "contact_id": "contact-101"}},
        observation={"ok": True, "message": "sent"},
    )
    nodes[retry_success.node_id] = retry_success
    assert _unresolved_visible_tool_errors(retry_success, nodes, task) == []
