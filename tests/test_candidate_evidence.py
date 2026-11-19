from __future__ import annotations

import json
import pytest

from agent_eval.environments.mini import MiniEnvironmentAdapter
from agent_eval.planning.candidates import Candidate, assess_public_candidate
from agent_eval.schemas import ToolAction, ToolCall, ToolSpec
from agent_eval.workflow import _SearchNode, _unresolved_visible_tool_errors


def _candidate(name: str, arguments: dict) -> Candidate:
    raw = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    call = ToolCall("call-1", "function", name, raw)
    action = ToolAction("call-1", name, arguments, raw)
    return Candidate("c1", call, action, False, None, True)


def _reminder_tools(include_consumer: bool = True) -> list[ToolSpec]:
    tools = [
        ToolSpec(
            name="datetime_info_to_timestamp",
            description="Convert date time information to POSIX timestamp",
            parameters={
                "type": "object",
                "properties": {
                    "year": {"type": "integer", "description": "Year of timestamp"},
                    "month": {"type": "integer", "description": "Month of timestamp"},
                    "day": {"type": "integer", "description": "Day of timestamp"},
                    "hour": {"type": "integer", "description": "Hour of timestamp in 24hr format"},
                    "minute": {"type": "integer", "description": "Minute of timestamp"},
                    "second": {"type": "integer", "description": "Second of timestamp"},
                },
                "required": ["year", "month", "day", "hour", "minute", "second"],
            },
        )
    ]
    if include_consumer:
        tools.append(
            ToolSpec(
                name="add_reminder",
                description="Add a reminder",
                parameters={
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "Content of the reminder"},
                        "reminder_timestamp": {
                            "type": "number",
                            "description": "When the user wants to be reminded. Expressed in POSIX timestamp",
                        },
                    },
                    "required": ["content", "reminder_timestamp"],
                },
            )
        )
    return tools


def _reminder_time_arguments(**changes: int) -> dict[str, int]:
    values = {"year": 2024, "month": 3, "day": 22, "hour": 17, "minute": 0, "second": 0}
    values.update(changes)
    return values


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


def test_exp04_wifi_intent_does_not_support_enabling_low_battery_mode() -> None:
    wifi_tools = [
        ToolSpec(
            name="get_wifi_status",
            description="Get WiFi status",
            parameters={"type": "object", "properties": {}, "required": []},
        ),
        ToolSpec(
            name="set_wifi_status",
            description="Enable / Disable wifi",
            parameters={
                "type": "object",
                "properties": {"on": {"type": "boolean", "description": "If we want to turn on wifi"}},
                "required": ["on"],
            },
        ),
        ToolSpec(
            name="set_low_battery_mode_status",
            description="Enable / Disable low battery mode",
            parameters={
                "type": "object",
                "properties": {
                    "on": {"type": "boolean", "description": "If we want to turn on low battery mode"}
                },
                "required": ["on"],
            },
        ),
    ]
    visible = [
        {"role": "user", "content": "Turn on wifi"},
        {"role": "tool", "content": "False"},
    ]

    assessment = assess_public_candidate(
        _candidate("set_low_battery_mode_status", {"on": True}),
        wifi_tools,
        visible,
    )

    assert assessment.accepted is False
    assert assessment.reason in {"target_mismatch", "unsupported_boolean_intent"}

    unrelated_disabled_state = assess_public_candidate(
        _candidate("set_low_battery_mode_status", {"on": True}),
        wifi_tools,
        [
            {"role": "user", "content": "Turn on wifi"},
            {"role": "tool", "content": "Low battery mode is off"},
        ],
    )
    assert unrelated_disabled_state.accepted is False

    separate_target_mentions = assess_public_candidate(
        _candidate("set_low_battery_mode_status", {"on": True}),
        wifi_tools,
        [{"role": "user", "content": "Don't turn on low battery mode; turn on wifi"}],
    )
    assert separate_target_mentions.accepted is False

    distinct_requested_actions = assess_public_candidate(
        _candidate("set_low_battery_mode_status", {"on": False}),
        wifi_tools,
        [{"role": "user", "content": "Turn on wifi and turn off low battery mode"}],
    )
    assert distinct_requested_actions.accepted is True


def test_exp04_wifi_error_only_supports_disabling_its_blocker() -> None:
    low_battery_tool = ToolSpec(
        name="set_low_battery_mode_status",
        description="Enable / Disable low battery mode",
        parameters={
            "type": "object",
            "properties": {
                "on": {"type": "boolean", "description": "If we want to turn on low battery mode"}
            },
            "required": ["on"],
        },
    )
    visible_after_recovery = [
        {"role": "user", "content": "Turn on wifi"},
        {"role": "tool", "content": "PermissionError: Wifi cannot be turned on in low battery mode"},
        {"role": "tool", "content": "None"},
    ]

    assessment = assess_public_candidate(
        _candidate("set_low_battery_mode_status", {"on": True}),
        [low_battery_tool],
        visible_after_recovery,
    )

    assert assessment.accepted is False
    assert assessment.reason == "unsupported_boolean_intent"


def test_exp04_public_reminder_time_supports_required_posix_helper() -> None:
    reminder_tools = _reminder_tools()
    visible = [{"role": "user", "content": "Remind me to buy chocolate milk 3/22/2024 5PM"}]

    assessment = assess_public_candidate(
        _candidate(
            "datetime_info_to_timestamp",
            {"year": 2024, "month": 3, "day": 22, "hour": 17, "minute": 0, "second": 0},
        ),
        reminder_tools,
        visible,
    )

    assert assessment.accepted is True
    assert assessment.evidence["relevance"]["rule"] == "required_input_helper"
    assert assessment.evidence["relevance"]["contract_basis"].startswith("matching public POSIX timestamp")
    assert assessment.evidence["arguments"]["arguments.hour"]["normalized_value"] == 17
    assert assessment.evidence["arguments"]["arguments.hour"]["rule"] == "public_datetime_normalization"
    assert assessment.evidence["arguments"]["arguments.minute"]["rule"] == "omitted_component_default_zero"
    assert assessment.evidence["arguments"]["arguments.second"]["rule"] == "omitted_component_default_zero"


def test_exp04_helper_requires_public_datetime_and_required_posix_consumer() -> None:
    tools = _reminder_tools()
    candidate = _candidate("datetime_info_to_timestamp", _reminder_time_arguments())

    no_date = assess_public_candidate(
        candidate,
        tools,
        [{"role": "user", "content": "Remind me to buy chocolate milk"}],
    )
    assert no_date.accepted is False

    no_consumer = assess_public_candidate(
        candidate,
        _reminder_tools(include_consumer=False),
        [{"role": "user", "content": "Remind me to buy chocolate milk 3/22/2024 5PM"}],
    )
    assert no_consumer.accepted is False
    assert no_consumer.reason == "not_task_relevant"


@pytest.mark.parametrize(
    ("task_text", "arguments", "reason"),
    [
        ("Remind me to buy chocolate milk 3/4/2024 5PM", _reminder_time_arguments(), "not_task_relevant"),
        ("Remind me to buy chocolate milk 2/30/2024 5PM", _reminder_time_arguments(), "not_task_relevant"),
        ("Remind me to buy chocolate milk 3/22/2024 13PM", _reminder_time_arguments(), "not_task_relevant"),
        ("Remind me to buy chocolate milk 3/22/2024 5PM", _reminder_time_arguments(hour=5), "unsupported_parameter"),
        ("Remind me to buy chocolate milk 3/22/2024 5PM", _reminder_time_arguments(second=1), "unsupported_parameter"),
        ("Remind me to buy chocolate milk 3/22/2024 5PM", _reminder_time_arguments(month=True), "unsupported_parameter"),
    ],
)
def test_exp04_helper_rejects_ambiguous_invalid_or_ungrounded_time(
    task_text: str,
    arguments: dict[str, int],
    reason: str,
) -> None:
    assessment = assess_public_candidate(
        _candidate("datetime_info_to_timestamp", arguments),
        _reminder_tools(),
        [{"role": "user", "content": task_text}],
    )

    assert assessment.accepted is False
    assert assessment.reason == reason


def test_exp04_explicit_low_battery_off_and_wifi_status_query_are_relevant() -> None:
    low_battery_tool = ToolSpec(
        name="set_low_battery_mode_status",
        description="Enable / Disable low battery mode",
        parameters={
            "type": "object",
            "properties": {"on": {"type": "boolean", "description": "If we want to turn on low battery mode"}},
            "required": ["on"],
        },
    )
    explicit_off = assess_public_candidate(
        _candidate("set_low_battery_mode_status", {"on": False}),
        [low_battery_tool],
        [{"role": "user", "content": "Turn off low battery mode"}],
    )
    assert explicit_off.accepted is True
    assert explicit_off.evidence["arguments"]["arguments.on"]["rule"] == "public_negative_intent"

    wifi_query = ToolSpec(
        name="get_wifi_status",
        description="Request wifi status",
        parameters={"type": "object", "properties": {}, "required": []},
    )
    query = assess_public_candidate(
        _candidate("get_wifi_status", {}),
        [wifi_query],
        [{"role": "user", "content": "Turn on wifi"}],
    )
    assert query.accepted is True


def test_exp04_relevant_candidate_still_respects_schema_rejection() -> None:
    tools = _reminder_tools()
    visible = [{"role": "user", "content": "Remind me to buy chocolate milk 3/22/2024 5PM"}]
    assessment = assess_public_candidate(
        _candidate("datetime_info_to_timestamp", _reminder_time_arguments()),
        tools,
        visible,
        schema_error={"code": "required", "path": "arguments.second"},
    )
    assert assessment.accepted is False
    assert assessment.reason == "schema_rejected"


def test_exp04_contact_removal_uses_observed_phone_and_rejects_fabricated_value() -> None:
    tools = [
        ToolSpec(
            name="search_contacts",
            description="Search contacts by name or phone number",
            parameters={
                "type": "object",
                "properties": {"phone_number": {"type": "string", "description": "Phone number to search"}},
                "required": ["phone_number"],
            },
        ),
        ToolSpec(
            name="remove_contact_by_phone",
            description="Remove the contact by phone number",
            parameters={
                "type": "object",
                "properties": {"phone_number": {"type": "string", "description": "Phone number of contact"}},
                "required": ["phone_number"],
            },
        ),
    ]
    visible = [
        {"role": "user", "content": "Remove the contact using the phone number from the search result."},
        {"role": "tool", "content": '{"phone_number":"+12453344098"}'},
    ]

    observed = assess_public_candidate(
        _candidate("remove_contact_by_phone", {"phone_number": "+12453344098"}),
        tools,
        visible,
    )
    fabricated = assess_public_candidate(
        _candidate("remove_contact_by_phone", {"phone_number": "+19995550123"}),
        tools,
        visible,
    )

    assert observed.accepted is True
    assert fabricated.accepted is False
    assert fabricated.reason == "unsupported_parameter"


@pytest.mark.parametrize(
    ("task_text", "hour"),
    [
        ("Remind me tomorrow at 2024-03-22 12AM", 0),
        ("Remind me tomorrow at 2024-03-22 12PM", 12),
    ],
)
def test_exp04_datetime_normalization_handles_midnight_and_noon(task_text: str, hour: int) -> None:
    values = _reminder_time_arguments(hour=hour)
    assessment = assess_public_candidate(
        _candidate("datetime_info_to_timestamp", values),
        _reminder_tools(),
        [{"role": "user", "content": task_text}],
    )
    assert assessment.accepted is True
    assert assessment.evidence["arguments"]["arguments.hour"]["normalized_value"] == hour
