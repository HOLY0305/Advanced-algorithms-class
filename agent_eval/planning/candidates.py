from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from agent_eval.schemas import ModelResponse, ToolAction, ToolCall, ToolSpec


class CandidateProtocolError(ValueError):
    pass


class HeuristicResponseError(ValueError):
    pass


@dataclass(frozen=True)
class CandidateAssessment:
    accepted: bool
    reason: str
    evidence: dict[str, Any]


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    call: ToolCall | None
    action: ToolAction | None
    finish: bool
    content: str | None
    arguments_valid: bool


def parse_candidate(candidate_id: str, response: ModelResponse) -> Candidate:
    calls = response.tool_calls
    if response.finish_reason == "stop" and not calls:
        return Candidate(candidate_id, None, None, True, response.content, True)
    if response.finish_reason != "tool_calls" or len(calls) != 1:
        raise CandidateProtocolError("candidate must be one tool call or a normal finish")
    call = calls[0]
    if call.call_type != "function" or not call.call_id or not call.name:
        raise CandidateProtocolError("tool call must have a function type, ID, and name")
    try:
        arguments = json.loads(call.arguments_raw)
    except (json.JSONDecodeError, TypeError):
        arguments = None
    valid = isinstance(arguments, dict) and all(isinstance(key, str) for key in arguments)
    action = ToolAction(
        call_id=call.call_id,
        name=call.name,
        arguments=arguments if valid else {},
        arguments_raw=call.arguments_raw,
    )
    return Candidate(candidate_id, call, action, False, response.content, valid)


def candidate_key(candidate: Candidate) -> str | None:
    if candidate.finish:
        return "finish"
    if not candidate.arguments_valid or candidate.action is None:
        return None
    return candidate.action.name + "\0" + json.dumps(
        candidate.action.arguments,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


_GENERIC_TERMS = {
    "get", "set", "search", "lookup", "find", "add", "remove", "modify", "send",
    "with", "from", "into", "the", "a", "an", "for", "to", "of", "on", "off",
    "status", "request", "enable", "disable", "simulated", "tool", "function",
}
_GENERIC_CJK = {"模拟", "工具", "读取", "查询", "查找", "开启", "关闭", "状态", "使用", "服务"}


def assess_public_candidate(
    candidate: Candidate,
    tool_specs: list[ToolSpec] | tuple[ToolSpec, ...],
    messages: list[dict[str, Any]],
    *,
    schema_error: dict[str, Any] | None = None,
) -> CandidateAssessment:
    """Check a proposed action using only its public tool schema and Agent-visible messages."""
    if candidate.finish:
        return CandidateAssessment(True, "finish", {})
    if candidate.action is None or not candidate.arguments_valid:
        return CandidateAssessment(False, "invalid_arguments", {})
    if schema_error is not None:
        return CandidateAssessment(False, "schema_rejected", {"validation_error": schema_error})
    tool = next((item for item in tool_specs if item.name == candidate.action.name), None)
    if tool is None:
        return CandidateAssessment(False, "tool_not_exposed", {})

    public_messages = [
        {"index": index, "role": message.get("role"), "text": message.get("content")}
        for index, message in enumerate(messages)
        if message.get("role") in {"user", "tool"} and isinstance(message.get("content"), str)
    ]
    if not public_messages:
        return CandidateAssessment(False, "no_public_evidence", {})

    relevant = _relevance_evidence(tool, candidate.action.arguments, public_messages, tool_specs)
    if not relevant:
        has_boolean = any(type(value) is bool for value in candidate.action.arguments.values())
        return CandidateAssessment(False, "target_mismatch" if has_boolean else "not_task_relevant", {})
    argument_evidence: dict[str, Any] = {}
    reason = _arguments_evidence(
        candidate.action.arguments,
        tool.parameters,
        tool,
        public_messages,
        "arguments",
        argument_evidence,
    )
    if reason is not None:
        reason_code = (
            "unsupported_boolean_intent"
            if _schema_path_is_boolean(tool.parameters, reason)
            else "unsupported_parameter"
        )
        return CandidateAssessment(False, reason_code, {"path": reason, "relevance": relevant})
    return CandidateAssessment(True, "accepted", {"relevance": relevant, "arguments": argument_evidence})


def _tokens(value: str) -> set[str]:
    terms = {item.lower() for item in re.findall(r"[A-Za-z0-9]+", value)}
    normalized = set()
    for item in terms:
        if item.endswith("ies") and len(item) > 4:
            item = item[:-3] + "y"
        elif item.endswith("s") and len(item) > 4:
            item = item[:-1]
        elif item.endswith("er") and len(item) > 6:
            item = item[:-2]
        normalized.add(item)
    for group in re.findall(r"[\u4e00-\u9fff]+", value):
        normalized.update(group[index : index + 2] for index in range(len(group) - 1))
    return normalized - _GENERIC_TERMS - _GENERIC_CJK


def _relevance_evidence(
    tool: ToolSpec,
    arguments: dict[str, Any],
    public_messages: list[dict[str, Any]],
    tool_specs: list[ToolSpec] | tuple[ToolSpec, ...],
) -> dict[str, Any] | None:
    helper_evidence = _helper_relevance_evidence(tool, tool_specs, public_messages)
    if helper_evidence is not None:
        return helper_evidence

    tool_terms = _target_terms(tool)
    for message in public_messages:
        overlap = sorted(tool_terms & _tokens(message["text"]))
        if overlap:
            return {
                "rule": "public_tool_target",
                "message_index": message["index"],
                "role": message["role"],
                "matched_terms": overlap[:5],
            }
    # A search tool can be relevant when its grounded query is the public task entity.
    if any(word in tool.name.lower() for word in ("search", "lookup", "find")):
        for value in arguments.values():
            if isinstance(value, str):
                for message in public_messages:
                    if _value_present(value, message["text"]):
                        return {"message_index": message["index"], "role": message["role"], "matched_argument": value}
    return None


def _target_terms(tool: ToolSpec) -> set[str]:
    # Parameter descriptions often contain generic action words. Keep relevance
    # anchored to the exposed tool identity and its public description.
    return _tokens(" ".join((tool.name, tool.description)))


def _has_required_datetime_inputs(tool: ToolSpec) -> bool:
    properties = tool.parameters.get("properties", {})
    required = set(tool.parameters.get("required", []))
    fields = {"year", "month", "day", "hour", "minute", "second"}
    return (
        isinstance(properties, dict)
        and fields <= required
        and all(
            isinstance(properties.get(name), dict)
            and properties[name].get("type") == "integer"
            for name in fields
        )
    )


def _is_datetime_helper(tool: ToolSpec) -> bool:
    description = tool.description.casefold()
    return (
        _has_required_datetime_inputs(tool)
        and re.search(r"\bdate[\s-]+time\b", description) is not None
        and _has_posix_timestamp_text(description)
    )


def _has_posix_timestamp_text(value: str) -> bool:
    return re.search(r"\bposix\s+timestamp\b", value, re.IGNORECASE) is not None


_DATETIME_PATTERNS = (
    (
        "month_day_year",
        re.compile(
            r"(?<!\d)(?P<month>\d{1,2})/(?P<day>\d{1,2})/(?P<year>\d{4})"
            r"[\s,]+(?P<hour>\d{1,2})(?::(?P<minute>\d{2})(?::(?P<second>\d{2}))?)?\s*"
            r"(?P<ampm>AM|PM)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "iso_year_month_day",
        re.compile(
            r"(?<!\d)(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
            r"[\s,]+(?P<hour>\d{1,2})(?::(?P<minute>\d{2})(?::(?P<second>\d{2}))?)?\s*"
            r"(?P<ampm>AM|PM)\b",
            re.IGNORECASE,
        ),
    ),
)


def _public_datetime_evidence(public_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    matches: list[tuple[dict[str, Any], str, re.Match[str]]] = []
    for message in public_messages:
        if message["role"] != "user":
            continue
        for format_name, pattern in _DATETIME_PATTERNS:
            matches.extend((message, format_name, match) for match in pattern.finditer(message["text"]))
    if len(matches) != 1:
        return None

    message, format_name, match = matches[0]
    parts = match.groupdict()
    year = int(parts["year"])
    month = int(parts["month"])
    day = int(parts["day"])
    hour = int(parts["hour"])
    minute = int(parts["minute"] or 0)
    second = int(parts["second"] or 0)
    ampm = parts["ampm"].upper()
    if format_name == "month_day_year" and day <= 12:
        return None
    if not 1 <= hour <= 12 or not 0 <= minute <= 59 or not 0 <= second <= 59:
        return None
    try:
        date(year, month, day)
    except ValueError:
        return None

    normalized_hour = hour % 12 + (12 if ampm == "PM" else 0)
    values = {
        "year": year,
        "month": month,
        "day": day,
        "hour": normalized_hour,
        "minute": minute,
        "second": second,
    }
    defaulted = [name for name in ("minute", "second") if parts[name] is None]
    return {
        "message_index": message["index"],
        "source_text": match.group(0),
        "date_format": format_name,
        "time_format": "12_hour_ampm",
        "values": values,
        "defaulted_components": defaulted,
    }


def _required_posix_consumer_evidence(
    tools: list[ToolSpec] | tuple[ToolSpec, ...],
    public_messages: list[dict[str, Any]],
) -> dict[str, Any] | None:
    user_messages = [message for message in public_messages if message["role"] == "user"]
    for consumer in tools:
        properties = consumer.parameters.get("properties", {})
        required = consumer.parameters.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            continue
        if not (_target_terms(consumer) and any(
            _target_terms(consumer) & _tokens(message["text"]) for message in user_messages
        )):
            continue
        for name in required:
            parameter = properties.get(name)
            if (
                isinstance(parameter, dict)
                and parameter.get("type") in {"integer", "number"}
                and _has_posix_timestamp_text(str(parameter.get("description", "")))
            ):
                return {
                    "tool": consumer.name,
                    "parameter": name,
                    "description": parameter["description"],
                }
    return None


def _helper_relevance_evidence(
    tool: ToolSpec,
    tools: list[ToolSpec] | tuple[ToolSpec, ...],
    public_messages: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not _is_datetime_helper(tool):
        return None
    datetime_source = _public_datetime_evidence(public_messages)
    consumer = _required_posix_consumer_evidence(tools, public_messages)
    if datetime_source is None or consumer is None:
        return None
    return {
        "rule": "required_input_helper",
        "message_index": datetime_source["message_index"],
        "helper_tool": tool.name,
        "helper_description": tool.description,
        "target_tool": consumer["tool"],
        "required_parameter": consumer["parameter"],
        "required_parameter_description": consumer["description"],
        "contract_basis": "matching public POSIX timestamp description text; ToolSpec has no formal output schema",
    }


def _value_present(value: str | int | float, text: str) -> bool:
    needle = str(value).strip()
    haystack = text.casefold()
    if not needle:
        return False
    if needle.casefold() in haystack:
        return True
    return _tokens(needle) <= _tokens(text)


def _arguments_evidence(
    arguments: Any,
    schema: dict[str, Any],
    tool: ToolSpec,
    public_messages: list[dict[str, Any]],
    path: str,
    evidence: dict[str, Any],
) -> str | None:
    if "const" in schema and arguments == schema["const"]:
        evidence[path] = {"source": "official_schema_const"}
        return None
    if "enum" in schema:
        if arguments not in schema["enum"]:
            return path
        evidence[path] = {"source": "official_schema_enum"}
        return None
    expected_type = schema.get("type")
    if expected_type == "object" and isinstance(arguments, dict):
        properties = schema.get("properties", {})
        normalized_fields: set[str] = set()
        if path == "arguments" and _is_datetime_helper(tool):
            datetime_source = _public_datetime_evidence(public_messages)
            if datetime_source is None:
                return f"{path}.datetime_source"
            normalized_fields = set(datetime_source["values"])
            for name, expected in datetime_source["values"].items():
                if type(arguments.get(name)) is not int or arguments[name] != expected:
                    return f"{path}.{name}"
                omitted = name in datetime_source["defaulted_components"]
                evidence[f"{path}.{name}"] = {
                    "message_index": datetime_source["message_index"],
                    "source_text": datetime_source["source_text"],
                    "rule": "omitted_component_default_zero" if omitted else "public_datetime_normalization",
                    "date_format": datetime_source["date_format"],
                    "time_format": datetime_source["time_format"],
                    "normalized_value": expected,
                }
        for key, value in arguments.items():
            if key in normalized_fields:
                continue
            if key not in properties or not isinstance(properties[key], dict):
                return f"{path}.{key}"
            reason = _arguments_evidence(
                value,
                properties[key],
                tool,
                public_messages,
                f"{path}.{key}",
                evidence,
            )
            if reason is not None:
                return reason
        return None
    if expected_type == "array" and isinstance(arguments, list):
        item_schema = schema.get("items")
        if not isinstance(item_schema, dict):
            return path
        for index, value in enumerate(arguments):
            reason = _arguments_evidence(
                value,
                item_schema,
                tool,
                public_messages,
                f"{path}[{index}]",
                evidence,
            )
            if reason is not None:
                return reason
        return None

    if expected_type == "boolean" and type(arguments) is bool:
        support = _boolean_support(arguments, tool, public_messages)
        if support is None:
            return path
        evidence[path] = support
        return None

    if expected_type in {"string", "integer", "number"} and not isinstance(arguments, bool):
        for message in public_messages:
            if _value_present(arguments, message["text"]):
                evidence[path] = {"message_index": message["index"], "role": message["role"], "rule": "public_value"}
                return None
    return path


def _boolean_support(
    value: bool,
    tool: ToolSpec,
    public_messages: list[dict[str, Any]],
) -> dict[str, Any] | None:
    target_terms = _target_terms(tool)
    if not target_terms:
        return None
    intent_phrases = (
        ("turn on", "enable", "activate", "open ", "fix", "can't access", "cannot access", "开启", "打开", "启用", "修复")
        if value
        else ("turn off", "disable", "deactivate", "close ", "关闭", "禁用")
    )
    for message in public_messages:
        text = message["text"].casefold()
        if message["role"] == "user":
            for segment in _user_intent_segments(text):
                matched = sorted(target_terms & _tokens(segment))
                if matched and _has_non_negated_intent(segment, intent_phrases):
                    return {
                        "message_index": message["index"],
                        "role": "user",
                        "rule": "public_positive_intent" if value else "public_negative_intent",
                        "matched_terms": matched[:5],
                    }
        if message["role"] == "tool":
            matched = sorted(target_terms & _tokens(text))
            if not matched:
                continue
            blocker = re.search(
                r"(?:cannot|can't|unable to).*?(?:turned on|turn on|enabled|enable).*?\b(?:in|when|while)\s+(.+)$",
                text,
            )
            if not value and blocker:
                blocker_terms = target_terms & _tokens(blocker.group(1))
                requested_terms = _requested_target_terms(public_messages)
                blocked_terms = _tokens(text.split(blocker.group(1), 1)[0]) & requested_terms
                if blocker_terms and blocked_terms:
                    return {
                        "message_index": message["index"],
                        "role": "tool",
                        "rule": "visible_blocking_precondition",
                        "matched_terms": sorted(blocker_terms)[:5],
                        "requested_target_terms": sorted(blocked_terms)[:5],
                    }
    return None


def _user_intent_segments(text: str) -> list[str]:
    return [
        segment
        for segment in re.split(r"[,;.!?，；。！？\n]+|\b(?:and|but|or)\b", text)
        if segment.strip()
    ]


def _has_non_negated_intent(segment: str, phrases: tuple[str, ...]) -> bool:
    for phrase in phrases:
        start = segment.find(phrase)
        while start >= 0:
            prefix = segment[:start]
            if re.search(r"(?:\bdo\s+not|\bdon't|\bnever|\bnot)\s*$", prefix) is None:
                return True
            start = segment.find(phrase, start + len(phrase))
    return False


def _requested_target_terms(
    public_messages: list[dict[str, Any]],
) -> set[str]:
    user_messages = [message for message in public_messages if message["role"] == "user"]
    requested: set[str] = set()
    for message in user_messages:
        requested.update(_tokens(message["text"]))
    return requested


def _schema_path_is_boolean(schema: dict[str, Any], path: str) -> bool:
    current: Any = schema
    relative_path = path.removeprefix("arguments.")
    for part in relative_path.split("."):
        key = part.split("[", 1)[0]
        if not isinstance(current, dict):
            return False
        properties = current.get("properties", {})
        if not isinstance(properties, dict):
            return False
        current = properties.get(key)
    return isinstance(current, dict) and current.get("type") == "boolean"


def parse_heuristic(content: str | None) -> tuple[float, str]:
    if not isinstance(content, str):
        raise HeuristicResponseError("heuristic response must be JSON text")
    try:
        value: Any = json.loads(content)
    except json.JSONDecodeError as exc:
        raise HeuristicResponseError("heuristic response must be valid JSON") from exc
    if not isinstance(value, dict) or set(value) != {"score", "rationale"}:
        raise HeuristicResponseError("heuristic response must contain exactly score and rationale")
    score = value["score"]
    rationale = value["rationale"]
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise HeuristicResponseError("heuristic score must be a finite number in [0, 1]")
    score = float(score)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise HeuristicResponseError("heuristic score must be a finite number in [0, 1]")
    if not isinstance(rationale, str):
        raise HeuristicResponseError("heuristic rationale must be text")
    return score, rationale
