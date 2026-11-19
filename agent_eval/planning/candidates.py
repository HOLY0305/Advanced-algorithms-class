from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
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

    relevant = _relevance_evidence(tool, candidate.action.arguments, public_messages)
    if not relevant:
        return CandidateAssessment(False, "not_task_relevant", {})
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
        return CandidateAssessment(False, "unsupported_parameter", {"path": reason, "relevance": relevant})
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


def _schema_terms(value: Any) -> str:
    if isinstance(value, dict):
        parts: list[str] = []
        for key, item in value.items():
            parts.append(str(key))
            parts.append(_schema_terms(item))
        return " ".join(parts)
    if isinstance(value, list):
        return " ".join(_schema_terms(item) for item in value)
    return str(value) if isinstance(value, (str, int, float)) else ""


def _relevance_evidence(
    tool: ToolSpec,
    arguments: dict[str, Any],
    public_messages: list[dict[str, Any]],
) -> dict[str, Any] | None:
    schema_text = " ".join((tool.name, tool.description, _schema_terms(tool.parameters)))
    tool_terms = _tokens(schema_text)
    for message in public_messages:
        overlap = sorted(tool_terms & _tokens(message["text"]))
        if overlap:
            return {"message_index": message["index"], "role": message["role"], "matched_terms": overlap[:5]}
    # A search tool can be relevant when its grounded query is the public task entity.
    if any(word in tool.name.lower() for word in ("search", "lookup", "find")):
        for value in arguments.values():
            if isinstance(value, str):
                for message in public_messages:
                    if _value_present(value, message["text"]):
                        return {"message_index": message["index"], "role": message["role"], "matched_argument": value}
    return None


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
        for key, value in arguments.items():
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
        support = _boolean_support(arguments, schema, tool, public_messages)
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
    property_schema: dict[str, Any],
    tool: ToolSpec,
    public_messages: list[dict[str, Any]],
) -> dict[str, Any] | None:
    target_terms = _tokens(" ".join((tool.name, tool.description, str(property_schema.get("description", "")))))
    if not target_terms:
        return None
    for message in public_messages:
        text = message["text"].casefold()
        message_terms = _tokens(text)
        matched = sorted(target_terms & message_terms)
        if not matched:
            continue
        if message["role"] == "user":
            if value and any(phrase in text for phrase in ("turn on", "enable", "activate", "open ", "fix", "can't access", "cannot access", "开启", "打开", "启用", "修复")):
                return {"message_index": message["index"], "role": "user", "rule": "public_positive_intent", "matched_terms": matched[:5]}
            if not value and any(phrase in text for phrase in ("turn off", "disable", "deactivate", "close ", "关闭", "禁用")):
                return {"message_index": message["index"], "role": "user", "rule": "public_negative_intent", "matched_terms": matched[:5]}
        if message["role"] == "tool":
            if value and any(phrase in text for phrase in ("not enabled", "is off", "disabled", "cannot access", "can't access")):
                return {"message_index": message["index"], "role": "tool", "rule": "visible_disabled_state", "matched_terms": matched[:5]}
            if (
                not value
                and re.search(r"(?:cannot|can't|unable to).*(?:turned on|enabled).*(?:in|when|while)\s+", text)
                and matched[-1] in _tokens(text.split(" in ")[-1])
            ):
                return {"message_index": message["index"], "role": "tool", "rule": "visible_blocking_precondition", "matched_terms": matched[:5]}
    return None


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
