from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from agent_eval.schemas import ModelResponse, ToolAction, ToolCall


class CandidateProtocolError(ValueError):
    pass


class HeuristicResponseError(ValueError):
    pass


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
