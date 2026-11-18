from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_eval.schemas import ModelResponse, ModelUsage, ToolCall


def response(
    *,
    tool: str | None = None,
    arguments: str = "{}",
    call_id: str = "call-1",
    finish_reason: str | None = None,
    usage: ModelUsage | None = ModelUsage(10, 2, 12),
    content: str | None = None,
) -> ModelResponse:
    calls = (ToolCall(call_id, "function", tool, arguments),) if tool else ()
    return ModelResponse(
        content=content,
        finish_reason=finish_reason or ("tool_calls" if tool else "stop"),
        tool_calls=calls,
        usage=usage,
        model="route-a1-qwen3-vl-8b",
        request_id="test-request",
    )


class FakeModel:
    def __init__(self, responses: list[ModelResponse | Exception], input_tokens: int = 10) -> None:
        self.responses = list(responses)
        self.input_tokens = input_tokens
        self.requests: list[dict[str, Any]] = []

    def count_input_tokens(self, messages, tools, seed, **kwargs):
        return self.input_tokens

    def complete(self, messages, tools, max_output_tokens, seed, **kwargs):
        self.requests.append(
            {
                "messages": [dict(message) for message in messages],
                "tools": list(tools),
                "max_output_tokens": max_output_tokens,
                "seed": seed,
                **kwargs,
            }
        )
        if not self.responses:
            raise AssertionError("FakeModel has no scripted response")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
