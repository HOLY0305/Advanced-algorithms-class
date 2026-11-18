from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from agent_eval.schemas import ModelResponse, ToolSpec


@dataclass(frozen=True)
class PlanDecision:
    response: ModelResponse


class Planner(Protocol):
    def next_decision(
        self,
        messages: Sequence[dict[str, Any]],
        tool_specs: Sequence[ToolSpec],
        *,
        max_output_tokens: int,
        seed: int,
    ) -> PlanDecision: ...
