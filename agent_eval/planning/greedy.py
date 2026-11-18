from __future__ import annotations

from typing import Any, Sequence

from agent_eval.model import ModelAdapter
from agent_eval.planning.base import PlanDecision
from agent_eval.schemas import ToolSpec


class GreedyPlanner:
    """One model decision at a time, with observations returned in message history."""

    def __init__(self, model: ModelAdapter) -> None:
        self.model = model

    def next_decision(
        self,
        messages: Sequence[dict[str, Any]],
        tool_specs: Sequence[ToolSpec],
        *,
        max_output_tokens: int,
        seed: int,
        parallel_tool_calls: bool | None = None,
    ) -> PlanDecision:
        response = self.model.complete(
            messages,
            tool_specs,
            max_output_tokens,
            seed,
            parallel_tool_calls=parallel_tool_calls,
        )
        return PlanDecision(response=response)
