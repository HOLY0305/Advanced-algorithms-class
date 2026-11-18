from __future__ import annotations

from dataclasses import dataclass

from agent_eval.schemas import ModelUsage


@dataclass(frozen=True)
class LLMReservation:
    input_tokens: int
    output_tokens: int
    remaining_before: int

    @property
    def reserved_total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class UsageSettlement:
    known: bool
    token_count_mismatch: bool = False
    token_budget_overrun: bool = False


class BudgetManager:
    """Run-scoped model and tool accounting shared by every search branch."""

    def __init__(self, max_total_tokens: int, max_llm_requests: int, max_tool_executions: int) -> None:
        self.max_total_tokens = max_total_tokens
        self.max_llm_requests = max_llm_requests
        self.max_tool_executions = max_tool_executions
        self.llm_requests = 0
        self.tool_executions = 0
        self.known_input_tokens = 0
        self.known_output_tokens = 0
        self.known_total_tokens = 0
        self.unknown_token_requests = 0
        self._in_flight: LLMReservation | None = None

    def llm_stop_reason(self) -> str | None:
        if self.llm_requests >= self.max_llm_requests:
            return "budget_llm_request_limit"
        return None

    def reserve_llm(self, input_tokens: int, requested_output_tokens: int) -> LLMReservation | str:
        if self._in_flight is not None:
            raise RuntimeError("an LLM request is already reserved")
        request_stop = self.llm_stop_reason()
        if request_stop:
            return request_stop
        if type(input_tokens) is not int or input_tokens < 0:
            raise ValueError("input_tokens must be a non-negative integer")
        remaining = self.max_total_tokens - self.known_total_tokens
        output_tokens = min(requested_output_tokens, remaining - input_tokens)
        if output_tokens < 1:
            return "budget_token_limit"
        reservation = LLMReservation(input_tokens, output_tokens, remaining)
        self._in_flight = reservation
        return reservation

    def start_llm_attempt(self, reservation: LLMReservation) -> None:
        if reservation is not self._in_flight:
            raise RuntimeError("LLM reservation is not active")
        if self.llm_requests >= self.max_llm_requests:
            self._in_flight = None
            raise RuntimeError("LLM request budget changed before request start")
        self.llm_requests += 1

    def settle_llm(self, reservation: LLMReservation, usage: ModelUsage | None) -> UsageSettlement:
        if reservation is not self._in_flight:
            raise RuntimeError("LLM reservation is not active")
        self._in_flight = None
        if not self._valid_usage(usage):
            self.unknown_token_requests += 1
            return UsageSettlement(known=False)

        assert usage is not None
        input_tokens = usage.input_tokens
        output_tokens = usage.output_tokens
        total_tokens = usage.total_tokens
        assert input_tokens is not None and output_tokens is not None and total_tokens is not None

        mismatch = input_tokens != reservation.input_tokens
        overrun = (
            total_tokens > reservation.reserved_total
            or self.known_total_tokens + total_tokens > self.max_total_tokens
        )
        self.known_input_tokens += input_tokens
        self.known_output_tokens += output_tokens
        self.known_total_tokens += total_tokens
        return UsageSettlement(known=True, token_count_mismatch=mismatch, token_budget_overrun=overrun)

    def record_unknown_request(self, reservation: LLMReservation) -> None:
        if reservation is not self._in_flight:
            raise RuntimeError("LLM reservation is not active")
        self._in_flight = None
        self.unknown_token_requests += 1

    def can_execute_tool(self) -> bool:
        return self.tool_executions < self.max_tool_executions

    def start_tool_execution(self) -> None:
        if not self.can_execute_tool():
            raise RuntimeError("tool execution budget changed before execution")
        self.tool_executions += 1

    def cancel_unexecuted_tool(self) -> None:
        if self.tool_executions < 1:
            raise RuntimeError("there is no tool execution reservation to cancel")
        self.tool_executions -= 1

    def metrics(self, steps: int) -> dict:
        known = self.unknown_token_requests == 0
        return {
            "steps": steps,
            "llm_requests": self.llm_requests,
            "tool_executions": self.tool_executions,
            "tokens": {
                "input": self.known_input_tokens if known else None,
                "output": self.known_output_tokens if known else None,
                "total": self.known_total_tokens if known else None,
                "known_input": self.known_input_tokens,
                "known_output": self.known_output_tokens,
                "known_total": self.known_total_tokens,
                "unknown_requests": self.unknown_token_requests,
            },
            "budget": {
                "max_total_tokens": self.max_total_tokens,
                "max_llm_requests": self.max_llm_requests,
                "max_tool_executions": self.max_tool_executions,
            },
        }

    @staticmethod
    def _valid_usage(usage: ModelUsage | None) -> bool:
        if usage is None or not usage.is_complete:
            return False
        values = (usage.input_tokens, usage.output_tokens, usage.total_tokens)
        if any(type(value) is not int or value < 0 for value in values):
            return False
        return usage.total_tokens == usage.input_tokens + usage.output_tokens
