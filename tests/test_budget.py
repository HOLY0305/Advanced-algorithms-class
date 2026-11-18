from __future__ import annotations

from agent_eval.budget import BudgetManager, LLMReservation
from agent_eval.schemas import ModelUsage


def _reserve(budget: BudgetManager, input_tokens: int = 4, output_tokens: int = 4) -> LLMReservation:
    reservation = budget.reserve_llm(input_tokens, output_tokens)
    assert isinstance(reservation, LLMReservation)
    budget.start_llm_attempt(reservation)
    return reservation


def test_token_reservation_and_actual_usage() -> None:
    budget = BudgetManager(max_total_tokens=10, max_llm_requests=2, max_tool_executions=1)
    reservation = _reserve(budget, input_tokens=4, output_tokens=20)
    assert reservation.output_tokens == 6
    settled = budget.settle_llm(reservation, ModelUsage(4, 3, 7))
    assert settled.known is True
    assert settled.token_budget_overrun is False
    assert budget.metrics(1)["tokens"]["total"] == 7


def test_token_limit_and_api_usage_overrun() -> None:
    budget = BudgetManager(max_total_tokens=5, max_llm_requests=2, max_tool_executions=1)
    assert budget.reserve_llm(5, 1) == "budget_token_limit"

    reservation = _reserve(budget, input_tokens=3, output_tokens=2)
    settled = budget.settle_llm(reservation, ModelUsage(3, 3, 6))
    assert settled.known is True
    assert settled.token_budget_overrun is True


def test_request_and_tool_limits_are_run_scoped() -> None:
    budget = BudgetManager(max_total_tokens=20, max_llm_requests=1, max_tool_executions=1)
    reservation = _reserve(budget, input_tokens=2, output_tokens=2)
    budget.settle_llm(reservation, ModelUsage(2, 1, 3))
    assert budget.llm_stop_reason() == "budget_llm_request_limit"
    assert budget.can_execute_tool()
    budget.start_tool_execution()
    assert not budget.can_execute_tool()
    assert budget.metrics(1)["tool_executions"] == 1


def test_unknown_usage_is_not_counted_as_zero() -> None:
    budget = BudgetManager(max_total_tokens=20, max_llm_requests=2, max_tool_executions=1)
    reservation = _reserve(budget)
    settled = budget.settle_llm(reservation, ModelUsage(4, None, None))
    assert settled.known is False
    metrics = budget.metrics(1)["tokens"]
    assert metrics["input"] is None
    assert metrics["output"] is None
    assert metrics["total"] is None
    assert metrics["unknown_requests"] == 1
