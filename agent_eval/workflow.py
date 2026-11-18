from __future__ import annotations

import json
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agent_eval.budget import BudgetManager, LLMReservation
from agent_eval.config import RunConfig
from agent_eval.environments.base import EnvironmentAdapter
from agent_eval.model import ModelError, TokenCountError
from agent_eval.planning.greedy import GreedyPlanner
from agent_eval.recording import RecordingError, RunRecorder
from agent_eval.schemas import (
    EvaluationResult,
    ModelResponse,
    ModelUsage,
    RunResult,
    TaskSpec,
    ToolAction,
)


class _AgentState(TypedDict, total=False):
    config: RunConfig
    run_id: str
    recorder: RunRecorder
    environment: EnvironmentAdapter
    task: TaskSpec
    handle: Any
    planner: GreedyPlanner
    budget: BudgetManager
    messages: list[dict[str, Any]]
    seen_tool_ids: set[str]
    step: int
    response: ModelResponse | None
    calls: list[Any]
    reservation: LLMReservation | None
    preflight_input_tokens: int | None
    terminal_reason: str | None
    execution_error: dict[str, Any] | None
    evaluation: EvaluationResult | None
    result: RunResult | None


_SYSTEM_PROMPT = (
    "你是运行在隔离模拟环境中的单任务 Agent。只能使用提供的工具读取或改变模拟状态。"
    "每个工具调用必须通过标准 function tool_calls 发出；不得声称未执行的操作已经完成。"
    "根据每次工具返回的观察继续决策，完成任务后用普通文本结束。"
)


def _usage_json(usage: ModelUsage | None, known: bool, preflight: int | None = None) -> dict[str, Any]:
    if not known or usage is None:
        return {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "known": False,
            "preflight_input_tokens": preflight,
        }
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "known": True,
        "preflight_input_tokens": preflight,
    }


def _technical_error(category: str, phase: str, message: str) -> dict[str, Any]:
    return {"category": category, "phase": phase, "message": message}


def _parse_arguments(raw: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) and all(isinstance(key, str) for key in parsed) else None


def _tool_error(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message, "retryable": False}}


def run_workflow(
    config: RunConfig,
    run_id: str,
    task: TaskSpec,
    environment: EnvironmentAdapter,
    planner: GreedyPlanner,
    recorder: RunRecorder,
) -> RunResult:
    budget = BudgetManager(
        config.max_total_tokens,
        config.max_llm_requests,
        config.max_tool_executions,
    )
    initial_state: _AgentState = {
        "config": config,
        "run_id": run_id,
        "recorder": recorder,
        "environment": environment,
        "task": task,
        "planner": planner,
        "budget": budget,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": task.task_text},
        ],
        "seen_tool_ids": set(),
        "step": 0,
        "handle": None,
        "response": None,
        "calls": [],
        "reservation": None,
        "preflight_input_tokens": None,
        "terminal_reason": None,
        "execution_error": None,
        "evaluation": None,
        "result": None,
    }

    def initialize(state: _AgentState) -> dict[str, Any]:
        try:
            handle = environment.reset(task, config.seed)
        except Exception as exc:
            recorder.append(
                "technical_error",
                0,
                {"category": "environment_error", "phase": "reset", "exception_type": type(exc).__name__},
            )
            return {
                "terminal_reason": "environment_error",
                "execution_error": _technical_error("environment_error", "reset", "Mini environment initialization failed"),
            }
        recorder.append(
            "run_initialized",
            0,
            {"task_id": task.task_id, "environment": task.environment_type, "planner": "greedy", "node_id": "main"},
        )
        return {"handle": handle}

    def model_turn(state: _AgentState) -> dict[str, Any]:
        step = state["step"]
        if step >= config.max_steps:
            reason = "budget_step_limit"
            recorder.append("budget_stop", step, {"reason": reason, "max_steps": config.max_steps})
            return {"terminal_reason": reason}
        request_stop = budget.llm_stop_reason()
        if request_stop:
            recorder.append("budget_stop", step, {"reason": request_stop})
            return {"terminal_reason": request_stop}

        messages = state["messages"]
        tools = environment.tool_specs()
        recorder.append(
            "model_context",
            step + 1,
            {
                "model_alias": config.model_alias,
                "base_url": config.base_url,
                "messages": messages,
                "tools": [tool.as_openai_tool() for tool in tools],
            },
        )
        try:
            input_tokens = planner.model.count_input_tokens(messages, tools, config.seed)
        except TokenCountError as exc:
            error = exc.as_json("token_preflight")
            recorder.append("token_preflight_error", step + 1, error)
            return {"terminal_reason": "token_preflight_unavailable", "execution_error": error}
        recorder.append("token_preflight", step + 1, {"input_tokens": input_tokens})
        reservation = budget.reserve_llm(input_tokens, config.max_output_tokens_per_request)
        if isinstance(reservation, str):
            recorder.append("budget_stop", step, {"reason": reservation, "preflight_input_tokens": input_tokens})
            return {"terminal_reason": reservation}
        budget.start_llm_attempt(reservation)
        recorder.append(
            "model_request",
            step + 1,
            {
                "model_alias": config.model_alias,
                "base_url": config.base_url,
                "max_tokens": reservation.output_tokens,
                "temperature": config.temperature,
                "seed": config.seed,
                "stream": False,
                "tool_choice": "auto",
                "preflight_input_tokens": input_tokens,
                "request_attempt": budget.llm_requests,
            },
        )
        try:
            decision = planner.next_decision(
                messages,
                tools,
                max_output_tokens=reservation.output_tokens,
                seed=config.seed,
            )
        except ModelError as exc:
            budget.record_unknown_request(reservation)
            error = exc.as_json("completion")
            recorder.append("model_error", step + 1, error, usage=_usage_json(None, False, input_tokens))
            return {
                "step": step + 1,
                "terminal_reason": exc.category,
                "execution_error": error,
                "preflight_input_tokens": input_tokens,
            }

        response = decision.response
        settlement = budget.settle_llm(reservation, response.usage)
        usage_json = _usage_json(response.usage, settlement.known, input_tokens)
        call_log = [
            {
                "id": call.call_id,
                "type": call.call_type,
                "name": call.name,
                "arguments_raw": call.arguments_raw,
            }
            for call in response.tool_calls
        ]
        recorder.append(
            "model_response",
            step + 1,
            {
                "finish_reason": response.finish_reason,
                "content": response.content,
                "tool_calls": call_log,
                "model": response.model,
                "request_id": response.request_id,
            },
            usage=usage_json,
        )
        updated: dict[str, Any] = {"step": step + 1, "response": response, "calls": list(response.tool_calls)}

        if not settlement.known:
            error = _technical_error("token_usage_unknown", "usage", "model response did not provide complete valid token usage")
            recorder.append("technical_error", step + 1, error, usage=usage_json)
            updated.update({"terminal_reason": "token_usage_unknown", "execution_error": error})
            return updated
        if settlement.token_count_mismatch:
            recorder.append(
                "token_count_mismatch",
                step + 1,
                {"preflight_input_tokens": input_tokens, "reported_input_tokens": response.usage.input_tokens},
                usage=usage_json,
            )
        if settlement.token_budget_overrun:
            error = _technical_error("token_budget_overrun", "usage", "actual model token usage exceeded the reserved or configured token budget")
            recorder.append("technical_error", step + 1, error, usage=usage_json)
            updated.update({"terminal_reason": "token_budget_overrun", "execution_error": error})
            return updated

        finish_reason = response.finish_reason
        calls = list(response.tool_calls)
        if finish_reason == "stop" and not calls:
            messages.append({"role": "assistant", "content": response.content})
            recorder.append("agent_finished", step + 1, {"content": response.content})
            updated.update({"messages": messages, "calls": [], "terminal_reason": "agent_finished"})
            return updated
        if finish_reason != "tool_calls" or not calls:
            error = _technical_error("invalid_model_response", "protocol", "finish_reason and tool_calls are inconsistent")
            recorder.append("technical_error", step + 1, error)
            updated.update({"terminal_reason": "invalid_model_response", "execution_error": error})
            return updated

        call_ids: list[str] = []
        for call in calls:
            if call.call_type != "function" or not call.call_id or not call.name:
                error = _technical_error("invalid_model_response", "protocol", "tool call is missing a valid function type, ID, or name")
                recorder.append("technical_error", step + 1, error)
                updated.update({"terminal_reason": "invalid_model_response", "execution_error": error})
                return updated
            call_ids.append(call.call_id)
        if len(set(call_ids)) != len(call_ids) or any(call_id in state["seen_tool_ids"] for call_id in call_ids):
            error = _technical_error("invalid_model_response", "protocol", "tool call IDs must be unique within a Run")
            recorder.append("technical_error", step + 1, error)
            updated.update({"terminal_reason": "invalid_model_response", "execution_error": error})
            return updated

        messages.append(
            {
                "role": "assistant",
                "content": response.content,
                "tool_calls": [
                    {
                        "id": call.call_id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments_raw},
                    }
                    for call in calls
                ],
            }
        )
        seen = set(state["seen_tool_ids"])
        seen.update(call_ids)
        updated.update({"messages": messages, "seen_tool_ids": seen, "calls": calls})
        return updated

    def execute_tools(state: _AgentState) -> dict[str, Any]:
        messages = state["messages"]
        seen_calls: list[Any] = state["calls"]
        step = state["step"]
        for index, call in enumerate(seen_calls):
            arguments = _parse_arguments(call.arguments_raw)
            action = ToolAction(
                call_id=call.call_id,
                name=call.name,
                arguments=arguments or {},
                arguments_raw=call.arguments_raw,
            )
            validation = None if arguments is None else environment.validate_action(action)
            if arguments is None:
                validation = {"code": "invalid_arguments", "message": "arguments must be a JSON object", "retryable": False}
            if validation is not None:
                observation = _tool_error(validation["code"], validation["message"])
                recorder.append(
                    "tool_validation_error",
                    step,
                    {"tool_call_id": call.call_id, "tool_name": call.name, "arguments_raw": call.arguments_raw, "error": validation},
                )
            else:
                if not budget.can_execute_tool():
                    for skipped in seen_calls[index:]:
                        recorder.append(
                            "tool_skipped_budget",
                            step,
                            {"tool_call_id": skipped.call_id, "tool_name": skipped.name, "reason": "budget_tool_execution_limit"},
                        )
                    recorder.append("budget_stop", step, {"reason": "budget_tool_execution_limit"})
                    return {"terminal_reason": "budget_tool_execution_limit", "messages": messages}
                budget.start_tool_execution()
                try:
                    tool_observation = environment.execute(state["handle"], action)
                except Exception as exc:
                    error = _technical_error("environment_error", "execute", "Mini tool execution failed")
                    recorder.append(
                        "technical_error",
                        step,
                        {**error, "exception_type": type(exc).__name__, "tool_call_id": call.call_id, "tool_name": call.name},
                    )
                    return {"terminal_reason": "environment_error", "execution_error": error, "messages": messages}
                observation = tool_observation.value
                recorder.append(
                    "tool_observation",
                    step,
                    {
                        "tool_call_id": call.call_id,
                        "tool_name": call.name,
                        "arguments": action.arguments,
                        "observation": observation,
                        "executed": True,
                    },
                )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.call_id,
                    "name": call.name,
                    "content": json.dumps(observation, ensure_ascii=False, separators=(",", ":")),
                }
            )
            if validation is not None:
                recorder.append(
                    "tool_observation",
                    step,
                    {
                        "tool_call_id": call.call_id,
                        "tool_name": call.name,
                        "observation": observation,
                        "executed": False,
                    },
                )
        return {"messages": messages, "terminal_reason": None}

    def route_to_evaluation(state: _AgentState) -> str:
        return "evaluate" if state.get("terminal_reason") else "model_turn"

    def route_after_model(state: _AgentState) -> str:
        return "evaluate" if state.get("terminal_reason") else "execute_tools"

    def evaluate(state: _AgentState) -> dict[str, Any]:
        if state.get("handle") is None:
            return {}
        try:
            result = environment.evaluate(state["handle"])
        except Exception as exc:
            error = _technical_error("evaluation_error", "evaluate", "Mini terminal evaluation failed")
            recorder.append("evaluation_error", state["step"], {**error, "exception_type": type(exc).__name__})
            return {"terminal_reason": "evaluation_error", "execution_error": error, "evaluation": None}
        recorder.append(
            "evaluation",
            state["step"],
            {"evaluator": "mini.v1", "success": result.success, "score": result.score, "failure_reasons": list(result.failure_reasons)},
        )
        return {"evaluation": result}

    def finalize(state: _AgentState) -> dict[str, Any]:
        reason = state.get("terminal_reason") or "internal_error"
        evaluation = state.get("evaluation")
        error = state.get("execution_error")
        status = "error" if error is not None else "stopped" if reason.startswith("budget_") else "completed"
        terminal = {
            "execution_status": status,
            "termination_reason": reason,
            "task_success": evaluation.success if evaluation is not None else None,
        }
        recorder.append("termination", state["step"], terminal)
        result = RunResult(
            run_id=run_id,
            execution_status=status,
            termination_reason=reason,
            selected_node_id="main",
            task_success=evaluation.success if evaluation is not None else None,
            native_score=evaluation.score if evaluation is not None else None,
            evaluation=(
                {"evaluator": "mini.v1", "failure_reasons": list(evaluation.failure_reasons)}
                if evaluation is not None
                else None
            ),
            metrics=budget.metrics(state["step"]),
            error=error,
        )
        recorder.finalize(result)
        try:
            if state.get("handle") is not None:
                environment.close(state["handle"])
        except Exception as exc:
            # The Run is already persisted; surface cleanup failure to the caller.
            raise RuntimeError("Mini environment close failed") from exc
        return {"result": result}

    graph = StateGraph(_AgentState)
    graph.add_node("initialize", initialize)
    graph.add_node("model_turn", model_turn)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("evaluate", evaluate)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "initialize")
    graph.add_conditional_edges("initialize", route_to_evaluation, {"evaluate": "evaluate", "model_turn": "model_turn"})
    graph.add_conditional_edges("model_turn", route_after_model, {"evaluate": "evaluate", "execute_tools": "execute_tools"})
    graph.add_conditional_edges("execute_tools", route_to_evaluation, {"evaluate": "evaluate", "model_turn": "model_turn"})
    graph.add_edge("evaluate", "finalize")
    graph.add_edge("finalize", END)
    compiled = graph.compile()
    final_state = compiled.invoke(initial_state, config={"recursion_limit": max(100, config.max_steps * 4 + 20)})
    return final_state["result"]
