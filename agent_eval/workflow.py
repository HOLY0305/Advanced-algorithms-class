from __future__ import annotations

import json
import copy
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agent_eval.budget import BudgetManager, LLMReservation
from agent_eval.config import RunConfig
from agent_eval.environments.base import EnvironmentAdapter
from agent_eval.model import ModelError, TokenCountError
from agent_eval.planning.greedy import GreedyPlanner
from agent_eval.planning.beam import rank_nodes, retain_beam
from agent_eval.planning.candidates import (
    CandidateAssessment,
    CandidateProtocolError,
    HeuristicResponseError,
    assess_public_candidate,
    candidate_key,
    parse_candidate,
    parse_heuristic,
)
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
_DIRECT_AGENT_PROMPT = "Don't make assumptions about what values to plug into functions. Ask for clarification if a user request is ambiguous."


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


def _environment_messages(
    environment: EnvironmentAdapter,
    handle: Any,
    system_prompt: str = _SYSTEM_PROMPT,
) -> list[dict[str, Any]] | None:
    get_messages = getattr(environment, "agent_messages", None)
    if get_messages is None:
        return None
    return [
        {"role": "system", "content": system_prompt},
        *get_messages(handle),
    ]


def _model_tool_observation(task: TaskSpec, observation: dict[str, Any]) -> str:
    if task.environment_type == "toolsandbox" and isinstance(observation.get("content"), str):
        return observation["content"]
    return json.dumps(observation, ensure_ascii=False, separators=(",", ":"))


def _evaluation_event(result: EvaluationResult) -> dict[str, Any]:
    if result.raw_result is not None:
        return {"evaluator": result.evaluator_id, "raw_result": result.raw_result}
    return {
        "evaluator": result.evaluator_id,
        "success": result.success,
        "score": result.score,
        "failure_reasons": list(result.failure_reasons),
    }


def run_workflow(
    config: RunConfig,
    run_id: str,
    task: TaskSpec,
    environment: EnvironmentAdapter,
    planner: GreedyPlanner,
    recorder: RunRecorder,
) -> RunResult:
    if config.branch_factor is not None:
        return _run_search_workflow(config, run_id, task, environment, planner, recorder)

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
            {"role": "system", "content": _DIRECT_AGENT_PROMPT if config.planner_type == "direct" else _SYSTEM_PROMPT},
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
                "execution_error": _technical_error("environment_error", "reset", "environment initialization failed"),
            }
        system_prompt = _DIRECT_AGENT_PROMPT if config.planner_type == "direct" else _SYSTEM_PROMPT
        recorder.append(
            "run_initialized",
            0,
            {"task_id": task.task_id, "environment": task.environment_type, "planner": config.planner_type, "node_id": "main"},
        )
        messages = _environment_messages(environment, handle, system_prompt)
        return {"handle": handle, **({"messages": messages} if messages is not None else {})}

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
        parallel_tool_calls = getattr(environment, "parallel_tool_calls", None)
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
            input_tokens = planner.model.count_input_tokens(
                messages,
                tools,
                config.seed,
                parallel_tool_calls=parallel_tool_calls,
            )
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
                "parallel_tool_calls": parallel_tool_calls,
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
                parallel_tool_calls=parallel_tool_calls,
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
        if parallel_tool_calls is False and len(calls) > 1:
            error = _technical_error("invalid_model_response", "protocol", "environment requires serial tool calls")
            recorder.append("technical_error", step + 1, error)
            updated.update({"terminal_reason": "invalid_model_response", "execution_error": error})
            return updated
        if finish_reason == "stop" and not calls:
            messages.append({"role": "assistant", "content": response.content})
            finish_environment = getattr(environment, "finish", None)
            if finish_environment is not None:
                try:
                    finish_environment(state["handle"], response.content)
                except Exception as exc:
                    error = _technical_error(
                        "environment_error",
                        "finish",
                        "environment could not record the Agent's final response",
                    )
                    recorder.append(
                        "technical_error",
                        step + 1,
                        {**error, "exception_type": type(exc).__name__},
                    )
                    updated.update({"terminal_reason": "environment_error", "execution_error": error})
                    return updated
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
            synced_messages = None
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
                    if getattr(exc, "tool_execution_invoked", None) is False:
                        budget.cancel_unexecuted_tool()
                    error = _technical_error("environment_error", "execute", "environment tool execution failed")
                    recorder.append(
                        "technical_error",
                        step,
                        {**error, "exception_type": type(exc).__name__, "tool_call_id": call.call_id, "tool_name": call.name},
                    )
                    return {"terminal_reason": "environment_error", "execution_error": error, "messages": messages}
                observation = tool_observation.value
                synced_messages = _environment_messages(environment, state["handle"])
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
            if synced_messages is not None:
                messages = synced_messages
            else:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.call_id,
                        "name": call.name,
                        "content": _model_tool_observation(task, observation),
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
        if task.environment_type == "toolsandbox" and state.get("execution_error") is not None:
            recorder.append(
                "evaluation_skipped",
                state["step"],
                {"reason": "technical_error", "phase": state["execution_error"].get("phase")},
            )
            return {"evaluation": None}
        if state.get("handle") is None:
            return {}
        try:
            result = environment.evaluate(state["handle"])
        except Exception as exc:
            error = _technical_error("evaluation_error", "evaluate", "environment terminal evaluation failed")
            recorder.append("evaluation_error", state["step"], {**error, "exception_type": type(exc).__name__})
            return {"terminal_reason": "evaluation_error", "execution_error": error, "evaluation": None}
        recorder.append(
            "evaluation",
            state["step"],
            _evaluation_event(result),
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
                evaluation.raw_result
                if evaluation is not None and evaluation.raw_result is not None
                else ({"evaluator": evaluation.evaluator_id, "failure_reasons": list(evaluation.failure_reasons)} if evaluation is not None else None)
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
            raise RuntimeError("environment close failed") from exc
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


@dataclass
class _SearchNode:
    node_id: str
    parent_id: str | None
    depth: int
    handle: Any
    messages: list[dict[str, Any]]
    creation_index: int
    action: dict[str, Any] | None = None
    observation: dict[str, Any] | None = None
    score: float | None = None
    rationale: str | None = None
    status: str = "active"
    path_steps: int = 0
    path_tool_executions: int = 0
    path_llm_requests: int = 0
    path_known_tokens: int = 0
    path_tokens_known: bool = True
    finish_recheck_used: bool = False


class _SearchState(TypedDict, total=False):
    root: _SearchNode
    selected: _SearchNode
    nodes: dict[str, _SearchNode]
    terminal_nodes: list[_SearchNode]
    scored_partial: list[_SearchNode]
    stop_reason: str | None
    error: dict[str, Any] | None
    evaluation: EvaluationResult | None
    result: RunResult | None


_SEARCH_SYSTEM_PROMPT = (
    "你是在隔离的确定性模拟环境中工作的 Agent。只能使用当前提供的函数工具观察或改变模拟状态。"
    "每个候选响应只能发出一个标准 function tool_call；若完成任务则用普通文本结束。"
    "每条工具观察只属于当前路径，依据观察继续决策。"
)

_ALTERNATIVE_CANDIDATE_PROMPT = (
    "为当前搜索父节点提出一个尚未提出过的、与用户任务有关的替代工具动作。"
    "参数必须来自用户请求或当前路径上的工具观察；只选择当前暴露的工具。"
    "如果没有相关且有依据的替代动作，请只回复 NO_ALTERNATIVE，不要猜测或编造参数。"
)

_PUBLIC_ERROR_RECHECK_PROMPT = (
    "可见历史中有工具操作返回错误，且此后尚未看到同一操作成功。重新检查用户原始目标。"
    "若你只是修复了一个前置条件，不能据此声称原目标操作已完成；在用户提供的信息或工具观察足以支持时，继续尝试原操作。"
    "本次继续决策必须重试下面列出的某个原工具动作，工具名与参数须相同；不要改写参数或输出结束文本。"
    "不要推断隐藏状态，也不要编造参数。"
)

_HEURISTIC_SYSTEM_PROMPT = (
    "你是公开轨迹的进展估值器。只能根据给出的任务文本和 Agent 可见历史估计完成进展；"
    "不要假设未观察到的环境状态，不要输出任务隐藏答案或终态评价。"
    "只输出 JSON 对象，且仅含 score（0 到 1 的有限数字）和 rationale（字符串）。"
)


def _derived_seed(base_seed: int, node_index: int, slot: int, phase: int) -> int:
    return (base_seed * 1_000_003 + node_index * 1_009 + slot * 97 + phase * 65_537) % (2**31)


def _path_nodes(selected: _SearchNode, nodes: dict[str, _SearchNode]) -> list[_SearchNode]:
    path: list[_SearchNode] = []
    current: _SearchNode | None = selected
    while current is not None:
        path.append(current)
        current = nodes.get(current.parent_id) if current.parent_id else None
    path.reverse()
    return path


def _action_signature(tool_name: str, arguments: dict[str, Any]) -> str:
    return tool_name + "\0" + json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _unresolved_visible_tool_errors(
    node: _SearchNode,
    nodes: dict[str, _SearchNode],
    task: TaskSpec,
) -> list[dict[str, Any]]:
    pending: dict[str, dict[str, Any]] = {}
    for path_node in _path_nodes(node, nodes)[1:]:
        action = path_node.action
        observation = path_node.observation
        if not isinstance(action, dict) or not isinstance(observation, dict):
            continue
        tool_name = action.get("tool_name")
        arguments = action.get("arguments")
        if not isinstance(tool_name, str) or not tool_name or not isinstance(arguments, dict):
            continue
        signature = _action_signature(tool_name, arguments)
        failed = observation.get("tool_call_exception") is not None or observation.get("ok") is False
        if failed:
            visible_value = _model_tool_observation(task, observation)
            is_visible = any(
                message.get("role") == "tool"
                and isinstance(message.get("content"), str)
                and (visible_value == message["content"] or visible_value in message["content"])
                for message in path_node.messages
            )
            if is_visible:
                pending[signature] = {"tool_name": tool_name, "arguments": arguments}
        else:
            pending.pop(signature, None)
    return [pending[signature] for signature in sorted(pending)]


def _merge_request_costs(*costs: dict[str, Any]) -> dict[str, Any]:
    known = all(cost.get("known") is True for cost in costs)
    result: dict[str, Any] = {
        "llm_requests": sum(int(cost.get("llm_requests", 0)) for cost in costs),
        "tokens": sum(int(cost["tokens"]) for cost in costs) if known else None,
        "known": known,
    }
    for key in ("input_tokens", "output_tokens"):
        present = [cost.get(key) for cost in costs]
        if all(type(value) is int for value in present):
            result[key] = sum(present)
    return result


def _run_search_workflow(
    config: RunConfig,
    run_id: str,
    task: TaskSpec,
    environment: EnvironmentAdapter,
    planner: GreedyPlanner,
    recorder: RunRecorder,
) -> RunResult:
    budget = BudgetManager(config.max_total_tokens, config.max_llm_requests, config.max_tool_executions)
    model = planner.model
    max_depth = config.max_depth or config.max_steps
    branch_factor = config.branch_factor or 1
    beam_width = config.beam_width or 1
    effective_width = 1 if config.planner_type == "greedy" else beam_width
    candidate_gate = config.candidate_gate
    if candidate_gate == "legacy":
        candidate_gate = "evidence_v2" if config.candidate_method == "diversified" else "none"
    system_messages = [
        {"role": "system", "content": _SEARCH_SYSTEM_PROMPT},
        {"role": "user", "content": task.task_text},
    ]
    search: _SearchState = {
        "nodes": {},
        "terminal_nodes": [],
        "scored_partial": [],
        "stop_reason": None,
        "error": None,
        "evaluation": None,
    }
    untracked_handles: list[Any] = []
    next_node_index = 0
    candidate_slots = 0
    candidate_duplicates = 0
    candidate_response_count = 0
    accepted_unique_actions = 0
    rejected_candidate_count = 0
    candidate_rejection_reasons: dict[str, int] = {}
    finish_rechecks = 0
    expanded_nodes = 0
    pruned_nodes = 0
    max_seen_depth = 0

    def technical(reason: str, category: str, phase: str, message: str, owner: _SearchNode | None = None) -> None:
        search["stop_reason"] = reason
        search["error"] = _technical_error(category, phase, message)
        recorder.append(
            "technical_error",
            owner.depth if owner else max_seen_depth,
            search["error"],
            node_id=owner.node_id if owner else "n0000",
            parent_node_id=owner.parent_id if owner else None,
        )

    def reject_candidate(
        parent: _SearchNode,
        candidate_id: str,
        reason: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        nonlocal rejected_candidate_count
        rejected_candidate_count += 1
        candidate_rejection_reasons[reason] = candidate_rejection_reasons.get(reason, 0) + 1
        recorder.append(
            "candidate_rejected",
            parent.depth,
            {"candidate_id": candidate_id, "reason": reason, **(details or {})},
            node_id=parent.node_id,
            parent_node_id=parent.parent_id,
        )

    def request(
        messages: list[dict[str, Any]],
        tools,
        *,
        owner: _SearchNode,
        phase: str,
        slot: int,
        tool_choice: str,
        parallel_tool_calls: bool,
        max_output_tokens: int,
    ) -> tuple[ModelResponse, dict[str, Any]] | None:
        nonlocal search
        if budget.llm_stop_reason():
            search["stop_reason"] = budget.llm_stop_reason()
            recorder.append("budget_stop", owner.depth, {"reason": search["stop_reason"], "phase": phase}, node_id=owner.node_id, parent_node_id=owner.parent_id)
            return None
        phase_seed = {"candidate": 1, "heuristic": 2, "finish_recovery": 3}.get(phase, 4)
        seed = _derived_seed(config.seed, owner.creation_index, slot, phase_seed)
        recorder.append(
            "model_context",
            owner.depth,
            {
                "phase": phase,
                "candidate_method": config.candidate_method,
                "candidate_gate": candidate_gate,
                "finish_policy": config.finish_policy,
                "model_alias": config.model_alias,
                "messages": messages,
                "tools": [tool.as_openai_tool() for tool in tools],
                "tool_choice": tool_choice,
                "parallel_tool_calls": parallel_tool_calls,
                "seed": seed,
            },
            node_id=owner.node_id,
            parent_node_id=owner.parent_id,
        )
        try:
            input_tokens = model.count_input_tokens(
                messages,
                tools,
                seed,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
            )
        except TokenCountError as exc:
            error = exc.as_json("token_preflight")
            recorder.append("token_preflight_error", owner.depth, {**error, "phase_name": phase}, node_id=owner.node_id, parent_node_id=owner.parent_id)
            search["stop_reason"] = "token_preflight_unavailable"
            search["error"] = error
            return None

        recorder.append(
            "token_preflight",
            owner.depth,
            {"phase_name": phase, "input_tokens": input_tokens},
            node_id=owner.node_id,
            parent_node_id=owner.parent_id,
        )
        reservation = budget.reserve_llm(input_tokens, max_output_tokens)
        if isinstance(reservation, str):
            search["stop_reason"] = reservation
            recorder.append("budget_stop", owner.depth, {"reason": reservation, "phase": phase, "preflight_input_tokens": input_tokens}, node_id=owner.node_id, parent_node_id=owner.parent_id)
            return None
        budget.start_llm_attempt(reservation)
        recorder.append(
            "model_request",
            owner.depth,
            {
                "phase": phase,
                "candidate_method": config.candidate_method,
                "finish_policy": config.finish_policy,
                "model_alias": config.model_alias,
                "base_url": config.base_url,
                "max_tokens": reservation.output_tokens,
                "temperature": config.temperature,
                "seed": seed,
                "tool_choice": tool_choice,
                "parallel_tool_calls": parallel_tool_calls,
                "request_attempt": budget.llm_requests,
                "preflight_input_tokens": input_tokens,
            },
            node_id=owner.node_id,
            parent_node_id=owner.parent_id,
        )
        try:
            response = model.complete(
                messages,
                tools,
                reservation.output_tokens,
                seed,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
            )
        except ModelError as exc:
            budget.record_unknown_request(reservation)
            error = exc.as_json("completion")
            recorder.append("model_error", owner.depth, {**error, "phase_name": phase}, _usage_json(None, False, input_tokens), node_id=owner.node_id, parent_node_id=owner.parent_id)
            search["stop_reason"] = exc.category
            search["error"] = error
            return None

        settlement = budget.settle_llm(reservation, response.usage)
        usage = _usage_json(response.usage, settlement.known, input_tokens)
        cost: dict[str, Any] = {"llm_requests": 1, "tokens": response.usage.total_tokens if settlement.known and response.usage else None, "known": settlement.known}
        if response.usage is not None:
            cost["input_tokens"] = response.usage.input_tokens
            cost["output_tokens"] = response.usage.output_tokens
        recorder.append(
            "model_response",
            owner.depth,
            {
                "phase": phase,
                "finish_reason": response.finish_reason,
                "content": response.content,
                "tool_calls": [
                    {"id": call.call_id, "type": call.call_type, "name": call.name, "arguments_raw": call.arguments_raw}
                    for call in response.tool_calls
                ],
                "model": response.model,
                "request_id": response.request_id,
            },
            usage,
            node_id=owner.node_id,
            parent_node_id=owner.parent_id,
        )
        recorder.append(
            "model_usage",
            owner.depth,
            {"phase": phase, "request_attempt": budget.llm_requests},
            usage,
            node_id=owner.node_id,
            parent_node_id=owner.parent_id,
        )
        if not settlement.known:
            technical("token_usage_unknown", "token_usage_unknown", "usage", "model response did not provide complete valid token usage", owner)
            return None
        if settlement.token_count_mismatch:
            recorder.append("token_count_mismatch", owner.depth, {"phase": phase, "preflight_input_tokens": input_tokens, "reported_input_tokens": response.usage.input_tokens}, usage, node_id=owner.node_id, parent_node_id=owner.parent_id)
        if settlement.token_budget_overrun:
            technical("token_budget_overrun", "token_budget_overrun", "usage", "actual model token usage exceeded the reserved or configured token budget", owner)
            return None
        return response, cost

    def add_cost(node: _SearchNode, cost: dict[str, Any]) -> None:
        node.path_llm_requests += int(cost["llm_requests"])
        if cost["known"] and type(cost.get("tokens")) is int:
            node.path_known_tokens += cost["tokens"]
        else:
            node.path_tokens_known = False

    def initialize(_: _SearchState) -> dict[str, Any]:
        try:
            handle = environment.reset(task, config.seed)
        except Exception as exc:
            technical("environment_error", "environment_error", "reset", "environment initialization failed")
            recorder.append("technical_exception", 0, {"exception_type": type(exc).__name__, "phase": "reset"}, node_id="n0000")
            root = _SearchNode("n0000", None, 0, None, copy.deepcopy(system_messages), 0)
            search["root"] = root
            search["nodes"][root.node_id] = root
            return {"root": root, "nodes": search["nodes"], "terminal_nodes": [], "scored_partial": [], "stop_reason": search["stop_reason"], "error": search["error"]}
        visible_messages = _environment_messages(environment, handle, _SEARCH_SYSTEM_PROMPT)
        root_messages = visible_messages if visible_messages is not None else copy.deepcopy(system_messages)
        root = _SearchNode("n0000", None, 0, handle, root_messages, 0)
        search["root"] = root
        search["nodes"][root.node_id] = root
        recorder.append(
            "run_initialized",
            0,
            {
                "task_id": task.task_id,
                "task_instance_id": task.task_instance_id,
                "environment": task.environment_type,
                "planner": config.planner_type,
                "candidate_method": config.candidate_method,
                "finish_policy": config.finish_policy,
                "branch_factor": branch_factor,
                "effective_beam_width": effective_width,
                "beam_width": beam_width,
                "max_depth": max_depth,
            },
            node_id=root.node_id,
        )
        recorder.append("node_created", 0, {"depth": 0, "status": "root", "action": None}, node_id=root.node_id)
        return {
            "root": root,
            "nodes": search["nodes"],
            "terminal_nodes": search["terminal_nodes"],
            "scored_partial": search["scored_partial"],
            "stop_reason": search["stop_reason"],
            "error": search["error"],
        }

    def search_frontier(state: _SearchState) -> dict[str, Any]:
        nonlocal next_node_index, candidate_slots, candidate_duplicates, expanded_nodes, pruned_nodes, max_seen_depth
        nonlocal candidate_response_count, accepted_unique_actions, finish_rechecks
        root: _SearchNode = state["root"]
        nodes: dict[str, _SearchNode] = state["nodes"]
        terminal_nodes: list[_SearchNode] = state["terminal_nodes"]
        frontier: list[_SearchNode] = [root]
        stop_reason: str | None = state.get("stop_reason")
        error: dict[str, Any] | None = state.get("error")
        scored_partial: list[_SearchNode] = []
        tools = environment.tool_specs()

        while frontier and error is None and stop_reason is None:
            parents = [node for node in frontier if node.depth < max_depth]
            if not parents:
                terminal_nodes.extend(node for node in frontier if node not in terminal_nodes)
                for node in frontier:
                    node.status = "depth_limit"
                stop_reason = "max_depth"
                break

            layer_children: list[_SearchNode] = []
            layer_had_candidate = False
            interrupted = False
            for parent in parents:
                expanded_nodes += 1
                max_seen_depth = max(max_seen_depth, parent.depth)
                seen_keys: set[str] = set()
                seen_tool_names: set[str] = set()
                recheck_used_for_parent = parent.finish_recheck_used
                parent_children: list[_SearchNode] = []
                unresolved_actions_checked = False
                unresolved_actions_for_parent: list[dict[str, Any]] = []
                for slot in range(branch_factor):
                    candidate_slots += 1
                    candidate_messages = copy.deepcopy(parent.messages)
                    candidate_tools = tools
                    if config.candidate_method == "diversified" and slot > 0:
                        candidate_tools = [tool for tool in tools if tool.name not in seen_tool_names]
                        candidate_messages.append(
                            {
                                "role": "system",
                                "content": _ALTERNATIVE_CANDIDATE_PROMPT
                                + " 已在本节点提出的动作签名："
                                + json.dumps(sorted(seen_keys), ensure_ascii=False, separators=(",", ":")),
                            }
                        )
                    generation = request(
                        candidate_messages,
                        candidate_tools,
                        owner=parent,
                        phase="candidate",
                        slot=slot,
                        tool_choice="auto",
                        parallel_tool_calls=False,
                        max_output_tokens=config.max_output_tokens_per_request,
                    )
                    if generation is None:
                        stop_reason = search.get("stop_reason")
                        error = search.get("error")
                        interrupted = True
                        break
                    response, generation_cost = generation
                    candidate_response_count += 1
                    candidate_id = f"c{candidate_slots:05d}"
                    try:
                        candidate = parse_candidate(candidate_id, response)
                    except CandidateProtocolError as exc:
                        recorder.append(
                            "candidate_protocol_error",
                            parent.depth,
                            {"candidate_id": candidate_id, "finish_reason": response.finish_reason, "tool_call_count": len(response.tool_calls), "message": str(exc)},
                            node_id=parent.node_id,
                            parent_node_id=parent.parent_id,
                        )
                        technical("invalid_model_response", "invalid_model_response", "candidate_protocol", str(exc), parent)
                        error = search.get("error")
                        stop_reason = search.get("stop_reason")
                        interrupted = True
                        break

                    finish_prompt_used = recheck_used_for_parent
                    recovery_actions: list[dict[str, Any]] | None = None
                    if (
                        candidate.finish
                        and not (config.candidate_method == "diversified" and slot > 0)
                        and config.finish_policy == "public_error_recheck_once"
                    ):
                        if not unresolved_actions_checked:
                            unresolved_actions_for_parent = _unresolved_visible_tool_errors(parent, nodes, task)
                            unresolved_actions_checked = True
                        if unresolved_actions_for_parent and recheck_used_for_parent:
                            recorder.append(
                                "finish_recheck_limit_reached",
                                parent.depth,
                                {
                                    "candidate_id": candidate_id,
                                    "unresolved_tool_names": sorted({item["tool_name"] for item in unresolved_actions_for_parent}),
                                    "unresolved_actions": unresolved_actions_for_parent,
                                    "limit": 1,
                                },
                                node_id=parent.node_id,
                                parent_node_id=parent.parent_id,
                            )
                            reject_candidate(
                                parent,
                                candidate_id,
                                "finish_recheck_limit_reached",
                                {"required_actions": unresolved_actions_for_parent},
                            )
                            continue
                        if unresolved_actions_for_parent:
                            unresolved = unresolved_actions_for_parent
                            recovery_actions = unresolved
                            recheck_used_for_parent = True
                            finish_prompt_used = True
                            recorder.append(
                                "finish_recheck_triggered",
                                parent.depth,
                                {
                                    "candidate_id": candidate_id,
                                    "unresolved_tool_names": sorted({item["tool_name"] for item in unresolved}),
                                    "unresolved_actions": unresolved,
                                    "limit": 1,
                                },
                                node_id=parent.node_id,
                                parent_node_id=parent.parent_id,
                            )
                            recovery_prompt = (
                                _PUBLIC_ERROR_RECHECK_PROMPT
                                + " 未解决的原始工具动作："
                                + json.dumps(unresolved, ensure_ascii=False, separators=(",", ":"))
                            )
                            retry = request(
                                [*copy.deepcopy(parent.messages), {"role": "system", "content": recovery_prompt}],
                                tools,
                                owner=parent,
                                phase="finish_recovery",
                                slot=slot,
                                tool_choice="auto",
                                parallel_tool_calls=False,
                                max_output_tokens=config.max_output_tokens_per_request,
                            )
                            if retry is None:
                                stop_reason = search.get("stop_reason")
                                error = search.get("error")
                                interrupted = True
                                break
                            response, recovery_cost = retry
                            generation_cost = _merge_request_costs(generation_cost, recovery_cost)
                            candidate_response_count += 1
                            finish_prompt_used = True
                            finish_rechecks += 1
                            try:
                                candidate = parse_candidate(candidate_id, response)
                            except CandidateProtocolError as exc:
                                recorder.append(
                                    "candidate_protocol_error",
                                    parent.depth,
                                    {"candidate_id": candidate_id, "phase": "finish_recovery", "finish_reason": response.finish_reason, "tool_call_count": len(response.tool_calls), "message": str(exc)},
                                    node_id=parent.node_id,
                                    parent_node_id=parent.parent_id,
                                )
                                technical("invalid_model_response", "invalid_model_response", "candidate_protocol", str(exc), parent)
                                error = search.get("error")
                                stop_reason = search.get("stop_reason")
                                interrupted = True
                                break

                    recorder.append(
                        "candidate_generation",
                        parent.depth,
                        {
                            "candidate_id": candidate_id,
                            "generation_slot": slot,
                            "candidate_method": config.candidate_method,
                            "finish_recheck_used": finish_prompt_used,
                            "finish_reason": response.finish_reason,
                            "content": response.content,
                            "model": response.model,
                            "request_id": response.request_id,
                            "tool_calls": [
                                {"id": call.call_id, "type": call.call_type, "name": call.name, "arguments_raw": call.arguments_raw}
                                for call in response.tool_calls
                            ],
                            "arguments_valid_json_object": candidate.arguments_valid,
                        },
                        _usage_json(response.usage, True),
                        node_id=parent.node_id,
                        parent_node_id=parent.parent_id,
                    )

                    if recovery_actions is not None:
                        allowed_signatures = {
                            _action_signature(item["tool_name"], item["arguments"])
                            for item in recovery_actions
                        }
                        candidate_signature = (
                            _action_signature(candidate.action.name, candidate.action.arguments)
                            if not candidate.finish and candidate.action is not None and candidate.arguments_valid
                            else None
                        )
                        if candidate_signature not in allowed_signatures:
                            recorder.append(
                                "finish_recheck_action_mismatch",
                                parent.depth,
                                {
                                    "candidate_id": candidate_id,
                                    "candidate_tool_name": candidate.action.name if candidate.action is not None else None,
                                    "required_tool_names": sorted({item["tool_name"] for item in recovery_actions}),
                                },
                                node_id=parent.node_id,
                                parent_node_id=parent.parent_id,
                            )
                            reject_candidate(
                                parent,
                                candidate_id,
                                "finish_recheck_action_mismatch",
                                {"required_actions": recovery_actions},
                            )
                            continue

                    if config.candidate_method == "diversified" and slot > 0 and candidate.finish:
                        reject_candidate(parent, candidate_id, "no_alternative_action")
                        continue

                    if candidate_gate in {"schema_only", "evidence_v2"}:
                        schema_error = environment.validate_action(candidate.action) if candidate.arguments_valid and candidate.action is not None else {
                            "code": "invalid_arguments",
                            "message": "arguments must be a JSON object matching the tool schema",
                            "retryable": False,
                        }
                        exposed_names = {tool.name for tool in candidate_tools}
                        if candidate.finish:
                            assessment = assess_public_candidate(candidate, candidate_tools, parent.messages)
                        elif candidate.action is not None and candidate.action.name not in exposed_names:
                            assessment = assess_public_candidate(candidate, candidate_tools, parent.messages, schema_error={"code": "tool_not_exposed", "message": "tool is not in this request's allowlist", "retryable": False})
                        elif schema_error is not None:
                            assessment = assess_public_candidate(candidate, candidate_tools, parent.messages, schema_error=schema_error)
                        elif candidate_gate == "evidence_v2":
                            assessment = assess_public_candidate(candidate, candidate_tools, parent.messages)
                        else:
                            assessment = CandidateAssessment(True, "schema_valid", {})
                        recorder.append(
                            "candidate_assessment",
                            parent.depth,
                            {"candidate_id": candidate_id, "gate": candidate_gate, "accepted": assessment.accepted, "reason": assessment.reason, "evidence": assessment.evidence},
                            node_id=parent.node_id,
                            parent_node_id=parent.parent_id,
                        )
                        if not assessment.accepted:
                            reject_candidate(parent, candidate_id, assessment.reason, assessment.evidence)
                            continue

                    key = candidate_key(candidate)
                    if key is not None and key in seen_keys:
                        candidate_duplicates += 1
                        recorder.append("candidate_deduplicated", parent.depth, {"candidate_id": candidate_id, "duplicate_key": key}, node_id=parent.node_id, parent_node_id=parent.parent_id)
                        if config.candidate_method == "diversified" or candidate_gate in {"schema_only", "evidence_v2"}:
                            reject_candidate(parent, candidate_id, "duplicate_action", {"duplicate_key": key})
                        continue
                    if key is not None:
                        seen_keys.add(key)
                    if (config.candidate_method == "diversified" or candidate_gate in {"schema_only", "evidence_v2"}) and candidate.action is not None:
                        accepted_unique_actions += 1
                        seen_tool_names.add(candidate.action.name)
                    layer_had_candidate = True

                    next_node_index += 1
                    node_id = f"n{next_node_index:04d}"
                    branch_phase = "environment_fork"
                    try:
                        child_handle = environment.fork(parent.handle)
                        untracked_handles.append(child_handle)
                        branch_phase = "environment_snapshot"
                        fork_snapshot = (
                            environment.snapshot(child_handle)
                            if task.environment_type == "toolsandbox"
                            else None
                        )
                    except Exception as exc:
                        recorder.append("technical_exception", parent.depth, {"exception_type": type(exc).__name__, "phase": branch_phase}, node_id=parent.node_id, parent_node_id=parent.parent_id)
                        technical("environment_error", "environment_error", branch_phase, "environment branch creation or snapshot failed", parent)
                        error = search.get("error")
                        stop_reason = search.get("stop_reason")
                        interrupted = True
                        break
                    if fork_snapshot is not None:
                        recorder.append(
                            "branch_fork",
                            parent.depth,
                            {
                                "parent_branch_id": getattr(parent.handle, "branch_id", None),
                                "branch_id": fork_snapshot.get("branch_id"),
                                "child_node_id": node_id,
                            },
                            node_id=node_id,
                            parent_node_id=parent.node_id,
                        )
                        recorder.append(
                            "branch_snapshot",
                            parent.depth,
                            fork_snapshot,
                            node_id=node_id,
                            parent_node_id=parent.node_id,
                        )
                    child_messages = copy.deepcopy(parent.messages)
                    action_log: dict[str, Any] | None = None
                    observation: dict[str, Any] | None = None
                    child_depth = parent.depth
                    child_status = "active"
                    tool_cost = 0
                    if candidate.finish:
                        finish_environment = getattr(environment, "finish", None)
                        if finish_environment is not None:
                            try:
                                finish_environment(child_handle, candidate.content)
                            except Exception as exc:
                                recorder.append("technical_exception", parent.depth, {"exception_type": type(exc).__name__, "phase": "environment_finish"}, node_id=parent.node_id, parent_node_id=parent.parent_id)
                                technical("environment_error", "environment_error", "environment_finish", "environment could not record the Agent's final response", parent)
                                error = search.get("error")
                                stop_reason = search.get("stop_reason")
                                interrupted = True
                                break
                            synced_messages = _environment_messages(environment, child_handle, _SEARCH_SYSTEM_PROMPT)
                            child_messages = synced_messages if synced_messages is not None else copy.deepcopy(parent.messages)
                        if finish_environment is None:
                            child_messages.append({"role": "assistant", "content": candidate.content})
                        child_status = "finished"
                    else:
                        assert candidate.call is not None and candidate.action is not None
                        previous_ids = {
                            call.get("id")
                            for message in child_messages
                            for call in message.get("tool_calls", [])
                            if isinstance(call, dict)
                        }
                        if candidate.call.call_id in previous_ids:
                            technical("invalid_model_response", "invalid_model_response", "candidate_protocol", "tool call IDs must be unique on a path", parent)
                            error = search.get("error")
                            stop_reason = search.get("stop_reason")
                            interrupted = True
                            break
                        child_messages.append(
                            {
                                "role": "assistant",
                                "content": response.content,
                                "tool_calls": [{"id": candidate.call.call_id, "type": "function", "function": {"name": candidate.call.name, "arguments": candidate.call.arguments_raw}}],
                            }
                        )
                        child_depth = parent.depth + 1
                        child_messages_candidate = candidate.action
                        validation = environment.validate_action(child_messages_candidate) if candidate.arguments_valid else {
                            "code": "invalid_arguments",
                            "message": "arguments must be a JSON object matching the tool schema",
                            "retryable": False,
                        }
                        action_log = {
                            "tool_call_id": candidate.call.call_id,
                            "tool_name": candidate.call.name,
                            "arguments_raw": candidate.call.arguments_raw,
                            "arguments": candidate.action.arguments if candidate.arguments_valid else None,
                        }
                        if validation is not None:
                            observation = _tool_error(validation["code"], validation["message"])
                            recorder.append("tool_validation_error", child_depth, {**action_log, "error": validation}, node_id=node_id, parent_node_id=parent.node_id)
                        else:
                            if not budget.can_execute_tool():
                                stop_reason = "budget_tool_execution_limit"
                                search["stop_reason"] = stop_reason
                                recorder.append("budget_stop", parent.depth, {"reason": stop_reason, "candidate_id": candidate_id}, node_id=parent.node_id, parent_node_id=parent.parent_id)
                                interrupted = True
                                break
                            budget.start_tool_execution()
                            try:
                                observation = environment.execute(child_handle, candidate.action).value
                            except Exception as exc:
                                if getattr(exc, "tool_execution_invoked", None) is False:
                                    budget.cancel_unexecuted_tool()
                                recorder.append("technical_exception", child_depth, {"exception_type": type(exc).__name__, "phase": "tool_execution", "tool_name": candidate.call.name}, node_id=parent.node_id, parent_node_id=parent.parent_id)
                                technical("environment_error", "environment_error", "tool_execution", "environment tool execution failed", parent)
                                error = search.get("error")
                                stop_reason = search.get("stop_reason")
                                interrupted = True
                                break
                            tool_cost = 1
                            synced_messages = _environment_messages(environment, child_handle, _SEARCH_SYSTEM_PROMPT)
                            recorder.append("tool_observation", child_depth, {**action_log, "observation": observation, "executed": True}, node_id=node_id, parent_node_id=parent.node_id)
                        assert observation is not None
                        if validation is not None:
                            child_messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": candidate.call.call_id,
                                    "name": candidate.call.name,
                                    "content": _model_tool_observation(task, observation),
                                }
                            )
                        elif synced_messages is not None:
                            child_messages = synced_messages
                        else:
                            child_messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": candidate.call.call_id,
                                    "name": candidate.call.name,
                                    "content": _model_tool_observation(task, observation),
                                }
                            )
                        if validation is not None:
                            recorder.append("tool_observation", child_depth, {"tool_call_id": candidate.call.call_id, "tool_name": candidate.call.name, "observation": observation, "executed": False}, node_id=node_id, parent_node_id=parent.node_id)

                    child = _SearchNode(
                        node_id=node_id,
                        parent_id=parent.node_id,
                        depth=child_depth,
                        handle=child_handle,
                        messages=child_messages,
                        creation_index=next_node_index,
                        action=action_log,
                        observation=observation,
                        status=child_status,
                        path_steps=parent.path_steps + (0 if candidate.finish else 1),
                        path_tool_executions=parent.path_tool_executions + tool_cost,
                        path_llm_requests=parent.path_llm_requests,
                        path_known_tokens=parent.path_known_tokens,
                        path_tokens_known=parent.path_tokens_known,
                        finish_recheck_used=finish_prompt_used,
                    )
                    add_cost(child, generation_cost)
                    nodes[node_id] = child
                    untracked_handles.remove(child_handle)
                    recorder.append(
                        "node_created",
                        child.depth,
                        {"candidate_id": candidate_id, "depth": child.depth, "status": child_status, "action": action_log, "observation": observation, "generation_cost": generation_cost, "tool_executions": tool_cost},
                        node_id=node_id,
                        parent_node_id=parent.node_id,
                    )

                    heuristic_messages = [
                        {"role": "system", "content": _HEURISTIC_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": json.dumps(
                                {"task": task.task_text, "visible_history": child.messages[2:][-12:]},
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                        },
                    ]
                    scored = request(
                        heuristic_messages,
                        [],
                        owner=child,
                        phase="heuristic",
                        slot=0,
                        tool_choice="none",
                        parallel_tool_calls=False,
                        max_output_tokens=min(config.max_output_tokens_per_request, 256),
                    )
                    if scored is None:
                        stop_reason = search.get("stop_reason")
                        error = search.get("error")
                        interrupted = True
                        break
                    heuristic_response, heuristic_cost = scored
                    recorder.append(
                        "heuristic_response",
                        child.depth,
                        {"raw_content": heuristic_response.content, "finish_reason": heuristic_response.finish_reason, "model": heuristic_response.model, "request_id": heuristic_response.request_id},
                        _usage_json(heuristic_response.usage, True),
                        node_id=child.node_id,
                        parent_node_id=child.parent_id,
                    )
                    try:
                        if heuristic_response.finish_reason != "stop" or heuristic_response.tool_calls:
                            raise HeuristicResponseError("heuristic must return a normal text completion without tool calls")
                        child.score, child.rationale = parse_heuristic(heuristic_response.content)
                    except HeuristicResponseError as exc:
                        recorder.append("heuristic_parse_error", child.depth, {"message": str(exc)}, node_id=child.node_id, parent_node_id=child.parent_id)
                        technical("invalid_heuristic_response", "invalid_heuristic_response", "heuristic_parse", str(exc), child)
                        error = search.get("error")
                        stop_reason = search.get("stop_reason")
                        interrupted = True
                        break
                    add_cost(child, heuristic_cost)
                    child.status = "finished" if candidate.finish else "scored"
                    layer_children.append(child)
                    parent_children.append(child)
                    scored_partial.append(child)
                    recorder.append(
                        "heuristic_score",
                        child.depth,
                        {"score": child.score, "rationale": child.rationale},
                        node_id=child.node_id,
                        parent_node_id=child.parent_id,
                    )
                    max_seen_depth = max(max_seen_depth, child.depth)

                if recheck_used_for_parent:
                    for child in parent_children:
                        if not child.finish_recheck_used:
                            child.finish_recheck_used = True
                            recorder.append(
                                "finish_recheck_scope_propagated",
                                child.depth,
                                {"source_parent_node_id": parent.node_id, "finish_recheck_used": True},
                                node_id=child.node_id,
                                parent_node_id=parent.node_id,
                            )

                if interrupted:
                    break

            if interrupted:
                # Scored children are valid provisional frontier nodes; unscored branches are not selectable.
                frontier = [node for node in frontier if node.score is not None]
                frontier.extend(node for node in layer_children if node not in frontier)
                break
            if not layer_had_candidate:
                stop_reason = "no_candidates"
                break
            if not layer_children:
                stop_reason = "no_scored_candidates"
                break

            retained, pruned = retain_beam(layer_children, effective_width)
            for node in pruned:
                node.status = "pruned"
                pruned_nodes += 1
                recorder.append("node_pruned", node.depth, {"score": node.score, "reason": "beam_width", "beam_width": effective_width}, node_id=node.node_id, parent_node_id=node.parent_id)
            next_frontier: list[_SearchNode] = []
            for node in retained:
                if node.status == "finished":
                    node.status = "finished"
                    terminal_nodes.append(node)
                elif node.depth >= max_depth:
                    node.status = "depth_limit"
                    terminal_nodes.append(node)
                else:
                    node.status = "active"
                    next_frontier.append(node)
                recorder.append("frontier_update", node.depth, {"status": node.status, "score": node.score, "effective_beam_width": effective_width}, node_id=node.node_id, parent_node_id=node.parent_id)
            frontier = next_frontier
            scored_partial = []
            if not frontier:
                stop_reason = "agent_finished" if any(node.status == "finished" for node in terminal_nodes) else "max_depth"

        if stop_reason is None:
            stop_reason = "search_exhausted"
        if error is None:
            error = search.get("error")
        search["stop_reason"] = stop_reason
        search["error"] = error
        search["terminal_nodes"] = terminal_nodes
        search["scored_partial"] = scored_partial
        search["frontier"] = frontier
        candidates = [node for node in terminal_nodes + frontier + scored_partial if node.score is not None]
        if not candidates:
            candidates = [root]
        selected = rank_nodes(candidates)[0]
        selected.status = "selected" if selected.status not in {"finished", "depth_limit"} else selected.status
        search["selected"] = selected
        recorder.append(
            "node_selected",
            selected.depth,
            {"score": selected.score, "rationale": selected.rationale, "termination_reason": stop_reason},
            node_id=selected.node_id,
            parent_node_id=selected.parent_id,
        )
        return {"selected": selected, "nodes": nodes, "terminal_nodes": terminal_nodes, "stop_reason": stop_reason, "error": error}

    def evaluate_selected(state: _SearchState) -> dict[str, Any]:
        selected: _SearchNode = state.get("selected", state["root"])
        if task.environment_type == "toolsandbox" and state.get("error") is not None:
            recorder.append(
                "evaluation_skipped",
                selected.depth,
                {"reason": "technical_error", "phase": state["error"].get("phase"), "selected_node_id": selected.node_id},
                node_id=selected.node_id,
                parent_node_id=selected.parent_id,
            )
            return {"evaluation": None}
        if selected.handle is None:
            return {}
        try:
            evaluation = environment.evaluate(selected.handle)
        except Exception as exc:
            error = _technical_error("evaluation_error", "evaluate", "environment terminal evaluation failed")
            recorder.append("evaluation_error", selected.depth, {**error, "exception_type": type(exc).__name__}, node_id=selected.node_id, parent_node_id=selected.parent_id)
            return {"error": error, "stop_reason": "evaluation_error", "evaluation": None}
        recorder.append(
            "evaluation",
            selected.depth,
            {**_evaluation_event(evaluation), "selected_node_id": selected.node_id},
            node_id=selected.node_id,
            parent_node_id=selected.parent_id,
        )
        return {"evaluation": evaluation}

    def finalize(state: _SearchState) -> dict[str, Any]:
        selected: _SearchNode = state.get("selected", state["root"])
        error = state.get("error")
        reason = state.get("stop_reason") or "search_exhausted"
        evaluation = state.get("evaluation")
        status = "error" if error is not None else "stopped" if reason.startswith("budget_") else "completed"
        path = _path_nodes(selected, state["nodes"])
        path_ids = [node.node_id for node in path]
        path_cost = {
            "steps": selected.path_steps,
            "tool_executions": selected.path_tool_executions,
            "llm_requests": selected.path_llm_requests,
            "tokens": selected.path_known_tokens if selected.path_tokens_known else None,
            "known_tokens": selected.path_known_tokens,
            "token_usage_known": selected.path_tokens_known,
        }
        total_metrics = budget.metrics(max_seen_depth)
        search_metrics = {
            "candidate_slots_generated": candidate_slots,
            "candidate_nodes_created": max(0, next_node_index),
            "candidate_duplicates": candidate_duplicates,
            "candidate_quality": {
                "method": config.candidate_method,
                "strategy_version": "evidence-gated-sequential-v2" if config.candidate_method == "diversified" else "independent-v1",
                "gate": candidate_gate,
                "validity_rate_applicable": config.candidate_method == "diversified" or candidate_gate in {"schema_only", "evidence_v2"},
                "model_responses": candidate_response_count,
                "accepted_unique_tool_actions": accepted_unique_actions if config.candidate_method == "diversified" or candidate_gate in {"schema_only", "evidence_v2"} else None,
                "acceptance_rate": (
                    accepted_unique_actions / candidate_response_count
                    if (config.candidate_method == "diversified" or candidate_gate in {"schema_only", "evidence_v2"}) and candidate_response_count
                    else None
                ),
                "rejected_responses": rejected_candidate_count if config.candidate_method == "diversified" or candidate_gate in {"schema_only", "evidence_v2"} else None,
                "rejection_reasons": candidate_rejection_reasons if config.candidate_method == "diversified" or candidate_gate in {"schema_only", "evidence_v2"} else None,
            },
            "finish_rechecks": finish_rechecks,
            "nodes_expanded": expanded_nodes,
            "nodes_pruned": pruned_nodes,
            "all_exploration_cost": {
                "llm_requests": budget.llm_requests,
                "tokens": total_metrics["tokens"]["total"],
                "known_tokens": total_metrics["tokens"]["known_total"],
                "unknown_token_requests": total_metrics["tokens"]["unknown_requests"],
                "tool_executions": budget.tool_executions,
            },
            "selected_path_cost": path_cost,
            "selected_path_node_ids": path_ids,
            "termination_reason": reason,
            "budget_stop": reason if reason.startswith("budget_") else None,
        }
        result = RunResult(
            run_id=run_id,
            execution_status=status,
            termination_reason=reason,
            selected_node_id=selected.node_id,
            task_success=evaluation.success if evaluation is not None else None,
            native_score=evaluation.score if evaluation is not None else None,
            evaluation=(
                evaluation.raw_result
                if evaluation is not None and evaluation.raw_result is not None
                else ({"evaluator": evaluation.evaluator_id, "failure_reasons": list(evaluation.failure_reasons)} if evaluation is not None else None)
            ),
            metrics=total_metrics,
            error=error,
            selected_path=path_ids,
            search_metrics=search_metrics,
        )
        recorder.append(
            "termination",
            selected.depth,
            {"execution_status": status, "termination_reason": reason, "task_success": evaluation.success if evaluation else None, "selected_node_id": selected.node_id},
            node_id=selected.node_id,
            parent_node_id=selected.parent_id,
        )
        recorder.finalize(result)
        for node in state["nodes"].values():
            try:
                environment.close(node.handle)
            except Exception as exc:
                raise RuntimeError("environment close failed") from exc
        for handle in untracked_handles:
            try:
                environment.close(handle)
            except Exception as exc:
                raise RuntimeError("untracked environment branch close failed") from exc
        return {"result": result}

    graph = StateGraph(_SearchState)
    graph.add_node("initialize", initialize)
    graph.add_node("search", search_frontier)
    graph.add_node("evaluate", evaluate_selected)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "initialize")
    graph.add_edge("initialize", "search")
    graph.add_edge("search", "evaluate")
    graph.add_edge("evaluate", "finalize")
    graph.add_edge("finalize", END)
    final_state = graph.compile().invoke(search, config={"recursion_limit": max(100, max_depth * branch_factor * effective_width * 8 + 20)})
    return final_state["result"]
