from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from agent_eval.budget import BudgetManager
from agent_eval.config import RunConfig, load_config, resolve_api_key
from agent_eval.environments.toolsandbox import ToolSandboxEnvironmentAdapter
from agent_eval.model import ModelAdapter, ModelError, TokenCountError
from agent_eval.planning.beam import retain_beam
from agent_eval.planning.candidates import (
    Candidate,
    CandidateProtocolError,
    HeuristicResponseError,
    candidate_key,
    parse_candidate,
    parse_heuristic,
)
from agent_eval.schemas import EvaluationResult, ModelResponse, TaskSpec, ToolAction, ToolSpec
from agent_eval.workflow import (
    _HEURISTIC_SYSTEM_PROMPT,
    _SEARCH_SYSTEM_PROMPT,
    _environment_messages,
    _model_tool_observation,
)


def _stable_seed(base_seed: int, node_id: str, slot: int, phase: int) -> int:
    material = f"EXP09\0{base_seed}\0{node_id}\0{slot}\0{phase}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "big") % (2**31)


def _stable_node_id(parent_id: str, action_key: str) -> str:
    material = f"{parent_id}\0{action_key}".encode("utf-8")
    return "n" + hashlib.sha256(material).hexdigest()[:16]


def _usage(response: ModelResponse) -> dict[str, Any]:
    usage = response.usage
    if usage is None or not usage.is_complete:
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None, "known": False}
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "known": True,
    }


def _response_json(response: ModelResponse) -> dict[str, Any]:
    return {
        "content": response.content,
        "finish_reason": response.finish_reason,
        "tool_calls": [
            {"id": call.call_id, "type": call.call_type, "name": call.name, "arguments_raw": call.arguments_raw}
            for call in response.tool_calls
        ],
        "usage": _usage(response),
        "model": response.model,
        "request_id": response.request_id,
    }


def _candidate_json(candidate: Candidate) -> dict[str, Any]:
    return {
        "candidate_id": candidate.candidate_id,
        "finish": candidate.finish,
        "content": candidate.content,
        "arguments_valid": candidate.arguments_valid,
        "call": (
            {
                "id": candidate.call.call_id,
                "type": candidate.call.call_type,
                "name": candidate.call.name,
                "arguments_raw": candidate.call.arguments_raw,
            }
            if candidate.call
            else None
        ),
        "action": (
            {
                "call_id": candidate.action.call_id,
                "name": candidate.action.name,
                "arguments": candidate.action.arguments,
                "arguments_raw": candidate.action.arguments_raw,
            }
            if candidate.action
            else None
        ),
    }


@dataclass
class _Node:
    node_id: str
    parent_id: str | None
    depth: int
    handle: Any = field(repr=False)
    messages: list[dict[str, Any]] = field(repr=False)
    creation_index: int = 0
    action: dict[str, Any] | None = None
    observation: dict[str, Any] | None = None
    finish: bool = False
    status: str = "root"
    score: float | None = None
    rationale: str | None = None
    value_request: dict[str, Any] | None = None
    state_snapshot: dict[str, Any] | None = None
    children: list[str] = field(default_factory=list)
    available_by: set[str] = field(default_factory=set)
    scored_by: set[str] = field(default_factory=set)

    def as_json(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "creation_index": self.creation_index,
            "status": self.status,
            "action": self.action,
            "observation": self.observation,
            "finish": self.finish,
            "score": self.score,
            "rationale": self.rationale,
            "value_request": self.value_request,
            "messages": self.messages,
            "state_snapshot": self.state_snapshot,
            "children": self.children,
            "available_by": sorted(self.available_by),
            "scored_by": sorted(self.scored_by),
        }


@dataclass
class _Policy:
    name: str
    width: int
    budget: Any
    frontier: list[str] = field(default_factory=lambda: ["root"])
    terminal: list[str] = field(default_factory=list)
    partial: list[str] = field(default_factory=list)
    expanded: list[str] = field(default_factory=list)
    pruned: list[str] = field(default_factory=list)
    frontier_history: list[dict[str, Any]] = field(default_factory=list)
    termination_reason: str | None = None
    execution_status: str = "running"
    error: dict[str, Any] | None = None
    stop_depth: int | None = None
    selected_node_id: str | None = None
    selected_path_node_ids: list[str] = field(default_factory=list)
    evaluation: dict[str, Any] | None = None

    @property
    def active(self) -> bool:
        return self.execution_status == "running" and self.termination_reason is None

    def stop_budget(self, reason: str, depth: int) -> None:
        self.termination_reason = reason
        self.execution_status = "stopped"
        self.stop_depth = depth
        self.frontier_history.append({"depth": depth, "event": "budget_stop", "reason": reason})

    def stop_error(self, reason: str, error: dict[str, Any], depth: int) -> None:
        self.termination_reason = reason
        self.execution_status = "error"
        self.error = error
        self.stop_depth = depth
        self.frontier_history.append({"depth": depth, "event": "technical_error", "reason": reason, "error": error})

    def as_json(self, nodes: dict[str, _Node]) -> dict[str, Any]:
        budget_metrics = self.budget.metrics(max((nodes[item].depth for item in self.expanded), default=0))
        return {
            "policy": self.name,
            "algorithm": "tot_bfs_width_limited",
            "width": self.width,
            "execution_status": self.execution_status,
            "termination_reason": self.termination_reason,
            "stop_depth": self.stop_depth,
            "error": self.error,
            "expanded_node_ids": self.expanded,
            "pruned_node_ids": self.pruned,
            "frontier_history": self.frontier_history,
            "selected_node_id": self.selected_node_id,
            "selected_path_node_ids": self.selected_path_node_ids,
            "logical_policy_cost": {
                "llm_requests": budget_metrics["llm_requests"],
                "input_tokens": budget_metrics["tokens"]["input"],
                "output_tokens": budget_metrics["tokens"]["output"],
                "tokens": budget_metrics["tokens"]["total"],
                "known_tokens": budget_metrics["tokens"]["known_total"],
                "unknown_token_requests": budget_metrics["tokens"]["unknown_requests"],
                "tool_executions": budget_metrics["tool_executions"],
                "budget": budget_metrics["budget"],
            },
            "official_evaluation": self.evaluation,
        }


class SharedPoolError(ValueError):
    pass


def _snapshot(environment: Any, handle: Any) -> dict[str, Any] | None:
    method = getattr(environment, "snapshot", None)
    if method is None:
        return None
    value = method(handle)
    if not isinstance(value, dict):
        raise TypeError("environment snapshot must be a JSON object")
    return copy.deepcopy(value)


def _path(nodes: dict[str, _Node], node_id: str | None) -> list[_Node]:
    result: list[_Node] = []
    current = nodes.get(node_id) if node_id else None
    while current is not None:
        result.append(current)
        current = nodes.get(current.parent_id) if current.parent_id else None
    return list(reversed(result))


def _tool_call_ids(messages: Sequence[dict[str, Any]]) -> set[str]:
    return {
        call["id"]
        for message in messages
        for call in message.get("tool_calls", [])
        if isinstance(call, dict) and isinstance(call.get("id"), str)
    }


def _select_policy_node(policy: _Policy, nodes: dict[str, _Node]) -> str:
    candidate_ids = list(dict.fromkeys(policy.terminal + policy.frontier + policy.partial))
    scored = [nodes[node_id] for node_id in candidate_ids if node_id in nodes and nodes[node_id].score is not None]
    if not scored:
        return "root"
    retained, _ = retain_beam(scored, len(scored))
    return retained[0].node_id


def _error_json(exc: Exception, phase: str) -> dict[str, Any]:
    if isinstance(exc, (ModelError, TokenCountError)):
        return exc.as_json(phase)
    return {"category": "environment_error", "phase": phase, "message": str(exc), "exception_type": type(exc).__name__}


def build_shared_pool(
    config: RunConfig,
    task: TaskSpec,
    environment: Any,
    model: Any,
    *,
    widths: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build one immutable candidate/state/value tree and replay two ToT BFS widths over it."""
    if config.branch_factor != 2 or config.max_depth is None:
        raise SharedPoolError("EXP-09 requires branch_factor=2 and an explicit max_depth")
    if config.candidate_method != "independent" or config.candidate_gate != "schema_only" or config.finish_policy != "original":
        raise SharedPoolError("EXP-09 freezes independent candidates, schema_only gate, and original finish policy")
    widths = widths or {"greedy": 1, "beam": 2}
    if widths != {"greedy": 1, "beam": 2}:
        raise SharedPoolError("EXP-09 compares only ToT BFS widths 1 and 2")

    policies = {
        name: _Policy(name, width, BudgetManager(
            config.max_total_tokens, config.max_llm_requests, config.max_tool_executions
        ))
        for name, width in widths.items()
    }
    nodes: dict[str, _Node] = {}
    candidates: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    physical = {
        "completion_requests": 0,
        "preflight_requests": 0,
        "known_input_tokens": 0,
        "known_output_tokens": 0,
        "known_tokens": 0,
        "unknown_token_requests": 0,
        "tool_executions": 0,
        "tool_adapter_attempts": 0,
        "unknown_tool_execution_attempts": 0,
        "environment_forks": 0,
        "evaluations": 0,
    }
    root_handle = environment.reset(task, config.seed)
    root_messages = _environment_messages(environment, root_handle, _SEARCH_SYSTEM_PROMPT)
    if root_messages is None:
        root_messages = [{"role": "system", "content": _SEARCH_SYSTEM_PROMPT}, {"role": "user", "content": task.task_text}]
    root = _Node("root", None, 0, root_handle, root_messages, 0, state_snapshot=_snapshot(environment, root_handle))
    nodes[root.node_id] = root
    tools = environment.tool_specs()
    tool_schemas = [item.as_openai_tool() for item in tools]
    creation_index = 0

    def _pool_json() -> dict[str, Any]:
        return {
            "schema_version": 1,
            "experiment": "EXP-09-fixed-candidate-multiseed",
            "task": {
                "scenario_id": task.task_id,
                "task_text": task.task_text,
                "task_version": task.task_version,
                "task_source": task.task_source,
                "task_instance_id": task.task_instance_id,
                "template_id": task.template_id,
                "metadata": task.metadata,
            },
            "model": {
                "alias": config.model_alias,
                "base_url": config.base_url,
                "temperature": config.temperature,
                "max_output_tokens_per_request": config.max_output_tokens_per_request,
                "candidate_method": config.candidate_method,
                "candidate_gate": config.candidate_gate,
                "finish_policy": config.finish_policy,
            },
            "tool_definition": tool_schemas,
            "prompt_versions": {
                "candidate": "agent_eval.workflow._SEARCH_SYSTEM_PROMPT",
                "value": "agent_eval.workflow._HEURISTIC_SYSTEM_PROMPT",
                "candidate_prompt": _SEARCH_SYSTEM_PROMPT,
                "value_prompt": _HEURISTIC_SYSTEM_PROMPT,
            },
            "seed": config.seed,
            "tool_sandbox_scenario_seed": config.scenario_seed,
            "tool_sandbox_commit": "c8571d7854316d2e1c5f288e59fe1e34e53f6dd1",
            "planner": {"algorithm_family": "tot_bfs", "widths": widths, "branch_factor": 2, "max_depth": config.max_depth},
            "budget_per_policy": {
                "tokens": config.max_total_tokens,
                "llm_requests": config.max_llm_requests,
                "tool_executions": config.max_tool_executions,
            },
            "physical_build_cost": copy.deepcopy(physical),
            "nodes": [node.as_json() for node in sorted(nodes.values(), key=lambda item: item.creation_index)],
            "candidate_responses": candidates,
            "model_requests": requests,
            "events": events,
            "policies": {name: policy.as_json(nodes) for name, policy in policies.items()},
        }

    def set_budget_stop(policy: _Policy, reason: str, depth: int) -> None:
        if policy.active:
            policy.stop_budget(reason, depth)

    def set_error(policy: _Policy, reason: str, error: dict[str, Any], depth: int) -> None:
        if policy.active:
            policy.stop_error(reason, error, depth)

    def request_shared(
        messages: list[dict[str, Any]],
        request_tools: list[ToolSpec],
        *,
        owner: _Node,
        phase: str,
        slot: int,
        eligible: list[_Policy],
        tool_choice: str,
        max_output_tokens: int,
    ) -> tuple[ModelResponse, list[_Policy]] | None:
        eligible = [policy for policy in eligible if policy.active]
        if not eligible:
            return None
        stop_depth = nodes[owner.parent_id].depth if phase == "heuristic" and owner.parent_id else owner.depth
        phase_code = 1 if phase == "candidate" else 2
        seed = _stable_seed(config.seed, owner.node_id, slot, phase_code)
        try:
            physical["preflight_requests"] += 1
            input_tokens = model.count_input_tokens(
                messages,
                request_tools,
                seed,
                tool_choice=tool_choice,
                parallel_tool_calls=False,
            )
        except TokenCountError as exc:
            error = exc.as_json("token_preflight")
            events.append({"event": "token_preflight_error", "node_id": owner.node_id, "phase": phase, "error": error})
            for policy in eligible:
                set_error(policy, "token_preflight_unavailable", error, stop_depth)
            return None

        reservations: dict[str, Any] = {}
        for policy in eligible:
            reservation = policy.budget.reserve_llm(input_tokens, max_output_tokens)
            if isinstance(reservation, str):
                set_budget_stop(policy, reservation, stop_depth)
            else:
                reservations[policy.name] = reservation
        if not reservations:
            events.append({"event": "shared_request_skipped", "node_id": owner.node_id, "phase": phase, "reason": "no_policy_budget"})
            return None

        actual_max_tokens = min(reservation.output_tokens for reservation in reservations.values())
        for policy in eligible:
            reservation = reservations.get(policy.name)
            if reservation is not None:
                policy.budget.start_llm_attempt(reservation)
        request_record: dict[str, Any] = {
            "request_index": physical["completion_requests"] + 1,
            "node_id": owner.node_id,
            "phase": phase,
            "slot": slot,
            "seed": seed,
            "messages": copy.deepcopy(messages),
            "tools": [tool.as_openai_tool() for tool in request_tools],
            "tool_choice": tool_choice,
            "parallel_tool_calls": False,
            "preflight_input_tokens": input_tokens,
            "max_output_tokens": actual_max_tokens,
            "logical_policies": sorted(reservations),
        }
        physical["completion_requests"] += 1
        try:
            response = model.complete(
                messages,
                request_tools,
                actual_max_tokens,
                seed,
                tool_choice=tool_choice,
                parallel_tool_calls=False,
            )
        except ModelError as exc:
            physical["unknown_token_requests"] += 1
            error = exc.as_json("completion")
            for policy in eligible:
                reservation = reservations.get(policy.name)
                if reservation is not None:
                    policy.budget.record_unknown_request(reservation)
                    set_error(policy, exc.category, error, stop_depth)
            request_record["error"] = error
            requests.append(request_record)
            return None

        usage_data = _usage(response)
        if usage_data["known"]:
            physical["known_input_tokens"] += int(usage_data["input_tokens"])
            physical["known_output_tokens"] += int(usage_data["output_tokens"])
            physical["known_tokens"] += int(usage_data["total_tokens"])
        else:
            physical["unknown_token_requests"] += 1
        for policy in eligible:
            reservation = reservations.get(policy.name)
            if reservation is None:
                continue
            settlement = policy.budget.settle_llm(reservation, response.usage)
            if not settlement.known:
                set_error(policy, "token_usage_unknown", {"category": "token_usage_unknown", "phase": "usage", "message": "completion usage is missing or invalid"}, stop_depth)
            elif settlement.token_budget_overrun:
                set_error(policy, "token_budget_overrun", {"category": "token_budget_overrun", "phase": "usage", "message": "actual completion usage exceeded the policy budget"}, stop_depth)
        request_record["response"] = _response_json(response)
        requests.append(request_record)
        events.append({"event": "model_response", "node_id": owner.node_id, "phase": phase, "slot": slot, "seed": seed, "policies": sorted(reservations), "usage": usage_data})
        usable = [policy for policy in eligible if policy.active and policy.name in reservations]
        if not usable:
            return None
        return response, usable

    def _candidate_tool_ids(parent: _Node) -> set[str]:
        return _tool_call_ids(parent.messages)

    def _expand_parent(parent: _Node, accessing: list[_Policy], depth_children: dict[str, list[str]]) -> tuple[bool, bool]:
        nonlocal creation_index
        for policy in accessing:
            if policy.active and parent.node_id not in policy.expanded:
                policy.expanded.append(parent.node_id)
        seen_keys: set[str] = set()
        layer_had_candidate = False
        interrupted = False
        for slot in range(2):
            active = [policy for policy in accessing if policy.active]
            if not active:
                interrupted = True
                break
            candidate_messages = copy.deepcopy(parent.messages)
            generation = request_shared(
                candidate_messages,
                tools,
                owner=parent,
                phase="candidate",
                slot=slot,
                eligible=active,
                tool_choice="auto",
                max_output_tokens=config.max_output_tokens_per_request,
            )
            if generation is None:
                interrupted = any(not policy.active for policy in accessing)
                if interrupted:
                    break
                continue
            response, usable = generation
            candidate_id = f"{parent.node_id}:slot{slot}"
            try:
                candidate = parse_candidate(candidate_id, response)
            except CandidateProtocolError as exc:
                error = {"category": "invalid_model_response", "phase": "candidate_protocol", "message": str(exc)}
                candidates.append({"candidate_id": candidate_id, "parent_id": parent.node_id, "slot": slot, "response": _response_json(response), "decision": "technical_error", "error": error, "visible_by": sorted(policy.name for policy in usable)})
                for policy in usable:
                    set_error(policy, "invalid_model_response", error, parent.depth)
                interrupted = True
                break

            record: dict[str, Any] = {
                "candidate_id": candidate_id,
                "parent_id": parent.node_id,
                "slot": slot,
                "response": _response_json(response),
                "parsed": _candidate_json(candidate),
                "visible_by": sorted(policy.name for policy in usable),
                "decision": None,
            }
            schema_error = None
            if not candidate.finish:
                if candidate.action is None or not candidate.arguments_valid:
                    schema_error = {"code": "invalid_arguments", "message": "arguments must be a JSON object", "retryable": False}
                else:
                    schema_error = environment.validate_action(candidate.action)
            if schema_error is not None:
                record.update({"decision": "rejected", "rejection_reason": "schema_rejected", "schema_error": schema_error})
                candidates.append(record)
                continue

            key = candidate_key(candidate)
            if key is not None and key in seen_keys:
                record.update({"decision": "deduplicated", "rejection_reason": "duplicate_action", "duplicate_key": key})
                candidates.append(record)
                continue
            if key is not None:
                seen_keys.add(key)

            if candidate.action is not None and candidate.call is not None and candidate.call.call_id in _candidate_tool_ids(parent):
                error = {"category": "invalid_model_response", "phase": "candidate_protocol", "message": "tool call IDs must be unique along each path"}
                record.update({"decision": "technical_error", "error": error})
                candidates.append(record)
                for policy in usable:
                    set_error(policy, "invalid_model_response", error, parent.depth)
                interrupted = True
                break

            layer_had_candidate = True
            eligible_tool_policies = list(usable)
            if not candidate.finish:
                eligible_tool_policies = []
                for policy in usable:
                    if not policy.budget.can_execute_tool():
                        set_budget_stop(policy, "budget_tool_execution_limit", parent.depth)
                    else:
                        eligible_tool_policies.append(policy)
                if not eligible_tool_policies:
                    record.update({"decision": "budget_stopped", "rejection_reason": "budget_tool_execution_limit"})
                    candidates.append(record)
                    interrupted = True
                    break

            active_for_child = eligible_tool_policies if not candidate.finish else usable
            try:
                child_handle = environment.fork(parent.handle)
                physical["environment_forks"] += 1
                before_snapshot = _snapshot(environment, child_handle)
            except Exception as exc:
                error = _error_json(exc, "environment_fork")
                record.update({"decision": "technical_error", "error": error})
                candidates.append(record)
                for policy in active_for_child:
                    set_error(policy, "environment_error", error, parent.depth)
                interrupted = True
                break

            observation: dict[str, Any] | None = None
            action_log: dict[str, Any] | None = None
            child_messages = copy.deepcopy(parent.messages)
            child_depth = parent.depth
            child_finish = candidate.finish
            if candidate.finish:
                try:
                    finish = getattr(environment, "finish", None)
                    if finish is not None:
                        finish(child_handle, candidate.content)
                        synced = _environment_messages(environment, child_handle, _SEARCH_SYSTEM_PROMPT)
                        if synced is not None:
                            child_messages = synced
                    else:
                        child_messages.append({"role": "assistant", "content": candidate.content})
                except Exception as exc:
                    error = _error_json(exc, "environment_finish")
                    record.update({"decision": "technical_error", "error": error})
                    candidates.append(record)
                    environment.close(child_handle)
                    for policy in active_for_child:
                        set_error(policy, "environment_error", error, parent.depth)
                    interrupted = True
                    continue
            else:
                assert candidate.call is not None and candidate.action is not None
                action_log = {
                    "tool_call_id": candidate.call.call_id,
                    "tool_name": candidate.call.name,
                    "arguments": candidate.action.arguments,
                    "arguments_raw": candidate.call.arguments_raw,
                }
                child_messages.append(
                    {
                        "role": "assistant",
                        "content": response.content,
                        "tool_calls": [{"id": candidate.call.call_id, "type": "function", "function": {"name": candidate.call.name, "arguments": candidate.call.arguments_raw}}],
                    }
                )
                child_depth = parent.depth + 1
                for policy in eligible_tool_policies:
                    policy.budget.start_tool_execution()
                physical["tool_adapter_attempts"] += 1
                try:
                    observation = environment.execute(child_handle, candidate.action).value
                    physical["tool_executions"] += 1
                except Exception as exc:
                    invoked = getattr(exc, "tool_execution_invoked", None)
                    if invoked is False:
                        for policy in eligible_tool_policies:
                            policy.budget.cancel_unexecuted_tool()
                        tool_budget_consumed_by: list[str] = []
                    elif invoked is None:
                        physical["unknown_tool_execution_attempts"] += 1
                        tool_budget_consumed_by = sorted(policy.name for policy in eligible_tool_policies)
                    else:
                        tool_budget_consumed_by = sorted(policy.name for policy in eligible_tool_policies)
                    error = _error_json(exc, "tool_execution")
                    record.update({
                        "decision": "technical_error",
                        "error": error,
                        "tool_execution_invoked": invoked,
                        "tool_budget_consumed_by": tool_budget_consumed_by,
                        "action": action_log,
                    })
                    candidates.append(record)
                    environment.close(child_handle)
                    for policy in eligible_tool_policies:
                        set_error(policy, "environment_error", error, child_depth)
                    interrupted = True
                    break
                synced = _environment_messages(environment, child_handle, _SEARCH_SYSTEM_PROMPT)
                if synced is not None:
                    child_messages = synced
                else:
                    child_messages.append({"role": "tool", "tool_call_id": candidate.call.call_id, "name": candidate.call.name, "content": _model_tool_observation(task, observation)})
                record.update({
                    "action": action_log,
                    "observation": observation,
                    "executed": True,
                    "available_by": sorted(policy.name for policy in eligible_tool_policies),
                    "tool_budget_consumed_by": sorted(policy.name for policy in eligible_tool_policies),
                })

            try:
                after_snapshot = _snapshot(environment, child_handle)
            except Exception as exc:
                error = _error_json(exc, "environment_snapshot")
                record.update({"decision": "technical_error", "error": error})
                candidates.append(record)
                environment.close(child_handle)
                for policy in active_for_child:
                    set_error(policy, "environment_error", error, child_depth)
                interrupted = True
                break

            action_key = key if key is not None else "finish"
            node_id = _stable_node_id(parent.node_id, action_key)
            if node_id in nodes:
                raise SharedPoolError(f"stable node id collision at {node_id}")
            creation_index += 1
            child = _Node(
                node_id,
                parent.node_id,
                child_depth,
                child_handle,
                child_messages,
                creation_index,
                action=action_log,
                observation=observation,
                finish=child_finish,
                status="finished" if child_finish else "unscored",
                state_snapshot=after_snapshot or before_snapshot,
                available_by={policy.name for policy in active_for_child},
            )
            nodes[node_id] = child
            parent.children.append(node_id)
            record.update({
                "decision": "accepted",
                "node_id": node_id,
                "action": action_log,
                "observation": observation,
                "environment_before": before_snapshot,
                "environment_after": after_snapshot,
                "executed": not child_finish,
                "available_by": sorted(child.available_by),
            })

            heuristic_messages = [
                {"role": "system", "content": _HEURISTIC_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps({"task": task.task_text, "visible_history": child.messages[2:][-12:]}, ensure_ascii=False, separators=(",", ":"))},
            ]
            scored = request_shared(
                heuristic_messages,
                [],
                owner=child,
                phase="heuristic",
                slot=0,
                eligible=active_for_child,
                tool_choice="none",
                max_output_tokens=min(config.max_output_tokens_per_request, 256),
            )
            if scored is None:
                record.update({"score": None, "scored_by": []})
                candidates.append(record)
                interrupted = interrupted or any(not policy.active for policy in active_for_child)
                continue
            score_response, scored_policies = scored
            value_record = {
                "node_id": node_id,
                "seed": _stable_seed(config.seed, child.node_id, 0, 2),
                "messages": heuristic_messages,
                "response": _response_json(score_response),
                "scored_by": sorted(policy.name for policy in scored_policies),
            }
            try:
                if score_response.finish_reason != "stop" or score_response.tool_calls:
                    raise HeuristicResponseError("heuristic must return a normal text completion without tool calls")
                child.score, child.rationale = parse_heuristic(score_response.content)
            except HeuristicResponseError as exc:
                error = {"category": "invalid_heuristic_response", "phase": "heuristic_parse", "message": str(exc)}
                value_record["error"] = error
                child.value_request = value_record
                record.update({"score": None, "value_request": value_record, "scored_by": []})
                candidates.append(record)
                for policy in scored_policies:
                    set_error(policy, "invalid_heuristic_response", error, child.depth)
                interrupted = True
                break
            child.status = "finished" if child.finish else "scored"
            child.value_request = value_record
            child.scored_by = {policy.name for policy in scored_policies}
            for policy in scored_policies:
                depth_children[policy.name].append(node_id)
            record.update({"score": child.score, "rationale": child.rationale, "value_request": value_record, "scored_by": sorted(child.scored_by)})
            candidates.append(record)
            events.append({"event": "heuristic_score", "node_id": node_id, "parent_id": parent.node_id, "score": child.score, "scored_by": sorted(child.scored_by)})

        return layer_had_candidate, interrupted

    max_depth = int(config.max_depth or 0)
    while any(policy.active and policy.frontier for policy in policies.values()):
        active_policies = [policy for policy in policies.values() if policy.active and policy.frontier]
        parent_ids: list[str] = []
        for policy in active_policies:
            for node_id in policy.frontier:
                if node_id not in parent_ids:
                    parent_ids.append(node_id)
        if not parent_ids:
            break
        depth = min(nodes[node_id].depth for node_id in parent_ids)
        expandable = [node_id for node_id in parent_ids if nodes[node_id].depth < max_depth]
        for policy in active_policies:
            at_limit = [node_id for node_id in policy.frontier if nodes[node_id].depth >= max_depth]
            if at_limit:
                policy.terminal.extend(node_id for node_id in at_limit if node_id not in policy.terminal)
                policy.frontier = [node_id for node_id in policy.frontier if node_id not in at_limit]
                if not policy.frontier:
                    policy.termination_reason = "max_depth"
                    policy.execution_status = "completed"
        if not expandable:
            break

        layer_children: dict[str, list[str]] = {name: [] for name in policies}
        layer_had_candidate: dict[str, bool] = {name: False for name in policies}
        for node_id in expandable:
            parent = nodes[node_id]
            accessing = [policy for policy in policies.values() if policy.active and node_id in policy.frontier]
            if not accessing:
                continue
            for policy in accessing:
                policy.frontier_history.append({"depth": parent.depth, "event": "expand_parent", "node_id": node_id})
            had_candidate, interrupted = _expand_parent(parent, accessing, layer_children)
            for policy in accessing:
                if had_candidate and layer_children[policy.name]:
                    layer_had_candidate[policy.name] = True
        for policy in policies.values():
            if not policy.active:
                # The original search leaves the current scored frontier nodes available on a mid-layer stop.
                policy.partial = list(dict.fromkeys(policy.partial + layer_children[policy.name]))
                continue
            children = [nodes[node_id] for node_id in layer_children[policy.name]]
            if not children:
                if layer_had_candidate[policy.name]:
                    policy.termination_reason = "no_scored_candidates"
                else:
                    policy.termination_reason = "no_candidates"
                policy.execution_status = "completed"
                policy.partial = []
                continue
            retained_nodes, pruned_nodes = retain_beam(children, policy.width)
            retained_ids = [node.node_id for node in retained_nodes]
            pruned_ids = [node.node_id for node in pruned_nodes]
            policy.pruned.extend(pruned_ids)
            next_frontier: list[str] = []
            for node in retained_nodes:
                if node.finish:
                    policy.terminal.append(node.node_id)
                elif node.depth >= max_depth:
                    policy.terminal.append(node.node_id)
                else:
                    next_frontier.append(node.node_id)
            old_frontier = list(policy.frontier)
            policy.frontier = next_frontier
            policy.partial = []
            policy.frontier_history.append({
                "depth": depth,
                "event": "select_top_b",
                "expanded_parents": [node_id for node_id in old_frontier if node_id in policy.expanded],
                "layer_children": layer_children[policy.name],
                "retained": retained_ids,
                "pruned": pruned_ids,
                "next_frontier": list(policy.frontier),
                "terminal": list(policy.terminal),
            })
            if not policy.frontier:
                policy.termination_reason = "agent_finished" if any(nodes[node_id].finish for node_id in policy.terminal) else "max_depth"
                policy.execution_status = "completed"

    for policy in policies.values():
        if policy.active:
            policy.termination_reason = "search_exhausted"
            policy.execution_status = "completed"
        policy.selected_node_id = _select_policy_node(policy, nodes)
        policy.selected_path_node_ids = [node.node_id for node in _path(nodes, policy.selected_node_id)]
        if policy.error is None:
            selected = nodes[policy.selected_node_id]
            evaluation_handle = None
            try:
                evaluation_handle = environment.fork(selected.handle)
                physical["environment_forks"] += 1
                physical["evaluations"] += 1
                evaluation = environment.evaluate(evaluation_handle)
                policy.evaluation = {
                    "evaluator": evaluation.evaluator_id,
                    "official_score": evaluation.score,
                    "success": evaluation.success,
                    "raw_result": evaluation.raw_result,
                }
            except Exception as exc:
                error = _error_json(exc, "official_evaluation")
                policy.stop_error("evaluation_error", error, selected.depth)
                policy.evaluation = None
            finally:
                if evaluation_handle is not None:
                    environment.close(evaluation_handle)
    for node in nodes.values():
        environment.close(node.handle)
    result = _pool_json()
    if all(policy.execution_status != "running" for policy in policies.values()):
        result["status"] = "completed_with_errors" if any(policy.execution_status == "error" for policy in policies.values()) else "complete"
    else:
        result["status"] = "partial"
    result["policies"] = {name: policy.as_json(nodes) for name, policy in policies.items()}
    result["physical_build_cost"] = physical
    return result


def save_shared_pool(result: dict[str, Any], pool_dir: str | Path) -> None:
    target = Path(pool_dir)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing pool evidence: {target}")
    target.mkdir(parents=True, exist_ok=True)
    pool_path = target / "pool.json"
    paired_path = target / "paired-result.json"
    pool_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    paired = {
        "schema_version": 1,
        "scenario_id": result.get("task", {}).get("scenario_id"),
        "seed": result.get("seed"),
        "pool_status": result.get("status"),
        "shared_candidate_pool": True,
        "policies": result.get("policies", {}),
        "physical_build_cost": result.get("physical_build_cost", {}),
    }
    paired_path.write_text(json.dumps(paired, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def replay_pool(pool: dict[str, Any]) -> dict[str, Any]:
    """Replay only stored candidates and values; this function has no model or environment access."""
    node_rows = pool.get("nodes")
    policy_rows = pool.get("policies")
    if not isinstance(node_rows, list) or not isinstance(policy_rows, dict):
        raise SharedPoolError("pool is missing nodes or policy records")
    nodes = {item["node_id"]: item for item in node_rows if isinstance(item, dict) and isinstance(item.get("node_id"), str)}
    if "root" not in nodes:
        raise SharedPoolError("pool is missing the root node")
    result: dict[str, Any] = {}
    max_depth = int(pool.get("planner", {}).get("max_depth", 0))
    for name, policy in policy_rows.items():
        width = int(policy["width"])
        expected_stop = policy.get("termination_reason")
        expected_stop_depth = policy.get("stop_depth")
        frontier = ["root"]
        terminal: list[str] = []
        partial: list[str] = []
        history: list[dict[str, Any]] = []
        pruned: list[str] = []
        for depth in range(max_depth + 2):
            if expected_stop_depth == depth and policy.get("execution_status") in {"error", "stopped"}:
                partial = [
                    child["node_id"]
                    for parent_id in frontier
                    for child in sorted((row for row in node_rows if row.get("parent_id") == parent_id and name in row.get("scored_by", [])), key=lambda row: row.get("creation_index", 0))
                ]
                history.append({"depth": depth, "event": "stop_replay", "partial": partial, "reason": expected_stop})
                break
            expandable = [node_id for node_id in frontier if int(nodes[node_id].get("depth", 0)) < max_depth]
            at_limit = [node_id for node_id in frontier if node_id not in expandable]
            terminal.extend(node_id for node_id in at_limit if node_id not in terminal)
            if not expandable:
                frontier = []
                break
            layer = [
                child
                for parent_id in expandable
                for child in sorted((row for row in node_rows if row.get("parent_id") == parent_id and name in row.get("scored_by", [])), key=lambda row: row.get("creation_index", 0))
            ]
            if not layer:
                history.append({"depth": depth, "event": "no_scored_children"})
                break
            layer_nodes = [type("ReplayNode", (), row)() for row in layer]
            retained, removed = retain_beam(layer_nodes, width)
            retained_ids = [node.node_id for node in retained]
            pruned_ids = [node.node_id for node in removed]
            pruned.extend(pruned_ids)
            next_frontier: list[str] = []
            for node_id in retained_ids:
                node = nodes[node_id]
                if node.get("finish") or int(node.get("depth", 0)) >= max_depth:
                    if node_id not in terminal:
                        terminal.append(node_id)
                else:
                    next_frontier.append(node_id)
            history.append({
                "depth": depth,
                "event": "select_top_b",
                "expanded_parents": expandable,
                "layer_children": [node["node_id"] for node in layer],
                "retained": retained_ids,
                "pruned": pruned_ids,
                "next_frontier": next_frontier,
            })
            frontier = next_frontier
            if not frontier:
                break

        candidate_ids = list(dict.fromkeys(terminal + frontier + partial))
        scored_nodes = [nodes[node_id] for node_id in candidate_ids if node_id in nodes and nodes[node_id].get("score") is not None]
        selected = None
        if scored_nodes:
            ranked, _ = retain_beam([type("ReplayNode", (), row)() for row in scored_nodes], len(scored_nodes))
            selected = ranked[0].node_id
        else:
            selected = "root"
        selected_path: list[str] = []
        current = nodes.get(selected) if selected else None
        while current is not None:
            selected_path.append(current["node_id"])
            current = nodes.get(current.get("parent_id")) if current.get("parent_id") else None
        selected_path.reverse()

        request_count = 0
        known_tokens = input_tokens = output_tokens = unknown_requests = 0
        for request in pool.get("model_requests", []):
            if name not in request.get("logical_policies", []):
                continue
            request_count += 1
            usage = request.get("response", {}).get("usage", {})
            if usage.get("known") is not True:
                unknown_requests += 1
            else:
                input_tokens += int(usage["input_tokens"])
                output_tokens += int(usage["output_tokens"])
                known_tokens += int(usage["total_tokens"])
        tool_executions = sum(
            1
            for candidate in pool.get("candidate_responses", [])
            if (
                name in candidate.get("tool_budget_consumed_by", [])
                if "tool_budget_consumed_by" in candidate
                else candidate.get("executed") is True and name in candidate.get("available_by", [])
            )
        )
        result[name] = {
            "width": width,
            "selected_node_id": selected,
            "selected_path_node_ids": selected_path,
            "frontier_history": history,
            "pruned_node_ids": pruned,
            "logical_policy_cost": {
                "llm_requests": request_count,
                "input_tokens": None if unknown_requests else input_tokens,
                "output_tokens": None if unknown_requests else output_tokens,
                "tokens": None if unknown_requests else known_tokens,
                "known_tokens": known_tokens,
                "unknown_token_requests": unknown_requests,
                "tool_executions": tool_executions,
            },
            "model_calls": 0,
            "tool_calls": 0,
            "recorded_official_evaluation": policy.get("official_evaluation"),
        }
    return result


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Build one shared ToolSandbox candidate/state/value tree and evaluate ToT widths 1 and 2")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config, {"task_id": args.task_id, "seed": args.seed})
    api_key = resolve_api_key(config)
    model = ModelAdapter(config.base_url, config.model_alias, api_key, config.timeout_seconds, config.temperature)
    environment = ToolSandboxEnvironmentAdapter(
        scenario_seed=config.scenario_seed,
        api_key_env=config.api_key_env,
        subset_config=config.toolsandbox_subset_config,
        diagnostic_dir=config.results_root / "validation" / "EXP-09" / "worker-logs",
    )
    try:
        task = environment.load_task(config.task_id)
        pool = build_shared_pool(config, task, environment, model)
        save_shared_pool(pool, args.output_dir)
        print(json.dumps({
            "status": pool["status"],
            "scenario_id": args.task_id,
            "seed": args.seed,
            "pool_dir": str(args.output_dir.resolve()),
            "physical_build_cost": pool["physical_build_cost"],
            "scores": {name: item.get("official_evaluation", {}).get("official_score") for name, item in pool["policies"].items()},
        }, ensure_ascii=False))
        return 0 if pool["status"] == "complete" else 2
    finally:
        environment.shutdown()


if __name__ == "__main__":
    raise SystemExit(_cli())
