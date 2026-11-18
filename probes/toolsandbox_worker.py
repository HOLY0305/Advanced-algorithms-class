"""Run the fixed ToolSandbox feasibility probe in its isolated Python process."""

from __future__ import annotations

import copy
import inspect
import json
import random
import subprocess
import sys
import traceback
from enum import Enum
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VALIDATION_DIR = ROOT / "results" / "validation" / "M2-DEV-01"
UPSTREAM_DIR = VALIDATION_DIR / "vendor" / "ToolSandbox"
EXPECTED_COMMIT = "c8571d7854316d2e1c5f288e59fe1e34e53f6dd1"
SCENARIO_ID = "cellular_off"
TOOL_NAME = "set_cellular_service_status"
TOOL_CALL_ID = "m2-cellular-off"
TOOL_CODE = "set_cellular_service_status(on=False)"
FINAL_MESSAGE = "Cellular service is turned off"


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        return json_safe(value.item())
    return str(value)


def git_output(*args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(UPSTREAM_DIR), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def all_database_rows(context: Any) -> dict[str, list[dict[str, Any]]]:
    from tool_sandbox.common.execution_context import DatabaseNamespace

    return {
        namespace.value: json_safe(
            context.get_database(
                namespace,
                get_all_history_snapshots=True,
                drop_sandbox_message_index=False,
            ).to_dicts()
        )
        for namespace in DatabaseNamespace
    }


def sandbox_rows(context: Any) -> list[dict[str, Any]]:
    from tool_sandbox.common.execution_context import DatabaseNamespace

    dataframe = context.get_database(
        DatabaseNamespace.SANDBOX,
        get_all_history_snapshots=True,
        drop_sandbox_message_index=False,
    )
    return json_safe(dataframe.to_dicts())


def current_cellular(context: Any) -> bool:
    from tool_sandbox.common.execution_context import DatabaseNamespace

    setting = context.get_database(DatabaseNamespace.SETTING)
    return bool(setting["cellular"][0])


def initialize_context(scenario: Any, environment: Any) -> Any:
    from tool_sandbox.common.execution_context import (
        DatabaseNamespace,
        RoleType,
        set_current_context,
    )

    context = copy.deepcopy(scenario.starting_context)
    set_current_context(context)
    sandbox = context.get_database(
        DatabaseNamespace.SANDBOX,
        get_all_history_snapshots=True,
        drop_sandbox_message_index=False,
    )
    rows = sandbox.to_dicts()
    for message_index in range(context.max_sandbox_message_index + 1):
        message = next(
            (
                row
                for row in rows
                if row["sandbox_message_index"] == message_index
            ),
            None,
        )
        if (
            message is not None
            and message["sender"] == RoleType.SYSTEM
            and message["recipient"] == RoleType.EXECUTION_ENVIRONMENT
        ):
            environment.respond(ending_index=message_index)
    return context


def run_tool(context: Any, environment: Any, branch: str) -> dict[str, Any]:
    from tool_sandbox.common.execution_context import (
        RoleType,
        set_current_context,
    )
    from tool_sandbox.common.message_conversion import Message

    set_current_context(context)
    before = current_cellular(context)
    environment.add_messages(
        [
            Message(
                sender=RoleType.AGENT,
                recipient=RoleType.EXECUTION_ENVIRONMENT,
                content=TOOL_CODE,
                openai_tool_call_id=f"{TOOL_CALL_ID}-{branch}",
                openai_function_name=TOOL_NAME,
            )
        ]
    )
    environment.respond()
    after = current_cellular(context)
    rows = sandbox_rows(context)
    response = next(
        (
            row
            for row in reversed(rows)
            if row["sender"] == RoleType.EXECUTION_ENVIRONMENT
            and row["recipient"] == RoleType.AGENT
            and row["openai_tool_call_id"] == f"{TOOL_CALL_ID}-{branch}"
        ),
        None,
    )
    if response is None:
        raise RuntimeError(f"{branch}: ToolSandbox produced no tool observation")
    if response["tool_call_exception"]:
        raise RuntimeError(
            f"{branch}: ToolSandbox tool exception: {response['tool_call_exception']}"
        )
    return {
        "tool_call": {
            "name": TOOL_NAME,
            "arguments": {"on": False},
            "call_id": f"{TOOL_CALL_ID}-{branch}",
            "executed_code": TOOL_CODE,
        },
        "observation": response["content"],
        "tool_trace": response["tool_trace"],
        "cellular_before": before,
        "cellular_after": after,
    }


def add_final_message(context: Any, content: str = FINAL_MESSAGE) -> None:
    from tool_sandbox.common.execution_context import RoleType, set_current_context
    from tool_sandbox.common.message_conversion import Message
    from tool_sandbox.roles.base_role import BaseRole

    set_current_context(context)
    BaseRole.add_messages(
        [Message(sender=RoleType.AGENT, recipient=RoleType.USER, content=content)]
    )


def evaluate(scenario: Any, context: Any) -> dict[str, Any]:
    from tool_sandbox.common.execution_context import set_current_context

    set_current_context(context)
    result = scenario.evaluation.evaluate(
        execution_context=context,
        max_turn_count=scenario.max_messages,
    )
    return {
        "evaluator": "scenario.evaluation.evaluate",
        "milestone_mapping": json_safe(result.milestone_mapping),
        "minefield_mapping": json_safe(result.minefield_mapping),
        "milestone_similarity": result.milestone_similarity,
        "minefield_similarity": result.minefield_similarity,
        "similarity": result.similarity,
        "turn_count": result.turn_count,
    }


def run_probe(request: dict[str, Any]) -> dict[str, Any]:
    if request.get("scenario_id") != SCENARIO_ID:
        raise ValueError(f"Only the official {SCENARIO_ID!r} scenario is allowed")
    if request.get("upstream_commit") != EXPECTED_COMMIT:
        raise ValueError("The request must use the pinned ToolSandbox commit")
    if request.get("tool") != TOOL_NAME or request.get("arguments") != {"on": False}:
        raise ValueError("The request does not match the fixed tool action")
    if request.get("terminal_message") != FINAL_MESSAGE:
        raise ValueError("The request does not match the fixed scenario response")

    actual_commit = git_output("rev-parse", "HEAD")
    upstream_status = git_output("status", "--porcelain")
    if actual_commit != EXPECTED_COMMIT:
        raise RuntimeError(
            f"ToolSandbox checkout mismatch: expected {EXPECTED_COMMIT}, got {actual_commit}"
        )
    if upstream_status:
        raise RuntimeError("The fixed official ToolSandbox checkout is not clean")

    sys.path.insert(0, str(UPSTREAM_DIR))
    random.seed(0)
    from tool_sandbox.common.execution_context import (
        DatabaseNamespace,
        RoleType,
    )
    from tool_sandbox.roles.execution_environment import ExecutionEnvironment
    from tool_sandbox.scenarios import named_scenarios
    from tool_sandbox.tools.setting import set_cellular_service_status
    from tool_sandbox.common.execution_context import ToolBackend

    scenario = named_scenarios(ToolBackend.DEFAULT)[SCENARIO_ID]
    allow_list = list(scenario.starting_context.tool_allow_list or [])
    if set(allow_list) != {TOOL_NAME, "end_conversation"}:
        raise RuntimeError(f"Unexpected official tool allow-list: {allow_list!r}")

    environment = ExecutionEnvironment()
    s0 = initialize_context(scenario, environment)
    s0_snapshot = all_database_rows(s0)
    s0_messages = sandbox_rows(s0)
    initial = {
        "scenario_id": SCENARIO_ID,
        "task_context": [
            row
            for row in s0_messages
            if row["sender"] in (RoleType.SYSTEM, RoleType.USER)
        ],
        "tool_allow_list": allow_list,
        "tool_signature": str(inspect.signature(set_cellular_service_status)),
        "cellular": current_cellular(s0),
        "database_rows": s0_snapshot,
    }

    # M2-A2: mutate, reconstruct from the official starting context, and replay.
    reset_action = run_tool(s0, environment, "reset")
    reset_state = all_database_rows(s0)
    reset_context = initialize_context(scenario, environment)
    reset_before_replay = all_database_rows(reset_context)
    replay_action = run_tool(reset_context, environment, "reset")
    reset_replay_state = all_database_rows(reset_context)
    reset_ok = (
        reset_before_replay == s0_snapshot
        and reset_action["observation"] == replay_action["observation"]
        and reset_action["tool_trace"] == replay_action["tool_trace"]
        and reset_state == reset_replay_state
    )
    add_final_message(reset_context)
    reset_score = evaluate(scenario, reset_context)

    # M2-A3/A4: two independent branches from S0. B retains the initial state.
    branch_a = initialize_context(scenario, environment)
    branch_b = initialize_context(scenario, environment)
    branch_b_before = all_database_rows(branch_b)
    branch_b_messages_before = sandbox_rows(branch_b)
    branch_a_action = run_tool(branch_a, environment, "A")
    add_final_message(branch_a)
    branch_a_before_b_evaluation = all_database_rows(branch_a)
    score_a_before = evaluate(scenario, branch_a)

    branch_b_after_a = all_database_rows(branch_b)
    branch_b_messages_after_a = sandbox_rows(branch_b)
    score_b = evaluate(scenario, branch_b)
    branch_a_after_b = all_database_rows(branch_a)
    score_a_after = evaluate(scenario, branch_a)

    isolation = {
        "execution_contexts_distinct": branch_a is not branch_b,
        "internal_database_maps_distinct": branch_a._dbs is not branch_b._dbs,
        "database_objects_distinct": all(
            branch_a._dbs[namespace] is not branch_b._dbs[namespace]
            for namespace in DatabaseNamespace
        ),
        "interactive_consoles_distinct": (
            branch_a.interactive_console is not branch_b.interactive_console
        ),
        "B_unchanged_by_A": (
            branch_b_before == branch_b_after_a
            and branch_b_messages_before == branch_b_messages_after_a
        ),
        "A_unchanged_by_B_evaluation": (
            branch_a_before_b_evaluation == branch_a_after_b
        ),
        "A_cellular": current_cellular(branch_a),
        "B_cellular": current_cellular(branch_b),
        "B_tool_trace_empty": not any(
            row["tool_trace"] for row in branch_b_messages_after_a
        ),
    }

    # A separately rebuilt and replayed path must have the same official score.
    replay_a = initialize_context(scenario, environment)
    replay_a_action = run_tool(replay_a, environment, "A-rebuilt")
    add_final_message(replay_a)
    score_replay_a = evaluate(scenario, replay_a)

    return {
        "protocol_version": 1,
        "worker_python": sys.version,
        "worker_executable": sys.executable,
        "official_source": {
            "repository": "https://github.com/apple-aiml-research/ToolSandbox",
            "commit": actual_commit,
            "version": "0.0.1",
            "working_tree_clean": True,
            "scenario_id": SCENARIO_ID,
            "evaluator_source": str(
                Path(inspect.getsourcefile(type(scenario.evaluation))).resolve()
            ),
        },
        "initial_state": initial,
        "m2_a1": {
            "action": branch_a_action,
            "official_tool_executed": branch_a_action["cellular_before"] is True
            and branch_a_action["cellular_after"] is False
            and bool(branch_a_action["tool_trace"]),
            "trajectory": sandbox_rows(branch_a),
            "world_state": all_database_rows(branch_a),
        },
        "m2_a2": {
            "state_changed": reset_action["cellular_before"] is True
            and reset_action["cellular_after"] is False,
            "restored_to_s0": reset_before_replay == s0_snapshot,
            "replayed_action": replay_action,
            "replayed_state": reset_replay_state,
            "same_observation_trace_and_state": reset_ok,
            "replayed_path_score": reset_score,
        },
        "m2_a3": {
            "isolation": isolation,
            "A_trajectory": sandbox_rows(branch_a),
            "B_trajectory": branch_b_messages_after_a,
            "A_world_state": branch_a_after_b,
            "B_world_state": branch_b_after_a,
        },
        "m2_a4": {
            "A_score_before_B": score_a_before,
            "B_score": score_b,
            "A_score_after_B": score_a_after,
            "independent_A_replay_action": replay_a_action,
            "independent_A_replay_score": score_replay_a,
            "A_score_unchanged_after_B": score_a_before == score_a_after,
            "A_replay_score_matches": score_a_before == score_replay_a,
        },
    }


def main() -> int:
    try:
        request = json.load(sys.stdin)
        response = {"ok": True, "result": run_probe(request)}
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        response = {
            "ok": False,
            "error_type": type(error).__name__,
            "error": str(error),
        }
        json.dump(response, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")
        return 1
    json.dump(response, sys.stdout, ensure_ascii=False, allow_nan=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
