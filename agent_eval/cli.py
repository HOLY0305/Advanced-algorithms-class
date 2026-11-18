from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from agent_eval.config import ConfigError, load_config, resolve_api_key
from agent_eval.environments.mini import MiniEnvironmentAdapter
from agent_eval.model import ModelAdapter, ModelError
from agent_eval.planning.greedy import GreedyPlanner
from agent_eval.recording import RecordingError, RunRecorder
from agent_eval.workflow import run_workflow


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-eval", description="Run the Mini Agent evaluation")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("init", "run"):
        child = subparsers.add_parser(command)
        child.add_argument("--config", required=True, type=Path)
        if command == "run":
            child.add_argument("--task-id")
            child.add_argument("--seed", type=int)
            child.add_argument("--results-root")
            child.add_argument("--max-total-tokens", type=int)
            child.add_argument("--max-llm-requests", type=int)
            child.add_argument("--max-tool-executions", type=int)
            child.add_argument("--max-steps", type=int)
            child.add_argument("--max-depth", type=int)
    return parser


def _error(message: str, code: int) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def _load(args: argparse.Namespace):
    overrides = None
    if args.command == "run":
        overrides = {
            "task_id": args.task_id,
            "seed": args.seed,
            "results_root": args.results_root,
            "max_total_tokens": args.max_total_tokens,
            "max_llm_requests": args.max_llm_requests,
            "max_tool_executions": args.max_tool_executions,
            "max_steps": args.max_steps,
            "max_depth": args.max_depth,
        }
    return load_config(args.config, overrides)


def _make_model(config, api_key: str) -> ModelAdapter:
    return ModelAdapter(
        config.base_url,
        config.model_alias,
        api_key,
        config.timeout_seconds,
        config.temperature,
    )


def _run_init(config, api_key: str) -> int:
    try:
        environment = MiniEnvironmentAdapter()
        task = environment.load_task(config.task_id)
    except ConfigError as exc:
        return _error(str(exc), 3)
    tools = environment.tool_specs()
    if len(tools) != 4 or tuple(tool.name for tool in tools) != (
        "lookup_contacts",
        "get_network_status",
        "enable_network",
        "send_simulated_message",
    ):
        return _error("Mini environment tool schema is invalid", 3)

    model = _make_model(config, api_key)
    try:
        model_info = model.check_connection()
    except ModelError as exc:
        return _error(f"{exc.category}: {exc.safe_message}", 3)
    messages = [
        {"role": "system", "content": "M1 initialization token preflight probe."},
        {"role": "user", "content": task.task_text},
    ]
    try:
        input_tokens = model.count_input_tokens(messages, tools, config.seed)
    except ModelError as exc:
        return _error(f"{exc.category}: {exc.safe_message}", 3)
    print(
        json.dumps(
            {
                "status": "initialized",
                "model_alias": model_info["alias"],
                "base_url": model_info["base_url"],
                "environment": task.environment_type,
                "task_id": task.task_id,
                "tool_count": len(tools),
                "token_preflight_available": True,
                "probe_input_tokens": input_tokens,
            },
            ensure_ascii=False,
        )
    )
    return 0


def _run_task(config, api_key: str) -> int:
    try:
        environment = MiniEnvironmentAdapter()
        task = environment.load_task(config.task_id)
    except ConfigError as exc:
        return _error(str(exc), 2)
    recorder = RunRecorder(config.results_root)
    try:
        metadata_extra = None
        if config.branch_factor is not None:
            metadata_extra = {
                "algorithm": config.planner_type,
                "model_alias": config.model_alias,
                "task_instance_id": task.task_instance_id,
                "task_template_id": task.template_id,
                "task_dataset_version": "1" if task.task_id.startswith("m3.") else "m1",
                "search_parameters": {
                    "branch_factor": config.branch_factor,
                    "beam_width": config.beam_width,
                    "max_depth": config.max_depth,
                },
                "evaluator_id": "mini.v1",
            }
        context = recorder.create(config, task, metadata_extra=metadata_extra)
    except RecordingError as exc:
        return _error(str(exc), 5)

    model = _make_model(config, api_key)
    planner = GreedyPlanner(model)
    try:
        result = run_workflow(config, context.run_id, task, environment, planner, recorder)
    except RecordingError as exc:
        return _error(f"Run {context.run_id} persistence failed: {exc}", 5)
    except Exception as exc:
        # Keep the failure visible and never emit raw exception text that could contain request data.
        return _error(f"Run {context.run_id} stopped by an unexpected {type(exc).__name__}; partial files remain at {context.run_dir}", 4)

    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "run_dir": str(context.run_dir),
                "execution_status": result.execution_status,
                "termination_reason": result.termination_reason,
                "task_success": result.task_success,
                "native_score": result.native_score,
            },
            ensure_ascii=False,
        )
    )
    if result.execution_status == "error":
        return 4
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        config = _load(args)
        api_key = resolve_api_key(config)
    except ConfigError as exc:
        return _error(str(exc), 2)
    if args.command == "init":
        return _run_init(config, api_key)
    return _run_task(config, api_key)


if __name__ == "__main__":
    raise SystemExit(main())
