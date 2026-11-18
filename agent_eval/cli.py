from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from agent_eval.config import ConfigError, load_config, resolve_api_key
from agent_eval.environments.mini import MiniEnvironmentAdapter
from agent_eval.environments.toolsandbox import ToolSandboxEnvironmentAdapter, ToolSandboxError
from agent_eval.analysis.metrics import Analyzer
from agent_eval.analysis.reader import ReadIssue, RunReader
from agent_eval.analysis.replay import ReplayService
from agent_eval.analysis.report import ReportWriter
from agent_eval.model import ModelAdapter, ModelError
from agent_eval.planning.greedy import GreedyPlanner
from agent_eval.recording import RecordingError, RunRecorder
from agent_eval.workflow import run_workflow


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-eval", description="Run, analyze, and replay Agent evaluation records")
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
    analyze = subparsers.add_parser("analyze", help="analyze saved Run records")
    source = analyze.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id", action="append", help="Run ID to include; repeat to select more than one")
    source.add_argument("--batch-id", help="analyze all Runs referenced by a batch manifest")
    analyze.add_argument("--results-root", type=Path)
    replay = subparsers.add_parser("replay", help="rerun a saved M3/M4 Run configuration")
    replay.add_argument("--source-run-id", required=True)
    replay.add_argument("--results-root", type=Path)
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


def _make_environment(config):
    if config.environment_type == "mini":
        return MiniEnvironmentAdapter()
    if config.environment_type == "toolsandbox":
        return ToolSandboxEnvironmentAdapter(
            scenario_seed=config.scenario_seed,
            api_key_env=config.api_key_env,
            diagnostic_dir=config.results_root / "validation" / "M4" / "worker-logs",
        )
    raise ConfigError(f"unsupported environment type: {config.environment_type}")


def _run_init(config, api_key: str) -> int:
    environment = None
    handle = None
    try:
        environment = _make_environment(config)
        task = environment.load_task(config.task_id)
        tools = environment.tool_specs()
        handle = environment.reset(task, config.seed)
        agent_messages = getattr(environment, "agent_messages", None)
        messages = [
            {"role": "system", "content": "M1/M4 initialization token preflight probe."},
            *(agent_messages(handle) if agent_messages else [{"role": "user", "content": task.task_text}]),
        ]
        if config.environment_type == "mini" and (
            len(tools) != 4
            or tuple(tool.name for tool in tools)
            != ("lookup_contacts", "get_network_status", "enable_network", "send_simulated_message")
        ):
            return _error("Mini environment tool schema is invalid", 3)
        model = _make_model(config, api_key)
        model_info = model.check_connection()
        parallel_tool_calls = getattr(environment, "parallel_tool_calls", None)
        if parallel_tool_calls is None:
            input_tokens = model.count_input_tokens(messages, tools, config.seed)
        else:
            input_tokens = model.count_input_tokens(
                messages,
                tools,
                config.seed,
                parallel_tool_calls=parallel_tool_calls,
            )
        summary: dict[str, Any] = {
            "status": "initialized",
            "model_alias": model_info["alias"],
            "base_url": model_info["base_url"],
            "environment": task.environment_type,
            "task_id": task.task_id,
            "tool_count": len(tools),
            "token_preflight_available": True,
            "probe_input_tokens": input_tokens,
        }
        if task.metadata:
            summary["environment_metadata"] = task.metadata
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    except (ConfigError, ToolSandboxError) as exc:
        if isinstance(exc, ToolSandboxError):
            return _error(f"toolsandbox_{exc.phase}: {exc.error_type}: {exc}", 3)
        return _error(str(exc), 3)
    except ModelError as exc:
        return _error(f"{exc.category}: {exc.safe_message}", 3)
    except Exception as exc:
        return _error(f"initialization failed with {type(exc).__name__}", 3)
    finally:
        if environment is not None:
            shutdown = getattr(environment, "shutdown", None)
            if shutdown:
                shutdown()
            elif handle is not None:
                environment.close(handle)


def _run_task(config, api_key: str, source_run_id: str | None = None) -> int:
    environment = None
    try:
        environment = _make_environment(config)
        task = environment.load_task(config.task_id)
    except (ConfigError, ToolSandboxError) as exc:
        if environment is not None:
            shutdown = getattr(environment, "shutdown", None)
            if shutdown:
                shutdown()
        if isinstance(exc, ToolSandboxError):
            return _error(f"toolsandbox_{exc.phase}: {exc.error_type}: {exc}", 2)
        return _error(str(exc), 2)
    recorder = RunRecorder(config.results_root)
    try:
        metadata_extra = {"source_run_id": source_run_id} if source_run_id else None
        if config.branch_factor is not None:
            search_metadata = {
                "algorithm": config.planner_type,
                "model_alias": config.model_alias,
                "task_instance_id": task.task_instance_id,
                "task_template_id": task.template_id,
                "search_parameters": {
                    "branch_factor": config.branch_factor,
                    "beam_width": config.beam_width,
                    "max_depth": config.max_depth,
                },
                "evaluator_id": "toolsandbox.official" if task.environment_type == "toolsandbox" else "mini.v1",
            }
            metadata_extra = {**(metadata_extra or {}), **search_metadata}
            if task.environment_type == "mini":
                metadata_extra["task_dataset_version"] = "1" if task.task_id.startswith("m3.") else "m1"
        context = recorder.create(config, task, metadata_extra=metadata_extra)
    except RecordingError as exc:
        shutdown = getattr(environment, "shutdown", None)
        if shutdown:
            shutdown()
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
    finally:
        shutdown = getattr(environment, "shutdown", None)
        if shutdown:
            shutdown()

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
    project_root = Path(__file__).resolve().parents[2]
    config_root = Path(__file__).resolve().parents[1]
    results_root = (getattr(args, "results_root", None) or project_root / "results").resolve()
    if args.command == "analyze":
        reader = RunReader()
        run_ids: list[str] = []
        issues: list[ReadIssue] = []
        if args.run_id:
            run_ids = list(dict.fromkeys(args.run_id))
        else:
            if not args.batch_id or Path(args.batch_id).name != args.batch_id:
                return _error("batch ID must be a single directory name", 2)
            run_ids, issues = reader.read_batch(results_root / "batches" / args.batch_id / "manifest.json")
        records = []
        runs_root = (results_root / "runs").resolve()
        for run_id in run_ids:
            if not run_id or Path(run_id).name != run_id:
                issues.append(ReadIssue(run_id, str(runs_root), "invalid_run_id", "Run ID must be a single directory name"))
                continue
            item = reader.read(runs_root / run_id)
            if isinstance(item, ReadIssue):
                issues.append(item)
            else:
                records.append(item)
        if not records:
            for issue in issues:
                print(json.dumps(issue.as_dict(), ensure_ascii=False), file=sys.stderr)
            return _error("no valid Run records were selected", 3)
        selected, exclusions = Analyzer().select([*records, *issues])
        tables = Analyzer().summarize(selected, exclusions)
        output = ReportWriter(results_root).write(tables, selected)
        print(json.dumps({"analysis_dir": str(output), "input_run_ids": tables.input_run_ids, "excluded_count": len(tables.exclusions)}, ensure_ascii=False))
        return 0
    if args.command == "replay":
        service = ReplayService(results_root, config_root)
        try:
            api_key_config = service.source(args.source_run_id)[1]
            api_key = resolve_api_key(api_key_config)
            return service.replay(args.source_run_id, lambda config, source_id: _run_task(config, api_key, source_id))
        except ConfigError as exc:
            return _error(str(exc), 2)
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
