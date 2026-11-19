"""Line-oriented JSON worker for the pinned ToolSandbox M4 scenario."""

from __future__ import annotations

import ast
import copy
import inspect
import json
import random
import re
import subprocess
import sys
import traceback
from contextlib import redirect_stdout
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALIDATION_DIR = PROJECT_ROOT / "results" / "validation" / "M2-DEV-01"
UPSTREAM_DIR = VALIDATION_DIR / "vendor" / "ToolSandbox"
EXPECTED_COMMIT = "c8571d7854316d2e1c5f288e59fe1e34e53f6dd1"
PROTOCOL_VERSION = 1
SUBSET_CONFIG = PROJECT_ROOT / "src" / "configs" / "exp02-toolsandbox-subset.yaml"
RAPID_API_TOOL_NAMES = {
    "search_lat_lon",
    "search_location_around_lat_lon",
    "search_weather_around_lat_lon",
    "search_stock",
    "convert_currency",
}


def load_supported_scenarios(subset_config: str | None = None) -> tuple[int, set[str], str]:
    import yaml

    if subset_config is None:
        config_path = SUBSET_CONFIG
        subset_name = "EXP-02-official-subset-v1"
    else:
        relative_path = Path(subset_config)
        if (
            relative_path.is_absolute()
            or ".." in relative_path.parts
            or not relative_path.parts
            or relative_path.parts[0] != "configs"
            or relative_path.suffix.lower() not in {".yaml", ".yml"}
        ):
            raise ValueError("subset configuration must be a YAML file under src/configs")
        config_path = (PROJECT_ROOT / "src" / relative_path).resolve()
        if config_path.parent != (PROJECT_ROOT / "src" / "configs").resolve():
            raise ValueError("subset configuration must be directly under src/configs")
        subset_name = config_path.stem

    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != 1
        or not isinstance(document.get("source"), dict)
        or document["source"].get("commit") != EXPECTED_COMMIT
        or type(document.get("scenario_seed")) is not int
        or not isinstance(document.get("scenarios"), list)
    ):
        raise RuntimeError("frozen ToolSandbox subset configuration is invalid")
    scenario_ids = {
        item["id"]
        for item in document["scenarios"]
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
    }
    if len(scenario_ids) != len(document["scenarios"]) or not scenario_ids:
        raise RuntimeError("frozen ToolSandbox subset has invalid or duplicate scenario IDs")
    name = document.get("name", subset_name)
    if not isinstance(name, str) or not name:
        raise RuntimeError("frozen ToolSandbox subset has an invalid name")
    return document["scenario_seed"], scenario_ids, name


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if hasattr(value, "to_dicts"):
        return json_safe(value.to_dicts())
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


class ToolSandboxRuntime:
    def __init__(self) -> None:
        actual_commit = git_output("rev-parse", "HEAD")
        if actual_commit != EXPECTED_COMMIT:
            raise RuntimeError("ToolSandbox checkout does not match the pinned commit")
        if git_output("status", "--porcelain"):
            raise RuntimeError("ToolSandbox checkout must remain clean")
        if sys.version_info[:2] != (3, 11):
            raise RuntimeError("ToolSandbox worker requires Python 3.11")
        if not UPSTREAM_DIR.is_dir():
            raise RuntimeError("pinned ToolSandbox checkout is missing")

        sys.path.insert(0, str(UPSTREAM_DIR))
        self.actual_commit = actual_commit
        self._scenario = None
        self._scenario_id: str | None = None
        self._environment = None
        self._contexts: dict[str, Any] = {}
        self._call_id_aliases: dict[str, dict[str, str]] = {}
        self._call_sequence = 0
        self._agent_tools: dict[str, Any] = {}
        self._openai_tools: list[dict[str, Any]] = []
        self._tool_allow_list_order: list[str] = []
        self._scenario_seed: int | None = None
        self._scenario_metadata: dict[str, Any] = {}
        self._tool_execution_invoked = False

    def _imports(self) -> None:
        from tool_sandbox.common.execution_context import (
            DatabaseNamespace,
            RoleType,
            ScenarioCategories,
            ToolBackend,
            set_current_context,
        )
        from tool_sandbox.common.message_conversion import (
            Message,
            openai_tool_call_to_python_code,
            to_openai_messages,
        )
        from tool_sandbox.common.tool_conversion import convert_to_openai_tools
        from tool_sandbox.roles.base_role import BaseRole
        from tool_sandbox.roles.execution_environment import ExecutionEnvironment
        from tool_sandbox.roles.openai_api_agent import OpenAIAPIAgent
        from tool_sandbox.scenarios import named_scenarios

        self.DatabaseNamespace = DatabaseNamespace
        self.RoleType = RoleType
        self.ScenarioCategories = ScenarioCategories
        self.ToolBackend = ToolBackend
        self.set_current_context = set_current_context
        self.Message = Message
        self.openai_tool_call_to_python_code = openai_tool_call_to_python_code
        self.to_openai_messages = to_openai_messages
        self.convert_to_openai_tools = convert_to_openai_tools
        self.BaseRole = BaseRole
        self.ExecutionEnvironment = ExecutionEnvironment
        self.OpenAIAPIAgent = OpenAIAPIAgent
        self.named_scenarios = named_scenarios

    def _new_context(self) -> Any:
        assert self._scenario is not None and self._environment is not None
        context = copy.deepcopy(self._scenario.starting_context)
        self.set_current_context(context)
        sandbox = context.get_database(
            self.DatabaseNamespace.SANDBOX,
            get_all_history_snapshots=True,
            drop_sandbox_message_index=False,
        )
        rows = sandbox.to_dicts()
        max_index = context.max_sandbox_message_index
        for message_index in range(max_index + 1):
            row = next(
                (item for item in rows if item["sandbox_message_index"] == message_index),
                None,
            )
            if (
                row is not None
                and row["sender"] == self.RoleType.SYSTEM
                and row["recipient"] == self.RoleType.EXECUTION_ENVIRONMENT
            ):
                self._environment.respond(ending_index=message_index)
        return context

    def _agent_messages(self, context: Any, branch_id: str | None = None) -> list[dict[str, Any]]:
        self.set_current_context(context)
        messages = self.OpenAIAPIAgent.filter_messages(self.BaseRole.get_messages())
        openai_messages, _ = self.to_openai_messages(messages)
        aliases = self._call_id_aliases.get(branch_id, {}) if branch_id else {}
        for message in openai_messages:
            if message.get("role") == "tool" and isinstance(message.get("tool_call_id"), str):
                message["tool_call_id"] = aliases.get(message["tool_call_id"], message["tool_call_id"])
            for call in message.get("tool_calls", []):
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    call["id"] = aliases.get(call["id"], call["id"])
        return json_safe(openai_messages)

    def _agent_tools_for_context(self, context: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        self.set_current_context(context)
        tools = self.OpenAIAPIAgent.get_available_tools()
        openai_tools = self.convert_to_openai_tools(tools)
        return tools, json_safe(openai_tools)

    def load(self, request: dict[str, Any]) -> dict[str, Any]:
        self._imports()
        if request.get("expected_commit") != EXPECTED_COMMIT:
            raise ValueError("request pinned commit does not match this worker")
        if request.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError("unsupported worker protocol version")
        scenario_id = request.get("scenario_id")
        scenario_seed = request.get("scenario_seed")
        frozen_seed, supported_scenarios, subset_name = load_supported_scenarios(request.get("subset_config"))
        if scenario_id not in supported_scenarios:
            raise ValueError("scenario is outside the frozen M4 subset")
        if type(scenario_seed) is not int or scenario_seed != frozen_seed:
            raise ValueError("scenario seed differs from the frozen subset")

        random.seed(scenario_seed)
        scenarios = self.named_scenarios(self.ToolBackend.DEFAULT)
        if scenario_id not in scenarios:
            raise RuntimeError("the pinned ToolSandbox version does not contain the frozen scenario")
        self._scenario = scenarios[scenario_id]
        self._scenario_id = scenario_id
        self._environment = self.ExecutionEnvironment()
        self._scenario_seed = scenario_seed
        self._tool_allow_list_order = list(self._scenario.starting_context.tool_allow_list or [])
        categories = set(self._scenario.categories)
        if (
            self.ScenarioCategories.SINGLE_USER_TURN not in categories
            or self.ScenarioCategories.MULTIPLE_USER_TURN in categories
        ):
            raise ValueError("frozen pilot supports only official single-user-turn scenarios")
        if set(self._tool_allow_list_order) & RAPID_API_TOOL_NAMES:
            raise ValueError("frozen pilot excludes scenarios with RapidAPI-backed tools")

        context = self._new_context()
        self._agent_tools, self._openai_tools = self._agent_tools_for_context(context)
        if not self._agent_tools:
            raise RuntimeError("the official scenario exposes no Agent tools")
        from tool_sandbox.common.evaluation import Evaluation

        evaluator_source = Path(inspect.getsourcefile(Evaluation)).resolve().relative_to(UPSTREAM_DIR).as_posix()
        version_path = UPSTREAM_DIR / "tool_sandbox.egg-info" / "PKG-INFO"
        version = "unknown"
        if version_path.is_file():
            for line in version_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("Version:"):
                    version = line.partition(":")[2].strip()
                    break

        messages = self._agent_messages(context)
        user_messages = [item["content"] for item in messages if item.get("role") == "user" and isinstance(item.get("content"), str)]
        if not user_messages:
            raise RuntimeError("the official Agent-visible context contains no user task")
        self._scenario_metadata = {
            "environment": "toolsandbox",
            "upstream_repository": "https://github.com/apple-aiml-research/ToolSandbox",
            "upstream_commit": self.actual_commit,
            "upstream_version": version,
            "scenario_id": scenario_id,
            "scenario_seed": scenario_seed,
            "scenario_subset": subset_name,
            "scenario_categories": sorted(str(category) for category in categories),
            "tool_allow_list_order": self._tool_allow_list_order,
            "agent_tool_names": list(self._agent_tools),
            "worker_protocol_version": PROTOCOL_VERSION,
            "worker_python": sys.version.split()[0],
            "evaluator_source": evaluator_source,
        }
        return {
            "metadata": self._scenario_metadata,
            "task_text": user_messages[-1],
            "task_version": version,
            "task_instance_id": scenario_id,
            "template_id": "toolsandbox.official_scenario",
            "agent_messages": messages,
            "tools": self._openai_tools,
        }

    def reset(self, request: dict[str, Any]) -> dict[str, Any]:
        branch_id = request.get("branch_id")
        if not isinstance(branch_id, str) or not branch_id or branch_id in self._contexts:
            raise ValueError("reset requires a new non-empty branch_id")
        if request.get("scenario_seed") != self._scenario_seed:
            raise ValueError("reset scenario seed differs from the frozen load seed")
        context = self._new_context()
        self._contexts[branch_id] = context
        self._call_id_aliases[branch_id] = {}
        return self.snapshot({"branch_id": branch_id})

    def fork(self, request: dict[str, Any]) -> dict[str, Any]:
        parent_id = request.get("parent_branch_id")
        branch_id = request.get("branch_id")
        if parent_id not in self._contexts:
            raise ValueError("fork parent branch does not exist")
        if not isinstance(branch_id, str) or not branch_id or branch_id in self._contexts:
            raise ValueError("fork requires a new non-empty branch_id")
        self._contexts[branch_id] = copy.deepcopy(self._contexts[parent_id])
        self._call_id_aliases[branch_id] = copy.deepcopy(self._call_id_aliases[parent_id])
        return self.snapshot({"branch_id": branch_id})

    def _state_summary(self, context: Any) -> dict[str, Any]:
        self.set_current_context(context)
        setting = context.get_database(self.DatabaseNamespace.SETTING)
        sandbox = context.get_database(
            self.DatabaseNamespace.SANDBOX,
            get_all_history_snapshots=True,
            drop_sandbox_message_index=False,
        )
        return {
            "cellular": bool(setting["cellular"][0]),
            "sandbox_message_count": len(sandbox),
        }

    def snapshot(self, request: dict[str, Any]) -> dict[str, Any]:
        branch_id = request.get("branch_id")
        if branch_id not in self._contexts:
            raise ValueError("snapshot branch does not exist")
        context = self._contexts[branch_id]
        return {
            "branch_id": branch_id,
            "scenario_id": self._scenario_id,
            "scenario_seed": self._scenario_seed,
            "agent_messages": self._agent_messages(context, branch_id),
            "state_summary": self._state_summary(context),
        }

    @staticmethod
    def _validate_schema(value: Any, schema: dict[str, Any], path: str = "arguments") -> None:
        expected_type = schema.get("type")
        type_checks = {
            "object": lambda item: isinstance(item, dict),
            "array": lambda item: isinstance(item, list),
            "string": lambda item: isinstance(item, str),
            "boolean": lambda item: type(item) is bool,
            "integer": lambda item: type(item) is int,
            "number": lambda item: isinstance(item, (int, float)) and type(item) is not bool,
        }
        if expected_type in type_checks and not type_checks[expected_type](value):
            raise ValueError(f"{path} must be {expected_type}")
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError(f"{path} is outside the official enum")
        if expected_type == "object":
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            if not isinstance(properties, dict) or not isinstance(required, list):
                raise ValueError("official tool schema has an unsupported object contract")
            missing = set(required) - value.keys()
            if missing:
                raise ValueError(f"{path} is missing a required field")
            if value.keys() - properties.keys():
                raise ValueError(f"{path} contains an unsupported field")
            for key, item in value.items():
                if key in properties:
                    ToolSandboxRuntime._validate_schema(item, properties[key], f"{path}.{key}")
        if expected_type == "array" and isinstance(schema.get("items"), dict):
            for index, item in enumerate(value):
                ToolSandboxRuntime._validate_schema(item, schema["items"], f"{path}[{index}]")

    @staticmethod
    def _safe_tool_expression(
        code: str,
        allowed_name: str,
        call_id: str,
        arguments: dict[str, Any],
    ) -> None:
        module = ast.parse(code, mode="exec")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", call_id):
            raise ValueError("tool_call_id is not a safe Python identifier for the official converter")
        if len(module.body) != 3 or not all(isinstance(item, ast.Assign) for item in module.body[:2]):
            raise RuntimeError("official tool conversion produced an invalid execution expression")
        first, second, third = module.body
        first_target = first.targets[0] if len(first.targets) == 1 else None
        second_target = second.targets[0] if len(second.targets) == 1 else None
        if not isinstance(first_target, ast.Name) or first_target.id != f"{call_id}_parameters":
            raise RuntimeError("official tool conversion produced an invalid parameter binding")
        try:
            converted_arguments = ast.literal_eval(first.value)
        except (ValueError, TypeError, SyntaxError) as exc:
            raise RuntimeError("official tool conversion produced non-literal parameters") from exc
        if converted_arguments != arguments:
            raise RuntimeError("official tool conversion changed the validated JSON parameters")
        if not isinstance(second_target, ast.Name) or second_target.id != f"{call_id}_response":
            raise RuntimeError("official tool conversion produced an invalid response binding")
        call = second.value
        if (
            not isinstance(call, ast.Call)
            or not isinstance(call.func, ast.Name)
            or call.func.id != allowed_name
            or call.args
            or len(call.keywords) != 1
            or call.keywords[0].arg is not None
            or not isinstance(call.keywords[0].value, ast.Name)
            or call.keywords[0].value.id != f"{call_id}_parameters"
        ):
            raise RuntimeError("official tool conversion produced a non-allow-listed function")
        if not isinstance(third, ast.Expr) or not isinstance(third.value, ast.Call):
            raise RuntimeError("official tool conversion produced an invalid return expression")
        print_call = third.value
        if (
            not isinstance(print_call.func, ast.Name)
            or print_call.func.id != "print"
            or print_call.keywords
            or len(print_call.args) != 1
            or not isinstance(print_call.args[0], ast.Call)
            or not isinstance(print_call.args[0].func, ast.Name)
            or print_call.args[0].func.id != "repr"
            or print_call.args[0].keywords
            or len(print_call.args[0].args) != 1
            or not isinstance(print_call.args[0].args[0], ast.Name)
            or print_call.args[0].args[0].id != f"{call_id}_response"
        ):
            raise RuntimeError("official tool conversion produced an invalid output expression")

    def execute(self, request: dict[str, Any]) -> dict[str, Any]:
        self._tool_execution_invoked = False
        branch_id = request.get("branch_id")
        if branch_id not in self._contexts:
            raise ValueError("tool execution branch does not exist")
        name = request.get("name")
        call_id = request.get("tool_call_id")
        arguments = request.get("arguments")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("tool_call_id must be a non-empty string")
        if not isinstance(name, str) or name not in self._agent_tools:
            raise ValueError("tool is not in the official Agent allow-list")
        if not isinstance(arguments, dict) or any(not isinstance(key, str) for key in arguments):
            raise ValueError("tool arguments must be a JSON object")

        spec = next(
            item["function"]
            for item in self._openai_tools
            if item.get("function", {}).get("name") == name
        )
        self._validate_schema(arguments, spec.get("parameters", {}))
        context = self._contexts[branch_id]
        self.set_current_context(context)
        execution_name = context.get_execution_facing_tool_name(name)
        safe_call_id = call_id
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", call_id):
            self._call_sequence += 1
            safe_call_id = f"m4_call_{branch_id}_{self._call_sequence:06d}"
            self._call_id_aliases[branch_id][safe_call_id] = call_id
        tool_call = SimpleNamespace(
            id=safe_call_id,
            type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False)),
        )
        code = self.openai_tool_call_to_python_code(
            tool_call,
            available_tool_names=set(self._agent_tools),
            execution_facing_tool_name=execution_name,
        )
        self._safe_tool_expression(code, execution_name, safe_call_id, arguments)
        self._environment.add_messages(
            [
                self.Message(
                    sender=self.RoleType.AGENT,
                    recipient=self.RoleType.EXECUTION_ENVIRONMENT,
                    content=code,
                    openai_tool_call_id=safe_call_id,
                    openai_function_name=name,
                )
            ]
        )
        self._tool_execution_invoked = True
        self._environment.respond()
        self.set_current_context(context)
        sandbox = context.get_database(
            self.DatabaseNamespace.SANDBOX,
            get_all_history_snapshots=True,
            drop_sandbox_message_index=False,
        )
        response = next(
            (
                row
                for row in reversed(sandbox.to_dicts())
                if row["sender"] == self.RoleType.EXECUTION_ENVIRONMENT
                and row["recipient"] == self.RoleType.AGENT
                and row["openai_tool_call_id"] == safe_call_id
            ),
            None,
        )
        if response is None:
            raise RuntimeError("official ToolSandbox produced no observation for the tool_call_id")
        observation = {
            "content": response["content"],
            "tool_trace": json_safe(response["tool_trace"]),
            "tool_call_exception": response["tool_call_exception"],
        }
        return {
            "branch_id": branch_id,
            "tool_call_id": call_id,
            "tool_name": name,
            "arguments": arguments,
            "executed_code": code,
            "observation": json_safe(observation),
            "agent_messages": self._agent_messages(context, branch_id),
            "state_summary": self._state_summary(context),
        }

    def finish(self, request: dict[str, Any]) -> dict[str, Any]:
        branch_id = request.get("branch_id")
        content = request.get("content")
        if branch_id not in self._contexts or not isinstance(content, str):
            raise ValueError("finish requires an active branch and text response")
        self.set_current_context(self._contexts[branch_id])
        self.BaseRole.add_messages(
            [
                self.Message(
                    sender=self.RoleType.AGENT,
                    recipient=self.RoleType.USER,
                    content=content,
                )
            ]
        )
        return self.snapshot({"branch_id": branch_id})

    def evaluate(self, request: dict[str, Any]) -> dict[str, Any]:
        branch_id = request.get("branch_id")
        if branch_id not in self._contexts:
            raise ValueError("evaluation branch does not exist")
        assert self._scenario is not None
        context = self._contexts[branch_id]
        self.set_current_context(context)
        result = self._scenario.evaluation.evaluate(
            execution_context=context,
            max_turn_count=self._scenario.max_messages,
        )
        return {
            "evaluator": "scenario.evaluation.evaluate",
            "upstream_commit": self.actual_commit,
            "scenario_id": self._scenario_id,
            "branch_id": branch_id,
            "milestone_mapping": json_safe(result.milestone_mapping),
            "minefield_mapping": json_safe(result.minefield_mapping),
            "milestone_similarity": result.milestone_similarity,
            "minefield_similarity": result.minefield_similarity,
            "similarity": result.similarity,
            "turn_count": result.turn_count,
        }

    def close_branch(self, request: dict[str, Any]) -> dict[str, Any]:
        branch_id = request.get("branch_id")
        if branch_id not in self._contexts:
            raise ValueError("close branch does not exist")
        del self._contexts[branch_id]
        self._call_id_aliases.pop(branch_id, None)
        return {"branch_id": branch_id, "closed": True}

    def dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        command = request.get("command")
        if command == "hello":
            if request.get("expected_commit") != EXPECTED_COMMIT or request.get("protocol_version") != PROTOCOL_VERSION:
                raise ValueError("worker hello contract does not match the pinned version")
            return {
                "worker_python": sys.version.split()[0],
                "worker_executable": sys.executable,
                "upstream_commit": self.actual_commit,
                "working_tree_clean": not bool(git_output("status", "--porcelain")),
                "protocol_version": PROTOCOL_VERSION,
            }
        if command == "load":
            return self.load(request)
        if command == "reset":
            return self.reset(request)
        if command == "fork":
            return self.fork(request)
        if command == "snapshot":
            return self.snapshot(request)
        if command == "execute":
            return self.execute(request)
        if command == "finish":
            return self.finish(request)
        if command == "evaluate":
            return self.evaluate(request)
        if command == "close_branch":
            return self.close_branch(request)
        if command == "close":
            return {"closed": True}
        raise ValueError("unsupported worker command")


def main() -> int:
    protocol_out = sys.stdout
    protocol_out.reconfigure(encoding="utf-8")
    runtime: ToolSandboxRuntime | None = None
    for line in sys.stdin:
        request: Any = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("worker request must be a JSON object")
            command = request.get("command")
            with redirect_stdout(sys.stderr):
                if runtime is None:
                    runtime = ToolSandboxRuntime()
                result = runtime.dispatch(request)
            response = {"request_id": request.get("request_id"), "ok": True, "result": result}
            close = command == "close"
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            response = {
                "request_id": request.get("request_id") if isinstance(request, dict) else None,
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            if isinstance(request, dict) and request.get("command") == "execute" and runtime is not None:
                response["tool_execution_invoked"] = runtime._tool_execution_invoked
            close = False
        protocol_out.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n")
        protocol_out.flush()
        if close:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
