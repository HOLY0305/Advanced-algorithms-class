from __future__ import annotations

import copy
import json
import os
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from agent_eval.schemas import EvaluationResult, TaskSpec, ToolAction, ToolObservation, ToolSpec


PROJECT_ROOT = Path(__file__).resolve().parents[3]
VALIDATION_DIR = PROJECT_ROOT / "results" / "validation" / "M2-DEV-01"
UPSTREAM_DIR = VALIDATION_DIR / "vendor" / "ToolSandbox"
WORKER_PYTHON = VALIDATION_DIR / "toolsandbox-venv" / "Scripts" / "python.exe"
WORKER_SCRIPT = PROJECT_ROOT / "src" / "probes" / "toolsandbox_runtime_worker.py"
UPSTREAM_COMMIT = "c8571d7854316d2e1c5f288e59fe1e34e53f6dd1"
SCENARIO_ID = "send_message_with_contact_content_cellular_off"
SUBSET_CONFIG = PROJECT_ROOT / "src" / "configs" / "exp02-toolsandbox-subset.yaml"
PROTOCOL_VERSION = 1


def _load_supported_scenarios(path: Path = SUBSET_CONFIG) -> dict[str, dict[str, Any]]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(f"could not read the frozen ToolSandbox subset: {path}") from exc
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise RuntimeError("the frozen ToolSandbox subset has an unsupported schema")
    source = document.get("source")
    scenarios = document.get("scenarios")
    if not isinstance(source, dict) or source.get("commit") != UPSTREAM_COMMIT:
        raise RuntimeError("the frozen ToolSandbox subset does not match the pinned source")
    if document.get("scenario_seed") != 0 or not isinstance(scenarios, list) or not scenarios:
        raise RuntimeError("the frozen ToolSandbox subset is incomplete")
    supported: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        if not isinstance(scenario, dict) or not isinstance(scenario.get("id"), str):
            raise RuntimeError("the frozen ToolSandbox subset contains an invalid scenario")
        scenario_id = scenario["id"]
        if not scenario_id or scenario_id in supported:
            raise RuntimeError("the frozen ToolSandbox subset contains a duplicate scenario")
        supported[scenario_id] = scenario
    return supported


SUPPORTED_SCENARIOS = _load_supported_scenarios()


class ToolSandboxError(RuntimeError):
    def __init__(
        self,
        phase: str,
        message: str,
        *,
        error_type: str = "ToolSandboxError",
        tool_execution_invoked: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.phase = phase
        self.error_type = error_type
        self.tool_execution_invoked = tool_execution_invoked


@dataclass(frozen=True)
class ToolSandboxHandle:
    branch_id: str


class ToolSandboxEnvironmentAdapter:
    """M4 adapter using the fixed Python 3.11 ToolSandbox worker process."""

    def __init__(
        self,
        scenario_seed: int = 0,
        *,
        api_key_env: str | None = None,
        subset_config: str | Path | None = None,
        diagnostic_dir: str | Path | None = None,
        worker_python: str | Path = WORKER_PYTHON,
        worker_script: str | Path = WORKER_SCRIPT,
        upstream_dir: str | Path = UPSTREAM_DIR,
    ) -> None:
        if type(scenario_seed) is not int or scenario_seed != 0:
            raise ValueError("the frozen ToolSandbox scenario seed must be 0")
        self.scenario_seed = scenario_seed
        self.api_key_env = api_key_env
        self.subset_config_value = str(subset_config) if subset_config is not None else None
        self.subset_config_path = (
            PROJECT_ROOT / "src" / self.subset_config_value
            if self.subset_config_value is not None
            else SUBSET_CONFIG
        )
        self.supported_scenarios = (
            _load_supported_scenarios(self.subset_config_path)
            if self.subset_config_value is not None
            else SUPPORTED_SCENARIOS
        )
        self.worker_python = Path(worker_python)
        self.worker_script = Path(worker_script)
        self.upstream_dir = Path(upstream_dir)
        self.diagnostic_dir = (
            Path(diagnostic_dir)
            if diagnostic_dir is not None
            else PROJECT_ROOT / "results" / "validation" / "M4" / "worker-logs"
        )
        self._process: subprocess.Popen[str] | None = None
        self._stderr_path: Path | None = None
        self._request_sequence = 0
        self._branch_sequence = 0
        self._scenario_id: str | None = None
        self._handles: set[str] = set()
        self._visible_messages: dict[str, list[dict[str, Any]]] = {}
        self._tool_specs: tuple[ToolSpec, ...] = ()
        self._tool_schemas: dict[str, dict[str, Any]] = {}
        self.metadata: dict[str, Any] = {}
        self._loaded = False
        self.parallel_tool_calls = False

    @property
    def diagnostic_path(self) -> Path | None:
        return self._stderr_path

    def _start_worker(self) -> None:
        if self._process is not None:
            if self._process.poll() is None:
                return
            raise ToolSandboxError("worker_start", "ToolSandbox worker exited unexpectedly")
        for path in (self.worker_python, self.worker_script, self.upstream_dir / ".git"):
            if not path.exists():
                raise ToolSandboxError("worker_start", f"required ToolSandbox path is missing: {path}")
        self.diagnostic_dir.mkdir(parents=True, exist_ok=True)
        self._stderr_path = self.diagnostic_dir / f"worker-{uuid.uuid4().hex}.stderr.log"
        environment = os.environ.copy()
        if self.api_key_env:
            environment.pop(self.api_key_env, None)
        environment.pop("RAPID_API_KEY", None)
        try:
            with self._stderr_path.open("ab") as stderr_stream:
                self._process = subprocess.Popen(
                    [str(self.worker_python), str(self.worker_script)],
                    cwd=self.upstream_dir,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=stderr_stream,
                    text=True,
                    encoding="utf-8",
                    env=environment,
                )
        except OSError as exc:
            self._process = None
            raise ToolSandboxError("worker_start", "could not start the isolated ToolSandbox worker", error_type=type(exc).__name__) from exc
        hello = self._rpc(
            "hello",
            expected_commit=UPSTREAM_COMMIT,
            protocol_version=PROTOCOL_VERSION,
        )
        if (
            hello.get("upstream_commit") != UPSTREAM_COMMIT
            or hello.get("protocol_version") != PROTOCOL_VERSION
            or not str(hello.get("worker_python", "")).startswith("3.11.")
            or not hello.get("working_tree_clean")
        ):
            self.shutdown()
            raise ToolSandboxError("worker_hello", "isolated worker version or source verification failed")

    def _rpc(self, command: str, **payload: Any) -> dict[str, Any]:
        if self._process is None or self._process.poll() is not None:
            raise ToolSandboxError(command, "ToolSandbox worker is not running")
        assert self._process.stdin is not None and self._process.stdout is not None
        self._request_sequence += 1
        request_id = f"m4-{self._request_sequence:06d}"
        request = {"request_id": request_id, "command": command, **payload}
        try:
            self._process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            self._process.stdin.flush()
            line = self._process.stdout.readline()
        except (BrokenPipeError, OSError) as exc:
            raise ToolSandboxError(command, "ToolSandbox worker communication failed", error_type=type(exc).__name__) from exc
        if not line:
            raise ToolSandboxError(command, "ToolSandbox worker closed its protocol stream")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ToolSandboxError(command, "ToolSandbox worker returned invalid protocol JSON") from exc
        if not isinstance(response, dict) or response.get("request_id") != request_id:
            raise ToolSandboxError(command, "ToolSandbox worker response ID does not match the request")
        if response.get("ok") is not True:
            raise ToolSandboxError(
                command,
                str(response.get("error", "ToolSandbox worker rejected the request")),
                error_type=str(response.get("error_type", "WorkerError")),
                tool_execution_invoked=(
                    response.get("tool_execution_invoked")
                    if type(response.get("tool_execution_invoked")) is bool
                    else None
                ),
            )
        result = response.get("result")
        if not isinstance(result, dict):
            raise ToolSandboxError(command, "ToolSandbox worker returned an invalid result object")
        return result

    @staticmethod
    def _tool_spec(item: dict[str, Any]) -> ToolSpec:
        function = item.get("function")
        if not isinstance(function, dict):
            raise ToolSandboxError("load", "official ToolSandbox tool schema is invalid")
        name = function.get("name")
        description = function.get("description", "")
        parameters = function.get("parameters")
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(description, str)
            or not isinstance(parameters, dict)
        ):
            raise ToolSandboxError("load", "official ToolSandbox tool schema is incomplete")
        return ToolSpec(name=name, description=description, parameters=parameters)

    def load_task(self, task_id: str) -> TaskSpec:
        if self._loaded:
            raise ToolSandboxError("load", "a ToolSandbox adapter instance loads one task per Run")
        if task_id not in self.supported_scenarios:
            raise ValueError(f"unsupported ToolSandbox scenario: {task_id}")
        self._start_worker()
        result = self._rpc(
            "load",
            expected_commit=UPSTREAM_COMMIT,
            protocol_version=PROTOCOL_VERSION,
            scenario_id=task_id,
            scenario_seed=self.scenario_seed,
            subset_config=self.subset_config_value,
        )
        tools = result.get("tools")
        agent_messages = result.get("agent_messages")
        metadata = result.get("metadata")
        if not isinstance(tools, list) or not isinstance(agent_messages, list) or not isinstance(metadata, dict):
            raise ToolSandboxError("load", "official ToolSandbox task metadata is invalid")
        self._tool_specs = tuple(self._tool_spec(item) for item in tools)
        self._tool_schemas = {tool.name: tool.parameters for tool in self._tool_specs}
        if len(self._tool_schemas) != len(self._tool_specs):
            raise ToolSandboxError("load", "official Agent tool names are not unique")
        self.metadata = copy.deepcopy(metadata)
        self._scenario_id = task_id
        self._loaded = True
        return TaskSpec(
            task_id=task_id,
            task_version=str(result.get("task_version", "unknown")),
            environment_type="toolsandbox",
            task_text=str(result.get("task_text", "")),
            tools=self._tool_specs,
            task_source=f"apple-aiml-research/ToolSandbox@{UPSTREAM_COMMIT}",
            task_instance_id=str(result.get("task_instance_id", task_id)),
            template_id=str(result.get("template_id", "toolsandbox.official_scenario")),
            metadata=self.metadata,
        )

    def reset(self, task: TaskSpec, seed: int) -> ToolSandboxHandle:
        del seed  # The official scenario construction seed is frozen separately at 0.
        if not self._loaded or task.task_id != self._scenario_id:
            raise ToolSandboxError("reset", "load the frozen ToolSandbox scenario before reset")
        self._branch_sequence += 1
        branch_id = f"b{self._branch_sequence:04d}"
        result = self._rpc("reset", branch_id=branch_id, scenario_seed=self.scenario_seed)
        messages = result.get("agent_messages")
        if not isinstance(messages, list):
            raise ToolSandboxError("reset", "ToolSandbox reset returned invalid Agent-visible messages")
        self._handles.add(branch_id)
        self._visible_messages[branch_id] = copy.deepcopy(messages)
        return ToolSandboxHandle(branch_id)

    def fork(self, handle: ToolSandboxHandle) -> ToolSandboxHandle:
        self._require_handle(handle)
        self._branch_sequence += 1
        branch_id = f"b{self._branch_sequence:04d}"
        result = self._rpc("fork", parent_branch_id=handle.branch_id, branch_id=branch_id)
        messages = result.get("agent_messages")
        if not isinstance(messages, list):
            raise ToolSandboxError("fork", "ToolSandbox fork returned invalid Agent-visible messages")
        self._handles.add(branch_id)
        self._visible_messages[branch_id] = copy.deepcopy(messages)
        return ToolSandboxHandle(branch_id)

    def agent_messages(self, handle: ToolSandboxHandle) -> list[dict[str, Any]]:
        self._require_handle(handle)
        return copy.deepcopy(self._visible_messages[handle.branch_id])

    def snapshot(self, handle: ToolSandboxHandle) -> dict[str, Any]:
        self._require_handle(handle)
        result = self._rpc("snapshot", branch_id=handle.branch_id)
        messages = result.get("agent_messages")
        if not isinstance(messages, list):
            raise ToolSandboxError("snapshot", "ToolSandbox snapshot returned invalid Agent-visible messages")
        self._visible_messages[handle.branch_id] = copy.deepcopy(messages)
        return result

    def tool_specs(self) -> list[ToolSpec]:
        return list(self._tool_specs)

    def validate_action(self, action: ToolAction) -> dict[str, Any] | None:
        schema = self._tool_schemas.get(action.name)
        if schema is None:
            return {"code": "unknown_tool", "message": "tool is not in the official Agent allow-list", "retryable": False}
        if not isinstance(action.arguments, dict):
            return {"code": "invalid_arguments", "message": "tool arguments must be a JSON object", "retryable": False}
        try:
            self._validate_schema(action.arguments, schema)
        except ValueError as exc:
            return {"code": "invalid_arguments", "message": str(exc), "retryable": False}
        return None

    @classmethod
    def _validate_schema(cls, value: Any, schema: dict[str, Any], path: str = "arguments") -> None:
        expected_type = schema.get("type")
        checks = {
            "object": lambda item: isinstance(item, dict),
            "array": lambda item: isinstance(item, list),
            "string": lambda item: isinstance(item, str),
            "boolean": lambda item: type(item) is bool,
            "integer": lambda item: type(item) is int,
            "number": lambda item: isinstance(item, (int, float)) and type(item) is not bool,
        }
        if expected_type in checks and not checks[expected_type](value):
            raise ValueError(f"{path} must be {expected_type}")
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError(f"{path} is outside the official enum")
        if expected_type == "object":
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            if not isinstance(properties, dict) or not isinstance(required, list):
                raise ValueError("official tool schema has an unsupported object contract")
            if set(required) - value.keys():
                raise ValueError(f"{path} is missing a required field")
            if value.keys() - properties.keys():
                raise ValueError(f"{path} contains an unsupported field")
            for key, item in value.items():
                if key in properties:
                    cls._validate_schema(item, properties[key], f"{path}.{key}")
        if expected_type == "array" and isinstance(schema.get("items"), dict):
            for index, item in enumerate(value):
                cls._validate_schema(item, schema["items"], f"{path}[{index}]")

    def execute(self, handle: ToolSandboxHandle, action: ToolAction) -> ToolObservation:
        self._require_handle(handle)
        validation = self.validate_action(action)
        if validation:
            raise ValueError("execute called with an invalid official ToolSandbox action")
        result = self._rpc(
            "execute",
            branch_id=handle.branch_id,
            tool_call_id=action.call_id,
            name=action.name,
            arguments=action.arguments,
        )
        observation = result.get("observation")
        messages = result.get("agent_messages")
        if not isinstance(observation, dict) or not isinstance(messages, list):
            raise ToolSandboxError("execute", "official ToolSandbox tool response is incomplete")
        self._visible_messages[handle.branch_id] = copy.deepcopy(messages)
        return ToolObservation(value=observation)

    def finish(self, handle: ToolSandboxHandle, content: str | None) -> None:
        self._require_handle(handle)
        if content is None:
            content = ""
        result = self._rpc("finish", branch_id=handle.branch_id, content=content)
        messages = result.get("agent_messages")
        if not isinstance(messages, list):
            raise ToolSandboxError("finish", "ToolSandbox finish returned invalid Agent-visible messages")
        self._visible_messages[handle.branch_id] = copy.deepcopy(messages)

    def evaluate(self, handle: ToolSandboxHandle) -> EvaluationResult:
        self._require_handle(handle)
        raw = self._rpc("evaluate", branch_id=handle.branch_id)
        score = raw.get("similarity")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ToolSandboxError("evaluate", "official ToolSandbox evaluator returned no numeric similarity")
        return EvaluationResult(
            success=None,
            score=float(score),
            evaluator_id="toolsandbox.official",
            raw_result=raw,
        )

    def close(self, handle: ToolSandboxHandle) -> None:
        if handle.branch_id not in self._handles:
            return
        self._rpc("close_branch", branch_id=handle.branch_id)
        self._handles.remove(handle.branch_id)
        self._visible_messages.pop(handle.branch_id, None)

    def shutdown(self) -> None:
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            try:
                self._rpc("close")
                process.wait(timeout=15)
            except (ToolSandboxError, subprocess.TimeoutExpired):
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                stream.close()
        self._process = None
        self._handles.clear()
        self._visible_messages.clear()

    def _require_handle(self, handle: ToolSandboxHandle) -> None:
        if not isinstance(handle, ToolSandboxHandle) or handle.branch_id not in self._handles:
            raise ToolSandboxError("branch", "ToolSandbox branch handle is not active in this Run")
