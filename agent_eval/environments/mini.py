from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agent_eval.config import ConfigError
from agent_eval.schemas import EvaluationResult, TaskSpec, ToolAction, ToolObservation, ToolSpec


_TASK_ID = "m1.contact-network-message.v1"
_DATA_DIR = Path(__file__).resolve().parents[2] / "datasets"

_TOOL_SPECS = (
    ToolSpec(
        name="lookup_contacts",
        description="在模拟通讯录中按姓名子串查找联系人。",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "minLength": 1}},
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="get_network_status",
        description="读取模拟网络状态。",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    ToolSpec(
        name="enable_network",
        description="开启模拟网络。",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    ToolSpec(
        name="send_simulated_message",
        description="向模拟联系人发送一条消息；不连接真实短信服务。",
        parameters={
            "type": "object",
            "properties": {
                "contact_id": {"type": "string", "minLength": 1},
                "text": {"type": "string", "minLength": 1},
            },
            "required": ["contact_id", "text"],
            "additionalProperties": False,
        },
    ),
)


@dataclass
class MiniState:
    task_id: str
    network_enabled: bool
    contacts: list[dict[str, str]]
    initial_network_enabled: bool
    outbox: list[dict[str, Any]] = field(default_factory=list)
    operations: list[dict[str, Any]] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)


class MiniEnvironmentAdapter:
    """Deterministic, process-local contact/network/message simulator."""

    def __init__(self, data_path: str | Path | None = None) -> None:
        paths = [Path(data_path)] if data_path else [
            _DATA_DIR / "m1-contact-network-message.yaml",
            _DATA_DIR / "m3-search-tasks.yaml",
        ]
        self._tasks: dict[str, TaskSpec] = {}
        self._initial_states: dict[str, dict[str, Any]] = {}
        self._evaluators: dict[str, dict[str, Any]] = {}
        for path in paths:
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError) as exc:
                if not data_path and not path.exists() and path.name == "m3-search-tasks.yaml":
                    continue
                raise ConfigError(f"cannot load Mini task data: {path}") from exc
            if isinstance(data, dict) and "instances" in data:
                if data.get("dataset_version") != "1":
                    raise ConfigError("Mini M3 task dataset version is unsupported")
                instances = data["instances"]
                source = path.relative_to(_DATA_DIR.parent).as_posix()
            else:
                instances = [data]
                source = "datasets/m1-contact-network-message.yaml"
            if not isinstance(instances, list):
                raise ConfigError(f"Mini task data instances are invalid: {path}")
            for instance in instances:
                self._register_instance(instance, source)

    def _register_instance(self, data: Any, source: str) -> None:
        if not isinstance(data, dict) or not isinstance(data.get("task_id"), str):
            raise ConfigError("Mini task data has an invalid task_id")
        task_id = data["task_id"]
        public = data.get("agent_view")
        initial = data.get("initial_state")
        evaluator = data.get("evaluator")
        if task_id in self._tasks or not all(isinstance(item, dict) for item in (public, initial, evaluator)):
            raise ConfigError("Mini task data is duplicated or missing a required section")
        contacts = initial.get("contacts")
        if (
            type(initial.get("network_enabled")) is not bool
            or not isinstance(contacts, list)
            or not all(
                isinstance(item, dict)
                and isinstance(item.get("contact_id"), str)
                and isinstance(item.get("name"), str)
                for item in contacts
            )
            or initial.get("outbox") != []
        ):
            raise ConfigError("Mini initial state is invalid")
        expected_keys = {
            "target_contact_id", "expected_text", "require_contact_lookup_before_send",
            "require_network_check_before_send", "require_network_enabled_at_send",
            "require_exactly_one_message", "fail_on_rejected_send_attempt",
        }
        if set(evaluator) != expected_keys or any(type(evaluator[key]) is not bool for key in expected_keys - {"target_contact_id", "expected_text"}):
            raise ConfigError("Mini evaluator data has an invalid schema")
        if not isinstance(evaluator["target_contact_id"], str) or not isinstance(evaluator["expected_text"], str):
            raise ConfigError("Mini evaluator target data is invalid")
        instance_id = data.get("task_instance_id", task_id)
        template_id = data.get("template_id", "multi_step_dependency" if task_id == _TASK_ID else "mini.fixed")
        self._initial_states[task_id] = {
            "network_enabled": initial["network_enabled"],
            "contacts": copy.deepcopy(contacts),
            "outbox": [],
        }
        self._evaluators[task_id] = copy.deepcopy(evaluator)
        self._tasks[task_id] = TaskSpec(
            task_id=task_id,
            task_version=str(data["task_version"]),
            environment_type=data["environment_type"],
            task_text=public["task_text"],
            tools=_TOOL_SPECS,
            task_source=source,
            task_instance_id=instance_id,
            template_id=template_id,
        )

    def load_task(self, task_id: str) -> TaskSpec:
        try:
            return self._tasks[task_id]
        except KeyError as exc:
            raise ConfigError(f"unsupported Mini task_id: {task_id}") from exc

    def reset(self, task: TaskSpec, seed: int) -> MiniState:
        del seed  # Dataset instances are concrete and reset deterministically.
        if task.task_id not in self._tasks:
            raise ConfigError(f"unsupported Mini task_id: {task.task_id}")
        initial = self._initial_states[task.task_id]
        return MiniState(
            task_id=task.task_id,
            network_enabled=initial["network_enabled"],
            contacts=copy.deepcopy(initial["contacts"]),
            initial_network_enabled=initial["network_enabled"],
            outbox=copy.deepcopy(initial["outbox"]),
        )

    def fork(self, handle: MiniState) -> MiniState:
        return copy.deepcopy(handle)

    def visible_observations(self, handle: MiniState) -> list[dict[str, Any]]:
        return copy.deepcopy(handle.observations)

    def tool_specs(self) -> list[ToolSpec]:
        return list(_TOOL_SPECS)

    def validate_action(self, action: ToolAction) -> dict[str, Any] | None:
        specs = {spec.name: spec for spec in _TOOL_SPECS}
        spec = specs.get(action.name)
        if spec is None:
            return {"code": "unknown_tool", "message": "tool is not allowed", "retryable": False}
        args = action.arguments
        expected = set(spec.parameters.get("properties", {}))
        required = set(spec.parameters.get("required", []))
        if set(args) - expected or required - set(args):
            return {"code": "invalid_arguments", "message": "tool arguments do not match the required schema", "retryable": False}
        if action.name == "lookup_contacts":
            valid = isinstance(args.get("query"), str) and bool(args["query"].strip())
        elif action.name == "get_network_status" or action.name == "enable_network":
            valid = not args
        else:
            valid = (
                isinstance(args.get("contact_id"), str)
                and bool(args["contact_id"].strip())
                and isinstance(args.get("text"), str)
                and bool(args["text"].strip())
            )
        if not valid:
            return {"code": "invalid_arguments", "message": "tool arguments do not match the required schema", "retryable": False}
        return None

    def execute(self, handle: MiniState, action: ToolAction) -> ToolObservation:
        validation = self.validate_action(action)
        if validation is not None:
            raise ValueError("execute called with an invalid tool action")

        args = action.arguments
        result: dict[str, Any]
        if action.name == "lookup_contacts":
            matches = [contact.copy() for contact in handle.contacts if args["query"] in contact["name"]]
            matches.sort(key=lambda contact: contact["contact_id"])
            result = {"ok": True, "contacts": matches}
        elif action.name == "get_network_status":
            handle.operations.append({"type": "network_check", "enabled": handle.network_enabled})
            result = {"ok": True, "enabled": handle.network_enabled}
        elif action.name == "enable_network":
            handle.network_enabled = True
            handle.operations.append({"type": "network_enable"})
            result = {"ok": True, "enabled": True}
        else:
            contact_id = args["contact_id"]
            text = args["text"]
            handle.operations.append(
                {
                    "type": "send_attempt",
                    "contact_id": contact_id,
                    "text": text,
                    "network_enabled": handle.network_enabled,
                }
            )
            known_contact = any(contact["contact_id"] == contact_id for contact in handle.contacts)
            if not known_contact:
                result = {"ok": False, "error": {"code": "unknown_contact", "message": "contact_id is not in the simulated contacts", "retryable": False}}
            elif not handle.network_enabled:
                result = {"ok": False, "error": {"code": "network_disabled", "message": "simulated network is disabled", "retryable": False}}
            else:
                message = {
                    "message_id": f"sim-{len(handle.outbox) + 1:04d}",
                    "contact_id": contact_id,
                    "text": text,
                    "network_enabled_at_send": handle.network_enabled,
                }
                handle.outbox.append(message)
                result = {"ok": True, "message": message.copy()}

        if action.name == "lookup_contacts":
            handle.operations.append({"type": "contact_lookup", "query": args["query"], "matches": matches})
        handle.observations.append({"tool": action.name, "arguments": copy.deepcopy(args), "observation": copy.deepcopy(result)})
        return ToolObservation(value=result)

    def evaluate(self, handle: MiniState) -> EvaluationResult:
        criteria = self._evaluators[handle.task_id]
        reasons: list[str] = []
        attempts = [operation for operation in handle.operations if operation["type"] == "send_attempt"]
        lookups = [operation for operation in handle.operations if operation["type"] == "contact_lookup"]
        network_checks = [operation for operation in handle.operations if operation["type"] == "network_check"]
        enables = [operation for operation in handle.operations if operation["type"] == "network_enable"]
        target_id = criteria["target_contact_id"]

        successful_target_lookup = any(
            any(contact["contact_id"] == target_id for contact in lookup["matches"])
            for lookup in lookups
        )
        first_send_index = next(
            (index for index, operation in enumerate(handle.operations) if operation["type"] == "send_attempt"),
            None,
        )
        successful_check_before_send = first_send_index is not None and any(
            index < first_send_index and operation["type"] == "network_check"
            for index, operation in enumerate(handle.operations)
        )
        if not successful_target_lookup:
            reasons.append("target_not_looked_up")
        if criteria["require_network_check_before_send"] and not successful_check_before_send:
            reasons.append("network_not_checked")
        prior_enable = first_send_index is not None and any(
            index < first_send_index and operation["type"] == "network_enable"
            for index, operation in enumerate(handle.operations)
        )
        if criteria["require_network_enabled_at_send"] and (
            not handle.network_enabled or (not handle.initial_network_enabled and not prior_enable)
        ):
            reasons.append("network_not_enabled")
        if len(handle.outbox) != 1:
            reasons.append("duplicate_or_extra_message" if handle.outbox else "message_not_sent")
        elif handle.outbox[0]["contact_id"] != target_id:
            reasons.append("wrong_recipient")
        elif handle.outbox[0]["text"] != criteria["expected_text"]:
            reasons.append("wrong_message")
        elif criteria["require_network_enabled_at_send"] and not handle.outbox[0]["network_enabled_at_send"]:
            reasons.append("send_attempted_while_offline")
        if criteria["fail_on_rejected_send_attempt"] and any(
            not attempt["network_enabled"] for attempt in attempts
        ):
            reasons.append("send_attempted_while_offline")
        if attempts and any(attempt["contact_id"] != target_id for attempt in attempts):
            reasons.append("wrong_recipient")
        if attempts and any(attempt["text"] != criteria["expected_text"] for attempt in attempts):
            reasons.append("wrong_message")
        if criteria["require_contact_lookup_before_send"] and attempts:
            prior_target_lookup = any(
                operation["type"] == "contact_lookup"
                and any(contact["contact_id"] == target_id for contact in operation["matches"])
                for operation in handle.operations[:first_send_index]
            )
            if not prior_target_lookup:
                reasons.append("target_lookup_after_send")
        if criteria["require_network_check_before_send"] and attempts:
            if not any(
                operation["type"] == "network_check"
                for operation in handle.operations[:first_send_index]
            ):
                reasons.append("network_check_after_send")
        # Keep diagnostics stable and avoid duplicate reason codes.
        unique_reasons = tuple(dict.fromkeys(reasons))
        return EvaluationResult(success=not unique_reasons, score=1.0 if not unique_reasons else 0.0, failure_reasons=unique_reasons)

    def close(self, handle: MiniState) -> None:
        del handle
