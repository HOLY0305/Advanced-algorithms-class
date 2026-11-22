from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from agent_eval.analysis.reader import ReadIssue, RunRecord


@dataclass(frozen=True)
class AnalysisTables:
    runs: list[dict[str, Any]]
    groups: list[dict[str, Any]]
    failures: list[dict[str, Any]]
    exclusions: list[dict[str, Any]]
    budget_points: list[dict[str, Any]]
    input_run_ids: list[str]


def _at(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return default
        value = value[key]
    return value


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _algorithm(record: RunRecord) -> str:
    return str(record.metadata.get("algorithm") or _at(record.config, "planner", "type", default="unknown"))


def _initial_state_condition(record: RunRecord) -> Any:
    metadata = record.metadata
    recorded = metadata.get("initial_state")
    environment = metadata.get("environment") or _at(record.config, "environment", "type")
    if environment == "mini":
        if metadata.get("task_source") != "datasets/m3-search-tasks.yaml":
            return None
        dataset_path = Path(__file__).resolve().parents[2] / "datasets" / "m3-search-tasks.yaml"
        try:
            dataset = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError):
            return None
        dataset_version = dataset.get("dataset_version") if isinstance(dataset, dict) else None
        if not isinstance(dataset_version, str) or dataset_version != metadata.get("task_dataset_version"):
            return None
        matches = [
            item for item in dataset.get("instances", [])
            if isinstance(item, dict)
            and item.get("task_id") == metadata.get("task_id")
            and item.get("task_instance_id") == metadata.get("task_instance_id")
            and str(item.get("task_version")) == str(metadata.get("task_version"))
            and item.get("environment_type") == "mini"
        ]
        if len(matches) != 1 or not isinstance(matches[0].get("initial_state"), dict):
            return None
        initial_state = matches[0]["initial_state"]
        if recorded is not None and recorded != initial_state:
            return None
        return {
            "kind": "mini.dataset-initial-state/v1",
            "dataset_version": dataset_version,
            "task_instance_id": metadata["task_instance_id"],
            "initial_state": initial_state,
        }

    if environment == "toolsandbox":
        # ToolSandbox M4 records deterministic official scenario-construction inputs,
        # not a full database snapshot; those pinned inputs define its initial context.
        scenario_id = metadata.get("scenario_id")
        upstream_commit = metadata.get("upstream_commit")
        scenario_seed = metadata.get("scenario_seed", _at(record.config, "environment", "scenario_seed"))
        tool_order = metadata.get("tool_allow_list_order")
        if (
            isinstance(scenario_id, str) and scenario_id
            and isinstance(upstream_commit, str) and upstream_commit
            and type(scenario_seed) is int
            and isinstance(tool_order, list) and tool_order
            and all(isinstance(tool, str) and tool for tool in tool_order)
        ):
            condition = {
                "kind": "toolsandbox.initial-context/v1",
                "scenario_id": scenario_id,
                "upstream_commit": upstream_commit,
                "scenario_seed": scenario_seed,
                "tool_allow_list_order": tool_order,
            }
            if recorded is not None:
                condition["recorded_initial_state"] = recorded
            return condition
    return None


def _m3_m4_analysis_issues(record: RunRecord) -> list[str]:
    issues: list[str] = []
    parameters = record.metadata.get("search_parameters")
    facts = _comparison_facts(record)
    required_text = ("task_id", "task_instance_id", "task_version", "environment", "model_alias", "evaluator_id")
    for field in required_text:
        if not isinstance(facts.get(field), str) or not facts[field].strip():
            issues.append(field)
    if facts.get("environment") == "mini" and not isinstance(facts.get("dataset_version"), str):
        issues.append("dataset_version")
    if facts.get("environment") == "toolsandbox":
        for field in ("scenario_id", "upstream_commit"):
            if not isinstance(facts.get(field), str) or not facts[field].strip():
                issues.append(field)
        if type(facts.get("scenario_seed")) is not int:
            issues.append("scenario_seed")
        order = facts.get("tool_allow_list_order")
        if not isinstance(order, list) or not order or not all(isinstance(item, str) and item for item in order):
            issues.append("tool_allow_list_order")
    if type(facts.get("seed")) is not int:
        issues.append("seed")
    if facts.get("initial_state") is None:
        issues.append("initial_state")
    budget = facts.get("budget") or {}
    for key in ("max_total_tokens", "max_llm_requests", "max_tool_executions"):
        if type(budget.get(key)) is not int or budget[key] <= 0:
            issues.append(f"budget.{key}")
    model_parameters = facts.get("model_parameters") or {}
    for key in ("temperature", "max_output_tokens_per_request"):
        if key not in model_parameters or model_parameters[key] is None:
            issues.append(f"model_parameters.{key}")
    algorithm = record.metadata.get("algorithm")
    if not isinstance(algorithm, str) or algorithm not in {"direct", "greedy", "beam"}:
        issues.append("algorithm")
    if not isinstance(parameters, dict):
        issues.append("search_parameters")
    elif algorithm == "direct":
        if parameters.get("mode") != "direct_agent":
            issues.append("search_parameters.mode")
        if type(parameters.get("max_steps")) is not int or parameters["max_steps"] <= 0:
            issues.append("search_parameters.max_steps")
    else:
        for key in ("branch_factor", "beam_width", "max_depth"):
            if type(parameters.get(key)) is not int or parameters[key] <= 0:
                issues.append(f"search_parameters.{key}")
    return sorted(set(issues))


def _m3_m4_analysis_ready(record: RunRecord) -> bool:
    return not _m3_m4_analysis_issues(record)


def _comparison_facts(record: RunRecord, *, omit_token_limit: bool = False) -> dict[str, Any]:
    config, metadata = record.config, record.metadata
    budget = dict(_at(config, "budget", default={}) or {})
    if omit_token_limit:
        budget.pop("max_total_tokens", None)
    planner = dict(_at(config, "planner", default={}) or {})
    planner.pop("type", None)
    model = _at(config, "model", default={}) or {}
    return {
        "task_id": metadata.get("task_id") or _at(config, "task", "task_id"),
        "task_instance_id": metadata.get("task_instance_id"),
        "task_version": metadata.get("task_version"),
        "dataset_version": metadata.get("task_dataset_version"),
        "environment": metadata.get("environment") or _at(config, "environment", "type"),
        "scenario_id": metadata.get("scenario_id"),
        "scenario_seed": metadata.get("scenario_seed", _at(config, "environment", "scenario_seed")),
        "upstream_commit": metadata.get("upstream_commit"),
        "tool_allow_list_order": metadata.get("tool_allow_list_order"),
        "model_alias": metadata.get("model_alias") or metadata.get("model_version") or _at(config, "model", "alias"),
        "model_parameters": {key: model.get(key) for key in ("temperature", "max_output_tokens_per_request") if key in model},
        "seed": metadata.get("seed", _at(config, "run", "seed")),
        "initial_state": _initial_state_condition(record),
        "budget": budget,
        "planner_parameters": planner,
        "search_parameters": metadata.get("search_parameters"),
        "evaluator_id": metadata.get("evaluator_id"),
    }


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        flattened: dict[str, Any] = {}
        for key, child in value.items():
            flattened.update(_flatten(child, f"{prefix}.{key}" if prefix else str(key)))
        return flattened
    return {prefix: value}


def _comparison_differences(left: dict[str, Any], right: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    flat_left, flat_right = _flatten(left), _flatten(right)
    return [
        (key, flat_left.get(key, "<missing>"), flat_right.get(key, "<missing>"))
        for key in sorted(set(flat_left) | set(flat_right))
        if flat_left.get(key, "<missing>") != flat_right.get(key, "<missing>")
    ]


def _token_fields(record: RunRecord) -> tuple[int | None, int | None, int | None, int]:
    search = record.result.get("search_metrics") or {}
    all_cost = search.get("all_exploration_cost") or {}
    metrics = record.result.get("metrics") or {}
    tokens = metrics.get("tokens") or {}
    if all_cost:
        total = all_cost.get("tokens")
        unknown = all_cost.get("unknown_token_requests", 0)
    else:
        total = tokens.get("total")
        unknown = tokens.get("unknown_requests", 0)
    input_tokens = tokens.get("input", tokens.get("known_input"))
    output_tokens = tokens.get("output", tokens.get("known_output"))
    if total is None and unknown == 0:
        unknown = 1 if any(event.get("event_type") == "model_usage" and not (event.get("usage") or {}).get("known", True) for event in record.events) else 0
    return input_tokens, output_tokens, total, int(unknown or 0)


class Analyzer:
    def select(
        self,
        records: Iterable[RunRecord | ReadIssue],
        filters: Mapping[str, Any] | None = None,
    ) -> tuple[list[RunRecord], list[dict[str, Any]]]:
        filters = dict(filters or {})
        included: list[RunRecord] = []
        exclusions: list[dict[str, Any]] = []
        for item in records:
            if isinstance(item, ReadIssue):
                exclusions.append(item.as_dict())
                continue
            reasons: list[str] = []
            for key, expected in filters.items():
                if key == "environment":
                    actual = item.metadata.get("environment") or _at(item.config, "environment", "type")
                elif key == "algorithm":
                    actual = _algorithm(item)
                elif key == "task_id":
                    actual = item.metadata.get("task_id") or _at(item.config, "task", "task_id")
                else:
                    actual = item.metadata.get(key)
                if actual != expected:
                    reasons.append(f"{key}: expected {expected!r}, got {actual!r}")
            if reasons:
                exclusions.append({"run_id": item.run_id, "path": str(item.run_dir), "issue_type": "filtered", "message": "; ".join(reasons)})
            else:
                included.append(item)
        return included, exclusions

    def summarize(
        self,
        records: Iterable[RunRecord],
        exclusions: Iterable[dict[str, Any]] = (),
    ) -> AnalysisTables:
        ordered = list(records)
        run_rows = [self._run_row(record) for record in ordered]
        failures = self._failure_rows(ordered)
        all_exclusions = list(exclusions)
        analysis_records: list[RunRecord] = []
        for record in ordered:
            if _m3_m4_analysis_ready(record):
                analysis_records.append(record)
            else:
                all_exclusions.append({
                    "run_id": record.run_id,
                    "path": str(record.run_dir),
                    "issue_type": "comparison_ineligible",
                    "message": "Run lacks required comparison fact(s): " + ", ".join(_m3_m4_analysis_issues(record)),
                })
        for exclusion in all_exclusions:
            if exclusion.get("issue_type") not in {"filtered", "comparison_unmatched", "comparison_ineligible", "legacy_not_comparable", "budget_cohort_excluded"}:
                failures.append({
                    "run_id": exclusion.get("run_id"),
                    "sequence": exclusion.get("sequence"),
                    "node_id": None,
                    "issue_type": exclusion.get("issue_type"),
                    "message": exclusion.get("message"),
                    "path": exclusion.get("path"),
                })

        cohorts: dict[str, list[RunRecord]] = {}
        for record in analysis_records:
            facts = _comparison_facts(record)
            cohorts.setdefault(_json_key(facts), []).append(record)
        group_rows: list[dict[str, Any]] = []
        for group_index, cohort in enumerate(cohorts.values(), 1):
            algorithms = sorted({_algorithm(record) for record in cohort})
            directly_comparable = len(algorithms) > 1
            group_id = f"cohort-{group_index:04d}"
            if not directly_comparable:
                current_facts = _comparison_facts(cohort[0])
                current_ids = {record.run_id for record in cohort}
                candidates = [
                    (candidate, _comparison_differences(current_facts, _comparison_facts(candidate)))
                    for candidate in analysis_records
                    if candidate.run_id not in current_ids and _algorithm(candidate) not in algorithms
                ]
                if candidates:
                    min_diff = min(len(differences) for _, differences in candidates)
                    closest = [(record, differences) for record, differences in candidates if len(differences) == min_diff]
                    detail = "; ".join(
                        f"{record.run_id} differs in " + ", ".join(
                            f"{field} ({left!r} vs {right!r})" for field, left, right in differences
                        )
                        for record, differences in closest
                    )
                    diagnostic = f"{group_id} is not comparable: no fully aligned alternative algorithm for Run(s) {', '.join(r.run_id for r in cohort)}; closest counterpart(s): {detail}"
                else:
                    diagnostic = f"{group_id} is not comparable: Run(s) {', '.join(r.run_id for r in cohort)} have no alternative algorithm among the selected inputs"
                all_exclusions.append({
                    "run_id": ";".join(record.run_id for record in cohort),
                    "path": ";".join(str(record.run_dir) for record in cohort),
                    "issue_type": "comparison_unmatched",
                    "message": diagnostic,
                })
            by_algorithm: dict[str, list[RunRecord]] = {}
            for record in cohort:
                by_algorithm.setdefault(_algorithm(record), []).append(record)
            for algorithm, members in sorted(by_algorithm.items()):
                group_rows.append(self._group_row(group_id, algorithm, members, directly_comparable))

        budget_points, budget_exclusions = self._budget_effect(analysis_records)
        all_exclusions.extend(budget_exclusions)
        return AnalysisTables(
            runs=run_rows,
            groups=group_rows,
            failures=failures,
            exclusions=all_exclusions,
            budget_points=budget_points,
            input_run_ids=[record.run_id for record in ordered],
        )

    @staticmethod
    def _run_row(record: RunRecord) -> dict[str, Any]:
        config, metadata, result = record.config, record.metadata, record.result
        metrics = result.get("metrics") or {}
        search = result.get("search_metrics") or {}
        all_cost = search.get("all_exploration_cost") or {}
        selected_cost = search.get("selected_path_cost") or {}
        tokens_in, tokens_out, tokens_total, unknown = _token_fields(record)
        environment = metadata.get("environment") or _at(config, "environment", "type")
        evaluation = result.get("evaluation") or {}
        official_score = (
            evaluation.get("similarity")
            if environment == "toolsandbox"
            and result.get("execution_status") in {"completed", "stopped"}
            and result.get("error") is None
            and isinstance(evaluation, dict)
            else None
        )
        mini_success = result.get("task_success") if environment == "mini" and result.get("execution_status") == "completed" else None
        budget = _at(config, "budget", default={}) or {}
        selected_steps = selected_cost.get("steps", metrics.get("steps"))
        selected_tools = selected_cost.get("tool_executions", metrics.get("tool_executions"))
        all_tools = all_cost.get("tool_executions", metrics.get("tool_executions"))
        requests = all_cost.get("llm_requests", metrics.get("llm_requests"))
        if requests is None:
            requests = sum(event.get("event_type") == "model_request" for event in record.events)
        status = result.get("execution_status")
        is_budget_stop = status == "stopped" and "budget" in str(result.get("termination_reason") or "")
        return {
            "run_id": record.run_id,
            "batch_id": metadata.get("batch_id"),
            "source_run_id": metadata.get("source_run_id"),
            "task_id": metadata.get("task_id") or _at(config, "task", "task_id"),
            "task_instance_id": metadata.get("task_instance_id"),
            "task_version": metadata.get("task_version"),
            "dataset_version": metadata.get("task_dataset_version"),
            "environment": environment,
            "scenario_id": metadata.get("scenario_id"),
            "upstream_commit": metadata.get("upstream_commit"),
            "scenario_seed": metadata.get("scenario_seed"),
            "tool_allow_list_order": _json_key(metadata.get("tool_allow_list_order")) if metadata.get("tool_allow_list_order") is not None else None,
            "algorithm": _algorithm(record),
            "analysis_eligible": _m3_m4_analysis_ready(record),
            "analysis_issue": None if _m3_m4_analysis_ready(record) else "missing required comparison facts: " + ", ".join(_m3_m4_analysis_issues(record)),
            "search_parameters": _json_key(metadata.get("search_parameters")) if metadata.get("search_parameters") is not None else None,
            "seed": metadata.get("seed", _at(config, "run", "seed")),
            "model_alias": metadata.get("model_alias") or metadata.get("model_version") or _at(config, "model", "alias"),
            "execution_status": status,
            "termination_reason": result.get("termination_reason"),
            "task_success": result.get("task_success") if environment == "mini" else None,
            "mini_success_for_rate": mini_success,
            "mini_native_score": result.get("native_score") if environment == "mini" else None,
            "toolsandbox_raw_score": official_score,
            "selected_path_steps": selected_steps,
            "selected_path_tool_executions": selected_tools,
            "all_exploration_tool_executions": all_tools,
            "llm_requests": requests,
            "known_input_tokens": tokens_in,
            "known_output_tokens": tokens_out,
            "known_total_tokens": tokens_total,
            "unknown_token_requests": unknown,
            "max_total_tokens": budget.get("max_total_tokens"),
            "max_llm_requests": budget.get("max_llm_requests"),
            "max_tool_executions": budget.get("max_tool_executions"),
            "budget_termination": is_budget_stop,
            "technical_error_type": _at(result, "error", "category"),
            "evaluator_id": metadata.get("evaluator_id") or _at(evaluation, "evaluator"),
            "run_path": str(record.run_dir),
        }

    @classmethod
    def _group_row(cls, group_id: str, algorithm: str, records: list[RunRecord], comparable: bool) -> dict[str, Any]:
        rows = [cls._run_row(record) for record in records]
        completed_mini = [row for row in rows if row["environment"] == "mini" and row["execution_status"] == "completed" and isinstance(row["mini_success_for_rate"], bool)]
        mini_successes = sum(row["mini_success_for_rate"] is True for row in completed_mini)
        official_values = [row["toolsandbox_raw_score"] for row in rows if isinstance(row["toolsandbox_raw_score"], (int, float))]
        status_counts = {status: sum(row["execution_status"] == status for row in rows) for status in ("completed", "stopped", "error", "running")}
        return {
            "cohort_id": group_id,
            "algorithm": algorithm,
            "task_id": rows[0]["task_id"] if rows else None,
            "environment": rows[0]["environment"] if rows else None,
            "scenario_id": rows[0]["scenario_id"] if rows else None,
            "directly_comparable_algorithms": comparable,
            "run_count": len(rows),
            "completed_count": status_counts["completed"],
            "stopped_count": status_counts["stopped"],
            "technical_error_count": status_counts["error"],
            "running_count": status_counts["running"],
            "normal_task_failure_count": sum(row["execution_status"] == "completed" and row["mini_success_for_rate"] is False for row in rows),
            "budget_stop_count": sum(row["budget_termination"] for row in rows),
            "mini_success_count": mini_successes,
            "mini_success_denominator": len(completed_mini),
            "mini_success_rate": mini_successes / len(completed_mini) if completed_mini else None,
            "toolsandbox_score_count": len(official_values),
            "toolsandbox_score_mean": statistics.mean(official_values) if official_values else None,
            "toolsandbox_score_min": min(official_values) if official_values else None,
            "toolsandbox_score_max": max(official_values) if official_values else None,
            "selected_path_steps_mean": cls._mean(row["selected_path_steps"] for row in rows),
            "selected_path_steps_count": sum(isinstance(row["selected_path_steps"], (int, float)) for row in rows),
            "selected_path_tool_executions_total": cls._sum(row["selected_path_tool_executions"] for row in rows),
            "selected_path_tool_executions_mean": cls._mean(row["selected_path_tool_executions"] for row in rows),
            "all_exploration_tool_executions_total": cls._sum(row["all_exploration_tool_executions"] for row in rows),
            "all_exploration_tool_executions_mean": cls._mean(row["all_exploration_tool_executions"] for row in rows),
            "llm_requests_total": cls._sum(row["llm_requests"] for row in rows),
            "llm_requests_mean": cls._mean(row["llm_requests"] for row in rows),
            "known_input_tokens_total": cls._sum(row["known_input_tokens"] for row in rows),
            "known_input_tokens_mean": cls._mean(row["known_input_tokens"] for row in rows),
            "known_output_tokens_total": cls._sum(row["known_output_tokens"] for row in rows),
            "known_output_tokens_mean": cls._mean(row["known_output_tokens"] for row in rows),
            "known_total_tokens_total": cls._sum(row["known_total_tokens"] for row in rows),
            "known_total_tokens_mean": cls._mean(row["known_total_tokens"] for row in rows),
            "unknown_token_requests": sum(row["unknown_token_requests"] for row in rows),
        }

    @staticmethod
    def _mean(values: Iterable[Any]) -> float | None:
        numeric = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
        return statistics.mean(numeric) if numeric else None

    @staticmethod
    def _sum(values: Iterable[Any]) -> int | float | None:
        numeric = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
        return sum(numeric) if numeric else None

    @staticmethod
    def _failure_rows(records: list[RunRecord]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for record in records:
            result = record.result
            status = result.get("execution_status")
            if status == "error":
                error = result.get("error") or {}
                rows.append({"run_id": record.run_id, "sequence": None, "node_id": result.get("selected_node_id"), "issue_type": "technical_error", "message": error.get("message") or result.get("termination_reason"), "path": str(record.run_dir / "result.json")})
            elif status == "stopped":
                rows.append({"run_id": record.run_id, "sequence": None, "node_id": result.get("selected_node_id"), "issue_type": "execution_stopped", "message": result.get("termination_reason"), "path": str(record.run_dir / "result.json")})
            elif status == "completed" and record.metadata.get("environment") == "mini" and result.get("task_success") is False:
                rows.append({"run_id": record.run_id, "sequence": None, "node_id": result.get("selected_node_id"), "issue_type": "task_failure", "message": "Mini evaluator returned task_success=false", "path": str(record.run_dir / "result.json")})
            for event in record.events:
                if event.get("event_type") in {"technical_exception", "technical_error", "budget_stop", "tool_validation_error"}:
                    payload = event.get("payload") or {}
                    rows.append({"run_id": record.run_id, "sequence": event.get("sequence"), "node_id": event.get("node_id"), "issue_type": event.get("event_type"), "message": payload.get("message") or payload.get("reason") or payload.get("error") or "see event payload", "path": str(record.run_dir / "trajectory.jsonl")})
        return rows

    def _budget_effect(self, records: list[RunRecord]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        cohorts: dict[str, list[RunRecord]] = {}
        for record in records:
            facts = _comparison_facts(record, omit_token_limit=True)
            facts["algorithm"] = _algorithm(record)
            cohorts.setdefault(_json_key(facts), []).append(record)
        points: list[dict[str, Any]] = []
        exclusions: list[dict[str, Any]] = []
        for index, cohort in enumerate(cohorts.values(), 1):
            budgets = sorted({int(_at(record.config, "budget", "max_total_tokens", default=0)) for record in cohort})
            environment = cohort[0].metadata.get("environment") or _at(cohort[0].config, "environment", "type")
            algorithm = _algorithm(cohort[0])
            for limit in budgets:
                members = [r for r in cohort if _at(r.config, "budget", "max_total_tokens") == limit]
                rows = [self._run_row(record) for record in members]
                if environment == "mini":
                    eligible = [row for row in rows if row["execution_status"] == "completed" and isinstance(row["mini_success_for_rate"], bool)]
                    value = sum(row["mini_success_for_rate"] is True for row in eligible) / len(eligible) if eligible else None
                    metric = "mini_success_rate"
                    denominator = len(eligible)
                else:
                    eligible = [row for row in rows if isinstance(row["toolsandbox_raw_score"], (int, float))]
                    value = statistics.mean(row["toolsandbox_raw_score"] for row in eligible) if eligible else None
                    metric = "official_similarity_mean"
                    denominator = len(eligible)
                points.append({
                    "cohort_id": f"budget-{index:04d}",
                    "environment": environment,
                    "task_id": rows[0]["task_id"] if rows else None,
                    "scenario_id": rows[0]["scenario_id"] if rows else None,
                    "algorithm": algorithm,
                    "max_total_tokens": limit,
                    "metric": metric,
                    "value": value,
                    "sample_count": len(eligible),
                    "denominator": denominator,
                    "budget_level_count": len(budgets),
                    "estimable": len(budgets) >= 2,
                    "not_estimable_reason": None if len(budgets) >= 2 else "only one max_total_tokens level is present",
                    "run_ids": ";".join(row["run_id"] for row in eligible),
                    "excluded_run_ids": ";".join(row["run_id"] for row in rows if row not in eligible),
                })
        return points, exclusions
