from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from agent_eval.analysis.metrics import Analyzer
from agent_eval.analysis.reader import ReadIssue, RunReader
from agent_eval.analysis.report import ReportWriter
from agent_eval.analysis.replay import ReplayService
from agent_eval.config import ConfigError


def _write_run(
    root: Path,
    run_id: str,
    *,
    environment: str = "mini",
    algorithm: str = "greedy",
    budget: int = 1000,
    task_id: str = "m3.multi-step.dependency-001",
    status: str = "completed",
    success: bool | None = True,
    score: float | None = None,
    unknown_tokens: bool = False,
) -> Path:
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True)
    config = {
        "schema_version": 1,
        "model": {"base_url": "http://127.0.0.1:18028/v1", "alias": "test-model", "api_key_env": "AGENT_EVAL_MODEL_API_KEY", "timeout_seconds": 10, "max_output_tokens_per_request": 32, "temperature": 0},
        "environment": {"type": environment, **({"scenario_seed": 0} if environment == "toolsandbox" else {})},
        "task": {"task_id": task_id},
        "planner": {"type": algorithm, "branch_factor": 2, "beam_width": 2, "max_depth": 3},
        "budget": {"max_total_tokens": budget, "max_llm_requests": 10, "max_tool_executions": 10},
        "run": {"seed": 7, "results_root": "../results"},
    }
    metadata = {
        "format_version": 1,
        "run_id": run_id,
        "batch_id": None,
        "source_run_id": None,
        "task_id": task_id,
        "environment": environment,
        "task_version": "1",
        "task_dataset_version": "1",
        "model_version": "test-model",
        "model_alias": "test-model",
        "created_at": "2026-11-18T00:00:00Z",
        "seed": 7,
        "algorithm": algorithm,
        "task_instance_id": "multi-step-contact-network-001" if environment == "mini" and task_id == "m3.multi-step.dependency-001" else task_id,
        **({"task_source": "datasets/m3-search-tasks.yaml"} if environment == "mini" and task_id == "m3.multi-step.dependency-001" else {}),
        "search_parameters": {"branch_factor": 2, "beam_width": 2, "max_depth": 3},
        "evaluator_id": "toolsandbox.official" if environment == "toolsandbox" else "mini.v1",
    }
    if environment == "toolsandbox":
        metadata.update({
            "scenario_id": "scenario.test",
            "scenario_seed": 0,
            "upstream_commit": "official-commit",
            "tool_allow_list_order": ["tool_a", "tool_b"],
        })
    input_tokens = None if unknown_tokens else 90
    output_tokens = None if unknown_tokens else 30
    total_tokens = None if unknown_tokens else 120
    result = {
        "format_version": 1,
        "run_id": run_id,
        "execution_status": status,
        "termination_reason": "budget_llm_request_limit" if status == "stopped" else "agent_finished",
        "selected_node_id": "n0001",
        "task_success": success if environment == "mini" and status == "completed" else None,
        "native_score": score if environment == "toolsandbox" else (1.0 if success else 0.0),
        "evaluation": {"evaluator": "scenario.evaluation.evaluate", "similarity": score} if environment == "toolsandbox" and score is not None else {"evaluator": "mini.v1"},
        "metrics": {
            "steps": 3,
            "llm_requests": 4,
            "tool_executions": 9,
            "tokens": {"input": input_tokens, "output": output_tokens, "total": total_tokens, "known_input": input_tokens, "known_output": output_tokens, "known_total": total_tokens, "unknown_requests": 1 if unknown_tokens else 0},
            "budget": config["budget"],
        },
        "error": {"category": "fake_transport_error", "phase": "model"} if status == "error" else None,
        "selected_path": ["n0000", "n0001"],
        "search_metrics": {
            "all_exploration_cost": {"llm_requests": 4, "tokens": total_tokens, "known_tokens": total_tokens, "unknown_token_requests": 1 if unknown_tokens else 0, "tool_executions": 9},
            "selected_path_cost": {"steps": 3, "tool_executions": 3, "llm_requests": 2, "tokens": 60, "known_tokens": 60, "token_usage_known": not unknown_tokens},
            "candidate_slots_generated": 4,
            "candidate_nodes_created": 2,
            "nodes_pruned": 1,
        },
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (run_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    events = [
        {"run_id": run_id, "sequence": 1, "event_type": "node_created", "node_id": "n0000", "parent_node_id": None, "payload": {}},
        {"run_id": run_id, "sequence": 2, "event_type": "node_created", "node_id": "n0001", "parent_node_id": "n0000", "payload": {}},
    ]
    for sequence in range(3, 12):
        events.append({"run_id": run_id, "sequence": sequence, "event_type": "tool_observation", "node_id": "n0001", "parent_node_id": "n0000", "payload": {"executed": True}})
    next_sequence = 12
    if unknown_tokens:
        events.append({"run_id": run_id, "sequence": next_sequence, "event_type": "model_usage", "node_id": "n0001", "parent_node_id": "n0000", "payload": {}, "usage": {"known": False, "total_tokens": None}})
        next_sequence += 1
    if status == "error":
        events.append({"run_id": run_id, "sequence": next_sequence, "event_type": "technical_exception", "node_id": "n0001", "parent_node_id": "n0000", "payload": {"message": "controlled test exception"}})
        next_sequence += 1
    events.append({"run_id": run_id, "sequence": next_sequence, "event_type": "heuristic_score", "node_id": "n0001", "parent_node_id": "n0000", "payload": {"score": .8}})
    next_sequence += 1
    events.append({"run_id": run_id, "sequence": next_sequence, "event_type": "evaluation", "node_id": "n0001", "parent_node_id": "n0000", "payload": {"score": score if score is not None else result["native_score"]}})
    (run_dir / "trajectory.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    return run_dir


@pytest.fixture
def analysis_fixture(tmp_path):
    root = tmp_path / "results"
    runs = [
        _write_run(root, "a" * 32, budget=1000, success=True),
        _write_run(root, "b" * 32, budget=2000, success=False),
        _write_run(root, "8" * 32, budget=1000, success=False),
        _write_run(root, "c" * 32, budget=1000, algorithm="beam", success=True),
        _write_run(root, "d" * 32, environment="toolsandbox", task_id="scenario.test", budget=1000, score=.5),
        _write_run(root, "e" * 32, environment="toolsandbox", task_id="scenario.test", budget=2000, score=.75),
        _write_run(root, "f" * 32, environment="toolsandbox", task_id="scenario.test", budget=1000, algorithm="beam", score=.5),
        _write_run(root, "1" * 32, status="stopped", success=None),
        _write_run(root, "2" * 32, environment="toolsandbox", task_id="technical-error", status="error", success=None, score=.25),
        _write_run(root, "3" * 32, unknown_tokens=True),
    ]
    return root, runs


def _load(root: Path, paths: list[Path]):
    reader = RunReader()
    records = [reader.read(path) for path in paths]
    assert all(not isinstance(item, ReadIssue) for item in records)
    return records


def test_analysis_fixture_recomputes_path_exploration_and_separate_cohorts(analysis_fixture):
    root, paths = analysis_fixture
    records = _load(root, paths)
    tables = Analyzer().summarize(records)
    repeated = Analyzer().summarize(records)
    assert tables.runs == repeated.runs
    assert tables.groups == repeated.groups
    assert tables.budget_points == repeated.budget_points
    rows = {row["run_id"]: row for row in tables.runs}
    assert rows["a" * 32]["selected_path_steps"] == 3
    assert rows["a" * 32]["selected_path_tool_executions"] == 3
    assert rows["a" * 32]["all_exploration_tool_executions"] == 9
    assert rows["3" * 32]["known_total_tokens"] is None
    assert rows["3" * 32]["unknown_token_requests"] == 1

    mini = next(row for row in tables.groups if row["algorithm"] == "greedy" and row["mini_success_denominator"] == 3)
    assert (mini["mini_success_count"], mini["mini_success_denominator"], mini["mini_success_rate"]) == (2, 3, 2 / 3)
    official = next(row for row in tables.groups if row["algorithm"] == "greedy" and row["toolsandbox_score_count"] == 1)
    assert official["toolsandbox_score_mean"] == .5
    assert official["mini_success_denominator"] == 0
    assert next(row for row in tables.runs if row["run_id"] == "1" * 32)["budget_termination"] is True
    assert next(row for row in tables.runs if row["run_id"] == "2" * 32)["technical_error_type"] == "fake_transport_error"
    assert next(row for row in tables.runs if row["run_id"] == "2" * 32)["toolsandbox_raw_score"] is None
    assert any(row["run_id"] == "2" * 32 and row["issue_type"] == "technical_error" for row in tables.failures)
    assert any(row["run_id"] == "2" * 32 and row["sequence"] == 12 for row in tables.failures)
    assert not any(row["run_id"] == "2" * 32 and row["issue_type"] == "task_failure" for row in tables.failures)

    mini_points = [point for point in tables.budget_points if point["environment"] == "mini" and point["algorithm"] == "greedy" and point["task_id"] == "m3.multi-step.dependency-001"]
    assert [(point["max_total_tokens"], point["value"], point["sample_count"]) for point in mini_points] == [(1000, 2 / 3, 3), (2000, 0.0, 1)]
    official_points = [point for point in tables.budget_points if point["environment"] == "toolsandbox" and point["algorithm"] == "greedy" and point["task_id"] == "scenario.test"]
    assert [(point["max_total_tokens"], point["value"]) for point in official_points] == [(1000, .5), (2000, .75)]
    assert any(row["directly_comparable_algorithms"] for row in tables.groups)


def test_reader_reports_missing_corrupt_duplicate_and_mismatched_data(analysis_fixture, tmp_path):
    _, paths = analysis_fixture
    source = paths[0]
    reader = RunReader()

    missing = tmp_path / "runs" / ("4" * 32)
    missing.parent.mkdir()
    shutil.copytree(source, missing)
    _relabel_run(missing)
    (missing / "config.yaml").unlink()
    assert reader.read(missing).code == "missing_file"

    corrupt = tmp_path / "runs" / ("5" * 32)
    shutil.copytree(source, corrupt)
    _relabel_run(corrupt)
    (corrupt / "trajectory.jsonl").write_text("{bad json}\n", encoding="utf-8")
    assert reader.read(corrupt).code == "invalid_jsonl"

    duplicate = tmp_path / "runs" / ("6" * 32)
    shutil.copytree(source, duplicate)
    _relabel_run(duplicate)
    lines = (duplicate / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
    event = json.loads(lines[1]); event["sequence"] = 1
    lines[1] = json.dumps(event)
    (duplicate / "trajectory.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert reader.read(duplicate).code == "duplicate_sequence"

    mismatch = tmp_path / "runs" / ("7" * 32)
    shutil.copytree(source, mismatch)
    _relabel_run(mismatch)
    metadata = json.loads((mismatch / "metadata.json").read_text(encoding="utf-8")); metadata["run_id"] = "wrong"
    (mismatch / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    assert reader.read(mismatch).code == "run_id_mismatch"


def test_report_writes_csv_metadata_charts_and_research_notes(analysis_fixture):
    root, paths = analysis_fixture
    records = _load(root, paths)
    tables = Analyzer().summarize(records)
    output = ReportWriter(root).write(tables, records)
    expected = {
        "runs.csv", "groups.csv", "failures.csv", "metadata.json", "research-notes.md",
        "algorithm-effects.png", "algorithm-effects.svg", "exploration-cost.png", "exploration-cost.svg",
        "budget-effect.png", "budget-effect.svg",
    }
    assert expected <= {path.name for path in output.iterdir()}
    assert (output / "algorithm-effects.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (output / "budget-effect.svg").read_text(encoding="utf-8").lstrip().startswith("<?xml")
    algorithm_svg = (output / "algorithm-effects.svg").read_text(encoding="utf-8")
    cost_svg = (output / "exploration-cost.svg").read_text(encoding="utf-8")
    assert "Mini" in algorithm_svg and "ToolSandbox" in algorithm_svg and "scenario.test" in algorithm_svg and "m3.multi-step.dependency-001" in algorithm_svg
    assert "greedy" in algorithm_svg and "beam" in algorithm_svg and "(n=1)" in algorithm_svg
    assert "mini success rate" in algorithm_svg and "toolsandbox score mean" in algorithm_svg
    assert "toolsandbox" in cost_svg and "scenario.test" in cost_svg and "m3.multi-step.dependency-001" in cost_svg and "n=1" in cost_svg
    assert "descriptive estimate-minus-result=+0.300000" in (output / "research-notes.md").read_text(encoding="utf-8")
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["input_run_ids"] == [path.name for path in paths]
    assert len(metadata["budget_effect_points"]) == 7


def test_replay_source_loads_safe_snapshot_and_rejects_m1_config(analysis_fixture):
    root, paths = analysis_fixture
    service = ReplayService(root, Path(__file__).resolve().parents[1])
    config_path = paths[0] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["planner"] = {"type": "greedy", "max_paths": 1, "max_steps": 4}
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError, match="M3/M4 search parameters"):
        service.source(paths[0].name)


def test_replay_source_resolves_relative_results_root_from_source_repo(analysis_fixture):
    root, paths = analysis_fixture
    service = ReplayService(root, Path(__file__).resolve().parents[1])
    source = paths[1]
    before = {name: (source / name).read_bytes() for name in RunReader.REQUIRED_FILES}
    _, config = service.source(source.name)
    assert config.results_root == Path(__file__).resolve().parents[1].parent / "results"
    response = service.replay(source.name, lambda loaded, source_id: (loaded.task_id, source_id))
    assert response == (config.task_id, source.name)
    assert {name: (source / name).read_bytes() for name in RunReader.REQUIRED_FILES} == before


def test_batch_manifest_reads_run_ids_without_rewriting_runs(analysis_fixture, tmp_path):
    root, paths = analysis_fixture
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"batch_id": "batch-1", "runs": [{"run_id": paths[0].name}, {"run_id": paths[1].name}]}), encoding="utf-8")
    run_ids, issues = RunReader().read_batch(manifest)
    assert run_ids == [paths[0].name, paths[1].name]
    assert issues == []


def test_legacy_run_is_read_but_not_used_for_m3_m4_comparisons(tmp_path):
    root = tmp_path / "results"
    run = _write_run(root, "9" * 32)
    metadata_path = run / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    for key in ("algorithm", "task_instance_id", "search_parameters", "evaluator_id"):
        metadata.pop(key)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    config_path = run / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["planner"] = {"type": "greedy", "max_paths": 1, "max_steps": 4}
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    record = RunReader().read(run)
    assert not isinstance(record, ReadIssue)
    tables = Analyzer().summarize([record])
    assert tables.runs[0]["analysis_eligible"] is False
    assert tables.groups == []
    assert any(item["issue_type"] == "comparison_ineligible" for item in tables.exclusions)


def test_comparison_rejects_changed_and_missing_comparator_fields(tmp_path):
    root = tmp_path / "results"
    greedy = _write_run(root, "4" * 32, algorithm="greedy")
    beam = _write_run(root, "5" * 32, algorithm="beam")
    beam_config_path = beam / "config.yaml"
    beam_config = yaml.safe_load(beam_config_path.read_text(encoding="utf-8"))
    beam_config["budget"]["max_llm_requests"] = 11
    beam_config_path.write_text(yaml.safe_dump(beam_config, sort_keys=False), encoding="utf-8")
    changed = Analyzer().summarize(_load(root, [greedy, beam]))
    mismatch = next(item for item in changed.exclusions if item["issue_type"] == "comparison_unmatched")
    assert "max_llm_requests" in mismatch["message"]
    assert "4" * 32 in mismatch["message"] and "5" * 32 in mismatch["message"]

    ts_greedy = _write_run(root, "6" * 32, environment="toolsandbox", task_id="missing-scenario-seed", algorithm="greedy")
    ts_beam = _write_run(root, "7" * 32, environment="toolsandbox", task_id="missing-scenario-seed", algorithm="beam")
    for run in (ts_greedy, ts_beam):
        meta_path = run / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")); meta.pop("scenario_seed")
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        cfg_path = run / "config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")); cfg["environment"].pop("scenario_seed")
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    missing = Analyzer().summarize(_load(root, [ts_greedy, ts_beam]))
    assert missing.groups == []
    assert all("scenario_seed" in item["message"] for item in missing.exclusions if item["issue_type"] == "comparison_ineligible")


def test_missing_initial_state_is_not_silently_comparable(tmp_path):
    root = tmp_path / "results"
    runs = [
        _write_run(root, "8" * 32, task_id="missing-state", algorithm="greedy"),
        _write_run(root, "9" * 32, task_id="missing-state", algorithm="beam"),
    ]
    for run in runs:
        path = run / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata.pop("initial_state", None)
        metadata["task_source"] = "missing-or-unknown-dataset.yaml"
        path.write_text(json.dumps(metadata), encoding="utf-8")

    tables = Analyzer().summarize(_load(root, runs))
    assert tables.groups == []
    state_issues = [item for item in tables.exclusions if item["issue_type"] == "comparison_ineligible"]
    assert len(state_issues) == 2
    assert all("initial_state" in item["message"] for item in state_issues)


def test_different_toolsandbox_initial_conditions_reject_algorithm_pair(tmp_path):
    root = tmp_path / "results"
    greedy = _write_run(root, "e" * 32, environment="toolsandbox", task_id="scenario.test", algorithm="greedy")
    beam = _write_run(root, "f" * 32, environment="toolsandbox", task_id="scenario.test", algorithm="beam")
    metadata_path = beam / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["scenario_seed"] = 1
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    config_path = beam / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["environment"]["scenario_seed"] = 1
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    tables = Analyzer().summarize(_load(root, [greedy, beam]))
    mismatch = next(item for item in tables.exclusions if item["issue_type"] == "comparison_unmatched")
    assert "initial_state" in mismatch["message"]


def test_m3_fabricated_metadata_initial_state_cannot_bypass_dataset(tmp_path):
    root = tmp_path / "results"
    runs = [
        _write_run(root, "e" * 32, algorithm="greedy"),
        _write_run(root, "f" * 32, algorithm="beam"),
    ]
    fabricated = {"forged": "same-condition-not-from-dataset"}
    for run in runs:
        path = run / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["initial_state"] = fabricated
        path.write_text(json.dumps(metadata), encoding="utf-8")

    tables = Analyzer().summarize(_load(root, runs))
    assert tables.groups == []
    state_issues = [item for item in tables.exclusions if item["issue_type"] == "comparison_ineligible"]
    assert len(state_issues) == 2
    assert all("initial_state" in item["message"] for item in state_issues)


def test_mini_initial_state_resolves_from_versioned_dataset(tmp_path):
    root = tmp_path / "results"
    task_id = "m3.multi-step.dependency-001"
    runs = [
        _write_run(root, "a" * 32, task_id=task_id, algorithm="greedy"),
        _write_run(root, "b" * 32, task_id=task_id, algorithm="beam"),
    ]
    for run in runs:
        path = run / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata.update({
            "task_instance_id": "multi-step-contact-network-001",
            "task_source": "datasets/m3-search-tasks.yaml",
        })
        metadata.pop("initial_state", None)
        path.write_text(json.dumps(metadata), encoding="utf-8")

    tables = Analyzer().summarize(_load(root, runs))
    assert len(tables.groups) == 2
    assert all(row["directly_comparable_algorithms"] for row in tables.groups)

    initial_state = yaml.safe_load((Path(__file__).resolve().parents[1] / "datasets" / "m3-search-tasks.yaml").read_text(encoding="utf-8"))["instances"][0]["initial_state"]
    for run in runs:
        path = run / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["initial_state"] = initial_state
        path.write_text(json.dumps(metadata), encoding="utf-8")
    snapshotted = Analyzer().summarize(_load(root, runs))
    assert all(row["directly_comparable_algorithms"] for row in snapshotted.groups)


def test_toolsandbox_initial_condition_uses_pinned_scenario_inputs(tmp_path):
    root = tmp_path / "results"
    runs = [
        _write_run(root, "c" * 32, environment="toolsandbox", task_id="scenario.test", algorithm="greedy"),
        _write_run(root, "d" * 32, environment="toolsandbox", task_id="scenario.test", algorithm="beam"),
    ]
    for run in runs:
        path = run / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata.pop("initial_state", None)
        path.write_text(json.dumps(metadata), encoding="utf-8")

    tables = Analyzer().summarize(_load(root, runs))
    assert len(tables.groups) == 2
    assert all(row["directly_comparable_algorithms"] for row in tables.groups)


def test_toolsandbox_direct_baseline_and_scored_step_limit_are_kept(tmp_path):
    root = tmp_path / "results"
    run = _write_run(
        root,
        "c" * 32,
        environment="toolsandbox",
        task_id="scenario.direct",
        algorithm="direct",
        status="stopped",
        success=None,
        score=0.4,
    )
    metadata_path = run / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["search_parameters"] = {"mode": "direct_agent", "max_steps": 4, "candidate_gate": "none"}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    config_path = run / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["planner"] = {"type": "direct", "max_paths": 1, "max_steps": 4}
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    record = _load(root, [run])[0]
    row = Analyzer().summarize([record]).runs[0]
    assert row["analysis_eligible"] is True
    assert row["algorithm"] == "direct"
    assert row["execution_status"] == "stopped"
    assert row["toolsandbox_raw_score"] == 0.4


def test_single_budget_level_is_reported_as_a_point_without_effect_claim(analysis_fixture):
    root, paths = analysis_fixture
    record = _load(root, [paths[0]])[0]
    tables = Analyzer().summarize([record])
    assert len(tables.budget_points) == 1
    point = tables.budget_points[0]
    assert point["max_total_tokens"] == 1000
    assert point["value"] == 1.0 and point["sample_count"] == 1
    assert point["estimable"] is False
    output = ReportWriter(root).write(tables, [record])
    svg = (output / "budget-effect.svg").read_text(encoding="utf-8")
    notes = (output / "research-notes.md").read_text(encoding="utf-8")
    assert "1000" in svg and "Single level" in svg and "not estimable" in svg
    assert "m3.multi-step.dependency-001" in svg and "n=1" in svg and "Mini" in svg
    assert "difference not estimable" in notes


def _relabel_run(run_dir: Path) -> None:
    old_id = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))["run_id"]
    new_id = run_dir.name
    for filename in ("metadata.json", "result.json", "trajectory.jsonl"):
        path = run_dir / filename
        path.write_text(path.read_text(encoding="utf-8").replace(old_id, new_id), encoding="utf-8")
