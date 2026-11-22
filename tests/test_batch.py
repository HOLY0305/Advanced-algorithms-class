from __future__ import annotations

import json
import csv
from pathlib import Path

import pytest
import yaml

import agent_eval.cli as cli
import agent_eval.batch as batch_module
from agent_eval.batch import BatchError, BatchRunner, RunExecution, load_batch_spec
from agent_eval.analysis.reader import RunReader
from tests._support import FakeModel, response


def _write_batch_config(tmp_path: Path, *, tasks=None, algorithms=None, seeds=None, budgets=None) -> Path:
    source = Path(__file__).resolve().parents[1] / "configs" / "m3-greedy.yaml"
    (tmp_path / "base.yaml").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    data = {
        "base_config": "base.yaml",
        "batch": {
            "schema_version": 1,
            "tasks": tasks or ["m3.multi-step.dependency-001"],
            "algorithms": algorithms or ["greedy"],
            "planner_parameter_sets": [{"branch_factor": 1, "beam_width": 2, "max_depth": 3}],
            "budgets": budgets or [{"max_total_tokens": 200, "max_llm_requests": 4, "max_tool_executions": 3}],
            "seeds": seeds or [17],
            "results_root": str(tmp_path / "results"),
        },
    }
    path = tmp_path / "batch.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_batch_expansion_is_ordered_cartesian_product(tmp_path) -> None:
    path = _write_batch_config(
        tmp_path,
        tasks=["task-a", "task-b"],
        algorithms=["greedy", "beam"],
        seeds=[3, 5],
    )
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["batch"]["planner_parameter_sets"].append({"branch_factor": 3, "beam_width": 1, "max_depth": 2})
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    spec = load_batch_spec(path, project_root=tmp_path)
    assert len(spec.combinations) == 2 * 2 * 2 * 1 * 2
    assert [
        (item.config.task_id, item.config.planner_type, item.config.seed)
        for item in spec.combinations[:5]
    ] == [
        ("task-a", "greedy", 3),
        ("task-a", "greedy", 5),
        ("task-a", "greedy", 3),
        ("task-a", "greedy", 5),
        ("task-a", "beam", 3),
    ]
    assert spec.combinations[0].config.results_root == (tmp_path / "results").resolve()
    assert spec.combinations[0].combination_id == "combo-000001"


def test_batch_supports_direct_single_path_baseline(tmp_path) -> None:
    path = _write_batch_config(tmp_path, algorithms=["direct"])
    spec = load_batch_spec(path, project_root=tmp_path)
    direct = spec.combinations[0].config
    assert direct.planner_type == "direct"
    assert direct.branch_factor is None
    assert direct.beam_width is None
    assert direct.max_depth is None
    assert direct.max_steps == 3
    assert direct.candidate_gate == "none"


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda batch: batch.update(algorithms=["greedy", "greedy"]), "duplicates"),
        (lambda batch: batch.update(seeds=[True]), "integer"),
        (lambda batch: batch.update(budgets=[{"max_total_tokens": True, "max_llm_requests": 3, "max_tool_executions": 3}]), "positive integer"),
    ],
)
def test_batch_config_rejects_duplicate_or_invalid_dimension(tmp_path, mutation, message) -> None:
    path = _write_batch_config(tmp_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutation(data["batch"])
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(BatchError, match=message):
        load_batch_spec(path, project_root=tmp_path)


def test_batch_runner_is_serial_and_continues_after_task_and_technical_failures(tmp_path) -> None:
    path = _write_batch_config(tmp_path, tasks=["task-a", "task-b"], seeds=[1, 2])
    spec = load_batch_spec(path, project_root=tmp_path)
    active = 0
    max_active = 0
    calls: list[tuple[str, int, str]] = []
    run_index = 0

    def run_one(config, batch_id):
        nonlocal active, max_active, run_index
        active += 1
        max_active = max(max_active, active)
        run_index += 1
        calls.append((config.task_id, config.seed, "start"))
        try:
            if run_index == 2:
                return RunExecution("completed", "normal-failure-run", "runs/normal-failure-run", "agent_finished")
            if run_index == 3:
                raise RuntimeError("injected technical fault")
            run_id = f"run-{run_index}"
            return RunExecution("completed", run_id, f"runs/{run_id}", "agent_finished")
        finally:
            calls.append((config.task_id, config.seed, "end"))
            active -= 1

    result = BatchRunner(spec, run_one).run()
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert result.status == "completed"
    assert max_active == 1
    assert len([event for event in calls if event[2] == "start"]) == len(spec.combinations)
    assert all(calls[index][2] == "start" and calls[index + 1][2] == "end" for index in range(0, len(calls), 2))
    assert [item["status"] for item in manifest["items"]] == ["completed", "completed", "error", "completed"]
    assert manifest["items"][1]["termination_reason"] == "agent_finished"
    assert manifest["items"][2]["error_type"] == "RuntimeError"
    assert manifest["items"][2]["error_phase"] == "run_item"
    assert manifest["items"][3]["run_id"] == "run-4"
    assert manifest["planned_item_count"] == 4
    assert not list(result.manifest_path.parent.glob(".manifest-*.tmp"))


def test_batch_manifest_replace_retries_transient_permission_error(tmp_path, monkeypatch) -> None:
    destination = tmp_path / "manifest.json"
    manifest = {"status": "running", "items": [{"status": "completed"}]}
    replace = batch_module.os.replace
    calls = 0

    def fail_once(source, target):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise PermissionError("temporary Windows sharing violation")
        replace(source, target)

    monkeypatch.setattr(batch_module.os, "replace", fail_once)
    BatchRunner._write_manifest(destination, manifest)

    assert calls == 2
    assert json.loads(destination.read_text(encoding="utf-8")) == manifest
    assert not list(tmp_path.glob(".manifest-*.tmp"))


def test_batch_interrupt_marks_current_and_remaining_items(tmp_path) -> None:
    spec = load_batch_spec(_write_batch_config(tmp_path, tasks=["task-a", "task-b"]), project_root=tmp_path)

    def interrupt(config, batch_id):
        raise KeyboardInterrupt

    result = BatchRunner(spec, interrupt).run()
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert result.status == "partial"
    assert result.stop_reason == "interrupted"
    assert [item["status"] for item in manifest["items"]] == ["interrupted", "not_started"]
    assert manifest["stop_reason"] == "interrupted"


def test_batch_cli_runs_fresh_miniruns_with_unique_ids_and_analyzer_reads_manifest(tmp_path, monkeypatch, capsys) -> None:
    path = _write_batch_config(
        tmp_path,
        tasks=["m3.multi-step.dependency-001", "m3.state-dependency.network-on-001"],
        seeds=[11, 13],
        budgets=[
            {"max_total_tokens": 200, "max_llm_requests": 4, "max_tool_executions": 3},
            {"max_total_tokens": 250, "max_llm_requests": 5, "max_tool_executions": 4},
        ],
    )
    historical_dir = tmp_path / "results" / "runs" / "historic-run"
    historical_dir.mkdir(parents=True)
    historical_file = historical_dir / "keep.txt"
    historical_file.write_text("preserve existing run data", encoding="utf-8")
    historical_before = historical_file.read_bytes()
    monkeypatch.setenv("AGENT_EVAL_MODEL_API_KEY", "M6-API-KEY-SENTINEL")
    make_calls = []
    environments = []
    original_environment_factory = cli._make_environment

    def make_environment(config):
        environment = original_environment_factory(config)
        environments.append(environment)
        return environment

    def make_model(config, api_key):
        make_calls.append((config.task_id, config.seed, config.max_total_tokens, api_key))
        return FakeModel([
            response(finish_reason="stop", content="任务未完成。"),
            response(finish_reason="stop", content='{"score":0.1,"rationale":"没有观察到完成动作"}'),
        ])

    monkeypatch.setattr(cli, "_make_model", make_model)
    monkeypatch.setattr(cli, "_make_environment", make_environment)
    status = cli.main(["batch", "--config", str(path)])
    captured = capsys.readouterr()
    assert status == 0
    assert "M6-API-KEY-SENTINEL" not in captured.out + captured.err
    summary = json.loads(captured.out)
    manifest_path = Path(summary["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert summary["status"] == manifest["status"] == "completed"
    assert len(make_calls) == 8
    assert len({id(environment) for environment in environments}) == 8
    assert all(call[3] == "M6-API-KEY-SENTINEL" for call in make_calls)
    run_ids = [item["run_id"] for item in manifest["items"]]
    assert len(set(run_ids)) == len(run_ids) == 8
    assert "historic-run" not in run_ids
    assert historical_file.read_bytes() == historical_before
    assert len({item["combination_id"] for item in manifest["items"]}) == 8
    for item in manifest["items"]:
        run_dir = manifest_path.parents[2] / item["run_path"]
        assert run_dir.is_dir()
        assert {path.name for path in run_dir.iterdir()} == {
            "config.yaml", "metadata.json", "trajectory.jsonl", "result.json"
        }
        assert json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))["batch_id"] == summary["batch_id"]
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        assert result["execution_status"] == "completed"
        assert result["task_success"] is False
        assert result["metrics"]["llm_requests"] == 2
        assert result["metrics"]["tokens"]["total"] == 24
        saved_config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        assert saved_config["budget"]["max_total_tokens"] in {200, 250}
        assert "M6-API-KEY-SENTINEL" not in "".join(path.read_text(encoding="utf-8") for path in run_dir.iterdir())

    reader = RunReader()
    analyzed_ids, issues = reader.read_batch(manifest_path)
    assert analyzed_ids == run_ids
    assert not issues
    assert all(reader.read(manifest_path.parents[2] / "runs" / run_id).run_id == run_id for run_id in run_ids)
    analyze_status = cli.main([
        "analyze", "--batch-id", summary["batch_id"], "--results-root", str(manifest_path.parents[2])
    ])
    analyze_output = json.loads(capsys.readouterr().out)
    assert analyze_status == 0
    assert analyze_output["input_run_ids"] == run_ids
    analysis_dir = Path(analyze_output["analysis_dir"])
    analysis_metadata = json.loads((analysis_dir / "metadata.json").read_text(encoding="utf-8"))
    with (analysis_dir / "runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        analysis_rows = list(csv.DictReader(stream))
    assert analysis_metadata["input_run_ids"] == run_ids
    assert [row["run_id"] for row in analysis_rows] == run_ids
    assert analyze_output["excluded_count"] == len(analysis_metadata["excluded"])
