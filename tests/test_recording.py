from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent_eval.recording as recording_module
from agent_eval.environments.mini import MiniEnvironmentAdapter
from agent_eval.recording import RecordingError, RunRecorder
from agent_eval.schemas import RunResult


def _task_and_env():
    environment = MiniEnvironmentAdapter()
    return environment, environment.load_task("m1.contact-network-message.v1")


def test_four_files_are_linked_and_key_is_not_persisted(run_config) -> None:
    environment, task = _task_and_env()
    recorder = RunRecorder(run_config.results_root)
    context = recorder.create(run_config, task)
    assert len(context.run_id) == 32
    assert {path.name for path in context.run_dir.iterdir()} == {
        "config.yaml",
        "metadata.json",
        "trajectory.jsonl",
        "result.json",
    }
    initial = json.loads((context.run_dir / "result.json").read_text(encoding="utf-8"))
    metadata = json.loads((context.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert initial["execution_status"] == "running"
    assert metadata["run_id"] == context.run_id

    recorder.append("test_event", 1, {"safe": True}, usage={"known": True})
    result = RunResult(
        run_id=context.run_id,
        execution_status="completed",
        termination_reason="agent_finished",
        selected_node_id="main",
        task_success=False,
        native_score=0.0,
        evaluation={"evaluator": "mini.v1", "failure_reasons": ["message_not_sent"]},
        metrics={"llm_requests": 1},
    )
    recorder.finalize(result)
    final = json.loads((context.run_dir / "result.json").read_text(encoding="utf-8"))
    event = json.loads((context.run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert final["run_id"] == event["run_id"] == metadata["run_id"]
    assert final["execution_status"] == "completed"
    assert event["sequence"] == 1
    snapshot = (context.run_dir / "config.yaml").read_text(encoding="utf-8").lower()
    assert "api_key_env:" in snapshot
    assert "m1-api-key-sentinel" not in snapshot


def test_each_run_gets_a_new_id_and_never_overwrites(run_config) -> None:
    environment, task = _task_and_env()
    recorder = RunRecorder(run_config.results_root)
    first = recorder.create(run_config, task)
    sentinel = "preserve-this-existing-result"
    (first.run_dir / "result.json").write_text(sentinel, encoding="utf-8")
    second = RunRecorder(run_config.results_root).create(run_config, task)
    assert first.run_id != second.run_id
    assert (first.run_dir / "result.json").read_text(encoding="utf-8") == sentinel


def test_existing_run_id_collision_retries_without_reuse(run_config, monkeypatch) -> None:
    environment, task = _task_and_env()
    run_parent = run_config.results_root / "runs"
    run_parent.mkdir(parents=True)
    (run_parent / ("a" * 32)).mkdir()
    values = iter((SimpleNamespace(hex="a" * 32), SimpleNamespace(hex="b" * 32)))
    monkeypatch.setattr(recording_module.uuid, "uuid4", lambda: next(values))
    context = RunRecorder(run_config.results_root).create(run_config, task)
    assert context.run_id == "b" * 32
    assert not list((run_parent / ("a" * 32)).iterdir())


def test_finalizer_rejects_mismatched_run_id(run_config) -> None:
    environment, task = _task_and_env()
    recorder = RunRecorder(run_config.results_root)
    recorder.create(run_config, task)
    result = RunResult("different", "completed", "agent_finished", "main", False, 0.0, None, {})
    with pytest.raises(RecordingError):
        recorder.finalize(result)
