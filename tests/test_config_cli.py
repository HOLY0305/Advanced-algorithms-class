from __future__ import annotations

import json
from pathlib import Path

import yaml

import agent_eval.cli as cli
from agent_eval.config import ConfigError, load_config, resolve_api_key
from agent_eval.model import ModelError
from tests._support import FakeModel, response


def _config_copy(tmp_path: Path) -> Path:
    source = Path(__file__).resolve().parents[1] / "configs" / "m1.yaml"
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["model"]["base_url"] = "http://127.0.0.1:18028/v1"
    data["run"]["results_root"] = str(tmp_path / "results")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def test_valid_config_and_redacted_snapshot(run_config) -> None:
    assert run_config.model_alias == "route-a1-qwen3-vl-8b"
    assert run_config.max_paths == 1
    assert run_config.results_root.name == "results"
    snapshot = str(run_config.snapshot()).lower()
    assert "api_key_env" in snapshot
    assert "M1-API-KEY-SENTINEL" not in snapshot


def test_diversified_candidate_method_and_exp03_subset_are_explicit_and_bounded(tmp_path) -> None:
    source = Path(__file__).resolve().parents[1] / "configs" / "m3-greedy.yaml"
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["planner"]["candidate_method"] = "diversified"
    data["planner"]["finish_policy"] = "public_error_recheck_once"
    data["environment"] = {
        "type": "toolsandbox",
        "scenario_seed": 0,
        "subset_config": "configs/exp03-toolsandbox-subset.yaml",
    }
    data["task"]["task_id"] = "turn_on_location_low_battery_mode"
    path = tmp_path / "exp03.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    config = load_config(path)
    assert config.candidate_method == "diversified"
    assert config.finish_policy == "public_error_recheck_once"
    assert config.toolsandbox_subset_config == "configs/exp03-toolsandbox-subset.yaml"
    snapshot = config.snapshot()
    assert snapshot["planner"]["candidate_method"] == "diversified"
    assert snapshot["environment"]["subset_config"] == "configs/exp03-toolsandbox-subset.yaml"

    valid_data = yaml.safe_load(path.read_text(encoding="utf-8"))
    for field, value in (("candidate_method", "future-mode"), ("finish_policy", "always-recheck")):
        invalid = yaml.safe_load(yaml.safe_dump(valid_data))
        invalid["planner"][field] = value
        path.write_text(yaml.safe_dump(invalid), encoding="utf-8")
        try:
            load_config(path)
            assert False, f"unknown {field} should fail"
        except ConfigError as exc:
            assert field in str(exc)

    invalid = yaml.safe_load(yaml.safe_dump(valid_data))
    invalid["environment"]["subset_config"] = "configs/nested/exp03.yaml"
    path.write_text(yaml.safe_dump(invalid), encoding="utf-8")
    try:
        load_config(path)
        assert False, "nested subset path should fail"
    except ConfigError as exc:
        assert "subset_config" in str(exc)


def test_config_rejects_missing_unknown_and_invalid_values(tmp_path) -> None:
    config_path = _config_copy(tmp_path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    del data["model"]["alias"]
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    try:
        load_config(config_path)
        assert False, "missing alias should fail"
    except ConfigError as exc:
        assert "model.alias" in str(exc)

    data = yaml.safe_load((_config_copy(tmp_path)).read_text(encoding="utf-8"))
    data["budget"]["max_llm_requests"] = True
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    try:
        load_config(config_path)
        assert False, "boolean budget should fail"
    except ConfigError as exc:
        assert "positive integer" in str(exc)

    data["model"]["api_key"] = "must-not-be-accepted"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    try:
        load_config(config_path)
        assert False, "unknown secret field should fail"
    except ConfigError as exc:
        assert "model.api_key" in str(exc)


def test_missing_key_is_reported_without_value(run_config, monkeypatch) -> None:
    monkeypatch.delenv(run_config.api_key_env, raising=False)
    try:
        resolve_api_key(run_config)
        assert False, "missing key should fail"
    except ConfigError as exc:
        assert run_config.api_key_env in str(exc)
        assert "secret" not in str(exc)


def test_init_success_is_redacted_and_does_not_create_run(tmp_path, monkeypatch, capsys) -> None:
    config_path = _config_copy(tmp_path)
    sentinel = "M1-API-KEY-SENTINEL"
    monkeypatch.setenv("AGENT_EVAL_MODEL_API_KEY", sentinel)

    monkeypatch.setattr(cli.ModelAdapter, "check_connection", lambda self: {"alias": self.model_alias, "base_url": self.base_url})
    monkeypatch.setattr(cli.ModelAdapter, "count_input_tokens", lambda self, messages, tools, seed: 23)
    status = cli.main(["init", "--config", str(config_path)])
    captured = capsys.readouterr()
    assert status == 0
    assert sentinel not in captured.out + captured.err
    assert '"token_preflight_available": true' in captured.out
    assert not (tmp_path / "results" / "runs").exists()


def test_init_connection_error_has_safe_exit_and_no_run(tmp_path, monkeypatch, capsys) -> None:
    config_path = _config_copy(tmp_path)
    monkeypatch.setenv("AGENT_EVAL_MODEL_API_KEY", "M1-API-KEY-SENTINEL")

    def fail_connection(self):
        raise ModelError("model_connection_error", "cannot connect to model service")

    monkeypatch.setattr(cli.ModelAdapter, "check_connection", fail_connection)
    status = cli.main(["init", "--config", str(config_path)])
    captured = capsys.readouterr()
    assert status == 3
    assert "model_connection_error" in captured.err
    assert "M1-API-KEY-SENTINEL" not in captured.out + captured.err
    assert not (tmp_path / "results" / "runs").exists()


def test_cli_missing_key_and_invalid_override_do_not_start_run(tmp_path, monkeypatch, capsys) -> None:
    config_path = _config_copy(tmp_path)
    monkeypatch.delenv("AGENT_EVAL_MODEL_API_KEY", raising=False)
    status = cli.main(["run", "--config", str(config_path)])
    assert status == 2
    assert not (tmp_path / "results" / "runs").exists()

    monkeypatch.setenv("AGENT_EVAL_MODEL_API_KEY", "M1-API-KEY-SENTINEL")
    status = cli.main(["run", "--config", str(config_path), "--max-steps", "0"])
    captured = capsys.readouterr()
    assert status == 2
    assert "max_steps" in captured.err
    assert "M1-API-KEY-SENTINEL" not in captured.out + captured.err
    assert not (tmp_path / "results" / "runs").exists()


def test_run_cli_saves_four_files_without_leaking_environment_key(tmp_path, monkeypatch, capsys) -> None:
    config_path = _config_copy(tmp_path)
    sentinel = "M1-API-KEY-SENTINEL"
    monkeypatch.setenv("AGENT_EVAL_MODEL_API_KEY", sentinel)
    fake_model = FakeModel([response(finish_reason="stop", content="尚未完成。")])
    monkeypatch.setattr(cli, "_make_model", lambda config, api_key: fake_model)

    status = cli.main(["run", "--config", str(config_path)])
    captured = capsys.readouterr()
    assert status == 0
    assert sentinel not in captured.out + captured.err
    summary = json.loads(captured.out)
    assert summary["execution_status"] == "completed"
    assert summary["task_success"] is False
    run_dir = Path(summary["run_dir"])
    assert {path.name for path in run_dir.iterdir()} == {
        "config.yaml",
        "metadata.json",
        "trajectory.jsonl",
        "result.json",
    }
    assert all(sentinel not in path.read_text(encoding="utf-8") for path in run_dir.iterdir())


def test_exp08_candidate_gate_and_direct_config(tmp_path) -> None:
    source = Path(__file__).resolve().parents[1] / "configs" / "m3-greedy.yaml"
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["planner"]["candidate_gate"] = "schema_only"
    path = tmp_path / "exp08.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    schema_only = load_config(path)
    assert schema_only.candidate_gate == "schema_only"
    assert schema_only.snapshot()["planner"]["candidate_gate"] == "schema_only"

    data["planner"]["candidate_gate"] = "evidence_v2"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    assert load_config(path).candidate_gate == "evidence_v2"

    data["planner"]["candidate_gate"] = "unknown-gate"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    try:
        load_config(path)
        assert False, "unknown candidate gate should fail"
    except ConfigError as exc:
        assert "candidate_gate" in str(exc)

    data["planner"] = {"type": "direct", "max_paths": 1, "max_steps": 4}
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    direct = load_config(path)
    assert direct.planner_type == "direct"
    assert direct.branch_factor is None
    assert direct.max_steps == 4
