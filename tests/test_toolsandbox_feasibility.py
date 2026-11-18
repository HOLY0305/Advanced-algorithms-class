from __future__ import annotations

import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
VALIDATION_DIR = ROOT / "results" / "validation" / "M2-DEV-01"
WORKER = ROOT / "src" / "probes" / "toolsandbox_worker.py"
TOOL_SANDBOX_PYTHON = (
    VALIDATION_DIR / "toolsandbox-venv" / "Scripts" / "python.exe"
)
PINNED_COMMIT = "c8571d7854316d2e1c5f288e59fe1e34e53f6dd1"
SCENARIO_ID = "cellular_off"
FINAL_MESSAGE = "Cellular service is turned off"


@pytest.fixture(scope="module")
def probe_result() -> dict:
    assert TOOL_SANDBOX_PYTHON.is_file(), (
        "Create the isolated Python 3.11 environment and install "
        "results/validation/M2-DEV-01/toolsandbox-requirements.txt first."
    )
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid.uuid4().hex[:8]
    request = {
        "protocol_version": 1,
        "run_id": run_id,
        "upstream_commit": PINNED_COMMIT,
        "scenario_id": SCENARIO_ID,
        "tool": "set_cellular_service_status",
        "arguments": {"on": False},
        "terminal_message": FINAL_MESSAGE,
    }
    completed = subprocess.run(
        [str(TOOL_SANDBOX_PYTHON), str(WORKER)],
        input=json.dumps(request),
        capture_output=True,
        check=False,
        cwd=VALIDATION_DIR / "vendor" / "ToolSandbox",
        text=True,
        timeout=180,
    )
    evidence_path = VALIDATION_DIR / f"probe-run-{run_id}.json"
    if completed.returncode:
        evidence_path.write_text(
            json.dumps(
                {
                    "request": request,
                    "returncode": completed.returncode,
                    "stdout": completed.stdout,
                    "stderr": completed.stderr,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        pytest.fail(
            f"ToolSandbox worker failed ({completed.returncode}); "
            f"evidence: {evidence_path}\n{completed.stdout}\n{completed.stderr}"
        )

    response = json.loads(completed.stdout)
    assert response["ok"], response
    evidence = {"request": request, **response}
    evidence_path.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return response["result"]


def test_official_source_scenario_and_tool_execution(probe_result: dict) -> None:
    source = probe_result["official_source"]
    action = probe_result["m2_a1"]["action"]
    assert source["commit"] == PINNED_COMMIT
    assert source["working_tree_clean"]
    assert source["scenario_id"] == SCENARIO_ID
    assert set(probe_result["initial_state"]["tool_allow_list"]) == {
        "set_cellular_service_status",
        "end_conversation",
    }
    assert "on: bool" in probe_result["initial_state"]["tool_signature"]
    assert action["cellular_before"] is True
    assert action["cellular_after"] is False
    assert action["tool_trace"]
    assert probe_result["m2_a1"]["official_tool_executed"]


def test_reset_rebuild_and_replay_are_deterministic(probe_result: dict) -> None:
    reset = probe_result["m2_a2"]
    assert reset["state_changed"]
    assert reset["restored_to_s0"]
    assert reset["same_observation_trace_and_state"]
    assert reset["replayed_path_score"]["similarity"] == 1.0


def test_ab_context_state_and_history_are_isolated(probe_result: dict) -> None:
    branches = probe_result["m2_a3"]
    isolated = branches["isolation"]
    assert isolated["execution_contexts_distinct"]
    assert isolated["internal_database_maps_distinct"]
    assert isolated["database_objects_distinct"]
    assert isolated["interactive_consoles_distinct"]
    assert isolated["B_unchanged_by_A"]
    assert isolated["A_unchanged_by_B_evaluation"]
    assert isolated["A_cellular"] is False
    assert isolated["B_cellular"] is True
    assert isolated["B_tool_trace_empty"]
    assert branches["A_trajectory"] != branches["B_trajectory"]


def test_official_evaluation_is_stable_for_selected_path(probe_result: dict) -> None:
    evaluation = probe_result["m2_a4"]
    evaluator_source = probe_result["official_source"]["evaluator_source"]
    assert "vendor\\ToolSandbox\\tool_sandbox\\common\\evaluation.py" in (
        evaluator_source
    )
    assert evaluation["A_score_before_B"]["evaluator"] == (
        "scenario.evaluation.evaluate"
    )
    assert evaluation["A_score_before_B"]["similarity"] == 1.0
    assert evaluation["B_score"]["similarity"] < 1.0
    assert evaluation["A_score_unchanged_after_B"]
    assert evaluation["A_replay_score_matches"]
    assert evaluation["A_score_before_B"]["milestone_mapping"] == (
        evaluation["independent_A_replay_score"]["milestone_mapping"]
    )


def test_python_311_worker_uses_json_subprocess_protocol(probe_result: dict) -> None:
    assert sys.version_info[:2] == (3, 11)
    assert probe_result["protocol_version"] == 1
    assert probe_result["worker_python"].startswith("3.11.")
    assert probe_result["worker_executable"].endswith(
        "toolsandbox-venv\\Scripts\\python.exe"
    )
