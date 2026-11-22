from __future__ import annotations

import json
from dataclasses import replace

from agent_eval.environments.mini import MiniEnvironmentAdapter
from agent_eval.planning.greedy import GreedyPlanner
from agent_eval.recording import RunRecorder
from agent_eval.workflow import _DIRECT_AGENT_PROMPT, run_workflow
from tests._support import FakeModel, response


def _search_config(config, gate: str):
    return replace(
        config,
        task_id="m3.multi-step.dependency-001",
        planner_type="greedy",
        branch_factor=1,
        beam_width=1,
        max_depth=1,
        max_steps=1,
        candidate_method="independent",
        candidate_gate=gate,
    )


def _run(config, responses):
    environment = MiniEnvironmentAdapter()
    task = environment.load_task(config.task_id)
    recorder = RunRecorder(config.results_root)
    context = recorder.create(config, task)
    model = FakeModel(responses)
    result = run_workflow(config, context.run_id, task, environment, GreedyPlanner(model), recorder)
    trace = [
        json.loads(line)
        for line in (context.run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return result, trace, model


def test_schema_only_and_evidence_gate_share_candidate_generation(run_config) -> None:
    proposed = response(tool="lookup_contacts", arguments='{"query":"not-a-public-contact"}', call_id="lookup")
    heuristic = response(finish_reason="stop", content='{"score":0.2,"rationale":"公开观察尚未完成任务"}')

    schema_result, schema_trace, schema_model = _run(
        _search_config(run_config, "schema_only"), [proposed, heuristic]
    )
    evidence_result, evidence_trace, evidence_model = _run(
        _search_config(run_config, "evidence_v2"), [proposed]
    )

    schema_assessment = next(event for event in schema_trace if event["event_type"] == "candidate_assessment")
    evidence_assessment = next(event for event in evidence_trace if event["event_type"] == "candidate_assessment")
    assert schema_assessment["payload"]["gate"] == "schema_only"
    assert schema_assessment["payload"]["accepted"] is True
    assert schema_assessment["payload"]["reason"] == "schema_valid"
    assert evidence_assessment["payload"]["gate"] == "evidence_v2"
    assert evidence_assessment["payload"]["accepted"] is False
    assert evidence_assessment["payload"]["reason"] == "unsupported_parameter"
    assert schema_model.requests[0]["messages"] == evidence_model.requests[0]["messages"]
    assert schema_model.requests[0]["tools"] == evidence_model.requests[0]["tools"]
    assert schema_result.search_metrics["all_exploration_cost"]["tool_executions"] == 1
    assert evidence_result.search_metrics["all_exploration_cost"]["tool_executions"] == 0


def test_evidence_gate_accepts_publicly_grounded_tool_action(run_config) -> None:
    result, trace, _ = _run(
        _search_config(run_config, "evidence_v2"),
        [
            response(tool="lookup_contacts", arguments='{"query":"周宁"}', call_id="lookup"),
            response(finish_reason="stop", content='{"score":0.7,"rationale":"查询结果与公开任务一致"}'),
        ],
    )
    assessment = next(event for event in trace if event["event_type"] == "candidate_assessment")
    assert assessment["payload"]["accepted"] is True
    assert assessment["payload"]["reason"] == "accepted"
    assert result.search_metrics["all_exploration_cost"]["tool_executions"] == 1


def test_direct_baseline_uses_short_tot_prompt_without_search(run_config) -> None:
    direct = replace(
        run_config,
        task_id="m3.multi-step.dependency-001",
        planner_type="direct",
        max_paths=1,
        max_steps=4,
        branch_factor=None,
        beam_width=None,
        max_depth=None,
        candidate_gate="none",
    )
    result, trace, model = _run(direct, [response(finish_reason="stop", content="任务已处理。")])
    assert result.execution_status == "completed"
    assert model.requests[0]["messages"][0]["content"] == _DIRECT_AGENT_PROMPT
    assert not any(event["event_type"] in {"node_created", "heuristic_response", "candidate_assessment"} for event in trace)
    initialized = next(event for event in trace if event["event_type"] == "run_initialized")
    assert initialized["payload"]["planner"] == "direct"
