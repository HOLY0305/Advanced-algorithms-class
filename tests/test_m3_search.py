from __future__ import annotations

import json
from dataclasses import replace

import pytest

from agent_eval.config import load_config
from agent_eval.environments.mini import MiniEnvironmentAdapter
from agent_eval.planning.beam import retain_beam
from agent_eval.planning.candidates import HeuristicResponseError, parse_heuristic
from agent_eval.planning.greedy import GreedyPlanner
from agent_eval.recording import RunRecorder
from agent_eval.schemas import ToolAction
from agent_eval.workflow import _derived_seed, run_workflow
from tests._support import FakeModel, response


def _m3_config(run_config, *, planner_type="greedy", branch_factor=2, beam_width=2, max_depth=4, **limits):
    limits.setdefault("max_total_tokens", 64000)
    limits.setdefault("max_llm_requests", 48)
    limits.setdefault("max_tool_executions", 32)
    return replace(
        run_config,
        task_id="m3.multi-step.dependency-001",
        planner_type=planner_type,
        branch_factor=branch_factor,
        beam_width=beam_width,
        max_depth=max_depth,
        max_steps=max_depth,
        **limits,
    )


def _heuristic(score: float, rationale: str = "基于公开观察的进展估值"):
    return response(finish_reason="stop", content=json.dumps({"score": score, "rationale": rationale}, ensure_ascii=False))


def _run(config, responses):
    environment = MiniEnvironmentAdapter()
    task = environment.load_task(config.task_id)
    recorder = RunRecorder(config.results_root)
    context = recorder.create(
        config,
        task,
        metadata_extra={
            "algorithm": config.planner_type,
            "task_instance_id": task.task_instance_id,
            "task_dataset_version": "1",
            "search_parameters": {
                "branch_factor": config.branch_factor,
                "beam_width": config.beam_width,
                "max_depth": config.max_depth,
                "candidate_method": config.candidate_method,
                "candidate_strategy_version": (
                    "evidence-gated-sequential-v1"
                    if config.candidate_method == "diversified"
                    else "independent-v1"
                ),
                "finish_policy": config.finish_policy,
            },
            "evaluator_id": "mini.v1",
        },
    )
    model = responses if hasattr(responses, "complete") else FakeModel(responses)
    result = run_workflow(config, context.run_id, task, environment, GreedyPlanner(model), recorder)
    return result, context.run_dir, model


def test_m3_config_parsing_and_snapshot() -> None:
    from pathlib import Path

    config_dir = Path(__file__).resolve().parents[1] / "configs"
    greedy = load_config(config_dir / "m3-greedy.yaml")
    beam = load_config(config_dir / "m3-beam.yaml")
    assert greedy.planner_type == "greedy"
    assert beam.planner_type == "beam"
    assert (greedy.branch_factor, greedy.beam_width, greedy.max_depth) == (2, 2, 4)
    assert greedy.snapshot()["planner"] == {
        "type": "greedy", "branch_factor": 2, "beam_width": 2, "max_depth": 4,
        "candidate_method": "independent", "finish_policy": "original",
    }
    assert (greedy.candidate_method, greedy.finish_policy) == ("independent", "original")
    assert beam.snapshot()["budget"] == greedy.snapshot()["budget"]


def test_diversified_method_keeps_two_valid_beam_paths_and_uses_same_generator_as_greedy(run_config) -> None:
    def responses_for_root():
        return [
            response(tool="lookup_contacts", arguments='{"query":"周宁"}', call_id="lookup"), _heuristic(.8),
            response(tool="get_network_status", arguments="{}", call_id="status"), _heuristic(.7),
        ]

    greedy_config = _m3_config(
        run_config, planner_type="greedy", branch_factor=2, beam_width=1, max_depth=1,
        candidate_method="diversified",
    )
    beam_config = _m3_config(
        run_config, planner_type="beam", branch_factor=2, beam_width=2, max_depth=2,
        candidate_method="diversified",
    )
    greedy, _, greedy_model = _run(greedy_config, responses_for_root())
    beam, beam_dir, beam_model = _run(
        beam_config,
        [
            *responses_for_root(),
            response(tool="get_network_status", arguments="{}", call_id="status-after-lookup"), _heuristic(.6),
            response(tool="enable_network", arguments="{}", call_id="enable-after-lookup"), _heuristic(.5),
            response(tool="get_network_status", arguments="{}", call_id="status-after-status"), _heuristic(.7),
            response(tool="enable_network", arguments="{}", call_id="enable-after-status"), _heuristic(.4),
        ],
    )

    assert greedy.execution_status == beam.execution_status == "completed"
    assert [request_item["tools"] for request_item in greedy_model.requests[:3:2]] == [
        request_item["tools"] for request_item in beam_model.requests[:3:2]
    ]
    assert [request_item["messages"] for request_item in greedy_model.requests[:3:2]] == [
        request_item["messages"] for request_item in beam_model.requests[:3:2]
    ]
    trace = [json.loads(line) for line in (beam_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    root_candidates = [event for event in trace if event["event_type"] == "candidate_assessment" and event["node_id"] == "n0000"]
    assert len(root_candidates) == 2
    assert all(event["payload"]["accepted"] for event in root_candidates)
    contexts = [
        event for event in trace
        if event["event_type"] == "model_context" and event["payload"]["phase"] == "candidate"
        and event["node_id"] in {"n0001", "n0002"}
    ]
    assert {event["node_id"] for event in contexts} == {"n0001", "n0002"}
    assert len(contexts) == 4
    for event in contexts:
        assert any(message["role"] == "tool" for message in event["payload"]["messages"])
        if event["payload"]["messages"][-1]["role"] == "system":
            omitted_name = json.loads(event["payload"]["messages"][-1]["content"].split("签名：", 1)[1])[0].split("\u0000", 1)[0]
            assert all(tool["function"]["name"] != omitted_name for tool in event["payload"]["tools"])
    assert beam.search_metrics["candidate_nodes_created"] == 6
    assert beam.search_metrics["nodes_expanded"] == 3
    assert beam.search_metrics["nodes_pruned"] == 2
    assert beam.search_metrics["all_exploration_cost"]["tool_executions"] == 6
    assert beam.search_metrics["all_exploration_cost"]["llm_requests"] == len(beam_model.requests) == 12
    assert beam.search_metrics["all_exploration_cost"]["tokens"] == 12 * 12
    assert beam.search_metrics["candidate_quality"]["strategy_version"] == "evidence-gated-sequential-v1"
    assert all("target_contact_id" not in json.dumps(event["payload"], ensure_ascii=False) for event in contexts)


def test_diversified_rejects_fabricated_contact_id_and_allows_no_alternative(run_config) -> None:
    config = _m3_config(
        run_config, planner_type="beam", branch_factor=2, beam_width=2, max_depth=1,
        candidate_method="diversified",
    )
    result, run_dir, model = _run(
        config,
        [
            response(tool="lookup_contacts", arguments='{"query":"周宁"}', call_id="lookup"), _heuristic(.8),
            response(
                tool="send_simulated_message",
                arguments='{"contact_id":"contact-999","text":"我已到门口。"}',
                call_id="fabricated-send",
            ),
        ],
    )
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    rejected = next(event for event in trace if event["event_type"] == "candidate_rejected")
    assert rejected["payload"]["reason"] == "unsupported_parameter"
    assert rejected["payload"]["path"] == "arguments.contact_id"
    assert result.search_metrics["candidate_nodes_created"] == 1
    assert result.search_metrics["all_exploration_cost"]["tool_executions"] == 1
    assert "lookup_contacts" not in [tool.name for tool in model.requests[2]["tools"]]

    no_alternative, no_alternative_dir, _ = _run(
        config,
        [
            response(tool="lookup_contacts", arguments='{"query":"周宁"}', call_id="lookup"), _heuristic(.8),
            response(finish_reason="stop", content="NO_ALTERNATIVE"),
        ],
    )
    no_alternative_trace = [
        json.loads(line) for line in (no_alternative_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert no_alternative.search_metrics["candidate_nodes_created"] == 1
    assert any(
        event["event_type"] == "candidate_rejected" and event["payload"]["reason"] == "no_alternative_action"
        for event in no_alternative_trace
    )


def test_invalid_json_keeps_legacy_observation_semantics_and_diversified_rejects_before_execution(run_config) -> None:
    legacy = _m3_config(run_config, branch_factor=1, max_depth=1)
    legacy_result, legacy_dir, _ = _run(
        legacy,
        [response(tool="get_network_status", arguments="{not-json", call_id="invalid-json"), _heuristic(.2)],
    )
    legacy_trace = [json.loads(line) for line in (legacy_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert legacy_result.execution_status == "completed"
    assert legacy_result.metrics["tool_executions"] == 0
    assert any(
        event["event_type"] == "tool_observation" and event["payload"].get("executed") is False
        and event["payload"].get("observation", {}).get("error", {}).get("code") == "invalid_arguments"
        for event in legacy_trace
    )

    diversified = _m3_config(
        run_config, branch_factor=1, max_depth=1, candidate_method="diversified",
    )
    diversified_result, diversified_dir, _ = _run(
        diversified,
        [response(tool="get_network_status", arguments="{not-json", call_id="invalid-json")],
    )
    diversified_trace = [
        json.loads(line) for line in (diversified_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert diversified_result.execution_status == "completed"
    assert diversified_result.metrics["tool_executions"] == 0
    assert any(
        event["event_type"] == "candidate_rejected" and event["payload"]["reason"] == "invalid_arguments"
        for event in diversified_trace
    )


def test_public_error_finish_recheck_is_single_budgeted_request_and_not_hidden_evaluation(run_config) -> None:
    config = _m3_config(
        run_config, planner_type="greedy", branch_factor=1, beam_width=1, max_depth=5,
        candidate_method="diversified", finish_policy="public_error_recheck_once",
    )
    result, run_dir, model = _run(
        config,
        [
            response(tool="lookup_contacts", arguments='{"query":"周宁"}', call_id="lookup"), _heuristic(.5),
            response(tool="get_network_status", arguments="{}", call_id="status"), _heuristic(.6),
            response(tool="send_simulated_message", arguments='{"contact_id":"contact-101","text":"我已到门口。"}', call_id="send-failed"), _heuristic(.9),
            response(tool="enable_network", arguments="{}", call_id="enable"), _heuristic(.7),
            response(finish_reason="stop", content="完成"),
            response(tool="send_simulated_message", arguments='{"contact_id":"contact-101","text":"我已到门口。"}', call_id="send-retry"), _heuristic(.9),
        ],
    )
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    failed_send = next(
        event for event in trace
        if event["event_type"] == "tool_observation" and event["payload"].get("tool_name") == "send_simulated_message"
        and event["payload"].get("executed") is True and event["payload"]["observation"].get("ok") is False
    )
    successful_send = [
        event for event in trace
        if event["event_type"] == "tool_observation" and event["payload"].get("tool_name") == "send_simulated_message"
        and event["payload"].get("executed") is True and event["payload"]["observation"].get("ok") is True
    ]
    recovery = next(event for event in trace if event["event_type"] == "finish_recheck_triggered")
    assert failed_send["payload"]["observation"]["ok"] is False
    assert len(successful_send) == 1
    assert recovery["payload"]["unresolved_tool_names"] == ["send_simulated_message"]
    assert recovery["payload"]["unresolved_actions"] == [
        {"tool_name": "send_simulated_message", "arguments": {"contact_id": "contact-101", "text": "我已到门口。"}}
    ]
    # Mini deliberately fails this task after any rejected send attempt; this
    # test checks visible recovery behavior, not a hidden-answer shortcut.
    assert result.task_success is False
    assert result.evaluation["failure_reasons"]
    assert result.search_metrics["finish_rechecks"] == 1
    assert result.metrics["llm_requests"] == len(model.requests) == 11
    assert result.search_metrics["all_exploration_cost"]["llm_requests"] == 11
    assert result.search_metrics["all_exploration_cost"]["tokens"] == 11 * 12
    assert result.search_metrics["selected_path_cost"]["llm_requests"] == 11
    assert result.search_metrics["selected_path_cost"]["tokens"] == 11 * 12
    assert sum(event["event_type"] == "model_usage" for event in trace) == 11
    assert all(
        "milestone" not in json.dumps(event["payload"], ensure_ascii=False).casefold()
        for event in trace if event["event_type"] == "model_context"
    )


def test_finish_recheck_rejects_same_tool_with_different_arguments(run_config) -> None:
    config = _m3_config(
        run_config, planner_type="greedy", branch_factor=1, beam_width=1, max_depth=4,
        finish_policy="public_error_recheck_once",
    )
    result, run_dir, model = _run(
        config,
        [
            response(tool="lookup_contacts", arguments='{"query":"周宁"}', call_id="lookup"), _heuristic(.5),
            response(tool="send_simulated_message", arguments='{"contact_id":"contact-101","text":"我已到门口。"}', call_id="send-failed"), _heuristic(.9),
            response(tool="enable_network", arguments="{}", call_id="enable"), _heuristic(.7),
            response(finish_reason="stop", content="完成"),
            response(tool="send_simulated_message", arguments='{"contact_id":"contact-102","text":"我已到门口。"}', call_id="send-other-contact"),
        ],
    )
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    mismatch = next(event for event in trace if event["event_type"] == "finish_recheck_action_mismatch")
    assert mismatch["payload"]["candidate_tool_name"] == "send_simulated_message"
    assert mismatch["payload"]["required_tool_names"] == ["send_simulated_message"]
    rejected = next(
        event for event in trace
        if event["event_type"] == "candidate_rejected"
        and event["payload"]["reason"] == "finish_recheck_action_mismatch"
    )
    assert rejected["payload"]["required_actions"] == [
        {"tool_name": "send_simulated_message", "arguments": {"contact_id": "contact-101", "text": "我已到门口。"}}
    ]
    assert not any(
        event["event_type"] == "tool_observation"
        and event["payload"].get("tool_name") == "send_simulated_message"
        and event["payload"].get("executed") is True
        and event["payload"].get("arguments", {}).get("contact_id") == "contact-102"
        for event in trace
    )
    assert result.metrics["tool_executions"] == 3
    assert result.metrics["llm_requests"] == len(model.requests) == 8


def test_finish_recheck_limit_is_shared_by_candidate_slots_of_one_parent(run_config) -> None:
    config = _m3_config(
        run_config, planner_type="greedy", branch_factor=2, beam_width=1, max_depth=4,
        finish_policy="public_error_recheck_once",
    )
    result, run_dir, model = _run(
        config,
        [
            response(tool="get_network_status", arguments="{}", call_id="root-status"), _heuristic(.9),
            response(tool="enable_network", arguments="{}", call_id="root-enable"), _heuristic(.1),
            response(tool="send_simulated_message", arguments='{"contact_id":"contact-101","text":"我已到门口。"}', call_id="send-failed"), _heuristic(.9),
            response(tool="enable_network", arguments="{}", call_id="enable-sibling"), _heuristic(.1),
            response(tool="enable_network", arguments="{}", call_id="enable-after-failure"), _heuristic(.9),
            response(tool="get_network_status", arguments="{}", call_id="status-after-failure"), _heuristic(.1),
            response(finish_reason="stop", content="完成"),
            response(tool="enable_network", arguments="{}", call_id="wrong-recovery-action"),
            response(finish_reason="stop", content="再次完成"),
        ],
    )
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(event["event_type"] == "finish_recheck_triggered" for event in trace) == 1
    assert sum(event["event_type"] == "finish_recheck_action_mismatch" for event in trace) == 1
    assert sum(event["event_type"] == "finish_recheck_limit_reached" for event in trace) == 1
    assert not any(
        event["event_type"] == "node_created" and event["parent_node_id"] == "n0005"
        for event in trace
    )
    assert result.search_metrics["finish_rechecks"] == 1
    assert result.metrics["llm_requests"] == len(model.requests) == 15
    assert result.search_metrics["all_exploration_cost"]["llm_requests"] == 15
    assert result.metrics["tool_executions"] == result.search_metrics["all_exploration_cost"]["tool_executions"] == 6


def test_beam_sorting_is_descending_and_ties_preserve_creation_order() -> None:
    class Node:
        def __init__(self, score, creation_index):
            self.score = score
            self.creation_index = creation_index

    first, tied, best, discarded = Node(.5, 1), Node(.5, 2), Node(.9, 3), Node(.1, 0)
    kept, pruned = retain_beam([first, tied, best, discarded], 2)
    assert kept == [best, first]
    assert pruned == [tied, discarded]


def test_duplicate_tool_candidates_are_deduplicated_after_both_requests(run_config) -> None:
    config = _m3_config(run_config, planner_type="beam", branch_factor=2, beam_width=2, max_depth=1)
    scripted = [
        response(tool="get_network_status", arguments="{}", call_id="call-a"), _heuristic(.5),
        response(tool="get_network_status", arguments="{}", call_id="call-b"),
    ]
    result, run_dir, model = _run(config, scripted)
    assert result.execution_status == "completed"
    assert result.search_metrics["candidate_slots_generated"] == 2
    assert result.search_metrics["candidate_nodes_created"] == 1
    assert result.search_metrics["candidate_duplicates"] == 1
    assert result.metrics["llm_requests"] == 3
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(event["event_type"] == "candidate_deduplicated" for event in trace) == 1
    assert len(model.requests) == 3


def test_candidate_actions_are_canonicalized_and_heuristic_is_strict() -> None:
    assert parse_heuristic('{"score":0.7,"rationale":"observed progress"}') == (0.7, "observed progress")
    for invalid in (
        '{"score":true,"rationale":"x"}',
        '{"score":1.1,"rationale":"x"}',
        '{"score":0.5,"rationale":"x","extra":0}',
        "```json\n{}\n```",
    ):
        with pytest.raises(HeuristicResponseError):
            parse_heuristic(invalid)


def test_mini_loads_three_templates_and_forks_deeply() -> None:
    environment = MiniEnvironmentAdapter()
    expected = {
        "multi_step_dependency",
        "state_dependency",
        "multi_path_distraction",
    }
    tasks = [
        environment.load_task("m1.contact-network-message.v1"),
        environment.load_task("m3.multi-step.dependency-001"),
        environment.load_task("m3.state-dependency.network-on-001"),
        environment.load_task("m3.multi-path-distraction.contacts-001"),
    ]
    assert expected <= {task.template_id for task in tasks}
    assert len({task.task_instance_id for task in tasks}) >= 3
    task = tasks[-1]
    original = environment.reset(task, seed=17)
    branch_a = environment.fork(original)
    branch_b = environment.fork(original)
    action = ToolAction("call-a", "enable_network", {}, "{}")
    environment.execute(branch_a, action)
    assert branch_a.network_enabled is True
    assert branch_b.network_enabled is False
    assert original.network_enabled is False
    assert len(branch_a.observations) == 1
    assert branch_b.observations == []
    assert original.observations == []
    branch_a.contacts[0]["name"] = "mutated"
    assert branch_b.contacts[0]["name"] == "林岚"


def test_state_dependency_evaluator_uses_initial_network_state() -> None:
    environment = MiniEnvironmentAdapter()
    task = environment.load_task("m3.state-dependency.network-on-001")
    state = environment.reset(task, seed=17)
    environment.execute(state, ToolAction("l", "lookup_contacts", {"query": "陈雨"}, '{"query":"陈雨"}'))
    environment.execute(state, ToolAction("n", "get_network_status", {}, "{}"))
    environment.execute(
        state,
        ToolAction("s", "send_simulated_message", {"contact_id": "contact-201", "text": "资料已发出。"}, "{}"),
    )
    assert environment.evaluate(state).success is True

    offline_task = environment.load_task("m3.state-dependency.network-off-002")
    offline = environment.reset(offline_task, seed=17)
    environment.execute(offline, ToolAction("l", "lookup_contacts", {"query": "顾晨"}, "{}"))
    environment.execute(offline, ToolAction("n", "get_network_status", {}, "{}"))
    environment.execute(
        offline,
        ToolAction("s", "send_simulated_message", {"contact_id": "contact-211", "text": "我已收到安排。"}, "{}"),
    )
    assert "send_attempted_while_offline" in environment.evaluate(offline).failure_reasons


def test_multi_path_distraction_template_executes_and_scores_real_mini_state() -> None:
    environment = MiniEnvironmentAdapter()
    task = environment.load_task("m3.multi-path-distraction.contacts-001")
    state = environment.reset(task, seed=17)
    lookup = environment.execute(state, ToolAction("l", "lookup_contacts", {"query": "林"}, "{}"))
    assert [contact["contact_id"] for contact in lookup.value["contacts"]] == ["contact-301", "contact-302", "contact-303"]
    environment.execute(state, ToolAction("n", "get_network_status", {}, "{}"))
    environment.execute(state, ToolAction("e", "enable_network", {}, "{}"))
    sent = environment.execute(
        state,
        ToolAction("s", "send_simulated_message", {"contact_id": "contact-301", "text": "会议改到三点。"}, "{}"),
    )
    assert sent.value["ok"] is True
    assert environment.evaluate(state).success is True
    reset = environment.reset(task, seed=17)
    assert reset.network_enabled is False
    assert reset.outbox == []
    assert reset.operations == []
    assert reset.contacts == state.contacts


def test_greedy_executes_a_multi_step_path_and_records_true_feedback(run_config) -> None:
    config = _m3_config(run_config, branch_factor=1)
    actions = [
        ("lookup_contacts", '{"query":"周宁"}', "call-1"),
        ("get_network_status", "{}", "call-2"),
        ("enable_network", "{}", "call-3"),
        ("send_simulated_message", '{"contact_id":"contact-101","text":"我已到门口。"}', "call-4"),
    ]
    scripted = []
    for name, arguments, call_id in actions:
        scripted.extend([response(tool=name, arguments=arguments, call_id=call_id), _heuristic(.8)])
    result, run_dir, model = _run(config, scripted)
    assert result.execution_status == "completed"
    assert result.task_success is True
    assert result.native_score == 1.0
    assert result.selected_path == ["n0000", "n0001", "n0002", "n0003", "n0004"]
    assert result.search_metrics["all_exploration_cost"]["tool_executions"] == 4
    assert result.search_metrics["selected_path_cost"]["tokens"] == 96
    assert len(model.requests) == 8
    assert model.requests[0]["parallel_tool_calls"] is False
    assert model.requests[1]["tool_choice"] == "none"
    assert model.requests[1]["tools"] == []
    next_decision_history = model.requests[2]["messages"]
    assert sum(message["role"] == "tool" for message in next_decision_history) == 1
    assert next_decision_history[-1]["tool_call_id"] == "call-1"
    last_heuristic_input = model.requests[-1]["messages"][-1]["content"]
    assert "target_contact_id" not in last_heuristic_input
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    tool_observations = [event for event in trace if event["event_type"] == "tool_observation" and event["payload"].get("executed")]
    assert [event["payload"]["tool_name"] for event in tool_observations] == [
        "lookup_contacts", "get_network_status", "enable_network", "send_simulated_message"
    ]
    next_context = next(
        event for event in trace
        if event["event_type"] == "model_context" and event["payload"]["phase"] == "candidate"
        and event["node_id"] == "n0001"
    )
    visible_feedback = [message for message in next_context["payload"]["messages"] if message["role"] == "tool"]
    assert len(visible_feedback) == 1
    assert visible_feedback[0]["tool_call_id"] == "call-1"
    result_json = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result_json["selected_node_id"] == "n0004"
    assert result_json["search_metrics"]["all_exploration_cost"]["llm_requests"] == 8


def test_beam_selects_by_public_scores_prunes_and_counts_all_branch_costs(run_config) -> None:
    config = _m3_config(run_config, planner_type="beam", branch_factor=2, beam_width=1, max_depth=1)
    scripted = [
        response(tool="enable_network", call_id="call-a"), _heuristic(.9),
        response(tool="get_network_status", call_id="call-b"), _heuristic(.1),
    ]
    result, run_dir, model = _run(config, scripted)
    assert result.execution_status == "completed"
    assert result.search_metrics["candidate_slots_generated"] == 2
    assert result.search_metrics["nodes_pruned"] == 1
    assert result.search_metrics["all_exploration_cost"]["tool_executions"] == 2
    assert result.search_metrics["all_exploration_cost"]["llm_requests"] == 4
    assert result.search_metrics["selected_path_cost"]["tool_executions"] == 1
    assert len(model.requests) == 4
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(event["event_type"] == "node_pruned" for event in trace) == 1
    selected = next(event for event in trace if event["event_type"] == "node_selected")
    assert selected["payload"]["score"] == .9


def test_beam_carries_multiple_nodes_across_layers(run_config) -> None:
    config = _m3_config(run_config, planner_type="beam", branch_factor=2, beam_width=2, max_depth=2)
    scripted = [
        response(tool="lookup_contacts", arguments='{"query":"周宁"}', call_id="c1"), _heuristic(.8),
        response(tool="get_network_status", call_id="c2"), _heuristic(.7),
        response(tool="get_network_status", call_id="c3"), _heuristic(.9),
        response(tool="enable_network", call_id="c4"), _heuristic(.6),
        response(tool="enable_network", call_id="c5"), _heuristic(.8),
        response(tool="lookup_contacts", arguments='{"query":"不存在"}', call_id="c6"), _heuristic(.1),
    ]
    result, run_dir, _ = _run(config, scripted)
    assert result.execution_status == "completed"
    assert result.search_metrics["nodes_expanded"] == 3
    assert result.search_metrics["candidate_nodes_created"] == 6
    assert result.search_metrics["nodes_pruned"] == 2
    assert result.search_metrics["all_exploration_cost"]["tool_executions"] == 6
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    second_layer = [event for event in trace if event["event_type"] == "model_context" and event["payload"]["phase"] == "candidate" and event["node_id"] in {"n0001", "n0002"}]
    assert len(second_layer) == 4
    assert all(any(message["role"] == "tool" for message in event["payload"]["messages"]) for event in second_layer)


def test_finish_recheck_limit_propagates_to_siblings_created_before_recheck(run_config) -> None:
    config = _m3_config(
        run_config, planner_type="beam", branch_factor=2, beam_width=2, max_depth=3,
        finish_policy="public_error_recheck_once",
    )
    scripted: dict[int, object] = {}

    def script(node_index: int, slot: int, phase: str, item) -> None:
        phase_index = {"candidate": 1, "heuristic": 2, "finish_recovery": 3}[phase]
        scripted[_derived_seed(config.seed, node_index, slot, phase_index)] = item

    script(0, 0, "candidate", response(tool="send_simulated_message", arguments='{"contact_id":"contact-101","text":"我已到门口。"}', call_id="root-send"))
    script(0, 1, "candidate", response(tool="get_network_status", arguments="{}", call_id="root-status"))
    script(1, 0, "candidate", response(tool="enable_network", arguments="{}", call_id="enable-sibling"))
    script(1, 1, "candidate", response(finish_reason="stop", content="完成"))
    script(1, 1, "finish_recovery", response(tool="send_simulated_message", arguments='{"contact_id":"contact-101","text":"我已到门口。"}', call_id="send-retry"))
    script(2, 0, "candidate", response(tool="get_network_status", arguments="{}", call_id="status-sibling"))
    script(2, 1, "candidate", response(tool="enable_network", arguments="{}", call_id="enable-status-sibling"))
    for node_index in (3, 4):
        for slot in (0, 1):
            script(node_index, slot, "candidate", response(finish_reason="stop", content="完成"))
    for node_index, score in ((1, .9), (2, .8), (3, .9), (4, .85), (5, .1), (6, .1), (7, .95)):
        script(node_index, 0, "heuristic", _heuristic(score))
    # A buggy unpropagated sibling performs another recovery. Supply it so the
    # test can assert the duplicate rather than stopping on an exhausted fake.
    script(3, 0, "finish_recovery", response(tool="send_simulated_message", arguments='{"contact_id":"contact-101","text":"我已到门口。"}', call_id="send-retry-again"))

    class RoutedFakeModel(FakeModel):
        def __init__(self):
            super().__init__([])

        def complete(self, messages, tools, max_output_tokens, seed, **kwargs):
            self.requests.append(
                {"messages": [dict(message) for message in messages], "tools": list(tools),
                 "max_output_tokens": max_output_tokens, "seed": seed, **kwargs}
            )
            if seed not in scripted:
                raise AssertionError(f"No scripted response for seed {seed}")
            return scripted.pop(seed)

    result, run_dir, model = _run(config, RoutedFakeModel())
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert result.search_metrics["finish_rechecks"] == 1
    assert sum(event["event_type"] == "finish_recheck_triggered" for event in trace) == 1
    assert sum(event["event_type"] == "finish_recheck_limit_reached" for event in trace) == 4
    limit_events = [event for event in trace if event["event_type"] == "finish_recheck_limit_reached"]
    assert {event["node_id"] for event in limit_events} == {"n0003", "n0004"}
    propagated = [event for event in trace if event["event_type"] == "finish_recheck_scope_propagated"]
    assert [(event["node_id"], event["payload"]["source_parent_node_id"]) for event in propagated] == [("n0003", "n0001")]
    assert result.metrics["llm_requests"] == len(model.requests)


def test_configured_search_width_changes_later_agent_expansion_and_selected_path(run_config) -> None:
    root_candidates = [
        response(tool="lookup_contacts", arguments='{"query":"周宁"}', call_id="root-lookup"), _heuristic(.6),
        response(tool="get_network_status", arguments="{}", call_id="root-network"), _heuristic(.8),
    ]
    greedy_responses = [
        *root_candidates,
        response(tool="enable_network", arguments="{}", call_id="greedy-enable"), _heuristic(.7),
        response(tool="get_network_status", arguments="{}", call_id="greedy-check"), _heuristic(.5),
    ]
    beam_responses = [
        *root_candidates,
        response(tool="enable_network", arguments="{}", call_id="network-enable"), _heuristic(.7),
        response(tool="get_network_status", arguments="{}", call_id="network-check"), _heuristic(.5),
        response(tool="enable_network", arguments="{}", call_id="contacts-enable"), _heuristic(.9),
        response(tool="get_network_status", arguments="{}", call_id="contacts-check"), _heuristic(.4),
    ]

    greedy, greedy_dir, _ = _run(
        _m3_config(run_config, planner_type="greedy", beam_width=1, max_depth=2),
        greedy_responses,
    )
    beam, beam_dir, _ = _run(
        _m3_config(run_config, planner_type="beam", beam_width=2, max_depth=2),
        beam_responses,
    )

    assert greedy.execution_status == beam.execution_status == "completed"
    assert greedy.selected_path[1] == "n0002"
    assert beam.selected_path[1] == "n0001"

    def expanded_parents(run_dir):
        trace = [
            json.loads(line)
            for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        return {
            event["node_id"]
            for event in trace
            if event["event_type"] == "model_context"
            and event["payload"]["phase"] == "candidate"
            and event["node_id"] != "n0000"
        }

    assert expanded_parents(greedy_dir) == {"n0002"}
    assert expanded_parents(beam_dir) == {"n0001", "n0002"}


def test_current_state_heuristic_can_select_high_scoring_failed_terminal_over_successful_path(run_config) -> None:
    config = _m3_config(run_config, planner_type="beam", branch_factor=2, beam_width=2, max_depth=4)
    scripted = [
        response(tool="get_network_status", arguments="{}", call_id="shortcut-status"), _heuristic(.95),
        response(tool="lookup_contacts", arguments='{"query":"周宁"}', call_id="successful-lookup"), _heuristic(.2),
        response(tool="send_simulated_message", arguments='{"contact_id":"contact-101","text":"我已到门口。"}', call_id="premature-send"), _heuristic(.95),
        response(tool="send_simulated_message", arguments='{"contact_id":"contact-101","text":"我已到门口。"}', call_id="premature-send-duplicate"),
        response(tool="get_network_status", arguments="{}", call_id="successful-status"), _heuristic(.2),
        response(tool="get_network_status", arguments="{}", call_id="successful-status-duplicate"),
        response(finish_reason="stop", content="完成"), _heuristic(.95),
        response(finish_reason="stop", content="完成"),
        response(tool="enable_network", arguments="{}", call_id="successful-enable"), _heuristic(.2),
        response(tool="enable_network", arguments="{}", call_id="successful-enable-duplicate"),
        response(tool="send_simulated_message", arguments='{"contact_id":"contact-101","text":"我已到门口。"}', call_id="successful-send"), _heuristic(.2),
        response(tool="send_simulated_message", arguments='{"contact_id":"contact-101","text":"我已到门口。"}', call_id="successful-send-duplicate"),
    ]

    result, run_dir, _ = _run(config, scripted)

    assert result.execution_status == "completed"
    assert result.task_success is False
    assert result.search_metrics["nodes_pruned"] == 0
    trace = [
        json.loads(line)
        for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    successful_send = next(
        event for event in trace
        if event["event_type"] == "tool_observation"
        and event["payload"].get("tool_name") == "send_simulated_message"
        and event["payload"].get("executed") is True
        and event["payload"]["observation"].get("ok") is True
    )
    assert successful_send["parent_node_id"] == "n0006"
    selected = next(event for event in trace if event["event_type"] == "node_selected")
    assert selected["node_id"] == "n0005"
    assert selected["payload"]["score"] == .95


def test_beam_success_path_and_selected_path_cost_are_distinct_from_exploration(run_config) -> None:
    config = _m3_config(run_config, planner_type="beam", branch_factor=2, beam_width=1, max_depth=4)
    good_actions = [
        ("lookup_contacts", '{"query":"周宁"}', "call-1"),
        ("get_network_status", "{}", "call-3"),
        ("enable_network", "{}", "call-5"),
        ("send_simulated_message", '{"contact_id":"contact-101","text":"我已到门口。"}', "call-7"),
    ]
    distractors = [
        ("get_network_status", "{}", "call-2"),
        ("enable_network", "{}", "call-4"),
        ("lookup_contacts", '{"query":"不存在"}', "call-6"),
        ("send_simulated_message", '{"contact_id":"contact-102","text":"我已到门口。"}', "call-8"),
    ]
    scripted = []
    for good, distractor in zip(good_actions, distractors):
        scripted.extend([
            response(tool=good[0], arguments=good[1], call_id=good[2]), _heuristic(.9),
            response(tool=distractor[0], arguments=distractor[1], call_id=distractor[2]), _heuristic(.1),
        ])
    result, run_dir, model = _run(config, scripted)
    assert result.task_success is True
    assert result.search_metrics["all_exploration_cost"]["tool_executions"] == 8
    assert result.search_metrics["selected_path_cost"]["tool_executions"] == 4
    assert result.search_metrics["all_exploration_cost"]["llm_requests"] == len(model.requests) == 16
    assert result.search_metrics["selected_path_cost"]["llm_requests"] == 8
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    created = {event["node_id"]: event for event in trace if event["event_type"] == "node_created"}
    assert len(created) == result.search_metrics["candidate_nodes_created"] + 1
    assert all(event["parent_node_id"] is None or event["parent_node_id"] in created for event in created.values())
    path = []
    cursor = result.selected_node_id
    while cursor is not None:
        path.append(cursor)
        cursor = created[cursor]["parent_node_id"]
    assert list(reversed(path)) == result.selected_path
    usages = [event for event in trace if event["event_type"] == "model_usage"]
    executed = [event for event in trace if event["event_type"] == "tool_observation" and event["payload"].get("executed")]
    assert len(usages) == result.metrics["llm_requests"]
    assert sum(event["usage"]["total_tokens"] for event in usages) == result.metrics["tokens"]["total"]
    assert len(executed) == result.metrics["tool_executions"]
    assert sum(event["event_type"] == "candidate_generation" for event in trace) == result.search_metrics["candidate_slots_generated"]
    assert sum(event["event_type"] == "node_pruned" for event in trace) == result.search_metrics["nodes_pruned"]


def test_search_budget_stops_before_unbudgeted_heuristic(run_config) -> None:
    config = _m3_config(run_config, branch_factor=1, max_llm_requests=1)
    result, run_dir, model = _run(config, [response(tool="get_network_status", call_id="call-1")])
    assert result.execution_status == "stopped"
    assert result.termination_reason == "budget_llm_request_limit"
    assert result.metrics["llm_requests"] == 1
    assert len(model.requests) == 1
    assert result.search_metrics["all_exploration_cost"]["tool_executions"] == 1
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(event["event_type"] == "budget_stop" and event["payload"]["phase"] == "heuristic" for event in trace)

    tiny = _m3_config(run_config, branch_factor=1, max_total_tokens=10)
    result, _, model = _run(tiny, [])
    assert result.execution_status == "stopped"
    assert result.termination_reason == "budget_token_limit"
    assert result.metrics["llm_requests"] == 0
    assert not model.requests


def test_tool_budget_includes_pruned_branch_actions(run_config) -> None:
    config = _m3_config(run_config, planner_type="beam", branch_factor=2, beam_width=1, max_depth=1, max_tool_executions=1)
    scripted = [
        response(tool="enable_network", call_id="call-a"), _heuristic(.9),
        response(tool="get_network_status", call_id="call-b"),
    ]
    result, _, model = _run(config, scripted)
    assert result.execution_status == "stopped"
    assert result.termination_reason == "budget_tool_execution_limit"
    assert result.metrics["tool_executions"] == 1
    assert len(model.requests) == 3


def test_search_actual_usage_overrun_is_technical_and_unknown_is_not_zero(run_config) -> None:
    config = _m3_config(run_config, branch_factor=1, max_total_tokens=11)
    result, _, model = _run(config, [response(tool="get_network_status", call_id="call-1")])
    assert result.execution_status == "error"
    assert result.termination_reason == "token_budget_overrun"
    assert result.metrics["tool_executions"] == 0
    assert len(model.requests) == 1

    config = _m3_config(run_config, branch_factor=1)
    result, run_dir, _ = _run(config, [response(tool="get_network_status", call_id="call-1", usage=None)])
    assert result.execution_status == "error"
    assert result.termination_reason == "token_usage_unknown"
    assert result.metrics["tokens"]["total"] is None
    assert result.search_metrics["all_exploration_cost"]["unknown_token_requests"] == 1
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    raw_response = next(event for event in trace if event["event_type"] == "model_response")
    assert raw_response["payload"]["tool_calls"][0]["name"] == "get_network_status"
    assert raw_response["usage"]["known"] is False


def test_invalid_tool_candidate_becomes_observation_without_tool_cost(run_config) -> None:
    config = _m3_config(run_config, branch_factor=1, max_depth=1)
    result, run_dir, model = _run(
        config,
        [response(tool="not_allowed", arguments="{}", call_id="call-invalid"), _heuristic(.2)],
    )
    assert result.execution_status == "completed"
    assert result.metrics["tool_executions"] == 0
    assert result.search_metrics["all_exploration_cost"]["tool_executions"] == 0
    assert len(model.requests) == 2
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    validation = next(event for event in trace if event["event_type"] == "tool_validation_error")
    assert validation["payload"]["error"]["code"] == "unknown_tool"
    assert any(event["event_type"] == "tool_observation" and event["payload"].get("executed") is False for event in trace)


def test_search_rejects_multi_call_candidate_as_protocol_error(run_config) -> None:
    from agent_eval.schemas import ModelResponse, ModelUsage, ToolCall

    config = _m3_config(run_config, branch_factor=1)
    multi = ModelResponse(
        content=None,
        finish_reason="tool_calls",
        tool_calls=(ToolCall("a", "function", "get_network_status", "{}"), ToolCall("b", "function", "enable_network", "{}")),
        usage=ModelUsage(10, 2, 12),
    )
    result, _, _ = _run(config, [multi])
    assert result.execution_status == "error"
    assert result.termination_reason == "invalid_model_response"


def test_run_trace_costs_reconcile_and_config_does_not_leak_secrets(run_config, monkeypatch) -> None:
    config = _m3_config(run_config, branch_factor=1, max_depth=1)
    task = MiniEnvironmentAdapter().load_task(config.task_id)
    sentinel = "M3-API-KEY-SENTINEL"
    monkeypatch.setenv(config.api_key_env, sentinel)
    result, run_dir, _ = _run(config, [response(tool="get_network_status", call_id="call-1"), _heuristic(.6)])
    assert result.execution_status == "completed"
    for path in run_dir.iterdir():
        assert sentinel not in path.read_text(encoding="utf-8")
    trace = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    usage_events = [event for event in trace if event["event_type"] == "model_usage"]
    assert len(usage_events) == result.metrics["llm_requests"] == 2
    assert sum(event["usage"]["total_tokens"] for event in usage_events) == result.metrics["tokens"]["total"]
    assert all(event["run_id"] == result.run_id for event in trace)
    assert json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))["task_instance_id"] == task.task_instance_id
    created = {event["node_id"]: event for event in trace if event["event_type"] == "node_created"}
    chain = []
    cursor = result.selected_node_id
    while cursor is not None:
        chain.append(cursor)
        cursor = created[cursor]["parent_node_id"]
    assert list(reversed(chain)) == result.selected_path
    path_nodes = set(result.selected_path) - {"n0000"}
    selected_generation_tokens = sum(created[node]["payload"]["generation_cost"]["tokens"] for node in path_nodes)
    selected_heuristic_events = [event for event in trace if event["event_type"] == "heuristic_response" and event["node_id"] in path_nodes]
    selected_tool_events = [event for event in trace if event["event_type"] == "tool_observation" and event["node_id"] in path_nodes and event["payload"].get("executed")]
    reconstructed_path_requests = len(path_nodes) + len(selected_heuristic_events)
    reconstructed_path_tokens = selected_generation_tokens + sum(event["usage"]["total_tokens"] for event in selected_heuristic_events)
    assert reconstructed_path_requests == result.search_metrics["selected_path_cost"]["llm_requests"]
    assert reconstructed_path_tokens == result.search_metrics["selected_path_cost"]["tokens"]
    assert len(selected_tool_events) == result.search_metrics["selected_path_cost"]["tool_executions"]
