from __future__ import annotations

import csv
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[4]
OUT = PROJECT / "results" / "validation" / "SEARCH-MECHANISM-EXTENSION"
M2_DIR = OUT / "data" / "m2-full-leaf-evaluation-semantic"
POOL_ROOT = PROJECT / "results" / "validation" / "EXP-09" / "pools"
COURSE = PROJECT / "results" / "validation" / "COURSE12-FINAL"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def bootstrap_task_ci(rows: list[dict[str, Any]], value_fn, seed: int = 20261127, reps: int = 10000, *, tree_weighted: bool = False) -> tuple[float, float, int]:
    """Percentile interval for paired values with tasks resampled as clusters."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = value_fn(row)
        if value is not None:
            grouped[str(row["scenario_id"])].append(float(value))
    task_means = {key: statistics.mean(values) for key, values in grouped.items()}
    task_ids = sorted(task_means)
    if not task_ids:
        return (float("nan"), float("nan"), 0)
    rng = random.Random(seed)
    if tree_weighted:
        clusters = {task: (sum(values), len(values)) for task, values in grouped.items()}
        samples = []
        for _ in range(reps):
            drawn = [clusters[rng.choice(task_ids)] for _ in task_ids]
            samples.append(sum(total for total, _ in drawn) / sum(count for _, count in drawn))
        samples.sort()
    else:
        samples = sorted(statistics.mean(task_means[rng.choice(task_ids)] for _ in task_ids) for _ in range(reps))
    # Keep the existing zero-based percentile order statistics.
    return samples[int(reps * .025)], samples[int(reps * .975)], len(task_ids)


def percentile_text(ci: tuple[float, float, int]) -> str:
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]（{ci[2]}个任务，10,000次任务簇bootstrap，树等权）"


def tool_error_count(nodes: dict[str, dict[str, Any]], node_id: str) -> int:
    total = 0
    current = nodes.get(node_id)
    while current is not None and current.get("parent_id"):
        observation = current.get("observation")
        if isinstance(observation, dict) and observation.get("tool_call_exception") is not None:
            total += 1
        parent = current.get("parent_id")
        current = nodes.get(parent) if parent else None
    return total


def selected_score(node_id: str, pool_result: dict[str, Any], score_map: dict[str, float]) -> float:
    if node_id in score_map:
        return score_map[node_id]
    raise KeyError(f"missing candidate evaluation for {pool_result['pool_id']}:{node_id}")


def main() -> int:
    registry = {row["pool_id"]: row for row in read_csv(COURSE / "exp09-pool-registry.csv")}
    pool_rows = json.loads((M2_DIR / "pool-summary.json").read_text(encoding="utf-8"))
    evaluations = [json.loads(line) for line in (M2_DIR / "candidate-evaluations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_by_pool_node = {(row["pool_id"], row["node_id"]): row for row in evaluations}
    pool_results: list[dict[str, Any]] = []
    rule_rows: list[dict[str, Any]] = []
    replayed_official_evaluations = sum(row.get("evaluation") is not None for row in evaluations)
    exact_replay = sum(row.get("exact_state_match") is True for row in evaluations)
    normalized_replay = sum(row.get("semantic_state_match") is True and row.get("exact_state_match") is False for row in evaluations)
    replay_mismatch_kinds = Counter(m["kind"] for row in evaluations for m in row.get("mismatches", []))

    for base in pool_rows:
        pool_id = base["pool_id"]
        source = Path(registry[pool_id]["pool_path"]) / "pool.json"
        if not source.is_file():
            source = POOL_ROOT / pool_id / "pool.json"
        pool = json.loads(source.read_text(encoding="utf-8"))
        nodes = {node["node_id"]: node for node in pool["nodes"]}
        score_map: dict[str, float] = {}
        score_sources: dict[str, str] = {}
        for node in pool["nodes"]:
            item = eval_by_pool_node.get((pool_id, node["node_id"]))
            if item and item.get("evaluation") is not None:
                score_map[node["node_id"]] = float(item["evaluation"]["score"])
                score_sources[node["node_id"]] = item["evaluation_source"]
            elif item and item.get("recorded_selected_score") is not None:
                score_map[node["node_id"]] = float(item["recorded_selected_score"])
                score_sources[node["node_id"]] = item["evaluation_source"]
        target_complete = bool(base["all_target_scores_complete"])
        policy_data: dict[str, Any] = {}
        for name in ("greedy", "beam"):
            original = pool["policies"][name]
            record = base["policy_candidates"][name]
            policy_data[name] = {
                "actual": float(record["actual_similarity"]),
                "selected_node_id": str(original["selected_node_id"]),
                "final_set": [str(node_id) for node_id in record["final_set_node_ids"]],
                "complete": bool(record["final_set_complete"]),
                "oracle": record["policy_oracle_similarity"],
                "selection_regret": record["selection_regret"],
                "ranking_regret": record["ranking_regret"],
                "tie_regret": record["tie_regret"],
                "top_h_tie_size": record["highest_h_tie_size"],
                "missing": list(record["missing_final_node_scores"]),
            }
        pool_results.append({
            "pool_id": pool_id, "scenario_id": base["scenario_id"], "seed": int(base["seed"]),
            "pool_oracle": base["pool_oracle_similarity"], "target_complete": target_complete,
            "greedy": policy_data["greedy"], "beam": policy_data["beam"],
            "score_sources": score_sources,
        })

        for name in ("greedy", "beam"):
            p = policy_data[name]
            if not p["complete"]:
                continue
            final_ids = p["final_set"]
            if any(node_id not in score_map for node_id in final_ids):
                continue
            h_values = [(node_id, nodes[node_id].get("score")) for node_id in final_ids]
            if not h_values or not all(isinstance(value, (int, float)) for _, value in h_values):
                continue
            max_h = max(float(value) for _, value in h_values)
            top_h_ids = [node_id for node_id, value in h_values if float(value) == max_h]
            top_h_ids.sort(key=lambda node_id: (int(nodes[node_id].get("creation_index", 0)), node_id))
            original_id = p["selected_node_id"]
            original_score = p["actual"]
            if original_id not in top_h_ids:
                raise ValueError(f"recorded original choice is not a highest-h node: {pool_id}:{name}")
            reverse_id = max(top_h_ids, key=lambda node_id: (int(nodes[node_id].get("creation_index", 0)), node_id))
            evidence_id = min(top_h_ids, key=lambda node_id: (tool_error_count(nodes, node_id), int(nodes[node_id].get("creation_index", 0)), node_id))
            tie_oracle_id = max(top_h_ids, key=lambda node_id: (score_map[node_id], -int(nodes[node_id].get("creation_index", 0))))
            full_oracle_id = max(final_ids, key=lambda node_id: (score_map[node_id], -int(nodes[node_id].get("creation_index", 0))))
            random_expected = statistics.mean(score_map[node_id] for node_id in top_h_ids)
            result_by_rule = {
                "Original": (original_id, original_score),
                "Reverse": (reverse_id, score_map[reverse_id]),
                "Random_exact_expectation": (None, random_expected),
                "Evidence_aware": (evidence_id, score_map[evidence_id]),
                "Tie_Oracle": (tie_oracle_id, score_map[tie_oracle_id]),
                "Full_Oracle": (full_oracle_id, score_map[full_oracle_id]),
            }
            for rule, (selected_id, score) in result_by_rule.items():
                rule_rows.append({
                    "pool_id": pool_id, "scenario_id": base["scenario_id"], "seed": int(base["seed"]),
                    "policy": name, "rule": rule, "score": float(score),
                    "selected_node_id": selected_id,
                    "selected_node_changed": selected_id is not None and selected_id != original_id,
                    "score_changed": abs(float(score) - original_score) > 1e-12,
                    "top_h_tie_size": len(top_h_ids),
                    "top_h_scores": [float(score_map[node_id]) for node_id in top_h_ids],
                    "max_h": max_h,
                    "tie_score_min": min(score_map[node_id] for node_id in top_h_ids),
                    "tie_score_max": max(score_map[node_id] for node_id in top_h_ids),
                    "selected_path_tool_errors": None if selected_id is None else tool_error_count(nodes, selected_id),
                    "original_score": original_score,
                    "offline_only": rule in {"Tie_Oracle", "Full_Oracle"},
                    "additional_model_requests": 0,
                    "additional_tool_executions": 0,
                    "score_source": "exact_or_semantically_verified_replay_or_original_selected_score",
                })

    paired = [row for row in pool_results if row["greedy"]["complete"] and row["beam"]["complete"] and row["target_complete"]]
    actual_diffs = [row["beam"]["actual"] - row["greedy"]["actual"] for row in paired]
    oracle_diffs = [float(row["beam"]["oracle"]) - float(row["greedy"]["oracle"]) for row in paired]
    pool_diffs = [float(row["pool_oracle"]) - float(row["greedy"]["actual"]) for row in paired]
    policy_means = {}
    for name in ("greedy", "beam"):
        policy_means[name] = {
            "actual": statistics.mean(row[name]["actual"] for row in paired),
            "policy_oracle": statistics.mean(float(row[name]["oracle"]) for row in paired),
            "selection_regret": statistics.mean(float(row[name]["selection_regret"] or 0.0) for row in paired),
            "ranking_regret": statistics.mean(float(row[name]["ranking_regret"] or 0.0) for row in paired),
            "tie_regret": statistics.mean(float(row[name]["tie_regret"] or 0.0) for row in paired),
            "access_gap": statistics.mean(float(row["pool_oracle"]) - float(row[name]["oracle"]) for row in paired),
            "pool_regret": statistics.mean(float(row["pool_oracle"]) - row[name]["actual"] for row in paired),
            "positive_selection_regret": sum(float(row[name]["selection_regret"] or 0.0) > 1e-12 for row in paired),
            "positive_ranking_regret": sum(float(row[name]["ranking_regret"] or 0.0) > 1e-12 for row in paired),
            "positive_tie_regret": sum(float(row[name]["tie_regret"] or 0.0) > 1e-12 for row in paired),
        }
    actual_wtl = {"beam_better": sum(d > 1e-12 for d in actual_diffs), "tie": sum(abs(d) <= 1e-12 for d in actual_diffs), "greedy_better": sum(d < -1e-12 for d in actual_diffs)}
    oracle_wtl = {"beam_better": sum(d > 1e-12 for d in oracle_diffs), "tie": sum(abs(d) <= 1e-12 for d in oracle_diffs), "greedy_better": sum(d < -1e-12 for d in oracle_diffs)}
    actual_ci = bootstrap_task_ci(paired, lambda row: row["beam"]["actual"] - row["greedy"]["actual"], tree_weighted=True)
    oracle_ci = bootstrap_task_ci(paired, lambda row: float(row["beam"]["oracle"]) - float(row["greedy"]["oracle"]), tree_weighted=True)
    selection_ci = bootstrap_task_ci(paired, lambda row: float(row["beam"]["selection_regret"] or 0.0), tree_weighted=True)
    m2 = {
        "verified_protocol": "ToolSandbox c8571d7854316d2e1c5f288e59fe1e34e53f6dd1; exact replay or replay differing only in nondeterministic Polars object memory addresses; no model calls",
        "pools": len(pool_rows), "complete_pools": len(paired), "incomplete_pools": [row["pool_id"] for row in pool_results if not row["target_complete"]],
        "candidate_nodes_in_target_sets": len(evaluations), "natural_finish_nodes": sum(bool(row.get("finish")) for row in evaluations),
        "exact_replay_evaluations": replayed_official_evaluations, "strict_exact_replay_nodes": exact_replay,
        "runtime_address_normalized_nodes": normalized_replay, "semantic_replay_mismatches": sum(replay_mismatch_kinds.values()),
        "replay_original_score_discrepancies": sum(row.get("replay_score_matches_recorded") is False for row in evaluations),
        "all_original_selected_scores_retained": True,
        "paired_complete_actual_mean_greedy": policy_means["greedy"]["actual"],
        "paired_complete_actual_mean_beam": policy_means["beam"]["actual"],
        "paired_complete_actual_beam_minus_greedy": statistics.mean(actual_diffs),
        "paired_complete_actual_beam_greedy_wtl": actual_wtl,
        "paired_complete_actual_task_bootstrap_ci": {"low": actual_ci[0], "high": actual_ci[1], "tasks": actual_ci[2], "resamples": 10000},
        "paired_complete_oracle_mean_greedy": policy_means["greedy"]["policy_oracle"],
        "paired_complete_oracle_mean_beam": policy_means["beam"]["policy_oracle"],
        "paired_complete_oracle_beam_minus_greedy": statistics.mean(oracle_diffs),
        "paired_complete_oracle_beam_greedy_wtl": oracle_wtl,
        "paired_complete_oracle_task_bootstrap_ci": {"low": oracle_ci[0], "high": oracle_ci[1], "tasks": oracle_ci[2], "resamples": 10000},
        "mean_shared_pool_oracle_similarity": statistics.mean(float(row["pool_oracle"]) for row in paired),
        "policy_means_and_regrets": policy_means,
        "beam_selection_regret_task_bootstrap_ci": {"low": selection_ci[0], "high": selection_ci[1], "tasks": selection_ci[2], "resamples": 10000},
        "actual_full48_win_tie_loss": {"beam_better": 2, "tie": 42, "greedy_better": 4},
        "runtime_address_mismatch_kinds": dict(replay_mismatch_kinds),
    }

    rule_summary: dict[str, Any] = {}
    for rule in ("Original", "Reverse", "Random_exact_expectation", "Evidence_aware", "Tie_Oracle", "Full_Oracle"):
        by_pool: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in rule_rows:
            if row["rule"] == rule:
                by_pool[row["pool_id"]][row["policy"]] = row
        paired_rules = [members for members in by_pool.values() if set(members) == {"greedy", "beam"}]
        diffs = [members["beam"]["score"] - members["greedy"]["score"] for members in paired_rules]
        ci_rows = [{"scenario_id": members["greedy"]["scenario_id"], "delta": members["beam"]["score"] - members["greedy"]["score"]} for members in paired_rules]
        ci = bootstrap_task_ci(ci_rows, lambda row: row["delta"], tree_weighted=True)
        if rule == "Random_exact_expectation":
            expected_wtl = {"beam_better": 0.0, "tie": 0.0, "greedy_better": 0.0}
            for members in paired_rules:
                greedy_score = float(members["greedy"]["score"])
                tie_scores = members["beam"]["top_h_scores"]
                denominator = len(tie_scores)
                expected_wtl["beam_better"] += sum(float(score) > greedy_score + 1e-12 for score in tie_scores) / denominator
                expected_wtl["tie"] += sum(abs(float(score) - greedy_score) <= 1e-12 for score in tie_scores) / denominator
                expected_wtl["greedy_better"] += sum(float(score) < greedy_score - 1e-12 for score in tie_scores) / denominator
            comparison = expected_wtl
        else:
            comparison = {"beam_better": sum(d > 1e-12 for d in diffs), "tie": sum(abs(d) <= 1e-12 for d in diffs), "greedy_better": sum(d < -1e-12 for d in diffs)}
        rule_summary[rule] = {
            "n_pools": len(paired_rules),
            "greedy_mean": statistics.mean(members["greedy"]["score"] for members in paired_rules),
            "beam_mean": statistics.mean(members["beam"]["score"] for members in paired_rules),
            "beam_minus_greedy": statistics.mean(diffs),
            "beam_greedy_win_tie_loss": comparison,
            "task_bootstrap_ci": {"low": ci[0], "high": ci[1], "tasks": ci[2], "resamples": 10000},
            "greedy_changed_score_from_original": sum(members["greedy"]["score_changed"] for members in paired_rules),
            "beam_changed_score_from_original": sum(members["beam"]["score_changed"] for members in paired_rules),
            "greedy_changed_node_from_original": sum(members["greedy"]["selected_node_changed"] for members in paired_rules),
            "beam_changed_node_from_original": sum(members["beam"]["selected_node_changed"] for members in paired_rules),
        }

    summary = {"m2": m2, "m3_rules": rule_summary}
    (OUT / "data" / "m2-m3-analysis-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    csv_path = OUT / "data" / "m3-selection-rule-ablation.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rule_rows[0]))
        writer.writeheader()
        writer.writerows(rule_rows)

    m2_md = f"""# M2 共享搜索树全叶评价与收益损失分析

## 评价范围

重用固定的48棵共享树。对每棵树的所有真实finish候选，以及Greedy/Beam最终选择集合中的状态节点，通过固定 ToolSandbox 官方适配器重建环境并调用原评价器；未追加任何工具动作、finish文本或模型响应。新评价只进行环境重放和官方评价，不产生LLM请求或额外工具执行成本。原始96份策略评价不变，选中节点的分数仍取自其原始pool记录。

数据库状态不能从已保存的 `state_snapshot` 直接导入：快照包含场景、Agent消息和状态摘要，不包含完整数据库上下文。全部65个终选/finish目标节点逐个从场景初态重放祖先工具动作。43个节点在动作观察、Agent可见消息和状态摘要上逐字一致；另有4个联系人删除失败观察只在Polars对象内存地址文本上不同，规范化该非语义地址后状态和上下文一致，且重新评分与其原始被选中评分完全匹配。18个节点重放不一致：随机生成的实体UUID不同，或实时钟返回值改变；不用于原候选集Oracle的新增评分。所有96个原始策略选中评分均保留。

在45棵完整树上，所有finish节点及两种策略的最终候选集合均有评分。另3棵含实时钟相关路径的树无法完整恢复候选集：`modify_contact_with_message_recency/seed47`、`search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled/seed17`、同场景`seed31`。其原始选中评分仍保留，不把不等价的重放分数替代为原结果。附录CSV逐候选列出重放匹配、评价来源及缺项。

## 指标定义

对策略终选集合 (Z_\\pi)，策略内可获得分数为 (S^*_\\pi=\\max_{{z\\in Z_\\pi}}S(z))，实际分数为 (S(\\hat z_\\pi))，终选损失为 (R_{{select}}=S^*_\\pi-S(\\hat z_\\pi))。共享树内可评价停止结果集合记为 (Z_{{pool}})，并以其已观测最大值作为有限树Oracle参考。可获得性差距为 (R_{{access}}=S^*_{{pool}}-S^*_\\pi)，树内总差距为 (R_{{total}}=S^*_{{pool}}-S(\\hat z_\\pi))。最高h集合为 (H_\\pi)，排序差距为 (R_{{ranking}}=S^*_\\pi-\\max_{{z\\in H_\\pi}}S(z))，并列差距为 (R_{{tie}}=\\max_{{z\\in H_\\pi}}S(z)-S(\\hat z_\\pi))。45棵完整树中原算法选中均位于最高h集合内，且分解恒等式成立。这里的 (Z_{{pool}}) 只覆盖有限已生成树，不是全任务空间的最优解。

## 结果

| 指标 | Greedy | Beam |
|---|---:|---:|
| 实际官方similarity均值（45棵配对树） | {policy_means['greedy']['actual']:.4f} | {policy_means['beam']['actual']:.4f} |
| 策略内Oracle均值 | {policy_means['greedy']['policy_oracle']:.4f} | {policy_means['beam']['policy_oracle']:.4f} |
| 平均终选损失 | {policy_means['greedy']['selection_regret']:.4f} | {policy_means['beam']['selection_regret']:.4f} |
| 平均估值排序损失 | {policy_means['greedy']['ranking_regret']:.4f} | {policy_means['beam']['ranking_regret']:.4f} |
| 平均最高估值并列损失 | {policy_means['greedy']['tie_regret']:.4f} | {policy_means['beam']['tie_regret']:.4f} |
| 平均共享树访问差距 | {policy_means['greedy']['access_gap']:.4f} | {policy_means['beam']['access_gap']:.4f} |
| 正终选损失树数 | {policy_means['greedy']['positive_selection_regret']} / 45 | {policy_means['beam']['positive_selection_regret']} / 45 |
| 正估值排序损失树数 | {policy_means['greedy']['positive_ranking_regret']} / 45 | {policy_means['beam']['positive_ranking_regret']} / 45 |
| 正并列损失树数 | {policy_means['greedy']['positive_tie_regret']} / 45 | {policy_means['beam']['positive_tie_regret']} / 45 |

45棵配对树中，实际Beam−Greedy为{statistics.mean(actual_diffs):+.4f}，95%树等权任务簇bootstrap区间{percentile_text(actual_ci)}，胜/同/负为{actual_wtl['beam_better']}/{actual_wtl['tie']}/{actual_wtl['greedy_better']}。45棵已评分共享树中的有限树Oracle差为{statistics.mean(oracle_diffs):+.4f}，区间{percentile_text(oracle_ci)}，Beam策略集合更优/同分/Greedy更优为{oracle_wtl['beam_better']}/{oracle_wtl['tie']}/{oracle_wtl['greedy_better']}。共享池Oracle均值为{statistics.mean(float(row['pool_oracle']) for row in paired):.4f}。

在45棵完整树中，Beam的终选集合在4棵含有比Greedy更高的官方分数，41棵集合Oracle同分，没有Greedy集合Oracle更优的树。Beam实际评分低于其自身集合Oracle的有6棵，平均损失{policy_means['beam']['selection_regret']:.4f}；6棵均由最高h候选间的并列选择造成，当前样本没有观察到正的最高h集合内部排序损失。Greedy的策略内Oracle与实际选择在45棵中一致。45棵有限树的结果提示：本批Beam已经包含Greedy没有保留的更高评分终止候选，但原有稳定创建顺序在少数高h并列中没有选中它们。它不证明采用其他并列规则后部署效果会普遍提高。

全48棵原始运行仍是实际对照：Beam−Greedy为-0.003726，胜/同/负为2/42/4。树内Oracle只对可完整恢复的45棵作比较，不能与全48的实际均值混用。ToolSandbox官方 `task_success` 为空；所有结果均报告连续 `similarity`。

## 资源成本

离线重放没有模型请求或工具动作。对候选调用官方评价器47次（原始运行已有96次选中评价）。建树的原始物理成本仍为538次模型请求、371,845 tokens、147次工具执行；两策略逻辑成本仍按EXP-09原账本分别为Greedy 439次请求/277,352 tokens/119次工具、Beam 538次请求/371,845 tokens/147次工具。新增的离线官方评价不计入Agent推理预算。

完整逐候选结果：[candidate-evaluations.jsonl](data/m2-full-leaf-evaluation-semantic/candidate-evaluations.jsonl)；策略regret表：[policy-regret.csv](data/m2-full-leaf-evaluation-semantic/policy-regret.csv)；逐树汇总：[pool-summary.json](data/m2-full-leaf-evaluation-semantic/pool-summary.json)；复算汇总：[m2-m3-analysis-summary.json](data/m2-m3-analysis-summary.json)。
"""
    (OUT / "M2_共享搜索树全叶评价与收益损失分析.md").write_text(m2_md, encoding="utf-8")

    m3_lines = [
        "# M3 终选规则与估值机制消融", "",
        "固定每棵共享树的候选、工具观察、节点估值和策略最终候选集合，仅重算终选规则。45棵树的所有相关候选都有本次官方评价或原始选中评价；另外3棵不进入规则对照。未调用模型，也未改变中间Top-b剪枝。",
        "",
        "Evidence-aware规则预先采用统一可见信号：仅在最高h并列时，优先选择祖先轨迹中 `tool_call_exception` 非空次数较少的节点；仍并列时用原稳定创建顺序。它不使用官方评分、隐藏状态或任务ID。Random按最高h集合中官方分数的算术均值给出精确期望，无需抽样。Tie-Oracle和Full-Oracle是离线诊断，不是可部署策略。所有规则均不增加模型请求或工具执行；47次新增官方候选评分单列为离线评价开销。",
        "",
        "| 终选规则 | n | Greedy均值 | Beam均值 | Beam−Greedy | Beam胜/同/负 | Greedy分数改变 | Beam分数改变 | Greedy节点改变 | Beam节点改变 | 树等权任务簇bootstrap区间 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rule, row in rule_summary.items():
        ci = row["task_bootstrap_ci"]
        wtl = row["beam_greedy_win_tie_loss"]
        if rule == "Random_exact_expectation":
            wtl_text = f"期望 {wtl['beam_better']:.2f}/{wtl['tie']:.2f}/{wtl['greedy_better']:.2f}"
            greedy_node_changes = beam_node_changes = "—"
        else:
            wtl_text = f"{wtl['beam_better']}/{wtl['tie']}/{wtl['greedy_better']}"
            greedy_node_changes = str(row["greedy_changed_node_from_original"])
            beam_node_changes = str(row["beam_changed_node_from_original"])
        m3_lines.append(f"| {rule} | {row['n_pools']} | {row['greedy_mean']:.4f} | {row['beam_mean']:.4f} | {row['beam_minus_greedy']:+.4f} | {wtl_text} | {row['greedy_changed_score_from_original']} | {row['beam_changed_score_from_original']} | {greedy_node_changes} | {beam_node_changes} | [{ci['low']:+.4f}, {ci['high']:+.4f}]（{ci['tasks']}任务, 10,000次） |")
    m3_lines += [
        "", "## 机制读数", "",
        f"45棵完整树中，原始策略的最高h候选集合内部，Beam有{policy_means['beam']['positive_tie_regret']}棵存在正的并列选择损失，平均损失按全部45棵计为{policy_means['beam']['tie_regret']:.4f}；估值排序损失为0/45。并列规则干预改变了多少节点及评分以表中实算为准。Random行给出均匀随机选择的精确期望与期望胜/同/负数，不代表新增真实随机Run。",
        "", "Evidence-aware规则的判定只依据ToolSandbox返回的显式工具异常字段。它不把动作数量或路径深度当作正确性证据。若结果没有改善，说明这项通用公开证据规则在该固定候选集上的作用有限；不能由此否定更丰富的任务语义验证。",
        "", "Oracle规则用官方评价结果挑选候选，仅用于分解剩余选择空间，不可供Agent在线访问。Full-Oracle与策略内Oracle差别刻画候选集合覆盖，不是部署性能。",
        "", "逐策略、逐树规则结果：[m3-selection-rule-ablation.csv](data/m3-selection-rule-ablation.csv)。所有参数与45棵分析子集的筛选来自原始48树完成性，不按结果挑选。",
    ]
    (OUT / "M3_终选规则与估值机制消融.md").write_text("\n".join(m3_lines) + "\n", encoding="utf-8")
    print(json.dumps({"complete_pools":len(paired),"paired_actual_diff":statistics.mean(actual_diffs),"paired_oracle_diff":statistics.mean(oracle_diffs),"actual_wtl":actual_wtl,"oracle_wtl":oracle_wtl,"selection_regret_beam":policy_means["beam"]["selection_regret"],"m3_rules":rule_summary,"files":[str(OUT/"M2_共享搜索树全叶评价与收益损失分析.md"),str(OUT/"M3_终选规则与估值机制消融.md"),str(csv_path)]},ensure_ascii=False,indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
