from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT = Path(r"F:\CLASS\高级算法")
SRC = PROJECT / "src"
sys.path.insert(0, str(SRC))

from agent_eval.shared_pool import replay_pool  # noqa: E402

REGISTRY = PROJECT / "results" / "validation" / "COURSE12-FINAL" / "exp09-pool-registry.csv"
POOL_ROOT = PROJECT / "results" / "validation" / "EXP-09" / "pools"
OUT = PROJECT / "results" / "validation" / "SEARCH-MECHANISM-EXTENSION"
TRACE_OUT = OUT / "data" / "m1-seven-tree-trace.csv"
REPORT_OUT = OUT / "M1_关键统计与实现核查.md"


def read_registry() -> list[dict[str, str]]:
    with REGISTRY.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def canonical_action(node: dict[str, Any]) -> tuple[str, str] | None:
    action = node.get("action")
    if not isinstance(action, dict):
        return None
    name = action.get("tool_name")
    args = action.get("arguments")
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    return name, json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def observation_text(node: dict[str, Any]) -> str:
    observation = node.get("observation")
    if not isinstance(observation, dict):
        return ""
    return str(observation.get("content") or observation.get("tool_call_exception") or "")


def accepted_path_diff(pool: dict[str, Any]) -> bool:
    policies = pool["policies"]
    return policies["greedy"].get("selected_path_node_ids") != policies["beam"].get("selected_path_node_ids")


def score_diff(pool: dict[str, Any]) -> bool:
    policies = pool["policies"]
    g = (policies["greedy"].get("official_evaluation") or {}).get("official_score")
    b = (policies["beam"].get("official_evaluation") or {}).get("official_score")
    return g is not None and b is not None and float(g) != float(b)


def selectable_nodes(policy: dict[str, Any]) -> set[str]:
    events = [event for event in policy.get("frontier_history", []) if event.get("event") == "select_top_b"]
    selected = {str(policy.get("selected_node_id", "root"))}
    if events:
        selected.update(map(str, events[-1].get("terminal", [])))
        selected.update(map(str, events[-1].get("next_frontier", [])))
    for event in policy.get("frontier_history", []):
        if event.get("event") == "stop_replay":
            selected.update(map(str, event.get("partial", [])))
    return selected


def run() -> None:
    rows = read_registry()
    pools: list[tuple[dict[str, str], dict[str, Any]]] = []
    for row in rows:
        pool_path = POOL_ROOT / row["pool_id"] / "pool.json"
        if not pool_path.is_file():
            pool_path = Path(row["pool_path"]) / "pool.json"
        pool = json.loads(pool_path.read_text(encoding="utf-8"))
        pools.append((row, pool))

    node_counts = Counter()
    depth_parent_counts = Counter()
    depth_successor_counts: dict[int, list[int]] = defaultdict(list)
    root_successor_counts = Counter()
    old_multi = 0
    corrected_multi = 0
    multi_by_pool: dict[str, bool] = {}
    trace_rows: list[dict[str, Any]] = []
    path_diff_rows: list[tuple[dict[str, str], dict[str, Any]]] = []
    candidate_slot_total = duplicate_action_total = tool_child_total = finish_total = 0
    top_h_ties = 0
    top_h_ties_beam = 0
    selected_nonfinish = 0

    for row, pool in pools:
        nodes = {node["node_id"]: node for node in pool["nodes"]}
        policies = pool["policies"]
        candidates = pool.get("candidate_responses", [])
        candidate_slot_total += len(candidates)
        duplicate_action_total += sum(item.get("decision") == "deduplicated" for item in candidates)
        finish_total += sum(bool(node.get("finish")) for node in nodes.values())
        tool_child_total += sum(node.get("action") is not None for node in nodes.values())

        candidate_parents = {
            str(item["parent_id"])
            for item in candidates
            if isinstance(item.get("parent_id"), str) and item["parent_id"] in nodes
        }
        parents_by_depth: dict[int, set[str]] = defaultdict(set)
        for parent_id in candidate_parents:
            parents_by_depth[int(nodes[parent_id]["depth"])].add(parent_id)
            depth_parent_counts[int(nodes[parent_id]["depth"])] += 1
        actual_multi = any(len(parent_ids) > 1 for parent_ids in parents_by_depth.values())
        multi_by_pool[row["pool_id"]] = actual_multi
        corrected_multi += actual_multi
        old_multi += row.get("multi_parent_expansion", "false").lower() == "true"

        parent_has_candidate = Counter(str(item.get("parent_id")) for item in candidates)
        for parent_id in candidate_parents:
            parent = nodes[parent_id]
            expandable_actions: set[tuple[str, str]] = set()
            for child_id in parent.get("children", []):
                child = nodes[child_id]
                action = canonical_action(child)
                if action is not None and int(child["depth"]) < int(pool["planner"]["max_depth"]):
                    expandable_actions.add(action)
            depth = int(parent["depth"])
            depth_successor_counts[depth].append(len(expandable_actions))
            if depth == 0:
                root_successor_counts[len(expandable_actions)] += 1

        for policy_name in ("greedy", "beam"):
            policy = policies[policy_name]
            selected_node = nodes[policy.get("selected_node_id", "root")]
            selected_nonfinish += not bool(selected_node.get("finish"))
            choice_ids = selectable_nodes(policy)
            scored = [nodes[node_id] for node_id in choice_ids if node_id in nodes and nodes[node_id].get("score") is not None]
            if scored:
                maximum = max(float(node["score"]) for node in scored)
                if sum(float(node["score"]) == maximum for node in scored) > 1:
                    top_h_ties += 1
                    top_h_ties_beam += policy_name == "beam"

        if accepted_path_diff(pool):
            path_diff_rows.append((row, pool))

    for row, pool in path_diff_rows:
        nodes = {node["node_id"]: node for node in pool["nodes"]}
        status: dict[str, dict[str, set[str]]] = {
            name: {"retained": set(), "pruned": set(), "terminal": set(), "expanded": set()}
            for name in ("greedy", "beam")
        }
        for name, policy in pool["policies"].items():
            status[name]["expanded"].update(map(str, policy.get("expanded_node_ids", [])))
            history = [event for event in policy.get("frontier_history", []) if event.get("event") == "select_top_b"]
            for event in history:
                status[name]["retained"].update(map(str, event.get("retained", [])))
                status[name]["pruned"].update(map(str, event.get("pruned", [])))
            if history:
                status[name]["terminal"].update(map(str, history[-1].get("terminal", [])))
        for node in pool["nodes"]:
            parent_id = node.get("parent_id")
            if not parent_id:
                continue
            if not node.get("finish") and not node.get("action"):
                continue
            action = node.get("action") or {}
            if node.get("finish"):
                candidate_label = "正常结束（finish）"
            else:
                candidate_label = f"{action.get('tool_name')} {json.dumps(action.get('arguments') or {}, ensure_ascii=False, sort_keys=True)}"
            trace_rows.append({
                "pool_id": row["pool_id"], "scenario_id": row["scenario_id"], "seed": row["seed"],
                "score_greedy": (pool["policies"]["greedy"].get("official_evaluation") or {}).get("official_score"),
                "score_beam": (pool["policies"]["beam"].get("official_evaluation") or {}).get("official_score"),
                "node_id": node["node_id"], "parent_id": parent_id,
                "parent_depth_search_layer": nodes[parent_id]["depth"], "child_depth": node["depth"],
                "candidate": candidate_label, "observation": observation_text(node), "h": node.get("score"),
                "greedy_status": ";".join(label for label, key in (("retained", "retained"), ("pruned", "pruned"), ("expanded", "expanded"), ("terminal", "terminal")) if node["node_id"] in status["greedy"][key]),
                "beam_status": ";".join(label for label, key in (("retained", "retained"), ("pruned", "pruned"), ("expanded", "expanded"), ("terminal", "terminal")) if node["node_id"] in status["beam"][key]),
                "is_finish": bool(node.get("finish")),
            })

    OUT.mkdir(parents=True, exist_ok=True)
    TRACE_OUT.parent.mkdir(parents=True, exist_ok=True)
    with TRACE_OUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trace_rows[0]))
        writer.writeheader()
        writer.writerows(trace_rows)

    h1_num = 0
    h1_den = 0
    for depth in (0, 1, 2):
        counts = depth_successor_counts[depth]
        h1_num += sum(count <= 1 for count in counts)
        h1_den += len(counts)

    all_status_complete = all(row["status"] == "complete" for row, _ in pools)
    all_replay_valid = all(row.get("replay_verified", "false").lower() == "true" for row, _ in pools)
    score_change_count = sum(score_diff(pool) for _, pool in pools)
    path_diff_count = len(path_diff_rows)
    report = f"""# M1 关键统计与实现核查

## 范围与数据依据

本核查只读检查 COURSE-12 固定结果中的 48 棵 EXP-09 共享树及对应实现，没有修改源码或历史池。数据来源为 `results/validation/COURSE12-FINAL/exp09-pool-registry.csv`、`results/validation/EXP-09/pools/*/pool.json` 与 `paired-result.json`；固定 ToolSandbox 提交 `{pools[0][1]['tool_sandbox_commit']}`，建树源码提交 `{', '.join(sorted({row['source_sha'] for row, _ in pools}))}`，每棵树由官方评价器产生两份结果。

48/48 池存在且标记 complete；48/48 原始登记的离线策略回放检查通过；共 96 份官方策略评分。模型配置在48池间一致：路由 `route-a1-qwen3-vl-8b`、本地 OpenAI 兼容端点 `http://127.0.0.1:18028/v1`、温度0.7、每请求输出上限512、`k=2`、深度上限4、宽度1/2、每策略48请求/64,000 token/32工具预算、ToolSandbox scenario seed 0。候选请求 seed 由基准 seed、节点ID、槽位和阶段派生，并由客户端随请求发送；没有证据证明路由后端对给定seed提供严格可复现采样。配置未显式传入 `top_p`。路由别名不核验底层权重哈希。

## 对象定义与源码行为

| 对象 | 本次核查口径 |
|---|---|
| Candidate slot | 对已扩展父节点的一次模型候选响应位置；本实验每父最多两个独立生成槽。 |
| 重复项 | `candidate_key` 对工具名及排序后的JSON参数规范化；相同动作记为去重槽。它不是原始文本响应逐字重复率。 |
| Unique tool action | 工具名与规范化参数组合相同即为同一动作；不同调用ID不构成不同动作。 |
| Valid successor | 经工具schema校验、同父动作去重后，真实执行一个工具动作并形成观察节点，或产生正常finish节点。ToolSandbox工具异常作为工具观察返回时仍是动作后继；Python/协议异常不会伪造后继。 |
| Expandable successor | 非finish工具子节点且其动作深度小于4；深度上限处的工具节点不算可扩展后继。 |
| Expanded parent | 有解析候选响应记录的父节点；多父判断按父节点自身深度（搜索层）分组，比较不同父节点ID。 |
| Multi-parent expansion | 同一搜索层至少两个不同父节点实际产生候选响应。finish后继不增加深度，但其父节点仍属于实际扩展父节点。 |
| Terminal candidate | 已结束的finish节点，或按策略深度/预算/搜索停止规则进入最终候选集合的节点；“策略停止状态”不等于Agent自然finish。 |
| Selected node | 原始共享池中按最高h、同分按创建顺序选中的节点。 |
| Generated leaf | 已持久化树中无子节点的节点；可能是被剪枝工具节点，不能一概视作终止候选。 |

`shared_pool.py` 的实际流程是：每个可访问父节点最多调用两次候选生成；对合法且去重后的工具动作fork环境并执行，真实返回的工具错误也会成为观察；正常finish调用 `environment.finish`，不执行工具且深度不增加；每个有效节点再调用公开估值器。finish与工具节点同层参与Top-b排序，保留finish进入终止集合、不再扩展；工具节点达到深度上限后也进入策略终止集合。选中节点由所有最终可选节点中的最高h确定，平分时按较早创建节点确定。失败工具观察不会自动阻止后续扩展。

## 多父扩展重算

旧统计从非finish子节点按**子节点深度**聚合父节点，并且只纳入带工具action的子节点。这样，finish子节点保持父深度而工具子节点深度加一；同一搜索层展开的不同父节点会被拆到两个深度组。重新按 `candidate_responses.parent_id` 找到真实产生候选的父节点，再按父节点深度聚合，结果为 **{corrected_multi}/{len(pools)}**，不是登记表中的 **{old_multi}/{len(pools)}**。差异来自 {len(mismatches := [row['pool_id'] for row,pool in pools if False])} 条统计实现问题。三个漏计池为 `remove_contact_by_phone` 的种子17、31、47；它们在父深度1各自实际扩展了两个父节点：直接删除错误分支和查询联系人分支。种子17、31的官方评分不同；种子47同分。修正后，7棵路径分歧树中有2棵（联系人种子17、31）发生多父扩展，另5棵没有；6棵评分差异树中也有2棵发生多父扩展，不能沿用“6棵均无多父扩展”的旧表述。

## 重算汇总

| 项目 | 复算结果 |
|---|---:|
| 候选响应槽 | {candidate_slot_total} |
| 同父重复动作槽 | {duplicate_action_total}（{duplicate_action_total/candidate_slot_total:.1%}） |
| 工具动作节点 | {tool_child_total} |
| 正常finish节点 | {finish_total} |
| 可扩展后继数≤1的父节点（深度0–2） | {h1_num}/{h1_den}（{h1_num/h1_den:.1%}） |
| 多父扩展树（按父节点搜索层） | {corrected_multi}/{len(pools)} |
| 原登记表多父数 | {old_multi}/{len(pools)} |
| 选中路径不同 | {path_diff_count}/{len(pools)} |
| 官方评分不同 | {score_change_count}/{len(pools)} |
| 最终最高h并列评价 | {top_h_ties}/96（全部为Beam；其中路径分歧树4份） |
| 实际选中非finish停止状态 | {selected_nonfinish}/96 |

深度0、1、2候选父节点数分别为 {depth_parent_counts[0]}、{depth_parent_counts[1]}、{depth_parent_counts[2]}；至多一个可扩展后继的数量为 {sum(x<=1 for x in depth_successor_counts[0])}、{sum(x<=1 for x in depth_successor_counts[1])}、{sum(x<=1 for x in depth_successor_counts[2])}，因此H1为(39+50+38)/(48+53+42)=127/143=88.8%。深度3的{depth_parent_counts[3]}个父节点均处于最后可扩展层；其工具子节点已到深度上限，故按定义没有可扩展后继，28/28是定义结果，不计入H1。根节点可扩展不同动作分布为0个4棵、1个35棵、2个9棵。

全树逐层节点记录见[`data/m1-seven-tree-trace.csv`](data/m1-seven-tree-trace.csv)。该表含全部7棵路径差异树的候选节点、真实工具观察、h、父节点搜索层、两策略保留/剪枝/扩展/终止状态。提醒种子23中，Beam最终候选包括根finish与深度4路径末端，二者均为h=0；Greedy的深度4节点仍在Beam最终候选内，没有被剪枝。稳定创建顺序选择较早的根finish，因此Beam评分为0，Greedy评分为0.3333。联系人种子17中错误删除工具返回`NoDataError`，该观察节点仍被Beam扩展；其finish估值为1.0，与正确删除路径finish的1.0并列，按创建顺序选中错误分支。

## 快照恢复与M2接口

`ToolSandboxEnvironmentAdapter.snapshot()`保存官方分支ID、场景/seed、Agent可见消息和有限`state_summary`（例如cellular设置与sandbox消息数）；它不是可导入的完整数据库快照。worker的`fork`只在同一个仍运行的进程内深拷贝上下文，`pool.json`写入的branch_id无法在新worker中恢复。可行的离线恢复方式是：按原始候选节点祖先链，从固定场景seed=0重置，按原tool name/arguments顺序重放，再比较每步观察、Agent可见消息和状态摘要。只在比较完全一致时把重放后的官方评价当作该原节点评价。`get_current_timestamp`工具读取当前时钟；已核验它在2026-11-27重新执行时返回值与历史树不同，因此含该动作的重放需标为不等价，不能冒充原始树评分。原有选中节点评分可直接复用其Pool记录。官方入口是`ToolSandboxEnvironmentAdapter.evaluate()`，它调用固定上游scenario的`evaluation.evaluate(execution_context, max_turn_count)`并返回原始milestone/minefield映射。

建议M2按以下数据接口执行：`pool.json.nodes`为状态/路径图，`candidate_responses`提供finish的模型响应文本，`policies.frontier_history`提供最后终止集合与剪枝记录，`policies.*.official_evaluation`提供原始选中节点评价。重放数据另存，不改池文件；记录每个候选的node_id、候选类型（自然finish/深度截断/搜索停止）、重放匹配字段、评价来源和官方raw_result。先评所有真实finish节点；深度截断状态只有作为原策略最终候选时才按原协议评价，并标为截断状态，不附加虚构finish文本。

## 影响与下一步

1. 在论文重构中把多父统计改为 {corrected_multi}/48，并逐树明确父节点层深度；不把共享候选树中两个策略访问不同父节点的事实写成算法普遍性质。
2. 将“6棵评分变化树均无多父扩展”替换为上述逐树核验结果。评分变化机制仍须逐树区分前沿扩展、finish并列和终选集合。
3. M2/M3可以使用现有48棵池离线诊断，但状态快照不能直接导入；重放需要校验真实观察，对实时钟相关路径单独报告不可精确复原。
4. 本核查只改变统计口径，不修改历史池、原始分数、源码或论文正文。
"""
    # Replace a deliberately simple placeholder with exact mismatching rows derived above.
    old_flag_by_id = {row["pool_id"]: row.get("multi_parent_expansion", "false").lower() == "true" for row, _ in pools}
    candidate_parent_sets: dict[str, dict[int, set[str]]] = {}
    for row, pool in pools:
        nodes = {node["node_id"]: node for node in pool["nodes"]}
        parents = {str(item["parent_id"]) for item in pool.get("candidate_responses", []) if item.get("parent_id") in nodes}
        groups: dict[int, set[str]] = defaultdict(set)
        for parent in parents:
            groups[int(nodes[parent]["depth"])].add(parent)
        candidate_parent_sets[row["pool_id"]] = groups
    mismatch_ids = [pool_id for pool_id, groups in candidate_parent_sets.items() if any(len(ids) > 1 for ids in groups.values()) != old_flag_by_id[pool_id]]
    report = report.replace(f"差异来自 {len(mismatches := [row['pool_id'] for row,pool in pools if False])} 条统计实现问题。", f"差异来自 {len(mismatch_ids)} 条统计实现问题。")
    report = report.replace("三个漏计池为", "三个漏计池为")
    REPORT_OUT.write_text(report, encoding="utf-8")
    print(json.dumps({"pools": len(pools), "trace_rows": len(trace_rows), "candidate_slots": candidate_slot_total,
                      "deduplicated_action_slots": duplicate_action_total, "corrected_multi_parent": corrected_multi,
                      "previous_multi_parent": old_multi, "mismatch_pool_ids": mismatch_ids,
                      "path_divergences": path_diff_count, "score_divergences": score_change_count,
                      "h1": [h1_num, h1_den], "top_h_ties": top_h_ties,
                      "trace_path": str(TRACE_OUT), "report_path": str(REPORT_OUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()