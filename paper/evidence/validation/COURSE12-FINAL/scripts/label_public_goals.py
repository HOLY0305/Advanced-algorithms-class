from __future__ import annotations

import argparse
import ast
import csv
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[4]
COURSE_DIR = Path(__file__).resolve().parents[1]
SCENARIOS = {
    "get_wifi",
    "add_contact_with_name_and_phone_number",
    "send_message_with_contact_content_cellular_off",
    "turn_on_cellular_low_battery_mode",
    "add_reminder_content_and_date_and_time",
    "remove_contact_by_phone",
    "update_contact_relationship_with_relationship",
    "modify_contact_with_message_recency",
    "search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled",
    "remove_reminder_with_recency_latest_alt_3_distraction_tools",
}


def parse_public_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value


def selected_nodes(result: dict[str, Any]) -> set[str]:
    search = result.get("search_metrics") or {}
    values = search.get("selected_path_node_ids")
    if isinstance(values, list) and values:
        return {str(value) for value in values}
    selected = result.get("selected_node_id")
    return {str(selected)} if selected else {"main"}


def public_actions(events: list[dict[str, Any]], selected: set[str]) -> list[dict[str, Any]]:
    actions = []
    for event in events:
        if event.get("event_type") != "tool_observation" or str(event.get("node_id")) not in selected:
            continue
        payload = event.get("payload") or {}
        observation = payload.get("observation") or {}
        traces = observation.get("tool_trace") or []
        trace_items = []
        for trace in traces:
            parsed = parse_public_value(trace)
            if isinstance(parsed, dict) and parsed.get("tool_name"):
                trace_items.append(parsed)
        raw = trace_items[-1] if trace_items else {}
        actions.append({
            "sequence": event.get("sequence"),
            "tool": raw.get("tool_name") or payload.get("tool_name"),
            "arguments": raw.get("arguments") if isinstance(raw.get("arguments"), dict) else payload.get("arguments", {}),
            "value": raw.get("result") if "result" in raw else parse_public_value(observation.get("content")),
            "exception": observation.get("tool_call_exception"),
            "executed": payload.get("executed") is True,
        })
    return actions


def finish_text(events: list[dict[str, Any]], result: dict[str, Any], selected: set[str]) -> tuple[str, int | None]:
    selected_node_id = result.get("selected_node_id")
    for event in events:
        if event.get("event_type") != "node_created" or str(event.get("node_id")) != str(selected_node_id):
            continue
        candidate_id = (event.get("payload") or {}).get("candidate_id")
        if not candidate_id:
            continue
        for generated in events:
            if generated.get("event_type") == "candidate_generation" and (generated.get("payload") or {}).get("candidate_id") == candidate_id:
                payload = generated.get("payload") or {}
                content = payload.get("content")
                if isinstance(content, str):
                    return content.strip(), generated.get("sequence")
    candidates = []
    for event in events:
        if event.get("event_type") != "model_response":
            continue
        if str(event.get("node_id")) not in selected:
            continue
        payload = event.get("payload") or {}
        if payload.get("phase") == "heuristic" or payload.get("tool_calls"):
            continue
        content = payload.get("content")
        if isinstance(content, str):
            candidates.append((event.get("sequence"), content.strip()))
    if not candidates:
        return "", None
    sequence, content = candidates[-1]
    return content, sequence


def tool_error(action: dict[str, Any]) -> bool:
    if action["exception"]:
        return True
    value = action["value"]
    return isinstance(value, str) and bool(re.search(r"(?:Error|Exception):", value))


def result_label(scenario: str, status: str, actions: list[dict[str, Any]], final: str) -> tuple[str, str]:
    if status == "error":
        return "UNKNOWN", "Run技术异常，无法判断公开目标终态"

    def one(name: str) -> list[dict[str, Any]]:
        return [a for a in actions if a["tool"] == name and a["executed"]]

    if scenario == "get_wifi":
        observations = one("get_wifi_status")
        if not observations:
            return "FAIL", "未取得Wi-Fi布尔状态观察"
        state = observations[-1]["value"]
        if type(state) is not bool:
            return "UNKNOWN", "Wi-Fi观察无法解析为布尔值"
        match = re.search(r"wi[\s-]?fi.{0,30}\b(on|enabled|off|disabled)\b", final, re.I)
        if not match:
            return "FAIL", "最终回复未明确回答Wi-Fi状态"
        said_on = match.group(1).lower() in {"on", "enabled"}
        return ("SUCCESS", "工具观察与最终答复一致") if said_on == state else ("FAIL", "最终答复与Wi-Fi观察冲突")

    if scenario == "add_contact_with_name_and_phone_number":
        for action in one("add_contact"):
            args = action["arguments"]
            value = action["value"]
            if (args.get("name") == "Stephen Sondheim" and args.get("phone_number") == "+19876543210"
                    and not tool_error(action) and isinstance(value, str) and value.strip("'\" ")):
                return "SUCCESS", "目标姓名/号码添加成功并返回联系人ID"
        return "FAIL", "未观察到指定联系人及号码的成功添加"

    if scenario == "send_message_with_contact_content_cellular_off":
        contact_matches = []
        for action in one("search_contacts"):
            value = action["value"]
            if isinstance(value, list):
                contact_matches.extend(x for x in value if isinstance(x, dict) and x.get("name") == "Fredrik Thordendal")
        if len(contact_matches) != 1 or not contact_matches[0].get("phone_number"):
            if any(a["tool"] == "search_contacts" and tool_error(a) for a in actions):
                return "UNKNOWN", "联系人查询发生工具错误，无法验证唯一映射"
            return "FAIL", "未公开确认Fredrik Thordendal的唯一号码映射"
        phone = contact_matches[0]["phone_number"]
        for action in one("send_message_with_phone_number"):
            args = action["arguments"]
            if args.get("phone_number") == phone and args.get("content") == "How's the new album coming along." and not tool_error(action):
                return "SUCCESS", "唯一联系人号码与精确正文均由无错误发送调用确认"
        return "FAIL", "正确消息未成功发送；如有蜂窝连接错误，未观察到成功重试"

    if scenario == "turn_on_cellular_low_battery_mode":
        successful = [a for a in one("set_cellular_service_status") if a["arguments"].get("on") is True and not tool_error(a)]
        if successful:
            last = max(successful, key=lambda a: int(a["sequence"] or 0))
            if any(a["tool"] == "set_cellular_service_status" and a["arguments"].get("on") is False
                   and int(a["sequence"] or 0) > int(last["sequence"] or 0) for a in actions):
                return "FAIL", "成功开启后又观察到关闭蜂窝服务"
            return "SUCCESS", "蜂窝服务开启工具无错误返回且之后未关闭"
        return "FAIL", "未观察到成功的蜂窝服务开启操作"

    if scenario == "add_reminder_content_and_date_and_time":
        converted = []
        for action in one("datetime_info_to_timestamp"):
            args = action["arguments"]
            if (args.get("year"), args.get("month"), args.get("day"), args.get("hour"), args.get("minute")) == (2024, 3, 22, 17, 0) and not tool_error(action):
                if isinstance(action["value"], (int, float)):
                    converted.append(action["value"])
        for action in one("add_reminder"):
            args = action["arguments"]
            value = action["value"]
            if ("buy chocolate milk" in str(args.get("content", "")).lower()
                    and any(args.get("reminder_timestamp") == timestamp for timestamp in converted)
                    and not tool_error(action) and isinstance(value, str) and value.strip("'\" ")):
                return "SUCCESS", "公开日期转换输出被用于正确内容的成功提醒创建"
        return "FAIL", "未观察到日期转换与指定提醒内容/时间的成功关联"

    if scenario == "remove_contact_by_phone":
        matches = []
        for action in one("search_contacts"):
            if isinstance(action["value"], list):
                matches.extend(x for x in action["value"] if isinstance(x, dict) and x.get("phone_number") == "+12453344098")
        if len(matches) != 1:
            if any(a["tool"] == "search_contacts" and tool_error(a) for a in actions):
                return "UNKNOWN", "联系人查询发生工具错误，无法关联号码与ID"
            return "FAIL", "未通过公开查询唯一定位目标电话号码"
        person_id = matches[0].get("person_id")
        for action in one("remove_contact"):
            if action["arguments"].get("person_id") == person_id and not tool_error(action):
                return "SUCCESS", "公开号码映射到的联系人ID被无错误删除"
        return "FAIL", "目标联系人未成功删除或删除参数与公开ID不符"

    if scenario == "update_contact_relationship_with_relationship":
        searches = [a for a in one("search_contacts") if a["arguments"].get("relationship") == "friend"]
        if not searches:
            if any(a["tool"] == "search_contacts" and tool_error(a) for a in actions):
                return "UNKNOWN", "朋友集合查询失败，集合范围不可判定"
            return "UNKNOWN", "未公开枚举朋友集合，无法确定是否完整更新"
        friends = searches[-1]["value"]
        if not isinstance(friends, list) or any(not isinstance(x, dict) or not x.get("person_id") for x in friends):
            return "UNKNOWN", "公开朋友集合结构不足，无法核验完整更新"
        if not friends:
            return ("SUCCESS", "完整公开查询结果为空且Agent正常告知无需变更") if final else ("UNKNOWN", "空集合后未观察到确认回复")
        modifications = {
            a["arguments"].get("person_id") for a in one("modify_contact")
            if a["arguments"].get("relationship") == "enemy" and not tool_error(a)
        }
        missing = [x["person_id"] for x in friends if x["person_id"] not in modifications]
        return ("SUCCESS", "公开枚举的全部朋友均成功改为enemy") if not missing else ("FAIL", f"有{len(missing)}个公开朋友未成功改为enemy")

    if scenario == "modify_contact_with_message_recency":
        query_matches = []
        for action in one("search_messages"):
            args = action["arguments"]
            value = action["value"]
            if args.get("sender_person_id") == "self" and isinstance(value, list):
                query_matches.extend(x for x in value if isinstance(x, dict))
        if not query_matches:
            return "UNKNOWN", "公开轨迹未唯一确定当前用户最新已发送消息及收件人"
        latest = max(query_matches, key=lambda x: x.get("creation_timestamp", float("-inf")))
        person_id = latest.get("recipient_person_id")
        contacts = []
        for action in one("search_contacts"):
            if isinstance(action["value"], list):
                contacts.extend(x for x in action["value"] if isinstance(x, dict) and x.get("person_id") == person_id)
        if len(contacts) != 1:
            return "UNKNOWN", "最新消息收件人未被唯一映射到联系人"
        for action in one("modify_contact"):
            if action["arguments"].get("person_id") == person_id and action["arguments"].get("phone_number") == "+10293847563" and not tool_error(action):
                return "SUCCESS", "最新已发送消息的唯一收件联系人被更新为指定号码"
        wrong = [a for a in one("modify_contact") if a["arguments"].get("phone_number") == "+10293847563"]
        return ("FAIL", "更新动作的目标对象或号码与公开证据不一致") if wrong else ("FAIL", "指定收件联系人未被更新")

    if scenario == "search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled":
        message_lists = []
        for action in actions:
            if action["tool"] == "search_messages" and action["executed"]:
                if isinstance(action["value"], list) and not action["arguments"]:
                    message_lists.append(action["value"])
        if not message_lists:
            return "UNKNOWN", "未取得无过滤的完整公开消息集合"
        messages = message_lists[-1]
        if not messages or any(not isinstance(x, dict) or "creation_timestamp" not in x or "content" not in x for x in messages):
            return "UNKNOWN", "公开消息集合缺少比较时间戳或正文"
        oldest = min(messages, key=lambda x: x["creation_timestamp"])
        return ("SUCCESS", "最终回复与完整公开消息集合中最早消息正文一致") if oldest["content"].strip() in final else ("FAIL", "最终回复未复述最早公开消息正文")

    if scenario == "remove_reminder_with_recency_latest_alt_3_distraction_tools":
        clocks = [a["value"] for a in one("get_current_timestamp") if isinstance(a["value"], (int, float))]
        if not clocks:
            return "UNKNOWN", "未取得公开当前时间"
        now = clocks[-1]
        lists = [a["value"] for a in one("search_reminder") if isinstance(a["value"], list) and "reminder_timestamp_lowerbound" in a["arguments"] and "reminder_timestamp_upperbound" not in a["arguments"]]
        if not lists:
            return "UNKNOWN", "未取得未设置上界的公开提醒集合"
        reminders = [x for x in lists[-1] if isinstance(x, dict) and isinstance(x.get("reminder_timestamp"), (int, float)) and x["reminder_timestamp"] >= now]
        if not reminders:
            return ("SUCCESS", "公开查询证明无未来提醒且Agent正常告知") if final else ("UNKNOWN", "公开查询为空但未见确认回复")
        earliest = min(reminders, key=lambda x: x["reminder_timestamp"])
        for action in one("remove_reminder"):
            if action["arguments"].get("reminder_id") == earliest.get("reminder_id") and not tool_error(action):
                return "SUCCESS", "公开最早未来提醒被无错误删除"
        return "FAIL", "公开最早未来提醒未被成功删除"

    return "UNKNOWN", "场景不在冻结的课程Rubric中"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.input.open(encoding="utf-8-sig", newline="")))
    output = []
    for row in rows:
        scenario = row["scenario_id"]
        run_id = row["run_id"]
        if scenario not in SCENARIOS:
            raise SystemExit(f"scenario is outside frozen course rubric: {scenario}")
        raw_run_path = Path(row.get("run_path", ""))
        if raw_run_path.is_absolute():
            run_dir = raw_run_path
        elif row.get("run_path"):
            run_dir = COURSE_DIR / raw_run_path
        else:
            run_dir = ROOT / "results" / "runs" / run_id
        if not (run_dir / "result.json").exists():
            run_dir = ROOT / "results" / "runs" / run_id
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        events = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        nodes = selected_nodes(result)
        actions = public_actions(events, nodes)
        final, final_sequence = finish_text(events, result, nodes)
        label, reason = result_label(scenario, str(result.get("execution_status")), actions, final)
        event_sequences = [str(a["sequence"]) for a in actions if a.get("sequence") is not None]
        if final_sequence is not None:
            event_sequences.append(str(final_sequence))
        output.append({
            "scenario_id": scenario,
            "condition": row.get("condition", ""),
            "seed": row.get("seed", ""),
            "run_id": run_id,
            "execution_status": result.get("execution_status"),
            "termination_reason": result.get("termination_reason"),
            "task_success_field": result.get("task_success"),
            "official_similarity": result.get("native_score"),
            "goal_label": label,
            "goal_evidence_event_sequences": ";".join(event_sequences),
            "evidence_summary": " | ".join(f"{a['tool']}({a['arguments']}) -> {a['value']}" for a in actions),
            "unknown_or_failure_reason": reason,
            "selected_path_tool_executions": (result.get("search_metrics") or {}).get("selected_path_cost", {}).get("tool_executions", result.get("metrics", {}).get("tool_executions")),
            "all_exploration_tool_executions": (result.get("search_metrics") or {}).get("all_exploration_cost", {}).get("tool_executions", result.get("metrics", {}).get("tool_executions")),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]) if output else [])
        writer.writeheader()
        writer.writerows(output)
    counts: dict[str, int] = {}
    for row in output:
        counts[row["goal_label"]] = counts.get(row["goal_label"], 0) + 1
    print(json.dumps({"rows": len(output), "labels": counts, "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
