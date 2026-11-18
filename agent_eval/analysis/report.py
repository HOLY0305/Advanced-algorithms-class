from __future__ import annotations

import csv
import json
import os
import subprocess
import textwrap
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_eval.analysis.metrics import AnalysisTables
from agent_eval.analysis.reader import RunRecord


class ReportWriter:
    def __init__(self, results_root: str | Path) -> None:
        self.results_root = Path(results_root).resolve()

    def write(self, tables: AnalysisTables, records: list[RunRecord]) -> Path:
        parent = self.results_root / "analysis"
        parent.mkdir(parents=True, exist_ok=True)
        while True:
            analysis_id = uuid.uuid4().hex
            output = parent / analysis_id
            try:
                output.mkdir(exist_ok=False)
                break
            except FileExistsError:
                continue
        self._write_csv(output / "runs.csv", tables.runs)
        self._write_csv(output / "groups.csv", tables.groups)
        self._write_csv(output / "failures.csv", tables.failures)
        (output / "metadata.json").write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "analysis_id": analysis_id,
                    "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "input_run_ids": tables.input_run_ids,
                    "excluded": tables.exclusions,
                    "budget_effect_points": tables.budget_points,
                    "code_version": self._git_version(),
                    "metric_notes": {
                        "mini_success_rate": "completed Mini Runs with a boolean independent task_success only",
                        "toolsandbox_score": "official raw similarity; never converted to Mini binary success",
                        "resource_cost": "token and call counts only; no currency cost is inferred",
                        "unknown_tokens": "left blank in token totals and counted separately",
                    },
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        self._charts(output, tables)
        (output / "research-notes.md").write_text(self._research_notes(tables, records), encoding="utf-8")
        return output

    @staticmethod
    def _git_version() -> str | None:
        try:
            completed = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[2],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            return completed.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        headers: list[str] = []
        for row in rows:
            for key in row:
                if key not in headers:
                    headers.append(key)
        if not headers:
            headers = ["run_id", "sequence", "node_id", "issue_type", "message", "path"] if path.name == "failures.csv" else ["cohort_id", "algorithm", "run_count"]
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=headers, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})

    @staticmethod
    def _charts(output: Path, tables: AnalysisTables) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.family"] = ["DejaVu Sans", "Arial", "sans-serif"]

        def save(fig, stem: str) -> None:
            fig.tight_layout()
            fig.savefig(output / f"{stem}.png", dpi=150)
            fig.savefig(output / f"{stem}.svg")
            plt.close(fig)

        mini_rows = [row for row in tables.groups if row["mini_success_rate"] is not None]
        official_rows = [row for row in tables.groups if row["toolsandbox_score_mean"] is not None]
        figure_height = max(4.5, 0.9 * max(len(mini_rows), len(official_rows), 1) + 2.0)
        fig, axes = plt.subplots(1, 2, figsize=(13, figure_height))
        for ax, rows, metric, title in (
            (axes[0], mini_rows, "mini_success_rate", "Mini · independent task success"),
            (axes[1], official_rows, "toolsandbox_score_mean", "ToolSandbox · official similarity"),
        ):
            if rows:
                sample_key = "mini_success_denominator" if metric == "mini_success_rate" else "toolsandbox_score_count"
                labels = [
                    f"{row['algorithm']}\n{textwrap.fill((row['scenario_id'] or row['task_id']).replace('_', ' '), width=28)}\n(n={row[sample_key]})"
                    for row in rows
                ]
                values = [row[metric] for row in rows]
                positions = list(range(len(rows)))
                ax.barh(positions, values, color=["#3977a8" if row["algorithm"] == "greedy" else "#d17a28" for row in rows])
                ax.set_yticks(positions, labels)
                ax.invert_yaxis()
                ax.set_xlim(0, 1.05)
                ax.tick_params(axis="y", labelsize=8)
            else:
                ax.text(.5, .5, "No eligible runs", ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
            ax.set_title(title)
            ax.set_xlabel(metric.replace("_", " "))
            ax.set_ylabel("")
        fig.suptitle("Algorithm outcomes by environment; each bar shows its task/scenario and metric denominator")
        save(fig, "algorithm-effects")

        cost_rows = [row for row in tables.runs if isinstance(row["selected_path_tool_executions"], (int, float)) or isinstance(row["all_exploration_tool_executions"], (int, float))]
        fig, ax = plt.subplots(figsize=(max(12, len(cost_rows) * 1.25), 5.5))
        if cost_rows:
            positions = list(range(len(cost_rows)))
            selected = [row["selected_path_tool_executions"] or 0 for row in cost_rows]
            explored = [row["all_exploration_tool_executions"] or 0 for row in cost_rows]
            ax.bar([x - .18 for x in positions], selected, width=.36, label="selected path")
            ax.bar([x + .18 for x in positions], explored, width=.36, label="all exploration")
            labels = [f"{row['environment']} / {row['scenario_id'] or row['task_id']}\n{row['run_id'][:8]} (n=1)" for row in cost_rows]
            ax.set_xticks(positions, labels, rotation=45, ha="right")
            ax.legend()
        else:
            ax.text(.5, .5, "No tool-cost records", ha="center", va="center", transform=ax.transAxes)
        ax.set_ylabel("Executed tool calls")
        ax.set_title(f"Selected path vs all-exploration tool calls; {len(cost_rows)} Runs (n=1 per Run)")
        save(fig, "exploration-cost")

        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for point in tables.budget_points:
            identity = point["scenario_id"] or point["task_id"] or "unspecified task"
            grouped.setdefault((point["environment"], point["algorithm"], identity), []).append(point)
        for ax, environment, title, ylabel in (
            (axes[0], "mini", "Mini controlled cohorts", "Independent success rate"),
            (axes[1], "toolsandbox", "ToolSandbox controlled cohorts", "Official raw similarity"),
        ):
            env_groups = [(key, points) for key, points in grouped.items() if key[0] == environment]
            if not env_groups:
                ax.text(.5, .55, f"{environment}: no eligible budget cohort", ha="center", va="center", transform=ax.transAxes)
            for (_, algorithm, scenario), points in env_groups:
                points.sort(key=lambda point: point["max_total_tokens"])
                color = "#3977a8" if algorithm == "greedy" else "#d17a28"
                marker = "o" if algorithm == "greedy" else "s"
                marker_size = 8 if algorithm == "greedy" else 6
                legend_label = f"{textwrap.fill(scenario.replace('_', ' '), width=28)} · {algorithm}"
                valid_points = [point for point in points if point["value"] is not None]
                if len(valid_points) > 1:
                    ax.plot(
                        [point["max_total_tokens"] for point in valid_points],
                        [point["value"] for point in valid_points],
                        marker=marker,
                        markersize=marker_size,
                        markerfacecolor="white",
                        markeredgecolor=color,
                        color=color,
                        label=legend_label,
                    )
                elif valid_points:
                    ax.scatter(
                        [valid_points[0]["max_total_tokens"]],
                        [valid_points[0]["value"]],
                        marker=marker,
                        s=marker_size * marker_size,
                        facecolors="white",
                        edgecolors=color,
                        linewidths=1.5,
                        label=legend_label,
                        zorder=3 if algorithm == "beam" else 2,
                    )
                for point in points:
                    if point["value"] is not None:
                        vertical_offset = 10 if algorithm == "greedy" else -17
                        annotation = f"{algorithm} · n={point['sample_count']}"
                        ax.annotate(
                            annotation,
                            (point["max_total_tokens"], point["value"]),
                            xytext=(8, vertical_offset),
                            textcoords="offset points",
                            fontsize=8,
                            color=color,
                        )
            if env_groups:
                ax.legend(fontsize=7, loc="best")
            if any(not point["estimable"] for point in tables.budget_points if point["environment"] == environment):
                title = f"{title}\nSingle level: effect difference not estimable"
            ax.set_xlabel("max_total_tokens")
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=10)
            ax.margins(x=0.18, y=0.22)
        save(fig, "budget-effect")

    @staticmethod
    def _research_notes(tables: AnalysisTables, records: list[RunRecord]) -> str:
        lines = [
            "# Research notes",
            "",
            "## Input and scope",
            "",
            f"- Included Run IDs: {', '.join(tables.input_run_ids) if tables.input_run_ids else 'none'}.",
            f"- Cohort exclusions and data-quality issues: {len(tables.exclusions)}; see `metadata.json`.",
            "- Mini binary success and ToolSandbox official raw similarity are reported separately.",
            "- Unknown token usage stays unknown; no monetary price is inferred.",
            "",
            "## Observations from saved Runs",
            "",
        ]
        mini = [row for row in tables.runs if row["analysis_eligible"] and row["environment"] == "mini"]
        official = [row for row in tables.runs if row["analysis_eligible"] and row["environment"] == "toolsandbox"]
        legacy = [row for row in tables.runs if not row["analysis_eligible"]]
        if legacy:
            lines.append(f"- {len(legacy)} legacy M1/M2-style Run(s) were read but excluded from M3/M4 algorithm and budget comparisons because required search metadata is absent: {', '.join(row['run_id'] for row in legacy)}.")
        if mini:
            success_rows = [row for row in mini if row["mini_success_for_rate"] is not None]
            if success_rows:
                count = sum(row["mini_success_for_rate"] is True for row in success_rows)
                lines.append(f"- Mini: {count}/{len(success_rows)} completed runs with an independent boolean evaluation succeeded. Sample IDs: {', '.join(row['run_id'] for row in success_rows)}.")
            for row in mini:
                source = next((record for record in records if record.run_id == row["run_id"]), None)
                if source:
                    search = source.result.get("search_metrics") or {}
                    lines.append(f"- `{row['run_id']}` ({row['algorithm']}, {row['task_id']}): selected path {row['selected_path_steps']} steps; all exploration used {row['llm_requests']} requests, {row['known_total_tokens']} known tokens, and {row['all_exploration_tool_executions']} executed tools; candidate slots={search.get('candidate_slots_generated')}, created={search.get('candidate_nodes_created')}, pruned={search.get('nodes_pruned')}.")
        if official:
            values = [row for row in official if isinstance(row["toolsandbox_raw_score"], (int, float))]
            lines.append(f"- ToolSandbox: {len(values)} runs have official raw similarity; values are not reinterpreted as Mini success. Run IDs: {', '.join(row['run_id'] for row in values) if values else 'none'}.")
            for row in values:
                lines.append(f"- `{row['run_id']}` ({row['algorithm']}, {row['scenario_id']}): official similarity={row['toolsandbox_raw_score']}; selected path={row['selected_path_steps']} steps/{row['selected_path_tool_executions']} tool executions; full search={row['llm_requests']} requests/{row['known_total_tokens']} known tokens/{row['all_exploration_tool_executions']} tools.")
        heuristic_records = []
        for record in records:
            scores = [event for event in record.events if event.get("event_type") == "heuristic_score" and isinstance(event.get("payload", {}).get("score"), (int, float))]
            if scores:
                heuristic_records.append((record, scores))
        if heuristic_records:
            lines.extend(["", "## Search parameters, budget, and heuristic evidence", ""])
            for record, scores in heuristic_records:
                values = [event["payload"]["score"] for event in scores]
                planner = record.config.get("planner", {})
                budget = record.config.get("budget", {})
                score_sequences = ", ".join(str(event["sequence"]) for event in scores)
                evaluation_sequences = ", ".join(str(event["sequence"]) for event in record.events if event.get("event_type") == "evaluation") or "none"
                search = record.result.get("search_metrics") or {}
                all_cost = search.get("all_exploration_cost") or {}
                selected_cost = search.get("selected_path_cost") or {}
                extra_requests = (all_cost.get("llm_requests") or 0) - (selected_cost.get("llm_requests") or 0)
                selected_node = record.result.get("selected_node_id")
                terminal = [
                    event for event in scores
                    if event.get("node_id") == selected_node
                ]
                estimate = terminal[-1] if terminal else None
                evaluation_events = [event for event in record.events if event.get("event_type") == "evaluation"]
                final_value = None
                final_label = None
                if record.result.get("execution_status") == "completed":
                    if record.metadata.get("environment") == "mini" and isinstance(record.result.get("native_score"), (int, float)):
                        final_value = record.result["native_score"]
                        final_label = "Mini native score"
                    elif record.metadata.get("environment") == "toolsandbox":
                        evaluation = record.result.get("evaluation") or {}
                        if isinstance(evaluation, dict) and isinstance(evaluation.get("similarity"), (int, float)):
                            final_value = evaluation["similarity"]
                            final_label = "ToolSandbox official similarity"
                if estimate and final_value is not None:
                    delta = estimate["payload"]["score"] - final_value
                    comparison = (
                        f"selected terminal estimate={estimate['payload']['score']:.6f} at sequence {estimate['sequence']}; "
                        f"{final_label}={final_value:.6f} at sequence(s) "
                        f"{', '.join(str(event['sequence']) for event in evaluation_events) or 'result.json'}; "
                        f"descriptive estimate-minus-result={delta:+.6f}."
                    )
                else:
                    comparison = "no comparable completed selected-terminal estimate and evaluator result are available."
                lines.append(
                    f"- `{record.run_id}`: branch_factor={planner.get('branch_factor')}, beam_width={planner.get('beam_width')}, max_depth={planner.get('max_depth')}; limits token/request/tool={budget.get('max_total_tokens')}/{budget.get('max_llm_requests')}/{budget.get('max_tool_executions')}. {len(values)} heuristic events at sequences {score_sequences}, range={min(values):.3f}–{max(values):.3f}, mean={sum(values)/len(values):.3f}; {comparison} Final evaluation event sequence(s): {evaluation_sequences}. Full exploration used {extra_requests} more model requests than the selected-path cost."
                )
            lines.append("- The selected-terminal estimate/result differences above are descriptive observations; Mini native score and ToolSandbox similarity have different evaluator semantics. These few Runs do not establish general calibration, estimator bias/noise, or causality. M3 and M4 paired Runs show duplicate candidates and no Beam pruning, so these observations provide no evidence of a Beam advantage or general conditions where Beam is preferable.")
        if tables.budget_points:
            lines.extend(["", "## Budget-effect cohort", ""])
            estimable = sum(point["estimable"] for point in tables.budget_points)
            lines.append(f"- {len(tables.budget_points)} environment/algorithm/cohort budget points were produced; {estimable} belongs to cohorts with at least two token-budget levels. Mini and ToolSandbox are plotted in separate panels; see `metadata.json` and `budget-effect.svg` for levels, denominators, and Run IDs.")
            for point in tables.budget_points:
                identity = point["scenario_id"] or point["task_id"]
                label = point["value"] if point["value"] is not None else "unavailable"
                caveat = "estimable cohort point" if point["estimable"] else "single-level point; difference not estimable"
                lines.append(f"- `{identity}` / {point['algorithm']}: max_total_tokens={point['max_total_tokens']}, metric={point['metric']}, value={label}, n={point['sample_count']}, Run IDs={point['run_ids']} ({caveat}).")
        else:
            lines.extend(["", "## Budget-effect cohort", "", "- No eligible token-budget observations were available; the separate environment panels state that no eligible cohort was found."])
        lines.extend([
            "",
            "## Limits",
            "",
            "- These are observed historical Runs, not a powered experiment. Parameter or algorithm differences are not treated as causal effects.",
            "- Historical technical errors remain technical errors even if an older result file contains an evaluation field; score summaries include raw ToolSandbox values only for records that carry them, and status counts remain separate.",
            "- Failed or stopped traces can be located by Run ID and event sequence in `failures.csv`.",
            "",
        ])
        event_failures = [row for row in tables.failures if row.get("sequence") is not None]
        if event_failures:
            refs = ", ".join(f"{row['run_id']}#seq={row['sequence']} ({row['issue_type']})" for row in event_failures)
            lines.insert(lines.index("## Limits") + 2, f"- Failure/event references in this input: {refs}.")
        return "\n".join(lines)
