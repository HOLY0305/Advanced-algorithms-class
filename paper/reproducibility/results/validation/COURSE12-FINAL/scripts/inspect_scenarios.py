from __future__ import annotations

import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from agent_eval.environments.toolsandbox import ToolSandboxEnvironmentAdapter  # noqa: E402


def main() -> int:
    subset_path = ROOT / "src" / "configs" / "course12-official-10-subset.yaml"
    subset = yaml.safe_load(subset_path.read_text(encoding="utf-8"))
    output = [
        "# COURSE-12 官方十场景读取核验",
        "",
        f"ToolSandbox commit: `{subset['source']['commit']}`；scenario_seed={subset['scenario_seed']}。",
        "仅记录官方环境加载后的公开任务文字与 Agent allowlist 工具名，不读取或输出隐藏评价条件。",
        "",
    ]
    diagnostic_dir = ROOT / "results" / "validation" / "COURSE12-FINAL" / "logs" / "scenario-worker"
    for entry in subset["scenarios"]:
        scenario_id = entry["id"]
        environment = ToolSandboxEnvironmentAdapter(
            scenario_seed=0,
            subset_config="configs/course12-official-10-subset.yaml",
            diagnostic_dir=diagnostic_dir,
        )
        try:
            task = environment.load_task(scenario_id)
            handle = environment.reset(task, 17)
            output.extend(
                [
                    f"## `{scenario_id}`",
                    "",
                    f"工具（{len(task.tools)}）：" + ", ".join(f"`{tool.name}`" for tool in task.tools),
                    "",
                    "公开任务文字：",
                    "",
                    "> " + task.task_text.replace("\n", "\n> "),
                    "",
                ]
            )
        finally:
            environment.shutdown()

    target = ROOT / "results" / "validation" / "COURSE12-FINAL" / "scenario-readiness.md"
    target.write_text("\n".join(output) + "\n", encoding="utf-8")
    print(f"loaded={len(subset['scenarios'])} output={target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
