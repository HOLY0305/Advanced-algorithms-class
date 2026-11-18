from __future__ import annotations

from pathlib import Path
from typing import Callable, TypeVar

from agent_eval.analysis.reader import ReadIssue, RunReader, RunRecord
from agent_eval.config import ConfigError, RunConfig, load_config


T = TypeVar("T")


class ReplayService:
    """Prepare a historical M3/M4 configuration and delegate a new Run."""

    def __init__(self, results_root: str | Path, project_root: str | Path) -> None:
        self.results_root = Path(results_root).resolve()
        self.project_root = Path(project_root).resolve()
        self.reader = RunReader()

    def source(self, source_run_id: str) -> tuple[RunRecord, RunConfig]:
        run_dir = (self.results_root / "runs" / source_run_id).resolve()
        if run_dir.parent != (self.results_root / "runs").resolve():
            raise ConfigError("source_run_id must be a single Run ID")
        record = self.reader.read(run_dir)
        if isinstance(record, ReadIssue):
            raise ConfigError(f"source Run is invalid: {record.code}: {record.message}")
        if record.metadata.get("environment") not in {"mini", "toolsandbox"}:
            raise ConfigError("source Run has an unsupported environment")
        if not isinstance(record.metadata.get("algorithm"), str):
            raise ConfigError("source Run does not contain an M3/M4 algorithm record")
        try:
            config = load_config(run_dir / "config.yaml", project_root=self.project_root)
        except ConfigError as exc:
            raise ConfigError(f"source Run config cannot be replayed: {exc}") from exc
        if config.branch_factor is None:
            raise ConfigError("source Run does not contain the M3/M4 search parameters")
        return record, config

    def replay(self, source_run_id: str, runner: Callable[[RunConfig, str], T]) -> T:
        _, config = self.source(source_run_id)
        return runner(config, source_run_id)
