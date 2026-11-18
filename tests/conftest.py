from __future__ import annotations

from pathlib import Path

import pytest

from agent_eval.config import load_config


@pytest.fixture
def run_config(tmp_path: Path):
    config_path = Path(__file__).resolve().parents[1] / "configs" / "m1.yaml"
    return load_config(config_path, {"results_root": str(tmp_path / "results")})
