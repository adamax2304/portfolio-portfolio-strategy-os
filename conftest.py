"""Separate the frozen operational regression preset from safe release defaults."""
from pathlib import Path

import pytest
import yaml


@pytest.fixture(autouse=True)
def frozen_operational_regression_configuration(monkeypatch, request):
    # Educational-default tests exercise the real disconnected release config.
    # Existing workflow tests exercise an explicitly frozen enabled test preset.
    if request.node.path.name == "test_educational_first_month.py":
        return
    from app import config
    original = config._load_yaml
    fixture = Path(__file__).parent / "tests/fixtures/runtime_strategy.yaml"

    def load(path):
        if Path(path).resolve() == (config.DATA_DIR / "strategy.yaml").resolve():
            return yaml.safe_load(fixture.read_text(encoding="utf-8"))
        return original(path)

    monkeypatch.setattr(config, "_load_yaml", load)
