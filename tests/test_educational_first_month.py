import importlib.util
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from demo.portfolio import ROOT, account


def initializer():
    spec = importlib.util.spec_from_file_location("educational_initializer", ROOT / "scripts/initialize_example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_first_month_is_offline_and_fully_allocated(monkeypatch):
    monkeypatch.setattr("socket.socket.connect", lambda *a, **k: pytest.fail("Network not allowed"))
    result = account()
    assert result == account()
    assert result["initial_capital_usd"] == 1000
    assert result["monthly_contribution_usd"] == 500
    assert len(result["positions"]) == 17
    assert sum(Decimal(str(p["assumed_invested_usd"])) for p in result["positions"]) == 1000
    assert sum(p["target_weight_pct"] for p in result["positions"]) == 100
    assert result["confirmed_real_positions"] == result["llm_calls"] == result["provider_calls"] == 0
    for row in result["positions"]:
        assert row["assumed_invested_usd"] == row["target_weight_pct"] * 10
        assert row["illustrative_quantity"] * row["synthetic_reference_price_usd"] == pytest.approx(row["assumed_invested_usd"])
        assert row["broker_verified"] is False


@pytest.mark.parametrize("amount", [1000, 1234.56, 1.01])
def test_custom_capital_stays_cent_reconciled(amount):
    result = account(initial_capital=amount)
    assert sum(Decimal(str(p["assumed_invested_usd"])) for p in result["positions"]) == Decimal(str(amount))


@pytest.mark.parametrize("capital,monthly", [(0, 500), (-1, 500), (float("nan"), 500), (1000, -1), (1000, float("inf")), (1000.001, 500)])
def test_invalid_defaults_cannot_create_account(capital, monthly):
    with pytest.raises(ValueError):
        account(initial_capital=capital, monthly_contribution=monthly)


@pytest.mark.parametrize("mode,count", [("demo", 17), ("owner", 0)])
def test_initializer_never_creates_actual_trades_or_reconciles_fake_account(tmp_path, mode, count):
    target = tmp_path / "account.db"
    tool = initializer()
    result = tool.initialize(target, mode=mode)
    assert result["synthetic_positions"] == count
    with sqlite3.connect(target) as conn:
        assert conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM core_ig_qs_ledger").fetchone()[0] == count
        assert conn.execute("SELECT COUNT(*) FROM core_ig_qs_assessments").fetchone()[0] == 0
    before = target.read_bytes()
    with pytest.raises(FileExistsError):
        tool.initialize(target, mode=mode)
    assert target.read_bytes() == before


def test_release_defaults_are_consumed_and_paid_integrations_are_off():
    cfg = yaml.safe_load((ROOT / "data/strategy.yaml").read_text(encoding="utf-8"))
    assert cfg["core_ig_qs"]["monthly_contribution_usd"] == 500
    assert cfg["budgeting"]["monthly_core_budget_usd"] == 500
    assert cfg["portfolio_example"]["initial_capital_usd"] == account()["initial_capital_usd"]
    assert cfg["llm_budget"]["monthly_budget_usd"] == 0
    assert cfg["agent_system"]["enabled"] is False
    assert cfg["core_ig_qs"]["automatic_trades"] is False
    assert cfg["emerging_inflection_trading"]["eit_capital_enabled"] is False
