from types import SimpleNamespace

import pytest

from app.config import Config
from services import core_ai_cycle, core_capital_safety, core_portfolio_manager


def _cfg():
    value = Config(load_env=False)
    value.strategy["budgeting"]["monthly_core_budget_usd"] = 300
    value.strategy["trade_budgets"]["core_monthly_usd"] = 300
    return value


def _candidate(**changes):
    value = {
        "ticker": "COPX", "sector": "critical_minerals_copper_uranium",
        "asset_kind": "etf", "core_policy_role": "core_default",
        "pacing_rank_score": 80, "score": 8, "actual_pct": 2,
        "price": 50, "rsi": 45, "weekly_rsi": 48, "ma20": 49,
        "ma50": 48, "ma200": 42, "atr": 1.5, "drawdown_pct": -10,
        "return_20d_pct": -2, "valuation": "neutral", "price_ok": True,
        "data_freshness": "FRESH", "core_ticker_market_value": 20,
        "core_book_market_value": 1000, "core_conviction_sector_market_value": 0,
        "core_asset_cluster_market_values": {}, "thesis_status": "ALIVE",
        "ai_cycle_overlay": {"effective_ai_capex_pct": 10.0},
    }
    value.update(changes)
    return value


def _plan(**changes):
    value = {
        "sector": "critical_minerals_copper_uranium", "ticker": "COPX",
        "strategic_tier": 2, "target_pct": 7.5, "final_target_value_usd": 75,
        "current_market_value_usd": 20, "required_topup_usd": 55,
        "cycle_tranche_usd": 25, "monthly_remaining_budget_usd": 300,
    }
    value.update(changes)
    return value


def _policy(min_cash=12.0):
    return {
        "market_regime": "NORMAL", "status": "OK", "data_status": "OK",
        "policy": {"core_dca_multiplier": 1.0, "minimum_cash_reserve_pct": min_cash},
    }


def test_candidate_sensitivity_uses_economics_not_the_broad_tier_b_bucket():
    config = _cfg()
    assert core_ai_cycle.sensitivity(
        config, sector="critical_minerals_copper_uranium", theme="critical_materials"
    ) == 20.0
    assert core_ai_cycle.sensitivity(
        config, sector="defense_aerospace", theme="defense_aerospace"
    ) == 5.0
    assert core_ai_cycle.sensitivity(
        config, sector="energy_nuclear_grid_datacenters", theme="energy_infrastructure"
    ) == 25.0
    assert core_ai_cycle.sensitivity(
        config, sector="energy_nuclear_grid_datacenters"
    ) == 25.0

    # Same portfolio, same amount, different issuer-level sensitivity.
    after = []
    for sensitivity in (20.0, 5.0, 25.0):
        projected = core_capital_safety.projected_state(
            _candidate(ai_capex_sensitivity=sensitivity), _plan(), 100.0,
            SimpleNamespace(combined_weight=37.76, cluster=[
                "critical_minerals_copper_uranium", "defense_aerospace",
                "energy_nuclear_grid_datacenters",
            ]),
        )
        after.append(projected["effective_ai_capex_after_pct"])
        assert projected["candidate_ai_capex_sensitivity"] == sensitivity
    assert after == pytest.approx([10.91, 9.55, 11.36])
    assert len(set(after)) == 3


def test_legacy_broad_cluster_is_not_a_hard_cap_for_all_member_sectors():
    caps = core_capital_safety.projected_caps(
        _cfg(), _candidate(
            ticker="XAR", sector="defense_aerospace", core_book_market_value=1000,
        ), _plan(
            sector="defense_aerospace", ticker="XAR", target_pct=12,
            current_market_value_usd=20, required_topup_usd=100,
        ), SimpleNamespace(combined_weight=61.9, cluster=[
            "critical_minerals_copper_uranium", "defense_aerospace",
            "energy_nuclear_grid_datacenters",
        ]),
    )
    assert caps.cluster_cap_amount_usd is None
    assert caps.max_safe_amount_usd > 0


def test_cash_reserve_is_unverified_until_the_broker_balance_is_synced():
    unverified = core_capital_safety.cash_reserve_status(
        cash_balance_usd=0, core_nav_usd=500, minimum_cash_reserve_pct=12,
        ledger_configured=False,
    )
    assert unverified["status"] == "UNVERIFIED"
    assert unverified["capital_permitted"] is False
    assert unverified["required_cash_usd"] == 60.0

    compliant = core_capital_safety.cash_reserve_status(
        cash_balance_usd=60, core_nav_usd=500, minimum_cash_reserve_pct=12,
        ledger_configured=True,
    )
    assert compliant["status"] == "COMPLIANT"
    assert compliant["capital_permitted"] is True


def test_cash_reserve_gate_overrides_a_positive_core_tranche():
    context = core_portfolio_manager.build_context(
        _cfg(), _candidate(cash_reserve=core_capital_safety.cash_reserve_status(
            cash_balance_usd=0, core_nav_usd=1000, minimum_cash_reserve_pct=12,
            ledger_configured=False,
        )), _plan(), global_policy=_policy(), thesis_status="ALIVE",
    )
    assert context["decision"] == "CASH_RESERVE_REVIEW"
    assert context["executed_tranche_usd"] == 0.0
    assert context["capital_permitted"] is False
    assert context["cash_reserve"]["status"] == "UNVERIFIED"


def test_reconciliation_cannot_restore_capital_after_the_cash_gate():
    context = core_portfolio_manager.build_context(
        _cfg(), _candidate(cash_reserve=core_capital_safety.cash_reserve_status(
            cash_balance_usd=0, core_nav_usd=1000, minimum_cash_reserve_pct=12,
            ledger_configured=False,
        )), _plan(), global_policy=_policy(), thesis_status="ALIVE",
    )
    signal = SimpleNamespace(action="buy", amount_usd=25.0, core_portfolio_context=context)
    refreshed = core_portfolio_manager.reconcile_signal(None, signal)
    assert refreshed["executed_tranche_usd"] == 0.0
    assert signal.amount_usd == 0.0
    assert signal.action == "watch"
