from types import SimpleNamespace
import json

import pytest

from app.config import Config
from services import (core_ai_cycle, core_portfolio_manager, core_strategy, db,
                      opportunity_classification, portfolio, trade_signals)


def cfg():
    value = Config(load_env=False)
    value.strategy["budgeting"]["monthly_core_budget_usd"] = 300
    value.strategy["trade_budgets"]["core_monthly_usd"] = 300
    return value


def test_v33_energy_etf_migration_preserves_targets_and_is_persisted():
    config = cfg()
    assert core_ai_cycle.validate_targets(config) == 100.0
    assert config.core_strategy_cfg["version"] == "3.3"
    assert config.target_allocations == {
        "healthcare_medtech_pharma": 18,
        "energy_nuclear_grid_datacenters": 16,
        "defense_aerospace": 12,
        "ai_semiconductors": 4,
        "cybersecurity": 10,
        "critical_minerals_copper_uranium": 7.5,
        "robotics_physical_automation": 4,
        "emerging_markets": 10,
        "financials_banks": 0,
        "broad_index": 0,
        "cash_gold_reserve": 6,
        "ai_productivity_tier_c": 10,
        "technology_users_outside_software": 2.5,
    }
    conn = db.connect(":memory:")
    db.init_db(conn)
    saved = core_ai_cycle.persist_migration(config, conn)
    assert saved["reason"].startswith("Energy internal ETF construction")
    stored = json.loads(db.get_setting(conn, core_ai_cycle.MIGRATION_SETTING))
    assert stored["old_targets"]["ai_semiconductors"] == 4
    assert stored["new_targets"]["ai_productivity_tier_c"] == 10
    assert stored["new_targets"]["technology_users_outside_software"] == 2.5
    assert stored["new_energy_suballocation_pct"]["grid_infrastructure"] == 40
    assert stored["automatic_sales"] == 0
    assert stored["automatic_trades"] == 0


@pytest.mark.parametrize("ticker", ["TRI", "RELX", "SAP", "TRV"])
def test_approved_tier_c_conviction_universe_routes_to_one_sector(ticker):
    config = cfg()
    assert config.sector_of(ticker) == "ai_productivity_tier_c"
    assert core_strategy.asset_role(
        config, ticker, "ai_productivity_tier_c", "stock"
    ) == core_strategy.CONVICTION_UPGRADE
    result = opportunity_classification.classify(
        config, ticker,
        universe_row={"ticker": ticker, "security_type": "equity"},
        metadata={"longBusinessSummary": {
            "TRI": "professional information and legal and regulatory decision tools",
            "RELX": "information-based analytics and decision tools",
            "SAP": "enterprise application and business software",
            "TRV": "property and casualty insurance underwriting",
        }[ticker]},
    )
    assert result["sector"] == "ai_productivity_tier_c"
    assert result["economic_clusters"] == [core_ai_cycle.TIER_C]


def test_tier_c_secondary_watch_cannot_become_core_capital():
    config = cfg()
    assert core_strategy.asset_role(
        config, "NOW", "ai_productivity_tier_c", "stock"
    ) == core_strategy.MONITORING_ONLY
    assert not core_strategy.core_asset_allowed(
        config, "NOW", "ai_productivity_tier_c", "stock"
    )


@pytest.mark.parametrize("ticker", ["DASTY", "WTKWY", "EBAY", "EXPE", "CGEMY"])
def test_removed_tier_c_research_names_are_not_in_core_universe(ticker):
    config = cfg()
    assert core_strategy.asset_role(
        config, ticker, "ai_productivity_tier_c", "stock"
    ) == core_strategy.UNCONFIGURED
    assert not core_strategy.core_asset_allowed(
        config, ticker, "ai_productivity_tier_c", "stock"
    )


def test_tier_c_conviction_does_not_require_a_fake_default_etf():
    config = cfg()
    row = core_strategy.annotate_candidates(config, [{
        "ticker": "TRI", "sector": "ai_productivity_tier_c", "asset_kind": "stock",
        "score": 8.5, "thesis_status": "ALIVE", "valuation": "passed",
        "rsi": 50, "drawdown_pct": -10,
        "sec_fundamentals": {"net_income": 1, "free_cash_flow": 1},
    }])[0]
    assert row["core_default_reference_ticker"] is None
    assert row["core_conviction_safety_ready"] is True
    assert row["core_policy_eligible"] is True


def test_zero_target_legacy_sectors_cannot_create_new_core_accumulation():
    config = cfg()
    assert config.target_allocations["broad_index"] == 0
    assert config.target_allocations["financials_banks"] == 0
    assert core_strategy.asset_role(config, "IVV", "broad_index", "etf") \
        == core_strategy.MONITORING_ONLY
    assert core_strategy.asset_role(config, "XLF", "financials_banks", "etf") \
        == core_strategy.MONITORING_ONLY
    assert not core_strategy.core_asset_allowed(config, "IVV", "broad_index", "etf")
    assert not core_strategy.core_asset_allowed(config, "XLF", "financials_banks", "etf")


def test_technology_users_is_discovery_first_and_cannot_fill_mechanically():
    config = cfg()
    policy = core_strategy.sector_policy(config, "technology_users_outside_software")
    assert policy["discovery_first"] is True
    assert policy["mechanical_fill_allowed"] is False
    assert policy["core_default"] == []
    assert policy["conviction_upgrades"] == []
    assert len(policy["required_measurable_evidence"]) >= 5
    assert not core_strategy.core_asset_allowed(
        config, "UNAPPROVED", "technology_users_outside_software", "stock"
    )


def test_tier_c_universe_is_us_exchange_only_by_policy():
    config = cfg()
    policy = core_strategy.sector_policy(config, "ai_productivity_tier_c")
    assert policy["listing_policy"] == "nyse_nasdaq_only"
    assert policy["conviction_upgrades"] == ["RELX", "TRI", "SAP", "TRV"]
    assert policy["monitoring_only"] == ["NOW", "SPGI"]
    assert {"DASTY", "WTKWY", "CGEMY", "EBAY", "EXPE"}.isdisjoint(
        policy["monitoring_only"]
    )


def test_ai_cycle_overlay_is_core_only_and_never_double_counts():
    positions = [
        SimpleNamespace(ticker="AMKR", sector="ai_semiconductors", mode="core",
                        priced=True, market_value=20.0),
        SimpleNamespace(ticker="PAVE", sector="energy_nuclear_grid_datacenters", mode="core",
                        priced=True, market_value=30.0),
        SimpleNamespace(ticker="TRI", sector="ai_productivity_tier_c", mode="core",
                        priced=True, market_value=10.0),
        SimpleNamespace(ticker="DHR", sector="healthcare_medtech_pharma", mode="core",
                        priced=True, market_value=20.0),
        SimpleNamespace(ticker="RKLB", sector="defense_aerospace", mode="opportunity",
                        priced=True, market_value=20.0),
    ]
    state = SimpleNamespace(positions=positions, core_nav=100.0, opportunity_value=20.0)
    overlay = core_ai_cycle.portfolio_overlay(cfg(), state)
    assert overlay["tier_a_direct_pct"] == 20.0
    assert overlay["tier_b_gross_pct"] == 0.0
    assert overlay["tier_c_productivity_pct"] == 10.0
    assert overlay["non_ai_pct"] == 70.0
    # PAVE's documented broad-infrastructure profile takes precedence over a
    # generic Energy sector fallback, even in an offline overlay replay.
    assert overlay["effective_ai_capex_pct"] == 20.0
    assert overlay["bucket_sum_pct"] == 100.0
    assert overlay["opportunity_sleeve_excluded_usd"] == 20.0
    assert overlay["allocation_counted_once"] is True


def test_technology_users_counts_as_productivity_not_ai_capex_buildout():
    positions = [SimpleNamespace(
        ticker="TEST", sector="technology_users_outside_software", mode="core",
        priced=True, market_value=100.0,
    )]
    state = SimpleNamespace(positions=positions, core_nav=100.0, opportunity_value=0.0)
    overlay = core_ai_cycle.portfolio_overlay(cfg(), state)
    assert overlay["tier_c_productivity_pct"] == 100.0
    assert overlay["tier_a_direct_pct"] == 0.0
    assert overlay["effective_ai_capex_pct"] == 5.0


def test_ai_capex_near_cap_slows_new_buys_without_selling():
    config = cfg()
    priority = core_ai_cycle.new_capital_priority(config, "ai_semiconductors", {
        "tier_a_direct_pct": 21, "effective_ai_capex_pct": 31,
        "status": "SOFT_REVIEW",
    })
    assert priority["multiplier"] == 0.75
    assert priority["action"] == "SLOWER_ADD"
    assert priority["automatic_sale"] is False


def test_ai_capex_hard_review_is_a_buy_downgrade_not_a_sale():
    priority = core_ai_cycle.new_capital_priority(cfg(), "energy_nuclear_grid_datacenters", {
        "tier_a_direct_pct": 26, "effective_ai_capex_pct": 36,
        "status": "HARD_REVIEW",
    })
    assert priority["multiplier"] == 0.5
    assert priority["action"] == "REBALANCE_REVIEW"
    assert priority["automatic_sale"] is False


def test_broad_tier_b_overlay_does_not_slow_cybersecurity_buy_priority():
    priority = core_ai_cycle.new_capital_priority(cfg(), "cybersecurity", {
        "tier_a_direct_pct": 21, "effective_ai_capex_pct": 31,
        "status": "SOFT_REVIEW",
    })
    assert priority["multiplier"] == 1.0
    assert priority["action"] == "NORMAL_PRIORITY"
    assert priority["automatic_sale"] is False


def _candidate(**changes):
    value = {
        "ticker": "TRI", "sector": "ai_productivity_tier_c", "asset_kind": "stock",
        "core_policy_role": core_strategy.CONVICTION_UPGRADE,
        "pacing_rank_score": 85, "score": 8.5, "actual_pct": 0,
        "price": 150, "rsi": 82, "weekly_rsi": 75, "ma20": 145,
        "ma50": 135, "ma200": 110, "atr": 3, "drawdown_pct": -1,
        "valuation": "passed", "price_ok": True, "data_freshness": "FRESH",
        "core_ticker_market_value": 0, "core_book_market_value": 1000,
        "core_conviction_sector_market_value": 0, "core_asset_cluster_market_values": {},
        "thesis_status": "ALIVE", "sec_fundamentals": {"net_income": 1, "free_cash_flow": 1},
    }
    value.update(changes)
    return value


def _plan(**changes):
    value = {
        "sector": "ai_productivity_tier_c", "ticker": "TRI", "strategic_tier": 2,
        "target_pct": 10, "final_target_value_usd": 100,
        "current_market_value_usd": 0, "required_topup_usd": 100,
        "nominal_monthly_tranche_usd": 15, "months_behind": 1,
        "cycle_tranche_usd": 15, "monthly_remaining_budget_usd": 300,
    }
    value.update(changes)
    return value


def test_missing_tier_c_sector_creates_need_but_bad_timing_cannot_force_capital():
    context = core_portfolio_manager.build_context(
        cfg(), _candidate(), _plan(),
        global_policy={"market_regime": "NORMAL", "status": "OK", "data_status": "OK",
                       "policy": {"core_dca_multiplier": 1.0}},
    )
    assert context["strategic_need_score"] > 0
    assert context["current_entry_timing_score"] <= 20
    assert context["executed_tranche_usd"] == 0
    assert context["decision"] == "WAIT"


def test_tier_c_valuation_failure_cannot_force_capital():
    context = core_portfolio_manager.build_context(
        cfg(), _candidate(valuation="failed", rsi=45, drawdown_pct=-12), _plan(),
        global_policy={"market_regime": "NORMAL", "status": "OK", "data_status": "OK",
                       "policy": {"core_dca_multiplier": 1.0}},
    )
    assert context["executed_tranche_usd"] == 0
    assert context["timing_multiplier"] == 0


def test_portfolio_sector_math_excludes_opportunity_rklb():
    holdings = [
        {"ticker": "IVV", "sector": "broad_index", "mode": "core",
         "quantity": 1, "avg_price": 100},
        {"ticker": "RKLB", "sector": "defense_aerospace", "mode": "opportunity",
         "quantity": 1, "avg_price": 100},
    ]
    state = portfolio.build_state(
        holdings, {"IVV": {"price": 100}, "RKLB": {"price": 100}},
        cfg().target_allocations,
    )
    assert state.core_nav == 100
    assert state.opportunity_value == 100
    sectors = state.sector_map()
    assert sectors["broad_index"].actual_pct == 100
    assert sectors["defense_aerospace"].actual_pct == 0


def test_tier_c_notification_is_compact_and_manual_only():
    context = {
        "version": "capital-safety-3.1", "sector": "ai_productivity_tier_c",
        "sector_label": "AI Productivity / Digital Platforms",
        "tier_c_role": "Professional Data / Regulated Workflows",
        "tier_c_research_overlay": {
            "ai_productivity": 86, "ai_capex_correlation": 15,
            "post_bubble_resilience": 91,
        },
        "executed_tranche_usd": 5, "queued_tranche_usd": 10,
        "decision": "PARTIAL_BUY", "thesis_status": "ALIVE",
        "current_allocation_pct": 0, "target_allocation_pct": 10,
        "strategic_need_score": 90, "current_entry_timing_score": 72,
        "timing_confidence": {"level": "HIGH"}, "rsi": 48,
        "projected_exposure": {"sector_weight_after_pct": 1.0,
                               "position_weight_after_pct": 1.0,
                               "cluster_weight_after_pct": 1.0},
        "diversification": {"level": "HIGH"},
        "global_regime": "NORMAL", "global_multiplier": 1.0,
        "deterministic_max_amount_usd": 5, "consistency_errors": [],
    }
    signal = trade_signals.TradeSignal(
        ticker="TRI", sector="ai_productivity_tier_c", mode="core",
        amount_usd=5, score=80, confidence=80, horizon="3-5 years",
        thesis=[], risks=[], core_portfolio_context=context,
    )
    rendered = trade_signals.render_telegram(signal)
    assert "AI PRODUCTIVITY / TIER C" in rendered
    assert "Professional Data / Regulated Workflows" in rendered
    assert "Productivity 86/100" in rendered
    assert "Manual confirmation required" in rendered
    assert "No trade was placed" in rendered
