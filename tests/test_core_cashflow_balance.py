"""Prospective contribution balancing and no-chase rules; synthetic inputs only."""
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.config import Config
from services import core_budget, core_ig_qs, core_intelligence as ci, core_strategy_context as ctx, db

NOW = datetime(2026, 11, 27, 14, tzinfo=timezone.utc)


@pytest.fixture
def policy():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:"); db.init_db(conn)
    context = json.loads((Path(__file__).resolve().parents[1] / "tests/fixtures/strategy_context/core_strategy_context_recovered_2026-11-26.json").read_text(encoding="utf-8"))
    ctx.install(conn, context)
    cfg = core_ig_qs.current_config(cfg, conn)
    cfg.strategy["core_ig_qs"].update(state="ACTIVE_PILOT", position_snapshot_complete=True)
    conn.close()
    return cfg


def model():
    return ci.valuation_model({
        "method": "EPS", "metric_per_share": 10, "metric_definition": "Synthetic annual EPS",
        "metric_period": "TTM", "metric_as_of": "2026-11-01", "currency": "USD",
        "security_basis": "Synthetic cash equity", "reference_price": 100,
        "reference_as_of": NOW.isoformat(), "horizon_years": 3,
        "growth_bear_pct": 0, "growth_base_pct": 10, "growth_bull_pct": 15,
        "multiple_bear": 10, "multiple_base": 15, "multiple_bull": 20,
        "distribution_per_share_annual": 0, "annual_dilution_pct": 0,
        "hurdle_return_pct": 8, "assumptions": ["Synthetic, not consensus"],
        "evidence_ids": ["fixture"], "input_status": "VERIFIED",
    }, evidence_ids=["fixture"], now=NOW)


def packet(cfg, eligible=("ETN", "HUBB")):
    cards, quotes = {}, {}
    for ticker in core_ig_qs.validate(cfg):
        cards[ticker] = {
            "ticker": ticker, "card_id": "fixture-" + ticker, "critical_gaps": [],
            "evidence_ids": ["fixture"], "financial_status": "VERIFIED", "confidence": 85,
            "thesis": {"state": "THESIS_INTACT" if ticker in eligible else "THESIS_WATCH", "driver": "Fixture"},
            "revisions": "STABLE", "source_as_of": "2026-11-01", "last_valuation_refresh": "2026-11-01",
            "valuation": model(), "factor_profile": {"upper": {}, "lower": {}},
        }
        quotes[ticker] = {"ticker": ticker, "price": 100, "ma20": 100, "atr": 2, "rsi": 55,
                          "price_as_of": NOW.isoformat(), "source": "SYNTHETIC_FIXTURE", "ok": True,
                          "avg_dollar_volume": 100_000_000}
    return cards, quotes


def fixed_overlay(monkeypatch, cfg):
    targets = core_ig_qs.validate(cfg)
    monkeypatch.setattr(ci, "sector_overlay", lambda *a, **k: {
        "instrument_weights": {t: x["target"] for t, x in targets.items()},
        "sectors": {sector: {"valuation_discount_pct": 0} for sector in ci.SECTORS.values()},
    })


def account():
    return {"cash_usd": 100, "nav_usd": 1000, "position_values_usd": 900,
            "risk_position_values_usd": 900, "positions_complete": True,
            "basis": "USER_CONFIRMED_CORE_ACCOUNT", "as_of": NOW.isoformat(), "verified": False}


def test_equal_quality_prefers_underweight_and_records_balance_improvement(policy, monkeypatch):
    cards, quotes = packet(policy); fixed_overlay(monkeypatch, policy)
    holdings = {"ETN": {"quantity": .3}, "SGOV": {"quantity": 8.7}}
    original = copy.deepcopy(holdings)
    result = ci.allocate(policy, cards, quotes, holdings, contribution_usd=20,
                         account_snapshot=account(), now=NOW)
    chosen = next(r for r in result["decisions"] if r["proposed_tranche_usd"])
    assert chosen["ticker"] == "HUBB" and chosen["proposed_tranche_usd"] == 20
    balance = chosen["cash_flow_balance"]
    assert balance["shortfall_percentage_points"] == 3
    assert balance["tracking_error_after"] < balance["tracking_error_before"]
    assert result["cash_flow_rebalancing_only"] and not result["automatic_sales"]
    assert holdings == original


def test_frozen_control_and_new_policy_are_not_compared_using_different_evidence(policy, monkeypatch):
    cards, quotes = packet(policy); fixed_overlay(monkeypatch, policy)
    book = {"ETN": {"quantity": .3}, "SGOV": {"quantity": 8.7}}
    old = copy.deepcopy(policy)
    old.strategy["core_ig_qs"]["intelligence"]["cash_flow_rebalancing"]["enabled"] = False
    old.strategy["core_ig_qs"]["intelligence"]["no_chase"]["enabled"] = False
    before = ci.allocate(old, cards, quotes, book, contribution_usd=20, account_snapshot=account(), now=NOW)
    after = ci.allocate(policy, cards, quotes, book, contribution_usd=20, account_snapshot=account(), now=NOW)
    assert next(r for r in before["decisions"] if r["proposed_tranche_usd"])["ticker"] == "ETN"
    assert next(r for r in after["decisions"] if r["proposed_tranche_usd"])["ticker"] == "HUBB"
    assert cards["ETN"]["valuation"] == cards["HUBB"]["valuation"]


def test_better_investment_can_outweigh_the_bounded_balance_preference(policy, monkeypatch):
    cards, quotes = packet(policy); fixed_overlay(monkeypatch, policy)
    monkeypatch.setattr(ci, "rank_components", lambda card, *a: ({"quality": 100 if card["ticker"] == "ETN" else 10}, 100 if card["ticker"] == "ETN" else 10))
    result = ci.allocate(policy, cards, quotes, {"ETN": {"quantity": .3}, "SGOV": {"quantity": 8.7}},
                         contribution_usd=20, account_snapshot=account(), now=NOW)
    assert next(r for r in result["decisions"] if r["proposed_tranche_usd"])["ticker"] == "ETN"


def test_appreciated_index_is_not_sold_or_added_to_just_for_being_high_quality(policy, monkeypatch):
    cards, quotes = packet(policy, ("IVV", "HUBB")); fixed_overlay(monkeypatch, policy)
    book = {"IVV": {"quantity": 2.5}, "SGOV": {"quantity": 6.5}}
    before = copy.deepcopy(book)
    result = ci.allocate(policy, cards, quotes, book, contribution_usd=20, account_snapshot=account(), now=NOW)
    index = next(r for r in result["decisions"] if r["ticker"] == "IVV")
    assert index["current_actual_pct"] == 25 and index["proposed_tranche_usd"] == 0
    assert next(r for r in result["decisions"] if r["proposed_tranche_usd"])["ticker"] == "HUBB"
    assert book == before and not result["automatic_sales"]


@pytest.mark.parametrize("atr,rsi", [(2, 55), (20, 80), (None, 80), (2, None)])
def test_corroborated_extreme_extension_waits_without_breaking_the_thesis(policy, atr, rsi):
    cards, quotes = packet(policy)
    quote = {**quotes["ETN"], "price": 112, "ma20": 100, "atr": atr, "rsi": rsi}
    outcome = ci.eligibility(policy, cards["ETN"], quote, now=NOW)
    assert outcome[0] is False and outcome[1] == "WAIT FOR BETTER PRICE"
    assert "CORE_NO_CHASE_EXTENSION" in outcome[-1]
    assert cards["ETN"]["thesis"]["state"] == "THESIS_INTACT"


def test_ordinary_new_high_and_earnings_improvement_do_not_require_a_drawdown(policy):
    cards, quotes = packet(policy)
    quote = {**quotes["ETN"], "high_52w": 100, "drawdown_pct": 0, "ma20": 99}
    assert ci.eligibility(policy, cards["ETN"], quote, now=NOW)[0]
    assert ci.entry_timing(policy, quote)["status"] == "NOT_EXTENDED_BY_RULE"


def test_missing_timing_is_disclosed_not_falsely_verified(policy):
    assert ci.entry_timing(policy, {"ticker": "ETN", "price": 100})["status"] == "UNAVAILABLE"
    assert ci.entry_timing(policy, {"ticker": "ETN", "price": 120, "ma20": 100})["status"] == "UNAVAILABLE"
    assert ci.entry_timing(policy, {"ticker": "SGOV", "price": 100})["status"] == "NOT_APPLICABLE"
    assert ci.entry_timing(policy, {"ticker": "ETN", "price": 120, "ma20": 100, "rsi": 200})["status"] == "UNAVAILABLE"


def test_explicit_control_preserves_old_timing_and_ranking_policy(policy):
    cards, quotes = packet(policy)
    quote = {**quotes["ETN"], "price": 112, "ma20": 100, "atr": 2}
    assert ci.eligibility(policy, cards["ETN"], quote, now=NOW, policy_mode="CONTROL")[0]
    assert ci.entry_timing(policy, quote, policy_mode="CONTROL")["status"] == "DISABLED"
    assert ci.cash_flow_balance(policy, {"ETN": 0}, {"ETN": 4}, "ETN", nav=1000, policy_mode="CONTROL")["priority_points"] == 0


def test_negative_thesis_still_blocks_a_large_underweight(policy):
    cards, quotes = packet(policy)
    cards["HUBB"]["thesis"]["state"] = "THESIS_BROKEN"
    assert ci.eligibility(policy, cards["HUBB"], quotes["HUBB"], now=NOW)[1] == "THESIS REVIEW"


def test_all_core_roles_receive_one_accumulation_contract_without_rewriting_replays():
    conn = db.connect(":memory:"); db.init_db(conn)
    context = json.loads((Path(__file__).resolve().parents[1] / "tests/fixtures/strategy_context/core_strategy_context_recovered_2026-11-26.json").read_text(encoding="utf-8"))
    ctx.install(conn, context)
    for role in ctx.CORE_ROLES - {"core_quality_auditor"}:
        output = ctx.agent_payload(conn, {}, agent_name=role, mode="core")
        contract = output["core_accumulation_contract"]
        assert contract["method"] == "NEW_CONTRIBUTIONS_ONLY_NO_AUTOMATIC_SALES"
        assert contract["underweight_alone_authorizes_purchase"] is False
    assert "core_accumulation_contract" not in ctx.agent_payload(conn, {"historical_replay": True}, agent_name="core_ig_qs_assessment")
    assert ctx.agent_payload(conn, {}, agent_name="research_agent", mode="eit") == {}
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
    conn.close()


def test_bot_explains_boolean_rules_without_model_calls_or_account_writes(policy, monkeypatch):
    from services.agents import portfolio_copilot
    from services.agent_runner import AgentRunner
    conn = db.connect(":memory:"); db.init_db(conn)
    monkeypatch.setattr(AgentRunner, "run", lambda *a, **k: pytest.fail("Rule explanations must not call a model"))
    result = portfolio_copilot.answer(policy, conn, "Объясни алгоритм распределения капитала и проверку импульса")
    assert result["cost_usd"] == 0 and result["llm_api_calls"] == 0
    assert result["explanation_method"] == "DETERMINISTIC_POLICY"
    assert " И (" in result["answer"] and " ИЛИ RSI" in result["answer"]
    assert "без автоматической продажи" in result["answer"]
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
    assert not portfolio_copilot._policy_question("Explain rules and buy AVGO with $20")
    conn.close()
