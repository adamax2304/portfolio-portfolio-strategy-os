"""Account closure never promotes a value/price estimate into a real holding."""
import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import Config
from services import core_budget, core_ig_qs, core_intelligence as ci, db, portfolio_guardian
from services import core_strategy_context as ctx, core_portfolio_reconciliation as reconciliation

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime.now(timezone.utc).replace(microsecond=0)


@pytest.fixture
def system():
    c = db.connect(":memory:"); db.init_db(c); ci.ensure_schema(c); core_budget.ensure_schema(c)
    for name, method in (("core_strategy_context_recovered_2026-11-26.json", ctx.install),
                         ("core_user_value_snapshot_2026-11-26.json", ctx.install_observation)):
        method(c, json.loads((ROOT / "tests" / "fixtures" / "strategy_context" / name).read_text(encoding="utf-8")))
    core_budget.set_remaining(c, core_budget.month_of(NOW), 20, "TEST-BUDGET", source="Isolated fixture", now=NOW)
    cfg = Config(load_env=False)
    tickers = ctx.current(c)["observed_tickers_from_user_photos"]
    quotes = {t: {"ticker": t, "price": 100., "market_as_of": NOW.isoformat(), "source": "alpaca_iex", "ok": True} for t in tickers}
    provider = SimpleNamespace(get_quotes=lambda *a, **k: quotes)
    yield cfg, c, quotes, provider
    c.close()


def payload(c, *, cash=500):
    return {"scope": "CORE", "positions_complete": True, "quantity_basis": "USER_CONFIRMED_QUANTITIES",
            "position_quantities": {t: 1. for t in ctx.current(c)["observed_tickers_from_user_photos"]},
            "cash_usd": cash, "as_of": NOW.isoformat(), "source": "ISOLATED USER EXPORT FIXTURE"}


def test_value_view_excludes_old_quantities_and_never_invents_cash(system):
    cfg, c, quotes, provider = system
    c.execute("INSERT INTO core_ig_qs_ledger VALUES('GEV',999,100,'OLD','2026-10-01')"); c.commit()
    view = ctx.position_observation(cfg, c, quotes, now=NOW)
    assert len(view["positions"]) == 19 and view["known_positions_value"] == pytest.approx(1900.0)
    assert view["cash"] is None and not view["reconciliation"]["ready"]
    ivv = next(p for p in view["positions"] if p["ticker"] == "IVV")
    assert ivv["quantity"] is None and ivv["estimated_quantity"] == pytest.approx(1.0)
    assert "TIMESTAMPS_NOT_PROVEN_EQUAL" in ivv["estimate_basis"]
    assert sum(p["known_positions_weight_pct"] for p in view["positions"]) == pytest.approx(100)
    assert core_ig_qs.active_core_holdings(cfg, c) == []
    result = portfolio_guardian.build_manual_review_bundle(cfg, c, provider, now=NOW)
    b = result["bundle"]
    assert b["data_status"] == "value_observation_estimates_only" and b["portfolio_value"] is None
    assert len(b["positions"]) == 19 and "GEV" not in {p["ticker"] for p in b["positions"]}
    assert len(b["core_ig_qs"]["targets"]) == 17
    assert all(p["unrealized_pnl"] is None and p["cost_basis"] is None for p in b["positions"])
    assert c.execute("SELECT quantity FROM core_ig_qs_ledger WHERE ticker='GEV'").fetchone()[0] == 999
    assert core_budget.status(c, now=NOW)["confirmed_remaining_usd"] == 20


@pytest.mark.parametrize("bad", ["missing", "nan", "negative", "estimated", "future", "cash", "incomplete"])
def test_estimates_and_incomplete_reconciliations_cannot_unlock(system, bad):
    cfg, c, _, _ = system
    p = payload(c)
    if bad == "missing": p["position_quantities"].pop("KMLM")
    if bad == "nan": p["position_quantities"]["IVV"] = float("nan")
    if bad == "negative": p["position_quantities"]["IVV"] = -1
    if bad == "estimated": p["quantity_basis"] = "ESTIMATED_REFERENCE_ONLY"
    if bad == "future": p["as_of"] = (NOW + timedelta(days=1)).isoformat()
    if bad == "cash": p["cash_usd"] = True
    if bad == "incomplete": p["positions_complete"] = False
    with pytest.raises(ValueError): ctx.reconcile_account(c, p, operation_id="BAD", now=NOW)
    assert ctx.blocked(c, now=NOW) and not ctx.account_status(c, now=NOW)["ready"]
    assert c.execute("SELECT COUNT(*) FROM core_ig_qs_ledger").fetchone()[0] == 0


def test_complete_reconciliation_unlocks_without_orders_or_budget_spending(system):
    cfg, c, quotes, provider = system
    p = payload(c)
    result = ctx.reconcile_account(c, p, operation_id="COMPLETE", now=NOW)
    assert result["ready"] and not ctx.blocked(c, now=NOW)
    assert core_ig_qs.settings(core_ig_qs.current_config(cfg, c))["position_snapshot_complete"]
    assert len(core_ig_qs.active_core_holdings(cfg, c)) == 19
    assert core_budget.status(c, now=NOW)["confirmed_remaining_usd"] == 20
    assert c.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
    assert ctx.reconcile_account(c, p, operation_id="COMPLETE", now=NOW)["ready"]
    with pytest.raises(ValueError): ctx.reconcile_account(c, {**p, "cash_usd": 499}, operation_id="COMPLETE", now=NOW)
    decisions = [{"ticker": t, "strategic_target_pct": w, "action": "WATCH", "proposed_tranche_usd": 0}
                 for t, w in ctx.current(c)["confirmed_instrument_weights_pct"].items()]
    decisions[0].update(action="SMALL ADD", proposed_tranche_usd=10)
    retained = ctx.constrain_result(c, {"decisions": decisions, "policy_version": ci.POLICY_VERSION,
                                      "calculation_context_sha256": ctx.fingerprint(ctx.current(c))}, now=NOW)
    assert retained["decisions"][0]["proposed_tranche_usd"] == 10
    review = portfolio_guardian.build_manual_review_bundle(cfg, c, provider, now=NOW)["bundle"]
    assert review["portfolio_value"] == 2400 and review["cash"] == 500
    assert review["data_status"] == "user_reconciled_positions"
    assert all(p["unrealized_pnl"] is None for p in review["positions"])


def test_expired_cash_or_unexplained_position_change_reblocks(system):
    cfg, c, _, _ = system
    ctx.reconcile_account(c, payload(c), operation_id="COMPLETE", now=NOW)
    assert not ctx.account_status(c, now=NOW + timedelta(days=8))["ready"]
    c.execute("UPDATE core_ig_qs_ledger SET quantity=999 WHERE ticker='IVV'"); c.commit()
    assert ctx.blocked(c, now=NOW)
    assert not core_ig_qs.settings(core_ig_qs.current_config(cfg, c))["position_snapshot_complete"]


def test_user_purchase_and_duplicate_roll_forward_reconciled_account(system):
    cfg, c, _, _ = system
    ctx.reconcile_account(c, payload(c), operation_id="COMPLETE", now=NOW)
    later = NOW + timedelta(seconds=5)
    result = core_budget.confirm_purchase(cfg, c, "HUBB", 10, 100, NOW.date().isoformat(), "BUY", now=later)
    assert not result["duplicate"]
    assert core_budget.confirm_purchase(cfg, c, "HUBB", 10, 100, NOW.date().isoformat(), "BUY", now=later)["duplicate"]
    status = ctx.account_status(c, now=later)
    assert status["ready"] and status["positions"]["HUBB"]["quantity"] == 1.1
    assert status["cash"]["cash_usd"] == 490 and core_budget.status(c, now=later)["confirmed_remaining_usd"] == 10


def test_old_provisional_lot_is_absorbed_once_by_full_snapshot(system):
    cfg, c, _, _ = system
    before = NOW - timedelta(seconds=20)
    core_budget.confirm_purchase(cfg, c, "HUBB", 5, 100, NOW.date().isoformat(), "OLD-PROVISIONAL", provisional=True, now=before)
    p = payload(c); p["position_quantities"]["HUBB"] = 3
    ctx.reconcile_account(c, p, operation_id="COMPLETE", now=NOW)
    assert core_budget.position_view(c)["HUBB"]["quantity"] == 3
    core_budget.confirm_purchase(cfg, c, "HUBB", 5, 125, NOW.date().isoformat(), "CORRECT-OLD", correction_of="OLD-PROVISIONAL", now=NOW + timedelta(seconds=5))
    assert core_budget.position_view(c)["HUBB"]["quantity"] == 3
    status = ctx.account_status(c, now=NOW + timedelta(seconds=6))
    assert status["ready"] and status["cash"]["cash_usd"] == 500


def test_current_reconciliation_report_uses_new_targets_and_no_old_book(system):
    cfg, c, quotes, _ = system
    report = reconciliation.reconcile(cfg, c, quotes)
    assert len(report["matrix"]) == 17 and len(report["canonical_positions"]) == 19
    assert report["quantity_basis"] == "ESTIMATED_REFERENCE_ONLY" and report["broker_cash_usd"] is None
    gold = next(r for r in report["matrix"] if r["ticker"] == "GLDM")
    assert gold["known_sleeve_market_value_usd"] == pytest.approx(200.0)
    assert report["known_positions_value_usd"] == pytest.approx(1900.0)
    assert report["historical_ledger_excluded"] and report["holdings_writes"] == 0
    first, second = reconciliation.markdown_reports(report)
    assert "not broker quantities" in first and "Excluded" in second


@pytest.mark.parametrize("invalid", ["stale", "future", "wrong_ticker", "tokenized"])
def test_invalid_reference_cannot_create_estimated_quantity(system, invalid):
    cfg, c, quotes, _ = system
    q = quotes["IVV"]
    if invalid == "stale": q["market_as_of"] = (NOW - timedelta(days=10)).isoformat()
    if invalid == "future": q["market_as_of"] = (NOW + timedelta(hours=1)).isoformat()
    if invalid == "wrong_ticker": q["ticker"] = "SPY"
    if invalid == "tokenized": q["source"] = "mexc_perpetual"
    row = next(p for p in ctx.position_observation(cfg, c, quotes, now=NOW)["positions"] if p["ticker"] == "IVV")
    assert row["quantity"] is None and row["estimated_quantity"] is None and row["market_value"] == 100.0


def test_partial_database_failure_rolls_back_quantities_cash_and_receipt(system):
    _, c, _, _ = system
    c.execute("CREATE TRIGGER fail_import BEFORE INSERT ON core_ig_qs_ledger WHEN NEW.ticker='HUBB' BEGIN SELECT RAISE(ABORT,'fixture failure'); END"); c.commit()
    with pytest.raises(Exception, match="fixture failure"):
        ctx.reconcile_account(c, payload(c), operation_id="ATOMIC", now=NOW)
    assert c.execute("SELECT COUNT(*) FROM core_ig_qs_ledger").fetchone()[0] == 0
    assert c.execute("SELECT COUNT(*) FROM core_budget_events WHERE kind='CASH_OBSERVATION'").fetchone()[0] == 0
    assert db.get_setting(c, ctx.ACCOUNT_KEY) is None


def test_legacy_held_exposure_still_blocks_add_that_worsens_hard_cap(system, monkeypatch):
    cfg, c, quotes, _ = system
    cfg = core_ig_qs.current_config(cfg, c)
    cfg.strategy["core_ig_qs"].update(state="ACTIVE_PILOT", position_snapshot_complete=True)
    targets = core_ig_qs.validate(cfg)
    cards = {t: {"ticker": t, "card_id": t, "confidence": 85, "revisions": "STABLE", "critical_gaps": [],
                  "financial_status": "VERIFIED", "thesis": {"state": "THESIS_INTACT", "driver": "Isolated fixture"},
                  "factor_profile": {"upper": {}, "lower": {}}, "valuation": {}} for t in targets}
    cards["BWXT"]["factor_profile"] = {"upper": {"defense": 1}, "lower": {"defense": 1}}
    legacy = {"XAR": {"factor_profile": {"upper": {"defense": 1}, "lower": {"defense": 1}}}}
    monkeypatch.setattr(ci, "eligibility", lambda cfg, card, *a, **kw: (card["ticker"] == "BWXT", "SMALL ADD", "FAIR", [], "fixture"))
    monkeypatch.setattr(ci, "rank_components", lambda *a: ({}, 100))
    monkeypatch.setattr(ci, "sector_overlay", lambda *a, **kw: {"sectors": {s: {} for s in ci.SECTORS.values()},
                                                            "instrument_weights": {t: v["target"] for t, v in targets.items()}})
    snapshot = {"cash_usd": 5000, "nav_usd": 6000, "position_values_usd": 1000, "risk_position_values_usd": 1000,
                "positions_complete": True, "basis": "USER_CONFIRMED_CORE_ACCOUNT", "as_of": NOW.isoformat(), "verified": False}
    result = ci.allocate(cfg, cards, quotes, {"XAR": {"quantity": 10}}, contribution_usd=20,
                         account_snapshot=snapshot, legacy_cards=legacy, now=NOW, policy_mode="REGULAR")
    bwxt = next(r for r in result["decisions"] if r["ticker"] == "BWXT")
    assert bwxt["proposed_tranche_usd"] == 0 and "factor_cap:defense" in bwxt["blocking_data_gaps"]
    assert "XAR" not in {r["ticker"] for r in result["decisions"]}
    unavailable = ci.allocate(cfg, cards, quotes, {"XAR": {"quantity": 10}}, contribution_usd=20,
                              account_snapshot=None, legacy_cards=legacy, now=NOW, policy_mode="REGULAR")
    assert all(r["proposed_tranche_usd"] == 0 for r in unavailable["decisions"])
    assert all("reconciled_account_valuation_or_cash_unavailable" in r["blocking_data_gaps"] for r in unavailable["decisions"])


def test_old_engine_cannot_gain_capital_authority_after_account_is_reconciled(system):
    _, c, _, _ = system
    ctx.reconcile_account(c, payload(c), operation_id="COMPLETE", now=NOW)
    old = {"available_usd": 20, "decisions": [{"ticker": "GEV", "action": "SMALL ADD", "proposed_tranche_usd": 20},
            {"ticker": "IVV", "action": "SMALL ADD", "proposed_tranche_usd": 20}]}
    result = ctx.constrain_result(c, old, now=NOW)
    assert result["allocation_status"] == "CORE_CALCULATION_CONTEXT_MISMATCH"
    assert len(result["decisions"]) == 1 and result["decisions"][0]["proposed_tranche_usd"] == 0
    with pytest.raises(ValueError, match="calculation proof"):
        core_budget.reserve(c, "OLD-ROUTE", {"ticker": "IVV", "action": "SMALL ADD", "proposed_tranche_usd": 10}, now=NOW)


def test_current_agent_packet_removes_stale_quantity_from_source_planner_context(system):
    _, c, _, _ = system
    p = {"ticker": "IVV", "portfolio_context": {"reported_position": {"shares": 999, "average_cost_usd": 1}}}
    result = ctx.agent_payload(c, p, agent_name="core_ig_qs_research_planner", mode="core", ticker="IVV")
    assert result["portfolio_context"]["reported_position"]["shares"] is None
    assert result["portfolio_context"]["reported_position"]["screenshot_market_value_usd"] == 100.0
    assert p["portfolio_context"]["reported_position"]["shares"] == 999


def test_provisional_purchase_then_actual_correction_keeps_reconciliation_safe(system):
    cfg, c, _, _ = system
    ctx.reconcile_account(c, payload(c), operation_id="COMPLETE", now=NOW)
    later = NOW + timedelta(seconds=5)
    core_budget.confirm_purchase(cfg, c, "HUBB", 5, 100, NOW.date().isoformat(), "TAP", provisional=True, now=later)
    assert ctx.account_status(c, now=later)["ready"]
    assert core_budget.position_view(c)["HUBB"]["quantity"] == 1.05
    core_budget.confirm_purchase(cfg, c, "HUBB", 5, 125, NOW.date().isoformat(), "ACTUAL", correction_of="TAP", now=later)
    assert core_budget.position_view(c)["HUBB"]["quantity"] == 1.04
    assert ctx.account_status(c, now=later)["ready"]


def test_telegram_portfolio_uses_current_observation_then_reconciled_view(system):
    cfg, c, _, _ = system
    c.execute("INSERT INTO core_ig_qs_ledger VALUES('GEV',999,100,'OLD','2026-10-01')"); c.commit()
    message = core_budget.render_portfolio(cfg, c)
    assert "1900.0" in message and "IVV" in message and "KMLM" in message and "GEV" not in message
    assert "количество не подтверждено" in message and "20.00" in message
    ctx.reconcile_account(c, payload(c), operation_id="COMPLETE", now=NOW)
    message = core_budget.render_portfolio(cfg, c)
    assert "1.00000000" in message and "500.00" in message and "GEV" not in message
    assert "средняя учтенная стоимость $0.00" not in message
