"""Financial and portfolio reasoning regressions for the modern CORE path."""
import copy
import json
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from app.config import Config
from services import core_ig_qs, core_intelligence as ci, db


def test_provider_failure_retains_cached_fund_packet_without_refreshing_date():
    old = {"CIBR": {"fund_official_profile": {"source_as_of": "2026-10-01", "expense_ratio_pct": .6},
                    "fund_holdings": {"as_of": "2026-10-01", "rows": []}}}
    result = ci.merge_source_refresh(old, {"records": {"CIBR": {"ticker": "CIBR", "open_gaps": ["source_failed"]}},
        "source_errors": {"CIBR.issuer_profile": "TIMEOUT"}})
    assert result["CIBR"]["fund_official_profile"] == old["CIBR"]["fund_official_profile"]
    assert result["CIBR"]["source_refresh_errors"]
    assert result["CIBR"]["open_gaps"] == ["source_failed"]


def test_gold_trust_facts_cannot_overwrite_the_fund_role_packet(tmp_path, monkeypatch):
    from services import sec_companyfacts
    c = db.connect(str(tmp_path / "fund.db"))
    db.init_db(c)
    monkeypatch.setattr(sec_companyfacts, "context_for", lambda *args: {
        "GLDM": {"cash": 0, "period_kind": "unknown", "debt": None}})
    record = ci.stored_records(c, {"GLDM": {"research_record": {
        "fund_official_profile": {"expense_ratio_pct": .1}, "company_facts": {"cash": 0}}}})["GLDM"]
    assert "company_facts" not in record
    assert record["fund_official_profile"]["expense_ratio_pct"] == .1
    c.close()
from services.core_financial_reconciliation import parse_primary, reconcile_debt, parse_inline_balance

NOW = datetime(2026, 10, 14, 14, tzinfo=timezone.utc)


def cfg():
    result = Config(load_env=False)
    result.strategy["core_ig_qs"]["intelligence"]["enabled"] = True
    result.strategy["core_ig_qs"]["intelligence"]["regular_accumulation_enabled"] = False
    return result


def inputs(value=5, **changes):
    model = {
        "method": "EPS", "metric_per_share": value, "metric_definition": "GAAP TTM EPS",
        "metric_period": "TTM", "metric_as_of": "2026-08-01", "currency": "USD",
        "security_basis": "ordinary listed US share", "reference_price": 100,
        "reference_as_of": NOW.isoformat(), "horizon_years": 3,
        "growth_bear_pct": 0, "growth_base_pct": 10, "growth_bull_pct": 15,
        "multiple_bear": 10, "multiple_base": 15, "multiple_bull": 20,
        "distribution_per_share_annual": 0, "annual_dilution_pct": 0,
        "hurdle_return_pct": 8, "assumptions": ["internal scenario, not consensus"],
        "evidence_ids": ["eps-primary"], "input_status": "VERIFIED",
    }
    model.update(changes)
    return model


def cards_and_quotes():
    policy = cfg()
    targets = core_ig_qs.validate(policy)
    cards, quotes = {}, {}
    for ticker, target in targets.items():
        card = {
            "ticker": ticker, "card_id": ticker, "critical_gaps": [],
            "thesis": {"state": "THESIS_INTACT", "driver": "primary-supported steady economics"},
            "financial_status": "VERIFIED", "confidence": 85, "revisions": "STABLE",
            "last_valuation_refresh": "2026-10-01", "primary_reconciliation": {},
            "source_as_of": "2026-08-01",
            "evidence_ids": ["eps-primary"],
            "valuation": ci.valuation_model(inputs(), evidence_ids=["eps-primary"], now=NOW),
            "factor_profile": {"status": "DIRECT_EXPOSURE",
                               "lower": core_ig_qs.FACTOR_EXPOSURES[ticker],
                               "upper": core_ig_qs.FACTOR_EXPOSURES[ticker]},
        }
        cards[ticker] = card
        quotes[ticker] = {"ticker": ticker, "price": 100, "price_as_of": NOW.isoformat(),
                          "source": "FROZEN_FIXTURE", "avg_dollar_volume": 100_000_000, "ok": True}
    cards["IVV"]["factor_profile"]["upper"] = {"ai_compute_semiconductors": .08, "healthcare": .1}
    cards["RSST"]["factor_profile"]["upper"] = {"managed_futures": 1, "ai_compute_semiconductors": .08}
    cards["VEA"]["factor_profile"]["upper"] = {"ai_compute_semiconductors": .04}
    cards["VTV"]["factor_profile"]["upper"] = {"ai_compute_semiconductors": .03}
    return cards, quotes


def run(cards, quotes, contribution=100, ledger=None):
    return ci.allocate(cfg(), cards, quotes, ledger or {"SGOV": {"quantity": 10}},
                       contribution_usd=contribution, now=NOW)


def row(result, ticker):
    return next(r for r in result["decisions"] if r["ticker"] == ticker)


def attractive(cards, quotes, tickers=("GEV", "ETN", "PWR")):
    for ticker in tickers:
        quotes[ticker]["price"] = 50
        cards[ticker]["thesis"]["state"] = "THESIS_STRENGTHENING"
        cards[ticker]["revisions"] = "IMPROVING"


def test_regular_fair_price_does_not_require_a_dislocation():
    cards, quotes = cards_and_quotes()
    quotes['ETN']['price'] = cards['ETN']['valuation']['base_present_value']
    quotes['ETN']['high_52w'] = quotes['ETN']['price']
    result = ci.allocate(cfg(), cards, quotes, {'SGOV': {'quantity': 10}}, contribution_usd=200, now=NOW, policy_mode='REGULAR')
    add = row(result, 'ETN')
    assert add['valuation_state'] == 'FAIR'
    assert 10 <= add['proposed_tranche_usd'] <= 20
    assert add['accumulation_mode'] == 'REGULAR'
    op = ci.allocate(cfg(), cards, quotes, {'SGOV': {'quantity': 10}}, contribution_usd=200, now=NOW, policy_mode='OPPORTUNISTIC')
    assert row(op, 'ETN')['proposed_tranche_usd'] == 0


def test_optional_consensus_is_not_solvency_but_financing_gap_is():
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes, ('ETN',))
    card = cards['ETN']
    card['critical_gaps'] = ['numerical analyst consensus unavailable']
    assert ci.eligibility(cfg(), card, quotes['ETN'], now=NOW, policy_mode='REGULAR')[0]
    assert not ci.eligibility(cfg(), card, quotes['ETN'], now=NOW, policy_mode='CONTROL')[0]
    card['critical_gaps'] = ['post acquisition capital structure unknown']
    assert not ci.eligibility(cfg(), card, quotes['ETN'], now=NOW, policy_mode='REGULAR')[0]


def test_fair_zone_does_not_override_inadequate_return_compensation():
    cards, quotes = cards_and_quotes()
    quotes['ETN']['price'] = cards['ETN']['valuation']['fair_max']
    decision = ci.eligibility(cfg(), cards['ETN'], quotes['ETN'], now=NOW, policy_mode='REGULAR', cash_yield_pct=4)
    assert not decision[0]
    assert 'compensation' in decision[-1]


def test_sector_aggregate_bounds_do_not_assume_all_etf_is_ai():
    record = {'fund_official_profile': {'official_allocations': {'sectors': {
        'basis': 'OFFICIAL_ISSUER_AGGREGATE', 'as_of': '2026-10-01',
        'weights_pct': {'Technology': 10, 'Financials': 50, 'Health Care': 20, 'Industrials': 20}}}}}
    profile = ci.factor_profile('VTV', record, now=NOW)
    assert profile['upper']['ai_compute_semiconductors'] == pytest.approx(.1)
    assert profile['upper']['defense'] == pytest.approx(.2)
    assert profile['upper']['taiwan'] == 1  # Sector data do not establish country.


def test_calibration_rejects_a_numerator_not_in_cited_evidence(tmp_path):
    c = db.connect(str(tmp_path / 'cal.db'))
    with pytest.raises(ValueError, match='numerator'):
        ci.save_calibration(c, 'AVGO', {}, inputs(), [], 'test rationale', now=NOW)
    c.close()


def test_foreign_balance_currency_cannot_overwrite_usd_company_facts():
    result = ci.apply_primary({'company_facts': {'period_end': '2026-06-30', 'cash': 100, 'debt': 50}}, {
        'period_end': '2026-06-30', 'facts': [{'metric': 'cash','value': 3000,'unit':'NTD'}],
        'debt_reconciliation': {'total_debt':1000}})
    assert result['company_facts']['cash'] == 100
    assert result['company_facts']['debt'] == 50


def test_ambiguous_delivery_is_not_automatically_resent():
    from services.core_telegram import AmbiguousDelivery
    policy = cfg(); policy.is_telegram_ready = lambda: True
    c = db.connect(':memory:'); db.init_db(c)
    cards, quotes = cards_and_quotes(); attractive(cards, quotes, ('ETN',))
    result = run(cards, quotes)
    def timeout(message):
        raise AmbiguousDelivery('TEST timeout after provider delivery')
    first = ci.notify_changes(policy, c, result, sender=timeout, now=NOW)
    assert first['ambiguous_sends'] == 1
    assert ci.notify_changes(policy, c, result, sender=lambda m: True, now=NOW+timedelta(hours=1))['sent'] == 0
    c.close()


def test_power_dislocation_can_exceed_soft_target_with_funded_consistent_weights():
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes)
    result = run(cards, quotes)
    sector = result["dynamic_allocation"]["sectors"]["power_grid"]
    assert sector["strategic_target_weight"] == 12
    assert sector["dynamic_desired_weight"] == pytest.approx(17)
    assert sector["permitted_overweight_percentage_points"] == 5
    assert result["dynamic_allocation"]["weight_sum_pct"] == 100
    assert result["dynamic_allocation"]["desired_factor_upper_pct"]["physical_ai_power"] <= 25
    assert result["automatic_trades"] == 0


def test_exceptional_overweight_is_clamped_by_hard_factor_cap():
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes)
    for ticker in ("GEV", "ETN", "PWR"):
        quotes[ticker]["price"] = 30
        cards[ticker]["confidence"] = 95
    sector = run(cards, quotes)["dynamic_allocation"]["sectors"]["power_grid"]
    assert sector["proposed_overweight_percentage_points"] == 10
    assert 0 < sector["permitted_overweight_percentage_points"] < 10
    assert sector["risk_limited"] is True


def test_price_drop_with_broken_thesis_is_not_value():
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes, ("AVGO",))
    cards["AVGO"]["thesis"]["state"] = "THESIS_BROKEN"
    decision = row(run(cards, quotes), "AVGO")
    assert decision["action"] == "THESIS REVIEW"
    assert decision["proposed_tranche_usd"] == 0


def test_expensive_quality_does_not_receive_an_add():
    cards, quotes = cards_and_quotes()
    cards["AVGO"]["thesis"]["state"] = "THESIS_STRENGTHENING"
    decision = row(run(cards, quotes), "AVGO")
    assert decision["action"] == "WAIT FOR BETTER PRICE"
    assert decision["proposed_tranche_usd"] == 0


def test_attractive_asset_near_high_is_not_mechanically_rejected():
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes, ("ETN",))
    quotes["ETN"]["high_52w"] = 50.01
    decision = row(run(cards, quotes), "ETN")
    assert decision["action"] in core_ig_qs.ADD_ACTIONS
    assert decision["proposed_tranche_usd"] > 0


@pytest.mark.parametrize("amount", [10, 20, 25])
def test_small_contribution_is_one_meaningful_hypothetical_tranche(amount):
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes)
    result = run(cards, quotes, amount)
    additions = [r for r in result["decisions"] if r["proposed_tranche_usd"]]
    assert len(additions) == 1
    assert sum(r["proposed_tranche_usd"] for r in additions) <= amount
    assert additions[0]["allocation_basis"] == "HYPOTHETICAL_NEW_CONTRIBUTION"
    assert additions[0]["current_actual_pct"] is None


def test_large_contribution_is_staged_and_keeps_single_tranche_cap():
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes)
    attractive(cards, quotes, ("ISRG", "KKR", "WMB"))
    result = run(cards, quotes, 500)
    additions = [r for r in result["decisions"] if r["proposed_tranche_usd"]]
    assert 1 <= len(additions) <= 3
    assert all(r["proposed_tranche_usd"] <= 60 for r in additions)
    assert sum(r["proposed_tranche_usd"] for r in additions) + result["unallocated_usd"] == 500


def test_concentrated_ai_blocks_even_individually_attractive_security():
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes, ("AVGO",))
    result = run(cards, quotes, 100, {"TSM": {"quantity": 9}, "SGOV": {"quantity": 1}})
    decision = row(result, "AVGO")
    assert decision["proposed_tranche_usd"] == 0
    assert "hard factor" in decision["why_now"]


def test_no_eligible_investment_explicitly_retains_liquidity():
    cards, quotes = cards_and_quotes()
    result = run(cards, quotes)
    assert result["unallocated_usd"] == 100
    assert result["liquidity_decision"] == "HOLD CASH"


def test_attractive_asset_without_contribution_does_not_invent_a_winner():
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes)
    decision = row(run(cards, quotes, 0, {"SGOV": {"quantity": 10}}), "ETN")
    assert decision["action"] == "WATCH"
    assert decision["proposed_tranche_usd"] == 0
    assert "NO_CONTRIBUTION_AVAILABLE" in ci.explain_decision(decision)["categories"]
    assert "ranks ahead" not in decision["why_now"]


def test_optional_consensus_is_not_a_required_business_field():
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes, ("ETN",))
    cards["ETN"]["optional_gaps"] = ["consensus_not_licensed", "no_historical_band", "no_five_year_cagr"]
    assert row(run(cards, quotes), "ETN")["proposed_tranche_usd"] > 0
    cards["ETN"]["critical_gaps"] = ["consolidated_debt_unreconciled"]
    assert row(run(cards, quotes), "ETN")["proposed_tranche_usd"] == 0


def test_missing_debt_does_not_become_zero_or_verified_by_an_agent_label():
    output = {"financial_status": "VERIFIED", "assessment_kind": "OPERATING_COMPANY",
              "financial_evidence_ids": ["cash"]}
    gaps, _ = ci.financial_fact_check(output, [{"evidence_id": "cash", "metric": "cash",
        "field_state": "AVAILABLE", "source_tier": "TIER_1", "value": 200}], {})
    assert gaps


def test_deterministic_scenario_math_and_no_fabricated_consensus():
    model = ci.valuation_model(inputs(), evidence_ids=["eps-primary"], now=NOW)
    assert model["scenarios"]["base"]["terminal_price"] == pytest.approx(99.825)
    assert model["base_present_value"] == pytest.approx(99.825 / 1.08**3, abs=1e-4)
    assert model["inputs"]["estimate_type"] == "INTERNAL_SCENARIO"
    assert ci.valuation_model(inputs(metric_as_of="2027-01-01"), evidence_ids=["eps-primary"], now=NOW)["status"] == "DATA_INSUFFICIENT"


def test_wrong_metric_number_or_citation_cannot_support_a_positive_zone():
    evidence = [{"evidence_id": "eps-primary", "metric": "earnings_per_share_annual",
                 "value": 5, "unit": "USD_PER_SHARE", "field_state": "AVAILABLE"}]
    assert ci.validate_model_facts(inputs(), evidence) is None
    assert ci.validate_model_facts(inputs(value=9), evidence)
    assert ci.validate_model_facts(inputs(method="AFFO_PER_SHARE"), evidence)


def test_price_only_change_does_not_change_fundamental_fingerprint():
    record = {"company_facts": {"revenue": 500, "debt": 20, "period_end": "2026-06-30"}}
    assert ci.material_fingerprint(record) == ci.material_fingerprint({**record, "price": 120, "retrieved_at": "tomorrow"})
    changed = copy.deepcopy(record)
    changed["company_facts"]["debt"] = 2000
    assert ci.material_fingerprint(changed) != ci.material_fingerprint(record)


def test_card_versions_and_historical_assessments_are_retained_on_correction():
    policy = cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    core_ig_qs.ensure_schema(conn)
    record = {"company_facts": {"revenue": 500, "debt": 2, "period_end": "2026-06-30"}}
    assessment = {"thesis_status": "THESIS_INTACT", "valuation_state": "ATTRACTIVE",
                  "financial_status": "VERIFIED", "capital_readiness": "READY",
                  "confidence": 85, "material_fingerprint": ci.material_fingerprint(record)}
    core_ig_qs.save_assessment(conn, "WMB", assessment, assessed_at="2026-10-13T12:00:00+00:00")
    ci.sync_cards(policy, conn, {"WMB": record}, now=NOW)
    old_rows = conn.execute("SELECT COUNT(*) FROM core_investment_cards").fetchone()[0]
    record["company_facts"]["debt"] = 30793
    new = ci.sync_cards(policy, conn, {"WMB": record}, now=NOW)["WMB"]
    assert "assessment_not_current_for_material_facts_and_prompt" in new["critical_gaps"]
    assert conn.execute("SELECT COUNT(*) FROM core_investment_cards").fetchone()[0] > old_rows
    assert conn.execute("SELECT COUNT(*) FROM core_assessment_history").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM core_material_corrections").fetchone()[0] == 1
    conn.close()


def test_unchanged_completed_packet_prevents_duplicate_agent_attempts():
    conn = db.connect(":memory:")
    db.init_db(conn)
    due, fp, _ = ci.research_due(conn, "ETN", {"company_facts": {"debt": 100}})
    assert due
    ci.record_attempt(conn, "ETN", fp, {"status": "WATCH", "calls": 1})
    assert ci.research_due(conn, "ETN", {"company_facts": {"debt": 100}})[0] is False
    assert ci.research_due(conn, "ETN", {"company_facts": {"debt": 101}})[0] is True
    conn.close()


def test_unknown_fund_exposure_is_a_bound_not_false_zero():
    profile = ci.factor_profile("IVV", {}, now=NOW)
    assert profile["status"] == "UNKNOWN_EXPOSURE"
    assert profile["upper"]["ai_compute_semiconductors"] == 1
    dated = {"fund_holdings": {"as_of": "2026-10-13", "holdings": [
        {"ticker": "AVGO", "weight_pct": 5}, {"ticker": "OTHER", "weight_pct": 95, "sector": "Health Care"}]}}
    profile = ci.factor_profile("IVV", dated, now=NOW)
    assert profile["lower"]["ai_compute_semiconductors"] == .05
    assert profile["unknown_pct"] == 0


def test_rssto_overlay_does_not_double_invested_portfolio_weight():
    profile = ci.factor_profile("RSST", {}, now=NOW)
    assert profile["gross_overlay"] is True
    assert profile["upper"]["managed_futures"] == 1
    assert profile["broad_equity_beta"] == 1


def test_notification_retry_then_dedup_without_duplicate_send():
    policy = cfg()
    policy.telegram_token, policy.allowed_chat_id = "test-token", "test-chat"
    policy.is_telegram_ready = lambda: True
    conn = db.connect(":memory:")
    db.init_db(conn)
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes, ("ETN",))
    result = run(cards, quotes)
    sent = []
    assert ci.notify_changes(policy, conn, result, sender=lambda msg: False, now=NOW)["sent"] == 0
    later = NOW + timedelta(minutes=20)
    assert ci.notify_changes(policy, conn, result, sender=lambda msg: sent.append(msg) or True, now=later)["sent"] == 1
    assert ci.notify_changes(policy, conn, result, sender=lambda msg: sent.append(msg) or True, now=later)["sent"] == 0
    assert len(sent) == 1
    assert "Предлагаемая покупка" in sent[0] and "Система не отправляет ордер" in sent[0]
    conn.close()


def test_lease_excludes_duplicate_job_and_can_recover_expiration():
    conn = db.connect(":memory:")
    db.init_db(conn)
    first = ci.acquire_lease(conn, "CORE", now=NOW)
    assert first
    assert ci.acquire_lease(conn, "CORE", now=NOW) is None
    assert ci.acquire_lease(conn, "CORE", now=NOW + timedelta(minutes=31))
    conn.close()


def test_core_write_never_keeps_transaction_open_during_network():
    conn = db.connect(":memory:")
    db.init_db(conn)
    ci.ensure_schema(conn)
    conn.execute("INSERT INTO core_intelligence_leases VALUES('a','b','c')")
    with pytest.raises(RuntimeError):
        ci.write(conn, lambda c: c.execute("SELECT 1"))
    conn.rollback()
    ci.write(conn, lambda c: c.execute("INSERT INTO core_intelligence_leases VALUES('a','b','c')"))
    assert not conn.in_transaction
    conn.close()


def test_wmb_disjoint_components_reconcile_without_subsidiary_or_alias_totals():
    pieces = [{"kind": kind, "value": value * 1e6, "period_end": "2026-06-30",
               "currency": "USD", "consolidation": "CONSOLIDATED"} for kind, value in (
        ("CURRENT_LONG_TERM", 2197), ("NONCURRENT_LONG_TERM", 28121), ("COMMERCIAL_PAPER", 475))]
    bridge = reconcile_debt(pieces, period_end="2026-06-30", source="frozen-10q")
    assert bridge["total_debt"] == 30_793_000_000
    assert reconcile_debt(pieces + [pieces[0]], period_end="2026-06-30", source="test")["total_debt"] is None
    pieces[0]["period_end"] = "2025-12-31"
    assert reconcile_debt(pieces, period_end="2026-06-30", source="test")["status"] == "UNRESOLVED"


def test_avgo_license_recognition_is_not_cash_prepaid_or_all_one_time():
    page = """<html><body>BROADCOM
      <table><tr><td>Fiscal Quarter Ended</td></tr><tr><td>Total net revenue</td><td>29,591</td><td>15,952</td></tr>
      <tr><td>Weighted-average shares</td><td>4,887</td></tr></table>
      included upfront license revenue of $3,465 million and $7,184 million, respectively
      reclassified $1,916 million and $5,691 million of upfront license revenue from subscriptions
      <table><tr><td>Net cash provided by operating activities</td><td>32,950</td></tr>
      <tr><td>Purchases of property, plant and equipment</td><td>(1,013)</td></tr></table>
      </body></html>"""
    result = parse_primary("AVGO", page, now=NOW)
    bridge = result["revenue_quality_bridge"]
    assert bridge["reported_growth_yoy_pct"] == pytest.approx(85.5003)
    assert bridge["ex_upfront_license_growth_yoy_pct"] == pytest.approx(86.1357)
    assert bridge["cash_prepaid"].startswith("NOT_ESTABLISHED")
    fcf = next(f for f in result["facts"] if f["metric"] == "free_cash_flow")
    assert fcf["value"] == 31_937_000_000
    assert fcf["period_start"] == "2025-11-03"


@pytest.mark.parametrize("field,value", [("price_as_of", "2027-01-01"), ("price", None), ("price", -5)])
def test_invalid_quote_never_generates_accumulation(field, value):
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes, ("ETN",))
    quotes["ETN"][field] = value
    assert row(run(cards, quotes), "ETN")["proposed_tranche_usd"] == 0


def test_bounded_writer_retry_recovers_a_real_sqlite_lock(tmp_path):
    path = tmp_path / "writer.sqlite"
    setup = sqlite3.connect(path)
    setup.execute("CREATE TABLE samples(value INTEGER)")
    setup.commit()
    setup.close()
    held = threading.Event()
    def competing_writer():
        other = sqlite3.connect(path)
        other.execute("BEGIN IMMEDIATE")
        other.execute("INSERT INTO samples VALUES(1)")
        held.set()
        time.sleep(.15)
        other.commit()
        other.close()
    thread = threading.Thread(target=competing_writer)
    thread.start()
    assert held.wait(1)
    conn = sqlite3.connect(path, timeout=.001)
    ci.write(conn, lambda c: c.execute("INSERT INTO samples VALUES(2)"))
    thread.join(2)
    assert conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0] == 2
    assert not conn.in_transaction
    conn.close()


def test_complete_zero_action_cycle_and_failure_have_durable_receipts(tmp_path):
    policy = cfg()
    policy.db_path = tmp_path / "portfolio.sqlite"
    conn = db.connect(policy.db_path)
    db.init_db(conn)
    core_ig_qs.ensure_schema(conn)
    conn.close()
    class Provider:
        def get_quotes(self, tickers, **kwargs):
            return {ticker: {"price": 100, "market_as_of": NOW.isoformat(), "source": "FIXTURE"}
                    for ticker in tickers}
    result = ci.run_job(policy, "core_acceptance_fixture", provider=Provider(), contribution_usd=10,
                        no_agents=True)
    assert result["status"] == "SUCCESS_NO_CHANGE"
    assert len(result["result"]["decisions"]) == 22
    class BrokenProvider:
        def get_quotes(self, *args, **kwargs):
            raise TimeoutError("provider unavailable")
    failed = ci.run_job(policy, "core_failure_fixture", provider=BrokenProvider(), no_agents=True)
    assert failed["status"] == "ERROR"
    conn = db.connect(policy.db_path)
    statuses = [r[0] for r in conn.execute("SELECT status FROM core_intelligence_runs ORDER BY id")]
    assert statuses == ["SUCCESS_NO_CHANGE", "ERROR"]
    assert conn.execute("SELECT COUNT(*) FROM core_intelligence_leases").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
    conn.close()


def test_expired_valuation_and_financial_hard_block_remain_blocked():
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes, ("ETN",))
    cards["ETN"]["last_valuation_refresh"] = "2025-01-01"
    assert row(run(cards, quotes), "ETN")["proposed_tranche_usd"] == 0
    cards["ETN"]["last_valuation_refresh"] = "2026-10-01"
    cards["ETN"]["financial_status"] = "HARD_BLOCK"
    assert row(run(cards, quotes), "ETN")["action"] == "PAUSE BUYING"


def test_pending_old_add_is_cancelled_when_new_evidence_blocks_it():
    policy = cfg()
    policy.is_telegram_ready = lambda: True
    conn = db.connect(":memory:")
    db.init_db(conn)
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes, ("ETN",))
    result = run(cards, quotes)
    ci.notify_changes(policy, conn, result, sender=lambda message: False, now=NOW)
    cards["ETN"]["critical_gaps"] = ["material_accounting_correction"]
    blocked = run(cards, quotes)
    delivered = []
    ci.notify_changes(policy, conn, blocked, sender=lambda message: delivered.append(message) or True,
                      now=NOW + timedelta(minutes=30))
    assert not delivered
    assert conn.execute("SELECT status FROM core_intelligence_notifications").fetchone()[0] == "CANCELLED_STALE"
    conn.close()


def test_ttm_uses_annual_plus_current_ytd_minus_prior_ytd_not_sec_fp_label(monkeypatch):
    rows = [
        {"period_kind": "annual", "period_start": "2025-01-01", "period_end": "2025-12-31", "net_income": 1000, "free_cash_flow": 800},
        {"period_kind": "quarter", "period_start": "2026-01-01", "period_end": "2026-03-31", "net_income": 300, "free_cash_flow": 250},
        {"period_kind": "quarter", "period_start": "2026-04-01", "period_end": "2026-06-30", "net_income": 400, "free_cash_flow": 300},
        {"period_kind": "quarter", "period_start": "2025-01-01", "period_end": "2025-03-31", "net_income": 200, "free_cash_flow": 150},
        {"period_kind": "quarter", "period_start": "2025-04-01", "period_end": "2025-06-30", "net_income": 250, "free_cash_flow": 200},
    ]
    for i, item in enumerate(rows):
        item.update({"fingerprint": str(i), "filed_at": "2026-08-01", "fiscal_period": "Q3" if i in {1, 2} else "Q2"})
    monkeypatch.setattr(db, "company_facts_history", lambda *args, **kwargs: rows)
    facts = ci.annual_metric_evidence(None, "ETN", {"company_facts": {"shares_outstanding": 100, "filed_at": "2026-08-01"}}, now=NOW)
    assert {r["metric"]: r["value"] for r in facts} == {"earnings_per_share_annual": 12.5, "fcf_per_share_annual": 10}
    assert facts[0]["metadata"]["canonical_fact"]["input_coefficients"] == [1, 1, 1, -1, -1]
    assert ci.annual_metric_evidence(None, "TSM", {"company_facts": {"shares_outstanding": 100}}, now=NOW) == []


def inline_page(currency="USD"):
    return f'''<html><body><xbrli:unit id="money"><xbrli:measure>iso4217:{currency}</xbrli:measure></xbrli:unit>
    <xbrli:context id="bs"><xbrli:entity><xbrli:identifier>123</xbrli:identifier></xbrli:entity><xbrli:period><xbrli:instant>2026-06-30</xbrli:instant></xbrli:period></xbrli:context>
    <xbrli:context id="shares"><xbrli:entity><xbrli:identifier>123</xbrli:identifier></xbrli:entity><xbrli:period><xbrli:instant>2026-08-01</xbrli:instant></xbrli:period></xbrli:context>
    <table><tr><td>Total assets</td><td><ix:nonFraction name="us-gaap:Assets" contextRef="bs" unitRef="money" scale="6">100</ix:nonFraction></td></tr>
    <tr><td>Total liabilities and equity</td><td><ix:nonFraction name="us-gaap:LiabilitiesAndStockholdersEquity" contextRef="bs" unitRef="money" scale="6">100</ix:nonFraction></td></tr>
    <tr><td>Cash</td><td><ix:nonFraction name="us-gaap:CashAndCashEquivalentsAtCarryingValue" contextRef="bs" unitRef="money" scale="6">20</ix:nonFraction></td></tr>
    <tr><td>Current debt</td><td><ix:nonFraction name="us-gaap:DebtCurrent" contextRef="bs" unitRef="money" scale="6">5</ix:nonFraction></td></tr>
    <tr><td>Noncurrent debt</td><td><ix:nonFraction name="us-gaap:LongTermDebtNoncurrent" contextRef="bs" unitRef="money" scale="6">30</ix:nonFraction></td></tr>
    <tr><td>Debt securities asset</td><td><ix:nonFraction name="us-gaap:AvailableForSaleSecuritiesDebtSecuritiesCurrent" contextRef="bs" unitRef="money" scale="6">10</ix:nonFraction></td></tr></table>
    <ix:nonFraction name="dei:EntityCommonStockSharesOutstanding" contextRef="shares" unitRef="money">100</ix:nonFraction></body></html>'''


def test_inline_period_currency_and_asset_debt_securities_are_not_borrowing():
    result = parse_inline_balance("TEST", inline_page(), cik=123, url="https://www.sec.gov/Archives/edgar/data/123/test.htm", published_at="2026-08-03", now=NOW)
    assert result["period_end"] == "2026-06-30"
    assert result["debt_reconciliation"]["total_debt"] == 35_000_000
    assert result["liquidity_survivability_bounds"]["cash_and_current_securities"] == 30_000_000
    with pytest.raises(ValueError, match="USD"):
        parse_inline_balance("TEST", inline_page("GBP"), cik=123, url="https://www.sec.gov/Archives/edgar/data/123/test.htm", published_at="2026-08-03", now=NOW)


def test_inline_consolidated_balance_split_over_adjacent_tables():
    page = inline_page()
    liab_start = page.index("<tr><td>Total liabilities")
    cash_start = page.index("<tr><td>Cash")
    debt_start = page.index("<tr><td>Current debt")
    liabilities = page[liab_start:cash_start] + (
        '<tr><td><ix:nonFraction name="us-gaap:Liabilities" contextRef="bs" '
        'unitRef="money" scale="6">80</ix:nonFraction></td></tr>'
    )
    page = (page[:liab_start] + page[cash_start:debt_start]
            + '</table><table>' + liabilities + page[debt_start:])
    args = {"cik": 123, "url": "https://www.sec.gov/Archives/edgar/data/123/test.htm",
            "published_at": "2026-08-03", "now": NOW}
    result = parse_inline_balance("TEST", page, **args)
    assert result["period_end"] == "2026-06-30"
    assert result["debt_reconciliation"]["total_debt"] == 35_000_000
    with pytest.raises(ValueError, match="does not reconcile"):
        parse_inline_balance("TEST", page.replace(liabilities, liabilities.replace(">100<", ">91<")), **args)


def test_reported_earnings_with_material_sale_gain_need_normalized_bridge():
    evidence = [{"evidence_id": "eps-primary", "metric": "earnings_per_share_annual", "value": 5,
                 "unit": "USD_PER_SHARE", "field_state": "AVAILABLE"}]
    record = {"primary_reconciliation": {"earnings_normalization_warning": {"magnitude": 4.428e9}}}
    assert ci.validate_model_facts(inputs(), evidence, ticker="GEV", record=record) == "material_business_sale_gain_requires_normalized_earnings_basis"
    evidence[0]["unit"] = "TWD"
    assert "currency" in ci.validate_model_facts(inputs(), evidence)
    evidence[0]["unit"] = "USD_PER_SHARE"
    assert ci.validate_model_facts(inputs(), evidence, record={"primary_reconciliation": None}) is None


def test_card_revision_alone_does_not_repeat_identical_alert():
    policy = cfg()
    policy.is_telegram_ready = lambda: True
    conn = db.connect(":memory:")
    db.init_db(conn)
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes, ("ETN",))
    result = run(cards, quotes)
    assert ci.notify_changes(policy, conn, result, sender=lambda message: True, now=NOW)["sent"] == 1
    for item in result["decisions"]:
        item["card_id"] = "new-card-id"
    assert ci.notify_changes(policy, conn, result, sender=lambda message: True, now=NOW + timedelta(days=3))["sent"] == 0
    conn.close()


def test_stored_facts_with_null_filing_date_do_not_abort_whole_cycle(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    ci.ensure_schema(conn)
    from services import sec_companyfacts
    monkeypatch.setattr(sec_companyfacts, "context_for", lambda *args, **kwargs: {"ETN": {"filed_at": "2026-08-01", "revenue": 1}})
    result = ci.stored_records(conn, {"ETN": {"research_record": {"company_facts": {"filed_at": None}}}})
    assert result["ETN"]["company_facts"]["filed_at"] == "2026-08-01"
    conn.close()


def test_period_guard_rejects_ytd_cash_flow_labelled_as_standalone_quarter():
    rows = [{"evidence_id": "ytd", "metric": "free_cash_flow", "metadata": {"canonical_fact": {
        "period_start": "2026-01-01", "period_end": "2026-06-30"}}}]
    output = {"claims": [{"claim": "Q2 free cash flow was $165M", "claim_type": "FACT", "evidence_ids": ["ytd"]}]}
    assert ci.claim_period_issues(output, rows) == ["quarter_claim_cites_ytd_or_annual_cash_flow"]
    output["claims"][0]["claim"] = "Q2 filing reports six-month FCF of $165M"
    assert ci.claim_period_issues(output, rows) == []


def test_fund_legacy_cagr_gap_is_optional_but_real_financial_gap_remains():
    from services.core_ig_qs_research import _fund_policy_gaps
    assert _fund_policy_gaps(["fund_specific_valuation_and_forward_return", "current_fund_liabilities_unknown"]) == ["current_fund_liabilities_unknown"]


def test_financial_hard_block_needs_more_than_negative_fcf():
    rows = [{"evidence_id": "fcf", "metric": "free_cash_flow", "value": -100,
             "field_state": "AVAILABLE", "source_tier": "TIER_1"}]
    output = {"assessment_kind": "OPERATING_COMPANY", "financial_status": "HARD_BLOCK", "financial_evidence_ids": ["fcf"]}
    assert ci.financial_fact_check(output, rows, {})[0]
    rows[0]["metric"] = "going_concern"
    assert ci.financial_fact_check(output, rows, {})[0] == []


def test_five_citations_fit_core_contract_without_weakening_financial_gates():
    assert ci.CoreEvidenceClaim.model_validate({"claim": "Reported facts", "claim_type": "FACT", "evidence_ids": list("abcde"), "confidence": 80})
    with pytest.raises(Exception):
        ci.CoreEvidenceClaim.model_validate({"claim": "Reported facts", "claim_type": "FACT", "evidence_ids": list("abcdefg"), "confidence": 80})


def test_single_composite_issuer_fact_can_cover_mandate_and_fee_not_missing_facts():
    role = {"method": "INDEX_EQUITY_VALUATION", "mandate_intact": True, "valuation_state": "FAIR",
            "as_of": NOW.isoformat(), "evidence_ids": ["composite-fund-parameters"],
            "reasoning": "issuer valuation and mandate", "counterevidence": "multiple compression",
            "reassessment_trigger": "updated issuer metrics"}
    record = {"fund_official_profile": {"expense_ratio_pct": .59, "strategy_source_span": "cybersecurity index"}}
    assert ci.validate_role_assessment(role, record, role["evidence_ids"], ticker="CIBR", now=NOW)
    record["fund_official_profile"].pop("expense_ratio_pct")
    assert not ci.validate_role_assessment(role, record, role["evidence_ids"], ticker="CIBR", now=NOW)


def test_research_only_core_state_cannot_send_or_allocate_capital():
    policy = cfg()
    policy.strategy["core_ig_qs"]["state"] = "SHADOW"
    policy.is_telegram_ready = lambda: True
    cards, quotes = cards_and_quotes()
    attractive(cards, quotes)
    result = ci.allocate(policy, cards, quotes, {"SGOV": {"quantity": 10}}, contribution_usd=100, now=NOW)
    assert all(r["proposed_tranche_usd"] == 0 for r in result["decisions"])
    conn = db.connect(":memory:")
    db.init_db(conn)
    assert ci.notify_changes(policy, conn, result, sender=lambda message: pytest.fail("unauthorized alert"))["sent"] == 0
    conn.close()


def test_unclassified_industrial_holding_is_not_false_zero_defense_exposure():
    record = {"fund_holdings": {"as_of": "2026-10-12", "holdings": [
        {"ticker": "ZZZ", "name": "Unclassified industrial", "sector": "Industrials", "location": "United States", "weight_pct": 100}]}}
    profile = ci.factor_profile("IVV", record, now=NOW)
    assert profile["lower"]["defense"] == 0
    assert profile["upper"]["defense"] == 1
    assert profile["upper"]["physical_ai_power"] == 1
    assert profile["status"] == "ESTIMATED_EXPOSURE"


def test_dated_issuer_country_aggregate_bounds_taiwan_without_false_zero():
    record = {"fund_holdings": {"as_of": "2026-10-01", "holdings": [
        {"ticker": "UNKNOWN", "name": "unclassified issuer", "weight_pct": 100}]},
        "fund_official_profile": {"official_allocations": {"countries": {
            "as_of": "2026-10-01", "source_url": "https://issuer.test/current-profile",
            "basis": "OFFICIAL_ISSUER_AGGREGATE", "weights_pct": {"Japan": 50, "Europe": 49.7}}}}}
    profile = ci.factor_profile("VEA", record, now=NOW)
    assert profile["upper"]["taiwan"] == pytest.approx(.003)
    assert profile["upper"]["physical_ai_power"] == 1
    record["fund_official_profile"]["official_allocations"]["countries"]["as_of"] = "2025-01-01"
    assert ci.factor_profile("VEA", record, now=NOW)["upper"]["taiwan"] == 1
