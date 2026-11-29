"""Every approved instrument is monitored; no-add reasons are not interchangeable."""
import copy
import json
from datetime import timedelta

import pytest

from services import core_budget, core_ig_qs, core_intelligence as ci, db
from services import core_financial_reconciliation as financials
from test_core_intelligence import NOW, cards_and_quotes, cfg, row


@pytest.mark.parametrize("changes,category", [
    ({"proposed_tranche_usd": 20}, "ACCUMULATION_CANDIDATE"),
    ({"valuation_state": "EXPENSIVE"}, "VALUATION_UNATTRACTIVE"),
    ({"blocking_data_gaps": ["asset_specific_valuation_incomplete"]}, "RESEARCH_OR_DATA_INCOMPLETE"),
    ({"blocking_data_gaps": ["thesis_not_sufficiently_intact"]}, "THESIS_REVIEW"),
    ({"blocking_data_gaps": ["negative_fundamental_revisions_need_review"]}, "THESIS_REVIEW"),
    ({"blocking_data_gaps": ["factor_cap:defense"]}, "FACTOR_RISK_REVIEW"),
    ({"action": "HOLD LIQUIDITY"}, "LIQUIDITY_RESERVE"),
    ({"why_now": "fair; no meaningful permitted weight gap for this tranche"}, "SUFFICIENT_CURRENT_ALLOCATION"),
    ({"why_now": "fair; another eligible asset ranks ahead for this contribution"}, "LOWER_PRIORITY_FOR_THIS_CONTRIBUTION"),
    ({"blocking_data_gaps": ["financial_hard_block"]}, "MANDATORY_RISK_OR_PERMISSION_CHECK"),
])
def test_explanations_separate_economic_risk_and_data_reasons(changes, category):
    decision = {"ticker": "IVV", "action": "WATCH", "proposed_tranche_usd": 0,
                "blocking_data_gaps": [], "valuation_state": "FAIR"} | changes
    original = copy.deepcopy(decision)
    explanation = ci.explain_decision(decision)
    assert category in explanation["categories"]
    assert decision == original
    if category in {"THESIS_REVIEW", "FACTOR_RISK_REVIEW", "MANDATORY_RISK_OR_PERMISSION_CHECK"}:
        assert not explanation["data_gaps"]


def test_uncertainty_is_not_reported_as_a_proven_limit_breach():
    decision = {"blocking_data_gaps": ["factor_cap:defense"], "factor_restriction_evidence": {
        "proven_limit_breach": [], "exposure_uncertainty": ["defense"]}}
    result = ci.explain_decision(decision)
    assert result["categories"] == ["FACTOR_EXPOSURE_UNCERTAINTY"]
    decision["factor_restriction_evidence"] = {"proven_limit_breach": ["defense"], "exposure_uncertainty": []}
    assert ci.explain_decision(decision)["categories"] == ["PROVEN_FACTOR_LIMIT_BREACH"]


def test_price_and_incomplete_research_are_both_reported_not_overwritten():
    explanation = ci.explain_decision({"valuation_state": "EXPENSIVE",
        "blocking_data_gaps": ["post_balance_sheet_financing_and_transaction_bridge"]})
    assert explanation["categories"] == ["RESEARCH_OR_DATA_INCOMPLETE", "VALUATION_UNATTRACTIVE"]


def test_lower_bound_diagnostic_does_not_replace_upper_bound_gate():
    values = {"A": 100, "B": 0}
    cards = {"A": {"factor_profile": {"lower": {"defense": .05}, "upper": {"defense": .1}}},
             "B": {"factor_profile": {"lower": {"defense": 0}, "upper": {"defense": 1}}}}
    kwargs = dict(nav=200, verified=True, caps={"defense": 6})
    additions = [{"ticker": "B", "amount_usd": 10}]
    assert ci.projected_factor_risk(values, cards, additions, **kwargs)[0] == ["defense"]
    assert ci.projected_factor_risk(values, cards, additions, bound="lower", **kwargs)[0] == []
    with pytest.raises(ValueError):
        ci.projected_factor_risk(values, cards, additions, bound="median", **kwargs)


def test_all_twenty_two_receive_decision_and_explanation_without_calls():
    cards, quotes = cards_and_quotes()
    result = ci.allocate(cfg(), cards, quotes, {"SGOV": {"quantity": 10}}, contribution_usd=100, now=NOW)
    assert len(result["decisions"]) == 22
    assert {r["ticker"] for r in result["decisions"]} == set(core_ig_qs.validate(cfg()))
    assert all(r["decision_explanation"]["categories"] for r in result["decisions"])
    assert result["llm_api_calls"] == 0
    assert result["automatic_trades"] == 0


def test_essential_source_gaps_take_priority_with_daily_cooldown():
    cards, _ = cards_and_quotes()
    cards["GEV"]["critical_gaps"] = ["normalized recurring earnings unavailable"]
    checks = {t: {"checked_at": ci.stamp(NOW - timedelta(days=2))} for t in cards}
    checks["AVGO"]["checked_at"] = ci.stamp(NOW - timedelta(days=20))
    assert ci.source_refresh_queue(cfg(), cards, checks, now=NOW, limit=1) == ["GEV"]
    checks["GEV"]["checked_at"] = ci.stamp(NOW - timedelta(hours=2))
    assert ci.source_refresh_queue(cfg(), cards, checks, now=NOW, limit=1) == ["AVGO"]


def test_optional_gaps_do_not_trigger_extra_source_work():
    cards, _ = cards_and_quotes()
    cards["AVGO"]["critical_gaps"] = ["numerical consensus unavailable"]
    checks = {t: {"checked_at": ci.stamp(NOW - timedelta(days=2))} for t in cards}
    assert ci.source_refresh_queue(cfg(), cards, checks, now=NOW) == []


def test_empty_card_cannot_disappear_from_source_queue_and_queue_is_bounded():
    cards, _ = cards_and_quotes()
    del cards["MU"]
    checks = {t: {"checked_at": ci.stamp(NOW)} for t in cards}
    assert ci.source_refresh_queue(cfg(), cards, checks, now=NOW) == ["MU"]
    assert len(ci.source_refresh_queue(cfg(), cards, {}, now=NOW)) == 3
    assert ci.source_refresh_queue(cfg(), cards, {}, now=NOW, limit=0) == []


def test_status_preserves_missing_targets_and_rejects_stale_decision(tmp_path, monkeypatch):
    from services import agent_storage, runtime_identity
    policy = cfg()
    conn = db.connect(str(tmp_path / "coverage.db"))
    db.init_db(conn)
    core_ig_qs.ensure_schema(conn)
    ci.ensure_schema(conn)
    cards, _ = cards_and_quotes()
    del cards["MU"]
    monkeypatch.setattr(ci, "latest_cards", lambda *args: cards)
    monkeypatch.setattr(ci, "operational_observation", lambda *args: {})
    monkeypatch.setattr(runtime_identity, "latest", lambda *args: None)
    monkeypatch.setattr(agent_storage, "daily_usage_total", lambda *args: 0)
    monkeypatch.setattr(agent_storage, "monthly_usage_total", lambda *args: 0)
    core_budget.set_remaining(conn, "2026-10", 161.90, "test-budget", source="FIXTURE")
    core_budget.confirm_cash(conn, 161.90, "test-cash", source="FIXTURE", positions_complete=True)
    old = {"ticker": "IVV", "card_id": "OLD", "policy_version": ci.POLICY_VERSION,
           "action": "SMALL ADD", "proposed_tranche_usd": 25}
    conn.execute("INSERT INTO core_ig_qs_journal(strategy_id,created_at,ticker,action,fingerprint,decision_json,qa_status) "
                 "VALUES(?,?,?,?,?,?,?)", (core_ig_qs.STRATEGY_ID, ci.stamp(), "IVV", "SMALL ADD", "test",
                                          json.dumps(old), "PASS"))
    conn.commit()
    result = ci.status(policy, conn)
    assert result["monitored_assets"] == 22
    assert len(result["universe"]) == 22
    missing = next(r for r in result["universe"] if r["ticker"] == "MU")
    assert missing["monitored"] and not missing["card_present"]
    assert missing["decision_explanation"]["categories"] == ["CARD_MISSING"]
    stale = next(r for r in result["universe"] if r["ticker"] == "IVV")
    assert not stale["current_decision_available"]
    assert stale["proposed_tranche_usd"] is None
    assert result["account_cash"]["cash_usd"] == 161.9
    assert not result["account_cash"]["broker_api_verified"]
    conn.close()


def test_daily_report_lists_every_reviewed_asset_and_correct_cash_basis():
    cards, quotes = cards_and_quotes()
    result = ci.allocate(cfg(), cards, quotes, {"SGOV": {"quantity": 10}}, contribution_usd=100, now=NOW)
    result.update(allocation_basis="USER_CONFIRMED_CORE_ACCOUNT", account_cash_usd=161.90)
    text = core_ig_qs.render_daily_accumulation_status(cfg(), result, now=NOW)
    assert "User-confirmed cash $161.90" in text
    assert "broker cash/NAV must be confirmed" not in text
    for ticker in cards:
        assert f"{ticker}:" in text
    assert "Reviewed 22 approved assets" in text
    assert row(result, "IVV")["decision_explanation"]["categories"]


@pytest.fixture
def tsm_statements():
    pages = [
        '''TAIWAN SEMICONDUCTOR MANUFACTURING COMPANY LIMITED AND SUBSIDIARIES
Consolidated Condensed Balance Sheet (Unaudited)
Expressed in Millions of New Taiwan Dollars and U.S. Dollars
September 30, 2026 June 30, 2026
ASSETS USD NTD % NTD %
Cash and Cash Equivalents $ 113,610 $ 3,621,894 36.0
Total Assets $ 315,335 $ 10,052,888 100.0
Total Liabilities 94,406 3,009,660 29.9
Total Shareholders' Equity 220,929 7,043,228 70.1''',
        '''Consolidated Condensed Statements of Comprehensive Income
3Q 2026 2Q 2026 3Q 2025 USD NTD % NTD %
Shareholders of the Parent $ 23,858 $ 763,064 51.1
Earnings per ADR - Diluted (2) $ 4.60 $ 147.13
(2) 1 ADR equals 5 ordinary shares.''',
        'Nine month income statement is not the standalone quarter.',
        '''Consolidated Condensed Cash Flow Statements
Nine Months 2026 3Q 2026 2Q 2026 3Q 2025
USD NTD NTD NTD NTD
Net Cash Generated by Operating Activities 75,671 2,402,117 919,776 783,365 426,829
Acquisitions of:
Property, Plant and Equipment (40,637) (1,289,971) (443,206) (496,002) (287,452)
Proceeds from Disposal or Redemption of:
Property, Plant and Equipment 75 2,373 381 179 70
Cash and Cash Equivalents at End of Period $ 114,097 $ 3,621,894 $ 3,621,894 $ 3,134,218''',
    ]
    source = 'https://investor.tsmc.com/english/encrypt/files/reports/2026-10/test/FS.pdf'
    prior = {"valuation_source_contract": {"quarterly_sources": [
        {"end": end, "eps_usd_adr": eps, "source": source, "source_sha256": 'fixture', "published_at": published}
        for end, eps, published in [('2025-09-30', 2.92, '2025-10-16'), ('2025-12-31', 3.14, '2026-01-15'),
                                     ('2026-03-31', 3.49, '2026-04-16'), ('2026-06-30', 4.31, '2026-07-16')]]}}
    return pages, {"period_end": "2026-09-30"}, prior, source


def parse_tsm_fixture(fixture):
    pages, quarter, prior, source = fixture
    return financials.parse_tsm_condensed_bridge(pages, quarter, prior, source=source,
        source_sha256='fixture', now=NOW + timedelta(days=2))


def test_tsm_rolls_forward_reported_adr_quarters_not_ordinary_or_annualized_eps(tsm_statements):
    result = parse_tsm_fixture(tsm_statements)
    facts = {r['metric']: r for r in result['facts']}
    assert facts['eps_ttm']['value'] == pytest.approx(15.54)
    assert facts['eps_ttm']['unit'] == 'USD_PER_SHARE'
    assert len(facts['eps_ttm']['source_components']) == 4
    assert facts['cash']['value'] == 3_621_894e6
    assert facts['cash']['unit'] == 'NTD'
    assert facts['net_income']['value'] == 763_064e6
    assert facts['operating_cash_flow']['value'] == 919_776e6
    assert facts['capex']['value'] == 443_206e6
    assert facts['free_cash_flow']['value'] == 476_570e6
    assert facts['free_cash_flow']['period_kind'] == 'QUARTER'
    assert result['liquidity_survivability_bounds']['liquidity_exceeds_all_reported_liabilities']
    assert not any(r['metric'] == 'debt' for r in result['facts'])
    assert financials.tsm_primary_route({'issuer_quarterly_results': {'period_end': '2026-09-30'}},
        result, now=NOW + timedelta(days=2))['status'] == 'VERIFIED_TIFRS_ADR_BRIDGE'


@pytest.mark.parametrize('page,old,new', [
    (0, 'TAIWAN SEMICONDUCTOR', 'UNRELATED ISSUER'),
    (0, 'Millions of New Taiwan Dollars', 'Thousands of New Taiwan Dollars'),
    (0, 'September 30, 2026', 'June 30, 2026'),
    (0, 'ASSETS USD NTD', 'ASSETS NTD USD'),
    (1, '1 ADR equals 5 ordinary shares', '1 ADR equals 1 ordinary share'),
    (0, '7,043,228', '7,143,228'),
    (3, '3,621,894 $ 3,134,218', '3,521,894 $ 3,134,218'),
    (3, 'USD NTD NTD', 'NTD USD USD'),
])
def test_tsm_statement_contract_fails_closed_on_material_ambiguity(tsm_statements, page, old, new):
    tsm_statements[0][page] = tsm_statements[0][page].replace(old, new)
    with pytest.raises(ValueError):
        parse_tsm_fixture(tsm_statements)


def test_tsm_missing_or_future_historical_quarter_cannot_make_ttm(tsm_statements):
    prior = tsm_statements[2]['valuation_source_contract']['quarterly_sources']
    prior[1]['published_at'] = '2027-01-01'
    with pytest.raises(ValueError, match='Four consecutive'):
        parse_tsm_fixture(tsm_statements)
    prior.pop(1)
    with pytest.raises(ValueError, match='Four consecutive'):
        parse_tsm_fixture(tsm_statements)


def test_tsm_fetch_does_not_follow_unverified_url():
    with pytest.raises(ValueError, match='official TSM financial statements link missing'):
        financials.fetch_tsm_condensed_bridge(cfg(), {
            'financial_statements_url': 'https://example.com/FS.pdf'}, {})
