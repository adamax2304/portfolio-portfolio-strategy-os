from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from services import core_intelligence as ci, core_ig_qs_research as research
from services.core_financial_reconciliation import parse_primary, retain_reviewed_interpretation, tsm_primary_route

NOW = datetime(2026, 10, 15, tzinfo=timezone.utc)


def risk_cards():
    return {'AVGO': {'factor_profile': {'upper': {'ai_compute_semiconductors': 1}}},
            'TSM': {'factor_profile': {'upper': {'ai_compute_semiconductors': 1}}},
            'GLDM': {'factor_profile': {'upper': {}}}, 'SGOV': {'factor_profile': {'upper': {}}}}


def test_planned_budget_cannot_dilute_existing_over_cap_risk():
    values = {'AVGO': 50, 'TSM': 225, 'GLDM': 0, 'SGOV': 725}
    violations, weights, after = ci.projected_factor_risk(values, risk_cards(),
        [{'ticker': 'AVGO', 'amount_usd': 40}], nav=1000, verified=False, caps={'ai_compute_semiconductors': 25})
    assert violations == ['ai_compute_semiconductors']
    assert after['ai_compute_semiconductors'] == pytest.approx(100 * 315 / 1040, abs=1e-6)


def test_unconfirmed_gold_companion_cannot_authorize_an_unsafe_ai_buy():
    values = {'AVGO': 249, 'TSM': 0, 'GLDM': 0, 'SGOV': 751}
    violations, _, _ = ci.projected_factor_risk(values, risk_cards(),
        [{'ticker': 'GLDM', 'amount_usd': 100}, {'ticker': 'AVGO', 'amount_usd': 30}],
        nav=1000, verified=False, caps={'ai_compute_semiconductors': 25})
    assert violations == ['ai_compute_semiconductors']


def test_two_individually_legal_proposals_must_also_pass_together():
    values = {'AVGO': 100, 'TSM': 0, 'GLDM': 0, 'SGOV': 900}
    first = [{'ticker': 'AVGO', 'amount_usd': 200}]
    assert not ci.projected_factor_risk(values, risk_cards(), first, nav=1000, verified=False,
                                        caps={'ai_compute_semiconductors': 25})[0]
    assert ci.projected_factor_risk(values, risk_cards(), [*first, {'ticker': 'TSM', 'amount_usd': 200}],
        nav=1000, verified=False, caps={'ai_compute_semiconductors': 25})[0]


def test_verified_cash_already_in_nav_is_not_counted_as_a_new_deposit():
    values = {'AVGO': 200, 'TSM': 0, 'GLDM': 0, 'SGOV': 300}
    violations, _, after = ci.projected_factor_risk(values, risk_cards(),
        [{'ticker': 'AVGO', 'amount_usd': 100}], nav=1000, verified=True, caps={'ai_compute_semiconductors': 25})
    assert violations == ['ai_compute_semiconductors']
    assert after['ai_compute_semiconductors'] == 30


def test_dated_foreign_holdings_bounds_taiwan_without_assuming_zero():
    record = {'fund_official_profile': {'foreign_allocation': {'weight_pct': .2, 'as_of': '2026-08-31',
        'source_url': 'official-vtv', 'basis': 'OFFICIAL_ISSUER_FOREIGN_HOLDINGS_AGGREGATE'}}}
    profile = ci.factor_profile('VTV', record, now=NOW)
    assert profile['upper']['taiwan'] == pytest.approx(.003)
    record['fund_official_profile']['foreign_allocation']['as_of'] = '2026-01-01'
    assert ci.factor_profile('VTV', record, now=NOW)['upper']['taiwan'] == 1


def test_known_taiwan_holding_cannot_be_erased_by_aggregate_bound():
    record = {'fund_holdings': {'as_of': '2026-10-14', 'holdings': [{'ticker': 'TSM', 'weight_pct': 2}]},
              'fund_official_profile': {'foreign_allocation': {'weight_pct': .2, 'as_of': '2026-08-31',
                'source_url': 'official', 'basis': 'OFFICIAL_ISSUER_FOREIGN_HOLDINGS_AGGREGATE'}}}
    assert ci.factor_profile('VTV', record, now=NOW)['upper']['taiwan'] >= .02


def test_empty_optional_fund_statistic_does_not_invalidate_unchanged_research():
    base = {'company_facts': {'cash': 10}, 'fund_official_profile': {'expense_ratio_pct': .1}}
    with_empty = {**base, 'fund_official_profile': {**base['fund_official_profile'], 'risk_statistics': None}}
    assert ci.material_fingerprint(base) == ci.material_fingerprint(with_empty)
    changed = {**base, 'fund_official_profile': {**base['fund_official_profile'], 'risk_statistics': {'max_drawdown_pct': -20}}}
    assert ci.material_fingerprint(base) != ci.material_fingerprint(changed)


def test_cached_packet_restoration_preserves_original_date_and_rejects_changed_or_stale():
    import sqlite3
    conn = sqlite3.connect(':memory:'); conn.row_factory = sqlite3.Row
    ci.ensure_schema(conn)
    ci.archive_assessment(conn, 'CIBR', {'status': 'READY', 'material_fingerprint': 'exact'}, assessed_at='2026-10-14T20:00:00+00:00')
    old = ci.matching_cached_assessment(conn, 'CIBR', 'exact', max_age_days=120, now=NOW)
    assert old['assessment_as_of'] == '2026-10-14T20:00:00+00:00'
    assert ci.matching_cached_assessment(conn, 'CIBR', 'changed', max_age_days=120, now=NOW) is None
    assert ci.matching_cached_assessment(conn, 'CIBR', 'exact', max_age_days=0, now=NOW) is None
    conn.close()


def test_recovered_missing_fund_metric_invalidates_old_watch_once(monkeypatch):
    import sqlite3
    from app.config import Config
    from services import core_ig_qs
    cfg = Config(load_env=False)
    target = cfg.strategy['core_ig_qs']['targets']['CIBR']
    monkeypatch.setattr(core_ig_qs, 'validate', lambda cfg: {'CIBR': target})
    conn = sqlite3.connect(':memory:'); conn.row_factory = sqlite3.Row
    ci.ensure_schema(conn)
    record = {'fund_official_profile': {'expense_ratio_pct': .58, 'strategy_source_span': 'Cybersecurity index',
              'source_as_of': '2026-10-14', 'retrieved_at': '2026-10-14', 'evidence_ids': ['issuer']}}
    core_ig_qs.save_assessment(conn, 'CIBR', {'ticker': 'CIBR', 'status': 'WATCH', 'thesis_status': 'THESIS_INTACT',
        'financial_status': 'VERIFIED', 'material_fingerprint': ci.material_fingerprint(record),
        'critical_evidence_gaps': ['official_portfolio_valuation_metrics']}, assessed_at='2026-10-14T00:00:00+00:00')
    record['fund_official_profile']['valuation_metrics'] = {'price_earnings_ratio': 37.01}
    card = ci.sync_cards(cfg, conn, {'CIBR': record}, now=NOW)['CIBR']
    assert card['research_record']['valuation_review_generation'].startswith('RECOVERED_FUND_VALUATION_COVERAGE:')
    assert 'assessment_not_current_for_material_facts_and_prompt' in card['critical_gaps']
    same = ci.sync_cards(cfg, conn, {'CIBR': record}, now=NOW)['CIBR']
    assert card['material_fingerprint'] == same['material_fingerprint']
    conn.close()


def test_liquidity_fallback_excludes_uncompleted_current_session():
    import pandas as pd
    dates = pd.bdate_range('2026-09-17', '2026-10-15', tz='America/New_York')
    history = pd.DataFrame({'Close': 10., 'Volume': 1_000_000.}, index=dates)
    history.iloc[-1, 1] = 1_000_000_000
    result = research.fetch_fund_liquidity('RSST', now=NOW, history=history)
    assert result['as_of'] == '2026-10-14'
    assert result['avg_dollar_volume'] == 10_000_000
    assert result['bar_count'] == 20


def test_fresh_total_turnover_can_resolve_venue_volume_without_lowering_threshold():
    from app.config import Config
    card = {'ticker': 'RSST', 'thesis': {'state': 'THESIS_INTACT'}, 'critical_gaps': [],
        'valuation': {'status': 'PROXY_ESTIMATED', 'proxy_valuation_state': 'FAIR', 'role_assessment': {'reasoning': 'role'}, 'method': 'EQUITY_AND_FUTURES_OVERLAY'},
        'financial_status': 'VERIFIED', 'evidence_ids': ['primary'], 'confidence': 85,
        'last_valuation_refresh': '2026-10-14', 'source_as_of': '2026-10-14', 'revisions': 'STABLE',
        'liquidity_evidence': {'ticker': 'RSST', 'source': 'yfinance_daily_reported_volume', 'as_of': '2026-10-14', 'bar_count': 20, 'avg_dollar_volume': 4_900_000}}
    quote = {'ticker': 'RSST', 'price': 35, 'market_as_of': '2026-10-14', 'avg_dollar_volume': 150_000, 'source': 'alpaca_daily'}
    assert ci.eligibility(Config(load_env=False), card, quote, now=NOW, policy_mode='REGULAR')[0]
    card['liquidity_evidence']['as_of'] = '2026-09-01'
    assert 'existing_liquidity_requirement_unverified' in ci.eligibility(Config(load_env=False), card, quote, now=NOW, policy_mode='REGULAR')[3]


def test_pwr_disjoint_current_and_noncurrent_debt_not_operating_leases():
    document = '''<html>Quanta Services June 30, 2026 (In thousands)
    <table><tr><td>Total assets</td><td>28,291,820</td></tr>
    <tr><td>Cash and cash equivalents</td><td>506,431</td></tr>
    <tr><td>Current maturities of long-term debt and short-term debt</td><td>683,022</td></tr>
    <tr><td>LONG-TERM DEBT, net of current maturities</td><td>5,421,862</td></tr>
    <tr><td>OPERATING LEASE LIABILITIES, net of current portion</td><td>372,875</td></tr>
    <tr><td>Total liabilities</td><td>18,549,877</td></tr></table></html>'''
    result = parse_primary('PWR', document, now=NOW)
    assert result['debt_reconciliation']['total_debt'] == 6_104_884_000
    assert 'OPERATING_LEASE_ROWS_NOT_ADDED' in result['debt_reconciliation']['lease_scope']
    assert next(f['value'] for f in result['facts'] if f['metric'] == 'cash') == 506_431_000
    with pytest.raises(ValueError):
        parse_primary('PWR', document.replace('In thousands', 'units unknown'), now=NOW)


def test_same_document_refetch_retains_reviewed_interpretation_only():
    old = dict(document_sha256='abc', url='official', period_end='2026-06-30',
               reconciliation_version='v1.3', debt_reconciliation={'total_debt': 100})
    fresh = {**old, 'reconciliation_version': 'v1', 'debt_reconciliation': {}, 'retrieved_at': 'NEW'}
    assert retain_reviewed_interpretation(old, fresh)['debt_reconciliation']['total_debt'] == 100
    assert retain_reviewed_interpretation(old, {**fresh, 'document_sha256': 'new'})['debt_reconciliation'] == {}
    assert retain_reviewed_interpretation(old, {**fresh, 'reconciliation_version': 'v1.4'})['debt_reconciliation'] == {}


def test_first_trust_fund_characteristics_are_dated_not_generic_page_pe():
    page = '''<html><title>CIBR official fund</title><body>
    Investment Objective Cybersecurity index. Expense Ratio 0.58%
    Index Price/Earnings 99.0 Fund Characteristics (as of 9/30/2026)
    <table id="FundCharacteristics_FundControlContainer_NameValuePairListing">
    <tr><td>Price/Earnings</td><td>37.01</td></tr><tr><td>Price/Cash Flow</td><td>28.51</td></tr>
    </table>Top Industry Exposure (as of 10/14/2026) Software and Computer Services 95%
    Aerospace and Defense 5% Hypothetical Growth</body></html>'''
    session = SimpleNamespace(get=lambda *a, **k: SimpleNamespace(content=page.encode(), text=page, raise_for_status=lambda: None))
    profile = research.fetch_fund_profile('CIBR', now=NOW, session=session)
    assert profile['valuation_metrics']['price_earnings_ratio'] == 37.01
    assert profile['valuation_as_of'] == '2026-09-30'
    assert profile['official_allocations']['sectors']['weights_pct']['Software and Computer Services'] == 95
    stale = page.replace('9/30/2026', '1/1/2026')
    session.get = lambda *a, **k: SimpleNamespace(content=stale.encode(), text=stale, raise_for_status=lambda: None)
    assert not research.fetch_fund_profile('CIBR', now=NOW, session=session)['valuation_metrics']


def dbmf_document(date='10/14/2026', short='-1'):
    rows = [('US 2YR NOTE (CBT) DEC26', 'TUZ6', '-100', short),
            ('S&P500 EMINI FUT Dec26', 'ESZ6', '50', '.5'),
            ('GOLD FUT Dec26', 'GCZ6', '20', '.2'), ('TREASURY BILL', '-', '95', '.95')]
    return '<html>DBMF<table><tr><td>Date</td><td>Security Name</td><td>Ticker</td><td>Market Value</td><td>Weight</td></tr>' + ''.join(
        f'<tr><td>{date}</td><td>{name}</td><td>{ticker}</td><td>{value}</td><td>{weight}</td></tr>'
        for name, ticker, value, weight in rows) + '<tr><td>10/14/2026</td><td>TOTAL NET ASSETS</td><td>-</td><td>100</td><td>-</td></tr></table></html>'


def test_signed_futures_inventory_preserves_gross_and_net_not_100_percent():
    result = research.parse_futures_holdings('DBMF', dbmf_document(), now=NOW)
    assert result['gross_futures_notional_pct'] == 170
    assert result['net_futures_notional_pct'] == -30
    assert result['holdings'][0]['weight_pct'] == -100
    assert result['weight_sum_pct'] == 65


def test_rsst_repeated_empty_table_footer_is_not_a_holding():
    header = '<tr><td>Date</td><td>Account</td><td>StockTicker</td><td>SecurityName</td><td>MarketValue</td><td>Weightings</td><td>NetAssets</td></tr>'
    rows = [('SPYM', 'S&P 500 ETF', '75', '75%'), ('ESZ6', 'S&P500 FUT', '35', '35%'),
            ('GCZ6', 'GOLD FUT', '-10', '-10%'), ('Cash', 'Cash & Other', '25', '25%')]
    page = '<html>RSST<table>' + header + ''.join(
        f'<tr><td>10/14/2026</td><td>RSST</td><td>{t}</td><td>{n}</td><td>{v}</td><td>{w}</td><td>100</td></tr>'
        for t, n, v, w in rows) + header + '</table></html>'
    result = research.parse_futures_holdings('RSST', page, now=NOW)
    assert result['holding_count'] == 4
    assert result['gross_futures_notional_pct'] == 45


@pytest.mark.parametrize('date,short', [('10/16/2026', '-1'), ('9/1/2026', '-1'), ('10/14/2026', '-.01')])
def test_futures_inventory_rejects_future_stale_or_wrong_unit(date, short):
    with pytest.raises(ValueError):
        research.parse_futures_holdings('DBMF', dbmf_document(date, short), now=NOW)


def test_futures_gross_factor_bounds_do_not_net_hedges_or_cap_at_one():
    inventory = research.parse_futures_holdings('DBMF', dbmf_document(), now=NOW)
    inventory['holdings'][1]['weight_pct'] = -150
    record = {'fund_holdings': inventory, 'underlying_factor_bounds': {'IVV': {
        'as_of': '2026-10-14', 'source': 'official-index', 'lower': {'healthcare': .1},
        'upper': {'healthcare': .2, 'ai_compute_semiconductors': .4}}}}
    profile = ci.factor_profile('DBMF', record, now=NOW)
    assert profile['broad_equity_beta'] == 1.5
    assert profile['upper']['healthcare'] == pytest.approx(.3)
    assert profile['upper']['defense'] == 1.5
    assert profile['upper']['managed_futures'] == 1  # existing sleeve cap, not notional cap


def test_stale_underlying_proxy_does_not_allow_false_zero_factor():
    inventory = research.parse_futures_holdings('DBMF', dbmf_document(), now=NOW)
    record = {'fund_holdings': inventory, 'underlying_factor_bounds': {'IVV': {
        'as_of': '2026-01-01', 'source': 'old', 'upper': {'healthcare': 0}, 'lower': {}}}}
    assert ci.factor_profile('DBMF', record, now=NOW)['upper']['healthcare'] == .5
    inventory['holdings'][1]['name'] = 'S+P500 EMINI FUT DEC26'
    assert ci.factor_profile('DBMF', record, now=NOW)['upper']['healthcare'] == .5


def test_stale_futures_inventory_requires_risk_refresh_not_zero_equity():
    inventory = research.parse_futures_holdings('DBMF', dbmf_document(), now=NOW)
    inventory['as_of'] = '2026-10-01'
    profile = ci.factor_profile('DBMF', {'fund_holdings': inventory}, now=NOW)
    assert profile['risk_refresh_required'] is True
    assert profile['status'] == 'UNKNOWN_EXPOSURE'
    missing = ci.factor_profile('DBMF', {'fund_official_profile': {'strategy_exposure_error': 'Missing dated table'}}, now=NOW)
    assert missing['risk_refresh_required'] is True
    # A failed supplementary fetch cannot invalidate a still-current inventory.
    inventory['as_of'] = '2026-10-14'
    retained = ci.factor_profile('DBMF', {'fund_holdings': inventory, 'fund_official_profile': {'strategy_exposure_error': 'TIMEOUT'}}, now=NOW)
    assert retained['status'] == 'BOUNDED_GROSS_EXPOSURE'


def test_tsm_currency_adapter_uses_current_adr_bridge_not_usd_balance():
    primary = {'period_end': '2026-06-30', 'published_at': '2026-07-16',
        'valuation_source_contract': {'currency': 'USD', 'adr_ratio': 5, 'security': 'NYSE TSM ADR'},
        'liquidity_survivability_bounds': {'currency': 'NTD'},
        'facts': [{'metric': 'cash', 'unit': 'NTD'}, {'metric': 'eps_ttm', 'unit': 'USD_PER_SHARE'}]}
    record = {'issuer_quarterly_results': {'period_end': '2026-06-30'}}
    assert tsm_primary_route(record, primary, now=NOW)['status'] == 'VERIFIED_TIFRS_ADR_BRIDGE'
    record['issuer_quarterly_results']['period_end'] = '2026-09-30'
    assert tsm_primary_route(record, primary, now=NOW)['status'] == 'SECURITY_SPECIFIC_BRIDGE_REVIEW_DUE'
    record['security_primary_status'] = tsm_primary_route(record, primary, now=NOW)
    assert ci.validate_model_facts({'method': 'EPS'}, [], ticker='TSM', record=record) == 'current_tifrs_ntd_and_usd_adr_bridge_required'
    record['issuer_quarterly_results']['period_end'] = '2026-06-30'
    primary['valuation_source_contract']['adr_ratio'] = 1
    assert tsm_primary_route(record, primary, now=NOW)['status'] == 'SECURITY_SPECIFIC_BRIDGE_REVIEW_DUE'


def test_natural_acceptance_counts_only_elapsed_actual_exchange_receipts():
    import sqlite3
    conn = sqlite3.connect(':memory:'); conn.row_factory = sqlite3.Row
    ci.ensure_schema(conn)
    def receipt(job, timestamp, state):
        conn.execute('INSERT INTO core_intelligence_runs(job_name,started_at,status,policy_version,details_json) VALUES(?,?,?,?,?)',
                     (job, timestamp, state, ci.POLICY_VERSION, '{}'))
    receipt('core_release_qualification', '2026-10-14T23:00:00+00:00', 'QUALIFIED_WITH_HOST_CONSTRAINTS')
    assert ci.operational_observation(conn, now=NOW)['elapsed_completed_sessions'] == 0
    for date in ['2026-10-15', '2026-10-16', '2026-10-19']:
        receipt('core_ig_qs_intraday', date+'T15:00:00+00:00', 'SUCCESS_NO_CHANGE')
        receipt('core_ig_qs_shadow', date+'T20:45:00+00:00', 'SUCCESS_WITH_CHANGES')
    result = ci.operational_observation(conn, now=datetime(2026,10,19,23,tzinfo=timezone.utc))
    assert result['elapsed_completed_sessions'] == 3
    assert result['qualified_days'] == 2  # Friday weekly receipt is still missing.
    assert result['status'] == 'OBSERVATION_PENDING'
    assert result['host_logout_qualified'] is False
    conn.close()
