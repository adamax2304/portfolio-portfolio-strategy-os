"""User cash is not a second contribution; research gaps need traceable facts."""
from datetime import timedelta

import pytest

from services import core_budget as b, core_intelligence as ci, core_ig_qs_research as research, db
from test_core_intelligence import NOW, cfg, cards_and_quotes, row
from test_core_recommendation_revalidation import NOW as TAP_NOW, ready, reserve


@pytest.fixture
def book(tmp_path):
    policy = cfg()
    policy.db_path = str(tmp_path / 'cash.db')
    conn = db.connect(policy.db_path)
    db.init_db(conn)
    b.set_remaining(conn, '2026-10', 200, 'budget', source='FIXTURE', now=NOW)
    yield policy, conn
    conn.close()


def confirm(conn, amount=200, now=NOW):
    return b.confirm_cash(conn, amount, 'cash-observation', source='EXPLICIT FIXTURE USER',
                          positions_complete=True, now=now)


def test_cash_observation_is_idempotent_and_not_a_deposit(book):
    _, conn = book
    confirm(conn)
    confirm(conn)
    assert b.status(conn, now=NOW)['confirmed_remaining_usd'] == 200
    assert b.status(conn, now=NOW)['confirmed_additional_contributions_usd'] == 0
    assert conn.execute("SELECT COUNT(*) FROM core_budget_events WHERE kind='CASH_OBSERVATION'").fetchone()[0] == 1
    with pytest.raises(ValueError):
        confirm(conn, 250)


def test_confirmed_purchase_rolls_cash_forward_once(book):
    policy, conn = book
    confirm(conn)
    later = NOW + timedelta(minutes=1)
    for _ in range(2):
        b.confirm_purchase(policy, conn, 'VTV', 25, 100, NOW.date().isoformat(), 'manual-fill',
                           provisional=True, strict_recommendation=False, now=later)
    assert b.cash_snapshot(conn, now=later)['cash_usd'] == 175
    assert b.status(conn, now=later)['confirmed_remaining_usd'] == 175
    assert conn.execute('SELECT COUNT(*) FROM transactions').fetchone()[0] == 0


def test_planning_contributions_do_not_create_broker_cash(book):
    _, conn = book
    confirm(conn)
    b.add_contribution(conn, 100, 'planning-only', source='FIXTURE', now=NOW)
    assert b.cash_snapshot(conn, now=NOW)['cash_usd'] == 200
    assert b.status(conn, now=NOW)['confirmed_remaining_usd'] == 300


def test_cash_observation_supersedes_old_purchase_corrections(book):
    policy, conn = book
    b.confirm_purchase(policy, conn, 'VTV', 20, 100, NOW.date().isoformat(), 'old',
                       provisional=True, now=NOW)
    confirm(conn, 180, now=NOW + timedelta(minutes=1))
    later = NOW + timedelta(minutes=2)
    b.confirm_purchase(policy, conn, 'VTV', 25, 100, NOW.date().isoformat(), 'correct-old',
                       correction_of='old', provisional=True, now=later)
    assert b.cash_snapshot(conn, now=later)['cash_usd'] == 180
    assert b.status(conn, now=later)['confirmed_remaining_usd'] == 175


def test_provisional_quantity_safety_bound_is_not_extra_nav(book):
    policy, conn = book
    b.confirm_purchase(policy, conn, 'VTV', 20, 100, NOW.date().isoformat(), 'old', provisional=True, now=NOW)
    confirm(conn, 180, now=NOW + timedelta(minutes=1))
    _, quotes = cards_and_quotes()
    for quote in quotes.values():
        quote['price_as_of'] = ci.stamp(NOW + timedelta(minutes=1))
    ledger = b.position_view(conn, conservative=True)
    snapshot = ci.account_snapshot_for(policy, conn, quotes, ledger, now=NOW + timedelta(minutes=1))
    assert snapshot['position_values_usd'] == pytest.approx(20)
    assert snapshot['risk_position_values_usd'] == pytest.approx(20 / .9)
    assert snapshot['nav_usd'] == pytest.approx(200)
    assert ci.account_basis(snapshot, 20 / .9, now=NOW + timedelta(minutes=1)) == 'USER_CONFIRMED_CORE_ACCOUNT'


def test_zero_confirmed_cash_cannot_be_replaced_by_planning_money(book):
    policy, conn = book
    b.confirm_purchase(policy, conn, 'VTV', 20, 100, NOW.date().isoformat(), 'old', provisional=True, now=NOW)
    confirm(conn, 0, now=NOW + timedelta(minutes=1))
    cards, quotes = cards_and_quotes()
    ledger = b.position_view(conn, conservative=True)
    snapshot = ci.account_snapshot_for(policy, conn, quotes, ledger, now=NOW + timedelta(minutes=1))
    assert snapshot['nav_usd'] == pytest.approx(20)
    result = ci.allocate(policy, cards, quotes, ledger, contribution_usd=180,
                         account_snapshot=snapshot, now=NOW + timedelta(minutes=1))
    assert all(r['proposed_tranche_usd'] == 0 for r in result['decisions'])


def test_negative_cash_fails_closed_instead_of_inventing_new_capital(book):
    policy, conn = book
    confirm(conn, 10)
    later = NOW + timedelta(minutes=1)
    b.confirm_purchase(policy, conn, 'VTV', 20, 100, NOW.date().isoformat(), 'manual', provisional=True, now=later)
    with pytest.raises(ValueError, match='cash rollforward is negative'):
        b.cash_snapshot(conn, now=later)


def test_cash_without_complete_position_confirmation_is_rejected(book):
    _, conn = book
    with pytest.raises(ValueError):
        b.confirm_cash(conn, 200, 'bad', source='FIXTURE', positions_complete=False, now=NOW)


def test_cash_observation_cutoff_and_expiry(book):
    _, conn = book
    assert b.cash_snapshot(conn, now=NOW) is None
    confirm(conn)
    assert b.cash_snapshot(conn, now=NOW - timedelta(seconds=1)) is None
    assert b.cash_snapshot(conn, now=NOW + timedelta(days=8)) is None


def test_account_includes_cash_once_without_claiming_broker_verification(book):
    policy, conn = book
    confirm(conn)
    cards, quotes = cards_and_quotes()
    ledger = {'SGOV': {'quantity': 10}}
    account = ci.account_snapshot_for(policy, conn, quotes, ledger, now=NOW)
    result = ci.allocate(policy, cards, quotes, ledger, contribution_usd=200,
                         account_snapshot=account, now=NOW, policy_mode='REGULAR')
    assert result['nav_usd'] == 1200
    assert result['known_positions_value_usd'] == 1000
    assert not result['broker_api_verified']
    assert result['allocation_basis'] == 'USER_CONFIRMED_CORE_ACCOUNT'
    assert row(result, 'SGOV')['current_actual_pct'] == pytest.approx(83.3333)
    for decision in result['decisions']:
        if decision['proposed_tranche_usd']:
            assert decision['modeled_post_purchase_pct'] == pytest.approx(decision['proposed_tranche_usd'] / 1200 * 100)


def test_unreported_budget_never_dilutes_factor_risk():
    cards, quotes = cards_and_quotes()
    result = ci.allocate(cfg(), cards, quotes, {'AVGO': {'quantity': 5}}, contribution_usd=1000, now=NOW)
    assert result['nav_usd'] is None
    assert result['modeled_positions_factor_upper_pct']['ai_compute_semiconductors'] == 100


def test_account_snapshot_rejects_unpriced_holdings_and_invented_nav(book):
    policy, conn = book
    confirm(conn)
    _, quotes = cards_and_quotes()
    quotes['AVGO']['price'] = None
    assert ci.account_snapshot_for(policy, conn, quotes, {'AVGO': {'quantity': 1}}, now=NOW) is None
    assert ci.account_basis({'cash_usd': 200, 'nav_usd': 5000, 'as_of': ci.stamp(NOW),
                             'basis': 'USER_CONFIRMED_CORE_ACCOUNT', 'positions_complete': True}, 1000, now=NOW) is None


def test_cash_does_not_override_real_factor_cap(book):
    policy, conn = book
    confirm(conn)
    cards, quotes = cards_and_quotes()
    cards['AVGO']['valuation']['attractive_max'] = 200
    ledger = {'AVGO': {'quantity': 5}}
    account = ci.account_snapshot_for(policy, conn, quotes, ledger, now=NOW)
    result = ci.allocate(policy, cards, quotes, ledger, contribution_usd=200,
                         account_snapshot=account, now=NOW)
    assert row(result, 'AVGO')['proposed_tranche_usd'] == 0


def test_confirmation_revalidation_uses_same_cash_account(ready):
    policy, conn, quotes = ready
    b.confirm_cash(conn, 200, 'cash', source='EXPLICIT FIXTURE USER', positions_complete=True,
                   now=TAP_NOW)
    reserve(ready)
    review = ci.revalidate_recommendations(policy, conn, quotes=quotes, now=TAP_NOW)['reviews'][0]
    assert review['valid']
    assert review['account_cash_usd'] == 200
    assert review['risk_nav_basis'] == 'USER_CONFIRMED_CORE_ACCOUNT'


def test_reference_classification_preserves_vea_weights_and_identity():
    inventory = {'as_of': '2026-09-30', 'holdings': [
        {'ticker': 'ASML', 'name': 'ASML Holding NV', 'weight_pct': 2.12},
        {'ticker': 'DUP', 'name': 'Different Issuer Ltd', 'weight_pct': 4},
        {'ticker': 'UNKNOWN', 'name': 'Unclassified Ltd', 'weight_pct': 93.88}]}
    reference = {'as_of': '2026-10-13', 'source_url': 'https://www.ishares.com/frozen.csv', 'holdings': [
        {'ticker': 'ASML', 'name': 'ASML HOLDING', 'weight_pct': 50, 'sector': 'Information Technology', 'location': 'Netherlands'},
        {'ticker': 'DUP', 'name': 'Other Issuer', 'sector': 'Financials', 'location': 'Canada'}]}
    enriched = research.enrich_holdings_classification(inventory, reference)
    assert enriched['holdings'][0]['weight_pct'] == 2.12
    assert enriched['classification_coverage_pct'] == 2.12
    assert 'sector' not in enriched['holdings'][1]
    profile = ci.factor_profile('VEA', {'fund_holdings': enriched}, now=NOW)
    assert profile['upper']['healthcare'] > .9  # Unmatched securities are not zero risk.


def test_ambiguous_reference_or_stale_classification_cannot_remove_uncertainty():
    inventory = {'as_of': '2026-10-01', 'holdings': [{'ticker': 'X', 'name': 'Issuer', 'weight_pct': 100}]}
    reference = {'as_of': '2026-10-01', 'source_url': 'https://www.ishares.com/frozen.csv', 'holdings': [
        {'ticker': 'X', 'name': 'Issuer', 'sector': 'Financials', 'location': 'Canada'},
        {'ticker': 'X', 'name': 'Issuer', 'sector': 'Health Care', 'location': 'Canada'}]}
    assert research.enrich_holdings_classification(inventory, reference)['classification_coverage_pct'] == 0
    inventory['holdings'][0].update(sector='Financials', location='Canada', classification_source=reference['source_url'],
                                    classification_as_of='2026-01-01')
    assert ci.factor_profile('VEA', {'fund_holdings': inventory}, now=NOW)['upper']['healthcare'] == 1


def test_cross_inventory_bound_uses_security_ids_not_proxy_weights():
    inventory = {'holdings': [{'sedol': 'AAAAAAA', 'weight_pct': 60}, {'sedol': 'BBBBBBB', 'weight_pct': 30},
                              {'sedol': 'UNKNOWN', 'weight_pct': 10}]}
    reference = {'as_of': '2026-10-13', 'source_url': 'https://www.ssga.com/fund', 'inventory_url': 'https://www.ssga.com/file.xlsx',
                 'sector_weights_pct': {'Health Care': 10, 'Financials': 90},
                 'holdings': [{'sedol': 'AAAAAAA', 'weight_pct': 30}, {'sedol': 'BBBBBBB', 'weight_pct': 70}]}
    bounds = research.cross_inventory_bounds(inventory, reference)
    # Worst-case label assignment: 10% unmatched + (10% health + 0.1 rounding) * 60/30.
    assert bounds['upper']['healthcare'] == pytest.approx(.302)
    assert bounds['upper']['healthcare'] > .1  # Never copy the other fund's allocation.
    split = {'holdings': [{'sedol': 'AAAAAAA', 'weight_pct': 30}, {'sedol': 'AAAAAAA', 'weight_pct': 30},
                          *inventory['holdings'][1:]]}
    assert research.cross_inventory_bounds(split, reference)['upper'] == bounds['upper']
    inventory['holdings'][0].update(sector='Financials', classification_as_of=reference['as_of'],
                                    classification_basis='MATCHED_TICKER_AND_LEGAL_NAME_NOT_FUND_PROXY')
    narrower = research.cross_inventory_bounds(inventory, reference)
    assert narrower['upper']['healthcare'] == pytest.approx(.1 + .101 * 30 / 70)


def test_stale_cross_inventory_bound_cannot_unlock_an_etf():
    record = {'fund_holdings': {'as_of': '2026-10-01', 'holdings': [{'name': 'Unknown', 'weight_pct': 100}],
                               'cross_inventory_bounds': {'as_of': '2026-01-01', 'source_url': 'https://www.ssga.com/fund',
                                  'inventory_url': 'https://www.ssga.com/file.xlsx', 'upper': {'healthcare': 0},
                                  'basis': 'SEDOL_MATCHED_FRACTIONAL_KNAPSACK_UPPER_BOUND; NOT_PROXY_FUND_ALLOCATION'}}}
    assert ci.factor_profile('VEA', record, now=NOW)['upper']['healthcare'] == 1


@pytest.mark.parametrize('label', ['-', 'unknown', 'unassigned'])
def test_unclassified_sector_labels_are_not_zero_risk(label):
    record = {'fund_holdings': {'as_of': '2026-10-01', 'holdings': [{'name': 'Unknown', 'sector': label, 'weight_pct': 100}]}}
    assert ci.factor_profile('VEA', record, now=NOW)['upper']['healthcare'] == 1


def test_primary_railroad_classification_does_not_turn_aerospace_into_zero_defense():
    date = '2026-10-01'
    record = {'fund_official_profile': {'official_allocations': {'sectors': {
        'as_of': date, 'basis': 'OFFICIAL_ISSUER_AGGREGATE', 'weights_pct': {'Industrials': 20, 'Financials': 80}}}},
        'fund_holdings': {'as_of': date, 'holdings': [
            {'ticker': 'RAIL', 'name': 'Railroad', 'sector': 'Industrials', 'location': 'United States', 'weight_pct': 5,
             'primary_industry': {'ticker': 'RAIL', 'cik': '123', 'sic': '4011', 'as_of': date,
                'source_url': 'https://data.sec.gov/submissions/CIK0000000123.json',
                'basis': 'SEC_PRIMARY_INDUSTRY_CLASSIFICATION_NOT_GOVERNMENT_REVENUE'}},
            {'ticker': 'AIR', 'name': 'Aircraft', 'sector': 'Industrials', 'location': 'United States', 'weight_pct': 15,
             'primary_industry': {'ticker': 'AIR', 'cik': '456', 'sic': '3720', 'as_of': date,
                'source_url': 'https://data.sec.gov/submissions/CIK0000000456.json',
                'basis': 'SEC_PRIMARY_INDUSTRY_CLASSIFICATION_NOT_GOVERNMENT_REVENUE'}},
            {'ticker': 'BANK', 'name': 'Bank', 'sector': 'Financials', 'location': 'United States', 'weight_pct': 80}]}}
    profile = ci.factor_profile('VTV', record, now=NOW)
    assert profile['upper']['defense'] == pytest.approx(.15)
    assert profile['non_defense_primary_industrial_weight_pct'] == 5
    record['fund_official_profile']['official_allocations']['sectors']['as_of'] = '2026-09-01'
    assert ci.factor_profile('VTV', record, now=NOW)['upper']['defense'] == pytest.approx(.2)


def test_risk_headroom_resizes_instead_of_rejecting_a_safe_smaller_tranche():
    policy = cfg()
    cards, quotes = cards_and_quotes()
    for ticker, card in cards.items():
        if ticker not in {'SGOV', 'AVGO'}:
            card['thesis']['state'] = 'THESIS_WATCH'
    quotes['AVGO']['price'] = 50
    # Existing 24% AI exposure, 1,000 total NAV, so only USD10 of AI headroom.
    ledger = {'TSM': {'quantity': 2.4}, 'SGOV': {'quantity': 5.6}}
    snapshot = {'basis': 'USER_CONFIRMED_CORE_ACCOUNT', 'positions_complete': True,
                'as_of': ci.stamp(NOW), 'cash_usd': 200, 'nav_usd': 1000}
    result = ci.allocate(policy, cards, quotes, ledger, contribution_usd=200, account_snapshot=snapshot, now=NOW)
    decision = row(result, 'AVGO')
    assert decision['proposed_tranche_usd'] == 10
    assert decision['factor_exposure']['after']['ai_compute_semiconductors'] <= 25
    assert decision['risk_bounded_tranche']['requested_usd'] > 10


def annual_history():
    return [{'period_kind': 'annual', 'period_start': f'{year-1}-09-01', 'period_end': f'{year}-08-31',
             'filed_at': f'{year}-10-01', 'revenue': 100, 'net_income': income, 'fingerprint': str(year)}
            for year, income in zip(range(2022, 2027), [20, -30, 5, 25, 80])]


def test_mid_cycle_proxy_includes_loss_year_and_does_not_annualize_peak(monkeypatch):
    history = annual_history()
    monkeypatch.setattr(db, 'company_facts_history', lambda *a, **k: history)
    record = {'company_facts': {'period_kind': 'annual', 'period_end': '2026-08-31',
                                'revenue': 200, 'shares_outstanding': 10}}
    evidence = ci.mid_cycle_metric_evidence(None, 'MU', record, now=NOW)[0]
    assert evidence['value'] == 4  # 20% median margin, not peak 80% or Q4 times four.
    assert evidence['estimate_type'] == 'INTERNAL_SCENARIO'
    assert len(evidence['metadata']['canonical_fact']['inputs']) == 5
    assert ci.validate_model_facts({'method': 'MID_CYCLE_EARNINGS', 'metric_per_share': 4,
                                    'evidence_ids': [evidence['evidence_id']]}, [evidence], ticker='MU') is None


@pytest.mark.parametrize('problem', ['future', 'missing_year', 'quarter', 'invalid_shares'])
def test_mid_cycle_missing_critical_basis_stays_unavailable(monkeypatch, problem):
    history = annual_history()
    record = {'company_facts': {'period_kind': 'annual', 'period_end': '2026-08-31', 'revenue': 200, 'shares_outstanding': 10}}
    if problem == 'future':
        history[-1]['filed_at'] = '2027-01-01'
    elif problem == 'missing_year':
        history.pop(1)
    elif problem == 'quarter':
        record['company_facts']['period_kind'] = 'quarter'
    else:
        record['company_facts']['shares_outstanding'] = 0
    monkeypatch.setattr(db, 'company_facts_history', lambda *a, **k: history)
    assert ci.mid_cycle_metric_evidence(None, 'MU', record, now=NOW) == []
