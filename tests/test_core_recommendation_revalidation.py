"""Production-shaped card -> recommendation -> tap tests, isolated SQLite only."""
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.config import Config
from services import core_budget as b, core_intelligence as ci, core_ig_qs, core_telegram, db
from services.prices import PriceProvider

NOW = datetime(2026, 10, 15, 9, tzinfo=timezone.utc)


@pytest.fixture
def ready(tmp_path, monkeypatch):
    cfg = Config(load_env=False)
    cfg.db_path = str(tmp_path / 'admission.db')
    c = db.connect(cfg.db_path)
    db.init_db(c)
    ci.ensure_schema(c)
    b.set_remaining(c, '2026-10', 200, 'TEST-budget', source='ISOLATED FIXTURE', now=NOW)
    c.execute("INSERT INTO core_ig_qs_ledger VALUES('SGOV',10,100,'ISOLATED FIXTURE',?)", (ci.stamp(NOW),))
    db.save_global_market_risk_snapshot(c, {'created_at': ci.stamp(NOW), 'policy': {'core_dca_multiplier': 1}})
    model = ci.valuation_model({
        'method': 'EPS', 'metric_per_share': 5, 'metric_definition': 'FIXTURE normalized annual EPS',
        'metric_period': 'NORMALIZED_ANNUAL', 'metric_as_of': '2026-08-01', 'currency': 'USD',
        'security_basis': 'fixture ordinary share', 'reference_price': 75, 'reference_as_of': ci.stamp(NOW),
        'horizon_years': 3, 'growth_bear_pct': 0, 'growth_base_pct': 10, 'growth_bull_pct': 15,
        'multiple_bear': 10, 'multiple_base': 15, 'multiple_bull': 20,
        'distribution_per_share_annual': 0, 'annual_dilution_pct': 0, 'hurdle_return_pct': 8,
        'assumptions': ['FIXTURE ONLY, not consensus'], 'evidence_ids': ['FIXTURE'], 'input_status': 'VERIFIED',
    }, evidence_ids=['FIXTURE'], now=NOW)
    quotes = {}
    for ticker in core_ig_qs.validate(cfg):
        record = ci.attach_material_evidence(c, ticker, {
            'fund_official_profile': {'official_allocations': {'sectors': {
                'basis': 'OFFICIAL_ISSUER_AGGREGATE', 'as_of': '2026-10-14',
                'weights_pct': {'Financials': 100}}}}} if ticker == 'VTV' else {}, now=NOW)
        card = {'ticker': ticker, 'research_record': record, 'material_fingerprint': ci.material_fingerprint(record),
                'critical_gaps': [], 'financial_status': 'VERIFIED', 'confidence': 85, 'revisions': 'STABLE',
                'thesis': {'state': 'THESIS_INTACT', 'driver': 'ISOLATED fixture'}, 'valuation': model,
                'last_valuation_refresh': '2026-10-01', 'source_as_of': '2026-08-01', 'evidence_ids': ['FIXTURE'],
                'factor_profile': ci.factor_profile(ticker, record, now=NOW)}
        c.execute('INSERT INTO core_investment_cards(ticker,created_at,policy_version,material_fingerprint,fingerprint,review_level,card_json) VALUES(?,?,?,?,?,?,?)',
                  (ticker, '2026-10-01T00:00:00+00:00', ci.POLICY_VERSION, card['material_fingerprint'], ticker,
                   'VALUATION_UPDATE', json.dumps(card)))
        quotes[ticker] = {'ticker': ticker, 'price': 100 if ticker == 'SGOV' else 75,
                          'price_as_of': ci.stamp(NOW), 'source': 'ISOLATED_FIXTURE', 'ok': True,
                          'avg_dollar_volume': 100_000_000}
    c.commit()
    monkeypatch.setattr(PriceProvider, 'get_quotes', lambda *args, **kwargs: quotes)
    yield cfg, c, quotes
    c.close()


def reserve(ready, identity='one', ticker='ETN', amount=20):
    cfg, c, quotes = ready
    card = ci.latest_cards(c)[ticker]
    d = {'ticker': ticker, 'action': 'SMALL ADD', 'price': quotes[ticker]['price'],
         'price_as_of': ci.stamp(NOW), 'proposed_tranche_usd': amount, 'blocking_data_gaps': [],
         'policy_version': ci.POLICY_VERSION, 'accumulation_policy_version': ci.ACCUMULATION_POLICY_VERSION,
         'valuation_state': ci.price_zone(card, quotes[ticker], now=NOW)[0],
         'material_fingerprint': card['material_fingerprint'],
         'valuation_fingerprint': ci.digest(card['valuation']['inputs'])}
    b.reserve(c, identity, d, now=NOW)


def change_card(c, ticker, field, value):
    row = c.execute('SELECT id,card_json FROM core_investment_cards WHERE ticker=? ORDER BY id DESC', (ticker,)).fetchone()
    card = json.loads(row['card_json'])
    card[field] = value
    c.execute('UPDATE core_investment_cards SET card_json=? WHERE id=?', (json.dumps(card), row['id']))
    c.commit()


def test_current_fair_card_to_purchase_and_restart_idempotency(ready):
    cfg, c, _ = ready
    reserve(ready)
    assert ci.revalidate_recommendations(cfg, c, now=NOW)['reviews'][0]['valid']
    result = b.one_click_purchase(cfg, c, 'one', now=NOW)
    assert result['provisional'] and b.status(c, now=NOW)['confirmed_remaining_usd'] == 180
    reopened = db.connect(cfg.db_path)
    assert b.one_click_purchase(cfg, reopened, 'one', now=NOW)['duplicate']
    assert b.position_view(reopened)['ETN']['quantity'] == pytest.approx(20 / 75)
    assert reopened.execute('SELECT COUNT(*) FROM transactions').fetchone()[0] == 0
    reopened.close()


@pytest.mark.parametrize('change', ['policy', 'broken_thesis', 'expensive', 'critical_gap', 'financial', 'expiry', 'material'])
def test_stale_recommendation_revoked_before_spending(ready, change):
    cfg, c, quotes = ready
    reserve(ready)
    now = NOW
    if change == 'policy':
        row = json.loads(c.execute("SELECT decision_json FROM core_budget_recommendations WHERE id='one'").fetchone()[0])
        row['accumulation_policy_version'] = 'OLD'
        c.execute("UPDATE core_budget_recommendations SET decision_json=? WHERE id='one'", (json.dumps(row),)); c.commit()
    elif change == 'broken_thesis':
        change_card(c, 'ETN', 'thesis', {'state': 'THESIS_BROKEN'})
    elif change == 'expensive':
        quotes['ETN']['price'] = 500
    elif change == 'critical_gap':
        change_card(c, 'ETN', 'critical_gaps', ['post acquisition capital structure unknown'])
    elif change == 'financial':
        change_card(c, 'ETN', 'financial_status', 'HARD_BLOCK')
    elif change == 'expiry':
        now += timedelta(hours=49)
    else:
        ci.save_primary(c, {'ticker': 'ETN', 'document_sha256': 'new', 'reconciliation_version': 'TEST',
                           'period_end': '2026-06-30', 'facts': [{'metric': 'cash', 'value': 1, 'unit': 'USD'}]})
    with pytest.raises(ValueError):
        b.one_click_purchase(cfg, c, 'one', now=now)
    # Expiry is rejected before the quote path; periodic maintenance persists it.
    ci.revalidate_recommendations(cfg, c, quotes=quotes, now=now)
    assert c.execute("SELECT status FROM core_budget_recommendations WHERE id='one'").fetchone()[0] in {'REVOKED', 'EXPIRED'}
    assert b.status(c, now=now)['confirmed_remaining_usd'] == 200
    assert b.status(c, now=now)['pending_recommendations_usd'] == 0


def test_optional_consensus_gap_does_not_revoke_valid_purchase(ready):
    cfg, c, _ = ready
    reserve(ready)
    change_card(c, 'ETN', 'critical_gaps', ['numerical analyst consensus unavailable'])
    assert ci.revalidate_recommendations(cfg, c, now=NOW)['reviews'][0]['valid']


def test_changed_valuation_zone_supersedes_old_message_even_if_still_buyable(ready):
    cfg, c, quotes = ready
    reserve(ready)
    quotes['ETN']['price'] = 40
    review = ci.revalidate_recommendations(cfg, c, now=NOW)['reviews'][0]
    assert not review['valid'] and 'valuation_zone_changed' in review['reasons']


def test_holding_change_risk_check_keeps_safe_reservation(ready):
    cfg, c, _ = ready
    reserve(ready, ticker='AVGO')
    reserve(ready, identity='safe', ticker='VTV')
    c.execute("INSERT INTO core_ig_qs_ledger VALUES('AVGO',5,75,'TEST',?)", (ci.stamp(NOW),)); c.commit()
    rows = {r['recommendation_id']: r for r in ci.revalidate_recommendations(cfg, c, now=NOW)['reviews']}
    assert not rows['one']['valid'] and rows['safe']['valid']


def test_concurrent_evidence_change_between_validation_and_atomic_commit(ready, monkeypatch):
    cfg, c, _ = ready
    reserve(ready)
    real_prepare = ci.prepare_recommendation_confirmation
    def changed(*args, **kwargs):
        token = real_prepare(*args, **kwargs)
        c.execute("INSERT INTO core_ig_qs_ledger VALUES('AVGO',5,75,'TEST',?)", (ci.stamp(NOW),)); c.commit()
        return token
    monkeypatch.setattr(ci, 'prepare_recommendation_confirmation', changed)
    with pytest.raises(ValueError, match='changed during confirmation'):
        b.one_click_purchase(cfg, c, 'one', now=NOW)
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 200


def test_revocation_delivery_bypasses_cooldown_and_retries_edit_idempotently(ready, monkeypatch):
    cfg, c, _ = ready
    core_telegram.ensure_schema(c)
    reserve(ready)
    c.execute("INSERT INTO core_telegram_messages VALUES('one',123,77,?)", (ci.stamp(NOW),)); c.commit()
    b.cancel(c, 'one', reason='factor_cap:corrected', revoked=True, now=NOW)
    posts = []
    def post(url, **kwargs):
        posts.append((url, kwargs['json']))
        return SimpleNamespace(ok=True, json=lambda: {'ok': True})
    monkeypatch.setattr(core_telegram.requests, 'post', post)
    assert core_telegram.flush_invalidations(cfg, c, now=NOW)['sent'] == 1
    assert posts[0][0].endswith('/editMessageText')
    assert posts[0][1]['reply_markup'] == {'inline_keyboard': []}
    assert core_telegram.flush_invalidations(cfg, c, now=NOW)['sent'] == 0
    assert len(posts) == 1


def test_provider_timeout_cannot_create_a_purchase(ready, monkeypatch):
    cfg, c, _ = ready
    reserve(ready)
    monkeypatch.setattr(PriceProvider, 'get_quotes', lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(ValueError):
        b.one_click_purchase(cfg, c, 'one', now=NOW)
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 200


@pytest.mark.parametrize('mode', ['live', 'explicit_cutoff', 'genuinely_future'])
def test_live_revalidation_uses_retrieval_completion_without_relaxing_asof(ready, monkeypatch, mode):
    cfg, c, quotes = ready
    reserve(ready)

    class RetrievalClock(datetime):
        point = NOW

        @classmethod
        def now(cls, tz=None):
            return cls.point if tz else cls.point.replace(tzinfo=None)

    def fetch(*args, **kwargs):
        quotes['SGOV']['price_as_of'] = ci.stamp(
            NOW + timedelta(seconds=30 if mode == 'genuinely_future' else 10))
        RetrievalClock.point = NOW + timedelta(seconds=20)
        return quotes

    monkeypatch.setattr(ci, 'datetime', RetrievalClock)
    result = ci.revalidate_recommendations(
        cfg, c, provider=SimpleNamespace(get_quotes=fetch),
        now=NOW if mode == 'explicit_cutoff' else None)
    review = result['reviews'][0]
    assert review['valid'] is (mode == 'live')
    if mode != 'live':
        assert 'unpriced_or_stale_held_position:SGOV' in review['reasons']
    assert review['checked_at'] == ci.stamp(
        NOW if mode == 'explicit_cutoff' else NOW + timedelta(seconds=20))
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 200
    assert c.execute('SELECT COUNT(*) FROM core_budget_purchases').fetchone()[0] == 0


def test_revoked_original_avgo_id_cannot_be_resurrected(ready):
    cfg, c, _ = ready
    identity = 'f1e8e4aaa9e01e82'
    reserve(ready, identity=identity, ticker='AVGO')
    b.cancel(c, identity, revoked=True, reason='UNVERIFIED_PLANNING_BUDGET_MUST_NOT_DILUTE_FACTOR_RISK', now=NOW)
    with pytest.raises(ValueError):
        b.one_click_purchase(cfg, c, identity, now=NOW)
    assert not c.execute('SELECT COUNT(*) FROM core_budget_purchases').fetchone()[0]


def test_periodic_expiry_releases_reservation_and_removes_buttons(ready, monkeypatch):
    from services import telegram_bot
    cfg, c, _ = ready
    core_telegram.ensure_schema(c)
    reserve(ready)
    c.execute("UPDATE core_budget_recommendations SET expires_at='2026-10-14T00:00:00+00:00'")
    c.execute("INSERT INTO core_telegram_messages VALUES('one',123,77,?)", (ci.stamp(NOW),)); c.commit()
    monkeypatch.setattr(core_telegram.requests, 'post', lambda *a, **k: SimpleNamespace(ok=True, json=lambda: {'ok': True}))
    state = telegram_bot._core_recommendation_maintenance(cfg, None)
    assert state
    assert c.execute("SELECT status FROM core_budget_recommendations WHERE id='one'").fetchone()[0] == 'EXPIRED'
    assert b.status(c, now=NOW)['uncommitted_usd'] == 200
    assert c.execute('SELECT status FROM core_telegram_invalidations').fetchone()[0] == 'SENT'
    assert c.execute("SELECT status FROM core_intelligence_runs WHERE job_name='core_recommendation_maintenance'").fetchone()[0] == 'SUCCESS_WITH_CHANGES'


@pytest.mark.parametrize('action', ['cancel', 'confirm'])
def test_user_action_does_not_immediately_reissue_the_same_opportunity(ready, action):
    cfg, c, quotes = ready
    cfg.telegram_token, cfg.allowed_chat_id = 'TEST', 123
    cards = ci.latest_cards(c)
    result = ci.allocate(cfg, cards, quotes, b.position_view(c), contribution_usd=200, now=NOW)
    selected = next(r for r in result['decisions'] if r['proposed_tranche_usd'])
    result['decisions'] = [selected]
    assert ci.notify_changes(cfg, c, result, sender=lambda message: True, now=NOW)['sent'] == 1
    rec = c.execute("SELECT * FROM core_budget_recommendations WHERE status='PENDING'").fetchone()
    if action == 'cancel':
        b.cancel(c, rec['id'], now=NOW)
    else:
        b.confirm_purchase(cfg, c, rec['ticker'], rec['amount_cents'] / 100, selected['price'],
                           '2026-10-15', 'TEST-confirm', recommendation_id=rec['id'], now=NOW)
    assert ci.notify_changes(cfg, c, result, sender=lambda message: True, now=NOW + timedelta(minutes=1))['sent'] == 0
