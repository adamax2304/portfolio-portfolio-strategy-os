import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.config import Config
from services import core_budget as b, core_telegram as controls, db, telegram_bot

NOW = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)


class CallbackClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)


@pytest.fixture
def book(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "datetime", CallbackClock)
    monkeypatch.setattr(telegram_bot, "datetime", CallbackClock)
    cfg = Config(load_env=False); cfg.db_path = str(tmp_path / "click.db"); cfg.allowed_chat_id = 123
    c = db.connect(cfg.db_path); db.init_db(c)
    b.set_remaining(c, "2026-10", 200, "TEST-open", source="TEST", now=NOW)
    controls.ensure_schema(c)
    b.reserve(c, "abc123", {"ticker": "ETN", "action": "SMALL ADD", "proposed_tranche_usd": 25,
                            "price": 100, "blocking_data_gaps": []}, now=NOW)
    c.execute("INSERT INTO core_telegram_messages VALUES('abc123',123,77,?)", (b.stamp(NOW),)); c.commit()
    # These are accounting/transport unit cases. Full current-card admission is
    # exercised separately by test_core_recommendation_revalidation.
    from services import core_intelligence as ci
    monkeypatch.setattr(ci, 'prepare_recommendation_confirmation',
                        lambda cfg, conn, identity, **kwargs: ci.recommendation_state_hash(cfg, conn))
    yield cfg, c
    c.close()


def test_one_tap_200_to_175_is_provisional_not_broker_quantity(book):
    cfg, c = book
    result = b.one_click_purchase(cfg, c, "abc123", now=NOW)
    assert result['provisional'] and result['price_status'] == 'REFERENCE_ESTIMATE'
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 175
    assert c.execute("SELECT COUNT(*) FROM core_ig_qs_ledger").fetchone()[0] == 0
    assert b.position_view(c)['ETN']['quantity'] == .25
    assert b.position_view(c)['ETN']['quantity_status'] == 'INCLUDES_USER_CONFIRMED_REFERENCE_ESTIMATES'
    assert c.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0


def test_repeat_after_restart_and_next_day_cannot_spend_twice(book):
    cfg, c = book
    b.one_click_purchase(cfg, c, 'abc123', now=NOW)
    other = db.connect(cfg.db_path)
    assert b.one_click_purchase(cfg, other, 'abc123', now=NOW + timedelta(days=1))['duplicate']
    assert b.status(other, now=NOW)['confirmed_remaining_usd'] == 175
    other.close()


def test_same_fill_button_and_text_are_one_purchase(book):
    cfg, c = book
    b.one_click_purchase(cfg, c, 'abc123', now=NOW)
    assert b.confirm_purchase(cfg, c, 'ETN', 25, 100, '2026-10-15', 'another-message',
                              recommendation_id='abc123', now=NOW)['duplicate']
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 175


def test_concurrent_double_tap_is_atomic(book):
    cfg, c = book
    def tap(_):
        other = db.connect(cfg.db_path)
        try:
            return b.one_click_purchase(cfg, other, 'abc123', now=NOW)
        finally:
            other.close()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(tap, range(2)))
    assert sum(not r['duplicate'] for r in results) == 1
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 175


def test_provisional_correction_moves_actual_delta_only_and_preserves_history(book):
    cfg, c = book
    c.execute("INSERT INTO core_ig_qs_ledger VALUES('ETN',2,80,'BROKER_OBSERVATION',?)", (b.stamp(NOW),)); c.commit()
    buy = b.one_click_purchase(cfg, c, 'abc123', now=NOW)
    before = c.execute("SELECT source_json FROM core_budget_purchases WHERE id=?", (buy['purchase_id'],)).fetchone()[0]
    assert c.execute("SELECT quantity FROM core_ig_qs_ledger").fetchone()[0] == 2
    assert b.position_view(c)['ETN']['quantity'] == 2.25
    fixed = b.confirm_purchase(cfg, c, 'ETN', 25, 125, '2026-10-15', 'correction', correction_of=buy['purchase_id'], now=NOW)
    assert fixed['confirmed_ledger_quantity_delta'] == .2
    assert b.position_view(c)['ETN']['quantity'] == pytest.approx(2.2)
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 175
    assert c.execute("SELECT source_json FROM core_budget_purchases WHERE id=?", (buy['purchase_id'],)).fetchone()[0] == before


@pytest.mark.parametrize('state', ['CANCELLED', 'EXPIRED'])
def test_stale_or_canceled_button_never_creates_purchase(book, state):
    cfg, c = book
    if state == 'CANCELLED':
        b.cancel(c, 'abc123', now=NOW)
        later = NOW
    else:
        later = NOW + timedelta(hours=49)
    with pytest.raises(ValueError):
        b.one_click_purchase(cfg, c, 'abc123', now=later)
    assert b.status(c, now=later)['confirmed_remaining_usd'] == 200


def test_cancel_after_purchase_is_not_a_sale(book):
    cfg, c = book
    b.one_click_purchase(cfg, c, 'abc123', now=NOW)
    b.cancel(c, 'abc123', now=NOW)
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 175
    assert b.position_view(c)['ETN']['quantity'] == .25


def test_partial_write_rolls_back_button_purchase(book):
    cfg, c = book
    c.execute("CREATE TRIGGER fail BEFORE INSERT ON core_budget_events WHEN NEW.kind='PURCHASE' BEGIN SELECT RAISE(ABORT,'TEST failure'); END"); c.commit()
    with pytest.raises(Exception):
        b.one_click_purchase(cfg, c, 'abc123', now=NOW)
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 200
    assert not c.execute("SELECT COUNT(*) FROM core_budget_purchases").fetchone()[0]


def callback(cfg, data='core:buy:abc123', user=123, message=77):
    query = SimpleNamespace(data=data, answer=AsyncMock(), edit_message_text=AsyncMock(),
        message=SimpleNamespace(message_id=message, reply_text=AsyncMock(return_value=SimpleNamespace(message_id=88))))
    update = SimpleNamespace(callback_query=query, effective_chat=SimpleNamespace(id=123), effective_user=SimpleNamespace(id=user))
    context = SimpleNamespace(application=SimpleNamespace(bot_data={'cfg': cfg}), bot=None)
    return update, context, query


def test_authenticated_callback_full_flow_and_correction_prompt(book, monkeypatch):
    cfg, c = book
    monkeypatch.setattr(telegram_bot, '_core_confirmation_refresh', lambda cfg: {'status':'TEST'})
    update, context, query = callback(cfg)
    asyncio.run(telegram_bot.core_inline_callback(update, context))
    assert 'ПОКУПКА ЗАПИСАНА' in query.edit_message_text.call_args.args[0]
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 175
    update, context, query = callback(cfg, 'core:correct:abc123')
    asyncio.run(telegram_bot.core_inline_callback(update, context))
    assert c.execute("SELECT COUNT(*) FROM core_telegram_corrections").fetchone()[0] == 1


@pytest.mark.parametrize('user,message', [(999,77),(123,999)])
def test_unauthorized_user_or_unbound_message_is_blocked(book, user, message):
    cfg, c = book
    update, context, _ = callback(cfg, user=user, message=message)
    asyncio.run(telegram_bot.core_inline_callback(update, context))
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 200


def test_test_callback_has_no_accounting_effect(book):
    cfg, c = book
    c.execute("INSERT INTO core_telegram_callback_tests VALUES('test1',123,77,?,NULL,NULL)", (b.stamp(NOW + timedelta(days=1)),)); c.commit()
    update, context, _ = callback(cfg, 'core:test:test1')
    asyncio.run(telegram_bot.core_inline_callback(update, context))
    assert c.execute("SELECT received_at FROM core_telegram_callback_tests").fetchone()[0]
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 200


def test_network_failure_after_commit_does_not_repeat_spending(book, monkeypatch):
    cfg, c = book
    monkeypatch.setattr(telegram_bot, '_core_confirmation_refresh', lambda cfg: {'status':'TEST'})
    update, context, query = callback(cfg)
    query.edit_message_text.side_effect = RuntimeError('TEST network failure')
    asyncio.run(telegram_bot.core_inline_callback(update, context))
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 175
    update, context, _ = callback(cfg)
    asyncio.run(telegram_bot.core_inline_callback(update, context))
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 175


def test_amount_correction_cannot_overdraw_budget(book):
    cfg, c = book
    purchase = b.one_click_purchase(cfg, c, 'abc123', now=NOW)
    with pytest.raises(ValueError, match='budget'):
        b.confirm_purchase(cfg, c, 'ETN', 201, 100, '2026-10-15', 'bad-correction', correction_of=purchase['purchase_id'], now=NOW)
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 175


def test_two_jointly_budgeted_recommendations_can_both_be_confirmed(book):
    cfg, c = book
    row = json.loads(c.execute("SELECT decision_json FROM core_budget_recommendations WHERE id='abc123'").fetchone()[0])
    b.reserve(c, 'second', row, now=NOW)
    b.one_click_purchase(cfg, c, 'abc123', now=NOW)
    assert b.status(c, now=NOW)['pending_recommendations_usd'] == 25
    b.one_click_purchase(cfg, c, 'second', now=NOW)
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 150


def test_transport_timeout_is_explicitly_ambiguous_not_a_safe_retry(book, monkeypatch):
    import requests
    cfg, c = book
    monkeypatch.setattr(controls.requests, 'post', lambda *a, **k: (_ for _ in ()).throw(requests.ReadTimeout('TEST')))
    with pytest.raises(controls.AmbiguousDelivery):
        controls.send(cfg, c, 'TEST', 'abc123')
    assert b.status(c, now=NOW)['confirmed_remaining_usd'] == 200
