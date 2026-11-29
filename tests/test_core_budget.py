import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.config import Config
from services import core_budget as budget, core_ig_qs, db, telegram_bot

NOW = datetime(2026, 10, 14, 18, tzinfo=timezone.utc)


@pytest.fixture
def book(tmp_path):
    cfg = Config(load_env=False)
    cfg.db_path = str(tmp_path / "budget.db")
    cfg.allowed_chat_id = 1234
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    budget.set_remaining(conn, "2026-10", 200, "opening", source="TEST user confirmation", now=NOW)
    yield cfg, conn
    conn.close()


def proposal(amount=25):
    return {"ticker": "ETN", "action": "ACCUMULATE", "proposed_tranche_usd": amount,
            "blocking_data_gaps": [], "why_now": "TEST verified fixture, not a current opportunity"}


def buy(cfg, conn, op="confirmation", **kwargs):
    return budget.confirm_purchase(cfg, conn, "ETN", 25, 100, "2026-10-14", op, now=NOW, **kwargs)


def test_complete_200_to_175_idempotent_workflow(book):
    cfg, c = book
    assert budget.reserve(c, "test-rec", proposal(), now=NOW)
    state = budget.status(c, now=NOW)
    assert state["confirmed_remaining_usd"] == 200
    assert state["uncommitted_usd"] == 175
    assert c.execute("SELECT COUNT(*) FROM core_ig_qs_manual_fills").fetchone()[0] == 0
    result = buy(cfg, c, recommendation_id="test-rec")
    assert result["monthly_budget"]["confirmed_remaining_usd"] == 175
    assert c.execute("SELECT quantity FROM core_ig_qs_ledger WHERE ticker='ETN'").fetchone()[0] == .25
    assert buy(cfg, c, recommendation_id="test-rec")["duplicate"]
    assert buy(cfg, c, op="second-telegram-message", recommendation_id="test-rec")["duplicate"]
    assert budget.status(c, now=NOW)["confirmed_remaining_usd"] == 175
    assert c.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
    assert core_ig_qs.monthly_budget_status(cfg, c, now=NOW)["remaining_usd"] == 175


def test_same_opening_instruction_is_not_an_additional_deposit(book):
    _, c = book
    budget.set_remaining(c, "2026-10", 200, "opening", source="same instruction", now=NOW)
    assert budget.status(c, now=NOW)["confirmed_remaining_usd"] == 200
    assert budget.status(c, now=NOW)["confirmed_additional_contributions_usd"] == 0


def test_multiple_recommendations_cannot_reserve_same_capital(book):
    _, c = book
    assert budget.reserve(c, "one", proposal(150), now=NOW)
    assert not budget.reserve(c, "two", proposal(150), now=NOW)
    assert budget.status(c, now=NOW)["uncommitted_usd"] == 50


def test_cancel_and_expiry_release_without_spending(book):
    _, c = book
    budget.reserve(c, "cancel", proposal(), now=NOW)
    budget.cancel(c, "cancel", now=NOW)
    assert budget.status(c, now=NOW)["uncommitted_usd"] == 200
    budget.reserve(c, "expire", proposal(), now=NOW)
    assert budget.status(c, now=NOW + timedelta(hours=49))["uncommitted_usd"] == 200
    assert budget.status(c, now=NOW + timedelta(hours=49))["confirmed_remaining_usd"] == 200


def test_next_month_requires_explicit_confirmation(book):
    cfg, c = book
    november = datetime(2026, 11, 1, 10, tzinfo=timezone.utc)
    result = core_ig_qs.monthly_budget_status(cfg, c, now=november)
    assert result["status"] == "NEEDS_USER_CONFIRMATION"
    assert result["remaining_usd"] == 0
    assert budget.status(c, now=NOW)["confirmed_remaining_usd"] == 200


def test_month_end_asks_once_without_rollover_or_reset(book):
    _, c = book
    october_end = datetime(2026, 10, 31, 17, tzinfo=timezone.utc)
    assert budget.queue_month_end_notice(c, now=october_end)
    assert not budget.queue_month_end_notice(c, now=october_end)
    assert budget.status(c, now=NOW)["confirmed_remaining_usd"] == 200
    assert c.execute("SELECT COUNT(*) FROM core_intelligence_notifications WHERE ticker='__BUDGET__'").fetchone()[0] == 1


def test_budget_survives_close_reopen_and_correction_is_idempotent(book):
    cfg, c = book
    buy(cfg, c)
    other = db.connect(cfg.db_path)
    try:
        assert budget.status(other, now=NOW)["confirmed_remaining_usd"] == 175
        for _ in range(2):
            budget.confirm_purchase(cfg, other, "ETN", 20, 100, "2026-10-14", "correction",
                                    correction_of="confirmation", now=NOW)
        assert budget.status(other, now=NOW)["confirmed_remaining_usd"] == 180
    finally:
        other.close()


def test_additional_contribution_and_fee_accounting(book):
    cfg, c = book
    budget.add_contribution(c, 50, "added", source="TEST", now=NOW)
    budget.add_contribution(c, 50, "added", source="TEST", now=NOW)
    assert buy(cfg, c, fees=.5)["monthly_budget"]["confirmed_remaining_usd"] == 224.5
    assert budget.status(c, now=NOW)["confirmed_additional_contributions_usd"] == 50


def test_correction_appends_and_reconciles_without_rewriting_original(book):
    cfg, c = book
    buy(cfg, c)
    before = c.execute("SELECT result_json FROM core_ig_qs_manual_fills WHERE source_id='confirmation'").fetchone()[0]
    result = budget.confirm_purchase(cfg, c, "ETN", 20, 100, "2026-10-14", "corrected",
                                     correction_of="confirmation", now=NOW)
    assert result["monthly_budget"]["confirmed_remaining_usd"] == 180
    assert c.execute("SELECT quantity FROM core_ig_qs_ledger WHERE ticker='ETN'").fetchone()[0] == pytest.approx(.2)
    assert c.execute("SELECT result_json FROM core_ig_qs_manual_fills WHERE source_id='confirmation'").fetchone()[0] == before
    assert c.execute("SELECT COUNT(*) FROM core_budget_purchases").fetchone()[0] == 2


def test_atomic_failure_leaves_position_and_budget_unchanged(book):
    cfg, c = book
    c.execute("CREATE TRIGGER fail_budget BEFORE INSERT ON core_budget_events WHEN NEW.kind='PURCHASE' "
              "BEGIN SELECT RAISE(ABORT,'TEST interrupted write'); END")
    c.commit()
    with pytest.raises(Exception, match="interrupted"):
        buy(cfg, c)
    assert budget.status(c, now=NOW)["confirmed_remaining_usd"] == 200
    assert c.execute("SELECT COUNT(*) FROM core_ig_qs_ledger").fetchone()[0] == 0
    assert c.execute("SELECT COUNT(*) FROM core_ig_qs_manual_fills").fetchone()[0] == 0


@pytest.mark.parametrize("amount", [0, -1, float("nan"), float("inf"), 200.01])
def test_invalid_or_overspent_purchase_does_not_modify_budget(book, amount):
    cfg, c = book
    with pytest.raises(ValueError):
        budget.confirm_purchase(cfg, c, "ETN", amount, 100, "2026-10-14", "bad", now=NOW)
    assert budget.status(c, now=NOW)["confirmed_remaining_usd"] == 200


def test_future_fill_and_quantity_contradiction_are_rejected(book):
    cfg, c = book
    with pytest.raises(ValueError):
        budget.confirm_purchase(cfg, c, "ETN", 25, 100, "2026-10-15", "future", now=NOW)
    with pytest.raises(ValueError):
        buy(cfg, c, quantity=25)


def test_existing_legacy_confirmation_cannot_bypass_active_budget(book):
    cfg, c = book
    with pytest.raises(ValueError, match="execution date"):
        core_ig_qs.record_manual_fill(cfg, c, "ETN", 100, 25, "legacy")


def update_context(cfg, args, *, user_id=1234, chat_id=1234, message_id=1):
    reply = AsyncMock()
    update = SimpleNamespace(effective_chat=SimpleNamespace(id=chat_id), effective_user=SimpleNamespace(id=user_id),
                             message=SimpleNamespace(reply_text=reply, message_id=message_id))
    context = SimpleNamespace(args=args, application=SimpleNamespace(bot_data={"cfg": cfg}))
    return update, context, reply


def test_telegram_confirmation_uses_actual_details_and_prevents_duplicate(book, monkeypatch):
    cfg, c = book
    budget.reserve(c, "test-rec", proposal(), now=NOW)
    monkeypatch.setattr(telegram_bot, "_core_confirmation_refresh", lambda cfg: {"status": "TEST_REFRESH_ONLY"})
    u, context, reply = update_context(cfg, ["test-rec", "25", "100", "date=2026-10-14"])
    asyncio.run(telegram_bot.cmd_core_confirm(u, context))
    asyncio.run(telegram_bot.cmd_core_confirm(u, context))
    assert budget.status(c, now=NOW)["confirmed_remaining_usd"] == 175
    assert "not broker-verified" in " ".join(call.args[0] for call in reply.call_args_list)


def test_missing_date_and_unauthorized_user_cannot_confirm(book):
    cfg, c = book
    budget.reserve(c, "test-rec", proposal(), now=NOW)
    u, context, reply = update_context(cfg, ["test-rec", "25", "100"])
    asyncio.run(telegram_bot.cmd_core_confirm(u, context))
    assert "Actual fill details" in reply.call_args.args[0]
    u, context, reply = update_context(cfg, ["test-rec", "25", "100", "date=2026-10-14"], user_id=999)
    asyncio.run(telegram_bot.cmd_core_confirm(u, context))
    assert budget.status(c, now=NOW)["confirmed_remaining_usd"] == 200


def test_new_command_routes_are_registered(book):
    cfg, _ = book
    cfg.telegram_token = "12345:TEST"
    app = telegram_bot.build_application(cfg)
    registered = set().union(*(handler.commands for handlers in app.handlers.values() for handler in handlers if hasattr(handler, "commands")))
    assert {"core_budget", "core_confirm", "core_skip", "core_add", "core_correct", "core_why", "core_portfolio"} <= registered


@pytest.mark.parametrize("option", ["mode=opportunity", "fees=", "date=2026-10-13"])
def test_unknown_empty_or_repeated_fill_options_are_rejected(book, option):
    cfg, c = book
    u, context, reply = update_context(cfg, ["ETN", "100", "25", "date=2026-10-14", option])
    asyncio.run(telegram_bot.cmd_core_bought(u, context))
    assert "unknown, empty or repeated" in reply.call_args.args[0]
    assert budget.status(c, now=NOW)["confirmed_remaining_usd"] == 200


def test_signal_transport_does_not_spend_or_create_holdings(book):
    import runpy
    from pathlib import Path
    from services import core_intelligence as ci
    cfg, c = book
    cfg.telegram_token = "12345:TEST"
    fixture = runpy.run_path(str(Path(__file__).with_name("test_core_intelligence.py")))
    cards, quotes = fixture["cards_and_quotes"]()
    fixture["attractive"](cards, quotes, ("ETN",))
    result = ci.allocate(cfg, cards, quotes, {"SGOV": {"quantity": 10}}, contribution_usd=25, now=fixture["NOW"])
    sent = []
    out = ci.notify_changes(cfg, c, result, sender=lambda message: sent.append(message) or True, now=NOW)
    assert out["sent"] == 1
    assert "Бюджет 2026-10: $200.00" in sent[0]
    assert "КУПИЛ" in sent[0] and "CANCEL" in sent[0]
    assert budget.status(c, now=NOW)["confirmed_remaining_usd"] == 200
    assert budget.status(c, now=NOW)["uncommitted_usd"] == 175
    assert c.execute("SELECT COUNT(*) FROM core_ig_qs_manual_fills").fetchone()[0] == 0
    assert ci.notify_changes(cfg, c, result, sender=lambda message: sent.append(message) or True, now=NOW)["sent"] == 0


def test_concurrent_earmarks_are_serialized(book):
    from concurrent.futures import ThreadPoolExecutor
    cfg, c = book
    def attempt(identity):
        other = db.connect(cfg.db_path)
        try:
            return budget.reserve(other, identity, proposal(150), now=NOW)
        finally:
            other.close()
    with ThreadPoolExecutor(max_workers=2) as pool:
        values = list(pool.map(attempt, ("one", "two")))
    assert sorted(values) == [False, True]
    assert budget.status(c, now=NOW)["pending_recommendations_usd"] == 150
