"""/bought AMOUNT semantics + sector disambiguation (ТЗ: /bought TICKER PRICE
AMOUNT [BROKER] [NOTE]). Regression for a safety-critical bug: the bot used to
treat the 3rd arg as raw share QUANTITY, so "$100" typed by the user would be
recorded as 100 SHARES instead of $100 worth of shares."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.config import Config
from services import db, telegram_bot

CHAT_ID = 424242


def _cfg(db_path: str) -> Config:
    cfg = Config(load_env=False)
    cfg.allowed_chat_id = CHAT_ID
    cfg.db_path = db_path
    return cfg


def _update_context(cfg: Config, args: list[str], chat_id: int = CHAT_ID):
    reply = AsyncMock()
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=chat_id),
        message=SimpleNamespace(reply_text=reply),
    )
    context = SimpleNamespace(args=args, application=SimpleNamespace(bot_data={"cfg": cfg}))
    return update, context, reply


def _init(db_path: str):
    conn = db.connect(db_path)
    db.init_db(conn)
    return conn


def test_application_registers_explicit_error_handler():
    cfg = Config(load_env=False)
    cfg.telegram_token = "123456:TEST_TOKEN"
    app = telegram_bot.build_application(cfg)
    assert telegram_bot.handle_application_error in app.error_handlers


def test_core_bought_updates_new_strategy_ledger_and_budget(tmp_path):
    cfg = _cfg(str(tmp_path / "core.db"))
    _init(cfg.db_path).close()
    update, context, reply = _update_context(cfg, ["VTV", "200", "25"])
    update.message.message_id = 501
    asyncio.run(telegram_bot.cmd_core_bought(update, context))
    conn = db.connect(cfg.db_path)
    try:
        from services import core_ig_qs
        assert conn.execute(
            "SELECT quantity FROM core_ig_qs_ledger WHERE ticker='VTV'"
        ).fetchone()[0] == 0.125
        assert core_ig_qs.monthly_budget_status(cfg, conn)["remaining_usd"] == 225.0
    finally:
        conn.close()
    assert "No order was placed" in reply.call_args[0][0]


def test_legacy_bought_core_fill_also_reconciles_ig_qs(tmp_path):
    cfg = _cfg(str(tmp_path / "core-legacy.db"))
    _init(cfg.db_path).close()
    update, context, reply = _update_context(cfg, ["XLV", "100", "20"])
    update.message.message_id = 502
    asyncio.run(telegram_bot.cmd_bought(update, context))
    conn = db.connect(cfg.db_path)
    try:
        from services import core_ig_qs
        assert db.get_holding(conn, "XLV") is not None
        assert conn.execute(
            "SELECT quantity FROM core_ig_qs_ledger WHERE ticker='XLV'"
        ).fetchone()[0] == 0.2
        assert core_ig_qs.monthly_budget_status(cfg, conn)["remaining_usd"] == 230.0
    finally:
        conn.close()
    assert "IG-QS monthly allowance remaining" in reply.call_args[0][0]


def test_core_holdings_command_uses_active_ig_qs_ledger_not_legacy_rows(tmp_path):
    from services import core_ig_qs

    db_path = str(tmp_path / "core-view.db")
    conn = _init(db_path)
    core_ig_qs.ensure_schema(conn)
    db.record_buy(conn, "AMKR", 20.0, 1.0, sector="ai_semiconductors", mode="core")
    conn.execute(
        "INSERT INTO core_ig_qs_ledger VALUES (?,?,?,?,?)",
        ("AVGO", 0.1, 300.0, "test_snapshot", "2026-10-13T12:00:00+00:00"),
    )
    conn.commit()
    conn.close()

    cfg = _cfg(db_path)
    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_holdings(update, context))

    text = reply.call_args[0][0]
    assert "AVGO" in text
    assert "AMKR" not in text


def test_alerts_command_hides_retired_core_lane_in_active_ig_qs(tmp_path):
    db_path = str(tmp_path / "alerts-view.db")
    conn = _init(db_path)
    conn.execute(
        "INSERT INTO alerts (mode,ticker,sector,alert_type,message,outcome,created_at) "
        "VALUES ('core','FTNT','cybersecurity','trim_partial','old CORE signal','ignored',?)",
        ("2026-10-13T12:00:00+00:00",),
    )
    db.add_portfolio_alert(conn, {
        "created_at": "2026-10-13T12:00:00+00:00", "category": "THESIS_REVIEW",
        "ticker": "AMKR", "sector": "ai_semiconductors", "severity": "LOW",
        "title": "Old CORE review", "message": "retired", "action": "review",
        "fingerprint": "old-core-amkr",
    })
    db.add_portfolio_alert(conn, {
        "created_at": "2026-10-13T12:00:00+00:00", "category": "SWING_RESEARCH_WATCH",
        "ticker": None, "sector": None, "severity": "LOW", "title": "Other lane",
        "message": "separate research lane", "action": "research_pending",
        "fingerprint": "other-lane-watch",
    })
    conn.close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_alerts(update, context))

    text = reply.call_args[0][0]
    assert "FTNT" not in text
    assert "AMKR" not in text
    assert "SWING_RESEARCH_WATCH" in text


def test_portfolio_health_command_renders_latest_guardian_snapshot(tmp_path):
    db_path = str(tmp_path / "t.db")
    conn = _init(db_path)
    db.save_portfolio_snapshot(conn, {
        "date": "2026-07-27", "portfolio_value": 131.30, "cash": 0.13,
        "positions": [], "sector_weights": [], "daily_change": 1.2,
        "monthly_change": 3.4, "drawdown": -2.0,
    })
    conn.close()
    cfg = _cfg(db_path)
    cfg.strategy.pop("core_ig_qs", None)
    update, context, reply = _update_context(cfg, [])

    asyncio.run(telegram_bot.cmd_portfolio_health(update, context))

    text = reply.call_args[0][0]
    assert "PORTFOLIO HEALTH" in text
    assert "$131.30" in text
    assert "Automatic trades: 0" in text


def test_thesis_command_saves_and_reads_structured_thesis(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)
    args = [
        "LMT", "Defense", "spending", "growth", "|", "Strong", "backlog", "|",
        "budget", "cuts;", "margin", "deterioration", "|", "contract", "loss",
    ]
    update, context, reply = _update_context(cfg, args)
    asyncio.run(telegram_bot.cmd_thesis(update, context))
    assert "Invalidations=2" in reply.call_args[0][0]

    read_update, read_context, read_reply = _update_context(cfg, ["LMT"])
    asyncio.run(telegram_bot.cmd_thesis(read_update, read_context))
    text = read_reply.call_args[0][0]
    assert "THESIS" in text
    assert "Defense spending growth" in text
    assert "budget cuts" in text


def test_watchlist_command_surfaces_active_armed_watch(tmp_path):
    db_path = str(tmp_path / "t.db")
    conn = _init(db_path)
    db.upsert_armed_watch(conn, {
        "ticker": "AVGO", "mode": "speculative", "setup_type": "pullback",
        "expires_at": "2026-08-03T16:00:00",
        "conditions": {"pullback": {"price": 374.76}},
        "preferred_entry": 374.76, "confirmation_entry": 386.23,
        "targets": [400.0],
    })
    conn.close()
    cfg = _cfg(db_path)
    update, context, reply = _update_context(cfg, [])

    asyncio.run(telegram_bot.cmd_watchlist(update, context))

    text = reply.call_args[0][0]
    assert "Active armed watches" in text
    assert "AVGO" in text
    assert "374.76" in text


def test_extract_sector_override_is_order_independent():
    remaining, sector = telegram_bot._extract_sector_override(
        ["TSM", "100", "500", "sector=ai_semiconductors", "note", "text"])
    assert remaining == ["TSM", "100", "500", "note", "text"]
    assert sector == "ai_semiconductors"

    remaining2, sector2 = telegram_bot._extract_sector_override(["XLV", "100", "500"])
    assert remaining2 == ["XLV", "100", "500"]
    assert sector2 is None


def test_bought_computes_quantity_from_dollar_amount_not_share_count(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    # user spent $500 at $100/share -> must record 5 shares, NOT 500 shares
    update, context, reply = _update_context(cfg, ["XLV", "100", "500"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    conn = db.connect(db_path)
    row = db.get_holding(conn, "XLV")
    conn.close()
    assert row is not None
    assert row["quantity"] == 5.0
    assert row["avg_price"] == 100.0
    reply.assert_awaited_once()
    msg = reply.call_args[0][0]
    assert "$500.00" in msg and "5 shares" in msg


def test_bought_refuses_ambiguous_ticker_without_explicit_sector(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["TSM", "100", "500"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    conn = db.connect(db_path)
    row = db.get_holding(conn, "TSM")
    conn.close()
    assert row is None                          # nothing recorded — refused, not guessed
    msg = reply.call_args[0][0]
    assert "multiple sectors" in msg
    assert "ai_semiconductors" in msg and "emerging_markets" in msg


def test_bought_accepts_explicit_sector_override_for_ambiguous_ticker(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(
        cfg, ["TSM", "100", "500", "sector=emerging_markets"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    conn = db.connect(db_path)
    row = db.get_holding(conn, "TSM")
    conn.close()
    assert row is not None
    assert row["sector"] == "emerging_markets"
    assert row["quantity"] == 5.0


def test_bought_rejects_unknown_sector_override(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(
        cfg, ["TSM", "100", "500", "sector=not_a_real_sector"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    conn = db.connect(db_path)
    row = db.get_holding(conn, "TSM")
    conn.close()
    assert row is None
    assert "Unknown sector" in reply.call_args[0][0]


def test_bought_uses_dynamic_watch_override_for_ambiguous_ticker(tmp_path):
    db_path = str(tmp_path / "t.db")
    conn = _init(db_path)
    db.add_watch(conn, "TSM", "ai_semiconductors", note="explicit call")
    conn.close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["TSM", "100", "500"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    conn = db.connect(db_path)
    row = db.get_holding(conn, "TSM")
    conn.close()
    assert row is not None
    assert row["sector"] == "ai_semiconductors"


def test_bought_unambiguous_ticker_needs_no_sector_arg(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["XLV", "150", "300", "Fidelity", "long", "term"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    conn = db.connect(db_path)
    row = db.get_holding(conn, "XLV")
    conn.close()
    assert row["sector"] == "healthcare_medtech_pharma"
    assert row["quantity"] == 2.0                     # 300 / 150
    assert row["broker"] == "Fidelity"


def test_bought_mode_opportunity_records_correctly(tmp_path):
    """The scenario the OPPORTUNITY trade-signal lane needs: /signal_now can
    propose an OPPORTUNITY buy, but until this, /bought had no way to record
    it as anything but 'core' — silently corrupting budget attribution."""
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["NVDA", "100", "20", "mode=opportunity"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    conn = db.connect(db_path)
    row = db.get_holding(conn, "NVDA")
    tx = conn.execute("SELECT mode FROM transactions WHERE ticker='NVDA'").fetchone()
    conn.close()
    assert row["mode"] == "opportunity"
    assert tx["mode"] == "opportunity"
    assert "opportunity" in reply.call_args[0][0]


def test_bought_mode_speculative_records_correctly(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["RKLB", "10", "25", "mode=speculative"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    conn = db.connect(db_path)
    row = db.get_holding(conn, "RKLB")
    tx = conn.execute("SELECT mode FROM transactions WHERE ticker='RKLB'").fetchone()
    conn.close()
    assert row["mode"] == "speculative"
    assert tx["mode"] == "speculative"


def test_bought_rejects_rklb_as_core_by_strategy_policy(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["RKLB", "10", "10", "mode=core"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    assert "blocked from CORE" in reply.call_args[0][0]
    conn = db.connect(db_path)
    assert db.get_holding(conn, "RKLB") is None
    conn.close()


def test_bought_rejects_invalid_mode(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["XLV", "100", "20", "mode=bogus"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    conn = db.connect(db_path)
    row = db.get_holding(conn, "XLV")
    conn.close()
    assert row is None                          # nothing recorded
    assert "mode must be" in reply.call_args[0][0]


def test_bought_without_mode_keeps_old_default_behavior(tmp_path):
    """Backward compat (explicit requirement): no mode= given -> unchanged
    defaulting — quantum_speculative sector auto-classifies as speculative,
    everything else defaults to core."""
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["IONQ", "10", "20"])   # quantum_speculative
    asyncio.run(telegram_bot.cmd_bought(update, context))
    conn = db.connect(db_path)
    ionq = db.get_holding(conn, "IONQ")
    conn.close()
    assert ionq["mode"] == "speculative"

    update, context, reply = _update_context(cfg, ["XLV", "100", "20"])   # healthcare -> core
    asyncio.run(telegram_bot.cmd_bought(update, context))
    conn = db.connect(db_path)
    xlv = db.get_holding(conn, "XLV")
    conn.close()
    assert xlv["mode"] == "core"


def test_bought_rejects_mixed_mode_same_ticker(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["NVDA", "100", "20", "mode=opportunity"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    update, context, reply = _update_context(cfg, ["NVDA", "100", "20", "mode=core"])
    asyncio.run(telegram_bot.cmd_bought(update, context))
    msg = reply.call_args[0][0]
    assert "already has an open opportunity position" in msg

    conn = db.connect(db_path)
    row = db.get_holding(conn, "NVDA")
    tx_count = conn.execute("SELECT COUNT(*) c FROM transactions WHERE ticker='NVDA'").fetchone()["c"]
    conn.close()
    assert row["mode"] == "opportunity"          # unchanged by the rejected attempt
    assert tx_count == 1                          # rejected buy left no transaction row


def test_bought_rejects_zero_and_negative_amount(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    for bad_amount in ("0", "-500"):
        update, context, reply = _update_context(cfg, ["XLV", "100", bad_amount])
        asyncio.run(telegram_bot.cmd_bought(update, context))
        assert "AMOUNT must be > 0" in reply.call_args[0][0]

    conn = db.connect(db_path)
    row = db.get_holding(conn, "XLV")
    conn.close()
    assert row is None


def test_bought_rejects_zero_and_negative_price(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["XLV", "0", "500"])
    asyncio.run(telegram_bot.cmd_bought(update, context))
    assert "PRICE must be > 0" in reply.call_args[0][0]

    conn = db.connect(db_path)
    assert db.get_holding(conn, "XLV") is None
    conn.close()


def test_bought_source_cash_withdraws_from_reserve(tmp_path):
    db_path = str(tmp_path / "t.db")
    conn = _init(db_path)
    db.record_cash(conn, "deposit", 1000.0)
    conn.close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["XLV", "100", "500", "source=cash"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    conn = db.connect(db_path)
    bal = db.cash_balance(conn)
    conn.close()
    assert bal == 500.0
    msg = reply.call_args[0][0]
    assert "funded from cash reserve" in msg and "$500.00" in msg


def test_bought_source_broker_default_leaves_cash_untouched(tmp_path):
    db_path = str(tmp_path / "t.db")
    conn = _init(db_path)
    db.record_cash(conn, "deposit", 1000.0)
    conn.close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["XLV", "100", "500"])
    asyncio.run(telegram_bot.cmd_bought(update, context))

    conn = db.connect(db_path)
    bal = db.cash_balance(conn)
    conn.close()
    assert bal == 1000.0
    assert "funded from cash reserve" not in reply.call_args[0][0]


def test_bought_rejects_unknown_source(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["XLV", "100", "500", "source=piggybank"])
    asyncio.run(telegram_bot.cmd_bought(update, context))
    assert "source must be" in reply.call_args[0][0]

    conn = db.connect(db_path)
    assert db.get_holding(conn, "XLV") is None
    conn.close()


def test_cash_command_shows_balance_and_records_deposit(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)
    cfg.strategy.pop("core_ig_qs", None)

    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_cash(update, context))
    assert "$0.00" in reply.call_args[0][0]

    update, context, reply = _update_context(cfg, ["deposit", "250", "paycheck"])
    asyncio.run(telegram_bot.cmd_cash(update, context))
    assert "$250.00" in reply.call_args[0][0]

    conn = db.connect(db_path)
    bal = db.cash_balance(conn)
    conn.close()
    assert bal == 250.0


def test_cash_command_rejects_zero_and_negative_amount(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)
    cfg.strategy.pop("core_ig_qs", None)

    for bad_amount in ("0", "-100"):
        update, context, reply = _update_context(cfg, ["deposit", bad_amount])
        asyncio.run(telegram_bot.cmd_cash(update, context))
        assert "AMOUNT must be > 0" in reply.call_args[0][0]

    conn = db.connect(db_path)
    bal = db.cash_balance(conn)
    conn.close()
    assert bal == 0.0


def test_cash_command_does_not_present_or_mutate_legacy_ledger_for_active_ig_qs(tmp_path):
    db_path = str(tmp_path / "active-core.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_cash(update, context))
    assert "UNKNOWN" in reply.call_args[0][0]

    update, context, reply = _update_context(cfg, ["deposit", "250"])
    asyncio.run(telegram_bot.cmd_cash(update, context))
    assert "disabled" in reply.call_args[0][0]

    conn = db.connect(db_path)
    try:
        assert db.cash_balance(conn) == 0.0
    finally:
        conn.close()


def test_outcome_command_not_found(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["999999", "result_win"])
    asyncio.run(telegram_bot.cmd_outcome(update, context))
    assert "not found" in reply.call_args[0][0]


def test_outcome_command_updates_alert(tmp_path):
    db_path = str(tmp_path / "t.db")
    conn = _init(db_path)
    alert_id = db.add_alert(conn, mode="CORE", ticker="XLV", sector="healthcare_medtech_pharma",
                            alert_type="starter_buy", message="x")
    conn.close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, [str(alert_id), "result_win"])
    asyncio.run(telegram_bot.cmd_outcome(update, context))

    conn = db.connect(db_path)
    row = db.recent_alerts(conn, limit=1)[0]
    conn.close()
    assert row["outcome"] == "result_win"
    assert f"#{alert_id}" in reply.call_args[0][0]


def test_outcome_command_rejects_invalid_outcome(tmp_path):
    db_path = str(tmp_path / "t.db")
    conn = _init(db_path)
    alert_id = db.add_alert(conn, mode="CORE", ticker="XLV", sector=None,
                            alert_type="starter_buy", message="x")
    conn.close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, [str(alert_id), "made_up_outcome"])
    asyncio.run(telegram_bot.cmd_outcome(update, context))

    conn = db.connect(db_path)
    row = db.recent_alerts(conn, limit=1)[0]
    conn.close()
    assert row["outcome"] == "pending"           # unchanged
    assert "must be one of" in reply.call_args[0][0]


def test_signals_command_lists_recent_signals(tmp_path):
    db_path = str(tmp_path / "t.db")
    conn = _init(db_path)
    db.save_trade_signal(conn, {"ticker": "SMH", "mode": "core", "amount_usd": 40.0,
                                "score": 78.0, "confidence": 78.0, "horizon": "3-5y",
                                "thesis": "x", "risks": "y", "tradingview_url": "https://x",
                                "fingerprint": "SMH|core|buy"})
    conn.close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_signals(update, context))
    msg = reply.call_args[0][0]
    assert "SMH" in msg and "$40" in msg


def test_signals_command_empty_state(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_signals(update, context))
    assert "No trade signals" in reply.call_args[0][0]


def test_signal_outcome_command_records_feedback(tmp_path):
    db_path = str(tmp_path / "t.db")
    conn = _init(db_path)
    signal_id = db.save_trade_signal(conn, {
        "ticker": "IONQ", "mode": "speculative", "amount_usd": 10.0,
        "score": 60.0, "confidence": 60.0, "horizon": "1-7d",
        "thesis": "x", "risks": "y", "tradingview_url": "https://x",
        "fingerprint": "IONQ|speculative|buy",
    })
    conn.close()
    cfg = _cfg(db_path)
    update, context, reply = _update_context(
        cfg, [str(signal_id), "result_loss", "stop", "hit"]
    )
    asyncio.run(telegram_bot.cmd_signal_outcome(update, context))
    conn = db.connect(db_path)
    row = conn.execute(
        "SELECT outcome, note FROM trade_signal_outcomes WHERE signal_id=?", (signal_id,)
    ).fetchone()
    conn.close()
    assert tuple(row) == ("result_loss", "stop hit")
    assert "result_loss" in reply.call_args[0][0]


def test_signal_now_command_runs_and_reports_no_trade(tmp_path, monkeypatch):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    from services import routine

    def _fake_signal_now(cfg_arg, conn_arg, provider_arg, send=True):
        return {"run_id": 1, "job_name": "signal_now", "candidates": [], "sent": [],
               "ai_used": False, "results": []}
    monkeypatch.setattr(routine, "signal_now", _fake_signal_now)

    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_signal_now(update, context))
    replies = [c.args[0] for c in reply.call_args_list]
    assert any("Running" in r for r in replies)
    assert any("nothing cleared the bar" in r for r in replies)


def test_signal_now_command_reports_sent_signals(tmp_path, monkeypatch):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    from services import routine, trade_signals as ts_mod

    core_sig = ts_mod.TradeSignal(ticker="SMH", mode="core", amount_usd=40, score=78,
                                  confidence=78, horizon="3-5y", thesis=["x"], risks=["y"])
    spec_sig = ts_mod.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=50, score=85,
                                  confidence=85, horizon="days", thesis=["x"], risks=["y"])

    def _fake_signal_now(cfg_arg, conn_arg, provider_arg, send=True):
        return {"run_id": 1, "job_name": "signal_now", "candidates": [core_sig, spec_sig],
               "sent": [core_sig, spec_sig], "ai_used": False, "results": []}
    monkeypatch.setattr(routine, "signal_now", _fake_signal_now)

    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_signal_now(update, context))
    replies = [c.args[0] for c in reply.call_args_list]
    assert any("2 sent" in r for r in replies)


def test_routine_status_command_shows_runs(tmp_path):
    db_path = str(tmp_path / "t.db")
    conn = _init(db_path)
    run_id = db.start_routine_run(conn, "pre_market")
    db.finish_routine_run(conn, run_id, status="ok", candidates_count=2,
                          signals_generated_count=1, signals_sent_count=1, ai_used=True)
    conn.close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_routine_status(update, context))
    msg = reply.call_args[0][0]
    assert "pre_market" in msg and "ok" in msg


def test_bought_ignored_for_disallowed_chat_id(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["XLV", "100", "500"], chat_id=999999)
    asyncio.run(telegram_bot.cmd_bought(update, context))

    reply.assert_not_called()
    conn = db.connect(db_path)
    row = db.get_holding(conn, "XLV")
    conn.close()
    assert row is None


def test_disabled_agent_commands_do_not_make_llm_calls(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)
    cfg.strategy["agent_system"]["active_agents"]["portfolio_copilot"] = False
    cfg.strategy["agent_system"]["active_agents"]["speculative_position_monitor"] = False

    update, context, reply = _update_context(cfg, ["why", "no", "signals?"])
    asyncio.run(telegram_bot.cmd_ask(update, context))
    assert "disabled" in reply.call_args[0][0]

    update2, context2, reply2 = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_spec_monitor(update2, context2))
    assert "disabled" in reply2.call_args[0][0]


def test_calibration_command_is_read_only_when_no_report_exists(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)
    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_calibration(update, context))
    assert "No calibration report" in reply.call_args[0][0]


# --- persisted trade journal (speculative post-mortems) ----------------------
def _fake_post_mortem_result(ticker: str = "IONQ") -> dict:
    return {
        "status": "ok", "ticker": ticker,
        "outcome_summary": "Breakout thesis played out, exited near TP1.",
        "entry_quality": "good", "catalyst_assessment": "real",
        "exit_quality": "good", "lessons": ["Trust the volume confirmation signal"],
        "filter_improvement_suggestions": [], "confidence": 78.0,
        "calls": 1, "cost_usd": 0.001, "agent_run_id": 42,
    }


def test_run_post_mortem_persists_result_to_journal(tmp_path, monkeypatch):
    """telegram_bot.py::_run_post_mortem must save a successful verdict via
    agent_storage.save_post_mortem — previously it only returned the result
    for the caller to send to Telegram, nothing was ever persisted."""
    from services import agent_storage
    from services.agents import speculative_post_mortem

    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)
    monkeypatch.setattr(speculative_post_mortem, "run",
                        lambda cfg, conn, ticker: _fake_post_mortem_result(ticker))

    result = telegram_bot._run_post_mortem(cfg, "IONQ")
    assert result["status"] == "ok"

    conn = db.connect(db_path)
    rows = agent_storage.recent_post_mortems(conn)
    conn.close()
    assert len(rows) == 1
    assert rows[0]["ticker"] == "IONQ"
    assert rows[0]["entry_quality"] == "good"
    assert rows[0]["lessons"] == ["Trust the volume confirmation signal"]
    assert rows[0]["source_agent_run_id"] == 42


def test_run_post_mortem_persists_module_failed_when_present(tmp_path, monkeypatch):
    """Automated Post Mortem Upgrade (v3.0): module_failed is optional
    (null on wins / when no single stage stands out) but must round-trip
    through save_post_mortem/recent_post_mortems when the agent does name one."""
    from services import agent_storage
    from services.agents import speculative_post_mortem

    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)
    losing_result = {**_fake_post_mortem_result("RGTI"), "entry_quality": "late",
                     "module_failed": "entry optimization"}
    monkeypatch.setattr(speculative_post_mortem, "run",
                        lambda cfg, conn, ticker: losing_result)

    result = telegram_bot._run_post_mortem(cfg, "RGTI")
    assert result["status"] == "ok"

    conn = db.connect(db_path)
    rows = agent_storage.recent_post_mortems(conn)
    conn.close()
    assert rows[0]["module_failed"] == "entry optimization"


def test_run_post_mortem_module_failed_null_on_a_win(tmp_path, monkeypatch):
    from services import agent_storage
    from services.agents import speculative_post_mortem

    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)
    monkeypatch.setattr(speculative_post_mortem, "run",
                        lambda cfg, conn, ticker: _fake_post_mortem_result(ticker))

    telegram_bot._run_post_mortem(cfg, "IONQ")
    conn = db.connect(db_path)
    rows = agent_storage.recent_post_mortems(conn)
    conn.close()
    assert rows[0]["module_failed"] is None


def test_run_post_mortem_does_not_persist_when_unavailable(tmp_path, monkeypatch):
    from services import agent_storage
    from services.agents import speculative_post_mortem

    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)
    monkeypatch.setattr(
        speculative_post_mortem, "run",
        lambda cfg, conn, ticker: {"status": "no_data", "ticker": ticker,
                                   "calls": 0, "cost_usd": 0.0},
    )

    result = telegram_bot._run_post_mortem(cfg, "IONQ")
    assert result["status"] == "no_data"

    conn = db.connect(db_path)
    rows = agent_storage.recent_post_mortems(conn)
    conn.close()
    assert rows == []


def test_journal_spec_shows_persisted_post_mortems(tmp_path):
    from services import agent_storage

    db_path = str(tmp_path / "t.db")
    conn = _init(db_path)
    agent_storage.save_post_mortem(conn, _fake_post_mortem_result(), source_agent_run_id=42)
    conn.close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["spec"])
    asyncio.run(telegram_bot.cmd_journal(update, context))

    msg = reply.call_args[0][0]
    assert "IONQ" in msg
    assert "entry: good" in msg
    assert "Trust the volume confirmation signal" in msg


def test_journal_spec_with_no_post_mortems_shows_helpful_message(tmp_path):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, ["spec"])
    asyncio.run(telegram_bot.cmd_journal(update, context))

    assert "No post-mortems recorded" in reply.call_args[0][0]


def test_journal_without_args_still_lists_transactions(tmp_path):
    """Regression: plain /journal (no args) keeps its original behavior —
    only /journal spec switches to the persisted post-mortem view."""
    db_path = str(tmp_path / "t.db")
    conn = _init(db_path)
    db.record_buy(conn, ticker="XLV", price=100.0, quantity=5.0, mode="core",
                 broker="test", note="", sector="healthcare_medtech_pharma")
    conn.close()
    cfg = _cfg(db_path)

    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_journal(update, context))

    msg = reply.call_args[0][0]
    assert "XLV" in msg
    assert "/journal spec" in msg


# --- /regime -----------------------------------------------------------------
def test_regime_command_shows_classification(tmp_path, monkeypatch):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)
    monkeypatch.setattr(
        telegram_bot, "_run_regime_detect",
        lambda cfg: {"status": "ok", "regime": "bull", "vix_level": "low",
                     "trend": "bull", "preferred_strategy": "Buy dips / breakouts",
                     "vix_price": 12.3, "error": None},
    )

    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_regime(update, context))

    msg = reply.call_args[0][0]
    assert "BULL" in msg
    assert "12.3" in msg
    assert "Buy dips" in msg


def test_regime_command_handles_unavailable_gracefully(tmp_path, monkeypatch):
    db_path = str(tmp_path / "t.db")
    _init(db_path).close()
    cfg = _cfg(db_path)
    monkeypatch.setattr(
        telegram_bot, "_run_regime_detect",
        lambda cfg: {"status": "error", "regime": None, "vix_level": None,
                     "trend": None, "preferred_strategy": None,
                     "vix_price": None, "error": "network down"},
    )

    update, context, reply = _update_context(cfg, [])
    asyncio.run(telegram_bot.cmd_regime(update, context))

    msg = reply.call_args[0][0]
    assert "unavailable" in msg
    assert "no routine job is blocked" in msg
