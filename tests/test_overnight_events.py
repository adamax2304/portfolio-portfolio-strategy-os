import json
from datetime import datetime
from zoneinfo import ZoneInfo

from app.config import Config
from services import db, event_calendar, event_monitor, overnight_events


ET = ZoneInfo("America/New_York")


def _cfg():
    cfg = Config(load_env=False)
    cfg.strategy["event_monitor"]["rollout_stage"] = "observe_only"
    cfg.strategy["event_monitor"]["overnight"]["enabled"] = True
    return cfg


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _mexc_row(symbol, underlying):
    return {
        "symbol": symbol, "ticker": f"MEXC:{symbol}",
        "underlying_ticker": underlying, "quote_coin": "USDT", "active": 1,
        "contract_size": 0.01, "max_leverage": 20,
        "last_price": None, "bid_price": None, "ask_price": None,
        "amount24": None, "volume24": None, "daily_change_pct": None,
        "funding_rate": None, "index_price": None, "fair_price": None,
        "market_timestamp": None,
    }


def _calendar(conn, ticker, day="2026-07-29"):
    return db.save_calendar_event(conn, {
        "ticker": ticker, "event_type": "earnings", "event_date": day,
        "event_time": "amc", "source": "test_calendar", "confidence": "high",
        "payload": {}, "fingerprint": f"{ticker}-{day}-earnings",
    })


def _seed_meta_msft(conn):
    db.upsert_mexc_stock_futures(conn, [
        _mexc_row("METASTOCK_USDT", "META"),
        _mexc_row("MSFTSTOCK_USDT", "MSFT"),
    ])
    _calendar(conn, "META")
    _calendar(conn, "MSFT")


def test_bulk_calendar_uses_one_request_and_filters_to_universe():
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"earningsCalendar": [
                {"symbol": "META", "date": "2026-07-29", "hour": "amc"},
                {"symbol": "OTHER", "date": "2026-07-29", "hour": "amc"},
            ]}

    class Session:
        def __init__(self):
            self.calls = 0

        def get(self, *args, **kwargs):
            self.calls += 1
            return Response()

    cfg = _cfg()
    cfg.finnhub_api_key = "test"
    session = Session()
    rows = event_calendar.fetch_finnhub_earnings_bulk(
        cfg, ["META", "MSFT"],
        datetime(2026, 7, 28).date(), datetime(2026, 7, 30).date(),
        session=session,
    )
    assert session.calls == 1
    assert [row["ticker"] for row in rows] == ["META"]


def test_calendar_events_enter_durable_queue_with_mexc_execution_mapping():
    cfg = _cfg()
    conn = _conn()
    _seed_meta_msft(conn)
    result = overnight_events.queue_calendar_events(
        cfg, conn, now=datetime(2026, 7, 30, 8, 0, tzinfo=ET)
    )
    rows = overnight_events.active_rows(
        cfg, conn, now=datetime(2026, 7, 30, 8, 0, tzinfo=ET)
    )
    assert result["inserted"] == 2
    assert {row["ticker"] for row in rows} == {"META", "MSFT"}
    assert {row["execution_ticker"] for row in rows} == {
        "MEXC:METASTOCK_USDT", "MEXC:MSFTSTOCK_USDT",
    }


def test_market_poll_prioritizes_earnings_names_and_never_sends_mexc_symbol():
    cfg = _cfg()
    conn = _conn()
    _seed_meta_msft(conn)
    overnight_events.queue_calendar_events(
        cfg, conn, now=datetime(2026, 7, 30, 8, 0, tzinfo=ET)
    )
    universe = event_monitor.market_poll_universe(
        cfg, conn, now=datetime(2026, 7, 30, 8, 0, tzinfo=ET)
    )
    assert universe[:2] == ["META", "MSFT"]
    assert not any(ticker.startswith("MEXC:") for ticker in universe)


def test_same_day_after_close_earnings_is_not_an_opening_candidate():
    cfg = _cfg()
    conn = _conn()
    _calendar(conn, "AAPL", day="2026-07-30")
    overnight_events.queue_calendar_events(
        cfg, conn, now=datetime(2026, 7, 30, 8, 0, tzinfo=ET)
    )
    rows = overnight_events.active_rows(
        cfg, conn, now=datetime(2026, 7, 30, 9, 40, tzinfo=ET)
    )
    assert "AAPL" not in {row["ticker"] for row in rows}


def test_afterhours_event_alerts_are_batched_and_deduplicated():
    cfg = _cfg()
    cfg.telegram_token = "token"
    cfg.allowed_chat_id = 1
    conn = _conn()
    _seed_meta_msft(conn)
    db.set_setting(conn, "overnight_bulk_calendar_checked", "2026-07-30T15:00:00")
    sent = []
    items = {
        "META": [{
            "ticker": "META", "headline": "Meta reports quarterly earnings",
            "url": "https://example.test/meta", "source": "Reuters",
            "published_at": "2026-07-29T20:05:00+00:00",
            "relevance": 3.5, "sentiment": "negative",
        }]
    }

    def quote(ticker, now):
        return {
            "status": "ok", "price": 528.0 if ticker == "META" else 437.0,
            "previous_close": 586.0 if ticker == "META" else 392.0,
            "gap_pct": -9.9 if ticker == "META" else 11.5,
            "as_of": now.isoformat(), "freshness": "FRESH",
            "session": "AFTER_HOURS", "source": "test",
        }

    sender = lambda token, chat_id, text: sent.append(text) or True
    now = datetime(2026, 7, 29, 16, 5, tzinfo=ET)
    first = overnight_events.run_watch(
        cfg, conn, now=now, items_by_ticker=items, quote_fetcher=quote,
        sender=sender, force_calendar=False,
    )
    second = overnight_events.run_watch(
        cfg, conn, now=now, items_by_ticker=items, quote_fetcher=quote,
        sender=sender, force_calendar=False,
    )
    assert first["alerts_sent"] == 1
    assert first["alert_events"] == 2
    assert second["alerts_sent"] == 0
    assert len(sent) == 1
    assert "EARNINGS GAP WATCH" in sent[0]
    assert "META -9.9%" in sent[0]
    assert "MSFT +11.5%" in sent[0]


def test_regular_session_move_is_not_labeled_afterhours_gap():
    cfg = _cfg()
    cfg.telegram_token = "token"
    cfg.allowed_chat_id = 1
    conn = _conn()
    _calendar(conn, "META", day="2026-07-29")
    db.set_setting(conn, "overnight_bulk_calendar_checked", "2026-07-29T15:00:00")
    sent = []

    def quote(_ticker, now):
        return {
            "status": "ok", "price": 528.0, "previous_close": 586.0,
            "gap_pct": -9.9, "as_of": now.isoformat(), "freshness": "FRESH",
            # The scheduler might be at 16:05, but the observed quote is the
            # 15:59 regular-session print and must not be called after-hours.
            "session": "REGULAR", "source": "test",
        }

    result = overnight_events.run_watch(
        cfg, conn, now=datetime(2026, 7, 29, 16, 5, tzinfo=ET),
        items_by_ticker={}, quote_fetcher=quote,
        sender=lambda *_args: sent.append("unexpected") or True,
    )
    assert result["alerts_sent"] == 0
    assert sent == []


def test_yesterdays_after_close_earnings_is_not_realerted_next_afterhours():
    cfg = _cfg()
    conn = _conn()
    _calendar(conn, "META", day="2026-07-29")
    overnight_events.queue_calendar_events(
        cfg, conn, now=datetime(2026, 7, 30, 16, 5, tzinfo=ET)
    )
    assert not overnight_events.active_rows(
        cfg, conn, now=datetime(2026, 7, 30, 16, 5, tzinfo=ET)
    )


def test_unmatched_news_headline_cannot_trigger_calendar_alert_without_gap():
    cfg = _cfg()
    cfg.telegram_token = "token"
    cfg.allowed_chat_id = 1
    conn = _conn()
    _calendar(conn, "META", day="2026-07-29")
    db.set_setting(conn, "overnight_bulk_calendar_checked", "2026-07-29T15:00:00")
    sent = []

    def quote(_ticker, now):
        return {
            "status": "ok", "price": 586.0, "previous_close": 586.0,
            "gap_pct": 0.0, "as_of": now.isoformat(), "freshness": "FRESH",
            "session": "AFTER_HOURS", "source": "test",
        }

    result = overnight_events.run_watch(
        cfg, conn, now=datetime(2026, 7, 29, 16, 5, tzinfo=ET),
        items_by_ticker={"META": [{
            "ticker": "META", "headline": "CoreWeave raises guidance",
            "relevance": 9.0,
        }]},
        quote_fetcher=quote, sender=lambda *_args: sent.append("unexpected") or True,
    )
    assert result["alerts_sent"] == 0
    assert sent == []


def test_first_opening_bar_waits_and_confirmed_reclaim_can_dispatch():
    cfg = _cfg()
    conn = _conn()
    _seed_meta_msft(conn)
    overnight_events.queue_calendar_events(
        cfg, conn, now=datetime(2026, 7, 30, 8, 0, tzinfo=ET)
    )
    first = overnight_events.run_opening_watch(
        cfg, conn, now=datetime(2026, 7, 30, 9, 30, tzinfo=ET), send=False,
        snapshots=[{
            "ticker": "META", "price": 528, "previous_close": 586,
            "change_pct": -9.9, "change_5m_pct": None,
            "relative_volume": None, "relative_volume_status": "UNAVAILABLE",
            "distance_from_vwap_pct": None,
            "as_of": "2026-07-30T09:30:00-04:00", "source": "test",
        }],
    )
    row = next(row for row in overnight_events.active_rows(
        cfg, conn, now=datetime(2026, 7, 30, 9, 30, tzinfo=ET)
    ) if row["ticker"] == "META")
    assert first["eligible_events"] == 0
    assert row["action_state"] == "WAIT_OPENING_RANGE"

    confirmed = overnight_events.run_opening_watch(
        cfg, conn, now=datetime(2026, 7, 30, 9, 40, tzinfo=ET), send=False,
        snapshots=[{
            "ticker": "META", "price": 536, "previous_close": 586,
            "change_pct": -8.5, "change_5m_pct": 1.2,
            "relative_volume": 1.6, "relative_volume_status": "AVAILABLE",
            "distance_from_vwap_pct": 0.3,
            "as_of": "2026-07-30T09:40:00-04:00", "source": "test",
        }],
    )
    assert confirmed["eligible_events"] == 1
    assert confirmed["dispatched"][0]["status"] == "would_trigger"


def test_fresh_opening_structure_is_not_blocked_by_missing_rvol():
    cfg = _cfg()
    conn = _conn()
    _seed_meta_msft(conn)
    overnight_events.queue_calendar_events(
        cfg, conn, now=datetime(2026, 7, 30, 8, 0, tzinfo=ET)
    )
    result = overnight_events.run_opening_watch(
        cfg, conn, now=datetime(2026, 7, 30, 9, 40, tzinfo=ET), send=False,
        snapshots=[{
            "ticker": "META", "price": 536, "previous_close": 586,
            "change_pct": -8.5, "change_5m_pct": 1.2,
            "relative_volume": None, "relative_volume_status": "UNAVAILABLE",
            "distance_from_vwap_pct": 0.3,
            "as_of": "2026-07-30T09:40:00-04:00", "source": "test",
        }],
    )
    assert result["eligible_events"] == 1
    assert result["dispatched"][0]["status"] == "would_trigger"
    event = db.recent_market_events(conn)[0]
    assert json.loads(event["payload_json"])["opening_volume_confirmation"] == "UNAVAILABLE"
    conn.close()


def test_opening_blocks_stale_snapshot_and_retries_queue_later():
    cfg = _cfg()
    conn = _conn()
    _seed_meta_msft(conn)
    overnight_events.queue_calendar_events(
        cfg, conn, now=datetime(2026, 7, 30, 8, 0, tzinfo=ET)
    )
    result = overnight_events.run_opening_watch(
        cfg, conn, now=datetime(2026, 7, 30, 9, 40, tzinfo=ET), send=False,
        snapshots=[{
            "ticker": "META", "price": 536, "previous_close": 586,
            "change_pct": -8.5, "change_5m_pct": 1.2,
            "relative_volume": 1.6, "relative_volume_status": "AVAILABLE",
            "distance_from_vwap_pct": 0.3,
            "as_of": "2026-07-30T09:00:00-04:00", "source": "test",
        }],
    )
    row = next(row for row in overnight_events.active_rows(
        cfg, conn, now=datetime(2026, 7, 30, 9, 41, tzinfo=ET)
    ) if row["ticker"] == "META")
    assert result["stale_snapshots"] == 1
    assert result["eligible_events"] == 0
    assert result["dispatched"] == []
    assert row["status"] == "data_blocked"
    assert row["action_state"] == "DATA_BLOCKED_STALE"


def test_large_positive_earnings_gap_is_no_chase_not_buy():
    cfg = _cfg()
    conn = _conn()
    _seed_meta_msft(conn)
    overnight_events.queue_calendar_events(
        cfg, conn, now=datetime(2026, 7, 30, 8, 0, tzinfo=ET)
    )
    result = overnight_events.run_opening_watch(
        cfg, conn, now=datetime(2026, 7, 30, 9, 40, tzinfo=ET), send=False,
        snapshots=[{
            "ticker": "MSFT", "price": 437, "previous_close": 392,
            "change_pct": 11.5, "change_5m_pct": 1.0,
            "relative_volume": 2.4, "relative_volume_status": "AVAILABLE",
            "distance_from_vwap_pct": 1.1,
            "as_of": "2026-07-30T09:40:00-04:00", "source": "test",
        }],
    )
    row = next(row for row in overnight_events.active_rows(
        cfg, conn, now=datetime(2026, 7, 30, 9, 41, tzinfo=ET)
    ) if row["ticker"] == "MSFT")
    assert result["eligible_events"] == 0
    assert row["action_state"] == "NO_CHASE"


def test_overnight_quote_poll_is_bounded_and_rotates_non_sticky_names():
    cfg = _cfg()
    cfg.strategy["event_monitor"]["overnight"]["quote_tickers_per_run"] = 20
    conn = _conn()
    for index in range(40):
        _calendar(conn, f"T{index:02d}")
    now = datetime(2026, 7, 30, 8, 0, tzinfo=ET)
    db.set_setting(
        conn, "overnight_bulk_calendar_checked",
        now.replace(tzinfo=None).isoformat(timespec="seconds"),
    )
    calls: list[str] = []

    def quote(ticker, now):
        calls.append(ticker)
        return {
            "status": "ok", "price": 100.0, "previous_close": 100.0,
            "gap_pct": 0.0, "as_of": now.isoformat(), "freshness": "FRESH",
            "session": "PRE_MARKET", "source": "test",
        }

    first = overnight_events.run_watch(
        cfg, conn, now=now, send=False, items_by_ticker={},
        quote_fetcher=quote,
    )
    first_batch = calls.copy()
    calls.clear()
    second = overnight_events.run_watch(
        cfg, conn, now=now, send=False, items_by_ticker={},
        quote_fetcher=quote,
    )
    second_batch = calls.copy()
    assert first["queued"] == 20
    assert second["queued"] == 20
    assert len(first_batch) == len(second_batch) == 20
    assert first_batch[:4] == second_batch[:4]
    assert first_batch[4:] != second_batch[4:]


def test_opening_fetch_is_limited_to_priority_universe(monkeypatch):
    cfg = _cfg()
    cfg.strategy["event_monitor"]["overnight"]["opening_priority_limit"] = 12
    conn = _conn()
    for index in range(20):
        _calendar(conn, f"T{index:02d}")
    overnight_events.queue_calendar_events(
        cfg, conn, now=datetime(2026, 7, 30, 8, 0, tzinfo=ET)
    )
    requested = []

    def fetch(_cfg, tickers, now):
        requested.extend(tickers)
        return {"status": "empty", "provider": "test", "snapshots": []}

    monkeypatch.setattr("services.intraday_data.fetch_snapshots", fetch)
    result = overnight_events.run_opening_watch(
        cfg, conn, provider=None,
        now=datetime(2026, 7, 30, 9, 40, tzinfo=ET), send=False,
    )
    assert result["events_seen"] == 0
    assert len(requested) == 12


def test_critical_opening_event_can_use_reserved_llm_quota(monkeypatch):
    cfg = _cfg()
    cfg.strategy["event_monitor"]["rollout_stage"] = "live"
    cfg.openrouter_api_key = "test"
    conn = _conn()
    for index in range(3):
        event_id, _ = db.save_market_event(conn, {
            "event_kind": "news", "ticker": f"G{index}",
            "modes_json": '["speculative"]', "event_type": "contract",
            "severity": "high", "headline": "test", "url": None,
            "source": "test", "occurred_at": None, "payload_json": "{}",
            "fingerprint": f"general-{index}", "gate_status": "eligible",
            "trigger_reason": "test",
        })
        trigger = db.start_event_trigger_run(
            conn, event_id=event_id, ticker=f"G{index}", modes_json='["speculative"]',
            rollout_stage="live", llm_requested=True, priority_class="general",
        )
        db.finish_event_trigger_run(conn, trigger, status="no_candidate")

    calls = []
    monkeypatch.setattr(
        "services.routine.event_trigger",
        lambda *args, **kwargs: calls.append(kwargs) or {
            "run_id": 1, "candidates": [], "sent": [], "ai_status": {"status": "applied"}
        },
    )
    event = {
        "ticker": "META", "modes": ["opportunity"],
        "modes_json": '["opportunity"]', "severity": "critical",
        "payload": {"review_priority": "critical"},
    }
    critical_id, _ = db.save_market_event(conn, {
        "event_kind": "opening", "ticker": "META",
        "modes_json": '["opportunity"]', "event_type": "post_earnings_reclaim",
        "severity": "critical", "headline": "test", "url": None,
        "source": "test", "occurred_at": None, "payload_json": "{}",
        "fingerprint": "critical-meta", "gate_status": "eligible",
        "trigger_reason": "test",
    })
    result = event_monitor._dispatch(cfg, conn, critical_id, event, provider=None)
    assert result["status"] == "no_candidate"
    assert len(calls) == 1


def test_general_news_cooldown_does_not_block_critical_opening_review(monkeypatch):
    cfg = _cfg()
    cfg.strategy["event_monitor"]["rollout_stage"] = "live"
    cfg.openrouter_api_key = "test"
    conn = _conn()
    general_id, _ = db.save_market_event(conn, {
        "event_kind": "news", "ticker": "META",
        "modes_json": '["opportunity"]', "event_type": "earnings",
        "severity": "high", "headline": "earnings released", "url": None,
        "source": "test", "occurred_at": None, "payload_json": "{}",
        "fingerprint": "meta-general-news", "gate_status": "eligible",
        "trigger_reason": "test",
    })
    general_trigger = db.start_event_trigger_run(
        conn, event_id=general_id, ticker="META",
        modes_json='["opportunity"]', rollout_stage="live",
        llm_requested=True, priority_class="general",
    )
    db.finish_event_trigger_run(conn, general_trigger, status="no_candidate")

    calls = []
    monkeypatch.setattr(
        "services.routine.event_trigger",
        lambda *args, **kwargs: calls.append(kwargs) or {
            "run_id": 1, "candidates": [], "sent": [],
            "ai_status": {"status": "applied"},
        },
    )
    critical = {
        "ticker": "META", "modes": ["opportunity"],
        "modes_json": '["opportunity"]', "severity": "critical",
        "payload": {"review_priority": "critical"},
    }
    critical_id, _ = db.save_market_event(conn, {
        "event_kind": "opening", "ticker": "META",
        "modes_json": '["opportunity"]', "event_type": "post_earnings_reclaim",
        "severity": "critical", "headline": "opening reclaim", "url": None,
        "source": "test", "occurred_at": None, "payload_json": "{}",
        "fingerprint": "meta-critical-opening", "gate_status": "eligible",
        "trigger_reason": "test",
    })
    result = event_monitor._dispatch(
        cfg, conn, critical_id, critical, provider=None
    )
    assert result["status"] == "no_candidate"
    assert len(calls) == 1
