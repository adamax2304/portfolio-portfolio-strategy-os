import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from services import armed_watch, db, manual_equity_watches
from services.prices import Quote


NY = ZoneInfo("America/New_York")


class _Cfg:
    strategy = {
        "armed_watch": {"enabled": True, "max_watches_per_cycle": 50},
        "manual_equity_armed_watch": {
            "enabled": True,
            "plans": {
                "AMZN": {
                    "enabled": True, "direction": "long", "expiry_hours": 48,
                    "setup_type": "AMZN pullback", "entry": {"zone_low": 263.5, "zone_high": 264.8},
                    "stop_level": 260.9, "targets": [270.7, 273.9],
                },
                "AAPL": {
                    "enabled": True, "direction": "short", "expiry_hours": 48,
                    "setup_type": "AAPL rejection", "entry": {"zone_low": 311.0, "zone_high": 312.0},
                    "stop_level": 314.3, "targets": [305.4, 300.8],
                },
            },
        },
    }
    telegram_token = "token"
    allowed_chat_id = 123

    @property
    def armed_watch_cfg(self):
        return self.strategy["armed_watch"]

    @property
    def manual_equity_armed_watch_cfg(self):
        return self.strategy["manual_equity_armed_watch"]

    @property
    def event_calendar_cfg(self):
        return {"enabled": False}

    def is_telegram_ready(self):
        return True


class _Provider:
    cache_dir = None

    def __init__(self, quote):
        self.quote = quote

    def get_quote(self, ticker, use_cache=True):
        return self.quote

    def get_ohlc_history(self, ticker, use_cache=True):
        return pd.DataFrame()


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.save_global_market_risk_snapshot(conn, {
        "regime": "NORMAL", "global_score": 10,
        "policy": {"speculative_size_multiplier": 1.0,
                   "new_speculative_entries": "ALLOWED",
                   "breakout_entries": "ALLOWED"},
    })
    return conn


def _session(price, direction_15m, direction_1h, *, open_price, high, low, close):
    return {
        "ready": True, "price": price, "direction_15m": direction_15m,
        "direction_1h": direction_1h,
        "last_bar": {"open": open_price, "high": high, "low": low, "close": close},
    }


def test_manual_equity_watches_seed_idempotently_with_directional_levels():
    cfg, conn = _Cfg(), _conn()
    when = datetime(2026, 7, 31, 9, 30, tzinfo=NY)
    first = manual_equity_watches.seed_armed_watches(cfg, conn, created_at=when)
    second = manual_equity_watches.seed_armed_watches(cfg, conn, created_at=when)

    assert [(item["ticker"], item["direction"], item["created"]) for item in first] == [
        ("AMZN", "long", True), ("AAPL", "short", True),
    ]
    assert all(item["created"] is False for item in second)
    assert len(db.armed_watches(conn, status="WATCHING")) == 2


def test_terminal_manual_plan_is_not_recreated_without_new_reviewed_levels():
    cfg, conn = _Cfg(), _conn()
    manual_equity_watches.seed_armed_watches(cfg, conn)
    row = next(item for item in db.armed_watches(conn) if item["ticker"] == "AMZN")
    db.update_armed_watch_check(
        conn, int(row["id"]), last_price=264.0,
        checked_at="2026-07-31T10:00:00+00:00", status=armed_watch.TRIGGERED,
    )

    seeded = manual_equity_watches.seed_armed_watches(cfg, conn)

    assert next(item for item in seeded if item["ticker"] == "AMZN")["created"] is False
    amzn_rows = [item for item in db.armed_watches(conn, status=None) if item["ticker"] == "AMZN"]
    assert len(amzn_rows) == 1
    assert amzn_rows[0]["status"] == armed_watch.TRIGGERED


def test_manual_equity_watch_persists_manual_spec_origin():
    cfg, conn = _Cfg(), _conn()
    manual_equity_watches.seed_armed_watches(cfg, conn)
    row = next(item for item in db.armed_watches(conn) if item["ticker"] == "AMZN")
    conditions = json.loads(row["conditions_json"])

    assert conditions["origin"] == "MANUAL_SPEC"
    assert conditions["validation"]["spec_origin"] == "MANUAL_SPEC"


def test_reviewed_post_event_manual_plan_rearms_same_row_without_duplication():
    cfg, conn = _Cfg(), _conn()
    cfg.strategy["manual_equity_armed_watch"]["plans"]["AMZN"].update({
        "post_event_reviewed": True, "post_event_event_date": "2026-07-30",
    })
    manual_equity_watches.seed_armed_watches(cfg, conn)
    row = next(item for item in db.armed_watches(conn) if item["ticker"] == "AMZN")
    db.update_armed_watch_check(
        conn, int(row["id"]), last_price=None, checked_at="2026-07-31T08:00:00",
        status=armed_watch.READY_FOR_RECALCULATION,
    )

    seeded = manual_equity_watches.seed_armed_watches(cfg, conn)
    refreshed = db.armed_watch_by_id(conn, int(row["id"]))

    assert next(item for item in seeded if item["ticker"] == "AMZN")["created"] is False
    assert refreshed["status"] == armed_watch.WATCHING
    assert len([item for item in db.armed_watches(conn, status=None) if item["ticker"] == "AMZN"]) == 1


def test_event_blocked_manual_plan_is_refreshed_without_duplicate_or_rearm():
    cfg, conn = _Cfg(), _conn()
    manual_equity_watches.seed_armed_watches(cfg, conn)
    row = next(item for item in db.armed_watches(conn) if item["ticker"] == "AMZN")
    db.update_armed_watch_check(
        conn, int(row["id"]), last_price=None, checked_at="2026-07-31T08:00:00",
        status=armed_watch.EVENT_BLOCKED, trigger_reason="event block active",
    )

    seeded = manual_equity_watches.seed_armed_watches(cfg, conn)
    refreshed = db.armed_watch_by_id(conn, int(row["id"]))

    assert next(item for item in seeded if item["ticker"] == "AMZN")["created"] is False
    assert refreshed["status"] == armed_watch.EVENT_BLOCKED
    assert len([item for item in db.armed_watches(conn, status=None) if item["ticker"] == "AMZN"]) == 1


def test_reviewed_post_event_plan_stays_watching_but_default_plan_requires_recalculation(monkeypatch):
    cfg, conn = _Cfg(), _conn()
    cfg.strategy["manual_equity_armed_watch"]["plans"]["AMZN"].update({
        "post_event_reviewed": True, "post_event_event_date": "2026-07-30",
    })
    manual_equity_watches.seed_armed_watches(cfg, conn)
    policy = {
        "event_state": armed_watch.READY_FOR_RECALCULATION,
        "event_date": "2026-07-30", "event_block": True,
        "levels_status": "STALE", "activation_allowed": False,
        "precise_entry_allowed": False,
    }
    monkeypatch.setattr(armed_watch.event_calendar, "risk_for_ticker", lambda *a, **k: {
        "event_policy": policy, "calendar_status": "AVAILABLE", "reason": None,
    })

    armed_watch.reconcile_event_lifecycle(
        cfg, conn, now=datetime(2026, 7, 31, 8, 0, tzinfo=NY)
    )

    amzn = next(item for item in db.armed_watches(conn, status=None) if item["ticker"] == "AMZN")
    aapl = next(item for item in db.armed_watches(conn, status=None) if item["ticker"] == "AAPL")
    assert amzn["status"] == armed_watch.WATCHING
    assert aapl["status"] == armed_watch.READY_FOR_RECALCULATION


def test_manual_short_requires_fresh_rejection_inside_entry_zone():
    cfg, conn = _Cfg(), _conn()
    manual_equity_watches.seed_armed_watches(cfg, conn)
    row = next(item for item in db.armed_watches(conn) if item["ticker"] == "AAPL")
    quote = Quote(ticker="AAPL", ok=True, price=311.4)
    live = {"live_price": 311.4, "freshness": "FRESH", "conflict": None}

    reason = armed_watch._activation(
        row, quote, live, pd.DataFrame(),
        session_setup=_session(311.4, "down", "unavailable", open_price=311.8,
                               high=312.0, low=311.2, close=311.4),
    )
    assert reason == "Fresh bounce entered the zone and was rejected"
    assert armed_watch._activation(
        row, quote, live, pd.DataFrame(),
        session_setup=_session(311.4, "up", "unavailable", open_price=311.2,
                               high=311.8, low=311.1, close=311.4),
    ) is None
    rendered = armed_watch.render_activation(row, 311.4, reason)
    assert "MANUAL SPEC ENTRY READY" in rendered
    assert "Direction: SHORT" in rendered
    assert "Manual SHORT entry decision" in rendered
    assert "Automatic trade: NO" in rendered


def test_manual_long_monitor_sends_only_after_fresh_reclaim(monkeypatch):
    cfg, conn = _Cfg(), _conn()
    manual_equity_watches.seed_armed_watches(cfg, conn)
    provider = _Provider(Quote(ticker="AMZN", ok=True, price=264.0))
    monkeypatch.setattr(
        armed_watch, "_opening_range_setup",
        lambda *args, **kwargs: _session(264.0, "up", "unavailable", open_price=263.8,
                                         high=264.3, low=263.5, close=264.0),
    )
    result = armed_watch.run_monitor(
        cfg, conn, provider, send=False,
        now=datetime(2026, 7, 31, 10, 0, tzinfo=NY),
        context_builder=lambda *args, **kwargs: {
            "live_price": 264.0, "freshness": "FRESH", "conflict": None,
        },
    )

    assert [(item["ticker"], item["sent"]) for item in result["triggered"]] == [("AMZN", False)]
    assert db.armed_watch_by_id(conn, 1)["status"] == "TRIGGERED"
    assert conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"] == 0


def test_manual_plan_far_from_zone_does_not_consume_fresh_intraday_check(monkeypatch):
    cfg, conn = _Cfg(), _conn()
    manual_equity_watches.seed_armed_watches(cfg, conn)
    provider = _Provider(Quote(ticker="AMZN", ok=True, price=250.0))
    calls = []
    monkeypatch.setattr(
        armed_watch, "_opening_range_setup",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    result = armed_watch.run_monitor(
        cfg, conn, provider, send=False,
        now=datetime(2026, 7, 31, 10, 0, tzinfo=NY),
        context_builder=lambda *args, **kwargs: {
            "live_price": 250.0, "freshness": "FRESH", "conflict": None,
        },
    )

    assert result["triggered"] == []
    assert calls == []
    row = db.armed_watch_by_id(conn, 1)
    assert row["status"] == "WATCHING"
    assert row["last_price"] == 250.0


def test_manual_reclaim_plan_requires_level_and_vwap_confirmation():
    cfg, conn = _Cfg(), _conn()
    cfg.strategy["manual_equity_armed_watch"]["plans"]["AMZN"]["entry"].update({
        "kind": "pullback_reclaim", "reclaim_level": 264.5, "require_above_vwap": True,
    })
    manual_equity_watches.seed_armed_watches(cfg, conn)
    row = next(item for item in db.armed_watches(conn) if item["ticker"] == "AMZN")
    quote = Quote(ticker="AMZN", ok=True, price=264.4)
    live = {"live_price": 264.4, "freshness": "FRESH", "conflict": None}
    base = _session(264.4, "up", "unavailable", open_price=264.0,
                    high=264.7, low=263.6, close=264.4)
    base["vwap"] = 264.1
    assert armed_watch._activation(row, quote, live, pd.DataFrame(), session_setup=base) is None

    confirmed = _session(264.6, "up", "unavailable", open_price=264.2,
                         high=264.8, low=263.8, close=264.6)
    confirmed["vwap"] = 264.4
    assert armed_watch._activation(row, quote, live, pd.DataFrame(), session_setup=confirmed) == (
        "Fresh pullback held the zone and reclaimed the configured entry level"
    )


def test_manual_breakdown_retest_requires_fresh_failed_retest_below_level():
    cfg, conn = _Cfg(), _conn()
    cfg.strategy["manual_equity_armed_watch"]["plans"]["AAPL"] = {
        "enabled": True, "direction": "short", "expiry_hours": 48,
        "setup_type": "AAPL breakdown retest",
        "entry": {"kind": "breakdown_retest", "zone_low": 311.0, "zone_high": 312.0,
                  "breakdown_level": 312.0, "require_below_vwap": True},
        "stop_level": 314.3, "targets": [305.4, 300.8],
    }
    manual_equity_watches.seed_armed_watches(cfg, conn)
    row = next(item for item in db.armed_watches(conn) if item["ticker"] == "AAPL")
    quote = Quote(ticker="AAPL", ok=True, price=311.4)
    live = {"live_price": 311.4, "freshness": "FRESH", "conflict": None}

    no_retest = _session(311.4, "down", "unavailable", open_price=311.8,
                         high=311.9, low=311.2, close=311.4)
    no_retest["vwap"] = 311.7
    assert armed_watch._activation(row, quote, live, pd.DataFrame(), session_setup=no_retest) is None

    rejected = _session(311.4, "down", "unavailable", open_price=312.1,
                        high=312.2, low=311.2, close=311.4)
    rejected["vwap"] = 311.7
    assert armed_watch._activation(row, quote, live, pd.DataFrame(), session_setup=rejected) == (
        "Fresh breakdown was retested and rejected below the configured level"
    )
