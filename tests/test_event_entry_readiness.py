from datetime import datetime
from zoneinfo import ZoneInfo

from app.config import Config
from services import armed_watch, db, event_calendar, opportunity, trade_signals


NY = ZoneInfo("America/New_York")


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _earnings(conn, ticker: str, event_date: str) -> None:
    db.save_calendar_event(conn, {
        "ticker": ticker, "event_type": "earnings", "event_date": event_date,
        "event_time": None, "source": "test", "confidence": "high", "payload": {},
        "fingerprint": f"earnings:{ticker}:{event_date}",
    })


def test_nvo_regression_event_block_caps_readiness_and_removes_precise_plan():
    cfg = Config(load_env=False)
    conn = _conn()
    now = datetime(2026, 8, 3, 10, 0, tzinfo=NY)  # Monday
    db.set_setting(conn, "calendar_checked:NVO", now.replace(tzinfo=None).isoformat())
    db.set_setting(conn, "calendar_ok:NVO", "1")
    _earnings(conn, "NVO", "2026-08-05")  # two trading days away
    risk = event_calendar.risk_for_ticker(cfg, conn, "NVO", "opportunity", now=now)

    signal = trade_signals.TradeSignal(
        ticker="NVO", mode="opportunity", action="armed_watch", amount_usd=20,
        score=85, confidence=85, horizon="1-6 months", thesis=["quality dip"], risks=[],
        entry_price=47.075, entry_tiers={
            "aggressive": 47.075, "preferred": 46.1335, "confirmation": 47.5458,
        },
        idea_quality_score=85, entry_quality_score=90,
        confidence_breakdown={"risk": 100, "entry": 90},
        ai_review_details={"valuation_context": {"status": "UNAVAILABLE"}},
    )
    trade_signals.apply_event_risk_and_entry_consistency(signal, risk)

    assert risk["hard_block"] is True
    assert signal.action == "armed_watch"
    assert signal.event_context["event_state"] == "EVENT_BLOCKED"
    assert signal.activation_allowed is False
    assert signal.precision_allowed is False
    assert signal.levels_status == "PRE_EVENT"
    assert signal.entry_quality_score <= 35
    assert signal.risk_control_quality_score < 100
    assert "tier-specific reward/risk unavailable" in signal.data_integrity_audit["consistency"]["issues"]
    text = trade_signals.render_telegram(signal)
    assert "Status: EVENT BLOCKED" in text
    assert "Activation allowed: NO" in text
    assert "R:R: UNAVAILABLE UNTIL POST-EVENT RECALCULATION" in text
    assert "current entry if setup holds" not in text


def test_earnings_readiness_policy_uses_trading_sessions_not_calendar_days():
    cfg = Config(load_env=False)
    conn = _conn()
    friday = datetime(2026, 8, 7, 10, 0, tzinfo=NY)
    db.set_setting(conn, "calendar_checked:NVO", friday.replace(tzinfo=None).isoformat())
    db.set_setting(conn, "calendar_ok:NVO", "1")
    _earnings(conn, "NVO", "2026-08-10")  # Monday, one trading day away

    risk = event_calendar.risk_for_ticker(cfg, conn, "NVO", "opportunity", now=friday)

    assert risk["event_policy"]["event_trading_days"] == 1
    assert risk["event_policy"]["readiness_cap"] == 20
    assert risk["event_policy"]["activation_allowed"] is False


def test_fresh_post_earnings_opening_can_use_narrow_fast_lane_only():
    cfg = Config(load_env=False)
    conn = _conn()
    now = datetime(2026, 7, 30, 9, 45, tzinfo=NY)
    db.set_setting(conn, "calendar_checked:META", now.replace(tzinfo=None).isoformat())
    db.set_setting(conn, "calendar_ok:META", "1")
    event_id, _ = db.save_calendar_event(conn, {
        "ticker": "META", "event_type": "earnings", "event_date": "2026-07-29",
        "event_time": "amc", "source": "test", "confidence": "high", "payload": {},
        "fingerprint": "earnings:META:2026-07-29",
    })
    event = {
        "event_kind": "opening", "event_type": "post_earnings_reclaim",
        "severity": "critical", "ticker": "META",
        "payload": {
            "calendar_event_id": event_id, "post_earnings_fast_lane": True,
            "opening_confirmation": {
                "fresh": True, "above_vwap": True, "positive_5m": True, "no_chase": True,
            },
        },
    }
    quotes = {"META": {"calendar_ticker": "META"}}
    result = event_calendar.apply_risks(
        cfg, conn, {"buy_candidates": []}, [], quotes, now=now,
        fast_lane_event=event,
    )
    risk = result["speculative:META"]
    assert risk["hard_block"] is False
    assert risk["event_policy"]["event_state"] == "POST_EARNINGS_FAST_LANE"
    assert risk["event_policy"]["activation_allowed"] is True
    assert risk["event_policy"]["readiness_cap"] == 70.0

    event["payload"]["opening_confirmation"]["no_chase"] = False
    blocked = event_calendar.apply_risks(
        cfg, conn, {"buy_candidates": []}, [], quotes, now=now,
        fast_lane_event=event,
    )["speculative:META"]
    assert blocked["hard_block"] is False
    assert blocked["event_policy"]["event_state"] == "READY_FOR_RECALCULATION"
    conn.close()


def test_post_event_lifecycle_never_rearms_old_levels(monkeypatch):
    cfg = Config(load_env=False)
    conn = _conn()
    now = datetime(2026, 8, 6, 10, 0, tzinfo=NY)
    watch_id, _ = db.upsert_armed_watch(conn, {
        "ticker": "NVO", "mode": "opportunity", "setup_type": "quality dip",
        "created_at": "2026-08-03T10:00:00", "expires_at": "2026-08-17T10:00:00",
        "conditions": {"pullback": {"price": 46.13}},
        "preferred_entry": 46.13, "confirmation_entry": 47.55,
        "stop_level": 44.0, "targets": [50.0],
    })
    monkeypatch.setattr(event_calendar, "risk_for_ticker", lambda *a, **k: {
        "calendar_status": "AVAILABLE", "reason": "earnings completed",
        "event_policy": {
            "event_state": "READY_FOR_RECALCULATION", "levels_status": "STALE",
            "event_block": True, "activation_allowed": False,
        },
    })

    result = armed_watch.reconcile_event_lifecycle(cfg, conn, now=now)
    row = db.armed_watch_by_id(conn, watch_id)

    assert result[armed_watch.READY_FOR_RECALCULATION] == 1
    assert row["status"] == armed_watch.READY_FOR_RECALCULATION
    assert "rebuild" in row["trigger_reason"]
    assert (db.armed_watches(conn, status="WATCHING", limit=10)) == []
    assert armed_watch.reconcile_event_lifecycle(cfg, conn, now=now)[
        armed_watch.READY_FOR_RECALCULATION
    ] == 0


def test_levels_stale_when_price_has_left_old_confirmation():
    cfg = Config(load_env=False)
    conn = _conn()
    watch_id, _ = db.upsert_armed_watch(conn, {
        "ticker": "NVO", "mode": "opportunity", "setup_type": "quality dip",
        "created_at": "2026-08-03T10:00:00", "expires_at": "2026-08-17T10:00:00",
        "conditions": {}, "preferred_entry": 46.13, "confirmation_entry": 47.55,
        "stop_level": 44.0, "targets": [50.0],
    })
    row = db.armed_watch_by_id(conn, watch_id)

    reason = armed_watch._levels_stale(
        row, 51.0, datetime(2026, 8, 3, 12, 0, tzinfo=NY), cfg.armed_watch_cfg,
    )

    assert reason is not None
    assert "beyond confirmation" in reason


def test_delayed_13f_is_ownership_context_not_entry_timing():
    assert opportunity._ownership_timing_signal({
        "source": "sec_13f", "filed_at": "2026-05-15T12:00:00",
    }, today=datetime(2026, 8, 3).date()) is False
    assert opportunity._ownership_timing_signal({
        "source": "sec_form4", "filed_at": "2026-07-20T12:00:00",
        "transaction_context": "OPEN_MARKET", "timing_signal_eligible": True,
    }, today=datetime(2026, 8, 3).date()) is True
