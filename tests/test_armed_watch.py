from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from services import armed_watch, db, digest, mexc_stock_futures
from services.prices import Quote


NY = ZoneInfo("America/New_York")


def _current_momentum_validation(**overrides):
    value = {
        "data_integrity_version": 26,
        "spec_style": "MOMENTUM",
        "event_safety_contract": "momentum_event_v1",
        "require_explicit_event_check": True,
        "event_check": {"status": "NO_MATERIAL_EVENT_RISK", "checked": True},
        "require_agent_review_for_entry_ready": True,
        "agent_pipeline_status": "applied",
    }
    value.update(overrides)
    return value


class _Cfg:
    strategy = {
        "armed_watch": {
            "enabled": True,
            "support_tolerance_pct": 1.0,
            "breakout_min_volume_ratio": 1.25,
            "require_agent_review_for_entry_ready": True,
            "max_watches_per_cycle": 50,
            "expiry_days_by_mode": {
                "core": 30, "opportunity": 14, "speculative": 7,
            },
        },
        "mexc_stock_futures": {
            "offsession_spec": {"enabled": True, "max_watches_per_cycle": 20},
        },
    }
    telegram_token = "token"
    allowed_chat_id = 123

    @property
    def armed_watch_cfg(self):
        return self.strategy["armed_watch"]

    @property
    def event_calendar_cfg(self):
        return {"enabled": False}

    @property
    def mexc_stock_futures_cfg(self):
        return self.strategy["mexc_stock_futures"]

    def is_telegram_ready(self):
        return True


class _Provider:
    cache_dir = None

    def __init__(self, quote, frame=None):
        self.quote = quote
        self.frame = frame

    def get_quote(self, ticker, use_cache=True):
        return self.quote

    def get_ohlc_history(self, ticker, use_cache=True):
        return self.frame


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


def _signal(**overrides):
    value = {
        "ticker": "AVGO", "mode": "speculative", "action": "armed_watch",
        "setup_type": "AI semiconductor pullback",
        "entry_price": 380.0,
        "entry_tiers": {"preferred": 374.76, "confirmation": 386.23},
        "stop_price": 360.0, "target_prices": [400.0, 420.0],
        "ai_review_details": {
            "decision_trace": {"agent_pipeline_status": "applied"},
            "require_explicit_event_check": True,
            "event_check": {"status": "NO_MATERIAL_EVENT_RISK", "checked": True},
            "trade_construction": {"direction": "long"},
        },
    }
    supplied_details = overrides.pop("ai_review_details", None)
    if supplied_details is not None:
        value["ai_review_details"].update(supplied_details)
        if "decision_trace" in supplied_details:
            value["ai_review_details"]["decision_trace"] = {
                "agent_pipeline_status": "applied",
                **supplied_details["decision_trace"],
            }
    value.update(overrides)
    return value


def test_passed_breakout_event_does_not_invalidate_current_entry():
    signal = _signal(
        setup_type="Opening Range Breakout", entry_price=49.055,
        entry_tiers={"preferred": 49.055}, breakout_event={"level": 49.0},
        stop_price=47.83, target_prices=[51.26],
    )

    assert armed_watch._entry_levels(signal) == (49.055, None)
    assert armed_watch.activation_contract_status(_Cfg(), signal)["valid"] is True


def _frame(open_price=373.0, low=372.0, close=374.0):
    return pd.DataFrame(
        [{"open": open_price, "high": 376.0, "low": low,
          "close": close, "volume": 1_000_000}]
    )


def _live(price, *, conflict=None, freshness="FRESH"):
    def build(*args, **kwargs):
        return {
            "source": "test", "live_price": price, "timestamp": 1,
            "data_age_seconds": 5, "session": "REGULAR",
            "freshness": freshness, "conflict": conflict,
        }
    return build


def test_armed_watch_dedup_and_pullback_trigger_sends_review(monkeypatch):
    conn = _conn()
    cfg = _Cfg()
    first = armed_watch.sync_signal(cfg, conn, _signal())
    second = armed_watch.sync_signal(cfg, conn, _signal())
    assert first == (1, True)
    assert second == (1, False)
    assert len(db.armed_watches(conn, status="WATCHING")) == 1

    sent = []
    monkeypatch.setattr(
        digest, "send_to_telegram",
        lambda token, chat_id, text: sent.append(text) or True,
    )
    provider = _Provider(
        Quote(ticker="AVGO", ok=True, price=374.0, volume_ratio=1.0),
        _frame(),
    )
    result = armed_watch.run_monitor(
        cfg, conn, provider, send=True,
        now=datetime(2026, 7, 27, 11, 0, tzinfo=NY),
        context_builder=_live(374.0),
    )

    assert result["status"] == "ok"
    assert len(result["triggered"]) == 1
    assert result["llm_api_calls"] == 0
    assert result["automatic_trades"] == 0
    row = db.armed_watch_by_id(conn, 1)
    assert row["status"] == "TRIGGERED"
    assert "Pullback" in row["trigger_reason"]
    assert "AUTO SPEC ENTRY READY" in sent[0]
    assert "Manual LONG entry decision" in sent[0]
    assert conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"] == 0


def test_warm_watch_is_persisted_for_research_but_never_price_activated(monkeypatch):
    conn = _conn()
    cfg = _Cfg()
    signal = _signal(ai_review_details={
        "watch_stage": "WARM",
        "decision_trace": {"agent_pipeline_status": "pending_warm_watch"},
        "event_check": {"status": "PENDING_RESEARCH", "checked": False},
    })
    contract = armed_watch.activation_contract_status(cfg, signal)
    assert contract["valid"] is True
    assert contract["persistable"] is True
    assert contract["activation_ready"] is False
    assert contract["status"] == "WARM_RESEARCH_ONLY"
    assert "RESEARCH_REVIEW_PENDING" in contract["activation_blockers"]
    assert armed_watch.sync_signal(cfg, conn, signal) == (1, True)

    sent = []
    monkeypatch.setattr(digest, "send_to_telegram", lambda *args: sent.append(args) or True)
    result = armed_watch.run_monitor(
        cfg, conn,
        _Provider(Quote(ticker="AVGO", ok=True, price=374.0, volume_ratio=2.0), _frame()),
        send=True, now=datetime(2026, 7, 27, 11, 0, tzinfo=NY),
        context_builder=_live(374.0),
    )

    assert result["triggered"] == []
    assert sent == []
    assert db.armed_watch_by_id(conn, 1)["status"] == "WATCHING"


def test_legacy_momentum_warm_watch_is_cancelled_but_swing_and_manual_are_preserved():
    conn = _conn()
    cfg = _Cfg()
    automatic = _signal(ticker="AUTO", setup_type="automatic warm", ai_review_details={
        "watch_stage": "WARM",
        "spec_origin": "AUTO_SWING",
        "decision_trace": {"agent_pipeline_status": "pending_warm_watch"},
        "event_check": {"status": "PENDING_RESEARCH", "checked": False},
    })
    manual = _signal(ticker="MANUAL", setup_type="manual warm", ai_review_details={
        "watch_stage": "WARM",
        "spec_origin": "MANUAL_SWING",
        "decision_trace": {"agent_pipeline_status": "pending_warm_watch"},
        "event_check": {"status": "PENDING_RESEARCH", "checked": False},
    })
    swing = _signal(ticker="SWING", setup_type="swing warm", ai_review_details={
        "watch_stage": "WARM",
        "spec_origin": "AUTO_SWING",
        "spec_style": "SWING",
        "decision_trace": {"agent_pipeline_status": "pending_warm_watch"},
        "event_check": {"status": "PENDING_RESEARCH", "checked": False},
    })
    auto_id, _ = armed_watch.sync_signal(cfg, conn, automatic)
    manual_id, _ = armed_watch.sync_signal(cfg, conn, manual)
    swing_id, _ = armed_watch.sync_signal(cfg, conn, swing)

    assert db.cancel_unreviewed_auto_spec_watches(conn) == [auto_id]
    assert db.armed_watch_by_id(conn, auto_id)["status"] == "CANCELLED"
    assert db.armed_watch_by_id(conn, manual_id)["status"] == "WATCHING"
    assert db.armed_watch_by_id(conn, swing_id)["status"] == "WATCHING"


def test_speculative_activation_contract_rejects_missing_setup_and_invalid_short_geometry():
    conn = _conn()
    cfg = _Cfg()
    missing_setup = _signal(setup_type="None")
    status = armed_watch.activation_contract_status(cfg, missing_setup)
    assert status["valid"] is False
    assert status["reason_code"] == "MISSING_STRUCTURAL_SETUP"
    assert armed_watch.sync_signal(cfg, conn, missing_setup) is None

    invalid_short = _signal(
        entry_tiers={"aggressive": 100.0, "confirmation": 105.0},
        stop_price=103.0, target_prices=[94.0],
        ai_review_details={"trade_construction": {"direction": "short"}},
    )
    status = armed_watch.activation_contract_status(cfg, invalid_short)
    assert status["valid"] is False
    assert status["reason_code"] == "INVALID_SHORT_GEOMETRY"
    assert armed_watch.sync_signal(cfg, conn, invalid_short) is None

    valid_short = _signal(
        entry_tiers={"aggressive": 100.0, "confirmation": 98.0},
        stop_price=103.0, target_prices=[94.0],
        ai_review_details={"trade_construction": {"direction": "short"}},
    )
    assert armed_watch.activation_contract_status(cfg, valid_short)["valid"] is True
    assert armed_watch.sync_signal(cfg, conn, valid_short) == (1, True)


def test_equity_monitor_ignores_crypto_watches_and_does_not_expire_them():
    conn = _conn()
    cfg = _Cfg()
    armed_watch.sync_signal(cfg, conn, _signal())
    crypto_id, _ = db.upsert_armed_watch(conn, {
        "ticker": "CRYPTO:BTCUSDT", "mode": "speculative",
        "setup_type": "Crypto BTC pullback reclaim",
        "created_at": "2026-07-27T00:00:00+00:00",
        "expires_at": "2026-07-27T09:00:00+00:00",
        "conditions": {}, "targets": [],
    })
    provider = _Provider(Quote(ticker="AVGO", ok=True, price=374.0), _frame())

    result = armed_watch.run_monitor(
        cfg, conn, provider, send=False,
        now=datetime(2026, 7, 27, 11, 0, tzinfo=NY),
        context_builder=_live(374.0),
    )

    assert result["checked"] == 1
    assert db.armed_watch_by_id(conn, crypto_id)["status"] == "WATCHING"


def test_breakout_uses_fresh_price_structure_when_volume_is_weak():
    cfg = _Cfg()
    conn = _conn()
    armed_watch.sync_signal(cfg, conn, _signal(target_prices=[430.0, 450.0]))
    weak = _Provider(
        Quote(ticker="AVGO", ok=True, price=387.0, volume_ratio=1.10),
        _frame(open_price=386.0, low=385.0, close=387.0),
    )
    result = armed_watch.run_monitor(
        cfg, conn, weak, send=False,
        now=datetime(2026, 7, 27, 12, 0, tzinfo=NY),
        context_builder=_live(387.0),
    )
    assert len(result["triggered"]) == 1
    assert "price structure" in result["triggered"][0]["reason"]


def test_conflicting_or_unavailable_data_never_triggers():
    cfg = _Cfg()
    conn = _conn()
    armed_watch.sync_signal(cfg, conn, _signal())
    provider = _Provider(
        Quote(ticker="AVGO", ok=True, price=374.0, volume_ratio=2.0),
        _frame(),
    )
    result = armed_watch.run_monitor(
        cfg, conn, provider, send=False,
        now=datetime(2026, 7, 27, 13, 0, tzinfo=NY),
        context_builder=_live(374.0, conflict={"divergence_pct": 5.0}),
    )
    assert result["triggered"] == []

    provider.quote = Quote(ticker="AVGO", ok=False)
    result = armed_watch.run_monitor(
        cfg, conn, provider, send=False,
        now=datetime(2026, 7, 27, 13, 10, tzinfo=NY),
        context_builder=_live(None),
    )
    assert result["triggered"] == []
    assert result["unavailable"] == ["AVGO"]


def test_legacy_speculative_watch_without_batch24_validation_never_triggers():
    conn = _conn()
    db.upsert_armed_watch(conn, {
        "ticker": "BAC",
        "mode": "speculative",
        "setup_type": "legacy momentum",
        "created_at": "2026-07-27T10:00:00",
        "expires_at": "2026-08-03T10:00:00",
        "conditions": {
            "pullback": {"price": 62.0, "support_tolerance_pct": 1.0},
            "breakout": {"price": 63.0, "min_volume_ratio": 1.25},
        },
        "preferred_entry": 62.0,
        "confirmation_entry": 63.0,
        "stop_level": 58.0,
        "targets": [69.0, 73.0],
    })
    row = db.armed_watch_by_id(conn, 1)

    reason = armed_watch._activation(
        row,
        Quote(ticker="BAC", ok=True, price=64.0, volume_ratio=2.0),
        {
            "live_price": 64.0,
            "freshness": "FRESH",
            "conflict": None,
        },
        _frame(open_price=63.0, low=61.5, close=64.0),
    )

    assert reason is None


def test_runtime_revalidation_quarantines_legacy_auto_watch_but_not_manual_plan():
    conn = _conn()
    db.upsert_armed_watch(conn, {
        "ticker": "BAC", "mode": "speculative", "setup_type": "legacy auto",
        "created_at": "2026-07-27T10:00:00", "expires_at": "2026-08-03T10:00:00",
        "conditions": {"validation": {"data_integrity_version": 24}},
        "preferred_entry": 62.0, "stop_level": 58.0, "targets": [69.0],
    })
    db.upsert_armed_watch(conn, {
        "ticker": "MEXC:MUSTOCK_USDT", "mode": "speculative",
        "setup_type": "manual plan", "created_at": "2026-07-27T10:00:00",
        "expires_at": "2026-08-03T10:00:00",
        "conditions": {"validation": {
            "data_integrity_version": 25, "manual_directional_plan": True,
        }},
        "preferred_entry": 100.0, "stop_level": 97.0, "targets": [106.0],
    })

    assert armed_watch.revalidate_activation_contract(conn) == 1
    assert db.armed_watch_by_id(conn, 1)["status"] == "READY_FOR_RECALCULATION"
    assert db.armed_watch_by_id(conn, 2)["status"] == "WATCHING"


def test_expiration_happens_without_market_data_check():
    cfg = _Cfg()
    conn = _conn()
    created = datetime(2026, 7, 1, 10, 0)
    db.upsert_armed_watch(conn, {
        "ticker": "AVGO", "mode": "speculative", "setup_type": "expired",
        "created_at": created.isoformat(timespec="seconds"),
        "expires_at": (created + timedelta(days=1)).isoformat(timespec="seconds"),
        "conditions": {}, "targets": [],
    })
    provider = _Provider(Quote(ticker="AVGO", ok=False))
    result = armed_watch.run_monitor(
        cfg, conn, provider, send=False,
        now=datetime(2026, 7, 27, 7, 0, tzinfo=NY),
    )
    assert result["status"] == "outside_market"
    assert result["expired"] == 1
    assert db.armed_watch_by_id(conn, 1)["status"] == "EXPIRED"
    assert db.armed_watch_by_id(conn, 1)["trigger_reason"] in {
        "WATCH_HORIZON_EXPIRED",
        "Momentum watch lacks the current event/agent activation contract",
    }


def test_expired_warm_watch_records_research_queue_reason():
    conn = _conn()
    created = datetime(2026, 7, 1, 10, 0)
    watch_id, _ = db.upsert_armed_watch(conn, {
        "ticker": "AVGO", "mode": "speculative", "setup_type": "research watch",
        "created_at": created.isoformat(timespec="seconds"),
        "expires_at": (created + timedelta(days=1)).isoformat(timespec="seconds"),
        "conditions": {"validation": {"watch_stage": "WARM"}}, "targets": [],
    })

    assert db.expire_armed_watches(
        conn, (created + timedelta(days=2)).isoformat(timespec="seconds")
    ) == 1
    row = db.armed_watch_by_id(conn, watch_id)
    assert row["status"] == "EXPIRED"
    assert row["trigger_reason"] == "RESEARCH_QUEUE_EXPIRED_BEFORE_REVIEW"


def test_activation_renderer_is_manual_review_only():
    conn = _conn()
    armed_watch.sync_signal(_Cfg(), conn, _signal())
    text = armed_watch.render_activation(
        db.armed_watch_by_id(conn, 1), 386.70, "Breakout confirmed"
    )
    assert "AUTO SPEC ENTRY READY" in text
    assert "READY FOR MANUAL DECISION" in text
    assert "Automatic trade: NO" in text
    assert "BUY" not in text


def test_activation_renderer_discloses_external_underlying_price_source():
    conn = _conn()
    armed_watch.sync_signal(_Cfg(), conn, _signal(ticker="MEXC:AMDSTOCK_USDT"))

    text = armed_watch.render_activation(
        db.armed_watch_by_id(conn, 1), 472.90, "Fresh structure confirmed",
        execution_quality={"price_source": "external_underlying"},
    )

    assert "Price source: external underlying" in text
    assert "confirm the displayed contract price" in text
    assert "MEXC SPEC ENTRY READY" in text


def test_auto_spec_entry_ready_requires_acceptable_available_tod_rvol(monkeypatch):
    conn = _conn()
    cfg = _Cfg()
    signal = _signal(ai_review_details={"spec_lane": "TECHNICAL_SPEC"})
    armed_watch.sync_signal(cfg, conn, signal)
    monkeypatch.setattr(armed_watch, "_opening_range_setup", lambda *_args, **_kwargs: {
        "ready": True,
        "price": 374.0,
        "relative_volume": 0.1,
        "direction_15m": "up",
        "direction_1h": "up",
        "last_bar": {"open": 373.0, "high": 376.0, "low": 372.0, "close": 374.0},
    })
    provider = _Provider(Quote(ticker="AVGO", ok=True, price=374.0), _frame())

    result = armed_watch.run_monitor(
        cfg, conn, provider, send=False,
        now=datetime(2026, 7, 27, 11, 0, tzinfo=NY),
        context_builder=_live(374.0),
    )

    assert result["triggered"] == []
    assert db.armed_watch_by_id(conn, 1)["status"] == "WATCHING"


def test_mexc_stock_watch_can_trigger_from_fresh_external_underlying(monkeypatch):
    """A region-blocked public MEXC quote must not suppress a valid manual alert."""
    conn = _conn()
    cfg = _Cfg()
    db.upsert_armed_watch(conn, {
        "ticker": "MEXC:AMDSTOCK_USDT", "mode": "speculative",
        "setup_type": "manual post-event pullback", "created_at": "2026-07-27T09:00:00",
        "expires_at": "2026-08-03T09:00:00",
        "conditions": {
            "pullback": {"kind": "pullback_reclaim", "reclaim_level": 101.0,
                         "require_above_vwap": True},
            "trade": {"direction": "long", "entry_zone_low": 100.0,
                      "entry_zone_high": 102.0},
            "validation": {"data_integrity_version": 25,
                           "manual_directional_plan": True,
                           "require_session_context": True,
                           "require_fresh_structure": True,
                           "minimum_rr": 1.2},
        },
        "preferred_entry": 101.0, "stop_level": 98.0, "targets": [106.0],
    })
    provider = _Provider(Quote(ticker="AMD", ok=True, price=101.2), _frame())
    monkeypatch.setattr(
        mexc_stock_futures, "active_contract_for_ticker",
        lambda *_args, **_kwargs: {"contract_size": 0.01},
    )
    monkeypatch.setattr(
        mexc_stock_futures, "fetch_execution_quality",
        lambda *_args, **_kwargs: {"status": "EXTERNAL_UNDERLYING",
                                   "activation_allowed": True,
                                   "price_source": "external_underlying"},
    )
    monkeypatch.setattr(armed_watch, "_opening_range_setup", lambda *_args, **_kwargs: {
        "ready": True, "price": 101.2, "vwap": 100.8,
        "direction_15m": "up", "direction_1h": "up",
        "last_bar": {"open": 101.0, "high": 101.5, "low": 100.9, "close": 101.2},
    })

    result = armed_watch.run_monitor(
        cfg, conn, provider, send=False,
        now=datetime(2026, 7, 27, 11, 0, tzinfo=NY),
        context_builder=_live(101.2),
    )

    assert len(result["triggered"]) == 1
    assert db.armed_watch_by_id(conn, 1)["status"] == "TRIGGERED"


def test_mexc_offsession_monitor_requires_two_closed_bars_and_emits_distinct_alert(monkeypatch):
    cfg, conn = _Cfg(), _conn()
    db.upsert_mexc_stock_futures(conn, [{
        "symbol": "MUSTOCK_USDT", "ticker": "MEXC:MUSTOCK_USDT",
        "underlying_ticker": "MU", "quote_coin": "USDT", "active": 1,
        "contract_size": 0.01, "max_leverage": 20,
    }])
    watch_id, _ = db.upsert_armed_watch(conn, {
        "ticker": "MEXC:MUSTOCK_USDT", "mode": "speculative",
        "setup_type": "MEXC off-session continuation",
        "created_at": "2026-07-25T09:00:00", "expires_at": "2026-08-01T09:00:00",
        "conditions": {
            "origin": "AUTO_SPEC", "trade": {"direction": "long"},
            "validation": _current_momentum_validation(mexc_offsession_enabled=True),
        },
        "confirmation_entry": 100.0, "stop_level": 97.0, "targets": [108.0],
    })
    monkeypatch.setattr(armed_watch, "reconcile_event_lifecycle", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(mexc_stock_futures, "fetch_offsession_market_quality", lambda *_args, **_kwargs: {
        "status": "PASS", "activation_allowed": True, "last": 102.0, "fair": 102.1,
        "bid": 101.99, "ask": 102.01, "spread_pct": 0.02,
        "fair_last_divergence_pct": 0.1,
    })
    monkeypatch.setattr(mexc_stock_futures, "build_offsession_breakout_setup", lambda *_args, **_kwargs: {
        "status": "PASS", "ready": True, "price": 102.0, "breakout_level": 100.0,
        "support_level": 100.4, "confirmation_closes": [101.0, 102.0],
        "confirmation_bars": 2, "trend_1h": "up", "extension_pct": 2.0,
    })
    sent = []
    monkeypatch.setattr(digest, "send_to_telegram", lambda *_args: sent.append(_args[-1]) or True)

    result = armed_watch.run_mexc_offsession_monitor(
        cfg, conn, send=True, now=datetime(2026, 7, 26, 8, 0, tzinfo=NY)
    )

    assert result["automatic_trades"] == 0
    assert result["status"] == "external_underlying_required"
    assert result["triggered"] == []
    triggered_row = db.armed_watch_by_id(conn, watch_id)
    assert triggered_row["status"] == "WATCHING"
    assert sent == []
    assert conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"] == 0


def test_mexc_offsession_monitor_never_uses_a_single_bar_or_regular_session(monkeypatch):
    cfg, conn = _Cfg(), _conn()
    db.upsert_mexc_stock_futures(conn, [{
        "symbol": "CRWVSTOCK_USDT", "ticker": "MEXC:CRWVSTOCK_USDT",
        "underlying_ticker": "CRWV", "quote_coin": "USDT", "active": 1,
        "contract_size": 0.01, "max_leverage": 20,
    }])
    db.upsert_armed_watch(conn, {
        "ticker": "MEXC:CRWVSTOCK_USDT", "mode": "speculative", "setup_type": "MEXC test",
        "created_at": "2026-07-25T09:00:00", "expires_at": "2026-08-01T09:00:00",
        "conditions": {"trade": {"direction": "long"},
                       "validation": _current_momentum_validation(
                           mexc_offsession_enabled=True)},
        "stop_level": 100.0, "targets": [110.0],
    })
    monkeypatch.setattr(armed_watch, "reconcile_event_lifecycle", lambda *_args, **_kwargs: {})
    called = []
    monkeypatch.setattr(mexc_stock_futures, "fetch_offsession_market_quality", lambda *_args, **_kwargs: {
        "status": "PASS", "activation_allowed": True, "last": 105.0,
    })
    monkeypatch.setattr(mexc_stock_futures, "build_offsession_breakout_setup", lambda *_args, **_kwargs: (
        called.append(True) or {"status": "WAIT", "ready": False,
                                "reasons": ["two closed MEXC 15m candles have not held"]}
    ))

    weekend = armed_watch.run_mexc_offsession_monitor(
        cfg, conn, send=False, now=datetime(2026, 7, 26, 8, 0, tzinfo=NY)
    )
    regular = armed_watch.run_mexc_offsession_monitor(
        cfg, conn, send=False, now=datetime(2026, 7, 27, 11, 0, tzinfo=NY)
    )

    assert weekend["triggered"] == []
    assert weekend["status"] == "external_underlying_required"
    assert regular["status"] == "external_underlying_required"
    assert called == []


def test_mexc_offsession_monitor_requires_live_quote_to_hold_the_confirmed_breakout(monkeypatch):
    cfg, conn = _Cfg(), _conn()
    db.upsert_mexc_stock_futures(conn, [{
        "symbol": "MUSTOCK_USDT", "ticker": "MEXC:MUSTOCK_USDT",
        "underlying_ticker": "MU", "quote_coin": "USDT", "active": 1,
        "contract_size": 0.01, "max_leverage": 20,
    }])
    db.upsert_armed_watch(conn, {
        "ticker": "MEXC:MUSTOCK_USDT", "mode": "speculative", "setup_type": "MEXC test",
        "created_at": "2026-07-25T09:00:00", "expires_at": "2026-08-01T09:00:00",
        "conditions": {"trade": {"direction": "long"},
                       "validation": _current_momentum_validation(
                           mexc_offsession_enabled=True)},
        "stop_level": 95.0, "targets": [110.0],
    })
    monkeypatch.setattr(mexc_stock_futures, "fetch_offsession_market_quality", lambda *_args, **_kwargs: {
        "status": "PASS", "activation_allowed": True, "last": 99.5,
    })
    monkeypatch.setattr(mexc_stock_futures, "build_offsession_breakout_setup", lambda *_args, **_kwargs: {
        "status": "PASS", "ready": True, "price": 102.0, "breakout_level": 100.0,
        "confirmation_closes": [101.0, 102.0], "trend_1h": "up",
    })

    result = armed_watch.run_mexc_offsession_monitor(
        cfg, conn, send=False, now=datetime(2026, 7, 26, 8, 0, tzinfo=NY)
    )

    assert result["triggered"] == []
    assert result["status"] == "external_underlying_required"
    assert db.armed_watch_by_id(conn, 1)["status"] == "WATCHING"


def _opening_range_watch(conn, ticker="CARR"):
    return db.upsert_armed_watch(conn, {
        "ticker": ticker, "mode": "speculative",
        "setup_type": "post-earnings opening-range continuation",
        "created_at": "2026-07-27T09:00:00",
        "expires_at": "2026-08-03T09:00:00",
        "conditions": {
            "breakout": {"price": 70.0},
            "opening_range": {
                "minutes": 15,
                "require_above_vwap": True,
                "min_relative_volume": 1.5,
                "max_extension_from_or_pct": 2.0,
            },
            "data": {"require_no_conflict": True, "require_fresh": True},
            "validation": _current_momentum_validation(),
        },
        "confirmation_entry": 70.0,
        "stop_level": 68.0,
        "targets": [74.0, 76.0],
    })


def test_live_activation_plan_rejects_old_targets_behind_current_price():
    conn = _conn()
    armed_watch.sync_signal(_Cfg(), conn, _signal(
        entry_tiers={"confirmation": 386.0}, stop_price=360.0,
        target_prices=[380.0, 390.0], setup_type="Momentum Breakout",
    ))
    row = db.armed_watch_by_id(conn, 1)

    plan = armed_watch._activation_plan(row, 387.0, cfg=_Cfg())

    assert plan["valid"] is False
    assert "geometry" in plan["reason"]


def test_live_activation_plan_recomputes_rr_from_actual_trigger_price():
    conn = _conn()
    armed_watch.sync_signal(_Cfg(), conn, _signal(
        entry_tiers={"confirmation": 370.0}, stop_price=344.19,
        target_prices=[405.22], setup_type="Momentum Breakout",
    ))
    row = db.armed_watch_by_id(conn, 1)

    plan = armed_watch._activation_plan(row, 376.8, cfg=_Cfg())

    assert plan["valid"] is False
    assert "reward/risk" in plan["reason"]


def test_rules_only_agent_state_can_watch_but_cannot_become_entry_ready():
    validation = {
        "spec_style": "MOMENTUM",
        "event_safety_contract": "momentum_event_v1",
        "require_explicit_event_check": True,
        "event_check": {"status": "NO_MATERIAL_EVENT_RISK"},
        "require_agent_review_for_entry_ready": True,
        "agent_pipeline_status": "fallback_rules",
    }
    assert "not current/complete" in armed_watch._agent_activation_block(validation)


def test_auto_momentum_event_contract_is_persisted_and_required_for_activation():
    conn = _conn()
    cfg = _Cfg()
    signal = _signal(ai_review_details={
        "decision_trace": {"agent_pipeline_status": "applied"},
        "require_explicit_event_check": True,
        "event_check": {"status": "NO_MATERIAL_EVENT_RISK", "checked": True},
    })
    armed_watch.sync_signal(cfg, conn, signal)
    row = db.armed_watch_by_id(conn, 1)
    validation = __import__("json").loads(row["conditions_json"])["validation"]
    assert validation["event_safety_contract"] == "momentum_event_v1"
    assert validation["require_explicit_event_check"] is True
    assert armed_watch._agent_activation_block(validation) is None

    validation.pop("event_check")
    assert "fresh event check" in armed_watch._agent_activation_block(validation)


def test_runtime_revalidation_quarantines_momentum_without_event_agent_contract(monkeypatch):
    conn = _conn()
    db.upsert_armed_watch(conn, {
        "ticker": "BAC", "mode": "speculative", "setup_type": "legacy momentum",
        "created_at": "2026-07-27T10:00:00", "expires_at": "2026-08-03T10:00:00",
        "conditions": {"validation": {
            "data_integrity_version": 26, "spec_style": "MOMENTUM",
            "require_agent_review_for_entry_ready": True,
            "agent_pipeline_status": "applied",
        }},
        "preferred_entry": 62.0, "stop_level": 58.0, "targets": [69.0],
    })
    monkeypatch.setattr(armed_watch, "_source_signal_has_current_contract", lambda *args: True)

    assert armed_watch.revalidate_activation_contract(conn) == 1
    row = db.armed_watch_by_id(conn, 1)
    assert row["status"] == "READY_FOR_RECALCULATION"
    conditions = __import__("json").loads(row["conditions_json"])
    assert conditions["recalculation_contract"] == "momentum_event_v1"
    assert "Momentum watch lacks the current event/agent activation contract" in row["trigger_reason"]


def test_technical_watch_is_recalculated_when_fresh_structure_invalidates_direction(monkeypatch):
    from services import intraday_setup

    class _TechCfg(_Cfg):
        @property
        def speculative_v2_cfg(self):
            return {"candidate_score_min": 60, "min_rvol": 1.25, "max_candle_age_minutes": 10_000_000}

        def sector_of(self, ticker):
            return None

    cfg = _TechCfg()
    index = pd.date_range("2026-07-27 09:30", periods=8, freq="5min", tz=NY)
    short_frame = pd.DataFrame({
        "open": [100, 99, 97.5, 98.5, 99, 98.8, 98.6, 98.3],
        "high": [100.1, 99.1, 97.6, 98.6, 99.1, 98.9, 98.7, 98.4],
        "low": [99.9, 98.9, 97.4, 98.4, 98.9, 98.7, 98.5, 98.2],
        "close": [100, 99, 97.5, 98.5, 99, 98.8, 98.6, 98.3],
        "volume": [300] * 8,
    }, index=index)
    old = intraday_setup.analyze(short_frame, market_frame=short_frame, daily_atr=1.0,
                                 direction="short", now=index[-1].to_pydatetime())
    reversal = short_frame.copy()
    reversal["close"] = [100, 101, 102, 103, 102.6, 102.2, 102.4, 102.8]
    reversal["open"] = reversal["close"].shift(1).fillna(100)
    reversal["high"] = reversal["close"] + 0.1
    reversal["low"] = reversal["close"] - 0.1
    monkeypatch.setattr(armed_watch.intraday_data, "shared_5m_frames", lambda *args, **kwargs: {
        "TEST": reversal, "SPY": reversal,
    })
    monkeypatch.setattr(armed_watch.intraday_timeframes, "analyze_intraday", lambda *args, **kwargs: {
        "1h": {"direction": "up"}, "15m": {"direction": "up"},
    })
    row = {
        "ticker": "TEST", "mode": "speculative",
        "conditions_json": __import__("json").dumps({
            "technical_setup_v2": old,
            # Revalidation comes before this gate: a rules-only watch may
            # never activate, but it must still lose an invalidated thesis.
            "validation": {
                "data_integrity_version": 26,
                "require_agent_review_for_entry_ready": True,
                "agent_pipeline_status": "rules_only",
                "require_session_rvol": True,
            },
        }),
    }
    decision = armed_watch._activation_decision(
        row, Quote(ticker="TEST", ok=True, price=102.8),
        {"live_price": 102.8, "freshness": "FRESH", "conflict": None},
        reversal,
        session_setup={"ready": True, "price": 102.8, "relative_volume": 0.1},
        cfg=cfg,
    )
    assert decision is not None
    assert decision["recalculate"] is True
    assert "stored directional thesis" in decision["reason"]


def test_degraded_volume_feed_keeps_watch_active_without_entry_alert(monkeypatch):
    import json

    conn = _conn()
    cfg = _Cfg()
    armed_watch.sync_signal(cfg, conn, _signal())
    monkeypatch.setattr(armed_watch, "_activation_decision", lambda *args, **kwargs: {
        "data_degraded": True,
        "reason": "intraday volume feeds disagree",
        "volume_disagreement": {
            "stored_source": "yfinance_intraday",
            "fresh_source": "twelve_data_intraday",
            "fresh_to_stored_ratio": 0.08,
        },
    })
    provider = _Provider(Quote(ticker="AVGO", ok=True, price=374.0), _frame())

    result = armed_watch.run_monitor(
        cfg, conn, provider, send=False,
        now=datetime(2026, 7, 27, 11, 0, tzinfo=NY),
        context_builder=_live(374.0),
    )

    row = db.armed_watch_by_id(conn, 1)
    assert result["triggered"] == []
    assert row["status"] == "WATCHING"
    assert json.loads(row["conditions_json"])["technical_revalidation"]["status"] == "DATA_DEGRADED"


def test_opening_range_watch_requires_vwap_volume_and_no_chase(monkeypatch):
    cfg = _Cfg()
    conn = _conn()
    _opening_range_watch(conn)
    provider = _Provider(Quote(ticker="CARR", ok=True, price=70.5, volume_ratio=0.1), _frame())

    monkeypatch.setattr(armed_watch, "_opening_range_setup", lambda *args, **kwargs: {
        "ready": True, "price": 70.5, "vwap": 70.0, "above_vwap": True,
        "relative_volume": 1.8, "opening_high": 70.1, "opening_low": 69.2,
    })
    result = armed_watch.run_monitor(
        cfg, conn, provider, send=False,
        now=datetime(2026, 7, 27, 10, 0, tzinfo=NY),
        context_builder=_live(70.5, freshness="STALE"),
    )
    assert len(result["triggered"]) == 1
    assert "Opening-range breakout" in result["triggered"][0]["reason"]

    for setup in (
        {"ready": True, "price": 70.5, "vwap": 70.8, "above_vwap": False,
         "relative_volume": 2.0, "opening_high": 70.1, "opening_low": 69.2},
        {"ready": True, "price": 72.0, "vwap": 70.2, "above_vwap": True,
         "relative_volume": 2.0, "opening_high": 70.1, "opening_low": 69.2},
    ):
        conn = _conn()
        _opening_range_watch(conn)
        monkeypatch.setattr(armed_watch, "_opening_range_setup", lambda *args, _setup=setup, **kwargs: _setup)
        result = armed_watch.run_monitor(
            cfg, conn, provider, send=False,
            now=datetime(2026, 7, 27, 10, 0, tzinfo=NY),
            context_builder=_live(70.5, freshness="STALE"),
        )
        assert result["triggered"] == []


def test_opening_range_snapshot_waits_for_first_15_minutes():
    now = datetime(2026, 7, 27, 9, 40, tzinfo=NY)
    frame = pd.DataFrame(
        [
            {"Open": 70.0, "High": 70.3, "Low": 69.9, "Close": 70.2, "Volume": 100},
            {"Open": 70.2, "High": 70.5, "Low": 70.1, "Close": 70.4, "Volume": 110},
        ],
        index=pd.DatetimeIndex([
            datetime(2026, 7, 27, 9, 30, tzinfo=NY),
            datetime(2026, 7, 27, 9, 35, tzinfo=NY),
        ]),
    )
    result = armed_watch._opening_range_setup_from_frame(
        frame, now, minutes=15, max_age_minutes=12,
    )
    assert result == {"ready": False, "reason": "opening range is not complete"}


def test_confirmation_only_policy_removes_weak_pullback_entry():
    signal = {
        "mode": "speculative",
        "action": "armed_watch",
        "entry_price": 100.0,
        "entry_tiers": {
            "aggressive": 99.0,
            "preferred": 100.0,
            "confirmation": 102.0,
        },
        "ai_review_details": {
            "entry_confirmation_policy": {"mode": "CONFIRMATION_ONLY"},
        },
    }

    preferred, confirmation = armed_watch._entry_levels(signal)

    assert preferred is None
    assert confirmation == 102.0
