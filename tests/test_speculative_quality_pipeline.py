from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.config import Config
from services import db, trade_replay, trade_signals


def _cfg() -> Config:
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    return cfg


def _signal(*, action: str = "buy", ticker: str = "MEXC:BACSTOCK_USDT",
            analysis_ticker: str | None = "BAC") -> trade_signals.TradeSignal:
    return trade_signals.TradeSignal(
        ticker=ticker,
        analysis_ticker=analysis_ticker,
        mode="speculative",
        action=action,
        amount_usd=10.0,
        score=75.0,
        confidence=75.0,
        horizon="2-7 days",
        thesis=["validated test idea"],
        risks=["manual execution only"],
        entry_price=100.0,
        stop_price=95.0,
        target_prices=[110.0, 116.0],
        setup_type="Momentum Breakout",
    )


def test_rules_only_speculative_buy_becomes_armed_watch() -> None:
    cfg = _cfg()
    sig = _signal()
    sig.ai_review_details["decision_trace"] = {"agent_pipeline_status": "rules_only"}

    result = trade_signals.require_agent_confirmation_for_direct_buy(cfg, sig)

    assert result.action == "armed_watch"
    assert result.ai_verdict == "watch"
    assert "Agent review is pending" in str(result.ai_reason)


def test_large_move_without_ticker_scoped_event_review_becomes_armed_watch() -> None:
    cfg = _cfg()
    sig = _signal()
    sig.ai_review_details.update({
        "market_event": {"change_pct": 11.5},
        "event_check": {
            "ticker_scoped": False,
            "provenance": "BATCH_STATUS_ONLY",
            "best_source_tier": None,
        },
    })

    result = trade_signals.apply_speculative_event_provenance_policy(cfg, sig)

    assert result.action == "armed_watch"
    assert result.ai_review_details["event_provenance_gate"]["passed"] is False
    assert "ticker-scoped" in str(result.ai_reason)


def test_large_move_with_ticker_scoped_trusted_review_can_remain_buy() -> None:
    cfg = _cfg()
    sig = _signal()
    sig.ai_review_details.update({
        "market_event": {"change_pct": 11.5},
        "event_check": {
            "ticker_scoped": True,
            "provenance": "TICKER_SCOPED_REVIEW",
            "best_source_tier": "primary",
        },
    })

    result = trade_signals.apply_speculative_event_provenance_policy(cfg, sig)

    assert result.action == "buy"


def test_speculative_idea_state_transition_reuses_one_signal_and_cancels_watch() -> None:
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    since = "2000-01-01T00:00:00"

    watch = _signal(action="armed_watch")
    signal_id, is_new, _ = db.upsert_trade_signal(conn, watch.as_dict(), since, 10.0)
    assert is_new is True
    db.upsert_armed_watch(conn, {
        "ticker": watch.ticker,
        "mode": watch.mode,
        "setup_type": watch.setup_type,
        "expires_at": "2099-01-01T00:00:00",
        "source_signal_id": signal_id,
    })

    buy = _signal(action="buy")
    same_id, is_new, state_changed = db.upsert_trade_signal(conn, buy.as_dict(), since, 10.0)
    assert same_id == signal_id
    assert is_new is False
    assert state_changed is True
    assert conn.execute("SELECT COUNT(*) FROM trade_signals").fetchone()[0] == 1
    assert conn.execute("SELECT action FROM trade_signals WHERE id=?", (signal_id,)).fetchone()[0] == "buy"

    assert db.cancel_armed_watches_for_signal(conn, signal_id) == 1
    assert conn.execute("SELECT status FROM armed_watch").fetchone()[0] == "CANCELLED"
    conn.close()


def test_inactive_source_signal_cannot_leave_an_armed_watch_live() -> None:
    conn = db.connect(":memory:")
    db.init_db(conn)
    sig = _signal(action="armed_watch", ticker="COHU", analysis_ticker=None)
    signal_id = db.save_trade_signal(conn, sig.as_dict())
    conn.execute("UPDATE trade_signals SET status='expired' WHERE id=?", (signal_id,))
    db.upsert_armed_watch(conn, {
        "ticker": "COHU", "mode": "speculative", "setup_type": "Event Driven",
        "expires_at": "2099-01-01T00:00:00", "source_signal_id": signal_id,
    })

    assert db.cancel_inactive_source_armed_watches(conn) == 1
    assert conn.execute("SELECT status FROM armed_watch").fetchone()[0] == "CANCELLED"
    conn.close()


def test_data_blocked_is_not_a_telegram_candidate() -> None:
    cfg = _cfg()
    sig = _signal(action="data_blocked")
    assert trade_signals.select_final_signals(cfg, [sig]) == []


def test_speculative_v2_render_separates_auto_watch_from_entry_ready() -> None:
    watch = _signal(action="armed_watch")
    watch.ai_review_details = {
        "intraday_setup_v2": {
            "lane": "TECHNICAL_SPEC",
            "setup_type": "PULLBACK_CONTINUATION",
            "direction": "long",
            "relative_strength": {},
            "rvol_tod": {"value": 0.8, "confidence": "MEDIUM"},
            "vwap": {},
            "trade": {"tiers": []},
        },
        "armed_watch": {"conditions": ["support holds and volume returns"]},
        "trade_construction": {"delivery_reason": "entry needs confirmation"},
    }
    watch_text = trade_signals.render_telegram(watch)
    assert "AUTO SPEC WATCH" in watch_text
    assert "Entry condition: NOT TRIGGERED" in watch_text
    assert "No action now" in watch_text

    ready = _signal(action="buy")
    ready.ai_review_details = dict(watch.ai_review_details)
    ready_text = trade_signals.render_telegram(ready)
    assert "AUTO SPEC ENTRY READY" in ready_text
    assert "Entry condition: READY FOR MANUAL DECISION" in ready_text


def test_plain_speculative_watch_render_does_not_claim_live_monitoring() -> None:
    research = _signal(action="watch")
    research.ai_review_details = {
        "intraday_setup_v2": {
            "lane": "TECHNICAL_SPEC", "setup_type": "PULLBACK_CONTINUATION",
            "direction": "long", "relative_strength": {}, "rvol_tod": {},
            "vwap": {}, "trade": {"tiers": []},
        },
    }

    text = trade_signals.render_telegram(research)

    assert "AUTO SPEC RESEARCH QUEUE" in text
    assert "no live Armed Watch or entry alert exists" in text
    assert "AUTO SPEC WATCH" not in text
    assert "Planned size" not in text


def test_price_scan_discloses_unverified_catalyst_and_near_earnings() -> None:
    research = _signal(action="watch")
    research.catalyst_summary = "Next earnings in 7d (2026-09-30) — binary event risk"
    research.ai_review_details = {
        "intraday_setup_v2": {
            "lane": "EVENT_SPEC", "setup_type": "NONE", "direction": "long",
            "relative_strength": {}, "rvol_tod": {}, "vwap": {}, "trade": {"tiers": []},
            "event": {"risk": "NONE"},
        },
    }
    text = trade_signals.render_telegram(research)
    assert "PRICE SCAN (CATALYST UNVERIFIED)" in text
    assert "Next earnings in 7d" in text
    assert "Planned size" not in text


def test_inverted_research_levels_are_quarantined_before_persistence() -> None:
    sig = _signal(action="watch")
    sig.ai_review_details = {"intraday_setup_v2": {"direction": "short"}}

    assert trade_signals.quarantine_inverted_speculative_plan(sig) is True
    assert sig.action == "data_blocked"
    assert sig.amount_usd == 0.0
    assert sig.entry_price is None and sig.stop_price is None and sig.target_prices == []
    assert sig.data_integrity_audit["directional_geometry"]["reason_code"] == "INVERTED_DIRECTIONAL_LEVELS"

    valid_short = _signal(action="watch")
    valid_short.ai_review_details = {"intraday_setup_v2": {"direction": "short"}}
    valid_short.stop_price = 105.0
    valid_short.target_prices = [90.0, 84.0]
    assert trade_signals.quarantine_inverted_speculative_plan(valid_short) is False


class _Provider:
    def get_quotes(self, tickers, use_cache=True):
        return {ticker.upper(): {"price": 101.0} for ticker in tickers if ticker.upper() == "BAC"}


def test_replay_uses_mexc_underlying_and_marks_proxy_source() -> None:
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    sig = _signal()
    signal_id = db.save_trade_signal(conn, {**sig.as_dict(), "sent_to_telegram": 1})
    created = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(timespec="seconds")
    conn.execute("UPDATE trade_signals SET created_at=?, created_at_utc=? WHERE id=?",
                 (created, created, signal_id))
    conn.commit()

    result = trade_replay.run_replay_check(cfg, conn, _Provider())

    assert [row["offset"] for row in result["snapshots"]][:2] == ["15m", "1h"]
    assert {row["analysis_ticker"] for row in result["snapshots"]} == {"BAC"}
    rows = db.replay_snapshots_for_signal(conn, signal_id)
    assert {row["price_source"] for row in rows} == {"underlying_proxy"}
    conn.close()
