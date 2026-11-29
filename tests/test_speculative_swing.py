from datetime import datetime, timezone
import json
from types import SimpleNamespace

import pandas as pd

from app.config import Config
from services import (
    armed_watch, db, digest, global_market_risk, mexc_spec_routine, mexc_stock_futures,
    news, research_watch_alerts, speculative_swing, trade_signals,
)
from services.prices import Quote
from services.agent_context import compact_speculative_signal, mode_contract_for_signal


def _cfg():
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["swing"]["status"] = "ACTIVE"
    cfg.strategy["speculative_swing"]["enabled"] = True
    cfg.strategy["speculative_swing"]["post_close_scan"]["enabled"] = True
    cfg.strategy["speculative_swing"]["premarket_refresh"]["enabled"] = True
    cfg.strategy["speculative_swing"]["monitor"]["enabled"] = True
    cfg.telegram_token = "fake"
    cfg.allowed_chat_id = 123
    cfg.strategy["speculative_swing"]["min_watch_score"] = 60
    # Unit scans exercise deterministic routing. Calendar integration has its
    # own focused tests and must not make this suite depend on live yfinance.
    cfg.strategy["speculative_swing"]["calendar_refresh_on_scan"] = False
    return cfg


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.save_global_market_risk_snapshot(conn, {
        "regime": "NORMAL", "global_score": 10,
        "policy": {
            "speculative_size_multiplier": 1.0,
            "new_speculative_entries": "ALLOWED",
            "breakout_entries": "ALLOWED",
        },
    })
    return conn


def test_swing_contract_is_multi_day_not_position_trading():
    settings = Config(load_env=False).speculative_swing_cfg
    assert settings["version"] == "1.5"
    assert settings["horizon"] == "3-20 trading days"
    assert settings["watch_expiry_days"] == 14
    assert settings["min_stop_pct"] == 2.5
    assert settings["min_stop_atr"] == 0.5
    assert settings["max_stop_pct"] == 10.0
    assert settings["min_expected_days_to_tp1"] == 3.0
    assert settings["max_expected_days_to_tp1"] == 20.0
    assert settings["technical_only_score_cap"] == 82
    assert settings["technical_only_confidence_cap"] == 72
    assert settings["technical_min_watch_score"] == 78
    assert settings["catalyst_min_watch_score"] == 72
    assert settings["swing_context_version"] == 4
    assert settings["news_agent_request_timeout_seconds"] == 30
    assert "news_classifier_model_role" not in settings
    assert settings["agent_batch_size"] == 2
    assert settings["agent_deadline_seconds"] == 180
    assert settings["final_review_reserve_seconds"] == 60
    assert settings["analyst_catalyst_max_age_days"] == 7
    assert settings["max_trigger_retrace_pct"] == 3.0
    assert settings["daily_structure_stage_deadline_seconds"] == 60
    assert settings["post_structure_reserve_seconds"] == 150


def test_speculative_agents_rely_on_runtime_and_dollar_guards_not_daily_count_caps():
    limits = Config(load_env=False).agent_system_cfg["daily_agent_limits"]
    assert limits["news_event_classifier"] == 0
    assert limits["research_agent"] == 0
    assert limits["signal_review_agent"] == 0
    assert limits["speculative_catalyst_validator"] == 0


def test_telegram_hint_only_seeds_targeted_verification_not_a_catalyst():
    item = {
        "headline": "Example Corp cuts guidance after weak demand",
        "source_tier": "hint", "freshness_status": "fresh",
        "ingest_provider": "telegram_mtproto",
    }
    assert speculative_swing._material_primary_hint(
        item, {"impact_keywords": {"high": ["guidance"]}}
    ) is True
    item["ingest_provider"] = "unknown"
    assert speculative_swing._material_primary_hint(
        item, {"impact_keywords": {"high": ["guidance"]}}
    ) is False


def test_news_absence_requires_ticker_specific_company_coverage():
    other_ticker = speculative_swing._news_provider_state("HD", {
        "finnhub": {
            "status": "ok", "company_tickers_checked": ["BLK"],
            "tickers_with_items": ["BLK"],
        },
    })
    assert other_ticker["absence_can_be_proven"] is False
    assert other_ticker["status"] == "COVERAGE_UNPROVEN"

    checked_empty = speculative_swing._news_provider_state("HD", {
        "finnhub": {
            "status": "empty", "company_tickers_checked": ["HD"],
            "tickers_with_items": [],
        },
    })
    assert checked_empty["absence_can_be_proven"] is True
    assert checked_empty["absence_providers"] == ["finnhub"]


def test_bounded_official_event_checks_keep_priority_but_rotate_remaining_queue():
    preliminary = {
        f"MEXC:T{index}STOCK_USDT": {"score": 100 - index}
        for index in range(10)
    }
    prepared = {
        ticker: {"underlying": f"T{index}"}
        for index, ticker in enumerate(preliminary)
    }
    first = speculative_swing._official_event_targets(
        preliminary, prepared, limit=4, priority_slots=2,
        now=datetime(2026, 9, 3, tzinfo=timezone.utc),
        job_name=speculative_swing.PREMARKET_REFRESH,
    )
    second = speculative_swing._official_event_targets(
        preliminary, prepared, limit=4, priority_slots=2,
        now=datetime(2026, 9, 4, tzinfo=timezone.utc),
        job_name=speculative_swing.PREMARKET_REFRESH,
    )

    assert first[:2] == ["T0", "T1"]
    assert second[:2] == ["T0", "T1"]
    assert set(first[2:]) != set(second[2:])


def _history(count=220):
    index = pd.date_range("2025-10-01", periods=count, freq="B", tz="UTC")
    close = pd.Series([80 + i * 0.12 for i in range(count)], index=index)
    close.iloc[-8:] = [104, 103.5, 103, 102.5, 102, 101.7, 101.9, 102.2]
    return pd.DataFrame({
        "open": close * 0.998,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": 1_000_000,
    })


def _slow_history(count=220):
    index = pd.date_range("2025-10-01", periods=count, freq="B", tz="UTC")
    close = pd.Series([100 + i * 0.01 for i in range(count)], index=index)
    close.iloc[-8:] = [102.0, 101.95, 101.9, 101.85, 101.8, 101.75, 101.78, 102.2]
    return pd.DataFrame({
        "open": close * 0.9998,
        "high": close * 1.0005,
        "low": close * 0.9995,
        "close": close,
        "volume": 1_000_000,
    })


def _setup():
    return {
        "eligible": True, "style": "SWING", "setup_type": "SWING_TREND_PULLBACK",
        "direction": "long", "horizon": "3-20 trading days", "score": 78.0,
        "components": {"trend": 25}, "reasons": ["daily uptrend intact"],
        "price": 100.0, "preferred_entry": 100.0, "confirmation_entry": 102.0,
        "stop": 96.0, "targets": [114.0, 123.0], "risk_pct": 5.88,
        "rr_tp1": 2.0, "trigger_extension_pct": -1.96, "chase_risk": "low",
        "event": {"type": None, "positive": False, "blocked": False},
        "market_regime": "NORMAL", "relative_strength_excess_pct": 2.0,
        "volume_ratio": None, "volume_policy": "INFORMATIONAL_ONLY",
        "data": {"daily_bars": 220, "atr": 2.0, "rsi": 52.0},
        "context_packet": {
            "version": 4, "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "signal_type": "TECHNICAL_SWING", "gate_status": "PASS",
            "event_gate": "NO_MATERIAL_EVENT_RISK",
            "analyst_context": {
                "status": "NO_ANALYST_COVERAGE", "fingerprint": None,
            },
            "cause_of_move": {
                "status": "NO_EVENT_FOUND", "kind": "technical_continuation",
            },
            "critical_gaps": [], "research_required": False,
            "research_requests": [], "fingerprint": "test-context",
        },
    }


def test_render_warm_watch_handles_present_and_missing_levels():
    signal = trade_signals.TradeSignal(
        ticker="MEXC:TESTSTOCK_USDT", mode="speculative", amount_usd=10.0,
        score=61.0, confidence=50.0, horizon="3-20 trading days",
        thesis=["candidate"], risks=["pending"], action="watch",
        setup_type="SWING_TREND_PULLBACK", entry_price=100.0,
        stop_price=None, target_prices=[], entry_tiers={"confirmation": 102.0},
        ai_review_details={
            "decision_trace": {"warm_watch_reasons": ["event review pending"]},
            "swing_setup_v1": {"direction": "long"},
            "swing_context": {},
        },
    )

    rendered = speculative_swing.render_warm_watch(signal, 42, origin="MANUAL_SPEC_SCAN")

    assert "Reference trigger: 102.00" in rendered
    assert "Structural stop: UNAVAILABLE · TP1: UNAVAILABLE" in rendered
    assert "WARM WATCH" in rendered


def test_research_required_reviewed_candidate_becomes_nonactivatable_warm_watch():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    signal.ai_review_details["swing_context"].update({
        "signal_type": None,
        "gate_status": "RESEARCH_REQUIRED",
        "event_gate": "NEWS_PROVIDER_UNAVAILABLE",
        "critical_gaps": [{
            "field": "event_context", "gap_class": "PROVIDER_UNAVAILABLE", "critical": True,
        }],
    })
    warm = speculative_swing._warm_watch_selection(
        [signal], reviewed=[signal], funnel={"filtered": [], "deferred_review": []},
        settings=cfg.speculative_swing_cfg, run_id=1, job_name="test",
    )

    assert warm == [signal]
    assert signal.ai_review_details["watch_stage"] == "WARM"
    assert signal.activation_allowed is False
    semantics = signal.ai_review_details["score_semantics"]
    assert semantics["raw_discovery_score"] > 0
    assert semantics["actionable_score"] == 0.0
    assert semantics["actionable_confidence"] <= 45.0
    assert semantics["state"] == "RESEARCH_PENDING"
    assert "cannot activate" in signal.ai_review_details["decision_trace"]["warm_watch_reasons"][0]
    assert armed_watch.sync_signal(cfg, conn, signal) == (1, True)
    assert db.armed_watch_by_id(conn, 1)["status"] == "WATCHING"
    conn.close()


def test_warm_swing_is_promoted_in_place_only_after_review_contract_completes():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn, pipeline="partial")
    warm = speculative_swing._warm_watch_selection(
        [signal], reviewed=[], funnel={"filtered": [], "deferred_review": [
            {"ticker": signal.ticker, "reason": "final agent timed out before producing a review"},
        ]}, settings=cfg.speculative_swing_cfg, run_id=1, job_name="test",
    )
    watch_id, created = armed_watch.sync_signal(cfg, conn, warm[0])
    assert (watch_id, created) == (1, True)
    assert speculative_swing._existing_swing_watch_stage(conn, signal) == "WARM"

    signal.ai_review_details.pop("watch_stage", None)
    signal.ai_review_details["decision_trace"]["agent_pipeline_status"] = "applied"
    signal.ai_review_details["event_check"] = {
        "status": "NO_MATERIAL_EVENT_RISK", "checked": True,
    }
    signal.activation_allowed = True
    assert armed_watch.sync_signal(cfg, conn, signal) == (watch_id, False)
    assert speculative_swing._existing_swing_watch_stage(conn, signal) == "REVIEWED"
    conn.close()


def test_warm_swing_is_persisted_but_silent_when_warm_telegram_is_disabled(monkeypatch):
    cfg = _cfg()
    cfg.strategy["speculative_swing"]["warm_watch_send_telegram"] = False
    conn = _conn()
    signal = _signal(cfg, conn, pipeline="partial")
    warm = speculative_swing._warm_watch_selection(
        [signal], reviewed=[], funnel={"filtered": [], "deferred_review": []},
        settings=cfg.speculative_swing_cfg, run_id=1, job_name="test",
    )
    sent = []
    monkeypatch.setattr(digest, "send_to_telegram", lambda *args: sent.append(args) or True)

    watch_id, is_new = armed_watch.sync_signal(cfg, conn, warm[0])
    assert (watch_id, is_new) == (1, True)
    assert sent == []
    assert db.recent_portfolio_alerts(conn, limit=10) == []
    conn.close()


def _signal(cfg, conn, *, pipeline="applied"):
    quote = Quote(ticker="MU", ok=True, price=100, source="test")
    signal = speculative_swing._build_signal(
        cfg, conn, ticker="MEXC:MUSTOCK_USDT", underlying="MU",
        quote=quote, setup=_setup(), sector="ai_semiconductors", origin="AUTO_SWING",
    )
    signal.ai_verdict = "watch"
    signal.ai_review_details["decision_trace"] = {
        "agent_pipeline_status": pipeline, "job_name": "test",
    }
    return signal


def test_completed_swing_research_closes_only_matching_pending_retry():
    cfg = _cfg()
    conn = _conn()
    for ticker in ("MU", "SNOW"):
        db.save_speculative_shadow_candidate(conn, {
            "run_id": 1,
            "job_name": "speculative_swing_scan",
            "ticker": f"MEXC:{ticker}STOCK_USDT",
            "underlying_ticker": ticker,
            "setup_type": "SWING_TREND_PULLBACK",
            "score": 80,
            "confidence": 50,
            "reason_code": "RESEARCH_PENDING",
            "reason": "agent review incomplete",
            "details": {},
            "fingerprint": (
                f"swing_research_pending:speculative_swing_scan:"
                f"MEXC:{ticker}STOCK_USDT:SWING_TREND_PULLBACK"
            ),
        })

    completed = _signal(cfg, conn, pipeline="applied")
    assert speculative_swing._mark_auto_research_reviewed(conn, [completed]) == 1

    rows = {
        row["underlying_ticker"]: row
        for row in db.recent_speculative_shadow_candidates(conn, limit=10)
    }
    assert rows["MU"]["reason_code"] == "RESEARCH_REVIEWED"
    assert rows["SNOW"]["reason_code"] == "RESEARCH_PENDING"
    assert "SNOW" in research_watch_alerts.retry_underlyings(conn)
    assert "MU" not in research_watch_alerts.retry_underlyings(conn)
    conn.close()


def test_partial_swing_research_remains_in_retry_queue():
    cfg = _cfg()
    conn = _conn()
    db.save_speculative_shadow_candidate(conn, {
        "run_id": 1,
        "job_name": "speculative_swing_scan",
        "ticker": "MEXC:MUSTOCK_USDT",
        "underlying_ticker": "MU",
        "setup_type": "SWING_TREND_PULLBACK",
        "score": 80,
        "confidence": 50,
        "reason_code": "RESEARCH_PENDING",
        "reason": "agent review incomplete",
        "details": {},
        "fingerprint": (
            "swing_research_pending:speculative_swing_scan:"
            "MEXC:MUSTOCK_USDT:SWING_TREND_PULLBACK"
        ),
    })

    partial = _signal(cfg, conn, pipeline="partial")
    assert speculative_swing._mark_auto_research_reviewed(conn, [partial]) == 0
    row = db.recent_speculative_shadow_candidates(conn, limit=1)[0]
    assert row["reason_code"] == "RESEARCH_PENDING"
    assert "MU" in research_watch_alerts.retry_underlyings(conn)
    conn.close()


def test_daily_swing_plan_uses_wider_structural_stop_without_volume_gate():
    quote = Quote(
        ticker="MU", ok=True, price=102.2, atr=2.2, rsi=52,
        ma20=101.5, ma50=98, ma200=90, return_20d_pct=8,
        volume_ratio=None,
    )
    result = speculative_swing.evaluate_setup(
        quote, _history(), event=None, benchmark_return_pct=3,
        market_regime="Bull", settings={
            "min_history_bars": 80, "min_watch_score": 60,
            "min_stop_pct": 2.5, "min_stop_atr": 0.5, "max_stop_pct": 10,
            "stop_buffer_atr": 0.25, "tp1_r": 2, "tp2_r": 3.5,
        },
    )
    assert result["eligible"] is True
    assert result["setup_type"].startswith("SWING_")
    assert 2.5 <= result["risk_pct"] <= 10
    assert result["stop_noise_floor"]["min_atr_multiple"] == 0.5
    assert result["risk_pct"] >= result["stop_noise_floor"]["effective_min_pct"]
    assert 2.0 <= result["expected_days_to_tp1"] <= 25.0
    assert result["data"]["daily_move_estimate"]["expected_daily_move_pct"] > 0
    assert result["volume_policy"] == "INFORMATIONAL_ONLY"
    assert result["targets"][0] > result["confirmation_entry"] > result["stop"]


def test_daily_swing_rejects_momentum_like_fast_target():
    quote = Quote(
        ticker="MU", ok=True, price=102.2, atr=5.0, rsi=52,
        ma20=101.5, ma50=98, ma200=90, return_20d_pct=8,
    )
    result = speculative_swing.evaluate_setup(
        quote, _history(), event=None, benchmark_return_pct=3,
        market_regime="Bull", settings={
            "min_history_bars": 80, "min_watch_score": 60,
            "min_stop_pct": 2.5, "max_stop_pct": 10,
            "stop_buffer_atr": 0.25, "tp1_r": 2, "tp2_r": 3.5,
            "min_expected_days_to_tp1": 2.0, "max_expected_days_to_tp1": 25.0,
        },
    )
    assert result["eligible"] is False
    assert "below swing floor" in result["reason"]
    assert result["expected_days_to_tp1"] < 2.0


def test_daily_swing_rejects_position_like_slow_target():
    quote = Quote(
        ticker="MU", ok=True, price=102.2, atr=0.1, rsi=52,
        ma20=101.5, ma50=98, ma200=90, return_20d_pct=8,
    )
    result = speculative_swing.evaluate_setup(
        quote, _slow_history(), event=None, benchmark_return_pct=3,
        market_regime="Bull", settings={
            "min_history_bars": 80, "min_watch_score": 60,
            "min_stop_pct": 2.5, "max_stop_pct": 10,
            "stop_buffer_atr": 0.25, "tp1_r": 2, "tp2_r": 3.5,
            "min_expected_days_to_tp1": 2.0, "max_expected_days_to_tp1": 25.0,
        },
    )
    assert result["eligible"] is False
    assert "exceeds swing ceiling" in result["reason"]
    assert result["expected_days_to_tp1"] > 25.0


def test_material_negative_event_blocks_swing():
    quote = Quote(
        ticker="MU", ok=True, price=102.2, atr=2.2, rsi=52,
        ma20=101.5, ma50=98, ma200=90, return_20d_pct=8,
    )
    result = speculative_swing.evaluate_setup(
        quote, _history(), event={
            "event_type": "guidance_cut", "event_strength": "high",
            "event_risk": "BLOCKED", "source_tier": "tier_1",
        }, benchmark_return_pct=3, market_regime="Bull",
        settings={"min_history_bars": 80},
    )
    assert result["eligible"] is False
    assert "negative event" in result["reason"]


def test_neutral_or_weak_news_cannot_become_positive_swing_catalyst():
    neutral = speculative_swing._event_state({
        "event_type": "regulatory_policy", "event_strength": "medium",
        "sentiment": "neutral", "catalyst_quality": "weak",
        "event_risk": "MEDIUM", "source_tier": "tier_2",
    })
    assert neutral["positive"] is False
    assert neutral["blocked"] is False

    positive = speculative_swing._event_state({
        "event_type": "contract_win", "event_strength": "medium",
        "sentiment": "positive", "catalyst_quality": "medium",
        "event_risk": "MEDIUM", "source_tier": "tier_1",
    })
    assert positive["positive"] is True


def test_current_price_below_structural_stop_is_rejected():
    quote = Quote(
        ticker="MU", ok=True, price=100.0, atr=1.0, rsi=52,
        ma20=101.5, ma50=98, ma200=90, return_20d_pct=8,
    )
    result = speculative_swing.evaluate_setup(
        quote, _history(), event={
            "event_type": "contract_win", "event_strength": "high",
            "sentiment": "positive", "catalyst_quality": "strong",
            "event_risk": "HIGH", "source_tier": "tier_1",
        }, benchmark_return_pct=3, market_regime="Bull",
        settings={
            "min_history_bars": 80, "min_watch_score": 60,
            "min_stop_pct": 2.5, "max_stop_pct": 10,
            "stop_buffer_atr": 0.25, "tp1_r": 2, "tp2_r": 3.5,
        },
    )
    assert result["eligible"] is False
    assert "structural invalidation" in result["reason"]


def test_swing_rejects_confirmation_trigger_that_is_too_far_above_long_price():
    cfg = _cfg()
    conn = _conn()
    setup = _setup()
    setup["confirmation_entry"] = 104.0
    setup["targets"] = [122.0, 130.0]
    setup["trigger_extension_pct"] = -3.85
    signal = speculative_swing._build_signal(
        cfg, conn, ticker="MEXC:MUSTOCK_USDT", underlying="MU",
        quote=Quote(ticker="MU", ok=True, price=100.0, source="test"),
        setup=setup, sector="ai_semiconductors", origin="AUTO_SWING",
    )

    contract = armed_watch.activation_contract_status(cfg, signal)
    assert contract["valid"] is False
    assert contract["reason_code"] == "CONFIRMATION_TRIGGER_TOO_DISTANT"
    assert armed_watch.sync_signal(cfg, conn, signal) is None
    conn.close()


def test_constructed_reward_risk_is_a_gate_and_bounded_quality_component():
    quote = Quote(
        ticker="MU", ok=True, price=102.2, atr=2.2, rsi=52,
        ma20=101.5, ma50=98, ma200=90, return_20d_pct=8,
        volume_ratio=None,
    )
    result = speculative_swing.evaluate_setup(
        quote, _history(), event=None, benchmark_return_pct=3,
        market_regime="Bull", settings={
            "min_history_bars": 80, "min_watch_score": 60,
            "min_stop_pct": 2.5, "max_stop_pct": 10,
            "stop_buffer_atr": 0.25, "tp1_r": 2, "tp2_r": 3.5,
            "technical_only_score_cap": 82,
            "technical_only_confidence_cap": 72,
        },
    )
    assert result["eligible"] is True
    assert result["components"]["risk_reward"] == 8
    assert result["risk_reward_gate"] == "PASS"
    assert result["score"] <= 82
    assert result["confidence"] <= 72


def test_reward_risk_is_recomputed_for_each_entry_tier():
    cfg = _cfg()
    conn = _conn()
    setup = _setup()
    setup["preferred_entry"] = 95.0
    signal = speculative_swing._build_signal(
        cfg, conn, ticker="MEXC:MUSTOCK_USDT", underlying="MU",
        quote=Quote(ticker="MU", ok=True, price=100, source="test"),
        setup=setup, sector="ai_semiconductors", origin="AUTO_SWING",
    )
    assert signal.reward_risk_by_tier["preferred"]["status"] != "PASS"
    assert signal.reward_risk_by_tier["confirmation"]["status"] == "PASS"
    conn.close()


def test_foreign_listing_levels_remain_on_underlying():
    setup = _setup()
    setup.update({
        "price": 442.4, "preferred_entry": 442.4, "confirmation_entry": 450.0,
        "stop": 420.0, "targets": [510.0, 555.0],
    })
    scaled = speculative_swing._attach_mexc_execution(
        setup,
        quality={
            "activation_allowed": True, "last": 56.53, "status": "PASS",
            "spread_pct": 0.1, "fair_last_divergence_pct": 0.1,
        },
    )
    assert scaled["eligible"] is True
    assert scaled["price"] == 442.4
    assert scaled["confirmation_entry"] == 450.0
    assert scaled["stop"] < scaled["price"] < scaled["targets"][0]
    assert scaled["analysis_levels"]["confirmation_entry"] == 450.0
    assert scaled["execution_price_source"] == "EXTERNAL_UNDERLYING"
    assert scaled["execution_scale"] is None


def test_external_swing_confirmation_uses_closed_underlying_bars_and_finnhub_fallback(monkeypatch):
    cfg = _cfg()
    point = datetime(2026, 9, 30, 17, 40, tzinfo=timezone.utc)
    index = pd.date_range("2026-09-30 09:30", periods=5, freq="1h", tz="America/New_York")
    frame = pd.DataFrame({"open": [99, 100, 101, 102, 103],
                          "high": [100, 101, 102, 103, 104],
                          "low": [98, 99, 100, 101, 102],
                          "close": [99, 100, 101, 102, 103]}, index=index)
    monkeypatch.setattr(speculative_swing.intraday_timeframes, "fetch_intraday_frame",
                        lambda *a, **k: frame)
    monkeypatch.setattr(speculative_swing.live_quote, "fetch_alpaca_quote",
                        lambda *a, **k: {"status": "error"})
    monkeypatch.setattr(speculative_swing.live_quote, "fetch_finnhub_quote",
                        lambda *a, **k: {"status": "ok", "price": 102.5,
                                         "timestamp": int(point.timestamp()) - 20})
    result = speculative_swing._external_swing_confirmation(
        cfg, "MU", trigger=100.5, direction="long", point=point,
        settings={"confirmation_bars_1h": 2},
    )
    assert result["ready"] is True
    assert result["source"] == "finnhub"
    assert result["confirmation_closes"] == [101.0, 102.0]


def test_external_swing_confirmation_rejects_conflicting_quotes(monkeypatch):
    cfg = _cfg()
    point = datetime(2026, 9, 30, 17, 40, tzinfo=timezone.utc)
    index = pd.date_range("2026-09-30 09:30", periods=4, freq="1h", tz="America/New_York")
    frame = pd.DataFrame({"close": [99, 100, 101, 102]}, index=index)
    monkeypatch.setattr(speculative_swing.intraday_timeframes, "fetch_intraday_frame",
                        lambda *a, **k: frame)
    monkeypatch.setattr(speculative_swing.live_quote, "fetch_alpaca_quote",
                        lambda *a, **k: {"status": "ok", "price": 102.5,
                                         "timestamp": int(point.timestamp()) - 20})
    monkeypatch.setattr(speculative_swing.live_quote, "fetch_finnhub_quote",
                        lambda *a, **k: {"status": "ok", "price": 105.0,
                                         "timestamp": int(point.timestamp()) - 20})
    result = speculative_swing._external_swing_confirmation(
        cfg, "MU", trigger=100.5, direction="long", point=point,
        settings={"confirmation_bars_1h": 2},
    )
    assert result["ready"] is False
    assert "conflict" in result["reasons"][0]


def test_swing_watch_has_distinct_origin_expiry_and_agent_contract():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    watch_id, is_new = armed_watch.sync_signal(
        cfg, conn, signal, created_at=datetime(2026, 8, 19, tzinfo=timezone.utc)
    )
    assert is_new is True
    row = db.armed_watch_by_id(conn, watch_id)
    conditions = armed_watch._conditions(row)
    validation = conditions["validation"]
    assert validation["spec_origin"] == "AUTO_SWING"
    assert validation["spec_style"] == "SWING"
    assert validation["data_integrity_version"] == 28
    assert validation["swing_signal_type"] == "TECHNICAL_SWING"
    assert validation["swing_context"]["gate_status"] == "PASS"
    assert validation["require_session_rvol"] is False
    assert validation["mexc_offsession_enabled"] is False
    assert validation["min_activation_stop_pct"] == 2.5
    assert validation["max_activation_stop_pct"] == 10.0
    assert str(row["expires_at"]).startswith("2026-09-02")
    conn.close()


def test_fresh_swing_scan_reuses_event_blocked_lifecycle_row():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    watch_id, _ = armed_watch.sync_signal(cfg, conn, signal)
    db.update_armed_watch_conditions(
        conn, watch_id, conditions=armed_watch._conditions(db.armed_watch_by_id(conn, watch_id)),
        status="EVENT_BLOCKED", reason="earnings pending",
        checked_at=datetime.now(timezone.utc).isoformat(),
    )
    refreshed_id, is_new = armed_watch.sync_signal(cfg, conn, signal)
    assert refreshed_id == watch_id
    assert is_new is False
    assert db.armed_watch_by_id(conn, watch_id)["status"] == "WATCHING"
    conn.close()


def test_momentum_regular_monitor_does_not_consume_swing_watch(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    armed_watch.sync_signal(cfg, conn, signal)
    provider = SimpleNamespace(get_quotes=lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("regular momentum monitor must not fetch a swing watch")
    ))
    monkeypatch.setattr(armed_watch.live_quote, "market_session", lambda now: "REGULAR")
    result = armed_watch.run_monitor(
        cfg, conn, provider, send=False,
        now=datetime(2026, 8, 19, 14, 0, tzinfo=timezone.utc),
    )
    assert result["checked"] == 0
    assert result["triggered"] == []
    conn.close()


def test_mexc_hourly_bars_cannot_confirm_underlying_swing(monkeypatch):
    cfg = _cfg()
    index = pd.date_range("2026-08-19 00:00", periods=6, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "Open": [99, 100, 101, 102, 103, 104],
        "High": [100, 101, 102, 103, 104, 105],
        "Low": [98, 99, 100, 101, 102, 103],
        "Close": [99.5, 100.5, 101.5, 102.5, 103.5, 104.5],
        "Volume": [1] * 6, "Amount": [1] * 6,
    }, index=index)
    monkeypatch.setattr(
        mexc_stock_futures, "fetch_offsession_ohlcv",
        lambda *a, **k: {"status": "PASS", "frame": frame},
    )
    result = mexc_stock_futures.build_swing_confirmation_setup(
        cfg, "MEXC:MUSTOCK_USDT", trigger_level=102,
        now=datetime(2026, 8, 19, 7, 5, tzinfo=timezone.utc),
        max_extension_pct=5,
    )
    assert result["status"] == "UNAVAILABLE"
    assert result["ready"] is False
    assert "MEXC contract OHLC" in result["reasons"][0]


def test_swing_monitor_requires_complete_agent_chain(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn, pipeline="partial")
    # A partial automatic Swing pipeline is retained as deferred research by
    # the scan, but never becomes an activatable Armed Watch for the monitor
    # to rescue later.
    assert armed_watch.sync_signal(cfg, conn, signal) is None
    assert db.armed_watches(conn, status="WATCHING") == []
    conn.close()


def test_swing_monitor_triggers_manual_review_only(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    watch_id, _ = armed_watch.sync_signal(cfg, conn, signal)
    monkeypatch.setattr(speculative_swing.live_quote, "market_session", lambda *_: "REGULAR")
    monkeypatch.setattr(speculative_swing, "_external_swing_confirmation", lambda *a, **k: {
        "ready": True, "price": 102.5, "trend_1h": "up", "extension_pct": 0.98,
    })
    monkeypatch.setattr(
        mexc_stock_futures, "fetch_offsession_market_quality",
        lambda *a, **k: {
            "activation_allowed": True, "status": "PASS", "last": 102.5,
            "spread_pct": 0.1, "fair_last_divergence_pct": 0.1,
        },
    )
    monkeypatch.setattr(
        mexc_stock_futures, "build_swing_confirmation_setup",
        lambda *a, **k: {
            "ready": True, "price": 102.5, "trend_1h": "up",
            "extension_pct": 0.98, "reasons": [],
        },
    )
    monkeypatch.setattr(
        speculative_swing, "_refresh_entry_news",
        lambda *a, **k: {"status": "PASS", "blocked": False, "calls": 0, "items": 0},
    )
    result = speculative_swing.run_monitor(cfg, conn, send=False)
    assert result["automatic_trades"] == 0
    assert result["triggered"][0]["watch_id"] == watch_id
    assert db.armed_watch_by_id(conn, watch_id)["status"] == "TRIGGERED"
    assert conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"] == 0
    conn.close()


def test_warm_swing_stop_breach_is_invalidated_before_agent_review(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    signal.ai_review_details["watch_stage"] = "WARM"
    signal.ai_review_details["decision_trace"] = {
        "agent_pipeline_status": "pending_warm_watch",
    }
    watch_id, _ = armed_watch.sync_signal(cfg, conn, signal)
    monkeypatch.setattr(speculative_swing.live_quote, "market_session", lambda *_: "REGULAR")
    monkeypatch.setattr(speculative_swing, "_fresh_underlying_quote", lambda *a, **k: {
        "ready": True, "price": 96.0, "source": "alpaca",
    })
    monkeypatch.setattr(
        mexc_stock_futures, "fetch_offsession_market_quality",
        lambda *a, **k: {
            "activation_allowed": True, "status": "PASS", "last": 96.0,
            "spread_pct": 0.1, "fair_last_divergence_pct": 0.1,
        },
    )
    monkeypatch.setattr(
        mexc_stock_futures, "build_swing_confirmation_setup",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("stale WARM cannot confirm")),
    )

    result = speculative_swing.run_monitor(cfg, conn, send=False)

    row = db.armed_watch_by_id(conn, watch_id)
    assert result["triggered"] == []
    assert row["status"] == "LEVELS_STALE"
    assert row["last_price"] == 96.0
    assert "structural stop" in row["trigger_reason"].lower()
    assert conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"] == 0
    conn.close()


def test_warm_swing_distant_confirmation_requires_recalculation(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    signal.ai_review_details["watch_stage"] = "WARM"
    signal.ai_review_details["decision_trace"] = {
        "agent_pipeline_status": "pending_warm_watch",
    }
    watch_id, _ = armed_watch.sync_signal(cfg, conn, signal)
    monkeypatch.setattr(speculative_swing.live_quote, "market_session", lambda *_: "REGULAR")
    monkeypatch.setattr(speculative_swing, "_fresh_underlying_quote", lambda *a, **k: {
        "ready": True, "price": 98.0, "source": "alpaca",
    })
    monkeypatch.setattr(
        mexc_stock_futures, "fetch_offsession_market_quality",
        lambda *a, **k: {
            "activation_allowed": True, "status": "PASS", "last": 98.0,
            "spread_pct": 0.1, "fair_last_divergence_pct": 0.1,
        },
    )
    monkeypatch.setattr(
        mexc_stock_futures, "build_swing_confirmation_setup",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("distant trigger cannot confirm")),
    )

    result = speculative_swing.run_monitor(cfg, conn, send=False)

    row = db.armed_watch_by_id(conn, watch_id)
    assert result["triggered"] == []
    assert row["status"] == "LEVELS_STALE"
    assert row["last_price"] == 98.0
    assert "confirmation trigger" in row["trigger_reason"].lower()
    conn.close()


def test_fresh_negative_event_blocks_confirmed_swing(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    armed_watch.sync_signal(cfg, conn, signal)
    monkeypatch.setattr(speculative_swing.live_quote, "market_session", lambda *_: "REGULAR")
    monkeypatch.setattr(speculative_swing, "_external_swing_confirmation", lambda *a, **k: {
        "ready": True, "price": 102.5, "trend_1h": "up", "extension_pct": 0.98,
    })
    monkeypatch.setattr(
        mexc_stock_futures, "fetch_offsession_market_quality",
        lambda *a, **k: {
            "activation_allowed": True, "status": "PASS", "last": 102.5,
            "spread_pct": 0.1, "fair_last_divergence_pct": 0.1,
        },
    )
    monkeypatch.setattr(
        mexc_stock_futures, "build_swing_confirmation_setup",
        lambda *a, **k: {
            "ready": True, "price": 102.5, "trend_1h": "up",
            "extension_pct": 0.98, "reasons": [],
        },
    )
    monkeypatch.setattr(
        speculative_swing, "_refresh_entry_news",
        lambda *a, **k: {
            "status": "EVENT_BLOCKED", "blocked": True,
            "reason": "fresh material negative event: guidance_cut",
            "calls": 1, "items": 1,
        },
    )
    result = speculative_swing.run_monitor(cfg, conn, send=False)
    assert result["triggered"] == []
    assert result["agent_calls"] == 1
    assert "guidance_cut" in result["blocked"][0]["reason"]
    assert db.armed_watches(conn, status="WATCHING", limit=5)
    conn.close()


def test_swing_scan_has_no_candidate_count_quota(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    rows = []
    quotes = {
        "SPY": Quote(ticker="SPY", ok=True, return_20d_pct=2, data_age_minutes=1)
    }
    histories = {}
    for index in range(7):
        underlying = f"T{index}"
        ticker = f"MEXC:{underlying}STOCK_USDT"
        rows.append({"ticker": ticker, "symbol": f"{underlying}STOCK_USDT",
                     "underlying_ticker": underlying})
        quotes[underlying] = Quote(
            ticker=underlying, ok=True, price=100, source="test", data_age_minutes=1,
        )
        histories[underlying] = _history()

    class Provider:
        def get_quotes(self, tickers, use_cache=True, deadline_seconds=None):
            return {ticker: quotes[ticker] for ticker in tickers if ticker in quotes}

        def get_ohlc_history(self, ticker, use_cache=True):
            return histories.get(ticker)

    monkeypatch.setattr(mexc_stock_futures, "refresh_universe", lambda *a, **k: {})
    monkeypatch.setattr(mexc_stock_futures, "full_universe_rows", lambda *a, **k: rows)
    monkeypatch.setattr(digest, "build_digest", lambda *a, **k: {
        "market_regime": {"regime": "Bull"}, "macro_kill_switch_active": False,
        })
    def no_news(*args, **kwargs):
        kwargs.get("provider_status", {})["test"] = {
            "status": "ok", "company_tickers_checked": list(args[1]),
        }
        return []

    monkeypatch.setattr(news, "run_pipeline", no_news)
    monkeypatch.setattr(news, "persist_provider_health", lambda *a, **k: None)
    monkeypatch.setattr(
        mexc_spec_routine, "_classify_universe_news", lambda *a, **k: ([], 0, 0)
    )
    monkeypatch.setattr(speculative_swing, "evaluate_setup", lambda *a, **k: _setup())
    monkeypatch.setattr(
        speculative_swing, "_load_revision_contexts",
        lambda cfg, conn, tickers, *a, **k: {
            ticker: {
                "analyst_actions": [],
                "data_quality": {
                    "analyst_revision_feed": "AVAILABLE",
                    "estimate_revision_feed": "UNAVAILABLE",
                    "target_revision_feed": "UNAVAILABLE",
                },
                "_context_source": "TEST", "_context_updated_at": "2026-08-19T12:00:00+00:00",
            } for ticker in tickers
        },
    )
    monkeypatch.setattr(
        mexc_stock_futures, "fetch_offsession_market_quality",
        lambda *a, **k: {
            "activation_allowed": True, "status": "PASS", "last": 100.0,
            "spread_pct": 0.1, "fair_last_divergence_pct": 0.1,
        },
    )

    pipeline_state = {"value": "applied"}

    def funnel(cfg, conn, **kwargs):
        candidates = kwargs["candidates"]
        for signal in candidates:
            signal.ai_review_details["decision_trace"] = {
                "agent_pipeline_status": pipeline_state["value"]
            }
            signal.ai_review_details["swing_setup_v1"]["narrative"] = {
                "accelerating": True, "direction": "positive",
                "ticker": signal.analysis_ticker,
            }
            signal.ai_verdict = "watch"
        if pipeline_state["value"] == "partial":
            return [], {
                "calls": 0,
                "filtered": [],
                "web_research_calls": 0,
                "deferred_review": [
                    {"ticker": signal.ticker, "reason": "agent review timed out"}
                    for signal in candidates
                ],
            }
        return candidates, {"calls": 0, "filtered": [], "web_research_calls": 0}

    monkeypatch.setattr(speculative_swing, "_agent_funnel", funnel)
    result = speculative_swing.run_scan(
        cfg, conn, Provider(), send=False, persist=True,
        now=datetime(2026, 8, 19, tzinfo=timezone.utc),
    )
    assert result["candidates_built"] == 7
    assert len(result["watched"]) == 7
    assert len(db.armed_watches(conn, status="WATCHING", limit=20)) == 7
    conn.close()

    pipeline_state["value"] = "partial"
    deferred_conn = _conn()
    deferred = speculative_swing.run_scan(
        cfg, deferred_conn, Provider(), send=False, persist=True,
        now=datetime(2026, 8, 19, tzinfo=timezone.utc),
    )
    assert deferred["candidates_built"] == 7
    assert len(deferred["deferred_review"]) == 7
    assert len(deferred["watched"]) == 7
    assert len(deferred["warm_watched"]) == 7
    assert len(deferred["research_pending"]) == 7
    watches = db.armed_watches(deferred_conn, status="WATCHING", limit=20)
    assert len(watches) == 7
    assert all(
        armed_watch._conditions(row)["validation"]["watch_stage"] == "WARM"
        for row in watches
    )
    assert len(db.recent_speculative_shadow_candidates(deferred_conn, limit=20)) == 7
    deferred_conn.close()


def test_swing_scan_rejects_missing_quote_timestamp(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    row = {"ticker": "MEXC:MUSTOCK_USDT", "symbol": "MUSTOCK_USDT",
           "underlying_ticker": "MU"}

    class Provider:
        def get_quotes(self, tickers, use_cache=True, deadline_seconds=None):
            return {
                "SPY": Quote(ticker="SPY", ok=True, return_20d_pct=2, data_age_minutes=1),
                "MU": Quote(ticker="MU", ok=True, price=100, source="test"),
            }

        def get_ohlc_history(self, ticker, use_cache=True):
            raise AssertionError("stale/missing timestamp must block before history research")

    monkeypatch.setattr(mexc_stock_futures, "refresh_universe", lambda *a, **k: {})
    monkeypatch.setattr(mexc_stock_futures, "full_universe_rows", lambda *a, **k: [row])
    monkeypatch.setattr(digest, "build_digest", lambda *a, **k: {
        "market_regime": {"regime": "Bull"}, "macro_kill_switch_active": False,
    })
    monkeypatch.setattr(news, "run_pipeline", lambda *a, **k: [])
    monkeypatch.setattr(news, "persist_provider_health", lambda *a, **k: None)
    monkeypatch.setattr(
        mexc_spec_routine, "_classify_universe_news", lambda *a, **k: ([], 0, 0)
    )
    result = speculative_swing.run_scan(
        cfg, conn, Provider(), send=False, persist=False,
        now=datetime(2026, 8, 19, tzinfo=timezone.utc),
    )
    assert result["candidates_built"] == 0
    assert result["rejected"][0]["reason"] == "underlying quote timestamp unavailable"
    conn.close()


def test_swing_news_source_passes_share_bounded_budget(monkeypatch):
    cfg = _cfg()
    cfg.strategy["speculative_swing"].update({
        "manual_max_scan_seconds": 240,
        "news_total_stage_deadline_seconds": 75,
        "primary_news_stage_deadline_seconds": 30,
        "targeted_news_stage_deadline_seconds": 45,
        "news_agent_reserve_seconds": 120,
    })
    conn = _conn()
    row = {"ticker": "MEXC:MUSTOCK_USDT", "symbol": "MUSTOCK_USDT",
           "underlying_ticker": "MU"}

    class Provider:
        def get_quotes(self, tickers, use_cache=True, deadline_seconds=None):
            return {
                "SPY": Quote(ticker="SPY", ok=True, return_20d_pct=2, data_age_minutes=1),
                "MU": Quote(ticker="MU", ok=True, price=100, source="test",
                            data_age_minutes=1),
            }

        def get_ohlc_history(self, ticker, use_cache=True):
            return _history()

    calls = []
    def bounded_news(*args, **kwargs):
        calls.append(float(kwargs["deadline_seconds"]))
        kwargs.get("provider_status", {})["test"] = {"status": "ok"}
        return []

    monkeypatch.setattr(mexc_stock_futures, "refresh_universe", lambda *a, **k: {})
    monkeypatch.setattr(mexc_stock_futures, "full_universe_rows", lambda *a, **k: [row])
    monkeypatch.setattr(digest, "build_digest", lambda *a, **k: {
        "market_regime": {"regime": "Bull"}, "macro_kill_switch_active": False,
    })
    monkeypatch.setattr(news, "run_pipeline", bounded_news)
    monkeypatch.setattr(news, "persist_provider_health", lambda *a, **k: None)
    monkeypatch.setattr(speculative_swing, "evaluate_setup", lambda *a, **k: {
        "eligible": False, "reason": "no supported daily swing structure",
    })

    speculative_swing.run_scan(
        cfg, conn, Provider(), send=False, persist=False,
        origin="MANUAL_SWING", now=datetime(2026, 8, 19, tzinfo=timezone.utc),
    )
    assert calls == [30.0]
    conn.close()


def test_secondary_news_noise_does_not_wake_llm_without_swing_structure(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    row = {"ticker": "MEXC:MUSTOCK_USDT", "symbol": "MUSTOCK_USDT",
           "underlying_ticker": "MU"}
    noisy = news.NewsItem(
        ticker="MU", headline="Micron rating upgrade opinion",
        source="Aggregator", source_tier="secondary", freshness_status="fresh",
        relevance=3.0,
    )

    class Provider:
        def get_quotes(self, tickers, use_cache=True, deadline_seconds=None):
            return {
                "SPY": Quote(ticker="SPY", ok=True, return_20d_pct=2, data_age_minutes=1),
                "MU": Quote(ticker="MU", ok=True, price=100, source="test",
                            data_age_minutes=1),
            }

        def get_ohlc_history(self, ticker, use_cache=True):
            return _history()

    monkeypatch.setattr(mexc_stock_futures, "refresh_universe", lambda *a, **k: {})
    monkeypatch.setattr(mexc_stock_futures, "full_universe_rows", lambda *a, **k: [row])
    monkeypatch.setattr(digest, "build_digest", lambda *a, **k: {
        "market_regime": {"regime": "Bull"}, "macro_kill_switch_active": False,
    })
    monkeypatch.setattr(news, "run_pipeline", lambda *a, **k: [noisy])
    monkeypatch.setattr(news, "persist_provider_health", lambda *a, **k: None)
    monkeypatch.setattr(
        speculative_swing, "evaluate_setup",
        lambda *a, **k: {"eligible": False, "reason": "no supported daily swing structure"},
    )

    def classify(*args, **kwargs):
        assert kwargs["news_items"] == []
        assert kwargs["bounded"] is True
        return {"status": "no_items", "reviews": [], "calls": 0}

    monkeypatch.setattr(speculative_swing.agents, "classify_news", classify)
    result = speculative_swing.run_scan(
        cfg, conn, Provider(), send=False, persist=False,
        now=datetime(2026, 8, 19, tzinfo=timezone.utc),
    )
    assert result["agent_calls"] == 0
    assert result["candidates_built"] == 0
    conn.close()


def test_scheduler_exposes_distinct_swing_jobs():
    from services import scheduler
    assert hasattr(scheduler, "_run_speculative_swing_scan_job")
    assert hasattr(scheduler, "_run_speculative_swing_monitor_job")
    assert scheduler._run_speculative_swing_scan_job is not scheduler._run_mexc_spec_job


def test_foreign_mexc_underlyings_resolve_to_external_listings():
    cfg = _cfg()
    assert mexc_stock_futures._normalize_underlying("TENCENT", "", cfg=cfg) == "0700.HK"
    assert mexc_stock_futures._normalize_underlying("KIOXIA", "", cfg=cfg) == "285A.T"
    assert mexc_stock_futures._normalize_underlying("NAVER", "", cfg=cfg) == "035420.KS"
    assert mexc_stock_futures._normalize_underlying("MINIMAX", "", cfg=cfg) == "0100.HK"
    unsupported = {
        str(value).upper()
        for value in cfg.mexc_stock_futures_cfg["unsupported_external_underlyings"]
    }
    assert {"CXMT", "ENFLAME", "MOONSHOT", "MITSUBISHI"} <= unsupported


def test_swing_global_risk_remains_downgrade_only():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    before = signal.amount_usd
    policy = {
        "market_regime": "CORRECTION_RISK",
        "status": "OK",
        "policy": {
            "speculative_size_multiplier": 0.5,
            "new_speculative_entries": "ALLOWED",
            "breakout_entries": "DO_NOT_CHASE",
        },
    }
    global_market_risk.apply_signal_policy(signal, policy)
    assert signal.amount_usd <= before
    assert signal.action == "armed_watch"
    conn.close()


def test_technical_swing_skips_event_research_and_requires_final_review(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn, pipeline="")

    monkeypatch.setattr(speculative_swing.agents, "active", lambda *a, **k: True)
    from services.agents import research_agent, signal_review_agent, speculative_catalyst_validator
    monkeypatch.setattr(
        research_agent, "research",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("technical Swing needs no deep research")),
    )
    monkeypatch.setattr(
        speculative_catalyst_validator, "validate",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("technical Swing is not EVENT_SPEC")),
    )
    monkeypatch.setattr(
        signal_review_agent, "review",
        lambda cfg, runner, candidates, *a, **k: (
            candidates,
            {
                "applied": True, "calls": 1,
                "outcomes": {
                    (candidate.ticker.upper(), candidate.mode): {
                        "verdict": "watch", "reason": "clean technical Swing",
                    } for candidate in candidates
                },
            },
        ),
    )
    kept, result = speculative_swing._agent_funnel(
        cfg, conn, run_id=None, job_name="test", candidates=[signal],
        news_reviews=[], quotes={}, report={},
    )
    assert kept == [signal]
    assert result["pipeline_status"] == "applied"
    trace = signal.ai_review_details["decision_trace"]
    assert trace["required_stages"] == ["signal_review_agent"]
    conn.close()


def test_event_backed_swing_requires_catalyst_and_final_review(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn, pipeline="")
    signal.ai_review_details["swing_setup_v1"]["event"] = {
        "positive": True, "type": "earnings", "strength": "high",
        "sentiment": "positive", "catalyst_quality": "strong",
        "trusted_source": True, "already_priced_in": False,
    }
    signal.ai_review_details["swing_context"].update({
        "signal_type": "CATALYST_SWING", "gate_status": "PASS",
        "event_gate": "CONFIRMED_POSITIVE_CATALYST", "research_required": False,
    })
    # The canonical routing state owns this label even when the legacy raw
    # setup event object is absent or shaped differently.
    signal.ai_review_details["swing_setup_v1"]["event"] = {}
    assert speculative_swing._swing_research_requirements(signal)["event"] is True
    monkeypatch.setattr(speculative_swing.agents, "active", lambda *a, **k: True)
    from services.agents import research_agent, signal_review_agent, speculative_catalyst_validator
    monkeypatch.setattr(
        research_agent, "research",
        lambda cfg, conn, runner, candidates, *a, **k: {
            "briefs": {
                (candidate.ticker.upper(), candidate.mode): {"supports_signal": True}
                for candidate in candidates
            },
            "calls": 1, "web_research_calls": 0,
        },
    )
    monkeypatch.setattr(
        speculative_catalyst_validator, "validate",
        lambda cfg, runner, candidates, *a, **k: (
            candidates,
            {
                "calls": 1,
                "outcomes": {
                    (candidate.ticker.upper(), candidate.mode): {
                        "verdict": "watch", "reason": "event confirmed",
                    } for candidate in candidates
                },
            },
        ),
    )
    monkeypatch.setattr(
        signal_review_agent, "review",
        lambda cfg, runner, candidates, *a, **k: (
            candidates,
            {
                "applied": True, "calls": 1,
                "outcomes": {
                    (candidate.ticker.upper(), candidate.mode): {
                        "verdict": "watch", "reason": "reviewed",
                    } for candidate in candidates
                },
            },
        ),
    )
    kept, result = speculative_swing._agent_funnel(
        cfg, conn, run_id=None, job_name="test", candidates=[signal],
        news_reviews=[], quotes={}, report={},
    )
    assert kept == [signal]
    assert result["calls"] == 3
    trace = signal.ai_review_details["decision_trace"]
    assert trace["agent_pipeline_status"] == "applied"
    assert trace["required_stages"] == [
        "research_agent", "speculative_catalyst_validator", "signal_review_agent",
    ]
    conn.close()


def test_clean_technical_review_runs_before_slow_event_research(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    technical = _signal(cfg, conn, pipeline="")
    event = _signal(cfg, conn, pipeline="")
    event.ticker = "MEXC:CRWVSTOCK_USDT"
    event.analysis_ticker = "CRWV"
    event.ai_review_details["swing_setup_v1"]["event"] = {
        "positive": True, "type": "contract", "strength": "high",
        "sentiment": "positive", "catalyst_quality": "strong",
    }
    event.ai_review_details["swing_context"].update({
        "signal_type": "CATALYST_SWING", "gate_status": "PASS",
        "event_gate": "CONFIRMED_POSITIVE_CATALYST", "research_required": False,
    })
    order = []
    monkeypatch.setattr(speculative_swing.agents, "active", lambda *a, **k: True)
    from services.agents import research_agent, signal_review_agent, speculative_catalyst_validator

    def fake_review(cfg, runner, candidates, *a, **k):
        order.append("review:" + ",".join(signal.ticker for signal in candidates))
        return candidates, {"applied": True, "calls": 1, "outcomes": {
            (signal.ticker.upper(), signal.mode): {"verdict": "watch", "reason": "reviewed"}
            for signal in candidates
        }}

    def fake_research(cfg, conn, runner, candidates, *a, **k):
        order.append("research")
        return {"briefs": {
            (signal.ticker.upper(), signal.mode): {"ticker": signal.ticker}
            for signal in candidates
        }, "calls": 1}

    monkeypatch.setattr(signal_review_agent, "review", fake_review)
    monkeypatch.setattr(research_agent, "research", fake_research)
    monkeypatch.setattr(speculative_catalyst_validator, "validate", lambda cfg, runner, candidates, *a, **k: (
        order.append("catalyst") or candidates,
        {"calls": 1, "outcomes": {
            (signal.ticker.upper(), signal.mode): {"verdict": "watch"}
            for signal in candidates
        }},
    ))

    kept, result = speculative_swing._agent_funnel(
        cfg, conn, run_id=None, job_name="test", candidates=[technical, event],
        news_reviews=[], quotes={}, report={},
    )
    assert kept == [technical, event]
    assert order[0] == f"review:{technical.ticker}"
    assert order[1:] == ["research", "catalyst", f"review:{event.ticker}"]
    assert result["pipeline_status"] == "applied"
    conn.close()


def test_failed_final_review_keeps_internal_candidate_partial(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn, pipeline="")
    monkeypatch.setattr(
        speculative_swing.agents, "active",
        lambda cfg, name: name == "signal_review_agent",
    )
    from services.agents import signal_review_agent
    monkeypatch.setattr(
        signal_review_agent, "review",
        lambda cfg, runner, candidates, *a, **k: (
            candidates, {"applied": False, "calls": 1, "outcomes": {}},
        ),
    )
    kept, result = speculative_swing._agent_funnel(
        cfg, conn, run_id=None, job_name="test", candidates=[signal],
        news_reviews=[], quotes={}, report={},
    )
    assert kept == [signal]
    assert result["pipeline_status"] == "partial"
    assert signal.ai_review_details["decision_trace"]["agent_pipeline_status"] == "partial"
    conn.close()


def test_incomplete_agent_pipeline_is_internal_only():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn, pipeline="partial")
    result = speculative_swing._outbound_selection(
        [signal], {signal.ticker: {"history": _history()}}, cfg.speculative_swing_cfg,
    )
    assert result[signal.ticker]["eligible"] is False
    assert "deferred internal review" in result[signal.ticker]["reason"]
    conn.close()


def test_unclassified_fresh_headline_is_internal_only():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    signal.ai_review_details["swing_setup_v1"]["news_classification"] = {
        "status": "fallback_rules", "complete": False, "blocked": True,
    }
    signal.ai_review_details["swing_context"].update({
        "signal_type": None, "gate_status": "RESEARCH_REQUIRED",
        "event_gate": "EVENT_CLASSIFICATION_UNRESOLVED",
    })
    result = speculative_swing._outbound_selection(
        [signal], {signal.ticker: {"history": _history()}}, cfg.speculative_swing_cfg,
    )
    assert result[signal.ticker]["eligible"] is False
    assert "context gate is RESEARCH_REQUIRED" in result[signal.ticker]["reason"]
    conn.close()


def test_correlated_technical_swings_are_deduped_only_for_outbound():
    cfg = _cfg()
    conn = _conn()
    first = _signal(cfg, conn)
    second = _signal(cfg, conn)
    second.ticker = "MEXC:AMKRSTOCK_USDT"
    second.analysis_ticker = "AMKR"
    first.score = 80
    second.score = 79
    result = speculative_swing._outbound_selection(
        [first, second], {
            first.ticker: {"history": _history()},
            second.ticker: {"history": _history()},
        }, cfg.speculative_swing_cfg,
    )
    assert sum(bool(row["eligible"]) for row in result.values()) == 1
    assert "correlated technical duplicate" in result[second.ticker]["reason"]
    conn.close()


def test_auto_short_is_researched_but_not_sent_without_short_delivery_policy():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    signal.ai_review_details["swing_setup_v1"]["direction"] = "short"
    result = speculative_swing._outbound_selection(
        [signal], {signal.ticker: {"history": _history()}}, cfg.speculative_swing_cfg,
    )
    assert result[signal.ticker]["eligible"] is False
    assert result[signal.ticker]["reason_code"] == "AUTOMATIC_SHORT_DISABLED"
    conn.close()


def test_long_with_persistent_negative_estimate_revisions_is_internal_only():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    signal.ai_review_details["swing_context"]["analyst_context"] = {
        "estimate_revisions": {"periods": {
            "30": {"eps_pct": -1.2}, "60": {"eps_pct": -3.4},
            "90": {"eps_pct": -4.0},
        }},
    }
    result = speculative_swing._outbound_selection(
        [signal], {signal.ticker: {"history": _history()}}, cfg.speculative_swing_cfg,
    )
    assert result[signal.ticker]["eligible"] is False
    assert result[signal.ticker]["reason_code"] == "ESTIMATE_REVISION_CONFLICT"
    conn.close()


def test_wide_mexc_spread_cannot_create_a_user_facing_swing_watch():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    signal.execution_quality = {
        "quote_usable": True, "delivery_allowed": False,
        "activation_reasons": ["spread 2.03% exceeds limit 0.75%"],
    }
    result = speculative_swing._outbound_selection(
        [signal], {signal.ticker: {"history": _history()}}, cfg.speculative_swing_cfg,
    )
    assert result[signal.ticker]["eligible"] is False
    assert result[signal.ticker]["reason_code"] == "MEXC_EXECUTION_NOT_READY"
    conn.close()


def test_swing_agent_payload_is_compact_and_style_aware():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    signal.ai_review_details["swing_setup_v1"]["huge_raw_page"] = "x" * 100_000
    payload = compact_speculative_signal(signal)
    assert len(json.dumps(payload)) < 15_000
    assert "huge_raw_page" not in payload["swing_setup"]
    assert mode_contract_for_signal(signal)["horizon"] == "3-20 trading days"
    assert payload["thesis"][0] == "daily uptrend intact"
    assert payload["risks"][0].startswith("Structural invalidation")
    assert payload["thesis"] != list("daily uptrend intact")
    conn.close()


def test_watch_message_does_not_present_capacity_as_committed_capital():
    cfg = _cfg()
    conn = _conn()
    text = speculative_swing.render_watch(_signal(cfg, conn), 7, origin="AUTO_SWING")
    assert "Conditional maximum after activation" in text
    assert "not committed capital" in text
    conn.close()


def test_agent_free_swing_scan_cannot_persist(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    result = speculative_swing.run_scan(
        cfg, conn, SimpleNamespace(), send=False, persist=True, use_agents=False,
    )
    assert result["ok"] is False
    assert "diagnostic dry-runs only" in result["error"]
    assert db.armed_watches(conn, status="WATCHING", limit=10) == []
    conn.close()


def test_overlapping_scheduled_swing_scan_is_skipped(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    db.start_routine_run(conn, speculative_swing.AUTO_SCAN)
    monkeypatch.setattr(
        mexc_stock_futures, "refresh_universe",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("overlap must skip before network")),
    )
    result = speculative_swing.run_scan(
        cfg, conn, SimpleNamespace(), send=False, persist=True,
        now=datetime.now(timezone.utc), job_name=speculative_swing.PREMARKET_REFRESH,
    )
    assert result["ok"] is True
    assert "still running" in result["skipped"]
    conn.close()


def test_context_packet_creates_only_two_explicit_swing_types():
    provider = {"status": "AVAILABLE", "absence_can_be_proven": True, "providers": ["OK"]}
    technical = speculative_swing._build_context_packet(
        ticker="MEXC:MUSTOCK_USDT", underlying="MU", event=None, narrative=None,
        news_classification={"status": "no_items", "complete": True, "blocked": False},
        news_provider=provider,
        revision_state={
            "analyst_actions": [],
            "data_quality": {"analyst_revision_feed": "AVAILABLE"},
        }, raw_headlines=[], now=datetime.now(timezone.utc),
    )
    assert technical["signal_type"] == "TECHNICAL_SWING"
    assert technical["event_gate"] == "NO_MATERIAL_EVENT_RISK"
    assert technical["gate_status"] == "PASS"

    catalyst = speculative_swing._build_context_packet(
        ticker="MEXC:MUSTOCK_USDT", underlying="MU", event={
            "event_type": "earnings", "event_strength": "high",
            "sentiment": "positive", "catalyst_quality": "strong",
            "source_tier": "tier_1", "source": "issuer IR",
            "already_priced_in": False,
        }, narrative=None,
        news_classification={"status": "applied", "complete": True, "blocked": False},
        news_provider=provider, revision_state={}, raw_headlines=[],
        now=datetime.now(timezone.utc),
    )
    assert catalyst["signal_type"] == "CATALYST_SWING"
    assert catalyst["event_gate"] == "CONFIRMED_POSITIVE_CATALYST"
    assert catalyst["gate_status"] == "PASS"


def test_upcoming_earnings_routes_swing_to_post_earnings_review():
    packet = speculative_swing._build_context_packet(
        ticker="MEXC:SNOWSTOCK_USDT", underlying="SNOW", event=None, narrative=None,
        news_classification={"status": "no_items", "complete": True, "blocked": False},
        news_provider={"status": "AVAILABLE", "absence_can_be_proven": True},
        revision_state={}, raw_headlines=[], now=datetime.now(timezone.utc),
        calendar_risk={
            "calendar_status": "AVAILABLE", "calendar_fresh": True, "hard_block": False,
            "reason": None,
            "events": [{"event_type": "earnings", "event_date": "2026-09-02", "trading_days": 12}],
            "event_policy": {"event_block": False, "activation_allowed": True},
        },
        pre_earnings_review_trading_days=20,
    )
    assert packet["signal_type"] == "TECHNICAL_SWING"
    assert packet["gate_status"] == "POST_EARNINGS_REVIEW"
    assert packet["event_gate"] == "EARNINGS_IN_REVIEW_WINDOW"
    assert packet["earnings_label"] == "EARNINGS IN 12 TRADING DAYS (2026-09-02)"

    cfg = _cfg()
    conn = _conn()
    setup = _setup()
    setup["context_packet"] = packet
    signal = speculative_swing._build_signal(
        cfg, conn, ticker="MEXC:SNOWSTOCK_USDT", underlying="SNOW",
        quote=Quote(ticker="SNOW", ok=True, price=100, source="test"),
        setup=setup, sector="ai_productivity_tier_c", origin="AUTO_SWING",
    )
    assert signal.activation_allowed is False
    assert signal.event_context["event_block"] is True
    assert armed_watch.sync_signal(cfg, conn, signal) is None
    conn.close()


def test_calendar_unavailable_is_explicit_research_gap():
    packet = speculative_swing._build_context_packet(
        ticker="MEXC:MUSTOCK_USDT", underlying="MU", event=None, narrative=None,
        news_classification={"status": "no_items", "complete": True, "blocked": False},
        news_provider={"status": "AVAILABLE", "absence_can_be_proven": True},
        revision_state={}, raw_headlines=[], now=datetime.now(timezone.utc),
        calendar_risk={
            "calendar_status": "UNAVAILABLE", "calendar_fresh": False, "hard_block": False,
            "reason": "event calendar unavailable", "events": [], "event_policy": {},
        },
    )
    assert packet["gate_status"] == "RESEARCH_REQUIRED"
    assert packet["event_gate"] == "EVENT_CALENDAR_UNAVAILABLE"
    assert any(gap["field"] == "earnings_calendar" for gap in packet["critical_gaps"])


def test_suppressed_swing_candidate_is_persisted_only_as_shadow_audit():
    conn = _conn()
    row_id = db.save_speculative_shadow_candidate(conn, {
        "run_id": 1, "job_name": "test", "ticker": "MEXC:BKRSTOCK_USDT",
        "underlying_ticker": "BKR", "setup_type": "SWING_TREND_PULLBACK",
        "score": 77.4, "confidence": 40.0,
        "reason_code": "TECHNICAL_SCORE_BELOW_OUTBOUND_FLOOR",
        "reason": "Technical Swing quality is below 78.0",
        "details": {"agent_status": "applied"}, "fingerprint": "shadow-bkr-v1",
    })
    assert row_id > 0
    rows = db.recent_speculative_shadow_candidates(conn)
    assert len(rows) == 1
    assert rows[0]["ticker"] == "MEXC:BKRSTOCK_USDT"
    assert db.armed_watches(conn, status="WATCHING", limit=10) == []
    conn.close()


def test_news_triage_sends_only_material_headlines_to_semantic_classifier():
    cfg = _cfg()
    material, counts = speculative_swing._triage_swing_news([{
        "ticker": "RTX", "headline": "RTX wins $2 billion multiyear contract",
        "source_tier": "secondary", "freshness_status": "fresh", "relevance": 0.5,
    }, {
        "ticker": "RTX", "headline": "Three things investors should know about RTX",
        "source_tier": "secondary", "freshness_status": "fresh", "relevance": 0.8,
    }], cfg.news_cfg)
    assert [row["headline"] for row in material] == [
        "RTX wins $2 billion multiyear contract"
    ]
    assert counts["RTX"] == {"material": 1, "noise": 1}


def test_material_but_unconfirmed_event_cannot_become_technical_no_event():
    packet = speculative_swing._build_context_packet(
        ticker="MEXC:RTXSTOCK_USDT", underlying="RTX", event={
            "event_type": "contract", "event_strength": "high",
            "sentiment": "positive", "catalyst_quality": "strong",
            "source_tier": "secondary", "source": "aggregator",
            "already_priced_in": False,
        }, narrative=None,
        news_classification={"status": "applied", "complete": True, "blocked": False},
        news_provider={"status": "AVAILABLE", "absence_can_be_proven": True},
        revision_state={}, raw_headlines=[], now=datetime.now(timezone.utc),
    )
    assert packet["signal_type"] is None
    assert packet["event_gate"] == "MATERIAL_EVENT_UNRESOLVED"
    assert packet["gate_status"] == "RESEARCH_REQUIRED"


def test_priced_in_event_cannot_create_catalyst_swing():
    packet = speculative_swing._build_context_packet(
        ticker="MEXC:MUSTOCK_USDT", underlying="MU", event={
            "event_type": "earnings", "event_strength": "high",
            "sentiment": "positive", "catalyst_quality": "strong",
            "source_tier": "trusted", "source": "Reuters",
            "already_priced_in": "likely",
        }, narrative=None,
        news_classification={"status": "applied", "complete": True, "blocked": False},
        news_provider={"status": "AVAILABLE", "absence_can_be_proven": True},
        revision_state={}, raw_headlines=[], now=datetime.now(timezone.utc),
    )
    assert packet["signal_type"] is None
    assert packet["event_gate"] == "MATERIAL_EVENT_UNRESOLVED"


def test_strict_swing_event_confirmation_rejects_secondary_or_indirect_catalyst():
    reviews = [{
        "ticker": "MEXC:RTXSTOCK_USDT", "event_type": "contract",
        "event_strength": "high", "sentiment": "positive",
        "catalyst_quality": "strong", "already_priced_in": "unlikely",
        "source_tier": "secondary", "source": "Aggregator", "red_flags": [],
    }, {
        "ticker": "MEXC:RTXSTOCK_USDT", "event_type": "contract",
        "event_strength": "medium", "sentiment": "positive",
        "catalyst_quality": "medium", "already_priced_in": "unlikely",
        "source_tier": "trusted", "source": "CNBC",
        "red_flags": ["headline does not explicitly name RTX"],
    }]
    event = mexc_spec_routine._event_features_from_news(
        reviews, strict_confirmation=True,
    )["MEXC:RTXSTOCK_USDT"]
    assert event["scout_verified_catalyst"] is False
    packet = speculative_swing._build_context_packet(
        ticker="MEXC:RTXSTOCK_USDT", underlying="RTX", event=event, narrative=None,
        news_classification={"status": "applied", "complete": True, "blocked": False},
        news_provider={"status": "AVAILABLE", "absence_can_be_proven": True},
        revision_state={}, raw_headlines=[], now=datetime.now(timezone.utc),
    )
    assert packet["signal_type"] is None
    assert packet["event_gate"] == "MATERIAL_EVENT_UNRESOLVED"


def test_fresh_structured_upgrade_can_create_catalyst_swing():
    packet = speculative_swing._build_context_packet(
        ticker="MEXC:MUSTOCK_USDT", underlying="MU", event=None, narrative=None,
        news_classification={"status": "no_items", "complete": True, "blocked": False},
        news_provider={"status": "AVAILABLE", "absence_can_be_proven": True},
        revision_state={
            "analyst_actions": [{
                "action": "upgrade", "age_days": 0,
                "institution": "Example Bank", "source": "structured_feed",
            }],
            "data_quality": {"analyst_revision_feed": "AVAILABLE"},
        }, raw_headlines=[], now=datetime.now(timezone.utc),
    )
    assert packet["signal_type"] == "CATALYST_SWING"
    assert packet["event_gate"] == "CONFIRMED_POSITIVE_CATALYST"
    assert packet["cause_of_move"]["kind"] == "analyst_revision"


def test_analyst_catalyst_requires_research_and_catalyst_validation():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    signal.ai_review_details["swing_context"].update({
        "signal_type": "CATALYST_SWING", "gate_status": "PASS",
        "event_gate": "CONFIRMED_POSITIVE_CATALYST",
    })
    requirements = speculative_swing._swing_research_requirements(signal)
    assert requirements["research"] is True
    assert requirements["event"] is True
    conn.close()


def test_recent_negative_revision_blocks_swing_context():
    packet = speculative_swing._build_context_packet(
        ticker="MEXC:MUSTOCK_USDT", underlying="MU", event=None, narrative=None,
        news_classification={"status": "no_items", "complete": True, "blocked": False},
        news_provider={"status": "AVAILABLE", "absence_can_be_proven": True},
        revision_state={
            "analyst_actions": [{"action": "downgrade", "age_days": 2}],
            "data_quality": {"analyst_revision_feed": "AVAILABLE"},
        }, raw_headlines=[], now=datetime.now(timezone.utc),
    )
    assert packet["gate_status"] == "BLOCKED"
    assert packet["signal_type"] is None


def test_news_provider_failure_cannot_become_no_event_confirmation():
    packet = speculative_swing._build_context_packet(
        ticker="MEXC:MUSTOCK_USDT", underlying="MU", event=None, narrative=None,
        news_classification={"status": "unavailable", "complete": False, "blocked": False},
        news_provider={
            "status": "PROVIDER_UNAVAILABLE", "absence_can_be_proven": False,
            "providers": ["TIMEOUT"],
        }, revision_state={}, raw_headlines=[], now=datetime.now(timezone.utc),
    )
    assert packet["signal_type"] is None
    assert packet["event_gate"] == "NEWS_PROVIDER_UNAVAILABLE"
    assert packet["gate_status"] == "RESEARCH_REQUIRED"
    assert packet["research_requests"][0]["category"] == "event_confirmation"


def test_no_analyst_coverage_is_distinct_from_provider_unavailable():
    no_coverage = speculative_swing._compact_revision_context({
        "analyst_actions": [],
        "data_quality": {"analyst_revision_feed": "AVAILABLE"},
    })
    unavailable = speculative_swing._compact_revision_context({
        "analyst_actions": [],
        "data_quality": {"analyst_revision_feed": "UNAVAILABLE"},
    })
    assert no_coverage["status"] == "NO_ANALYST_COVERAGE"
    assert unavailable["status"] == "PROVIDER_UNAVAILABLE"


def test_fundamental_reset_blocks_both_swing_types():
    packet = speculative_swing._build_context_packet(
        ticker="MEXC:MUSTOCK_USDT", underlying="MU", event=None, narrative=None,
        news_classification={"status": "no_items", "complete": True, "blocked": False},
        news_provider={"status": "AVAILABLE", "absence_can_be_proven": True},
        revision_state={
            "fundamental_reset": True, "analyst_actions": [],
            "data_quality": {"analyst_revision_feed": "AVAILABLE"},
        }, raw_headlines=[], now=datetime.now(timezone.utc),
    )
    assert packet["gate_status"] == "BLOCKED"


def test_final_agent_cannot_bypass_unresolved_context():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    signal.ai_verdict = "send"
    signal.confidence = 99
    signal.ai_review_details["swing_context"].update({
        "signal_type": None, "gate_status": "RESEARCH_REQUIRED",
        "event_gate": "EVENT_CLASSIFICATION_UNRESOLVED",
    })
    result = speculative_swing._outbound_selection(
        [signal], {signal.ticker: {"history": _history()}}, cfg.speculative_swing_cfg,
    )
    assert result[signal.ticker]["eligible"] is False
    assert "context gate" in result[signal.ticker]["reason"]
    conn.close()


def test_stale_context_is_quarantined_before_market_checks(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    signal.ai_review_details["swing_context"]["as_of"] = (
        datetime.now(timezone.utc) - pd.Timedelta(hours=72)
    ).isoformat(timespec="seconds")
    armed_watch.sync_signal(cfg, conn, signal)
    monkeypatch.setattr(
        mexc_stock_futures, "fetch_offsession_market_quality",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("stale context must gate first")),
    )
    result = speculative_swing.run_monitor(cfg, conn, send=False)
    assert result["triggered"] == []
    assert "stale" in result["quarantined"][0]["reason"].lower()
    conn.close()


def test_prior_context_version_is_recalculated_before_any_swing_activation(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    signal.ai_review_details["swing_context"]["version"] = 3
    signal.ai_review_details["swing_setup_v1"]["context_packet"]["version"] = 3
    armed_watch.sync_signal(cfg, conn, signal)
    monkeypatch.setattr(
        mexc_stock_futures, "fetch_offsession_market_quality",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("old context must gate first")),
    )
    result = speculative_swing.run_monitor(cfg, conn, send=False)
    assert result["triggered"] == []
    assert "recalculation" in result["quarantined"][0]["reason"].lower()
    assert db.armed_watch_by_id(conn, 1)["status"] == "READY_FOR_RECALCULATION"
    conn.close()


def test_swing_notifications_name_the_signal_type():
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn)
    watch = speculative_swing.render_watch(signal, 9, origin="AUTO_SWING")
    assert "AUTO TECHNICAL SWING WATCH" in watch
    assert "Event gate: NO_MATERIAL_EVENT_RISK" in watch
    watch_id, _ = armed_watch.sync_signal(cfg, conn, signal)
    row = db.armed_watch_by_id(conn, watch_id)
    entry = speculative_swing.render_entry(
        row, {"trend_1h": "up", "extension_pct": 0.5},
        {"entry": 102.0, "stop": 96.0, "targets": [114.0], "rr_tp1": 2.0},
    )
    assert "AUTO TECHNICAL SWING ENTRY READY" in entry
    conn.close()


def test_mexc_web_gateway_allows_only_bounded_context_categories():
    from services.web_research_gateway import MODE_PERMISSIONS
    assert "event_confirmation" in MODE_PERMISSIONS["MEXC_SPEC"]
    assert "analyst_context" in MODE_PERMISSIONS["MEXC_SPEC"]
    assert "macro_context" not in MODE_PERMISSIONS["MEXC_SPEC"]


def test_agent_quota_cannot_silently_disable_required_web_research(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal(cfg, conn, pipeline="")
    signal.ai_review_details["swing_context"].update({
        "signal_type": None, "gate_status": "RESEARCH_REQUIRED",
        "event_gate": "EVENT_CLASSIFICATION_UNRESOLVED", "research_required": True,
        "research_requests": [{
            "question": "Verify the recent MU event from official sources",
            "reason": "event safety unresolved", "category": "event_confirmation",
            "missing_fields": ["recent_event_context"], "priority": "HIGH",
        }],
    })
    monkeypatch.setattr(speculative_swing.agents, "active", lambda *a, **k: True)
    from services.agents import research_agent, signal_review_agent
    monkeypatch.setattr(
        research_agent, "research",
        lambda *a, **k: {"briefs": {}, "calls": 1, "web_research_calls": 0},
    )
    monkeypatch.setattr(
        signal_review_agent, "review",
        lambda cfg, runner, candidates, *a, **k: (
            candidates, {"applied": True, "calls": 1, "outcomes": {
                (candidate.ticker.upper(), candidate.mode): {
                    "verdict": "watch", "reason": "context unresolved",
                } for candidate in candidates
            }},
        ),
    )

    class Gateway:
        def resolve_agent_requests(self, *args, **kwargs):
            return {
                "status": "RESEARCH_REQUEST_UNRESOLVED", "evidence": [],
                "web_research_calls": 1, "pages_reviewed": 0,
            }

    from services import web_research_gateway
    monkeypatch.setattr(web_research_gateway, "gateway", lambda *a, **k: Gateway())
    kept, result = speculative_swing._agent_funnel(
        cfg, conn, run_id=None, job_name="test", candidates=[signal],
        news_reviews=[], quotes={}, report={},
    )
    assert kept == [signal]
    assert result["web_research_calls"] == 1
    assert signal.ai_review_details["swing_context"]["web_research"]["attempted"] is True
    outbound = speculative_swing._outbound_selection(
        kept, {signal.ticker: {"history": _history()}}, cfg.speculative_swing_cfg,
    )
    assert outbound[signal.ticker]["eligible"] is False
    conn.close()


def test_agent_funnel_reports_deadline_crossed_by_final_call(monkeypatch):
    cfg = _cfg()
    cfg.strategy["speculative_swing"]["agent_deadline_seconds"] = 30
    conn = _conn()
    signal = _signal(cfg, conn, pipeline="")
    times = iter([0.0, 0.0, 31.0, 31.0])
    monkeypatch.setattr(speculative_swing.time, "perf_counter", lambda: next(times, 31.0))
    monkeypatch.setattr(speculative_swing.agents, "active", lambda *a, **k: True)
    from services.agents import signal_review_agent
    monkeypatch.setattr(
        signal_review_agent, "review",
        lambda cfg, runner, candidates, *a, **k: (
            candidates, {"applied": True, "calls": 1, "outcomes": {
                (candidate.ticker.upper(), candidate.mode): {
                    "verdict": "watch", "reason": "reviewed",
                } for candidate in candidates
            }},
        ),
    )
    _, result = speculative_swing._agent_funnel(
        cfg, conn, run_id=None, job_name="test", candidates=[signal],
        news_reviews=[], quotes={}, report={},
    )
    assert result["deadline_exceeded"] is True
    conn.close()


def test_revision_context_refresh_has_no_total_candidate_quota(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    tickers = [f"T{index}" for index in range(45)]
    calls = []

    def scan(cfg, conn, chunk, quotes, **kwargs):
        calls.append(list(chunk))
        return {
            ticker: {
                "ticker": ticker, "analyst_actions": [],
                "data_quality": {"analyst_revision_feed": "AVAILABLE"},
                "updated_at": datetime.now(timezone.utc).isoformat(),
            } for ticker in chunk
        }

    monkeypatch.setattr(speculative_swing.expectation_change, "scan_universe", scan)
    states = speculative_swing._load_revision_contexts(
        cfg, conn, tickers,
        {ticker: Quote(ticker=ticker, ok=True, price=10) for ticker in tickers},
        [], now=datetime.now(timezone.utc), persist=False,
    )
    assert len(states) == 45
    assert sum(len(chunk) for chunk in calls) == 45
    assert len(calls) == 3
    conn.close()
