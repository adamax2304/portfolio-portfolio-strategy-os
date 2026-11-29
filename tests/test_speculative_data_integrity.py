"""Batch 24 regressions for speculative data integrity and trade construction."""
from __future__ import annotations

from app.config import Config
from services import armed_watch, db
from services import speculative_data_quality as quality
from services import trade_signals as signals
from services.prices import Quote


BAC_TIERS = {
    "aggressive": 61.84,
    "preferred": 62.65,
    "confirmation": 63.27,
}
BAC_STOP = 58.4344
BAC_TARGETS = [68.9132, 72.67]


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def test_bac_stale_quote_blocks_before_setup_or_level_construction(monkeypatch):
    cfg = Config(load_env=False)
    quote = Quote(
        ticker="MEXC:BACSTOCK_USDT",
        ok=True,
        source="external_underlying",
        price=62.65,
        volume_ratio=0.0,
    )
    quote.underlying_ticker = "BAC"
    quote.mexc_contract_size = 0.01
    monkeypatch.setattr(
        signals.live_quote,
        "build_live_quote_context",
        lambda *args, **kwargs: {
            "source": "finnhub",
            "live_price": 62.62,
            "timestamp": 1785268800,
            "data_age_seconds": 60188.0,
            "session": "REGULAR",
            "freshness": "STALE",
            "conflict": None,
            "cache_hit": True,
            "cache_created_at": "2026-07-29T15:43:00+03:00",
            "fallback_used": False,
        },
    )
    monkeypatch.setattr(
        signals,
        "_market_intraday_context",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("setup/levels must not be built from stale data")
        ),
    )

    result = signals._make_speculative_signal(
        cfg,
        cfg.speculative_cfg,
        250.0,
        [],
        55.0,
        "MEXC:BACSTOCK_USDT",
        {},
        quote,
        10.0,
        market_regime="range",
    )

    assert result.action == "data_blocked"
    assert result.signal_status == "DATA_BLOCKED"
    assert result.precision_allowed is False
    assert result.entry_price is None
    assert result.entry_tiers == {}
    assert result.stop_price is None
    assert result.target_prices == []
    assert result.volume_confirmation == {}
    assert result.data_integrity_audit["gate_decisions"]["watch_created"] is False
    assert armed_watch.sync_signal(cfg, _conn(), result) is None

    rendered = signals.render_telegram(result)
    assert rendered.startswith("DATA STATUS: BLOCKED - STALE")
    assert "WATCH CREATED: NO" in rendered
    assert "ACTIVATION ALLOWED: NO" in rendered
    assert "buy now" not in rendered.lower()
    assert "Entry:" not in rendered


def test_bac_reward_risk_is_computed_and_gated_per_entry_tier():
    rows = quality.reward_risk_by_tier(
        BAC_TIERS, BAC_STOP, BAC_TARGETS, min_rr=1.2
    )

    assert rows["aggressive"]["rr_tp1"] == 2.08
    assert rows["preferred"]["rr_tp1"] == 1.49
    assert rows["confirmation"]["rr_tp1"] == 1.17
    assert rows["aggressive"]["status"] == "PASS"
    assert rows["preferred"]["status"] == "PASS"
    assert rows["confirmation"]["status"] == "REJECTED_RR"
    assert quality.passing_tiers(rows) == {
        "aggressive": 61.84,
        "preferred": 62.65,
    }


def test_missing_and_genuine_zero_relative_volume_are_distinct():
    missing = quality.relative_volume(
        None, status="UNAVAILABLE", reason="fresh intraday volume missing"
    )
    zero = quality.relative_volume(
        0.0, status="AVAILABLE", inputs={"current_cumulative_volume": 0.0}
    )

    assert missing["relative_volume"] is None
    assert missing["relative_volume_status"] == "UNAVAILABLE"
    assert zero["relative_volume"] == 0.0
    assert zero["relative_volume_status"] == "AVAILABLE"


def test_bac_breakout_extension_cannot_be_low_chase_risk():
    result = quality.chase_assessment(
        price=62.65,
        breakout_event={"event": "breakout", "level": 56.14},
        atr=2.0,
        ema20=58.0,
        ema50=55.0,
        volume={
            "relative_volume": None,
            "relative_volume_status": "UNAVAILABLE",
        },
    )

    assert result["breakout_extension_pct"] == 11.6
    assert result["breakout_extension_atr"] == 3.25
    assert result["chase_risk"] == "high"


def test_momentum_breakout_in_range_penalizes_missing_or_weak_volume_without_blocking():
    unavailable = quality.setup_regime(
        "Momentum Breakout",
        "range",
        {"relative_volume": None, "relative_volume_status": "UNAVAILABLE"},
    )
    weak = quality.setup_regime(
        "Momentum Breakout",
        "range",
        {"relative_volume": 1.1, "relative_volume_status": "AVAILABLE"},
    )
    exceptional = quality.setup_regime(
        "Momentum Breakout",
        "range",
        {"relative_volume": 2.0, "relative_volume_status": "AVAILABLE"},
    )

    assert unavailable["setup_regime_compatibility"] == "REDUCED"
    assert weak["setup_regime_compatibility"] == "REDUCED"
    assert exceptional["setup_regime_compatibility"] == "REDUCED"
    assert unavailable["compatibility_penalty"] > weak["compatibility_penalty"] > exceptional["compatibility_penalty"]


def test_missing_inputs_cap_entry_and_risk_scores_instead_of_improving_them():
    capped = quality.apply_score_caps(
        100.0,
        80.0,
        preflight={"precision_allowed": False},
        volume={"relative_volume_status": "UNAVAILABLE"},
        rr_rows={
            "aggressive": {"rr_tp1": None, "status": "UNAVAILABLE"},
            "preferred": {"rr_tp1": None, "status": "UNAVAILABLE"},
            "confirmation": {"rr_tp1": None, "status": "UNAVAILABLE"},
        },
        execution={"status": "UNAVAILABLE", "activation_allowed": False},
        momentum_breakout=True,
    )

    assert capped["entry_quality_score"] == 30.0
    assert capped["risk_score"] <= 50.0
    assert capped["caps"]


def test_armed_watch_accepts_missing_breakout_volume_but_rejects_invalid_rr():
    cfg = Config(load_env=False)
    conn = _conn()
    base = {
        "ticker": "BAC",
        "mode": "speculative",
        "action": "armed_watch",
        "amount_usd": 10.0,
        "signal_status": "READY",
        "precision_allowed": True,
        "data_freshness": "FRESH",
        "setup_type": "Momentum Breakout",
        "entry_tiers": BAC_TIERS,
        "stop_price": BAC_STOP,
        "target_prices": BAC_TARGETS,
        "reward_risk_by_tier": quality.reward_risk_by_tier(
            BAC_TIERS, BAC_STOP, BAC_TARGETS, min_rr=1.2
        ),
        "setup_regime_compatibility": "REDUCED",
        "volume_confirmation": {
            "relative_volume": None,
            "relative_volume_status": "UNAVAILABLE",
        },
        "ai_review_details": {
            "trade_construction": {"direction": "long"},
            "require_explicit_event_check": True,
            "event_check": {"status": "NO_MATERIAL_EVENT_RISK", "checked": True},
            "decision_trace": {"agent_pipeline_status": "applied"},
        },
    }
    assert armed_watch.sync_signal(cfg, conn, base) == (1, True)

    conn = _conn()
    base["reward_risk_by_tier"] = {
        name: {**row, "status": "REJECTED_RR"}
        for name, row in base["reward_risk_by_tier"].items()
    }
    assert armed_watch.sync_signal(cfg, conn, base) is None


def test_fresh_bac_scenario_creates_watch_only_after_all_gates_pass():
    cfg = Config(load_env=False)
    conn = _conn()
    rr_rows = quality.reward_risk_by_tier(
        BAC_TIERS, BAC_STOP, BAC_TARGETS, min_rr=1.2
    )
    signal = {
        "ticker": "MEXC:BACSTOCK_USDT",
        "analysis_ticker": "BAC",
        "execution_venue": "mexc",
        "mode": "speculative",
        "action": "armed_watch",
        "amount_usd": 15.0,
        "signal_status": "READY",
        "precision_allowed": True,
        "data_freshness": "FRESH",
        "data_conflict": None,
        "setup_type": "Momentum Breakout",
        "market_regime": "range",
        "entry_tiers": BAC_TIERS,
        "stop_price": BAC_STOP,
        "target_prices": BAC_TARGETS,
        "reward_risk_by_tier": rr_rows,
        "setup_regime_compatibility": "REDUCED",
        "volume_confirmation": {
            "relative_volume": 2.0,
            "relative_volume_status": "AVAILABLE",
            "inputs": {"calculation_type": "SESSION_AWARE"},
        },
        "execution_quality": {
            "status": "PASS",
            "activation_allowed": True,
            "basis_pct": 0.03,
            "spread_pct": 0.21,
            "contract_size": 0.01,
            "reasons": [],
        },
        "ai_review_details": {
            "trade_construction": {"direction": "long"},
            "require_explicit_event_check": True,
            "event_check": {"status": "NO_MATERIAL_EVENT_RISK", "checked": True},
            "decision_trace": {"agent_pipeline_status": "applied"},
        },
    }

    created = armed_watch.sync_signal(cfg, conn, signal)

    assert created == (1, True)
    row = db.armed_watch_by_id(conn, 1)
    assert row["status"] == "WATCHING"
    conditions = armed_watch._conditions(row)
    assert conditions["validation"]["require_session_rvol"] is False
    assert conditions["validation"]["require_session_context"] is True
    assert conditions["validation"]["data_integrity_version"] == 26
    assert conditions["validation"]["require_fresh_structure"] is True
    assert conditions["validation"]["require_15m_breakout_hold"] is True
    assert conditions["validation"]["planned_position_usd"] == 15.0
    assert conditions["validation"]["contract_size"] == 0.01
    assert row["confirmation_entry"] is None
    assert row["preferred_entry"] == 61.84


def test_missing_short_interest_renders_unavailable_not_zero():
    signal = signals.TradeSignal(
        ticker="BAC",
        mode="speculative",
        amount_usd=10.0,
        score=70.0,
        confidence=70.0,
        horizon="2-7 days",
        thesis=["test"],
        risks=["test"],
        data_freshness="FRESH",
        signal_status="READY",
        precision_allowed=True,
        short_interest_tier=None,
        short_percent_of_float=None,
    )

    rendered = signals.render_telegram(signal)
    assert "Short Interest: UNAVAILABLE" in rendered
    assert "Short Interest: 0" not in rendered


def test_fallback_target_is_low_confidence_and_not_direct_entry():
    source, confidence = quality.target_quality(
        {"source": "bounded fallback target", "tp1_basis": "fallback +10%"}
    )
    assert source == "FALLBACK"
    assert confidence == "LOW"


def test_duplicate_data_blocked_alert_is_suppressed_by_signal_dedupe():
    cfg = Config(load_env=False)
    conn = _conn()
    blocked = signals.TradeSignal(
        ticker="MEXC:BACSTOCK_USDT",
        mode="speculative",
        action="data_blocked",
        amount_usd=0.0,
        score=55.0,
        confidence=30.0,
        horizon="2-7 days",
        thesis=["historical_context"],
        risks=["stale"],
        signal_status="DATA_BLOCKED",
        precision_allowed=False,
        data_freshness="STALE",
    )

    first = signals.dedupe_and_persist(cfg, conn, [blocked])[0]
    second = signals.dedupe_and_persist(cfg, conn, [blocked])[0]

    assert first[2] is True
    assert second[2] is False
    assert second[3] is False


def test_effective_stop_floor_uses_stricter_of_percent_and_atr():
    result = quality.effective_stop_floor(
        entry_price=100.0,
        atr=8.0,
        configured_min_pct=2.5,
        min_atr_multiple=0.5,
    )

    assert result["atr_floor_pct"] == 4.0
    assert result["effective_min_pct"] == 4.0
    assert result["source"] == "CONFIGURED_AND_ATR"


def test_target_travel_contract_rejects_unreachable_horizon_target():
    result = quality.target_travel_contract(
        entry_price=100.0,
        target_price=116.0,
        atr=4.0,
        direction="long",
        max_atr_multiple=1.5,
    )

    assert result["status"] == quality.BLOCKED
    assert result["target_atr_multiple"] == 4.0
    assert result["max_target_distance"] == 6.0
