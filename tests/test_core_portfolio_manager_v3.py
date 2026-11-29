from types import SimpleNamespace

import pytest

from app.config import Config
from services import core_portfolio_manager as manager
from services import db, trade_signals


def _cfg():
    cfg = Config(load_env=False)
    cfg.strategy["budgeting"]["monthly_core_budget_usd"] = 100
    cfg.strategy["accumulation_phase"]["pacing"]["rollout_stage"] = "live"
    cfg.trade_signals_cfg["max_core_trade_usd"] = 25
    return cfg


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _candidate(**overrides):
    row = {
        "ticker": "SOXQ",
        "sector": "ai_semiconductors",
        "asset_kind": "etf",
        "core_policy_role": "core_default",
        "score": 8.0,
        "pacing_rank_score": 80.0,
        "target_pct": 7.0,
        "actual_pct": 0.0,
        "price": 100.0,
        "rsi": 65.0,
        "ma20": None,
        "ma50": 95.0,
        "ma200": 90.0,
        "drawdown_pct": -5.0,
        "return_20d_pct": 2.0,
        "volume_ratio": None,
        "valuation": "neutral",
        "core_overlap_penalty": 0.0,
        "core_ticker_market_value": 0.0,
        "core_sector_market_value": 0.0,
        "core_book_market_value": 200.0,
    }
    row.update(overrides)
    return row


def _plan(**overrides):
    row = {
        "sector": "ai_semiconductors",
        "ticker": "SOXQ",
        "strategic_tier": 1,
        "target_pct": 7.0,
        "final_target_value_usd": 168.0,
        "current_market_value_usd": 0.0,
        "required_topup_usd": 25.0,
        "nominal_monthly_tranche_usd": 7.0,
        "months_behind": 2,
        "cycle_tranche_usd": 25.0,
    }
    row.update(overrides)
    return row


def test_timing_scales_planned_tranche_and_preserves_queue():
    ctx = manager.build_context(
        _cfg(), _candidate(), _plan(),
        global_policy={"market_regime": "NORMAL", "status": "OK",
                       "policy": {"core_dca_multiplier": 1}},
    )
    assert ctx["current_entry_timing_score"] == pytest.approx(50.0)
    assert ctx["timing_multiplier"] == pytest.approx(0.65)
    assert ctx["planned_tranche_usd"] == pytest.approx(25.0)
    assert ctx["executed_tranche_usd"] == pytest.approx(15.05)
    assert ctx["queued_tranche_usd"] == pytest.approx(9.95)
    assert ctx["projected_exposure"]["sector_weight_after_pct"] <= 7.01
    assert ctx["decision"] == "PARTIAL_BUY"


def test_five_scores_are_independent_and_named():
    ctx = manager.build_context(_cfg(), _candidate(), _plan())
    assert ctx["idea_quality_score"] == 80
    assert ctx["strategic_entry_quality_score"] != ctx["current_entry_timing_score"]
    assert ctx["level_quality_score"] > 0
    assert ctx["post_activation_potential_score"] > 0
    assert ctx["strategic_need_score"] > 0


def test_queue_is_persisted_idempotently():
    cfg, conn = _cfg(), _conn()
    plans = [_plan()]
    manager.prepare_plans(cfg, conn, plans, [_candidate()])
    manager.prepare_plans(cfg, conn, plans, [_candidate(rsi=73)])
    rows = db.get_core_accumulation_queue(conn)
    assert len(rows) == 1
    assert rows[0]["sector"] == "ai_semiconductors"
    assert rows[0]["planned_tranche_usd"] == pytest.approx(25.0)
    assert rows[0]["queued_tranche_usd"] >= 0


def test_conviction_upgrade_targets_only_configured_etf_replacement_share():
    cfg = _cfg()
    candidate = _candidate(
        ticker="RIO",
        sector="critical_minerals_copper_uranium",
        asset_kind="stock",
        core_policy_role="conviction_upgrade",
    )
    plan = _plan(
        sector="critical_minerals_copper_uranium",
        ticker="RIO",
        target_pct=9,
        final_target_value_usd=240,
    )
    ctx = manager.build_context(cfg, candidate, plan)
    assert ctx["target_position_usd"] == pytest.approx(72.0)
    assert ctx["default_etfs"] == ["PICK", "COPX"]
    assert ctx["company_profile"]


def test_final_downgrade_returns_capital_to_queue():
    cfg, conn = _cfg(), _conn()
    ctx = manager.build_context(cfg, _candidate(), _plan())
    signal = trade_signals.TradeSignal(
        ticker="SOXQ", mode="core", amount_usd=6.0, score=80,
        confidence=80, horizon="3-5 years", thesis=[], risks=[],
        sector="ai_semiconductors", core_portfolio_context=ctx,
        global_risk_regime="CORRECTION_RISK", global_risk_multiplier=0.5,
        global_policy_impact="size reduced",
    )
    result = manager.reconcile_signal(conn, signal)
    assert result["executed_tranche_usd"] == pytest.approx(6.0)
    assert result["queued_tranche_usd"] == pytest.approx(19.0)
    assert result["global_regime"] == "CORRECTION_RISK"
    row = db.get_core_accumulation_queue(conn)[0]
    assert row["recommended_now_usd"] == pytest.approx(6.0)
    # Pre-review reconciliation updates the queue but cannot create a
    # user-facing recommendation by itself.
    assert db.latest_core_recommendation(conn, "SOXQ") is None


def test_recommendation_is_persisted_only_for_final_delivery_context():
    cfg, conn = _cfg(), _conn()
    ctx = manager.build_context(cfg, _candidate(), _plan())
    signal = trade_signals.TradeSignal(
        ticker="SOXQ", mode="core", amount_usd=ctx["executed_tranche_usd"],
        score=80, confidence=80, horizon="3-5 years", thesis=[], risks=[],
        sector="ai_semiconductors", core_portfolio_context=ctx,
    )

    manager.reconcile_signal(conn, signal, persist_recommendation=False)
    assert db.latest_core_recommendation(conn, "SOXQ") is None

    manager.reconcile_signal(conn, signal, persist_recommendation=True)
    recommendation = db.latest_core_recommendation(conn, "SOXQ")
    assert recommendation is not None
    assert recommendation["status"] == "RECOMMENDED"


def test_wait_keeps_the_whole_planned_tranche_queued():
    cfg = _cfg()
    ctx = manager.build_context(
        cfg,
        _candidate(rsi=85, ma50=70, ma200=110, return_20d_pct=20),
        _plan(cycle_tranche_usd=20),
    )
    assert ctx["decision"] == "WAIT"
    assert ctx["executed_tranche_usd"] == 0
    assert ctx["queued_tranche_usd"] == pytest.approx(20)


def test_core_telegram_is_compact_portfolio_manager_output():
    ctx = manager.build_context(_cfg(), _candidate(), _plan())
    signal = trade_signals.TradeSignal(
        ticker="SOXQ", mode="core", amount_usd=ctx["executed_tranche_usd"],
        score=80, confidence=80, horizon="3-5 years", thesis=["legacy"],
        risks=["legacy"], sector="ai_semiconductors",
        tradingview_url="https://www.tradingview.com/chart/?symbol=SOXQ",
        core_portfolio_context=ctx,
    )
    text = trade_signals.render_telegram(signal)
    assert "CORE PORTFOLIO UPDATE" in text
    assert "Strategic Need" in text
    assert "Current Timing" in text
    assert "Queued" in text
    assert "DECISION · PARTIAL BUY" in text
    assert "Reference holdings:" in text
    assert "Why now:" not in text
    assert "Action: Buy" not in text
    assert len(text.splitlines()) <= 28


def test_core_context_round_trips_with_trade_signal():
    ctx = manager.build_context(_cfg(), _candidate(), _plan())
    original = trade_signals.TradeSignal(
        ticker="SOXQ", mode="core", amount_usd=10, score=80,
        confidence=80, horizon="3-5 years", thesis=[], risks=[],
        core_portfolio_context=ctx,
        strategic_entry_quality_score=ctx["strategic_entry_quality_score"],
        current_entry_timing_score=ctx["current_entry_timing_score"],
    )
    restored = trade_signals.TradeSignal.from_dict(original.as_dict())
    assert restored.core_portfolio_context["planned_tranche_usd"] == 25
    assert restored.current_entry_timing_score == ctx["current_entry_timing_score"]


def test_opportunity_render_does_not_use_core_template():
    signal = trade_signals.TradeSignal(
        ticker="FCX", mode="opportunity", amount_usd=10, score=80,
        confidence=80, horizon="1-6 months", thesis=["dip"], risks=["risk"],
        core_portfolio_context={"decision": "BUY_TODAY"},
    )
    assert "CORE BUILD" not in trade_signals.render_telegram(signal)
