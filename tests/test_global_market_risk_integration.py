from types import SimpleNamespace

from app.config import Config
from services import db, global_market_risk as gmr
from services.trade_signals import TradeSignal


def _cfg():
    return Config(load_env=False)


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _signal(mode="speculative", setup="Momentum Breakout", amount=100):
    return TradeSignal(
        ticker="AVGO", mode=mode, amount_usd=amount, score=78,
        confidence=78, horizon="2-7 days", thesis=["setup"], risks=[],
        setup_type=setup, volume_tier="High", chase_risk="medium",
    )


def _policy(regime):
    cfg = _cfg()
    return {
        "market_regime": regime, "global_risk_score": 60,
        "structural_risk_score": 70,
        "tactical_risk_score": 60 if regime in gmr.ESCALATION_REGIMES else 35,
        "tactical_regime": (
            regime if regime in gmr.ESCALATION_REGIMES else "ELEVATED"
        ),
        "policy": gmr.policy_for_regime(
            cfg.global_market_risk_cfg, regime,
            structural_score=70,
            tactical_score=60 if regime in gmr.ESCALATION_REGIMES else 35,
            tactical_regime=(
                regime if regime in gmr.ESCALATION_REGIMES else "ELEVATED"
            ),
        ),
    }


def test_core_multiplier_only_reduces_amount():
    signal = _signal(mode="core", setup="planned DCA")
    result = gmr.apply_signal_policy(signal, _policy("CORRECTION_RISK"))
    assert signal.amount_usd == 75
    assert signal.action == "buy"
    assert result["amount_after"] <= result["amount_before"]


def test_speculative_breakout_is_downgraded_not_removed():
    signal = _signal()
    result = gmr.apply_signal_policy(signal, _policy("CORRECTION_RISK"))
    assert signal.amount_usd == 50
    assert signal.action == "watch"
    assert result["action_after"] == "watch"
    assert "downgraded" in signal.global_policy_impact


def test_overheated_keeps_all_sizes_and_only_blocks_chasing():
    core = _signal(mode="core", setup="planned DCA")
    opportunity = _signal(mode="opportunity", setup="quality pullback")
    spec_pullback = _signal(mode="speculative", setup="mean reversion")
    for signal in (core, opportunity, spec_pullback):
        result = gmr.apply_signal_policy(signal, _policy("OVERHEATED"))
        assert result["amount_after"] == 100
        assert result["action_after"] == "buy"
    spec_breakout = _signal(mode="speculative", setup="Momentum Breakout")
    result = gmr.apply_signal_policy(spec_breakout, _policy("OVERHEATED"))
    assert result["amount_after"] == 100
    assert result["action_after"] == "watch"
    assert spec_breakout.global_policy_basis == "tactical_stress"
    assert spec_breakout.global_tactical_risk_score == 35


def test_crisis_watch_blocks_new_speculative_entry():
    signal = _signal()
    gmr.apply_signal_policy(signal, _policy("CRISIS_WATCH"))
    assert signal.amount_usd == 0
    assert signal.action == "watch"
    restored = TradeSignal.from_dict(signal.as_dict())
    assert restored.global_risk_multiplier == 0


def test_global_policy_never_upgrades_local_watch():
    signal = _signal(mode="core")
    signal.action = "watch"
    gmr.apply_signal_policy(signal, _policy("NORMAL"))
    assert signal.action == "watch"
    assert signal.amount_usd == 100


def test_armed_watch_restriction_reads_persisted_policy():
    cfg, conn = _cfg(), _conn()
    snapshot = {
        "created_at": "2026-07-30T10:00:00", "report_type": "test",
        "global_score": 75, "regime": "CRISIS_WATCH",
        "raw_regime": "CRISIS_WATCH", "previous_score": None,
        "previous_regime": None, "regime_changed": False,
        "change_reasons": [], "blocks": {},
        "policy": gmr.policy_for_regime(cfg.global_market_risk_cfg, "CRISIS_WATCH"),
        "portfolio_risk": {}, "data_quality": {}, "metrics": {},
    }
    db.save_global_market_risk_snapshot(conn, snapshot)
    allowed, reason = gmr.armed_watch_activation_allowed(
        conn, "speculative", "Momentum Breakout"
    )
    assert allowed is False
    assert "blocked" in reason


def test_no_snapshot_fails_safe_and_remains_manual_only():
    cfg, conn = _cfg(), _conn()
    policy = gmr.latest_policy(conn, cfg)
    assert policy["status"] == "GLOBAL_RISK_UNKNOWN"
    assert policy["policy"]["core_dca_multiplier"] == 0.5
    assert policy["policy"]["opportunity_size_multiplier"] == 0.25
    assert policy["policy"]["speculative_size_multiplier"] == 0
    assert policy["policy"]["manual_review_required"] is True
    assert policy["policy"]["automatic_trades"] == 0
