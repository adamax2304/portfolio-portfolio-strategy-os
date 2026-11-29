from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from app.config import Config
from services import db, global_market_risk as gmr


def _cfg():
    return Config(load_env=False)


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _blocks(score):
    return {
        name: gmr.BlockResult(score, "OK", name, freshness="FRESH")
        for name in gmr.DEFAULT_WEIGHTS
    }


def _row(regime, raw_regime=None, score=50):
    return {
        "regime": regime,
        "raw_regime": raw_regime or regime,
        "global_score": score,
    }


def test_score_to_all_six_regimes():
    settings = _cfg().global_market_risk_cfg
    assert gmr.raw_regime_for_score(settings, 10) == "NORMAL"
    assert gmr.raw_regime_for_score(settings, 30) == "ELEVATED"
    assert gmr.raw_regime_for_score(settings, 45) == "OVERHEATED"
    assert gmr.raw_regime_for_score(settings, 60) == "CORRECTION_RISK"
    assert gmr.raw_regime_for_score(settings, 75) == "CRISIS_WATCH"
    assert gmr.raw_regime_for_score(settings, 90) == "CRISIS"


def test_weighted_normal_market_and_systemic_crisis():
    settings = _cfg().global_market_risk_cfg
    assert gmr.weighted_score(settings, _blocks(15)) == 15
    assert gmr.weighted_score(settings, _blocks(92)) == 92


def test_overheated_valuation_with_calm_credit_is_not_crisis():
    settings = _cfg().global_market_risk_cfg
    blocks = _blocks(35)
    blocks["valuation"] = gmr.BlockResult(90, "OVERHEATED", "expensive")
    blocks["credit"] = gmr.BlockResult(15, "STABLE", "calm")
    score = gmr.weighted_score(settings, blocks)
    assert score < 55
    assert gmr.raw_regime_for_score(settings, score) in {"ELEVATED", "OVERHEATED"}


def test_structural_heat_and_tactical_stress_are_separate():
    settings = _cfg().global_market_risk_cfg
    blocks = _blocks(20)
    blocks["valuation"] = gmr.BlockResult(95, "OVERHEATED", "expensive")
    blocks["positioning_concentration"] = gmr.BlockResult(
        80, "CONCENTRATED", "narrow"
    )
    blocks["portfolio_vulnerability"] = gmr.BlockResult(70, "HIGH", "fragile")
    components = gmr.component_scores(settings, blocks)
    assert components["structural_score"] >= 80
    assert components["tactical_score"] == 20
    assert components["tactical_regime"] == "NORMAL"


def test_blended_correction_without_tactical_confirmation_is_capped():
    regime, reasons = gmr.confirm_tactical_regime(
        "CORRECTION_RISK", "ELEVATED"
    )
    assert regime == "OVERHEATED"
    assert "capped" in reasons[0]


def test_tactical_correction_can_escalate_low_blended_regime():
    regime, reasons = gmr.confirm_tactical_regime(
        "ELEVATED", "CORRECTION_RISK"
    )
    assert regime == "CORRECTION_RISK"
    assert "confirmed" in reasons[0]


def test_hysteresis_requires_confirmation_for_one_step_upgrade():
    settings = _cfg().global_market_risk_cfg
    regime, reasons = gmr.apply_hysteresis(
        settings, "OVERHEATED", 44, [_row("ELEVATED", score=38)]
    )
    assert regime == "ELEVATED"
    assert "pending" in reasons[0]
    regime, _ = gmr.apply_hysteresis(
        settings, "OVERHEATED", 45,
        [_row("ELEVATED", "OVERHEATED", 43), _row("ELEVATED", score=37)],
    )
    assert regime == "OVERHEATED"


def test_hysteresis_strong_shock_upgrades_immediately():
    settings = _cfg().global_market_risk_cfg
    regime, reasons = gmr.apply_hysteresis(
        settings, "CORRECTION_RISK", 61, [_row("OVERHEATED", score=47)]
    )
    assert regime == "CORRECTION_RISK"
    assert "shock" in reasons[0]


def test_hysteresis_recovery_needs_three_snapshots():
    settings = _cfg().global_market_risk_cfg
    regime, _ = gmr.apply_hysteresis(
        settings, "ELEVATED", 35, [_row("OVERHEATED", "ELEVATED", 44)]
    )
    assert regime == "OVERHEATED"
    regime, _ = gmr.apply_hysteresis(
        settings, "ELEVATED", 34,
        [_row("OVERHEATED", "ELEVATED", 36),
         _row("OVERHEATED", "ELEVATED", 37)],
    )
    assert regime == "ELEVATED"


def test_stale_metric_is_not_used_as_current_calm_data():
    data = {
        "market": {},
        "fred": {
            "BAMLH0A0HYM2": {"value": 2.5, "freshness": "STALE"},
            "BAMLC0A0CM": {"value": 0.8, "freshness": "STALE"},
            "BAMLH0A3HYC": {"value": 8.0, "freshness": "STALE"},
        },
    }
    block = gmr.score_credit(data)
    assert block.status == "UNAVAILABLE"
    assert block.score >= 50


def test_missing_data_never_maps_to_normal_policy():
    cfg = _cfg()
    conn = _conn()
    data = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "market": {}, "fred": {}, "valuation": {}, "_history": {},
        "errors": ["all sources unavailable"],
    }
    snapshot = gmr.evaluate(cfg, conn, data=data, persist=False)
    assert snapshot["data_quality"]["status"] == "DATA_DEGRADED"
    assert snapshot["regime"] != "NORMAL"
    assert snapshot["policy"]["automatic_trades"] == 0


def test_policy_is_monotonic_and_never_enables_auto_trade():
    settings = _cfg().global_market_risk_cfg
    prior = (1.0, 1.0, 1.0)
    for regime in gmr.REGIMES:
        policy = gmr.policy_for_regime(settings, regime)
        current = (
            policy["core_dca_multiplier"],
            policy["opportunity_size_multiplier"],
            policy["speculative_size_multiplier"],
        )
        assert all(current[index] <= prior[index] for index in range(3))
        assert policy["manual_review_required"] is True
        assert policy["automatic_trades"] == 0
        prior = current


def test_overheated_has_no_blanket_size_haircut():
    settings = _cfg().global_market_risk_cfg
    policy = gmr.policy_for_regime(
        settings, "OVERHEATED",
        structural_score=78, tactical_score=34, tactical_regime="ELEVATED",
    )
    assert policy["core_dca_multiplier"] == 1
    assert policy["opportunity_size_multiplier"] == 1
    assert policy["speculative_size_multiplier"] == 1
    assert policy["breakout_entries"] == "DO_NOT_CHASE"
    assert policy["broad_size_reduction_active"] is False
    assert policy["policy_basis"] == "tactical_stress"


def test_data_freshness_annotations_distinguish_daily_weekly_monthly(tmp_path):
    cfg = _cfg()
    source = gmr.GlobalRiskDataSource(cfg, cache_dir=tmp_path)
    now = datetime(2026, 7, 30, tzinfo=timezone.utc)
    market = {"SPY": {"status": "OK", "as_of": "2026-07-29T00:00:00"}}
    fred = {
        "DGS10": {"status": "OK", "as_of": "2026-07-20T00:00:00"},
        "ICSA": {"status": "OK", "as_of": "2026-07-20T00:00:00"},
        "UNRATE": {"status": "OK", "as_of": "2026-06-01T00:00:00"},
    }
    valuation = {"fetched_at": "2026-07-29T00:00:00",
                 "SPY": {"trailing_pe": 25.0}}
    source._annotate_freshness(market, fred, valuation, now)
    assert market["SPY"]["freshness"] == "FRESH"
    assert fred["DGS10"]["freshness"] == "STALE"
    assert fred["ICSA"]["freshness"] == "FRESH"
    assert fred["UNRATE"]["freshness"] == "STALE"


def test_previous_completed_market_session_stays_fresh_after_36_hours(tmp_path):
    cfg = _cfg()
    source = gmr.GlobalRiskDataSource(cfg, cache_dir=tmp_path)
    now = datetime(2026, 7, 30, 14, 0, tzinfo=timezone.utc)
    market = {
        "SPY": {"status": "OK", "as_of": "2026-07-29T00:00:00"},
        "OLD": {"status": "OK", "as_of": "2026-07-27T00:00:00"},
    }
    source._annotate_freshness(market, {}, {}, now)
    assert market["SPY"]["age_hours"] == 38
    assert market["SPY"]["session_lag_business_days"] == 1
    assert market["SPY"]["freshness"] == "FRESH"
    assert market["OLD"]["freshness"] == "STALE"


def test_calendar_gate_uses_exchange_calendar():
    cfg = _cfg()
    assert gmr.is_exchange_session(
        cfg, "pre_us", datetime(2026, 7, 30, 14, 45, tzinfo=gmr.WARSAW_TZ)
    )
    assert not gmr.is_exchange_session(
        cfg, "pre_us", datetime(2026, 8, 1, 14, 45, tzinfo=gmr.WARSAW_TZ)
    )


def test_component_scores_are_persisted_in_snapshot_schema():
    conn = _conn()
    snapshot = {
        "created_at": "2026-07-30T10:00:00", "report_type": "test",
        "global_score": 45, "structural_score": 78, "tactical_score": 33,
        "tactical_regime": "ELEVATED", "blended_raw_regime": "OVERHEATED",
        "regime": "OVERHEATED", "raw_regime": "OVERHEATED",
        "previous_score": None, "previous_regime": None,
        "regime_changed": False, "change_reasons": [], "blocks": {},
        "policy": {}, "portfolio_risk": {}, "data_quality": {}, "metrics": {},
    }
    db.save_global_market_risk_snapshot(conn, snapshot)
    row = db.latest_global_market_risk_snapshot(conn)
    assert row["structural_score"] == 78
    assert row["tactical_score"] == 33
    assert row["tactical_regime"] == "ELEVATED"
    assert row["blended_raw_regime"] == "OVERHEATED"
