import json
from datetime import datetime, timedelta

from app.config import Config
from services import db, global_market_risk as gmr


def _cfg():
    return Config(load_env=False)


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _snapshot(regime, score=60, snapshot_id=1):
    return {
        "snapshot_id": snapshot_id,
        "report_type": "morning",
        "regime": regime,
        "global_score": score,
        "previous_regime": "OVERHEATED",
        "previous_score": 48,
        "score_change": score - 48,
        "change_reasons": ["credit widened"],
        "blocks": {"credit": {"score": 70, "status": "WIDENING"}},
        "portfolio_risk": {"status": "HIGH"},
        "policy": {
            "core_dca_multiplier": 0.65,
            "opportunity_size_multiplier": 0.5,
            "speculative_size_multiplier": 0.35,
            "manual_review_required": True,
            "automatic_trades": 0,
        },
        "data_quality": {"status": "OK"},
        "metrics": {},
    }


def _agent_result():
    return {
        "ok": True, "status": "ok", "agent_run_id": 7,
        "model": "deepseek/test", "cost_usd": 0.01, "error": None,
        "data": {
            "verdict": "DOWNGRADE_RISK",
            "confidence": 70,
            "executive_summary": "Credit needs confirmation.",
            "bull_case": ["credit remains contained"],
            "bear_case": ["breadth is weakening"],
            "key_risk_drivers": ["credit"],
            "false_alarm_arguments": ["volatility calm"],
            "next_24h_watchlist": ["VIX"],
            "next_7d_watchlist": ["claims"],
            "portfolio_actions": ["keep smaller positions"],
            "system_policy_review": {
                "keep": ["all deterministic limits"],
                "tighten": [],
                "do_not_relax": ["speculative multiplier"],
            },
        },
    }


def test_low_risk_regimes_make_zero_llm_calls(monkeypatch):
    cfg, conn = _cfg(), _conn()
    for regime in ("NORMAL", "ELEVATED", "OVERHEATED"):
        result = gmr.conditional_llm_review(cfg, conn, _snapshot(regime))
        assert result["called"] is False
        assert result["status"] == "not_required"
    assert db.global_market_risk_llm_calls_since(conn, "2000-01-01") == 0


def test_correction_and_crisis_regimes_call_agent(monkeypatch):
    from services.agents import global_market_risk_agent

    monkeypatch.setattr(global_market_risk_agent, "review",
                        lambda *args, **kwargs: _agent_result())
    for index, regime in enumerate(("CORRECTION_RISK", "CRISIS_WATCH", "CRISIS"), 1):
        cfg, conn = _cfg(), _conn()
        result = gmr.conditional_llm_review(
            cfg, conn, _snapshot(regime, 55 + index * 10)
        )
        assert result["called"] is True
        assert result["status"] == "ok"
        assert db.global_market_risk_llm_calls_since(conn, "2000-01-01") == 1


def test_repeated_bundle_is_deduped(monkeypatch):
    from services.agents import global_market_risk_agent

    calls = []
    monkeypatch.setattr(
        global_market_risk_agent, "review",
        lambda *args, **kwargs: calls.append(1) or _agent_result(),
    )
    cfg, conn = _cfg(), _conn()
    snapshot = _snapshot("CORRECTION_RISK")
    assert gmr.conditional_llm_review(cfg, conn, snapshot)["called"] is True
    second = gmr.conditional_llm_review(cfg, conn, snapshot)
    assert second["called"] is False
    assert second["status"] == "deduped"
    assert len(calls) == 1


def test_llm_verdict_cannot_relax_deterministic_policy(monkeypatch):
    from services.agents import global_market_risk_agent

    monkeypatch.setattr(global_market_risk_agent, "review",
                        lambda *args, **kwargs: _agent_result())
    cfg, conn = _cfg(), _conn()
    snapshot = _snapshot("CORRECTION_RISK")
    policy_before = dict(snapshot["policy"])
    result = gmr.conditional_llm_review(cfg, conn, snapshot)
    assert result["review"]["verdict"] == "DOWNGRADE_RISK"
    assert snapshot["policy"] == policy_before
    assert snapshot["policy"]["speculative_size_multiplier"] == 0.35


def test_agent_failure_falls_back_without_policy_change(monkeypatch):
    from services.agents import global_market_risk_agent

    monkeypatch.setattr(global_market_risk_agent, "review", lambda *args, **kwargs: {
        "ok": False, "status": "schema_error", "data": None,
        "agent_run_id": 9, "model": "deepseek/test", "cost_usd": 0.0,
        "error": "invalid schema",
    })
    cfg, conn = _cfg(), _conn()
    snapshot = _snapshot("CORRECTION_RISK")
    result = gmr.conditional_llm_review(cfg, conn, snapshot)
    assert result["called"] is True
    assert result["status"] == "schema_error"
    assert snapshot["policy"]["core_dca_multiplier"] == 0.65


def test_daily_call_limit_blocks_seventh_distinct_bundle(monkeypatch):
    from services.agents import global_market_risk_agent

    monkeypatch.setattr(global_market_risk_agent, "review",
                        lambda *args, **kwargs: _agent_result())
    cfg, conn = _cfg(), _conn()
    for score in (60, 66, 72, 78, 84, 90):
        result = gmr.conditional_llm_review(
            cfg, conn, _snapshot("CORRECTION_RISK", score=score)
        )
        assert result["called"] is True
    seventh = gmr.conditional_llm_review(
        cfg, conn, _snapshot("CRISIS_WATCH", score=96)
    )
    assert seventh["called"] is False
    assert seventh["status"] == "daily_limit"


def test_renderers_are_compact_and_include_policy():
    snapshot = _snapshot("CORRECTION_RISK")
    snapshot.update({
        "data_quality": {"status": "OK", "confidence": 90},
        "blocks": {
            "credit": {"score": 70, "status": "WIDENING", "comment": "credit widened",
                       "metrics": {}},
            "rates_liquidity": {"score": 55, "status": "TIGHT", "comment": "rates tight",
                                "metrics": {}},
            "volatility": {"score": 60, "status": "MEDIUM", "comment": "VIX up",
                           "metrics": {}},
            "breadth": {"score": 58, "status": "NARROWING", "comment": "narrow",
                        "metrics": {}},
            "inflation_commodities": {"score": 40, "status": "OK", "comment": "oil stable",
                                      "metrics": {}},
            "global_markets": {"score": 50, "status": "MIXED", "comment": "mixed",
                               "metrics": {}},
        },
        "portfolio_risk": {"status": "HIGH"},
    })
    full = gmr.render_full(snapshot, {"status": "not_required"})
    compact = gmr.render_compact(snapshot, {"status": "not_required"})
    assert "GLOBAL MARKET RISK" in full
    assert "SYSTEM POLICY" in full
    assert "No automatic trades" in full
    assert "PRE-US RISK UPDATE" in compact
    assert len(compact) < len(full)
