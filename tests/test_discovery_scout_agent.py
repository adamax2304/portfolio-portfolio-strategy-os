from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config import Config
from services import agent_storage, db, trade_signals
from services.agent_runner import AgentRunResult
from services.agent_schemas import DiscoveryScoutOutput
from services.agents.discovery_scout import discover


NOW = datetime(2026, 8, 7, 12, 0, tzinfo=timezone.utc)


def _cfg():
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy["agent_system"]["discovery_scout"].update({
        "min_deterministic_score": 20,
        "min_research_score": 40,
        "min_research_priority": 60,
        "min_research_confidence": 55,
        "max_news_age_minutes": 1080,
    })
    return cfg


def _item(**overrides):
    item = {
        "ticker": "RKLB",
        "headline": "Rocket Lab wins a material government contract",
        "source": "Reuters",
        "source_tier": "trusted",
        "url": "https://example.test/rklb-contract",
        "published_at": "2026-08-07T11:30:00Z",
        "event_type": "contract",
        "event_strength": "high",
        "sentiment": "positive",
        "catalyst_quality": "strong",
        "already_priced_in": "unlikely",
        "affected_modes": ["opportunity", "speculative"],
        "summary": "material award",
        "red_flags": [],
    }
    item.update(overrides)
    return item


class _Runner:
    run_id = 9
    job_name = "test_scout"

    def __init__(self, outputs=None):
        self.outputs = outputs
        self.calls = 0

    def run(self, **kwargs):
        self.calls += 1
        outputs = self.outputs
        if outputs is None:
            outputs = [{
                "ticker": row["ticker"],
                "decision": "RESEARCH_NOW",
                "recommended_mode": "speculative",
                "priority_score": 84,
                "confidence": 78,
                "time_horizon": "1-2 days",
                "catalyst_assessment": "Material verified contract",
                "thesis": "Fresh contract may reprice near-term expectations",
                "key_risks": ["opening gap may already price the event"],
                "requires_opening_confirmation": True,
            } for row in kwargs["payload"]["items"]]
        return AgentRunResult(
            True, "ok", {"candidates": outputs}, 7, "deepseek/test", 0.001,
        )


class _BudgetExceededRunner(_Runner):
    def run(self, **kwargs):
        self.calls += 1
        return AgentRunResult(
            False, "budget_exceeded", None, 8, "deepseek/test", 0.0,
            error="prompt_token_limit",
        )


def _quote():
    return SimpleNamespace(
        ok=True, price=52.0, rsi=58.0, drawdown_pct=-7.0,
        return_20d_pct=8.0, volume_ratio=1.4,
        market_as_of="2026-08-07T11:55:00Z", as_of="2026-08-07T11:55:00Z",
        source="test",
    )


def test_scout_queues_verified_research_and_persists_audit():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _Runner()
    result = discover(cfg, conn, runner, [_item()], {"RKLB": _quote()}, now=NOW)
    assert result["status"] == "applied"
    assert len(result["selected"]) == 1
    selected = result["selected"][0]
    assert selected["status"] == "RESEARCH_QUEUED"
    assert selected["verified_catalyst"] is True
    row = agent_storage.recent_discovery_scout_candidates(conn, limit=1)[0]
    assert row["ticker"] == "RKLB"
    assert row["status"] == "RESEARCH_QUEUED"
    conn.close()


def test_scout_reports_budget_failure_instead_of_applied():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    result = discover(
        cfg, conn, _BudgetExceededRunner(), [_item()], {"RKLB": _quote()}, now=NOW
    )
    assert result["status"] == "budget_exceeded"
    assert result["calls"] == 1
    assert result["successful_calls"] == 0
    assert result["error"] == "prompt_token_limit"
    conn.close()


def test_secondary_uncorroborated_story_is_watch_not_research():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    result = discover(
        cfg, conn, _Runner(),
        [_item(source="Benzinga", source_tier="secondary")],
        {"RKLB": _quote()}, now=NOW,
    )
    assert result["selected"] == []
    assert result["all"][0]["status"] == "WATCHING"
    assert result["all"][0]["verified_catalyst"] is False
    conn.close()


def test_scout_drops_legacy_yahoo_story_without_ticker_identity():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    result = discover(
        cfg, conn, _Runner(),
        [_item(source="Yahoo", source_tier="secondary")],
        {"RKLB": _quote()}, now=NOW,
    )
    assert result["status"] == "no_items"
    assert result["all"] == []
    conn.close()


def test_stale_story_cannot_enter_research_shortlist():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    result = discover(
        cfg, conn, _Runner(),
        [_item(published_at="2026-08-05T00:00:00Z")],
        {"RKLB": _quote()}, now=NOW,
    )
    assert result["selected"] == []
    assert result["all"][0]["status"] == "DATA_BLOCKED"
    conn.close()


def test_scout_drops_invented_ticker_and_dedupes_same_story():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    invented = [{
        "ticker": "GHOST", "decision": "RESEARCH_NOW",
        "recommended_mode": "speculative", "priority_score": 99,
        "confidence": 99, "time_horizon": "intraday",
        "catalyst_assessment": "invented", "thesis": "invented",
        "key_risks": [], "requires_opening_confirmation": False,
    }]
    discover(cfg, conn, _Runner(invented), [_item()], {"RKLB": _quote()}, now=NOW)
    assert conn.execute(
        "SELECT COUNT(*) AS n FROM discovery_scout_candidates WHERE ticker='GHOST'"
    ).fetchone()["n"] == 0
    discover(cfg, conn, _Runner(), [_item()], {"RKLB": _quote()}, now=NOW)
    discover(cfg, conn, _Runner(), [_item()], {"RKLB": _quote()}, now=NOW)
    assert conn.execute(
        """SELECT COUNT(*) AS n FROM discovery_scout_candidates
           WHERE ticker='RKLB' AND recommended_mode='speculative'"""
    ).fetchone()["n"] == 1
    conn.close()


def test_negative_news_is_portfolio_risk_review_not_short_signal():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    result = discover(
        cfg, conn, _Runner(),
        [_item(sentiment="negative", event_type="dilution")],
        {"RKLB": _quote()}, now=NOW,
    )
    candidate = result["all"][0]
    assert candidate["decision"] == "RISK_REVIEW"
    assert candidate["recommended_mode"] == "portfolio_review"
    assert result["selected"] == []
    conn.close()


def test_scout_schema_has_no_buy_or_price_actions():
    with pytest.raises(ValidationError):
        DiscoveryScoutOutput.model_validate({"candidates": [{
            "ticker": "RKLB", "decision": "BUY",
            "recommended_mode": "speculative", "priority_score": 90,
            "confidence": 90, "time_horizon": "1-2 days",
            "catalyst_assessment": "x", "thesis": "x", "key_risks": [],
            "requires_opening_confirmation": False,
        }]})


def test_scout_bonus_alone_cannot_clear_speculative_threshold():
    score = trade_signals._spec_score({"discovery_scout": True})
    assert score == 20.0
    assert score < 55.0
    verified = trade_signals._spec_score({
        "discovery_scout": True, "event_catalyst": True,
    })
    assert verified == 65.0
