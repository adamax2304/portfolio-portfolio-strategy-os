from app.config import Config
from services import agents, db
from services.trade_signals import TradeSignal


def _signal(lane):
    signal = TradeSignal(
        ticker="PLTR", mode="speculative", amount_usd=10.0,
        score=82.0, confidence=82.0, horizon="same session",
        thesis=["setup"], risks=["risk"],
    )
    signal.ai_review_details["spec_lane"] = lane
    return signal


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def test_technical_spec_skips_research_and_catalyst_agents(monkeypatch):
    cfg = Config(load_env=False)
    conn = _conn()
    called = []
    monkeypatch.setattr(
        agents, "active",
        lambda _cfg, name: name in {"research_agent", "speculative_catalyst_validator"},
    )

    import services.agents.research_agent as research_module
    import services.agents.speculative_catalyst_validator as catalyst_module

    monkeypatch.setattr(research_module, "research", lambda *a, **k: called.append("research"))
    monkeypatch.setattr(catalyst_module, "validate", lambda *a, **k: called.append("catalyst"))

    kept, result = agents.review_candidates(
        cfg, conn, run_id=None, job_name="test", report={},
        candidates=[_signal("TECHNICAL_SPEC")], news_reviews=[], quotes={},
    )
    assert len(kept) == 1
    assert called == []
    assert result["agent_calls"] == 0


def test_event_spec_uses_existing_research_and_catalyst_agents(monkeypatch):
    cfg = Config(load_env=False)
    conn = _conn()
    called = []
    monkeypatch.setattr(
        agents, "active",
        lambda _cfg, name: name in {"research_agent", "speculative_catalyst_validator"},
    )

    import services.agents.research_agent as research_module
    import services.agents.speculative_catalyst_validator as catalyst_module

    def research(*args, **kwargs):
        called.append("research")
        return {"briefs": {}, "calls": 0, "cost_usd": 0.0}

    def validate(_cfg, _runner, candidates, *_args, **_kwargs):
        called.append("catalyst")
        return candidates, {
            "outcomes": {(candidates[0].ticker, candidates[0].mode): {
                "verdict": "watch", "reason": "event review",
            }},
            "calls": 0, "cost_usd": 0.0,
        }

    monkeypatch.setattr(research_module, "research", research)
    monkeypatch.setattr(catalyst_module, "validate", validate)
    kept, _ = agents.review_candidates(
        cfg, conn, run_id=None, job_name="test", report={},
        candidates=[_signal("EVENT_SPEC")], news_reviews=[], quotes={},
    )
    assert len(kept) == 1
    assert called == ["research", "catalyst"]


def test_review_candidates_surfaces_web_research_counters(monkeypatch):
    """research_agent.research()'s web_research_calls/web_pages_reviewed/
    web_evidence_added counters (populated whenever a brief's own
    research_requests trigger a real gap-fill web search) must reach
    review_candidates()'s own returned status dict — previously these were
    read nowhere and silently discarded, making all automated-pipeline
    gap-filling invisible to routine.py/scheduler.py's health tracking."""
    cfg = Config(load_env=False)
    conn = _conn()
    monkeypatch.setattr(agents, "active", lambda _cfg, name: name == "research_agent")

    import services.agents.research_agent as research_module

    def research(*args, **kwargs):
        return {"briefs": {}, "calls": 1, "cost_usd": 0.001,
                "web_research_calls": 2, "web_pages_reviewed": 3,
                "web_evidence_added": 4}

    monkeypatch.setattr(research_module, "research", research)
    _, result = agents.review_candidates(
        cfg, conn, run_id=None, job_name="test", report={},
        candidates=[_signal("EVENT_SPEC")], news_reviews=[], quotes={},
    )
    assert result["web_research_calls"] == 2
    assert result["web_pages_reviewed"] == 3
    assert result["web_evidence_added"] == 4


def test_review_candidates_web_research_counters_default_to_zero(monkeypatch):
    """A research_agent result that doesn't mention the web-research
    counters at all (e.g. no candidate ever flagged research_requests)
    must not raise or leave the keys missing — they default to zero."""
    cfg = Config(load_env=False)
    conn = _conn()
    monkeypatch.setattr(agents, "active", lambda _cfg, name: name == "research_agent")

    import services.agents.research_agent as research_module
    monkeypatch.setattr(research_module, "research",
                        lambda *a, **k: {"briefs": {}, "calls": 0, "cost_usd": 0.0})
    _, result = agents.review_candidates(
        cfg, conn, run_id=None, job_name="test", report={},
        candidates=[_signal("EVENT_SPEC")], news_reviews=[], quotes={},
    )
    assert result["web_research_calls"] == 0
    assert result["web_pages_reviewed"] == 0
    assert result["web_evidence_added"] == 0

