from types import SimpleNamespace

from app.config import Config
from services import agents, db
from services.agent_runner import AgentRunner
from services.agent_schemas import ResearchBriefOutput
from services.trade_signals import TradeSignal


class _NeverClient:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)
    def create(self, **kwargs):
        self.calls += 1
        raise AssertionError("API should not be called over budget")


def test_agent_runner_budget_fallback_is_deterministic():
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test"
    cfg.strategy["llm_budget"]["daily_budget_usd"] = 0.0
    conn = db.connect(":memory:")
    db.init_db(conn)
    client = _NeverClient()
    result = AgentRunner(cfg, conn, client=client).run(
        agent_name="research_agent", task_type="financial_research_synthesis",
        prompt_file="prompts/agents/research_agent.md", payload={},
        schema_model=ResearchBriefOutput, max_tokens=100,
    )
    assert result.ok is False and result.status == "budget_exceeded"
    assert client.calls == 0
    conn.close()


def test_candidate_pipeline_fail_open_when_every_agent_is_over_budget():
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test"
    cfg.strategy["llm_budget"]["daily_budget_usd"] = 0.0
    conn = db.connect(":memory:")
    db.init_db(conn)
    sig = TradeSignal(ticker="SMH", mode="core", amount_usd=50, score=80,
                      confidence=80, horizon="long", thesis=["x"], risks=["y"])
    out, status = agents.review_candidates(
        cfg, conn, run_id=1, job_name="test", report={}, candidates=[sig],
        news_reviews=[], quotes={}, client=_NeverClient(),
    )
    assert out == [sig]
    assert status["status"] in {"partial", "fallback_rules"}
    assert conn.execute("SELECT final_action FROM decision_audit").fetchone()[0] == "send"
    conn.close()


def test_candidate_pipeline_enforces_one_final_signal_per_lane():
    cfg = Config(load_env=False)
    cfg.strategy["agent_system"]["active_agents"] = {
        name: False for name in cfg.strategy["agent_system"]["active_agents"]
    }
    conn = db.connect(":memory:")
    db.init_db(conn)
    leader = TradeSignal(ticker="SMH", mode="core", amount_usd=20, score=90,
                         confidence=90, horizon="long", thesis=["x"], risks=["y"])
    fallback = TradeSignal(ticker="COPX", mode="core", amount_usd=20, score=82,
                           confidence=82, horizon="long", thesis=["x"], risks=["y"])
    out, _ = agents.review_candidates(
        cfg, conn, run_id=1, job_name="test", report={},
        candidates=[leader, fallback], news_reviews=[], quotes={},
    )
    assert [signal.ticker for signal in out] == ["SMH"]
    rows = conn.execute(
        "SELECT ticker, final_action FROM decision_audit ORDER BY id"
    ).fetchall()
    assert [tuple(row) for row in rows] == [("SMH", "send"), ("COPX", "reject")]
    conn.close()


def test_live_rollout_enables_the_configured_agent_set():
    cfg = Config(load_env=False)
    enabled = {name for name, value in
               cfg.agent_system_cfg["active_agents"].items() if value}
    assert enabled == {
        "news_event_classifier", "discovery_scout", "research_agent", "signal_review_agent",
        "opportunity_catalyst_valuation", "opportunity_timing", "portfolio_copilot",
        "emerging_discovery_analyst", "emerging_theme_mapper",
        "emerging_business_analyst",
        "opportunity_quality_auditor", "emerging_discovery_quality_auditor",
        "core_quality_auditor", "system_improvement_coordinator",
        "core_ig_qs_assessment",
    }
    assert cfg.mode_status("momentum") == "ARCHIVED"
    assert cfg.mode_status("swing") == "ARCHIVED"
