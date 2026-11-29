import json
from types import SimpleNamespace

from app.config import Config
from services import db
from services.agent_runner import AgentRunner
from services.agent_schemas import ResearchBriefOutput


def _brief(extra=None):
    out = {
        "ticker": "RKLB", "mode": "core", "summary": "brief", "bull_case": ["a"],
        "bear_case": ["b"], "catalysts": [], "risks": [], "what_changed": "none",
        "decision_support": "neutral", "confidence": 50,
    }
    if extra:
        out.update(extra)
    return out


class _SequenceClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.chat = SimpleNamespace(completions=self)
        self.calls = 0

    def create(self, **kwargs):
        item = self.outputs[self.calls]
        content, finish_reason = item if isinstance(item, tuple) else (item, "stop")
        self.calls += 1
        return SimpleNamespace(
            id=f"r{self.calls}", model=kwargs["model"],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, cost=0.001),
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=content), finish_reason=finish_reason,
            )],
        )


def _setup(client):
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test"
    conn = db.connect(":memory:")
    db.init_db(conn)
    return cfg, conn, AgentRunner(cfg, conn, run_id=1, job_name="test", client=client)


def test_runner_validates_and_persists_output():
    client = _SequenceClient([json.dumps(_brief())])
    cfg, conn, runner = _setup(client)
    result = runner.run(
        agent_name="research_agent", task_type="financial_research_synthesis",
        prompt_file="prompts/agents/research_agent.md", payload={"x": 1},
        schema_model=ResearchBriefOutput, max_tokens=100, ticker="RKLB", mode="core",
    )
    assert result.ok is True
    row = conn.execute("SELECT * FROM agent_runs").fetchone()
    assert row["schema_valid"] == 1 and row["fallback_used"] == 0
    conn.close()


def test_runner_repairs_invalid_json_once():
    client = _SequenceClient(["not-json", json.dumps(_brief())])
    cfg, conn, runner = _setup(client)
    result = runner.run(
        agent_name="research_agent", task_type="financial_research_synthesis",
        prompt_file="prompts/agents/research_agent.md", payload={"x": 1},
        schema_model=ResearchBriefOutput, max_tokens=100,
    )
    assert result.ok is True and client.calls == 2
    assert conn.execute("SELECT COUNT(*) FROM llm_usage_logs").fetchone()[0] == 2
    conn.close()


def test_runner_retries_truncated_output_with_compact_context():
    oversized = {"evidence": ["x" * 2000 for _ in range(20)]}
    client = _SequenceClient([
        ('{"ticker":"RKLB"', "length"),
        json.dumps(_brief()),
    ])
    cfg, conn, runner = _setup(client)
    result = runner.run(
        agent_name="research_agent", task_type="financial_research_synthesis",
        prompt_file="prompts/agents/research_agent.md",
        payload=oversized, schema_model=ResearchBriefOutput, max_tokens=100,
    )
    assert result.ok is True
    assert client.calls == 2
    assert conn.execute("SELECT COUNT(*) FROM llm_usage_logs").fetchone()[0] == 2
    conn.close()


def test_runner_can_disable_repairs_for_deadline_sensitive_jobs():
    client = _SequenceClient(["not-json", json.dumps(_brief())])
    cfg, conn, runner = _setup(client)
    result = runner.run(
        agent_name="research_agent", task_type="financial_research_synthesis",
        prompt_file="prompts/agents/research_agent.md", payload={"x": 1},
        schema_model=ResearchBriefOutput, max_tokens=100,
        max_repair_attempts=0, allow_provider_retry=False,
        request_timeout_seconds=5,
    )
    assert result.ok is False
    assert result.status == "invalid_json"
    assert client.calls == 1
    conn.close()


def test_runner_falls_back_after_schema_failure():
    bad = _brief({"confidence": 999})
    client = _SequenceClient([json.dumps(bad), json.dumps(bad)])
    cfg, conn, runner = _setup(client)
    result = runner.run(
        agent_name="research_agent", task_type="financial_research_synthesis",
        prompt_file="prompts/agents/research_agent.md", payload={"x": 1},
        schema_model=ResearchBriefOutput, max_tokens=100,
    )
    assert result.ok is False and result.status == "schema_error"
    row = conn.execute("SELECT * FROM agent_runs").fetchone()
    assert row["schema_valid"] == 0 and row["fallback_used"] == 1
    conn.close()


def test_generic_agent_cache_requires_identical_input():
    from services import agent_storage
    client = _SequenceClient([json.dumps(_brief())])
    cfg, conn, runner = _setup(client)
    payload = {"candidate": {"ticker": "RKLB", "score": 80}}
    runner.run(
        agent_name="research_agent", task_type="financial_research_synthesis",
        prompt_file="prompts/agents/research_agent.md", payload=payload,
        schema_model=ResearchBriefOutput, max_tokens=100, ticker="RKLB", mode="core",
    )
    cached = agent_storage.cached_agent_output(
        conn, "research_agent", "RKLB", "core", 24, payload
    )
    assert cached and cached["ticker"] == "RKLB" and cached["cached"] is True
    assert agent_storage.cached_agent_output(
        conn, "research_agent", "RKLB", "core", 24,
        {"candidate": {"ticker": "RKLB", "score": 81}},
    ) is None
    conn.close()
