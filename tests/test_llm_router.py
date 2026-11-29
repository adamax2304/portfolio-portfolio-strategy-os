import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from pydantic import BaseModel, ConfigDict, Field

from app.config import Config
from services import agent_storage, db, llm_router
from services.agent_runner import AgentRunner
from services.llm_openrouter import complete_json


class _Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: str
    confidence: float = Field(ge=0, le=100)


class _SequenceClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = self.outputs.pop(0)
        return SimpleNamespace(
            id=f"route-{len(self.calls)}", model=kwargs["model"],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, cost=0.0001),
            choices=[SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content=content),
            )],
        )


def _setup(client=None):
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test"
    cfg.strategy["llm_budget"]["daily_budget_usd"] = 100
    cfg.strategy["llm_budget"]["monthly_budget_usd"] = 1000
    conn = db.connect(":memory:")
    db.init_db(conn)
    return cfg, conn, AgentRunner(cfg, conn, client=client)


def test_routine_parsing_routes_to_deepseek():
    route = llm_router.select_route(
        llm_router.task_context("parser", "routine_operation")
    )
    assert route.primary_tier == llm_router.LLMTier.ROUTINE
    assert route.selected_model == llm_router.MODEL_TIERS[llm_router.LLMTier.ROUTINE]


def test_simple_financial_extraction_stays_routine():
    route = llm_router.select_route(
        llm_router.task_context("extractor", "simple_financial_extraction")
    )
    assert route.primary_tier == llm_router.LLMTier.ROUTINE


def test_material_news_classification_routes_to_analyst():
    route = llm_router.select_route(
        llm_router.task_context("news_event_classifier", "news_event_classification")
    )
    assert route.primary_tier == llm_router.LLMTier.ANALYST


def test_complex_catalyst_and_trade_thesis_route_to_analyst():
    for task_type in ("opportunity_catalyst_valuation", "trade_signal_review"):
        route = llm_router.select_route(llm_router.task_context("agent", task_type))
        assert route.primary_tier == llm_router.LLMTier.ANALYST
        assert route.selected_model == llm_router.MODEL_TIERS[llm_router.LLMTier.ANALYST]


def test_multi_source_reasoning_escalates_without_classifier_call():
    context = llm_router.task_context("triage", "discovery_triage", source_count=12)
    route = llm_router.select_route(context)
    assert route.primary_tier == llm_router.LLMTier.ANALYST
    assert "multi-source" in route.routing_reason


def test_conflicting_material_case_requests_independent_muse_review():
    context = llm_router.task_context(
        "reviewer", "trade_signal_review", evidence_conflict=True,
        ambiguity="high", stakes="high", previous_confidence=30,
    )
    route = llm_router.select_route(context)
    assert route.primary_tier == llm_router.LLMTier.ANALYST
    assert route.independent_review is True
    assert route.review_model == llm_router.MODEL_TIERS[llm_router.LLMTier.REVIEW]


def test_clear_analyst_case_does_not_spend_muse_call():
    route = llm_router.select_route(
        llm_router.task_context("reviewer", "trade_signal_review")
    )
    assert route.primary_tier == llm_router.LLMTier.ANALYST
    assert route.independent_review is False
    assert route.review_model is None


def test_prohibited_model_and_hardcoded_sonnet_cannot_execute():
    client = _SequenceClient([json.dumps({"verdict": "ok", "confidence": 80})])
    cfg, conn, _ = _setup(client)
    result = complete_json(
        cfg, conn=conn, agent_name="legacy", selected_tier="analyst",
        selected_model="anthropic/claude-sonnet-5", system_prompt="x",
        user_payload={}, json_schema=_Decision.model_json_schema(), max_tokens=100,
        client=client,
    )
    assert result.status == "prohibited_model"
    assert client.calls == []
    assert conn.execute("SELECT status FROM llm_usage_logs").fetchone()[0] == "prohibited_model"


def test_agent_runner_performs_unanchored_review_and_exposes_disagreement():
    client = _SequenceClient([
        json.dumps({"verdict": "approve", "confidence": 35}),
        json.dumps({"verdict": "reject", "confidence": 70}),
    ])
    cfg, conn, runner = _setup(client)
    result = runner.run(
        agent_name="test_financial_agent", task_type="trade_signal_review",
        system_prompt="Use supplied evidence only.",
        payload={"evidence_conflict": True}, schema_model=_Decision,
        max_tokens=100, task_metadata={"ambiguity": "high", "stakes": "high"},
    )
    assert result.ok is False
    assert result.status == "model_disagreement"
    assert result.model_disagreement is True
    assert [call["model"] for call in client.calls] == [
        llm_router.MODEL_TIERS[llm_router.LLMTier.ANALYST],
        llm_router.MODEL_TIERS[llm_router.LLMTier.REVIEW],
    ]
    review_messages = client.calls[1]["messages"]
    assert "approve" not in json.dumps(review_messages).lower()
    row = conn.execute("SELECT * FROM llm_routing_requests").fetchone()
    assert row["model_disagreement"] == 1
    assert row["final_downstream_action"] == "MODEL_DISAGREEMENT"


def test_clear_agent_run_uses_one_model_and_logs_explainable_route():
    client = _SequenceClient([json.dumps({"verdict": "approve", "confidence": 80})])
    cfg, conn, runner = _setup(client)
    result = runner.run(
        agent_name="test_financial_agent", task_type="trade_signal_review",
        system_prompt="Use supplied evidence only.", payload={},
        schema_model=_Decision, max_tokens=100,
    )
    assert result.ok is True
    assert len(client.calls) == 1
    row = conn.execute("SELECT * FROM llm_routing_requests").fetchone()
    assert row["selected_tier"] == "analyst"
    assert row["routing_reason"]
    assert row["structured_output_valid"] == 1


def test_shadow_replay_records_outputs_but_does_not_change_primary_result():
    client = _SequenceClient([
        json.dumps({"verdict": "approve", "confidence": 80}),
        json.dumps({"verdict": "reject", "confidence": 50}),
    ])
    cfg, conn, runner = _setup(client)
    result = runner.run(
        agent_name="shadow_test", task_type="trade_signal_review",
        system_prompt="Use supplied evidence only.", payload={},
        schema_model=_Decision, max_tokens=100, shadow_tiers=["review"],
    )
    assert result.ok is True and result.data["verdict"] == "approve"
    shadow = conn.execute("SELECT * FROM llm_shadow_evaluations").fetchone()
    assert shadow["selected_tier"] == "review"
    assert json.loads(shadow["output_json"])["verdict"] == "reject"
    metrics = agent_storage.llm_routing_metrics(conn, since_iso="2000-01-01T00:00:00")
    assert metrics["calls"] == 1
    assert metrics["tiers"][0]["tier"] == "analyst"
    assert metrics["shadow_calls"] == 1
    assert metrics["shadow_tiers"][0]["tier"] == "review"
    assert metrics["shadow_tiers"][0]["valid_calls"] == 1


def test_production_agents_cannot_bypass_router_or_embed_concrete_model_ids():
    root = Path(__file__).resolve().parents[1]
    production = [*root.joinpath("services").rglob("*.py"), *root.joinpath("app").rglob("*.py")]
    direct_sdk = []
    embedded_ids = []
    for path in production:
        text = path.read_text(encoding="utf-8")
        relative = path.relative_to(root).as_posix()
        if relative != "services/llm_openrouter.py" and (
            "OpenAI(" in text or "anthropic.Anthropic(" in text
        ):
            direct_sdk.append(relative)
        if relative != "services/llm_router.py" and any(
            model in text for model in llm_router.APPROVED_MODELS
        ):
            embedded_ids.append(relative)
    assert direct_sdk == []
    assert embedded_ids == []


def test_legacy_usage_table_receives_router_latency_column(tmp_path):
    path = tmp_path / "legacy-router.db"
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """CREATE TABLE llm_usage_logs (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 created_at TEXT NOT NULL,
                 agent_name TEXT NOT NULL,
                 model TEXT NOT NULL,
                 status TEXT NOT NULL
               )"""
        )
        conn.execute("PRAGMA user_version=2026092002")
        conn.commit()
    finally:
        conn.close()

    migrated = db.connect(path)
    try:
        db.init_db(migrated)
        columns = {
            row["name"] for row in migrated.execute(
                "PRAGMA table_info(llm_usage_logs)"
            ).fetchall()
        }
        assert "latency_ms" in columns
        assert "selected_tier" in columns
        assert migrated.execute("PRAGMA user_version").fetchone()[0] == db.SCHEMA_VERSION
    finally:
        migrated.close()
