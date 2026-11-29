from datetime import datetime, timezone

import pytest

from app.config import Config
from services import agent_gap_research, db
from services.openrouter_search import OpenRouterSearchProvider
from services.web_research_gateway import FallbackSearchProvider, NormalizedSearchResult


class _Response:
    def raise_for_status(self):
        pass

    def json(self):
        return {"id": "generation-test", "usage": {"input_tokens": 10,
                "output_tokens": 20, "cost": 0.0051}, "output": [{"content": [{
                    "annotations": [{"type": "url_citation", "url": "https://www.sec.gov/test",
                                     "title": "SEC filing"},
                                    {"type": "url_citation", "url": "http://127.0.0.1/private"}]}]}]}


class _Session:
    def __init__(self):
        self.calls = []

    def post(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return _Response()


def _setup():
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test-key"
    conn = db.connect(":memory:")
    db.init_db(conn)
    return cfg, conn


def test_search_reserves_and_accounts_provider_cost_and_filters_private_urls():
    cfg, conn = _setup()
    session = _Session()
    provider = OpenRouterSearchProvider(cfg, conn, session=session)
    rows = provider.search("official report", limit=4, timeout=10,
                           as_of=datetime.now(timezone.utc))
    assert [r.url for r in rows] == ["https://www.sec.gov/test"]
    body = session.calls[0][1]["json"]
    assert body["max_tool_calls"] == 1
    assert body["tools"][0]["parameters"]["max_uses"] == 1
    assert provider.cost_usd == pytest.approx(0.0051)
    usage = conn.execute("SELECT actual_cost_usd,status FROM llm_usage_logs ORDER BY id DESC LIMIT 1").fetchone()
    assert usage["actual_cost_usd"] == pytest.approx(0.0051) and usage["status"] == "ok"
    assert conn.execute("SELECT COUNT(*) FROM llm_budget_reservations WHERE status='active'").fetchone()[0] == 0


def test_search_refuses_call_when_existing_budget_is_insufficient():
    cfg, conn = _setup()
    cfg.llm_budget_cfg["daily_budget_usd"] = 0.001
    session = _Session()
    provider = OpenRouterSearchProvider(cfg, conn, session=session)
    with pytest.raises(RuntimeError, match="budget blocked"):
        provider.search("official report", limit=1, timeout=1, as_of=datetime.now(timezone.utc))
    assert session.calls == []


def test_timeout_is_accounted_conservatively_and_does_not_retry():
    cfg, conn = _setup()
    class TimeoutSession:
        calls = 0
        def post(self, *args, **kwargs):
            self.calls += 1
            raise TimeoutError("network")
    session = TimeoutSession()
    provider = OpenRouterSearchProvider(cfg, conn, session=session)
    with pytest.raises(TimeoutError):
        provider.search("official report", limit=1, timeout=1, as_of=datetime.now(timezone.utc))
    row = conn.execute("SELECT estimated_cost_usd,actual_cost_usd FROM llm_usage_logs ORDER BY id DESC LIMIT 1").fetchone()
    assert row["actual_cost_usd"] is None and row["estimated_cost_usd"] >= 0.005
    assert provider.cost_usd == pytest.approx(row["estimated_cost_usd"])
    assert session.calls == 1


def test_fallback_is_distinguished_from_successful_openrouter_search():
    class Broken:
        name = "openrouter"
        def search(self, *args, **kwargs):
            raise TimeoutError()
    class Public:
        name = "public"
        def search(self, *args, **kwargs):
            return [NormalizedSearchResult(title="SEC", url="https://www.sec.gov/",
                                           domain="sec.gov")]
    provider = FallbackSearchProvider(Broken(), Public())
    assert provider.search("test", limit=1, timeout=1, as_of=datetime.now(timezone.utc))
    assert provider.last_provider == "public"
    assert provider.primary_failures == 1
    assert provider.fallback_calls == 1
    assert provider.primary_successes == 0
    assert provider.last_primary_failure == "TimeoutError"


def test_any_ticker_agent_receives_validated_gap_evidence(monkeypatch):
    cfg, conn = _setup()
    cfg.strategy["shared_web_research"]["agent_gap_research_enabled"] = True
    calls = []
    class Gateway:
        def resolve_agent_requests(self, symbol, bundle, **kwargs):
            calls.append((symbol, kwargs))
            return {"status": "FOUND", "evidence": [{"evidence_id": "ev-test",
                    "source_document": "https://www.sec.gov/filing"}], "remaining_gaps": [],
                    "conflicts": [{"metric": "organic_growth", "status": "CONFLICTING_EVIDENCE"}]}
    monkeypatch.setattr(agent_gap_research.web_research_gateway, "gateway", lambda *a: Gateway())
    payload = {"research_completeness": {"gap_audit": [
        {"field": "organic_growth", "gap_class": "WEB_RESEARCH_REQUIRED"}]},
        "evidence_registry": []}
    result = agent_gap_research.enrich(cfg, conn, payload, ticker="AVGO", mode="core",
                                       agent_name="any_ticker_agent")
    assert result["evidence_registry"][0]["evidence_id"] == "ev-test"
    assert calls[0][1]["requester"] == "any_ticker_agent"
    assert calls[0][1]["requests_"][0]["missing_fields"] == ["organic_growth"]
    assert result["agent_web_research"]["status"] == "CONFLICTING_EVIDENCE"
    direct = agent_gap_research.enrich(
        cfg, conn, {"research_requests": [{"missing_fields": ["debt"]}]},
        ticker="AVGO", mode="opportunity", agent_name="another_agent")
    assert direct["agent_web_research"]["evidence_ids"] == ["ev-test"]
    assert calls[-1][1]["requests_"][0]["missing_fields"] == ["debt"]


def test_new_evidence_precedes_existing_and_wrong_issuer_is_not_delivered(monkeypatch):
    cfg, conn = _setup()

    class Gateway:
        def resolve_agent_requests(self, symbol, bundle, **kwargs):
            return {"status": "FOUND", "evidence": [
                {"evidence_id": "new", "ticker": "AVGO"},
                {"evidence_id": "wrong", "ticker": "ETN"},
            ], "remaining_gaps": [], "conflicts": []}

    monkeypatch.setattr(agent_gap_research.web_research_gateway, "gateway", lambda *a: Gateway())
    payload = {"evidence_registry": [{"evidence_id": f"old-{i}"} for i in range(50)],
        "research_completeness": {"gap_audit": [
            {"field": "debt", "gap_class": "DOCUMENT_MISS"}]}}
    result = agent_gap_research.enrich(cfg, conn, payload, ticker="AVGO", mode="core",
                                       agent_name="analyst")
    assert result["evidence_registry"][0]["evidence_id"] == "new"
    assert "wrong" not in [row["evidence_id"] for row in result["evidence_registry"]]


def test_opportunity_nested_bundle_keeps_original_and_new_grounding(monkeypatch):
    cfg, conn = _setup()

    class Gateway:
        def resolve_agent_requests(self, symbol, bundle, **kwargs):
            return {"status": "FOUND", "evidence": [
                {"evidence_id": "new", "ticker": symbol, "field_state": "AVAILABLE"}],
                "remaining_gaps": [], "conflicts": []}

    monkeypatch.setattr(agent_gap_research.web_research_gateway, "gateway", lambda *a: Gateway())
    payload = {"opportunity_research_bundle": {
        "evidence_registry": [{"evidence_id": "original", "field_state": "AVAILABLE"}],
        "research_completeness": {"gap_audit": [
            {"field": "debt", "gap_class": "DOCUMENT_MISS"}]}}}
    result = agent_gap_research.enrich(cfg, conn, payload, ticker="ETN", mode="opportunity",
                                       agent_name="opportunity_catalyst_valuation")
    assert {row["evidence_id"] for row in result["evidence_registry"]} == {"new", "original"}


def test_unresolved_conflicting_fact_cannot_ground_an_agent_claim(monkeypatch):
    from services import agent_grounding
    cfg, conn = _setup()

    class Gateway:
        def resolve_agent_requests(self, symbol, bundle, **kwargs):
            return {"status": "PARTIAL", "evidence": [
                {"evidence_id": "cash-a", "ticker": symbol, "field_state": "AVAILABLE"},
            ], "remaining_gaps": [], "conflicts": [{"status": "COMPARABILITY_UNVERIFIED",
                "resolution": "UNRESOLVED", "evidence_ids": ["cash-a"]}]}

    monkeypatch.setattr(agent_gap_research.web_research_gateway, "gateway", lambda *a: Gateway())
    payload = {"research_completeness": {"gap_audit": [
        {"field": "cash", "gap_class": "DOCUMENT_MISS"}]}}
    enriched = agent_gap_research.enrich(cfg, conn, payload, ticker="AVGO", mode="core",
                                         agent_name="analyst")
    assert enriched["evidence_registry"][0]["field_state"] == "UNVERIFIED_CONFLICT"
    grounding = agent_grounding.validate_claims([{"claim": "cash", "claim_type": "FACT",
        "evidence_ids": ["cash-a"]}], agent_grounding.evidence_index(enriched))
    assert grounding["accepted"] == []
    assert len(grounding["rejected"]) == 1


def test_historical_agent_context_never_uses_current_web(monkeypatch):
    cfg, conn = _setup()
    cfg.strategy["shared_web_research"]["agent_gap_research_enabled"] = True
    monkeypatch.setattr(agent_gap_research.web_research_gateway, "gateway",
                        lambda *a: pytest.fail("historical context must not browse"))
    payload = {"as_of": "2020-01-01T00:00:00+00:00", "research_completeness": {
        "gap_audit": [{"field": "debt", "gap_class": "DOCUMENT_MISS"}]}}
    assert agent_gap_research.enrich(cfg, conn, payload, ticker="AVGO", mode="core",
                                     agent_name="analyst") is payload


def test_core_source_record_material_gap_reaches_shared_search(monkeypatch):
    cfg, conn = _setup()
    cfg.strategy["shared_web_research"]["agent_gap_research_enabled"] = True
    calls = []
    class Gateway:
        def resolve_agent_requests(self, symbol, bundle, **kwargs):
            calls.append((symbol, kwargs["requests_"][0]["missing_fields"]))
            return {"status": "FOUND", "evidence": [{"evidence_id": "sec", "ticker": symbol}],
                    "remaining_gaps": [], "conflicts": []}
    monkeypatch.setattr(agent_gap_research.web_research_gateway, "gateway", lambda *a: Gateway())
    payload = {"source_record": {"open_gaps": ["optional_news", "debt_reconciliation"]}}
    result = agent_gap_research.enrich(cfg, conn, payload, ticker="MU", mode="core", agent_name="analyst")
    assert calls == [("MU", ["debt_reconciliation"])]
    assert result["evidence_registry"][0]["evidence_id"] == "sec"
    historical = {"source_record": {"as_of": "2020-01-01T00:00:00+00:00", "open_gaps": ["debt_reconciliation"]}}
    assert agent_gap_research.enrich(cfg, conn, historical, ticker="MU", mode="core", agent_name="analyst") is historical
    assert len(calls) == 1


def test_batch_enrichment_keeps_ticker_and_mode_evidence_isolated(monkeypatch):
    cfg, conn = _setup()
    calls = []

    class Gateway:
        def resolve_agent_requests(self, symbol, bundle, **kwargs):
            calls.append((symbol, kwargs["mode"]))
            return {"status": "FOUND", "evidence": [{"evidence_id": "ev-" + symbol}],
                    "remaining_gaps": [], "conflicts": []}

    monkeypatch.setattr(agent_gap_research.web_research_gateway, "gateway", lambda *a: Gateway())
    gap = {"gap_audit": [{"field": "debt", "gap_class": "DOCUMENT_MISS"}]}
    payload = {"candidates": [
        {"ticker": "AVGO", "mode": "core", "review_bundle": {"research_completeness": gap}},
        {"ticker": "ETN", "mode": "opportunity", "review_bundle": {"research_completeness": gap}},
        {"ticker": "AXTI", "mode": "emerging", "review_bundle": {"research_completeness": gap}},
        {"ticker": "OTHER", "review_bundle": {"research_completeness": gap}},
    ]}
    result = agent_gap_research.enrich_batch(cfg, conn, payload, agent_name="review")
    assert calls == [("AVGO", "CORE_AUTO"), ("ETN", "OPPORTUNITY_AUTO")]
    assert result["candidates"][0]["review_bundle"]["evidence_registry"][0]["evidence_id"] == "ev-AVGO"
    assert result["candidates"][1]["review_bundle"]["evidence_registry"][0]["evidence_id"] == "ev-ETN"
    assert "evidence_registry" not in result["candidates"][2]["review_bundle"]
    assert "evidence_registry" not in payload["candidates"][0]["review_bundle"]


def test_final_review_receives_scoped_gap_evidence_in_real_runner(monkeypatch):
    from pydantic import BaseModel
    from services import agent_runner
    from services.llm_openrouter import LLMResult

    class Output(BaseModel):
        verdict: str

    cfg, conn = _setup()
    cfg.strategy["llm_router"]["independent_review"]["enabled"] = False
    seen = []

    class Gateway:
        def resolve_agent_requests(self, symbol, bundle, **kwargs):
            return {"status": "FOUND", "evidence": [{"evidence_id": "ev-" + symbol}],
                    "remaining_gaps": [], "conflicts": []}

    monkeypatch.setattr(agent_gap_research.web_research_gateway, "gateway", lambda *a: Gateway())

    def complete(cfg, **kwargs):
        seen.append(kwargs["user_payload"])
        return LLMResult(True, "ok", {"verdict": "watch"}, None, kwargs["selected_model"],
                         1, 1, 0.0, 0.0, None, "test")

    monkeypatch.setattr(agent_runner, "complete_json", complete)
    payload = {"candidates": [{"ticker": "ETN", "mode": "opportunity",
        "review_bundle": {"research_completeness": {"gap_audit": [
            {"field": "debt", "gap_class": "DOCUMENT_MISS"}]}}}]}
    result = agent_runner.AgentRunner(cfg, conn, job_name="test").run(
        agent_name="batch_review", task_type="routine_operation", system_prompt="Evidence only.",
        payload=payload, schema_model=Output, max_tokens=50, ticker="__batch__", mode="batch")
    assert result.ok
    assert seen[0]["candidates"][0]["review_bundle"]["evidence_registry"][0]["evidence_id"] == "ev-ETN"


@pytest.mark.parametrize("context", [
    {"point_in_time": True},
    {"historical_replay": True},
    {"as_of": "2020-01-01T00:00:00+00:00"},
    {"as_of": "invalid"},
])
def test_batch_historical_context_never_looks_up_current_web(monkeypatch, context):
    cfg, conn = _setup()
    monkeypatch.setattr(agent_gap_research.web_research_gateway, "gateway",
                        lambda *a: pytest.fail("historical batch must not browse"))
    payload = {**context, "candidates": [{"ticker": "AVGO", "mode": "core",
        "research_completeness": {"gap_audit": [
            {"field": "debt", "gap_class": "DOCUMENT_MISS"}]}}]}
    assert agent_gap_research.enrich_batch(cfg, conn, payload, agent_name="review") is payload


def test_shared_agent_runner_passes_retrieved_evidence_to_model(monkeypatch):
    from pydantic import BaseModel
    from services import agent_runner
    from services.llm_openrouter import LLMResult
    class Output(BaseModel):
        verdict: str
    cfg, conn = _setup()
    cfg.strategy["llm_router"]["independent_review"]["enabled"] = False
    seen = []
    monkeypatch.setattr(agent_gap_research, "enrich", lambda cfg, conn, payload, **kw:
                        {**payload, "evidence_registry": [{"evidence_id": "ev-test"}]})
    def complete(cfg, **kwargs):
        seen.append(kwargs["user_payload"])
        return LLMResult(True, "ok", {"verdict": "watch"}, None, kwargs["selected_model"],
                         1, 1, 0.0, 0.0, None, "test")
    monkeypatch.setattr(agent_runner, "complete_json", complete)
    runner = agent_runner.AgentRunner(cfg, conn, job_name="test")
    result = runner.run(agent_name="research_agent", task_type="routine_operation",
                        system_prompt="Evidence only.", payload={}, schema_model=Output,
                        max_tokens=50, ticker="AVGO", mode="core")
    assert result.ok and seen[0]["evidence_registry"][0]["evidence_id"] == "ev-test"
