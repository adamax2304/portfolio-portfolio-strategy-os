"""Capability tests, not a claim that every role browsed in a live run."""
import pytest

from app.config import Config
from services import agent_gap_research as web, agents, db


SCOPED = {
    "core_ig_qs_assessment": "core", "core_ig_qs_research_planner": "core",
    "research_agent": "opportunity", "opportunity_catalyst_valuation": "opportunity",
    "opportunity_timing": "opportunity", "emerging_discovery_analyst": "emerging_discovery",
    "emerging_theme_mapper": "emerging_discovery", "emerging_business_analyst": "emerging_discovery",
}
AGGREGATE = {"news_event_classifier", "discovery_scout", "signal_review_agent", "portfolio_copilot",
             "opportunity_quality_auditor", "emerging_discovery_quality_auditor", "core_quality_auditor",
             "system_improvement_coordinator", "global_market_risk_agent"}


def test_active_registry_has_an_explicit_search_or_context_only_classification():
    cfg = Config(load_env=False)
    active = {name for name in cfg.agent_system_cfg.get("active_agents", {}) if agents.active(cfg, name)}
    assert active <= SCOPED.keys() | AGGREGATE


@pytest.mark.parametrize("name,mode", SCOPED.items())
def test_scoped_roles_use_shared_bounded_gateway_without_private_query_data(monkeypatch, name, mode):
    cfg = Config(load_env=False)
    cfg.strategy["shared_web_research"]["agent_gap_research_enabled"] = True
    conn = db.connect(":memory:")
    db.init_db(conn)
    calls = []
    class Gateway:
        def resolve_agent_requests(self, ticker, bundle, **kwargs):
            calls.append(kwargs)
            return {"status": "FOUND", "evidence": [{"evidence_id": "public-fact", "ticker": ticker}]}
    monkeypatch.setattr(web.web_research_gateway, "gateway", lambda *a: Gateway())
    payload = {"private_account": {"cash": 1234567}, "research_completeness": {
        "gap_audit": [{"field": "debt", "gap_class": "DOCUMENT_MISS"}]}}
    output = web.enrich(cfg, conn, payload, ticker="GEV", mode=mode, agent_name=name)
    assert output["agent_web_research"]["evidence_ids"] == ["public-fact"]
    assert len(calls) == 1
    assert "1234567" not in str(calls)
    assert "private_account" not in str(calls)
    conn.close()


@pytest.mark.parametrize("name", sorted(AGGREGATE))
def test_unscoped_aggregate_and_historical_roles_do_not_leak_context(monkeypatch, name):
    cfg = Config(load_env=False)
    cfg.strategy["shared_web_research"]["agent_gap_research_enabled"] = True
    monkeypatch.setattr(web.web_research_gateway, "gateway", lambda *a: pytest.fail("unscoped role must not search"))
    payload = {"private_account": {"cash": 1234567}, "open_gaps": ["debt_reconciliation"]}
    assert web.enrich(cfg, None, payload, ticker=None, mode=None, agent_name=name) is payload
    historical = {**payload, "historical_replay": True}
    assert web.enrich(cfg, None, historical, ticker="GEV", mode="core", agent_name=name) is historical
