"""Partial current strategy replaces old target authority, not account history."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import Config
from services import agent_storage, core_budget, core_intelligence as ci
from services import core_strategy_context as context
from services import core_telegram, db
from services.agent_runner import AgentRunner
from services.agent_schemas import ResearchBriefOutput


@pytest.fixture
def conn():
    connection = db.connect(":memory:")
    db.init_db(connection)
    yield connection
    connection.close()


def approved_context():
    return json.loads((Path(__file__).resolve().parents[1] /
                       "tests/fixtures/strategy_context/core_strategy_context_2026-11-26.json").read_text(encoding="utf-8"))


def test_context_is_versioned_and_install_is_idempotent(conn):
    assert context.current(conn) is None
    data = approved_context()
    original = context.install(conn, data)
    assert context.install(conn, data) == original
    changed = {**data, "version": "CORE-CONTEXT-60-25-15-v2"}
    context.install(conn, changed)
    assert json.loads(db.get_setting(conn, context.KEY + ":" + original)) == data
    assert context.current(conn) == changed
    assert conn.execute("SELECT COUNT(*) FROM settings WHERE key LIKE ?",
                        (context.KEY + ":%",)).fetchone()[0] == 2
    assert context.blocked(conn)


@pytest.mark.parametrize("raw", ["[]", "null", "1", "invalid", '{"version":"bad"}'])
def test_malformed_persisted_context_fails_closed(conn, raw):
    db.set_setting(conn, context.KEY, raw)
    assert context.blocked(conn)
    assert context.current(conn)["status"] == "INVALID_CONTEXT"


def test_partial_targets_cannot_be_normalized_or_activated(conn):
    data = approved_context()
    for change in ({"allocation_permission": "BUY"},
                   {"confirmed_instrument_weights_pct": {"IVV": 100}},
                   {"legacy_targets_authoritative": True},
                   {"block_weights_pct": {"BASE": 100}},
                   {"confirmed_instrument_weights_pct": {"IVV": float("nan")}}):
        with pytest.raises(ValueError):
            context.install(conn, {**data, **change})
    assert context.current(conn) is None


@pytest.mark.parametrize("agent_name", sorted(context.CORE_ROLES))
def test_all_core_roles_receive_current_context_without_mutating_input(conn, agent_name):
    data = approved_context()
    context.install(conn, data)
    payload = {"approved_strategy": {"target_pct": 6},
               "target_allocations": {"RSST": 10}, "active_core_strategy": "IG_QS_V1_4",
               "portfolio_context": {"strategic_target_pct": 6, "current_desired_pct": 7},
               "latest_core_decisions": [{"ticker": "RSST", "action": "SMALL ADD"}]}
    before = copy.deepcopy(payload)
    result = context.agent_payload(conn, payload, agent_name=agent_name, ticker="IVV", mode="core")
    assert result["core_strategy_context_sha256"] == context.fingerprint(data)
    assert result["current_core_strategy_context"]["block_weights_pct"]["BASE"] == 60
    if "quality_auditor" in agent_name:
        assert result["current_core_context_is_not_historical_evidence"]
        assert result["target_allocations"] == before["target_allocations"]
    else:
        assert result["approved_strategy"]["target_pct"] == 18
        assert result["target_allocations"]["KMLM"] == 7
        assert sum(result["target_allocations"].values()) == 75
        assert result["target_allocations_are_partial"]
        assert result["portfolio_context"]["current_desired_pct"] is None
        assert result["latest_core_decisions"][0]["historical_strategy_not_current_authority"]
    assert payload == before


@pytest.mark.parametrize("mode", ["opportunity", "emerging_discovery", "eit"])
def test_shared_roles_do_not_change_other_modes(conn, mode):
    context.install(conn, approved_context())
    payload = {"target_allocations": {"unrelated": 10}}
    for name in ("research_agent", "global_market_risk_agent", "system_improvement_coordinator"):
        assert context.agent_payload(conn, payload, agent_name=name, mode=mode) is payload


def test_historical_case_preserves_point_in_time_assumptions(conn):
    context.install(conn, approved_context())
    payload = {"point_in_time": "2026-10-01", "target_allocations": {"RSST": 10}}
    result = context.agent_payload(conn, payload, agent_name="core_ig_qs_assessment")
    assert result["target_allocations"] == {"RSST": 10}
    assert result["current_core_context_is_not_historical_evidence"]


def test_current_context_survives_bounded_repair_prompt(conn):
    from services.agent_runner import _compact_recovery_context
    context.install(conn, approved_context())
    payload = {"evidence_" + str(i): "large source" for i in range(40)}
    current = context.agent_payload(conn, payload, agent_name="core_ig_qs_assessment")
    compact = _compact_recovery_context(current)
    assert compact["current_core_strategy_context"]["confirmed_instrument_weights_pct"]["IVV"] == 18
    assert compact["core_strategy_context_sha256"] == context.fingerprint(approved_context())


def test_runner_sends_and_persists_effective_context(conn):
    context.install(conn, approved_context())
    calls = []
    brief = {"ticker": "IVV", "mode": "core", "summary": "brief", "bull_case": ["a"],
             "bear_case": ["b"], "catalysts": [], "risks": [], "what_changed": "none",
             "decision_support": "neutral", "confidence": 50}

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(id="context-test", model=kwargs["model"],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, cost=0.001),
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(brief)), finish_reason="stop")])

    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test"
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = AgentRunner(cfg, conn, run_id=1, job_name="context-test", client=client).run(
        agent_name="research_agent", task_type="financial_research_synthesis",
        system_prompt="Research only", payload={"target_allocations": {"RSST": 10}},
        schema_model=ResearchBriefOutput, max_tokens=100, ticker="IVV", mode="core")
    assert result.ok
    assert "CURRENT CORE STRATEGY NOTICE" in calls[0]["messages"][0]["content"]
    persisted = json.loads(conn.execute("SELECT input_json FROM agent_runs").fetchone()[0])
    assert persisted["target_allocations"]["VGIT"] == 5
    assert persisted["core_strategy_context_sha256"] == context.fingerprint(approved_context())


def test_semantic_cache_cannot_reuse_old_strategy_output(conn):
    from services import core_output_quality
    payload = {"_semantic_cache_key": "unchanged-financial-facts"}
    payload["core_output_contract_version"] = core_output_quality.VERSION
    agent_storage.save_agent_run(conn, run_id=None, job_name="test", agent_name="research_agent",
        model="test", status="ok", input_data=payload, output_data={"summary": "old"},
        schema_valid=True, fallback_used=False, ticker="IVV", mode="core")
    assert agent_storage.cached_agent_output(conn, "research_agent", "IVV", "core", 24, payload)
    context.install(conn, approved_context())
    assert agent_storage.cached_agent_output(conn, "research_agent", "IVV", "core", 24, payload) is None
    updated = context.agent_payload(conn, payload, agent_name="research_agent", mode="core")
    agent_storage.save_agent_run(conn, run_id=None, job_name="test", agent_name="research_agent",
        model="test", status="ok", input_data=updated, output_data={"summary": "current"},
        schema_valid=True, fallback_used=False, ticker="IVV", mode="core")
    assert agent_storage.cached_agent_output(conn, "research_agent", "IVV", "core", 24, payload)["summary"] == "current"


def test_pending_context_disables_old_allocation_without_rewriting_decisions(conn):
    context.install(conn, approved_context())
    original = {"available_usd": 20, "nav_usd": 500, "decisions": [
        {"ticker": "IVV", "action": "SMALL ADD", "proposed_tranche_usd": 20,
         "strategic_target_pct": 6, "current_actual_pct": 10, "blocking_data_gaps": []},
        {"ticker": "AVGO", "action": "WATCH", "strategic_target_pct": 6}]}
    before = copy.deepcopy(original)
    result = context.constrain_result(conn, original)
    assert original == before
    assert result["allocation_status"] == context.BLOCK_REASON
    assert result["unallocated_usd"] == 20 and result["nav_usd"] is None
    assert result["decisions"][0]["strategic_target_pct"] == 18
    assert result["decisions"][1]["strategic_target_pct"] is None
    assert all(r["proposed_tranche_usd"] == 0 and r["current_actual_pct"] is None for r in result["decisions"])
    from services import core_ig_qs
    rendered = core_ig_qs.render_daily_accumulation_status(Config(load_env=False), result)
    assert "60% / THEMATIC 25% / MANAGED FUTURES 15%" in rendered
    assert "22 approved" not in rendered
    assert "paused pending reconciliation" in rendered


def test_purchase_notifications_and_new_reservations_fail_closed(conn, monkeypatch):
    context.install(conn, approved_context())
    cfg = Config(load_env=False)
    monkeypatch.setattr(core_telegram.requests, "post", lambda *a, **k: pytest.fail("No BUY transport allowed"))
    with pytest.raises(ValueError, match=context.BLOCK_REASON):
        core_budget.reserve(conn, "old-target-recommendation", {"ticker": "IVV", "proposed_tranche_usd": 25})
    assert core_telegram.send(cfg, conn, "old BUY", "old-target-recommendation") is False
    assert ci.notify_changes(cfg, conn, {"decisions": []})["sent"] == 0
    assert ci.revalidate_recommendations(cfg, conn)["reason"] == context.BLOCK_REASON
    assert conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == 0


def test_material_fingerprint_changes_with_strategy_context_only_when_present():
    record = {"company_facts": {"debt": 100}}
    old = ci.material_fingerprint(record)
    assert old == ci.material_fingerprint({**record, "core_strategy_context_sha256": None})
    assert old != ci.material_fingerprint({**record, "core_strategy_context_sha256": "new-context"})
