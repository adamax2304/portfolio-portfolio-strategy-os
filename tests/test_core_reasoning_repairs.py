import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import Config
from services import core_budget, core_ig_qs, core_intelligence as ci, db
from services import core_output_quality as quality, core_strategy_context as context
from services.agents import portfolio_copilot as copilot


def test_semantic_corrections_preserve_raw_input_and_do_not_strengthen():
    raw = {"summary": "An uncorrelated hedge", "decision_support": "supports_signal",
           "asset_role_assessment": {"reasoning": "Near-zero historical correlation (-0.06 beta)"},
           "research_requests": [{"question": "What is the finalized broker cash balance?"},
                                 {"question": "What was the issuer cash flow in Q3?"}],
           "catalysts": ["Completion of portfolio target reconciliation", "New issuer earnings release"],
           "claims": [{"claim": "Beta proves zero correlation", "claim_type": "FACT"}]}
    original = copy.deepcopy(raw)
    result = quality.review(raw)
    assert raw == original
    assert result["decision_support"] == "neutral"
    assert result["research_requests"] == [{"question": "What was the issuer cash flow in Q3?"}]
    assert result["catalysts"] == ["New issuer earnings release"]
    assert result["claims"] == []
    assert "guarantee" in result["asset_role_assessment"]["reasoning"]
    assert len(result["core_output_review"]["issues"]) == 5


@pytest.mark.parametrize("text", ["Beta is not correlation", "Excluding stocks does not guarantee zero correlation",
                                  "Diversification is not guaranteed", "Diversification may help in sustained trends",
                                  "Equity beta is 0.6 and measured correlation is 0.4",
                                  "Historically uncorrelated over this measured sample"])
def test_qualified_economic_risk_is_not_censored(text):
    assert not quality.bad_correlation(text)


@pytest.mark.parametrize("mode", ["opportunity", "emerging_discovery", "eit"])
def test_core_quality_is_isolated(mode):
    assert not quality.applies("core_ig_qs_assessment", mode, {})
    assert not quality.applies("research_agent", mode, {})
    assert not quality.applies("core_quality_auditor", "core", {})
    assert not quality.applies("research_agent", "core", {"point_in_time": "2026-10-01"})


@pytest.mark.parametrize("multiplier,expected", [(1, 20), (.75, 15), (.5, 10), (0, 0), (2, 20), (-1, 0), (float("nan"), 0)])
def test_risk_arithmetic_matches_shared_allocator(multiplier, expected):
    assert ci.risk_adjusted_tranche(20, 20, 50, multiplier) == expected


@pytest.fixture
def current_core(monkeypatch):
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test"
    c = db.connect(":memory:")
    db.init_db(c)
    ci.ensure_schema(c)
    core_ig_qs.ensure_schema(c)
    core_budget.ensure_schema(c)
    root = Path(__file__).resolve().parents[1]
    context.install(c, json.loads((root / "tests/fixtures/strategy_context/core_strategy_context_2026-11-26.json").read_text(encoding="utf-8")))
    photo = json.loads((root / "tests/fixtures/strategy_context/core_user_value_snapshot_2026-11-26.json").read_text(encoding="utf-8"))
    context.install_observation(c, photo)
    core_budget.set_remaining(c, core_budget.month_of(), 20, "user-20", source="test user confirmation")
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(copilot.global_market_risk, "latest_policy", lambda *a: {
        "created_at": now.isoformat(), "policy": {"core_dca_multiplier": .75}})
    card = {"ticker": "DBMF", "thesis": {"state": "THESIS_INTACT"}, "financial_status": "VERIFIED",
            "critical_gaps": [], "valuation": {"status": "PROXY_ESTIMATED",
              "role_assessment": {"reasoning": "Near-zero correlation (-0.06 beta)"},
              "inputs": {"huge": "unused" * 20000}}, "research_record": {"unused": "x" * 100000}}
    monkeypatch.setattr(ci, "latest_cards", lambda *a: {"DBMF": card, "GEV": {**card, "ticker": "GEV"}})
    core_ig_qs.journal(c, {"decisions": [{"ticker": "DBMF", "decision_at": now.isoformat(),
        "price": 31.505, "price_as_of": now.isoformat(), "quote_source": "alpaca_latest_trade",
        "valuation_state": "FAIR",
        "action": "WATCH", "proposed_tranche_usd": 0}]})
    yield cfg, c, photo
    c.close()


def test_compact_context_uses_photo_not_stale_quantities(current_core):
    cfg, c, photo = current_core
    p = copilot._compact_context(cfg, c, "Compare $20")
    assert {r["ticker"] for r in p["portfolio"]} == set(photo["market_values_usd"])
    assert all(r["quantity"] is None for r in p["portfolio"])
    assert [r["ticker"] for r in p["core_investment_cards"]] == ["DBMF"]
    assert "GEV" not in json.dumps(p["core_investment_cards"])
    assert len(json.dumps(p)) < 16000
    assert p["contribution_contract"]["conditional_risk_ceiling_usd"] == 15
    assert p["contribution_contract"]["current_authorized_purchase_usd"] == 0
    assert p["contribution_contract"]["maximum_scenario_assets"] == 1
    assert p["contribution_contract"]["observed_positions_value_usd"] == 1900.0
    assert p["latest_core_decisions"][0]["price"] == 31.505
    assert p["latest_core_decisions"][0]["quote_source"] == "alpaca_latest_trade"
    assert "correlation (-0.06" not in p["core_investment_cards"][0]["valuation"]["role"]


def test_oversized_model_plan_and_fake_commands_never_reach_user(current_core):
    cfg, c, _ = current_core
    original_strategy = copy.deepcopy(cfg.strategy)
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(id="test", model=kwargs["model"],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, cost=.001),
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps({
                "answer": "BUY $9999 now and run_reconciliation", "confidence": 70,
                "used_sources": [], "suggested_commands": ["run_reconciliation", "/signals", "/sell_all"],
                "preferred_scenario_ticker": "DBMF"})))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = copilot.answer(cfg, c, "Compare allocation of $20", client=client)
    assert result["status"] == "ok"
    assert "$15.00" in result["answer"] and "$5.00" in result["answer"]
    assert "9999" not in result["answer"] and "run_reconciliation" not in result["answer"]
    assert "WAIT" in result["answer"]
    assert result["suggested_commands"] == ["/signals"]
    assert result["contribution_contract"]["current_authorized_purchase_usd"] == 0
    assert core_budget.status(c)["confirmed_remaining_usd"] == 20
    assert c.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
    assert calls[0]["max_tokens"] >= 2200
    assert cfg.strategy == original_strategy


def test_stale_risk_has_zero_conditional_ceiling(current_core, monkeypatch):
    cfg, c, _ = current_core
    monkeypatch.setattr(copilot.global_market_risk, "latest_policy", lambda *a: {
        "created_at": (datetime.now(timezone.utc) - timedelta(days=4)).isoformat(),
        "policy": {"core_dca_multiplier": 1}})
    assert copilot._compact_context(cfg, c, "$20")["contribution_contract"]["conditional_risk_ceiling_usd"] == 0


def test_invalid_selection_cannot_create_a_conditional_purchase(current_core):
    cfg, c, _ = current_core
    contract = copilot._compact_context(cfg, c, "$20")["contribution_contract"]
    assert "$15.00" not in copilot._render_plan(contract, "GEV")
    assert "WAIT" in copilot._render_plan(contract, "GEV")


def test_observation_versions_do_not_change_positions(current_core):
    _, c, photo = current_core
    old = context.install_observation(c, photo)
    changed = {**photo, "received_date": "2026-11-27"}
    context.install_observation(c, changed)
    assert json.loads(db.get_setting(c, context.OBSERVATION_KEY + ":" + old)) == photo
    assert c.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == 0
    assert c.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0


@pytest.mark.parametrize("bad", [[], {"market_values_usd": []}, {"market_values_usd": {"DBMF": float("nan")}}])
def test_malformed_observation_fails_closed(current_core, bad):
    _, c, _ = current_core
    with pytest.raises(ValueError):
        context.install_observation(c, bad)
    db.set_setting(c, context.OBSERVATION_KEY, json.dumps(bad))
    assert context.observation(c) is None


def test_research_queue_excludes_legacy_assets(current_core, monkeypatch):
    from services import core_ig_qs_research
    cfg, c, _ = current_core
    monkeypatch.setattr(ci, "research_due", lambda *a: (True, "test"))
    result = core_ig_qs_research.next_daily_equities(cfg, c,
        {t: {} for t in ("GEV", "PWR", "AVGO", "DBMF")}, limit=6)
    assert set(result) == {"AVGO", "DBMF"}
    assert context.research_universe(c, ["GEV", "DBMF", "HUBB"]) == ["DBMF", "HUBB"]


def test_debt_verification_does_not_invent_cash():
    primary = {"period_end": "2026-09-30", "debt_reconciliation": {"status": "DERIVED_VERIFIED"}, "facts": []}
    output = {"financial_status": "VERIFIED"}
    issues, metrics = ci.financial_fact_check(output, [], {"primary_reconciliation": primary})
    assert issues and "cash" not in metrics
    primary["facts"] = [{"metric": "cash", "status": "VERIFIED", "period_end": "2026-06-30", "unit": "USD", "value": 100}]
    assert ci.financial_fact_check(output, [], {"primary_reconciliation": primary})[0]
    primary["facts"][0]["period_end"] = "2026-09-30"
    assert not ci.financial_fact_check(output, [], {"primary_reconciliation": primary})[0]


def test_interactive_copilot_uses_existing_manual_budget():
    from services.llm_budget import workload_bucket
    assert workload_bucket(copilot.JOB_NAME, copilot.AGENT_NAME) == "manual"
    assert workload_bucket("portfolio_copilot", copilot.AGENT_NAME) == "scheduled_research"


def test_operational_status_cannot_present_legacy_universe_as_current(current_core):
    cfg, c, photo = current_core
    result = ci.status(cfg, c)
    assert result["operating_state"] == "DEGRADED"
    assert result["allocation_status"] == context.BLOCK_REASON
    assert result["monitored_assets"] == 19
    assert {r["ticker"] for r in result["universe"]} == set(photo["market_values_usd"])
    assert "GEV" not in {r["ticker"] for r in result["universe"]}
    assert len(result["legacy_compatibility_universe"]) == 22
    rows = {r["ticker"]: r for r in result["universe"]}
    assert rows["HUBB"]["decision_explanation"]["categories"] == ["CARD_MISSING"]
    assert rows["HUBB"]["strategic_target_weight"] is None
    assert rows["VGIT"]["strategic_target_weight"] == 5
    assert result["current_user_value_observation"] == photo
