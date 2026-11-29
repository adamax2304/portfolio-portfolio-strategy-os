from datetime import datetime, timedelta
from types import SimpleNamespace

from app.config import Config
from services import agent_storage, db, llm_router, news
from services.agents.speculative_catalyst_validator import prefilter_candidates
from services.llm_budget import BudgetManager, workload_bucket


def _setup():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    return cfg, conn


def _signal(ticker="EDGE", lane="EVENT_SPEC"):
    return SimpleNamespace(
        ticker=ticker,
        mode="speculative",
        ai_review_details={"spec_lane": lane},
    )


def test_narrow_analyst_task_uses_low_reasoning_but_final_review_keeps_medium():
    cfg, conn = _setup()
    reasoning = cfg.llm_router_cfg["reasoning"]
    assert llm_router.reasoning_for_tier(
        "analyst", reasoning, task_type="speculative_catalyst_analysis"
    )["effort"] == "low"
    assert llm_router.reasoning_for_tier(
        "analyst", reasoning, task_type="financial_research_synthesis"
    )["effort"] == "medium"
    assert llm_router.reasoning_for_tier(
        "analyst", reasoning, task_type="trade_signal_review"
    )["effort"] == "medium"
    conn.close()


def test_quality_audit_uses_routine_structured_tier_not_gemini():
    cfg, conn = _setup()
    route = llm_router.select_route(
        llm_router.task_context("momentum_quality_auditor", "quality_audit")
    )
    assert route.primary_tier == llm_router.LLMTier.ROUTINE
    conn.close()


def test_technical_swing_context_triage_uses_routine_tier():
    cfg, conn = _setup()
    route = llm_router.select_route(
        llm_router.task_context("research_agent", "speculative_context_triage")
    )
    assert route.primary_tier == llm_router.LLMTier.ROUTINE
    conn.close()


def test_semantic_cache_ignores_quote_churn_but_requires_same_evidence_key():
    cfg, conn = _setup()
    old_payload = {"price": 10.0, "_semantic_cache_key": "same-evidence"}
    agent_storage.save_agent_run(
        conn, run_id=None, job_name="event_trigger", agent_name="validator",
        model="test", status="ok", input_data=old_payload,
        output_data={"verdict": "watch"}, schema_valid=True, fallback_used=False,
        ticker="EDGE", mode="speculative",
    )
    cached = agent_storage.cached_agent_output(
        conn, "validator", "EDGE", "speculative", 1,
        {"price": 10.75, "_semantic_cache_key": "same-evidence"},
    )
    assert cached and cached["semantic_cache_hit"] is True
    assert agent_storage.cached_agent_output(
        conn, "validator", "EDGE", "speculative", 1,
        {"price": 10.75, "_semantic_cache_key": "new-evidence"},
    ) is None
    conn.close()


def test_precheck_rejects_only_explicitly_weak_priced_event_not_technical_or_missing():
    cfg, conn = _setup()
    weak = _signal("WEAK")
    technical = _signal("TECH", "TECHNICAL_SPEC")
    missing = _signal("MISS")
    kept, outcomes = prefilter_candidates(cfg, [weak, technical, missing], [
        {"ticker": "WEAK", "event_strength": "low", "catalyst_quality": "fake", "already_priced_in": "likely"},
    ])
    assert [item.ticker for item in kept] == ["TECH", "MISS"]
    assert outcomes[("WEAK", "speculative")]["verdict"] == "reject"
    conn.close()


def test_rolling_budget_excludes_old_usage_and_bucket_does_not_starve_scheduled_work():
    cfg, conn = _setup()
    cfg.strategy["llm_budget"].update({
        "rolling_window_hours": 24,
        "rolling_budget_usd": 1.0,
        "daily_budget_usd": 1.0,
        "bucket_budgets_usd": {"event_trigger": 0.01, "scheduled_research": 0.50},
    })
    agent_storage.log_llm_usage(
        conn, run_id=None, job_name="event_trigger", agent_name="research_agent",
        model="test", status="ok", actual_cost_usd=0.01,
    )
    conn.execute(
        "UPDATE llm_usage_logs SET created_at=?",
        ((datetime.now() - timedelta(hours=25)).isoformat(timespec="seconds"),),
    )
    conn.commit()
    manager = BudgetManager(cfg, conn)
    old_usage = manager.can_spend(
        model=llm_router.model_for_tier("routine"), model_role="routine",
        agent_name="research_agent", prompt_tokens=100, max_completion_tokens=100,
        run_id=None, job_name="event_trigger",
    )
    assert old_usage.allowed is True

    agent_storage.log_llm_usage(
        conn, run_id=None, job_name="event_trigger", agent_name="research_agent",
        model="test", status="ok", actual_cost_usd=0.01,
    )
    event = manager.can_spend(
        model=llm_router.model_for_tier("routine"), model_role="routine",
        agent_name="research_agent", prompt_tokens=100, max_completion_tokens=100,
        run_id=None, job_name="event_trigger",
    )
    scheduled = manager.can_spend(
        model=llm_router.model_for_tier("routine"), model_role="routine",
        agent_name="research_agent", prompt_tokens=100, max_completion_tokens=100,
        run_id=None, job_name="pre_market",
    )
    assert event.reason == "event_trigger_budget_exceeded"
    assert scheduled.allowed is True
    conn.close()


def test_scheduled_momentum_has_its_own_bucket():
    assert workload_bucket("mexc_spec_opening", "research_agent") == "scheduled_momentum"
    assert workload_bucket("spec_swing_scan", "signal_review_agent") == "scheduled_momentum"
    assert workload_bucket("pre_market", "research_agent") == "scheduled_research"
    assert workload_bucket("core_ig_qs_shadow", "core_ig_qs_assessment") == "scheduled_core"
    assert workload_bucket("event_trigger", "research_agent") == "event_trigger"


def test_bucket_migration_boundary_does_not_count_preexisting_spend():
    cfg, conn = _setup()
    cfg.strategy["llm_budget"].update({
        "rolling_window_hours": 24,
        "rolling_budget_usd": 1.0,
        "daily_budget_usd": 1.0,
        "bucket_budgets_usd": {"event_trigger": 0.01},
        "bucket_enforcement_started_at": (datetime.now() + timedelta(seconds=1)).isoformat(timespec="seconds"),
    })
    agent_storage.log_llm_usage(
        conn, run_id=None, job_name="event_trigger", agent_name="research_agent",
        model="test", status="ok", actual_cost_usd=0.01,
    )
    decision = BudgetManager(cfg, conn).can_spend(
        model=llm_router.model_for_tier("routine"), model_role="routine",
        agent_name="research_agent", prompt_tokens=100, max_completion_tokens=100,
        run_id=None, job_name="event_trigger",
    )
    assert decision.allowed is True
    conn.close()


def test_agent_call_limit_retains_calendar_day_semantics():
    cfg, conn = _setup()
    cfg.strategy["agent_system"]["daily_agent_limits"] = {"research_agent": 1}
    agent_storage.log_llm_usage(
        conn, run_id=None, job_name="event_trigger", agent_name="research_agent",
        model="test", status="ok", actual_cost_usd=0.0,
    )
    conn.execute(
        "UPDATE llm_usage_logs SET created_at=?",
        ((datetime.now() - timedelta(days=1, minutes=1)).isoformat(timespec="seconds"),),
    )
    conn.commit()
    decision = BudgetManager(cfg, conn).can_spend(
        model=llm_router.model_for_tier("routine"), model_role="routine",
        agent_name="research_agent", prompt_tokens=100, max_completion_tokens=100,
        run_id=None, job_name="event_trigger",
    )
    assert decision.allowed is True
    conn.close()


def test_core_scheduled_assessment_is_not_starved_by_daily_call_count():
    cfg, conn = _setup()
    cfg.strategy["agent_system"]["daily_agent_limits"]["core_ig_qs_assessment"] = 0
    cfg.strategy["llm_budget"].update({
        "rolling_budget_usd": 10.0,
        "daily_budget_usd": 10.0,
        "monthly_budget_usd": 100.0,
        "bucket_budgets_usd": {"scheduled_core": 10.0},
    })
    for index in range(20):
        agent_storage.log_llm_usage(
            conn, run_id=index, job_name="manual_core_diagnostic",
            agent_name="core_ig_qs_assessment", model="test", status="ok",
            actual_cost_usd=0.0,
        )
    decision = BudgetManager(cfg, conn).can_spend(
        model=llm_router.model_for_tier("routine"), model_role="routine",
        agent_name="core_ig_qs_assessment", prompt_tokens=100,
        max_completion_tokens=100, run_id=None, job_name="core_ig_qs_shadow",
    )
    assert decision.allowed is True
    conn.close()


def test_news_provider_usage_is_append_only_and_credential_free():
    cfg, conn = _setup()
    news.persist_provider_health(conn, {
        "finnhub": {"status": "ok", "calls": 2, "items": 3,
                    "tickers_with_items": ["EDGE"], "latest_at": "2026-09-22T10:00:00"},
    })
    rows = db.provider_usage_summary(conn, "2000-01-01T00:00:00")
    assert rows[0]["provider"] == "news_finnhub"
    assert rows[0]["calls"] == 2 and rows[0]["items"] == 3
    assert "secret" not in str(rows[0])
    conn.close()
