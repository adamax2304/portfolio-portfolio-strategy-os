from app.config import Config
from services import agent_storage, db, llm_router
from services.llm_budget import (BudgetManager, estimate_cost, estimate_tokens,
                                 workload_bucket)


def _setup():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    return cfg, conn


def test_cost_estimates_match_configured_prices():
    cfg, conn = _setup()
    assert estimate_cost(cfg, llm_router.model_for_tier("routine"), 1_000_000, 1_000_000) == 0.75
    assert estimate_cost(cfg, llm_router.model_for_tier("analyst"), 1_000_000, 1_000_000) == 4.5
    assert estimate_cost(cfg, llm_router.model_for_tier("review"), 1_000_000, 1_000_000) == 5.5
    assert estimate_tokens("12345") == 2
    conn.close()


def test_manual_emerging_audit_does_not_consume_production_emerging_bucket():
    assert workload_bucket(
        "manual_emerging_discovery_full", "emerging_discovery_analyst"
    ) == "manual"
    assert workload_bucket(
        "emerging_discovery_full", "emerging_discovery_analyst"
    ) == "emerging_discovery"


def test_daily_budget_hard_stop():
    cfg, conn = _setup()
    cfg.strategy["llm_budget"]["daily_budget_usd"] = 0.01
    agent_storage.log_llm_usage(
        conn, run_id=None, job_name="x", agent_name="x", model="m",
        status="ok", actual_cost_usd=0.01,
    )
    decision = BudgetManager(cfg, conn).can_spend(
        model=llm_router.model_for_tier("analyst"), model_role="analyst",
        agent_name="signal_review_agent", prompt_tokens=100,
        max_completion_tokens=100, run_id=None,
    )
    assert decision.allowed is False
    assert decision.reason == "daily_budget_exceeded"
    conn.close()


def test_review_model_is_blocked_when_independent_review_is_disabled():
    cfg, conn = _setup()
    cfg.strategy["llm_router"]["independent_review"]["enabled"] = False
    decision = BudgetManager(cfg, conn).can_spend(
        model=llm_router.model_for_tier("review"), model_role="review",
        agent_name="calibration_agent", prompt_tokens=100,
        max_completion_tokens=100, run_id=None,
    )
    assert decision.allowed is False
    assert decision.reason == "review_disabled"
    conn.close()


def test_budget_summary_tracks_daily_and_monthly_spend():
    cfg, conn = _setup()
    agent_storage.log_llm_usage(
        conn, run_id=None, job_name="x", agent_name="x", model="m",
        status="ok", actual_cost_usd=0.125,
    )
    summary = BudgetManager(cfg, conn).summary()
    assert summary["daily_spent_usd"] == 0.125
    assert summary["monthly_spent_usd"] == 0.125
    assert summary["daily_remaining_usd"] == cfg.llm_budget_cfg["daily_budget_usd"] - 0.125
    conn.close()


def test_calibration_has_its_own_weekly_cap():
    cfg, conn = _setup()
    cfg.strategy["llm_budget"]["daily_budget_usd"] = 10
    cfg.strategy["llm_budget"]["monthly_budget_usd"] = 100
    agent_storage.log_llm_usage(
        conn, run_id=None, job_name="weekly", agent_name="calibration_agent",
        model=llm_router.model_for_tier("analyst"), status="ok", actual_cost_usd=0.90,
    )
    decision = BudgetManager(cfg, conn).can_spend(
        model=llm_router.model_for_tier("analyst"), model_role="analyst",
        agent_name="calibration_agent", prompt_tokens=100,
        max_completion_tokens=100, run_id=None,
    )
    assert decision.allowed is False
    assert decision.reason == "agent_weekly_budget_exceeded"
    conn.close()


def test_unknown_model_pricing_fails_closed():
    cfg, conn = _setup()
    decision = BudgetManager(cfg, conn).can_spend(
        model="vendor/unknown-model", model_role="routine", agent_name="research_agent",
        prompt_tokens=100, max_completion_tokens=100, run_id=None,
    )
    assert decision.allowed is False
    assert decision.reason == "unknown_model_pricing"
    conn.close()


def test_atomic_reservations_count_against_shared_cap():
    cfg, conn = _setup()
    cfg.strategy["llm_budget"]["daily_budget_usd"] = 0.20
    manager = BudgetManager(cfg, conn)
    first = manager.reserve_spend(
        model=llm_router.model_for_tier("routine"), model_role="routine", agent_name="research_agent",
        prompt_tokens=30_000, max_completion_tokens=100_000,
        run_id=1, job_name="test",
    )
    second = manager.reserve_spend(
        model=llm_router.model_for_tier("routine"), model_role="routine", agent_name="research_agent",
        prompt_tokens=30_000, max_completion_tokens=100_000,
        run_id=2, job_name="test",
    )
    assert first.allowed is True and first.reservation_id is not None
    assert second.allowed is False and second.reason == "daily_budget_exceeded"
    manager.release_reservation(first.reservation_id)
    conn.close()


def test_review_caps_are_enforced_when_review_is_enabled():
    cfg, conn = _setup()
    cfg.strategy["llm_budget"]["review_daily_budget_usd"] = 0.0
    decision = BudgetManager(cfg, conn).can_spend(
        model=llm_router.model_for_tier("review"), model_role="review",
        agent_name="calibration_agent", prompt_tokens=100,
        max_completion_tokens=100, run_id=None,
    )
    assert decision.allowed is False
    assert decision.reason == "review_daily_budget_exceeded"
    conn.close()


def test_operating_mode_cannot_change_task_router_tier():
    cfg, conn = _setup()
    context = llm_router.task_context("calibration_agent", "calibration_analysis")
    before = llm_router.select_route(context)
    cfg.strategy["agent_system"]["operating_mode"] = "normal"
    after = llm_router.select_route(context)
    assert before.primary_tier == after.primary_tier == llm_router.LLMTier.ANALYST
    conn.close()


def test_quality_agents_have_separate_daily_budget_without_blocking_primary_agents():
    cfg, conn = _setup()
    agent_storage.log_llm_usage(
        conn, run_id=None, job_name="quality", agent_name="momentum_quality_auditor",
        model=llm_router.model_for_tier("routine"), status="ok", actual_cost_usd=0.30,
    )
    quality = BudgetManager(cfg, conn).can_spend(
        model=llm_router.model_for_tier("routine"), model_role="routine",
        agent_name="swing_quality_auditor", prompt_tokens=100,
        max_completion_tokens=100, run_id=None,
    )
    primary = BudgetManager(cfg, conn).can_spend(
        model=llm_router.model_for_tier("routine"), model_role="routine",
        agent_name="research_agent", prompt_tokens=100,
        max_completion_tokens=100, run_id=None,
    )
    assert quality.allowed is False
    assert quality.reason == "quality_daily_budget_exceeded"
    assert primary.allowed is True
    conn.close()


def test_quality_namespace_enforces_call_and_completion_caps():
    cfg, conn = _setup()
    daily_limit = int(
        cfg.quality_oversight_cfg["budget"]["max_calls_per_day"]
    )
    for index in range(daily_limit):
        agent_storage.log_llm_usage(
            conn, run_id=index, job_name="quality",
            agent_name="momentum_quality_auditor",
            model=llm_router.model_for_tier("routine"), status="ok", actual_cost_usd=0.0,
        )
    call_limit = BudgetManager(cfg, conn).can_spend(
        model=llm_router.model_for_tier("routine"), model_role="routine",
        agent_name="core_quality_auditor", prompt_tokens=100,
        max_completion_tokens=100, run_id=None,
    )
    assert call_limit.allowed is False
    assert call_limit.reason == "quality_daily_call_limit"

    conn.execute("DELETE FROM llm_usage_logs")
    conn.commit()
    completion_limit = BudgetManager(cfg, conn).can_spend(
        model=llm_router.model_for_tier("routine"), model_role="routine",
        agent_name="core_quality_auditor", prompt_tokens=100,
        max_completion_tokens=int(
            cfg.quality_oversight_cfg["budget"]["max_completion_tokens_per_call"]
        ) + 1, run_id=None,
    )
    assert completion_limit.allowed is False
    assert completion_limit.reason == "quality_completion_token_limit"
    conn.close()
