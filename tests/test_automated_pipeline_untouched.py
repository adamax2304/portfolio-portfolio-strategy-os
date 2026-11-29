"""Batch 23 (spec-consult finalization) — explicit regression proof that
the automated 12-agent pipeline is untouched by this batch's manual-mode
work. The existing agent/routine/scheduler test suites already exercise
this pipeline extensively and all still pass after this batch (see the
full-suite run); this file targets the SPECIFIC claims the user asked to
have proven directly, rather than relying only on "the old tests still
pass" as implicit evidence.
"""
from __future__ import annotations

import inspect

from app.config import Config
from services import agent_storage, db, scheduler, spec_consult


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _cfg():
    return Config(load_env=False)


# --- agent_runs is still written by the real automated pipeline --------------
def test_agent_storage_save_agent_run_still_writes_a_real_row():
    """The exact helper services/agents/__init__.py::review_candidates uses
    for every LLM call still works and still persists — untouched by this
    batch (spec_consult.py never calls it, confirmed separately below)."""
    conn = _conn()
    run_id = agent_storage.save_agent_run(
        conn, run_id=None, job_name="pre_market", agent_name="speculative_catalyst_validator",
        model="test-model", status="ok", input_data={"ticker": "AAPL"},
        output_data={"verdict": "approve"}, schema_valid=True, fallback_used=False,
        ticker="AAPL", mode="speculative", cost_usd=0.002)
    assert run_id > 0
    row = conn.execute("SELECT * FROM agent_runs WHERE id=?", (run_id,)).fetchone()
    assert row["agent_name"] == "speculative_catalyst_validator"
    assert row["cost_usd"] == 0.002


def test_spec_consult_module_never_imports_the_llm_review_agents():
    """Static proof, not just behavioral: spec_consult.py never IMPORTS
    speculative_catalyst_validator, signal_review_agent, research_agent, or
    news_event_classifier as a module-level name — the four agents the
    2026-07-24 decision scoped OUT of manual mode. (The module's own
    docstring legitimately mentions these names in prose explaining they
    are NOT called here — that's expected and checked separately below,
    not what this test is about.) speculative_position_monitor is the one
    deliberate exception (hold-mode only, imported locally inside
    _consult_hold) and IS expected to appear as a real import."""
    module_names = set(vars(spec_consult))
    for forbidden in ("speculative_catalyst_validator", "signal_review_agent",
                      "research_agent", "news_event_classifier"):
        assert forbidden not in module_names, f"{forbidden} must not be an importable name on spec_consult"
    # The local (function-scope) import inside _consult_hold is the one
    # documented exception — confirmed present in the hold-mode source.
    hold_src = inspect.getsource(spec_consult._consult_hold)
    assert "speculative_position_monitor" in hold_src


def test_spec_consult_module_never_imports_core_or_opportunity_agents():
    module_names = set(vars(spec_consult))
    for forbidden in ("core_thesis_monitor", "core_allocation_review",
                      "calibration_agent", "portfolio_copilot_agent"):
        assert forbidden not in module_names


# --- scheduler: new job is additive, existing jobs untouched -----------------
def test_scheduler_still_defines_the_original_job_runner_functions():
    """The new spec_consult_replay_monitor job is additive — every job
    function the automated pipeline relies on must still exist with its
    original name (a rename/removal would silently break the scheduler)."""
    for name in ("_run_trade_replay_job", "_safe_trade_replay_job",
                "_run_speculative_risk_job", "_safe_speculative_risk_job"):
        assert hasattr(scheduler, name), f"scheduler.{name} missing — automated job may have regressed"


def test_scheduler_new_replay_job_functions_exist_and_are_distinct():
    assert hasattr(scheduler, "_run_spec_consult_replay_job")
    assert hasattr(scheduler, "_safe_spec_consult_replay_job")
    assert scheduler._run_spec_consult_replay_job is not scheduler._run_trade_replay_job


def test_scheduler_steward_job_is_advisory_and_separate_from_guardian():
    assert hasattr(scheduler, "_run_core_portfolio_steward_job")
    assert hasattr(scheduler, "_safe_core_portfolio_steward_job")
    assert scheduler._run_core_portfolio_steward_job is not scheduler._run_portfolio_guardian_job


def test_guardian_scheduler_job_retains_health_reporting_for_steward_dependency():
    source = inspect.getsource(scheduler._run_portfolio_guardian_job)
    assert '"portfolio_guardian_daily"' in source
    assert "upsert_scheduler_job_health" in source


# --- config: new accessor is additive, existing ones unaffected --------------
def test_trade_replay_cfg_accessor_unaffected_by_new_spec_consult_replay_cfg():
    cfg = _cfg()
    assert isinstance(cfg.trade_replay_cfg, dict)
    assert cfg.trade_replay_cfg.get("enabled") is True
    assert isinstance(cfg.spec_consult_replay_cfg, dict)
    assert cfg.spec_consult_replay_cfg.get("enabled") is False
    # Genuinely separate config sections, not aliases of each other.
    assert cfg.trade_replay_cfg is not cfg.spec_consult_replay_cfg


# --- budgets/quotas untouched --------------------------------------------
def test_llm_budget_manager_still_importable_and_functional():
    from services import llm_budget
    cfg = _cfg()
    conn = _conn()
    mgr = llm_budget.BudgetManager(cfg, conn)
    assert mgr.settings == cfg.llm_budget_cfg
    assert mgr.conn is conn


# --- Telegram pipeline untouched (import-level smoke check) ------------------
def test_telegram_bot_module_still_imports_cleanly():
    import services.telegram_bot  # noqa: F401 — import success is the assertion


# --- routine.py mode isolation for the automated speculative scan job --------
def test_speculative_daily_scan_still_scoped_to_speculative_only():
    from services import routine
    sig = inspect.signature(routine.speculative_daily_scan)
    assert "cfg" in sig.parameters
    src = inspect.getsource(routine.speculative_daily_scan)
    assert 'scoped_modes={"speculative"}' in src or "scoped_modes={'speculative'}" in src
    assert "apply_previous_response=False" in src


# --- MEXC full-universe premarket/opening jobs — additive-only regression ---
def test_scheduler_new_mexc_spec_job_functions_exist_and_are_distinct():
    """The two new jobs are additive wrappers, matching the exact shape
    every other scheduler job already uses (services/scheduler.py's
    _run_X_job/_safe_X_job pattern) — never a rename/replacement of an
    existing job function."""
    assert hasattr(scheduler, "_run_mexc_spec_job")
    assert hasattr(scheduler, "_safe_mexc_spec_job")
    assert scheduler._run_mexc_spec_job is not scheduler._run_armed_watch_job
    assert scheduler._run_mexc_spec_job is not scheduler._run_mexc_offsession_armed_watch_job


def test_scheduler_still_defines_the_existing_mexc_offsession_job_functions():
    """The existing off-session monitor's own scheduler wiring is
    untouched by adding the two new premarket/opening jobs."""
    for name in ("_run_mexc_offsession_armed_watch_job", "_safe_mexc_offsession_armed_watch_job",
                "_run_armed_watch_job", "_safe_armed_watch_job"):
        assert hasattr(scheduler, name), f"scheduler.{name} missing — existing job may have regressed"


def test_mexc_offsession_monitor_source_is_unchanged_by_the_new_jobs():
    """services/armed_watch.py::run_mexc_offsession_monitor is explicitly
    out of scope for the new premarket/opening jobs (CLAUDE.md/the
    approved plan both say so) — this pins its known-good gating logic so
    an accidental edit to that function fails loudly here rather than only
    showing up as a live behavior change."""
    from services import armed_watch
    src = inspect.getsource(armed_watch.run_mexc_offsession_monitor)
    assert '"MEXC_SPEC_ENTRY_READY"' in src or "'MEXC_SPEC_ENTRY_READY'" in src
    assert "mexc_offsession_watch:" in src
    assert "REGULAR" in src  # still no-ops during the regular session


def test_mexc_spec_routine_cfg_accessor_is_additive_and_isolated():
    cfg = _cfg()
    assert isinstance(cfg.mexc_spec_routine_cfg, dict)
    assert isinstance(cfg.armed_watch_cfg, dict)
    assert cfg.mexc_spec_routine_cfg is not cfg.armed_watch_cfg
    # Existing armed_watch config keys are unaffected by the new section.
    assert "enabled" in cfg.armed_watch_cfg


def _called_function_names(module) -> set[str]:
    """AST-level set of every function/method name actually CALLED anywhere
    in module, ignoring docstrings/comments entirely (unlike a raw source
    substring search, which false-positives on prose that explains, in
    precise syntax, which calls were deliberately avoided)."""
    import ast

    tree = ast.parse(inspect.getsource(module))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
    return names


def test_mexc_spec_routine_never_calls_the_shared_agent_orchestrator():
    """The whole point of the two new jobs is bypassing
    agents.review_candidates() (it ends in select_final_signals(), which
    trims the entire speculative lane to one BUY + one ARMED_WATCH) — pin
    this as a static AST check so a future refactor can't silently
    reintroduce that call."""
    from services import mexc_spec_routine
    called = _called_function_names(mexc_spec_routine)
    for forbidden in ("review_candidates", "select_final_signals",
                      "generate_signals", "_dedupe_persist_and_send"):
        assert forbidden not in called, f"{forbidden}() must not be called by mexc_spec_routine"


def test_mexc_spec_routine_only_uses_the_full_universe_helper():
    """candidate_rows/candidate_symbols (the rotating 40-ticker batch) stay
    reserved for spec-scan/manual-spec-research — the new jobs must call
    only the full, unrotated universe helper."""
    from services import mexc_spec_routine
    called = _called_function_names(mexc_spec_routine)
    assert "full_universe_rows" in called or "full_universe_symbols" in called
    assert "candidate_symbols" not in called
    assert "candidate_rows" not in called
