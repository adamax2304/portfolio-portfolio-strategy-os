"""Shared atomic budget guard for every OpenRouter call."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from services import agent_storage
from services import llm_router


QUALITY_AGENT_NAMES = frozenset({
    "opportunity_quality_auditor",
    "emerging_discovery_quality_auditor",
    "momentum_quality_auditor",
    "swing_quality_auditor",
    "core_quality_auditor",
    "system_improvement_coordinator",
})


def workload_bucket(job_name: str | None, agent_name: str) -> str:
    """Classify work deterministically for non-exclusive budget reserves."""
    job = str(job_name or "").casefold()
    agent = str(agent_name or "").casefold()
    if agent_name in QUALITY_AGENT_NAMES or "quality_auditor" in agent or "improvement" in agent:
        return "quality_oversight"
    if "manual" in job or "consult" in job:
        return "manual"
    if "event" in job or "trigger" in job:
        return "event_trigger"
    if "emerging" in job or "emerging" in agent:
        return "emerging_discovery"
    if "core_ig_qs" in job or agent == "core_ig_qs_assessment":
        return "scheduled_core"
    if job.startswith("mexc_spec_") or job.startswith("spec_swing_"):
        return "scheduled_momentum"
    return "scheduled_research"


@dataclass(frozen=True)
class BudgetDecision:
    allowed: bool
    reason: str
    estimated_max_cost_usd: float
    daily_spent_usd: float
    monthly_spent_usd: float
    reservation_id: int | None = None


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def price_estimate(cfg, model: str) -> dict | None:
    try:
        prices = llm_router.price_for_model(model)
    except llm_router.ModelNotApprovedError:
        return None
    if not isinstance(prices, dict):
        return None
    if "input_usd" not in prices or "output_usd" not in prices:
        return None
    try:
        input_price = float(prices["input_usd"])
        output_price = float(prices["output_usd"])
    except (TypeError, ValueError):
        return None
    if input_price < 0 or output_price < 0:
        return None
    return {"input_usd": input_price, "output_usd": output_price}


def estimate_cost(cfg, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    prices = price_estimate(cfg, model)
    if prices is None:
        return 0.0
    return ((max(prompt_tokens, 0) * prices["input_usd"])
            + (max(completion_tokens, 0) * prices["output_usd"])) / 1_000_000.0


class BudgetManager:
    """Checks caps and reserves expected spend under a SQLite write lock."""

    def __init__(self, cfg, conn) -> None:
        self.cfg = cfg
        self.conn = conn
        self.settings = cfg.llm_budget_cfg

    def _window_start(self) -> str:
        hours = max(float(self.settings.get("rolling_window_hours", 24)), 1.0)
        return (datetime.now() - timedelta(hours=hours)).isoformat(timespec="seconds")

    @staticmethod
    def _calendar_day_start() -> str:
        return datetime.combine(date.today(), datetime.min.time()).isoformat()

    def _bucket_window_start(self) -> str:
        """Start bucket accounting at the safe-migration boundary when set.

        A new non-exclusive bucket must not retroactively freeze production
        because an earlier, unbucketed event burst already consumed its future
        reserve. The global rolling cap still includes every real call.
        """
        rolling_start = self._window_start()
        configured = str(self.settings.get("bucket_enforcement_started_at") or "")
        if not configured:
            return rolling_start
        try:
            boundary = datetime.fromisoformat(configured)
            if boundary.tzinfo is not None:
                boundary = boundary.astimezone().replace(tzinfo=None)
            boundary_iso = boundary.isoformat(timespec="seconds")
        except ValueError:
            return rolling_start
        return max(rolling_start, boundary_iso)

    # Kept as an internal compatibility alias for the existing quality checks.
    # It now intentionally means the configured rolling protection window.
    def _day_start(self) -> str:
        return self._window_start()

    @staticmethod
    def _month_start() -> str:
        first = date.today().replace(day=1)
        return datetime.combine(first, datetime.min.time()).isoformat()

    def _active_total(self, since_iso: str, *, model_role: str | None = None,
                      agent_name: str | None = None,
                      agent_names: set[str] | frozenset[str] | None = None,
                      bucket: str | None = None) -> float:
        sql = """SELECT estimated_cost_usd, job_name, agent_name
                 FROM llm_budget_reservations
                 WHERE status='active' AND expires_at>? AND created_at>=?"""
        params: list[object] = [datetime.now().isoformat(timespec="seconds"), since_iso]
        if model_role:
            sql += " AND model_role=?"
            params.append(model_role)
        if agent_name:
            sql += " AND agent_name=?"
            params.append(agent_name)
        if agent_names:
            names = sorted(agent_names)
            sql += " AND agent_name IN (" + ",".join("?" for _ in names) + ")"
            params.extend(names)
        rows = self.conn.execute(sql, params).fetchall()
        return sum(
            float(row["estimated_cost_usd"] or 0.0)
            for row in rows
            if bucket is None or workload_bucket(row["job_name"], row["agent_name"]) == bucket
        )

    def _actual_total(self, since_iso: str, *, bucket: str | None = None,
                      model_role: str | None = None) -> float:
        sql = """SELECT COALESCE(actual_cost_usd, estimated_cost_usd) AS cost,
                        job_name, agent_name
                 FROM llm_usage_logs WHERE created_at>=?"""
        params: list[object] = [since_iso]
        if model_role:
            sql += " AND model_role=?"
            params.append(model_role)
        rows = self.conn.execute(sql, params).fetchall()
        return sum(
            float(row["cost"] or 0.0)
            for row in rows
            if bucket is None or workload_bucket(row["job_name"], row["agent_name"]) == bucket
        )

    def _active_count(self, *, run_id: int | None = None,
                      agent_name: str | None = None,
                      agent_names: set[str] | frozenset[str] | None = None,
                      since_iso: str | None = None) -> int:
        sql = """SELECT COUNT(*) AS n FROM llm_budget_reservations
                 WHERE status='active' AND expires_at>?"""
        params: list[object] = [datetime.now().isoformat(timespec="seconds")]
        if run_id is not None:
            sql += " AND run_id=?"
            params.append(run_id)
        if agent_name:
            sql += " AND agent_name=? AND created_at>=?"
            params.extend([agent_name, self._day_start()])
        if agent_names:
            names = sorted(agent_names)
            sql += " AND agent_name IN (" + ",".join("?" for _ in names) + ")"
            params.extend(names)
        if since_iso:
            sql += " AND created_at>=?"
            params.append(since_iso)
        return int(self.conn.execute(sql, params).fetchone()["n"] or 0)

    def _quality_settings(self) -> dict:
        value = self.cfg.quality_oversight_cfg.get("budget", {})
        return value if isinstance(value, dict) else {}

    def _quality_agent_names(self) -> frozenset[str]:
        configured = self.cfg.quality_oversight_cfg.get("agent_names") or []
        names = {str(value) for value in configured if str(value)}
        return frozenset(names or QUALITY_AGENT_NAMES)

    def _quality_budget_decision(self, *, agent_name: str, estimated: float,
                                 prompt_tokens: int, max_completion_tokens: int,
                                 run_id: int | None,
                                 global_daily_cap: float,
                                 global_monthly_cap: float) -> str | None:
        """Return a quality-namespace denial reason, or None when allowed.

        Quality review is deliberately subordinate to production research. Its
        effective cap can never consume the reserve configured for primary
        agents, even when the standalone quality cap is set too high.
        """
        names = self._quality_agent_names()
        if agent_name not in names:
            return None
        settings = self._quality_settings()
        if not settings.get("enabled", True):
            return "quality_budget_disabled"

        prompt_cap = int(settings.get("max_prompt_tokens_per_call", 14000))
        completion_cap = int(settings.get("max_completion_tokens_per_call", 1800))
        if prompt_tokens > prompt_cap:
            return "quality_prompt_token_limit"
        if max_completion_tokens > completion_cap:
            return "quality_completion_token_limit"

        # Per-agent call limits are configured as calendar-day controls. The
        # money ceiling is rolling; do not silently make an old burst block a
        # fresh agent call for a second day.
        day_start = self._calendar_day_start()
        week_start = (datetime.now() - timedelta(days=7)).isoformat(timespec="seconds")
        month_start = self._month_start()
        daily_calls = (
            agent_storage.agents_call_count_since(self.conn, names, day_start)
            + self._active_count(agent_names=names, since_iso=day_start)
        )
        weekly_calls = (
            agent_storage.agents_call_count_since(self.conn, names, week_start)
            + self._active_count(agent_names=names, since_iso=week_start)
        )
        run_calls = (
            agent_storage.routine_call_count(self.conn, run_id)
            + self._active_count(run_id=run_id)
        ) if run_id is not None else 0
        if daily_calls >= int(settings.get("max_calls_per_day", 8)):
            return "quality_daily_call_limit"
        if weekly_calls >= int(settings.get("max_calls_per_week", 24)):
            return "quality_weekly_call_limit"
        if run_id is not None and run_calls >= int(settings.get("max_calls_per_run", 2)):
            return "quality_run_call_limit"

        quality_daily = (
            agent_storage.agents_usage_since(self.conn, names, day_start)
            + self._active_total(day_start, agent_names=names)
        )
        quality_weekly = (
            agent_storage.agents_usage_since(self.conn, names, week_start)
            + self._active_total(week_start, agent_names=names)
        )
        quality_monthly = (
            agent_storage.agents_usage_since(self.conn, names, month_start)
            + self._active_total(month_start, agent_names=names)
        )
        primary_reserve = min(max(float(settings.get("primary_budget_reserve_pct", 80.0)), 0.0), 100.0)
        quality_share = 1.0 - primary_reserve / 100.0
        daily_cap = min(
            float(settings.get("daily_budget_usd", 0.30)),
            max(global_daily_cap * quality_share, 0.0),
        )
        monthly_cap = min(
            float(settings.get("monthly_budget_usd", 5.0)),
            max(global_monthly_cap * quality_share, 0.0),
        )
        weekly_cap = float(settings.get("weekly_budget_usd", 1.25))
        if quality_daily + estimated > daily_cap:
            return "quality_daily_budget_exceeded"
        if quality_weekly + estimated > weekly_cap:
            return "quality_weekly_budget_exceeded"
        if quality_monthly + estimated > monthly_cap:
            return "quality_monthly_budget_exceeded"
        return None

    def _decision(self, *, model: str, model_role: str, agent_name: str,
                  prompt_tokens: int, max_completion_tokens: int,
                  run_id: int | None, job_name: str | None = None,
                  additional_cost_usd: float = 0.0) -> BudgetDecision:
        window_start = self._window_start()
        daily_actual = self._actual_total(window_start)
        monthly_actual = agent_storage.monthly_usage_total(self.conn)
        daily = daily_actual + self._active_total(window_start)
        monthly = monthly_actual + self._active_total(self._month_start())
        estimated = estimate_cost(self.cfg, model, prompt_tokens, max_completion_tokens)
        estimated *= max(float(self.settings.get("reservation_safety_multiplier", 1.25)), 1.0)
        estimated += max(float(additional_cost_usd), 0.0)

        if model_role == "review" and not bool(
                self.cfg.llm_router_cfg.get("independent_review", {}).get("enabled", True)):
            return BudgetDecision(False, "review_disabled", estimated, daily, monthly)
        if price_estimate(self.cfg, model) is None:
            return BudgetDecision(False, "unknown_model_pricing", estimated, daily, monthly)
        if not self.settings.get("enabled", True):
            return BudgetDecision(True, "budget_disabled", estimated, daily, monthly)

        prompt_cap = int(self.settings.get("max_prompt_tokens_per_call", 30000))
        if prompt_tokens > prompt_cap:
            return BudgetDecision(False, "prompt_token_limit", estimated, daily, monthly)

        routine_cap = int(self.settings.get("max_calls_per_routine", 10))
        completed_calls = agent_storage.routine_call_count(self.conn, run_id)
        if run_id is not None and completed_calls + self._active_count(run_id=run_id) >= routine_cap:
            return BudgetDecision(False, "routine_call_limit", estimated, daily, monthly)

        agent_limit = int(self.cfg.agent_system_cfg.get("daily_agent_limits", {}).get(
            agent_name, 0
        ) or 0)
        agent_day_start = self._calendar_day_start()
        completed_agent_calls = agent_storage.agents_call_count_since(
            self.conn, [agent_name], agent_day_start
        )
        if agent_limit and completed_agent_calls + self._active_count(
                agent_name=agent_name, since_iso=agent_day_start
        ) >= agent_limit:
            return BudgetDecision(False, "agent_daily_call_limit", estimated, daily, monthly)

        weekly_caps = self.cfg.agent_system_cfg.get("weekly_agent_budget_usd", {})
        weekly_cap = float(weekly_caps.get(agent_name, 0.0) or 0.0)
        if weekly_cap:
            since = (datetime.now() - timedelta(days=7)).isoformat(timespec="seconds")
            weekly = (agent_storage.agent_usage_since(self.conn, agent_name, since)
                      + self._active_total(since, agent_name=agent_name))
            if weekly + estimated > weekly_cap:
                return BudgetDecision(False, "agent_weekly_budget_exceeded", estimated, daily, monthly)

        # Keep `daily_budget_usd` as a backwards-compatible hard cap for
        # deployments/tests that tune it at runtime; rolling is the default
        # temporal semantics, never a way to widen a lower legacy cap.
        rolling_cap = float(self.settings.get(
            "rolling_budget_usd", self.settings.get("daily_budget_usd", 0.50)
        ))
        daily_cap = min(rolling_cap, float(self.settings.get("daily_budget_usd", rolling_cap)))
        monthly_cap = float(self.settings.get("monthly_budget_usd", 15.0))
        quality_reason = self._quality_budget_decision(
            agent_name=agent_name, estimated=estimated,
            prompt_tokens=prompt_tokens,
            max_completion_tokens=max_completion_tokens,
            run_id=run_id, global_daily_cap=daily_cap,
            global_monthly_cap=monthly_cap,
        )
        if quality_reason:
            return BudgetDecision(False, quality_reason, estimated, daily, monthly)

        if model_role == "review":
            review_daily = (self._actual_total(window_start, model_role="review")
                            + self._active_total(window_start, model_role="review"))
            review_monthly = (agent_storage.monthly_usage_total_for_role(self.conn, "review")
                              + self._active_total(self._month_start(), model_role="review"))
            review_daily_cap = float(self.settings.get("review_daily_budget_usd", 0.25))
            review_monthly_cap = float(self.settings.get("review_monthly_budget_usd", 5.0))
            if review_daily + estimated > review_daily_cap:
                return BudgetDecision(False, "review_daily_budget_exceeded", estimated,
                                      daily, monthly)
            if review_monthly + estimated > review_monthly_cap:
                return BudgetDecision(False, "review_monthly_budget_exceeded", estimated,
                                      daily, monthly)

        if daily + estimated > daily_cap:
            return BudgetDecision(False, "daily_budget_exceeded", estimated, daily, monthly)
        if monthly + estimated > monthly_cap:
            return BudgetDecision(False, "monthly_budget_exceeded", estimated, daily, monthly)

        bucket_caps = self.settings.get("bucket_budgets_usd", {}) or {}
        bucket = workload_bucket(job_name, agent_name)
        bucket_cap = float(bucket_caps.get(bucket, 0.0) or 0.0)
        if bucket_cap:
            bucket_start = self._bucket_window_start()
            bucket_spend = (
                self._actual_total(bucket_start, bucket=bucket)
                + self._active_total(bucket_start, bucket=bucket)
            )
            if bucket_spend + estimated > bucket_cap:
                return BudgetDecision(False, f"{bucket}_budget_exceeded", estimated, daily, monthly)
        return BudgetDecision(True, "ok", estimated, daily, monthly)

    def can_spend(self, *, model: str, model_role: str, agent_name: str,
                  prompt_tokens: int, max_completion_tokens: int,
                  run_id: int | None, job_name: str | None = None) -> BudgetDecision:
        """Read-only preview. API callers must use `reserve_spend`."""
        return self._decision(
            model=model, model_role=model_role, agent_name=agent_name,
            prompt_tokens=prompt_tokens, max_completion_tokens=max_completion_tokens,
            run_id=run_id, job_name=job_name,
        )

    def reserve_spend(self, *, model: str, model_role: str, agent_name: str,
                      prompt_tokens: int, max_completion_tokens: int,
                      run_id: int | None, job_name: str | None,
                      additional_cost_usd: float = 0.0) -> BudgetDecision:
        if self.conn.in_transaction:
            return BudgetDecision(False, "budget_reservation_failed", 0.0, 0.0, 0.0)
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            now = datetime.now()
            now_iso = now.isoformat(timespec="seconds")
            self.conn.execute(
                """UPDATE llm_budget_reservations
                   SET status='expired', released_at=?
                   WHERE status='active' AND expires_at<=?""",
                (now_iso, now_iso),
            )
            decision = self._decision(
                model=model, model_role=model_role, agent_name=agent_name,
                prompt_tokens=prompt_tokens, max_completion_tokens=max_completion_tokens,
                run_id=run_id, job_name=job_name, additional_cost_usd=additional_cost_usd,
            )
            if not decision.allowed or decision.reason == "budget_disabled":
                self.conn.commit()
                return decision
            ttl_minutes = max(float(self.settings.get("reservation_ttl_minutes", 30)), 1.0)
            cur = self.conn.execute(
                """INSERT INTO llm_budget_reservations
                   (created_at, expires_at, run_id, job_name, agent_name, model,
                    model_role, estimated_cost_usd, status)
                   VALUES (?,?,?,?,?,?,?,?,'active')""",
                (now_iso, (now + timedelta(minutes=ttl_minutes)).isoformat(timespec="seconds"),
                 run_id, job_name, agent_name, model, model_role,
                 decision.estimated_max_cost_usd),
            )
            reservation_id = int(cur.lastrowid)
            self.conn.commit()
            return BudgetDecision(
                True, decision.reason, decision.estimated_max_cost_usd,
                decision.daily_spent_usd, decision.monthly_spent_usd, reservation_id
            )
        except sqlite3.Error:
            if self.conn.in_transaction:
                self.conn.rollback()
            return BudgetDecision(False, "budget_reservation_failed", 0.0, 0.0, 0.0)

    def release_reservation(self, reservation_id: int | None,
                            status: str = "released") -> None:
        if reservation_id is None:
            return
        self.conn.execute(
            """UPDATE llm_budget_reservations
               SET status=?, released_at=? WHERE id=? AND status='active'""",
            (status, datetime.now().isoformat(timespec="seconds"), reservation_id),
        )
        self.conn.commit()

    def summary(self) -> dict[str, float | bool]:
        window_start = self._window_start()
        daily = self._actual_total(window_start)
        monthly = agent_storage.monthly_usage_total(self.conn)
        reserved_daily = self._active_total(window_start)
        reserved_monthly = self._active_total(self._month_start())
        rolling_cap = float(self.settings.get(
            "rolling_budget_usd", self.settings.get("daily_budget_usd", 0.50)
        ))
        daily_cap = min(rolling_cap, float(self.settings.get("daily_budget_usd", rolling_cap)))
        monthly_cap = float(self.settings.get("monthly_budget_usd", 15.0))
        return {
            "enabled": bool(self.settings.get("enabled", True)),
            "rolling_window_hours": max(float(self.settings.get("rolling_window_hours", 24)), 1.0),
            "daily_spent_usd": daily,
            "daily_reserved_usd": reserved_daily,
            "daily_budget_usd": daily_cap,
            "daily_remaining_usd": max(daily_cap - daily - reserved_daily, 0.0),
            "monthly_spent_usd": monthly,
            "monthly_reserved_usd": reserved_monthly,
            "monthly_budget_usd": monthly_cap,
            "monthly_remaining_usd": max(monthly_cap - monthly - reserved_monthly, 0.0),
            "daily_warning": daily + reserved_daily >= float(
                self.settings.get("warning_daily_usd", 0.35)
            ),
            "monthly_warning": monthly + reserved_monthly >= float(
                self.settings.get("warning_monthly_usd", 12.0)
            ),
        }
