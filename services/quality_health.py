"""Budget, backlog and runtime health for advisory quality oversight."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from services import agent_storage, db
from services.llm_budget import QUALITY_AGENT_NAMES


def _start_of_day() -> str:
    return datetime.combine(date.today(), datetime.min.time()).isoformat()


def _start_of_month() -> str:
    return datetime.combine(date.today().replace(day=1), datetime.min.time()).isoformat()


def _reserved(conn, since: str, names: set[str] | frozenset[str]) -> tuple[float, int]:
    placeholders = ",".join("?" for _ in names)
    params: list[Any] = [datetime.now().isoformat(timespec="seconds"), since, *sorted(names)]
    row = conn.execute(
        f"""SELECT COALESCE(SUM(estimated_cost_usd),0) AS cost,COUNT(*) AS calls
              FROM llm_budget_reservations
             WHERE status='active' AND expires_at>? AND created_at>=?
               AND agent_name IN ({placeholders})""", params,
    ).fetchone()
    return float(row["cost"] or 0.0), int(row["calls"] or 0)


def quality_budget_status(cfg, conn) -> dict[str, Any]:
    settings = cfg.quality_oversight_cfg.get("budget", {}) or {}
    names = frozenset(cfg.quality_oversight_cfg.get("agent_names") or QUALITY_AGENT_NAMES)
    day = _start_of_day()
    week = (datetime.now() - timedelta(days=7)).isoformat(timespec="seconds")
    month = _start_of_month()
    day_reserved, day_reserved_calls = _reserved(conn, day, names)
    week_reserved, week_reserved_calls = _reserved(conn, week, names)
    month_reserved, _ = _reserved(conn, month, names)
    global_budget = cfg.llm_budget_cfg
    reserve_pct = min(max(float(settings.get("primary_budget_reserve_pct", 80)), 0), 100)
    quality_share = 1.0 - reserve_pct / 100.0
    caps = {
        "daily": min(float(settings.get("daily_budget_usd", 0.30)),
                     float(global_budget.get("daily_budget_usd", 0.0)) * quality_share),
        "weekly": float(settings.get("weekly_budget_usd", 1.25)),
        "monthly": min(float(settings.get("monthly_budget_usd", 5.0)),
                       float(global_budget.get("monthly_budget_usd", 0.0)) * quality_share),
    }
    usage = {
        "daily": agent_storage.agents_usage_since(conn, names, day) + day_reserved,
        "weekly": agent_storage.agents_usage_since(conn, names, week) + week_reserved,
        "monthly": agent_storage.agents_usage_since(conn, names, month) + month_reserved,
    }
    calls = {
        "daily": agent_storage.agents_call_count_since(conn, names, day) + day_reserved_calls,
        "weekly": agent_storage.agents_call_count_since(conn, names, week) + week_reserved_calls,
    }
    ratios = [usage[key] / caps[key] if caps[key] > 0 else 1.0 for key in caps]
    calls["daily_limit"] = int(settings.get("max_calls_per_day", 8))
    calls["weekly_limit"] = int(settings.get("max_calls_per_week", 24))
    ratios.extend([
        calls["daily"] / calls["daily_limit"] if calls["daily_limit"] else 1.0,
        calls["weekly"] / calls["weekly_limit"] if calls["weekly_limit"] else 1.0,
    ])
    used_pct = max(ratios or [0.0]) * 100.0
    warning = float(settings.get("warning_pct", 70))
    conservation = float(settings.get("conservation_pct", 85))
    hard = float(settings.get("hard_stop_pct", 100))
    state = (
        "EXHAUSTED" if used_pct >= hard else
        "CONSERVATION" if used_pct >= conservation else
        "WARNING" if used_pct >= warning else "NORMAL"
    )
    return {
        "state": state, "used_pct": round(used_pct, 2),
        "usage_usd": {k: round(v, 6) for k, v in usage.items()},
        "caps_usd": caps, "calls": calls,
        "primary_budget_reserve_pct": reserve_pct,
        "agent_names": sorted(names),
    }


def snapshot(cfg, conn) -> dict[str, Any]:
    from services import quality_queue
    pending = {}
    oldest = {}
    for mode in ("OPPORTUNITY", "EMERGING", "MOMENTUM", "SWING", "CORE"):
        pending[mode] = db.quality_pending_case_count(conn, mode)
        row = conn.execute(
            """SELECT MIN(created_at) AS oldest FROM quality_evaluation_cases
                WHERE status='PENDING' AND mode=?""", (mode,),
        ).fetchone()
        oldest[mode] = row["oldest"] if row else None
    jobs = [dict(row) for row in conn.execute(
        """SELECT * FROM scheduler_job_health
             WHERE job_name LIKE 'quality_%' ORDER BY job_name"""
    ).fetchall()]
    latest_reports = {}
    for mode in pending:
        row = conn.execute(
            """SELECT report_id,created_at,status,severity,case_count
                 FROM quality_mode_reports WHERE mode=?
                 ORDER BY created_at DESC LIMIT 1""", (mode,),
        ).fetchone()
        latest_reports[mode] = dict(row) if row else None
    return {
        "enabled": bool(cfg.quality_oversight_cfg.get("enabled", False)),
        "shadow_mode": bool(cfg.quality_oversight_cfg.get("shadow_mode", True)),
        "budget": quality_budget_status(cfg, conn),
        "pending_cases": pending, "oldest_pending": oldest,
        "emerging_rationalized_queue": quality_queue.metrics(conn),
        "latest_reports": latest_reports, "scheduler_jobs": jobs,
        "open_integrity_alerts": int(conn.execute(
            "SELECT COUNT(*) AS n FROM quality_integrity_alerts WHERE status='OPEN'"
        ).fetchone()["n"] or 0),
        "open_proposals": len(db.improvement_proposals(conn, status="NEW", limit=1000)),
        "automatic_trades": 0,
    }
