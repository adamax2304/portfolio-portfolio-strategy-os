"""Read-only operational status and a Telegram summary using the CORE outbox."""
from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from services import core_budget

NY = ZoneInfo("America/New_York")


def _row(conn, sql, params=()):
    row = conn.execute(sql, params).fetchone()
    return dict(row) if row else {}


def _timestamp(value):
    if not value:
        return None
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=core_budget.LOCAL)


def _age_minutes(value, now):
    try:
        stamp = _timestamp(value)
    except ValueError:
        return None
    age = (now - stamp).total_seconds() / 60 if stamp else None
    return round(age, 1) if age is not None and age >= 0 else None


def _nightly_ebd_due(schedule, now):
    nightly = schedule.get("nightly_full") or {}
    if not nightly.get("enabled", True):
        return None
    local = now.astimezone(ZoneInfo(schedule.get("timezone") or NY.key))
    try:
        hour = time.fromisoformat(str(nightly.get("time") or "19:10"))
    except ValueError:
        hour = time(19, 10)
    # Match the registered weekday cron, allowing time to complete the scan.
    cutoff = local - timedelta(minutes=45)
    day = cutoff.date()
    due = datetime.combine(day, hour, local.tzinfo)
    while day.weekday() >= 5 or due > cutoff:
        day -= timedelta(days=1)
        due = datetime.combine(day, hour, local.tzinfo)
    return due


def _opportunity_review_gaps(conn, run_id):
    if run_id is None:
        return []
    rows = conn.execute("""
        SELECT a.ticker, a.agent_name, a.status FROM agent_runs a
        INNER JOIN (
            SELECT MAX(id) AS id FROM agent_runs WHERE run_id=? AND mode='opportunity'
              AND ticker IS NOT NULL AND agent_name IN (
                'research_agent', 'opportunity_catalyst_valuation', 'opportunity_timing'
              ) GROUP BY ticker, agent_name
        ) latest ON a.id=latest.id
        WHERE a.status NOT IN ('ok', 'cached') ORDER BY a.ticker, a.agent_name
    """, (run_id,))
    return [dict(row) for row in rows]


def snapshot(cfg, conn, *, now=None):
    now = now or datetime.now(timezone.utc)
    month = core_budget.month_of(now)
    runtime = _row(conn, "SELECT pid, status, heartbeat_at FROM scheduler_runtime_builds "
                        "WHERE process_role='scheduler' ORDER BY id DESC LIMIT 1")
    runtime["age_minutes"] = _age_minutes(runtime.get("heartbeat_at"), now)
    runtime["fresh"] = (runtime.get("status") == "RUNNING"
                        and runtime["age_minutes"] is not None and runtime["age_minutes"] < 15)
    core = _row(conn, "SELECT job_name,status,finished_at,details_json FROM core_intelligence_runs "
                     "WHERE job_name IN ('core_ig_qs_intraday','core_ig_qs_shadow') "
                     "AND finished_at IS NOT NULL ORDER BY id DESC LIMIT 1")
    details = json.loads(core.pop("details_json", "{}"))
    core["prices_seen"] = sum(bool(row.get("available")) for row in
                              details.get("price_coverage", {}).values())
    core["candidates"] = len(details.get("accumulation_candidates") or [])
    core["budget_confirmed"] = bool(conn.execute(
        "SELECT 1 FROM core_budget_months WHERE month=?", (month,)).fetchone())
    try:
        core["account_cash_fresh"] = bool(core_budget.cash_snapshot(conn, now=now))
    except ValueError:
        core["account_cash_fresh"] = False
    core["target_count"] = len(cfg.strategy.get("core_ig_qs", {}).get("targets", {}))
    ebd = _row(conn, "SELECT stage,status,completed_at,input_count,agent_calls,telegram_sends "
                    "FROM emerging_discovery_runs WHERE dry_run=0 AND stage='full' "
                    "ORDER BY id DESC LIMIT 1")
    enabled = cfg.emerging_discovery_cfg.get("enabled", False)
    due = _nightly_ebd_due(cfg.emerging_discovery_cfg.get("schedules") or {}, now) if enabled else None
    completed = _timestamp(ebd.get("completed_at"))
    ebd["due_at"] = due.isoformat(timespec="seconds") if due else None
    ebd["overdue"] = bool(due and (not completed or completed < due))
    triage = _row(conn, "SELECT status,completed_at,input_count FROM emerging_discovery_runs "
                       "WHERE dry_run=0 AND stage='triage' ORDER BY id DESC LIMIT 1")
    opp = _row(conn, "SELECT id,job_name,status,finished_at,candidates_count,signals_sent_count "
                    "FROM routine_runs WHERE job_name IN ('pre_market','opportunity_recheck','post_close') "
                    "AND finished_at IS NOT NULL ORDER BY id DESC LIMIT 1")
    opp["review_gaps"] = _opportunity_review_gaps(conn, opp.get("id"))
    cutoff = (now.astimezone(core_budget.LOCAL).replace(tzinfo=None)
              - timedelta(minutes=float(cfg.event_monitor_cfg.get("deferred_event_max_age_minutes", 45))))
    # The event inbox uses local wall-clock timestamps and only retries recent events.
    deferred = _row(conn, """WITH latest AS (
            SELECT MAX(id) AS id FROM event_trigger_runs WHERE event_id IS NOT NULL GROUP BY event_id
        ) SELECT COUNT(*) AS latest_deferred,
        COALESCE(SUM(e.created_at >= ? AND e.gate_status='eligible'),0) AS within_retry_window
        FROM latest JOIN event_trigger_runs r ON latest.id=r.id
        JOIN market_events e ON e.id=r.event_id WHERE r.status='deferred'
        """, (cutoff.isoformat(timespec="seconds"),))
    from services import eit_reporting, quality_health
    eit = eit_reporting.health(cfg, conn, now=now)
    quality = quality_health.snapshot(cfg, conn)
    sec = _row(conn, "SELECT checked_at,status,error,metadata_json FROM source_health "
                    "WHERE source='event_sec_watch'")
    sec["age_minutes"] = _age_minutes(sec.get("checked_at"), now)
    sec["details"] = json.loads(sec.pop("metadata_json", None) or "{}")
    regime = _row(conn, "SELECT created_at,regime FROM global_market_risk_snapshots "
                       "ORDER BY id DESC LIMIT 1")
    regime["age_minutes"] = _age_minutes(regime.get("created_at"), now)
    guardian = _row(conn, "SELECT last_success_at,last_failure_at,telegram_sends "
                         "FROM scheduler_job_health WHERE job_name='portfolio_guardian_daily'")
    return {
        "as_of": now.isoformat(timespec="seconds"),
        "scheduler": runtime,
        "database_disk_free_gib": round(shutil.disk_usage(Path(cfg.db_path).resolve().parent).free / 2**30, 2),
        "core": core, "ebd": ebd, "ebd_triage": triage,
        "opportunity": opp, "deferred_events": deferred,
        "eit": {"pipeline": eit["pipeline"], "pilot": eit["paper_pilot"],
                "latest_runs": eit["latest_runs"], "data_quality": eit["risk"]["data_quality"]},
        "sec": sec, "risk": regime, "guardian": guardian,
        "quality": {"ebd": eit["quality_auditor"]["operational_status"],
                    "pending": quality["pending_cases"]},
        "archive": {name: item.get("status") for name, item in
                    cfg.strategy.get("mode_lifecycle", {}).items()},
    }


def read_snapshot(cfg):
    path = Path(cfg.db_path).resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        return snapshot(cfg, conn)


def render(state):
    def when(value):
        try:
            stamp = _timestamp(value)
        except ValueError:
            stamp = None
        return stamp.astimezone(core_budget.LOCAL).strftime("%d.%m %H:%M") if stamp else "нет записи"

    runtime, core = state["scheduler"], state["core"]
    ebd, opp = state["ebd"], state["opportunity"]
    triage = state.get("ebd_triage") or {}
    eit, quality = state["eit"], state["quality"]
    pipeline, risk = eit["pipeline"], state["risk"]
    calendars = eit["pilot"]["event_calendar_fresh_by_candidate"]
    review_gaps = opp.get("review_gaps") or []
    gap_label = {"budget_exceeded": "лимит", "review_unavailable": "нет независимой проверки",
                 "model_disagreement": "модели разошлись", "timeout": "тайм-аут"}
    review_summary = ", ".join(dict.fromkeys(
        f"{gap['ticker']} ({gap_label.get(gap['status'], gap['status'])})"
        for gap in review_gaps[:6]
    ))
    return "\n".join([
        "Portfolio Strategy OS | Рабочая сводка, не сигнал к покупке",
        f"Планировщик {'работает' if runtime['fresh'] else 'требует проверки'} · "
        f"heartbeat {when(runtime.get('heartbeat_at'))} · диск {state['database_disk_free_gib']:.1f} GiB",
        f"CORE {core.get('status', 'нет цикла')} {when(core.get('finished_at'))} · "
        f"цены {core['prices_seen']}/{core['target_count']} · предложений {core['candidates']} · "
        f"бюджет {'подтверждён' if core['budget_confirmed'] else 'нужно подтвердить через /core_budget'}"
        f" · остаток {'актуален' if core['account_cash_fresh'] else 'нет свежего подтверждения'}",
        f"EBD последний полный цикл: {ebd.get('status', 'нет цикла')} {when(ebd.get('completed_at'))} · "
        f"изучено входов {ebd.get('input_count', 0)} · отправок {ebd.get('telegram_sends', 0)}"
        + (" · новый полный цикл просрочен" if ebd.get("overdue") else ""),
        f"EBD последний быстрый отбор: {triage.get('status', 'нет цикла')} "
        f"{when(triage.get('completed_at'))} · входов {triage.get('input_count', 0)}",
        f"Opportunity {opp.get('status', 'нет цикла')} {when(opp.get('finished_at'))} · "
        f"кандидатов {opp.get('candidates_count', 0)} · отправок {opp.get('signals_sent_count', 0)} · "
        f"событий в окне повтора {state['deferred_events']['within_retry_window']}",
        *([f"Opportunity: незавершённые проверки: {review_summary}"] if review_summary else []),
        f"EIT {'paper' if eit['pilot']['active'] else 'paper не активен'} · "
        f"pending {pipeline['validation_pending']} · armed {pipeline['armed']} · "
        f"открыто {pipeline['shadow_open']} · свежий календарь {sum(calendars.values())}/{len(calendars)}",
        f"Риск {risk.get('regime', 'нет данных')} {when(risk.get('created_at'))} · "
        f"Guardian {when(state['guardian'].get('last_success_at'))}",
        f"SEC {state['sec'].get('status', 'ещё не проверен')} {when(state['sec'].get('checked_at'))} · "
        f"аудит EBD {quality['ebd']} · открытых кейсов {quality['pending'].get('EMERGING', 0)}",
    ])


def send_daily(cfg):
    from services import core_intelligence, db, event_monitor

    now = datetime.now(timezone.utc)
    if not cfg.is_telegram_ready() or not event_monitor.is_trading_day(now.astimezone(NY)):
        return {"status": "SKIPPED", "sent": 0}
    message = render(read_snapshot(cfg))
    identity = "PORTFOLIO_OPS:" + now.astimezone(NY).date().isoformat()
    with closing(db.connect(cfg.db_path)) as conn:
        core_intelligence.ensure_schema(conn)
        core_intelligence.write(conn, lambda c: c.execute(
            "INSERT OR IGNORE INTO core_intelligence_notifications "
            "(delivery_id,ticker,created_at,state_signature,status,message) VALUES(?,?,?,?,?,?)",
            (identity, "__OPS__", core_budget.stamp(now), identity, "PENDING", message),
        ))
        return core_intelligence.notify_changes(cfg, conn, {}, now=now)


def main():
    import argparse
    import sys
    from app.config import Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    data = read_snapshot(Config())
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else render(data))


if __name__ == "__main__":
    main()
