"""Daily scheduler (ТЗ §19).

Runs the rule-based digest once a day. Uses a blocking scheduler so it can run
as its own long-lived process / service, independent of the interactive bot.
Graceful: a failure in one run is logged, never crashes the loop (ТЗ §11
on_all_sources_fail — don't block the whole run).

Two delivery modes, config-driven (trade_signals.enabled, data/strategy.yaml):
  - signals-only (default): the daily/weekly/monthly digest still COMPUTES and
    PERSISTS (needed for reports/daily/*.json + weekly/monthly aggregation),
    but is NOT pushed to Telegram — only services/routine.py's pre_market and
    mid_session jobs push, and only the 0-3 actionable signals that clear the
    bar (§ trade_signals). This is "background trader-analyst" mode.
  - full-digest (trade_signals.enabled: false): the original behavior — the
    daily job pushes the complete digest to Telegram, no routine jobs run.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from app.config import Config
from services import daily, db
from services.prices import PriceProvider

log = logging.getLogger("scheduler")
_MARKET_TZ = ZoneInfo("America/New_York")
_GUARDIAN_RUN_LOCK = threading.Lock()
_CORE_RUN_LOCK = threading.Lock()


def _run_with_sqlite_lock_retry(operation, *, job_name: str, attempts: int = 3):
    """Retry only transient SQLite lock failures, never investment failures.

    A scheduled pass used to be lost until the next market window when a
    concurrent writer held SQLite briefly. All affected jobs are idempotent at
    their persistence boundary, so a small bounded retry is safer than
    silently skipping the complete scan.
    """
    last_error: Exception | None = None
    for attempt in range(max(int(attempts), 1)):
        try:
            result = operation()
            if (isinstance(result, dict) and result.get("ok") is False
                    and "locked" in str(result.get("error") or "").lower()):
                raise sqlite3.OperationalError(str(result.get("error")))
            return result
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower():
                raise
            last_error = exc
            if attempt + 1 >= max(int(attempts), 1):
                raise
            delay = (0.5, 1.5, 3.0)[min(attempt, 2)]
            log.warning(
                "%s hit a transient SQLite lock; retrying in %.1fs (%d/%d)",
                job_name, delay, attempt + 2, max(int(attempts), 1),
            )
            time.sleep(delay)
    if last_error is not None:
        raise last_error


def _heartbeat_scheduler_runtime(cfg: Config) -> None:
    """Keep scheduler liveness independent of market-hour jobs.

    A process can remain alive while APScheduler no longer executes jobs. A
    cheap heartbeat every five minutes lets the external watchdog distinguish
    that state from an intentionally quiet weekend.
    """
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        db.heartbeat_runtime_build(conn, "scheduler")
        _check_emerging_quality_heartbeat(cfg, conn)
    finally:
        conn.close()


def _check_emerging_quality_heartbeat(cfg: Config, conn) -> None:
    """Alert only after a scheduled EBD audit window has actually passed."""
    from services import quality_queue

    settings = (cfg.quality_oversight_cfg.get("schedules", {}) or {}).get("emerging", {})
    if not cfg.quality_oversight_cfg.get("enabled") or not settings.get("enabled"):
        return
    quality = quality_queue.health(cfg, conn)
    queue = quality["queue"]
    throughput = quality["throughput"]
    concern = None
    if quality["operational_status"] == "AUDITOR_STALLED":
        concern = "AUDITOR_STALLED"
    elif throughput["backlog_growth_streak_days"] >= 3:
        concern = "BACKLOG_GROWING"
    elif queue["review_blocked"] > int(db.get_setting(
            conn, "quality_emerging_last_blocked_alert_count") or 0):
        concern = "REVIEW_BLOCKED_INCREASED"
    elif (queue["actionable_created_24h"] > queue["completed_24h"]
          and throughput["successful_reports_24h"] >= 2
          and queue["actionable_older_7d"] > 0):
        concern = "THROUGHPUT_BELOW_INTAKE"
    previous = db.get_setting(conn, "quality_emerging_alert_state")
    if concern != previous:
        db.set_setting(conn, "quality_emerging_alert_state", concern or "CLEAR")
        if concern:
            _notify_operational_outage(
                cfg, conn, f"quality_{concern.lower()}",
                f"EBD quality operation: {concern}. Actionable {queue['actionable_review_pending']} "
                f"(raw {queue['pending_total']}), created/completed in 24h "
                f"{queue['actionable_created_24h']}/{queue['completed_24h']}. "
                "EIT real capital remains disabled.",
            )
    db.set_setting(conn, "quality_emerging_last_blocked_alert_count",
                   str(queue["review_blocked"]))
    local = datetime.now(ZoneInfo("America/New_York"))
    hour, minute = _parse_hhmm(str(settings.get("time", "20:50")), 20, 50)
    if local.weekday() >= 5 or local.hour * 60 + local.minute < hour * 60 + minute + 15:
        return
    row = conn.execute(
        """SELECT last_success_at,last_failure_at,last_error,metadata_json FROM scheduler_job_health
           WHERE job_name='quality_emerging_auditor'"""
    ).fetchone()
    today = local.date()
    receipt = conn.execute(
        """SELECT actual_at,status,data_quality,error FROM scheduler_invocation_receipts
           WHERE job_name='quality_emerging_auditor'
             AND invocation_source='APScheduler' ORDER BY id DESC LIMIT 1"""
    ).fetchone()
    if receipt and datetime.fromisoformat(receipt["actual_at"]).astimezone(
            ZoneInfo("America/New_York")).date() == today:
        if receipt["data_quality"] == "BUDGET_BLOCKED":
            _notify_operational_outage(
                cfg, conn, "quality_emerging_budget",
                "EBD quality auditor ran on schedule but review was blocked by "
                "the quality budget. Cases remain pending; EIT real capital is disabled.",
            )
            return
        if receipt["status"] in {"ERROR", "INTERRUPTED"}:
            _notify_operational_outage(
                cfg, conn, "quality_emerging_run_failure",
                "EBD quality auditor ran but failed before completing review. "
                f"Reason: {receipt['error'] or receipt['status']}. "
                "EIT real capital is disabled.",
            )
            return
    success = (datetime.fromisoformat(row["last_success_at"]).astimezone(
        ZoneInfo("America/New_York")).date() if row and row["last_success_at"] else None)
    report = conn.execute(
        "SELECT created_at,status FROM quality_mode_reports WHERE mode='EMERGING' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    report_day = (datetime.fromisoformat(report["created_at"]).astimezone(
        ZoneInfo("America/New_York")).date() if report else None)
    if (success == today and report_day == today
            and report["status"] in {"OK", "DEGRADED", "INSUFFICIENT_DATA"}):
        return
    if success == today and row:
        metadata = json.loads(row["metadata_json"] or "{}")
        if metadata.get("status") == "not_due" and metadata.get("reason") == "no_pending_cases":
            return
    _notify_operational_outage(
        cfg, conn, "quality_emerging_auditor",
        "EBD quality auditor missed today's scheduled run. "
        "Check scheduler_job_health and pending quality cases. "
        "EIT real capital remains disabled.",
    )


def _notify_operational_outage(cfg: Config, conn, category: str, message: str) -> None:
    """Send one technical notice per market day, never a trade recommendation."""
    if not cfg.is_telegram_ready():
        return
    from services import digest
    today = datetime.now(_MARKET_TZ).date().isoformat()
    key = f"operational_outage:{category}:{today}"
    try:
        if db.get_setting(conn, key) == "sent":
            return
        if digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, message):
            db.set_setting(conn, key, "sent")
    except Exception:
        log.exception("failed to deliver %s operational outage notice", category)

def run_daily(cfg: Config, *, send: bool | None = None) -> dict:
    """Full Phase-2 pipeline; degrades to rule-based if news/whale/LLM unavailable.
    `send=None` -> push the full digest unless signals-only mode is on."""
    if send is None:
        send = cfg.is_telegram_ready() and not cfg.is_trade_signals_enabled()
    conn = db.connect(cfg.db_path)
    try:
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        report = daily.run_full(cfg, conn, provider, send=send)
        if not cfg.is_telegram_ready():
            log.warning("Telegram not configured — report computed but not sent.")
        return report
    finally:
        conn.close()


def _run_routine(cfg: Config, job_name: str) -> None:
    from services import routine
    conn = db.connect(cfg.db_path)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    try:
        db.init_db(conn)
        from services import armed_watch
        revalidated = armed_watch.revalidate_activation_contract(conn)
        if revalidated:
            log.warning(
                "moved %d legacy speculative watch(es) to READY_FOR_RECALCULATION",
                revalidated,
            )
        db.upsert_scheduler_job_health(conn, job_name, {"last_started_at": started_at})
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        functions = {
            "pre_market": routine.pre_market,
            "mid_session": routine.mid_session,
            "opportunity_recheck": routine.opportunity_recheck,
            "post_close": routine.post_close,
        }
        fn = functions[job_name]
        result = fn(cfg, conn, provider, send=cfg.is_telegram_ready())
        sources = result.get("source_results") or {}
        intraday = sources.get("intraday") or {}
        if (job_name in {"pre_market", "mid_session", "post_close"}
                and intraday.get("status") in {"empty", "error"}
                and int(intraday.get("snapshots") or 0) == 0):
            _notify_operational_outage(
                cfg, conn, "equity_intraday",
                "⚠️ DATA ALERT · Intraday equity quotes are unavailable. "
                "Signals requiring precise entries are paused until a source "
                "recovers. No automated trades.",
            )
        discovery = sources.get("business_change") or {}
        changed = sources.get("changed_tickers") or {}
        failed = bool(result.get("error"))
        finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        db.upsert_scheduler_job_health(conn, job_name, {
            "last_started_at": started_at,
            "last_success_at": None if failed else finished_at,
            "last_failure_at": finished_at if failed else None,
            "last_error": result.get("error"),
            "tickers_scanned": discovery.get("scanned") or changed.get("active_unique") or 0,
            "candidates_found": len(result.get("candidates") or []),
            "documents_processed": (
                int((sources.get("business_sec_discovery") or {}).get("documents") or 0)
                + int((sources.get("official_company_documents") or {}).get("documents") or 0)
            ),
            "agent_calls": (result.get("ai_status") or {}).get("agent_calls", 0),
            "telegram_sends": len(result.get("sent") or []),
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            "metadata": {
                "source_results": sources,
                "web_research_calls": (result.get("ai_status") or {}).get("web_research_calls", 0),
                "web_pages_reviewed": (result.get("ai_status") or {}).get("web_pages_reviewed", 0),
                "web_evidence_added": (result.get("ai_status") or {}).get("web_evidence_added", 0),
            },
        })
        db.heartbeat_runtime_build(conn, "scheduler", at=finished_at)
        if failed:
            raise RuntimeError(str(result.get("error")))
        log.info("%s: %d candidate(s), %d sent, ai_used=%s", job_name,
                 len(result["candidates"]), len(result["sent"]), result["ai_used"])
    finally:
        conn.close()


def _parse_hhmm(s: str, default_hour: int, default_minute: int) -> tuple[int, int]:
    try:
        h, m = s.split(":")
        return int(h), int(m)
    except Exception:
        return default_hour, default_minute


def _send_report(cfg: Config, kind: str) -> None:
    from services import digest, reports
    conn = db.connect(cfg.db_path)
    try:
        if kind == "monthly":
            text = reports.render_monthly(reports.monthly_report(conn, cfg))
        else:
            text = reports.render_weekly(reports.weekly_report(conn, cfg))
            calibration_cfg = cfg.strategy.get("signal_calibration", {})
            if (calibration_cfg.get("enabled", False)
                    and calibration_cfg.get("include_in_weekly_report", True)):
                from services import signal_feedback
                review = signal_feedback.build_threshold_review(cfg, conn, persist=True)
                text += "\n\n" + signal_feedback.render_threshold_review(review)
        if cfg.is_telegram_ready():
            digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, text)
        log.info("%s report sent", kind)
    finally:
        conn.close()


def _safe(cfg: Config, kind: str) -> None:
    try:
        _send_report(cfg, kind)
    except Exception:
        log.exception("%s report failed", kind)


def start(cfg: Config, *, register_runtime: bool = True) -> None:
    conn = db.connect(cfg.db_path)
    runtime = None
    try:
        db.init_db(conn)
        from services import mode_lifecycle
        if (mode_lifecycle.is_archived(cfg, "momentum")
                and mode_lifecycle.is_archived(cfg, "swing")):
            archived = db.archive_speculative_runtime_state(conn)
            log.info("archived Momentum/Swing runtime state: %s", archived)
        from services import armed_watch
        revalidated = armed_watch.revalidate_activation_contract(conn)
        if revalidated:
            log.warning(
                "moved %d legacy speculative watch(es) to READY_FOR_RECALCULATION",
                revalidated,
            )
        if register_runtime:
            from services import runtime_identity
            runtime = runtime_identity.register(cfg, conn, "scheduler")
            log.info(
                "runtime build_id=%s started_at=%s opportunity=%s business_change=%s expectation=%s",
                runtime["build_id"], runtime["started_at"],
                runtime["versions"]["opportunity_discovery"],
                runtime["versions"]["business_change"],
                runtime["versions"]["expectation_change"],
            )
        # This is a new scheduler process.  Any routine left as `running` was
        # interrupted with the prior process and must not block a fresh cycle
        # or retain the shared execution lease for hours.
        recovered = db.reconcile_stale_routine_runs(conn, older_than_hours=0.0)
        released_leases = db.reconcile_routine_execution_leases(conn)
        if recovered:
            log.warning("reconciled %d stale routine run(s) from an interrupted process", recovered)
        if released_leases:
            log.warning("released %d orphaned routine execution lease(s)", released_leases)
    finally:
        conn.close()
    sched = BlockingScheduler(timezone="UTC")
    hour = cfg.digest_hour

    if runtime:
        _heartbeat_scheduler_runtime(cfg)
        sched.add_job(
            lambda: _heartbeat_scheduler_runtime(cfg),
            IntervalTrigger(minutes=5), id="scheduler_heartbeat",
            max_instances=1, coalesce=True, misfire_grace_time=300,
        )

    def _job():
        try:
            run_daily(cfg)
            log.info("daily digest sent")
        except Exception:
            log.exception("daily digest failed (will retry next schedule)")

    # misfire_grace_time (Batch 24 — reliability fix): APScheduler's default
    # is ~1 second when unset. Confirmed live via a real "was missed by
    # 0:00:01.2s" warning in logs/schedule.log that silently skipped an
    # entire day's mid_session run (jumped straight to next Monday) — a
    # brief scheduler busy-moment right at the trigger instant is enough to
    # lose one of these daily/weekly cron jobs entirely, with no ERROR log
    # at all (APScheduler logs a missed fire at WARNING, not visible in
    # routine-status). 300s (5 minutes) matches the convention already
    # used for trade_replay_monitor/spec_consult_replay_monitor below —
    # generous enough that a fire is still meaningful that late in the day,
    # cheap since these jobs run at most a few times daily.
    sched.add_job(_job, "cron", hour=hour, minute=0, id="daily_digest",
                 misfire_grace_time=300, coalesce=True)

    rc = cfg.reports_cfg
    weekly_day = str(rc.get("weekly_day", "fri"))
    monthly_day = int(rc.get("monthly_day", 1))
    sched.add_job(lambda: _safe(cfg, "weekly"), "cron",
                  day_of_week=weekly_day, hour=hour, minute=30, id="weekly_report",
                  misfire_grace_time=300, coalesce=True)
    sched.add_job(lambda: _safe(cfg, "monthly"), "cron",
                  day=monthly_day, hour=hour, minute=45, id="monthly_report",
                  misfire_grace_time=300, coalesce=True)

    signals_mode = cfg.is_trade_signals_enabled()
    log.info("scheduler started — daily %02d:00 (%s), weekly %s %02d:30, monthly day %d %02d:45 (UTC)",
             hour, "signals-only, no full-digest push" if signals_mode else "full digest push",
             weekly_day, hour, monthly_day, hour)

    rj = cfg.routine_jobs_cfg
    if signals_mode and rj.get("enabled", True):
        tz = str(rj.get("timezone", "America/New_York"))
        pm = rj.get("pre_market", {})
        if pm.get("enabled", True):
            h, m = _parse_hhmm(str(pm.get("time", "08:35")), 8, 35)
            sched.add_job(lambda: _safe_routine(cfg, "pre_market"),
                         CronTrigger(hour=h, minute=m, timezone=tz, day_of_week="mon-fri"),
                         id="pre_market", misfire_grace_time=300, coalesce=True)
            log.info("  pre_market %02d:%02d %s (mon-fri)", h, m, tz)
        ms = rj.get("mid_session", {})
        if ms.get("enabled", True) and not mode_lifecycle.is_archived(cfg, "momentum"):
            h, m = _parse_hhmm(str(ms.get("time", "12:30")), 12, 30)
            sched.add_job(lambda: _safe_routine(cfg, "mid_session"),
                         CronTrigger(hour=h, minute=m, timezone=tz, day_of_week="mon-fri"),
                         id="mid_session", misfire_grace_time=300, coalesce=True)
            log.info("  mid_session %02d:%02d %s (mon-fri)", h, m, tz)
        opportunity_recheck = rj.get("opportunity_recheck", {})
        if opportunity_recheck.get("enabled", True):
            h, m = _parse_hhmm(str(opportunity_recheck.get("time", "09:50")), 9, 50)
            sched.add_job(lambda: _safe_routine(cfg, "opportunity_recheck"),
                         CronTrigger(hour=h, minute=m, timezone=tz, day_of_week="mon-fri"),
                         id="opportunity_recheck", misfire_grace_time=300, coalesce=True)
            log.info("  opportunity_recheck %02d:%02d %s (mon-fri)", h, m, tz)
        pc = rj.get("post_close", {})
        if pc.get("enabled", True):
            h, m = _parse_hhmm(str(pc.get("time", "16:15")), 16, 15)
            sched.add_job(lambda: _safe_routine(cfg, "post_close"),
                         CronTrigger(hour=h, minute=m, timezone=tz, day_of_week="mon-fri"),
                         id="post_close", misfire_grace_time=300, coalesce=True)
            log.info("  post_close %02d:%02d %s (mon-fri)", h, m, tz)

        event_cfg = cfg.event_monitor_cfg
        if event_cfg.get("enabled", False):
            event_tz = str(event_cfg.get("timezone", tz))
            hot_news_cfg = event_cfg.get("hot_news", {})
            if hot_news_cfg.get("enabled", True):
                active_start = str(hot_news_cfg.get("active_start", "06:00"))
                active_end = str(hot_news_cfg.get("active_end", "18:00"))
                start_h, _ = _parse_hhmm(active_start, 6, 0)
                end_h, _ = _parse_hhmm(active_end, 18, 0)
                interval = max(int(hot_news_cfg.get("interval_minutes", 5)), 1)
                sched.add_job(
                    lambda: _safe_event_job(cfg, "hot_news"),
                    CronTrigger(hour=f"{start_h}-{end_h}", minute=f"*/{interval}",
                                timezone=event_tz, day_of_week="mon-fri"),
                    id="event_hot_news_watch", max_instances=1, coalesce=True,
                    misfire_grace_time=60,
                )
                log.info("  event_hot_news_watch every %dm %s-%s %s (%s)",
                         interval, active_start, active_end, event_tz,
                         event_cfg.get("rollout_stage", "observe_only"))
            news_cfg = event_cfg.get("news", {})
            if news_cfg.get("enabled", True):
                active_start = str(news_cfg.get("active_start", "07:00"))
                active_end = str(news_cfg.get("active_end", "18:00"))
                start_h, _ = _parse_hhmm(active_start, 7, 0)
                end_h, _ = _parse_hhmm(active_end, 18, 0)
                interval = max(int(news_cfg.get("interval_minutes", 10)), 1)
                sched.add_job(
                    lambda: _safe_event_job(cfg, "news"),
                    CronTrigger(hour=f"{start_h}-{end_h}", minute=f"*/{interval}",
                                timezone=event_tz, day_of_week="mon-fri"),
                    id="event_news_watch", max_instances=1, coalesce=True,
                    misfire_grace_time=60,
                )
                log.info("  event_news_watch every %dm %s-%s %s (%s)",
                         interval, active_start, active_end, event_tz,
                         event_cfg.get("rollout_stage", "observe_only"))
            market_cfg = event_cfg.get("market", {})
            if market_cfg.get("enabled", True):
                active_start = str(market_cfg.get("active_start", "09:35"))
                active_end = str(market_cfg.get("active_end", "15:45"))
                start_h, _ = _parse_hhmm(active_start, 9, 35)
                end_h, _ = _parse_hhmm(active_end, 15, 45)
                interval = max(int(market_cfg.get("interval_minutes", 5)), 1)
                sched.add_job(
                    lambda: _safe_event_job(cfg, "market"),
                    CronTrigger(hour=f"{start_h}-{end_h}", minute=f"*/{interval}",
                                timezone=event_tz, day_of_week="mon-fri"),
                    id="event_market_watch", max_instances=1, coalesce=True,
                    misfire_grace_time=60,
                )
                log.info("  event_market_watch every %dm %s-%s %s (%s)",
                         interval, active_start, active_end, event_tz,
                         event_cfg.get("rollout_stage", "observe_only"))
            sec_cfg = event_cfg.get("sec", {})
            if sec_cfg.get("enabled", True):
                active_start = str(sec_cfg.get("active_start", "06:00"))
                active_end = str(sec_cfg.get("active_end", "20:00"))
                start_h, _ = _parse_hhmm(active_start, 6, 0)
                end_h, _ = _parse_hhmm(active_end, 20, 0)
                interval = max(int(sec_cfg.get("interval_minutes", 10)), 1)
                sched.add_job(
                    lambda: _safe_event_job(cfg, "sec"),
                    CronTrigger(hour=f"{start_h}-{end_h}", minute=f"*/{interval}",
                                timezone=event_tz, day_of_week="mon-fri"),
                    id="event_sec_watch", max_instances=1, coalesce=True,
                    misfire_grace_time=60,
                )
                log.info("  event_sec_watch every %dm %s-%s %s (%s)",
                         interval, active_start, active_end, event_tz,
                         event_cfg.get("rollout_stage", "observe_only"))
            official_cfg = event_cfg.get("official", {})
            if official_cfg.get("enabled", True):
                for index, value in enumerate(official_cfg.get("times", ["07:15", "12:15", "16:15"])):
                    h, m = _parse_hhmm(str(value), 7, 15)
                    sched.add_job(
                        lambda: _safe_event_job(cfg, "official"),
                        CronTrigger(hour=h, minute=m, timezone=event_tz, day_of_week="mon-fri"),
                        id=f"event_official_watch_{index}", max_instances=1, coalesce=True,
                        misfire_grace_time=120,
                    )
                    log.info("  event_official_watch %02d:%02d %s (%s)", h, m, event_tz,
                             event_cfg.get("rollout_stage", "observe_only"))
            overnight_cfg = event_cfg.get("overnight", {})
            if overnight_cfg.get("enabled", True):
                interval = max(int(overnight_cfg.get("interval_minutes", 5)), 1)
                sched.add_job(
                    lambda: _safe_event_job(cfg, "overnight"),
                    CronTrigger(
                        hour="4-9,15-20", minute=f"*/{interval}",
                        timezone=event_tz, day_of_week="mon-fri",
                    ),
                    id="event_overnight_watch", max_instances=1, coalesce=True,
                    misfire_grace_time=90,
                )
                log.info(
                    "  event_overnight_watch every %dm in premarket/after-hours %s",
                    interval, event_tz,
                )
                for index, value in enumerate(
                    overnight_cfg.get("premarket_report_times", ["07:00", "08:15", "09:20"])
                ):
                    h, m = _parse_hhmm(str(value), 8, 15)
                    sched.add_job(
                        lambda: _safe_event_job(cfg, "premarket"),
                        CronTrigger(
                            hour=h, minute=m, timezone=event_tz, day_of_week="mon-fri"
                        ),
                        id=f"event_overnight_report_{index}",
                        max_instances=1, coalesce=True, misfire_grace_time=120,
                    )
                sched.add_job(
                    lambda: _safe_event_job(cfg, "opening"),
                    CronTrigger(
                        hour="9-10", minute=f"*/{interval}",
                        timezone=event_tz, day_of_week="mon-fri",
                    ),
                    id="event_opening_watch", max_instances=1, coalesce=True,
                    misfire_grace_time=60,
                )
                log.info(
                    "  event_opening_watch every %dm 09:30-10:30 %s",
                    interval, event_tz,
                )

    global_risk_cfg = cfg.global_market_risk_cfg
    if global_risk_cfg.get("enabled", False):
        global_tz = str(global_risk_cfg.get("timezone", "Europe/Warsaw"))
        global_schedule = global_risk_cfg.get("schedule", {})
        morning = global_schedule.get("morning", {})
        if morning.get("enabled", True):
            h, m = _parse_hhmm(str(morning.get("time", "08:15")), 8, 15)
            sched.add_job(
                lambda: _safe_global_risk_job(cfg, "morning"),
                CronTrigger(hour=h, minute=m, timezone=global_tz, day_of_week="mon-fri"),
                id="global_risk_morning", max_instances=1, coalesce=True,
                misfire_grace_time=300,
            )
            log.info("  global_risk_morning %02d:%02d %s (exchange-calendar gated)",
                     h, m, global_tz)
        pre_us = global_schedule.get("pre_us", {})
        if pre_us.get("enabled", True):
            h, m = _parse_hhmm(str(pre_us.get("time", "14:45")), 14, 45)
            sched.add_job(
                lambda: _safe_global_risk_job(cfg, "pre_us"),
                CronTrigger(hour=h, minute=m, timezone=global_tz, day_of_week="mon-fri"),
                id="global_risk_pre_us", max_instances=1, coalesce=True,
                misfire_grace_time=300,
            )
            log.info("  global_risk_pre_us %02d:%02d %s (exchange-calendar gated)",
                     h, m, global_tz)
        shock = global_schedule.get("shock_monitor", {})
        if shock.get("enabled", True):
            interval = max(int(shock.get("interval_minutes", 30)), 10)
            start_h, _ = _parse_hhmm(str(shock.get("active_start", "07:00")), 7, 0)
            end_h, _ = _parse_hhmm(str(shock.get("active_end", "22:00")), 22, 0)
            sched.add_job(
                lambda: _safe_global_risk_job(cfg, "shock"),
                CronTrigger(hour=f"{start_h}-{end_h}", minute=f"*/{interval}",
                            timezone=global_tz, day_of_week="mon-fri"),
                id="global_risk_shock_monitor", max_instances=1, coalesce=True,
                misfire_grace_time=120,
            )
            log.info("  global_risk_shock_monitor every %dm %02d:00-%02d:00 %s",
                     interval, start_h, end_h, global_tz)

    from services import agents
    agent_jobs = cfg.agent_system_cfg.get("scheduled_jobs", {})
    agent_tz = str(agent_jobs.get("timezone", rj.get("timezone", "America/New_York")))
    emerging_cfg = cfg.emerging_discovery_cfg
    if emerging_cfg.get("enabled", False):
        emerging_schedule = emerging_cfg.get("schedules", {}) or {}
        emerging_tz = str(emerging_schedule.get("timezone", agent_tz))
        for index, value in enumerate(emerging_schedule.get(
                "triage_times", ["08:35", "12:45", "17:15"])):
            h, m = _parse_hhmm(str(value), 8, 35)
            sched.add_job(
                lambda: _safe_emerging_discovery_job(cfg, "triage"),
                CronTrigger(hour=h, minute=m, timezone=emerging_tz,
                            day_of_week="mon-fri"),
                id=f"emerging_discovery_triage_{index}", max_instances=1,
                coalesce=True, misfire_grace_time=300,
            )
            log.info("  emerging_discovery_triage %02d:%02d %s (research only)",
                     h, m, emerging_tz)
        nightly = emerging_schedule.get("nightly_full", {}) or {}
        if nightly.get("enabled", True):
            h, m = _parse_hhmm(str(nightly.get("time", "19:10")), 19, 10)
            sched.add_job(
                lambda: _safe_emerging_discovery_job(cfg, "full"),
                CronTrigger(hour=h, minute=m, timezone=emerging_tz,
                            day_of_week="mon-fri"),
                id="emerging_discovery_nightly", max_instances=1,
                coalesce=True, misfire_grace_time=900,
            )
            log.info("  emerging_discovery_nightly %02d:%02d %s (research only)",
                     h, m, emerging_tz)
        weekly_theme = emerging_schedule.get("weekly_theme_review", {}) or {}
        if weekly_theme.get("enabled", True):
            h, m = _parse_hhmm(str(weekly_theme.get("time", "10:30")), 10, 30)
            sched.add_job(
                lambda: _safe_emerging_discovery_job(cfg, "theme_review"),
                CronTrigger(hour=h, minute=m, timezone=emerging_tz,
                            day_of_week=str(weekly_theme.get("day", "sat"))),
                id="emerging_discovery_theme_review", max_instances=1,
                coalesce=True, misfire_grace_time=1800,
            )
            log.info("  emerging_discovery_theme_review %s %02d:%02d %s",
                     weekly_theme.get("day", "sat"), h, m, emerging_tz)
        attribution = emerging_schedule.get("attribution", {}) or {}
        if attribution.get("enabled", True):
            h, m = _parse_hhmm(str(attribution.get("time", "11:00")), 11, 0)
            sched.add_job(
                lambda: _safe_emerging_attribution_job(cfg),
                CronTrigger(hour=h, minute=m, timezone=emerging_tz,
                            day_of_week=str(attribution.get("day", "sun"))),
                id="emerging_discovery_attribution", max_instances=1,
                coalesce=True, misfire_grace_time=1800,
            )
            log.info("  emerging_discovery_attribution %s %02d:%02d %s",
                     attribution.get("day", "sun"), h, m, emerging_tz)
    eit_cfg = cfg.emerging_inflection_trading_cfg
    if eit_cfg.get("enabled", False) and (eit_cfg.get("schedules") or {}).get("enabled", False):
        eit_schedule = eit_cfg["schedules"]
        eit_tz = str(eit_schedule.get("timezone", "America/New_York"))
        h, m = _parse_hhmm(str(eit_schedule.get("intake_time", "19:45")), 19, 45)
        sched.add_job(
            lambda: _safe_eit_job(cfg, "intake", invocation_source="APScheduler"),
            CronTrigger(hour=h, minute=m, timezone=eit_tz, day_of_week="mon-fri"),
            id="eit_shadow_intake", max_instances=1, coalesce=True,
            misfire_grace_time=900,
        )
        for name, default in (("premarket", "08:10"), ("postmarket", "16:55")):
            h, m = _parse_hhmm(str(eit_schedule.get(f"{name}_time", default)), 8, 10)
            sched.add_job(
                lambda selected=name: _safe_eit_job(cfg, selected, invocation_source="APScheduler"),
                CronTrigger(hour=h, minute=m, timezone=eit_tz, day_of_week="mon-fri"),
                id=f"eit_shadow_{name}", max_instances=1, coalesce=True,
                misfire_grace_time=600,
            )
        interval = max(5, int(eit_schedule.get("armed_interval_minutes", 15)))
        sched.add_job(
            lambda: _safe_eit_job(cfg, "armed", invocation_source="APScheduler"),
            CronTrigger(hour="9-16", minute=f"*/{interval}", timezone=eit_tz,
                        day_of_week="mon-fri"),
            id="eit_shadow_armed", max_instances=1, coalesce=True,
            misfire_grace_time=120,
        )
        h, m = _parse_hhmm(str(eit_schedule.get("weekly_time", "11:45")), 11, 45)
        sched.add_job(
            lambda: _safe_eit_job(cfg, "weekly", invocation_source="APScheduler"),
            CronTrigger(hour=h, minute=m, timezone=eit_tz,
                        day_of_week=str(eit_schedule.get("weekly_day", "sat"))),
            id="eit_shadow_weekly", max_instances=1, coalesce=True,
            misfire_grace_time=900,
        )
        log.info("  eit_shadow intake/review/armed/weekly enabled in %s (manual execution only)",
                 eit_tz)
    spec_job = agent_jobs.get("speculative_position_monitor", {})
    if (not mode_lifecycle.is_archived(cfg, "momentum")
            and agents.active(cfg, "speculative_position_monitor")
            and spec_job.get("enabled", True)):
        h, m = _parse_hhmm(str(spec_job.get("time", "16:15")), 16, 15)
        sched.add_job(
            lambda: _safe_agent_job(cfg, "speculative_position_monitor"),
            CronTrigger(hour=h, minute=m, timezone=agent_tz, day_of_week="mon-fri"),
            id="speculative_position_monitor",
            misfire_grace_time=300, coalesce=True,
        )
        log.info("  speculative_position_monitor %02d:%02d %s (mon-fri)", h, m, agent_tz)

    risk_cfg = cfg.speculative_risk_monitor_cfg
    if risk_cfg.get("enabled", False):
        interval = max(int(risk_cfg.get("interval_minutes", 5)), 1)
        sched.add_job(
            lambda: _safe_speculative_risk_job(cfg),
            IntervalTrigger(minutes=interval), id="speculative_risk_monitor",
            max_instances=1, coalesce=True, misfire_grace_time=60,
        )
        log.info("  speculative_risk_monitor every %dm (24/7, manual-alert only)", interval)

    replay_cfg = cfg.trade_replay_cfg
    if replay_cfg.get("enabled", False):
        interval = max(int(replay_cfg.get("interval_minutes", 20)), 1)
        sched.add_job(
            lambda: _safe_trade_replay_job(cfg),
            IntervalTrigger(minutes=interval), id="trade_replay_monitor",
            max_instances=1, coalesce=True, misfire_grace_time=300,
        )
        log.info("  trade_replay_monitor every %dm (24/7, read-only, no alerts)", interval)

    spec_consult_replay_cfg = cfg.spec_consult_replay_cfg
    if spec_consult_replay_cfg.get("enabled", False):
        interval = max(int(spec_consult_replay_cfg.get("interval_minutes", 20)), 1)
        sched.add_job(
            lambda: _safe_spec_consult_replay_job(cfg),
            IntervalTrigger(minutes=interval), id="spec_consult_replay_monitor",
            max_instances=1, coalesce=True, misfire_grace_time=300,
        )
        log.info("  spec_consult_replay_monitor every %dm (24/7, read-only, no LLM calls)", interval)

    armed_cfg = cfg.armed_watch_cfg
    if armed_cfg.get("enabled", True):
        armed_tz = str(armed_cfg.get("timezone", rj.get("timezone", "America/New_York")))
        interval = max(int(armed_cfg.get("interval_minutes", 10)), 5)
        sched.add_job(
            lambda: _safe_armed_watch_job(cfg),
            CronTrigger(hour="9-15", minute=f"*/{interval}",
                        timezone=armed_tz, day_of_week="mon-fri"),
            id="armed_watch_monitor", max_instances=1, coalesce=True,
            misfire_grace_time=60,
        )
        log.info("  armed_watch_monitor every %dm during regular-session window %s",
                 interval, armed_tz)

    mexc_offsession_cfg = (cfg.mexc_stock_futures_cfg.get("offsession_spec", {}) or {})
    if armed_cfg.get("enabled", True) and mexc_offsession_cfg.get("enabled", False):
        interval = max(int(mexc_offsession_cfg.get("interval_minutes", 5)), 1)
        sched.add_job(
            lambda: _safe_mexc_offsession_armed_watch_job(cfg),
            IntervalTrigger(minutes=interval), id="mexc_offsession_armed_watch_monitor",
            max_instances=1, coalesce=True, misfire_grace_time=60,
        )
        log.info("  mexc_offsession_armed_watch_monitor every %dm (24/7; exits during US regular session)",
                 interval)

    crypto_watch_cfg = cfg.crypto_armed_watch_cfg
    if crypto_watch_cfg.get("enabled", False):
        interval = max(int(crypto_watch_cfg.get("interval_minutes", 5)), 1)
        sched.add_job(
            lambda: _safe_crypto_armed_watch_job(cfg),
            IntervalTrigger(minutes=interval), id="crypto_armed_watch_monitor",
            max_instances=1, coalesce=True, misfire_grace_time=60,
        )
        log.info("  crypto_armed_watch_monitor every %dm (24/7, manual-alert only)",
                 interval)

    mexc_spec_cfg = cfg.mexc_spec_routine_cfg
    if (not mode_lifecycle.is_archived(cfg, "momentum")
            and mexc_spec_cfg.get("enabled", True)):
        mexc_spec_tz = str(mexc_spec_cfg.get("timezone", rj.get("timezone", "America/New_York")))
        pm_spec_cfg = mexc_spec_cfg.get("premarket", {}) or {}
        if pm_spec_cfg.get("enabled", True):
            h, m = _parse_hhmm(str(pm_spec_cfg.get("time", "08:05")), 8, 5)
            sched.add_job(
                lambda: _safe_mexc_spec_job(cfg, "premarket"),
                CronTrigger(hour=h, minute=m, timezone=mexc_spec_tz, day_of_week="mon-fri"),
                id="mexc_spec_premarket", max_instances=1, coalesce=True,
                misfire_grace_time=300,
            )
            log.info("  mexc_spec_premarket %02d:%02d %s (mon-fri)", h, m, mexc_spec_tz)
        op_spec_cfg = mexc_spec_cfg.get("opening", {}) or {}
        if op_spec_cfg.get("enabled", True):
            h, m = _parse_hhmm(str(op_spec_cfg.get("time", "10:05")), 10, 5)
            sched.add_job(
                lambda: _safe_mexc_spec_job(cfg, "opening"),
                CronTrigger(hour=h, minute=m, timezone=mexc_spec_tz, day_of_week="mon-fri"),
                id="mexc_spec_opening", max_instances=1, coalesce=True,
                misfire_grace_time=300,
            )
            log.info("  mexc_spec_opening %02d:%02d %s (mon-fri)", h, m, mexc_spec_tz)

    swing_cfg = cfg.speculative_swing_cfg
    if (not mode_lifecycle.is_archived(cfg, "swing")
            and swing_cfg.get("enabled", True)):
        swing_tz = str(swing_cfg.get("timezone", rj.get("timezone", "America/New_York")))
        post_cfg = swing_cfg.get("post_close_scan", {}) or {}
        if post_cfg.get("enabled", True):
            h, m = _parse_hhmm(str(post_cfg.get("time", "18:35")), 18, 35)
            sched.add_job(
                lambda: _safe_speculative_swing_scan_job(cfg, "post_close"),
                CronTrigger(hour=h, minute=m, timezone=swing_tz, day_of_week="mon-fri"),
                id="mexc_spec_swing_scan", max_instances=1, coalesce=True,
                misfire_grace_time=600,
            )
            log.info("  mexc_spec_swing_scan %02d:%02d %s (mon-fri)", h, m, swing_tz)
        refresh_cfg = swing_cfg.get("premarket_refresh", {}) or {}
        if refresh_cfg.get("enabled", True):
            h, m = _parse_hhmm(str(refresh_cfg.get("time", "08:20")), 8, 20)
            sched.add_job(
                lambda: _safe_speculative_swing_scan_job(cfg, "premarket"),
                CronTrigger(hour=h, minute=m, timezone=swing_tz, day_of_week="mon-fri"),
                id="mexc_spec_swing_premarket", max_instances=1, coalesce=True,
                misfire_grace_time=600,
            )
            log.info("  mexc_spec_swing_premarket %02d:%02d %s (mon-fri)", h, m, swing_tz)
        monitor_cfg = swing_cfg.get("monitor", {}) or {}
        if monitor_cfg.get("enabled", True):
            interval = max(int(monitor_cfg.get("interval_minutes", 30)), 5)
            sched.add_job(
                lambda: _safe_speculative_swing_monitor_job(cfg),
                IntervalTrigger(minutes=interval), id="mexc_spec_swing_monitor",
                max_instances=1, coalesce=True, misfire_grace_time=120,
            )
            log.info("  mexc_spec_swing_monitor every %dm (24/7, manual-alert only)", interval)

    guardian_cfg = cfg.portfolio_guardian_cfg
    if guardian_cfg.get("enabled", True):
        guardian_tz = str(
            guardian_cfg.get("timezone", rj.get("timezone", "America/New_York"))
        )
        h, m = _parse_hhmm(str(guardian_cfg.get("daily_time", "16:20")), 16, 20)
        sched.add_job(
            lambda: _safe_portfolio_guardian_job(cfg, weekly=False),
            CronTrigger(hour=h, minute=m, timezone=guardian_tz, day_of_week="mon-fri"),
            id="portfolio_guardian_daily", max_instances=1, coalesce=True,
            misfire_grace_time=300,
        )
        # A full post-close research refresh can outlast the 16:20 Guardian
        # slot. Catch up only after its shared lease is released, and only
        # when today's successful pass is still missing.
        sched.add_job(
            lambda: _safe_portfolio_close_catchup(cfg),
            CronTrigger(hour="16-18", minute="*/10", timezone=guardian_tz,
                        day_of_week="mon-fri"),
            id="portfolio_close_catchup", max_instances=1, coalesce=True,
            misfire_grace_time=300,
        )
        weekly_h, weekly_m = _parse_hhmm(
            str(guardian_cfg.get("weekly_time", "16:35")), 16, 35
        )
        weekly_day = str(guardian_cfg.get("weekly_day", "fri"))
        sched.add_job(
            lambda: _safe_portfolio_guardian_job(cfg, weekly=True),
            CronTrigger(hour=weekly_h, minute=weekly_m, timezone=guardian_tz,
                        day_of_week=weekly_day),
            id="portfolio_guardian_weekly", max_instances=1, coalesce=True,
            misfire_grace_time=300,
        )
        log.info("  portfolio_guardian daily %02d:%02d and weekly %s %02d:%02d %s",
                 h, m, weekly_day, weekly_h, weekly_m, guardian_tz)

    # The Steward is deliberately downstream from Guardian. It consolidates
    # the existing deterministic health/rebalancing state into advisory-only
    # review requests; it never performs allocation or execution.
    steward_cfg = agent_jobs.get("core_portfolio_steward", {}) or {}
    if (agents.active(cfg, "core_portfolio_steward")
            and steward_cfg.get("enabled", True)):
        h, m = _parse_hhmm(str(steward_cfg.get("time", "16:45")), 16, 45)
        sched.add_job(
            lambda: _safe_core_portfolio_steward_job(cfg),
            CronTrigger(hour=h, minute=m, timezone=agent_tz, day_of_week="mon-fri"),
            id="core_portfolio_steward", max_instances=1, coalesce=True,
            misfire_grace_time=600,
        )
        log.info("  core_portfolio_steward %02d:%02d %s (mon-fri, advisory only)",
                 h, m, agent_tz)

    from services import core_ig_qs
    if core_ig_qs.enabled(cfg):
        intraday_h, intraday_m = _parse_hhmm(
            str(core_ig_qs.settings(cfg).get("intraday_check_time", "11:00")), 11, 0
        )
        sched.add_job(
            lambda: _safe_core_ig_qs_intraday_job(cfg),
            CronTrigger(hour=intraday_h, minute=intraday_m, timezone=agent_tz,
                        day_of_week="mon-fri"),
            id="core_ig_qs_intraday", max_instances=1, coalesce=True,
            misfire_grace_time=600,
        )
        log.info("  core_ig_qs_intraday %02d:%02d %s (live accumulation check; no orders)",
                 intraday_h, intraday_m, agent_tz)
        h, m = _parse_hhmm(str(core_ig_qs.settings(cfg).get("shadow_time", "16:45")), 16, 45)
        sched.add_job(
            lambda: _safe_core_ig_qs_shadow_job(cfg),
            CronTrigger(hour=h, minute=m, timezone=agent_tz, day_of_week="mon-fri"),
            id="core_ig_qs_shadow", max_instances=1, coalesce=True,
            misfire_grace_time=600,
        )
        log.info("  core_ig_qs_shadow %02d:%02d %s (manual recommendations; no orders)",
                 h, m, agent_tz)
        from services import core_intelligence
        if core_intelligence.enabled(cfg):
            weekly_h, weekly_m = _parse_hhmm(
                str(core_intelligence.settings(cfg).get("weekly_summary_time", "16:55")), 16, 55)
            sched.add_job(
                lambda: core_intelligence.run_job(cfg, "core_intelligence_weekly", send=True),
                CronTrigger(hour=weekly_h, minute=weekly_m, timezone=agent_tz, day_of_week="fri"),
                id="core_intelligence_weekly", max_instances=1, coalesce=True,
                misfire_grace_time=600)

    weekly_job = agent_jobs.get("weekly_agents", {})
    weekly_active = (agents.active(cfg, "core_thesis_monitor")
                     or agents.active(cfg, "calibration_agent"))
    if weekly_active and weekly_job.get("enabled", True):
        h, m = _parse_hhmm(str(weekly_job.get("time", "16:30")), 16, 30)
        day = str(weekly_job.get("day", "fri"))
        sched.add_job(
            lambda: _safe_agent_job(cfg, "weekly_agents"),
            CronTrigger(hour=h, minute=m, timezone=agent_tz, day_of_week=day),
            id="weekly_agents",
            misfire_grace_time=300, coalesce=True,
        )
        log.info("  weekly_agents %s %02d:%02d %s", day, h, m, agent_tz)

    quality_cfg = cfg.quality_oversight_cfg
    if quality_cfg.get("enabled", False):
        quality_schedule = quality_cfg.get("schedules", {}) or {}
        quality_tz = str(quality_schedule.get("timezone", agent_tz))
        collector = quality_schedule.get("collector", {}) or {}
        if collector.get("enabled", True):
            h, m = _parse_hhmm(str(collector.get("time", "20:00")), 20, 0)
            sched.add_job(
                lambda: _safe_quality_collector_job(cfg, invocation_source="APScheduler"),
                CronTrigger(hour=h, minute=m, timezone=quality_tz,
                            day_of_week=str(collector.get("days", "mon-fri"))),
                id="quality_outcome_collector", max_instances=1, coalesce=True,
                misfire_grace_time=1800,
            )
            log.info("  quality_outcome_collector %02d:%02d %s %s (append-only)",
                     h, m, quality_tz, collector.get("days", "mon-fri"))
        for mode in ("opportunity", "momentum", "swing", "core", "emerging"):
            mode_cfg = quality_schedule.get(mode, {}) or {}
            if (mode_lifecycle.is_archived(cfg, mode)
                    or not mode_cfg.get("enabled", True)):
                continue
            configured_times = (mode_cfg.get("times") or [mode_cfg.get("time", "20:10")])
            slots = [_parse_hhmm(str(value), 20, 10) for value in configured_times]
            minutes = {minute for _, minute in slots}
            if len(minutes) != 1:
                raise ValueError(f"quality {mode} schedule requires one common minute")
            hours = ",".join(str(hour) for hour, _ in slots)
            m = slots[0][1]
            sched.add_job(
                lambda selected=mode: _safe_quality_report_job(
                    cfg, selected, invocation_source="APScheduler"),
                CronTrigger(hour=hours, minute=m, timezone=quality_tz,
                            day_of_week=str(mode_cfg.get("days", "mon-fri"))),
                id=f"quality_{mode}_auditor", max_instances=1, coalesce=True,
                misfire_grace_time=1800,
            )
            log.info("  quality_%s_auditor %s %02d %s %s (report only)",
                     mode, hours, m, quality_tz, mode_cfg.get("days", "mon-fri"))
        coordinator = quality_schedule.get("coordinator", {}) or {}
        if coordinator.get("enabled", True):
            h, m = _parse_hhmm(str(coordinator.get("time", "11:30")), 11, 30)
            day = str(coordinator.get("day", "sat"))
            sched.add_job(
                lambda: _safe_quality_coordinator_job(cfg),
                CronTrigger(hour=h, minute=m, timezone=quality_tz, day_of_week=day),
                id="quality_improvement_coordinator", max_instances=1, coalesce=True,
                misfire_grace_time=1800,
            )
            log.info("  quality_improvement_coordinator %s %02d:%02d %s (proposal only)",
                     day, h, m, quality_tz)

    try:
        sched.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("scheduler stopped")
    finally:
        if runtime:
            conn = db.connect(cfg.db_path)
            try:
                conn.execute(
                    "UPDATE scheduler_runtime_builds SET status='STOPPED',heartbeat_at=? WHERE id=?",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"), runtime["runtime_id"]),
                )
                conn.commit()
            finally:
                conn.close()


def _safe_routine(cfg: Config, job_name: str) -> None:
    try:
        _run_with_sqlite_lock_retry(
            lambda: _run_routine(cfg, job_name), job_name=job_name,
        )
    except Exception as exc:
        conn = db.connect(cfg.db_path)
        try:
            db.init_db(conn)
            db.upsert_scheduler_job_health(conn, job_name, {
                "last_failure_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "last_error": str(exc),
            })
        finally:
            conn.close()
        log.exception("%s routine job failed (will retry next schedule)", job_name)


def _quality_health_update(conn, job_name: str, started_at: str, started: float,
                           result: dict, error: Exception | None = None) -> None:
    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    reviewed = error is None and result.get("status") in {"ok", "OK", "not_due"}
    db.upsert_scheduler_job_health(conn, job_name, {
        "last_started_at": started_at,
        "last_success_at": finished_at if reviewed else None,
        "last_failure_at": finished_at if error else None,
        "last_error": (None if reviewed else
                       str(error) if error else
                       result.get("error") or result.get("reason")),
        "tickers_scanned": 0,
        "candidates_found": int(result.get("cases") or result.get("pending") or 0),
        "documents_processed": 0,
        "agent_calls": int(result.get("calls") or 0),
        "telegram_sends": int(result.get("telegram_sent") or 0),
        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        "metadata": result,
    })


def _run_quality_collector_job(cfg: Config, *,
                               invocation_source: str = "DIRECT") -> dict:
    from services import quality_outcomes, quality_reporting
    conn = db.connect(cfg.db_path)
    job_name = "quality_outcome_collector"
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    receipt_id = None
    try:
        db.init_db(conn)
        receipt_id = _receipt_start(
            conn, job_name, invocation_source,
            _scheduled_at(cfg, "collector", datetime.fromisoformat(started_at),
                          quality=True) if invocation_source == "APScheduler" else None,
            started_at,
        )
        collector_cfg = (cfg.quality_oversight_cfg.get("schedules", {}) or {}).get(
            "collector", {}
        ) or {}
        result = quality_outcomes.collect(
            cfg, conn,
            run_historical_audit=bool(collector_cfg.get("run_historical_audit", True)),
        )
        alerts = quality_reporting.send_integrity_alerts(
            cfg, conn, send=cfg.is_telegram_ready(),
        )
        result["integrity_notifications"] = alerts
        result["telegram_sent"] = alerts.get("sent", 0)
        _receipt_finish(conn, receipt_id, status=result.get("status", "OK"),
                        data_quality="OK" if result.get("status") == "OK" else "DEGRADED",
                        candidates_read=int(result.get("cases") or 0), result=result)
        _quality_health_update(conn, job_name, started_at, started, result)
        return result
    except Exception as exc:
        if receipt_id:
            _receipt_finish(conn, receipt_id, status="ERROR", error=str(exc),
                            data_quality="SERVICE_FAILURE")
        _quality_health_update(conn, job_name, started_at, started, {}, exc)
        raise
    finally:
        if receipt_id and conn.execute(
            "SELECT status FROM scheduler_invocation_receipts WHERE id=?",
            (receipt_id,),
        ).fetchone()[0] == "RUNNING":
            _receipt_finish(conn, receipt_id, status="INTERRUPTED",
                            error="Collector invocation ended without a result",
                            data_quality="SERVICE_FAILURE")
        conn.close()


def _safe_quality_collector_job(cfg: Config, *,
                                invocation_source: str = "DIRECT") -> None:
    try:
        result = _run_quality_collector_job(cfg, invocation_source=invocation_source)
        log.info("quality collector: cases=%s alerts=%s status=%s",
                 result.get("cases"), result.get("alerts"), result.get("status"))
    except Exception:
        log.exception("quality outcome collector failed (will retry next schedule)")


def _run_quality_report_job(cfg: Config, mode: str, *,
                            invocation_source: str = "DIRECT") -> dict:
    from services import quality_reporting, quality_queue
    conn = db.connect(cfg.db_path)
    job_name = f"quality_{mode.lower()}_auditor"
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    receipt_id = None
    try:
        db.init_db(conn)
        receipt_id = _receipt_start(
            conn, job_name, invocation_source,
            _scheduled_at(cfg, mode.lower(), datetime.fromisoformat(started_at),
                          quality=True) if invocation_source == "APScheduler" else None,
            started_at,
        )
        if mode.lower() == "emerging":
            from services import quality_rationalization
            quality_rationalization.apply(conn, older_than_days=7)
        mode_settings = ((cfg.quality_oversight_cfg.get("modes") or {}).get(mode.lower())
                         or {})
        budget_settings = cfg.quality_oversight_cfg.get("budget", {}) or {}
        call_limit = max(1, int(budget_settings.get("max_calls_per_run", 6)))
        batch_call_limit = max(1, min(2, int(budget_settings.get("max_calls_per_batch", 2))))
        catchup = False
        if mode.lower() == "emerging":
            pending = quality_queue.metrics(conn)["actionable_review_pending"]
            catchup = pending > int(mode_settings.get("catchup_pending_threshold", 40))
            configured = (mode_settings.get("catchup_batches_per_run", 18) if catchup
                          else mode_settings.get("normal_batches_per_run", 15))
            batches = max(1, min(int(configured), 24))
        else:
            batches = 1
        completed = []
        result = {}
        deferred_by_budget = False
        calls_used = 0
        attempted_batches = 0
        for batch in range(batches):
            if calls_used >= call_limit:
                deferred_by_budget = True
                break
            result = quality_reporting.run_mode_report(
                cfg, conn, mode, send=cfg.is_telegram_ready() and batch == 0,
                fresh_first=(mode.lower() == "emerging" and
                             batch < int(mode_settings.get("fresh_batches_per_run", 1))),
                max_calls=min(batch_call_limit, call_limit - calls_used),
            )
            attempted_batches += 1
            calls_used += int(result.get("calls") or 0)
            if result.get("status") in {"not_due", "no_claimable_cases"}:
                break
            if (result.get("status") in {"budget_exhausted", "deferred_by_budget"}
                    and completed):
                deferred_by_budget = True
                break
            if result.get("status") != "ok":
                if (mode.lower() == "emerging" and result.get("status") in
                        {"TRUNCATED", "SCHEMA_ERROR", "TIMEOUT", "API_ERROR",
                         "truncated", "schema_error", "timeout", "api_error",
                         "incomplete_case_reviews"}):
                    continue
                break
            completed.append(result)
            if ((result.get("report") or {}).get("status") not in
                    {"OK", "DEGRADED", "INSUFFICIENT_DATA"}
                    and mode.lower() == "emerging"):
                break
        if (mode.lower() == "emerging" and not completed
                and result.get("status") not in {"ok", "not_due", "no_claimable_cases"}
                and result.get("status") not in {"budget_exhausted", "deferred_by_budget"}
                and not deferred_by_budget):
            raise RuntimeError(f"EBD quality audit did not complete: {result.get('status')} "
                               f"{result.get('error') or result.get('reason') or ''}")
        if (mode.lower() == "emerging" and result.get("status") == "ok"
                and (result.get("report") or {}).get("status") not in
                {"OK", "DEGRADED", "INSUFFICIENT_DATA"}):
            raise RuntimeError("EBD quality audit did not produce a valid report")
        if completed:
            result = {**result, "status": "ok", "batches_completed": len(completed),
                      "catchup_mode": catchup, "batches_attempted": attempted_batches,
                      "last_batch_status": result.get("status"),
                      "cases_reported": sum((item.get("report") or {}).get("case_count", 0)
                                            for item in completed),
                      "calls": calls_used, "call_limit": call_limit,
                      "backlog_deferred_by_budget": deferred_by_budget,
                      "report": completed[-1].get("report"),
                      "telegram_sent": sum(bool((item.get("report") or {}).get("telegram_sent"))
                                           for item in completed)}
        if "telegram_sent" not in result:
            result["telegram_sent"] = int(bool(
                (result.get("report") or {}).get("telegram_sent")))
        budget_blocked = result.get("status") in {"budget_exhausted", "deferred_by_budget"}
        _receipt_finish(conn, receipt_id, status=str(result.get("status") or "UNKNOWN"),
                        data_quality=("BUDGET_BLOCKED" if budget_blocked else
                                      (result.get("report") or {}).get("status") or "NOT_APPLICABLE"),
                        candidates_read=int(result.get("cases_reported") or 0),
                        result=result)
        _quality_health_update(conn, job_name, started_at, started, result)
        return result
    except Exception as exc:
        if receipt_id:
            _receipt_finish(conn, receipt_id, status="ERROR", error=str(exc),
                            data_quality="SERVICE_FAILURE")
        _quality_health_update(conn, job_name, started_at, started, {}, exc)
        raise
    finally:
        if receipt_id and conn.execute(
            "SELECT status FROM scheduler_invocation_receipts WHERE id=?",
            (receipt_id,),
        ).fetchone()[0] == "RUNNING":
            _receipt_finish(conn, receipt_id, status="INTERRUPTED",
                            error="Auditor invocation ended without a result",
                            data_quality="SERVICE_FAILURE")
        conn.close()


def _safe_quality_report_job(cfg: Config, mode: str, *,
                             invocation_source: str = "DIRECT") -> None:
    try:
        result = _run_quality_report_job(
            cfg, mode, invocation_source=invocation_source)
        log.info("quality %s auditor: status=%s calls=%s", mode,
                 result.get("status"), result.get("calls", 0))
    except Exception:
        log.exception("quality %s auditor failed (will retry next schedule)", mode)


def _run_quality_coordinator_job(cfg: Config) -> dict:
    from services import quality_reporting
    conn = db.connect(cfg.db_path)
    job_name = "quality_improvement_coordinator"
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    try:
        db.init_db(conn)
        result = quality_reporting.run_coordinator(
            cfg, conn, send=cfg.is_telegram_ready(),
        )
        _quality_health_update(conn, job_name, started_at, started, result)
        return result
    except Exception as exc:
        _quality_health_update(conn, job_name, started_at, started, {}, exc)
        raise
    finally:
        conn.close()


def _safe_quality_coordinator_job(cfg: Config) -> None:
    try:
        result = _run_quality_coordinator_job(cfg)
        log.info("quality coordinator: status=%s proposals=%d", result.get("status"),
                 len(result.get("proposals_created") or []))
    except Exception:
        log.exception("quality improvement coordinator failed (will retry next schedule)")


def _run_event_job(cfg: Config, kind: str) -> None:
    from services import event_monitor, overnight_events
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        functions = {
            "hot_news": event_monitor.run_hot_news_watch,
            "news": event_monitor.run_news_watch,
            "market": event_monitor.run_market_watch,
            "sec": event_monitor.run_sec_watch,
            "official": event_monitor.run_official_watch,
            "overnight": overnight_events.run_watch,
            "opening": overnight_events.run_opening_watch,
            "premarket": overnight_events.run_premarket_report,
        }
        fn = functions[kind]
        if kind == "opening":
            result = fn(cfg, conn, provider, send=cfg.is_telegram_ready())
        elif kind in {"overnight", "premarket"}:
            result = fn(cfg, conn, send=cfg.is_telegram_ready())
        else:
            result = fn(cfg, conn, provider)
        log.info("event_%s_watch: status=%s seen=%d stored=%d dispatched=%d", kind,
                 result.get("status"), result.get("events_seen", 0),
                 result.get("events_stored", 0), len(result.get("dispatched", [])))
    finally:
        conn.close()


def _safe_event_job(cfg: Config, kind: str) -> None:
    try:
        _run_with_sqlite_lock_retry(
            lambda: _run_event_job(cfg, kind), job_name=f"event_{kind}_watch",
        )
    except Exception:
        log.exception("event_%s_watch failed (will retry next schedule)", kind)


def _run_global_risk_job(cfg: Config, report_type: str) -> None:
    from services import global_market_risk

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        if report_type != "shock" and not global_market_risk.is_exchange_session(
            cfg, report_type
        ):
            log.info("global_risk_%s skipped: exchange holiday", report_type)
            return
        send = bool(cfg.global_market_risk_cfg.get("send_telegram", True)) \
            and cfg.is_telegram_ready()
        if report_type == "shock":
            result = global_market_risk.run_shock_monitor(cfg, conn, send=send)
            if result.get("events"):
                log.info("global risk shock: events=%s sent=%s",
                         result["events"], result.get("telegram_sent"))
            return
        result = global_market_risk.run(
            cfg, conn, report_type=report_type, send=send
        )
        snapshot = result["snapshot"]
        log.info("global_risk_%s: score=%.1f regime=%s llm=%s sent=%s",
                 report_type, snapshot["global_score"], snapshot["regime"],
                 result["llm"].get("status"), result.get("telegram_sent"))
    finally:
        conn.close()


def _safe_global_risk_job(cfg: Config, report_type: str) -> None:
    try:
        _run_global_risk_job(cfg, report_type)
    except Exception:
        log.exception("global_risk_%s failed (will retry next schedule)", report_type)


def _run_agent_job(cfg: Config, job_name: str) -> None:
    from services import agents
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        if job_name == "speculative_position_monitor":
            result = agents.run_speculative_monitor(
                cfg, conn, provider, send=cfg.is_telegram_ready()
            )
        else:
            result = agents.run_weekly_agents(
                cfg, conn, provider, send=cfg.is_telegram_ready()
            )
        log.info("%s agent job: status=%s sent=%s", job_name,
                 result.get("status"), result.get("sent", 0))
    finally:
        conn.close()


def _safe_agent_job(cfg: Config, job_name: str) -> None:
    try:
        _run_agent_job(cfg, job_name)
    except Exception:
        log.exception("%s agent job failed (will retry next schedule)", job_name)


def _run_speculative_risk_job(cfg: Config) -> None:
    from services import speculative_risk
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = speculative_risk.run_monitor(
            cfg, conn, provider,
            send=bool(cfg.speculative_risk_monitor_cfg.get("send_telegram", False))
            and cfg.is_telegram_ready(),
        )
        if result.get("alerts") or result.get("stale"):
            log.info("speculative_risk_monitor: status=%s alerts=%d stale=%d",
                     result.get("status"), len(result.get("alerts", [])), len(result.get("stale", [])))
    finally:
        conn.close()


def _safe_speculative_risk_job(cfg: Config) -> None:
    try:
        _run_speculative_risk_job(cfg)
    except Exception:
        log.exception("speculative_risk_monitor failed (will retry next interval)")


def _run_trade_replay_job(cfg: Config) -> None:
    from services import trade_replay
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = trade_replay.run_replay_check(cfg, conn, provider)
        if result.get("snapshots"):
            log.info("trade_replay_monitor: status=%s checked=%d snapshots=%d",
                     result.get("status"), result.get("checked", 0), len(result["snapshots"]))
    finally:
        conn.close()


def _safe_trade_replay_job(cfg: Config) -> None:
    try:
        _run_trade_replay_job(cfg)
    except Exception:
        log.exception("trade_replay_monitor failed (will retry next interval)")


def _run_spec_consult_replay_job(cfg: Config) -> None:
    from services import spec_consult_replay
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = spec_consult_replay.run_spec_consult_replay_check(cfg, conn, provider)
        if result.get("snapshots"):
            log.info("spec_consult_replay_monitor: status=%s checked=%d snapshots=%d",
                     result.get("status"), result.get("checked", 0), len(result["snapshots"]))
    finally:
        conn.close()


def _safe_spec_consult_replay_job(cfg: Config) -> None:
    try:
        _run_spec_consult_replay_job(cfg)
    except Exception:
        log.exception("spec_consult_replay_monitor failed (will retry next interval)")


def _run_armed_watch_job(cfg: Config) -> None:
    from services import armed_watch
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = armed_watch.run_monitor(
            cfg, conn, provider,
            send=bool(cfg.armed_watch_cfg.get("send_telegram", True))
            and cfg.is_telegram_ready(),
        )
        if result.get("triggered") or result.get("expired"):
            log.info("armed_watch_monitor: status=%s checked=%d triggered=%d expired=%d",
                     result.get("status"), result.get("checked", 0),
                     len(result.get("triggered", [])), result.get("expired", 0))
    finally:
        conn.close()


def _safe_armed_watch_job(cfg: Config) -> None:
    try:
        _run_armed_watch_job(cfg)
    except Exception:
        log.exception("armed_watch_monitor failed (will retry next interval)")


def _run_mexc_spec_job(cfg: Config, kind: str) -> None:
    from services import mexc_spec_routine
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        send = (bool(cfg.mexc_spec_routine_cfg.get("send_telegram", True))
               and cfg.is_telegram_ready())
        runner = (mexc_spec_routine.run_premarket if kind == "premarket"
                 else mexc_spec_routine.run_opening)
        result = runner(cfg, conn, provider, send=send)
        blocked = result.get("data_blocked") or []
        if (result.get("candidates_built", 0) > 0
                and len(blocked) >= int(result["candidates_built"])
                and all("MEXC public endpoints unavailable" in str(row.get("reason") or "")
                        for row in blocked)):
            _notify_operational_outage(
                cfg, conn, "mexc_contracts",
                "⚠️ DATA ALERT · Public MEXC contract data is unavailable. "
                "Speculative candidates are paused; no entries are confirmed. "
                "No automated trades.",
            )
        log.info("mexc_spec_%s: ok=%s tickers=%d candidates=%d ready=%d watched=%d "
                 "queued=%d agent_calls=%d", kind, result.get("ok"),
                 result.get("tickers_scanned", 0), result.get("candidates_built", 0),
                 len(result.get("ready", [])), len(result.get("watched", [])),
                 len(result.get("queued", [])), result.get("agent_calls", 0))
    finally:
        conn.close()


def _safe_mexc_spec_job(cfg: Config, kind: str) -> None:
    try:
        _run_mexc_spec_job(cfg, kind)
    except Exception:
        log.exception("mexc_spec_%s failed (will retry next scheduled run)", kind)


def _run_speculative_swing_scan_job(cfg: Config, kind: str) -> dict:
    from services import speculative_swing
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        job_name = (
            speculative_swing.PREMARKET_REFRESH
            if kind == "premarket" else speculative_swing.AUTO_SCAN
        )
        result = speculative_swing.run_scan(
            cfg, conn, provider, job_name=job_name,
            send=bool(cfg.speculative_swing_cfg.get("send_telegram", True))
            and cfg.is_telegram_ready(),
        )
        warm_count = len(result.get("warm_watched", []))
        reviewed_count = max(len(result.get("watched", [])) - warm_count, 0)
        log.info(
            "mexc_spec_swing_%s: ok=%s tickers=%d candidates=%d reviewed_watches=%d warm=%d "
            "agent_calls=%d sent=%d", kind, result.get("ok"),
            result.get("tickers_scanned", 0), result.get("candidates_built", 0),
            reviewed_count, warm_count, result.get("agent_calls", 0),
            result.get("telegram_sends", 0),
        )
        return result
    finally:
        conn.close()


def _safe_speculative_swing_scan_job(cfg: Config, kind: str) -> None:
    try:
        _run_with_sqlite_lock_retry(
            lambda: _run_speculative_swing_scan_job(cfg, kind),
            job_name=f"mexc_spec_swing_{kind}",
        )
    except Exception:
        log.exception("mexc_spec_swing_%s failed (will retry next scheduled run)", kind)


def _run_speculative_swing_monitor_job(cfg: Config) -> None:
    from services import speculative_swing
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = speculative_swing.run_monitor(
            cfg, conn,
            send=bool(cfg.speculative_swing_cfg.get("send_telegram", True))
            and cfg.is_telegram_ready(),
        )
        if result.get("triggered") or result.get("blocked"):
            log.info(
                "mexc_spec_swing_monitor: checked=%d triggered=%d waiting=%d blocked=%d sent=%d",
                result.get("checked", 0), len(result.get("triggered", [])),
                len(result.get("waiting", [])), len(result.get("blocked", [])),
                result.get("sent", 0),
            )
    finally:
        conn.close()


def _safe_speculative_swing_monitor_job(cfg: Config) -> None:
    try:
        _run_speculative_swing_monitor_job(cfg)
    except Exception:
        log.exception("mexc_spec_swing_monitor failed (will retry next interval)")


def _run_mexc_offsession_armed_watch_job(cfg: Config) -> None:
    from services import armed_watch
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = armed_watch.run_mexc_offsession_monitor(
            cfg, conn,
            send=bool(cfg.armed_watch_cfg.get("send_telegram", True))
            and cfg.is_telegram_ready(),
        )
        if result.get("triggered") or result.get("unavailable") or result.get("waiting"):
            log.info("mexc_offsession_armed_watch_monitor: status=%s checked=%d triggered=%d waiting=%d unavailable=%d",
                     result.get("status"), result.get("checked", 0),
                     len(result.get("triggered", [])), len(result.get("waiting", [])),
                     len(result.get("unavailable", [])))
    finally:
        conn.close()


def _safe_mexc_offsession_armed_watch_job(cfg: Config) -> None:
    try:
        _run_mexc_offsession_armed_watch_job(cfg)
    except Exception:
        log.exception("mexc_offsession_armed_watch_monitor failed (will retry next interval)")


def _run_crypto_armed_watch_job(cfg: Config) -> None:
    from services import armed_watch
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = armed_watch.run_crypto_monitor(
            cfg, conn,
            send=bool(cfg.armed_watch_cfg.get("send_telegram", True))
            and cfg.is_telegram_ready(),
        )
        if result.get("triggered") or result.get("expired") or result.get("unavailable"):
            log.info("crypto_armed_watch_monitor: status=%s checked=%d triggered=%d expired=%d unavailable=%d",
                     result.get("status"), result.get("checked", 0),
                     len(result.get("triggered", [])), result.get("expired", 0),
                     len(result.get("unavailable", [])))
    finally:
        conn.close()


def _safe_crypto_armed_watch_job(cfg: Config) -> None:
    try:
        _run_crypto_armed_watch_job(cfg)
    except Exception:
        log.exception("crypto_armed_watch_monitor failed (will retry next interval)")


def _run_portfolio_guardian_job(cfg: Config, *, weekly: bool) -> None:
    from services import portfolio_guardian
    conn = db.connect(cfg.db_path)
    job_name = "portfolio_guardian_weekly" if weekly else "portfolio_guardian_daily"
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    try:
        db.init_db(conn)
        db.upsert_scheduler_job_health(conn, job_name, {"last_started_at": started_at})
        if weekly:
            result = portfolio_guardian.run_weekly_review(cfg, conn)
            log.info("portfolio_guardian_weekly: status=%s bundle_id=%s",
                     result.get("status"), result.get("bundle_id"))
        else:
            provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
            result = portfolio_guardian.run_daily(
                cfg, conn, provider,
                send=bool(cfg.portfolio_guardian_cfg.get("send_telegram", True))
                and cfg.is_telegram_ready(),
            )
            log.info("portfolio_guardian_daily: status=%s alerts=%d sent=%d",
                     result.get("status"), len(result.get("alerts", [])),
                     result.get("sent", 0))
        finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        failed = str(result.get("status") or "").lower() in {
            "error", "failed", "data_unavailable",
        }
        db.upsert_scheduler_job_health(conn, job_name, {
            "last_started_at": started_at,
            "last_success_at": None if failed else finished_at,
            "last_failure_at": finished_at if failed else None,
            "last_error": result.get("error"),
            "candidates_found": len(result.get("alerts") or []),
            "telegram_sends": int(result.get("sent") or 0),
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            "metadata": {"status": result.get("status"), "automatic_trades": 0},
        })
        db.heartbeat_runtime_build(conn, "scheduler", at=finished_at)
        if failed:
            raise RuntimeError(str(result.get("error") or "Guardian reported failure"))
    finally:
        conn.close()


def _safe_portfolio_guardian_job(cfg: Config, *, weekly: bool) -> None:
    if not _GUARDIAN_RUN_LOCK.acquire(blocking=False):
        log.info("portfolio_guardian_%s already running; catch-up will retry",
                 "weekly" if weekly else "daily")
        return
    try:
        try:
            _run_with_sqlite_lock_retry(
                lambda: _run_portfolio_guardian_job(cfg, weekly=weekly),
                job_name="portfolio_guardian_weekly" if weekly else "portfolio_guardian_daily",
            )
        except Exception:
            job_name = "portfolio_guardian_weekly" if weekly else "portfolio_guardian_daily"
            try:
                conn = db.connect(cfg.db_path)
                try:
                    db.init_db(conn)
                    db.upsert_scheduler_job_health(conn, job_name, {
                        "last_failure_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "last_error": "portfolio_guardian job exception; see scheduler log",
                    })
                finally:
                    conn.close()
            except Exception:
                log.exception("failed to persist %s health failure", job_name)
            log.exception("portfolio_guardian_%s failed (daily catch-up remains available)",
                          "weekly" if weekly else "daily")
    finally:
        _GUARDIAN_RUN_LOCK.release()


def _job_succeeded_today(conn, job_name: str, today) -> bool:
    row = conn.execute(
        "SELECT last_success_at,last_failure_at FROM scheduler_job_health WHERE job_name=?",
        (job_name,),
    ).fetchone()
    if row is None or not row["last_success_at"]:
        return False
    try:
        success = datetime.fromisoformat(row["last_success_at"])
        success = success if success.tzinfo else success.replace(tzinfo=timezone.utc)
        if success.astimezone(_MARKET_TZ).date() != today:
            return False
        if row["last_failure_at"]:
            failure = datetime.fromisoformat(row["last_failure_at"])
            failure = failure if failure.tzinfo else failure.replace(tzinfo=timezone.utc)
            if failure > success:
                return False
        return True
    except (TypeError, ValueError):
        return False


def _post_close_refresh_active(conn) -> bool:
    return conn.execute(
        "SELECT 1 FROM routine_execution_leases WHERE lease_name='full_research_refresh' "
        "AND owner_job_name='post_close' LIMIT 1"
    ).fetchone() is not None


def _run_portfolio_close_catchup(cfg: Config) -> None:
    """Recover a missed Guardian/Steward pass without duplicating successful runs."""
    market_now = datetime.now(_MARKET_TZ)
    if market_now.hour == 16 and market_now.minute < 30:
        return
    today = market_now.date()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        if _post_close_refresh_active(conn):
            log.info("portfolio close catch-up deferred: post_close refresh is active")
            return
        guardian_done = _job_succeeded_today(conn, "portfolio_guardian_daily", today)
    finally:
        conn.close()
    if cfg.portfolio_guardian_cfg.get("enabled", True) and not guardian_done:
        _safe_portfolio_guardian_job(cfg, weekly=False)
    conn = db.connect(cfg.db_path)
    try:
        guardian_done = _job_succeeded_today(conn, "portfolio_guardian_daily", today)
        steward_done = _job_succeeded_today(conn, "core_portfolio_steward", today)
    finally:
        conn.close()
    from services import agents
    settings = (cfg.agent_system_cfg.get("scheduled_jobs", {}) or {}).get(
        "core_portfolio_steward", {}) or {}
    if (guardian_done and not steward_done and agents.active(cfg, "core_portfolio_steward")
            and settings.get("enabled", True)):
        _safe_core_portfolio_steward_job(cfg)


def _safe_portfolio_close_catchup(cfg: Config) -> None:
    try:
        _run_with_sqlite_lock_retry(
            lambda: _run_portfolio_close_catchup(cfg),
            job_name="portfolio_close_catchup", attempts=2,
        )
    except Exception:
        log.exception("portfolio close catch-up failed (will retry next interval)")


def _run_core_portfolio_steward_job(cfg: Config) -> None:
    """One bounded, post-Guardian portfolio coordination cycle."""
    from services import core_portfolio_steward

    conn = db.connect(cfg.db_path)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    try:
        db.init_db(conn)
        today = datetime.now(_MARKET_TZ).date()
        if not _job_succeeded_today(conn, "portfolio_guardian_daily", today):
            log.info("core_portfolio_steward deferred until today's Guardian pass succeeds")
            return
        db.upsert_scheduler_job_health(conn, "core_portfolio_steward", {
            "last_started_at": started_at,
        })
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        settings = (cfg.agent_system_cfg.get("scheduled_jobs", {}) or {}).get(
            "core_portfolio_steward", {}
        ) or {}
        result = core_portfolio_steward.run(
            cfg, conn, provider,
            send=bool(settings.get("send_telegram", True)) and cfg.is_telegram_ready(),
            require_guardian_fresh=True,
        )
        finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        failed = str(result.get("status") or "").lower() in {
            "error", "failed", "fallback_rules",
        }
        db.upsert_scheduler_job_health(conn, "core_portfolio_steward", {
            "last_started_at": started_at,
            "last_success_at": None if failed else finished_at,
            "last_failure_at": finished_at if failed else None,
            "last_error": result.get("error"),
            "candidates_found": len(result.get("actions") or []),
            "agent_calls": int(result.get("calls") or 0),
            "telegram_sends": int(result.get("sent") or 0),
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            "metadata": {
                "status": result.get("status"),
                "portfolio_posture": result.get("portfolio_posture"),
                "research_requests": len((result.get("research") or {}).get("requests") or []),
                "automatic_trades": result.get("automatic_trades", 0),
            },
        })
        db.heartbeat_runtime_build(conn, "scheduler", at=finished_at)
        log.info("core_portfolio_steward: status=%s actions=%d sent=%d calls=%d",
                 result.get("status"), len(result.get("actions") or []),
                 result.get("sent", 0), result.get("calls", 0))
        if failed:
            raise RuntimeError(str(result.get("error") or "steward reported failure"))
    finally:
        conn.close()


def _notify_core_failure_once(cfg: Config, conn, job_name: str) -> None:
    """A broken CORE review must not be mistaken for a quiet market."""
    from services import digest

    if not cfg.is_telegram_ready():
        return
    day = datetime.now(timezone.utc).astimezone(_MARKET_TZ).date().isoformat()
    key = f"core_ig_qs_failure:{job_name}:{day}"
    if db.get_setting(conn, key):
        return
    try:
        sent = digest.send_to_telegram(
            cfg.telegram_token, cfg.allowed_chat_id,
            f"⚠️ CORE MONITOR · {day}\nThe {job_name} review failed. "
            "No new CORE buy has been validated by this run. "
            "Use /core_today for a fresh check; keep execution manual.",
        )
        if sent:
            with conn:
                db.set_setting(conn, key, "sent")
    except Exception:
        log.exception("CORE failure notification could not be delivered")


def _safe_core_ig_qs_intraday_job(cfg: Config) -> None:
    """Re-evaluate stored CORE research on live prices without spending LLM credits."""
    from services import core_ig_qs, digest
    from services import core_intelligence
    if core_intelligence.enabled(cfg):
        result = core_intelligence.run_job(cfg, "core_ig_qs_intraday", send=True)
        log.info("CORE intelligence intraday: %s", result.get("status"))
        return

    conn = db.connect(cfg.db_path)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        db.init_db(conn)
        db.upsert_scheduler_job_health(conn, "core_ig_qs_intraday", {
            "last_started_at": started,
        })
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        monthly_budget_status = core_ig_qs.monthly_budget_status(cfg, conn)
        monthly_budget = float(monthly_budget_status["remaining_usd"])
        result = core_ig_qs.run_shadow(
            cfg, conn, provider, research=False, available_usd=monthly_budget,
        )
        result["monthly_budget_status"] = monthly_budget_status
        sent = 0
        current = datetime.now(timezone.utc)
        market_day = current.astimezone(_MARKET_TZ).date().isoformat()
        decisions = [
            (item.get("ticker"), item.get("action"))
            for item in result.get("decisions") or []
            if item.get("action") in core_ig_qs.ADD_ACTIONS
            and float(item.get("proposed_tranche_usd") or 0) >= float(
                core_ig_qs.settings(cfg)["minimum_manual_review_usd"])
        ]
        signature = str((
            decisions,
            round(float(monthly_budget_status["remaining_usd"]), 2),
        )) if decisions else str((
            [], (result.get("market_context") or {}).get("regime"),
            round(float(result.get("unallocated_usd") or 0), 2),
        ))
        setting_key = f"core_ig_qs_daily_status:{market_day}"
        should_send = bool(
            core_ig_qs.settings(cfg).get("daily_accumulation_status_telegram", False)
            and cfg.is_telegram_ready()
            and db.get_setting(conn, setting_key) != signature
        )
        if should_send and digest.send_to_telegram(
                cfg.telegram_token, cfg.allowed_chat_id,
                core_ig_qs.render_daily_accumulation_status(cfg, result, now=current)):
            with conn:
                db.set_setting(conn, setting_key, signature)
            sent = 1
        finished = datetime.now(timezone.utc).isoformat(timespec="seconds")
        db.upsert_scheduler_job_health(conn, "core_ig_qs_intraday", {
            "last_started_at": started, "last_success_at": finished,
            "tickers_scanned": len(result.get("price_coverage") or {}),
            "candidates_found": len(decisions), "agent_calls": 0,
            "telegram_sends": sent,
            "metadata": {
                "market_context": result.get("market_context"),
                "unallocated_usd": result.get("unallocated_usd"),
                "automatic_trades": 0,
            },
        })
        log.info("core_ig_qs_intraday: prices=%d/%d candidates=%d sent=%d",
                 sum(bool(item["available"])
                     for item in result.get("price_coverage", {}).values()),
                 len(result.get("price_coverage") or {}), len(decisions), sent)
    except Exception as exc:
        log.exception("core_ig_qs_intraday failed")
        db.upsert_scheduler_job_health(conn, "core_ig_qs_intraday", {
            "last_started_at": started,
            "last_failure_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "last_error": str(exc), "telegram_sends": 0,
        })
        _notify_core_failure_once(cfg, conn, "intraday")
    finally:
        conn.close()


def _safe_core_ig_qs_shadow_job(cfg: Config) -> None:
    from services import core_ig_qs, core_ig_qs_research
    from services.agent_runner import AgentRunner
    from services import core_intelligence
    if core_intelligence.enabled(cfg):
        result = core_intelligence.run_job(
            cfg, "core_ig_qs_shadow", research=True, send=True)
        log.info("CORE intelligence evening: %s", result.get("status"))
        return

    conn = db.connect(cfg.db_path)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        db.init_db(conn)
        db.upsert_scheduler_job_health(conn, "core_ig_qs_shadow", {
            "last_started_at": started,
        })
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        monthly_budget_status = core_ig_qs.monthly_budget_status(cfg, conn)
        monthly_budget = float(monthly_budget_status["remaining_usd"])
        result = core_ig_qs.run_shadow(
            cfg, conn, provider, research=True, refresh_sec=True,
            available_usd=monthly_budget,
        )
        result["monthly_budget_status"] = monthly_budget_status
        research_tickers = core_ig_qs_research.next_daily_equities(
            cfg, conn, result["research"]["records"],
            limit=int(core_ig_qs.settings(cfg).get("daily_agent_research_slots", 3)),
        )
        agent_results = {}
        for research_ticker in research_tickers:
            try:
                source_result = core_ig_qs_research.agent_research(
                    cfg, conn, research_ticker,
                    result["research"]["records"][research_ticker],
                    runner=AgentRunner(cfg, conn, job_name="core_ig_qs_shadow"),
                )
                assessment = {}
                if hasattr(provider, "get_quote"):
                    quote = provider.get_quote(research_ticker, use_cache=True)
                    assessment = core_ig_qs_research.assess_for_accumulation(
                        cfg, conn, research_ticker,
                        result["research"]["records"][research_ticker],
                        quote.as_dict() if hasattr(quote, "as_dict") else dict(quote),
                        runner=AgentRunner(cfg, conn, job_name="core_ig_qs_shadow"),
                    )
                agent_results[research_ticker] = {
                    **source_result,
                    "assessment": assessment,
                    "evidence_ids": list(dict.fromkeys([
                        *(source_result.get("evidence_ids") or []),
                        *(assessment.get("validated_evidence_ids") or []),
                    ])),
                    "status": assessment.get("status") or source_result.get("status"),
                }
            except Exception as exc:
                log.exception("core_ig_qs research failed for %s", research_ticker)
                agent_results[research_ticker] = {
                    "status": "ERROR", "error_type": type(exc).__name__,
                    "capital_status": "WATCH_ONLY", "evidence_ids": [],
                }
        if research_tickers:
            result = core_ig_qs.run_shadow(
                cfg, conn, provider, research=True, refresh_sec=False,
                available_usd=monthly_budget,
            )
            result["monthly_budget_status"] = monthly_budget_status
        sent = 0
        if (core_ig_qs.settings(cfg).get("state") in {"ACTIVE_RESEARCH", "ACTIVE_PILOT"}
                and core_ig_qs.settings(cfg).get("research_watch_telegram", False)
                and cfg.is_telegram_ready() and research_tickers):
            from services import digest
            messages = []
            for research_ticker in research_tickers:
                decision = next((item for item in result["decisions"]
                                 if item.get("ticker") == research_ticker), None)
                if decision is not None:
                    message = core_ig_qs.render_research_watch(
                        research_ticker, decision,
                        agent_results.get(research_ticker) or {},
                        result["broker_observation"],
                    )
                    if message:
                        messages.append(message)
            if messages:
                sent = int(bool(digest.send_to_telegram(
                    cfg.telegram_token, cfg.allowed_chat_id,
                    "\n\n----------------\n\n".join(messages),
                )))
        daily_sends = 0
        if (core_ig_qs.settings(cfg).get("daily_accumulation_status_telegram", False)
                and cfg.is_telegram_ready()):
            from services import digest
            candidates = [
                item for item in result.get("decisions") or []
                if item.get("action") in core_ig_qs.ADD_ACTIONS
                and float(item.get("proposed_tranche_usd") or 0) >= float(
                    core_ig_qs.settings(cfg)["minimum_manual_review_usd"])
            ]
            if candidates:
                day = datetime.now(timezone.utc).astimezone(_MARKET_TZ).date().isoformat()
                key = f"core_ig_qs_daily_status:{day}"
                signature = str((
                    [(item["ticker"], item["action"])
                     for item in candidates],
                    round(float(monthly_budget_status["remaining_usd"]), 2),
                ))
                if db.get_setting(conn, key) != signature and digest.send_to_telegram(
                        cfg.telegram_token, cfg.allowed_chat_id,
                        core_ig_qs.render_daily_accumulation_status(cfg, result)):
                    with conn:
                        db.set_setting(conn, key, signature)
                    daily_sends = 1
        monthly_plan = core_ig_qs.monthly_deployment_plan(cfg, result)
        monthly_sends = 0
        has_manual_allocation = any(
            item.get("status") == "MANUAL_EQUITY_CANDIDATE"
            and float(item.get("amount_usd") or 0) > 0
            for item in monthly_plan.get("allocations") or []
        )
        if (core_ig_qs.settings(cfg).get("monthly_plan_notification", False)
                and cfg.is_telegram_ready() and has_manual_allocation):
            from services import digest
            key = f"core_ig_qs_monthly_plan:{monthly_plan['month']}"
            plan_signature = str((monthly_plan["status"], [
                (item["ticker"], item["amount_usd"]) for item in monthly_plan["allocations"]
            ]))
            if db.get_setting(conn, key) != plan_signature:
                if digest.send_to_telegram(
                    cfg.telegram_token, cfg.allowed_chat_id,
                    core_ig_qs.render_monthly_deployment_plan(monthly_plan),
                ):
                    with conn:
                        db.set_setting(conn, key, plan_signature)
                    monthly_sends = 1
        finished = datetime.now(timezone.utc).isoformat(timespec="seconds")
        db.upsert_scheduler_job_health(conn, "core_ig_qs_shadow", {
            "last_started_at": started, "last_success_at": finished,
            "candidates_found": sum(
                bool(item.get("shadow_candidate")
                     or item.get("action") in core_ig_qs.ADD_ACTIONS)
                for item in result["decisions"]
            ),
            "agent_calls": sum(int((item.get("assessment") or {}).get("calls") or 0) + 1
                               for item in agent_results.values()),
            "telegram_sends": sent + daily_sends + monthly_sends,
            "metadata": {"state": result["state"], "journal_qa_count": result["journal_qa_count"],
                         "source_coverage": result["research"]["coverage"],
                         "source_errors": result["research"]["source_errors"],
                         "agent_research_tickers": research_tickers,
                         "agent_research_statuses": {
                             ticker: item.get("status")
                             for ticker, item in agent_results.items()
                         },
                         "agent_research_status": (
                             next(iter(agent_results.values())).get("status")
                             if agent_results else None
                         ),
                         "agent_evidence_count": sum(
                             len(item.get("evidence_ids") or [])
                             for item in agent_results.values()
                         ),
                         "monthly_plan_status": monthly_plan["status"],
                         "monthly_plan_sends": monthly_sends,
                         "daily_candidate_sends": daily_sends,
                         "automatic_trades": 0},
        })
        log.info("core_ig_qs_shadow: prices=%d/%d journal_qa=%d research_watch_sent=%d monthly_plan_sent=%d",
                 sum(bool(item["available"]) for item in result["price_coverage"].values()),
                 len(result["price_coverage"]), result["journal_qa_count"], sent,
                 monthly_sends)
    except Exception as exc:
        log.exception("core_ig_qs_shadow failed")
        db.upsert_scheduler_job_health(conn, "core_ig_qs_shadow", {
            "last_started_at": started,
            "last_failure_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "last_error": str(exc), "telegram_sends": 0,
        })
        _notify_core_failure_once(cfg, conn, "shadow")
    finally:
        conn.close()


def _safe_core_portfolio_steward_job(cfg: Config) -> None:
    if not _CORE_RUN_LOCK.acquire(blocking=False):
        log.info("core_portfolio_steward already running; catch-up will retry")
        return
    try:
        _run_core_portfolio_steward_job(cfg)
    except Exception:
        log.exception("core_portfolio_steward failed (daily catch-up remains available)")
    finally:
        _CORE_RUN_LOCK.release()


def _run_emerging_discovery_job(cfg: Config, stage: str, *,
                                invocation_source: str = "DIRECT") -> None:
    from services import emerging_discovery

    conn = db.connect(cfg.db_path)
    job_name = f"emerging_discovery_{stage}"
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    try:
        db.init_db(conn)
        db.upsert_scheduler_job_health(conn, job_name, {"last_started_at": started_at})
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        preflight = None
        if stage == "full":
            try:
                from services import emerging_funnel_experiment
                preflight = emerging_funnel_experiment.preflight(cfg, conn, provider)
            except Exception as exc:
                preflight = {"status": "ERROR", "error": type(exc).__name__,
                             "market_data_calls": 0}
                log.exception("EBD funnel preflight failed; production EBD continues")
        result = emerging_discovery.run(
            cfg, conn, provider=provider, stage=stage,
            send=bool(cfg.emerging_discovery_cfg.get("send_telegram", True))
            and cfg.is_telegram_ready(), dry_run=False,
        )
        finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        failed = str(result.get("status") or "").lower() in {"error", "failed"}
        universe_scan = (result.get("stats") or {}).get("universe_scan") or {}
        db.upsert_scheduler_job_health(conn, job_name, {
            "last_started_at": started_at,
            "last_success_at": None if failed else finished_at,
            "last_failure_at": finished_at if failed else None,
            "last_error": result.get("error"),
            "tickers_scanned": int(universe_scan.get("deterministically_screened")
                                   or len(result.get("candidates") or [])),
            "candidates_found": len(result.get("outbound") or []),
            "agent_calls": int(result.get("agent_calls") or 0),
            "telegram_sends": int(result.get("telegram_sends") or 0),
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            "metadata": {
                "status": result.get("status"), "stage": stage,
                "web_calls": result.get("web_calls", 0),
                "universe_scan": universe_scan,
                "degraded_reasons": (result.get("stats") or {}).get(
                    "degraded_reasons") or [],
                "automatic_trades": 0,
            },
        })
        db.heartbeat_runtime_build(conn, "scheduler", at=finished_at)
        log.info("%s: status=%s candidates=%d outbound=%d calls=%d sent=%d",
                 job_name, result.get("status"), len(result.get("candidates") or []),
                 len(result.get("outbound") or []), result.get("agent_calls", 0),
                 result.get("telegram_sends", 0))
        if stage == "full" and result.get("run_id"):
            try:
                from services import emerging_funnel_experiment
                experiment = emerging_funnel_experiment.record(
                    cfg, conn, provider, result, preflight_result=preflight,
                    invocation_source=invocation_source,
                )
                log.info("EBD funnel A/B/C: status=%s run=%s",
                         experiment.get("status"), result["run_id"])
            except Exception as exc:
                log.exception("EBD funnel shadow experiment failed; production run retained")
                try:
                    emerging_funnel_experiment.record_failure(
                        conn, result, exc, invocation_source=invocation_source)
                except Exception:
                    log.exception("EBD funnel failure receipt could not be stored")
        if failed:
            raise RuntimeError(str(result.get("error") or "Emerging Discovery failed"))
    finally:
        conn.close()


def _safe_emerging_discovery_job(cfg: Config, stage: str) -> None:
    try:
        _run_emerging_discovery_job(cfg, stage, invocation_source="SCHEDULED")
    except Exception:
        log.exception("emerging_discovery_%s failed (will retry next schedule)", stage)


def _safe_emerging_attribution_job(cfg: Config) -> None:
    from services import emerging_discovery

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = emerging_discovery.evaluate_attribution(conn, provider=provider)
        log.info("emerging_discovery_attribution: evaluated=%d unavailable=%d",
                 len(result.get("evaluated") or []),
                 len(result.get("unavailable") or []))
    except Exception:
        log.exception("emerging_discovery_attribution failed (will retry next schedule)")
    finally:
        conn.close()


def _scheduled_at(cfg: Config, kind: str, actual: datetime,
                  *, quality: bool = False) -> str:
    settings = ((cfg.quality_oversight_cfg.get("schedules") or {}) if quality else
                (cfg.emerging_inflection_trading_cfg.get("schedules") or {}))
    tz = ZoneInfo(str(settings.get("timezone", "America/New_York")))
    local = actual.astimezone(tz)
    if kind == "armed":
        interval = max(5, int(settings.get("armed_interval_minutes", 15)))
        minute = local.minute - local.minute % interval
        return local.replace(minute=minute, second=0, microsecond=0).astimezone(timezone.utc).isoformat()
    if quality:
        schedule = settings.get(kind, {}) or {}
        options = (schedule.get("times") or [schedule.get("time", "20:00")])
        slots = sorted(_parse_hhmm(str(value), 0, 0) for value in options)
        hour, minute = max((slot for slot in slots
                            if slot <= (local.hour, local.minute)), default=slots[0])
        return local.replace(hour=hour, minute=minute, second=0,
                             microsecond=0).astimezone(timezone.utc).isoformat()
    else:
        key = {"intake": "intake_time", "premarket": "premarket_time",
               "postmarket": "postmarket_time", "weekly": "weekly_time"}[kind]
        value = str(settings.get(key, "00:00"))
    hour, minute = _parse_hhmm(value, 0, 0)
    return local.replace(hour=hour, minute=minute, second=0, microsecond=0).astimezone(timezone.utc).isoformat()


def _receipt_start(conn, job_name: str, source: str, scheduled_at: str | None,
                   actual_at: str) -> int:
    cursor = conn.execute(
        """INSERT INTO scheduler_invocation_receipts
           (job_name,invocation_source,scheduled_at,actual_at,status)
           VALUES (?,?,?,?,'RUNNING')""",
        (job_name, source, scheduled_at, actual_at),
    )
    conn.commit()
    return int(cursor.lastrowid)


def _receipt_finish(conn, receipt_id: int, *, status: str,
                    data_quality: str | None = None, candidates_read: int = 0,
                    state_changes: int = 0, setups_created: int = 0,
                    warnings: list[str] | None = None,
                    result: dict | None = None, error: str | None = None) -> None:
    conn.execute(
        """UPDATE scheduler_invocation_receipts SET completed_at=?,status=?,
           data_quality=?,candidates_read=?,state_changes=?,setups_created=?,
           warnings_json=?,result_json=?,error=? WHERE id=?""",
        (datetime.now(timezone.utc).isoformat(), status, data_quality,
         candidates_read, state_changes, setups_created,
         json.dumps(warnings or []), json.dumps(result or {}, default=str),
         error, receipt_id),
    )
    conn.commit()


def _safe_eit_job(cfg: Config, kind: str, *,
                  invocation_source: str = "DIRECT") -> None:
    from services import emerging_inflection_trading as eit
    from services import eit_notifications

    job_name = f"eit_shadow_{kind}"
    conn = db.connect(cfg.db_path)
    actual = datetime.now(timezone.utc)
    started = actual.isoformat(timespec="seconds")
    receipt_id = None
    try:
        db.init_db(conn)
        eit_notifications.initialize_cursor(conn)
        receipt_id = _receipt_start(
            conn, job_name, invocation_source,
            _scheduled_at(cfg, kind, actual) if invocation_source == "APScheduler" else None,
            actual.isoformat(),
        )
        history_before = int(conn.execute(
            "SELECT COALESCE(MAX(id),0) FROM eit_state_history").fetchone()[0])
        setup_before = int(conn.execute(
            "SELECT COALESCE(MAX(id),0) FROM eit_setups").fetchone()[0])
        db.upsert_scheduler_job_health(conn, job_name, {"last_started_at": started})
        try:
            calendar_refresh = eit.refresh_eit_calendar(cfg, conn, now=actual)
        except Exception as exc:
            calendar_refresh = {"status": "ERROR", "checked": 0,
                                "error": str(exc)[:300]}
            log.exception("%s EIT event refresh failed", job_name)
        session_watch_refresh = None
        if (kind == "armed" and eit._regular_session(actual)
                and not eit.paper_policy_mismatch(cfg, conn)):
            watching = [row["ticker"] for row in conn.execute(
                """SELECT ticker FROM eit_candidates WHERE status='VALIDATED_WATCH'
                   ORDER BY updated_at LIMIT ?""",
                (int(cfg.emerging_inflection_trading_cfg.get("intake", {}).get(
                    "max_candidates_per_run", 12)),),
            )]
            if watching:
                # Overnight research cannot arm with an off-session cash quote.
                # Reuse that validation at the next real session, without LLMs.
                session_watch_refresh = eit.run_intake(cfg, conn, tickers=watching)
        if kind == "armed" and not eit._regular_session(actual):
            result = {"status": "SKIPPED_OFF_SESSION", "candidates": [], "setups": []}
        elif kind == "armed" and not conn.execute(
                """SELECT 1 FROM eit_setups s
                   WHERE s.status='ARMED' OR EXISTS (
                     SELECT 1 FROM eit_shadow_positions p
                     WHERE p.setup_id=s.id AND p.status IN ('PENDING_FILL','OPEN'))
                   LIMIT 1""").fetchone():
            result = {"status": "NO_ARMED", "candidates": [], "setups": []}
        elif kind == "intake":
            result = eit.run_intake(cfg, conn)
        elif kind == "weekly":
            result = eit.run_weekly_review(cfg, conn)
        else:
            result = eit.run_watch_review(cfg, conn, armed_only=kind == "armed")
            if kind in {"premarket", "postmarket"}:
                watching = [row["ticker"] for row in conn.execute(
                    "SELECT ticker FROM eit_candidates WHERE status='VALIDATED_WATCH' LIMIT 12"
                )]
                if watching:
                    result["watch_refresh"] = eit.run_intake(cfg, conn, tickers=watching)
        result["calendar_refresh"] = calendar_refresh
        if session_watch_refresh is not None:
            result["session_watch_refresh"] = session_watch_refresh
            if session_watch_refresh.get("status") == "PAPER_POLICY_MISMATCH":
                result["status"] = "PAPER_POLICY_MISMATCH"
        calendar_status = calendar_refresh.get("status")
        if result.get("status") == "PAPER_POLICY_MISMATCH":
            eit_notifications.queue_system_failure(
                conn, job_name, "frozen paper policy differs from current code/config")
        if kind in {"postmarket", "weekly"} and eit.paper_pilot_active(cfg, conn):
            try:
                from services.eit_paper_pilot import paper_report
                result["paper_report"] = paper_report(
                    cfg, conn, days=7 if kind == "weekly" else 1, now=actual)
            except Exception as exc:
                result["paper_report_error"] = str(exc)[:300]
                log.exception("%s paper report failed", job_name)
        state_changes = int(conn.execute(
            "SELECT COUNT(*) FROM eit_state_history WHERE id>?", (history_before,)
        ).fetchone()[0])
        setups_created = int(conn.execute(
            "SELECT COUNT(*) FROM eit_setups WHERE id>?", (setup_before,)
        ).fetchone()[0])
        read_tickers = {item.get("ticker") for item in (
            (result.get("candidates") or result.get("setups") or []) +
            ((session_watch_refresh or {}).get("candidates") or []))
            if item.get("ticker")}
        _receipt_finish(conn, receipt_id, status=str(result.get("status") or "OK"),
                        data_quality=("PAPER_POLICY_MISMATCH"
                                      if result.get("status") == "PAPER_POLICY_MISMATCH"
                                      else "EVENT_CALENDAR_BLOCKED" if calendar_status == "ERROR"
                                      else "EVENT_CALENDAR_DEGRADED"
                                      if calendar_status == "degraded" else
                                      (result.get("regime") or {}).get("data_quality")
                                      or "NOT_NEEDED"), candidates_read=len(read_tickers),
                        state_changes=state_changes,
                        setups_created=setups_created, result=result)
        db.upsert_scheduler_job_health(conn, job_name, {
            "last_success_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "metadata": result, "agent_calls": 0, "telegram_sends": 0,
        })
        try:
            eit_notifications.collect(conn)
            eit_notifications.deliver(cfg, conn)
        except Exception:
            log.exception("%s notification delivery failed; events remain queued", job_name)
        log.info("%s: status=%s", job_name, result.get("status", "ok"))
    except Exception as exc:
        try:
            eit_notifications.queue_system_failure(conn, job_name, str(exc))
            eit_notifications.deliver(cfg, conn)
        except Exception:
            log.exception("%s system alert delivery failed", job_name)
        if receipt_id:
            _receipt_finish(conn, receipt_id, status="ERROR", error=str(exc),
                            data_quality="SERVICE_FAILURE")
        db.upsert_scheduler_job_health(conn, job_name, {
            "last_failure_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "last_error": str(exc),
        })
        log.exception("%s failed", job_name)
    finally:
        conn.close()
