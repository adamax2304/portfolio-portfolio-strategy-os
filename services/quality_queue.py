"""Leased, auditable queue for Emerging quality cases only."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import sqlite3
from typing import Any
from uuid import uuid4

from services import db


LEASE_MINUTES = 10
MAX_ATTEMPTS = 4


def _point(now: datetime | None) -> datetime:
    point = now or datetime.now(timezone.utc)
    return point.astimezone(timezone.utc) if point.tzinfo else point.replace(tzinfo=timezone.utc)


def _case_error(row: sqlite3.Row) -> str | None:
    if not row["case_id"] or not row["source_fingerprint"] or not row["entity_id"]:
        return "missing immutable case identity"
    for name in ("metrics_json", "evidence_json", "agent_trace_json"):
        try:
            value = json.loads(row[name])
        except (TypeError, ValueError):
            return f"invalid {name}"
        if not isinstance(value, dict):
            return f"non-object {name}"
    return None


def claim(conn: sqlite3.Connection, *, limit: int, now: datetime | None = None,
          fresh_first: bool = False) -> tuple[str | None, list[sqlite3.Row]]:
    """Claim one bounded batch atomically; malformed rows are preserved and blocked."""
    point = _point(now)
    stamp = point.isoformat()
    lease = (point + timedelta(minutes=LEASE_MINUTES)).isoformat()
    batch_id = uuid4().hex
    conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        common = """FROM quality_evaluation_cases c
            LEFT JOIN quality_case_dispositions d ON d.case_id=c.case_id
            WHERE c.mode='EMERGING' AND c.status IN ('PENDING','RETRY')
              AND (d.case_id IS NULL OR d.disposition='MUST_REVIEW'
                   OR (d.disposition='SAMPLE_REVIEW' AND d.sample_selected=1))
              AND (c.next_attempt_at IS NULL OR c.next_attempt_at<=?)
              AND (c.lease_until IS NULL OR c.lease_until<=?)"""
        retry = conn.execute(
            "SELECT c.* " + common + " AND c.attempt_count>0 "
            "ORDER BY CASE WHEN d.disposition='MUST_REVIEW' THEN 0 ELSE 1 END, "
            "c.terminal DESC, c.created_at ASC LIMIT 1", (stamp, stamp),
        ).fetchone()
        if retry:
            rows = [retry]
        else:
            ordering = ("c.created_at DESC" if fresh_first else
                        "CASE WHEN d.false_negative_research_priority=1 THEN 0 "
                        "WHEN c.case_type='ATTRIBUTION' OR c.terminal=1 THEN 1 "
                        "WHEN c.severity IN ('HIGH','CRITICAL') THEN 2 "
                        "WHEN d.disposition='MUST_REVIEW' THEN 3 "
                        "WHEN d.disposition='SAMPLE_REVIEW' THEN 4 ELSE 5 END, "
                        "c.created_at ASC")
            rows = conn.execute(
                "SELECT c.* " + common + f" ORDER BY {ordering} LIMIT ?",
                (stamp, stamp, max(1, int(limit))),
            ).fetchall()
        accepted = []
        for row in rows:
            error = _case_error(row)
            if error:
                conn.execute(
                    """UPDATE quality_evaluation_cases
                       SET status='REVIEW_BLOCKED',last_error_class='PERMANENT',
                           last_error=?,last_attempt_at=?,updated_at=?,
                           claimed_by=NULL,lease_until=NULL
                       WHERE case_id=? AND status IN ('PENDING','RETRY')""",
                    (error, stamp, stamp, row["case_id"]),
                )
                conn.execute(
                    """INSERT INTO quality_case_attempts
                       (case_id,batch_id,started_at,finished_at,status,error_class,error)
                       VALUES (?,?,?,?,'REVIEW_BLOCKED','PERMANENT',?)""",
                    (row["case_id"], batch_id, stamp, stamp, error),
                )
                continue
            conn.execute(
                """UPDATE quality_case_attempts SET status='LEASE_EXPIRED',finished_at=?
                   WHERE case_id=? AND status='CLAIMED'""",
                (stamp, row["case_id"]),
            )
            conn.execute(
                """UPDATE quality_evaluation_cases SET claimed_by=?,lease_until=?,
                   attempt_count=attempt_count+1,last_attempt_at=?,updated_at=?
                   WHERE case_id=? AND status IN ('PENDING','RETRY')""",
                (batch_id, lease, stamp, stamp, row["case_id"]),
            )
            conn.execute(
                """INSERT INTO quality_case_attempts
                   (case_id,batch_id,started_at,status)
                   VALUES (?,?,?,'CLAIMED')""",
                (row["case_id"], batch_id, stamp),
            )
            accepted.append(row)
        conn.commit()
        return (batch_id if accepted else None), accepted
    except Exception:
        conn.rollback()
        raise


def release(conn: sqlite3.Connection, batch_id: str, *, error_class: str,
            error: str, now: datetime | None = None) -> dict[str, int]:
    point = _point(now)
    stamp = point.isoformat()
    blocked = retried = 0
    conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        rows = conn.execute(
            "SELECT case_id,attempt_count FROM quality_evaluation_cases "
            "WHERE claimed_by=? AND status IN ('PENDING','RETRY')", (batch_id,),
        ).fetchall()
        for row in rows:
            permanent = error_class == "PERMANENT" or row["attempt_count"] >= MAX_ATTEMPTS
            state = "REVIEW_BLOCKED" if permanent else "RETRY"
            delay = min(120, 5 * 2 ** max(0, row["attempt_count"] - 1))
            next_at = None if permanent else (point + timedelta(minutes=delay)).isoformat()
            conn.execute(
                """UPDATE quality_evaluation_cases SET status=?,claimed_by=NULL,
                   lease_until=NULL,next_attempt_at=?,last_error_class=?,last_error=?,
                   updated_at=? WHERE case_id=? AND claimed_by=?""",
                (state, next_at, error_class, error[:1000], stamp,
                 row["case_id"], batch_id),
            )
            conn.execute(
                """UPDATE quality_case_attempts SET status=?,finished_at=?,
                   error_class=?,error=? WHERE case_id=? AND batch_id=? AND status='CLAIMED'""",
                (state, stamp, error_class, error[:1000], row["case_id"], batch_id),
            )
            blocked += int(permanent)
            retried += int(not permanent)
        conn.commit()
        return {"review_blocked": blocked, "retrying": retried}
    except Exception:
        conn.rollback()
        raise


def complete(conn: sqlite3.Connection, batch_id: str, report: dict[str, Any],
             reviews: list[dict[str, str]], *, now: datetime | None = None) -> tuple[str, bool]:
    """Commit report, all per-case attestations and terminal states together."""
    stamp = _point(now).isoformat()
    ids = [row["case_id"] for row in reviews]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("duplicate or empty case reviews")
    conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        claimed = {row["case_id"] for row in conn.execute(
            "SELECT case_id FROM quality_evaluation_cases WHERE claimed_by=? "
            "AND status IN ('PENDING','RETRY')", (batch_id,),
        )}
        if claimed != set(ids):
            raise ValueError("case attestations do not match the leased batch")
        report_id, created = db.save_quality_mode_report(conn, report, commit=False)
        for review in reviews:
            conn.execute(
                """INSERT OR IGNORE INTO quality_case_reviews
                   (case_id,report_id,verdict,summary,reviewed_at) VALUES (?,?,?,?,?)""",
                (review["case_id"], report_id, review["verdict"],
                 review["summary"], stamp),
            )
            cur = conn.execute(
                """UPDATE quality_evaluation_cases SET status='ANALYZED',
                   report_id=?,processed_at=?,updated_at=?,claimed_by=NULL,
                   lease_until=NULL,next_attempt_at=NULL,last_error=NULL,
                   last_error_class=NULL WHERE case_id=? AND claimed_by=?
                   AND status IN ('PENDING','RETRY')""",
                (report_id, stamp, stamp, review["case_id"], batch_id),
            )
            if cur.rowcount != 1:
                raise RuntimeError("quality case lease changed before completion")
            conn.execute(
                """UPDATE quality_case_attempts SET status='COMPLETED',
                   finished_at=?,report_id=? WHERE case_id=? AND batch_id=?
                   AND status='CLAIMED'""",
                (stamp, report_id, review["case_id"], batch_id),
            )
        conn.commit()
        return report_id, created
    except Exception:
        conn.rollback()
        raise


def metrics(conn: sqlite3.Connection, *, now: datetime | None = None) -> dict[str, Any]:
    point = _point(now)
    cut = (point - timedelta(hours=24)).isoformat()
    ages = {label: (point - timedelta(hours=hours)).isoformat()
            for label, hours in (("24h", 24), ("3d", 72), ("7d", 168))}
    counts = conn.execute(
        """SELECT COUNT(*) pending,
           SUM(status='RETRY') retrying,SUM(status='REVIEW_BLOCKED') review_blocked,
           MIN(CASE WHEN status IN ('PENDING','RETRY') THEN created_at END) oldest
           FROM quality_evaluation_cases WHERE mode='EMERGING'
             AND status IN ('PENDING','RETRY','REVIEW_BLOCKED')"""
    ).fetchone()
    created = conn.execute(
        "SELECT COUNT(*) FROM quality_evaluation_cases WHERE mode='EMERGING' "
        "AND created_at>=?", (cut,),
    ).fetchone()[0]
    completed = conn.execute(
        "SELECT COUNT(*) FROM quality_evaluation_cases WHERE mode='EMERGING' "
        "AND status='ANALYZED' AND processed_at>=?", (cut,),
    ).fetchone()[0]
    attempt = conn.execute(
        """SELECT COUNT(*) attempts,
           SUM(a.status IN ('RETRY','REVIEW_BLOCKED','LEASE_EXPIRED')) failed
           FROM quality_case_attempts a JOIN quality_evaluation_cases c
             ON c.case_id=a.case_id WHERE c.mode='EMERGING' AND a.started_at>=?""",
        (cut,),
    ).fetchone()
    pending = int(counts["pending"] or 0) - int(counts["review_blocked"] or 0)
    oldest = counts["oldest"]
    result = {
        "pending_total": pending,
        "pending_fresh": conn.execute(
            "SELECT COUNT(*) FROM quality_evaluation_cases WHERE mode='EMERGING' "
            "AND status IN ('PENDING','RETRY') AND created_at>=?", (ages["24h"],)
        ).fetchone()[0],
        "retrying": int(counts["retrying"] or 0),
        "review_blocked": int(counts["review_blocked"] or 0),
        "oldest_pending_at": oldest,
        "oldest_pending_age_hours": round((point - datetime.fromisoformat(oldest)).total_seconds()/3600, 1)
        if oldest else None,
        "created_24h": int(created), "attempted_24h": int(attempt["attempts"] or 0),
        "completed_24h": int(completed), "failed_24h": int(attempt["failed"] or 0),
        "net_queue_change_24h": int(created) - int(completed),
    }
    unclassified = conn.execute(
        """SELECT COUNT(*) FROM quality_evaluation_cases c
           LEFT JOIN quality_case_dispositions d ON d.case_id=c.case_id
           WHERE c.mode='EMERGING' AND c.status IN ('PENDING','RETRY')
             AND d.case_id IS NULL"""
    ).fetchone()[0]
    actionable_oldest = conn.execute(
        """SELECT MIN(c.created_at) FROM quality_evaluation_cases c
           LEFT JOIN quality_case_dispositions d ON d.case_id=c.case_id
           WHERE c.mode='EMERGING' AND c.status IN ('PENDING','RETRY')
             AND (d.case_id IS NULL OR d.disposition='MUST_REVIEW'
                  OR (d.disposition='SAMPLE_REVIEW' AND d.sample_selected=1))"""
    ).fetchone()[0]
    actionable_created_24h = conn.execute(
        """SELECT COUNT(*) FROM quality_evaluation_cases c
           LEFT JOIN quality_case_dispositions d ON d.case_id=c.case_id
           WHERE c.mode='EMERGING' AND c.created_at>=?
             AND (d.case_id IS NULL OR d.disposition='MUST_REVIEW'
                  OR (d.disposition='SAMPLE_REVIEW' AND d.sample_selected=1))""",
        (cut,),
    ).fetchone()[0]
    actionable_older_7d = conn.execute(
        """SELECT COUNT(*) FROM quality_evaluation_cases c
           LEFT JOIN quality_case_dispositions d ON d.case_id=c.case_id
           WHERE c.mode='EMERGING' AND c.status IN ('PENDING','RETRY')
             AND c.created_at<?
             AND (d.case_id IS NULL OR d.disposition='MUST_REVIEW'
                  OR (d.disposition='SAMPLE_REVIEW' AND d.sample_selected=1))""",
        (ages["7d"],),
    ).fetchone()[0]
    active_dispositions = {row["disposition"]: int(row["n"]) for row in conn.execute(
        """SELECT d.disposition,COUNT(*) n FROM quality_case_dispositions d
           JOIN quality_evaluation_cases c ON c.case_id=d.case_id
           WHERE c.mode='EMERGING' AND c.status IN ('PENDING','RETRY')
           GROUP BY d.disposition"""
    )}
    active_selected = conn.execute(
        """SELECT COUNT(*) FROM quality_case_dispositions d
           JOIN quality_evaluation_cases c ON c.case_id=d.case_id
           WHERE c.mode='EMERGING' AND c.status IN ('PENDING','RETRY')
             AND d.disposition='SAMPLE_REVIEW' AND d.sample_selected=1"""
    ).fetchone()[0]
    claimable_now = conn.execute(
        """SELECT COUNT(*) FROM quality_evaluation_cases c
           LEFT JOIN quality_case_dispositions d ON d.case_id=c.case_id
           WHERE c.mode='EMERGING' AND c.status IN ('PENDING','RETRY')
             AND (d.case_id IS NULL OR d.disposition='MUST_REVIEW'
                  OR (d.disposition='SAMPLE_REVIEW' AND d.sample_selected=1))
             AND (c.next_attempt_at IS NULL OR c.next_attempt_at<=?)
             AND (c.lease_until IS NULL OR c.lease_until<=?)""",
        (point.isoformat(), point.isoformat()),
    ).fetchone()[0]
    in_progress = conn.execute(
        """SELECT COUNT(*) FROM quality_evaluation_cases
           WHERE mode='EMERGING' AND status IN ('PENDING','RETRY')
             AND claimed_by IS NOT NULL AND lease_until>?""",
        (point.isoformat(),),
    ).fetchone()[0]
    actionable = int(unclassified) + active_dispositions.get("MUST_REVIEW", 0) + int(active_selected)
    result.update({
        "raw_unresolved": pending,
        "raw_historical_pending": pending,
        "actionable_review_pending": actionable,
        "claimable_now": int(claimable_now),
        "in_progress": int(in_progress),
        "unclassified_fresh_pending": int(unclassified),
        "actionable_created_24h": int(actionable_created_24h),
        "actionable_net_queue_change_24h": int(actionable_created_24h) - int(completed),
        "actionable_older_7d": int(actionable_older_7d),
        "oldest_actionable_at": actionable_oldest,
        "oldest_actionable_age_hours": round(
            (point - datetime.fromisoformat(actionable_oldest)).total_seconds() / 3600, 1
        ) if actionable_oldest else None,
        "must_review_pending": active_dispositions.get("MUST_REVIEW", 0),
        "sample_review_pool": active_dispositions.get("SAMPLE_REVIEW", 0),
        "sample_review_selected": int(active_selected),
        "sample_review_deferred": active_dispositions.get("SAMPLE_REVIEW", 0) - int(active_selected),
        "duplicate_no_llm": active_dispositions.get("DUPLICATE_NO_LLM", 0),
        "superseded_no_llm": active_dispositions.get("SUPERSEDED_NO_LLM", 0),
        "archived_legacy": active_dispositions.get("ARCHIVED_LEGACY", 0),
        "review_blocked": int(counts["review_blocked"] or 0),
        "historical_analyzed": conn.execute("SELECT COUNT(*) FROM quality_evaluation_cases "
                                            "WHERE mode='EMERGING' AND status='ANALYZED'").fetchone()[0],
        "audited_attested": conn.execute(
            """SELECT COUNT(*) FROM quality_case_reviews r
               JOIN quality_evaluation_cases c ON c.case_id=r.case_id
               WHERE c.mode='EMERGING' AND c.status='ANALYZED'"""
        ).fetchone()[0],
    })
    for label in ("24h", "3d", "7d"):
        result[f"pending_older_{label}"] = conn.execute(
            "SELECT COUNT(*) FROM quality_evaluation_cases WHERE mode='EMERGING' "
            "AND status IN ('PENDING','RETRY') AND created_at<?", (ages[label],)
        ).fetchone()[0]
    return result


def health(cfg: Any, conn: sqlite3.Connection, *,
           now: datetime | None = None) -> dict[str, Any]:
    point = _point(now)
    queue = metrics(conn, now=point)
    mode = ((cfg.quality_oversight_cfg.get("modes") or {}).get("emerging") or {})
    schedule = ((cfg.quality_oversight_cfg.get("schedules") or {}).get("emerging") or {})
    latest = conn.execute(
        "SELECT created_at,status,case_count FROM quality_mode_reports "
        "WHERE mode='EMERGING' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    job = conn.execute(
        "SELECT last_started_at,last_success_at,last_failure_at,last_error "
        "FROM scheduler_job_health WHERE job_name='quality_emerging_auditor'"
    ).fetchone()
    days = conn.execute(
        """SELECT day,SUM(created) created,SUM(completed) completed FROM (
           SELECT substr(c.created_at,1,10) day,COUNT(*) created,0 completed
             FROM quality_evaluation_cases c
             LEFT JOIN quality_case_dispositions d ON d.case_id=c.case_id
             WHERE c.mode='EMERGING' AND c.created_at>=?
               AND (d.case_id IS NULL OR d.disposition='MUST_REVIEW'
                    OR (d.disposition='SAMPLE_REVIEW' AND d.sample_selected=1))
             GROUP BY 1
           UNION ALL
           SELECT substr(processed_at,1,10) day,0 created,COUNT(*) completed
             FROM quality_evaluation_cases WHERE mode='EMERGING' AND processed_at>=?
             GROUP BY 1) GROUP BY day ORDER BY day DESC""",
        ((point - timedelta(days=8)).isoformat(),
         (point - timedelta(days=8)).isoformat()),
    ).fetchall()
    complete_days = [row for row in days if row["day"] < point.date().isoformat()]
    growth_streak = 0
    for row in complete_days:
        if row["created"] > row["completed"]:
            growth_streak += 1
        else:
            break
    recent_successes = conn.execute(
        """SELECT COUNT(*) runs,AVG(case_count) avg_cases FROM quality_mode_reports
           WHERE mode='EMERGING' AND created_at>=?""",
        ((point - timedelta(hours=24)).isoformat(),),
    ).fetchone()
    latest_success = job["last_success_at"] if job else None
    stalled = bool(latest_success and
                   point - datetime.fromisoformat(latest_success).astimezone(timezone.utc)
                   > timedelta(hours=72))
    if not latest_success:
        stalled = True
    if stalled:
        status = "AUDITOR_STALLED"
        reason = "NO_RECENT_SUCCESSFUL_SCHEDULED_RUN"
    elif queue["review_blocked"] and not queue["actionable_review_pending"]:
        status = "DATA_BLOCKED"
        reason = "ALL_REMAINING_CASES_BLOCKED"
    elif growth_streak >= 3:
        status = "BACKLOG_GROWING"
        reason = "ACTIONABLE_BACKLOG_GROWING_THREE_DAYS"
    elif (queue["review_blocked"] or
          (queue["oldest_actionable_age_hours"] or 0) > 168 or
          (latest and latest["status"] == "DEGRADED")):
        status = "DEGRADED"
        reason = ("REVIEW_BLOCKED_CASES" if queue["review_blocked"] else
                  "ACTIONABLE_CASE_OLDER_THAN_7_DAYS" if
                  (queue["oldest_actionable_age_hours"] or 0) > 168 else
                  "LATEST_AUDIT_FINDINGS_DEGRADED")
    else:
        status = "HEALTHY"
        reason = "NO_OPERATIONAL_ALERT"
    normal = max(1, min(24, int(mode.get("normal_batches_per_run", 15))))
    catchup = max(1, min(24, int(mode.get("catchup_batches_per_run", 18))))
    per_batch = max(1, int(mode.get("max_cases_per_report", 4)))
    theoretical = catchup * per_batch if queue["actionable_review_pending"] > int(
        mode.get("catchup_pending_threshold", 40)) else normal * per_batch
    created_7d = conn.execute(
        """SELECT COUNT(*) FROM quality_evaluation_cases c
           LEFT JOIN quality_case_dispositions d ON d.case_id=c.case_id
           WHERE c.mode='EMERGING' AND c.created_at>=?
             AND (d.case_id IS NULL OR d.disposition='MUST_REVIEW'
                  OR (d.disposition='SAMPLE_REVIEW' AND d.sample_selected=1))""",
        ((point - timedelta(days=7)).isoformat(),)
    ).fetchone()[0]
    active_days = min(5, max(1, sum(row["created"] > 0 for row in days[:7])))
    incoming_active_day = created_7d / active_days if created_7d else 0.0
    net_theoretical = theoretical - incoming_active_day
    return {
        "enabled": bool(cfg.quality_oversight_cfg.get("enabled")),
        "scheduler_registered": bool(schedule.get("enabled")),
        "operational_status": status,
        "operational_reason": reason,
        "latest_report_status": latest["status"] if latest else None,
        "last_actual_run": job["last_started_at"] if job else None,
        "last_success": latest_success,
        "last_error": job["last_error"] if job else None,
        "queue": queue,
        "throughput": {
            "created_24h": queue["created_24h"],
            "attempted_24h": queue["attempted_24h"],
            "completed_24h": queue["completed_24h"],
            "failed_24h": queue["failed_24h"],
            "net_queue_change_24h": queue["net_queue_change_24h"],
            "successful_reports_24h": int(recent_successes["runs"] or 0),
            "avg_cases_per_report_24h": round(recent_successes["avg_cases"], 2)
            if recent_successes["avg_cases"] is not None else None,
            "backlog_growth_streak_days": growth_streak,
        },
        "capacity": {
            "normal_theoretical_cases_per_active_day": normal * per_batch,
            "catchup_theoretical_cases_per_active_day": catchup * per_batch,
            "current_theoretical_cases_per_active_day": theoretical,
            "incoming_cases_per_active_day_7d": round(incoming_active_day, 2),
            "estimated_days_to_clear_if_capacity_realized": round(
                queue["actionable_review_pending"] / net_theoretical, 1)
            if net_theoretical > 0 else None,
            "demonstrated_daily_capacity": None,
        },
    }
