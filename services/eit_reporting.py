"""Read-only EIT card and operating report."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from apscheduler.triggers.cron import CronTrigger

from services import eit_shadow, emerging_current_state, emerging_inflection_trading as eit
from services import quality_queue


def _load(value: Any, default: Any) -> Any:
    try:
        return json.loads(value) if value else default
    except (TypeError, ValueError):
        return default


def _schedule_window(cfg: Any, job_name: str, now: datetime) -> dict[str, str | None]:
    if job_name.startswith("eit_shadow_"):
        settings = cfg.emerging_inflection_trading_cfg.get("schedules") or {}
        if not settings.get("enabled"):
            return {"last_expected_run": None, "next_run": None}
        kind = job_name.removeprefix("eit_shadow_")
        tz = ZoneInfo(str(settings.get("timezone", "America/New_York")))
        if kind == "armed":
            interval = max(5, int(settings.get("armed_interval_minutes", 15)))
            trigger = CronTrigger(hour="9-16", minute=f"*/{interval}",
                                  day_of_week="mon-fri", timezone=tz)
        else:
            key = {"intake": "intake_time", "premarket": "premarket_time",
                   "postmarket": "postmarket_time", "weekly": "weekly_time"}[kind]
            hour, minute = map(int, str(settings.get(key, "00:00")).split(":"))
            trigger = CronTrigger(hour=hour, minute=minute,
                                  day_of_week=str(settings.get("weekly_day", "sat"))
                                  if kind == "weekly" else "mon-fri", timezone=tz)
    else:
        settings = cfg.quality_oversight_cfg.get("schedules") or {}
        kind = "collector" if job_name == "quality_outcome_collector" else "emerging"
        item = settings.get(kind) or {}
        if not cfg.quality_oversight_cfg.get("enabled") or not item.get("enabled"):
            return {"last_expected_run": None, "next_run": None}
        tz = ZoneInfo(str(settings.get("timezone", "America/New_York")))
        slots = [tuple(map(int, str(value).split(":"))) for value in
                 (item.get("times") or [item.get("time", "20:00")])]
        if len({minute for _, minute in slots}) != 1:
            return {"last_expected_run": None, "next_run": None}
        trigger = CronTrigger(hour=",".join(str(hour) for hour, _ in slots),
                              minute=slots[0][1],
                              day_of_week=str(item.get("days", "mon-fri")), timezone=tz)
    prior = now - timedelta(days=8)
    last = None
    cursor = trigger.get_next_fire_time(None, prior)
    while cursor and cursor <= now:
        last = cursor
        cursor = trigger.get_next_fire_time(cursor, cursor)
    return {"last_expected_run": last.astimezone(timezone.utc).isoformat()
            if last else None,
            "next_run": cursor.astimezone(timezone.utc).isoformat()
            if cursor else None}


def candidate_card(conn: Any, ticker: str, *, now: datetime | None = None) -> dict[str, Any]:
    point = now or datetime.now(timezone.utc)
    symbol = ticker.upper()
    row = conn.execute("SELECT * FROM eit_candidates WHERE ticker=?", (symbol,)).fetchone()
    source = emerging_current_state.get_current_ebd_candidate_state(conn, symbol, now=point)
    ebd = source.get("candidate") or {}
    pack = ebd.get("candidate_pack") or {}
    issuer = conn.execute(
        "SELECT common_name,legal_name FROM issuer_master WHERE issuer_id=?",
        (ebd.get("issuer_id") or (row["issuer_id"] if row else None),),
    ).fetchone()
    latest = conn.execute(
        """SELECT s.* FROM eit_setups s JOIN eit_candidates c ON c.id=s.candidate_id
           WHERE c.ticker=? AND s.status IN
             ('ARMED','ENTRY_READY','OPEN','PARTIAL','EXIT_PENDING')
           ORDER BY s.id DESC LIMIT 1""", (symbol,)
    ).fetchone()
    setup = dict(latest) if latest else {}
    snapshot_id = (setup.get("decision_snapshot_id") or
                   (row["decision_snapshot_id"] if row else None))
    snapshot = conn.execute(
        "SELECT payload_json FROM eit_decision_snapshots WHERE id=?",
        (snapshot_id,),
    ).fetchone() if snapshot_id else None
    snapshot_payload = _load(snapshot["payload_json"], {}) if snapshot else {}
    source_frozen = bool(snapshot_payload.get("source") and
                         snapshot_payload.get("regime") and
                         snapshot_payload.get("observed_at"))
    policies_frozen = (conn.execute(
        "SELECT COUNT(*) FROM eit_policy_trials WHERE setup_id=? AND policy IN ('A','B')",
        (setup["id"],),
    ).fetchone()[0] == 2) if setup else True
    setup_frozen = (bool(setup.get("technical_source_json") and
                         setup.get("cluster_snapshot_json") and
                         setup.get("event_json") and
                         setup.get("setup_policy_version") and
                         setup.get("reference_market_as_of")) and policies_frozen
                    if setup else True)
    reproducibility = ("FULL_POINT_IN_TIME" if source_frozen and setup_frozen else
                       "LEGACY_PARTIAL_REPRODUCIBILITY") if row else "N/A"
    event = _load(setup.get("event_json"), {})
    execution = _load(setup.get("execution_json"), {})
    permitted, execution_reason = eit_shadow.execution_gate(execution, symbol, point)
    clusters = _load(setup.get("cluster_snapshot_json"), []) or (
        _load(row["clusters_json"], []) if row else [])
    validation = _load(row["validation_json"], {}) if row else {}
    gaps = list(validation.get("missing") or [])
    last_business_agent = conn.execute(
        """SELECT created_at,status,error FROM agent_runs
           WHERE ticker=? AND agent_name='emerging_business_analyst'
           ORDER BY id DESC LIMIT 1""", (symbol,),
    ).fetchone()
    pending = {
        "research_decision": validation.get("research_decision") or
                             ("RESEARCH_INCOMPLETE" if gaps else "REVIEW_PENDING"),
        "blocker_type": validation.get("blocker_type"),
        "missing_evidence": gaps,
        "nonblocking_ebd_dossier_gaps": validation.get("ebd_dossier_gaps") or [],
        "failed_gates": source.get("hard_blockers") or [],
        "last_business_agent_attempt": dict(last_business_agent) if last_business_agent else None,
        "next_review_condition": validation.get("next_review_condition") or (
            "NEW_PRIMARY_EVIDENCE_OR_RESEARCH_COMPLETES_LISTED_GAPS"
            if gaps else "NEXT_EBD_REVIEW"),
        "stale_data": (not source.get("candidate_fresh") or
                       not source.get("screen_fresh")) if row else None,
        "expectations_missing": any("expectation" in str(item).lower()
                                    for item in gaps),
        "technical_setup": "NOT_EVALUATED_UNTIL_BUSINESS_VALIDATED"
        if row and row["status"] == "VALIDATION_PENDING" else
        ("ACTIVE" if setup else "NO_CURRENT_SETUP"),
        "event_risk": event.get("calendar_status") if setup else "NOT_YET_ASSESSED",
    } if row and row["status"] == "VALIDATION_PENDING" else None
    rejection = conn.execute(
        "SELECT reasons_json,observed_at FROM eit_rejections WHERE ticker=? ORDER BY id DESC LIMIT 1",
        (symbol,),
    ).fetchone()
    real = conn.execute(
        """SELECT p.id,p.status,p.actual_entry_price,p.actual_quantity,p.actual_entry_at
           FROM eit_positions p WHERE p.ticker=? ORDER BY p.id DESC LIMIT 1""",
        (symbol,),
    ).fetchone()
    financial_period = str((((pack.get("deterministic") or {}).get(
        "deep_research_dossier") or {}).get("financing_snapshot") or {}).get(
            "financial_period") or "")
    verified_later_capital_event = bool(financial_period) and any(
        item.get("metric") == "post_period_capital_event"
        and item.get("field_state") == "AVAILABLE"
        and (item.get("metadata") or {}).get("reconciliation_status") == "VERIFIED"
        and str(item.get("period") or "") > financial_period
        for item in pack.get("evidence_registry") or []
    )
    post_event_financial_gap = verified_later_capital_event or any(
        "post-period capital event" in str(item).lower()
        for item in validation.get("missing") or []
    )
    unverified_balance_sheet = any(
        "balance_sheet unverified" in str(item).lower()
        for item in validation.get("missing") or []
    )
    financial_narrative_blocked = post_event_financial_gap or unverified_balance_sheet
    return {
        "ticker": symbol,
        "company": (issuer["common_name"] or issuer["legal_name"] if issuer else None)
                   or (pack.get("quote") or {}).get("company_name")
                   or (pack.get("classification") or {}).get("company_name"),
        "eit_state": row["status"] if row else "NOT_IN_EIT",
        "ebd_state": source["state"],
        "business": {
            "business_inflection_score": row["business_score"] if row else None,
            "evidence_confidence": row["evidence_confidence"] if row else None,
            "what_changed": (
                "A dated EBD business-change assessment exists; the financial position "
                "requires reconciliation after a subsequent capital event."
                if post_event_financial_gap else
                None if unverified_balance_sheet else
                (ebd.get("discovery_review") or {}).get("reasoning_summary")
            ),
            "source_as_of": source.get("source_as_of"),
            "why_persist": (None if financial_narrative_blocked else
                            (ebd.get("analyst_review") or {}).get("thesis")),
            "market_may_miss": (None if financial_narrative_blocked or
                               (row and row["status"] == "VALIDATION_PENDING") else
                                validation.get("market_may_miss")),
            "financial_narrative_status": (
                "BLOCKED_POST_PERIOD_CAPITAL_EVENT" if post_event_financial_gap
                else "UNVERIFIED_BALANCE_SHEET" if unverified_balance_sheet
                else "AS_RECORDED"
            ),
            "major_contradiction": validation.get("missing") or
                                   (_load(rejection["reasons_json"], []) if rejection else None)
                                   or source.get("hard_blockers") or None,
        },
        "expectations": {
            "valuation_score": row["expectations_score"] if row else None,
            "estimate_revision_state": None,
            "crowding_narrative_state": None,
        },
        "trade": {
            "four_hour_data": "UNAVAILABLE",
            "four_hour_policy": "OPTIONAL_NO_SCORE_PENALTY",
            "setup_family": setup.get("family"), "horizon_days": setup.get("horizon_days"),
            "reference_price": setup.get("reference_price"),
            "reference_as_of": setup.get("reference_market_as_of"),
            "entry_zone": [setup.get("entry_low"), setup.get("entry_high")] if setup else None,
            "activation_trigger": setup.get("trigger_price"),
            "structural_invalidation": setup.get("invalidation_price"),
            "stop": setup.get("stop_price"), "tp1": setup.get("tp1"),
            "tp2": setup.get("tp2"), "runner_policy": "A: all trail; B: 25% at +2R, rest trail"
            if setup else None,
            "no_chase": setup.get("no_chase_price"), "expiry": setup.get("expiry_at"),
            "gross_rr": setup.get("gross_rr"),
        },
        "events": {
            "next_earnings": (event.get("next_earnings") or {}).get("event_date"),
            "days_to_earnings": event.get("days_until_earnings"),
            "material_milestone": event.get("next_material_milestone"),
            "hold_earnings": bool(setup.get("hold_earnings")) if setup else False,
            "hold_binary_event": bool(setup.get("hold_binary_event")) if setup else False,
        },
        "portfolio": {
            "primary_cluster": clusters[0] if clusters else None,
            "secondary_clusters": clusters[1:], "market_regime": setup.get("regime"),
            "planned_risk_r": 1 if setup else None,
            "planned_dollar_risk": setup.get("planned_risk_usd"),
            "cluster_heat_if_activated": _load(setup.get("cluster_heat_json"), {}).get(
                "cluster_heat_before_pct"),
            "total_heat_if_activated": _load(setup.get("cluster_heat_json"), {}).get(
                "total_heat_before_pct"),
        },
        "execution": {
            "underlying_market": "US_EQUITY" if setup else None,
            "permitted_venues": [execution.get("venue")] if execution.get("status") == "VERIFIED" else [],
            "synthetic_mapping": execution.get("status") or "NOT_VERIFIED",
            "funding_carry": execution.get("funding"),
            "corporate_actions": execution.get("split_method") or execution.get("corporate_actions_verified_at"),
            "tracking_quality": execution.get("tracking_verified_at"),
            "entry_ready_gate": "VERIFIED" if permitted else "EXECUTION_BLOCKED",
            "entry_ready_blocker": None if permitted else execution_reason,
        },
        "decision": ("ENTRY_READY" if setup.get("status") == "ENTRY_READY" else
                     "ARMED" if setup.get("status") == "ARMED" else
                     "VALIDATION_PENDING" if row and row["status"] == "VALIDATION_PENDING" else
                     "WATCH" if row and row["status"] == "VALIDATED_WATCH" else
                     row["status"] if row else "REJECTED_OR_NOT_INTAKEN"),
        "pending_reasons": pending,
        "research_decision": validation.get("research_decision"),
        "research_blocker_type": validation.get("blocker_type"),
        "research_next_review": validation.get("next_review_condition"),
        "nonblocking_ebd_dossier_gaps": validation.get("ebd_dossier_gaps") or [],
        "real_position": dict(real) if real else None,
        "source_candidate_id": row["ebd_candidate_id"] if row else None,
        "latest_rejection_as_of": rejection["observed_at"] if rejection else None,
        "decision_snapshot_id": snapshot_id,
        "reproducibility": reproducibility,
    }


def health(cfg: Any, conn: Any, *, now: datetime | None = None) -> dict[str, Any]:
    from services import eit_paper_pilot

    point = now or datetime.now(timezone.utc)
    jobs = {}
    for name in ("eit_shadow_intake", "eit_shadow_premarket", "eit_shadow_postmarket",
                 "eit_shadow_armed", "eit_shadow_weekly", "quality_emerging_auditor",
                 "quality_outcome_collector"):
        row = conn.execute(
            "SELECT last_started_at,last_success_at,last_failure_at,last_error FROM scheduler_job_health WHERE job_name=?",
            (name,),
        ).fetchone()
        receipt = conn.execute(
            """SELECT id,invocation_source,scheduled_at,actual_at,completed_at,
                      status,data_quality,candidates_read,state_changes,
                      setups_created,error FROM scheduler_invocation_receipts
               WHERE job_name=? ORDER BY id DESC LIMIT 1""", (name,),
        ).fetchone()
        jobs[name] = {**(dict(row) if row else {}),
                      "latest_receipt": dict(receipt) if receipt else None,
                      **_schedule_window(cfg, name, point)}
    modes = {row["kind"]: dict(row) for row in conn.execute(
        """SELECT r.* FROM eit_runs r JOIN
           (SELECT kind,MAX(id) AS latest_id FROM eit_runs GROUP BY kind) x
           ON x.latest_id=r.id"""
    )}
    counts = {row["status"]: row["n"] for row in conn.execute(
        "SELECT status,COUNT(*) AS n FROM eit_candidates GROUP BY status"
    )}
    setup_counts = {row["status"]: row["n"] for row in conn.execute(
        "SELECT status,COUNT(*) AS n FROM eit_setups GROUP BY status"
    )}
    capital = float(cfg.emerging_inflection_trading_cfg.get("shadow_reference_capital_usd") or 0)
    source_health = eit.regime_state(conn, cfg, now=point)
    portfolio = eit_shadow.portfolio_snapshot(
        conn, capital=capital, now=point,
        source_health=source_health["data_quality"], persist=False)
    performance = eit.weekly_review(conn)
    latest_report = conn.execute(
        "SELECT created_at,status,case_count FROM quality_mode_reports WHERE mode='EMERGING' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    quality = quality_queue.health(cfg, conn, now=point)
    pending = quality["queue"]["pending_total"]
    runtime = conn.execute(
        """SELECT pid,started_at,heartbeat_at,status FROM scheduler_runtime_builds
           WHERE process_role='scheduler' ORDER BY id DESC LIMIT 1"""
    ).fetchone()
    active_runtime_count = conn.execute(
        "SELECT COUNT(*) FROM scheduler_runtime_builds WHERE process_role='scheduler' AND status='RUNNING'"
    ).fetchone()[0]
    audit_job = jobs["quality_emerging_auditor"] or {}
    audit_success = audit_job.get("last_success_at")
    audit_failure = audit_job.get("last_failure_at")
    audit_status = quality["operational_status"]
    activation = eit_paper_pilot.latest_activation(conn)
    watched = [row["ticker"] for row in conn.execute(
        """SELECT ticker FROM eit_candidates
           WHERE status IN ('VALIDATION_PENDING','VALIDATED_WATCH','ARMED','ENTRY_READY')
           ORDER BY updated_at DESC LIMIT 12""")]
    event_freshness = {
        ticker: eit.event_context(cfg, conn, ticker, now=point)["calendar_fresh"]
        for ticker in watched
    }
    return {
        "version": eit.VERSION, "capital_permission": "NONE",
        "paper_pilot": {
            "active": eit.paper_pilot_active(cfg, conn),
            "version": (cfg.emerging_inflection_trading_cfg.get("paper_pilot") or {}).get("version"),
            "activated_at": activation.get("activated_at") if activation else None,
            "manifest_hash": activation.get("manifest_hash") if activation else None,
            "event_calendar_fresh_by_candidate": event_freshness,
            "broker_order_permission": "NONE",
        },
        "scheduler": jobs,
        "scheduler_runtime": {"latest": dict(runtime) if runtime else None,
                              "registered_eit_jobs": bool(cfg.emerging_inflection_trading_cfg.get(
                                  "schedules", {}).get("enabled")),
                              "active_runtime_records": active_runtime_count},
        "quality_auditor": {"operational_status": audit_status,
                            "pending_cases": pending,
                            "latest_report": dict(latest_report) if latest_report else None,
                            "health": jobs["quality_emerging_auditor"],
                            **quality},
        "latest_runs": {key: {"started_at": row["started_at"],
                              "completed_at": row["completed_at"],
                              "status": row["status"]} for key, row in modes.items()},
        "pipeline": {"research_queue": counts.get("RESEARCH_QUEUE", 0),
                     "validation_pending": counts.get("VALIDATION_PENDING", 0),
                     "validated_watch": counts.get("VALIDATED_WATCH", 0),
                     "armed": setup_counts.get("ARMED", 0),
                     "entry_ready": setup_counts.get("ENTRY_READY", 0),
                     "shadow_open": portfolio["shadow_open"],
                     "closed": portfolio["closed"],
                     "rejected": conn.execute(
                         "SELECT COUNT(DISTINCT ticker) FROM eit_rejections"
                     ).fetchone()[0],
                     "rejection_ledger_rows": conn.execute(
                         "SELECT COUNT(*) FROM eit_rejections"
                     ).fetchone()[0]},
        "risk": {**portfolio, "market_regime": source_health["state"],
                 "data_quality": source_health["data_quality"]},
        "performance": performance["policies"],
        "resolved_setups": min(performance["policies"]["A"]["resolved"],
                                performance["policies"]["B"]["resolved"]),
    }
