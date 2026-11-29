"""Eligibility, LLM review and Telegram rendering for quality oversight."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from typing import Any

from services import db, quality_health, quality_queue
from services.agents.quality_auditor_common import MODE_AGENTS, run_mode
from services.agents import system_improvement_coordinator

UTC = timezone.utc
SEVERITY_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


def _now() -> datetime:
    return datetime.now(UTC)


def _json(value: Any, fallback: Any) -> Any:
    try:
        return json.loads(value or "") if not isinstance(value, (dict, list)) else value
    except (TypeError, ValueError, json.JSONDecodeError):
        return fallback


def _hash(value: Any) -> str:
    body = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        point = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return point.astimezone(UTC) if point.tzinfo else point.replace(tzinfo=UTC)
    except (TypeError, ValueError):
        return None


def _mode_settings(cfg, mode: str) -> dict[str, Any]:
    modes = cfg.quality_oversight_cfg.get("modes", {}) or {}
    value = modes.get(mode.lower(), {}) or modes.get(mode.upper(), {}) or {}
    defaults = {
        "MOMENTUM": {"min_new_cases": 8, "min_terminal_cases": 3,
                     "max_wait_hours": 24, "max_cases_per_report": 36},
        "SWING": {"min_new_cases": 6, "min_terminal_cases": 2,
                  "max_wait_hours": 36, "max_cases_per_report": 32},
        "OPPORTUNITY": {"min_new_cases": 4, "min_terminal_cases": 2,
                        "max_wait_hours": 48, "max_cases_per_report": 28},
        "CORE": {"min_new_cases": 3, "min_terminal_cases": 0,
                 "max_wait_hours": 120, "max_cases_per_report": 24},
        "EMERGING": {"min_new_cases": 3, "min_terminal_cases": 1,
                     "max_wait_hours": 120, "max_cases_per_report": 24},
    }
    return {**defaults[mode], **value}


def _eligible(cfg, rows: list[Any], mode: str, *, force: bool,
              urgent_case_ids: set[str] | None = None) -> tuple[bool, str]:
    if force:
        return bool(rows), "forced" if rows else "no_pending_cases"
    if not rows:
        return False, "no_pending_cases"
    settings = _mode_settings(cfg, mode)
    urgent_ids = urgent_case_ids or set()
    urgent = sum(
        str(row["severity"]).upper() in {"HIGH", "CRITICAL"}
        or str(row["case_id"]) in urgent_ids
        for row in rows
    )
    terminal = sum(bool(row["terminal"]) for row in rows)
    oldest = min((_parse_time(row["created_at"]) for row in rows), default=None)
    age_hours = ((_now() - oldest).total_seconds() / 3600.0) if oldest else 0.0
    if urgent:
        return True, f"urgent_cases={urgent}"
    if len(rows) >= int(settings["min_new_cases"]):
        return True, f"case_threshold={len(rows)}"
    min_terminal = int(settings.get("min_terminal_cases", 0))
    if min_terminal and terminal >= min_terminal:
        return True, f"terminal_threshold={terminal}"
    if age_hours >= float(settings["max_wait_hours"]):
        return True, f"age_threshold={age_hours:.1f}h"
    return False, (
        f"waiting cases={len(rows)}/{settings['min_new_cases']} "
        f"terminal={terminal}/{min_terminal} age={age_hours:.1f}/{settings['max_wait_hours']}h"
    )


def _case_payload(row: Any) -> dict[str, Any]:
    classification = str(row["classification"] or "").upper()
    lifecycle_terminal = classification in {
        "EXPIRED", "INVALIDATED", "CANCELLED", "HORIZON_EXPIRED",
        "SESSION_EXPIRED", "STOP_HIT", "TP1_HIT", "AMBIGUOUS_SAME_BAR",
        "TRIGGER_NOT_REACHED", "CONDITIONS_NOT_MET",
    }
    return {
        "case_id": row["case_id"], "created_at": row["created_at"],
        "mode": row["mode"], "case_type": row["case_type"],
        "entity_type": row["entity_type"], "entity_id": row["entity_id"],
        "ticker": row["ticker"], "severity": row["severity"],
        "terminal": bool(row["terminal"]) or lifecycle_terminal,
        "measurement_quality": row["measurement_quality"],
        "classification": row["classification"], "source_as_of": row["source_as_of"],
        "metrics": _compact_case_value(_json(row["metrics_json"], {})),
        "evidence": _compact_case_value(_json(row["evidence_json"], {})),
        "agent_trace": _compact_case_value(_json(row["agent_trace_json"], {})),
    }


_CASE_NOISE_KEYS = {
    "business_description", "raw_headlines", "source_payload", "source_payload_json",
    "prompt", "response", "request_hash", "fingerprint", "thesis_fingerprint",
}


def _compact_case_value(value: Any, *, depth: int = 0,
                        max_depth: int = 6, max_list: int = 8,
                        max_string: int = 420) -> Any:
    """Keep audit evidence useful without replaying complete production payloads."""
    if depth >= max_depth:
        if isinstance(value, dict):
            return {"_summary": f"{len(value)} nested fields omitted"}
        if isinstance(value, list):
            return [f"{len(value)} nested items omitted"]
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        for key, item in value.items():
            if str(key).lower() in _CASE_NOISE_KEYS:
                continue
            output[str(key)] = _compact_case_value(
                item, depth=depth + 1, max_depth=max_depth,
                max_list=max_list, max_string=max_string,
            )
        return output
    if isinstance(value, list):
        compacted = [
            _compact_case_value(
                item, depth=depth + 1, max_depth=max_depth,
                max_list=max_list, max_string=max_string,
            )
            for item in value[:max_list]
        ]
        if len(value) > max_list:
            compacted.append({"_omitted_items": len(value) - max_list})
        return compacted
    if isinstance(value, str) and len(value) > max_string:
        return value[:max_string] + " [TRUNCATED_FOR_AUDIT]"
    return value


def _recovery_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce a smaller retry packet while retaining every source case id."""
    output = []
    for case in cases:
        row = dict(case)
        row["metrics"] = _compact_case_value(
            case.get("metrics") or {}, max_depth=4, max_list=4, max_string=220,
        )
        row["evidence"] = _compact_case_value(
            case.get("evidence") or {}, max_depth=4, max_list=4, max_string=220,
        )
        row["agent_trace"] = _compact_case_value(
            case.get("agent_trace") or {}, max_depth=4, max_list=4, max_string=220,
        )
        output.append(row)
    return output


def _emerging_audit_summary(case: dict[str, Any]) -> dict[str, Any]:
    """Keep the EBD evidence identifiers and decision chain within the audit cap."""
    row = dict(case)
    evidence = case.get("evidence") or {}
    if case.get("case_type") == "ATTRIBUTION":
        baseline = evidence.get("baseline") or {}
        metrics = case.get("metrics") or {}
        row["evidence"] = {
            "baseline": {key: baseline.get(key) for key in (
                "as_of", "decision", "state", "thesis_status", "price",
                "revenue", "free_cash_flow", "market_cap", "enterprise_value",
                "business_discovery_score", "evidence_quality_score",
            ) if baseline.get(key) is not None},
            "baseline_evidence_ids": list(baseline.get("evidence_ids") or [])[:8],
            "horizon_days": evidence.get("horizon_days"),
            "original_decision": evidence.get("original_decision"),
            "original_state": evidence.get("original_state"),
        }
        row["metrics"] = {key: metrics.get(key) for key in (
            "evaluation_completeness", "initial_price", "current_price",
            "price_change_pct", "maximum_drawdown_pct",
            "business_thesis_still_valid", "current_thesis_status",
            "fundamental_metric_changes", "milestones_achieved",
            "valuation_change_available",
        ) if metrics.get(key) is not None}
        row["measurement_note"] = (
            "FULL describes attribution measurement, not original research-dossier completeness."
        )
        row["agent_trace"] = {"runs": [{key: run.get(key) for key in
            ("agent_name", "status", "fallback_used")}
            for run in ((case.get("agent_trace") or {}).get("runs") or [])[:3]]}
        return row
    pack = evidence.get("candidate_pack") or {}
    det = pack.get("deterministic") or {}
    discovery = evidence.get("discovery_review") or {}
    analyst = evidence.get("analyst_review") or {}
    classification = pack.get("classification") or {}
    change = det.get("change_detector") or {}
    row["evidence"] = {
        "evidence_ids": (evidence.get("evidence_ids") or [])[:4],
        "counterevidence_ids": (evidence.get("counterevidence_ids") or [])[:2],
        "discovery_review": {key: discovery.get(key) for key in
                             ("business_change", "change_type", "materiality",
                              "causal_confidence", "fallback", "reasoning_summary")},
        "analyst_review": {key: analyst.get(key) for key in
                           ("decision", "fallback", "label", "thesis")},
        "candidate_pack": {
            "as_of": pack.get("as_of"), "eligibility": pack.get("eligibility"),
            "classification": {key: classification.get(key) for key in
                               ("sector", "industry", "cluster", "status")},
            "hard_blockers": det.get("hard_blockers"),
            "change_detector": {key: change.get(key) for key in
                                ("score", "status", "confirmed")},
        },
    }
    for key in ("discovery_review", "analyst_review"):
        for field, value in row["evidence"][key].items():
            if isinstance(value, str) and len(value) > 180:
                row["evidence"][key][field] = value[:180] + " [TRUNCATED_FOR_AUDIT]"
    row["agent_trace"] = {
        "runs": [{key: run.get(key) for key in
                  ("agent_name", "status", "fallback_used")}
                 for run in ((case.get("agent_trace") or {}).get("runs") or [])[:3]],
    }
    return row


def _bounded_cases(cfg, rows: list[Any], mode: str, budget_state: str,
                   integrity_severity: dict[str, str] | None = None) -> list[dict[str, Any]]:
    settings = _mode_settings(cfg, mode)
    limit = int(settings["max_cases_per_report"])
    if budget_state == "WARNING":
        limit = max(8, limit // 2)
    if budget_state == "CONSERVATION":
        linked = integrity_severity or {}
        rows = [
            row for row in rows
            if str(row["severity"]).upper() in {"HIGH", "CRITICAL"}
            or str(row["case_id"]) in linked
        ]
        limit = min(limit, 12)
    if mode == "EMERGING" and len(rows) > limit:
        # Historic backlog must not hide today's EBD failures for weeks.
        oldest = rows[:max(limit // 2, 1)]
        newest = list(reversed(rows[-(limit - len(oldest)):]))
        rows = [item for pair in zip(oldest, newest) for item in pair]
        rows.extend(oldest[len(newest):])
        rows.extend(newest[len(oldest):])
    max_chars = int(cfg.quality_oversight_cfg.get("max_payload_chars", 28000))
    selected: list[dict[str, Any]] = []
    for row in rows:
        if len(selected) >= limit:
            break
        candidate = _case_payload(row)
        if mode == "EMERGING":
            candidate = _emerging_audit_summary(candidate)
        linked_severity = (integrity_severity or {}).get(str(row["case_id"]))
        if linked_severity and SEVERITY_ORDER.get(linked_severity, 0) > SEVERITY_ORDER.get(
                candidate["severity"], 0):
            candidate["severity"] = linked_severity
        probe = json.dumps([*selected, candidate], ensure_ascii=False, default=str)
        if len(probe) > max_chars:
            if mode != "EMERGING":
                # Preserve oversized cases as pending, but do not let a single
                # oversized first item starve all subsequent auditable cases.
                continue
            for key in ("metrics", "evidence", "agent_trace"):
                candidate[key] = _compact_case_value(
                    candidate[key], max_depth=2, max_list=2, max_string=120,
                )
            probe = json.dumps([*selected, candidate], ensure_ascii=False, default=str)
            if len(probe) > max_chars:
                continue
        selected.append(candidate)
    return selected


def _aggregate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    classifications: dict[str, int] = {}
    measurement: dict[str, int] = {}
    agent_status: dict[str, int] = {}
    for case in cases:
        classifications[case["classification"]] = classifications.get(case["classification"], 0) + 1
        measurement[case["measurement_quality"]] = measurement.get(case["measurement_quality"], 0) + 1
        for run in (case.get("agent_trace") or {}).get("runs") or []:
            key = f"{run.get('agent_name')}:{run.get('status')}"
            agent_status[key] = agent_status.get(key, 0) + 1
    return {
        "classifications": classifications, "measurement_quality": measurement,
        "agent_status": agent_status,
        "terminal_count": sum(bool(case["terminal"]) for case in cases),
        "high_or_critical_count": sum(case["severity"] in {"HIGH", "CRITICAL"} for case in cases),
    }


def _sanitize_findings(output: dict[str, Any], case_ids: set[str]) -> dict[str, Any]:
    sanitized = dict(output)
    findings = []
    for finding in output.get("findings") or []:
        row = dict(finding)
        raw_confidence = float(row.get("confidence") or 0.0)
        row["confidence"] = (
            raw_confidence * 100.0 if 0.0 <= raw_confidence <= 1.0
            else raw_confidence
        )
        row["case_ids"] = [value for value in row.get("case_ids") or [] if value in case_ids]
        if row.get("finding_code") != "NO_ISSUE" and not row["case_ids"]:
            row["action"] = "OBSERVE"
            row["confidence"] = min(float(row.get("confidence") or 0), 40.0)
            row["summary"] = "No valid source case remained after grounding. " + str(row["summary"])
        findings.append(row)
    sanitized["findings"] = findings
    sanitized["do_not_auto_apply"] = True
    return sanitized


def _max_severity(findings: list[dict[str, Any]]) -> str:
    return max(
        (str(row.get("severity") or "LOW").upper() for row in findings),
        key=lambda value: SEVERITY_ORDER.get(value, 0), default="LOW",
    )


def render_mode_report(report: dict[str, Any]) -> str:
    lines = [
        f"QUALITY AUDIT · {report['mode']} (not a trade signal)",
        f"Status: {report.get('status') or 'UNKNOWN'}",
        f"Cases: {report['case_count']} · Terminal: {report['terminal_count']} · Severity: {report['severity']}",
        str(report.get("summary") or "")[:800],
    ]
    for finding in (report.get("findings") or [])[:5]:
        lines.append(
            f"\n[{finding['severity']}] {finding['title']}\n"
            f"{finding['summary'][:500]}\n"
            f"Action: {finding['action']} · Confidence {float(finding['confidence']):.0f}% · "
            f"Sample {finding['sample_size']}"
        )
    if report.get("data_gaps"):
        lines.append("\nData gaps: " + "; ".join(report["data_gaps"][:4]))
    lines.append("\nAdvisory only. No config/code change. Automatic trades = 0.")
    return "\n".join(lines)[:3900]


def _send(cfg, text: str) -> bool:
    if not cfg.is_telegram_ready():
        return False
    from services import digest
    return bool(digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, text))


def run_mode_report(cfg, conn, mode: str, *, client=None, force: bool = False,
                    send: bool = False, fresh_first: bool = False,
                    max_calls: int = 2) -> dict[str, Any]:
    normalized = mode.upper()
    if max_calls < 1:
        return {"status": "call_limit", "mode": normalized, "calls": 0,
                "automatic_trades": 0}
    if normalized not in MODE_AGENTS:
        raise ValueError(f"unsupported quality mode: {mode}")
    from services import mode_lifecycle
    if mode_lifecycle.is_archived(cfg, normalized):
        return {"status": "archived", "mode": normalized, "calls": 0,
                "cost_usd": 0.0, "automatic_trades": 0}
    if not cfg.quality_oversight_cfg.get("enabled", False):
        return {"status": "disabled", "mode": normalized, "calls": 0}
    if normalized == "CORE":
        # The retired v3.3 allocation queue remains in history; IG-QS audits
        # only the current journal decisions and current pipeline failures.
        all_rows = conn.execute(
            """SELECT * FROM quality_evaluation_cases
                WHERE mode='CORE' AND status='PENDING'
                  AND case_type IN ('IG_QS_DECISION','PIPELINE_HEALTH')
                ORDER BY CASE severity WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2
                      WHEN 'MEDIUM' THEN 3 ELSE 4 END, created_at ASC LIMIT 1000"""
        ).fetchall()
    elif normalized == "EMERGING":
        from services import quality_rationalization
        quality_rationalization.promote_new_priorities(conn)
        all_rows = conn.execute(
            """SELECT c.* FROM quality_evaluation_cases c
               LEFT JOIN quality_case_dispositions d ON d.case_id=c.case_id
               WHERE c.mode='EMERGING' AND c.status IN ('PENDING','RETRY')
                 AND (d.case_id IS NULL OR d.disposition='MUST_REVIEW'
                      OR (d.disposition='SAMPLE_REVIEW' AND d.sample_selected=1))
               ORDER BY c.terminal DESC,c.created_at ASC LIMIT 1000"""
        ).fetchall()
    else:
        all_rows = db.quality_cases(conn, mode=normalized, status="PENDING", limit=1000)
    integrity_severity: dict[str, str] = {}
    for alert in conn.execute(
        """SELECT source_case_id,severity FROM quality_integrity_alerts
            WHERE status='OPEN' AND mode=? AND source_case_id IS NOT NULL""",
        (normalized,),
    ).fetchall():
        case_id = str(alert["source_case_id"])
        severity = str(alert["severity"] or "LOW").upper()
        if SEVERITY_ORDER.get(severity, 0) > SEVERITY_ORDER.get(
                integrity_severity.get(case_id, "LOW"), 0):
            integrity_severity[case_id] = severity
    eligible, reason = _eligible(
        cfg, all_rows, normalized, force=force,
        urgent_case_ids=set(integrity_severity),
    )
    if not eligible:
        return {"status": "not_due", "mode": normalized, "reason": reason,
                "pending": len(all_rows), "calls": 0, "automatic_trades": 0}
    budget = quality_health.quality_budget_status(cfg, conn)
    if budget["state"] == "EXHAUSTED":
        return {"status": "budget_exhausted", "mode": normalized,
                "budget": budget, "calls": 0, "automatic_trades": 0}
    if (normalized == "EMERGING" and budget["state"] == "CONSERVATION"
            and not any(row["severity"] in {"HIGH", "CRITICAL"}
                        or row["case_id"] in integrity_severity for row in all_rows)):
        return {"status": "deferred_by_budget", "mode": normalized,
                "budget": budget, "calls": 0, "automatic_trades": 0}
    batch_id = None
    if normalized == "EMERGING":
        batch_id, all_rows = quality_queue.claim(
            conn, limit=int(_mode_settings(cfg, normalized)["max_cases_per_report"]),
            fresh_first=fresh_first,
        )
        if not all_rows:
            return {"status": "no_claimable_cases", "mode": normalized,
                    "pending": db.quality_pending_case_count(conn, normalized),
                    "calls": 0, "automatic_trades": 0}
    cases = _bounded_cases(
        cfg, all_rows, normalized, budget["state"], integrity_severity,
    )
    if not cases or (batch_id and len(cases) != len(all_rows)):
        if batch_id:
            quality_queue.release(conn, batch_id, error_class="MODEL_INPUT",
                                  error="bounded payload omitted a claimed case")
        return {"status": "no_cases_fit_payload" if all_rows else "no_pending_cases",
                "mode": normalized,
                "reason": "pending cases exceed the configured payload limit" if all_rows
                          else "no pending cases",
                "pending": len(all_rows), "budget": budget,
                "calls": 0, "automatic_trades": 0}
    aggregate = _aggregate(cases)
    payload = {
        "mode": normalized,
        "period_start": min(case.get("source_as_of") or case["created_at"] for case in cases),
        "period_end": max(case.get("source_as_of") or case["created_at"] for case in cases),
        "required_case_ids": [case["case_id"] for case in cases],
        "collector_version": "quality_outcomes_v1",
        "eligibility_reason": reason, "aggregate": aggregate,
        "cases": cases,
        "invariants": {
            "automatic_trades": 0, "manual_confirmation_required": True,
            "report_only": True, "no_code_or_config_mutation": True,
        },
    }
    result = run_mode(
        cfg, conn, normalized, payload, client=client,
        job_name=f"quality_{normalized.lower()}",
    )
    calls = int(result.get("calls") or 1)
    total_cost = float(result.get("cost_usd") or 0.0)
    recoverable = {"TIMEOUT", "TRUNCATED", "INVALID_JSON", "SCHEMA_ERROR", "API_ERROR"}
    if (calls < max_calls and str(result.get("status") or "").upper() in recoverable
            and bool(cfg.quality_oversight_cfg.get("llm", {}).get(
                "recovery_attempt_enabled", True
            ))):
        recovery_payload = dict(payload)
        recovery_payload["cases"] = _recovery_cases(cases)
        recovery_payload["recovery_context"] = (
            "The first bounded audit call failed. Return the same concise schema; "
            "group repeated root causes and do not restate every case. "
            "Each finding permits at most six case_ids and six evidence_refs."
        )
        recovery_payload["aggregate"] = _aggregate(recovery_payload["cases"])
        retry = run_mode(
            cfg, conn, normalized, recovery_payload, client=client,
            job_name=f"quality_{normalized.lower()}_recovery",
            recovery=True,
        )
        calls += int(retry.get("calls") or 1)
        total_cost += float(retry.get("cost_usd") or 0.0)
        if str(retry.get("status") or "").upper() in {
            "OK", "INSUFFICIENT_DATA", "DEGRADED",
        }:
            result = retry
    if str(result.get("status")).upper() not in {"OK", "INSUFFICIENT_DATA", "DEGRADED"}:
        if batch_id:
            quality_queue.release(
                conn, batch_id, error_class="TRANSIENT" if
                str(result.get("status") or "").upper() in {"TIMEOUT", "API_ERROR", "RATE_LIMIT"}
                else "MODEL_OUTPUT", error=str(result.get("error") or result.get("status")),
            )
        return {**result, "mode": normalized, "calls": calls,
                "cost_usd": total_cost, "automatic_trades": 0}
    result = _sanitize_findings(result, {case["case_id"] for case in cases})
    reviews = result.get("case_reviews") or []
    if batch_id and ({str(row.get("case_id")) for row in reviews}
                     != {case["case_id"] for case in cases}
                     or len(reviews) != len(cases)):
        quality_queue.release(conn, batch_id, error_class="MODEL_OUTPUT",
                              error="auditor did not attest to every supplied case")
        return {"status": "incomplete_case_reviews", "mode": normalized,
                "calls": calls, "cost_usd": total_cost, "automatic_trades": 0}
    fingerprint = _hash({
        "mode": normalized, "case_ids": sorted(case["case_id"] for case in cases),
        "auditor_contract": "v1.7" if batch_id else "legacy",
        **({} if batch_id else {"findings": result.get("findings") or []}),
    })
    report_id = "qr_" + fingerprint[:24]
    report = {
        "report_id": report_id, "period_start": payload["period_start"],
        "period_end": payload["period_end"], "mode": normalized,
        "status": result["status"], "case_count": len(cases),
        "terminal_count": aggregate["terminal_count"],
        "severity": _max_severity(result.get("findings") or []),
        "summary": result["summary"], "findings": result.get("findings") or [],
        "positives": result.get("positive_observations") or [],
        "data_gaps": result.get("data_gaps") or [],
        "metrics": {**aggregate, "confidence": result.get("confidence"),
                    "budget_state": budget["state"], "eligibility_reason": reason},
        "source_agent_run_id": result.get("agent_run_id"), "fingerprint": fingerprint,
    }
    if batch_id:
        stored_id, created = quality_queue.complete(conn, batch_id, report, reviews)
    else:
        stored_id, created = db.save_quality_mode_report(conn, report)
        db.mark_quality_cases_reported(
            conn, [case["case_id"] for case in cases], stored_id,
        )
    report["report_id"] = stored_id
    shadow = bool(cfg.quality_oversight_cfg.get("shadow_mode", True))
    stored_row = conn.execute(
        "SELECT telegram_sent FROM quality_mode_reports WHERE report_id=?",
        (stored_id,),
    ).fetchone()
    already_sent = bool(stored_row and stored_row["telegram_sent"])
    should_send = bool(send and not already_sent and not shadow
                       and cfg.quality_oversight_cfg.get("send_telegram", True))
    if should_send and _send(cfg, render_mode_report(report)):
        db.mark_quality_report_sent(conn, stored_id)
        report["telegram_sent"] = True
    else:
        report["telegram_sent"] = False
    return {
        "status": "ok", "mode": normalized, "report": report,
        "new_report": created, "calls": calls, "cost_usd": total_cost,
        "budget": budget, "shadow_mode": shadow, "automatic_trades": 0,
    }


def _report_payload(row: Any) -> dict[str, Any]:
    return {
        "report_id": row["report_id"], "created_at": row["created_at"],
        "mode": row["mode"], "status": row["status"], "severity": row["severity"],
        "case_count": row["case_count"], "terminal_count": row["terminal_count"],
        "summary": row["summary"], "findings": _json(row["findings_json"], []),
        "positives": _json(row["positives_json"], []),
        "data_gaps": _json(row["data_gaps_json"], []),
        "metrics": _json(row["metrics_json"], {}),
    }


def _proposal_payload(row: Any) -> dict[str, Any]:
    return {
        "proposal_id": row["proposal_id"], "created_at": row["created_at"],
        "updated_at": row["updated_at"], "mode": row["mode"],
        "proposal_type": row["proposal_type"], "severity": row["severity"],
        "status": row["status"], "confidence": row["confidence"],
        "sample_size": row["sample_size"], "recurrence_count": row["recurrence_count"],
        "first_seen": row["first_seen"], "last_seen": row["last_seen"],
        "title": row["title"], "observed_behavior": row["observed_behavior"],
        "expected_behavior": row["expected_behavior"], "root_cause": row["root_cause"],
        "proposed_change": row["proposed_change"],
        "explicit_non_goals": _json(row["explicit_non_goals_json"], []),
        "evidence_ids": _json(row["evidence_ids_json"], []),
        "source_case_ids": _json(row["source_case_ids_json"], []),
        "source_report_ids": _json(row["source_report_ids_json"], []),
        "suspected_modules": _json(row["suspected_modules_json"], []),
        "safety_impact": row["safety_impact"],
        "expected_metric_change": row["expected_metric_change"],
        "required_tests": _json(row["required_tests_json"], []),
        "replay_cases": _json(row["replay_cases_json"], []),
        "rollback_plan": row["rollback_plan"],
        "validation_window": row["validation_window"],
        "developer_prompt": row["developer_prompt"],
        "do_not_auto_apply": bool(row["do_not_auto_apply"]),
    }


def _coordinator_report_payload(report: dict[str, Any]) -> dict[str, Any]:
    findings = []
    for finding in (report.get("findings") or [])[:3]:
        findings.append({
            "finding_code": finding.get("finding_code"),
            "severity": finding.get("severity"),
            "title": str(finding.get("title") or "")[:120],
            "summary": str(finding.get("summary") or "")[:220],
            "root_cause": str(finding.get("root_cause") or "")[:180],
            "action": finding.get("action"),
            "confidence": finding.get("confidence"),
            "sample_size": finding.get("sample_size"),
            "case_ids": list(finding.get("case_ids") or [])[:8],
        })
    metrics = report.get("metrics") or {}
    return {
        "report_id": report.get("report_id"),
        "created_at": report.get("created_at"),
        "mode": report.get("mode"),
        "severity": report.get("severity"),
        "case_count": report.get("case_count"),
        "terminal_count": report.get("terminal_count"),
        "summary": str(report.get("summary") or "")[:360],
        "findings": findings,
        "positives": [str(item)[:160] for item in (report.get("positives") or [])[:2]],
        "data_gaps": [str(item)[:140] for item in (report.get("data_gaps") or [])[:3]],
        "metrics": {
            "high_or_critical_count": metrics.get("high_or_critical_count"),
            "agent_status": metrics.get("agent_status"),
            "budget_state": metrics.get("budget_state"),
        },
    }


def render_proposal(item: dict[str, Any]) -> str:
    return (
        f"SYSTEM IMPROVEMENT PROPOSAL · {item['severity']}\n"
        f"{item['title']}\nMode: {item['mode']} · Confidence {float(item['confidence']):.0f}% "
        f"· Sample {item['sample_size']}\n\n"
        f"Observed: {item['observed_behavior'][:650]}\n\n"
        f"Proposed: {item['proposed_change'][:650]}\n\n"
        f"Validation: {item['validation_window'][:350]}\n"
        "Human approval and developer implementation required. Automatic trades = 0."
    )[:3900]


def send_unsent_notifications(cfg, conn, *, send: bool = False,
                              limit: int = 20) -> dict[str, Any]:
    """Deliver already persisted quality artifacts without spending LLM calls."""
    if not cfg.quality_oversight_cfg.get("enabled", False):
        return {"status": "disabled", "calls": 0, "automatic_trades": 0}
    if not cfg.quality_oversight_cfg.get("send_telegram", True):
        return {"status": "telegram_disabled", "calls": 0, "automatic_trades": 0}
    reports = conn.execute(
        """SELECT * FROM quality_mode_reports
            WHERE telegram_sent=0
            ORDER BY created_at ASC
            LIMIT ?""",
        (max(int(limit), 1),),
    ).fetchall()
    remaining = max(int(limit) - len(reports), 0)
    proposals = conn.execute(
        """SELECT * FROM improvement_proposals
            WHERE telegram_sent=0
              AND status NOT IN ('CLOSED','REJECTED','DUPLICATE')
            ORDER BY CASE severity WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2
                          WHEN 'MEDIUM' THEN 3 ELSE 4 END,
                     updated_at ASC
            LIMIT ?""",
        (max(remaining, 0),),
    ).fetchall() if remaining else []
    sent_reports = 0
    sent_proposals = 0
    if send:
        for row in reports:
            report = _report_payload(row)
            if _send(cfg, render_mode_report(report)):
                db.mark_quality_report_sent(conn, row["report_id"])
                sent_reports += 1
        for row in proposals:
            proposal = _proposal_payload(row)
            if _send(cfg, render_proposal(proposal)):
                db.mark_improvement_proposal_sent(conn, row["proposal_id"])
                sent_proposals += 1
    return {
        "status": "ok",
        "pending_reports": len(reports),
        "pending_proposals": len(proposals),
        "sent_reports": sent_reports,
        "sent_proposals": sent_proposals,
        "send": bool(send),
        "calls": 0,
        "automatic_trades": 0,
    }


def run_coordinator(cfg, conn, *, client=None, force: bool = False,
                    send: bool = False) -> dict[str, Any]:
    if not cfg.quality_oversight_cfg.get("enabled", False):
        return {"status": "disabled", "calls": 0}
    days = max(int(cfg.quality_oversight_cfg.get("coordinator_lookback_days", 14)), 1)
    since = (_now() - timedelta(days=days)).isoformat(timespec="seconds")
    rows = db.quality_reports(conn, since=since, limit=100)
    if not rows:
        return {"status": "not_due", "reason": "no_quality_reports", "calls": 0}
    from services import mode_lifecycle
    all_reports = [
        _report_payload(row) for row in reversed(rows)
        if not mode_lifecycle.is_archived(cfg, str(row["mode"]))
    ]
    if not all_reports:
        return {"status": "not_due", "reason": "no_active_mode_quality_reports",
                "calls": 0, "automatic_trades": 0}
    actionable = [
        report for report in all_reports
        if report["severity"] in {"HIGH", "CRITICAL"}
        or any(f.get("action") == "CREATE_PROPOSAL" for f in report["findings"])
    ]
    minimum = int(cfg.quality_oversight_cfg.get("coordinator_min_reports", 2))
    if not force and len(actionable) < minimum:
        return {"status": "not_due", "reason": f"actionable_reports={len(actionable)}/{minimum}",
                "calls": 0, "automatic_trades": 0}

    quality_cfg = cfg.quality_oversight_cfg
    max_reports = max(int(quality_cfg.get("coordinator_max_reports", 10)), 1)
    prioritized = sorted(
        all_reports,
        key=lambda report: (
            report in actionable,
            report["severity"] in {"HIGH", "CRITICAL"},
            report["created_at"],
        ),
        reverse=True,
    )
    selected_ids = {report["report_id"] for report in prioritized[:max_reports]}
    reports = sorted(
        [report for report in all_reports if report["report_id"] in selected_ids],
        key=lambda report: report["created_at"],
    )
    budget = quality_health.quality_budget_status(cfg, conn)
    if budget["state"] in {"CONSERVATION", "EXHAUSTED"} and not any(
            report["severity"] == "CRITICAL" for report in reports):
        return {"status": "deferred_by_budget", "budget": budget,
                "calls": 0, "automatic_trades": 0}
    source_case_ids = {
        case_id for report in reports for finding in report["findings"]
        for case_id in finding.get("case_ids") or []
    }
    payload = {
        "period_start": reports[0]["created_at"],
        "period_end": reports[-1]["created_at"],
        "quality_reports": [_coordinator_report_payload(report) for report in reports],
        "open_integrity_alerts": [
            {"mode": row["mode"], "severity": row["severity"],
             "title": str(row["title"] or "")[:140],
             "message": str(row["message"] or "")[:300],
             "source_case_id": row["source_case_id"]}
            for row in db.unsent_quality_integrity_alerts(conn, 12)
            if not mode_lifecycle.is_archived(cfg, str(row["mode"]))],
        "existing_open_proposals": [
            {"proposal_id": row["proposal_id"], "mode": row["mode"],
             "proposal_type": row["proposal_type"], "severity": row["severity"],
             "status": row["status"], "title": str(row["title"] or "")[:140],
             "root_cause": str(row["root_cause"] or "")[:220],
             "fingerprint": row["fingerprint"]}
            for row in db.improvement_proposals(conn, limit=12)
            if (row["status"] not in {"CLOSED", "REJECTED", "DUPLICATE"}
                and not mode_lifecycle.is_archived(cfg, str(row["mode"])))
        ],
        "invariants": {
            "automatic_trades": 0, "manual_confirmation_required": True,
            "never_auto_apply": True,
        },
    }
    max_chars = max(int(quality_cfg.get("coordinator_max_payload_chars", 14000)), 2000)
    while len(json.dumps(payload, ensure_ascii=False, default=str)) > max_chars \
            and payload["open_integrity_alerts"]:
        payload["open_integrity_alerts"].pop()
    while len(json.dumps(payload, ensure_ascii=False, default=str)) > max_chars \
            and payload["existing_open_proposals"]:
        payload["existing_open_proposals"].pop()
    while len(json.dumps(payload, ensure_ascii=False, default=str)) > max_chars and len(reports) > 1:
        reports.pop(0)
        payload["quality_reports"] = [
            _coordinator_report_payload(report) for report in reports
        ]
        payload["period_start"] = reports[0]["created_at"]
    result = system_improvement_coordinator.run(cfg, conn, payload, client=client)
    if str(result.get("status")).upper() not in {"OK", "INSUFFICIENT_EVIDENCE", "DEGRADED"}:
        return {**result, "automatic_trades": 0}
    created_items = []
    skipped = []
    report_ids = {report["report_id"] for report in reports}
    min_calibration_sample = int(
        cfg.quality_oversight_cfg.get("min_filter_calibration_sample", 20)
    )
    for draft in result.get("proposals") or []:
        item = dict(draft)
        if item["proposal_type"] == "NO_CHANGE":
            skipped.append({"title": item["title"], "reason": "no_change"})
            continue
        item["source_case_ids"] = [
            value for value in item.get("source_case_ids") or [] if value in source_case_ids
        ]
        item["source_report_ids"] = [
            value for value in item.get("source_report_ids") or [] if value in report_ids
        ]
        if not item["source_report_ids"] or not item["source_case_ids"]:
            skipped.append({"title": item["title"], "reason": "ungrounded_source_ids"})
            continue
        if item["proposal_type"] == "FILTER_CALIBRATION" \
                and int(item.get("sample_size") or 0) < min_calibration_sample:
            skipped.append({"title": item["title"], "reason": "insufficient_calibration_sample"})
            continue
        fingerprint = _hash({
            "mode": item["mode"], "type": item["proposal_type"],
            "root_cause": item["root_cause"].casefold(),
            "modules": sorted(item.get("suspected_modules") or []),
        })
        proposal_id = "ip_" + fingerprint[:24]
        stored_id, created = db.save_improvement_proposal(conn, {
            **item, "proposal_id": proposal_id, "status": "NEW",
            "first_seen": payload["period_start"], "last_seen": payload["period_end"],
            "fingerprint": fingerprint, "do_not_auto_apply": True,
        })
        if created:
            item["proposal_id"] = stored_id
            created_items.append(item)
    shadow = bool(cfg.quality_oversight_cfg.get("shadow_mode", True))
    telegram_sent = 0
    if send and not shadow and cfg.quality_oversight_cfg.get("send_telegram", True):
        for item in created_items:
            if _send(cfg, render_proposal(item)):
                db.mark_improvement_proposal_sent(conn, item["proposal_id"])
                telegram_sent += 1
    return {
        "status": "ok", "summary": result.get("summary"),
        "proposals_created": created_items, "proposals_skipped": skipped,
        "deferred_findings": result.get("deferred_findings") or [],
        "calls": 1, "cost_usd": result.get("cost_usd", 0.0),
        "telegram_sent": telegram_sent, "shadow_mode": shadow,
        "budget": budget, "automatic_trades": 0,
    }


def send_integrity_alerts(cfg, conn, *, send: bool) -> dict[str, Any]:
    rows = db.unsent_quality_integrity_alerts(conn, 20)
    from services import mode_lifecycle
    shadow = bool(cfg.quality_oversight_cfg.get("shadow_mode", True))
    allowed_in_shadow = bool(
        cfg.quality_oversight_cfg.get("send_critical_integrity_in_shadow", True)
    )
    sent = 0
    for row in rows:
        if mode_lifecycle.is_archived(cfg, str(row["mode"])):
            continue
        if not send or (shadow and not allowed_in_shadow):
            continue
        if shadow and row["severity"] != "CRITICAL":
            continue
        text = (
            f"QUALITY INTEGRITY ALERT · {row['severity']}\n"
            f"{row['title']}\n{row['message']}\n"
            f"Mode: {row['mode']} · Case: {row['source_case_id']}\n"
            "Research/system alert only. Automatic trades = 0."
        )
        if _send(cfg, text[:3900]):
            db.mark_quality_integrity_alert_sent(conn, int(row["id"]))
            sent += 1
    return {"open": len(rows), "sent": sent, "shadow_mode": shadow}
