"""Deterministic, append-only evidence collector for quality oversight.

This module measures what the production system did. It never changes a
signal, watch, recommendation, strategy value, or capital decision.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from typing import Any, Iterable

from services import db

UTC = timezone.utc
COLLECTOR_VERSION = "quality_outcomes_v1"


def _now(now: datetime | None = None) -> datetime:
    point = now or datetime.now(UTC)
    return point.astimezone(UTC) if point.tzinfo else point.replace(tzinfo=UTC)


def _json(value: Any, fallback: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value or "")
    except (TypeError, ValueError, json.JSONDecodeError):
        return fallback


def _compact(value: Any, *, depth: int = 0) -> Any:
    if depth >= 5:
        return "[TRUNCATED]"
    if isinstance(value, dict):
        return {str(k): _compact(v, depth=depth + 1) for k, v in list(value.items())[:40]}
    if isinstance(value, list):
        return [_compact(v, depth=depth + 1) for v in value[:16]]
    if isinstance(value, str):
        return value[:1000]
    return value


def _fingerprint(*parts: Any) -> str:
    body = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _case_id(fingerprint: str) -> str:
    return "qc_" + fingerprint[:24]


def _lane_from_signal(row: Any, payload: dict[str, Any]) -> str:
    if str(row["mode"] or "").lower() == "opportunity":
        return "OPPORTUNITY"
    setup = str(row["setup_type"] or payload.get("setup_type") or "").upper()
    horizon = str(row["horizon"] or payload.get("horizon") or "").lower()
    review = payload.get("ai_review") or {}
    explicit = str(
        payload.get("lane") or review.get("lane")
        or (review.get("decision_trace") or {}).get("lane") or ""
    ).upper()
    if "SWING" in explicit or setup.startswith("SWING_") or "3-20" in horizon:
        return "SWING"
    return "MOMENTUM"


def _lane_from_watch(row: Any) -> str:
    setup = str(row["setup_type"] or "").upper()
    conditions = _json(row["conditions_json"], {})
    explicit = str(conditions.get("lane") or conditions.get("signal_lane") or "").upper()
    return "SWING" if "SWING" in explicit or setup.startswith("SWING_") else "MOMENTUM"


def _severity(classification: str, *, terminal: bool = False) -> str:
    value = classification.upper()
    if any(token in value for token in (
        "CAPITAL_SAFETY_BYPASS", "EVENT_GATE_BYPASS", "INVALID_LEVELS",
        "WRONG_ISSUER", "AUTOMATIC_TRADE",
    )):
        return "CRITICAL"
    if any(token in value for token in (
        "STOP_HIT", "HISTORY_UNAVAILABLE", "NORMALIZATION_UNAVAILABLE",
        "LOW_CONFIDENCE_ACTIONABLE", "CLASSIFICATION_UNRESOLVED_CAPITAL",
        "DEGRADED", "FAILED",
    )):
        return "HIGH" if "BYPASS" in value or "ACTIONABLE" in value else "MEDIUM"
    if terminal or "AMBIGUOUS" in value or "EXPIRED" in value:
        return "MEDIUM"
    return "LOW"


def _terminal(classification: str) -> bool:
    return classification.upper() in {
        "STOP_HIT", "TP1_HIT", "AMBIGUOUS_SAME_BAR", "HORIZON_EXPIRED",
        "SESSION_EXPIRED", "TRIGGER_NOT_REACHED", "CONDITIONS_NOT_MET",
        "EXPIRED", "INVALIDATED", "CANCELLED",
    }


def _agent_trace(conn, ticker: str | None, mode: str | None,
                 source_as_of: str | None) -> dict[str, Any]:
    if not ticker:
        return {"runs": [], "attribution": []}
    params: list[Any] = [ticker.upper()]
    sql = "SELECT * FROM agent_runs WHERE ticker=?"
    if mode in {"core", "opportunity", "speculative"}:
        sql += " AND (mode=? OR mode IS NULL)"
        params.append(mode)
    if source_as_of:
        sql += " AND created_at<=?"
        params.append(source_as_of)
    sql += " ORDER BY id DESC LIMIT 12"
    runs = []
    for row in conn.execute(sql, params).fetchall():
        item = dict(row)
        runs.append({
            "id": item.get("id"), "created_at": item.get("created_at"),
            "agent_name": item.get("agent_name"), "status": item.get("status"),
            "verdict": item.get("verdict"), "confidence": item.get("confidence"),
            "schema_valid": item.get("schema_valid"),
            "fallback_used": item.get("fallback_used"), "error": item.get("error"),
            "impact_type": item.get("impact_type"),
        })
    attribution = []
    attr_params: list[Any] = [ticker.upper()]
    attr_sql = "SELECT * FROM decision_attribution WHERE ticker=?"
    if mode in {"core", "opportunity", "speculative"}:
        attr_sql += " AND mode=?"
        attr_params.append(mode)
    if source_as_of:
        attr_sql += " AND created_at<=?"
        attr_params.append(source_as_of)
    attr_sql += " ORDER BY id DESC LIMIT 12"
    for row in conn.execute(attr_sql, attr_params).fetchall():
        item = dict(row)
        attribution.append({
            "id": item.get("id"), "agent_name": item.get("agent_name"),
            "decision_before": item.get("decision_before"),
            "decision_after": item.get("decision_after"),
            "amount_before": item.get("amount_before"),
            "amount_after": item.get("amount_after"),
            "impact_type": item.get("impact_type"), "reason": item.get("reason"),
        })
    return {"runs": runs, "attribution": attribution}


def _signal_evidence(row: Any, payload: dict[str, Any]) -> dict[str, Any]:
    review = payload.get("ai_review") or {}
    opportunity = review.get("opportunity_v2") or {}
    capital = review.get("capital_safety") or {}
    completeness = opportunity.get("research_completeness") or {}
    timing = opportunity.get("entry_timing") or {}
    expectation = opportunity.get("expectation_change") or {}
    return _compact({
        "signal": {
            "action": row["action"], "amount_usd": row["amount_usd"],
            "score": row["score"], "confidence": row["confidence"],
            "horizon": row["horizon"], "setup_type": row["setup_type"],
            "entry_price": row["entry_price"], "stop_price": row["stop_price"],
            "targets": _json(row["target_prices_json"], []),
            "sent_to_telegram": bool(row["sent_to_telegram"]),
            "status": row["status"], "data_freshness": row["data_freshness"],
        },
        "decision_contract_version": payload.get("decision_contract_version"),
        "event_context": payload.get("event_context") or review.get("event_context"),
        "levels_status": payload.get("levels_status"),
        "activation_allowed": payload.get("activation_allowed"),
        "data": payload.get("data"),
        "data_integrity": review.get("data_integrity"),
        "decision_trace": review.get("decision_trace"),
        "final_review": payload.get("final_review"),
        "research_completeness": {
            "score": completeness.get("score"),
            "confidence": completeness.get("confidence"),
            "gap_audit": completeness.get("gap_audit"),
        },
        "opportunity": {
            "quality": opportunity.get("opportunity_quality"),
            "raw_timing": timing.get("raw_score") or opportunity.get("raw_entry_timing"),
            "actionable_timing": timing.get("actionable_score")
            or opportunity.get("current_entry_timing"),
            "timing_confidence": timing.get("confidence")
            or opportunity.get("timing_confidence"),
            "timing_actionable": timing.get("is_actionable"),
            "expectation_change": expectation.get("expectation_change_score"),
            "fundamental_inflection": expectation.get("fundamental_inflection_score"),
            "classification": opportunity.get("classification"),
        },
        "capital_safety": {
            "can_allocate_capital": capital.get("can_allocate_capital"),
            "deterministic_max_amount_usd": capital.get("deterministic_max_amount_usd"),
            "missing_requirements": capital.get("missing_requirements"),
            "overall_opportunity_confidence": capital.get("overall_opportunity_confidence"),
            "timing_confidence": capital.get("timing_confidence"),
            "timing_actionable": capital.get("timing_actionable"),
            "earnings_event_block": capital.get("earnings_event_block"),
            "portfolio_context_sufficient": capital.get("portfolio_context_sufficient"),
        },
    })


def _persist_case(conn, *, mode: str, case_type: str, entity_type: str,
                  entity_id: Any, ticker: str | None, classification: str,
                  source_as_of: str | None, source_fingerprint: str,
                  metrics: dict[str, Any] | None = None,
                  evidence: dict[str, Any] | None = None,
                  measurement_quality: str = "PRODUCTION_RECORD",
                  terminal: bool | None = None,
                  severity: str | None = None,
                  agent_trace: dict[str, Any] | None = None) -> tuple[str, bool]:
    is_terminal = _terminal(classification) if terminal is None else bool(terminal)
    return db.save_quality_evaluation_case(conn, {
        "case_id": _case_id(source_fingerprint), "mode": mode,
        "case_type": case_type, "entity_type": entity_type,
        "entity_id": str(entity_id), "ticker": ticker,
        "severity": severity or _severity(classification, terminal=is_terminal),
        "terminal": is_terminal, "measurement_quality": measurement_quality,
        "classification": classification, "source_as_of": source_as_of,
        "source_fingerprint": source_fingerprint, "metrics": metrics or {},
        "evidence": evidence or {}, "agent_trace": agent_trace or {},
    })


def _integrity_alert(conn, *, mode: str, severity: str, title: str,
                     message: str, case_id: str, fingerprint: str) -> bool:
    _, created = db.save_quality_integrity_alert(conn, {
        "mode": mode, "severity": severity, "title": title,
        "message": message, "source_case_id": case_id,
        "fingerprint": fingerprint,
    })
    return created


def _signal_integrity_findings(row: Any, payload: dict[str, Any], mode: str,
                               case_id: str, conn) -> int:
    evidence = _signal_evidence(row, payload)
    signal = evidence.get("signal") or {}
    capital = evidence.get("capital_safety") or {}
    opportunity = evidence.get("opportunity") or {}
    findings: list[tuple[str, str, str]] = []
    amount = float(signal.get("amount_usd") or 0.0)
    entry = signal.get("entry_price")
    stop = signal.get("stop_price")
    setup = (payload.get("ai_review") or {}).get("intraday_setup_v2") or {}
    construction = ((payload.get("ai_review") or {}).get("trade_construction")
                    or payload.get("trade_construction") or {})
    direction = str(
        payload.get("direction") or setup.get("direction")
        or construction.get("direction") or ""
    ).lower()
    targets = signal.get("targets") or []
    if direction not in {"long", "short"}:
        direction = (
            "short" if entry is not None and (
                (stop is not None and float(stop) > float(entry))
                or (targets and float(targets[0]) < float(entry))
            ) else "long"
        )
    action = str(row["action"] or "").lower()
    actionable = action in {"buy", "send", "partial", "entry_ready", "ready"}
    level_bearing = actionable or action in {"watch", "armed_watch"}
    if level_bearing and entry is not None and stop is not None:
        invalid = (direction != "short" and float(entry) <= float(stop)) or (
            direction == "short" and float(entry) >= float(stop)
        )
        if invalid:
            findings.append(("CRITICAL", "Invalid trade levels",
                             "Entry and structural stop are inverted for the stored direction."))
    current = (payload.get("data") or {}).get("price")
    if current is not None and stop is not None and direction != "short" \
            and float(current) <= float(stop) and actionable:
        findings.append(("CRITICAL", "Long capital below structural stop",
                         "Current price was at or below the stored structural stop."))
    if actionable and amount > 0 and capital.get("can_allocate_capital") is False:
        findings.append(("CRITICAL", "Capital safety bypass",
                         "Positive proposed capital coexisted with a failed deterministic capital gate."))
    if actionable and amount > float(
            capital.get("deterministic_max_amount_usd") or amount) + 0.005:
        findings.append(("CRITICAL", "Amount exceeds deterministic maximum",
                         "Displayed amount exceeded the persisted deterministic capital maximum."))
    timing_conf = str(opportunity.get("timing_confidence") or capital.get("timing_confidence") or "").upper()
    if timing_conf == "LOW" and (opportunity.get("timing_actionable") or (
            actionable and amount > 0)):
        findings.append(("HIGH", "Low-confidence timing marked actionable",
                         "Opportunity timing was LOW confidence but remained actionable."))
    event = evidence.get("event_context") or {}
    if actionable and amount > 0 and (
            event.get("event_block") or capital.get("earnings_event_block")):
        findings.append(("CRITICAL", "Event gate bypass",
                         "Capital was proposed while a material event block was active."))
    created = 0
    for severity, title, message in findings:
        fp = _fingerprint(COLLECTOR_VERSION, "signal_integrity", row["id"], title)
        created += int(_integrity_alert(
            conn, mode=mode, severity=severity, title=title,
            message=message, case_id=case_id, fingerprint=fp,
        ))
    return created


def _collect_signals(conn, since: str, excluded_modes: set[str] | None = None) -> dict[str, int]:
    counts = {"lifecycle": 0, "cases": 0, "alerts": 0}
    rows = conn.execute(
        "SELECT * FROM trade_signals WHERE created_at_utc>=? OR created_at>=? ORDER BY id",
        (since, since[:10]),
    ).fetchall()
    for row in rows:
        payload = _json(row["source_payload_json"], {})
        mode = _lane_from_signal(row, payload)
        if mode in (excluded_modes or set()):
            continue
        observed = row["status_updated_at"] or row["created_at_utc"] or row["created_at"]
        lifecycle_fp = _fingerprint(
            COLLECTOR_VERSION, "trade_signals", row["id"], row["status"], row["action"],
            row["sent_to_telegram"], observed,
        )
        counts["lifecycle"] += int(db.save_quality_lifecycle_event(conn, {
            "observed_at": observed, "mode": mode, "entity_type": "TRADE_SIGNAL",
            "entity_id": row["id"], "ticker": row["ticker"],
            "lifecycle_state": f"{row['status']}:{row['action']}",
            "source_table": "trade_signals", "source_fingerprint": lifecycle_fp,
            "payload": {"sent_to_telegram": bool(row["sent_to_telegram"]),
                        "amount_usd": row["amount_usd"], "score": row["score"]},
        }))
        evidence = _signal_evidence(row, payload)
        case_fp = _fingerprint(COLLECTOR_VERSION, "signal_process", row["id"], row["fingerprint"])
        trace_mode = "opportunity" if mode == "OPPORTUNITY" else "speculative"
        case_id, created = _persist_case(
            conn, mode=mode, case_type="DECISION_PROCESS", entity_type="TRADE_SIGNAL",
            entity_id=row["id"], ticker=row["ticker"],
            classification=str(row["action"] or row["status"] or "UNKNOWN").upper(),
            source_as_of=row["created_at_utc"] or row["created_at"],
            source_fingerprint=case_fp,
            metrics={"score": row["score"], "confidence": row["confidence"],
                     "amount_usd": row["amount_usd"]}, evidence=evidence,
            agent_trace=_agent_trace(conn, row["ticker"], trace_mode, observed),
        )
        counts["cases"] += int(created)
        counts["alerts"] += _signal_integrity_findings(row, payload, mode, case_id, conn)
    return counts


def _collect_watches(conn, since: str, excluded_modes: set[str] | None = None) -> dict[str, int]:
    counts = {"lifecycle": 0, "cases": 0, "alerts": 0}
    rows = conn.execute(
        "SELECT * FROM armed_watch WHERE created_at>=? ORDER BY id", (since,),
    ).fetchall()
    for row in rows:
        mode = _lane_from_watch(row)
        if mode in (excluded_modes or set()):
            continue
        observed = row["triggered_at"] or row["last_checked"] or row["created_at"]
        lifecycle_fp = _fingerprint(
            COLLECTOR_VERSION, "armed_watch", row["id"], row["status"],
            row["triggered_at"], row["expires_at"],
        )
        counts["lifecycle"] += int(db.save_quality_lifecycle_event(conn, {
            "observed_at": observed, "mode": mode, "entity_type": "ARMED_WATCH",
            "entity_id": row["id"], "ticker": row["ticker"],
            "lifecycle_state": row["status"], "source_table": "armed_watch",
            "source_fingerprint": lifecycle_fp,
            "payload": {
                "setup_type": row["setup_type"], "preferred_entry": row["preferred_entry"],
                "confirmation_entry": row["confirmation_entry"],
                "stop_level": row["stop_level"], "targets": _json(row["targets_json"], []),
                "trigger_reason": row["trigger_reason"],
            },
        }))
        case_fp = _fingerprint(COLLECTOR_VERSION, "watch_process", row["id"], lifecycle_fp)
        _, created = _persist_case(
            conn, mode=mode, case_type="WATCH_LIFECYCLE", entity_type="ARMED_WATCH",
            entity_id=row["id"], ticker=row["ticker"], classification=row["status"],
            source_as_of=observed, source_fingerprint=case_fp,
            metrics={"last_price": row["last_price"], "preferred_entry": row["preferred_entry"],
                     "confirmation_entry": row["confirmation_entry"],
                     "stop_level": row["stop_level"]},
            evidence={"setup_type": row["setup_type"],
                      "conditions": _compact(_json(row["conditions_json"], {})),
                      "trigger_reason": row["trigger_reason"],
                      "source_signal_id": row["source_signal_id"]},
            agent_trace=_agent_trace(conn, row["ticker"], "speculative", observed),
        )
        counts["cases"] += int(created)
    return counts


def _collect_path_audits(conn, since: str,
                         excluded_modes: set[str] | None = None) -> dict[str, int]:
    counts = {"lifecycle": 0, "cases": 0, "alerts": 0}
    rows = conn.execute(
        """SELECT qa.*,s.ticker,s.created_at_utc,s.setup_type,s.horizon
             FROM signal_quality_audits qa JOIN trade_signals s ON s.id=qa.signal_id
            WHERE qa.audited_at>=? ORDER BY qa.id""", (since,),
    ).fetchall()
    for row in rows:
        mode = str(row["mode"] or "MOMENTUM").upper()
        if mode in (excluded_modes or set()):
            continue
        fp = _fingerprint(COLLECTOR_VERSION, "signal_quality_audits", row["id"],
                          row["audit_version"], row["classification"])
        _, created = _persist_case(
            conn, mode=mode, case_type="OUTCOME", entity_type="TRADE_SIGNAL",
            entity_id=row["signal_id"], ticker=row["ticker"],
            classification=row["classification"], source_as_of=row["audited_at"],
            source_fingerprint=fp, metrics=_json(row["metrics_json"], {}),
            evidence=_json(row["evidence_json"], {}),
            measurement_quality=row["measurement_quality"],
            terminal=_terminal(row["classification"]),
            agent_trace=_agent_trace(
                conn, row["ticker"],
                "opportunity" if mode == "OPPORTUNITY" else "speculative",
                row["audited_at"],
            ),
        )
        counts["cases"] += int(created)
    watch_rows = conn.execute(
        """SELECT qa.*,w.ticker,w.setup_type,w.created_at,w.triggered_at
             FROM armed_watch_quality_audits qa JOIN armed_watch w ON w.id=qa.watch_id
            WHERE qa.audited_at>=? ORDER BY qa.id""", (since,),
    ).fetchall()
    for row in watch_rows:
        mode = "SWING" if str(row["setup_type"] or "").upper().startswith("SWING_") else "MOMENTUM"
        if mode in (excluded_modes or set()):
            continue
        fp = _fingerprint(COLLECTOR_VERSION, "armed_watch_quality_audits", row["id"],
                          row["audit_version"], row["classification"])
        _, created = _persist_case(
            conn, mode=mode, case_type="WATCH_OUTCOME", entity_type="ARMED_WATCH",
            entity_id=row["watch_id"], ticker=row["ticker"],
            classification=row["classification"], source_as_of=row["audited_at"],
            source_fingerprint=fp, metrics=_json(row["metrics_json"], {}),
            evidence=_json(row["evidence_json"], {}),
            measurement_quality=row["measurement_quality"],
            terminal=_terminal(row["classification"]),
            agent_trace=_agent_trace(conn, row["ticker"], "speculative", row["audited_at"]),
        )
        counts["cases"] += int(created)
    return counts


def _collect_core(conn, since: str, *, igqs_since: str | None = None) -> dict[str, int]:
    counts = {"lifecycle": 0, "cases": 0, "alerts": 0}
    rows = conn.execute(
        "SELECT * FROM core_recommendations WHERE created_at>=? ORDER BY id", (since,),
    ).fetchall()
    for row in rows:
        details = _json(row["details_json"], {})
        observed = row["confirmed_at"] or row["created_at"]
        lifecycle_fp = _fingerprint(
            COLLECTOR_VERSION, "core_recommendation", row["id"], row["status"],
            row["decision"], row["confirmed_at"],
        )
        counts["lifecycle"] += int(db.save_quality_lifecycle_event(conn, {
            "observed_at": observed, "mode": "CORE", "entity_type": "CORE_RECOMMENDATION",
            "entity_id": row["id"], "ticker": row["ticker"],
            "lifecycle_state": f"{row['status']}:{row['decision']}",
            "source_table": "core_recommendations", "source_fingerprint": lifecycle_fp,
            "payload": {"sector": row["sector"],
                        "recommended_amount_usd": row["recommended_amount_usd"]},
        }))
        fp = _fingerprint(COLLECTOR_VERSION, "core_process", row["id"], lifecycle_fp)
        case_id, created = _persist_case(
            conn, mode="CORE", case_type="ALLOCATION_PROCESS",
            entity_type="CORE_RECOMMENDATION", entity_id=row["id"],
            ticker=row["ticker"], classification=str(row["decision"] or row["status"]).upper(),
            source_as_of=observed, source_fingerprint=fp,
            metrics={
                "strategic_need": row["strategic_need"],
                "strategic_entry_quality": row["strategic_entry_quality"],
                "current_timing": row["current_timing"],
                "diversification_impact": row["diversification_impact"],
                "base_tranche_usd": row["base_tranche_usd"],
                "recommended_amount_usd": row["recommended_amount_usd"],
                "queued_amount_usd": row["queued_amount_usd"],
            }, evidence=_compact(details),
            agent_trace=_agent_trace(conn, row["ticker"], "core", observed),
        )
        counts["cases"] += int(created)
        max_amount = details.get("deterministic_max_amount_usd")
        amount = float(row["recommended_amount_usd"] or 0.0)
        if max_amount is not None and amount > float(max_amount) + 0.005:
            alert_fp = _fingerprint(COLLECTOR_VERSION, "core_amount_bypass", row["id"])
            counts["alerts"] += int(_integrity_alert(
                conn, mode="CORE", severity="CRITICAL",
                title="CORE amount exceeds deterministic maximum",
                message="Persisted recommendation amount exceeded the full capital gate.",
                case_id=case_id, fingerprint=alert_fp,
            ))

    has_igqs_journal = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='core_ig_qs_journal'"
    ).fetchone()
    if has_igqs_journal:
        has_assessments = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='core_ig_qs_assessments'"
        ).fetchone()
        journal_rows = conn.execute(
            """SELECT j.* FROM core_ig_qs_journal j
                WHERE j.strategy_id='IG_QS_V1_4' AND j.created_at>=?
                  AND NOT EXISTS (
                    SELECT 1 FROM core_ig_qs_journal newer
                     WHERE newer.strategy_id=j.strategy_id
                       AND newer.ticker=j.ticker AND newer.created_at>=?
                       AND (newer.created_at>j.created_at
                            OR (newer.created_at=j.created_at AND newer.id>j.id))
                  )
                ORDER BY j.created_at,j.id""",
            (igqs_since or since, igqs_since or since),
        ).fetchall()
        for row in journal_rows:
            decision = _json(row["decision_json"], {})
            if not isinstance(decision, dict):
                decision = {}
            assessment: dict[str, Any] = {}
            assessment_as_of = None
            if has_assessments:
                assessment_row = conn.execute(
                    """SELECT assessed_at,assessment_json,agent_run_id
                         FROM core_ig_qs_assessments
                        WHERE ticker=? AND assessed_at<=?
                        ORDER BY assessed_at DESC LIMIT 1""",
                    (row["ticker"], row["created_at"]),
                ).fetchone()
                if assessment_row:
                    assessment = _json(assessment_row["assessment_json"], {})
                    if not isinstance(assessment, dict):
                        assessment = {}
                    assessment_as_of = assessment_row["assessed_at"]
            qa_status = str(row["qa_status"] or "UNKNOWN").upper()
            lifecycle_fp = _fingerprint(
                COLLECTOR_VERSION, "core_ig_qs_lifecycle", row["id"],
                row["fingerprint"], qa_status,
            )
            counts["lifecycle"] += int(db.save_quality_lifecycle_event(conn, {
                "observed_at": row["created_at"], "mode": "CORE",
                "entity_type": "CORE_IG_QS_JOURNAL", "entity_id": row["id"],
                "ticker": row["ticker"],
                "lifecycle_state": f"{qa_status}:{row['action']}",
                "source_table": "core_ig_qs_journal",
                "source_fingerprint": lifecycle_fp,
                "payload": {"strategy_id": row["strategy_id"],
                            "assessment_as_of": assessment_as_of},
            }))
            case_fp = _fingerprint(
                COLLECTOR_VERSION, "core_ig_qs_decision", row["id"],
                row["fingerprint"], qa_status,
            )
            case_id, created = _persist_case(
                conn, mode="CORE", case_type="IG_QS_DECISION",
                entity_type="CORE_IG_QS_JOURNAL", entity_id=row["id"],
                ticker=row["ticker"], classification=str(row["action"] or "UNKNOWN").upper(),
                source_as_of=row["created_at"], source_fingerprint=case_fp,
                severity="HIGH" if qa_status != "PASS" else None,
                metrics={key: decision.get(key) for key in (
                    "action", "decision_method", "thesis_status", "capital_readiness",
                    "strategic_target_pct", "current_actual_pct", "current_desired_pct",
                    "opportunity_score", "confidence", "valuation_state", "price",
                    "price_as_of", "drawdown_pct", "proposed_tranche_usd",
                    "blocking_data_gaps", "data_gaps", "factor_impact",
                ) if key in decision},
                evidence={
                    "strategy_id": row["strategy_id"],
                    "journal_qa_status": qa_status,
                    "decision": _compact(decision),
                    "assessment_as_of": assessment_as_of,
                    "assessment_agent_run_id": (
                        assessment_row["agent_run_id"]
                        if has_assessments and assessment_as_of else None
                    ),
                    "assessment": _compact(assessment),
                },
                agent_trace=_agent_trace(conn, row["ticker"], "core", row["created_at"]),
            )
            counts["cases"] += int(created)
            if qa_status != "PASS":
                alert_fp = _fingerprint(
                    COLLECTOR_VERSION, "core_ig_qs_journal_qa", row["id"], qa_status,
                )
                counts["alerts"] += int(_integrity_alert(
                    conn, mode="CORE", severity="HIGH",
                    title="IG-QS journal quality gate did not pass",
                    message=f"CORE journal entry {row['id']} has QA status {qa_status}.",
                    case_id=case_id, fingerprint=alert_fp,
                ))
    return counts


def _collect_emerging(conn, since: str) -> dict[str, int]:
    counts = {"lifecycle": 0, "cases": 0, "alerts": 0}
    rows = conn.execute(
        "SELECT * FROM emerging_candidates WHERE updated_at>=? ORDER BY updated_at", (since,),
    ).fetchall()
    for row in rows:
        canonical_expectations_score = (
            row["expectations_gap_score_v2"]
            if "expectations_gap_score_v2" in row.keys()
            else row["expectations_gap_score"]
        )
        pack = _json(row["candidate_pack_json"], {})
        lifecycle_fp = _fingerprint(
            COLLECTOR_VERSION, "emerging_candidate", row["candidate_id"],
            row["current_state"], row["decision"], row["thesis_fingerprint"], row["updated_at"],
        )
        counts["lifecycle"] += int(db.save_quality_lifecycle_event(conn, {
            "observed_at": row["updated_at"], "mode": "EMERGING",
            "entity_type": "EMERGING_CANDIDATE", "entity_id": row["candidate_id"],
            "ticker": row["ticker"], "lifecycle_state": row["current_state"],
            "source_table": "emerging_candidates", "source_fingerprint": lifecycle_fp,
            "payload": {"decision": row["decision"], "idea_type": row["idea_type"],
                        "thesis_status": row["thesis_status"]},
        }))
        fp = _fingerprint(COLLECTOR_VERSION, "emerging_process", row["candidate_id"], lifecycle_fp)
        case_id, created = _persist_case(
            conn, mode="EMERGING", case_type="DISCOVERY_PROCESS",
            entity_type="EMERGING_CANDIDATE", entity_id=row["candidate_id"],
            ticker=row["ticker"], classification=str(row["decision"] or row["current_state"]).upper(),
            source_as_of=row["updated_at"], source_fingerprint=fp,
            metrics={
                "business_discovery_score": row["business_discovery_score"],
                "survivability_score": row["survivability_score"],
                "expectations_gap_score": canonical_expectations_score,
                "freshness_score": row["freshness_score"],
                "evidence_quality_score": row["evidence_quality_score"],
                "portfolio_fit_score": row["portfolio_fit_score"],
            },
            evidence=_compact({
                "idea_type": row["idea_type"], "primary_theme_id": row["primary_theme_id"],
                "evidence_ids": _json(row["evidence_ids_json"], []),
                "counterevidence_ids": _json(row["counterevidence_ids_json"], []),
                "candidate_pack": pack, "discovery_review": _json(row["discovery_review_json"], {}),
                "theme_review": _json(row["theme_review_json"], {}),
                "analyst_review": _json(row["analyst_review_json"], {}),
            }),
            agent_trace=_agent_trace(conn, row["ticker"], None, row["updated_at"]),
        )
        counts["cases"] += int(created)
        expectations_status = str(
            pack.get("expectations_gap_status")
            or (_json(row["analyst_review_json"], {})).get("expectations_gap_status") or ""
        ).upper()
        if canonical_expectations_score is not None and expectations_status in {
            "INSUFFICIENT_DATA", "UNAVAILABLE", "UNRATED",
        }:
            alert_fp = _fingerprint(COLLECTOR_VERSION, "emerging_expectations_conflict",
                                    row["candidate_id"], row["updated_at"])
            counts["alerts"] += int(_integrity_alert(
                conn, mode="EMERGING", severity="HIGH",
                title="Numeric expectations score without evidence",
                message="Expectations were unavailable but a numeric gap score was persisted.",
                case_id=case_id, fingerprint=alert_fp,
            ))
    attrs = conn.execute(
        """SELECT * FROM emerging_attribution
            WHERE status='EVALUATED' AND evaluated_at>=? ORDER BY id""", (since,),
    ).fetchall()
    for row in attrs:
        outcome = _json(row["outcome_json"], {})
        classification = str(outcome.get("classification") or outcome.get("outcome") or "EVALUATED").upper()
        fp = _fingerprint(COLLECTOR_VERSION, "emerging_attribution", row["id"], row["fingerprint"])
        _, created = _persist_case(
            conn, mode="EMERGING", case_type="ATTRIBUTION",
            entity_type="EMERGING_CANDIDATE", entity_id=row["candidate_id"],
            ticker=row["ticker"], classification=classification,
            source_as_of=row["evaluated_at"], source_fingerprint=fp,
            metrics=_compact(outcome), evidence={
                "horizon_days": row["horizon_days"],
                "original_decision": row["original_decision"],
                "original_state": row["original_state"],
                "original_thesis_status": row["original_thesis_status"],
                "baseline": _compact(_json(row["baseline_json"], {})),
            }, measurement_quality="POINT_IN_TIME_ATTRIBUTION",
            agent_trace=_agent_trace(conn, row["ticker"], None, row["evaluated_at"]),
        )
        counts["cases"] += int(created)
    return counts


def _collect_health(conn, since: str, excluded_modes: set[str] | None = None) -> dict[str, int]:
    counts = {"lifecycle": 0, "cases": 0, "alerts": 0}
    rows = conn.execute(
        """SELECT * FROM scheduler_job_health
            WHERE last_failure_at IS NOT NULL AND last_failure_at>=?
              AND (last_success_at IS NULL OR last_failure_at>last_success_at)
            ORDER BY last_failure_at""", (since,),
    ).fetchall()
    for row in rows:
        job = str(row["job_name"])
        lower = job.lower()
        if "emerging" in lower:
            mode = "EMERGING"
        elif "opportun" in lower:
            mode = "OPPORTUNITY"
        elif "swing" in lower:
            mode = "SWING"
        elif "spec" in lower or "momentum" in lower:
            mode = "MOMENTUM"
        elif "core" in lower or "guardian" in lower:
            mode = "CORE"
        else:
            continue
        if mode in (excluded_modes or set()):
            continue
        fp = _fingerprint(COLLECTOR_VERSION, "job_failure", job, row["last_failure_at"], row["last_error"])
        case_id, created = _persist_case(
            conn, mode=mode, case_type="PIPELINE_HEALTH", entity_type="SCHEDULER_JOB",
            entity_id=job, ticker=None, classification="JOB_FAILED",
            source_as_of=row["last_failure_at"], source_fingerprint=fp,
            metrics={"tickers_scanned": row["tickers_scanned"],
                     "candidates_found": row["candidates_found"],
                     "agent_calls": row["agent_calls"], "duration_ms": row["duration_ms"]},
            evidence={"last_error": row["last_error"],
                      "metadata": _compact(_json(row["metadata_json"], {}))},
            severity="HIGH",
        )
        counts["cases"] += int(created)
        if created:
            counts["alerts"] += int(_integrity_alert(
                conn, mode=mode, severity="HIGH", title=f"Scheduler job failed: {job}",
                message=str(row["last_error"] or "latest job run failed")[:1000],
                case_id=case_id, fingerprint=_fingerprint(fp, "alert"),
            ))
    return counts


def _sum(parts: Iterable[dict[str, int]]) -> dict[str, int]:
    result = {"lifecycle": 0, "cases": 0, "alerts": 0}
    for part in parts:
        for key in result:
            result[key] += int(part.get(key, 0))
    return result


def collect(cfg, conn, *, now: datetime | None = None, days: int | None = None,
            run_historical_audit: bool = False) -> dict[str, Any]:
    """Collect recent quality evidence and optionally refresh OHLC outcomes."""
    point = _now(now)
    settings = cfg.quality_oversight_cfg
    lookback = max(int(days or settings.get("collector_lookback_days", 30)), 1)
    since = (point - timedelta(days=lookback)).isoformat(timespec="seconds")
    historical = None
    audit_error = None
    from services import mode_lifecycle
    excluded_modes = mode_lifecycle.archived_modes(cfg)
    igqs_lookback_hours = max(
        float(settings.get("core_ig_qs_lookback_hours", 72)), 1.0,
    )
    igqs_since = max(
        since,
        (point - timedelta(hours=igqs_lookback_hours)).isoformat(timespec="seconds"),
    )
    if run_historical_audit:
        try:
            from services import signal_quality_audit
            audit_days = min(
                lookback,
                max(int(settings.get("historical_audit_days", 14)), 1),
            )
            historical = signal_quality_audit.run(
                conn, days=audit_days, persist=True, now=point,
                include_speculative=not {"MOMENTUM", "SWING"}.issubset(excluded_modes),
            )
        except Exception as exc:  # collector must survive a market-data outage
            audit_error = str(exc)
    parts = [
        _collect_signals(conn, since, excluded_modes),
        _collect_watches(conn, since, excluded_modes),
        _collect_path_audits(conn, since, excluded_modes),
        _collect_core(conn, since, igqs_since=igqs_since),
        _collect_emerging(conn, since), _collect_health(conn, since, excluded_modes),
    ]
    totals = _sum(parts)
    pending = {
        mode: (0 if mode in excluded_modes else db.quality_pending_case_count(conn, mode))
        for mode in ("OPPORTUNITY", "EMERGING", "MOMENTUM", "SWING", "CORE")
    }
    if "CORE" not in excluded_modes:
        pending["CORE"] = int(conn.execute(
            """SELECT COUNT(*) FROM quality_evaluation_cases
                WHERE mode='CORE' AND status='PENDING'
                  AND case_type IN ('IG_QS_DECISION','PIPELINE_HEALTH')"""
        ).fetchone()[0])
    return {
        "status": "DEGRADED" if audit_error else "OK",
        "collector_version": COLLECTOR_VERSION,
        "as_of": point.isoformat(timespec="seconds"), "since": since,
        "lookback_days": lookback, **totals, "pending_by_mode": pending,
        "historical_audit": {
            "ran": bool(run_historical_audit),
            "direct_entries_checked": (historical or {}).get("direct_entries_checked", 0),
            "triggered_watches_checked": (historical or {}).get("triggered_watches_checked", 0),
            "hypothetical_watches_checked": (historical or {}).get("hypothetical_watches_checked", 0),
            "opportunity_candidates_checked": (historical or {}).get("opportunity_candidates_checked", 0),
            "error": audit_error,
        },
        "automatic_trades": 0,
    }
