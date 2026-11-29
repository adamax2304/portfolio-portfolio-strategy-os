"""Append-only Stage A/B observations from routine EIT intake.

These records explain research progress. They never authorize EIT lifecycle
transitions, change EBD decisions, or touch the portfolio database.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


VERSION = "EIT-RESEARCH-STAGES-v0.1-SHADOW"


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def assess(source: dict[str, Any]) -> dict[str, Any]:
    """Classify recorded evidence conservatively, without a trading verdict."""
    candidate = source.get("candidate") or {}
    pack = candidate.get("candidate_pack") or {}
    det = pack.get("deterministic") or {}
    dossier = det.get("deep_research_dossier") or {}
    discovery = candidate.get("discovery_review") or {}
    analyst = candidate.get("analyst_review") or {}
    evidence_ids = list(candidate.get("evidence_ids") or [])
    grounded = (discovery.get("grounding") or {}).get("status") == "PASS"
    change = discovery.get("business_change")
    reasons: list[str] = []

    if grounded and change == "NO":
        business = "INFLECTION_NOT_CONFIRMED"
        reasons.append("Grounded business review found no material change")
    elif grounded and change == "YES" and evidence_ids:
        business = "CONFIRMED_OBSERVED_CHANGE"
        reasons.append("Grounded business change has cited evidence")
        # Durability needs a verified attribution bridge and repeated periods;
        # the agent's confidence number by itself cannot establish it.
        bridge = dossier.get("organic_acquisition_bridge") or {}
        periods = {str(row.get("period")) for row in pack.get("evidence_registry") or []
                   if row.get("evidence_id") in evidence_ids
                   and row.get("field_state") == "AVAILABLE" and row.get("period")}
        if (bridge.get("status") == "VERIFIED" and len(periods) >= 2
                and discovery.get("deeper_research_required") is False
                and len(discovery.get("falsification_conditions") or []) >= 2):
            business = "DURABLE_INFLECTION_SUPPORTED"
    else:
        business = "INSUFFICIENT_CRITICAL_EVIDENCE"
        reasons.append("Business change lacks a grounded affirmative or negative review")

    blockers = list(det.get("hard_blockers") or [])
    financing = det.get("financing_and_dilution") or {}
    latest = financing.get("latest") or {}
    post_balance = [row for row in pack.get("evidence_registry") or []
                    if row.get("metric") == "post_period_capital_event"
                    and row.get("field_state") == "AVAILABLE"]
    if blockers or financing.get("hard_block"):
        financial = "FINANCIAL_EVIDENCE_INCOMPLETE"
        financial_reason = "Existing financial hard-risk signal requires resolution"
    elif post_balance:
        financial = "FINANCIAL_EVIDENCE_INCOMPLETE"
        financial_reason = "Post-balance capital events require a reconciled current capital structure"
    elif latest.get("cash") is None or latest.get("debt") is None:
        financial = "FINANCIAL_EVIDENCE_INCOMPLETE"
        financial_reason = "Current cash or consolidated debt is unverified"
    else:
        financial = "FINANCIAL_REVIEW_REQUIRED"
        financial_reason = "Reported cash and debt exist; financing obligations and source freshness still require review"

    expectations = dossier.get("current_expectations") or {}
    valuation = dossier.get("valuation_and_peers") or {}
    if not expectations.get("fields") or not valuation.get("values"):
        expectation = "EXPECTATIONS_DATA_INSUFFICIENT"
        expectation_reason = "A sourced expectations or valuation basis is missing"
    else:
        expectation = "EXPECTATIONS_UNRESOLVED"
        expectation_reason = "Recorded guidance and valuation do not prove a positive gap"

    return {
        "business_inflection": business,
        "business_reasons": reasons,
        "financial_eligibility": financial,
        "financial_reason": financial_reason,
        "existing_hard_blockers": blockers,
        "post_balance_capital_event_ids": [row.get("evidence_id") for row in post_balance],
        "expectations_assessment": expectation,
        "expectations_reason": expectation_reason,
        "investment_thesis_readiness": (
            "INFLECTION_NOT_CONFIRMED" if business == "INFLECTION_NOT_CONFIRMED" else
            "BUSINESS_EVIDENCE_INCOMPLETE" if business == "INSUFFICIENT_CRITICAL_EVIDENCE" else
            "AWAITING_FINANCIAL_AND_EXPECTATIONS_REVIEW"
        ),
        "technical_readiness": "NOT_AUTHORIZED_BY_THIS_ASSESSMENT",
        "production_permission": "NONE",
        "real_capital_permission": "DISABLED",
        "evidence_ids": evidence_ids,
        "source_candidate_id": candidate.get("candidate_id"),
        "source_run_id": (source.get("screening") or {}).get("run_id"),
        "source_state": source.get("state"),
        "next_review_trigger": (
            "NEW_PRIMARY_BUSINESS_EVIDENCE" if business in {
                "INFLECTION_NOT_CONFIRMED", "INSUFFICIENT_CRITICAL_EVIDENCE"}
            else "RECONCILED_FINANCING_AND_EXPECTATIONS_EVIDENCE"
        ),
        "analyst_decision": analyst.get("decision"),
    }


def _source_key(source: dict[str, Any]) -> str:
    candidate = source.get("candidate") or {}
    pack = candidate.get("candidate_pack") or {}
    return _hash({
        "policy": VERSION,
        "ticker": source.get("ticker"),
        "state": source.get("state"),
        "screening": source.get("screening"),
        "candidate_id": candidate.get("candidate_id"),
        "research_fingerprint": (pack.get("research_refresh") or {}).get("fingerprint"),
        "thesis_fingerprint": candidate.get("thesis_fingerprint"),
        "discovery": candidate.get("discovery_review"),
        "analyst": candidate.get("analyst_review"),
        "deterministic": pack.get("deterministic"),
    })


def record_batch(path: str | Path, sources: list[dict[str, Any]], *,
                 observed_at: datetime | None = None) -> dict[str, Any]:
    point = observed_at or datetime.now(timezone.utc)
    if point.tzinfo is None:
        raise ValueError("research observation must be timezone-aware")
    destination = Path(path)
    conn = sqlite3.connect(destination, timeout=10)
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS operational_research_assessments (
              fingerprint TEXT PRIMARY KEY, ticker TEXT NOT NULL,
              observed_at TEXT NOT NULL, source_as_of TEXT,
              source_candidate_id TEXT, source_run_id INTEGER,
              policy_version TEXT NOT NULL, source_json TEXT NOT NULL,
              assessment_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS operational_research_ticker_time
              ON operational_research_assessments(ticker, observed_at);
            CREATE TRIGGER IF NOT EXISTS operational_research_no_update
              BEFORE UPDATE ON operational_research_assessments
              BEGIN SELECT RAISE(ABORT,'frozen research assessment'); END;
            CREATE TRIGGER IF NOT EXISTS operational_research_no_delete
              BEFORE DELETE ON operational_research_assessments
              BEGIN SELECT RAISE(ABORT,'frozen research assessment'); END;
        """)
        inserted = 0
        with conn:
            for source in sources:
                if not source.get("candidate"):
                    continue
                decision = assess(source)
                cursor = conn.execute(
                    """INSERT OR IGNORE INTO operational_research_assessments
                       (fingerprint,ticker,observed_at,source_as_of,
                        source_candidate_id,source_run_id,policy_version,
                        source_json,assessment_json) VALUES (?,?,?,?,?,?,?,?,?)""",
                    (_source_key(source), source["ticker"], point.isoformat(),
                     source.get("source_as_of"), decision["source_candidate_id"],
                     decision["source_run_id"], VERSION, _json(source), _json(decision)),
                )
                inserted += cursor.rowcount
        return {"status": "OK", "observed": len(sources), "new_assessments": inserted,
                "version": VERSION, "production_permission": "NONE"}
    finally:
        conn.close()


def status(path: str | Path) -> dict[str, Any]:
    destination = Path(path)
    if not destination.exists():
        return {"status": "NOT_RUN", "version": VERSION}
    conn = sqlite3.connect(f"file:{destination.resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        try:
            rows = conn.execute("""SELECT ticker,observed_at,assessment_json
                FROM operational_research_assessments ORDER BY observed_at DESC""").fetchall()
        except sqlite3.OperationalError:
            return {"status": "NOT_RUN", "version": VERSION}
        latest = {}
        for row in rows:
            latest.setdefault(row["ticker"], {"as_of": row["observed_at"],
                **json.loads(row["assessment_json"])})
        return {"status": "OK", "version": VERSION, "records": len(rows),
                "latest": latest, "production_permission": "NONE"}
    finally:
        conn.close()
