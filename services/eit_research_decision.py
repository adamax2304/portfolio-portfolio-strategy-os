"""Isolated, point-in-time EIT research-policy comparison; never a trade gate."""
from __future__ import annotations

import copy
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from services import eit_expectations_audit as expectations
from services import eit_validation_gate_audit as gate_audit


VERSION = "EIT-RESEARCH-TWO-STAGE-v0.7-SHADOW"
TARGETS = ("BWXT", "DIOD", "KRMN", "CECO", "FIGR", "LUNR", "S")
CELLS = (("A", "ORIGINAL", "CONTROL"), ("B", "ORIGINAL", "FALLBACK_SHADOW"),
         ("C", "RECOVERED", "CONTROL"), ("D", "RECOVERED", "FALLBACK_SHADOW"))


def _sources() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "public_sources" / "eit_research_primary_sources.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _published_evidence(ticker: str, frozen: dict[str, Any],
                        cutoff: datetime, retrieved_by: datetime) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    original = list((frozen.get("primary_sources") or {}).get("observations") or [])
    recovered: list[dict[str, Any]] = []
    extra = _sources().get(ticker) or {}
    issuer = (frozen.get("ebd", {}).get("candidate") or {}).get("issuer_id")
    if extra.get("issuer_id") and extra["issuer_id"] != issuer:
        raise ValueError(f"{ticker}: recovered source issuer identity mismatch")
    for document in (expectations._primary_sources().get(ticker) or {}, extra):
        if document and (not document.get("retrieved_not_before") or
                         expectations._utc(document["retrieved_not_before"]) > retrieved_by):
            raise ValueError(f"{ticker}: recovered source not available at experiment time")
        for item in document.get("observations") or []:
            published = item.get("published_at")
            if not published or not item.get("source"):
                raise ValueError(f"{ticker}: recovered evidence lacks dated provenance")
            if published > cutoff.date().isoformat() or item.get("event_date", "") > cutoff.date().isoformat():
                raise ValueError(f"{ticker}: future evidence at frozen cutoff")
            recovered.append(item)
    return original, recovered


def _control_state(state: dict[str, Any], recovered: list[dict[str, Any]]) -> dict[str, Any]:
    mapped = copy.deepcopy(state)
    if any(item.get("kind") == "MANAGEMENT_GUIDANCE" and item.get("metric") in {
            "revenue", "adjusted_ebitda", "free_cash_flow"} for item in recovered):
        dossier = ((((mapped.get("candidate") or {}).get("candidate_pack") or {})
                    .get("deterministic") or {}).get("deep_research_dossier") or {})
        if dossier:
            fields = (dossier.setdefault("current_expectations", {})
                      .setdefault("fields", {}))
            fields["guidance_changes"] = True
    return mapped


def _business(state: dict[str, Any], observations: list[dict[str, Any]]) -> tuple[str, list[str]]:
    candidate = state.get("candidate") or {}
    discovery = candidate.get("discovery_review") or {}
    change = discovery.get("business_change")
    grounded = (discovery.get("grounding") or {}).get("status") == "PASS"
    reasons: list[str] = []
    if change == "NO" and grounded:
        return "BUSINESS_INFLECTION_NOT_CONFIRMED", ["Grounded EBD evidence does not show acceleration"]
    acquisition = next((item for item in observations
                        if item.get("kind") == "ACQUISITION_GROWTH_BRIDGE"), None)
    if acquisition and acquisition.get("lanteris_contribution_usd", 0) > acquisition.get(
            "reported_revenue_increase_usd", float("inf")):
        return "BUSINESS_EVIDENCE_INCOMPLETE", ["Reported growth is dominated by acquired revenue"]
    if change == "YES" and grounded and candidate.get("evidence_ids"):
        reasons.append("Grounded EBD business-change decision with primary evidence references")
        return "BUSINESS_INFLECTION_CONFIRMED", reasons
    return "BUSINESS_EVIDENCE_INCOMPLETE", ["Durable attributable business change not yet established"]


def _financial(state: dict[str, Any], observations: list[dict[str, Any]],
               risk: dict[str, Any]) -> tuple[str, list[str]]:
    reasons = list(risk.get("risk_codes") or [])
    if any(item.get("kind") == "hard_financial_event" and item.get("status") == "VERIFIED"
           for item in observations):
        return "FINANCIALLY_BLOCKED", reasons + ["Verified hard financial event"]
    if risk.get("financial_eligibility") == "HARD_BLOCK":
        return "FINANCIAL_EVIDENCE_INCOMPLETE", reasons + ["Unverified hard-risk signal"]
    if any(item.get("kind") in {"POST_BALANCE_EVENT", "post_period_capital_event"}
           for item in observations):
        return "FINANCIAL_EVIDENCE_INCOMPLETE", reasons + ["Post-balance financing or acquisition needs reconciliation"]
    if risk.get("financial_eligibility") in {"ELEVATED_UNRESOLVED", "DATA_INCOMPLETE"}:
        return "FINANCIAL_EVIDENCE_INCOMPLETE", reasons
    if risk.get("financial_eligibility") in {"ELEVATED", "NO_HARD_BLOCK_IDENTIFIED"}:
        return "FINANCIALLY_ELIGIBLE", reasons
    return "FINANCIAL_EVIDENCE_INCOMPLETE", reasons + ["Financial status not reconciled"]


def _expectations(state: dict[str, Any], primary: dict[str, Any],
                  cutoff: datetime) -> tuple[str, dict[str, Any], list[str]]:
    valuation = expectations._valuation_context(state, primary, cutoff)
    observations = primary.get("observations") or []
    gaps: list[str] = []
    market_day = valuation.get("reference_price_as_of")
    if (not valuation.get("market_cap_source") or not market_day or
            (cutoff.date() - datetime.fromisoformat(market_day).date()).days > 5):
        valuation.update(market_cap=None, enterprise_value=None, net_debt=None,
                         market_cap_to_guidance_revenue=None,
                         ev_to_guidance_revenue=None,
                         ev_to_guidance_adjusted_ebitda=None,
                         capital_structure="STALE_OR_UNSOURCED_MARKET_VALUE")
        gaps.append("Market capitalization source or quote freshness unverified")
    if valuation["market_cap"] is None:
        gaps.append("Current point-in-time market capitalization unavailable")
    if valuation["capital_structure"] == "POST_EVENT_UNRECONCILED":
        gaps.append("Material post-balance capital event not reconciled")
    if not any(item.get("kind") == "MANAGEMENT_GUIDANCE"
               and item.get("metric") in {"revenue", "adjusted_ebitda"}
               for item in observations):
        gaps.append("No comparable forward revenue or profit guidance")
    if gaps:
        return "EXPECTATIONS_DATA_INSUFFICIENT", valuation, gaps
    gap_evidence = [item for item in observations if item.get("kind") == "MARKET_IMPLIED_EXPECTATIONS"
                    and item.get("source") and item.get("published_at")
                    and item.get("status") == "VERIFIED"
                    and item.get("comparison_period") == valuation.get("guidance_revenue_period")
                    and item.get("methodology") and item.get("implied_value") is not None
                    and item.get("verified_operating_value") is not None
                    and item["verified_operating_value"] > item["implied_value"]]
    if gap_evidence and gap_evidence[-1].get("conclusion") == "POSITIVE":
        return "POSITIVE_EXPECTATIONS_GAP_SUPPORTED", valuation, []
    return "EXPECTATIONS_UNRESOLVED", valuation, [
        "Guidance and valuation context do not establish what improvement is already priced in"]


def assess(cfg: Any, frozen: dict[str, Any], observations: list[dict[str, Any]],
           recovered: list[dict[str, Any]], policy: str, cutoff: datetime) -> dict[str, Any]:
    state = frozen["ebd"]
    control = gate_audit._control(cfg, _control_state(state, recovered))
    all_observations = observations + recovered
    risk_primary = {"observations": all_observations}
    risk = gate_audit._risk_aware(state, control, risk_primary)
    business, business_reasons = _business(state, all_observations)
    financial, financial_reasons = _financial(state, all_observations, risk)
    guidance = [item for item in recovered if item.get("kind") == "MANAGEMENT_GUIDANCE"]
    primary = {"observations": recovered}
    exp_state, valuation, exp_reasons = _expectations(state, primary, cutoff)
    scenarios = expectations._scenarios(primary, valuation)
    next_conditions = []
    if business == "BUSINESS_EVIDENCE_INCOMPLETE":
        next_conditions.append("NEXT_COMPARABLE_QUARTER_OR_ORGANIC_GROWTH_BRIDGE")
    if financial == "FINANCIAL_EVIDENCE_INCOMPLETE":
        next_conditions.append("UPDATED_BALANCE_SHEET_AND_FINANCING_RECONCILIATION")
    if exp_state != "POSITIVE_EXPECTATIONS_GAP_SUPPORTED":
        next_conditions.append("DATED_VALUATION_EXPECTATIONS_AND_GUIDANCE_REVIEW")
    if business == "BUSINESS_INFLECTION_NOT_CONFIRMED":
        next_conditions.append("NEW_PRIMARY_EVIDENCE_OF_ACCELERATION")
    dossier = ((((state.get("candidate") or {}).get("candidate_pack") or {})
               .get("deterministic") or {}).get("deep_research_dossier") or {})
    optional_missing = [field for field in ((dossier.get("current_expectations") or {})
                        .get("missing") or []) if field in expectations.OPTIONAL_CONTROL_FIELDS]
    if policy == "CONTROL":
        complete = control["research_decision"] in {"VALIDATED_WATCH", "REJECTED"}
        qualified = control["research_decision"] == "VALIDATED_WATCH" and control["intake_allowed"]
    elif policy == "FALLBACK_SHADOW":
        complete = business != "BUSINESS_EVIDENCE_INCOMPLETE"
        qualified = (business == "BUSINESS_INFLECTION_CONFIRMED" and
                     financial == "FINANCIALLY_ELIGIBLE" and
                     exp_state == "POSITIVE_EXPECTATIONS_GAP_SUPPORTED" and
                     state.get("state") == "CURRENT")
    else:
        raise ValueError("unknown research policy")
    return {
        "business_inflection": business, "business_reasons": business_reasons,
        "financial_eligibility": financial, "financial_reasons": financial_reasons,
        "expectations_assessment": exp_state, "expectations_reasons": exp_reasons,
        "valuation": valuation, "internal_scenarios": scenarios,
        "evidence_confidence": (state.get("candidate") or {}).get("evidence_quality_score"),
        "evidence_confidence_basis": "FROZEN_EBD_EVIDENCE_QUALITY_SCORE_NOT_NEW_AGENT_RATING",
        "missing_critical": list(dict.fromkeys(
            (business_reasons if business == "BUSINESS_EVIDENCE_INCOMPLETE" else []) +
            (financial_reasons if financial != "FINANCIALLY_ELIGIBLE" else []) +
            exp_reasons)),
        "missing_optional": optional_missing,
        "research_complete": complete, "validation_qualified": qualified,
        "control_research_decision": control["research_decision"],
        "control_intake_allowed": control["intake_allowed"],
        "production_permission": "NONE", "technical_permission": "DIAGNOSTIC_ONLY" if qualified
                                and policy == "FALLBACK_SHADOW" else "NONE",
        "real_capital_permission": "DISABLED", "recovered_guidance_count": len(guidance),
        "source_count": len(all_observations),
        "source_urls": sorted({item["source"] for item in all_observations if item.get("source")}),
        "next_review_conditions": next_conditions or ["NEXT_DIAGNOSTIC_TECHNICAL_REVIEW"],
    }


def _open_sidecar(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS research_decision_runs (
          run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, version TEXT NOT NULL,
          frozen_run_id TEXT NOT NULL, frozen_cutoff TEXT NOT NULL,
          source_safety_hash TEXT NOT NULL, recovered_hash TEXT NOT NULL,
          cost_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS research_decision_cells (
          run_id TEXT NOT NULL, ticker TEXT NOT NULL, cell TEXT NOT NULL,
          evidence_version TEXT NOT NULL, policy TEXT NOT NULL,
          snapshot_hash TEXT NOT NULL, snapshot_json TEXT NOT NULL,
          decision_json TEXT NOT NULL, PRIMARY KEY (run_id,ticker,cell)
        );
        CREATE TRIGGER IF NOT EXISTS research_decision_runs_no_update BEFORE UPDATE ON research_decision_runs
          BEGIN SELECT RAISE(ABORT,'frozen research run'); END;
        CREATE TRIGGER IF NOT EXISTS research_decision_runs_no_delete BEFORE DELETE ON research_decision_runs
          BEGIN SELECT RAISE(ABORT,'frozen research run'); END;
        CREATE TRIGGER IF NOT EXISTS research_decision_cells_no_update BEFORE UPDATE ON research_decision_cells
          BEGIN SELECT RAISE(ABORT,'frozen research decision'); END;
        CREATE TRIGGER IF NOT EXISTS research_decision_cells_no_delete BEFORE DELETE ON research_decision_cells
          BEGIN SELECT RAISE(ABORT,'frozen research decision'); END;
    """)
    conn.commit()
    return conn


def run(cfg: Any, *, sidecar_path: str | Path | None = None,
        now: datetime | None = None) -> dict[str, Any]:
    point = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    path = Path(sidecar_path) if sidecar_path else gate_audit._sidecar_path(cfg.db_path)
    source = gate_audit._source(cfg.db_path)
    frozen_db = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    frozen_db.row_factory = sqlite3.Row
    try:
        source.execute("BEGIN")
        before = gate_audit._safety_hash(source)
        frozen_run = frozen_db.execute("""SELECT * FROM validation_runs WHERE version=?
            ORDER BY created_at DESC LIMIT 1""", (gate_audit.VERSION,)).fetchone()
        if not frozen_run:
            raise ValueError("Phase 1.7E frozen cohort missing")
        cutoff = expectations._utc(frozen_run["source_cutoff"])
        if cutoff > point:
            raise ValueError("frozen evidence cutoff lies in the future")
        rows = frozen_db.execute("SELECT * FROM validation_cases WHERE run_id=?",
                                 (frozen_run["run_id"],)).fetchall()
        by_ticker = {row["ticker"]: row for row in rows}
        if set(TARGETS) - set(by_ticker):
            raise ValueError("target not present in frozen cohort")
        cells: list[tuple[str, str, str, dict[str, Any], dict[str, Any]]] = []
        for ticker in TARGETS:
            frozen = json.loads(by_ticker[ticker]["snapshot_json"])
            original, recovered = _published_evidence(ticker, frozen, cutoff, point)
            for cell, evidence_version, policy in CELLS:
                added = recovered if evidence_version == "RECOVERED" else []
                decision = assess(cfg, frozen, original, added, policy, cutoff)
                snapshot = {
                    "frozen_case_hash": by_ticker[ticker]["snapshot_hash"],
                    "frozen_cutoff": cutoff.isoformat(), "original_evidence": original,
                    "recovered_evidence": added,
                    "recovery_mode": "PUBLISHED_BY_CUTOFF_RETRIEVED_LATER" if added else "ORIGINAL_RECORDED",
                    "evidence_version": evidence_version, "policy": policy,
                }
                cells.append((ticker, cell, evidence_version, snapshot, decision))
        if gate_audit._safety_hash(source) != before:
            raise RuntimeError("production state changed during read-only experiment")
        source.execute("ROLLBACK")
    finally:
        source.close()
        frozen_db.close()
    recovered_hash = gate_audit._hash(_sources())
    run_id = gate_audit._hash({"version": VERSION, "frozen_run": frozen_run["run_id"],
                              "recovered_hash": recovered_hash,
                              "guidance_hash": gate_audit._hash(expectations._primary_sources())})[:24]
    shadow = _open_sidecar(path)
    try:
        with shadow:
            shadow.execute("INSERT OR IGNORE INTO research_decision_runs VALUES (?,?,?,?,?,?,?,?)",
                           (run_id, point.isoformat(), VERSION, frozen_run["run_id"],
                            cutoff.isoformat(), before, recovered_hash,
                            gate_audit._json({"agent_calls": 0, "paid_web_calls": 0,
                                              "incremental_vendor_cost_usd": 0})))
            for ticker, cell, evidence_version, snapshot, decision in cells:
                shadow.execute("INSERT OR IGNORE INTO research_decision_cells VALUES (?,?,?,?,?,?,?,?)",
                               (run_id, ticker, cell, evidence_version,
                                snapshot["policy"], gate_audit._hash(snapshot),
                                gate_audit._json(snapshot), gate_audit._json(decision)))
    finally:
        shadow.close()
    return status(cfg, sidecar_path=path, run_id=run_id)


def status(cfg: Any, *, sidecar_path: str | Path | None = None,
           run_id: str | None = None) -> dict[str, Any]:
    path = Path(sidecar_path) if sidecar_path else gate_audit._sidecar_path(cfg.db_path)
    if not path.exists():
        return {"status": "NOT_RUN", "version": VERSION}
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        try:
            row = (conn.execute("SELECT * FROM research_decision_runs WHERE run_id=?", (run_id,)).fetchone()
                   if run_id else conn.execute("SELECT * FROM research_decision_runs ORDER BY created_at DESC LIMIT 1").fetchone())
        except sqlite3.OperationalError:
            return {"status": "NOT_RUN", "version": VERSION}
        if not row:
            return {"status": "NOT_RUN", "version": VERSION}
        cases = conn.execute("SELECT * FROM research_decision_cells WHERE run_id=? ORDER BY ticker,cell",
                             (row["run_id"],)).fetchall()
        tally = {cell: {"examined": 0, "completed_research": 0, "confirmed_inflections": 0,
                        "financially_eligible": 0, "expectations_assessable": 0,
                        "fully_validated": 0} for cell, _, _ in CELLS}
        results: dict[str, dict[str, Any]] = {}
        hashes_ok = True
        for case in cases:
            hashes_ok &= gate_audit._hash(json.loads(case["snapshot_json"])) == case["snapshot_hash"]
            decision = json.loads(case["decision_json"])
            results.setdefault(case["ticker"], {})[case["cell"]] = decision
            counts = tally[case["cell"]]
            counts["examined"] += 1
            counts["completed_research"] += int(decision["research_complete"])
            counts["confirmed_inflections"] += int(decision["business_inflection"] == "BUSINESS_INFLECTION_CONFIRMED")
            counts["financially_eligible"] += int(decision["financial_eligibility"] == "FINANCIALLY_ELIGIBLE")
            counts["expectations_assessable"] += int(decision["expectations_assessment"] in {
                "EXPECTATIONS_LARGELY_PRICED_IN", "VALUATION_UNATTRACTIVE",
                "POSITIVE_EXPECTATIONS_GAP_SUPPORTED"})
            counts["fully_validated"] += int(decision["validation_qualified"])
        return {"status": "COMPLETED", "version": VERSION, "run_id": row["run_id"],
                "frozen_cutoff": row["frozen_cutoff"], "created_at": row["created_at"],
                "cells": tally, "candidates": results,
                "snapshot_hash_ok": bool(hashes_ok),
                "source_safety_hash": row["source_safety_hash"],
                "cost": json.loads(row["cost_json"]), "production_permission": "NONE"}
    finally:
        conn.close()
