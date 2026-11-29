"""Point-in-time expectations census and isolated research-only comparison."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from services import emerging_current_state
from services import eit_validation_gate_audit as gate_audit
from services import emerging_research_integrity as integrity


VERSION = "EIT-EXPECTATIONS-FALLBACK-v0.5-SHADOW"
BASELINE_CUTOFF = "2026-10-12T15:46:29+00:00"
PRIORITY = ("BWXT", "DIOD", "KRMN", "CECO", "S")
OPTIONAL_CONTROL_FIELDS = {
    "historical_valuation_range", "earnings_price_reaction", "peer_multiples",
    "price_performance_3m_6m_1y", "estimate_revisions",
}
SCENARIO_FACTORS = {
    "BEAR": (0.90, 0.85, 0.80),
    "BASE": (1.00, 1.00, 1.00),
    "BULL": (1.10, 1.15, 1.20),
}


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, default=str)


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("source timestamp lacks timezone")
    return parsed.astimezone(timezone.utc)


def _open_shadow(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS expectations_audit_runs (
          run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
          baseline_cutoff TEXT NOT NULL, comparison_cutoff TEXT NOT NULL,
          version TEXT NOT NULL, source_safety_hash TEXT NOT NULL,
          population_count INTEGER NOT NULL, sample_json TEXT NOT NULL,
          cost_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS expectations_audit_cases (
          run_id TEXT NOT NULL, ticker TEXT NOT NULL, group_name TEXT NOT NULL,
          source_updated_at TEXT, snapshot_hash TEXT NOT NULL,
          snapshot_json TEXT NOT NULL, coverage_json TEXT NOT NULL,
          control_json TEXT, shadow_json TEXT,
          PRIMARY KEY (run_id,ticker,group_name)
        );
        CREATE TRIGGER IF NOT EXISTS expectations_audit_runs_update
          BEFORE UPDATE ON expectations_audit_runs
          BEGIN SELECT RAISE(ABORT,'frozen expectations run'); END;
        CREATE TRIGGER IF NOT EXISTS expectations_audit_runs_delete
          BEFORE DELETE ON expectations_audit_runs
          BEGIN SELECT RAISE(ABORT,'frozen expectations run'); END;
        CREATE TRIGGER IF NOT EXISTS expectations_audit_cases_update
          BEFORE UPDATE ON expectations_audit_cases
          BEGIN SELECT RAISE(ABORT,'frozen expectations case'); END;
        CREATE TRIGGER IF NOT EXISTS expectations_audit_cases_delete
          BEFORE DELETE ON expectations_audit_cases
          BEGIN SELECT RAISE(ABORT,'frozen expectations case'); END;
    """)
    conn.commit()
    return conn


def _baseline_rows(conn: sqlite3.Connection, cutoff: datetime) -> list[dict[str, Any]]:
    since = (cutoff - timedelta(days=14)).isoformat()
    rows = conn.execute("""SELECT ticker,issuer_id,updated_at,candidate_pack_json
        FROM emerging_candidates WHERE updated_at BETWEEN ? AND ?
        ORDER BY updated_at DESC,ticker""", (since, cutoff.isoformat())).fetchall()
    result: dict[str, dict[str, Any]] = {}
    issuers: set[str] = set()
    for row in rows:
        issuer = row["issuer_id"] or row["ticker"]
        if issuer in issuers:
            continue
        issuers.add(issuer)
        result[row["ticker"]] = {
            "ticker": row["ticker"], "updated_at": row["updated_at"],
            "pack": json.loads(row["candidate_pack_json"] or "{}"),
            "source_kind": "CURRENT_ROW_AT_CUTOFF",
        }
    # A later upsert may replace a row in the baseline population. The
    # earliest subsequent revision retains its actual pre-update dossier.
    for row in conn.execute("""SELECT ticker,observed_at,previous_json
        FROM emerging_decision_revisions WHERE observed_at>?
        ORDER BY observed_at,ticker""", (cutoff.isoformat(),)):
        if row["ticker"] in result or not row["previous_json"]:
            continue
        previous = json.loads(row["previous_json"])
        updated = previous.get("updated_at") or ""
        if not since <= updated <= cutoff.isoformat():
            continue
        result[row["ticker"]] = {
            "ticker": row["ticker"], "updated_at": updated,
            "revision": previous, "source_kind": "PRESERVED_PRE_UPDATE_REVISION",
        }
    return [result[ticker] for ticker in sorted(result)]


def _field_categories(fields: dict[str, Any], evidence: list[dict[str, Any]]) -> dict[str, str]:
    available = {str(row.get("metric")) for row in evidence
                 if row.get("field_state") == "AVAILABLE"}
    categories = {}
    for field, present in fields.items():
        if present:
            categories[field] = "AVAILABLE_IN_CONTROL"
        elif field in OPTIONAL_CONTROL_FIELDS:
            categories[field] = "POLICY_REQUIRES_UNNECESSARY_FIELD"
        elif field == "consensus_estimates":
            categories[field] = "UNVERIFIED_IN_APPROVED_RECORD"
        elif field == "guidance_changes" and "guidance" in available:
            categories[field] = "EXTRACTED_BUT_NOT_MAPPED"
        else:
            categories[field] = "NOT_VERIFIED_IN_LOCAL_EVIDENCE"
    return categories


def _coverage(row: dict[str, Any]) -> dict[str, Any]:
    pack = row.get("pack") or {}
    revision = row.get("revision") or {}
    dossier = ((pack.get("deterministic") or {}).get("deep_research_dossier") or {})
    exp = dossier.get("current_expectations") or revision.get("expectations") or {}
    valuation = dossier.get("valuation_and_peers") or revision.get("valuation") or {}
    quote = pack.get("quote") or {}
    evidence = pack.get("evidence_registry") or revision.get("financial_evidence") or []
    fields = exp.get("fields") or {}
    categories = _field_categories(fields, evidence)
    metrics = {str(item.get("metric")) for item in evidence
               if item.get("field_state") == "AVAILABLE"}
    values = valuation.get("values") or {}
    expanded = {
        "reported_revenue": "revenue" in metrics or "net_revenue" in metrics,
        "reported_fcf": "free_cash_flow" in metrics,
        "cash": "cash" in metrics,
        "debt": "debt" in metrics,
        "share_count": "share_count" in metrics,
        "market_cap": integrity.number(quote.get("market_cap")) is not None,
        "opaque_forward_pe_quote": integrity.number(quote.get("forward_pe")) is not None,
        "enterprise_value_in_packet": values.get("enterprise_value") is not None,
        "fcf_yield_in_packet": values.get("fcf_yield") is not None,
        "dated_management_guidance_in_packet": "guidance" in metrics,
        "verified_numeric_consensus": any(
            (exp.get("revision_state") or {}).get(key) is not None for key in (
                "consensus_revenue", "consensus_ebitda", "consensus_eps")),
        "numeric_eps_or_revenue_revision": any(
            (exp.get("revision_state") or {}).get(key) is not None for key in (
                "eps_revision_7d", "eps_revision_30d", "revenue_revision_30d")),
    }
    return {
        "status": exp.get("status"), "fields": fields, "categories": categories,
        "control_missing": exp.get("missing") or [], "expanded_inputs": expanded,
        "source_kind": row["source_kind"],
    }


def _primary_sources() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "public_sources" / "eit_expectations_primary_sources.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_primary(primary: dict[str, Any], cutoff: datetime) -> None:
    if not primary:
        return
    if not primary.get("retrieved_not_before") or _utc(primary["retrieved_not_before"]) > cutoff:
        raise ValueError("primary source retrieved after comparison cutoff")
    for item in primary.get("observations") or []:
        if not item.get("source") or not item.get("published_at"):
            raise ValueError("primary source lacks provenance")
        if item["published_at"] > cutoff.date().isoformat():
            raise ValueError("primary source published after comparison cutoff")
        if item.get("event_date", "") > cutoff.date().isoformat():
            raise ValueError("primary source event after comparison cutoff")
        if item.get("kind") == "MANAGEMENT_GUIDANCE" and (
                not item.get("metric") or not item.get("period") or
                integrity.number(item.get("low")) is None):
            raise ValueError("management guidance lacks metric, period or value")


def _guidance(primary: dict[str, Any], metric: str) -> dict[str, Any] | None:
    return next((item for item in primary.get("observations") or []
                 if item.get("kind") == "MANAGEMENT_GUIDANCE"
                 and item.get("metric") == metric), None)


def _valuation_context(state: dict[str, Any], primary: dict[str, Any],
                       cutoff: datetime) -> dict[str, Any]:
    candidate = state.get("candidate") or {}
    pack = candidate.get("candidate_pack") or {}
    quote = pack.get("quote") or {}
    dossier = ((pack.get("deterministic") or {}).get("deep_research_dossier") or {})
    valuation = dossier.get("valuation_and_peers") or {}
    price_date = str(quote.get("market_as_of") or "")[:10]
    metadata_at = str(quote.get("metadata_as_of") or quote.get("as_of") or "")
    valid_market = bool(price_date and price_date <= cutoff.date().isoformat()
                        and metadata_at and _utc(metadata_at) <= cutoff)
    market_cap = integrity.number(quote.get("market_cap")) if valid_market else None
    market_cap = market_cap if market_cap is not None and market_cap > 0 else None
    ev_row = (valuation.get("values") or {}).get("enterprise_value") or {}
    balance_end = str(ev_row.get("balance_sheet_period") or "")[:10]
    capital_events = [item for item in primary.get("observations") or []
                      if item.get("kind") == "POST_BALANCE_EVENT"
                      and (not balance_end or item.get("event_date", "") > balance_end)]
    stale_capital = bool(capital_events) or (valuation.get(
        "capital_structure_current_status") == "POST_PERIOD_EVENT_UNRECONCILED")
    ev = integrity.number(ev_row.get("value")) if (
        not stale_capital and ev_row.get("comparison_basis") ==
        "MARKET_CAP_PLUS_VERIFIED_NET_DEBT" and balance_end and market_cap
        and str(ev_row.get("period") or "")[:10] == price_date) else None
    if ev is not None and market_cap is not None:
        net_debt = ev - market_cap
    else:
        net_debt = None
    revenue = _guidance(primary, "revenue")
    ebitda = _guidance(primary, "adjusted_ebitda")
    revenue_mid = ((float(revenue["low"]) + float(revenue.get("high") or revenue["low"])) / 2
                   if revenue else None)
    ebitda_mid = ((float(ebitda["low"]) + float(ebitda.get("high") or ebitda["low"])) / 2
                  if ebitda else None)
    annual = revenue and revenue["period"].startswith("FY")
    balance_age_days = ((cutoff.date() - datetime.fromisoformat(balance_end).date()).days
                        if balance_end else None)
    return {
        "market_cap": market_cap, "market_cap_source": quote.get("metadata_source"),
        "market_cap_as_of": metadata_at or None,
        "reference_price": quote.get("price"), "reference_price_as_of": price_date or None,
        "enterprise_value": ev, "net_debt": net_debt,
        "balance_sheet_period": balance_end or None,
        "balance_sheet_age_days": balance_age_days,
        "capital_structure": "POST_EVENT_UNRECONCILED" if stale_capital else (
            "BALANCE_DATE_BASIS_NOT_CURRENT" if ev is not None else "UNRESOLVED"),
        "post_balance_events": capital_events,
        "guidance_revenue_mid": revenue_mid, "guidance_revenue_period": (
            revenue or {}).get("period"),
        "guidance_ebitda_mid": ebitda_mid,
        "market_cap_to_guidance_revenue": round(market_cap / revenue_mid, 2)
            if market_cap and revenue_mid and annual else None,
        "ev_to_guidance_revenue": round(ev / revenue_mid, 2)
            if ev and revenue_mid and annual else None,
        "ev_to_guidance_adjusted_ebitda": round(ev / ebitda_mid, 2)
            if ev and ebitda_mid and ebitda_mid > 0 else None,
        "valuation_attractiveness": "UNDETERMINED_NO_VERIFIED_PEER_OR_HISTORY",
    }


def _scenarios(primary: dict[str, Any], valuation: dict[str, Any]) -> dict[str, Any]:
    revenue = _guidance(primary, "revenue")
    ebitda = _guidance(primary, "adjusted_ebitda")
    operating = _guidance(primary, "non_gaap_operating_income")
    if not revenue:
        return {"status": "UNAVAILABLE", "cases": {}}
    base_revenue = (float(revenue["low"]) + float(revenue.get("high") or revenue["low"])) / 2
    profit = ebitda or operating
    base_profit = ((float(profit["low"]) + float(profit.get("high") or profit["low"])) / 2
                   if profit else None)
    current_multiple = valuation.get("ev_to_guidance_adjusted_ebitda") if ebitda else None
    cases = {}
    for name, (revenue_factor, profit_factor, multiple_factor) in SCENARIO_FACTORS.items():
        scenario_revenue = base_revenue * revenue_factor
        scenario_profit = base_profit * profit_factor if base_profit is not None else None
        exit_multiple = current_multiple * multiple_factor if current_multiple else None
        equity = (scenario_profit * exit_multiple - valuation["net_debt"]
                  if scenario_profit is not None and exit_multiple is not None
                  and valuation.get("net_debt") is not None else None)
        market_cap = valuation.get("market_cap")
        cases[name] = {
            "revenue": round(scenario_revenue, 2),
            "revenue_basis": revenue["basis"],
            "profit_metric": (profit or {}).get("metric"),
            "profit": round(scenario_profit, 2) if scenario_profit is not None else None,
            "profit_margin_pct": round(100 * scenario_profit / scenario_revenue, 2)
                if scenario_profit is not None and scenario_revenue else None,
            "fcf": None, "fcf_reason": "No reported cash-flow bridge for scenario",
            "exit_ev_to_adjusted_ebitda": round(exit_multiple, 2)
                if exit_multiple else None,
            "net_debt_assumption": valuation.get("net_debt"),
            "dilution_assumption": "UNMODELED; future share count not verified",
            "implied_equity_value": round(equity, 2) if equity is not None else None,
            "return_sensitivity_pct": round(100 * (equity / market_cap - 1), 2)
                if equity is not None and market_cap else None,
        }
    return {
        "status": "SENSITIVITY_ONLY", "horizon": revenue["period"],
        "source_type": "INTERNAL_SCENARIO_NOT_CONSENSUS",
        "revenue_guidance_source": revenue["source"],
        "profit_guidance_source": (profit or {}).get("source"),
        "assumptions": {name: list(factors) for name, factors in SCENARIO_FACTORS.items()},
        "cases": cases,
    }


def _compare(cfg: Any, state: dict[str, Any], primary: dict[str, Any],
             cutoff: datetime) -> tuple[dict[str, Any], dict[str, Any]]:
    control = gate_audit._control(cfg, state)
    risk_primary = gate_audit._primary_sources().get(
        (state.get("candidate") or {}).get("ticker") or "", {})
    risk = gate_audit._risk_aware(state, control, risk_primary)
    valuation = _valuation_context(state, primary, cutoff)
    scenarios = _scenarios(primary, valuation)
    guidance = [item for item in primary.get("observations") or []
                if item.get("kind") == "MANAGEMENT_GUIDANCE"]
    business = risk["business_thesis"]
    limited = bool(guidance and valuation.get("market_cap") and
                   scenarios.get("status") == "SENSITIVITY_ONLY")
    if business == "NOT_CONFIRMED":
        decision = "INFLECTION_NOT_CONFIRMED"
    elif risk["financial_eligibility"] == "HARD_BLOCK":
        decision = "FINANCIAL_HARD_BLOCK_RETAINED"
    elif business != "CONFIRMED":
        decision = "BUSINESS_EVIDENCE_INCOMPLETE"
    elif not limited:
        decision = "EXPECTATIONS_RESEARCH_INCOMPLETE"
    else:
        decision = "LIMITED_EXPECTATIONS_ASSESSMENT_ONLY"
    gaps = list(dict.fromkeys(
        risk["remaining_critical"] +
        (["post-transaction balance sheet unresolved"] if valuation[
            "capital_structure"] == "POST_EVENT_UNRECONCILED" else []) +
        (["verified analyst consensus unavailable"] if not any(
            x.get("kind") == "EXTERNAL_CONSENSUS" for x in primary.get("observations") or []
        ) else [])))
    shadow = {
        "decision": decision, "business_inflection": business,
        "financial_eligibility": risk["financial_eligibility"],
        "expectations_coverage": "GUIDANCE_AND_MARKET_CONTEXT" if limited else (
            "PARTIAL" if guidance else "UNVERIFIED"),
        "verified_external_consensus": "UNAVAILABLE_IN_APPROVED_RECORD",
        "management_guidance": guidance,
        "valuation": valuation, "internal_scenarios": scenarios,
        "expectations_gap": "UNRESOLVED_WITHOUT_VERIFIED_MARKET_EXPECTATIONS",
        "comparison_limitation": (
            "BASE_STATE_FROZEN_BUT_PRIMARY_SOURCE_RECOVERY_AND_FALLBACK_POLICY_BOTH_CHANGE; "
            "NOT_A_PURE_POLICY_CAUSAL_TEST"),
        "remaining_critical_gaps": gaps,
        "risk_codes": risk["risk_codes"],
        "trade_readiness": "NOT_ASSESSED",
        "production_permission": "NONE", "real_capital_permission": "DISABLED",
        "research_cost": {"agent_calls": 0, "paid_web_calls": 0,
                          "incremental_vendor_cost_usd": 0},
    }
    return control, shadow


def run(cfg: Any, *, now: datetime | None = None,
        baseline_cutoff: str = BASELINE_CUTOFF,
        sidecar_path: str | Path | None = None) -> dict[str, Any]:
    point = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    baseline = _utc(baseline_cutoff)
    if baseline > point:
        raise ValueError("baseline is after comparison cutoff")
    source = gate_audit._source(cfg.db_path)
    try:
        source.execute("BEGIN")
        safety = gate_audit._safety_hash(source)
        population = _baseline_rows(source, baseline)
        if not population:
            raise ValueError("baseline population not found")
        old_shadow = Path(sidecar_path) if sidecar_path else gate_audit._sidecar_path(cfg.db_path)
        selected = source_cohort(old_shadow)
        primaries = _primary_sources()
        cases = []
        for row in population:
            coverage = _coverage(row)
            cases.append((row["ticker"], "CENSUS", row["updated_at"],
                          {"baseline": row, "baseline_cutoff": baseline.isoformat()},
                          coverage, None, None))
        for ticker, group in selected:
            primary = primaries.get(ticker) or {}
            _validate_primary(primary, point)
            state = emerging_current_state.get_current_ebd_candidate_state(
                source, ticker, now=point)
            control, shadow = _compare(cfg, state, primary, point)
            snapshot = {"state": state, "primary": primary,
                        "comparison_cutoff": point.isoformat(),
                        "version": VERSION}
            old = next((row for row in population if row["ticker"] == ticker), None)
            cases.append((ticker, group, (state.get("candidate") or {}).get("updated_at"),
                          snapshot, _coverage(old) if old else {}, control, shadow))
        if gate_audit._safety_hash(source) != safety:
            raise RuntimeError("production state changed during read-only audit")
        source.execute("ROLLBACK")
    finally:
        source.close()
    run_id = _hash({"version": VERSION, "point": point.isoformat(),
                    "baseline": baseline.isoformat(), "safety": safety,
                    "selected": selected})[:24]
    shadow_db = _open_shadow(old_shadow)
    try:
        with shadow_db:
            shadow_db.execute("INSERT OR IGNORE INTO expectations_audit_runs VALUES (?,?,?,?,?,?,?,?,?)",
                              (run_id, point.isoformat(), baseline.isoformat(),
                               point.isoformat(), VERSION, safety, len(population),
                               _json(selected), _json({"agent_calls": 0,
                                   "paid_web_calls": 0, "incremental_vendor_cost_usd": 0})))
            for ticker, group, updated, snapshot, coverage, control, alternative in cases:
                shadow_db.execute("""INSERT OR IGNORE INTO expectations_audit_cases
                    VALUES (?,?,?,?,?,?,?,?,?)""",
                    (run_id, ticker, group, updated, _hash(snapshot), _json(snapshot),
                     _json(coverage), _json(control) if control else None,
                     _json(alternative) if alternative else None))
    finally:
        shadow_db.close()
    return status(cfg, sidecar_path=old_shadow, run_id=run_id)


def source_cohort(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        raise ValueError("Phase 1.7E frozen cohort not found")
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        row = conn.execute("""SELECT run_id FROM validation_runs
            WHERE version='EIT-VALIDATION-RISK-AWARE-v0.5-SHADOW'
              AND source_cutoff<=? ORDER BY created_at DESC LIMIT 1""",
                           (BASELINE_CUTOFF,)).fetchone()
        if not row:
            raise ValueError("Phase 1.7E frozen cohort not found")
        members = conn.execute("""SELECT ticker,stratum FROM validation_cases
            WHERE run_id=? ORDER BY stratum,ticker""", (row[0],)).fetchall()
    finally:
        conn.close()
    grouped: dict[str, list[str]] = {}
    for ticker, stratum in members:
        grouped.setdefault(stratum, []).append(ticker)
    return [(ticker, "PRIORITY") for ticker in PRIORITY] + [
        (ticker, "SAMPLE_" + stratum.upper()) for stratum in sorted(grouped)
        if stratum != "principal" for ticker in grouped[stratum][:2]
    ]


def status(cfg: Any, *, sidecar_path: str | Path | None = None,
           run_id: str | None = None) -> dict[str, Any]:
    path = Path(sidecar_path) if sidecar_path else gate_audit._sidecar_path(cfg.db_path)
    if not path.exists():
        return {"status": "NOT_RUN", "version": VERSION}
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        sql = "SELECT * FROM expectations_audit_runs"
        try:
            row = (conn.execute(sql + " WHERE run_id=?", (run_id,)).fetchone()
                   if run_id else conn.execute(sql + " ORDER BY created_at DESC LIMIT 1").fetchone())
        except sqlite3.OperationalError:
            row = None
        if not row:
            return {"status": "NOT_RUN", "version": VERSION}
        cases = conn.execute("SELECT * FROM expectations_audit_cases WHERE run_id=?",
                             (row["run_id"],)).fetchall()
        tally: Counter[str] = Counter()
        categories: Counter[str] = Counter()
        expanded: Counter[str] = Counter()
        comparisons = []
        hashes_ok = True
        for case in cases:
            snap = json.loads(case["snapshot_json"])
            hashes_ok &= _hash(snap) == case["snapshot_hash"]
            if case["group_name"] == "CENSUS":
                coverage = json.loads(case["coverage_json"])
                for field, present in coverage.get("fields", {}).items():
                    tally[field + ("_present" if present else "_missing")] += 1
                for field, label in coverage.get("categories", {}).items():
                    categories[field + ":" + label] += 1
                for field, present in coverage.get("expanded_inputs", {}).items():
                    expanded[field + ("_present" if present else "_missing")] += 1
            else:
                comparisons.append({"ticker": case["ticker"],
                                    "group": case["group_name"],
                                    "source_updated_at": case["source_updated_at"],
                                    "control": json.loads(case["control_json"]),
                                    "shadow": json.loads(case["shadow_json"])})
        return {"status": "FROZEN", "version": row["version"],
                "run_id": row["run_id"], "baseline_cutoff": row["baseline_cutoff"],
                "comparison_cutoff": row["comparison_cutoff"],
                "population_count": row["population_count"],
                "comparison_count": len(comparisons), "snapshot_hash_ok": bool(hashes_ok),
                "field_coverage": dict(tally), "field_categories": dict(categories),
                "expanded_input_coverage": dict(expanded), "comparisons": comparisons,
                "cost": json.loads(row["cost_json"]),
                "source_safety_hash": row["source_safety_hash"],
                "production_policy_changed": False, "real_capital": "DISABLED"}
    finally:
        conn.close()
