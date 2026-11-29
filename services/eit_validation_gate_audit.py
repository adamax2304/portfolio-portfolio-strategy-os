"""Read-only EBD/EIT gate census with an isolated, frozen shadow comparison."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from services import emerging_current_state
from services import emerging_inflection_trading as eit


VERSION = "EIT-VALIDATION-RISK-AWARE-v0.5-SHADOW"
PRINCIPALS = ("KRMN", "CECO", "BWXT", "DIOD", "S")
STRATA = ("financial_reject", "high_score", "near_threshold", "evidence_incomplete", "negative_control")
REASON_CODES = (
    "TRUE_FINANCIAL_HARD_BLOCK", "ELEVATED_FINANCIAL_RISK",
    "TEMPORARY_CASH_DISTORTION", "ACQUISITION_DISTORTION",
    "VALUATION_CONCERN", "RESEARCH_DATA_INCOMPLETE",
    "FINANCIAL_MODEL_ERROR", "BUSINESS_INFLECTION_NOT_CONFIRMED",
    "HARD_RISK_SIGNAL_REQUIRES_VERIFICATION", "CLASSIFICATION_CONFLICT",
)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _source(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(path).resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def _sidecar_path(source_path: str | Path) -> Path:
    return Path(source_path).with_name("eit_validation_shadow.db")


def _sidecar(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS validation_runs (
          run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
          source_schema_version INTEGER NOT NULL, source_cutoff TEXT NOT NULL,
          version TEXT NOT NULL, cohort_json TEXT NOT NULL,
          source_safety_hash TEXT NOT NULL, gate_counts_json TEXT NOT NULL,
          cost_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS validation_cases (
          run_id TEXT NOT NULL, ticker TEXT NOT NULL, stratum TEXT NOT NULL,
          source_candidate_id TEXT, source_updated_at TEXT,
          snapshot_hash TEXT NOT NULL, snapshot_json TEXT NOT NULL,
          control_json TEXT NOT NULL, shadow_json TEXT NOT NULL,
          PRIMARY KEY (run_id, ticker),
          FOREIGN KEY (run_id) REFERENCES validation_runs(run_id)
        );
        CREATE TRIGGER IF NOT EXISTS validation_runs_immutable_update
          BEFORE UPDATE ON validation_runs BEGIN SELECT RAISE(ABORT, 'frozen run'); END;
        CREATE TRIGGER IF NOT EXISTS validation_runs_immutable_delete
          BEFORE DELETE ON validation_runs BEGIN SELECT RAISE(ABORT, 'frozen run'); END;
        CREATE TRIGGER IF NOT EXISTS validation_cases_immutable_update
          BEFORE UPDATE ON validation_cases BEGIN SELECT RAISE(ABORT, 'frozen case'); END;
        CREATE TRIGGER IF NOT EXISTS validation_cases_immutable_delete
          BEFORE DELETE ON validation_cases BEGIN SELECT RAISE(ABORT, 'frozen case'); END;
    """)
    conn.commit()
    return conn


def _safety_hash(conn: sqlite3.Connection) -> str:
    rows = {}
    for table in ("holdings", "eit_positions", "eit_shadow_positions", "eit_setups"):
        rows[table] = [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]
    return _hash(rows)


def _candidate_rows(conn: sqlite3.Connection, cutoff: datetime) -> list[dict[str, Any]]:
    since = (cutoff - timedelta(days=14)).isoformat()
    rows = conn.execute(
        """SELECT ticker, issuer_id, candidate_id, decision, current_state,
                  business_discovery_score, evidence_quality_score, survivability_score,
                  updated_at, candidate_pack_json, discovery_review_json
           FROM emerging_candidates WHERE updated_at BETWEEN ? AND ?
           ORDER BY updated_at DESC, ticker""",
        (since, cutoff.isoformat()),
    ).fetchall()
    seen: set[str] = set()
    unique = []
    for row in rows:
        item = dict(row)
        issuer = item["issuer_id"] or item["ticker"]
        if issuer in seen:
            continue
        seen.add(issuer)
        item["pack"] = json.loads(item.pop("candidate_pack_json") or "{}")
        item["discovery_review"] = json.loads(item.pop("discovery_review_json") or "{}")
        unique.append(item)
    return unique


def _strata(item: dict[str, Any]) -> set[str]:
    det = item["pack"].get("deterministic") or {}
    score = float(item["business_discovery_score"] or 0)
    evidence = float(item["evidence_quality_score"] or 0)
    result = set()
    if item["decision"] == "DROP" or any("FINANC" in x for x in det.get("hard_blockers") or []):
        result.add("financial_reject")
    if score >= 65 and evidence >= 60:
        result.add("high_score")
    if 55 <= score < 65:
        result.add("near_threshold")
    if evidence < 60 or (item["pack"].get("research_completeness") or {}).get("score", 0) < 60:
        result.add("evidence_incomplete")
    if score < 50 or (det.get("change_detector") or {}).get("score", 0) < 30:
        result.add("negative_control")
    return result


def select_cohort(rows: list[dict[str, Any]], *, per_stratum: int = 4) -> list[tuple[str, str]]:
    """Select by frozen research metadata, without any later return or price fields."""
    selected: list[tuple[str, str]] = []
    seen_tickers = set(PRINCIPALS)
    seen_issuers: set[str] = set()
    for stratum in STRATA:
        pool = [row for row in rows if row["ticker"] not in seen_tickers
                and (row["issuer_id"] or row["ticker"]) not in seen_issuers
                and stratum in _strata(row)]
        if stratum == "high_score":
            pool.sort(key=lambda row: (
                (row.get("discovery_review") or {}).get("business_change") == "YES"
                and ((row.get("discovery_review") or {}).get("grounding") or {}).get("status") == "PASS",
                row["updated_at"], row["ticker"]), reverse=True)
        else:
            pool.sort(key=lambda row: (row["updated_at"], row["ticker"]), reverse=True)
        for row in pool[:per_stratum]:
            selected.append((row["ticker"], stratum))
            seen_tickers.add(row["ticker"])
            seen_issuers.add(row["issuer_id"] or row["ticker"])
    return selected


def _primary_sources() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "public_sources" / "eit_validation_primary_sources.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _gate_reasons(cfg: Any, state: dict[str, Any]) -> list[str]:
    _, reasons = eit.intake_policy(cfg, state)
    result = eit.validate_inflection(state)
    return list(dict.fromkeys(reasons + result["missing_critical_evidence"]))


def _control(cfg: Any, state: dict[str, Any]) -> dict[str, Any]:
    allowed, intake_reasons = eit.intake_policy(cfg, state)
    validation = eit.validate_inflection(state)
    return {
        "ebd_state": state["state"], "ebd_decision": (state.get("candidate") or {}).get("decision"),
        "intake_allowed": allowed, "intake_reasons": intake_reasons,
        "research_decision": validation["research_decision"],
        "missing_critical_evidence": validation["missing_critical_evidence"],
        "missing_optional_evidence": validation["missing_optional_evidence"],
        "next_review_condition": validation["next_review_condition"],
    }


def _risk_aware(state: dict[str, Any], control: dict[str, Any],
                primary: dict[str, Any]) -> dict[str, Any]:
    candidate = state.get("candidate") or {}
    pack = candidate.get("candidate_pack") or {}
    det = pack.get("deterministic") or {}
    financing = det.get("financing_and_dilution") or {}
    anti = det.get("anti_shitco") or {}
    latest = financing.get("latest") or {}
    discovery = candidate.get("discovery_review") or {}
    dossier = det.get("deep_research_dossier") or {}
    reasons: list[str] = []
    observed = primary.get("observations") or []
    hard = [x for x in det.get("hard_blockers") or []
            if x not in {"ANTI_SHITCO_OR_FINANCING_BLOCK"}]
    severe_flags = {row.get("flag") for row in anti.get("flags") or []
                    if row.get("flag") in (anti.get("hard_stop_flags") or [])}
    if any(x.get("kind") == "hard_financial_event" and x.get("status") == "VERIFIED"
           for x in observed):
        reasons.append("TRUE_FINANCIAL_HARD_BLOCK")
    if severe_flags or any(x for x in hard if any(term in x for term in
           ("GOING_CONCERN", "COVENANT_DEFAULT", "ISSUER_UNVERIFIED", "INSOLVENCY"))):
        reasons.append("HARD_RISK_SIGNAL_REQUIRES_VERIFICATION")
    if financing.get("hard_block"):
        # Cash-only quarterly burn extrapolation is a warning, not proof that
        # debt is due or that a committed undrawn facility does not exist.
        reasons.append("ELEVATED_FINANCIAL_RISK")
    if latest.get("free_cash_flow") is not None and latest["free_cash_flow"] < 0:
        reasons.append("ELEVATED_FINANCIAL_RISK")
    if any(x.get("kind") == "working_capital_distortion" for x in observed):
        reasons.append("TEMPORARY_CASH_DISTORTION")
    if any(x.get("kind") == "acquisition_distortion" for x in observed):
        reasons.append("ACQUISITION_DISTORTION")
    if any(x.get("kind") == "committed_liquidity" for x in observed) and financing.get("hard_block"):
        reasons.append("FINANCIAL_MODEL_ERROR")
    if any(x.get("kind") == "post_period_capital_event" for x in observed):
        reasons.append("RESEARCH_DATA_INCOMPLETE")
    if any(x.get("kind") == "classification_conflict" for x in observed):
        reasons.append("CLASSIFICATION_CONFLICT")
    if "expectations unverified" in control["missing_critical_evidence"]:
        reasons.append("RESEARCH_DATA_INCOMPLETE")
    if (dossier.get("valuation_and_peers") or {}).get("status") in {"EXPENSIVE", "STRETCHED"}:
        reasons.append("VALUATION_CONCERN")
    grounded = (discovery.get("grounding") or {}).get("status") == "PASS"
    business = discovery.get("business_change")
    if business != "YES" or not grounded:
        reasons.append("BUSINESS_INFLECTION_NOT_CONFIRMED")
    if any(x for x in control["missing_critical_evidence"] if x not in {
            "ANTI_SHITCO_OR_FINANCING_BLOCK", "defense_backlog_quality unverified"}):
        reasons.append("RESEARCH_DATA_INCOMPLETE")
    if "defense_backlog_quality unverified" in control["missing_critical_evidence"] and not any(
            x.get("kind") == "backlog_quality" for x in observed):
        reasons.append("RESEARCH_DATA_INCOMPLETE")
    reasons = list(dict.fromkeys(reasons))
    business_thesis = "CONFIRMED" if business == "YES" and grounded else (
        "NOT_CONFIRMED" if business == "NO" and grounded else "UNRESOLVED")
    if "TRUE_FINANCIAL_HARD_BLOCK" in reasons or "HARD_RISK_SIGNAL_REQUIRES_VERIFICATION" in reasons:
        financial = "HARD_BLOCK"
    elif financing.get("hard_block"):
        financial = "ELEVATED_UNRESOLVED"
    elif any(x.get("kind") == "post_period_capital_event" for x in observed):
        financial = "DATA_INCOMPLETE"
    elif latest.get("debt") is None and (dossier.get("business_model") or "") != "FINANCIAL_INSTITUTION":
        financial = "DATA_INCOMPLETE"
    elif "ELEVATED_FINANCIAL_RISK" in reasons:
        financial = "ELEVATED"
    else:
        financial = "NO_HARD_BLOCK_IDENTIFIED"
    missing = set(control["missing_critical_evidence"])
    missing.discard("ANTI_SHITCO_OR_FINANCING_BLOCK")
    if any(x.get("kind") == "backlog_quality" for x in observed):
        missing.discard("defense_backlog_quality unverified")
    growth_bridge = ((dossier.get("growth") or {}).get("organic_vs_acquired") or {})
    if any(x.get("kind") == "acquisition_distortion" for x in observed) and \
            growth_bridge.get("status") != "AVAILABLE":
        missing.add("organic_vs_acquired_growth unverified")
    intake_quality_reasons = [reason for reason in control.get("intake_reasons") or []
                              if reason not in {"DROPPED", "EBD_DECISION_NOT_RESEARCHABLE",
                                                "ANTI_SHITCO_OR_FINANCING_BLOCK"}]
    # Credit disclosures can refute a cash-only insolvency inference, but do
    # not make post-period liquidity, valuation or the thesis verified.
    qualified = (business_thesis == "CONFIRMED" and financial in
                 {"NO_HARD_BLOCK_IDENTIFIED", "ELEVATED"} and not missing and
                 not intake_quality_reasons and
                 "CLASSIFICATION_CONFLICT" not in reasons and
                 state.get("state") == "CURRENT")
    decision = "VALIDATION_QUALIFIED_SHADOW" if qualified else (
        "BUSINESS_NOT_CONFIRMED" if business_thesis == "NOT_CONFIRMED" else
        "HARD_FINANCIAL_BLOCK" if financial == "HARD_BLOCK" else
        "RESEARCH_INCOMPLETE_SHADOW")
    return {
        "decision": decision, "business_thesis": business_thesis,
        "financial_eligibility": financial,
        "classification_status": ("CONFLICT" if "CLASSIFICATION_CONFLICT" in reasons
                                  else "AS_RECORDED_IN_EBD"),
        "expectations_state": "UNRESOLVED" if "expectations unverified" in missing else "EVALUATED",
        "trade_readiness": "NOT_ASSESSED", "risk_codes": reasons,
        "remaining_critical": sorted(missing),
        "intake_quality_reasons": intake_quality_reasons,
        "primary_source_observations": observed,
        "production_permission": "NONE", "real_capital_permission": "DISABLED",
    }


def _snapshot(state: dict[str, Any], primary: dict[str, Any], cutoff: str) -> dict[str, Any]:
    if primary.get("observations") and (
            not primary.get("retrieved_on") or primary["retrieved_on"] > cutoff[:10]
            or not primary.get("comparison_not_before")
            or datetime.fromisoformat(primary["comparison_not_before"]) >
            datetime.fromisoformat(cutoff)):
        raise ValueError("primary evidence retrieved after cutoff or retrieval date missing")
    for row in primary.get("observations") or []:
        if not row.get("source") or not row.get("as_of") or row["as_of"] > cutoff[:10]:
            raise ValueError("primary evidence missing provenance or published after cutoff")
    return {
        "cutoff": cutoff, "ebd": state, "primary_sources": primary,
        "ebd_version": ((state.get("candidate") or {}).get("candidate_pack") or {}).get("version"),
        "eit_version": eit.VERSION,
        "validation_version": VERSION,
    }


def run(cfg: Any, *, now: datetime | None = None,
        sidecar_path: str | Path | None = None) -> dict[str, Any]:
    point = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    source = _source(cfg.db_path)
    shadow_path = Path(sidecar_path) if sidecar_path else _sidecar_path(cfg.db_path)
    try:
        source.execute("BEGIN")
        schema = int(source.execute("PRAGMA user_version").fetchone()[0])
        safety_before = _safety_hash(source)
        rows = _candidate_rows(source, point)
        cohort = [(ticker, "principal") for ticker in PRINCIPALS]
        cohort += select_cohort(rows)
        sources = _primary_sources()
        gate_counts: Counter[str] = Counter()
        population_gate_counts: Counter[str] = Counter()
        for row in rows:
            current = emerging_current_state.get_current_ebd_candidate_state(
                source, row["ticker"], now=point)
            population_gate_counts.update(set(_gate_reasons(cfg, current)))
        cases = []
        for ticker, stratum in cohort:
            state = emerging_current_state.get_current_ebd_candidate_state(
                source, ticker, now=point)
            primary = sources.get(ticker) or {}
            frozen = _snapshot(state, primary, point.isoformat())
            control = _control(cfg, state)
            alternative = _risk_aware(state, control, primary)
            gate_counts.update(set(_gate_reasons(cfg, state)))
            cases.append((ticker, stratum, frozen, control, alternative))
        if _safety_hash(source) != safety_before:
            raise RuntimeError("read-only source safety hash changed during audit")
        source.execute("ROLLBACK")
    finally:
        source.close()
    run_id = _hash({"version": VERSION, "cutoff": point.isoformat(),
                    "cohort": cohort, "safety": safety_before})[:24]
    shadow = _sidecar(shadow_path)
    try:
        with shadow:
            shadow.execute("""INSERT OR IGNORE INTO validation_runs VALUES (?,?,?,?,?,?,?,?,?)""",
                           (run_id, point.isoformat(), schema, point.isoformat(), VERSION,
                            _json(cohort), safety_before,
                            _json({"cohort": gate_counts, "recent_population": population_gate_counts,
                                   "recent_population_size": len(rows)}),
                            _json({"agent_calls": 0, "web_calls": 0,
                                   "incremental_paid_cost_usd": 0})))
            for ticker, stratum, frozen, control, alternative in cases:
                candidate = frozen["ebd"].get("candidate") or {}
                shadow.execute("""INSERT OR IGNORE INTO validation_cases VALUES (?,?,?,?,?,?,?,?,?)""",
                               (run_id, ticker, stratum, candidate.get("candidate_id"),
                                candidate.get("updated_at"), _hash(frozen), _json(frozen),
                                _json(control), _json(alternative)))
    finally:
        shadow.close()
    return status(cfg, sidecar_path=shadow_path, run_id=run_id)


def status(cfg: Any, *, sidecar_path: str | Path | None = None,
           run_id: str | None = None) -> dict[str, Any]:
    path = Path(sidecar_path) if sidecar_path else _sidecar_path(cfg.db_path)
    if not path.exists():
        return {"status": "NOT_RUN", "version": VERSION}
    conn = _sidecar(path)
    try:
        row = (conn.execute("SELECT * FROM validation_runs WHERE run_id=?", (run_id,)).fetchone()
               if run_id else conn.execute("SELECT * FROM validation_runs ORDER BY created_at DESC LIMIT 1").fetchone())
        if not row:
            return {"status": "NOT_RUN", "version": VERSION}
        cases = []
        snapshot_hash_ok = True
        for item in conn.execute("SELECT * FROM validation_cases WHERE run_id=? ORDER BY stratum,ticker", (row["run_id"],)):
            snap = json.loads(item["snapshot_json"])
            snapshot_hash_ok &= _hash(snap) == item["snapshot_hash"]
            control = json.loads(item["control_json"])
            alternative = json.loads(item["shadow_json"])
            candidate = snap["ebd"].get("candidate") or {}
            cases.append({"ticker": item["ticker"], "stratum": item["stratum"],
                          "candidate_updated_at": item["source_updated_at"],
                          "snapshot_hash": item["snapshot_hash"],
                          "business_score": candidate.get("business_discovery_score"),
                          "evidence_score": candidate.get("evidence_quality_score"),
                          "survivability_score": candidate.get("survivability_score"),
                          "control": control, "risk_aware_shadow": alternative})
        return {"status": "FROZEN", "run_id": row["run_id"],
                "version": row["version"], "source_cutoff": row["source_cutoff"],
                "source_schema_version": row["source_schema_version"],
                "source_safety_hash": row["source_safety_hash"],
                "cohort_count": len(cases), "additional_count": sum(x["stratum"] != "principal" for x in cases),
                "snapshot_hash_ok": bool(snapshot_hash_ok),
                "gate_counts_overlapping": json.loads(row["gate_counts_json"]),
                "cost": json.loads(row["cost_json"]), "cases": cases,
                "production_ebd_changed": False, "core_changed": False,
                "real_eit_capital": "DISABLED"}
    finally:
        conn.close()
