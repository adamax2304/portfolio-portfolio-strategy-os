"""Versioned CORE investment cards and inexpensive marginal-capital advice."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import sqlite3
import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field

from services import core_ig_qs, db
from services.agent_schemas import AgentResearchRequest, EvidenceClaim, StrictAgentModel

POLICY_VERSION = "CORE-INTELLIGENCE-v1.0"
PROMPT_VERSION = "CORE-CARD-v2.3"
ACCUMULATION_POLICY_VERSION = "CORE-ACCUMULATION-v1.2.0"
RECOMMENDATION_SAFETY_VERSION = "CORE-RECOMMENDATION-SAFETY-v1.0.1"
SECTORS = {
    "RSST": "us_equity_overlay", "VEA": "developed_ex_us", "IVV": "broad_us",
    "VTV": "us_value", "GEV": "power_grid", "ETN": "power_grid",
    "PWR": "power_grid", "AVGO": "semiconductors", "TSM": "semiconductors",
    "ANET": "semiconductors", "MU": "semiconductors", "CIBR": "cybersecurity",
    "BWXT": "nuclear_defense", "WMB": "natural_gas", "EQIX": "data_centers",
    "KKR": "private_markets", "ISRG": "healthcare", "XLV": "healthcare",
    "XAR": "defense", "GLDM": "gold", "SGOV": "liquidity", "DBMF": "managed_futures",
    "GLD": "gold", "VGIT": "treasury_duration", "KMLM": "managed_futures", "HUBB": "power_grid",
}
METHODS = {
    "EQIX": "AFFO_PER_SHARE", "KKR": "ADJUSTED_NET_INCOME",
    "MU": "MID_CYCLE_EARNINGS", "WMB": "CASH_EARNINGS_AND_LEVERAGE",
    "RSST": "EQUITY_AND_FUTURES_OVERLAY", "DBMF": "MANAGED_FUTURES_DIVERSIFICATION",
    "SGOV": "BILL_YIELD_AND_LIQUIDITY", "GLDM": "GOLD_HEDGE_AND_OPPORTUNITY_COST",
    "GLD": "GOLD_HEDGE_AND_OPPORTUNITY_COST", "KMLM": "MANAGED_FUTURES_DIVERSIFICATION",
    "VGIT": "TREASURY_DURATION_AND_YIELD",
}
MODEL_METHODS = {"EPS", "FCF_PER_SHARE", "AFFO_PER_SHARE", "DISTRIBUTABLE_EARNINGS",
                 "ADJUSTED_NET_INCOME", "MID_CYCLE_EARNINGS", "ETF_EARNINGS"}
MATERIAL_KEYS = ("period_start", "period_end", "period_kind", "revenue", "net_income",
                 "operating_cash_flow", "capex", "free_cash_flow", "cash", "debt",
                 "shares_outstanding", "metric_sources", "debt_reconciliation",
                 "reconciliation_status", "gross_margin", "operating_margin")
KNOWN_AI = {"AVGO", "TSM", "ANET", "MU", "NVDA", "AMD", "ASML", "AMAT", "LRCX",
            "KLAC", "MRVL", "ARM", "INTC", "QCOM", "MSFT", "GOOGL", "GOOG", "AMZN",
            "META", "ORCL", "DELL", "SMCI", "APH"}
HEALTH_NAMES = ("pharma", "health", "medtronic", "lilly", "abbvie", "abbott",
                "merck", "amgen", "thermo fisher", "boston scientific", "unitedhealth")
AI_NAMES = ("semiconductor", "nvidia", "broadcom", "taiwan semiconductor", "asml",
            "microsoft", "alphabet", "amazon", "arista", "micron", "oracle")
# Narrow primary-business categories, not a claim of no incidental military sales.
NON_DEFENSE_INDUSTRIAL_SIC = {'3523', '3531', '4011', '4210', '4213', '4513', '4953', '3585'}


class ValuationInputs(StrictAgentModel):
    method: Literal["EPS", "FCF_PER_SHARE", "AFFO_PER_SHARE", "DISTRIBUTABLE_EARNINGS",
                    "ADJUSTED_NET_INCOME", "MID_CYCLE_EARNINGS", "ETF_EARNINGS"]
    metric_per_share: float = Field(gt=0)
    metric_definition: str = Field(max_length=300)
    metric_period: Literal["ANNUAL", "TTM", "NORMALIZED_ANNUAL"]
    metric_as_of: str
    currency: Literal["USD"] = "USD"
    security_basis: str = Field(max_length=200)
    reference_price: float = Field(gt=0)
    reference_as_of: str
    horizon_years: float = Field(ge=2, le=3)
    growth_bear_pct: float = Field(ge=-90, le=100)
    growth_base_pct: float = Field(ge=-90, le=100)
    growth_bull_pct: float = Field(ge=-90, le=100)
    multiple_bear: float = Field(gt=0, le=150)
    multiple_base: float = Field(gt=0, le=150)
    multiple_bull: float = Field(gt=0, le=150)
    distribution_per_share_annual: float = Field(default=0, ge=0)
    annual_dilution_pct: float = Field(default=0, ge=-10, le=50)
    hurdle_return_pct: float = Field(default=8, ge=0, le=25)
    assumptions: list[str] = Field(min_length=1, max_length=5)
    evidence_ids: list[str] = Field(min_length=1, max_length=8)
    input_status: Literal["VERIFIED", "DERIVED_VERIFIED", "UNRESOLVED"]


class AssetRoleAssessment(StrictAgentModel):
    method: Literal["GOLD_HEDGE_AND_OPPORTUNITY_COST", "MANAGED_FUTURES_DIVERSIFICATION",
                    "EQUITY_AND_FUTURES_OVERLAY", "BILL_YIELD_AND_LIQUIDITY",
                    "INDEX_EQUITY_VALUATION", "TREASURY_DURATION_AND_YIELD"]
    mandate_intact: bool
    valuation_state: Literal["ATTRACTIVE", "FAIR", "EXPENSIVE", "UNKNOWN"]
    as_of: str
    evidence_ids: list[str] = Field(min_length=1, max_length=6)
    reasoning: str = Field(max_length=500)
    counterevidence: str = Field(max_length=400)
    reassessment_trigger: str = Field(max_length=300)


class CoreEvidenceClaim(EvidenceClaim):
    evidence_ids: list[str] = Field(min_length=1, max_length=6)


class InvestmentUpdate(StrictAgentModel):
    """Lean specialist output; allocation and legacy fields are built in code."""
    ticker: str
    assessment_kind: Literal["OPERATING_COMPANY", "FUND", "RESERVE"]
    thesis_status: Literal["THESIS_STRENGTHENING", "THESIS_INTACT", "THESIS_WATCH",
                           "THESIS_WEAKENING", "THESIS_BROKEN", "UNKNOWN"]
    valuation_state: Literal["ATTRACTIVE", "FAIR", "EXPENSIVE", "UNKNOWN"]
    revisions: Literal["IMPROVING", "STABLE", "WEAKENING", "NOT_APPLICABLE", "UNKNOWN"]
    key_risk: str = Field(max_length=220)
    invalidation: str = Field(max_length=220)
    confidence: float = Field(ge=0, le=100)
    claims: list[CoreEvidenceClaim] = Field(default_factory=list, max_length=4)
    research_requests: list[AgentResearchRequest] = Field(default_factory=list, max_length=1)
    valuation_inputs: ValuationInputs | None = None
    persistence_mechanism: str | None = Field(default=None, max_length=500)
    counterevidence: list[str] = Field(default_factory=list, max_length=4)
    next_review_trigger: str | None = Field(default=None, max_length=300)
    financial_status: Literal["VERIFIED", "UNRESOLVED", "HARD_BLOCK"] = "UNRESOLVED"
    financial_reason: str | None = Field(default=None, max_length=350)
    financial_evidence_ids: list[str] = Field(default_factory=list, max_length=8)
    asset_role_assessment: AssetRoleAssessment | None = None
    critical_evidence_gaps: list[str] = Field(default_factory=list, max_length=6)
    review_level: Literal["STRATEGIC", "VALUATION_UPDATE"] = "VALUATION_UPDATE"


def stamp(now=None) -> str:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat(timespec="seconds")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str,
                                    separators=(",", ":")).encode()).hexdigest()


def settings(cfg) -> dict:
    return dict(core_ig_qs.settings(cfg).get("intelligence") or {})


def enabled(cfg) -> bool:
    policy = settings(cfg)
    if policy.get("enabled") and policy.get("policy_version") != POLICY_VERSION:
        raise ValueError("CORE intelligence policy version mismatch")
    if policy.get('regular_accumulation_enabled') and policy.get('accumulation_policy_version') != ACCUMULATION_POLICY_VERSION:
        raise ValueError('CORE accumulation policy version mismatch')
    return core_ig_qs.enabled(cfg) and bool(policy.get("enabled"))


def age_days(value, now=None) -> float | None:
    if not value:
        return None
    try:
        point = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if point.tzinfo is None:
            point = point.replace(tzinfo=timezone.utc)
        return ((now or datetime.now(timezone.utc)).astimezone(timezone.utc) - point).total_seconds() / 86400
    except (TypeError, ValueError):
        return None


def write(conn, callback, *, attempts=3):
    """Short retryable transaction; never surround provider calls with it."""
    if conn.in_transaction:
        raise RuntimeError("CORE network/transaction boundary has an open transaction")
    for attempt in range(attempts):
        try:
            conn.execute("BEGIN IMMEDIATE")
            result = callback(conn)
            conn.commit()
            return result
        except sqlite3.OperationalError as exc:
            conn.rollback()
            if "locked" not in str(exc).lower() or attempt == attempts - 1:
                raise
            time.sleep(.1 * (2 ** attempt))
        except Exception:
            conn.rollback()
            raise


def ensure_schema(conn):
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='core_source_checks'").fetchone():
        return
    if conn.in_transaction:
        raise RuntimeError("CORE schema initialization requires a clean connection")
    conn.executescript("""
      CREATE TABLE IF NOT EXISTS core_investment_cards(
        id INTEGER PRIMARY KEY AUTOINCREMENT,ticker TEXT NOT NULL,created_at TEXT NOT NULL,
        policy_version TEXT NOT NULL,material_fingerprint TEXT NOT NULL,
        fingerprint TEXT NOT NULL UNIQUE,review_level TEXT NOT NULL,card_json TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS idx_core_cards_ticker ON core_investment_cards(ticker,id);
      CREATE TABLE IF NOT EXISTS core_assessment_history(
        id INTEGER PRIMARY KEY AUTOINCREMENT,ticker TEXT NOT NULL,assessed_at TEXT NOT NULL,
        fingerprint TEXT NOT NULL UNIQUE,assessment_json TEXT NOT NULL,agent_run_id INTEGER);
      CREATE TABLE IF NOT EXISTS core_primary_financials(
        ticker TEXT NOT NULL,source_hash TEXT NOT NULL,created_at TEXT NOT NULL,
        payload_json TEXT NOT NULL,PRIMARY KEY(ticker,source_hash));
      CREATE TABLE IF NOT EXISTS core_research_attempts(
        ticker TEXT NOT NULL,fingerprint TEXT NOT NULL,created_at TEXT NOT NULL,
        status TEXT NOT NULL,result_json TEXT NOT NULL,PRIMARY KEY(ticker,fingerprint,created_at));
      CREATE TABLE IF NOT EXISTS core_intelligence_runs(
        id INTEGER PRIMARY KEY AUTOINCREMENT,job_name TEXT NOT NULL,started_at TEXT NOT NULL,
        finished_at TEXT,status TEXT NOT NULL,policy_version TEXT NOT NULL,details_json TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS core_intelligence_leases(
        lease_key TEXT PRIMARY KEY,owner TEXT NOT NULL,expires_at TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS core_intelligence_notifications(
        delivery_id TEXT PRIMARY KEY,ticker TEXT NOT NULL,created_at TEXT NOT NULL,
        state_signature TEXT NOT NULL,status TEXT NOT NULL,message TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,last_attempt_at TEXT,delivered_at TEXT,error TEXT);
      CREATE TABLE IF NOT EXISTS core_material_corrections(
        id INTEGER PRIMARY KEY AUTOINCREMENT,ticker TEXT NOT NULL,created_at TEXT NOT NULL,
        old_fingerprint TEXT,new_fingerprint TEXT NOT NULL,reason TEXT NOT NULL,
        fingerprint TEXT NOT NULL UNIQUE);
      CREATE TABLE IF NOT EXISTS core_source_checks(
        ticker TEXT PRIMARY KEY,checked_at TEXT NOT NULL,status TEXT NOT NULL,
        material_fingerprint TEXT NOT NULL);
    """)
    conn.commit()


def archive_assessment(conn, ticker, assessment, *, assessed_at=None, agent_run_id=None):
    ensure_schema(conn)
    point = assessed_at or stamp()
    payload = json.dumps(assessment, sort_keys=True, default=str)
    fp = digest([ticker, point, assessment, agent_run_id])
    write(conn, lambda c: c.execute(
        "INSERT OR IGNORE INTO core_assessment_history(ticker,assessed_at,fingerprint,assessment_json,agent_run_id) VALUES(?,?,?,?,?)",
        (ticker, point, fp, payload, agent_run_id)))


def material_fingerprint(record) -> str:
    """Prices, fetch clocks and portfolio cash do not change fundamental research."""
    facts = record.get("company_facts") or {}
    fund = record.get("fund_official_profile") or {}
    holdings = record.get("fund_holdings") or {}
    primary = record.get("primary_reconciliation") or {}
    root = Path(__file__).resolve().parents[1]
    prompt_file = root / "prompts/agents/core_ig_qs_investment_update_v2.md"
    # The fund inventory date and small daily price-driven weight changes do
    # not justify another model call, but a changed constituent set does.
    ssga_members = None
    if (holdings.get("scope") == "FULL_HOLDINGS" and str(
            holdings.get("source_url") or "").startswith(
                "https://www.ssga.com/library-content/products/fund-data/etfs/us/")
            and isinstance(holdings.get("holdings"), list)):
        ssga_members = sorted({
            (str(row.get("ticker") or "").upper(), str(row.get("name") or "").upper())
            for row in holdings["holdings"] if isinstance(row, dict)
        })
    return digest({
        "policy": POLICY_VERSION, "prompt": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(prompt_file.read_bytes()).hexdigest(),
        "facts": {key: facts.get(key) for key in MATERIAL_KEYS if key in facts},
        **({"current_core_strategy_context_sha256": record["core_strategy_context_sha256"]}
           if record.get("core_strategy_context_sha256") else {}),
        "evidence_gap_contract": "EVIDENCE-GAP-RECONCILIATION-v1.0",
        **({"cash_flow_evidence_contract": "QUARTER_FROM_YTD-v1.0"}
           if all(((facts.get("metric_sources") or {}).get(key) or {}).get("reconciliation_status") == "DERIVED_VERIFIED"
                  for key in ("capex", "free_cash_flow")) else {}),
        "primary": {key: primary.get(key) for key in (
            "facts", "debt_reconciliation", "revenue_quality_bridge", "cash_flow_warning",
            "subsequent_event_caution", "liquidity_survivability_bounds", "earnings_normalization_warning", "financing_scope_caution") if key in primary},
        **({"operating_valuation_contract": primary["valuation_source_contract"]}
           if primary.get("valuation_source_contract") else {}),
        "fund": {key: fund.get(key) for key in (
            "expense_ratio_pct", "strategy_source_span") if key in fund},
        "fund_growth": (fund.get("valuation_metrics") or {}).get("earnings_growth_rate_pct"),
        **({"fixed_income_characteristics": fund["fixed_income"]} if fund.get("fixed_income") else {}),
        **({"gold_trust_structure": fund["gold_trust_structure"]} if fund.get("gold_trust_structure") else {}),
        **({"fund_tracking_contract": "FUND-TRACKING-v1.0"} if fund.get("ticker") in {"GLD", "KMLM"} else {}),
        **({'fund_risk_statistics': fund['risk_statistics']} if fund.get('risk_statistics') else {}),
        "fund_research_contract": "ASSET_ROLE_NOT_UNIVERSAL_CAGR-v1.1" if fund else None,
        "holdings_scope": holdings.get("scope"),
        **({"ssga_constituents": ssga_members} if ssga_members is not None else {}),
        "events": record.get("material_events") or [],
        **({"unreviewed_publications": record["unreviewed_publications"]}
           if record.get("unreviewed_publications") else {}),
        "operating": record.get("issuer_quarterly_results") or record.get("issuer_operating_update"),
        "material_evidence": record.get("material_evidence") or [],
        "review_epoch": record.get("review_epoch"),
        "primary_filing": (record.get("official_filing_seeds") or [])[:1],
        "valuation_review_generation": record.get("valuation_review_generation"),
        "assessment_reasoning_effort": record.get("assessment_reasoning_effort", "low"),
        **({"cycle_valuation_contract": record["cycle_valuation_contract"]}
           if record.get("cycle_valuation_contract") else {}),
    })


def save_primary(conn, payload):
    ensure_schema(conn)
    interpretation_hash = digest([
        payload["document_sha256"], payload.get("reconciliation_version"),
        payload.get("facts"), payload.get("debt_reconciliation")])
    write(conn, lambda c: c.execute(
        "INSERT OR IGNORE INTO core_primary_financials VALUES(?,?,?,?)",
        (payload["ticker"], interpretation_hash, stamp(), json.dumps(payload))))


def latest_primary(conn, ticker, *, as_of=None):
    ensure_schema(conn)
    row = conn.execute("SELECT payload_json FROM core_primary_financials WHERE ticker=? "
                       "AND created_at<=? ORDER BY created_at DESC,rowid DESC LIMIT 1",
                       (ticker, as_of or stamp())).fetchone()
    return json.loads(row[0]) if row else {}


def apply_primary(record, primary):
    output = dict(record)
    facts = dict(record.get("company_facts") or {})
    existing = output.get("primary_reconciliation") or {}
    if existing and str(existing.get("period_end") or "") < str(facts.get("period_end") or ""):
        output.pop("primary_reconciliation", None)
        output["superseded_primary_period"] = existing.get("period_end")
    if not primary or str(primary.get("period_end") or "") < str(facts.get("period_end") or ""):
        return output
    output["primary_reconciliation"] = primary
    quarter = {f["metric"]: f for f in primary.get("facts") or []
               if f.get("metric") in {"quarter_revenue", "quarter_net_income"}
               and f.get("period_end") == primary.get("period_end") and f.get("status") == "VERIFIED"}
    if (str(primary.get("period_end")) > str(facts.get("period_end") or "")
            and len(quarter) == 2 and len({f.get("period_start") for f in quarter.values()}) == 1):
        output["superseded_company_facts_period"] = facts.get("period_end")
        facts = {"period_start": quarter["quarter_revenue"]["period_start"], "period_end": primary["period_end"],
                 "period_kind": "quarter", "filed_at": primary["published_at"], "metric_sources": {}}
        for source_metric, target in (("quarter_revenue", "revenue"), ("quarter_net_income", "net_income")):
            f = quarter[source_metric]; facts[target] = f["value"]
            facts["metric_sources"][target] = {"tag": f["definition"], "start": f["period_start"], "end": f["period_end"],
                "unit": f["unit"], "source": f["source"], "reconciliation_status": "VERIFIED"}
        shares = next((f for f in primary.get("facts") or [] if f.get("metric") == "shares_outstanding" and f.get("unit") == "SHARES"), None)
        if shares:
            facts["shares_outstanding"] = shares["value"]
            facts["metric_sources"]["shares_outstanding"] = {"end": shares["period_end"], "source": shares["source"],
                "unit": "SHARES", "tag": shares["definition"]}
    balance_units = {str(f.get('unit') or '').upper() for f in primary.get('facts') or [] if f.get('metric') in {'cash','debt'}}
    if primary.get("debt_reconciliation") and primary["period_end"] == facts.get("period_end") and balance_units.issubset({'USD'}):
        facts["debt"] = primary["debt_reconciliation"]["total_debt"]
        facts["debt_reconciliation"] = primary["debt_reconciliation"]
        facts["cash"] = next((f["value"] for f in primary["facts"] if f["metric"] == "cash"), facts.get("cash"))
    if str(facts.get("period_kind") or "").lower() == "quarter":
        sources = dict(facts.get("metric_sources") or {})
        for source_metric, target in (("quarter_operating_cash_flow", "operating_cash_flow"),
                                      ("quarter_capex", "capex"),
                                      ("quarter_free_cash_flow", "free_cash_flow")):
            matching = [f for f in primary.get("facts") or [] if f.get("metric") == source_metric
                        and f.get("status") == "DERIVED_VERIFIED" and f.get("unit") == "USD"
                        and f.get("period_kind") == "QUARTER" and f.get("consolidation") == "CONSOLIDATED"
                        and f.get("accounting_basis") == "DERIVED_FROM_GAAP" and f.get("period_start") == facts.get("period_start")
                        and f.get("period_end") == facts.get("period_end") and isinstance(f.get("value"), (int, float))
                        and len(f.get("input_documents") or []) >= 2]
            if len(matching) == 1 and facts.get(target) is None:
                f = matching[0]
                facts[target] = f["value"]
                sources[target] = {"unit": "USD", "start": f["period_start"], "end": f["period_end"],
                    "tag": f.get("definition"), "reconciliation_status": "DERIVED_VERIFIED",
                    "transformation": f.get("definition"), "input_facts": f["input_documents"],
                    "rounding_caution": f.get("rounding_caution"),
                    "period_kind": "quarter", "aligned_with_revenue_period": True}
        facts["metric_sources"] = sources
    # A nine-month filing fact must not replace a standalone-quarter cash flow.
    output["company_facts"] = facts
    return output


def primary_evidence(primary):
    output = []
    for fact in primary.get("facts") or []:
        eid = "core_" + digest(fact)[:28]
        output.append({
            "evidence_id": eid, "ticker": primary["ticker"], "metric": fact["metric"],
            "value": fact["value"], "unit": fact["unit"],
            "period": fact["period_end"], "field_state": "AVAILABLE",
            "source_type": "sec_filing" if str(primary.get("url") or "").startswith("https://www.sec.gov/") else "company_ir",
            "source_document": fact["source"],
            "source_timestamp": fact["published_at"], "source_tier": "TIER_1",
            "source_span": json.dumps(fact, sort_keys=True), "confidence": "HIGH",
            "metadata": {"canonical_fact": fact}, "provenance_status": "VERIFIED",
        })
    return output


def annual_metric_evidence(conn, ticker, record, *, now=None):
    """Exact annual/TTM numerators; no annualization of a single quarter."""
    if ticker == "TSM":
        return []  # Ordinary-share to ADR ratio needs verified security-specific evidence.
    facts = record.get("company_facts") or {}
    shares = facts.get("shares_outstanding")
    if not isinstance(shares, (int, float)) or shares <= 0:
        return []
    try:
        rows = [dict(row) for row in db.company_facts_history(conn, ticker, limit=80)]
    except sqlite3.OperationalError:
        return []
    current = stamp(now)
    if facts.get("period_start") and facts.get("period_end") and isinstance(facts.get("net_income"), (int, float)):
        rows.append({**facts, "fingerprint": digest(facts)})
    unique = {}
    for row in rows:
        if not row.get("period_end") or str(row.get("filed_at") or "") > current[:10]:
            continue
        if row.get("period_kind") not in {"quarter", "annual"}:
            continue
        key = (row["period_end"], row["period_kind"])
        if key not in unique or str(row.get("filed_at") or "") > str(unique[key].get("filed_at") or ""):
            unique[key] = row
    annual = sorted([r for r in unique.values() if r["period_kind"] == "annual"],
                    key=lambda r: r["period_end"], reverse=True)
    all_quarters = sorted([r for r in unique.values() if r["period_kind"] == "quarter"],
                          key=lambda r: r["period_end"], reverse=True)
    quarters = all_quarters[:4]
    chosen = []
    coefficients = []
    if len(quarters) == 4:
        try:
            ordered = list(reversed(quarters))
            span = (datetime.fromisoformat(ordered[-1]["period_end"]) -
                    datetime.fromisoformat(ordered[0]["period_start"])).days
            contiguous = all(abs((datetime.fromisoformat(b["period_start"]) -
                                  datetime.fromisoformat(a["period_end"])).days) <= 8
                             for a, b in zip(ordered, ordered[1:]))
            if 330 <= span <= 380 and contiguous:
                chosen = quarters
                coefficients = [1] * 4
        except (KeyError, ValueError, TypeError):
            pass
    # Q4 is often available only inside a 10-K. TTM is annual + current YTD
    # quarters - matching prior-year quarters, never quarter times four.
    if not chosen and annual and all_quarters and all_quarters[0]["period_end"] > annual[0]["period_end"]:
        anchor = annual[0]
        newer = sorted([r for r in all_quarters if r["period_end"] > anchor["period_end"]],
                       key=lambda r: r["period_end"])
        prior = []
        for recent in newer:
            try:
                recent_duration = (datetime.fromisoformat(recent["period_end"]) -
                                   datetime.fromisoformat(recent["period_start"])).days
                matches = [r for r in all_quarters if 350 <= (
                    datetime.fromisoformat(recent["period_end"]) -
                    datetime.fromisoformat(r["period_end"])).days <= 380
                    and abs((datetime.fromisoformat(r["period_end"]) -
                             datetime.fromisoformat(r["period_start"])).days - recent_duration) <= 8]
            except (KeyError, ValueError, TypeError):
                matches = []
            if len(matches) != 1:
                prior = []
                break
            prior.append(matches[0])
        if newer and len(prior) == len(newer):
            try:
                contiguous = 0 < (datetime.fromisoformat(newer[0]["period_start"]) -
                                   datetime.fromisoformat(anchor["period_end"])).days <= 8
                contiguous = contiguous and all(0 < (
                    datetime.fromisoformat(b["period_start"]) -
                    datetime.fromisoformat(a["period_end"])).days <= 8
                    for a, b in zip(newer, newer[1:]))
                if contiguous:
                    chosen = [anchor, *newer, *prior]
                    coefficients = [1] * (1 + len(newer)) + [-1] * len(prior)
            except (KeyError, ValueError, TypeError):
                pass
    if not chosen and annual:
        chosen, coefficients = annual[:1], [1]
    if not chosen:
        return []
    ids = [str(r.get("fingerprint") or r.get("id")) for r in chosen]
    source_date = max(str(r.get("filed_at") or "") for r in chosen)
    output = []
    for source_metric, metric in (("net_income", "earnings_per_share_annual"),
                                  ("free_cash_flow", "fcf_per_share_annual")):
        if any(not isinstance(r.get(source_metric), (int, float)) for r in chosen):
            continue
        value = sum(float(r[source_metric]) * coefficient
                    for r, coefficient in zip(chosen, coefficients)) / shares
        fact = {
            "metric": metric, "value": value, "numerator": source_metric,
            "period_end": max(r["period_end"] for r in chosen),
            "basis": "TTM" if len(chosen) > 1 else "ANNUAL",
            "transformation": "ANNUAL_PLUS_CURRENT_YTD_MINUS_PRIOR_YTD" if -1 in coefficients else "SUM_EXACT_PERIODS",
            "input_coefficients": coefficients,
            "definition": "net income/FCF divided by current common shares; not reported diluted EPS",
            "input_snapshots": ids, "share_count": shares,
            "share_count_source_date": facts.get("filed_at"),
        }
        output.append({
            "evidence_id": "core_" + digest(fact)[:28], "ticker": ticker,
            "metric": metric, "value": value, "unit": "USD_PER_SHARE",
            "period": fact["period_end"], "field_state": "AVAILABLE",
            "source_type": "sec_filing", "source_document": "SEC Company Facts: exact period snapshots",
            "source_timestamp": source_date, "source_tier": "TIER_1",
            "source_span": json.dumps(fact), "confidence": "HIGH",
            "metadata": {"canonical_fact": fact}, "provenance_status": "DERIVED_VERIFIED",
        })
    return output + mid_cycle_metric_evidence(conn, ticker, record, now=now)


def mid_cycle_metric_evidence(conn, ticker, record, *, now=None):
    """A transparent historical-margin sensitivity, not a reported EPS forecast."""
    if ticker != "MU":
        return []
    facts = record.get('company_facts') or {}
    shares, revenue = facts.get('shares_outstanding'), facts.get('revenue')
    if (not isinstance(shares, (int, float)) or shares <= 0
            or not isinstance(revenue, (int, float)) or revenue <= 0
            or facts.get('period_kind') != 'annual'):
        return []
    try:
        history = db.company_facts_history(conn, ticker, limit=128)
    except sqlite3.OperationalError:
        return []
    unique = {}
    cutoff = stamp(now)[:10]
    for item in history:
        row = dict(item)
        if (row.get('period_kind') != 'annual' or not row.get('filed_at')
                or row['filed_at'] > cutoff or not row.get('period_end')
                or row['period_end'] > facts.get('period_end', '')
                or not isinstance(row.get('revenue'), (int, float)) or row['revenue'] <= 0
                or not isinstance(row.get('net_income'), (int, float))):
            continue
        try:
            duration = (datetime.fromisoformat(row['period_end']) - datetime.fromisoformat(row['period_start'])).days
        except (KeyError, TypeError, ValueError):
            continue
        if not 330 <= duration <= 380:
            continue
        previous = unique.get(row['period_end'])
        if not previous or row['filed_at'] > previous['filed_at']:
            unique[row['period_end']] = row
    annual = sorted(unique.values(), key=lambda r: r['period_end'])[-5:]
    if len(annual) != 5 or annual[-1]['period_end'] != facts.get('period_end'):
        return []
    if any(not 350 <= (datetime.fromisoformat(b['period_end']) - datetime.fromisoformat(a['period_end'])).days <= 380
           for a, b in zip(annual, annual[1:])):
        return []
    margins = [row['net_income'] / row['revenue'] for row in annual]
    margin = statistics.median(margins)
    if margin <= 0:
        return []
    fact = {'metric': 'mid_cycle_eps', 'value': revenue * margin / shares,
            'period_end': facts['period_end'], 'period_kind': 'NORMALIZED_ANNUAL',
            'definition': 'INTERNAL_SCENARIO: latest annual revenue times median five-year GAAP net margin / current common shares; not reported diluted EPS or consensus',
            'formula_version': 'HISTORICAL_MEDIAN_MARGIN-v1.0',
            'median_net_margin': margin, 'current_revenue': revenue, 'share_count': shares,
            'inputs': [{k: row.get(k) for k in ('period_start', 'period_end', 'filed_at', 'revenue', 'net_income', 'fingerprint')}
                       for row in annual],
            'counterevidence': 'Revenue itself can be cyclical; AI demand may support a different margin regime. Compare current reported EPS separately.'}
    return [{'evidence_id': 'core_' + digest(fact)[:28], 'ticker': ticker,
             'metric': 'mid_cycle_eps', 'value': fact['value'], 'unit': 'USD_PER_SHARE',
             'period': facts['period_end'], 'field_state': 'AVAILABLE', 'source_type': 'sec_filing',
             'source_document': 'SEC Company Facts: five dated annual income statements',
             'source_timestamp': max(row['filed_at'] for row in annual), 'source_tier': 'TIER_1',
             'source_span': json.dumps(fact), 'confidence': 'MEDIUM',
             'provenance_status': 'DERIVED_VERIFIED', 'estimate_type': 'INTERNAL_SCENARIO',
             'metadata': {'canonical_fact': fact}}]


def canonical_evidence(ticker, record):
    facts = record.get("company_facts") or {}
    sources = facts.get("metric_sources") or {}
    output = []
    for metric in ("revenue", "net_income", "operating_cash_flow", "capex",
                   "free_cash_flow", "cash", "debt", "shares_outstanding"):
        value = facts.get(metric)
        source = sources.get(metric) or {}
        bridge = facts.get("debt_reconciliation") or {}
        status = bridge.get("status") if metric == "debt" else source.get("reconciliation_status")
        if value is None or status not in {"VERIFIED", "DERIVED_VERIFIED"}:
            continue
        period = facts.get("period_end") if metric == "debt" else source.get("end")
        if not period or period != facts.get("period_end"):
            continue
        fact = {"metric": metric, "value": value, "period_end": period,
                "period_start": facts.get("period_start") if metric not in {"cash", "debt", "shares_outstanding"} else None,
                "period_kind": facts.get("period_kind") if metric not in {"cash", "debt", "shares_outstanding"} else "INSTANT",
                "source_duration_start": source.get("start"), "unit": source.get("unit") or "USD",
                "definition": source.get("tag") or bridge.get("basis"),
                "source": source or bridge, "published_at": facts.get("filed_at")}
        output.append({
            "evidence_id": "core_" + digest(fact)[:28], "ticker": ticker, "metric": metric,
            "value": value, "unit": fact["unit"], "period": period,
            "field_state": "AVAILABLE", "source_type": "sec_filing", "source_tier": "TIER_1",
            "source_document": f"SEC Company Facts: {facts.get('cik') or ticker}",
            "source_timestamp": facts.get("filed_at"), "source_span": json.dumps(fact, default=str),
            "metadata": {"canonical_fact": fact}, "confidence": "HIGH",
        })
    return output


def financial_fact_check(output, rows, record):
    ids = set(output.get("financial_evidence_ids") or [])
    selected = [row for row in rows if row.get("evidence_id") in ids
                and row.get("field_state") == "AVAILABLE"
                and row.get("source_tier") == "TIER_1"]
    metrics = {row.get("metric") for row in selected}
    corporate_supported = bool(
        output.get("ticker") == "KKR" and metrics.issuperset({
            "corporate_cash_and_short_term_investments", "corporate_debt_guaranteed"})
        and (record.get("primary_reconciliation") or {}).get("corporate_financing_bridge"))
    if corporate_supported:
        metrics.add("corporate_financial_survivability")
    primary = record.get("primary_reconciliation") or {}
    if primary.get("debt_reconciliation", {}).get("status") == "DERIVED_VERIFIED":
        metrics.add("debt")
        if any(f.get("metric") == "cash" and f.get("status") in {"VERIFIED", "DERIVED_VERIFIED"}
               and f.get("period_end") == primary.get("period_end")
               and f.get("unit") == "USD" and isinstance(f.get("value"), (int, float))
               and not isinstance(f.get("value"), bool) and math.isfinite(f["value"]) and f["value"] >= 0
               for f in primary.get("facts") or []):
            metrics.add("cash")
    bound = primary.get("liquidity_survivability_bounds") or {}
    if bound.get("liquidity_exceeds_all_reported_liabilities"):
        metrics.add("bounded_liquidity_survivability")
    if output.get("assessment_kind") == "FUND":
        return [], sorted(metrics)
    if output.get("financial_status") == "HARD_BLOCK" and not metrics.intersection({
            "going_concern", "debt_default", "covenant_default", "unfunded_maturity", "issuer_identity_conflict"}):
        return ["financial_hard_block_requires_specific_verified_critical_evidence"], sorted(metrics)
    financing_supported = "debt" in metrics or "debt_like_obligations" in metrics or "bounded_liquidity_survivability" in metrics
    if output.get("financial_status") == "VERIFIED" and not (("cash" in metrics and financing_supported) or corporate_supported):
        return ["financial_verification_requires_current_cash_and_consolidated_debt_evidence"], sorted(metrics)
    return [], sorted(metrics)


def cash_flow_gap_conflicts(output, record):
    """Flag a claimed missing audited quarter when the quarter is reconciled."""
    import re
    facts = record.get("company_facts") or {}
    sources = facts.get("metric_sources") or {}
    if not (str(facts.get("period_kind") or "").lower() == "quarter"
            and all(isinstance(facts.get(k), (int, float)) for k in ("operating_cash_flow", "capex", "free_cash_flow"))
            and (sources.get("free_cash_flow") or {}).get("reconciliation_status") == "DERIVED_VERIFIED"):
        return []
    return [gap for gap in output.get("critical_evidence_gaps") or [] if
            re.search(r"audit", str(gap), re.I) and re.search(r"cash[ -]?flow", str(gap), re.I)]


def reconcile_assessment_gaps(output, record):
    """Reclassify only redundant audit requests; never erase unknown financing."""
    import re
    current = dict(output)
    cash_conflicts = cash_flow_gap_conflicts(output, record)
    primary = record.get("primary_reconciliation") or {}
    debt = primary.get("debt_reconciliation") or {}
    facts = record.get("company_facts") or {}
    verified_debt = (output.get("financial_status") == "VERIFIED" and debt.get("status") == "DERIVED_VERIFIED"
                     and debt.get("period_end") == facts.get("period_end") == primary.get("period_end")
                     and isinstance(debt.get("total_debt"), (int, float)))
    retained, reclassified = [], []
    for gap in output.get("critical_evidence_gaps") or []:
        if gap in cash_conflicts:
            reclassified.append({"request": gap, "classification": "ALREADY_RESOLVED_CURRENT_QUARTER",
                                 "basis": "Sourced matching-quarter OCF, capex and FCF are reconciled; separate quarterly audit not required."})
        elif (verified_debt and re.search(r"audit", str(gap), re.I)
              and re.search(r"debt.*schedule|schedule.*debt", str(gap), re.I)
              and re.search(r"10[ -]?K", str(gap), re.I)):
            reclassified.append({"request": gap, "classification": "OPTIONAL_FUTURE_AUDIT_CONFIRMATION",
                                 "basis": "Current debt/cash verification passes; a future audited annual schedule is not itself a missing current fact."})
        elif (output.get("financial_status") == "VERIFIED"
              and (output.get("valuation_inputs") or {}).get("method") in {"EPS", "FCF_PER_SHARE"}
              and not re.search(r"default|covenant|refinanc|off.balance|solvency|contradict", str(gap), re.I)
              and re.search(r"debt|lease", str(gap), re.I)
              and re.search(r"note|schedule|reconcil", str(gap), re.I)
              and ((primary.get("liquidity_survivability_bounds") or {}).get("liquidity_exceeds_all_reported_liabilities")
                   or (verified_debt and primary.get("bwxt_funded_debt_version") == "1.0"))):
            reclassified.append({"request": gap, "classification": "CONFIDENCE_REDUCING_STRICT_EV_SCOPE",
                "basis": "Existing sourced survivability/funded-borrowing verification supports the per-share model; exact lease-adjusted EV remains unresolved, not zero."})
        else:
            retained.append(gap)
    current["critical_evidence_gaps"] = retained
    if reclassified:
        current["evidence_gap_reconciliation"] = {"version": "EVIDENCE-GAP-RECONCILIATION-v1.0",
                                                "items": reclassified, "original_agent_gaps": output.get("critical_evidence_gaps")}
        current["optional_research_gaps"] = [r["request"] for r in reclassified]
    return current


def claim_period_issues(output, rows):
    import re
    registry = {row.get("evidence_id"): row for row in rows}
    issues = []
    for claim in output.get("claims") or []:
        text = str(claim.get("claim") or "")
        if (claim.get("claim_type") != "FACT" or not re.search(r"\bQ[1-4]\b|standalone quarter", text, re.I)
                or re.search(r"YTD|six.month|nine.month|half.year|year.to.date|H[12]", text, re.I)):
            continue
        for eid in claim.get("evidence_ids") or []:
            row = registry.get(eid) or {}
            if row.get("metric") not in {"operating_cash_flow", "capex", "free_cash_flow"}:
                continue
            fact = (row.get("metadata") or {}).get("canonical_fact") or {}
            try:
                days = (datetime.fromisoformat(fact["period_end"]) - datetime.fromisoformat(fact["period_start"])).days
            except (KeyError, TypeError, ValueError):
                continue
            if days > 105:
                issues.append("quarter_claim_cites_ytd_or_annual_cash_flow")
    return sorted(set(issues))


def validate_model_facts(inputs, rows, *, ticker=None, record=None):
    if not inputs:
        return None
    if ((record or {}).get('security_primary_status') or {}).get('status') == 'SECURITY_SPECIFIC_BRIDGE_REVIEW_DUE':
        return 'current_tifrs_ntd_and_usd_adr_bridge_required'
    required = {"EQIX": "AFFO_PER_SHARE", "MU": "MID_CYCLE_EARNINGS"}
    if ticker == "KKR" and inputs.get("method") not in {"DISTRIBUTABLE_EARNINGS", "ADJUSTED_NET_INCOME"}:
        return "valuation_method_inappropriate_for_asset_economics"
    if ticker in required and inputs.get("method") != required[ticker]:
        return "valuation_method_inappropriate_for_asset_economics"
    aliases = {
        "EPS": {"earnings_per_share_annual", "eps_ttm", "eps", "adjusted_eps", "eps_guidance"},
        "FCF_PER_SHARE": {"fcf_per_share_annual", "fcf_per_share", "fcf_guidance_per_share"},
        "AFFO_PER_SHARE": {"affo_per_share", "affo_per_share_guidance"},
        "DISTRIBUTABLE_EARNINGS": {"distributable_earnings_per_share"},
        "ADJUSTED_NET_INCOME": {"adjusted_net_income_per_share"},
        "MID_CYCLE_EARNINGS": {"normalized_eps", "mid_cycle_eps"},
        "ETF_EARNINGS": {"fund_earnings_per_share"},
    }
    citations = set(inputs.get("evidence_ids") or [])
    allowed = aliases.get(inputs.get("method"), set())
    matching = [r for r in rows if r.get("evidence_id") in citations
                and r.get("metric") in allowed and r.get("field_state") == "AVAILABLE"]
    value = inputs.get("metric_per_share")
    if not isinstance(value, (int, float)) or not matching:
        return "valuation_numerator_not_traceable_to_metric_evidence"
    if any(str(r.get("unit") or "").upper() not in {"USD", "USD_PER_SHARE"} for r in matching):
        return "valuation_currency_or_security_unit_not_reconciled"
    if (((record or {}).get("primary_reconciliation") or {}).get("earnings_normalization_warning")
            and inputs.get("method") == "EPS" and any(
                r.get("metric") == "earnings_per_share_annual" for r in matching)):
        return "material_business_sale_gain_requires_normalized_earnings_basis"
    numeric = [float(r["value"]) for r in matching if isinstance(r.get("value"), (int, float))]
    for row in matching:
        value_range = row.get("value")
        if isinstance(value_range, dict):
            low, high = value_range.get("low"), value_range.get("high")
            if isinstance(low, (int, float)) and isinstance(high, (int, float)) and low <= high:
                numeric.append((float(low) + float(high)) / 2)
    if not numeric or not any(abs(v - value) <= max(.01, abs(v) * .01) for v in numeric):
        return "valuation_numerator_disagrees_with_cited_financial_fact"
    return None


def validate_role_assessment(role, record, evidence_ids, *, ticker, now=None):
    if not role:
        return False
    profile = record.get("fund_official_profile") or {}
    role_age = age_days(role.get("as_of"), now)
    return bool(
        role.get("method") == METHODS.get(ticker, "INDEX_EQUITY_VALUATION")
        and role.get("mandate_intact") is True and role.get("reasoning")
        and role.get("counterevidence") and profile.get("expense_ratio_pct") is not None
        and profile.get("strategy_source_span") and len(role.get("evidence_ids") or []) >= 1
        and set(role.get("evidence_ids") or []).issubset(set(evidence_ids))
        and role_age is not None and 0 <= role_age <= 120)


def research_due(conn, ticker, record, *, now=None, force=False):
    ensure_schema(conn)
    fp = material_fingerprint(record)
    if record.get("unreviewed_publications"):
        return False, fp, "NEW_PRIMARY_PUBLICATION_REQUIRES_EXTRACTION"
    rows = conn.execute("SELECT created_at,status FROM core_research_attempts WHERE ticker=? AND fingerprint=? "
                        "ORDER BY created_at DESC", (ticker, fp)).fetchall()
    if force:
        return True, fp, "EXPLICIT_BOUNDED_REASSESSMENT"
    if rows:
        if any(row["status"] in {"READY", "WATCH", "BLOCKED"} for row in rows):
            return False, fp, "UNCHANGED_MATERIAL_RESEARCH_PACKET"
        age = age_days(rows[0]["created_at"], now)
        if len(rows) >= 2 or age is None or age * 1440 < 15:
            return False, fp, "BOUNDED_RETRY_WAITING_FOR_NEW_EVIDENCE"
    return True, fp, "NEW_MATERIAL_EVIDENCE_OR_POLICY"


def record_attempt(conn, ticker, fp, result):
    ensure_schema(conn)
    write(conn, lambda c: c.execute(
        "INSERT OR IGNORE INTO core_research_attempts VALUES(?,?,?,?,?)",
        (ticker, fp, stamp(), str(result.get("status") or "ERROR"), json.dumps(result, default=str))))


def valuation_model(inputs, *, evidence_ids, now=None):
    """Reproducible 2-3-year sensitivities; never relabeled consensus."""
    if not inputs:
        return {"status": "DATA_INSUFFICIENT", "reason": "no traceable asset-appropriate valuation inputs"}
    try:
        model = ValuationInputs.model_validate(inputs).model_dump()
    except Exception as exc:
        return {"status": "DATA_INSUFFICIENT", "reason": f"invalid valuation contract: {type(exc).__name__}"}
    model["estimate_type"] = "INTERNAL_SCENARIO"
    if (model["input_status"] not in {"VERIFIED", "DERIVED_VERIFIED"}
            or not set(model["evidence_ids"]).issubset(set(evidence_ids))
            or any(age_days(model[key], now) is None or age_days(model[key], now) < 0
                   for key in ("metric_as_of", "reference_as_of"))
            or not (model["growth_bear_pct"] <= model["growth_base_pct"] <= model["growth_bull_pct"])
            or not (model["multiple_bear"] <= model["multiple_base"] <= model["multiple_bull"])):
        return {"status": "DATA_INSUFFICIENT", "reason": "unverified inputs, future source or unordered scenarios"}
    horizon = model["horizon_years"]
    scenarios = {}
    for case in ("bear", "base", "bull"):
        metric = model["metric_per_share"] * (
            (1 + model[f"growth_{case}_pct"] / 100) /
            (1 + model["annual_dilution_pct"] / 100)) ** horizon
        terminal = metric * model[f"multiple_{case}"]
        distributions = model["distribution_per_share_annual"] * horizon
        scenarios[case] = {
            "terminal_price": round(terminal, 4), "distributions": round(distributions, 4),
            "annualized_return_pct": round(100 * (
                ((terminal + distributions) / model["reference_price"]) ** (1 / horizon) - 1), 4),
        }
    base_value = (scenarios["base"]["terminal_price"] + scenarios["base"]["distributions"]) / (
        1 + model["hurdle_return_pct"] / 100) ** horizon
    return {
        "status": "SCENARIO_DERIVED", "method": model["method"], "inputs": model,
        "scenarios": scenarios, "horizon_years": horizon,
        "attractive_max": round(base_value * .9, 4),
        "fair_max": round(base_value * 1.1, 4),
        "base_present_value": round(base_value, 4),
        "definition": "Internal operating/multiple sensitivity; distributions not reinvested",
        "evidence_ids": model["evidence_ids"],
    }


def factor_profile(ticker, record, *, now=None):
    """Observed constituents and conservative bounds, not fabricated exact overlap."""
    if ticker not in core_ig_qs.ETF_LOOKTHROUGH:
        return {"status": "DIRECT_EXPOSURE", "lower": core_ig_qs.FACTOR_EXPOSURES.get(ticker, {}),
                "upper": core_ig_qs.FACTOR_EXPOSURES.get(ticker, {}), "unknown_pct": 0,
                "broad_equity_beta": 1.0}
    inventory = record.get("fund_holdings") or {}
    inventory_age = age_days(inventory.get("as_of"), now)
    if (ticker in {"RSST", "DBMF", "KMLM"} and inventory.get("scope") == "SIGNED_DERIVATIVE_AND_COLLATERAL_INVENTORY"
            and inventory_age is not None and 0 <= inventory_age <= 7):
        factors = ("ai_compute_semiconductors", "physical_ai_power", "healthcare", "defense", "taiwan")
        lower = {f: 0.0 for f in factors}
        upper = dict(lower)
        equity_gross = 0.0
        unknown = 0.0
        proxies = record.get("underlying_factor_bounds") or {}
        for row in inventory.get("holdings") or []:
            name = str(row.get("name") or "").upper().replace('S+P', 'S&P')
            symbol = str(row.get("ticker") or "").upper()
            equity = (symbol in {"IVV", "SPY", "SPYM"} or any(k in name for k in (
                "S&P500", "S&P 500", "NASDAQ", "MSCI", "FTSE", "NIKKEI", "EURO STOXX", "DAX", "S&P/TSX")))
            if not equity:
                continue
            weight = abs(float(row.get("weight_pct") or 0)) / 100
            equity_gross += weight
            proxy = proxies.get("IVV") if symbol in {"IVV", "SPY", "SPYM"} or "S&P500" in name or "S&P 500" in name else None
            proxy_age = age_days((proxy or {}).get("as_of"), now)
            supported = bool(proxy and proxy.get("source") and proxy_age is not None and 0 <= proxy_age <= 45)
            for f in factors:
                # Signed hedges do not cancel gross concentration without a correlation model.
                upper[f] += weight * (float(proxy["upper"].get(f, 1)) if supported else 1)
                if supported:
                    lower[f] += weight * float(proxy["lower"].get(f, 0))
            if not supported:
                unknown += weight
        lower["managed_futures"] = upper["managed_futures"] = 1.0
        return {"status": "BOUNDED_GROSS_EXPOSURE", "lower": lower, "upper": upper,
                "unknown_pct": unknown * 100, "as_of": inventory["as_of"], "source": inventory["source_url"],
                "broad_equity_beta": equity_gross, "gross_overlay": ticker == "RSST",
                "gross_futures_notional_pct": inventory["gross_futures_notional_pct"],
                "net_futures_notional_pct": inventory["net_futures_notional_pct"],
                "equity_exposure_measure": "GROSS_NOTIONAL_PROXY_NOT_OBSERVED_BETA",
                "basis": "ABSOLUTE_EQUITY_NOTIONAL; INDEX_PROXY_BOUNDS_NOT_EXACT_HOLDINGS; MANAGED_FUTURES_CAP_IS_SLEEVE_WEIGHT"}
    if ticker in {"RSST", "DBMF", "KMLM"} and (inventory.get('scope') == 'SIGNED_DERIVATIVE_AND_COLLATERAL_INVENTORY'
            or (record.get('fund_official_profile') or {}).get('strategy_exposure_error')):
        return {'status': 'UNKNOWN_EXPOSURE', 'lower': {'managed_futures': 1},
                'upper': {'managed_futures': 1}, 'risk_refresh_required': True,
                'as_of': inventory.get('as_of'), 'source': inventory.get('source_url'),
                'unknown_pct': 100, 'basis': 'STALE_GROSS_INVENTORY; NO_ZERO_EQUITY_ASSUMPTION'}
    if ticker in {"XLV", "XAR", "SGOV", "GLDM", "DBMF", "GLD", "VGIT", "KMLM"}:
        mandate = core_ig_qs.FACTOR_EXPOSURES.get(ticker, {})
        if ticker in {"VGIT", "KMLM", "GLD"} and not (record.get("fund_official_profile") or {}).get("strategy_source_span"):
            return {"status": "UNKNOWN_EXPOSURE", "lower": {}, "upper": {}, "unknown_pct": 100,
                    "risk_refresh_required": True, "basis": "New fund mandate requires current official source"}
        return {"status": "ESTIMATED_EXPOSURE", "lower": mandate, "upper": mandate,
                "unknown_pct": 0, "broad_equity_beta": 1 if ticker in {"XLV", "XAR"} else 0,
                "basis": "documented mandate; futures gross notionals require separate review"}
    holdings = record.get("fund_holdings") or {}
    date = holdings.get("as_of")
    age = age_days(date, now)
    rows = holdings.get("holdings") or holdings.get("top_10") or holdings.get("top_holdings") or []
    if age is None or not 0 <= age <= 45:
        rows = []
    lower = {
        name: 0.0 for name in ("ai_compute_semiconductors", "physical_ai_power", "healthcare", "defense", "taiwan")}
    covered = 0.0
    unknown = 0.0
    uncertain = {factor: 0.0 for factor in lower}
    classified_non_defense_industrials = 0.0
    for row in rows:
        weight = max(0, float(row.get("weight_pct") or 0)) / 100
        covered += weight
        symbol = str(row.get("ticker") or "").upper()
        name = str(row.get("name") or "").casefold()
        sector = str(row.get("sector") or "").casefold()
        location = str(row.get("location") or "").casefold()
        if sector in {'-', 'n/a', 'unknown', 'unassigned', 'other'}:
            sector = ''
        if row.get('classification_source'):
            classification_age = age_days(row.get('classification_as_of'), now)
            if classification_age is None or not 0 <= classification_age <= 45:
                sector, location = "", ""
        profile = dict(core_ig_qs.FACTOR_EXPOSURES.get(symbol) or {})
        if not profile and (symbol in KNOWN_AI or any(term in name for term in AI_NAMES)):
            profile["ai_compute_semiconductors"] = 1.0
        if not profile and ("health" in sector or any(term in name for term in HEALTH_NAMES)):
            profile["healthcare"] = 1.0
        if symbol == "TSM" or "taiwan semiconductor" in name:
            profile["taiwan"] = 1.0
        if profile:
            for factor, coefficient in profile.items():
                lower[factor] = lower.get(factor, 0) + weight * coefficient
        else:
            if not sector:
                unknown += weight
                for factor in uncertain:
                    uncertain[factor] += weight
            else:
                # An industrial sector label does not prove zero defense or
                # power exposure; retain uncertainty instead of a false zero.
                ambiguous = []
                if "technology" in sector or "communication" in sector:
                    ambiguous.append("ai_compute_semiconductors")
                if any(term in sector for term in ("industrial", "utility", "utilities", "energy")):
                    ambiguous.append("physical_ai_power")
                if "industrial" in sector:
                    ambiguous.append("defense")
                if not location:
                    ambiguous.append("taiwan")
                for factor in ambiguous:
                    uncertain[factor] += weight
                if ambiguous:
                    unknown += weight
        if "taiwan" in location and not profile.get("taiwan"):
            lower["taiwan"] += weight
        industry = row.get('primary_industry') or {}
        industry_age = age_days(industry.get('as_of'), now)
        supported_industry = bool(industry.get('ticker') == symbol and industry.get('cik')
            and str(industry.get('source_url') or '').startswith('https://data.sec.gov/submissions/CIK')
            and industry.get('basis') == 'SEC_PRIMARY_INDUSTRY_CLASSIFICATION_NOT_GOVERNMENT_REVENUE'
            and industry_age is not None and 0 <= industry_age <= 45)
        non_defense = supported_industry and industry.get('sic') in NON_DEFENSE_INDUSTRIAL_SIC
        if 'industrial' in sector and not profile.get('defense') and (non_defense or profile):
            classified_non_defense_industrials += weight
    unknown += max(0, 1 - covered)
    uncovered = max(0, 1 - covered)
    upper = {factor: min(1, value + uncertain.get(factor, 0) + uncovered) for factor, value in lower.items()}
    cross = holdings.get('cross_inventory_bounds') or {}
    cross_age = age_days(cross.get('as_of'), now)
    cross_usable = bool(rows and cross.get('source_url') and cross.get('inventory_url')
                        and cross.get('basis') == 'SEDOL_MATCHED_FRACTIONAL_KNAPSACK_UPPER_BOUND; NOT_PROXY_FUND_ALLOCATION'
                        and cross_age is not None and 0 <= cross_age <= 7)
    if cross_usable:
        for factor, bound in cross.get('upper', {}).items():
            if isinstance(bound, (int, float)) and math.isfinite(bound) and 0 <= bound <= 1:
                upper[factor] = max(lower.get(factor, 0), min(upper.get(factor, 1), bound))
    country = ((record.get("fund_official_profile") or {}).get("official_allocations") or {}).get("countries") or {}
    sectors = ((record.get("fund_official_profile") or {}).get("official_allocations") or {}).get("sectors") or {}
    sector_age = age_days(sectors.get('as_of'), now)
    if sectors.get('basis') == 'OFFICIAL_ISSUER_AGGREGATE' and sector_age is not None and 0 <= sector_age <= 65:
        weights = sectors.get('weights_pct') or {}
        total = sum(float(v) for v in weights.values())
        if 95 <= total <= 105:
            residual = max(0, 1 - total / 100) + sum(float(v) / 100 for k,v in weights.items() if 'other' in k.casefold())
            groups = {'ai_compute_semiconductors': ('technology','communication','telecommunication','software'),
                      'physical_ai_power': ('industrial','energy','utilit','real estate','aerospace'),
                      'defense': ('industrial','aerospace','defense'), 'healthcare': ('health',)}
            for factor, names in groups.items():
                bound = residual + sum(float(v) / 100 for k,v in weights.items() if any(n in k.casefold() for n in names))
                if factor == 'defense' and sectors.get('as_of') == holdings.get('as_of'):
                    bound = max(0, bound - classified_non_defense_industrials)
                # Aggregate sectors bound sub-factors, but do not prove exact exposure.
                upper[factor] = max(lower.get(factor, 0), min(upper.get(factor, 1), bound))
    country_age = age_days(country.get("as_of"), now)
    foreign = (record.get('fund_official_profile') or {}).get('foreign_allocation') or {}
    foreign_age = age_days(foreign.get('as_of'), now)
    if (foreign.get('basis') == 'OFFICIAL_ISSUER_FOREIGN_HOLDINGS_AGGREGATE'
            and foreign.get('source_url') and foreign_age is not None and 0 <= foreign_age <= 65
            and isinstance(foreign.get('weight_pct'), (int, float)) and 0 <= foreign['weight_pct'] <= 100):
        # Taiwan can be only a subset of disclosed foreign holdings. Keep a
        # 0.1 percentage-point rounding cushion and any known direct exposure.
        upper['taiwan'] = max(lower['taiwan'], min(upper['taiwan'], (foreign['weight_pct'] + .1) / 100))
    if country_age is not None and 0 <= country_age <= 45 and country.get("basis") == "OFFICIAL_ISSUER_AGGREGATE":
        weights = country.get("weights_pct") or {}
        total = sum(float(v) for v in weights.values())
        if 95 <= total <= 105:
            taiwan = sum(float(v) for k, v in weights.items() if "taiwan" in k.casefold()) / 100
            other = sum(float(v) for k, v in weights.items() if "other" in k.casefold()) / 100
            # Retain rounding/unallocated residual; do not turn absence into exact zero.
            upper["taiwan"] = max(lower["taiwan"], min(1, taiwan + other + max(0, 1 - total / 100)))
    if ticker == "RSST":
        lower["managed_futures"] = upper["managed_futures"] = 1
        # Equity and futures are simultaneous gross sleeves, not two invested dollars.
    return {
        "status": "ETF_EMBEDDED_EXPOSURE" if rows and unknown <= .01 else (
            "ESTIMATED_EXPOSURE" if rows else "UNKNOWN_EXPOSURE"),
        "lower": lower, "upper": upper, "unknown_pct": round(unknown * 100, 4),
        "as_of": date, "source": holdings.get("source_url"),
        "broad_equity_beta": 1.0, "gross_overlay": ticker == "RSST",
        "country_aggregate_source": country.get("source_url") if country else None,
        "sector_aggregate_source": sectors.get('source_url') if sectors else None,
        "foreign_aggregate_bound": foreign if foreign_age is not None and 0 <= foreign_age <= 65 else None,
        **({'cross_inventory_bounds': cross} if cross_usable else {}),
        'non_defense_primary_industrial_weight_pct': classified_non_defense_industrials * 100,
    }


def latest_cards(conn, *, as_of=None):
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='core_investment_cards'").fetchone():
        return {}
    rows = conn.execute("SELECT * FROM core_investment_cards WHERE created_at<=? ORDER BY id",
                        (as_of or stamp(),)).fetchall()
    return {row["ticker"]: {**json.loads(row["card_json"]), "card_id": row["id"]} for row in rows}


def save_calibration(conn, ticker, record, inputs, evidence, rationale, *, now=None):
    """Append a reviewed valuation model, never edit a historical agent decision."""
    error = validate_model_facts(inputs, evidence, ticker=ticker, record=record)
    model = valuation_model(inputs, evidence_ids=[r['evidence_id'] for r in evidence], now=now)
    if error or model['status'] != 'SCENARIO_DERIVED' or not rationale:
        raise ValueError(error or model.get('reason') or 'Calibration requires a valid sourced model and rationale')
    conn.execute("CREATE TABLE IF NOT EXISTS core_valuation_calibrations (id INTEGER PRIMARY KEY, ticker TEXT NOT NULL, created_at TEXT NOT NULL, material_fingerprint TEXT NOT NULL, fingerprint TEXT UNIQUE NOT NULL, payload_json TEXT NOT NULL)")
    conn.commit()
    payload = {'version': 'CORE-VALUATION-v1.1', 'inputs': inputs, 'rationale': rationale,
               'evidence': [r for r in evidence if r['evidence_id'] in inputs['evidence_ids']]}
    fingerprint = digest([ticker, material_fingerprint(record), payload])
    write(conn, lambda c: c.execute('INSERT OR IGNORE INTO core_valuation_calibrations(ticker,created_at,material_fingerprint,fingerprint,payload_json) VALUES(?,?,?,?,?)',
        (ticker, stamp(now), material_fingerprint(record), fingerprint, json.dumps(payload))))
    return fingerprint


def current_calibration(conn, ticker, record, *, now=None):
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='core_valuation_calibrations'").fetchone():
        return None
    row = conn.execute('SELECT * FROM core_valuation_calibrations WHERE ticker=? AND created_at<=? ORDER BY id DESC LIMIT 1', (ticker, stamp(now))).fetchone()
    if not row or row['material_fingerprint'] != material_fingerprint(record) or age_days(row['created_at'], now) > 120:
        return None
    payload = json.loads(row['payload_json'])
    # Re-check against today's canonical facts, not the stored calibration copy.
    evidence = annual_metric_evidence(conn, ticker, record, now=now) + canonical_evidence(ticker, record) + primary_evidence(record.get('primary_reconciliation') or {})
    if validate_model_facts(payload['inputs'], evidence, ticker=ticker, record=record):
        return None
    return payload


def build_card(cfg, ticker, record, assessment, *, now=None, strategy_context=None):
    from services import core_output_quality
    assessment = core_output_quality.review(assessment)
    now = now or datetime.now(timezone.utc)
    target = core_ig_qs.research_definition(cfg, ticker)
    primary = record.get("primary_reconciliation") or {}
    facts = record.get("company_facts") or {}
    eid = list(dict.fromkeys([*(assessment.get("validated_evidence_ids") or []),
                              *(row["evidence_id"] for row in primary_evidence(primary)),
                              *((record.get("fund_official_profile") or {}).get("evidence_ids") or [])]))
    assessment_fp = assessment.get("material_fingerprint")
    fp = material_fingerprint(record)
    stale = assessment_fp != fp
    thesis = str(assessment.get("thesis_status") or "UNKNOWN")
    fund = ticker in core_ig_qs.ETF_LOOKTHROUGH
    profile = record.get("fund_official_profile") or {}
    critical = list(assessment.get("critical_evidence_gaps") or [])
    if record.get("unreviewed_publications"):
        critical.append("new_primary_publication_requires_extraction")
    if (record.get('security_primary_status') or {}).get('status') == 'SECURITY_SPECIFIC_BRIDGE_REVIEW_DUE':
        critical.append('current_tifrs_ntd_and_usd_adr_bridge_required')
    financial = str(assessment.get("financial_status") or "UNRESOLVED")
    nav_check = {}
    nav = profile.get("nav") or {}
    reference = assessment.get("reference_quote") or {}
    nav_value, price = nav.get("value_usd"), reference.get("price")
    reported_premium = nav.get("issuer_reported_premium_discount_pct")
    tracking = nav.get("tracking") or {}
    if ticker == "GLD" and tracking.get("status") == "RECONCILED_SAME_CLOCK":
        nav_check = {"status": "CONSISTENT_SAME_CLOCK", "as_of": tracking["as_of"],
            "issuer_reported_premium_discount_pct": tracking["reported_premium_discount_pct"],
            "calculated_premium_discount_pct": tracking["calculated_premium_discount_pct"],
            "basis": tracking["basis"], "source_url": tracking["source_url"]}
    elif ticker == "GLD":
        nav_check = {"status": "UNVERIFIED_CLOCKS", "basis": "Morning fixing NAV cannot establish closing IIV premium"}
        critical.append("gold_tracking_clock_reconciliation_required")
    elif (isinstance(nav_value, (int, float)) and nav_value > 0 and isinstance(price, (int, float)) and price > 0
            and isinstance(reported_premium, (int, float)) and nav.get("as_of")
            and str(reference.get("market_as_of") or "")[:10] == nav["as_of"]):
        implied = 100 * (price / nav_value - 1)
        conflict = abs(implied - reported_premium) > .5
        nav_check = {"status": "CONFLICT" if conflict else "CONSISTENT", "as_of": nav["as_of"],
            "implied_premium_discount_pct": implied, "issuer_reported_premium_discount_pct": reported_premium,
            "basis": "SAME_DATE_REFERENCE_CLOSE_VS_ISSUER_NAV; NOT_INTRADAY_ARBITRAGE"}
        if conflict:
            critical.append("issuer_nav_and_reported_premium_inconsistent")
    if not fund and not facts:
        critical.append("current_primary_financial_statements")
    if (not fund and facts.get("debt") is None and not set(
            assessment.get("validated_financial_metrics", [])).intersection({
                "debt", "debt_like_obligations", "bounded_liquidity_survivability", "corporate_financial_survivability"})):
        critical.append("consolidated_debt_or_verified_no_debt")
    if primary.get("subsequent_event_caution") and not assessment.get("post_balance_sheet_bridge_verified"):
        critical.append("post_balance_sheet_financing_and_transaction_bridge")
    model = valuation_model(assessment.get("valuation_inputs"), evidence_ids=eid, now=now)
    calibration = record.get('_valuation_calibration')
    if calibration and not stale:
        eid = list(dict.fromkeys([*eid, *calibration['inputs']['evidence_ids']]))
        prior_model = model
        model = valuation_model(calibration['inputs'], evidence_ids=eid, now=now)
        model.update(calibration_version=calibration['version'], calibration_rationale=calibration['rationale'], control_model=prior_model)
    if fund and (ticker in {"SGOV", "GLDM", "DBMF", "RSST", "GLD", "VGIT", "KMLM"}
                 or model.get("status") != "SCENARIO_DERIVED"):
        usable = bool(profile.get("expense_ratio_pct") is not None and profile.get("strategy_source_span"))
        model = {
            "status": "PROXY_ESTIMATED" if usable else "DATA_INSUFFICIENT",
            "method": METHODS.get(ticker, "INDEX_EQUITY_VALUATION"), "yield_pct": profile.get("yield_pct"),
            "fixed_income": profile.get("fixed_income"),
            "expense_ratio_pct": profile.get("expense_ratio_pct"),
            "attractive_max": None, "fair_max": None,
            "limitations": "portfolio-role assessment; no invented equity price target",
        }
        role = assessment.get("asset_role_assessment") or {}
        role_supported = validate_role_assessment(role, record, eid, ticker=ticker, now=now)
        if role_supported:
            model["role_assessment"] = role
            model["proxy_valuation_state"] = role["valuation_state"]
            model["proxy_reference_price"] = (assessment.get("reference_quote") or {}).get("price")
            if ticker not in {"SGOV", "GLDM", "DBMF", "RSST", "GLD", "VGIT", "KMLM"}:
                valuation_age = age_days(profile.get("valuation_as_of"), now)
                if valuation_age is None or not 0 <= valuation_age <= 120:
                    model.pop("proxy_valuation_state", None)
        if ticker == "SGOV" and usable and profile.get("yield_pct") is not None:
            financial, stale, thesis = "VERIFIED", False, "THESIS_INTACT"
            critical = []
    if stale:
        critical.append("assessment_not_current_for_material_facts_and_prompt")
    thesis_age = age_days(assessment.get("assessment_as_of"), now)
    if ticker != "SGOV" and (thesis_age is None or thesis_age > float(settings(cfg).get("strategic_review_days", 270))):
        critical.append("strategic_thesis_review_due")
    confidence = float(assessment.get("confidence") or (80 if ticker == "SGOV" and not critical else 0))
    return {
        "ticker": ticker, "asset_type": "FUND" if fund else "OPERATING_COMPANY",
        "core_output_review": assessment.get("core_output_review"),
        "sector": SECTORS[ticker], "economic_role": target["role"],
        "strategic_target_weight": ((strategy_context.get("confirmed_instrument_weights_pct") or {}).get(ticker)
            if strategy_context else float(target["target"]) if target["target"] is not None else None),
        "research_only_extension": ticker not in core_ig_qs.validate(cfg),
        "actual_portfolio_weight": None,
        "policy_version": POLICY_VERSION, "prompt_version": PROMPT_VERSION,
        "created_at": stamp(now), "material_fingerprint": fp,
        "review_level": assessment.get("review_level") or "BOOTSTRAP",
        "thesis": {"state": thesis, "why_owned": target["role"],
                   "driver": assessment.get("fundamental_change"),
                   "persistence": assessment.get("persistence_mechanism"),
                   "risk": assessment.get("key_risk"), "invalidation": assessment.get("invalidation"),
                   "counterevidence": assessment.get("counterevidence") or []},
        "valuation": model, "legacy_valuation_label": assessment.get("valuation_state"),
        "revisions": assessment.get("revisions") or "UNKNOWN",
        "financial_status": financial, "financial_reason": assessment.get("financial_reason"),
        "liquidity_evidence": record.get('fund_liquidity'),
        **({"nav_reconciliation": nav_check} if nav_check else {}),
        "confidence": confidence, "critical_gaps": sorted(set(critical)),
        "validated_financial_metrics": assessment.get("validated_financial_metrics") or [],
        "optional_gaps": list(dict.fromkeys([*(assessment.get("data_gaps") or []), *(assessment.get("optional_research_gaps") or [])])),
        "factor_profile": factor_profile(ticker, record, now=now),
        "evidence_ids": eid, "primary_reconciliation": primary,
        "financial_period": primary.get("period_end") or facts.get("period_end"),
        "source_as_of": max(str(facts.get("filed_at") or ""), str(primary.get("published_at") or "")) or profile.get("source_as_of"),
        "last_deep_research": assessment.get("assessment_as_of"),
        "last_valuation_refresh": profile.get("retrieved_at") if ticker == "SGOV" else assessment.get("assessment_as_of"),
        "next_review_trigger": ("new issuer yield/fee update or reserve contribution review"
                                if ticker == "SGOV" else assessment.get("next_review_trigger") or
                                "new quarterly filing, financing disclosure, corrected material fact or scheduled review"),
        "research_completeness": "CURRENT" if not critical else "CRITICAL_GAPS",
        "data_freshness": record.get("data_freshness") or {},
        "research_record": {key: record.get(key) for key in (
            "company_facts", "company_facts_status", "fund_official_profile",
            "fund_holdings", "primary_reconciliation", "material_events",
            "underlying_factor_bounds",
            "security_primary_status",
            "fund_liquidity",
            "issuer_quarterly_results", "issuer_operating_update", "open_gaps",
            "official_filing_seeds", "sources", "issuer_reference", "kind",
            "valuation_review_generation", "source_refresh_errors", "retained_cached_source_fields",
            "data_freshness", "unreviewed_publications")},
    }


def matching_cached_assessment(conn, ticker, fingerprint, *, max_age_days, now=None):
    row = conn.execute("SELECT assessed_at,assessment_json FROM core_assessment_history WHERE ticker=? "
        "AND json_extract(assessment_json,'$.material_fingerprint')=? AND assessed_at<=? "
        "ORDER BY assessed_at DESC LIMIT 1", (ticker, fingerprint, stamp(now))).fetchone()
    if not row:
        return None
    age = age_days(row['assessed_at'], now)
    if age is None or not 0 <= age <= max_age_days:
        return None
    assessment = json.loads(row['assessment_json'])
    if assessment.get('status') not in {'READY', 'WATCH', 'BLOCKED'} or assessment.get('invalid_evidence_ids'):
        return None
    return {**assessment, 'assessment_as_of': row['assessed_at'],
            'assessment_reuse_basis': 'EXACT_MATERIAL_AND_PROMPT_HASH_MATCH; ORIGINAL_RESEARCH_DATE'}


def rebase_context_only_assessment(conn, record, assessment, context):
    """Append a metadata requalification only for identical financial/prompt facts."""
    from services import core_strategy_context as ctx
    if (not ctx.weights_complete(context) or context.get("context_change_kind") != "VERIFIED_TARGET_RECOVERY_NO_FINANCIAL_RULE_CHANGE"
            or not assessment.get("material_fingerprint")):
        return None
    previous = context.get("previous_context_sha256")
    raw = db.get_setting(conn, ctx.KEY + ":" + str(previous))
    if not raw:
        return None
    old_context = json.loads(raw)
    if (ctx.fingerprint(old_context) != previous or old_context.get("block_weights_pct") != context.get("block_weights_pct")
            or any(context["confirmed_instrument_weights_pct"].get(t) != w
                   for t, w in (old_context.get("confirmed_instrument_weights_pct") or {}).items())):
        return None
    old_record = {**record, "core_strategy_context_sha256": previous}
    if material_fingerprint(old_record) != assessment["material_fingerprint"]:
        return None
    rebased = {**assessment, "material_fingerprint": material_fingerprint(record),
        "assessment_reuse_basis": "CONTEXT_ONLY_REBASE; SAME_FINANCIAL_AND_PROMPT_HASH; ORIGINAL_RESEARCH_DATE",
        "context_requalification": {"from_sha256": previous, "to_sha256": ctx.fingerprint(context),
            "original_material_fingerprint": assessment["material_fingerprint"], "new_model_calls": 0}}
    rebased["claims"] = [row for row in assessment.get("claims") or []
        if not re.search(r"portfolio weight|target allocation|strategic weight", str(row.get("claim") or ""), re.I)]
    return rebased


def sync_cards(cfg, conn, records, *, now=None):
    cfg = core_ig_qs.current_config(cfg, conn)
    ensure_schema(conn)
    now = now or datetime.now(timezone.utc)
    records = {t: dict(r) for t, r in records.items()}
    if records.get('IVV'):
        proxy = factor_profile('IVV', records['IVV'], now=now)
        for ticker in ('RSST', 'DBMF'):
            if ticker in records:
                records[ticker]['underlying_factor_bounds'] = {'IVV': proxy}
    assessments = core_ig_qs.latest_assessments(
        conn, max_age_days=float(core_ig_qs.settings(cfg)["max_research_age_days"]), now=now)
    previous = latest_cards(conn, as_of=stamp(now))
    from services import core_strategy_context
    context = core_strategy_context.current(conn)
    for ticker in dict.fromkeys([*core_ig_qs.validate(cfg), *core_ig_qs.research_tickers(cfg, conn)]):
        record = records.get(ticker) or {}
        old = previous.get(ticker)
        if not record and old:
            continue
        record = apply_primary(record, latest_primary(conn, ticker, as_of=stamp(now)))
        if (old or {}).get('research_record', {}).get('valuation_review_generation') and not record.get('valuation_review_generation'):
            record['valuation_review_generation'] = old['research_record']['valuation_review_generation']
        record['_valuation_calibration'] = current_calibration(conn, ticker, record, now=now)
        assessment = assessments.get(ticker) or {}
        assessment = reconcile_assessment_gaps(assessment, record)
        if ('official_portfolio_valuation_metrics' in [*assessment.get('critical_evidence_gaps', []), *(old or {}).get('critical_gaps', [])]
                and (record.get('fund_official_profile') or {}).get('valuation_metrics')):
            record['valuation_review_generation'] = 'RECOVERED_FUND_VALUATION_COVERAGE:' + digest(
                sorted(record['fund_official_profile']['valuation_metrics']))[:16]
        fp = material_fingerprint(record)
        if assessment.get('material_fingerprint') != fp:
            cached = matching_cached_assessment(conn, ticker, fp,
                max_age_days=float(core_ig_qs.settings(cfg)['max_research_age_days']), now=now)
            if cached:
                assessment = cached
            else:
                rebased = rebase_context_only_assessment(conn, record, assessment, context)
                if rebased:
                    assessment = rebased
                    archive_assessment(conn, ticker, assessment, assessed_at=stamp(now))
                    record_attempt(conn, ticker, fp, {"status": "WATCH", "calls": 0,
                        "reason": "CONTEXT_ONLY_REBASE_SAME_FINANCIAL_EVIDENCE"})
        card = build_card(cfg, ticker, record, assessment, now=now, strategy_context=context)
        if assessment.get('assessment_reuse_basis'):
            card['assessment_reuse_basis'] = assessment['assessment_reuse_basis']
        card["last_strategic_review"] = (
            assessment.get("assessment_as_of") if assessment.get("review_level") == "STRATEGIC"
            else (old or {}).get("last_strategic_review"))
        stable = {k: v for k, v in card.items() if k not in {"created_at", "card_id"}}
        fingerprint = digest(stable)
        if old:
            old_stable = {k: v for k, v in old.items() if k not in {"created_at", "card_id"}}
            if digest(old_stable) == fingerprint:
                continue
        if old and old["material_fingerprint"] != card["material_fingerprint"]:
            correction_fp = digest([ticker, old["material_fingerprint"], card["material_fingerprint"]])
            write(conn, lambda c: c.execute(
                "INSERT OR IGNORE INTO core_material_corrections(ticker,created_at,old_fingerprint,new_fingerprint,reason,fingerprint) VALUES(?,?,?,?,?,?)",
                (ticker, stamp(now), old["material_fingerprint"], card["material_fingerprint"],
                 "MATERIAL_SOURCE_OR_PROMPT_CHANGE; prior card retained", correction_fp)))
        write(conn, lambda c: c.execute(
            "INSERT OR IGNORE INTO core_investment_cards(ticker,created_at,policy_version,material_fingerprint,fingerprint,review_level,card_json) VALUES(?,?,?,?,?,?,?)",
            (ticker, stamp(now), POLICY_VERSION, card["material_fingerprint"], fingerprint,
             card["review_level"], json.dumps(card, default=str))))
    return latest_cards(conn, as_of=stamp(now))


def price_zone(card, quote, *, now=None):
    price = quote.get("price")
    age = age_days(quote.get("price_as_of") or quote.get("market_as_of"), now)
    if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0 or age is None or age < 0:
        return "DATA_INSUFFICIENT", "missing, invalid or future quote"
    if card["thesis"]["state"] in {"THESIS_BROKEN", "THESIS_WEAKENING"}:
        return "THESIS_RISK", "business thesis deteriorated; price decline does not repair it"
    model = card["valuation"]
    if model.get("status") == "SCENARIO_DERIVED":
        if price <= model["attractive_max"]:
            return "ATTRACTIVE", "price below scenario-supported accumulation range"
        if price <= model["fair_max"]:
            return "FAIR", "price within scenario-supported fair range"
        return "EXPENSIVE", "price exceeds scenario-supported fair range"
    if card["ticker"] == "SGOV" and model.get("yield_pct") is not None:
        return "FAIR", "short-bill yield/liquidity reserve, not an equity upside target"
    if model.get("status") == "PROXY_ESTIMATED":
        reference = model.get("proxy_reference_price")
        if reference and abs(price / reference - 1) >= .15:
            return "DATA_INSUFFICIENT", "qualitative_valuation_material_price_deviation"
        if model.get("proxy_valuation_state") in {"ATTRACTIVE", "FAIR", "EXPENSIVE"}:
            return model["proxy_valuation_state"], model["role_assessment"]["reasoning"]
        return "DATA_INSUFFICIENT", "portfolio-role analysis available; allocation case needs current evidence"
    return "DATA_INSUFFICIENT", model.get("reason") or "valuation basis incomplete"


def classify_gaps(card):
    """A supported survivability bound is not a fabricated exact debt/EV value."""
    model = card.get("valuation") or {}
    financing = set(card.get("validated_financial_metrics") or [])
    primary = card.get("primary_reconciliation") or {}
    bounded = bool(financing.intersection({"bounded_liquidity_survivability", "debt_like_obligations", "debt"})
                   or primary.get("liquidity_survivability_bounds"))
    output = {}
    for gap in card.get("critical_gaps") or []:
        text = gap.casefold()
        minor_note = "granular debt footnote" in text or "itemized debt reconciliation" in text
        if minor_note and card.get("financial_status") == "VERIFIED" and bounded and model.get("method") in {"EPS", "FCF_PER_SHARE"}:
            output[gap] = "CONFIDENCE_REDUCING"
        elif gap == 'complete_holdings_inventory' and card.get('ticker') == 'XAR' and model.get('proxy_valuation_state') in {'FAIR','ATTRACTIVE','EXPENSIVE'} and card.get('financial_status') == 'VERIFIED':
            output[gap] = 'CONFIDENCE_REDUCING'
        elif "consensus" in text and model.get("status") == "SCENARIO_DERIVED":
            output[gap] = "OPTIONAL"
        elif any(term in text for term in ("historical p/e", "exact earnings price reaction", "optional commentary")):
            output[gap] = "OPTIONAL"
        else:
            output[gap] = "HARD_BLOCKING" if any(term in text for term in (
                "financing", "capital structure", "valuation_numerator", "normaliz", "identity", "source_stale")) else "DECISION_RELEVANT_BUT_RESOLVABLE"
    return output


def entry_timing(cfg, quote, *, policy_mode=None):
    """Defer a corroborated extension, not an ordinary new price high."""
    policy = settings(cfg).get("no_chase") or {}
    result = {"version": "CORE-NO-CHASE-v1", "status": "UNAVAILABLE",
              "basis": "QUOTE_TECHNICAL_REFERENCE", "automatic_sale": False,
              "next_check": "next daily price cycle; no deep research required"}
    if policy_mode == "CONTROL" or not policy.get("enabled", True):
        return {**result, "status": "DISABLED"}
    if quote.get("ticker") == "SGOV":
        return {**result, "status": "NOT_APPLICABLE", "reason": "bill liquidity sleeve"}
    def number(key):
        value = quote.get(key)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None
    price, average, atr, rsi = (number(key) for key in ("price", "ma20", "atr", "rsi"))
    if rsi is not None and not 0 <= rsi <= 100:
        rsi = None
    if price is None or price <= 0 or average is None or average <= 0:
        return {**result, "reason": "20-session price reference unavailable; not verified as unextended"}
    extension = 100 * (price / average - 1)
    atr_extension = (price - average) / atr if atr is not None and atr > 0 else None
    limits = {"extension_pct": float(policy.get("minimum_extension_pct", 8)),
              "atr_units": float(policy.get("minimum_atr_units", 3)),
              "rsi": float(policy.get("minimum_rsi", 75))}
    if not all(math.isfinite(v) and v > 0 for v in limits.values()) or limits["rsi"] > 100:
        raise ValueError("invalid CORE no-chase policy")
    corroborated = ((atr_extension is not None and atr_extension >= limits["atr_units"])
                    or (rsi is not None and 0 <= rsi <= 100 and rsi >= limits["rsi"]))
    measured = {"extension_over_ma20_pct": round(extension, 4),
                "extension_atr_units": round(atr_extension, 4) if atr_extension is not None else None,
                "rsi": rsi, "thresholds": limits,
                "price_as_of": quote.get("price_as_of") or quote.get("market_as_of")}
    if extension >= limits["extension_pct"] and corroborated:
        return {**result, **measured, "status": "DEFER_NO_CHASE",
                "reason": "CORE_NO_CHASE_EXTENSION: price extension corroborated by ATR or RSI"}
    if atr_extension is None and rsi is None and extension >= limits["extension_pct"]:
        return {**result, **measured, "reason": "extension present but corroborating timing metrics unavailable"}
    return {**result, **measured, "status": "NOT_EXTENDED_BY_RULE",
            "reason": "no corroborated extreme extension; not a return forecast"}


def cash_flow_balance(cfg, values, desired, ticker, *, nav, policy_mode=None):
    """Bounded ranking preference for an eligible underweight; never a BUY gate."""
    policy = settings(cfg).get("cash_flow_rebalancing") or {}
    maximum = float(policy.get("max_priority_points", 15))
    if not math.isfinite(maximum) or not 0 <= maximum <= 30:
        raise ValueError("invalid CORE cash-flow priority")
    weight = 100 * values.get(ticker, 0) / nav if nav > 0 else 0
    target = float(desired[ticker])
    gap = max(0.0, target - weight)
    points = maximum * min(1.0, gap / target) if target > 0 and policy.get("enabled", True) and policy_mode != "CONTROL" else 0.0
    return {"method": "RELATIVE_DESIRED_WEIGHT_SHORTFALL-v1", "actual_or_modeled_pct": round(weight, 6),
            "desired_pct": target, "shortfall_percentage_points": round(gap, 6),
            "shortfall_usd": round(max(0, target * nav / 100 - values.get(ticker, 0)), 2),
            "priority_points": round(points, 6), "automatic_sales": False}


def balance_error(values, desired, nav):
    """Sum of squared weight deviations in percentage points, not predicted risk."""
    return sum((100 * value / nav - desired.get(ticker, 0)) ** 2
               for ticker, value in values.items()) if nav > 0 else None


def eligibility(cfg, card, quote, *, now=None, policy_mode=None, cash_yield_pct=0):
    zone, reason = price_zone(card, quote, now=now)
    moderate = policy_mode not in {"CONTROL", None} or (policy_mode is None and settings(cfg).get("regular_accumulation_enabled", False))
    classes = classify_gaps(card)
    issues = [gap for gap in card.get("critical_gaps") or []
              if not moderate or classes[gap] not in {"OPTIONAL", "CONFIDENCE_REDUCING", "NOT_APPLICABLE"}]
    quote_age = age_days(quote.get("price_as_of") or quote.get("market_as_of"), now)
    if quote_age is None or not 0 <= quote_age <= float(core_ig_qs.settings(cfg)["max_price_age_hours"]) / 24:
        issues.append("stale_or_missing_price")
    if quote.get("ok") is False or (quote.get("ticker") and quote["ticker"] != card["ticker"]):
        issues.append("instrument_or_provider_mapping_invalid")
    if any(token in str(quote.get("source") or "").lower() for token in ("mexc", "perpetual", "tokenized")):
        issues.append("cash_equity_reference_required")
    volume = quote.get("avg_dollar_volume")
    supplemental = card.get('liquidity_evidence') or {}
    liquidity_age = age_days(supplemental.get('as_of'), now)
    if (not isinstance(volume, (int, float)) or not math.isfinite(volume) or volume < 1_000_000) and (
            supplemental.get('ticker') == card['ticker'] and supplemental.get('source') == 'yfinance_daily_reported_volume'
            and supplemental.get('bar_count', 0) >= 15 and liquidity_age is not None and 0 <= liquidity_age <= 7):
        volume = supplemental.get('avg_dollar_volume')
    if not isinstance(volume, (int, float)) or not math.isfinite(volume) or volume < 1_000_000:
        issues.append("existing_liquidity_requirement_unverified")
    if not card.get("evidence_ids"):
        issues.append("current_source_provenance_missing")
    if card["financial_status"] == "HARD_BLOCK":
        return False, "PAUSE BUYING", zone, ["financial_hard_block"], card.get("financial_reason")
    if zone == "THESIS_RISK":
        return False, "THESIS REVIEW", zone, ["thesis_deterioration"], reason
    if card["thesis"]["state"] not in {"THESIS_INTACT", "THESIS_STRENGTHENING"}:
        issues.append("thesis_not_sufficiently_intact")
    if card["financial_status"] != "VERIFIED":
        issues.append("financial_survivability_unresolved")
    if card.get("confidence", 0) < float(settings(cfg).get("minimum_confidence", 70)):
        issues.append("insufficient_evidence_confidence")
    if card.get('factor_profile', {}).get('risk_refresh_required'):
        issues.append('stale_required_futures_exposure')
    refreshed = age_days(card.get("last_valuation_refresh"), now)
    if refreshed is None or refreshed > float(settings(cfg).get("valuation_max_age_days", 120)):
        issues.append("valuation_refresh_due")
    source_age = age_days(card.get("source_as_of"), now)
    if source_age is None or not 0 <= source_age <= float(core_ig_qs.settings(cfg)["max_research_age_days"]):
        issues.append("material_financial_source_stale")
    if zone == "DATA_INSUFFICIENT":
        issues.append("asset_specific_valuation_incomplete")
        if reason == "qualitative_valuation_material_price_deviation":
            issues.append(reason)
    if card["revisions"] == "WEAKENING":
        issues.append("negative_fundamental_revisions_need_review")
    if issues:
        return False, "WATCH", zone, sorted(set(issues)), reason
    if zone == "EXPENSIVE":
        return False, "WAIT FOR BETTER PRICE", zone, [], reason
    timing = entry_timing(cfg, quote, policy_mode=policy_mode)
    if timing["status"] == "DEFER_NO_CHASE":
        return False, "WAIT FOR BETTER PRICE", zone, [], timing["reason"]
    if moderate and zone == "FAIR":
        model = card["valuation"]
        base = (model.get("scenarios") or {}).get("base") or {}
        if base:
            annual = 100 * (((base["terminal_price"] + base["distributions"]) / quote["price"]) ** (1 / model["horizon_years"]) - 1)
            floor = max(float(settings(cfg).get("regular_min_return_pct", 6)), cash_yield_pct + 2)
            if annual < floor:
                return False, "WATCH", zone, [], f"FAIR but compensation {annual:.1f}% below regular/cash hurdle {floor:.1f}%"
        if policy_mode == "OPPORTUNISTIC":
            return False, "WATCH", zone, [], "FAIR regular opportunity; no dislocation discount"
    if policy_mode == "OPPORTUNISTIC" and zone != "ATTRACTIVE":
        return False, "WATCH", zone, [], "opportunistic policy requires supported ATTRACTIVE valuation"
    return True, "ACCUMULATE" if zone == "ATTRACTIVE" else "SMALL ADD", zone, [], reason


def exposure(weights, cards, *, bound="upper"):
    result = {}
    for ticker, weight in weights.items():
        for factor, coefficient in (cards.get(ticker, {}).get("factor_profile", {}).get(bound) or {}).items():
            result[factor] = result.get(factor, 0) + float(weight) * float(coefficient)
    return {key: round(value, 6) for key, value in result.items()}


def sector_overlay(cfg, cards, quotes, *, now=None):
    targets = core_ig_qs.validate(cfg)
    anchors = {}
    for ticker, item in targets.items():
        anchors[SECTORS[ticker]] = anchors.get(SECTORS[ticker], 0) + float(item["target"])
    policy = settings(cfg)
    tiers = policy.get("sector_overweight_pp") or {
        "OPPORTUNITY": 3, "HIGH_CONVICTION_DISLOCATION": 5, "EXCEPTIONAL": 10}
    details = {}
    proposals = []
    for sector, anchor in anchors.items():
        members = [ticker for ticker in targets if SECTORS[ticker] == sector]
        good = []
        discounts = []
        for ticker in members:
            card = cards[ticker]
            ok, _, zone, _, _ = eligibility(cfg, card, quotes.get(ticker) or {}, now=now)
            if ok and zone == "ATTRACTIVE" and ticker != "SGOV":
                good.append(ticker)
                pv = card["valuation"].get("base_present_value")
                if pv:
                    discounts.append(100 * (1 - float(quotes[ticker]["price"]) / pv))
        covered = sum(float(targets[t]["target"]) for t in good) / anchor
        tier = "NORMAL"
        discount = sum(discounts) / len(discounts) if discounts else 0
        confidence = min((cards[t]["confidence"] for t in good), default=0)
        if covered >= .5 and good and discounts and discount >= 10:
            tier = "OPPORTUNITY"
            if discount >= 25 and confidence >= 80 and covered >= .8:
                tier = "HIGH_CONVICTION_DISLOCATION"
            if discount >= 40 and confidence >= 90 and covered >= .99:
                tier = "EXCEPTIONAL"
        extra = min(float(tiers.get(tier, 0)), 10.0)
        details[sector] = {
            "strategic_target_weight": anchor, "dynamic_desired_weight": anchor,
            "tier": tier, "proposed_overweight_percentage_points": extra,
            "qualifying_members": good, "valuation_discount_pct": round(discount, 2),
            "evidence_confidence": confidence, "approved_hard_cap_exception": False,
            "normalization_trigger": "valuation leaves attractive zone, thesis/revisions deteriorate or card expires",
            "decision_at": stamp(now),
            "reason": "supported valuation discount with intact fundamentals" if good else "no supported sector dislocation",
        }
        if extra:
            proposals.append((sector, extra, discount * confidence))
    desired = {t: float(v["target"]) for t, v in targets.items()}
    caps = core_ig_qs.settings(cfg)["factor_caps"]
    temporary_underweights = {}
    for ticker, target in targets.items():
        card = cards[ticker]
        state = card["thesis"]["state"]
        zone, _ = price_zone(card, quotes.get(ticker) or {}, now=now)
        multiplier = 0 if state == "THESIS_BROKEN" else .5 if state == "THESIS_WEAKENING" else (
            .85 if zone == "EXPENSIVE" and card["valuation"].get("status") == "SCENARIO_DERIVED" else 1)
        if multiplier < 1:
            reduction = desired[ticker] * (1 - multiplier)
            desired[ticker] -= reduction
            desired["SGOV"] += reduction
            temporary_underweights[ticker] = {
                "desired_multiplier": multiplier, "reason": state if multiplier <= .5 else "supported expensive valuation",
                "normalization_trigger": "thesis/valuation returns to an acceptable state",
                "automatic_sale": False}
    instrument_tilts = {}
    for sector, row in details.items():
        winners = [t for t in row["qualifying_members"] if cards[t]["confidence"] >= 80
                   and cards[t]["valuation"].get("base_present_value")]
        donors = [t for t in targets if SECTORS[t] == sector and t not in winners]
        if not winners or not donors:
            continue
        trial = dict(desired)
        addition = sum(float(targets[t]["target"]) * .25 for t in winners)
        donor_total = sum(trial[t] for t in donors)
        if addition >= donor_total:
            continue
        for t in winners:
            trial[t] += float(targets[t]["target"]) * .25
        for t in donors:
            trial[t] -= addition * trial[t] / donor_total
        before, after = exposure(desired, cards), exposure(trial, cards)
        if any(after.get(f, 0) > float(limit) and after.get(f, 0) > before.get(f, 0) + 1e-8
               for f, limit in caps.items()):
            continue
        desired = trial
        instrument_tilts[sector] = {
            "qualified_members": winners, "percentage_points": round(addition, 4),
            "basis": "supported opportunity expressed inside the same strategic sector",
            "automatic_sales": False}
    for sector, proposed, _ in sorted(proposals, key=lambda item: (-item[2], item[0])):
        members = [t for t in targets if SECTORS[t] == sector]
        donors = [t for t in targets if SECTORS[t] != sector and t not in {"GLDM", "SGOV"}
                  and not details[SECTORS[t]]["qualifying_members"]]
        donor_total = sum(desired[t] for t in donors)
        accepted = 0.0
        reason = "funding unavailable"
        for step in range(int(proposed * 10), 0, -1):
            amount = step / 10
            if not donors or amount >= donor_total:
                continue
            candidate = dict(desired)
            for t in members:
                if t in details[sector]["qualifying_members"]:
                    good_total = sum(float(targets[g]["target"]) for g in details[sector]["qualifying_members"])
                    candidate[t] += amount * float(targets[t]["target"]) / good_total
            for t in donors:
                candidate[t] -= amount * desired[t] / donor_total
            after = exposure(candidate, cards)
            violated = [f for f, cap in caps.items() if after.get(f, 0) > float(cap) + 1e-8]
            if violated:
                reason = "hard effective factor cap: " + ", ".join(violated)
                continue
            desired, accepted = candidate, amount
            reason = "funded by lower desired weights elsewhere; no sale instruction"
            break
        details[sector]["permitted_overweight_percentage_points"] = accepted
        details[sector]["reason"] += "; " + reason
        if accepted < proposed:
            details[sector]["risk_limited"] = True
        if not accepted:
            details[sector]["tier"] = "RISK_BLOCKED"
    total = sum(desired.values())
    if abs(total - 100) > 1e-6 or any(v < 0 for v in desired.values()):
        raise ValueError("inconsistent dynamic desired portfolio weights")
    for sector, row in details.items():
        row["dynamic_desired_weight"] = round(sum(desired[t] for t in targets if SECTORS[t] == sector), 4)
        row["relative_change_pct"] = round(100 * (row["dynamic_desired_weight"] / row["strategic_target_weight"] - 1), 2)
    return {"instrument_weights": {k: round(v, 6) for k, v in desired.items()},
            "sectors": details, "desired_factor_upper_pct": exposure(desired, cards),
            "instrument_tilts": instrument_tilts,
            "temporary_underweights": temporary_underweights,
            "liquidity_destination": "CASH_OR_SGOV; NOT AN AUTOMATIC FUND PURCHASE",
            "weight_sum_pct": round(total, 6), "automatic_sales": False}


def rank_components(card, quote, sector):
    model = card["valuation"]
    pv = model.get("base_present_value")
    discount = max(-100, min(60, 100 * (1 - float(quote["price"]) / pv))) if pv else 0
    base = (model.get("scenarios") or {}).get("base") or {}
    returns = (100 * (((base["terminal_price"] + base["distributions"]) / quote["price"])
                     ** (1 / model["horizon_years"]) - 1)) if base and quote["price"] > 0 else None
    bear = (model.get("scenarios") or {}).get("bear") or {}
    downside = (100 * ((bear["terminal_price"] + bear["distributions"]) / quote["price"] - 1)
                if bear and quote["price"] > 0 else None)
    parts = {
        "valuation_discount": round(max(0, discount) * .7, 3),
        "evidence_confidence": round(card["confidence"] * .15, 3),
        "thesis_durability": 15 if card["thesis"]["state"] == "THESIS_STRENGTHENING" else 10,
        "fundamental_revisions": 10 if card["revisions"] == "IMPROVING" else 5,
        "sector_attractiveness": min(10, sector["valuation_discount_pct"] * .2),
        "return_sensitivity": max(-10, min(10, float(returns or 0) * .5)),
        "bear_scenario_penalty": round(max(-15, min(0, float(downside or 0) * .2)), 3),
    }
    return parts, round(sum(parts.values()), 3)


def projected_factor_risk(values, cards, additions, *, nav, verified, caps, bound="upper"):
    """No risk credit for unverified cash or an unconfirmed companion purchase."""
    if bound not in {"lower", "upper"}:
        raise ValueError("Unknown factor-exposure bound")
    before = exposure({t: 100 * v / nav if nav > 0 else 0 for t, v in values.items()}, cards, bound=bound)
    violations = set()
    final_weights = {}
    final_exposure = {}
    for count in range(1, len(additions) + 1):
        for subset in itertools.combinations(additions, count):
            positions = dict(values)
            for item in subset:
                positions[item['ticker']] += item['amount_usd']
            # Verified NAV already includes cash used for the purchase. Otherwise
            # only actually purchased new capital can increase the modeled NAV.
            risk_nav = nav if verified else nav + sum(item['amount_usd'] for item in subset)
            weights = {t: 100 * v / risk_nav for t, v in positions.items()}
            after = exposure(weights, cards, bound=bound)
            violations.update(f for f, limit in caps.items() if after.get(f, 0) > float(limit) + 1e-8
                              and after.get(f, 0) > before.get(f, 0) + 1e-8)
            if count == len(additions):
                final_weights, final_exposure = weights, after
    return sorted(violations), final_weights, final_exposure


def account_snapshot_for(cfg, conn, quotes, ledger, *, now=None):
    from services import core_budget
    current = now or datetime.now(timezone.utc)
    cash = core_budget.cash_snapshot(conn, now=current)
    if not cash or not core_ig_qs.settings(cfg).get("position_snapshot_complete"):
        return None
    value = 0.0
    risk_value = 0.0
    for ticker, holding in ledger.items():
        quantity = float(holding.get("quantity") or 0)
        if quantity <= 0:
            continue
        quote = quotes.get(ticker) or {}
        price = quote.get("price")
        age = age_days(quote.get("price_as_of") or quote.get("market_as_of"), current)
        if (not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0
                or quote.get("ok") is False or age is None
                or not 0 <= age <= float(core_ig_qs.settings(cfg)["max_price_age_hours"]) / 24):
            return None
        risk_value += quantity * price
        if holding.get('risk_quantity_basis') == 'REFERENCE_PRICE_MINUS_10PCT_BOUND':
            provisional = float(holding.get('provisional_quantity') or 0)
            quantity -= provisional / .9 - provisional
        value += quantity * price
    return {**cash, "nav_usd": value + cash["cash_usd"], "verified": False,
            "position_values_usd": value, "risk_position_values_usd": risk_value,
            "valuation_basis": "CURRENT_QUOTES_PLUS_USER_CONFIRMED_CASH",
            "position_values_include_provisional_user_fills": True}


def account_basis(snapshot, known_value, *, now=None):
    if not snapshot:
        return None
    nav, cash = snapshot.get("nav_usd"), snapshot.get("cash_usd")
    age = age_days(snapshot.get("as_of"), now)
    if (not isinstance(nav, (int, float)) or not math.isfinite(nav) or nav <= 0
            or not isinstance(cash, (int, float)) or not math.isfinite(cash) or cash < 0
            or age is None or not 0 <= age <= 7):
        return None
    if snapshot.get("verified"):
        return "VERIFIED_ACCOUNT" if nav >= known_value else None
    if (snapshot.get("basis") == "USER_CONFIRMED_CORE_ACCOUNT"
            and snapshot.get("positions_complete") is True
            and 0 <= float(snapshot.get('position_values_usd', known_value)) <= known_value + .01
            and abs(float(snapshot.get('risk_position_values_usd', known_value)) - known_value) <= .01
            and abs(nav - float(snapshot.get('position_values_usd', known_value)) - cash) <= .01):
        return "USER_CONFIRMED_CORE_ACCOUNT"
    return None


def risk_adjusted_tranche(remaining, tranche_cap, gap, market_multiplier):
    """Shared downgrade-only sizing for allocation and explanatory scenarios."""
    inputs = (remaining, tranche_cap, gap, market_multiplier)
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in inputs):
        return 0.0
    return round(max(0, min(remaining, tranche_cap, gap)) * max(0, min(1, market_multiplier)), 2)


def allocate(cfg, cards, quotes, ledger, *, contribution_usd, now=None,
             account_snapshot=None, market_multiplier=1.0, policy_mode=None, legacy_cards=None):
    """Hypothetical contribution advice unless account cash/NAV is verified."""
    from services import core_strategy_context
    now = now or datetime.now(timezone.utc)
    targets = core_ig_qs.validate(cfg)
    if not math.isfinite(float(contribution_usd)) or contribution_usd < 0:
        raise ValueError("contribution must be a finite nonnegative amount")
    if set(cards) != set(targets):
        raise ValueError("all approved instruments need a card, including incomplete cards")
    overlay = sector_overlay(cfg, cards, quotes, now=now)
    values = {ticker: 0.0 for ticker in targets}
    risk_cards = {**cards, **(legacy_cards or {})}
    allowed_legacy = set((core_ig_qs.settings(cfg).get("current_strategy_context") or {}).get("legacy_observation_only") or [])
    missing_positions = []
    for symbol, row in ledger.items():
        if float(row.get("quantity") or 0) <= 0:
            continue
        sleeve = core_ig_qs.EXPOSURE_PROXIES.get(symbol, symbol)
        if sleeve not in targets:
            if sleeve not in allowed_legacy or sleeve not in risk_cards:
                raise ValueError("non-strategic holding entered CORE allocation")
            values.setdefault(sleeve, 0.0)
        price = (quotes.get(symbol) or {}).get("price")
        if not isinstance(price, (int, float)) or price <= 0:
            missing_positions.append(symbol)
        else:
            values[sleeve] += float(row["quantity"]) * price
    known_value = sum(values.values())
    stale_held_exposure = [t for t, value in values.items() if value > 0 and
                           risk_cards[t].get('factor_profile', {}).get('risk_refresh_required')]
    basis = account_basis(account_snapshot, known_value, now=now)
    verified = basis == "VERIFIED_ACCOUNT"
    account_known = basis is not None
    nav = float(account_snapshot["nav_usd"]) if account_known else known_value
    # Confirmed available cash is already inside NAV, not new capital twice.
    modeled_nav = nav if account_known else nav + float(contribution_usd)
    weights = {t: 100 * v / nav if nav > 0 else 0 for t, v in values.items()}
    actual_exposure = exposure(weights, risk_cards) if verified else None
    modeled_exposure = exposure(weights, risk_cards)
    decisions = []
    eligible = []
    moderate = policy_mode not in {"CONTROL", None} or (policy_mode is None and settings(cfg).get("regular_accumulation_enabled", False))
    cash_yield = float((cards.get("SGOV", {}).get("valuation") or {}).get("yield_pct") or 0)
    for ticker in targets:
        card, quote = cards[ticker], quotes.get(ticker) or {}
        ok, action, zone, gaps, reason = eligibility(cfg, card, quote, now=now, policy_mode=policy_mode, cash_yield_pct=cash_yield)
        sector = overlay["sectors"][SECTORS[ticker]]
        parts, score = rank_components(card, quote, sector) if quote.get("price") else ({}, 0)
        if parts:
            factor_cost = sum(float(coefficient) * min(1, modeled_exposure.get(factor, 0) / float(limit))
                              for factor, limit in core_ig_qs.settings(cfg)["factor_caps"].items()
                              for coefficient in [card["factor_profile"].get("upper", {}).get(factor, 0)]
                              if float(limit) > 0)
            parts["existing_factor_concentration_penalty"] = round(-min(15, factor_cost * 5), 3)
            score = round(sum(parts.values()), 3)
        if ticker == "SGOV":
            ok = False
            action = "HOLD LIQUIDITY"
        if missing_positions:
            ok, action = False, "WATCH"
            gaps.append("unpriced_holdings_prevent_portfolio_risk_check")
        if stale_held_exposure:
            ok, action = False, "WATCH"
            gaps.append("held_futures_inventory_requires_refresh_for_factor_risk")
        if not core_ig_qs.settings(cfg).get("position_snapshot_complete"):
            ok, action = False, "WATCH"
            gaps.append("approved_position_snapshot_incomplete")
        if core_ig_qs.settings(cfg).get("current_strategy_context") and not account_known:
            ok, action = False, "WATCH"
            gaps.append("reconciled_account_valuation_or_cash_unavailable")
        if float(market_multiplier) <= 0:
            ok, action = False, "PAUSE BUYING"
            gaps.append("global_risk_policy_blocks_new_capital")
        if core_ig_qs.settings(cfg).get("state") != "ACTIVE_PILOT":
            ok, action = False, "WATCH"
            gaps.append("core_research_only_state_no_capital_recommendation")
        row = {
            "ticker": ticker, "action": action, "strategy_id": core_ig_qs.STRATEGY_ID,
            "decision_at": stamp(now),
            "policy_version": POLICY_VERSION, "card_id": card.get("card_id"),
            "accumulation_policy_version": ACCUMULATION_POLICY_VERSION if moderate else "CONTROL-v1.0",
            "accumulation_mode": "REGULAR" if moderate and (zone == "FAIR" or policy_mode == "REGULAR") else "OPPORTUNISTIC",
            "gap_classification": classify_gaps(card),
            "material_fingerprint": card.get("material_fingerprint"),
            "strategic_target_pct": float(targets[ticker]["target"]),
            "current_actual_pct": round(weights[ticker], 4) if account_known else None,
            "weight_basis": basis or "KNOWN_POSITIONS_ONLY",
            "modeled_positions_only_weight_pct": round(weights[ticker], 4),
            "current_desired_pct": overlay["instrument_weights"][ticker],
            "thesis_status": card["thesis"]["state"], "valuation_state": zone,
            "revisions": card["revisions"], "confidence": card["confidence"],
            "price": quote.get("price"), "price_as_of": quote.get("price_as_of") or quote.get("market_as_of"),
            "quote_source": quote.get("source") or quote.get("quote_source"),
            "opportunity_score": score, "ranking_components": parts,
            "investment_opportunity_score": score,
            "proposed_tranche_usd": 0.0, "post_trade_pct": None,
            "data_gaps": gaps, "blocking_data_gaps": gaps,
            "why_now": reason, "why_not_wait": card["thesis"].get("driver"),
            "entry_timing": entry_timing(cfg, {**quote, "ticker": ticker}, policy_mode=policy_mode),
            "shadow_candidate": None, "sector": SECTORS[ticker], "sector_decision": sector,
            "decision_method": POLICY_VERSION, "automatic_trade": False,
            "valuation_range": {k: card["valuation"].get(k) for k in (
                "attractive_max", "fair_max", "base_present_value")},
            "valuation_fingerprint": digest(card['valuation'].get('inputs') or card['valuation'].get('role_assessment') or {}),
            "notification_sources": [{"url": p.get("url"), "timestamp": p.get("published_at"),
                                      "label": "Primary filing"} for p in [card.get("primary_reconciliation") or {}] if p.get("url")],
            "allocation_basis": basis or "HYPOTHETICAL_NEW_CONTRIBUTION",
            "fractional_share_status": "USER_BROKER_SUPPORT_REQUIRES_CONFIRMATION",
        }
        decisions.append(row)
        if ok:
            eligible.append(row)
    remaining = min(float(contribution_usd), float(account_snapshot['cash_usd'])) if account_known else float(contribution_usd)
    max_assets = 1 if remaining <= 25 else 2 if remaining <= 100 else 3
    cap = float(core_ig_qs.settings(cfg)["max_single_equity_tranche_usd"])
    minimum = float(core_ig_qs.settings(cfg)["minimum_manual_review_usd"])
    deployed = 0
    projected_values = dict(values)
    accepted_additions = []
    pending = list(eligible)
    while pending:
        # Re-rank after each accepted tranche so companion buys cannot retain an
        # obsolete underweight advantage. Financial eligibility stays upstream.
        ranking_nav = nav if account_known else nav + sum(a['amount_usd'] for a in accepted_additions)
        for candidate in pending:
            balance = cash_flow_balance(cfg, projected_values, overlay["instrument_weights"], candidate["ticker"], nav=ranking_nav, policy_mode=policy_mode)
            candidate["cash_flow_balance"] = balance
            candidate["ranking_components"]["cash_flow_balance_priority"] = balance["priority_points"]
            candidate["opportunity_score"] = round(candidate["investment_opportunity_score"] + balance["priority_points"], 3)
        row = min(pending, key=lambda r: (-r["opportunity_score"], r["ticker"]))
        pending.remove(row)
        ticker = row["ticker"]
        hold = None
        if modeled_nav <= 0:
            hold = ("NO_PORTFOLIO_DENOMINATOR", "portfolio value is unavailable for sizing")
        elif deployed >= max_assets:
            hold = ("LOWER_PRIORITY_FOR_THIS_CONTRIBUTION",
                    "other assets used the available contribution slots")
        elif remaining < minimum:
            hold = ("NO_CONTRIBUTION_AVAILABLE", "available contribution is below the minimum tranche")
        if hold:
            row["action"] = "WATCH"
            row["allocation_hold_code"] = hold[0]
            row["why_now"] += "; " + hold[1]
            continue
        gap = max(0, row["current_desired_pct"] * modeled_nav / 100 - projected_values[ticker])
        tranche_cap = cap
        if moderate and row["accumulation_mode"] == "REGULAR":
            tranche_cap = min(cap, float(settings(cfg).get("regular_tranche_usd", 20)))
            # Anchors are not purchase ceilings; use only the existing soft band.
            if gap < minimum:
                gap = max(0, float(targets[ticker]["band"][1]) * modeled_nav / 100 - projected_values[ticker])
        amount = risk_adjusted_tranche(remaining, tranche_cap, gap, market_multiplier)
        if amount < minimum:
            row["action"] = "WATCH"
            row["why_now"] += "; no meaningful permitted weight gap for this tranche"
            continue
        prospective = dict(projected_values)
        prospective[ticker] += amount
        additions = [*accepted_additions, {'ticker': ticker, 'amount_usd': amount}]
        violations, after_weights, after = projected_factor_risk(values, risk_cards, additions,
            nav=nav, verified=account_known, caps=core_ig_qs.settings(cfg)['factor_caps'])
        if violations:
            original_amount = amount
            low, high = 0, round(amount * 100)
            while low < high:
                middle = (low + high + 1) // 2
                issues, _, _ = projected_factor_risk(values, risk_cards,
                    [*accepted_additions, {'ticker': ticker, 'amount_usd': middle / 100}],
                    nav=nav, verified=account_known, caps=core_ig_qs.settings(cfg)['factor_caps'])
                if issues:
                    high = middle - 1
                else:
                    low = middle
            if low / 100 >= minimum:
                amount = low / 100
                additions = [*accepted_additions, {'ticker': ticker, 'amount_usd': amount}]
                violations, after_weights, after = projected_factor_risk(values, risk_cards, additions,
                    nav=nav, verified=account_known, caps=core_ig_qs.settings(cfg)['factor_caps'])
                prospective = dict(projected_values)
                prospective[ticker] += amount
                row['risk_bounded_tranche'] = {'requested_usd': original_amount, 'permitted_usd': amount,
                                             'reason': 'same hard caps, smaller permissible purchase'}
        if violations:
            row["action"] = "WATCH"
            row["why_now"] = "hard factor limit or unresolved exposure upper bound: " + ", ".join(violations)
            row["blocking_data_gaps"] = ["factor_cap:" + f for f in violations]
            row["data_gaps"] = row["blocking_data_gaps"]
            minimum_additions = [*accepted_additions, {'ticker': ticker, 'amount_usd': minimum}]
            established, _, _ = projected_factor_risk(values, risk_cards, minimum_additions,
                nav=nav, verified=account_known, caps=core_ig_qs.settings(cfg)['factor_caps'], bound="lower")
            row["factor_restriction_evidence"] = {
                "minimum_tested_tranche_usd": minimum,
                "proven_limit_breach": sorted(set(violations).intersection(established)),
                "exposure_uncertainty": sorted(set(violations).difference(established)),
                "admission_basis": "UNCHANGED_CONSERVATIVE_UPPER_BOUND",
            }
            continue
        row["proposed_tranche_usd"] = amount
        post_nav = nav if account_known else ranking_nav + amount
        row["cash_flow_balance"].update(
            tracking_error_before=balance_error(projected_values, overlay["instrument_weights"], ranking_nav),
            tracking_error_after=balance_error(prospective, overlay["instrument_weights"], post_nav),
            tracking_error_unit="SUM_SQUARED_PERCENTAGE_POINT_DEVIATIONS_NOT_RISK_FORECAST")
        row["why_now"] += "; new contribution addresses a permitted weight shortfall; no sale required"
        row["post_trade_pct"] = after_weights[ticker] if account_known else None
        row["modeled_post_purchase_pct"] = after_weights[ticker]
        row["factor_exposure"] = {"before": modeled_exposure, "after": after,
                                 "basis": "CONSERVATIVE_UPPER_BOUND",
                                 "nav_basis": basis or "KNOWN_POSITIONS_PLUS_PURCHASED_CAPITAL_ONLY",
                                 "companion_purchase_credit": "ALL_SUBSETS_CHECKED"}
        accepted_additions = additions
        projected_values, remaining, deployed = prospective, round(remaining - amount, 2), deployed + 1
    for row in decisions:
        row["decision_explanation"] = explain_decision(row)
    unallocated = max(0, round(float(contribution_usd) - sum(r['proposed_tranche_usd'] for r in decisions), 2))
    return {
        "strategy_id": core_ig_qs.STRATEGY_ID, "state": core_ig_qs.settings(cfg)["state"],
        "calculation_context_sha256": core_strategy_context.fingerprint(core_ig_qs.settings(cfg)["current_strategy_context"])
        if core_ig_qs.settings(cfg).get("current_strategy_context") else None,
        "policy_version": POLICY_VERSION, "created_at": stamp(now), "decisions": decisions,
        "accumulation_policy_version": ACCUMULATION_POLICY_VERSION if moderate else "CONTROL-v1.0",
        "available_usd": float(contribution_usd), "unallocated_usd": unallocated,
        "nav_usd": nav if account_known else None, "known_positions_value_usd": known_value,
        "nav_basis": basis or "UNKNOWN_CASH; CONTRIBUTION_SCENARIO",
        "allocation_basis": basis or "HYPOTHETICAL_NEW_CONTRIBUTION",
        "risk_nav_basis": basis or "KNOWN_POSITIONS_PLUS_PURCHASED_CAPITAL_ONLY",
        "account_cash_usd": account_snapshot["cash_usd"] if account_known else None,
        "broker_api_verified": verified,
        "account_observation": account_snapshot if account_known else None,
        "actual_factor_exposure": actual_exposure,
        "modeled_positions_factor_upper_pct": modeled_exposure, "dynamic_allocation": overlay,
        "liquidity_decision": "HOLD CASH" if unallocated else "NO_UNALLOCATED_CONTRIBUTION",
        "automatic_trades": 0, "llm_api_calls": 0, "manual_confirmation_required": True,
        "cash_flow_rebalancing_only": True, "automatic_sales": False,
    }


def explain_decision(row):
    """Separate a missing assessment from a completed decision not to add."""
    gaps = list(row.get("blocking_data_gaps") or [])
    risk = [g for g in gaps if g.startswith("factor_cap:")]
    thesis = [g for g in gaps if g in {
        "thesis_not_sufficiently_intact", "thesis_deterioration", "negative_fundamental_revisions_need_review"}]
    policy = [g for g in gaps if g in {
        "global_risk_policy_blocks_new_capital", "core_research_only_state_no_capital_recommendation", "financial_hard_block"}]
    data = [g for g in gaps if g not in risk + thesis + policy]
    categories = []
    if data:
        categories.append("RESEARCH_OR_DATA_INCOMPLETE")
    if thesis or row.get("action") == "THESIS REVIEW":
        categories.append("THESIS_REVIEW")
    if row.get("valuation_state") == "EXPENSIVE":
        categories.append("VALUATION_UNATTRACTIVE")
    if (row.get("entry_timing") or {}).get("status") == "DEFER_NO_CHASE":
        categories.append("ENTRY_TIMING_NO_CHASE")
    if risk:
        evidence = row.get("factor_restriction_evidence") or {}
        if evidence.get("proven_limit_breach"):
            categories.append("PROVEN_FACTOR_LIMIT_BREACH")
        if evidence.get("exposure_uncertainty"):
            categories.append("FACTOR_EXPOSURE_UNCERTAINTY")
        if not evidence:
            categories.append("FACTOR_RISK_REVIEW")
    if policy:
        categories.append("MANDATORY_RISK_OR_PERMISSION_CHECK")
    if float(row.get("proposed_tranche_usd") or 0) > 0:
        categories.append("ACCUMULATION_CANDIDATE")
    elif row.get("action") == "HOLD LIQUIDITY":
        categories.append("LIQUIDITY_RESERVE")
    elif "no meaningful permitted weight gap" in str(row.get("why_now") or ""):
        categories.append("SUFFICIENT_CURRENT_ALLOCATION")
    elif row.get("allocation_hold_code"):
        categories.append(row["allocation_hold_code"])
    elif "another eligible asset ranks ahead" in str(row.get("why_now") or ""):
        categories.append("LOWER_PRIORITY_FOR_THIS_CONTRIBUTION")
    if not categories:
        categories.append("OTHER_RECORDED_REASON")
    return {"categories": categories, "data_gaps": data, "thesis_reasons": thesis,
            "factor_reasons": risk, "mandatory_checks": policy,
            "reason": row.get("why_now"), "decision_at": row.get("decision_at"),
            "price_as_of": row.get("price_as_of"), "manual_execution_only": True}


def source_refresh_queue(cfg, cards, checks, *, now=None, limit=3):
    """Prioritize unresolved essentials without repeatedly buying the same research."""
    due = []
    scope = dict.fromkeys([*core_ig_qs.validate(cfg),
                          *((core_ig_qs.settings(cfg).get("current_strategy_context") or {}).get("observed_tickers_from_user_photos") or []),
                          *(t for t in cards if t in core_ig_qs.RESEARCH_ONLY_EXTENSIONS)])
    for ticker in scope:
        card = cards.get(ticker) or {}
        gaps = classify_gaps(card)
        essential = any(v in {"HARD_BLOCKING", "DECISION_RELEVANT_BUT_RESOLVABLE"} for v in gaps.values())
        essential = essential or not card or card.get("financial_status") != "VERIFIED" or (
            card.get("valuation") or {}).get("status") == "DATA_INSUFFICIENT"
        checked = checks.get(ticker) or {}
        age = age_days(checked.get("checked_at"), now)
        interval = 1 if essential else 7 if ticker in core_ig_qs.ETF_LOOKTHROUGH else 3
        if age is None or age >= interval:
            due.append((not essential, checked.get("checked_at") or "", ticker))
    return [ticker for _, _, ticker in sorted(due)[:max(0, limit)]]


def stored_records(conn, cards, *, now=None):
    from services import sec_companyfacts
    facts = sec_companyfacts.context_for(conn, list(cards))
    result = {}
    for ticker, card in cards.items():
        record = dict(card.get("research_record") or {})
        # A gold trust's Company Facts are not operating-company economics.
        is_fund = ticker in core_ig_qs.ETF_LOOKTHROUGH
        latest = facts.get(ticker) if not is_fund else None
        if is_fund:
            record.pop("company_facts", None)
        if latest and (latest.get("filed_at") or "") >= ((record.get("company_facts") or {}).get("filed_at") or ""):
            record["company_facts"] = {
                key: latest.get(key) for key in ("filed_at", *MATERIAL_KEYS) if key in latest}
            # Match collect(): a missing provenance object is not a new financial fact.
            # Keep missing numeric capex as None; only normalize its source metadata.
            if "metric_sources" in record["company_facts"]:
                record["company_facts"]["metric_sources"] = {
                    k: dict(v) for k, v in (latest.get("metric_sources") or {}).items()
                    if isinstance(v, dict)}
        result[ticker] = attach_material_evidence(conn, ticker, apply_primary(
            record, latest_primary(conn, ticker)), now=now)
    return result


def merge_source_refresh(previous, refresh):
    """Retain dated verified packets on retrieval failure; never refresh their dates."""
    merged = dict(previous)
    errors = refresh.get("source_errors") or {}
    for ticker, incoming in (refresh.get("records") or {}).items():
        record = dict(incoming)
        if (previous.get(ticker) or {}).get("material_events"):
            events = {e.get("event_key") or e.get("type", str(e)): e for e in
                      [*previous[ticker]["material_events"], *(record.get("material_events") or [])]}
            record["material_events"] = [events[k] for k in sorted(events)]
        failures = {key: value for key, value in errors.items()
                    if key == ticker or key.startswith(ticker + ".")}
        retained = []
        if failures:
            old = previous.get(ticker) or {}
            for key in ("company_facts", "fund_official_profile", "fund_holdings",
                        "issuer_quarterly_results", "issuer_operating_update",
                        "primary_reconciliation", "material_events", "official_filing_seeds"):
                if not record.get(key) and old.get(key):
                    record[key] = old[key]
                    retained.append(key)
            record["source_refresh_errors"] = failures
            record["retained_cached_source_fields"] = retained
        merged[ticker] = record
    return merged


def attach_material_evidence(conn, ticker, record, *, now=None):
    from services import core_data_freshness
    result = core_data_freshness.attach(conn, ticker, record, now=now)
    from services import core_strategy_context
    strategy_context = core_strategy_context.current(conn)
    if strategy_context:
        result["core_strategy_context_sha256"] = core_strategy_context.fingerprint(strategy_context)
    current = now or datetime.now(timezone.utc)
    result["review_epoch"] = f"{current.year}-Q{1 + (current.month - 1) // 3}"
    metrics = {"guidance", "revenue_guidance", "eps_guidance", "debt_refinancing",
               "financing", "acquisition", "organic_growth", "organic_revenue_growth",
               "funded_backlog", "backlog", "adjusted_eps", "affo_per_share_guidance",
               "distributable_earnings_per_share", "guidance_cut", "going_concern"}
    try:
        rows = db.opportunity_evidence(conn, ticker, limit=250)
    except sqlite3.OperationalError:
        rows = []
    latest = {}
    for row in rows:
        metric = row.get("metric")
        if metric not in metrics or row.get("field_state") != "AVAILABLE" or row.get("source_tier") != "TIER_1":
            continue
        if str(row.get("source_timestamp") or "") > stamp(current):
            continue
        previous = latest.get(metric)
        if not previous or str(row.get("source_timestamp")) > str(previous.get("source_timestamp")):
            latest[metric] = row
    result["material_evidence"] = [
        {key: row.get(key) for key in ("metric", "value", "unit", "period", "source_document", "source_timestamp")}
        for _, row in sorted(latest.items())]
    if ticker == 'MU':
        result['cycle_valuation_contract'] = {
            'required_method': 'MID_CYCLE_EARNINGS',
            'evidence_ids': [r['evidence_id'] for r in mid_cycle_metric_evidence(conn, ticker, result, now=current)],
            'version': 'HISTORICAL_MEDIAN_MARGIN-v1.0'}
    return result


def recommendation_state_hash(cfg, conn):
    """Short read-only guard against accounting/evidence changes during a tap."""
    cards = latest_cards(conn)
    risk = conn.execute("SELECT created_at,policy_json FROM global_market_risk_snapshots ORDER BY id DESC LIMIT 1").fetchone()
    return digest({
        'policy': core_ig_qs.settings(cfg),
        'cards': {t: [c.get('card_id'), c.get('material_fingerprint'), digest(c)] for t, c in cards.items()},
        'sources': {t: material_fingerprint(r) for t, r in stored_records(conn, cards).items()},
        'ledger': [dict(r) for r in conn.execute('SELECT * FROM core_ig_qs_ledger ORDER BY ticker')],
        'budget': {name: [dict(r) for r in conn.execute('SELECT * FROM ' + name + ' ORDER BY rowid')]
                   for name in ('core_budget_events', 'core_budget_recommendations', 'core_budget_purchases')},
        'market_risk': dict(risk) if risk else None,
    })


def revalidate_recommendations(cfg, conn, *, quotes=None, provider=None, now=None):
    """Recheck exact reserved amounts, not a fresh ranking that excludes reservations."""
    from services import core_budget
    from services import core_strategy_context
    cfg = core_ig_qs.current_config(cfg, conn)
    if core_strategy_context.blocked(conn, now=now):
        return {"status": "DATA_BLOCKED", "reason": core_strategy_context.block_reason(conn, now=now), "reviews": []}
    core_budget.ensure_schema(conn)
    current = now or datetime.now(timezone.utc)
    pending = [dict(r) for r in conn.execute("SELECT * FROM core_budget_recommendations WHERE status='PENDING' ORDER BY created_at,id")]
    if not pending:
        return {'status': 'OK', 'reviews': []}
    before = recommendation_state_hash(cfg, conn)
    all_cards = latest_cards(conn)
    targets = core_ig_qs.validate(cfg)
    cards = {t: all_cards[t] for t in targets if t in all_cards}
    allowed_legacy = set((core_ig_qs.settings(cfg).get("current_strategy_context") or {}).get("legacy_observation_only") or [])
    if set(cards) != set(targets):
        return {'status': 'DATA_BLOCKED', 'reason': 'complete canonical card registry unavailable', 'reviews': []}
    records = stored_records(conn, cards, now=current)
    cards = {t: {**card, 'factor_profile': factor_profile(t, records[t], now=current)} for t, card in cards.items()}
    legacy_records = stored_records(conn, {t: all_cards[t] for t in allowed_legacy if t in all_cards}, now=current)
    risk_cards = {**cards, **{t: {**all_cards[t], 'factor_profile': factor_profile(t, legacy_records[t], now=current)}
                            for t in allowed_legacy if t in all_cards}}
    if quotes is None:
        from services.prices import PriceProvider
        provider = provider or PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        try:
            quotes = provider.get_quotes([*targets, *core_ig_qs.EXPOSURE_PROXIES, *allowed_legacy], use_cache=False)
        except Exception as exc:
            return {'status': 'DATA_BLOCKED', 'reason': 'current reference unavailable: ' + type(exc).__name__, 'reviews': []}
        if now is None:
            # Live observations can arrive during retrieval; explicit replay cutoffs stay fixed.
            current = datetime.now(timezone.utc)
    quotes = {t: q.as_dict() if hasattr(q, 'as_dict') else dict(q) for t, q in quotes.items()}
    for quote in quotes.values():
        quote['price_as_of'] = quote.get('market_as_of') or quote.get('price_as_of')
    book = core_budget.position_view(conn, conservative=True)
    values = {t: 0.0 for t in targets}
    portfolio_issues = []
    for ticker, holding in book.items():
        sleeve = core_ig_qs.EXPOSURE_PROXIES.get(ticker, ticker)
        if sleeve not in values:
            if sleeve not in allowed_legacy or sleeve not in risk_cards:
                portfolio_issues.append('non_strategic_position_in_canonical_ledger')
                continue
            values[sleeve] = 0
        if float(holding['quantity']) <= 0:
            continue
        quote = quotes.get(ticker) or {}
        price = quote.get('price')
        quote_age = age_days(quote.get('price_as_of'), current)
        if (not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0
                or quote_age is None or not 0 <= quote_age <= float(core_ig_qs.settings(cfg)['max_price_age_hours']) / 24
                or quote.get('ok') is False):
            portfolio_issues.append('unpriced_or_stale_held_position:' + ticker)
        else:
            values[sleeve] += float(holding['quantity']) * price
        if risk_cards[sleeve]['factor_profile'].get('risk_refresh_required'):
            portfolio_issues.append('held_futures_inventory_requires_refresh')
    balance = core_budget.status(conn, now=current)
    if sum(r['amount_cents'] for r in pending if r['expires_at'] > stamp(current)) > round(balance['confirmed_remaining_usd'] * 100):
        portfolio_issues.append('invalid_joint_budget_reservations')
    if not core_ig_qs.settings(cfg).get('position_snapshot_complete'):
        portfolio_issues.append('approved_position_snapshot_incomplete')
    risk = conn.execute('SELECT created_at,policy_json FROM global_market_risk_snapshots ORDER BY id DESC LIMIT 1').fetchone()
    risk_age = age_days(risk['created_at'], current) if risk else None
    from services import global_market_risk
    multiplier = (float(json.loads(risk['policy_json']).get('core_dca_multiplier', 1))
                  if risk_age is not None and 0 <= risk_age <= 3 else
                  float(global_market_risk.unknown_policy(cfg)['policy']['core_dca_multiplier']))
    overlay = sector_overlay(cfg, cards, quotes, now=current)
    reviews = []
    known_value = sum(values.values())
    account = account_snapshot_for(cfg, conn, quotes, book, now=current)
    basis = account_basis(account, known_value, now=current)
    account_known = basis is not None
    nav = float(account['nav_usd']) if account_known else known_value
    if account_known and sum(r['amount_cents'] for r in pending if r['expires_at'] > stamp(current)) > round(account['cash_usd'] * 100):
        portfolio_issues.append('joint_reservations_exceed_user_confirmed_cash')
    for rec in pending:
        decision = json.loads(rec['decision_json'])
        ticker = rec['ticker']
        reasons = list(portfolio_issues)
        if rec['expires_at'] <= stamp(current):
            reasons.append('EXPIRED')
        if rec['month'] != core_budget.month_of(current):
            reasons.append('planning_month_changed')
        if ticker not in cards:
            reasons.append('not_an_approved_strategic_asset')
        else:
            card = cards[ticker]
            if decision.get('accumulation_policy_version') != ACCUMULATION_POLICY_VERSION or decision.get('policy_version') != POLICY_VERSION:
                reasons.append('research_or_accumulation_policy_changed')
            if decision.get('material_fingerprint') != card.get('material_fingerprint') or material_fingerprint(records[ticker]) != card.get('material_fingerprint'):
                reasons.append('material_evidence_or_card_changed')
            if decision.get('valuation_fingerprint') != digest(card['valuation'].get('inputs') or card['valuation'].get('role_assessment') or {}):
                reasons.append('valuation_inputs_changed')
            ok, _, zone, gaps, reason = eligibility(cfg, card, quotes.get(ticker) or {}, now=current,
                cash_yield_pct=float(cards['SGOV']['valuation'].get('yield_pct') or 0))
            if decision.get('valuation_state') and decision['valuation_state'] != zone:
                reasons.append('valuation_zone_changed')
            if not ok:
                reasons += gaps or [reason or 'investment_eligibility_changed']
            cap = float(core_ig_qs.settings(cfg)['max_single_equity_tranche_usd'])
            if zone == 'FAIR' and settings(cfg).get('regular_accumulation_enabled'):
                cap = min(cap, float(settings(cfg).get('regular_tranche_usd', 20)))
            planned_nav = nav if account_known else nav + balance['confirmed_remaining_usd']
            permitted = max(0, float(targets[ticker]['band'][1]) * planned_nav / 100 - values[ticker])
            if rec['amount_cents'] / 100 > min(cap, permitted) * max(0, min(1, multiplier)) + .01:
                reasons.append('reserved_amount_exceeds_current_permitted_tranche')
        if not enabled(cfg) or core_ig_qs.settings(cfg).get('state') != 'ACTIVE_PILOT' or multiplier <= 0:
            reasons.append('current_policy_blocks_new_capital')
        reviews.append({'recommendation_id': rec['id'], 'ticker': ticker, 'amount_usd': rec['amount_cents'] / 100,
                        'valid': not reasons, 'reasons': sorted(set(reasons)), 'checked_at': stamp(current),
                        'safety_version': RECOMMENDATION_SAFETY_VERSION, 'context_fingerprint': before,
                        'card_id': cards.get(ticker, {}).get('card_id'),
                        'current_reference': {k: (quotes.get(ticker) or {}).get(k) for k in ('price', 'price_as_of', 'source')},
                        'risk_policy_hash': digest(core_ig_qs.settings(cfg)['factor_caps']),
                        'risk_nav_basis': basis or 'KNOWN_POSITIONS_PLUS_PURCHASED_CAPITAL_ONLY',
                        'known_positions_value_usd': known_value,
                        'account_cash_usd': account['cash_usd'] if account_known else None})
    for review in reviews:
        if review['valid']:
            violations, _, after = projected_factor_risk(values, risk_cards,
                [{'ticker': review['ticker'], 'amount_usd': review['amount_usd']}], nav=nav, verified=account_known,
                caps=core_ig_qs.settings(cfg)['factor_caps'])
            review['independent_post_purchase_factor_upper_pct'] = after
            if violations:
                review.update(valid=False, reasons=['factor_cap:' + f for f in violations])
    additions = [{'ticker': r['ticker'], 'amount_usd': r['amount_usd']} for r in reviews if r['valid']]
    if len(additions) > 8:
        violations = ['too_many_joint_reservations_for_bounded_risk_review']
    else:
        violations, _, _ = projected_factor_risk(values, risk_cards, additions, nav=nav, verified=account_known,
                                                caps=core_ig_qs.settings(cfg)['factor_caps'])
    if violations:
        for review in reviews:
            if review['valid']:
                review.update(valid=False, reasons=['factor_cap:' + f for f in violations])
    def save(c):
        if recommendation_state_hash(cfg, c) != before:
            raise ValueError('Portfolio/evidence changed during revalidation; retry')
        for review in reviews:
            identity = review['recommendation_id']
            c.execute('INSERT INTO core_recommendation_reviews(recommendation_id,checked_at,status,details_json) VALUES(?,?,?,?)',
                      (identity, stamp(current), 'VALID' if review['valid'] else 'REVOKED', json.dumps(review)))
            if not review['valid']:
                state = 'EXPIRED' if 'EXPIRED' in review['reasons'] else 'REVOKED'
                c.execute("UPDATE core_budget_recommendations SET status=? WHERE id=? AND status='PENDING'", (state, identity))
                c.execute('INSERT OR IGNORE INTO core_budget_events VALUES(?,?,?,?,?,?)',
                          ('REVOKE:' + identity, next(r['month'] for r in pending if r['id'] == identity),
                           'RECOMMENDATION_REVOKED', 0, stamp(current), json.dumps(review)))
                c.execute('INSERT OR IGNORE INTO core_telegram_invalidations(recommendation_id,created_at,reason) VALUES(?,?,?)',
                          (identity, stamp(current), '; '.join(review['reasons'])))
        return {'status': 'OK', 'reviews': reviews}
    return write(conn, save)


def prepare_recommendation_confirmation(cfg, conn, recommendation_id, *, now=None):
    result = revalidate_recommendations(cfg, conn, now=now)
    review = next((r for r in result['reviews'] if r['recommendation_id'] == recommendation_id), None)
    if result['status'] != 'OK' or not review or not review['valid']:
        raise ValueError('Recommendation no longer eligible or current data unavailable; use /core_today or explicit manual reconciliation')
    return recommendation_state_hash(cfg, conn)


def daily_cycle(cfg, conn, provider, *, contribution_usd=0, records=None, persist=True, now=None):
    from services import core_strategy_context
    cfg = core_ig_qs.current_config(cfg, conn)
    targets = core_ig_qs.validate(cfg)
    from services import core_budget
    contribution_budget = core_budget.status(conn, now=now) if core_budget.configured(conn) else None
    requested_contribution = contribution_usd
    if contribution_budget:
        contribution_usd = min(contribution_usd, contribution_budget["uncommitted_usd"])
    ensure_schema(conn)
    cards = latest_cards(conn)
    if records is None:
        records = stored_records(conn, cards, now=now)
    cards = sync_cards(cfg, conn, records, now=now)
    all_cards = cards
    cards = {t: all_cards[t] for t in targets}
    observed = core_ig_qs.research_tickers(cfg, conn)
    raw = provider.get_quotes(list(dict.fromkeys([*targets, *core_ig_qs.EXPOSURE_PROXIES, *observed])), use_cache=False)
    quotes = {t: q.as_dict() if hasattr(q, "as_dict") else dict(q) for t, q in raw.items()}
    for q in quotes.values():
        q["price_as_of"] = q.get("market_as_of") or q.get("price_as_of")
    revalidation = revalidate_recommendations(cfg, conn, quotes=quotes, now=now) if contribution_budget else None
    if contribution_budget:
        contribution_budget = core_budget.status(conn, now=now)
        contribution_usd = min(requested_contribution, contribution_budget['uncommitted_usd'])
    ledger = core_budget.position_view(conn, conservative=True) if core_budget.configured(conn) else {
        row["ticker"]: dict(row) for row in conn.execute("SELECT * FROM core_ig_qs_ledger")}
    # The current value-only observation supersedes old shares for comparisons,
    # but is not permission to reconstruct or import brokerage quantities.
    if core_ig_qs.settings(cfg).get("current_strategy_context") and core_strategy_context.blocked(conn, now=now):
        ledger = {}
    try:
        risk = conn.execute("SELECT created_at,regime,policy_json FROM global_market_risk_snapshots "
                            "ORDER BY id DESC LIMIT 1").fetchone()
    except sqlite3.OperationalError:
        risk = None
    risk_age = age_days(risk["created_at"], now) if risk else None
    risk_fresh = risk_age is not None and 0 <= risk_age <= 3
    from services import global_market_risk
    multiplier = float(json.loads(risk["policy_json"]).get("core_dca_multiplier", 1)) if risk_fresh else float(
        global_market_risk.unknown_policy(cfg)["policy"]["core_dca_multiplier"])
    account = account_snapshot_for(cfg, conn, quotes, ledger, now=now)
    result = allocate(cfg, cards, quotes, ledger, contribution_usd=contribution_usd,
                      account_snapshot=account, market_multiplier=multiplier, now=now,
                      legacy_cards={t: all_cards[t] for t in (core_ig_qs.settings(cfg).get("current_strategy_context") or {}).get("legacy_observation_only", []) if t in all_cards})
    from services import core_strategy_context
    result = core_strategy_context.constrain_result(conn, result, now=now)
    result["current_research_observations"] = {t: {
        "card_id": (all_cards.get(t) or {}).get("card_id"), "price": (quotes.get(t) or {}).get("price"),
        "price_as_of": (quotes.get(t) or {}).get("market_as_of"), "quote_source": (quotes.get(t) or {}).get("source"),
        "research_completeness": (all_cards.get(t) or {}).get("research_completeness"),
        "allocation_authority": False if core_strategy_context.blocked(conn) else t in targets}
        for t in observed}
    result["market_context"] = {"as_of": risk["created_at"] if risk else None,
                                "regime": risk["regime"] if risk else "UNAVAILABLE",
                                "fresh": risk_fresh,
                                "core_dca_multiplier": multiplier}
    result["broker_observation"] = core_ig_qs.observed_summary(conn, targets)
    if contribution_budget:
        result["contribution_budget"] = contribution_budget
        result["requested_contribution_usd"] = requested_contribution
        result['recommendation_revalidation'] = revalidation
    result["price_coverage"] = {t: {"available": bool(quotes.get(t, {}).get("price")),
                                    "source": quotes.get(t, {}).get("source"),
                                    "market_as_of": quotes.get(t, {}).get("market_as_of")} for t in targets}
    if persist:
        result["journal_qa_count"] = core_ig_qs.journal(conn, result)
    return result


def render_signal(row):
    price = row.get("price")
    zone = row.get("valuation_range") or {}
    amount = float(row.get("proposed_tranche_usd") or 0)
    reason = str(row.get('why_now') or '')[:220]
    if row['action'] in core_ig_qs.ADD_ACTIONS:
        reason = ('Тезис сохранен, цена в разумном модельном диапазоне; небольшой поэтапный взнос.'
                  if row['valuation_state'] == 'FAIR' else 'Тезис сохранен, есть модельный дисконт; усиленное поэтапное накопление.')
        if row['ticker'] == 'GLDM':
            reason = 'Пополнение защитной золотой доли. Ролевая оценка, не корпоративная прибыль и не точный ценовой прогноз.'
    lines = [
        f"CORE | {row['ticker']} | {row['action']}",
        f"Цена-ориентир: ${price:.2f} | {row['valuation_state']}" if price else "Цена недоступна",
        "Режим: " + ("регулярное накопление" if row.get('accumulation_mode') == 'REGULAR' else "возможность / контроль тезиса"),
        f"Основание: {reason}",
        f"Сектор: {row['sector']} | стратегически {row['sector_decision']['strategic_target_weight']:.1f}% "
        f"| желаемая доля {row['sector_decision']['dynamic_desired_weight']:.1f}%",
    ]
    if zone.get("attractive_max"):
        lines.append(f"Зона усиленного накопления: <= ${zone['attractive_max']:.2f}")
    balance = row.get("cash_flow_balance") or {}
    if balance:
        lines.append(f"Недовес к желаемой доле: {balance['shortfall_percentage_points']:.2f} п.п.; пополнение без продаж.")
    timing = row.get("entry_timing") or {}
    if timing.get("status") == "UNAVAILABLE":
        lines.append("Проверка ценового импульса неполная: технические данные недоступны; не считайте вход подтверждённым.")
    if amount:
        lines.append(f"Предлагаемая покупка: ${amount:.2f}; примерно {amount / price:.6f} акции" if price else f"Сценарий взноса: ${amount:.2f}")
    if row.get("contribution_budget"):
        budget = row["contribution_budget"]
        lines += [f"Бюджет {budget['month']}: ${budget['confirmed_remaining_usd']:.2f}",
                  f"После подтверждения: ${budget['confirmed_remaining_usd'] - amount:.2f} (комиссии не сообщены)",
                  f"ID: {row['recommendation_id']}",
                  "КУПИЛ — только после вашей самостоятельной сделки. CANCEL — отмена рекомендации."]
    lines += [f"Риск: {str(row.get('blocking_data_gaps') or 'проверены факторные ограничения; NAV брокера не подтвержден')[:150]}",
              f"Данные: {row.get('price_as_of')} | card {row.get('card_id')} | {row.get('accumulation_policy_version') or POLICY_VERSION}",
              "Покупку выполняете вручную у брокера. Система не отправляет ордер."]
    return "\n".join(lines)


def notify_changes(cfg, conn, result, *, sender=None, now=None):
    from services import core_strategy_context
    if core_strategy_context.blocked(conn):
        return {"status": core_strategy_context.block_reason(conn), "sent": 0}
    ensure_schema(conn)
    from services import core_budget
    budget_enabled = core_budget.configured(conn)
    if core_ig_qs.settings(cfg).get("state") != "ACTIVE_PILOT":
        return {"status": "RESEARCH_ONLY", "sent": 0}
    if not cfg.is_telegram_ready():
        return {"status": "NOT_CONFIGURED", "sent": 0}
    if sender is None:
        from services import core_telegram
        core_telegram.flush_invalidations(cfg, conn, now=now)
    default_sender = sender is None
    if default_sender:
        from services import digest as telegram
        sender = lambda message: telegram.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, message)
    sent = 0
    for row in result.get("decisions") or []:
        row = dict(row)
        previous = conn.execute("SELECT * FROM core_intelligence_notifications WHERE ticker=? AND status='SENT' "
                                "ORDER BY delivered_at DESC LIMIT 1", (row["ticker"],)).fetchone()
        previous_rec = conn.execute('SELECT status,expires_at FROM core_budget_recommendations WHERE id=?',
                                    (previous['delivery_id'][:16],)).fetchone() if previous and budget_enabled else None
        previous_active = bool(previous_rec and previous_rec['status'] == 'PENDING' and previous_rec['expires_at'] > stamp(now))
        replacement_required = bool(previous_rec and previous_rec['status'] in {'REVOKED', 'EXPIRED'})
        if row["action"] not in core_ig_qs.ADD_ACTIONS | {"THESIS REVIEW", "PAUSE BUYING"}:
            if budget_enabled:
                core_budget.cancel_ticker(conn, row["ticker"])
            write(conn, lambda c: c.execute(
                "UPDATE core_intelligence_notifications SET status='CANCELLED_STALE' "
                "WHERE ticker=? AND status IN ('PENDING','RETRY')", (row["ticker"],)))
            if not previous or not any(action in previous["message"] for action in core_ig_qs.ADD_ACTIONS):
                continue
            row["action"] = "PAUSE BUYING"
            row["proposed_tranche_usd"] = 0
        if row["action"] in core_ig_qs.ADD_ACTIONS and not row.get("proposed_tranche_usd"):
            continue
        signature = digest([POLICY_VERSION, row.get("accumulation_policy_version"), row["ticker"], row["action"], row["valuation_state"],
                            row.get("material_fingerprint"), row.get('valuation_fingerprint'),
                            round(float(row.get('proposed_tranche_usd') or 0) / 10), row["sector_decision"]["tier"]])
        if previous and previous["state_signature"] == signature and (not budget_enabled or not replacement_required or row['action'] not in core_ig_qs.ADD_ACTIONS):
            continue
        if previous and (age_days(previous["delivered_at"], now) or 0) * 24 < float(settings(cfg).get("alert_cooldown_hours", 48)):
            if row["action"] in core_ig_qs.ADD_ACTIONS and not replacement_required:
                continue
        delivery_id = digest([row["ticker"], signature, previous["delivery_id"] if previous else "FIRST"])
        if budget_enabled and row["action"] in core_ig_qs.ADD_ACTIONS:
            recommendation_id = delivery_id[:16]
            core_budget.cancel_ticker(conn, row["ticker"], except_id=recommendation_id)
            if not core_budget.reserve(conn, recommendation_id, row, now=now):
                continue
            row["recommendation_id"] = recommendation_id
            row["contribution_budget"] = core_budget.status(conn, now=now)
        message = render_signal(row)
        write(conn, lambda c: c.execute(
            "UPDATE core_intelligence_notifications SET status='CANCELLED_STALE' WHERE ticker=? "
            "AND state_signature<>? AND status IN ('PENDING','RETRY')", (row["ticker"], signature)))
        write(conn, lambda c: c.execute(
            "INSERT OR IGNORE INTO core_intelligence_notifications(delivery_id,ticker,created_at,state_signature,status,message) VALUES(?,?,?,?,?,?)",
            (delivery_id, row["ticker"], stamp(now), signature, "PENDING", message)))
    pending = conn.execute("SELECT * FROM core_intelligence_notifications WHERE status IN ('PENDING','RETRY') "
                           "AND attempts<3 ORDER BY created_at LIMIT 5").fetchall()
    for row in pending:
        if budget_enabled and not row["ticker"].startswith("__"):
            rec = conn.execute("SELECT status,expires_at FROM core_budget_recommendations WHERE id=?",
                               (row["delivery_id"][:16],)).fetchone()
            if rec and (rec["status"] != "PENDING" or rec["expires_at"] <= stamp(now)):
                write(conn, lambda c: c.execute("UPDATE core_intelligence_notifications SET status='CANCELLED_STALE' WHERE delivery_id=?", (row["delivery_id"],)))
                continue
        previous_attempt = age_days(row["last_attempt_at"], now)
        if previous_attempt is not None and previous_attempt * 1440 < 5 * 2 ** row["attempts"]:
            continue
        # Claim before network I/O; ambiguous crash after send is not automatically resent.
        claimed = write(conn, lambda c: c.execute(
            "UPDATE core_intelligence_notifications SET status='SENDING',attempts=attempts+1,last_attempt_at=? "
            "WHERE delivery_id=? AND status IN ('PENDING','RETRY')",
            (stamp(now), row["delivery_id"])).rowcount)
        if not claimed:
            continue
        error = None
        ambiguous = False
        try:
            if default_sender and budget_enabled:
                from services import core_telegram
                related = conn.execute("SELECT id FROM core_budget_recommendations WHERE id=?", (row["delivery_id"][:16],)).fetchone()
                ok = core_telegram.send(cfg, conn, row["message"], related[0] if related else None)
            else:
                ok = bool(sender(row["message"]))
        except Exception as exc:
            ok, error = False, type(exc).__name__
            from services.core_telegram import AmbiguousDelivery
            ambiguous = isinstance(exc, AmbiguousDelivery)
        write(conn, lambda c: c.execute(
            "UPDATE core_intelligence_notifications SET status=?,delivered_at=?,error=? WHERE delivery_id=?",
            ("SENT" if ok else "SENDING" if ambiguous else "RETRY", stamp(now) if ok else None, error or (None if ok else "SEND_FAILED"),
             row["delivery_id"])))
        sent += int(ok)
    return {"status": "OK", "sent": sent,
            "ambiguous_sends": conn.execute("SELECT COUNT(*) FROM core_intelligence_notifications WHERE status='SENDING'").fetchone()[0]}


def queue_summary(conn, result, *, weekly=False, now=None):
    current = now or datetime.now(timezone.utc)
    period = f"{current.isocalendar().year}-W{current.isocalendar().week}" if weekly else current.date().isoformat()
    name = "__WEEKLY__" if weekly else "__DAILY__"
    delivery_id = digest([POLICY_VERSION, name, period])
    decisions = result.get("decisions") or []
    good = [r for r in decisions if r.get("proposed_tranche_usd")]
    missing = sum(bool(r.get("blocking_data_gaps")) for r in decisions)
    expensive = sum(r["valuation_state"] == "EXPENSIVE" for r in decisions)
    title = "CORE WEEKLY SUMMARY" if weekly else "CORE DAILY STATUS"
    lines = [f"{title} | {period} | {POLICY_VERSION}",
             f"Reviewed {len(decisions)} approved assets | accumulation {len(good)}",
             f"Expensive {expensive} | critical research/risk gaps {missing}",
             f"Unallocated contribution scenario: ${float(result.get('unallocated_usd') or 0):.2f}"]
    lines += [f"{r['ticker']}: {r['action']}; {r['why_now'][:100]}" for r in sorted(
        good, key=lambda r: -r["opportunity_score"])[:3]]
    if not good:
        lines.append("No eligible additions; valuation, thesis and data reasons retained in the investment cards.")
    lines += ["Cash/NAV not verified. Manual execution only; no order is recorded."]
    if result.get("current_core_strategy_context"):
        from services import core_strategy_context
        lines = [core_strategy_context.render_notice(result["current_core_strategy_context"])]
        delivery_id = digest([POLICY_VERSION, name, period, result.get("core_strategy_context_sha256")])
    write(conn, lambda c: c.execute(
        "INSERT OR IGNORE INTO core_intelligence_notifications(delivery_id,ticker,created_at,state_signature,status,message) VALUES(?,?,?,?,?,?)",
        (delivery_id, name, stamp(current), delivery_id, "PENDING", "\n".join(lines))))


def stress_diagnostics(weights, cards):
    shocks = {
        "AI_INFRASTRUCTURE_CORRECTION": {"ai_compute_semiconductors": -.35, "physical_ai_power": -.2},
        "POWER_DISLOCATION": {"physical_ai_power": -.3},
        "TAIWAN_SHOCK": {"taiwan": -.5, "ai_compute_semiconductors": -.1},
        "EQUITY_BEAR": {"broad_equity_beta": -.25},
        "RISING_REAL_YIELDS": {"physical_ai_power": -.15, "gold": -.2},
        "CREDIT_STRESS": {"private_markets": -.3, "broad_equity_beta": -.1},
        "FUTURES_WHIPSAW": {"managed_futures": -.15},
        "HEALTHCARE_ROTATION": {"healthcare": .1, "ai_compute_semiconductors": -.15},
    }
    results = {}
    for name, scenario in shocks.items():
        impact = 0
        for ticker, weight in weights.items():
            profile = cards[ticker]["factor_profile"]
            loadings = dict(profile.get("upper") or {})
            loadings["broad_equity_beta"] = profile.get("broad_equity_beta", 1 if ticker not in {"SGOV", "GLDM", "DBMF"} else 0)
            loadings["gold"] = 1 if ticker == "GLDM" else 0
            loadings["private_markets"] = 1 if ticker == "KKR" else 0
            impact += weight * max(-1, min(1, sum(loadings.get(f, 0) * shock for f, shock in scenario.items())))
        results[name] = round(impact, 4)
    return {"definition": "Explicit factor-loading stress diagnostic, not a price forecast or realized performance",
            "assumptions": shocks, "portfolio_impact_percentage_points": results}


def acquire_lease(conn, key, *, now=None):
    ensure_schema(conn)
    owner = uuid4().hex
    current = now or datetime.now(timezone.utc)
    def claim(c):
        existing = c.execute("SELECT * FROM core_intelligence_leases WHERE lease_key=?", (key,)).fetchone()
        if existing and existing["expires_at"] > stamp(current):
            return None
        c.execute("INSERT INTO core_intelligence_leases VALUES(?,?,?) ON CONFLICT(lease_key) "
                  "DO UPDATE SET owner=excluded.owner,expires_at=excluded.expires_at",
                  (key, owner, stamp(current + timedelta(minutes=30))))
        return owner
    return write(conn, claim)


def release_lease(conn, key, owner):
    write(conn, lambda c: c.execute("DELETE FROM core_intelligence_leases WHERE lease_key=? AND owner=?", (key, owner)))


def _receipt(conn, run_id, status, details, *, now=None):
    write(conn, lambda c: c.execute(
        "UPDATE core_intelligence_runs SET finished_at=?,status=?,details_json=? WHERE id=? AND status='RUNNING'",
        (stamp(now), status, json.dumps(details, default=str), run_id)))


def run_job(cfg, job_name, *, research=False, full_refresh=False, send=False,
            contribution_usd=None, provider=None, no_agents=False, refresh_data=None):
    from services import core_ig_qs_research
    from services.agent_runner import AgentRunner
    from services.prices import PriceProvider
    conn = db.connect(cfg.db_path)
    cfg = core_ig_qs.current_config(cfg, conn)
    ensure_schema(conn)
    core_ig_qs.ensure_schema(conn)
    owner = acquire_lease(conn, "CORE_INTELLIGENCE")
    if not owner:
        write(conn, lambda c: c.execute(
            "INSERT INTO core_intelligence_runs(job_name,started_at,finished_at,status,policy_version,details_json) VALUES(?,?,?,'SKIPPED_VALID_REASON',?,?)",
            (job_name, stamp(), stamp(), POLICY_VERSION, json.dumps({"reason": "active CORE lease"}))))
        conn.close()
        return {"status": "SKIPPED_ACTIVE_CORE_LEASE", "job_name": job_name}
    run_id = write(conn, lambda c: c.execute(
        "INSERT INTO core_intelligence_runs(job_name,started_at,status,policy_version,details_json) VALUES(?,?,'RUNNING',?,'{}')",
        (job_name, stamp(), POLICY_VERSION)).lastrowid)
    details = {"agent_results": {}, "automatic_trades": 0}
    try:
        # A expired lease and its receipt remain evidence of the interruption.
        write(conn, lambda c: c.execute(
            "UPDATE core_intelligence_runs SET status='INTERRUPTED',finished_at=? WHERE status='RUNNING' "
            "AND id<>? AND started_at<?", (stamp(), run_id, stamp(datetime.now(timezone.utc) - timedelta(minutes=30)))))
        if refresh_data is True or (refresh_data is None and job_name in {
                "core_ig_qs_intraday", "core_ig_qs_shadow", "core_intelligence_weekly"}):
            from services import core_data_freshness
            details["data_watch"] = core_data_freshness.refresh(cfg, conn)
        cards = latest_cards(conn)
        records = stored_records(conn, cards)
        source_result = None
        if research:
            from services import core_strategy_context
            targets = core_ig_qs.research_tickers(cfg, conn)
            due = [t for t in targets if t not in cards or
                   (age_days(cards[t].get("last_valuation_refresh"))
                    if age_days(cards[t].get("last_valuation_refresh")) is not None else 999) >=
                   float(settings(cfg).get("valuation_max_age_days", 120))]
            refresh = targets if full_refresh else due[:int(core_ig_qs.settings(cfg).get("daily_agent_research_slots", 6))]
            checks = {r["ticker"]: dict(r) for r in conn.execute("SELECT * FROM core_source_checks")}
            pending = [t for t in targets if records.get(t, {}).get("unreviewed_publications")
                       and (records[t]["unreviewed_publications"] !=
                            (cards.get(t, {}).get("research_record") or {}).get("unreviewed_publications")
                            or (age_days((checks.get(t) or {}).get("checked_at")) or 0) >= 1)]
            for ticker in pending[:3]:
                if ticker not in refresh:
                    refresh.append(ticker)
            for ticker in source_refresh_queue(cfg, cards, checks):
                if ticker in targets and ticker not in refresh:
                    refresh.append(ticker)
            recent = [json.loads(r[0]) for r in conn.execute(
                "SELECT decision_json FROM core_ig_qs_journal ORDER BY id DESC LIMIT 22")]
            for decision in recent:
                ticker = decision["ticker"]
                if ("qualitative_valuation_material_price_deviation" in decision.get("blocking_data_gaps", [])
                        and ticker in cards and ticker in targets):
                    records[ticker]["valuation_review_generation"] = cards[ticker]["card_id"]
                    if ticker not in refresh:
                        refresh.append(ticker)
            if refresh:
                def progress(ticker, item):
                    details["last_source_progress"] = {
                        "ticker": ticker, "at": stamp(), "open_gaps": item.get("open_gaps"),
                        "company_facts_status": item.get("company_facts_status")}
                    write(conn, lambda c: c.execute(
                        "UPDATE core_intelligence_runs SET details_json=? WHERE id=? AND status='RUNNING'",
                        (json.dumps(details, default=str), run_id)))
                source_result = core_ig_qs_research.collect(
                    cfg, conn, refresh, refresh_sec=True, include_news=False,
                    sec_refresh_limit=min(len(refresh), 12), progress_callback=progress,
                    deadline_seconds=480)
                records = merge_source_refresh(records, source_result)
                for ticker, record in source_result["records"].items():
                    write(conn, lambda c, t=ticker, r=record: c.execute(
                        "INSERT INTO core_source_checks VALUES(?,?,?,?) ON CONFLICT(ticker) DO UPDATE SET "
                        "checked_at=excluded.checked_at,status=excluded.status,material_fingerprint=excluded.material_fingerprint",
                        (t, stamp(), r.get("research_completion_status", "PARTIAL"), material_fingerprint(r))))
        records = {t: attach_material_evidence(conn, t, records.get(t) or {})
                   for t in dict.fromkeys([*core_ig_qs.validate(cfg), *core_ig_qs.research_tickers(cfg, conn)])}
        sync_cards(cfg, conn, records)
        provider = provider or PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        if research and not no_agents:
            due = core_ig_qs_research.next_daily_equities(
                cfg, conn, records, limit=int(core_ig_qs.settings(cfg).get("daily_agent_research_slots", 6)))
            for ticker in due:
                quote = provider.get_quote(ticker, use_cache=True)
                try:
                    result = core_ig_qs_research.assess_for_accumulation(
                        cfg, conn, ticker, records[ticker],
                        quote.as_dict() if hasattr(quote, "as_dict") else dict(quote),
                        runner=AgentRunner(cfg, conn, job_name=job_name))
                    details["agent_results"][ticker] = result
                except Exception as exc:
                    conn.rollback()
                    details["agent_results"][ticker] = {"status": "ERROR", "error": type(exc).__name__}
        records = {t: attach_material_evidence(conn, t, records[t]) for t in records}
        amount = (float(core_ig_qs.monthly_budget_status(cfg, conn)["remaining_usd"])
                  if contribution_usd is None else float(contribution_usd))
        result = daily_cycle(cfg, conn, provider, contribution_usd=amount, records=records)
        if source_result:
            details["source_coverage"] = source_result["coverage"]
            details["source_errors"] = source_result["source_errors"]
        details["price_coverage"] = result["price_coverage"]
        details["current_research_observations"] = result.get("current_research_observations") or {}
        details["data_freshness"] = {t: r.get("data_freshness") for t, r in records.items()}
        details["card_count"] = len(latest_cards(conn))
        details["journal_qa_count"] = result["journal_qa_count"]
        details["accumulation_candidates"] = [r["ticker"] for r in result["decisions"] if r["proposed_tranche_usd"]]
        details["research_invocations"] = sum(int(r.get("calls") or 0) for r in details["agent_results"].values())
        if send:
            from services import core_budget
            if core_budget.configured(conn):
                core_budget.queue_month_end_notice(conn)
            if job_name.endswith("weekly") or details["accumulation_candidates"]:
                queue_summary(conn, result, weekly=job_name.endswith("weekly"))
            details["telegram"] = notify_changes(cfg, conn, result)
        statuses = {str(r.get("status")) for r in details["agent_results"].values()}
        details["source_stage_status"] = "PARTIAL" if details.get("source_errors") else "COMPLETE" if source_result else "CACHED"
        failed = bool(details.get("source_errors")) or (details.get("data_watch") or {}).get("status") == "PARTIAL" or any(
            s not in {"READY", "WATCH", "BLOCKED", "CACHED_UNCHANGED"} for s in statuses)
        status = "PARTIAL" if failed else "SUCCESS_WITH_CHANGES" if details["accumulation_candidates"] else "SUCCESS_NO_CHANGE"
        _receipt(conn, run_id, status, details)
        db.upsert_scheduler_job_health(conn, job_name, {
            "last_started_at": conn.execute("SELECT started_at FROM core_intelligence_runs WHERE id=?", (run_id,)).fetchone()[0],
            **({"last_success_at": stamp()} if not failed else {"last_failure_at": stamp(), "last_error": "partial research failure"}),
            "tickers_scanned": len(result["decisions"]), "agent_calls": details["research_invocations"],
            "telegram_sends": (details.get("telegram") or {}).get("sent", 0),
            "metadata": {"core_intelligence_run_id": run_id, "status": status, "details": details},
        })
        return {"status": status, "run_id": run_id, "result": result, "details": details}
    except Exception as exc:
        conn.rollback()
        failure = {**details, "error_type": type(exc).__name__, "error": str(exc)[:400]}
        try:
            _receipt(conn, run_id, "ERROR", failure)
        except Exception:
            fallback = Path(cfg.root) / "logs/core_intelligence_failed_receipts.jsonl"
            with fallback.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"run_id": run_id, "job_name": job_name,
                                         "finished_at": stamp(), "details": failure}) + "\n")
        return {"status": "ERROR", "run_id": run_id, "details": failure}
    finally:
        try:
            if conn.in_transaction:
                conn.rollback()
            release_lease(conn, "CORE_INTELLIGENCE", owner)
        finally:
            conn.close()


def operational_observation(conn, *, now=None):
    """Count only elapsed, receipt-backed exchange days after this release."""
    from zoneinfo import ZoneInfo
    import exchange_calendars as xcals
    current = now or datetime.now(timezone.utc)
    baseline = conn.execute("SELECT started_at FROM core_intelligence_runs WHERE job_name='core_release_qualification' ORDER BY id DESC LIMIT 1").fetchone()
    if not baseline:
        return {'status': 'NO_RELEASE_BASELINE', 'qualified_days': 0, 'target_days': 5}
    start = datetime.fromisoformat(baseline['started_at'])
    zone = ZoneInfo('America/New_York')
    calendar = xcals.get_calendar('XNYS')
    receipts = [dict(r) for r in conn.execute("SELECT job_name,started_at,status FROM core_intelligence_runs WHERE started_at>=?", (stamp(start),))]
    days = []
    day = start.astimezone(zone).date()
    while day <= current.astimezone(zone).date() and len(days) < 20:
        # Only full sessions whose first expected workflow followed deployment count.
        morning = datetime.combine(day, datetime.min.time(), zone).replace(hour=11)
        completed = morning.replace(hour=17, minute=30)
        if calendar.is_session(day) and morning >= start and completed <= current:
            jobs = {'core_ig_qs_intraday': 11, 'core_ig_qs_shadow': 16}
            if day.weekday() == 4:
                jobs['core_intelligence_weekly'] = 16
            results = {}
            for job in jobs:
                observed = [r for r in receipts if r['job_name'] == job and datetime.fromisoformat(r['started_at']).astimezone(zone).date() == day]
                results[job] = {'receipts': len(observed), 'success': any(r['status'] in {'SUCCESS_WITH_CHANGES','SUCCESS_NO_CHANGE'} for r in observed),
                                'statuses': [r['status'] for r in observed]}
            days.append({'date': day.isoformat(), 'jobs': results,
                         'qualified': all(r['success'] for r in results.values())})
        day += timedelta(days=1)
    qualified = sum(d['qualified'] for d in days)
    return {'status': 'OBSERVED' if qualified >= 5 and all(d['qualified'] for d in days) else 'OBSERVATION_PENDING',
            'since': stamp(start), 'elapsed_completed_sessions': len(days), 'qualified_days': qualified,
            'target_days': 5, 'days': days, 'host_logout_qualified': False,
            'limitations': 'Receipts prove workflows, not uninterrupted uptime or logout operation'}


def status(cfg, conn):
    cfg = core_ig_qs.current_config(cfg, conn)
    cards = latest_cards(conn)
    receipts = [dict(row) for row in conn.execute(
        "SELECT id,job_name,started_at,finished_at,status FROM core_intelligence_runs ORDER BY id DESC LIMIT 8")]
    from services import agent_storage, runtime_identity
    runtime = runtime_identity.latest(conn, "scheduler")
    heartbeat_age = age_days((runtime or {}).get("heartbeat_at"))
    scheduler_fresh = bool(runtime and runtime.get("status") == "RUNNING"
                           and heartbeat_age is not None and 0 <= heartbeat_age * 1440 <= 15)
    last_natural = conn.execute(
        "SELECT id,job_name,started_at,finished_at,status FROM core_intelligence_runs "
        "WHERE job_name IN ('core_ig_qs_intraday','core_ig_qs_shadow','core_intelligence_weekly') ORDER BY id DESC LIMIT 1").fetchone()
    pending_notifications = conn.execute(
        "SELECT status,COUNT(*) AS count FROM core_intelligence_notifications GROUP BY status").fetchall()
    from services import core_budget
    latest_decisions = {}
    for row in conn.execute(
            "SELECT ticker,decision_json FROM core_ig_qs_journal WHERE id IN ("
            "SELECT MAX(id) FROM core_ig_qs_journal WHERE strategy_id=? GROUP BY ticker)",
            (core_ig_qs.STRATEGY_ID,)):
        latest_decisions[row["ticker"]] = json.loads(row["decision_json"])
    universe = []
    from services import core_data_freshness
    legacy_targets = core_ig_qs.settings(cfg).get("legacy_targets") or core_ig_qs.validate(cfg)
    display_targets = {**core_ig_qs.validate(cfg), **{t: core_ig_qs.research_definition(cfg, t)
                       for t in core_ig_qs.research_tickers(cfg, conn)}}
    for ticker, target in display_targets.items():
        card = cards.get(ticker) or {}
        decision = latest_decisions.get(ticker) or {}
        current_decision = bool(card and decision.get("card_id") == card.get("card_id")
                                and decision.get("policy_version") == POLICY_VERSION)
        universe.append({k: card.get(k) for k in (
            "sector", "confidence", "financial_status", "critical_gaps", "last_valuation_refresh", "next_review_trigger")}
            | {"ticker": ticker, "strategic_target_weight": float(target["target"]) if target["target"] is not None else None,
               "monitored": True, "card_present": bool(card),
               "data_freshness": core_data_freshness.attach(
                   conn, ticker, card.get("research_record") or {}).get("data_freshness"),
               "thesis": (card.get("thesis") or {}).get("state"),
               "valuation": (card.get("valuation") or {}).get("status"),
               "gap_classification": classify_gaps(card),
               "current_decision_available": current_decision,
               "latest_action": decision.get("action") if current_decision else None,
               "proposed_tranche_usd": decision.get("proposed_tranche_usd") if current_decision else None,
               "decision_explanation": explain_decision(decision) if current_decision else {
                   "categories": ["DECISION_REFRESH_REQUIRED" if card else "CARD_MISSING"],
                   "reason": "No current matching card/decision; no purchase inferred"}})
    cash = core_budget.cash_snapshot(conn)
    result = {"status": "OK", "contribution_budget": core_budget.status(conn) if core_budget.configured(conn) else None,
            "implementation_revision": "CORE-HANDOVER-v1.0.1", "operating_state": "DEGRADED" if not scheduler_fresh or not last_natural or
            last_natural["status"] not in {"SUCCESS_NO_CHANGE", "SUCCESS_WITH_CHANGES"} else "RUNNING",
            "enabled": enabled(cfg), "policy_version": POLICY_VERSION, "prompt_version": PROMPT_VERSION,
            "accumulation_policy_version": ACCUMULATION_POLICY_VERSION,
            "cards": len(cards), "receipts": receipts,
            "natural_observation": operational_observation(conn),
            "scheduler": {"pid": (runtime or {}).get("pid"), "heartbeat_at": (runtime or {}).get("heartbeat_at"),
                          "fresh": scheduler_fresh},
            "last_natural_cycle": dict(last_natural) if last_natural else None,
            "notifications": [dict(r) for r in pending_notifications],
            "cost_usd": {"daily_shared": agent_storage.daily_usage_total(conn),
                         "monthly_shared": agent_storage.monthly_usage_total(conn)},
            "universe": universe, "monitored_assets": len(universe),
            "source_refresh_queue": source_refresh_queue(cfg, cards, {
                r["ticker"]: dict(r) for r in conn.execute("SELECT * FROM core_source_checks")}),
            "automatic_trades": 0,
            "account_cash": cash if cash else "UNVERIFIED"}
    from services import core_strategy_context
    context = core_strategy_context.current(conn)
    if context:
        observed = context.get("observed_tickers_from_user_photos") or []
        known = context.get("confirmed_instrument_weights_pct") or {}
        previous = {row["ticker"]: row for row in universe}
        result["legacy_compatibility_universe"] = [row for row in universe if row["ticker"] in legacy_targets]
        result["universe"] = [
            {**previous[t], "strategic_target_weight": known.get(t)} if t in previous else
            {"ticker": t, "strategic_target_weight": known.get(t), "monitored": "OBSERVATION_ONLY",
             "card_present": False, "current_decision_available": False, "latest_action": None,
             "proposed_tranche_usd": 0, "critical_gaps": ["canonical_adapter_or_card_not_migrated"],
             "decision_explanation": {"categories": ["CARD_MISSING"],
                                      "reason": "Observed holding is not a migrated canonical research card"}}
            for t in observed]
        result.update({"current_core_strategy_context": context,
                       "current_user_value_observation": core_strategy_context.observation(conn),
                       "allocation_status": core_strategy_context.block_reason(conn),
                       "operating_state": "DEGRADED" if core_strategy_context.blocked(conn) else result["operating_state"],
                       "account_reconciliation": {k: v for k, v in core_strategy_context.account_status(conn).items() if k != "positions"},
                       "full_target_universe_reconciled": core_strategy_context.weights_complete(context),
                       "universe_basis": "USER_OBSERVED_NOT_COMPLETE_APPROVED_UNIVERSE",
                       "monitored_assets": len(observed), "historical_cards": len(cards),
                       "cards": sum(bool(row.get("card_present")) for row in result["universe"]),
                       "source_refresh_queue": core_strategy_context.research_universe(
                           conn, result["source_refresh_queue"])})
    return result


def main():
    from app.config import Config
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--research", action="store_true")
    parser.add_argument("--full-refresh", action="store_true")
    parser.add_argument("--no-agents", action="store_true")
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--contribution", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = Config()
    if args.status:
        conn = db.connect(cfg.db_path)
        try:
            output = status(cfg, conn)
        finally:
            conn.close()
    else:
        output = run_job(cfg, "core_intelligence_manual", research=args.research,
                         full_refresh=args.full_refresh, send=args.send,
                         no_agents=args.no_agents, contribution_usd=args.contribution)
    serialized = json.dumps(output, ensure_ascii=False, indent=2, default=str)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
        print(json.dumps({"status": output["status"], "output": str(args.output), "run_id": output.get("run_id")}))
    else:
        print(serialized)


if __name__ == "__main__":
    main()
