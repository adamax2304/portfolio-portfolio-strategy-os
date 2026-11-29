"""Prospective, data-only EBD capacity comparisons.

The shadow snapshot records the common ranked source pool before production
truncation. It never fetches data, runs an agent, or changes a decision.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any


VERSION = "EBD-FUNNEL-ABC-v1"
EXPANDED = {"source_slots": 90, "research_slots": 20,
            "semantic_slots": 20, "web_slots": 12}
ELIGIBILITY_FIRST = {"eligible_slots": 60, "research_slots": 20,
                     "semantic_slots": 20, "web_slots": 8}


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str,
    ).encode("utf-8")).hexdigest()


def routing_codes(row: dict[str, Any], *, web_capacity_blocked: bool = False
                  ) -> list[str]:
    """Classify why work stopped without converting missing work into rejection."""
    reason = str(row.get("reason") or "")
    semantic = str(row.get("semantic_status") or (
        row.get("analyst_review") or {}).get("semantic_status") or "")
    pack = row.get("candidate_pack") or {}
    deterministic = pack.get("deterministic") or {}
    codes: list[str] = []
    if reason == "market-cap unverified":
        codes.append("DATA_UNAVAILABLE")
    elif reason in {"market-cap band", "fund/non-operating security",
                    "v1 supports NYSE/Nasdaq operating companies", "liquidity floor"}:
        codes.append("STRATEGY_REJECT")
    if semantic == "NOT_ESCALATED_BUDGET":
        codes.append("CAPACITY_SEMANTIC_LIMIT")
    elif semantic == "RUNTIME_BUDGET_EXHAUSTED":
        codes.append("CAPACITY_RUNTIME_LIMIT")
    elif semantic in {"AGENT_PROVIDER_DEGRADED", "DISCOVERY_UNRESOLVED",
                      "BUSINESS_REVIEW_UNRESOLVED"}:
        codes.append("RESEARCH_INCOMPLETE")
    if web_capacity_blocked:
        codes.append("CAPACITY_WEB_LIMIT")
    if deterministic.get("anti_shitco", {}).get("hard_block") or (
            "ANTI_SHITCO_OR_FINANCING_BLOCK" in
            (deterministic.get("hard_blockers") or [])):
        codes.append("HARD_RISK_REJECT")
    if (row.get("decision") == "WATCH" and
            (pack.get("research_completeness") or {}).get("gap_audit") and
            not web_capacity_blocked):
        codes.append("RESEARCH_INCOMPLETE")
    return list(dict.fromkeys(codes))


def snapshot(*, as_of: str, roster: list[dict[str, Any]],
             processed: list[dict[str, Any]], control: dict[str, int],
             web_blocked_tickers: set[str] | None = None,
             source_pool_complete: bool = False,
             observed_at: str | None = None) -> dict[str, Any]:
    """Freeze what each capacity arm could see from the same source ranking.

    Expanded-only rows remain UNPROCESSED: no eligibility or investment result
    is inferred from an absent quote or absent research.
    """
    blocked = web_blocked_tickers or set()
    try:
        observation_delay = (datetime.fromisoformat(observed_at) -
                             datetime.fromisoformat(as_of)).total_seconds() if observed_at else None
    except (TypeError, ValueError):
        observation_delay = None
    seen: set[str] = set()
    ranked = []
    for source in roster:
        ticker = str(source.get("ticker") or "").upper()
        if not ticker or ticker in seen:
            continue
        seen.add(ticker)
        prefilter = next((trigger.get("metadata") or {}
                          for trigger in source.get("triggers") or []
                          if trigger.get("type") == "NIGHTLY_UNIVERSE_PREFILTER"), {})
        evidence_ids = sorted({str(value) for value in
                               (source.get("source_evidence_ids") or []) if value})
        ranked.append({"ticker": ticker, "rank": len(ranked) + 1,
                       "issuer_id": source.get("issuer_id"),
                       "canonical_id": source.get("canonical_id"),
                       "exchange": source.get("exchange"),
                       "security_type": source.get("security_type"),
                       "priority": source.get("priority"),
                       "fresh_evidence_count": prefilter.get("fresh_evidence_count"),
                       "fresh_source_count": prefilter.get("fresh_source_count"),
                       "latest_source": prefilter.get("latest_source"),
                       "source_evidence_ids": evidence_ids,
                       "source_evidence_count": source.get("source_evidence_count", len(evidence_ids)),
                       "source_evidence_fingerprint": source.get(
                           "source_evidence_fingerprint") or _fingerprint(evidence_ids),
                       "trigger_types": sorted({str(trigger.get("type") or "")
                                                for trigger in source.get("triggers") or []
                                                if trigger.get("type")})})
    by_ticker = {str(row.get("ticker") or "").upper(): row for row in processed}
    arms = {"CONTROL": control, "EXPANDED": EXPANDED}
    variants = {}
    for name, limits in arms.items():
        source_slots = max(int(limits["source_slots"]), 0)
        included = ranked[:source_slots]
        observed = [row for item in included if (row := by_ticker.get(item["ticker"]))]
        variants[name] = {
            "limits": dict(limits),
            "source_count": len(included),
            "observed_eligibility_pass": sum(
                str(row.get("semantic_status") or "") != "INELIGIBLE"
                for row in observed),
            "observed_eligibility_fail": sum(
                str(row.get("semantic_status") or "") == "INELIGIBLE"
                for row in observed),
            "unprocessed_due_to_capacity": sum(
                item["ticker"] not in by_ticker for item in included),
            "expanded_eligibility_unknown": sum(
                item["ticker"] not in by_ticker for item in included),
            "research_completed": sum(
                str(row.get("semantic_status") or
                    (row.get("analyst_review") or {}).get("semantic_status") or "")
                == "COMPLETE" for row in observed),
        }
    decisions = []
    for item in ranked:
        ticker = item["ticker"]
        row = by_ticker.get(ticker)
        if row:
            pack = row.get("candidate_pack") or {}
            quote = pack.get("quote") or {}
            universe = pack.get("universe") or {}
            cap = universe.get("market_cap") or quote.get("market_cap")
            decisions.append({**item, "decision": row.get("decision"),
                              "eligibility": (pack.get("eligibility") or {}).get("reason"),
                              "market_cap": cap,
                              "market_cap_state": "OBSERVED" if cap is not None else "UNAVAILABLE",
                              "quote_source": quote.get("source"),
                              "metadata_source": quote.get("metadata_source"),
                              "metadata_as_of": quote.get("metadata_as_of"),
                              "quote_market_as_of": quote.get("market_as_of"),
                              "semantic_status": row.get("semantic_status") or
                                                 (row.get("analyst_review") or {}).get("semantic_status"),
                              "business_change_confirmed":
                                  (row.get("discovery_review") or {}).get("business_change") == "YES",
                              "theme_validated": bool(
                                  (row.get("theme_review") or {}).get("primary_theme_id")
                                  and not (row.get("theme_review") or {}).get("fallback")),
                              "web_status": (pack.get("web_research") or {}).get("status"),
                              "business_discovery_score": row.get("business_discovery_score"),
                              "evidence_quality_score": row.get("evidence_quality_score"),
                              "research_gaps": (pack.get("research_completeness") or {}).get("gap_audit") or [],
                              "codes": routing_codes(
                                  row, web_capacity_blocked=ticker in blocked)})
        else:
            code = ("CAPACITY_RESEARCH_LIMIT"
                    if item["rank"] <= int(control["source_slots"])
                    else "CAPACITY_SHORTLIST_LIMIT")
            decisions.append({**item, "decision": None, "eligibility": None,
                              "market_cap": None,
                              "market_cap_state": "NOT_FETCHED",
                              "codes": [code]})
    variants["ELIGIBILITY_FIRST"] = {
        "limits": dict(ELIGIBILITY_FIRST), "source_count": len(ranked),
        "status": "PENDING_MARKET_CAP_RESOLUTION",
        "research_completed": 0,
    }
    return {"version": VERSION, "as_of": as_of,
            "observed_at": observed_at,
            "observation_delay_seconds": observation_delay,
            "prospective_clock_verified": bool(observation_delay is not None
                                               and -5 <= observation_delay <= 1800),
            "ranked_source_fingerprint": _fingerprint(ranked),
            "ranked_source_count": len(ranked),
            "source_pool_complete": source_pool_complete,
            "variants": variants, "ranked_sources": decisions,
            "note": "Expanded arm is routing-only until extra quote and research snapshots exist."}
