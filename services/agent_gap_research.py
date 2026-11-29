"""Offer a bounded evidence-only web lookup to any ticker-scoped agent."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
from typing import Any

from services import db, web_research_gateway


_MODES = {"core": "CORE_AUTO", "core_ig_qs": "CORE_AUTO",
          "opportunity": "OPPORTUNITY_AUTO", "emerging": "EMERGING_DISCOVERY",
          "emerging_discovery": "EMERGING_DISCOVERY",
          "portfolio_guardian": "PORTFOLIO_GUARDIAN"}
_GAPS = {"DOCUMENT_MISS", "EXTRACTION_MISS", "PROVIDER_NO_COVERAGE",
         "PROVIDER_UNAVAILABLE", "WEB_RESEARCH_REQUIRED"}
_SEARCHABLE_OPEN_GAPS = {
    "debt_reconciliation", "current_quarter_cash_flow_and_net_income",
    "current_tifrs_ntd_and_usd_adr_bridge_required", "normalized_eps",
    "mid_cycle_eps", "distributable_earnings_per_share", "affo_per_share",
    "financing_obligations", "organic_growth", "management_guidance",
}


def _current_context(payload: dict[str, Any]) -> bool:
    if payload.get("point_in_time") or payload.get("historical_replay"):
        return False
    as_of = payload.get("as_of")
    if not as_of:
        return True
    try:
        timestamp = datetime.fromisoformat(str(as_of).replace("Z", "+00:00"))
        timestamp = timestamp.replace(tzinfo=timezone.utc) if timestamp.tzinfo is None else timestamp
        return abs(datetime.now(timezone.utc) - timestamp.astimezone(timezone.utc)) <= timedelta(hours=48)
    except (TypeError, ValueError):
        return False


def enrich(cfg: Any, conn: Any, payload: dict[str, Any], *, ticker: str | None,
           mode: str | None, agent_name: str) -> dict[str, Any]:
    config = (getattr(cfg, "strategy", {}) or {}).get("shared_web_research", {})
    symbol = str(ticker or "").upper()
    search_mode = _MODES.get(str(mode or "").lower())
    if (not config.get("agent_gap_research_enabled", False) or not search_mode
            or not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,11}", symbol)):
        return payload
    pack = payload.get("candidate_pack") or payload.get("opportunity_research_bundle") or payload
    if not isinstance(pack, dict) or pack.get("web_research"):
        return payload
    if not _current_context(payload) or not _current_context(pack):
        return payload
    completeness = pack.get("research_completeness") or {}
    if not isinstance(completeness, dict):
        return payload
    gaps = completeness.get("gap_audit") or []
    field = next((str(item.get("field") or item.get("metric") or "") for item in gaps
                  if isinstance(item, dict) and item.get("gap_class") in _GAPS), "")
    if not field:
        requests_ = payload.get("research_requests") or []
        field = next((str(value) for item in requests_ if isinstance(item, dict)
                      for value in (item.get("missing_fields") or [])
                      if isinstance(value, str)), "")
    if not field:
        source = payload.get("source_record") or {}
        if not isinstance(source, dict) or not _current_context(source):
            return payload
        for candidate in (pack.get("open_gaps"), source.get("open_gaps")):
            if isinstance(candidate, list):
                field = next((gap for gap in candidate
                              if isinstance(gap, str) and gap in _SEARCHABLE_OPEN_GAPS), "")
                if field:
                    break
    # Only permit a compact field identifier, not arbitrary text or private data.
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{1,60}", field):
        return payload
    identity = db.global_discovery_security(conn, symbol) or {}
    original = list(payload.get("evidence_registry") or pack.get("evidence_registry") or [])
    bundle = {"ticker": symbol, "company": identity.get("company_name") or symbol,
              "universe": identity, "evidence_registry": original.copy(),
              "research_completeness": {"gap_audit": []},
              "valuation_context": {"company_metadata": {}}}
    result = web_research_gateway.gateway(cfg, conn).resolve_agent_requests(
        symbol, bundle, mode=search_mode, requester=agent_name,
        requests_=[{"question": f"{symbol} official issuer evidence for {field}",
                    "category": "financials", "missing_fields": [field],
                    "reason": "agent input contains an unresolved evidence gap"}],
    )
    evidence = [row for row in result.get("evidence") or []
                if isinstance(row, dict) and row.get("evidence_id")
                and (not row.get("ticker") or str(row["ticker"]).upper() == symbol)]
    resolved = set(result.get("resolved_evidence_ids") or [])
    # A large pre-existing SEC pack must not push the newly resolved fact out
    # of the bounded agent payload.
    accepted = sorted(evidence, key=lambda row: row["evidence_id"] not in resolved)[:12]
    all_conflicts = list(result.get("conflicts") or [])
    unresolved_ids = {
        str(evidence_id)
        for conflict in all_conflicts if isinstance(conflict, dict)
        and str(conflict.get("resolution") or "UNRESOLVED").upper() != "RESOLVED"
        and conflict.get("status") in {"CONFLICTING_EVIDENCE", "COMPARABILITY_UNVERIFIED"}
        for evidence_id in (conflict.get("evidence_ids") or [])
    }
    accepted_ids = {str(row["evidence_id"]) for row in accepted}
    # Put the newly retrieved facts first: downstream prompt compaction often
    # retains the front of the registry, so appending them can silently lose
    # precisely the evidence that the search was meant to supply.
    merged = accepted + [row for row in original if not isinstance(row, dict)
                         or str(row.get("evidence_id")) not in accepted_ids]
    # Keep the original persisted source untouched. The agent-facing copy must
    # not make unresolved conflicting facts citable as verified AVAILABLE data.
    merged = [{**row, "field_state": "UNVERIFIED_CONFLICT"}
              if isinstance(row, dict) and str(row.get("evidence_id")) in unresolved_ids
              else row for row in merged]
    conflicts = all_conflicts[:5]
    issue = ("CONFLICTING_EVIDENCE" if any(
        row.get("status") == "CONFLICTING_EVIDENCE" for row in all_conflicts if isinstance(row, dict)
    ) else "COMPARABILITY_UNVERIFIED" if all_conflicts else result.get("status"))
    return {**payload, "evidence_registry": merged,
            "agent_web_research": {"status": issue,
                "evidence_ids": [row["evidence_id"] for row in accepted],
                "conflicts": conflicts,
                "remaining_gaps": result.get("remaining_gaps") or []}}


def enrich_batch(cfg: Any, conn: Any, payload: dict[str, Any], *,
                 agent_name: str, max_items: int = 2) -> dict[str, Any]:
    """Enrich explicit, ticker-scoped gaps without mixing a batch's issuers.

    Batch agents often receive mixed modes. Only an item's own explicit mode,
    ticker and structured gap may authorize a lookup. The bounded limit is per
    invocation; the gateway still enforces its existing spend and source rules.
    """
    if not (getattr(cfg, "strategy", {}) or {}).get("shared_web_research", {}).get(
        "agent_gap_research_enabled", False
    ):
        return payload
    if not _current_context(payload):
        return payload
    updated = dict(payload)
    searched = 0
    for collection in ("candidates", "items"):
        items = payload.get(collection)
        if not isinstance(items, list):
            continue
        revised = list(items)
        for index, item in enumerate(items):
            if searched >= max_items:
                break
            if not isinstance(item, dict):
                continue
            symbol = item.get("ticker")
            mode = item.get("mode") or item.get("lane")
            if str(mode or "").lower() not in _MODES:
                continue
            bundle = item.get("review_bundle")
            target = bundle if isinstance(bundle, dict) else item
            enriched = enrich(cfg, conn, target, ticker=symbol, mode=mode,
                              agent_name=agent_name)
            if enriched is target:
                continue
            searched += 1
            revised[index] = ({**item, "review_bundle": enriched}
                              if target is bundle else enriched)
        updated[collection] = revised
    return updated
