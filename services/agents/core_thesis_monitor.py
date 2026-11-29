"""Weekly thesis-health monitor for existing CORE holdings."""
from __future__ import annotations

import json
from typing import Any

from services import agent_storage, core_ig_qs, db
from services.agent_context import compact_news
from services.agent_schemas import CoreThesisOutput

AGENT_NAME = "core_thesis_monitor"
PROMPT = "prompts/agents/core_thesis_monitor.md"
_MAX_AGENT_EVIDENCE = 16


def _quote_value(quote, field: str):
    return quote.get(field) if isinstance(quote, dict) else getattr(quote, field, None)


def _baseline_strategy_thesis(cfg, holding: dict[str, Any]) -> dict[str, Any] | None:
    """Provide the approved sector thesis when no position-specific note exists."""
    sector = str(holding.get("sector") or "")
    ticker = str(holding.get("ticker") or "").upper()
    policies = cfg.strategy.get("core_strategy", {}).get("sector_policies", {})
    policy = policies.get(sector) or {}
    thesis = str(policy.get("thesis") or "").strip()
    if not thesis:
        return None
    return {
        "source": "approved_core_strategy",
        "sector": sector,
        "thesis": thesis,
        "ticker_role": (policy.get("candidate_roles") or {}).get(ticker),
        "position_specific": False,
    }


def _compact_evidence(rows: list[dict[str, Any]], *,
                      priority_evidence_ids: set[str] | None = None) -> list[dict[str, Any]]:
    """Bound agent context while retaining the best distinct grounded facts."""
    priority_evidence_ids = priority_evidence_ids or set()
    tier_rank = {"TIER_1": 4, "TIER_2": 3, "TIER_3": 2, "TIER_4": 1}
    freshness_rank = {"FRESH": 2, "CURRENT": 2, "STALE": 0}

    def value(row: dict[str, Any]) -> str | dict[str, Any] | list[Any] | None:
        raw = row.get("value")
        if raw is None:
            raw = row.get("value_json")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except json.JSONDecodeError:
                    pass
        if isinstance(raw, str):
            return raw[:600]
        if isinstance(raw, (dict, list)):
            return json.loads(json.dumps(raw, ensure_ascii=True, default=str)[:600]) \
                if len(json.dumps(raw, ensure_ascii=True, default=str)) <= 600 else \
                json.dumps(raw, ensure_ascii=True, default=str)[:600]
        return raw

    def rank(row: dict[str, Any]) -> tuple[int, int, int, str]:
        evidence_id = str(row.get("evidence_id") or row.get("fingerprint") or "")
        return (
            int(evidence_id in priority_evidence_ids),
            tier_rank.get(str(row.get("source_tier") or "").upper(), 0),
            freshness_rank.get(str(row.get("freshness_status") or "").upper(), 1),
            str(row.get("source_timestamp") or row.get("created_at") or ""),
        )

    distinct: dict[tuple[str, str, str], dict[str, Any]] = {}
    for raw in rows:
        row = dict(raw)
        key = (
            str(row.get("metric") or "unknown"),
            str(row.get("period") or ""),
            json.dumps(value(row), ensure_ascii=True, sort_keys=True, default=str)[:700],
        )
        previous = distinct.get(key)
        if previous is None or rank(row) > rank(previous):
            distinct[key] = row

    compact: list[dict[str, Any]] = []
    metric_counts: dict[str, int] = {}
    for row in sorted(distinct.values(), key=rank, reverse=True):
        metric = str(row.get("metric") or "unknown")
        if metric_counts.get(metric, 0) >= 2:
            continue
        metric_counts[metric] = metric_counts.get(metric, 0) + 1
        compact.append({
            key: row.get(key) for key in (
                "evidence_id", "metric", "scope", "unit", "period", "field_state",
                "source_type", "source_document", "source_section", "source_timestamp",
                "freshness_status", "confidence", "source_tier", "evidence_kind",
            ) if row.get(key) is not None
        } | {"value": value(row)})
        if len(compact) >= _MAX_AGENT_EVIDENCE:
            break
    return compact


def run(cfg, conn, runner, provider, *, max_positions: int = 20) -> dict[str, Any]:
    etfs = cfg.etf_tickers()
    holdings = [
        dict(row) for row in core_ig_qs.active_core_holdings(cfg, conn)
        if str(row["ticker"]).upper() not in etfs
    ][:max_positions]
    if not holdings:
        return {"status": "no_positions", "reviews": [], "calls": 0, "cost_usd": 0.0}
    quotes = provider.get_quotes([h["ticker"] for h in holdings], use_cache=True)
    reviews = []
    calls = 0
    cost = 0.0
    for holding in holdings:
        ticker = holding["ticker"].upper()
        quote = quotes.get(ticker)
        evidence = db.opportunity_evidence(conn, ticker, limit=80)
        payload = {
            "holding": holding,
            "thesis_notes": [dict(row) for row in db.get_theses(conn, ticker)[:5]],
            "classified_high_strength_news": compact_news([
                item for item in agent_storage.recent_news_reviews(conn, ticker, 10)
                if item.get("event_strength") == "high"
            ]),
            "quote": {field: _quote_value(quote, field) for field in
                      ("price", "drawdown_pct", "rsi", "forward_pe") if quote is not None},
            "target_sector_weight": cfg.target_allocations.get(holding.get("sector")),
            "baseline_strategy_thesis": _baseline_strategy_thesis(cfg, holding),
            "macro_kill_switch": cfg.strategy.get("macro_kill_switch", {}),
            "evidence_registry": _compact_evidence(evidence),
            "research_capability": {
                "indirect_only": True, "max_rounds": 1,
                "capital_or_strategy_mutation_allowed": False,
            },
        }
        result = runner.run(
            agent_name=AGENT_NAME, task_type="core_thesis_analysis", prompt_file=PROMPT,
            payload=payload, schema_model=CoreThesisOutput, max_tokens=800,
            ticker=ticker, mode="core",
        )
        calls += 1
        cost += result.cost_usd
        if result.ok and result.data and result.data.get("research_requests"):
            from services import web_research_gateway
            identity = db.global_discovery_security(conn, ticker) or {}
            research_bundle = {
                "ticker": ticker,
                "company": identity.get("company_name") or ticker,
                "universe": identity,
                "valuation_context": {"company_metadata": {}, "metrics": {
                    "forward_pe": _quote_value(quote, "forward_pe") if quote is not None else None,
                }},
                "evidence_registry": evidence,
                "research_completeness": {"gap_audit": []},
                "deterministic_floor": "WATCH",
            }
            enrichment = web_research_gateway.gateway(cfg, conn).resolve_agent_requests(
                ticker, research_bundle, mode="CORE_AUTO",
                requests_=result.data.get("research_requests") or [],
                requester=AGENT_NAME,
            )
            new_rows = list(enrichment.get("evidence") or [])
            if new_rows:
                refreshed = dict(payload)
                refreshed["evidence_registry"] = _compact_evidence(
                    [*evidence, *new_rows],
                    priority_evidence_ids={
                        str(row.get("evidence_id") or row.get("fingerprint") or "")
                        for row in new_rows
                    },
                )
                refreshed["research_round"] = {
                    "round": 1, "status": enrichment.get("status"),
                    "evidence_ids": [row.get("evidence_id") for row in new_rows],
                    "no_more_research_rounds": True,
                }
                rerun = runner.run(
                    agent_name=AGENT_NAME, task_type="core_thesis_analysis", prompt_file=PROMPT,
                    payload=refreshed, schema_model=CoreThesisOutput, max_tokens=800,
                    ticker=ticker, mode="core",
                )
                calls += 1
                cost += rerun.cost_usd
                if rerun.ok and rerun.data:
                    result = rerun
        if result.ok and result.data and result.data["ticker"].upper() == ticker:
            result.data["ticker"] = ticker
            canonical = {
                "alive": "ALIVE", "weakening": "DAMAGED", "broken": "BROKEN",
                "needs_review": "WATCH", "unknown": "UNKNOWN",
            }[str(result.data["thesis_status"]).lower()]
            db.upsert_core_thesis_status(conn, {
                "ticker": ticker, "status": canonical,
                "reason": result.data["reason"], "source": AGENT_NAME,
                "freshness": "CURRENT",
                "material_events": result.data.get("evidence_against") or [],
                "agent_run_id": getattr(result, "agent_run_id", None),
            })
            reviews.append(result.data)
    return {"status": "ok" if reviews else "fallback_rules", "reviews": reviews,
            "calls": calls, "cost_usd": round(cost, 6)}
