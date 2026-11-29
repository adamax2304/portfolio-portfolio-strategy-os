"""Catalyst/valuation review for rule-approved OPPORTUNITY candidates."""
from __future__ import annotations

import hashlib
import time
from typing import Any

from app.config import PROJECT_ROOT
from services import agent_storage
from services.agent_context import (compact_news, compact_opportunity_signal,
                                    compact_research_brief, mode_contract, signal_dict)
from services.agent_schemas import OpportunityCatalystValuationOutput

AGENT_NAME = "opportunity_catalyst_valuation"
PROMPT = "prompts/agents/opportunity_catalyst_valuation.md"


def review(cfg, runner, candidates: list[Any], report: dict[str, Any],
           news_reviews: list[dict[str, Any]],
           briefs: dict[tuple[str, str], dict[str, Any]], *,
           deadline_at: float | None = None) -> dict[str, Any]:
    outcomes: dict[tuple[str, str], dict[str, Any]] = {}
    calls = 0
    cost = 0.0
    settings = (getattr(cfg, "strategy", {}) or {}).get(
        "opportunity_discovery_v3", {}
    ) or {}
    if deadline_at is None:
        deadline_at = time.perf_counter() + max(float(
            settings.get("agent_review_deadline_seconds", 180)
        ), 15.0)
    opportunity_rows = {
        str(row.get("ticker") or "").upper(): row
        for row in report.get("opportunities", []) if isinstance(row, dict)
    }

    def priority(signal: Any) -> tuple[float, float, str]:
        row = opportunity_rows.get(str(signal.ticker).upper()) or {}
        discovery = float(row.get("discovery_priority") or row.get("priority") or 0.0)
        return (-discovery, -float(getattr(signal, "score", 0.0) or 0.0),
                str(signal.ticker).upper())

    queue = sorted(
        [signal for signal in candidates if signal.mode == "opportunity"],
        key=priority,
    )
    deferred: list[str] = []
    for index, signal in enumerate(queue):
        if time.perf_counter() >= deadline_at:
            deferred.extend(str(item.ticker).upper() for item in queue[index:])
            break
        key = (signal.ticker.upper(), signal.mode)
        payload = {
            "candidate": signal_dict(signal),
            "mode_contract": mode_contract(signal.mode),
            "research_brief": compact_research_brief(briefs.get(key)),
            "classified_news": compact_news([
                n for n in news_reviews
                if str(n.get("ticker", "")).upper() == key[0]
            ], limit=10),
            "opportunity_data": next((o for o in report.get("opportunities", [])
                                      if str(o.get("ticker", "")).upper() == key[0]), None),
            "business_change_bundle": report.get("_business_change", {}).get(key[0]),
            "valuation_gate": cfg.valuation_cfg,
            "candidate_features": report.get("_candidate_features", {}).get(
                f"{signal.mode}:{key[0]}", {}
            ),
            "whale_insider_events": report.get("_whale_insider_events", {}).get(key[0], {}),
        }
        from services import opportunity_research
        bundle = report.get("_opportunity_research_bundles", {}).get(key[0]) or {}
        if bundle:
            compact = opportunity_research.compact_bundle(bundle)
            payload = {
                "candidate": compact_opportunity_signal(signal),
                "mode_contract": mode_contract(signal.mode),
                "research_brief": compact_research_brief(briefs.get(key)),
                "opportunity_research_bundle": compact,
                # Evidence already lives inside the compact bundle. Duplicating
                # it here doubled large financial prompts and caused truncation.
                "grounding_required": True,
            }
        ttl = float(getattr(cfg, "agent_system_cfg", {}).get(
            "cache_ttl_hours", {}).get(AGENT_NAME, 12))
        payload["agent_prompt_sha256"] = hashlib.sha256(
            (PROJECT_ROOT / PROMPT).read_bytes()
        ).hexdigest()
        conn = getattr(runner, "conn", None)
        review_data = (agent_storage.cached_agent_output(
            conn, AGENT_NAME, signal.ticker, signal.mode, ttl, payload
        ) if conn is not None else None)
        if review_data is None:
            remaining = max(deadline_at - time.perf_counter(), 0.1)
            result = runner.run(
                agent_name=AGENT_NAME, task_type="opportunity_catalyst_valuation", prompt_file=PROMPT,
                payload=payload, schema_model=OpportunityCatalystValuationOutput,
                max_tokens=2400, ticker=signal.ticker, mode=signal.mode,
                request_timeout_seconds=min(
                    float(settings.get("agent_request_timeout_seconds", 30)), remaining
                ),
            )
            calls += 1
            cost += result.cost_usd
            if not result.ok or not result.data:
                continue
            review_data = result.data
        elif conn is not None:
            agent_storage.save_cached_agent_use(
                conn, run_id=getattr(runner, "run_id", None),
                job_name=getattr(runner, "job_name", None),
                agent_name=AGENT_NAME, ticker=signal.ticker, mode=signal.mode,
                input_data=payload, output_data=review_data,
                decision_before=str(signal.action), decision_after=str(signal.action),
                amount_before=float(signal.amount_usd or 0.0),
                amount_after=float(signal.amount_usd or 0.0),
            )
        if (review_data.get("research_requests") and conn is not None and bundle
                and time.perf_counter() < deadline_at):
            from services import web_research_gateway
            enrichment = web_research_gateway.gateway(cfg, conn).resolve_agent_requests(
                signal.ticker, bundle, mode="OPPORTUNITY_AUTO",
                requests_=review_data.get("research_requests") or [],
                requester=AGENT_NAME,
            )
            new_rows = list(enrichment.get("evidence") or [])
            if new_rows:
                indexed = {
                    row.get("evidence_id") or row.get("fingerprint"): row
                    for row in [*(bundle.get("evidence_registry") or []), *new_rows]
                    if row.get("evidence_id") or row.get("fingerprint")
                }
                bundle["evidence_registry"] = list(indexed.values())
                refreshed = opportunity_research.compact_bundle(bundle)
                rerun_payload = {
                    **payload, "opportunity_research_bundle": refreshed,
                    "research_round": {
                        "round": 1, "status": enrichment.get("status"),
                        "evidence_ids": [row.get("evidence_id") for row in new_rows],
                        "no_more_research_rounds": True,
                    },
                }
                remaining = max(deadline_at - time.perf_counter(), 0.1)
                rerun = runner.run(
                    agent_name=AGENT_NAME, task_type="opportunity_catalyst_valuation", prompt_file=PROMPT,
                    payload=rerun_payload, schema_model=OpportunityCatalystValuationOutput,
                    max_tokens=2400, ticker=signal.ticker, mode=signal.mode,
                    request_timeout_seconds=min(
                        float(settings.get("agent_request_timeout_seconds", 30)), remaining
                    ),
                )
                calls += 1
                cost += rerun.cost_usd
                if rerun.ok and rerun.data:
                    review_data = rerun.data
        if review_data["ticker"].upper() != key[0]:
            continue
        review_data["ticker"] = key[0]
        outcomes[key] = review_data
        signal.ai_review_details["opportunity_catalyst_valuation"] = review_data
        if review_data["verdict"] == "weakens":
            signal.ai_red_flags = list(dict.fromkeys(
                signal.ai_red_flags + ["AI review: opportunity thesis weakened"]
            ))
    return {
        "outcomes": outcomes, "calls": calls, "cost_usd": round(cost, 6),
        "deferred_tickers": deferred, "deadline_exceeded": bool(deferred),
    }
