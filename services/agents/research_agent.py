"""Short cached research briefs for the highest-ranked rule candidates."""
from __future__ import annotations

import json
import time
from typing import Any

from services import agent_storage, db, mexc_stock_futures, news as news_service
from services.agent_context import (compact_news, compact_opportunity_signal,
                                    compact_speculative_signal, mode_contract_for_signal,
                                    signal_dict)
from services.agent_schemas import ResearchBriefOutput

AGENT_NAME = "research_agent"
PROMPT = "prompts/agents/research_agent.md"
CONTEXT_VERSION = 6

# The LLM budget owns the hard token ceiling. This lower character cap keeps
# evidence-rich event/swing bundles comfortably below it while preserving the
# deterministic signal, event context and research questions that the agent
# actually needs. It is intentionally a context cap, never a scoring cap.
_DEFAULT_MAX_PAYLOAD_CHARS = 18_000
_PAYLOAD_FIELD_CAPS = {
    "candidate": 4_000,
    "quote_and_technicals": 1_200,
    "mode_contract": 1_800,
    "swing_context": 2_800,
    "required_research_questions": 1_600,
    "recent_classified_news": 3_000,
    "evidence_registry": 3_800,
    "upcoming_calendar_risk": 1_200,
    "portfolio": 1_000,
    "current_position": 900,
    "thesis_notes": 1_400,
    "recent_smart_money_events": 1_600,
    "whale_insider_events": 1_400,
    "candidate_features": 1_800,
    "business_change_bundle": 2_000,
    "sec_company_facts": 2_000,
    "source_quality": 1_200,
    "sector_weights": 1_000,
    "budget": 800,
    "macro_kill_switch_active": 100,
    "grounding_required": 100,
    "research_round": 700,
    "web_research": 1_400,
    "opportunity_research_bundle": 6_000,
}
_PAYLOAD_FIELD_ORDER = (
    "candidate", "quote_and_technicals", "mode_contract", "swing_context",
    "required_research_questions", "recent_classified_news", "evidence_registry",
    "upcoming_calendar_risk", "portfolio", "current_position", "thesis_notes",
    "recent_smart_money_events", "whale_insider_events", "candidate_features",
    "business_change_bundle", "sec_company_facts", "opportunity_research_bundle",
    "sector_weights", "budget", "macro_kill_switch_active", "grounding_required",
    "research_round", "web_research", "source_quality",
)


def _json_size(value: Any) -> int:
    # Use the ordinary JSON representation rather than compact separators so
    # the bounded size remains conservative for downstream prompt rendering.
    return len(json.dumps(value, ensure_ascii=False, default=str))


def _bounded_value(value: Any, *, max_chars: int, depth: int = 0) -> Any:
    """Return a valid JSON-compatible, size-bounded context fragment."""
    max_chars = max(int(max_chars), 32)
    if _json_size(value) <= max_chars:
        return value
    if isinstance(value, str):
        return value[:max(max_chars - 24, 0)] + "... [truncated]"
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        omitted = 0
        for key, item in value.items():
            remaining = max_chars - _json_size(result) - len(str(key)) - 12
            if remaining < 80:
                omitted += 1
                continue
            item_cap = min(remaining, 900 if depth < 2 else 500)
            compact = _bounded_value(item, max_chars=item_cap, depth=depth + 1)
            candidate = {**result, str(key): compact}
            if _json_size(candidate) <= max_chars:
                result[str(key)] = compact
            else:
                omitted += 1
        if omitted and _json_size({**result, "_truncated": omitted}) <= max_chars:
            result["_truncated"] = omitted
        return result
    if isinstance(value, (list, tuple)):
        result: list[Any] = []
        omitted = 0
        for item in value:
            remaining = max_chars - _json_size(result) - 2
            if remaining < 80:
                omitted += 1
                continue
            compact = _bounded_value(item, max_chars=min(remaining, 900), depth=depth + 1)
            candidate = [*result, compact]
            if _json_size(candidate) <= max_chars:
                result.append(compact)
            else:
                omitted += 1
        if omitted and _json_size([*result, {"_truncated": omitted}]) <= max_chars:
            result.append({"_truncated": omitted})
        return result
    return str(value)[:max_chars]


def _bounded_payload(payload: dict[str, Any], *, max_chars: int) -> dict[str, Any]:
    """Cap an agent request while retaining decision-critical fields first."""
    max_chars = max(int(max_chars), 2_000)
    result: dict[str, Any] = {}
    omitted: list[str] = []
    ordered_keys = [
        *[key for key in _PAYLOAD_FIELD_ORDER if key in payload],
        *[key for key in payload if key not in _PAYLOAD_FIELD_ORDER],
    ]
    for key in ordered_keys:
        # Keep room to record a field omitted from the final context. Nested
        # values carry their own explicit ``... [truncated]`` marker.
        remaining = max_chars - _json_size(result) - len(key) - 16 - 180
        if remaining < 96:
            omitted.append(key)
            continue
        cap = min(_PAYLOAD_FIELD_CAPS.get(key, 1_000), remaining)
        compact = _bounded_value(payload[key], max_chars=cap)
        candidate = {**result, key: compact}
        if _json_size(candidate) <= max_chars:
            result[key] = compact
        else:
            omitted.append(key)
    if omitted:
        marker = {"context_truncated": True, "omitted_fields": omitted}
        if _json_size({**result, "payload_budget": marker}) <= max_chars:
            result["payload_budget"] = marker
    return result


def _analysis_ticker(signal: Any, quote: Any) -> str:
    ticker = str(signal.ticker).upper()
    if not mexc_stock_futures.is_mexc_stock_future(ticker):
        return ticker
    underlying = (
        quote.get("underlying_ticker") if isinstance(quote, dict)
        else getattr(quote, "underlying_ticker", None)
    )
    return str(underlying or mexc_stock_futures.underlying_from_ticker(ticker)).upper()


def _quote_payload(quote: Any) -> dict[str, Any]:
    # is_realtime/data_age_minutes/feed/volume_ratio are already set on Quote
    # by data_quality.apply_intraday_snapshot whenever services/routine.py's
    # intraday_data.fetch_snapshots() found a live 5-min bar for this ticker
    # (Alpaca primary, yfinance fallback) — surfacing them here just lets the
    # agent see how fresh/live the price actually is; no new fetch needed.
    fields = ("price", "high_52w", "low_52w", "drawdown_pct", "rsi",
              "ma20", "ma50", "ma200", "forward_pe", "beta", "source",
              "is_realtime", "data_age_minutes", "feed", "volume_ratio")
    if quote is None:
        return {}
    return {name: (quote.get(name) if isinstance(quote, dict) else getattr(quote, name, None))
            for name in fields
            if (quote.get(name) if isinstance(quote, dict) else getattr(quote, name, None)) is not None}


def _latest_material_context_at(conn, ticker: str) -> str:
    queries = (
        ("SELECT MAX(created_at) AS latest FROM news_event_reviews "
         "WHERE ticker=? AND event_strength='high'", (ticker,)),
        ("SELECT MAX(created_at) AS latest FROM smart_money_events WHERE ticker=?", (ticker,)),
        ("SELECT MAX(created_at) AS latest FROM company_facts_snapshots WHERE ticker=?", (ticker,)),
        ("SELECT MAX(created_at) AS latest FROM market_events "
         "WHERE ticker=? AND event_kind!='news' AND severity='high'", (ticker,)),
    )
    latest = ""
    for sql, params in queries:
        row = conn.execute(sql, params).fetchone()
        latest = max(latest, str(row["latest"] or ""))
    return latest


def _recent_smart_money(conn, ticker: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT source, actor, direction, shares, delta_shares, delta_pct,
                  value_usd, filed_at, accession, detail, created_at
           FROM smart_money_events WHERE ticker=?
           ORDER BY filed_at DESC, id DESC LIMIT 10""",
        (ticker,),
    ).fetchall()
    return [dict(row) for row in rows]


def research(cfg, conn, runner, candidates: list[Any], report: dict[str, Any],
             news_reviews: list[dict[str, Any]], quotes: dict[str, Any], *,
             process_all: bool = False,
             deadline_at: float | None = None,
             request_timeout_seconds: float | None = None,
             max_timeout_retries: int = 0) -> dict[str, Any]:
    ttl = float(cfg.agent_system_cfg.get("cache_ttl_hours", {}).get(AGENT_NAME, 24))
    mode_limits = cfg.agent_system_cfg.get("operating_mode_candidate_limits", {})
    limit = max(1, int(mode_limits.get(cfg.agent_operating_mode(), 3)))
    ranked = sorted(candidates, key=lambda s: -float(s.score))
    top = ranked if process_all else ranked[:limit]
    briefs: dict[tuple[str, str], dict[str, Any]] = {}
    calls = 0
    cost = 0.0
    web_research_calls = 0
    web_pages_reviewed = 0
    web_evidence_added = 0
    deferred_tickers: list[str] = []
    timeout_retries = 0
    unresolved_tickers: list[str] = []
    stop_reason: str | None = None
    research_settings = cfg.agent_system_cfg.get(AGENT_NAME, {}) or {}
    max_research_tokens = max(400, min(
        int(research_settings.get("max_tokens", 3200)),
        int((cfg.llm_budget_cfg.get("max_completion_tokens_by_task", {}) or {}).get(
            "financial_research_synthesis",
            cfg.llm_budget_cfg.get("max_completion_tokens_per_call", 2000),
        )),
    ))
    max_payload_chars = max(int(research_settings.get(
        "max_payload_chars", _DEFAULT_MAX_PAYLOAD_CHARS
    )), 2_000)

    def bounded_timeout() -> float | None:
        if deadline_at is None:
            return request_timeout_seconds
        remaining = max(deadline_at - time.perf_counter(), 0.1)
        return min(float(request_timeout_seconds), remaining) \
            if request_timeout_seconds is not None else remaining

    for signal in top:
        if deadline_at is not None and time.perf_counter() >= deadline_at:
            deferred_tickers.extend(
                str(item.ticker).upper() for item in top
                if (str(item.ticker).upper(), item.mode) not in briefs
            )
            break
        key = (signal.ticker.upper(), signal.mode)
        details = getattr(signal, "ai_review_details", {}) or {}
        is_swing = key[1] == "speculative" and str(
            details.get("spec_style") or ""
        ).upper() == "SWING"
        is_technical_swing = is_swing and str(
            details.get("spec_lane") or ""
        ).upper() == "TECHNICAL_SWING"
        research_task_type = (
            "speculative_context_triage"
            if is_technical_swing else "financial_research_synthesis"
        )
        relevant_news = []
        for source_item in news_reviews:
            if str(source_item.get("ticker", "")).upper() != key[0]:
                continue
            enriched = dict(source_item)
            enriched["source_tier"] = enriched.get("source_tier") or news_service.source_tier(
                str(enriched.get("source") or ""), cfg.news_cfg
            )
            relevant_news.append(enriched)
        # A research brief is issuer/news context, not a technical plan.  A
        # fresh swing still has its own deterministic levels and final review,
        # while this cache is invalidated by any later material context below.
        cached = agent_storage.cached_research_brief(
            conn, *key, context_version=CONTEXT_VERSION
        )
        analysis_ticker = _analysis_ticker(signal, quotes.get(signal.ticker))
        latest_context = max(
            _latest_material_context_at(conn, key[0]),
            _latest_material_context_at(conn, analysis_ticker),
        )
        if cached and not (latest_context and latest_context > cached.get("created_at", "")):
            briefs[key] = cached
            agent_storage.save_cached_agent_use(
                conn, run_id=getattr(runner, "run_id", None),
                job_name=getattr(runner, "job_name", None),
                agent_name=AGENT_NAME, ticker=key[0], mode=key[1],
                input_data={
                    "ticker": key[0], "mode": key[1],
                    "context_version": CONTEXT_VERSION,
                    "latest_material_context_at": latest_context or None,
                },
                output_data=cached,
                decision_before=str(signal.action), decision_after=str(signal.action),
                amount_before=float(signal.amount_usd or 0.0),
                amount_after=float(signal.amount_usd or 0.0),
            )
            continue
        portfolio = report.get("portfolio", {})
        position = next((p for p in portfolio.get("positions", [])
                         if str(p.get("ticker", "")).upper() == key[0]), None)
        payload = {
            "candidate": (
                compact_speculative_signal(signal)
                if signal.mode == "speculative" else signal_dict(signal)
            ),
            "quote_and_technicals": _quote_payload(
                quotes.get(signal.ticker) or quotes.get(analysis_ticker)
            ),
            "portfolio": {
                "long_term_book_value": portfolio.get("long_term_book_value"),
                "cash_balance": portfolio.get("cash_balance"),
                "total_pnl_pct_core": portfolio.get("total_pnl_pct_core"),
                "current_position": position,
            },
            "mode_contract": mode_contract_for_signal(signal),
            "sector_weights": report.get("sector_weights", []) if signal.mode == "core" else [],
            "budget": report.get("budget", {}),
            "macro_kill_switch_active": report.get("macro_kill_switch_active", False),
            "recent_classified_news": compact_news(relevant_news, limit=10),
            "thesis_notes": [dict(row) for row in conn.execute(
                """SELECT sector, thesis, alive, updated_at FROM thesis_notes
                   WHERE ticker=? ORDER BY updated_at DESC LIMIT 5""", (key[0],)
            ).fetchall()],
            "whale_insider_events": report.get("_whale_insider_events", {}).get(key[0], {}),
            "recent_smart_money_events": _recent_smart_money(conn, key[0]),
            "candidate_features": report.get("_candidate_features", {}).get(
                f"{signal.mode}:{key[0]}", {}
            ),
            "discovery_scout": next((
                item for item in report.get("_discovery_scout", [])
                if str(item.get("ticker") or "").upper() == key[0]
            ), None),
            "upcoming_calendar_risk": report.get("_calendar_risks", {}).get(
                f"{signal.mode}:{key[0]}"
            ),
            "sec_company_facts": report.get("_sec_companyfacts", {}).get(key[0]),
            "business_change_bundle": report.get("_business_change", {}).get(key[0]),
            "source_quality": report.get("_source_results", {}),
        }
        if is_swing:
            compact_signal = compact_speculative_signal(signal)
            swing_context = dict(compact_signal.get("swing_context") or {})
            payload["swing_context"] = swing_context
            payload["required_research_questions"] = list(
                swing_context.get("research_requests") or []
            )[:2]
            payload["evidence_registry"] = _bounded_value(
                db.opportunity_evidence(conn, analysis_ticker, limit=80), max_chars=3_800,
            )
            payload["grounding_required"] = True
        if signal.mode == "opportunity":
            from services import opportunity_research
            bundle = report.get("_opportunity_research_bundles", {}).get(key[0]) or {}
            payload = {
                "candidate": compact_opportunity_signal(signal),
                "mode_contract": mode_contract_for_signal(signal),
                "sector_weights": [],
                "opportunity_research_bundle": opportunity_research.compact_bundle(bundle),
                "evidence_registry": opportunity_research.compact_bundle(bundle).get(
                    "evidence_registry", []
                ),
                "grounding_required": True,
            }
        payload = _bounded_payload(payload, max_chars=max_payload_chars)
        result = runner.run(
            agent_name=AGENT_NAME, task_type=research_task_type, prompt_file=PROMPT,
            payload=payload, schema_model=ResearchBriefOutput,
            max_tokens=max_research_tokens,
            ticker=signal.ticker, mode=signal.mode,
            request_timeout_seconds=bounded_timeout(),
            max_repair_attempts=0 if request_timeout_seconds is not None else None,
            allow_provider_retry=request_timeout_seconds is None,
        )
        calls += 1
        cost += result.cost_usd
        # A transport timeout or malformed/truncated response says nothing
        # about the candidate. Scheduled research may retry it once inside its
        # existing deadline; any remaining failure is explicit missing data.
        for retry_index in range(max(int(max_timeout_retries), 0)):
            if result.ok and result.data:
                break
            failure_status = str(result.status or "").lower()
            if failure_status not in {
                    "timeout", "timed_out", "truncated", "invalid_json", "schema_error"}:
                break
            if deadline_at is not None and time.perf_counter() >= deadline_at:
                break
            recovery_payload = _bounded_payload(
                {
                    **payload,
                    "recovery_mode": {
                        "reason": (
                            "transport_timeout"
                            if failure_status in {"timeout", "timed_out"}
                            else failure_status
                        ),
                        "attempt": retry_index + 1,
                        "instruction": (
                            "Return concise JSON containing only the required grounded schema fields."
                        ),
                    },
                },
                max_chars=max(max_payload_chars // 2, 4_000),
            )
            result = runner.run(
                agent_name=AGENT_NAME, task_type=research_task_type, prompt_file=PROMPT,
                payload=recovery_payload, schema_model=ResearchBriefOutput,
                max_tokens=max_research_tokens,
                ticker=signal.ticker, mode=signal.mode,
                request_timeout_seconds=bounded_timeout(),
                max_repair_attempts=0 if request_timeout_seconds is not None else None,
                allow_provider_retry=request_timeout_seconds is None,
            )
            calls += 1
            timeout_retries += 1
            cost += result.cost_usd
        if not result.ok or not result.data:
            unresolved_tickers.append(key[0])
            if result.status in {"budget_exceeded", "missing_api_key"}:
                stop_reason = result.status
                break
            continue
        brief = result.data
        if is_swing and not brief.get("research_requests"):
            required = list((details.get("swing_context") or {}).get(
                "research_requests"
            ) or [])[:2]
            if required:
                # The deterministic gap planner owns required questions. The
                # LLM may refine them, but cannot silently drop a capital-
                # relevant unresolved context question.
                brief["research_requests"] = required
        if key[1] == "opportunity" and brief.get("research_requests"):
            from services import (opportunity_classification,
                                  opportunity_research_completeness,
                                  web_research_gateway)
            bundle = report.get("_opportunity_research_bundles", {}).get(key[0]) or {}
            enrichment = web_research_gateway.gateway(cfg, conn).resolve_agent_requests(
                key[0], bundle, mode="OPPORTUNITY_AUTO",
                requests_=brief.get("research_requests") or [],
                requester=AGENT_NAME,
            )
            web_research_calls += int(enrichment.get("web_research_calls") or 0)
            web_pages_reviewed += int(enrichment.get("pages_reviewed") or 0)
            web_evidence_added += len(enrichment.get("evidence") or [])
            new_rows = list(enrichment.get("evidence") or [])
            if new_rows:
                indexed = {
                    row.get("evidence_id") or row.get("fingerprint"): row
                    for row in [*(bundle.get("evidence_registry") or []), *new_rows]
                    if row.get("evidence_id") or row.get("fingerprint")
                }
                bundle["evidence_registry"] = list(indexed.values())
                bundle["available_evidence_ids"] = [
                    str(row.get("evidence_id")) for row in bundle["evidence_registry"]
                    if row.get("field_state") == "AVAILABLE" and row.get("evidence_id")
                ]
                classification = bundle.get("classification") or {}
                profile = opportunity_classification.research_profile(
                    classification, str((bundle.get("valuation_context") or {}).get("profile") or ""),
                )
                bundle["research_completeness"] = opportunity_research_completeness.assess(
                    bundle, classification=classification, profile=profile,
                    provider_status=bundle.get("provider_status") or {},
                    event_context=bundle.get("event_context") or {},
                )
                refreshed_payload = dict(payload)
                refreshed_payload["opportunity_research_bundle"] = \
                    opportunity_research.compact_bundle(bundle)
                refreshed_payload["evidence_registry"] = \
                    refreshed_payload["opportunity_research_bundle"].get("evidence_registry", [])
                refreshed_payload["research_round"] = {
                    "round": 1, "status": enrichment.get("status"),
                    "evidence_ids": [row.get("evidence_id") for row in new_rows],
                    "no_more_research_rounds": True,
                }
                refreshed_payload = _bounded_payload(
                    refreshed_payload, max_chars=max_payload_chars
                )
                rerun = runner.run(
                    agent_name=AGENT_NAME, task_type=research_task_type, prompt_file=PROMPT,
                    payload=refreshed_payload, schema_model=ResearchBriefOutput,
                    max_tokens=max_research_tokens, ticker=signal.ticker, mode=signal.mode,
                    request_timeout_seconds=bounded_timeout(),
                    max_repair_attempts=0 if request_timeout_seconds is not None else None,
                    allow_provider_retry=request_timeout_seconds is None,
                )
                calls += 1
                cost += rerun.cost_usd
                if rerun.ok and rerun.data:
                    result = rerun
                    brief = rerun.data
        elif (key[1] == "speculative" and brief.get("research_requests")
              and mexc_stock_futures.is_mexc_stock_future(key[0])):
            from services import web_research_gateway
            identity = db.global_discovery_security(conn, analysis_ticker) or {}
            company = str(identity.get("company_name") or analysis_ticker)
            evidence = db.opportunity_evidence(conn, analysis_ticker, limit=80)
            bundle = {
                "ticker": analysis_ticker,
                "company": company,
                "universe": {**identity, "issuer_id": identity.get("issuer_id")},
                "valuation_context": {
                    "company_metadata": {"longName": company},
                },
                "evidence_registry": evidence,
                "research_completeness": {
                    "score": 0,
                    "gap_audit": [
                        {
                            "field": field_name,
                            "gap_class": "WEB_RESEARCH_REQUIRED",
                            "required_for_capital": False,
                            "reason": request.get("reason"),
                        }
                        for request in brief.get("research_requests") or []
                        for field_name in request.get("missing_fields") or []
                    ],
                },
                "deterministic_floor": str(signal.action),
            }
            enrichment = web_research_gateway.gateway(cfg, conn).resolve_agent_requests(
                analysis_ticker, bundle, mode="MEXC_SPEC",
                requests_=brief.get("research_requests") or [],
                requester=AGENT_NAME,
            )
            web_research_calls += int(enrichment.get("web_research_calls") or 0)
            web_pages_reviewed += int(enrichment.get("pages_reviewed") or 0)
            new_rows = list(enrichment.get("evidence") or [])
            web_evidence_added += len(new_rows)
            report.setdefault("_mexc_web_research", {})[key[0]] = {
                "analysis_ticker": analysis_ticker,
                "status": enrichment.get("status"),
                "questions": enrichment.get("questions"),
                "resolved_fields": enrichment.get("resolved_fields"),
                "remaining_gaps": enrichment.get("remaining_gaps"),
                "evidence_ids": [row.get("evidence_id") for row in new_rows],
            }
            if new_rows:
                indexed = {
                    row.get("evidence_id") or row.get("fingerprint"): row
                    for row in [*evidence, *new_rows]
                    if row.get("evidence_id") or row.get("fingerprint")
                }
                refreshed_payload = dict(payload)
                refreshed_payload["evidence_registry"] = list(indexed.values())
                refreshed_payload["web_research"] = {
                    "status": enrichment.get("status"),
                    "analysis_ticker": analysis_ticker,
                    "evidence_ids": [row.get("evidence_id") for row in new_rows],
                    "remaining_gaps": enrichment.get("remaining_gaps"),
                    "no_more_research_rounds": True,
                }
                refreshed_payload = _bounded_payload(
                    refreshed_payload, max_chars=max_payload_chars
                )
                rerun = runner.run(
                    agent_name=AGENT_NAME, task_type=research_task_type, prompt_file=PROMPT,
                    payload=refreshed_payload, schema_model=ResearchBriefOutput,
                    max_tokens=max_research_tokens, ticker=signal.ticker, mode=signal.mode,
                    request_timeout_seconds=bounded_timeout(),
                    max_repair_attempts=0 if request_timeout_seconds is not None else None,
                    allow_provider_retry=request_timeout_seconds is None,
                )
                calls += 1
                cost += rerun.cost_usd
                if rerun.ok and rerun.data:
                    result = rerun
                    brief = rerun.data
        elif key[1] == "core" and brief.get("research_requests"):
            from services import web_research_gateway
            identity = db.global_discovery_security(conn, key[0]) or {}
            evidence = db.opportunity_evidence(conn, key[0], limit=80)
            bundle = {
                "ticker": key[0], "company": identity.get("company_name") or key[0],
                "universe": identity,
                "valuation_context": {"company_metadata": {}},
                "evidence_registry": evidence,
                "research_completeness": {
                    "score": 0,
                    "gap_audit": [
                        {
                            "field": field_name,
                            "gap_class": "WEB_RESEARCH_REQUIRED",
                            "required_for_capital": False,
                            "reason": request.get("reason"),
                        }
                        for request in brief.get("research_requests") or []
                        for field_name in request.get("missing_fields") or []
                    ],
                },
                "deterministic_floor": str(signal.action),
            }
            enrichment = web_research_gateway.gateway(cfg, conn).resolve_agent_requests(
                key[0], bundle, mode="CORE_AUTO",
                requests_=brief.get("research_requests") or [],
                requester=AGENT_NAME,
            )
            web_research_calls += int(enrichment.get("web_research_calls") or 0)
            web_pages_reviewed += int(enrichment.get("pages_reviewed") or 0)
            new_rows = list(enrichment.get("evidence") or [])
            web_evidence_added += len(new_rows)
            report.setdefault("_core_web_research", {})[key[0]] = {
                "status": enrichment.get("status"),
                "questions": enrichment.get("questions"),
                "resolved_fields": enrichment.get("resolved_fields"),
                "remaining_gaps": enrichment.get("remaining_gaps"),
                "evidence_ids": [row.get("evidence_id") for row in new_rows],
            }
            if new_rows:
                indexed = {
                    row.get("evidence_id") or row.get("fingerprint"): row
                    for row in [*evidence, *new_rows]
                    if row.get("evidence_id") or row.get("fingerprint")
                }
                refreshed_payload = dict(payload)
                refreshed_payload["evidence_registry"] = list(indexed.values())
                refreshed_payload["web_research"] = {
                    "status": enrichment.get("status"),
                    "evidence_ids": [row.get("evidence_id") for row in new_rows],
                    "remaining_gaps": enrichment.get("remaining_gaps"),
                    "no_more_research_rounds": True,
                }
                refreshed_payload = _bounded_payload(
                    refreshed_payload, max_chars=max_payload_chars
                )
                rerun = runner.run(
                    agent_name=AGENT_NAME, task_type=research_task_type, prompt_file=PROMPT,
                    payload=refreshed_payload, schema_model=ResearchBriefOutput,
                    max_tokens=max_research_tokens, ticker=signal.ticker, mode=signal.mode,
                    request_timeout_seconds=bounded_timeout(),
                    max_repair_attempts=0 if request_timeout_seconds is not None else None,
                    allow_provider_retry=request_timeout_seconds is None,
                )
                calls += 1
                cost += rerun.cost_usd
                if rerun.ok and rerun.data:
                    result = rerun
                    brief = rerun.data
        if brief["ticker"].upper() != key[0] or brief["mode"] != key[1]:
            continue
        brief["ticker"] = key[0]
        agent_storage.save_research_brief(
            conn, brief, run_id=runner.run_id,
            source_agent_run_id=result.agent_run_id, ttl_hours=ttl,
            context_version=CONTEXT_VERSION,
        )
        briefs[key] = brief
    return {
        "briefs": briefs, "calls": calls, "cost_usd": round(cost, 6),
        "web_research_calls": web_research_calls,
        "web_pages_reviewed": web_pages_reviewed,
        "web_evidence_added": web_evidence_added,
        "timeout_retries": timeout_retries,
        "deadline_exceeded": bool(deferred_tickers),
        "deferred_tickers": sorted(set(deferred_tickers)),
        "unresolved_tickers": sorted(set(unresolved_tickers)),
        "stop_reason": stop_reason,
    }
