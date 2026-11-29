"""Cheap, structured discovery triage before the existing signal pipeline."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from services import agent_storage, event_monitor, mexc_stock_futures
from services import news as news_service
from services.agent_schemas import DiscoveryScoutOutput

AGENT_NAME = "discovery_scout"
PROMPT = "prompts/agents/discovery_scout.md"

_SOURCE_POINTS = {"official": 24.0, "trusted": 18.0, "secondary": 7.0,
                  "opinion": 0.0, "social": 0.0}
_STRENGTH_POINTS = {"high": 28.0, "medium": 17.0, "low": 4.0}
_CATALYST_POINTS = {"strong": 22.0, "medium": 12.0, "weak": 2.0,
                    "fake": -30.0, "unknown": 0.0}


def _value(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _compact_records(value: Any, *, limit: int, text_limit: int = 320) -> list[Any]:
    """Keep Scout triage grounded without handing it full evidence bundles."""
    compact: list[Any] = []
    for item in _as_list(value)[:limit]:
        if isinstance(item, dict):
            compact.append({
                key: str(item.get(key))[:text_limit]
                for key in (
                    "evidence_id", "claim", "metric", "value", "period",
                    "source_url", "source_tier", "publication_timestamp",
                )
                if item.get(key) is not None
            })
        else:
            compact.append(str(item)[:text_limit])
    return compact


def _compact_business_change(value: Any) -> dict[str, Any]:
    raw = value if isinstance(value, dict) else {}
    return {
        key: raw.get(key)
        for key in (
            "decision", "discovery_stage", "discovery_priority",
            "business_change_score", "discovery_confidence",
        )
        if raw.get(key) is not None
    }


def _fingerprint(item: dict[str, Any], mode: str) -> str:
    stable = "|".join((
        str(item.get("ticker") or "").upper(),
        str(item.get("headline") or "").strip(),
        str(item.get("published_at") or ""), mode,
    ))
    return hashlib.sha256(stable.encode("utf-8")).hexdigest()


def _deterministic_score(item: dict[str, Any]) -> float:
    score = _SOURCE_POINTS.get(str(item.get("source_tier") or "secondary"), 0.0)
    score += _STRENGTH_POINTS.get(str(item.get("event_strength") or "low"), 0.0)
    score += _CATALYST_POINTS.get(str(item.get("catalyst_quality") or "unknown"), 0.0)
    sentiment = str(item.get("sentiment") or "unknown")
    score += 12.0 if sentiment == "positive" else -18.0 if sentiment == "negative" else 0.0
    priced = str(item.get("already_priced_in") or "unknown")
    score += 5.0 if priced == "unlikely" else -18.0 if priced == "likely" else 0.0
    relevance = item.get("relevance")
    if isinstance(relevance, (int, float)):
        score += min(max(float(relevance), 0.0), 8.0)
    if str(item.get("event_type") or "unknown") in {"noise", "unknown"}:
        score -= 30.0
    score = max(score, float(item.get("discovery_priority") or 0.0))
    return round(min(max(score, 0.0), 100.0), 2)


def _allowed_modes(cfg, conn, item: dict[str, Any]) -> list[str]:
    ticker = str(item.get("ticker") or "").upper()
    if mexc_stock_futures.is_mexc_stock_future(ticker):
        return ["speculative"]
    declared = {str(mode) for mode in event_monitor.modes_for_ticker(cfg, conn, ticker)}
    affected = {str(mode) for mode in _as_list(
        item.get("affected_modes") or item.get("affected_modes_json")
    )}
    candidates = declared & affected if affected else declared
    allowed = [mode for mode in ("opportunity", "speculative") if mode in candidates]
    return allowed or ["portfolio_review"]


def _market_context(ticker: str, quotes: dict[str, Any],
                    intraday_by_ticker: dict[str, dict[str, Any]]) -> dict[str, Any]:
    quote = quotes.get(ticker)
    intraday = intraday_by_ticker.get(ticker, {})
    return {
        "status": "available" if quote is not None and bool(_value(quote, "ok")) else "unavailable",
        "price": _value(quote, "price"),
        "rsi": _value(quote, "rsi"),
        "drawdown_pct": _value(quote, "drawdown_pct"),
        "return_20d_pct": _value(quote, "return_20d_pct"),
        "daily_volume_ratio": _value(quote, "volume_ratio"),
        "change_pct": intraday.get("change_pct"),
        "change_5m_pct": intraday.get("change_5m_pct"),
        "change_15m_pct": intraday.get("change_15m_pct"),
        "relative_volume": intraday.get("relative_volume"),
        "relative_volume_status": intraday.get("relative_volume_status"),
        "as_of": intraday.get("as_of") or _value(quote, "market_as_of") or _value(quote, "as_of"),
        "source": intraday.get("source") or _value(quote, "source"),
    }


def _build_items(cfg, conn, news_reviews: list[dict[str, Any]],
                 quotes: dict[str, Any], intraday_by_ticker: dict[str, dict[str, Any]],
                 *, now: datetime) -> list[dict[str, Any]]:
    settings = cfg.agent_system_cfg.get("discovery_scout", {})
    maximum_age = max(float(settings.get("max_news_age_minutes", 1080)), 1.0)
    allowed_tiers = {str(value) for value in settings.get(
        "allowed_source_tiers", ["official", "trusted", "secondary"]
    )}
    minimum_score = float(settings.get("min_deterministic_score", 25))
    best: dict[str, dict[str, Any]] = {}
    for source in news_reviews:
        ticker = str(source.get("ticker") or "").upper()
        headline = str(source.get("headline") or "").strip()
        if not ticker or not headline:
            continue
        provider_name = str(source.get("ingest_provider") or "").lower()
        publisher_name = str(source.get("source") or "").lower()
        if ((provider_name == "yfinance" or publisher_name in {"yahoo", "yahoo finance"})
                and not news_service.headline_matches_ticker(headline, ticker)):
            continue
        tier = str(source.get("source_tier") or news_service.source_tier(
            str(source.get("source") or ""), cfg.news_cfg
        ))
        if tier not in allowed_tiers:
            continue
        quality = news_service.freshness(
            source.get("published_at"), now=now, max_age_minutes=maximum_age
        )
        item = {
            "ticker": ticker,
            "analysis_ticker": source.get("analysis_ticker") or ticker,
            "headline": headline,
            "source": source.get("source"),
            "ingest_provider": source.get("ingest_provider"),
            "source_tier": tier,
            "url": source.get("url"),
            "published_at": quality.get("published_at") or source.get("published_at"),
            "freshness_status": quality["status"],
            "age_minutes": quality.get("age_minutes"),
            "event_type": source.get("event_type") or "unknown",
            "event_strength": source.get("event_strength") or "low",
            "sentiment": source.get("sentiment") or "unknown",
            "catalyst_quality": source.get("catalyst_quality") or "unknown",
            "already_priced_in": source.get("already_priced_in") or "unknown",
            "summary": str(source.get("summary") or "")[:1000],
            "red_flags": _compact_records(
                source.get("red_flags") or source.get("red_flags_json"), limit=8
            ),
            "corroborating_sources": _compact_records(
                source.get("corroborating_sources"), limit=5
            ),
            "allowed_modes": _allowed_modes(cfg, conn, source),
            "market": _market_context(ticker, quotes, intraday_by_ticker),
            "relevance": source.get("relevance"),
            "discovery_priority": source.get("discovery_priority"),
            "discovery_stage": source.get("discovery_stage"),
            "business_change": _compact_business_change(source.get("business_change")),
            "evidence_registry": _compact_records(source.get("evidence_registry"), limit=6),
            "data_gaps": _compact_records(source.get("data_gaps"), limit=8),
        }
        item["deterministic_score"] = _deterministic_score(item)
        if item["deterministic_score"] < minimum_score and str(item["sentiment"]) != "negative":
            continue
        current = best.get(ticker)
        if current is None or item["deterministic_score"] > current["deterministic_score"]:
            best[ticker] = item
    maximum = max(int(settings.get("max_input_candidates_per_run", 24)), 1)
    return sorted(best.values(), key=lambda row: -row["deterministic_score"])[:maximum]


def _clamp(cfg, item: dict[str, Any], output: dict[str, Any]) -> dict[str, Any]:
    settings = cfg.agent_system_cfg.get("discovery_scout", {})
    allowed = set(item["allowed_modes"])
    decision = str(output["decision"])
    mode = str(output["recommended_mode"])
    if mode not in allowed and mode != "portfolio_review":
        mode = next(iter(allowed)) if allowed else "portfolio_review"

    sentiment = str(item.get("sentiment") or "unknown")
    tier = str(item.get("source_tier") or "secondary")
    fresh = item.get("freshness_status") == "fresh"
    corroborated = bool(item.get("corroborating_sources"))
    if sentiment == "negative":
        decision, mode = "RISK_REVIEW", "portfolio_review"
    elif not fresh:
        decision = "IGNORE"
    elif str(item.get("event_type")) in {"noise", "unknown"}:
        decision = "IGNORE"
    elif str(item.get("already_priced_in")) == "likely" and decision == "RESEARCH_NOW":
        decision = "WATCH"
    elif tier == "secondary" and not corroborated and decision == "RESEARCH_NOW":
        decision = "WATCH"
    elif (float(item["deterministic_score"]) < float(settings.get("min_research_score", 45))
          or float(output["priority_score"]) < float(settings.get("min_research_priority", 60))
          or float(output["confidence"]) < float(settings.get("min_research_confidence", 55))):
        if decision == "RESEARCH_NOW":
            decision = "WATCH"

    verified = bool(
        decision == "RESEARCH_NOW"
        and tier in {"official", "trusted"}
        and fresh
        and sentiment == "positive"
        and str(item.get("event_strength")) in {"medium", "high"}
        and str(item.get("catalyst_quality")) in {"medium", "strong"}
        and str(item.get("already_priced_in")) != "likely"
    )
    status = {
        "RESEARCH_NOW": "RESEARCH_QUEUED",
        "WATCH": "WATCHING",
        "IGNORE": "DATA_BLOCKED" if not fresh else "IGNORED",
        "RISK_REVIEW": "RISK_REVIEW",
    }[decision]
    normalized = dict(output)
    normalized.update({"decision": decision, "recommended_mode": mode})
    return {
        **item,
        **normalized,
        "status": status,
        "verified_catalyst": verified,
        "fingerprint": _fingerprint(item, mode),
        "evidence": item,
        "output": normalized,
    }


def discover(cfg, conn, runner, news_reviews: list[dict[str, Any]],
             quotes: dict[str, Any], intraday_by_ticker: dict[str, dict[str, Any]] | None = None,
             *, now: datetime | None = None) -> dict[str, Any]:
    settings = cfg.agent_system_cfg.get("discovery_scout", {})
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    inputs = _build_items(
        cfg, conn, news_reviews, quotes, intraday_by_ticker or {}, now=current
    )
    if not inputs:
        return {"status": "no_items", "selected": [], "all": [], "calls": 0,
                "cost_usd": 0.0}

    batch_size = max(1, min(int(settings.get("batch_size", 12)), 16))
    max_calls = max(int(settings.get("max_calls_per_run", 2)), 1)
    max_payload_chars = max(int(settings.get("max_payload_chars", 18000)), 2000)
    ttl = float(cfg.agent_system_cfg.get("cache_ttl_hours", {}).get(AGENT_NAME, 2))
    outputs: list[dict[str, Any]] = []
    calls = 0
    successful_calls = 0
    cached_batches = 0
    terminal_status: str | None = None
    terminal_error: str | None = None
    cost = 0.0
    # Source evidence may be much denser than an ordinary headline. Split by
    # serialized payload size as well as count, so one long SEC/IR bundle
    # cannot exhaust the model prompt budget and masquerade as an applied run.
    batches: list[list[dict[str, Any]]] = []
    batch: list[dict[str, Any]] = []
    batch_chars = 2
    for item in inputs:
        item_chars = len(json.dumps(item, ensure_ascii=False, default=str))
        if batch and (len(batch) >= batch_size or batch_chars + item_chars > max_payload_chars):
            batches.append(batch)
            batch, batch_chars = [], 2
        batch.append(item)
        batch_chars += item_chars
    if batch:
        batches.append(batch)

    for batch in batches:
        if calls >= max_calls:
            break
        payload = {"items": batch}
        cached = agent_storage.cached_agent_output(
            conn, AGENT_NAME, "__batch__", "discovery", ttl, payload
        )
        agent_run_id: int | None = None
        if cached is None:
            result = runner.run(
                agent_name=AGENT_NAME, task_type="discovery_triage", prompt_file=PROMPT,
                payload=payload, schema_model=DiscoveryScoutOutput, max_tokens=1800,
                ticker="__batch__", mode="discovery",
            )
            calls += 1
            cost += result.cost_usd
            if not result.ok or not result.data:
                terminal_status = result.status
                terminal_error = result.error
                if result.status in {"budget_exceeded", "missing_api_key"}:
                    break
                continue
            model_items = result.data["candidates"]
            agent_run_id = result.agent_run_id
            successful_calls += 1
        else:
            model_items = cached["candidates"]
            cached_batches += 1
            agent_storage.save_cached_agent_use(
                conn, run_id=getattr(runner, "run_id", None),
                job_name=getattr(runner, "job_name", None),
                agent_name=AGENT_NAME, ticker="__batch__", mode="discovery",
                input_data=payload, output_data=cached,
            )

        allowed = {item["ticker"]: item for item in batch}
        returned: set[str] = set()
        for model_item in model_items:
            ticker = str(model_item.get("ticker") or "").upper()
            source = allowed.get(ticker)
            if source is None or ticker in returned:
                continue
            returned.add(ticker)
            candidate = _clamp(cfg, source, model_item)
            agent_storage.save_discovery_scout_candidate(
                conn, candidate, run_id=runner.run_id, job_name=runner.job_name,
                source_agent_run_id=agent_run_id, ttl_hours=float(settings.get("candidate_ttl_hours", 18)),
            )
            outputs.append(candidate)
        for ticker, source in allowed.items():
            if ticker in returned:
                continue
            omitted = {
                "ticker": ticker, "decision": "IGNORE",
                "recommended_mode": "portfolio_review",
                "priority_score": 0.0, "confidence": 0.0,
                "time_horizon": "unknown",
                "catalyst_assessment": "Agent omitted this input",
                "thesis": "No research escalation was returned",
                "key_risks": ["incomplete scout output"],
                "requires_opening_confirmation": True,
            }
            candidate = _clamp(cfg, source, omitted)
            agent_storage.save_discovery_scout_candidate(
                conn, candidate, run_id=runner.run_id, job_name=runner.job_name,
                source_agent_run_id=agent_run_id, ttl_hours=float(settings.get("candidate_ttl_hours", 18)),
            )
            outputs.append(candidate)

    shortlist_limit = max(int(settings.get("shortlist_limit", 6)), 1)
    selected = sorted(
        (item for item in outputs if item["status"] == "RESEARCH_QUEUED"),
        key=lambda row: (-float(row["priority_score"]), -float(row["deterministic_score"])),
    )[:shortlist_limit]
    if successful_calls:
        status = "partial" if terminal_status else "applied"
    elif cached_batches:
        status = "partial" if terminal_status else "cached"
    elif terminal_status:
        status = terminal_status
    else:
        status = "no_result"
    return {
        "status": status,
        "selected": selected,
        "all": outputs,
        "calls": calls,
        "cost_usd": round(cost, 6),
        "input_count": len(inputs),
        "successful_calls": successful_calls,
        "cached_batches": cached_batches,
        "error": terminal_error,
    }
