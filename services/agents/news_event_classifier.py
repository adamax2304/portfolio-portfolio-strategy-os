"""Batch classifier for already-deduped, top-N news headlines."""
from __future__ import annotations

import time
from typing import Any

from services import agent_storage
from services.agent_schemas import NewsEventClassifierOutput

AGENT_NAME = "news_event_classifier"
PROMPT = "prompts/agents/news_event_classifier.md"
_ACQUISITION_TERMS = (
    " acquisition", " acquire", " acquires", " acquired", " merger",
    " takeover", " tender offer", " all-cash transaction",
)


def _input_item(item: dict[str, Any]) -> dict[str, Any]:
    return {k: item.get(k) for k in
            ("ticker", "headline", "source", "source_tier", "url", "published_at",
             "relevance", "sentiment", "sector", "economics", "metrics")
            if item.get(k) is not None}


def _enforce_headline_taxonomy(review: dict[str, Any], headline: str) -> None:
    """Correct a narrow, objective taxonomy error before persistence.

    An announced company acquisition is not a broad macro event. This does not
    create a trade or upgrade the catalyst; it only keeps later event analytics
    honest if the model ignored the classifier instruction.
    """
    text = f" {headline.lower()} "
    acquisition_language = (
        any(term in text for term in _ACQUISITION_TERMS)
        or (" to buy " in text and (" deal" in text or "transaction" in text or "$" in headline))
    )
    if review.get("event_type") == "macro" and acquisition_language:
        review["event_type"] = "acquisition"
        flag = "event taxonomy normalized from macro to acquisition"
        if flag not in review["red_flags"]:
            review["red_flags"].append(flag)
    flags = [str(flag).lower() for flag in review.get("red_flags", [])]
    non_event = any(
        "ticker mismatch" in flag or "not directly about" in flag
        or "generic sector piece" in flag or "no concrete event" in flag
        for flag in flags
    )
    if non_event:
        review["event_type"] = "noise"
        review["event_strength"] = "low"
        review["catalyst_quality"] = "weak"
        review["affected_modes"] = []


def classify(cfg, conn, runner, news_items: list[dict[str, Any]], *,
             process_all: bool = False, bounded: bool = False,
             request_timeout_seconds: float | None = None,
             deadline_seconds: float | None = None,
             max_timeout_failures: int | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    ttl = float(cfg.agent_system_cfg.get("cache_ttl_hours", {}).get(AGENT_NAME, 24))
    reviews: list[dict[str, Any]] = []
    fresh: list[dict[str, Any]] = []
    for item in news_items:
        ticker = str(item.get("ticker") or "").upper()
        headline = str(item.get("headline") or "")
        cached = agent_storage.cached_news_review(conn, ticker, headline, ttl) if ticker and headline else None
        if cached:
            reviews.append(cached)
        elif ticker and headline:
            fresh.append(item)

    batch_size = max(1, min(int(cfg.agent_system_cfg.get("news_classifier_batch_size", 8)), 12))
    # A configured zero means no *daily* count cap.  The classifier still
    # needs a small per-invocation ceiling when it is not explicitly asked to
    # process every supplied item; otherwise disabling the daily cap would
    # accidentally disable classification altogether.
    daily_limit = int(
        cfg.agent_system_cfg.get("daily_agent_limits", {}).get(AGENT_NAME, 3)
    )
    max_calls = (
        max(1, (len(fresh) + batch_size - 1) // batch_size)
        if process_all else min(3, daily_limit) if daily_limit > 0 else 3
    )
    if bounded:
        swing_cfg = getattr(cfg, "speculative_swing_cfg", {}) or {}
        max_calls = min(max_calls, max(int(swing_cfg.get("news_classifier_max_calls", 3)), 1))
    calls = 0
    cost = 0.0
    timeout_failures = 0
    consecutive_timeout_failures = 0
    circuit_open = False
    for offset in range(0, len(fresh), batch_size):
        if calls >= max_calls:
            break
        if circuit_open:
            break
        if (deadline_seconds is not None
                and time.perf_counter() - started >= float(deadline_seconds)):
            break
        batch = fresh[offset:offset + batch_size]
        allowed = {(str(item["ticker"]).upper(), str(item["headline"])): item for item in batch}
        swing_cfg = getattr(cfg, "speculative_swing_cfg", {}) or {}
        configured_timeout = (
            request_timeout_seconds
            if request_timeout_seconds is not None else
            float(swing_cfg.get("news_agent_request_timeout_seconds", 25))
            if bounded else None
        )
        if deadline_seconds is not None:
            remaining = max(
                float(deadline_seconds) - (time.perf_counter() - started), 0.1
            )
            configured_timeout = min(float(configured_timeout), remaining) \
                if configured_timeout is not None else remaining
        result = runner.run(
            agent_name=AGENT_NAME,
            task_type="news_event_classification", prompt_file=PROMPT,
            payload={"items": [_input_item(item) for item in batch]},
            schema_model=NewsEventClassifierOutput, max_tokens=1500,
            max_repair_attempts=0 if bounded else None,
            allow_provider_retry=not bounded,
            request_timeout_seconds=configured_timeout,
        )
        calls += 1
        cost += result.cost_usd
        if not result.ok or not result.data:
            if str(result.status or "").lower() in {"timeout", "timed_out"}:
                timeout_failures += 1
                consecutive_timeout_failures += 1
                if (max_timeout_failures is not None
                        and consecutive_timeout_failures >= max(int(max_timeout_failures), 1)):
                    # A delayed classifier cannot consume the scan through
                    # repeated identical failures.
                    circuit_open = True
            else:
                consecutive_timeout_failures = 0
            if result.status in {"budget_exceeded", "missing_api_key"}:
                break
            continue
        consecutive_timeout_failures = 0
        seen: set[tuple[str, str]] = set()
        for review in result.data["items"]:
            key = (str(review["ticker"]).upper(), str(review["headline"]))
            source = allowed.get(key)
            if source is None or key in seen:
                continue
            seen.add(key)
            _enforce_headline_taxonomy(review, str(source.get("headline") or key[1]))
            tier = str(source.get("source_tier") or "secondary")
            if tier in {"opinion", "social"}:
                if review["event_strength"] == "high":
                    review["event_strength"] = "medium"
                if review["catalyst_quality"] == "strong":
                    review["catalyst_quality"] = "weak"
                flag = f"{tier} source; material claim requires trusted or official corroboration"
                if flag not in review["red_flags"]:
                    review["red_flags"].append(flag)
            review["ticker"] = key[0]
            agent_storage.save_news_review(conn, source, review, result.agent_run_id)
            reviews.append({**review, "url": source.get("url"),
                            "source": source.get("source"),
                            "source_tier": source.get("source_tier"),
                            "ingest_provider": source.get("ingest_provider"),
                            "published_at": source.get("published_at"),
                            "economics": source.get("economics"),
                            "metrics": source.get("metrics")})

    reviewed_keys = {
        (str(item.get("ticker") or "").upper(), str(item.get("headline") or ""))
        for item in reviews
    }
    requested_keys = {
        (str(item.get("ticker") or "").upper(), str(item.get("headline") or ""))
        for item in news_items if item.get("ticker") and item.get("headline")
    }
    unresolved = sorted(requested_keys - reviewed_keys)
    return {
        "status": "applied" if calls and reviews else ("cached" if reviews else "fallback_rules"),
        "reviews": reviews, "calls": calls, "cost_usd": round(cost, 6),
        "complete": not unresolved,
        "unresolved_tickers": sorted({ticker for ticker, _ in unresolved}),
        "unresolved_items": len(unresolved),
        "deadline_exceeded": bool(
            deadline_seconds is not None
            and time.perf_counter() - started >= float(deadline_seconds)
            and unresolved
        ),
        "timeout_failures": timeout_failures,
        "consecutive_timeout_failures": consecutive_timeout_failures,
        "circuit_open": circuit_open,
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
    }
