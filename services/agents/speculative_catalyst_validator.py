"""Veto-only validator for speculative candidates."""
from __future__ import annotations

import hashlib
import json
import time

from typing import Any

from services import agent_storage, news, trade_signals
from services.agent_context import (compact_news, compact_speculative_signal,
                                    mode_contract_for_signal)
from services.agent_schemas import SpeculativeValidatorOutput

AGENT_NAME = "speculative_catalyst_validator"
PROMPT = "prompts/agents/speculative_catalyst_validator.md"


def prefilter_candidates(cfg, candidates: list[Any], news_reviews: list[dict[str, Any]]) -> tuple[list[Any], dict[tuple[str, str], dict[str, Any]]]:
    """Remove only explicitly disproven event narratives before costly research.

    This is a deterministic evidence check, not a candidate quota and not a
    technical filter.  Missing, mixed, medium, or strong evidence remains
    eligible for the normal research/validator path.  It exists solely to
    avoid asking two analyst calls to analyse a headline already classified as
    weak/fake and priced in.
    """
    settings = (getattr(cfg, "agent_system_cfg", {}).get(
        "speculative_catalyst_precheck", {}
    ) or {})
    if not bool(settings.get("enabled", True)):
        return list(candidates), {}

    kept: list[Any] = []
    outcomes: dict[tuple[str, str], dict[str, Any]] = {}
    for signal in candidates:
        details = getattr(signal, "ai_review_details", {}) or {}
        lane = str(details.get("spec_lane") or "").upper()
        if signal.mode != "speculative" or lane == "TECHNICAL_SPEC":
            kept.append(signal)
            continue
        ticker = str(getattr(signal, "analysis_ticker", None) or signal.ticker).upper()
        relevant = [
            item for item in news_reviews
            if str(item.get("ticker") or "").upper() in {ticker, str(signal.ticker).upper()}
            and item.get("event_strength")
            and item.get("catalyst_quality")
        ]
        if not relevant:
            kept.append(signal)
            continue
        all_weak = all(
            str(item.get("event_strength") or "").lower() == "low"
            and str(item.get("catalyst_quality") or "").lower() in {"weak", "fake", "unknown"}
            for item in relevant
        )
        all_priced = all(
            str(item.get("already_priced_in") or "").lower() == "likely"
            for item in relevant
        )
        reject_weak = bool(settings.get("reject_when_all_classified_items_weak", True)) and all_weak
        reject_priced = bool(settings.get("reject_already_priced_in_without_new_evidence", True)) and all_priced
        if not (reject_weak or reject_priced):
            kept.append(signal)
            continue
        reason = (
            "all classified event evidence is low-strength with weak/fake catalyst"
            if reject_weak else
            "all classified event evidence is already priced in"
        )
        key = (str(signal.ticker).upper(), signal.mode)
        details.setdefault("decision_trace", {})["catalyst_precheck"] = {
            "verdict": "reject", "reason": reason,
            "classified_items": len(relevant),
        }
        outcomes[key] = {"verdict": "reject", "reason": reason, "stage": "deterministic_precheck"}
    return kept, outcomes


def _normalized_scenarios(scenarios: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rescale probability_pct to sum to exactly 100 (the schema only
    enforces a 95-105 tolerance for LLM rounding noise) so the stored/
    displayed values and the expected-value math never visibly disagree."""
    total = sum(float(s["probability_pct"]) for s in scenarios) or 1.0
    return [
        {**s, "probability_pct": round(float(s["probability_pct"]) / total * 100.0, 1)}
        for s in scenarios
    ]


def _expected_value_pct(scenarios: list[dict[str, Any]], entry_price: float | None) -> float | None:
    """Sum(probability x return) across scenarios — plain arithmetic in
    code, not asked of the model, so a real number used for a veto rule
    is never subject to LLM arithmetic error."""
    if not entry_price:
        return None
    ev = sum(
        float(s["probability_pct"]) / 100.0
        * (float(s["price_target"]) - entry_price) / entry_price * 100.0
        for s in scenarios
    )
    return round(ev, 2)


def _semantic_cache_key(signal: Any, relevant_news: list[dict[str, Any]],
                        brief: dict[str, Any] | None) -> str:
    """Key a catalyst read to material evidence, not a moving quote snapshot."""
    details = getattr(signal, "ai_review_details", {}) or {}
    validation = details.get("validation") or {}
    setup_fingerprint = (
        validation.get("swing_setup_fingerprint")
        or details.get("swing_setup_fingerprint")
        or (details.get("swing_context") or {}).get("fingerprint")
        or details.get("spec_lane")
    )
    stable_news = [
        {
            "url": item.get("url"), "headline": item.get("headline"),
            "published_at": item.get("published_at"),
            "event_strength": item.get("event_strength"),
            "catalyst_quality": item.get("catalyst_quality"),
            "already_priced_in": item.get("already_priced_in"),
        }
        for item in relevant_news
    ]
    stable = {
        "ticker": str(signal.ticker).upper(),
        "mode": signal.mode,
        "lane": details.get("spec_lane"),
        "direction": getattr(signal, "direction", None),
        "setup": setup_fingerprint,
        "news": stable_news,
        "brief": {
            "summary": (brief or {}).get("summary"),
            "what_changed": (brief or {}).get("what_changed"),
            "decision_support": (brief or {}).get("decision_support"),
            "confidence": (brief or {}).get("confidence"),
        },
    }
    return hashlib.sha256(json.dumps(
        stable, sort_keys=True, ensure_ascii=True, default=str
    ).encode("utf-8")).hexdigest()


def _enforce_veto_rules(review: dict[str, Any], expected_value_pct: float | None) -> dict[str, Any]:
    out = dict(review)
    out["expected_value_pct"] = expected_value_pct
    if out["exit_plan_quality"] == "missing" and out["verdict"] == "approve":
        out["verdict"] = "watch"
        out["red_flags"] = list(out["red_flags"]) + ["exit plan is missing"]
    if out["chase_risk"] == "high" and out["catalyst_quality"] in {"weak", "unknown"}:
        out["verdict"] = "reject"
    if out["liquidity_risk"] == "high":
        # This is a small manual sleeve. Liquidity remains context, but cannot
        # veto an otherwise valid setup; freshness, basis, spread, stop and
        # reward/risk are still independently enforced.
        out["red_flags"] = list(out["red_flags"]) + [
            "liquidity risk noted; informational for small manual position"
        ]
    if expected_value_pct is not None and expected_value_pct < 0 and out["verdict"] == "approve":
        # Negative expectancy is not merely an early entry. It is a failed
        # trade construction, so it must not become an armed watch.
        out["verdict"] = "reject"
        out["red_flags"] = list(out["red_flags"]) + ["negative expected value across scenarios"]
    return out


def validate(cfg, runner, candidates: list[Any], report: dict[str, Any],
             news_reviews: list[dict[str, Any]],
             briefs: dict[tuple[str, str], dict[str, Any]], *,
             request_timeout_seconds: float | None = None,
             deadline_at: float | None = None) -> tuple[list[Any], dict[str, Any]]:
    kept: list[Any] = []
    outcomes: dict[tuple[str, str], dict[str, Any]] = {}
    calls = 0
    cost = 0.0
    unresolved_tickers: list[str] = []
    for signal in candidates:
        if signal.mode != "speculative":
            kept.append(signal)
            continue
        if deadline_at is not None and time.perf_counter() >= deadline_at:
            unresolved_tickers.append(str(signal.ticker).upper())
            continue
        key = (signal.ticker.upper(), signal.mode)
        relevant_news = [n for n in news_reviews if str(n.get("ticker", "")).upper() == key[0]]
        # News Impact Scoring (v2.0): the most extreme -5..+5 read among this
        # ticker's classified items, deterministic from data already here —
        # None (not 0) when there's no classified news at all, so "no news"
        # is never confused with "confirmed neutral news".
        news_impact_score = max(
            (news.impact_score(n.get("sentiment"), n.get("event_strength")) for n in relevant_news),
            key=abs, default=None,
        )
        payload = {
            "candidate": compact_speculative_signal(signal),
            "mode_contract": mode_contract_for_signal(signal),
            "research_brief": briefs.get(key),
            "classified_news": compact_news(relevant_news, limit=10),
            "news_impact_score": news_impact_score,
            "speculative_sleeve": report.get("speculative_sleeve", {}),
            "configured_exit_rules": cfg.speculative_cfg.get("exit", cfg.speculative_cfg),
            "macro_kill_switch_active": report.get("macro_kill_switch_active", False),
            "candidate_features": report.get("_candidate_features", {}).get(
                f"{signal.mode}:{key[0]}", {}
            ),
            "whale_insider_events": report.get("_whale_insider_events", {}).get(key[0], {}),
            "upcoming_calendar_risk": report.get("_calendar_risks", {}).get(
                f"{signal.mode}:{key[0]}"
            ),
            "sec_company_facts": report.get("_sec_companyfacts", {}).get(key[0]),
            "source_quality": report.get("_source_results", {}),
        }
        payload["_semantic_cache_key"] = _semantic_cache_key(
            signal, relevant_news, briefs.get(key)
        )
        ttl = float(getattr(cfg, "agent_system_cfg", {}).get(
            "cache_ttl_hours", {}).get(AGENT_NAME, 6))
        conn = getattr(runner, "conn", None)
        review_data = (agent_storage.cached_agent_output(
            conn, AGENT_NAME, signal.ticker, signal.mode, ttl, payload
        ) if conn is not None else None)
        if review_data is None:
            is_swing = str(
                ((getattr(signal, "ai_review_details", {}) or {}).get("validation") or {}).get(
                    "spec_style"
                )
                or ((getattr(signal, "ai_review_details", {}) or {}).get(
                    "swing_setup_v1"
                ) or {}).get("style")
                or ""
            ).upper() == "SWING"
            swing_cfg = getattr(cfg, "speculative_swing_cfg", {}) or {}
            configured_timeout = (
                request_timeout_seconds
                if request_timeout_seconds is not None else
                float(swing_cfg.get("agent_request_timeout_seconds", 35))
                if is_swing else None
            )
            if deadline_at is not None:
                remaining = max(deadline_at - time.perf_counter(), 0.1)
                configured_timeout = min(float(configured_timeout), remaining) \
                    if configured_timeout is not None else remaining
            result = runner.run(
                agent_name=AGENT_NAME, task_type="speculative_catalyst_analysis", prompt_file=PROMPT,
                payload=payload, schema_model=SpeculativeValidatorOutput, max_tokens=1200,
                ticker=signal.ticker, mode=signal.mode,
                max_repair_attempts=0 if is_swing else None,
                allow_provider_retry=not is_swing,
                request_timeout_seconds=configured_timeout,
            )
            calls += 1
            cost += result.cost_usd
            if not result.ok or not result.data:
                if request_timeout_seconds is None and not is_swing:
                    kept.append(signal)
                else:
                    unresolved_tickers.append(str(signal.ticker).upper())
                continue
            review_data = result.data
        scenarios = _normalized_scenarios(review_data.get("scenarios") or [])
        # Recomputed fresh every time (even for a cached review_data) against
        # this signal's *current* entry_price — price may have moved since a
        # cached response was written, so a stale entry_price must never be
        # trusted for a live veto decision.
        expected_value_pct = _expected_value_pct(scenarios, signal.entry_price)
        review = _enforce_veto_rules(review_data, expected_value_pct)
        review["scenarios"] = scenarios
        review["news_impact_score"] = news_impact_score
        outcomes[key] = review
        if review["verdict"] == "approve":
            signal.ai_verdict = "approve"
            signal.ai_reason = review["reason"]
            signal.ai_red_flags = list(review["red_flags"])
            signal.ai_review_details.update({
                "catalyst_quality": review["catalyst_quality"],
                "chase_risk": review["chase_risk"],
                "liquidity_risk": review["liquidity_risk"],
                "exit_plan_quality": review["exit_plan_quality"],
            })
            signal.bull_case = list(review.get("bull_case") or [])
            signal.bear_case = list(review.get("bear_case") or [])
            signal.scenarios = list(review["scenarios"])
            signal.expected_value_pct = review["expected_value_pct"]
            signal.news_impact_score = review["news_impact_score"]
            kept.append(signal)
        elif review["verdict"] == "watch":
            # A valid setup that only needs a clearer trigger is useful to
            # see. It is sent as an ARMED WATCH, never as an executable buy.
            trade_signals.arm_watch_signal(
                cfg, signal, reason=review["reason"], source=AGENT_NAME,
                conditions=["validator red flags clear", "configured entry/exit plan confirms"],
            )
            signal.ai_red_flags = list(review.get("red_flags") or [])
            signal.ai_review_details.update({
                "catalyst_quality": review.get("catalyst_quality"),
                "chase_risk": review.get("chase_risk"),
                "liquidity_risk": review.get("liquidity_risk"),
                "exit_plan_quality": review.get("exit_plan_quality"),
            })
            kept.append(signal)
    return kept, {
        "outcomes": outcomes, "calls": calls, "cost_usd": round(cost, 6),
        "unresolved_tickers": unresolved_tickers,
        "status": "partial" if unresolved_tickers else "applied",
    }
