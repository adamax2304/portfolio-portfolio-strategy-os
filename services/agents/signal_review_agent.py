"""Final DeepSeek second opinion with hard ticker/mode/amount clamps."""
from __future__ import annotations

import time
from typing import Any

from services import agent_storage, trade_signals
from services.agent_context import (build_shared, compact_opportunity_signal,
                                    compact_research_brief, compact_speculative_signal,
                                    compact_core_signal, mode_contract_for_signal)
from services.agent_schemas import SignalReviewOutput

AGENT_NAME = "signal_review_agent"
PROMPT = "prompts/agents/signal_review_agent.md"


def apply_decisions(candidates: list[Any], decisions: list[dict[str, Any]]) -> tuple[list[Any], dict]:
    """Apply only matching decisions; never add, flip mode, or increase amount."""
    by_key = {(str(d.get("ticker", "")).upper(), d.get("mode")): d for d in decisions}
    kept: list[Any] = []
    outcomes: dict[tuple[str, str], dict[str, Any]] = {}

    def arm_without_increasing(signal, reason: str) -> None:
        amount_before = float(signal.amount_usd or 0.0)
        trade_signals.arm_watch_signal(None, signal, reason=reason, source=AGENT_NAME)
        if signal.mode == "core":
            deterministic_max = (getattr(signal, "core_portfolio_context", {}) or {}).get(
                "deterministic_max_amount_usd"
            )
            cap = amount_before
            if deterministic_max is not None:
                cap = min(cap, float(deterministic_max))
            signal.amount_usd = round(max(cap, 0.0), 2)

    for signal in candidates:
        key = (signal.ticker.upper(), signal.mode)
        decision = by_key.get(key)
        if decision is None:
            # A successful structured review must explicitly approve every
            # proposed buy. Silence is not approval; transport/model failure
            # is handled by review()'s rules-only fallback instead.
            outcomes[key] = {
                "verdict": "watch",
                "reason": "AI review omitted an explicit decision",
                "confidence": None,
            }
            arm_without_increasing(signal, "AI review omitted an explicit decision")
            kept.append(signal)
            continue
        verdict = decision["decision"]
        if decision.get("human_review_required"):
            verdict = "watch"
        # A prior stage deliberately armed this candidate. The final LLM may
        # add context, but cannot turn a waiting setup into a BUY without a
        # newly rebuilt rule candidate on a later scan.
        if signal.action == "armed_watch" and verdict == "send":
            verdict = "watch"
        if signal.mode in {"core", "opportunity"} and verdict == "send":
            context = (getattr(signal, "core_portfolio_context", {}) or {}) if signal.mode == "core" \
                else (getattr(signal, "ai_review_details", {}) or {})
            deterministic_max = context.get("deterministic_max_amount_usd")
            requested = decision.get("adjusted_amount_usd")
            unsafe_increase = (
                isinstance(requested, (int, float))
                and (
                    float(requested) > float(signal.amount_usd or 0) + 0.001
                    or (deterministic_max is not None
                        and float(requested) > float(deterministic_max) + 0.001)
                )
            )
            hard_block = signal.mode == "core" and (
                str(context.get("thesis_status") or "UNKNOWN").upper() == "BROKEN"
                or bool(context.get("consistency_errors"))
            )
            if unsafe_increase or hard_block:
                verdict = "watch"
                decision["reason"] = (
                    "Reviewer attempted to exceed the deterministic capital-safety envelope"
                    if unsafe_increase else
                    "Deterministic CORE safety gate cannot be overridden by LLM review"
                )
        outcomes[key] = {
            "verdict": verdict,
            "reason": decision["reason"],
            "confidence": decision.get("adjusted_confidence"),
        }
        if verdict == "watch":
            arm_without_increasing(signal, decision["reason"])
            signal.ai_red_flags = list(decision.get("red_flags") or [])
            signal.ai_review_details["review_confidence"] = decision.get("adjusted_confidence")
            signal.ai_review_details["human_review_required"] = bool(
                decision.get("human_review_required", False)
            )
            confidence = decision.get("adjusted_confidence")
            if isinstance(confidence, (int, float)) and 0 <= float(confidence) <= 100:
                signal.confidence = min(float(signal.confidence), float(confidence))
            kept.append(signal)
            continue
        if verdict != "send":
            continue
        amount = decision.get("adjusted_amount_usd")
        if isinstance(amount, (int, float)) and 0 < float(amount) < signal.amount_usd:
            signal.amount_usd = float(amount)
        confidence = decision.get("adjusted_confidence")
        if isinstance(confidence, (int, float)) and 0 <= float(confidence) <= 100:
            signal.confidence = min(signal.confidence, float(confidence))
        signal.ai_verdict = "send"
        signal.ai_reason = decision["reason"]
        signal.ai_red_flags = list(decision.get("red_flags") or [])
        signal.ai_review_details["human_review_required"] = bool(
            decision.get("human_review_required", False)
        )
        signal.ai_review_details["review_confidence"] = decision.get("adjusted_confidence")
        signal.debate_verdict = decision.get("debate_verdict")
        kept.append(signal)
    return kept, outcomes


def review(cfg, runner, candidates: list[Any], report: dict[str, Any],
           news_reviews: list[dict[str, Any]],
           briefs: dict[tuple[str, str], dict[str, Any]],
           spec_debate: dict[tuple[str, str], dict[str, Any]] | None = None,
           request_timeout_seconds: float | None = None,
           ) -> tuple[list[Any], dict[str, Any]]:
    spec_debate = spec_debate or {}
    context = build_shared(
        run_id=runner.run_id, job_name=runner.job_name, report=report,
        candidates=candidates, news_events=news_reviews,
        research_briefs=[
            row for row in (compact_research_brief(value) for value in briefs.values())
            if row is not None
        ],
    )
    payload = context.as_dict()
    relevant_tickers = {signal.ticker.upper() for signal in candidates}
    payload["company_facts"] = {
        ticker: {
            key: value.get(key) for key in list(value)[:24]
            if key != "_history"
        } if isinstance(value, dict) else value
        for ticker, value in (payload.get("company_facts") or {}).items()
        if str(ticker).upper() in relevant_tickers
    }
    payload["news_events"] = [
        item for item in (payload.get("news_events") or [])
        if str(item.get("ticker") or "").upper() in relevant_tickers
    ][:6]
    payload["research_briefs"] = [
        item for item in (payload.get("research_briefs") or [])
        if str(item.get("ticker") or "").upper() in relevant_tickers
    ][:len(relevant_tickers)]
    payload["recent_outcomes"] = [
        item for item in (payload.get("recent_outcomes") or [])
        if str(item.get("ticker") or "").upper() in relevant_tickers
    ][:6]
    payload["source_quality"] = {
        key: ({"status": value.get("status"), "error": value.get("error")}
              if isinstance(value, dict) else value)
        for key, value in (payload.get("source_quality") or {}).items()
    }
    sector_weights = payload.pop("sector_weights", [])
    core_budget = payload.pop("budget", {})
    scoped_candidates: list[dict[str, Any]] = []
    for signal in candidates:
        candidate = (
            compact_opportunity_signal(signal) if signal.mode == "opportunity" else
            compact_speculative_signal(signal) if signal.mode == "speculative" else
            compact_core_signal(signal)
        )
        candidate["mode_contract"] = mode_contract_for_signal(signal)
        if signal.mode == "core":
            candidate["core_allocation_context"] = [
                row for row in sector_weights if row.get("sector") == signal.sector
            ]
            candidate["lane_budget_context"] = core_budget
            core = candidate.get("core_portfolio_context") or {}
            allocation = (candidate["core_allocation_context"] or [{}])[0]
            facts = {
                "candidate.ticker": candidate.get("ticker"),
                "candidate.mode": candidate.get("mode"),
                "candidate.sector": candidate.get("sector"),
                "candidate.amount_usd": candidate.get("amount_usd"),
                "candidate.entry_price": candidate.get("entry_price"),
                "mode_contract.purpose": candidate["mode_contract"].get("purpose"),
            }
            for key in (
                "asset_kind", "asset_role", "current_allocation_pct",
                "target_allocation_pct", "rsi", "price", "valuation_status",
                "data_freshness", "monthly_remaining_budget_usd",
            ):
                facts[f"core_portfolio_context.{key}"] = core.get(key)
            for key in ("sector", "actual_pct", "target_pct", "delta", "status"):
                facts[f"core_allocation_context.{key}"] = allocation.get(key)
            candidate["review_bundle"] = {
                "evidence_registry": [
                    {"evidence_id": key, "field_state": "AVAILABLE", "value": value}
                    for key, value in facts.items() if value is not None
                ],
            }
        elif signal.mode == "opportunity":
            from services import opportunity_research
            bundle = report.get("_opportunity_research_bundles", {}).get(
                signal.ticker.upper()
            ) or {}
            candidate["lane_budget_context"] = {
                "lane": "opportunity",
                "proposed_amount_usd": signal.amount_usd,
                "hard_budget_gate": "already_passed",
            }
            candidate["review_bundle"] = opportunity_research.compact_bundle(
                bundle, review=True
            ) if bundle else {}
        else:
            candidate["lane_budget_context"] = {
                "lane": "independent_speculative_pool",
                "proposed_amount_usd": signal.amount_usd,
                "hard_budget_gate": "already_passed",
            }
            debate = spec_debate.get((signal.ticker.upper(), signal.mode))
            if debate:
                candidate["debate_context"] = {
                    "bull_case": debate.get("bull_case"),
                    "bear_case": debate.get("bear_case"),
                    "validator_verdict": debate.get("verdict"),
                    "validator_reason": debate.get("reason"),
                    "scenarios": debate.get("scenarios"),
                    "expected_value_pct": debate.get("expected_value_pct"),
                    "news_impact_score": debate.get("news_impact_score"),
                }
        scoped_candidates.append(candidate)
    payload["candidates"] = scoped_candidates
    payload["mode_separation_rule"] = (
        "Evaluate each candidate only under its own mode_contract. Core allocation gaps "
        "must never justify opportunity or speculative decisions."
    )
    payload["shortlist_selection_rule"] = (
        "Review every candidate independently. A lower-ranked candidate may be send when "
        "a higher-ranked candidate in the same mode is watch/reject. Do not impose a "
        "count quota; every independently qualified supplied candidate may pass."
    )
    # The same market evidence should not oscillate from WATCH to SEND merely
    # because pre-market and event-trigger jobs have different run ids. Cache
    # the normalized batch input; any price/news/fundamental change naturally
    # changes this payload and causes a fresh review.
    stable_payload = {k: v for k, v in payload.items() if k not in {"run_id", "job_name", "date"}}
    conn = getattr(runner, "conn", None)
    cached = (agent_storage.cached_agent_output(
        conn, AGENT_NAME, "__batch__", "batch",
        float(getattr(cfg, "agent_system_cfg", {}).get("cache_ttl_hours", {}).get(AGENT_NAME, 6)),
        stable_payload,
    ) if conn is not None else None)
    if cached is not None:
        if conn is not None:
            agent_storage.save_cached_agent_use(
                conn, run_id=getattr(runner, "run_id", None),
                job_name=getattr(runner, "job_name", None),
                agent_name=AGENT_NAME, ticker="__batch__", mode="batch",
                input_data=stable_payload, output_data=cached,
            )
        kept, outcomes = apply_decisions(candidates, cached["decisions"])
        return kept, {"applied": True, "outcomes": outcomes, "calls": 0,
                      "cost_usd": 0.0, "status": "cached",
                      "market_context": cached["market_context"]}
    swing_only = bool(candidates) and all(
        str(((getattr(signal, "ai_review_details", {}) or {}).get("validation") or {}).get(
            "spec_style"
        ) or ((getattr(signal, "ai_review_details", {}) or {}).get("swing_setup_v1") or {}).get(
            "style"
        ) or "").upper() == "SWING"
        for signal in candidates
    )
    swing_cfg = getattr(cfg, "speculative_swing_cfg", {}) or {}
    result = runner.run(
        agent_name=AGENT_NAME, task_type="trade_signal_review", prompt_file=PROMPT,
        payload=stable_payload, schema_model=SignalReviewOutput,
        # Reasoning-capable providers count hidden reasoning in the completion
        # allowance. A 1.5k cap repeatedly truncated even two concise
        # Opportunity decisions, so keep the structured response bounded by
        # schema while allowing enough headroom to finish it.
        max_tokens=(2000 if swing_only else 2400),
        ticker="__batch__", mode="batch",
        max_repair_attempts=0 if swing_only else None,
        allow_provider_retry=(not swing_only and request_timeout_seconds is None),
        request_timeout_seconds=(
            request_timeout_seconds
            if request_timeout_seconds is not None else
            float(swing_cfg.get("agent_request_timeout_seconds", 35))
            if swing_only else None
        ),
    )
    if not result.ok or not result.data:
        if result.status in {"model_disagreement", "review_unavailable"}:
            reason = (
                "MODEL_DISAGREEMENT: independent financial reviews materially disagree"
                if result.status == "model_disagreement" else
                "INDEPENDENT_REVIEW_UNAVAILABLE: required independent review did not complete"
            )
            outcomes = {
                (str(signal.ticker).upper(), str(signal.mode)): {
                    "verdict": "veto", "confidence": None, "reason": reason,
                }
                for signal in candidates
            }
            return [], {
                "applied": False, "outcomes": outcomes, "calls": 1,
                "cost_usd": result.cost_usd, "status": result.status,
                "blocking_review_failure": True,
                "model_disagreement": result.status == "model_disagreement",
                "unresolved_tickers": [
                    str(signal.ticker).upper() for signal in candidates
                ],
            }
        return candidates, {"applied": False, "outcomes": {}, "calls": 1,
                            "cost_usd": result.cost_usd, "status": result.status}
    kept, outcomes = apply_decisions(candidates, result.data["decisions"])
    return kept, {"applied": True, "outcomes": outcomes, "calls": 1,
                  "cost_usd": result.cost_usd, "status": "ok",
                  "market_context": result.data["market_context"]}


def review_with_recovery(
        cfg, runner, candidates: list[Any], report: dict[str, Any],
        news_reviews: list[dict[str, Any]],
        briefs: dict[tuple[str, str], dict[str, Any]],
        spec_debate: dict[tuple[str, str], dict[str, Any]] | None = None,
        request_timeout_seconds: float | None = None,
        deadline_at: float | None = None,
        max_recovery_calls: int | None = None,
        ) -> tuple[list[Any], dict[str, Any]]:
    """Retry an invalid/truncated batch one ticker at a time.

    A schema-invalid batch is not an investment verdict.  Keeping it as a
    silent partial result used to defer every candidate in the chunk, including
    otherwise clean technical setups.  A bounded per-ticker retry preserves the
    fail-closed decision boundary without imposing a candidate-count quota.
    """
    candidates = list(candidates)
    if deadline_at is not None and time.perf_counter() >= deadline_at:
        return candidates, {
            "applied": False, "outcomes": {}, "calls": 0, "cost_usd": 0.0,
            "status": "deadline_exceeded",
            "unresolved_tickers": [str(item.ticker).upper() for item in candidates],
        }

    def bounded_timeout() -> float | None:
        if deadline_at is None:
            return request_timeout_seconds
        remaining = max(deadline_at - time.perf_counter(), 0.1)
        return min(float(request_timeout_seconds), remaining) \
            if request_timeout_seconds is not None else remaining

    kept, first = review(
        cfg, runner, candidates, report, news_reviews, briefs,
        spec_debate=spec_debate,
        request_timeout_seconds=bounded_timeout(),
    )
    # An explicit independent-review conflict is an investment verdict, not a
    # malformed batch. Repeating the primary model one ticker at a time would
    # waste inference and could accidentally turn a fail-closed result into an
    # actionable signal.
    if first.get("blocking_review_failure") or first.get("status") in {
        "budget_exceeded", "missing_api_key",
    }:
        return kept, first
    if first.get("applied"):
        return kept, first

    recovered: list[Any] = []
    outcomes: dict[tuple[str, str], dict[str, Any]] = {}
    calls = int(first.get("calls") or 0)
    cost = float(first.get("cost_usd") or 0.0)
    statuses = [str(first.get("status") or "failed_batch")]
    unresolved: list[str] = []
    market_context = first.get("market_context")
    for signal in candidates:
        if max_recovery_calls is not None and len(statuses) - 1 >= max(int(max_recovery_calls), 0):
            unresolved.extend(
                str(item.ticker).upper() for item in candidates
                if str(item.ticker).upper() not in {key[0] for key in outcomes}
            )
            break
        if deadline_at is not None and time.perf_counter() >= deadline_at:
            unresolved.extend(
                str(item.ticker).upper() for item in candidates
                if str(item.ticker).upper() not in {key[0] for key in outcomes}
            )
            break
        ticker = str(signal.ticker).upper()
        debate = {
            key: value for key, value in (spec_debate or {}).items()
            if key == (ticker, signal.mode)
        }
        single_kept, single = review(
            cfg, runner, [signal], report, news_reviews, briefs,
            spec_debate=debate,
            request_timeout_seconds=bounded_timeout(),
        )
        calls += int(single.get("calls") or 0)
        cost += float(single.get("cost_usd") or 0.0)
        statuses.append(str(single.get("status") or "unknown"))
        outcomes.update(single.get("outcomes") or {})
        if single.get("market_context") is not None:
            market_context = single.get("market_context")
        if single.get("applied"):
            recovered.extend(single_kept)
        else:
            # Keep it observable but incomplete.  Callers require an applied
            # final outcome before Armed Watch can become capital-ready.
            recovered.append(signal)
            unresolved.append(ticker)
    return recovered, {
        "applied": not unresolved,
        "outcomes": outcomes,
        "calls": calls,
        "cost_usd": round(cost, 6),
        "status": "recovered_individually" if not unresolved else "partial_recovery",
        "initial_status": first.get("status"),
        "retry_statuses": statuses[1:],
        "recovered_tickers": sorted({key[0] for key in outcomes}),
        "unresolved_tickers": unresolved,
        "market_context": market_context,
    }
