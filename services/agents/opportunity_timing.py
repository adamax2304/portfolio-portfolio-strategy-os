"""Entry-quality gate that may only keep or downgrade OPPORTUNITY signals."""
from __future__ import annotations

from typing import Any

from services import agent_storage, trade_signals
from services.agent_context import compact_opportunity_signal, mode_contract, signal_dict
from services.agent_schemas import OpportunityTimingOutput

AGENT_NAME = "opportunity_timing"
PROMPT = "prompts/agents/opportunity_timing.md"


def review(cfg, runner, candidates: list[Any], quotes: dict[str, Any],
           catalyst_reviews: dict[tuple[str, str], dict[str, Any]],
           report: dict[str, Any] | None = None) \
        -> tuple[list[Any], dict[str, Any]]:
    kept: list[Any] = []
    outcomes: dict[tuple[str, str], dict[str, Any]] = {}
    calls = 0
    cost = 0.0
    unresolved_tickers: list[str] = []
    statuses: list[str] = []
    for signal in candidates:
        if signal.mode != "opportunity":
            kept.append(signal)
            continue
        key = (signal.ticker.upper(), signal.mode)
        mandatory = bool((getattr(signal, "ai_review_details", {}) or {}).get(
            "mandatory_agent_review"
        ))
        catalyst = catalyst_reviews.get(key)
        if catalyst and catalyst.get("verdict") == "weakens":
            reason = catalyst.get("reason", "Opportunity thesis weakened.")
            outcomes[key] = {
                "verdict": "watch", "confidence": catalyst.get("confidence"),
                "reason": reason,
            }
            trade_signals.arm_watch_signal(
                cfg, signal, reason=reason, source=AGENT_NAME,
                conditions=["fresh catalyst or valuation evidence improves", "technical reversal confirms"],
            )
            kept.append(signal)
            continue
        quote = quotes.get(signal.ticker) or quotes.get(signal.ticker.upper())
        quote_payload = {}
        for field in ("price", "rsi", "ma20", "ma50", "ma200", "drawdown_pct",
                      "high_52w", "low_52w"):
            value = quote.get(field) if isinstance(quote, dict) else getattr(quote, field, None)
            if value is not None:
                quote_payload[field] = value
        payload = {"candidate": signal_dict(signal), "mode_contract": mode_contract(signal.mode),
                   "technicals": quote_payload,
                   "catalyst_valuation_review": catalyst}
        bundle = (report or {}).get("_opportunity_research_bundles", {}).get(key[0]) or {}
        if bundle:
            from services import opportunity_research
            compact = opportunity_research.compact_bundle(bundle, review=True)
            payload = {
                "candidate": compact_opportunity_signal(signal),
                "mode_contract": mode_contract(signal.mode),
                "entry_timing": compact.get("entry_timing"),
                "as_of": compact.get("as_of"),
                "research_completeness": compact.get("research_completeness"),
                "web_research": ({"status": bundle["web_research"].get("status")}
                                 if isinstance(bundle.get("web_research"), dict)
                                 and bundle["web_research"].get("status") else None),
                "price_response": compact.get("price_response"),
                "event_context": compact.get("business_change_summary"),
                "hard_gates": compact.get("hard_gates"),
                "evidence_registry": compact.get("evidence_registry", []),
                "grounding_required": True,
                "catalyst_valuation_review": catalyst,
            }
        ttl = float(getattr(cfg, "agent_system_cfg", {}).get(
            "cache_ttl_hours", {}).get(AGENT_NAME, 12))
        conn = getattr(runner, "conn", None)
        review_data = (agent_storage.cached_agent_output(
            conn, AGENT_NAME, signal.ticker, signal.mode, ttl, payload
        ) if conn is not None else None)
        if review_data is None:
            result = runner.run(
                agent_name=AGENT_NAME, task_type="opportunity_timing_analysis", prompt_file=PROMPT,
                payload=payload, schema_model=OpportunityTimingOutput, max_tokens=1600,
                ticker=signal.ticker, mode=signal.mode,
            )
            calls += 1
            cost += result.cost_usd
            statuses.append(str(result.status or "unknown"))
            if not result.ok or not result.data:
                unresolved_tickers.append(signal.ticker.upper())
                if mandatory:
                    reason = "Mandatory opportunity timing review was unavailable"
                    outcomes[key] = {
                        "verdict": "watch", "confidence": None,
                        "reason": reason,
                    }
                    trade_signals.arm_watch_signal(
                        cfg, signal, reason=reason, source=AGENT_NAME,
                        conditions=["fresh timing review succeeds"],
                    )
                    kept.append(signal)
                else:
                    kept.append(signal)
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
        state = review_data["recommended_signal_state"]
        outcomes[key] = {
            **review_data, "verdict": state, "confidence": review_data["confidence"],
        }
        signal.ai_review_details["opportunity_timing"] = review_data
        if state == "send":
            catalyst_quality = str((catalyst or {}).get("catalyst_quality") or "unknown")
            valuation_view = str((catalyst or {}).get("valuation_view") or "unclear")
            risk_reward = str(review_data.get("risk_reward_view") or "unknown")
            # Weak semantic support can remain visible, but arm_watch_signal
            # enforces the deterministic evidence floor before preserving a
            # capital-bearing ARMED WATCH.
            if (catalyst_quality in {"weak", "none", "unknown"}
                    and valuation_view == "unclear" and risk_reward == "unknown"):
                reason = review_data["reason"] + " Await fresher catalyst or clearer risk/reward."
                outcomes[key].update({"verdict": "watch", "reason": reason})
                trade_signals.arm_watch_signal(
                    cfg, signal, reason=reason, source=AGENT_NAME,
                    conditions=["fresh catalyst or valuation confirmation", "price holds support or reclaims confirmation level"],
                )
            kept.append(signal)
        elif state == "watch":
            trade_signals.arm_watch_signal(
                cfg, signal, reason=review_data["reason"], source=AGENT_NAME,
            )
            kept.append(signal)
    return kept, {
        "outcomes": outcomes,
        "calls": calls,
        "cost_usd": round(cost, 6),
        "status": "partial" if unresolved_tickers else "ok",
        "unresolved_tickers": sorted(set(unresolved_tickers)),
        "request_statuses": statuses,
    }
