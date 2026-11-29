"""Budget-gated agent orchestration helpers for all portfolio modes."""
from __future__ import annotations

from typing import Any

from services import agent_storage
from services.agent_runner import AgentRunner


def active(cfg, name: str) -> bool:
    archived_agent_modes = {
        "speculative_catalyst_validator": "momentum",
        "speculative_position_monitor": "momentum",
        "speculative_post_mortem": "momentum",
        "momentum_quality_auditor": "momentum",
        "swing_quality_auditor": "swing",
    }
    lifecycle_mode = archived_agent_modes.get(name)
    if lifecycle_mode:
        from services import mode_lifecycle
        if mode_lifecycle.is_archived(cfg, lifecycle_mode):
            return False
    return bool(cfg.agent_system_cfg.get("enabled", False)
                and cfg.agent_system_cfg.get("active_agents", {}).get(name, False))


def _mandatory_news_review(signal: Any) -> bool:
    details = getattr(signal, "ai_review_details", {}) or {}
    return bool(details.get("news_triggered") and details.get("mandatory_agent_review"))


def _spec_lane(signal: Any) -> str | None:
    details = getattr(signal, "ai_review_details", {}) or {}
    lane = details.get("spec_lane")
    return str(lane).upper() if lane else None


def _snapshot(signals: list[Any]) -> dict[tuple[str, str], tuple[float, float, float, str]]:
    return {
        (s.ticker.upper(), s.mode): (
            s.score, s.confidence, float(getattr(s, "amount_usd", 0.0)),
            str(getattr(s, "action", "watch")),
        ) for s in signals
    }


def _lane_selection_outcome(signal: Any, outcome: dict[str, Any], selected: bool):
    action = ("armed_watch" if signal.action == "armed_watch" else "send") \
        if selected else outcome.get("verdict", "reject")
    reason = None if selected else outcome.get("reason")
    suppressed = (signal.ai_review_details or {}).get("decision_trace", {}).get(
        "outbound_suppressed_reason"
    )
    if not selected and suppressed:
        return "delivery_suppressed", suppressed
    if not selected and action == "send":
        return "reject", "another higher-scored approved candidate won the lane delivery cap"
    return action, reason


def _record_stage_attribution(conn, *, run_id: int | None, job_name: str,
                              sequence_order: int, agent_name: str,
                              before_snapshot: dict[tuple[str, str], tuple[float, float, float, str]],
                              after_signals: list[Any],
                              stage_outcomes: dict[tuple[str, str], dict[str, Any]]) -> None:
    """Decision Attribution Engine (v3.0): one row per candidate for this
    pipeline stage, capturing score/confidence immediately before and after
    it ran — independent of whether the stage mutates signals in place,
    only produces an `outcomes` verdict, or filters candidates out of
    `current` entirely. Always fail-open: never raises into the pipeline."""
    after_snapshot = _snapshot(after_signals)
    for key, (score_before, confidence_before, amount_before, decision_before) in before_snapshot.items():
        ticker, mode = key
        outcome = stage_outcomes.get(key, {})
        reason = outcome.get("reason")
        verdict = outcome.get("verdict")
        if key in after_snapshot:
            score_after, confidence_after, amount_after, decision_after = after_snapshot[key]
            if (score_after == score_before and confidence_after == confidence_before
                    and amount_after == amount_before and decision_after == decision_before):
                effect = f"verdict: {verdict}" if verdict else "no change"
            else:
                effect = f"score {score_before:.0f}->{score_after:.0f}"
                if verdict:
                    effect += f" ({verdict})"
        else:
            score_after, confidence_after, amount_after, decision_after = None, None, None, "REJECT"
            effect = "removed from shortlist"
            reason = reason or "filtered out at this stage"
        if key not in after_snapshot:
            impact_type = "VETO"
        elif amount_after is not None and amount_after < amount_before:
            impact_type = "SIZE_REDUCTION"
        elif str(verdict or "").lower() in {"watch", "weakens", "downgrade"}:
            impact_type = "DOWNGRADE"
        elif reason and any(word in reason.lower() for word in ("risk", "concentration", "overlap")):
            impact_type = "RISK_FLAG"
        elif verdict or reason:
            impact_type = "CONTEXT_ONLY"
        else:
            impact_type = "NONE"
        try:
            agent_storage.save_decision_attribution(
                conn, run_id=run_id, job_name=job_name, ticker=ticker, mode=mode,
                sequence_order=sequence_order, agent_name=agent_name,
                score_before=score_before, score_after=score_after,
                confidence_before=confidence_before, confidence_after=confidence_after,
                decision_before=decision_before, decision_after=decision_after,
                amount_before=amount_before, amount_after=amount_after,
                impact_type=impact_type, decision_effect=effect, reason=reason)
        except Exception:
            pass


def classify_news(cfg, conn, *, run_id: int | None, job_name: str,
                  news_items: list[dict[str, Any]], client=None,
                  process_all: bool = False,
                  bounded: bool = False,
                  request_timeout_seconds: float | None = None,
                  deadline_seconds: float | None = None,
                  max_timeout_failures: int | None = None) -> dict[str, Any]:
    if not active(cfg, "news_event_classifier") or not news_items:
        return {"status": "disabled" if news_items else "no_items", "reviews": [], "calls": 0}
    from services.agents.news_event_classifier import classify
    runner = AgentRunner(cfg, conn, run_id=run_id, job_name=job_name, client=client)
    return classify(
        cfg, conn, runner, news_items,
        process_all=process_all, bounded=bounded,
        request_timeout_seconds=request_timeout_seconds,
        deadline_seconds=deadline_seconds,
        max_timeout_failures=max_timeout_failures,
    )


def run_discovery_scout(cfg, conn, *, run_id: int | None, job_name: str,
                        news_reviews: list[dict[str, Any]], quotes: dict[str, Any],
                        intraday_by_ticker: dict[str, dict[str, Any]] | None = None,
                        now=None, client=None) -> dict[str, Any]:
    if not active(cfg, "discovery_scout") or not news_reviews:
        return {
            "status": "disabled" if news_reviews else "no_items",
            "selected": [], "all": [], "calls": 0, "cost_usd": 0.0,
        }
    from services.agents.discovery_scout import discover
    runner = AgentRunner(cfg, conn, run_id=run_id, job_name=job_name, client=client)
    return discover(
        cfg, conn, runner, news_reviews, quotes, intraday_by_ticker,
        now=now,
    )


def review_candidates(cfg, conn, *, run_id: int | None, job_name: str,
                      report: dict[str, Any], candidates: list[Any],
                      news_reviews: list[dict[str, Any]], quotes: dict[str, Any],
                      audit_context: dict[tuple[str, str], dict[str, Any]] | None = None,
                      client=None) -> tuple[list[Any], dict[str, Any]]:
    """Run enabled enrichers/vetoes before final review; always fail open."""
    original = list(candidates)
    audit_context = audit_context or {}
    runner = AgentRunner(cfg, conn, run_id=run_id, job_name=job_name, client=client)
    outcomes: dict[tuple[str, str], dict[str, Any]] = {}
    calls = 0
    costs = 0.0
    seq = 0
    research_result: dict[str, Any] = {}
    catalyst_result: dict[str, Any] = {}
    timing_result: dict[str, Any] = {}
    review_result: dict[str, Any] = {}

    # Before a research brief or validator spends analyst capacity, eliminate
    # only an event narrative the existing classifier has *explicitly*
    # disproven. This does not cap candidates and never applies to technical
    # setups or missing/mixed evidence.
    from services.agents.speculative_catalyst_validator import prefilter_candidates
    candidates, precheck_outcomes = prefilter_candidates(cfg, candidates, news_reviews)
    if precheck_outcomes:
        outcomes.update(precheck_outcomes)
        seq += 1
        _record_stage_attribution(
            conn, run_id=run_id, job_name=job_name, sequence_order=seq,
            agent_name="speculative_catalyst_precheck", before_snapshot=_snapshot(original),
            after_signals=candidates, stage_outcomes=precheck_outcomes,
        )

    briefs: dict[tuple[str, str], dict[str, Any]] = {}
    web_research_calls = 0
    web_pages_reviewed = 0
    web_evidence_added = 0
    research_candidates = [
        signal for signal in candidates if _spec_lane(signal) != "TECHNICAL_SPEC"
    ]
    if active(cfg, "research_agent") and research_candidates:
        before = _snapshot(research_candidates)
        from services.agents.research_agent import research
        research_result = research(
            cfg, conn, runner, research_candidates, report, news_reviews, quotes
        )
        briefs = research_result["briefs"]
        calls += research_result["calls"]
        costs += research_result["cost_usd"]
        web_research_calls += int(research_result.get("web_research_calls") or 0)
        web_pages_reviewed += int(research_result.get("web_pages_reviewed") or 0)
        web_evidence_added += int(research_result.get("web_evidence_added") or 0)
        seq += 1
        research_outcomes = {
            key: {"reason": "structured research context attached", "verdict": "context"}
            for key in briefs
        }
        _record_stage_attribution(
            conn, run_id=run_id, job_name=job_name, sequence_order=seq,
            agent_name="research_agent", before_snapshot=before,
            after_signals=research_candidates, stage_outcomes=research_outcomes,
        )

    current = list(candidates)

    if active(cfg, "core_allocation_review") and any(s.mode == "core" for s in current):
        before = _snapshot(current)
        from services.agents.core_allocation_review import review
        core_result = review(cfg, runner, current, report, briefs=briefs)
        outcomes.update(core_result["outcomes"])
        calls += core_result["calls"]
        costs += core_result["cost_usd"]
        seq += 1
        _record_stage_attribution(
            conn, run_id=run_id, job_name=job_name, sequence_order=seq,
            agent_name="core_allocation_review", before_snapshot=before,
            after_signals=current, stage_outcomes=core_result["outcomes"])

    catalyst_reviews: dict[tuple[str, str], dict[str, Any]] = {}
    if active(cfg, "opportunity_catalyst_valuation") and any(s.mode == "opportunity" for s in current):
        before = _snapshot(current)
        from services.agents.opportunity_catalyst_valuation import review
        catalyst_result = review(cfg, runner, current, report, news_reviews, briefs)
        catalyst_reviews = catalyst_result["outcomes"]
        outcomes.update(catalyst_reviews)
        calls += catalyst_result["calls"]
        costs += catalyst_result["cost_usd"]
        seq += 1
        _record_stage_attribution(
            conn, run_id=run_id, job_name=job_name, sequence_order=seq,
            agent_name="opportunity_catalyst_valuation", before_snapshot=before,
            after_signals=current, stage_outcomes=catalyst_reviews)

    news_gate_cfg = cfg.strategy.get("strategic_universe", {}).get("news_catalyst", {})
    if news_gate_cfg.get("require_opportunity_agent_approval", True):
        before = _snapshot(current)
        approved: list[Any] = []
        gate_outcomes: dict[tuple[str, str], dict[str, Any]] = {}
        for signal in current:
            if not _mandatory_news_review(signal):
                approved.append(signal)
                continue
            key = (signal.ticker.upper(), signal.mode)
            review_data = catalyst_reviews.get(key)
            if review_data and review_data.get("verdict") == "supports":
                approved.append(signal)
            else:
                reason = (
                    review_data.get("reason") if review_data else
                    "Mandatory opportunity catalyst review was unavailable"
                )
                outcomes[key] = {
                    "verdict": "watch", "confidence": (
                        review_data.get("confidence") if review_data else None
                    ),
                    "reason": reason,
                }
                gate_outcomes[key] = {"verdict": "watch", "reason": reason}
                from services import trade_signals
                trade_signals.arm_watch_signal(
                    cfg, signal, reason=reason, source="mandatory_news_gate",
                    conditions=["structured news review approves the catalyst"],
                )
                approved.append(signal)
        current = approved
        seq += 1
        _record_stage_attribution(
            conn, run_id=run_id, job_name=job_name, sequence_order=seq,
            agent_name="mandatory_news_gate", before_snapshot=before,
            after_signals=current, stage_outcomes=gate_outcomes)

    timing_outcomes: dict[tuple[str, str], dict[str, Any]] = {}
    if active(cfg, "opportunity_timing") and any(s.mode == "opportunity" for s in current):
        before = _snapshot(current)
        from services.agents.opportunity_timing import review
        current, timing_result = review(
            cfg, runner, current, quotes, catalyst_reviews, report=report
        )
        timing_outcomes = dict(timing_result.get("outcomes") or {})
        outcomes.update(timing_result["outcomes"])
        calls += timing_result["calls"]
        costs += timing_result["cost_usd"]
        seq += 1
        _record_stage_attribution(
            conn, run_id=run_id, job_name=job_name, sequence_order=seq,
            agent_name="opportunity_timing", before_snapshot=before,
            after_signals=current, stage_outcomes=timing_result["outcomes"])

    spec_debate: dict[tuple[str, str], dict[str, Any]] = {}
    event_spec_candidates = [
        signal for signal in current
        if signal.mode == "speculative" and _spec_lane(signal) != "TECHNICAL_SPEC"
    ]
    if active(cfg, "speculative_catalyst_validator") and event_spec_candidates:
        before = _snapshot(event_spec_candidates)
        from services.agents.speculative_catalyst_validator import validate
        reviewed_event_specs, spec_result = validate(
            cfg, runner, event_spec_candidates, report, news_reviews, briefs
        )
        reviewed_keys = {(signal.ticker.upper(), signal.mode) for signal in reviewed_event_specs}
        current = [
            signal for signal in current
            if _spec_lane(signal) == "TECHNICAL_SPEC"
            or signal.mode != "speculative"
            or (signal.ticker.upper(), signal.mode) in reviewed_keys
        ]
        outcomes.update(spec_result["outcomes"])
        spec_debate = spec_result["outcomes"]
        calls += spec_result["calls"]
        costs += spec_result["cost_usd"]
        seq += 1
        _record_stage_attribution(
            conn, run_id=run_id, job_name=job_name, sequence_order=seq,
            agent_name="speculative_catalyst_validator", before_snapshot=before,
            after_signals=current, stage_outcomes=spec_result["outcomes"])

    final_status = "enriched" if calls else "fallback_rules"
    final_review_active = active(cfg, "signal_review_agent")
    final_review_applied = False
    final_review_outcomes: dict[tuple[str, str], dict[str, Any]] = {}
    if final_review_active and current:
        before = _snapshot(current)
        from services.agents.signal_review_agent import review_with_recovery
        recovery_cfg = cfg.opportunity_discovery_v3_cfg or {}
        current, review_result = review_with_recovery(
            cfg, runner, current, report, news_reviews, briefs,
            spec_debate=spec_debate,
            request_timeout_seconds=float(recovery_cfg.get(
                "final_review_request_timeout_seconds", 45
            )),
            max_recovery_calls=int(recovery_cfg.get(
                "final_review_recovery_calls", 2
            )),
        )
        final_review_applied = bool(review_result.get("applied"))
        final_review_outcomes = dict(review_result.get("outcomes") or {})
        outcomes.update(review_result["outcomes"])
        calls += review_result["calls"]
        costs += review_result["cost_usd"]
        seq += 1
        _record_stage_attribution(
            conn, run_id=run_id, job_name=job_name, sequence_order=seq,
            agent_name="signal_review_agent", before_snapshot=before,
            after_signals=current, stage_outcomes=review_result["outcomes"])
        final_status = "applied" if review_result["applied"] else (
            "partial" if calls else "fallback_rules"
        )
        if (not review_result["applied"]
                and news_gate_cfg.get("require_final_signal_review", True)):
            retained: list[Any] = []
            for signal in current:
                if _mandatory_news_review(signal):
                    key = (signal.ticker.upper(), signal.mode)
                    reason = "Mandatory final signal review was unavailable"
                    outcomes[key] = {
                        "verdict": "watch", "confidence": None,
                        "reason": reason,
                    }
                    from services import trade_signals
                    trade_signals.arm_watch_signal(
                        cfg, signal, reason=reason, source="signal_review_agent",
                        conditions=["final review becomes available"],
                    )
                    retained.append(signal)
                else:
                    retained.append(signal)
            current = retained
    elif current and news_gate_cfg.get("require_final_signal_review", True):
        retained = []
        for signal in current:
            if _mandatory_news_review(signal):
                key = (signal.ticker.upper(), signal.mode)
                reason = "Mandatory final signal reviewer is disabled"
                outcomes[key] = {
                    "verdict": "watch", "confidence": None,
                    "reason": reason,
                }
                from services import trade_signals
                trade_signals.arm_watch_signal(
                    cfg, signal, reason=reason, source="signal_review_agent",
                    conditions=["final review is enabled"],
                )
                retained.append(signal)
            else:
                retained.append(signal)
        current = retained

    from services import trade_signals
    required_opportunity_agents = {
        "research_agent": active(cfg, "research_agent"),
        "opportunity_catalyst_valuation": active(cfg, "opportunity_catalyst_valuation"),
        "opportunity_timing": active(cfg, "opportunity_timing"),
        "signal_review_agent": final_review_active,
    }
    for signal in current:
        if signal.mode != "opportunity" or (
                float(signal.amount_usd or 0.0) <= 0
                and signal.action not in {"buy", "partial", "send", "armed_watch"}):
            continue
        key = (signal.ticker.upper(), signal.mode)
        scout = (getattr(signal, "ai_review_details", {}) or {}).get("discovery_scout") or {}
        missing = []
        if str(scout.get("decision") or "") != "RESEARCH_NOW":
            missing.append("discovery_scout")
        if not required_opportunity_agents["research_agent"] or key not in briefs:
            missing.append("research_agent")
        if (not required_opportunity_agents["opportunity_catalyst_valuation"]
                or key not in catalyst_reviews):
            missing.append("opportunity_catalyst_valuation")
        if not required_opportunity_agents["opportunity_timing"] or key not in timing_outcomes:
            missing.append("opportunity_timing")
        final_decision = final_review_outcomes.get(key) or {}
        allowed_final = {"send"} if signal.action == "buy" else {"send", "watch"}
        if (not required_opportunity_agents["signal_review_agent"]
                or not final_review_applied
                or str(final_decision.get("verdict") or "") not in allowed_final):
            missing.append("signal_review_agent")
        if missing:
            reason = "Incomplete Opportunity review chain: " + ", ".join(missing)
            signal.amount_usd = 0.0
            signal.action = "research_required"
            signal.activation_allowed = False
            signal.ai_reason = reason
            signal.ai_review_details.pop("armed_watch", None)
            outcomes[key] = {"verdict": "watch", "reason": reason, "confidence": None}

    from services import opportunity_capital_safety
    for signal in current:
        if signal.mode == "opportunity":
            opportunity_capital_safety.clamp_signal(signal)

    # AI reviews the shortlist, but delivery still keeps one approved idea per
    # independent lane. If rank one was downgraded, the best surviving fallback
    # becomes that lane's final signal.
    before = _snapshot(current)
    current = trade_signals.select_final_signals(cfg, current)
    for signal in current:
        signal.ai_review_details.setdefault("decision_trace", {}).update({
            "run_id": run_id,
            "job_name": job_name,
            "final_action": signal.action,
            "agent_pipeline_status": final_status,
        })
    seq += 1
    final_keys = {(s.ticker.upper(), s.mode) for s in current}
    lane_outcomes: dict[tuple[str, str], dict[str, Any]] = {}
    for signal in original:
        key = (signal.ticker.upper(), signal.mode)
        outcome = outcomes.get(key, {})
        final_selected = key in final_keys
        action, rejected_reason = _lane_selection_outcome(signal, outcome, final_selected)
        agent_storage.save_decision_audit(
            conn, run_id=run_id, job_name=job_name, signal=signal,
            final_action=action, agent_verdict=outcome.get("verdict"),
            agent_confidence=outcome.get("confidence"),
            rejected_reason=rejected_reason,
            context=audit_context.get(key),
        )
        if key in before:
            lane_outcomes[key] = {"verdict": action, "reason": rejected_reason}
    _record_stage_attribution(
        conn, run_id=run_id, job_name=job_name, sequence_order=seq,
        agent_name="lane_selection", before_snapshot=before,
        after_signals=current, stage_outcomes=lane_outcomes)

    return current, {
        "provider": "openrouter",
        "status": final_status,
        "request_id": None,
        "prompt_path": None,
        "response_path": None,
        "agent_calls": calls,
        "agent_cost_usd": round(costs, 6),
        "research_briefs": len(briefs),
        "web_research_calls": web_research_calls,
        "web_pages_reviewed": web_pages_reviewed,
        "web_evidence_added": web_evidence_added,
        "research_deferred_tickers": research_result.get("deferred_tickers", []),
        "research_unresolved_tickers": research_result.get("unresolved_tickers", []),
        "research_deadline_exceeded": bool(research_result.get("deadline_exceeded")),
        "research_stop_reason": research_result.get("stop_reason"),
        "catalyst_deferred_tickers": catalyst_result.get("deferred_tickers", []),
        "catalyst_deadline_exceeded": bool(catalyst_result.get("deadline_exceeded")),
        "timing_status": timing_result.get("status"),
        "timing_unresolved_tickers": timing_result.get("unresolved_tickers", []),
        "final_review_status": review_result.get("status"),
        "final_review_initial_status": review_result.get("initial_status"),
        "final_review_recovered_tickers": review_result.get("recovered_tickers", []),
        "final_review_unresolved_tickers": review_result.get("unresolved_tickers", []),
    }


def run_speculative_monitor(cfg, conn, provider, *, send: bool = False,
                            client=None) -> dict[str, Any]:
    if not active(cfg, "speculative_position_monitor"):
        return {"status": "disabled", "reviews": [], "alerts": [],
                "calls": 0, "cost_usd": 0.0}
    from services.agents.speculative_position_monitor import render_alert, run
    result = run(cfg, conn, provider, client=client)
    sent = 0
    if send and cfg.is_telegram_ready():
        from services.digest import send_to_telegram
        for review in result.get("alerts", []):
            if send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, render_alert(review)):
                sent += 1
    result["sent"] = sent
    return result


def run_weekly_agents(cfg, conn, provider, *, send: bool = False,
                      client=None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    messages: list[str] = []
    if active(cfg, "core_thesis_monitor"):
        from services.agents.core_thesis_monitor import run
        runner = AgentRunner(cfg, conn, job_name="weekly_core_thesis", client=client)
        thesis = run(cfg, conn, runner, provider)
        result["core_thesis_monitor"] = thesis
        for review in thesis.get("reviews", []):
            if review["recommended_action"] not in {"hold", "no_action"}:
                messages.append(
                    f"🧩 CORE · THESIS REVIEW\n"
                    f"{review['ticker']} · {review['thesis_status']} → "
                    f"{review['recommended_action']}\n\n"
                    f"Reason: {review['reason']}\n"
                    "Manual review required."
                )
    from services import core_pacing
    if core_pacing.active(cfg):
        pacing = core_pacing.update_state(cfg, conn, provider)
        result["core_pacing"] = pacing
        actionable = [
            row for row in pacing.get("sectors", [])
            if row.get("cycle_tranche_usd", 0) > 0
            and not row.get("blocked_reason")
        ]
        if actionable:
            messages.append(
                f"🧱 CORE · ACCUMULATION PLAN\n"
                f"Stage: {pacing['rollout_stage'].upper()}\n\n"
                + "\n".join(
                    f"• {row['sector']}: ${row['cycle_tranche_usd']:.2f} · "
                    f"{row['months_behind']} months behind · "
                    f"drawdown {row['drawdown_tier']}"
                    for row in actionable[:3]
                )
                + "\n\nPurchases require manual confirmation."
            )
    if active(cfg, "calibration_agent"):
        from services.agents.calibration_agent import run
        calibration = run(cfg, conn, client=client)
        result["calibration_agent"] = calibration
        messages.append(
            "🛠️ AGENTS · CALIBRATION\n"
            f"Status: {calibration.get('status')}\n\n"
            f"{calibration.get('summary', '')}\n"
            "No settings were changed automatically."
        )
    had_agents = bool(result)
    sent = 0
    if send and messages and cfg.is_telegram_ready():
        from services.digest import send_to_telegram
        for message in messages:
            if send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, message):
                sent += 1
    result["sent"] = sent
    result["status"] = "ok" if had_agents else "disabled"
    return result
