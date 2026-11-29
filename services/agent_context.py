"""Compact, task-specific context builders for the agent layer."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any


MODE_CONTRACTS: dict[str, dict[str, Any]] = {
    "core": {
        "purpose": "build the long-term target allocation over 12-24 months",
        "allowed_primary_evidence": ["target_sector_gap", "valuation", "thesis_health"],
        "budget_lane": "core",
    },
    "opportunity": {
        "purpose": "capture a temporary valuation or catalyst-driven dislocation",
        "allowed_primary_evidence": ["catalyst", "valuation", "entry_timing", "mean_reversion"],
        "forbidden_primary_evidence": ["core_target_sector_gap", "core_buildout_need"],
        "budget_lane": "opportunity",
    },
    "speculative": {
        "purpose": "capture an independent tactical move lasting one hour to seven days",
        "allowed_primary_evidence": ["catalyst", "momentum", "liquidity", "exit_plan"],
        "forbidden_primary_evidence": ["core_target_sector_gap", "core_buildout_need"],
        "budget_lane": "independent_speculative_pool",
    },
}


def mode_contract(mode: str) -> dict[str, Any]:
    return dict(MODE_CONTRACTS.get(mode, {"budget_lane": mode}))


def mode_contract_for_signal(signal: Any) -> dict[str, Any]:
    """Return a style-aware contract without changing other mode semantics."""
    mode = str(getattr(signal, "mode", "") or "").lower()
    contract = mode_contract(mode)
    details = getattr(signal, "ai_review_details", {}) or {}
    validation = details.get("validation") or {}
    swing_setup = details.get("swing_setup_v1") or {}
    spec_style = str(
        details.get("spec_style")
        or validation.get("spec_style")
        or swing_setup.get("style")
        or ""
    ).upper()
    if mode == "speculative" and spec_style == "SWING":
        contract.update({
            "purpose": "capture a multi-day tactical move over 3-20 trading days",
            "style": "SWING",
            "horizon": str(getattr(signal, "horizon", None) or "3-20 trading days"),
            "allowed_primary_evidence": [
                "primary_news", "analyst_actions", "estimate_revisions",
                "daily_structure", "relative_strength", "material_event",
                "explicit_no_material_event_risk", "narrative_hint",
                "market_regime", "entry_and_exit_plan",
            ],
            "volume_policy": "informational_only",
        })
    elif mode == "speculative":
        lane = str(details.get("spec_lane") or "TECHNICAL_SPEC").upper()
        contract.update({
            "purpose": "capture a short tactical momentum or event move",
            "style": "MOMENTUM",
            "horizon": str(getattr(signal, "horizon", None) or "same session to 7 days"),
            "allowed_primary_evidence": [
                "fresh_price_structure", "relative_strength", "entry_and_exit_plan",
                "explicit_event_risk_check", "material_event_when_event_spec",
            ],
            "catalyst_requirement": (
                "required" if lane == "EVENT_SPEC" else "not_required_for_technical_spec"
            ),
            "stop_policy": (
                "Use the supplied momentum trade construction and activation bounds; "
                "never apply Swing minimum-stop rules."
            ),
            "volume_policy": "informational_only",
        })
    return contract


@dataclass
class AgentContext:
    run_id: int | None
    job_name: str | None
    date: str
    portfolio_summary: dict[str, Any]
    sector_weights: list[dict[str, Any]]
    budget: dict[str, Any]
    macro: dict[str, Any]
    candidates: list[dict[str, Any]]
    news_events: list[dict[str, Any]]
    research_briefs: list[dict[str, Any]]
    recent_outcomes: list[dict[str, Any]]
    company_facts: dict[str, dict[str, Any]]
    source_quality: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def signal_dict(signal) -> dict[str, Any]:
    return signal.as_dict() if hasattr(signal, "as_dict") else dict(signal)


def _bullet_values(value: Any, *, limit: int, width: int) -> list[str]:
    if isinstance(value, str):
        values = [
            line.strip().removeprefix("- ").strip()
            for line in value.splitlines() if line.strip()
        ]
    elif isinstance(value, (list, tuple)):
        values = [str(item).strip() for item in value if str(item).strip()]
    elif value is None:
        values = []
    else:
        values = [str(value).strip()]
    return [item[:width] for item in values[:limit]]


def compact_opportunity_signal(signal) -> dict[str, Any]:
    """Decision fields only; the grounded research bundle carries evidence."""
    source = signal_dict(signal)
    return {
        key: source.get(key) for key in (
            "ticker", "mode", "action", "amount_usd", "score", "confidence",
            "horizon", "sector", "urgency", "idea_quality_score",
            "entry_quality_score", "market_regime", "global_risk_regime",
            "global_risk_multiplier",
        ) if source.get(key) is not None
    } | {
        "thesis": _bullet_values(source.get("thesis"), limit=5, width=500),
        "risks": _bullet_values(source.get("risks"), limit=5, width=500),
        "ai_red_flags": [
            str(value)[:500] for value in (source.get("ai_red_flags") or [])[:5]
        ],
    }


def compact_core_signal(signal) -> dict[str, Any]:
    """Bound CORE review input while preserving every capital-safety fact.

    ``TradeSignal.as_dict`` carries full portfolio diagnostics, including a
    multi-kilobyte AI-cycle constituent breakdown.  Final Review needs the
    resulting exposure, caps and gate state, not that repeated raw inventory.
    """
    source = signal_dict(signal)
    context = source.get("core_portfolio_context") or {}
    ai_overlay = context.get("ai_cycle_overlay") or {}
    return {
        key: source.get(key) for key in (
            "ticker", "mode", "action", "amount_usd", "score", "confidence",
            "horizon", "sector", "entry_price", "entry_tiers",
            "idea_quality_score", "entry_quality_score", "level_quality_score",
            "risk_control_quality_score", "strategic_entry_quality_score",
            "current_entry_timing_score", "global_risk_regime",
            "global_risk_score", "global_risk_multiplier", "event_context",
            "data_integrity_audit",
        ) if source.get(key) is not None
    } | {
        "thesis": _bullet_values(source.get("thesis"), limit=6, width=420),
        "risks": _bullet_values(source.get("risks"), limit=5, width=420),
        "core_portfolio_context": {
            key: context.get(key) for key in (
                "version", "sector", "sector_label", "asset_kind", "asset_role",
                "thesis_status", "thesis_reason", "thesis_freshness",
                "strategic_need_score", "idea_quality_score",
                "strategic_entry_quality_score", "current_entry_timing_score",
                "timing_reasons", "timing_confidence", "planned_tranche_usd",
                "timing_adjusted_tranche_usd", "current_position_usd",
                "current_allocation_pct", "target_allocation_pct",
                "after_buy_allocation_pct", "projected_exposure", "projected_caps",
                "diversification", "correlation_cluster", "cash_reserve",
                "event_block", "data_freshness", "decision", "decision_reasons",
                "deterministic_max_amount_usd", "consistency_errors",
                "capital_permitted", "capital_block_reason",
            ) if context.get(key) is not None
        } | {
            "ai_cycle_overlay": {
                key: ai_overlay.get(key) for key in (
                    "tier_a_direct_pct", "tier_b_gross_pct",
                    "ai_security_beneficiary_pct", "effective_ai_capex_pct",
                    "tier_c_productivity_pct", "non_ai_pct",
                ) if ai_overlay.get(key) is not None
            },
            "candidate_ai_cycle": context.get("candidate_ai_cycle"),
            "candidate_ai_capex_sensitivity": context.get(
                "candidate_ai_capex_sensitivity"
            ),
        },
    }


def compact_speculative_signal(signal) -> dict[str, Any]:
    """Bound speculative payloads while retaining every decision-critical field."""
    source = signal_dict(signal)
    details = source.get("ai_review_details") or {}
    swing = details.get("swing_setup_v1") or {}
    event = swing.get("event") or details.get("market_event") or {}
    narrative = swing.get("narrative") or details.get("narrative_context") or {}
    execution = source.get("execution_quality") or {}
    return {
        key: source.get(key) for key in (
            "ticker", "mode", "action", "amount_usd", "score", "confidence",
            "horizon", "sector", "setup_type", "entry_price", "stop_price",
            "target_prices", "entry_tiers", "risk_pct", "chase_risk",
            "reward_risk_by_tier", "idea_quality_score", "entry_quality_score",
            "market_regime", "global_risk_regime", "global_risk_score",
            "global_risk_multiplier", "analysis_ticker", "execution_venue",
        ) if source.get(key) is not None
    } | {
        "thesis": _bullet_values(source.get("thesis"), limit=5, width=400),
        "risks": _bullet_values(source.get("risks"), limit=5, width=400),
        "swing_setup": {
            key: swing.get(key) for key in (
                "style", "setup_type", "horizon", "score", "components", "reasons",
                "price", "preferred_entry", "confirmation_entry", "stop", "targets",
                "risk_pct", "rr_tp1", "expected_days_to_tp1",
                "trigger_extension_pct", "chase_risk", "relative_strength_excess_pct",
                "volume_ratio", "volume_policy",
            ) if swing.get(key) is not None
        },
        "event_context": {
            key: event.get(key) for key in (
                "type", "strength", "sentiment", "catalyst_quality", "positive",
                "blocked", "already_priced_in", "published_at", "source", "source_tier",
            ) if event.get(key) is not None
        },
        "narrative_context": {
            key: narrative.get(key) for key in (
                "accelerating", "direction", "mention_count", "source_count",
                "velocity_ratio", "recent_headlines", "recent_sources",
            ) if narrative.get(key) is not None
        },
        "swing_context": {
            key: (details.get("swing_context") or {}).get(key) for key in (
                "version", "as_of", "signal_type", "gate_status", "event_gate",
                "news_provider", "news_classification", "analyst_context",
                "cause_of_move", "narrative", "critical_gaps", "research_required",
                "research_requests", "web_research", "fingerprint",
            ) if (details.get("swing_context") or {}).get(key) is not None
        },
        "execution_quality": {
            key: execution.get(key) for key in (
                "status", "activation_allowed", "last", "spread_pct",
                "fair_last_divergence_pct", "as_of", "reasons",
            ) if execution.get(key) is not None
        },
        "decision_trace": details.get("decision_trace") or {},
    }


def compact_news(items: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    keys = ("ticker", "headline", "source", "source_tier", "url", "published_at", "relevance",
            "sentiment", "event_type", "event_strength", "catalyst_quality",
            "already_priced_in", "summary", "red_flags")
    return [{k: item.get(k) for k in keys if item.get(k) is not None}
            for item in items[:limit]]


def compact_research_brief(brief: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep semantic conclusions while bounding downstream review context."""
    if not brief:
        return None

    def text(value: Any, limit: int = 900) -> str | None:
        return str(value)[:limit] if value is not None else None

    def items(name: str, limit: int = 4) -> list[str]:
        return [str(value)[:600] for value in (brief.get(name) or [])[:limit]]

    return {
        "ticker": brief.get("ticker"), "mode": brief.get("mode"),
        "summary": text(brief.get("summary")),
        "what_changed": text(brief.get("what_changed")),
        "bull_case": items("bull_case"), "bear_case": items("bear_case"),
        "catalysts": items("catalysts"), "risks": items("risks"),
        "decision_support": brief.get("decision_support"),
        "confidence": brief.get("confidence"),
        "claims": (brief.get("claims") or [])[:8],
        "grounding": brief.get("grounding"),
    }


def build_shared(*, run_id: int | None, job_name: str | None, report: dict[str, Any],
                 candidates: list[Any], news_events: list[dict[str, Any]],
                 research_briefs: list[dict[str, Any]] | None = None) -> AgentContext:
    portfolio = report.get("portfolio", {})
    return AgentContext(
        run_id=run_id,
        job_name=job_name,
        date=str(report.get("date") or date.today().isoformat()),
        portfolio_summary={
            "long_term_book_value": portfolio.get("long_term_book_value"),
            "cash_balance": portfolio.get("cash_balance"),
            "total_pnl_pct_core": portfolio.get("total_pnl_pct_core"),
        },
        sector_weights=report.get("sector_weights", []),
        budget=report.get("budget", {}),
        macro={"kill_switch_active": report.get("macro_kill_switch_active", False)},
        candidates=[signal_dict(c) for c in candidates],
        news_events=compact_news(news_events),
        research_briefs=research_briefs or [],
        recent_outcomes=report.get("_recent_outcomes", [])[:20],
        company_facts=report.get("_sec_companyfacts", {}),
        source_quality=report.get("_source_results", {}),
    )
