"""Deterministic model routing for every production LLM request.

This module is the only production source of concrete model identifiers.  Agents
describe work; they never select a provider model.  The transport validates the
decision again so a legacy or accidental direct request cannot bypass the
application whitelist.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import Enum
import json
from typing import Any, Mapping


class LLMTier(str, Enum):
    ROUTINE = "routine"
    ANALYST = "analyst"
    REVIEW = "review"


# Centralized, immutable application whitelist.  Do not duplicate concrete IDs
# in agents, environment variables or strategy configuration.
MODEL_TIERS: dict[LLMTier, str] = {
    LLMTier.ROUTINE: "deepseek/deepseek-v4.1-flash",
    LLMTier.ANALYST: "google/gemini-3.8-flash",
    LLMTier.REVIEW: "meta/muse-spark-1.1",
}
APPROVED_MODELS = frozenset(MODEL_TIERS.values())

# USD per one million tokens, verified from OpenRouter's model catalogue.  The
# provider's actual-cost field remains authoritative whenever it is returned.
MODEL_PRICES_PER_1M: dict[str, dict[str, float]] = {
    MODEL_TIERS[LLMTier.ROUTINE]: {"input_usd": 0.15, "output_usd": 0.60},
    MODEL_TIERS[LLMTier.ANALYST]: {"input_usd": 0.75, "output_usd": 3.75},
    MODEL_TIERS[LLMTier.REVIEW]: {"input_usd": 1.25, "output_usd": 4.25},
}


class ModelNotApprovedError(ValueError):
    """Raised before network I/O when a model is outside the whitelist."""


@dataclass(frozen=True)
class LLMTaskContext:
    agent_name: str
    task_type: str
    financial_reasoning: bool = False
    complexity: str = "low"
    stakes: str = "low"
    ambiguity: str = "low"
    evidence_conflict: bool = False
    requires_tools: bool = False
    requires_vision: bool = False
    requires_structured_output: bool = True
    source_count: int = 0
    context_length: int = 0
    previous_attempt_failed: bool = False
    previous_confidence: float | None = None
    independent_review_requested: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RouteDecision:
    primary_tier: LLMTier
    selected_model: str
    routing_reason: str
    independent_review: bool = False
    review_model: str | None = None
    escalation_reason: str | None = None


@dataclass(frozen=True)
class TaskProfile:
    financial_reasoning: bool
    complexity: str
    stakes: str
    ambiguity: str = "low"


# Profiles describe the work, not the agent's historical model.  Unknown work
# remains ROUTINE unless objective metadata demonstrates a need to escalate.
TASK_PROFILES: dict[str, TaskProfile] = {
    "routine_operation": TaskProfile(False, "low", "low"),
    "simple_financial_extraction": TaskProfile(False, "low", "low"),
    # A missed material event blocks every downstream speculative candidate.
    # The routine model repeatedly exceeded the bounded news window in live
    # scans, so this small strict-schema task uses the fast analyst tier.
    "news_event_classification": TaskProfile(True, "medium", "medium"),
    "discovery_triage": TaskProfile(False, "low", "low"),
    "portfolio_status_lookup": TaskProfile(False, "low", "low"),
    "core_allocation_check": TaskProfile(True, "low", "high"),
    "financial_research_synthesis": TaskProfile(True, "high", "high", "medium"),
    # A TECHNICAL_SWING brief only summarizes supplied context. Direction,
    # levels and risk remain deterministic, and any survivor reaches the
    # analyst final-review stage separately.
    "speculative_context_triage": TaskProfile(False, "low", "medium", "medium"),
    "trade_signal_review": TaskProfile(True, "high", "high", "medium"),
    "speculative_catalyst_analysis": TaskProfile(True, "medium", "high", "medium"),
    "opportunity_catalyst_valuation": TaskProfile(True, "high", "high", "medium"),
    "opportunity_timing_analysis": TaskProfile(True, "medium", "high", "medium"),
    "core_thesis_analysis": TaskProfile(True, "medium", "high", "medium"),
    "core_portfolio_coordination": TaskProfile(True, "high", "high", "medium"),
    "global_market_risk_analysis": TaskProfile(True, "high", "high", "high"),
    "emerging_business_change_analysis": TaskProfile(True, "medium", "medium", "medium"),
    "emerging_theme_causal_analysis": TaskProfile(True, "high", "medium", "high"),
    "emerging_business_thesis": TaskProfile(True, "high", "high", "high"),
    "position_monitoring_analysis": TaskProfile(True, "medium", "high", "medium"),
    "trade_post_mortem": TaskProfile(True, "high", "medium", "high"),
    # Quality auditors consume already-normalized lifecycle cases and only
    # produce advisory observations. Their large strict schema is accepted by
    # the routine structured-output provider, while Gemini rejects it as too
    # many constrained-decoding states. They never make capital decisions.
    "quality_audit": TaskProfile(False, "low", "medium", "medium"),
    "system_improvement_analysis": TaskProfile(True, "high", "medium", "high"),
    "calibration_analysis": TaskProfile(True, "high", "medium", "high"),
    "portfolio_question_analysis": TaskProfile(True, "medium", "medium", "medium"),
    "daily_portfolio_analysis": TaskProfile(True, "high", "high", "medium"),
    "legacy_signal_second_opinion": TaskProfile(True, "high", "high", "medium"),
}


def model_for_tier(tier: LLMTier | str) -> str:
    try:
        normalized = tier if isinstance(tier, LLMTier) else LLMTier(str(tier).lower())
    except ValueError as exc:
        raise ModelNotApprovedError(f"unknown LLM tier: {tier}") from exc
    return MODEL_TIERS[normalized]


_LOW_REASONING_ANALYST_TASKS = frozenset({
    # These calls apply a bounded evidence checklist.  Medium reasoning here
    # mostly consumes tokens that are better reserved for the final reviewer.
    "speculative_catalyst_analysis",
    "news_event_classification",
    "discovery_triage",
    "emerging_business_change_analysis",
    "system_improvement_analysis",
})


def reasoning_for_tier(tier: LLMTier | str,
                       configured: Mapping[str, Any] | None = None,
                       *, task_type: str | None = None) -> dict[str, Any]:
    """Return provider capability settings without exposing model IDs to agents."""
    try:
        normalized = tier if isinstance(tier, LLMTier) else LLMTier(str(tier).lower())
    except ValueError as exc:
        raise ModelNotApprovedError(f"unknown LLM tier: {tier}") from exc
    defaults = {
        LLMTier.ROUTINE: {"enabled": False, "exclude": True},
        LLMTier.ANALYST: {"enabled": True, "effort": "medium", "exclude": True},
        LLMTier.REVIEW: {"enabled": True, "effort": "medium", "exclude": True},
    }
    tier_config = dict((configured or {}).get(normalized.value) or {})
    result = {**defaults[normalized], **tier_config}
    if normalized in {LLMTier.ANALYST, LLMTier.REVIEW}:
        result["enabled"] = True
        result.setdefault("effort", "medium")
    if (normalized is LLMTier.ANALYST
            and str(task_type or "") in _LOW_REASONING_ANALYST_TASKS):
        # Keep the configured capability on, but use the cheaper effort for a
        # narrow, structured first-pass task.  A complex final review remains
        # medium by default and can still request independent review.
        result["effort"] = "low"
    if normalized is LLMTier.REVIEW and task_type in {
        "opportunity_catalyst_valuation", "trade_signal_review",
    }:
        # Reserve room for the independently grounded JSON within the existing token cap.
        result["effort"] = "low"
    return result


def tier_for_model(model: str) -> LLMTier:
    for tier, approved in MODEL_TIERS.items():
        if model == approved:
            return tier
    raise ModelNotApprovedError(f"model is not approved: {model}")


def validate_model(model: str) -> str:
    if model not in APPROVED_MODELS:
        raise ModelNotApprovedError(f"model is not approved: {model}")
    return model


def price_for_model(model: str) -> dict[str, float] | None:
    validate_model(model)
    price = MODEL_PRICES_PER_1M.get(model)
    return dict(price) if price else None


def task_context(agent_name: str, task_type: str, **overrides: Any) -> LLMTaskContext:
    profile = TASK_PROFILES.get(task_type, TASK_PROFILES["routine_operation"])
    values: dict[str, Any] = {
        "agent_name": str(agent_name),
        "task_type": str(task_type),
        "financial_reasoning": profile.financial_reasoning,
        "complexity": profile.complexity,
        "stakes": profile.stakes,
        "ambiguity": profile.ambiguity,
    }
    values.update({key: value for key, value in overrides.items() if value is not None})
    return LLMTaskContext(**values)


def with_runtime_metadata(context: LLMTaskContext, *, context_length: int,
                          source_count: int, evidence_conflict: bool) -> LLMTaskContext:
    """Merge objective runtime facts without weakening caller-declared risk."""
    return replace(
        context,
        context_length=max(int(context.context_length), int(context_length)),
        source_count=max(int(context.source_count), int(source_count)),
        evidence_conflict=bool(context.evidence_conflict or evidence_conflict),
    )


def select_route(context: LLMTaskContext, *,
                 low_confidence_threshold: float = 45.0) -> RouteDecision:
    complexity = str(context.complexity).lower()
    ambiguity = str(context.ambiguity).lower()
    stakes = str(context.stakes).lower()
    reasons: list[str] = []

    analyst = False
    if context.financial_reasoning and complexity in {"medium", "high"}:
        analyst = True
        reasons.append("financial interpretation requires multi-step reasoning")
    if context.task_type in {
        "trade_signal_review", "financial_research_synthesis",
        "opportunity_catalyst_valuation", "global_market_risk_analysis",
        "daily_portfolio_analysis", "emerging_business_thesis",
    }:
        analyst = True
        reasons.append("task policy requires financial analyst tier")
    if context.context_length >= 20000 or context.source_count >= 8:
        analyst = True
        reasons.append("long or multi-source evidence package")
    if context.requires_vision and context.financial_reasoning:
        analyst = True
        reasons.append("financial vision interpretation")
    if ambiguity == "high" and context.financial_reasoning:
        analyst = True
        reasons.append("high ambiguity")

    primary_tier = LLMTier.ANALYST if analyst else LLMTier.ROUTINE
    if not reasons:
        reasons.append("routine task with supplied-data answer")

    low_previous_confidence = (
        context.previous_confidence is not None
        and float(context.previous_confidence) < float(low_confidence_threshold)
    )
    objective_review_trigger = bool(
        context.evidence_conflict
        and (
            ambiguity == "high"
            or stakes == "high"
            or low_previous_confidence
            or context.previous_attempt_failed
        )
    )
    independent_review = bool(
        context.independent_review_requested or objective_review_trigger
    )
    escalation_reason = None
    if context.independent_review_requested:
        escalation_reason = "independent review explicitly requested"
    elif objective_review_trigger:
        escalation_reason = "objective evidence conflict in ambiguous/material analysis"

    return RouteDecision(
        primary_tier=primary_tier,
        selected_model=model_for_tier(primary_tier),
        routing_reason="; ".join(dict.fromkeys(reasons)),
        independent_review=independent_review,
        review_model=model_for_tier(LLMTier.REVIEW) if independent_review else None,
        escalation_reason=escalation_reason,
    )


def should_review_after_output(context: LLMTaskContext,
                               output_confidence: float | None, *,
                               low_confidence_threshold: float = 45.0
                               ) -> tuple[bool, str | None]:
    """A self-reported confidence is never sufficient on its own.

    Low confidence can trigger review only alongside an objective conflict or
    high ambiguity in a material task.
    """
    if context.independent_review_requested:
        return True, "independent review explicitly requested"
    low = (output_confidence is not None
           and float(output_confidence) < float(low_confidence_threshold))
    if low and context.evidence_conflict and context.stakes.lower() == "high":
        return True, "low output confidence plus objective evidence conflict"
    if low and context.ambiguity.lower() == "high" and context.financial_reasoning:
        return True, "low output confidence in high-ambiguity financial analysis"
    return False, None


def metadata_json(context: LLMTaskContext) -> str:
    return json.dumps(context.as_dict(), ensure_ascii=False, separators=(",", ":"))


def infer_source_count(payload: Mapping[str, Any]) -> int:
    """Count supplied source/evidence objects without interpreting their content."""
    count = 0

    def walk(value: Any, key: str = "", depth: int = 0) -> None:
        nonlocal count
        if depth > 6:
            return
        key_cf = key.casefold()
        if isinstance(value, list):
            if any(token in key_cf for token in (
                "source", "evidence", "headline", "news", "filing", "document",
            )):
                count += len(value)
            for item in value[:50]:
                walk(item, key, depth + 1)
        elif isinstance(value, dict):
            for child_key, child in list(value.items())[:100]:
                walk(child, str(child_key), depth + 1)

    walk(dict(payload))
    return count


def infer_evidence_conflict(payload: Mapping[str, Any]) -> bool:
    """Detect explicit conflict flags only; never infer disagreement semantically."""
    conflict_tokens = ("conflict", "contradiction", "disagreement", "mismatch")

    def walk(value: Any, key: str = "", depth: int = 0) -> bool:
        if depth > 7:
            return False
        key_cf = key.casefold()
        if any(token in key_cf for token in conflict_tokens):
            if value is True:
                return True
            if isinstance(value, (list, dict)) and bool(value):
                return True
            if isinstance(value, str) and value.strip().casefold() not in {
                "", "none", "no", "false", "unavailable", "resolved",
            }:
                return True
        if isinstance(value, dict):
            return any(walk(child, str(child_key), depth + 1)
                       for child_key, child in list(value.items())[:150])
        if isinstance(value, list):
            return any(walk(child, key, depth + 1) for child in value[:75])
        return False

    return walk(dict(payload))


def decision_signature(output: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract comparable material decisions without comparing prose."""
    if not output:
        return {}
    keys = (
        "verdict", "decision", "decision_support", "recommended_signal_state",
        "recommended_action", "position_status", "thesis_status", "portfolio_posture",
        "business_change", "primary_theme_id",
    )
    signature = {key: output.get(key) for key in keys if output.get(key) is not None}
    decisions = output.get("decisions")
    if isinstance(decisions, list):
        rows = []
        for item in decisions:
            if not isinstance(item, dict):
                continue
            rows.append({key: item.get(key) for key in (
                "ticker", "mode", "decision", "send", "verdict",
                "recommended_action", "human_review_required",
            ) if item.get(key) is not None})
        signature["decisions"] = sorted(
            rows, key=lambda row: (str(row.get("ticker")), str(row.get("mode")))
        )
    return signature


def materially_disagrees(primary: Mapping[str, Any] | None,
                          review: Mapping[str, Any] | None) -> bool:
    left = decision_signature(primary)
    right = decision_signature(review)
    return bool(left and right and left != right)
