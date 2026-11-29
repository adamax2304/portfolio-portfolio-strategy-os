import pytest
from pydantic import ValidationError

from services.agent_schemas import (
    CalibrationOutput, CoreAllocationOutput, OpportunityTimingOutput,
    ResearchBriefOutput, SignalReviewOutput, SpeculativePositionMonitorOutput,
    SpeculativeValidatorOutput,
)


def _valid_scenarios():
    return [
        {"name": "bull", "price_target": 12.5, "probability_pct": 35, "rationale": "breakout continues"},
        {"name": "base", "price_target": 9.8, "probability_pct": 45, "rationale": "range-bound"},
        {"name": "bear", "price_target": 7.2, "probability_pct": 20, "rationale": "stop hit"},
    ]


def test_research_schema_forbids_extra_fields():
    payload = {
        "ticker": "RKLB", "mode": "core", "summary": "x", "bull_case": [],
        "bear_case": [], "catalysts": [], "risks": [], "what_changed": "none",
        "decision_support": "neutral", "confidence": 50, "invented": True,
    }
    with pytest.raises(ValidationError):
        ResearchBriefOutput.model_validate(payload)


def test_speculative_schema_rejects_invalid_enum():
    payload = {
        "verdict": "strong_buy", "confidence": 90, "catalyst_quality": "strong",
        "chase_risk": "low", "liquidity_risk": "low", "exit_plan_quality": "clear",
        "suggested_horizon": "3-10 days", "red_flags": [], "reason": "x",
        "bull_case": [], "bear_case": [], "scenarios": _valid_scenarios(),
    }
    with pytest.raises(ValidationError):
        SpeculativeValidatorOutput.model_validate(payload)


def test_speculative_schema_requires_bull_and_bear_case():
    """Debate Engine (v2.0): bull_case/bear_case are required so
    signal_review_agent always has a debate_context to judge, distinct from
    red_flags (hard veto triggers)."""
    payload = {
        "verdict": "approve", "confidence": 80, "catalyst_quality": "strong",
        "chase_risk": "low", "liquidity_risk": "low", "exit_plan_quality": "clear",
        "suggested_horizon": "2-7 days", "red_flags": [], "reason": "x",
        "scenarios": _valid_scenarios(),
    }
    with pytest.raises(ValidationError):
        SpeculativeValidatorOutput.model_validate(payload)
    payload["bull_case"] = ["Breakout confirmed"]
    payload["bear_case"] = ["Thin liquidity"]
    validated = SpeculativeValidatorOutput.model_validate(payload)
    assert validated.bull_case == ["Breakout confirmed"]
    assert validated.bear_case == ["Thin liquidity"]


def test_speculative_schema_requires_scenarios():
    """Scenario Engine (v2.0): scenarios are required — expected_value_pct
    is computed downstream from them, so a candidate can't approve without
    a bull/base/bear forecast on record."""
    payload = {
        "verdict": "approve", "confidence": 80, "catalyst_quality": "strong",
        "chase_risk": "low", "liquidity_risk": "low", "exit_plan_quality": "clear",
        "suggested_horizon": "2-7 days", "red_flags": [], "reason": "x",
        "bull_case": ["x"], "bear_case": ["y"],
    }
    with pytest.raises(ValidationError):
        SpeculativeValidatorOutput.model_validate(payload)
    payload["scenarios"] = _valid_scenarios()
    validated = SpeculativeValidatorOutput.model_validate(payload)
    assert {s.name for s in validated.scenarios} == {"bull", "base", "bear"}


def test_speculative_schema_rejects_duplicate_or_missing_scenario_names():
    payload = {
        "verdict": "approve", "confidence": 80, "catalyst_quality": "strong",
        "chase_risk": "low", "liquidity_risk": "low", "exit_plan_quality": "clear",
        "suggested_horizon": "2-7 days", "red_flags": [], "reason": "x",
        "bull_case": ["x"], "bear_case": ["y"],
        "scenarios": [
            {"name": "bull", "price_target": 12.5, "probability_pct": 50, "rationale": "a"},
            {"name": "bull", "price_target": 11.0, "probability_pct": 50, "rationale": "b"},
        ],
    }
    with pytest.raises(ValidationError, match="bull, base, bear"):
        SpeculativeValidatorOutput.model_validate(payload)


def test_speculative_schema_rejects_scenario_probabilities_far_from_100():
    payload = {
        "verdict": "approve", "confidence": 80, "catalyst_quality": "strong",
        "chase_risk": "low", "liquidity_risk": "low", "exit_plan_quality": "clear",
        "suggested_horizon": "2-7 days", "red_flags": [], "reason": "x",
        "bull_case": ["x"], "bear_case": ["y"],
        "scenarios": [
            {"name": "bull", "price_target": 12.5, "probability_pct": 10, "rationale": "a"},
            {"name": "base", "price_target": 9.8, "probability_pct": 10, "rationale": "b"},
            {"name": "bear", "price_target": 7.2, "probability_pct": 10, "rationale": "c"},
        ],
    }
    with pytest.raises(ValidationError, match="sum to ~100"):
        SpeculativeValidatorOutput.model_validate(payload)
    # Small LLM rounding noise (within the 95-105 tolerance) is accepted.
    payload["scenarios"][0]["probability_pct"] = 34
    payload["scenarios"][1]["probability_pct"] = 44
    payload["scenarios"][2]["probability_pct"] = 21   # sums to 99
    SpeculativeValidatorOutput.model_validate(payload)


def test_signal_review_schema_requires_all_safety_fields():
    with pytest.raises(ValidationError):
        SignalReviewOutput.model_validate({"market_context": "x", "decisions": [{"ticker": "SMH"}]})


def test_signal_review_zero_amount_is_only_allowed_for_non_send_decisions():
    base = {
        "ticker": "ETN", "mode": "opportunity", "reason": "wait for valuation",
        "adjusted_amount_usd": 0, "adjusted_confidence": 60,
        "red_flags": [], "human_review_required": False,
    }
    watch = SignalReviewOutput.model_validate({
        "market_context": "x", "decisions": [{**base, "decision": "watch"}],
    })
    assert watch.decisions[0].adjusted_amount_usd is None
    with pytest.raises(ValidationError, match="zero adjusted amount"):
        SignalReviewOutput.model_validate({
            "market_context": "x", "decisions": [{**base, "decision": "send"}],
        })


def test_signal_review_schema_rejects_prose_only_confidence_reduction():
    payload = {
        "market_context": "x",
        "decisions": [{
            "ticker": "RKLB", "mode": "core", "decision": "send",
            "reason": "Downgrading confidence from 89 -> 70 due to valuation risk.",
            "adjusted_amount_usd": None, "adjusted_confidence": None,
            "red_flags": [], "human_review_required": False,
        }],
    }
    with pytest.raises(ValidationError, match="adjusted_confidence"):
        SignalReviewOutput.model_validate(payload)
    payload["decisions"][0]["adjusted_confidence"] = 70
    assert SignalReviewOutput.model_validate(payload).decisions[0].adjusted_confidence == 70


def test_signal_review_debate_verdict_optional_but_constrained():
    """Debate Engine (v2.0): debate_verdict defaults to None (core/opportunity
    or a speculative candidate the validator never reached) and, when set,
    must be one of the three documented outcomes."""
    base = {
        "ticker": "IONQ", "mode": "speculative", "decision": "send",
        "reason": "Bull case (breakout + catalyst) outweighs thin liquidity.",
        "adjusted_amount_usd": None, "adjusted_confidence": None,
        "red_flags": [], "human_review_required": False,
    }
    payload = {"market_context": "x", "decisions": [dict(base)]}
    assert SignalReviewOutput.model_validate(payload).decisions[0].debate_verdict is None

    payload["decisions"][0]["debate_verdict"] = "bull_case_wins"
    assert SignalReviewOutput.model_validate(payload).decisions[0].debate_verdict == "bull_case_wins"

    payload["decisions"][0]["debate_verdict"] = "coin_flip"
    with pytest.raises(ValidationError):
        SignalReviewOutput.model_validate(payload)


def test_remaining_agent_schemas_are_strict():
    with pytest.raises(ValidationError):
        CoreAllocationOutput.model_validate({
            "portfolio_effect": "approve_buy", "affected_clusters": [],
            "concentration_risk": "low", "reason": "x", "confidence": 50,
        })
    with pytest.raises(ValidationError):
        OpportunityTimingOutput.model_validate({
            "entry_quality": "good", "falling_knife_risk": "low",
            "risk_reward_view": "good", "recommended_signal_state": "strong_buy",
            "reason": "x", "confidence": 80,
        })
    with pytest.raises(ValidationError):
        SpeculativePositionMonitorOutput.model_validate({
            "ticker": "IONQ", "position_status": "sell_now", "catalyst_status": "alive",
            "momentum_status": "strong", "days_held": 2, "recommended_action": "hold",
            "reason": "x", "red_flags": [], "confidence": 70,
        })


def test_calibration_schema_requires_no_auto_apply():
    payload = {
        "status": "ok", "period_start": "2026-06-01", "period_end": "2026-07-01",
        "summary": "x", "rejected_winners": [], "false_positives": [],
        "threshold_suggestions": [], "recommendations": [], "do_not_auto_apply": False,
    }
    with pytest.raises(ValidationError):
        CalibrationOutput.model_validate(payload)
