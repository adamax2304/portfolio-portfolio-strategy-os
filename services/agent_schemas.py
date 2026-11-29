"""Strict structured-output contracts for the MVP agent layer."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictAgentModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class EvidenceClaim(StrictAgentModel):
    claim: str = Field(max_length=360)
    evidence_ids: list[str] = Field(max_length=4)
    claim_type: Literal["FACT", "INFERENCE", "SCENARIO"]
    confidence: float = Field(ge=0, le=100)


class AgentResearchRequest(StrictAgentModel):
    question: str = Field(max_length=400)
    reason: str = Field(max_length=400)
    category: Literal[
        "classification", "business", "financials", "valuation", "expectations",
        "events", "analyst_context", "event_confirmation", "macro_context",
        "drawdown_context",
    ]
    missing_fields: list[str] = Field(default_factory=list, max_length=8)
    priority: Literal["LOW", "MEDIUM", "HIGH"] = "HIGH"


class CoreIGQSResearchPlanOutput(StrictAgentModel):
    ticker: str
    research_requests: list[AgentResearchRequest] = Field(default_factory=list, max_length=2)
    unresolved_gaps: list[str] = Field(default_factory=list, max_length=5)


class CoreIGQSForwardReturnOutput(StrictAgentModel):
    base_5y_pct: float | None = Field(default=None, ge=-100, le=100)
    bear_5y_pct: float | None = Field(default=None, ge=-100, le=100)
    bull_5y_pct: float | None = Field(default=None, ge=-100, le=100)
    assumptions: list[str] = Field(default_factory=list, max_length=4)
    source_as_of: str | None = Field(default=None, max_length=40)


class CoreIGQSAssessmentOutput(StrictAgentModel):
    """Grounded assessment consumed by the deterministic IG-QS allocator."""

    ticker: str
    assessment_kind: Literal["OPERATING_COMPANY", "FUND", "RESERVE"]
    thesis_status: Literal[
        "THESIS_STRENGTHENING", "THESIS_INTACT", "THESIS_WATCH",
        "THESIS_WEAKENING", "THESIS_BROKEN", "UNKNOWN",
    ]
    valuation_state: Literal["ATTRACTIVE", "FAIR", "EXPENSIVE", "UNKNOWN"]
    revisions: Literal[
        "IMPROVING", "STABLE", "WEAKENING", "NOT_APPLICABLE", "UNKNOWN",
    ]
    forward_return: CoreIGQSForwardReturnOutput
    diversification_score: float | None = Field(default=None, ge=0, le=100)
    implementation_score: float | None = Field(default=None, ge=0, le=100)
    fundamental_change_verified: bool
    holdings_fee_reviewed: bool
    wrapper_exposure_reviewed: bool
    fundamental_change: str | None = Field(default=None, max_length=700)
    key_risk: str | None = Field(default=None, max_length=500)
    invalidation: str | None = Field(default=None, max_length=500)
    why_not_wait: str | None = Field(default=None, max_length=500)
    confidence: float = Field(ge=0, le=100)
    capital_readiness: Literal["READY", "WATCH", "BLOCKED"]
    data_gaps: list[str] = Field(default_factory=list, max_length=8)
    claims: list[EvidenceClaim] = Field(default_factory=list, max_length=6)
    research_requests: list[AgentResearchRequest] = Field(default_factory=list, max_length=2)


class NewsEventReview(StrictAgentModel):
    ticker: str
    headline: str
    event_type: Literal[
        "contract", "earnings", "guidance", "regulation", "downgrade",
        "insider", "13f", "dilution", "lawsuit", "acquisition",
        "bankruptcy", "recall", "product", "macro", "noise", "unknown",
        "guidance_cut", "fundamental_reset", "restructuring", "divestiture",
        "impairment", "accounting_change", "business_model_change",
        "segment_acceleration", "margin_inflection", "backlog_acceleration",
        "fcf_inflection", "capacity_expansion", "new_end_market",
        "business_transformation", "customer_prepayment",
        "capacity_reservation", "non_cancellable_backlog", "long_term_supply",
    ]
    event_strength: Literal["low", "medium", "high"]
    sentiment: Literal["positive", "neutral", "negative", "mixed"]
    catalyst_quality: Literal["strong", "medium", "weak", "fake", "unknown"]
    already_priced_in: Literal["unlikely", "possible", "likely", "unknown"]
    affected_modes: list[Literal["core", "opportunity", "speculative"]]
    summary: str
    red_flags: list[str]


class NewsEventClassifierOutput(StrictAgentModel):
    items: list[NewsEventReview]


class DiscoveryScoutCandidate(StrictAgentModel):
    ticker: str
    decision: Literal["RESEARCH_NOW", "WATCH", "IGNORE", "RISK_REVIEW"]
    recommended_mode: Literal["opportunity", "speculative", "portfolio_review"]
    priority_score: float = Field(ge=0, le=100)
    confidence: float = Field(ge=0, le=100)
    time_horizon: Literal[
        "intraday", "1-2 days", "2-7 days", "1-6 months",
        "3-12 months", "1-24 months", "unknown",
    ]
    catalyst_assessment: str
    thesis: str
    key_risks: list[str]
    requires_opening_confirmation: bool


class DiscoveryScoutOutput(StrictAgentModel):
    candidates: list[DiscoveryScoutCandidate]


class EmergingMilestone(StrictAgentModel):
    milestone_id: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=400)
    status: Literal["PENDING", "ACHIEVED", "MISSED", "INVALIDATED"] = "PENDING"
    probability: float = Field(ge=0, le=100)
    expected_by: str | None = Field(default=None, max_length=40)
    dependencies: list[str] = Field(default_factory=list, max_length=5)
    evidence_ids: list[str] = Field(default_factory=list, max_length=6)


class EmergingDiscoveryAnalystOutput(StrictAgentModel):
    business_change: Literal["YES", "NO", "UNCLEAR"]
    change_type: Literal[
        "REVENUE_ACCELERATION", "ARR_ACCELERATION", "BACKLOG_INFLECTION",
        "MARGIN_INFLECTION", "FCF_INFLECTION", "COMMERCIALIZATION",
        "CAPACITY_EXPANSION", "CUSTOMER_VALIDATION", "GOVERNMENT_VALIDATION",
        "BUSINESS_MODEL_CHANGE", "STRATEGIC_FINANCING", "MANAGEMENT_CHANGE",
        "OTHER", "NONE",
    ]
    materiality: float = Field(ge=0, le=100)
    novelty: float = Field(ge=0, le=100)
    durability: float = Field(ge=0, le=100)
    causal_confidence: float = Field(ge=0, le=100)
    expected_impact: str = Field(max_length=800)
    horizon: Literal["0-6 months", "6-18 months", "18-36 months", "3+ years", "unknown"]
    reasoning_summary: str = Field(max_length=1200)
    evidence_ids: list[str] = Field(default_factory=list, max_length=12)
    counterevidence_ids: list[str] = Field(default_factory=list, max_length=12)
    falsification_conditions: list[str] = Field(default_factory=list, max_length=8)
    missing_information: list[str] = Field(default_factory=list, max_length=8)
    deeper_research_required: bool


class ThemeRescanAction(StrictAgentModel):
    action: Literal["RESCAN_THEME", "RESCAN_COMPANIES", "MONITOR", "NONE"]
    target: str = Field(max_length=160)
    reason: str = Field(max_length=400)


class EmergingTheme(StrictAgentModel):
    theme_id: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=140)
    thesis: str = Field(max_length=900)
    causal_chain: list[str] = Field(default_factory=list, max_length=8)
    structural_driver: str = Field(max_length=400)
    bottleneck: str = Field(max_length=400)
    key_metrics: list[str] = Field(default_factory=list, max_length=8)
    bear_case: str = Field(max_length=600)
    invalidation_conditions: list[str] = Field(default_factory=list, max_length=6)
    maturity: Literal["EMERGING", "VALIDATING", "ESTABLISHED", "CROWDED", "DECLINING"]
    crowding: float = Field(ge=0, le=100)
    relevance: float = Field(ge=0, le=100)
    confidence: float = Field(ge=0, le=100)
    evidence_ids: list[str] = Field(default_factory=list, max_length=12)
    counterevidence_ids: list[str] = Field(default_factory=list, max_length=8)


class EmergingThemeMapperOutput(StrictAgentModel):
    themes: list[EmergingTheme] = Field(default_factory=list, max_length=4)
    primary_theme_id: str | None = Field(default=None, max_length=100)
    rescan_actions: list[ThemeRescanAction] = Field(default_factory=list, max_length=6)


class EmergingOperatingScenario(StrictAgentModel):
    name: Literal["BULL", "BASE", "BEAR"]
    revenue_assumption: str = Field(max_length=500)
    margin_assumption: str = Field(max_length=500)
    fcf_assumption: str = Field(max_length=500)
    evidence_ids: list[str] = Field(default_factory=list, max_length=8)


class EmergingCatalystReview(StrictAgentModel):
    catalyst: str = Field(max_length=300)
    expected_date: str = Field(max_length=40)
    metric_to_watch: str = Field(max_length=300)
    bullish_confirmation: str = Field(max_length=500)
    thesis_warning: str = Field(max_length=500)
    evidence_ids: list[str] = Field(default_factory=list, max_length=8)


class EmergingBusinessAnalystOutput(StrictAgentModel):
    decision: Literal["DROP", "WATCH", "DEEP_RESEARCH", "PROMOTE_TO_OPPORTUNITY"]
    idea_type: Literal[
        "COMPOUNDER", "RERATING", "COMMERCIALIZATION", "BINARY_VENTURE",
    ]
    thesis: str = Field(max_length=1500)
    business_discovery_score: float = Field(ge=0, le=100)
    survivability_score: float = Field(ge=0, le=100)
    expectations_gap_score: float | None = Field(default=None, ge=0, le=100)
    expectations_gap_status: Literal["AVAILABLE", "INSUFFICIENT_DATA"] | None = None
    freshness_score: float | None = Field(default=None, ge=0, le=100)
    evidence_quality_score: float = Field(ge=0, le=100)
    primary_source_quality_score: float | None = Field(default=None, ge=0, le=100)
    data_consistency_score: float | None = Field(default=None, ge=0, le=100)
    causal_thesis_confidence_score: float | None = Field(default=None, ge=0, le=100)
    expectations_evidence_quality_score: float | None = Field(default=None, ge=0, le=100)
    portfolio_fit_score: float = Field(ge=0, le=100)
    evidence_ids: list[str] = Field(default_factory=list, max_length=16)
    counterevidence_ids: list[str] = Field(default_factory=list, max_length=12)
    open_questions: list[str] = Field(default_factory=list, max_length=10)
    milestones: list[EmergingMilestone] = Field(default_factory=list, max_length=10)
    falsification_conditions: list[str] = Field(default_factory=list, max_length=8)
    operating_scenarios: list[EmergingOperatingScenario] = Field(default_factory=list, max_length=3)
    catalyst_calendar: list[EmergingCatalystReview] = Field(default_factory=list, max_length=10)
    handoff_hypothesis: str = Field(max_length=1200)
    label: Literal[
        "HIGH_ASYMMETRY_HIGH_RISK", "TOO_EARLY", "TOO_LATE",
        "WATCH_FOR_RESET", "REJECT_SHITCO", "RESEARCH_NOW", "MONITOR",
    ]


class ResearchBriefOutput(StrictAgentModel):
    ticker: str
    mode: Literal["core", "opportunity", "speculative"]
    summary: str = Field(max_length=700)
    bull_case: list[str] = Field(max_length=3)
    bear_case: list[str] = Field(max_length=3)
    catalysts: list[str] = Field(max_length=3)
    risks: list[str] = Field(max_length=3)
    what_changed: str = Field(max_length=700)
    decision_support: Literal["supports_signal", "neutral", "weakens_signal"]
    confidence: float = Field(ge=0, le=100)
    claims: list[EvidenceClaim] = Field(default_factory=list, max_length=4)
    research_requests: list["AgentResearchRequest"] = Field(default_factory=list, max_length=2)


class SpeculativeScenario(StrictAgentModel):
    name: Literal["bull", "base", "bear"]
    price_target: float = Field(gt=0)
    probability_pct: float = Field(ge=0, le=100)
    rationale: str = Field(max_length=220)


class SpeculativeValidatorOutput(StrictAgentModel):
    verdict: Literal["approve", "watch", "reject"]
    confidence: float = Field(ge=0, le=100)
    catalyst_quality: Literal["strong", "medium", "weak", "fake", "unknown"]
    chase_risk: Literal["low", "medium", "high"]
    liquidity_risk: Literal["low", "medium", "high"]
    exit_plan_quality: Literal["clear", "weak", "missing"]
    suggested_horizon: Literal[
        "1-6 hours", "same session", "2-7 days", "unknown",
    ]
    red_flags: list[str] = Field(max_length=4)
    reason: str = Field(max_length=420)
    # Debate Engine (v2.0): the strongest arguments for/against this trade,
    # distinct from red_flags (hard veto triggers). signal_review_agent
    # receives both as debate_context and acts as the final judge.
    bull_case: list[str] = Field(max_length=3)
    bear_case: list[str] = Field(max_length=3)
    # Scenario Engine (v2.0): exactly one bull/base/bear scenario each.
    # Expected value is computed from these in code (see
    # speculative_catalyst_validator.py), never by the model directly —
    # these are a qualitative estimate, not a calibrated probability.
    scenarios: list[SpeculativeScenario]

    @model_validator(mode="after")
    def scenarios_are_exactly_bull_base_bear_and_sum_near_100(self):
        names = sorted(s.name for s in self.scenarios)
        if names != ["base", "bear", "bull"]:
            raise ValueError("scenarios must contain exactly one each of bull, base, bear")
        total = sum(s.probability_pct for s in self.scenarios)
        if not (95.0 <= total <= 105.0):
            raise ValueError(f"scenario probabilities must sum to ~100, got {total}")
        return self


class SignalReviewDecision(StrictAgentModel):
    ticker: str
    mode: Literal["core", "opportunity", "speculative"]
    decision: Literal["send", "watch", "reject"]
    reason: str = Field(max_length=360)
    adjusted_amount_usd: float | None = Field(default=None, ge=0)
    adjusted_confidence: float | None = Field(default=None, ge=0, le=100)
    red_flags: list[str] = Field(default_factory=list, max_length=3)
    human_review_required: bool
    # Debate Engine (v2.0): only meaningful when the candidate carried a
    # debate_context (speculative, validator reached it) — otherwise null.
    debate_verdict: Literal["bull_case_wins", "bear_case_wins", "mixed"] | None = None
    claims: list[EvidenceClaim] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def structured_adjustments_match_reason(self):
        if self.decision != "send" and self.adjusted_amount_usd == 0:
            self.adjusted_amount_usd = None
        if self.decision == "send" and self.adjusted_amount_usd == 0:
            raise ValueError("send decision cannot use a zero adjusted amount")
        if self.decision != "send":
            return self
        reason = self.reason.casefold()
        adjustment = r"(?:downgrad\w*|lower\w*|reduc\w*|shrink\w*|smaller)"
        confidence_claim = bool(re.search(
            rf"(?:{adjustment}.{{0,35}}confidence|confidence.{{0,35}}{adjustment}|"
            r"confidence\s*(?:from\s*)?\d+(?:\.\d+)?\s*(?:->|to)\s*\d+)",
            reason,
        ))
        amount_claim = bool(re.search(
            rf"(?:{adjustment}.{{0,35}}(?:amount|size|position)|"
            rf"(?:amount|size|position).{{0,35}}{adjustment})",
            reason,
        ))
        if confidence_claim and self.adjusted_confidence is None:
            raise ValueError(
                "reason claims a confidence reduction but adjusted_confidence is null"
            )
        if amount_claim and self.adjusted_amount_usd is None:
            raise ValueError(
                "reason claims an amount reduction but adjusted_amount_usd is null"
            )
        return self


class SignalReviewOutput(StrictAgentModel):
    market_context: str = Field(max_length=420)
    decisions: list[SignalReviewDecision] = Field(max_length=12)


class PortfolioCopilotOutput(StrictAgentModel):
    answer: str
    confidence: float = Field(ge=0, le=100)
    used_sources: list[str]
    suggested_commands: list[str]
    preferred_scenario_ticker: str | None = Field(default=None, max_length=16)


class CalibrationSuggestion(StrictAgentModel):
    config_path: str
    current_value: float | int | str | bool | None
    suggested_value: float | int | str | bool | None
    reason: str
    confidence: float = Field(ge=0, le=100)


class CalibrationOutput(StrictAgentModel):
    status: Literal["ok", "insufficient_sample_size"]
    period_start: str
    period_end: str
    summary: str
    rejected_winners: list[dict]
    false_positives: list[dict]
    threshold_suggestions: list[CalibrationSuggestion]
    recommendations: list[str]
    do_not_auto_apply: Literal[True]


def _short_quality_summary(value, maximum):
    if isinstance(value, str) and len(value.strip()) > maximum:
        return value.strip()[:maximum - 3].rstrip() + "..."
    return value


class QualityFinding(StrictAgentModel):
    finding_code: Literal[
        "FALSE_POSITIVE", "FALSE_NEGATIVE", "ENTRY_QUALITY",
        "STOP_PLACEMENT", "TARGET_PLACEMENT", "CATALYST_GROUNDING",
        "DATA_FRESHNESS", "RESEARCH_COMPLETENESS", "CLASSIFICATION_ERROR",
        "EVENT_RISK", "AGENT_DEGRADED", "PIPELINE_HEALTH",
        "CAPITAL_SAFETY", "OUTCOME_MEASUREMENT", "VOLUME_OR_LIQUIDITY",
        "TIMING_CONFIDENCE", "DISCOVERY_MISS", "THESIS_MONITORING",
        "NO_ISSUE",
    ]
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    title: str = Field(min_length=1, max_length=140)
    summary: str = Field(min_length=1, max_length=420)
    root_cause: str = Field(min_length=1, max_length=320)
    recommendation: str = Field(min_length=1, max_length=360)
    action: Literal["OBSERVE", "INVESTIGATE", "CREATE_PROPOSAL"]
    confidence: float = Field(ge=0, le=100)
    sample_size: int = Field(ge=0)
    recurrence_count: int = Field(ge=0)
    case_ids: list[str] = Field(default_factory=list, max_length=6)
    evidence_refs: list[str] = Field(default_factory=list, max_length=6)

    @field_validator("summary", mode="before")
    @classmethod
    def compact_summary(cls, value):
        return _short_quality_summary(value, 420)


class QualityCaseReview(StrictAgentModel):
    case_id: str = Field(min_length=1, max_length=80)
    verdict: Literal["NO_ISSUE", "ISSUE", "DATA_GAP"]
    summary: str = Field(min_length=1, max_length=180)

    @field_validator("summary", mode="before")
    @classmethod
    def compact_summary(cls, value):
        return _short_quality_summary(value, 180)


class QualityAuditorOutput(StrictAgentModel):
    status: Literal["OK", "INSUFFICIENT_DATA", "DEGRADED"]
    mode: Literal["OPPORTUNITY", "EMERGING", "MOMENTUM", "SWING", "CORE"]
    period_start: str = Field(min_length=1, max_length=40)
    period_end: str = Field(min_length=1, max_length=40)
    case_reviews: list[QualityCaseReview] = Field(default_factory=list, max_length=6)
    summary: str = Field(min_length=1, max_length=900)
    findings: list[QualityFinding] = Field(default_factory=list, max_length=4)
    positive_observations: list[str] = Field(default_factory=list, max_length=5)
    data_gaps: list[str] = Field(default_factory=list, max_length=5)
    confidence: float = Field(ge=0, le=100)
    do_not_auto_apply: Literal[True]


class ImprovementProposalDraft(StrictAgentModel):
    mode: Literal[
        "OPPORTUNITY", "EMERGING", "MOMENTUM", "SWING", "CORE", "CROSS_MODE",
    ]
    proposal_type: Literal[
        "BUG_FIX", "DATA_QUALITY", "OBSERVABILITY", "FILTER_CALIBRATION",
        "RISK_CONTROL", "AGENT_PROMPT", "TEST_COVERAGE", "NO_CHANGE",
    ]
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    confidence: float = Field(ge=0, le=100)
    sample_size: int = Field(ge=0)
    recurrence_count: int = Field(ge=0)
    title: str = Field(min_length=1, max_length=180)
    observed_behavior: str = Field(min_length=1, max_length=1600)
    expected_behavior: str = Field(min_length=1, max_length=1600)
    root_cause: str = Field(min_length=1, max_length=1600)
    proposed_change: str = Field(min_length=1, max_length=2000)
    explicit_non_goals: list[str] = Field(default_factory=list, max_length=10)
    evidence_ids: list[str] = Field(default_factory=list, max_length=30)
    source_case_ids: list[str] = Field(default_factory=list, max_length=30)
    source_report_ids: list[str] = Field(default_factory=list, max_length=12)
    suspected_modules: list[str] = Field(default_factory=list, max_length=12)
    safety_impact: str = Field(max_length=1200)
    expected_metric_change: str = Field(max_length=1200)
    required_tests: list[str] = Field(default_factory=list, max_length=16)
    replay_cases: list[str] = Field(default_factory=list, max_length=16)
    rollback_plan: str = Field(max_length=1200)
    validation_window: str = Field(max_length=500)
    developer_prompt: str = Field(min_length=1, max_length=5000)
    do_not_auto_apply: Literal[True]


class SystemImprovementCoordinatorOutput(StrictAgentModel):
    status: Literal["OK", "INSUFFICIENT_EVIDENCE", "DEGRADED"]
    summary: str = Field(min_length=1, max_length=1800)
    proposals: list[ImprovementProposalDraft] = Field(default_factory=list, max_length=6)
    deferred_findings: list[str] = Field(default_factory=list, max_length=12)
    do_not_auto_apply: Literal[True]


class CoreThesisOutput(StrictAgentModel):
    ticker: str
    thesis_status: Literal["alive", "weakening", "broken", "needs_review", "unknown"]
    evidence_for: list[str]
    evidence_against: list[str]
    recommended_action: Literal["hold", "review", "trim_watch", "no_action"]
    confidence: float = Field(ge=0, le=100)
    reason: str
    research_requests: list["AgentResearchRequest"] = Field(default_factory=list, max_length=2)


class CoreAllocationOutput(StrictAgentModel):
    portfolio_effect: Literal[
        "improves_diversification", "neutral", "worsens_concentration",
    ]
    affected_clusters: list[str]
    concentration_risk: Literal["low", "medium", "high"]
    reason: str
    confidence: float = Field(ge=0, le=100)


class CorePortfolioStewardAction(StrictAgentModel):
    """Advisory-only CORE portfolio action; it deliberately has no sizing field."""

    sector: str = Field(min_length=1, max_length=100)
    ticker: str | None = Field(default=None, max_length=24)
    action: Literal[
        "CORE_ADD_REVIEW", "CORE_WATCH", "PAUSE_DCA", "THESIS_REVIEW", "NO_ACTION",
    ]
    priority: Literal["LOW", "MEDIUM", "HIGH"]
    reason: str = Field(min_length=1, max_length=420)
    evidence_ids: list[str] = Field(default_factory=list, max_length=4)
    blockers: list[str] = Field(default_factory=list, max_length=5)


class CorePortfolioStewardResearchRequest(AgentResearchRequest):
    ticker: str = Field(min_length=1, max_length=24)


class CorePortfolioStewardOutput(StrictAgentModel):
    portfolio_posture: Literal["NORMAL", "CAUTION", "RISK_REVIEW"]
    summary: str = Field(min_length=1, max_length=1200)
    # The Steward inspects the complete snapshot but reports only changed,
    # material priorities. Guardian remains the complete-alert ledger.
    actions: list[CorePortfolioStewardAction] = Field(default_factory=list, max_length=8)
    research_requests: list[CorePortfolioStewardResearchRequest] = Field(
        default_factory=list, max_length=3
    )
    claims: list[EvidenceClaim] = Field(default_factory=list, max_length=12)
    confidence: float = Field(ge=0, le=100)


class OpportunityCatalystValuationOutput(StrictAgentModel):
    ticker: str
    opportunity_type: Literal[
        "quality_dip", "sector_rotation", "post_earnings_overreaction",
        "valuation_reset", "rerating", "turnaround", "catalyst",
        "special_situation", "post_event", "unknown",
    ]
    valuation_view: Literal["attractive", "fair", "expensive", "unclear"]
    catalyst_quality: Literal["strong", "medium", "weak", "none"]
    value_trap_risk: Literal["low", "medium", "high"]
    verdict: Literal["supports", "neutral", "weakens"]
    reason: str = Field(max_length=1200)
    confidence: float = Field(ge=0, le=100)
    claims: list[EvidenceClaim] = Field(default_factory=list, max_length=6)
    research_requests: list["AgentResearchRequest"] = Field(default_factory=list, max_length=2)


class OpportunityTimingOutput(StrictAgentModel):
    entry_quality: Literal["good", "acceptable", "poor", "too_early", "too_late"]
    falling_knife_risk: Literal["low", "medium", "high"]
    risk_reward_view: Literal["good", "mixed", "poor", "unknown"]
    recommended_signal_state: Literal["send", "watch", "reject"]
    reason: str = Field(max_length=1200)
    confidence: float = Field(ge=0, le=100)
    claims: list[EvidenceClaim] = Field(default_factory=list, max_length=6)


class SpeculativePositionMonitorOutput(StrictAgentModel):
    ticker: str
    position_status: Literal["hold", "trim_watch", "exit_watch", "review", "no_action"]
    catalyst_status: Literal["alive", "fading", "broken", "unknown"]
    momentum_status: Literal["strong", "neutral", "weakening", "broken"]
    days_held: int = Field(ge=0)
    recommended_action: Literal["hold", "review", "trim_watch", "exit_watch"]
    reason: str
    red_flags: list[str]
    confidence: float = Field(ge=0, le=100)


class SpeculativePostMortemOutput(StrictAgentModel):
    ticker: str
    outcome_summary: str
    entry_quality: Literal["early", "good", "late", "bad", "unknown"]
    catalyst_assessment: Literal["real", "weak", "fake", "faded", "unknown"]
    exit_quality: Literal["good", "late", "too_early", "unknown"]
    lessons: list[str]
    filter_improvement_suggestions: list[str]
    module_failed: str | None = None
    confidence: float = Field(ge=0, le=100)


class GlobalRiskPolicyReview(StrictAgentModel):
    keep: list[str]
    tighten: list[str]
    do_not_relax: list[str]


class GlobalMarketRiskReviewOutput(StrictAgentModel):
    verdict: Literal["CONFIRM_REGIME", "DOWNGRADE_RISK", "UPGRADE_RISK"]
    confidence: float = Field(ge=0, le=100)
    executive_summary: str
    bull_case: list[str]
    bear_case: list[str]
    key_risk_drivers: list[str]
    false_alarm_arguments: list[str]
    next_24h_watchlist: list[str]
    next_7d_watchlist: list[str]
    portfolio_actions: list[str]
    system_policy_review: GlobalRiskPolicyReview
