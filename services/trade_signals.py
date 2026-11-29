"""Trade signal generation — background-analyst mode (user-set enhancement,
not from ТЗ, but layered strictly on top of the existing rule-based engine).

The daily digest/analyze already computes candidate pools (buy_candidates,
opportunities, speculative candidates) — this module turns them into a
STRICT, ranked, budget-aware subset: a small review shortlist per lane (CORE /
OPPORTUNITY / SPECULATIVE), only when a candidate clears a purpose-built
0-100 score (trade_signals.min_score_<lane>). This is a DIFFERENT scale from
scoring.core_score / opportunity_score / speculative_score, which gate what
the daily digest merely *shows* — those thresholds are deliberately loose
(so the digest stays informative); this module's bar is deliberately strict
(so Telegram stays quiet unless something is genuinely actionable).

Three lanes run independently (§2: speculative_sleeve is a separate pool,
added on top of long_term_book — CORE/OPPORTUNITY budget exhaustion must
never block SPECULATIVE, and a full speculative sleeve must never block
CORE). Each lane:
  1. Filters candidates through HARD GATES (valuation failed, macro
     kill-switch, sector overweight, budget too small, speculative limits) —
     excluded outright, no partial credit.
  2. Scores the survivors 0-100 (soft points — never overrides a hard gate).
  3. Picks a bounded shortlist that clears trade_signals.min_score_*.
  4. Sizes each proposal (budget-aware) for AI review. The final clamp keeps at
     most one approved signal per lane before persistence/Telegram.

Dedupe/upgrade (dedupe_and_persist) is a separate, DB-aware step so
generate_signals() itself stays pure and unit-testable without a database.
"""
from __future__ import annotations

import json
import hashlib
import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

from app.config import CACHE_DIR
from services import (analyst_revisions, core_capital_safety, core_ig_qs, core_pacing, core_portfolio_manager, core_strategy, corporate_actions, correlated_underlying, db,
                     intraday_data, intraday_setup, intraday_timeframes, live_quote,
                     liquidity_structure, market_structure,
                     mexc_stock_futures, multi_timeframe, prices as prices_module,
                     post_earnings,
                     relative_strength, sector_context, setup_classifier, short_interest, speculative,
                     speculative_data_quality, speculative_risk, technicals, tokenized_assets)

log = logging.getLogger("trade_signals")

CORE, OPPORTUNITY, SPECULATIVE = "core", "opportunity", "speculative"


def _reward_risk_mapping(value: Any) -> dict[str, Any] | None:
    """Normalize pre-v3 scalar R:R payloads at the signal boundary.

    ``reward_risk`` is a presentation object; new signal construction must
    always provide a mapping.  Older persisted MEXC discovery rows briefly
    stored the TP1 ratio as a scalar, so accepting that legacy shape here keeps
    research/agent serialization audit-safe without turning it into a new
    capital input (tier-specific R:R remains the capital gate).
    """
    if isinstance(value, dict):
        return dict(value)
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return None
    return {"ratio_tp1": ratio, "legacy_scalar": True}
# Batch 18.4: shared cache dir for Finnhub live quotes + yfinance intraday
# reads (services/market_data_cache.py) — one location so the automated
# pipeline, the manual research chat, and multiple stages within one run
# all dedupe against each other, not just within a single process.
MARKET_DATA_CACHE_DIR = CACHE_DIR / "market_data"

HORIZON_CORE = "3-5 years"
HORIZON_OPPORTUNITY = "1-24 months (sweet spot 3-12 months)"

_LANE_LABEL = {CORE: "CORE BUILD-OUT", OPPORTUNITY: "OPPORTUNITY", SPECULATIVE: "SPECULATIVE"}


def _opportunity_v2_cfg(cfg) -> dict[str, Any]:
    value = getattr(cfg, "opportunity_v2_cfg", None)
    if value is None:
        value = getattr(cfg, "strategy", {}).get("opportunity_v2", {})
    return value if isinstance(value, dict) and value else {"enabled": False}


def _speculative_v2_cfg(cfg) -> dict[str, Any]:
    value = getattr(cfg, "speculative_v2_cfg", None)
    if value is None:
        value = getattr(cfg, "strategy", {}).get("speculative_v2", {})
    return value if isinstance(value, dict) and value else {"enabled": False}


def _apply_technical_context(bundle: dict[str, Any], market_regime: str | None,
                             cfg, correlated_context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Apply only downgrade-only context to an already-built technical setup.

    The technical engine still establishes price structure.  A trade against
    the broad regime has to clear the same setup/volume gates, but carries a
    transparent score penalty instead of being silently treated as aligned.
    """
    if not bundle:
        return bundle
    result = dict(bundle)
    direction = str(result.get("direction") or "long").lower()
    regime = str(market_regime or "").strip().lower()
    counter = (
        (direction == "short" and regime in {"bull", "bullish"})
        or (direction == "long" and regime in {"bear", "bearish", "high-vol"})
    )
    settings = _speculative_v2_cfg(cfg)
    penalties = dict(result.get("penalties") or {})
    counter_evidence = list(result.get("counter_evidence") or [])
    total_penalty = 0.0
    if counter:
        penalty = float(settings.get("countertrend_regime_penalty", 8.0))
        penalties["countertrend_market_regime"] = round(penalty, 1)
        total_penalty += penalty
        counter_evidence.append(
            f"{str(market_regime).upper()} market regime conflicts with {direction.upper()} direction"
        )
    if correlated_underlying.conflicts(direction, correlated_context):
        penalty = float(settings.get("correlated_underlying_penalty", 7.0))
        penalties["correlated_underlying"] = round(penalty, 1)
        total_penalty += penalty
        counter_evidence.append(
            f"{correlated_context.get('proxy')} is {correlated_context.get('direction')}; "
            f"this conflicts with the {direction.upper()} equity thesis"
        )
    if not total_penalty:
        result["correlated_underlying"] = correlated_context or {
            "status": "NOT_APPLICABLE"
        }
        return result
    result["penalties"] = penalties
    result["score"] = round(max(0.0, float(result.get("score") or 0.0) - total_penalty), 1)
    result["counter_evidence"] = counter_evidence
    result["correlated_underlying"] = correlated_context or {"status": "NOT_APPLICABLE"}
    blockers = list(result.get("activation_blockers") or [])
    floor = float(settings.get("candidate_score_min", 58))
    if result["score"] < floor:
        result["activation_ready"] = False
        result["status"] = "WATCH"
        blockers.append("countertrend-adjusted score is below the candidate floor")
    result["activation_blockers"] = blockers
    return result


@dataclass
class TradeSignal:
    ticker: str
    mode: str                       # core / opportunity / speculative
    amount_usd: float
    score: float                    # 0-100, this module's own scale
    confidence: float                # 0-100, shown to the user
    horizon: str
    thesis: list[str]                # "why now" bullets
    risks: list[str]                 # "why not bigger / what could go wrong" bullets
    action: str = "buy"
    sector: str | None = None
    urgency: str = "Medium"
    tradingview_url: str = ""
    portfolio_phase: str | None = None
    ai_verdict: str | None = None
    ai_reason: str | None = None
    ai_red_flags: list[str] = field(default_factory=list)
    ai_review_details: dict[str, Any] = field(default_factory=dict)
    # Populated for speculative signals only (see _make_speculative_signal) —
    # the price levels were already being computed via speculative_risk.py's
    # stop/TP math and folded into free-text `risks` bullets; these fields
    # let render_telegram show them as distinct Entry/Stop/Targets lines
    # instead. None/empty for core/opportunity signals, no behavior change.
    entry_price: float | None = None
    stop_price: float | None = None
    target_prices: list[float] = field(default_factory=list)
    # v2.0 additions — populated for speculative signals only (see
    # _make_speculative_signal / setup_classifier.py / Debate Engine in
    # services/agents/speculative_catalyst_validator.py + signal_review_agent.py).
    # None/empty for core/opportunity, no behavior or render change for those lanes.
    setup_type: str | None = None
    entry_tiers: dict[str, float] = field(default_factory=dict)
    position_size_tier: str | None = None
    risk_pct: float | None = None
    bull_case: list[str] = field(default_factory=list)
    bear_case: list[str] = field(default_factory=list)
    debate_verdict: str | None = None
    # Scenario Engine / Expected Value Engine (v2.0). scenarios: list of
    # {"name": "bull"/"base"/"bear", "price_target", "probability_pct",
    # "rationale"} — a qualitative LLM estimate, not a calibrated
    # probability (see render_telegram's disclaimer). expected_value_pct is
    # computed in code from scenarios + entry_price, never by the model.
    scenarios: list[dict[str, Any]] = field(default_factory=list)
    expected_value_pct: float | None = None
    # Volume Intelligence / Relative Strength (v2.0 Phase 2) — rule-based,
    # no LLM. volume_tier/liquidity_tier from setup_classifier.classify_volume;
    # relative_strength_tier/excess_pct from relative_strength.classify vs SPY.
    volume_tier: str | None = None
    liquidity_tier: str | None = None
    relative_strength_tier: str | None = None
    relative_strength_excess_pct: float | None = None
    # Catalyst Intelligence / Earnings Risk (v2.0) — surfaces data
    # event_calendar.py already computes; see _catalyst_summary.
    catalyst_summary: str | None = None
    # News Impact Scoring (v2.0): -5..+5, deterministic mapping of already-
    # classified news (see services/news.py::impact_score). None means "no
    # classified news for this ticker", not "confirmed neutral" (0 is real).
    news_impact_score: int | None = None
    # Institutional Intelligence expansion (v2.0): Short Interest + Analyst
    # Revisions, both free via yfinance (services/short_interest.py,
    # services/analyst_revisions.py). Informational only.
    short_interest_tier: str | None = None
    short_percent_of_float: float | None = None
    analyst_momentum: str | None = None
    # Risk Officer (v3.0, speculative-only) — services/speculative_risk.py::
    # risk_officer_review. Correlation/sector-concentration check within the
    # open speculative sleeve; advisory only (like speculative.check_add),
    # so it never blocks a signal, only shrinks amount_usd and explains why.
    risk_officer_verdict: str | None = None
    risk_officer_reason: str | None = None
    # Idea Quality vs Entry Quality (v3.0, speculative-only) — separates "is
    # this a good asset" from "is now a good time to buy it". Both 0-100,
    # rule-based weighted heuristic over fields already computed elsewhere
    # in this function (see _idea_entry_quality) — not a new data source.
    idea_quality_score: float | None = None
    # ``entry_quality_score`` remains the compatible storage field.  Its
    # user-facing meaning is now explicitly "Current Entry Readiness" rather
    # than a flattering score for hypothetical levels.
    entry_quality_score: float | None = None
    level_quality_score: float | None = None
    post_activation_entry_potential_score: float | None = None
    risk_control_quality_score: float | None = None
    event_context: dict[str, Any] = field(default_factory=dict)
    levels_status: str = "CURRENT"
    recalculation_required: bool = False
    activation_allowed: bool = True
    # Trade Construction Engine (v3.0, speculative-only) — splits amount_usd
    # across the existing entry_tiers ladder into a suggested scale-in plan.
    # Purely informational: this project never places orders, so this is
    # advisory, not an execution instruction. See _position_tranches.
    position_tranches: list[dict[str, Any]] = field(default_factory=list)
    # Regime Memory (v3.0) — the market regime (services/market_regime.py::
    # detect, Bull/Bear/Range/High-vol) active when this signal was
    # created. Foundation for later "this setup performs best in regime X"
    # aggregation once enough history accumulates — not computed here.
    market_regime: str | None = None
    # Decision Confidence Breakdown (v3.0, speculative-only) — how much is
    # actually known along 5 independent axes, instead of one blended
    # confidence number. Distinct from idea_quality_score/entry_quality_score
    # (which score "how good"): this scores "how many independent
    # confirmations exist". entry_quality_score IS reused directly for the
    # "entry" axis — that concept doesn't need a second formula.
    confidence_breakdown: dict[str, float] = field(default_factory=dict)
    # Signal Quality Score Upgrade (v3.0, speculative-only) — a weighted
    # TOTAL SCORE (Idea 30% / Entry 25% / Catalyst 20% / Risk-Reward 15% /
    # Market 10%) shown ALONGSIDE the existing rule-based `score`, not
    # replacing it — `score` still gates min_score_speculative and every
    # other threshold in this pipeline; rewiring that formula would be a
    # much bigger, riskier change than surfacing this breakdown. See
    # _total_score.
    total_score: float | None = None
    total_score_breakdown: dict[str, float] = field(default_factory=dict)
    # Advanced Market Data Layer (Module 16, speculative-only) — Daily/Weekly/
    # Monthly trend alignment, HH/HL/LH/LL structure + breakout state, nearest
    # unfilled Fair Value Gap, and the 5-axis Technical Score that combines
    # them with volume/entry-quality. None/empty whenever OHLC history wasn't
    # available (e.g. a brand-new or thinly-traded ticker) — never fabricated.
    multi_timeframe_alignment: str | None = None
    market_structure_pattern: str | None = None
    breakout_event: dict[str, Any] | None = None
    fvg_nearest: dict[str, Any] | None = None
    technical_score: dict[str, Any] | None = None
    # Live Quote Cross-Check (Batch 17, speculative-only) — Finnhub /quote vs
    # the yfinance price already used for entry_price, surfaced explicitly
    # instead of staying an invisible internal check. See services/live_quote.py.
    data_source: str | None = None
    data_timestamp: int | None = None
    data_age_seconds: float | None = None
    market_session: str | None = None
    data_freshness: str | None = None      # FRESH / DELAYED / STALE
    data_conflict: dict[str, Any] | None = None
    # Execution venue identity is intentionally separate from the analytical
    # source. For MEXC contracts, analysis_ticker is the external underlying.
    execution_venue: str | None = None
    analysis_ticker: str | None = None
    liquidity_zones: dict[str, Any] | None = None
    order_blocks: list[dict[str, Any]] = field(default_factory=list)
    intraday_timeframes: dict[str, Any] = field(default_factory=dict)
    intraday_conflict: bool = False
    corporate_action_flag: dict[str, Any] | None = None
    # Batch 18 — rule-based chase-risk read (low/medium/high/unknown), see
    # _intraday_chase_risk. Distinct from ai_review_details["chase_risk"],
    # which is the LLM's own qualitative judgment from
    # speculative_catalyst_validator and only exists when that agent ran.
    chase_risk: str | None = None
    # Batch 23 (spec-consult finalization) — raw fields that were already
    # being computed by _market_data_layer/_make_speculative_signal but
    # discarded before reaching TradeSignal (see the acceptance audit's
    # Critical Finding #1). Purely additive: all default None, so any
    # existing caller/render path that never reads them is unaffected.
    market_structure_detail: dict[str, Any] | None = None   # market_structure.structure_label()'s full output
    support_resistance: dict[str, Any] | None = None        # market_structure.support_resistance()'s output
    indicators: dict[str, Any] | None = None                # raw RSI/EMA/SMA/MACD/Bollinger/StochRSI/ATR/ADX/rel-volume
    mtf_detail: dict[str, Any] | None = None                # per-timeframe candle_count/timestamp/OHLCV/freshness for D/W/M
    reward_risk: dict[str, Any] | None = None                # plain risk/reward-per-share + ratio, derived from entry/stop/tp1
    signal_status: str = "READY"
    precision_allowed: bool = True
    volume_confirmation: dict[str, Any] = field(default_factory=dict)
    reward_risk_by_tier: dict[str, dict[str, Any]] = field(default_factory=dict)
    target_source: str | None = None
    target_confidence: str | None = None
    setup_regime_compatibility: str | None = None
    compatibility_penalty: float = 0.0
    compatibility_reason: str | None = None
    chase_inputs: dict[str, Any] = field(default_factory=dict)
    execution_quality: dict[str, Any] | None = None
    data_integrity_audit: dict[str, Any] = field(default_factory=dict)
    # Canonical portfolio-wide risk policy. Populated from the latest
    # deterministic global_market_risk snapshot and applied downgrade-only.
    global_risk_regime: str | None = None
    global_risk_score: float | None = None
    global_structural_risk_score: float | None = None
    global_tactical_risk_score: float | None = None
    global_tactical_regime: str | None = None
    global_policy_basis: str | None = None
    global_risk_multiplier: float = 1.0
    global_policy_impact: str | None = None
    # CORE-only Portfolio Manager Experience. The full deterministic context
    # is persisted with the recommendation and ignored by other lanes.
    strategic_entry_quality_score: float | None = None
    current_entry_timing_score: float | None = None
    core_portfolio_context: dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        return f"{self.ticker}|{self.mode}|{self.action}"

    def idea_key(self) -> str:
        """Stable identity across WATCH/ARMED WATCH/BUY transitions.

        A tokenized MEXC stock contract is executed under its venue symbol but
        analysed as the same underlying.  Keying the lifecycle to that
        underlying prevents parallel, contradictory tickets for one idea.
        """
        canonical = self.analysis_ticker if self.mode == SPECULATIVE and self.analysis_ticker else self.ticker
        suffix = ":data" if self.action == "data_blocked" else ""
        return f"{self.mode}:{str(canonical).upper()}{suffix}"

    def as_dict(self) -> dict[str, Any]:
        # Compact audit snapshot stored with every signal. Full agent prompts
        # and outputs remain in agent_runs; this links the delivered proposal
        # back to its rule/AI/data state without reconstructing a whole run.
        trace = {
            "version": 2,
            "decision_contract_version": "trade_signal_v2",
            "rule_score": round(self.score, 2),
            "display_confidence": round(self.confidence, 2),
            "idea_quality_score": self.idea_quality_score,
            "entry_quality_score": self.entry_quality_score,
            "level_quality_score": self.level_quality_score,
            "post_activation_entry_potential_score": self.post_activation_entry_potential_score,
            "risk_control_quality_score": self.risk_control_quality_score,
            "strategic_entry_quality_score": self.strategic_entry_quality_score,
            "current_entry_timing_score": self.current_entry_timing_score,
            "core_portfolio_context": self.core_portfolio_context or None,
            "event_context": self.event_context or None,
            "levels_status": self.levels_status,
            "recalculation_required": self.recalculation_required,
            "activation_allowed": self.activation_allowed,
            "action": self.action,
            "entry_price": self.entry_price,
            "entry_tiers": self.entry_tiers or None,
            "stop_price": self.stop_price,
            "target_prices": self.target_prices or None,
            "data": {
                "source": self.data_source,
                "timestamp": self.data_timestamp,
                "age_seconds": self.data_age_seconds,
                "session": self.market_session,
                "freshness": self.data_freshness,
                "conflict": self.data_conflict,
                "execution_venue": self.execution_venue,
                "analysis_ticker": self.analysis_ticker,
            },
            "ai_review": self.ai_review_details or None,
            "final_review": {
                "verdict": self.ai_verdict,
                "reason": self.ai_reason,
                "red_flags": list(self.ai_red_flags or []),
                "debate_verdict": self.debate_verdict,
                "review_confidence": (self.ai_review_details or {}).get(
                    "review_confidence"
                ),
            },
            "global_risk": {
                "regime": self.global_risk_regime,
                "score": self.global_risk_score,
                "structural_score": self.global_structural_risk_score,
                "tactical_score": self.global_tactical_risk_score,
                "tactical_regime": self.global_tactical_regime,
                "policy_basis": self.global_policy_basis,
                "multiplier": self.global_risk_multiplier,
                "impact": self.global_policy_impact,
            },
            "data_integrity": {
                "signal_status": self.signal_status,
                "precision_allowed": self.precision_allowed,
                "volume_confirmation": self.volume_confirmation or None,
                "reward_risk_by_tier": self.reward_risk_by_tier or None,
                "target_source": self.target_source,
                "target_confidence": self.target_confidence,
                "setup_regime_compatibility": self.setup_regime_compatibility,
                "compatibility_penalty": self.compatibility_penalty,
                "compatibility_reason": self.compatibility_reason,
                "chase_inputs": self.chase_inputs or None,
                "execution_quality": self.execution_quality,
                "audit": self.data_integrity_audit or None,
            },
        }
        return {
            "ticker": self.ticker, "mode": self.mode, "action": self.action,
            "idea_key": self.idea_key(),
            "amount_usd": round(self.amount_usd, 2), "score": round(self.score, 1),
            "confidence": round(self.confidence, 1), "horizon": self.horizon,
            "thesis": "\n".join(f"- {t}" for t in self.thesis),
            "risks": "\n".join(f"- {r}" for r in self.risks),
            "tradingview_url": self.tradingview_url, "sector": self.sector,
            "ai_verdict": self.ai_verdict, "ai_reason": self.ai_reason,
            "ai_red_flags": self.ai_red_flags, "ai_review_details": self.ai_review_details,
            "entry_price": self.entry_price, "stop_price": self.stop_price,
            "target_prices": list(self.target_prices),
            "setup_type": self.setup_type, "entry_tiers": dict(self.entry_tiers),
            "position_size_tier": self.position_size_tier, "risk_pct": self.risk_pct,
            "bull_case": list(self.bull_case), "bear_case": list(self.bear_case),
            "debate_verdict": self.debate_verdict,
            "scenarios": [dict(s) for s in self.scenarios],
            "expected_value_pct": self.expected_value_pct,
            "volume_tier": self.volume_tier, "liquidity_tier": self.liquidity_tier,
            "relative_strength_tier": self.relative_strength_tier,
            "relative_strength_excess_pct": self.relative_strength_excess_pct,
            "catalyst_summary": self.catalyst_summary,
            "news_impact_score": self.news_impact_score,
            "short_interest_tier": self.short_interest_tier,
            "short_percent_of_float": self.short_percent_of_float,
            "analyst_momentum": self.analyst_momentum,
            "risk_officer_verdict": self.risk_officer_verdict,
            "risk_officer_reason": self.risk_officer_reason,
            "idea_quality_score": self.idea_quality_score,
            "entry_quality_score": self.entry_quality_score,
            "level_quality_score": self.level_quality_score,
            "post_activation_entry_potential_score": self.post_activation_entry_potential_score,
            "risk_control_quality_score": self.risk_control_quality_score,
            "event_context": dict(self.event_context),
            "levels_status": self.levels_status,
            "recalculation_required": self.recalculation_required,
            "activation_allowed": self.activation_allowed,
            "position_tranches": [dict(t) for t in self.position_tranches],
            "market_regime": self.market_regime,
            "confidence_breakdown": dict(self.confidence_breakdown),
            "total_score": self.total_score,
            "total_score_breakdown": dict(self.total_score_breakdown),
            "multi_timeframe_alignment": self.multi_timeframe_alignment,
            "market_structure_pattern": self.market_structure_pattern,
            "breakout_event": dict(self.breakout_event) if self.breakout_event else None,
            "fvg_nearest": dict(self.fvg_nearest) if self.fvg_nearest else None,
            "technical_score": dict(self.technical_score) if self.technical_score else None,
            "data_source": self.data_source, "data_timestamp": self.data_timestamp,
            "data_age_seconds": self.data_age_seconds, "market_session": self.market_session,
            "data_freshness": self.data_freshness,
            "data_conflict": dict(self.data_conflict) if self.data_conflict else None,
            "execution_venue": self.execution_venue,
            "analysis_ticker": self.analysis_ticker,
            "liquidity_zones": dict(self.liquidity_zones) if self.liquidity_zones else None,
            "order_blocks": [dict(b) for b in self.order_blocks],
            "intraday_timeframes": dict(self.intraday_timeframes),
            "intraday_conflict": self.intraday_conflict,
            "corporate_action_flag": dict(self.corporate_action_flag) if self.corporate_action_flag else None,
            "chase_risk": self.chase_risk,
            "market_structure_detail": dict(self.market_structure_detail) if self.market_structure_detail else None,
            "support_resistance": dict(self.support_resistance) if self.support_resistance else None,
            "indicators": dict(self.indicators) if self.indicators else None,
            "mtf_detail": dict(self.mtf_detail) if self.mtf_detail else None,
            "reward_risk": _reward_risk_mapping(self.reward_risk),
            "signal_status": self.signal_status,
            "precision_allowed": self.precision_allowed,
            "volume_confirmation": dict(self.volume_confirmation),
            "reward_risk_by_tier": {
                key: dict(value) for key, value in self.reward_risk_by_tier.items()
            },
            "target_source": self.target_source,
            "target_confidence": self.target_confidence,
            "setup_regime_compatibility": self.setup_regime_compatibility,
            "compatibility_penalty": self.compatibility_penalty,
            "compatibility_reason": self.compatibility_reason,
            "chase_inputs": dict(self.chase_inputs),
            "execution_quality": (
                dict(self.execution_quality) if self.execution_quality else None
            ),
            "data_integrity_audit": dict(self.data_integrity_audit),
            "global_risk_regime": self.global_risk_regime,
            "global_risk_score": self.global_risk_score,
            "global_structural_risk_score": self.global_structural_risk_score,
            "global_tactical_risk_score": self.global_tactical_risk_score,
            "global_tactical_regime": self.global_tactical_regime,
            "global_policy_basis": self.global_policy_basis,
            "global_risk_multiplier": self.global_risk_multiplier,
            "global_policy_impact": self.global_policy_impact,
            "strategic_entry_quality_score": self.strategic_entry_quality_score,
            "current_entry_timing_score": self.current_entry_timing_score,
            "core_portfolio_context": dict(self.core_portfolio_context),
            "source_payload_json": json.dumps(trace, ensure_ascii=False, default=str),
            "fingerprint": self.fingerprint(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TradeSignal":
        """Round-trips `as_dict()` (used to reconstruct candidates from a
        stored request JSON — e.g. `llm-apply`, which runs outside the
        original routine job's in-memory candidate list). `thesis`/`risks`
        come back as the bulleted string `as_dict()` produced; `urgency` and
        `portfolio_phase` aren't part of that string and reset to defaults —
        both are cosmetic display fields, not part of the safety-relevant
        (ticker, mode, amount_usd) clamping surface."""
        def _split_bullets(s: str | None) -> list[str]:
            return [line[2:] if line.startswith("- ") else line
                    for line in (s or "").split("\n") if line.strip()]
        return cls(
            ticker=str(d["ticker"]).upper(), mode=d["mode"], action=d.get("action", "buy"),
            amount_usd=float(d["amount_usd"]), score=float(d.get("score", 0.0)),
            confidence=float(d.get("confidence", 0.0)), horizon=d.get("horizon", ""),
            thesis=_split_bullets(d.get("thesis")), risks=_split_bullets(d.get("risks")),
            sector=d.get("sector"), tradingview_url=d.get("tradingview_url", ""),
            ai_verdict=d.get("ai_verdict"), ai_reason=d.get("ai_reason"),
            ai_red_flags=list(d.get("ai_red_flags") or []),
            ai_review_details=dict(d.get("ai_review_details") or {}),
            entry_price=d.get("entry_price"), stop_price=d.get("stop_price"),
            target_prices=list(d.get("target_prices") or []),
            setup_type=d.get("setup_type"), entry_tiers=dict(d.get("entry_tiers") or {}),
            position_size_tier=d.get("position_size_tier"), risk_pct=d.get("risk_pct"),
            bull_case=list(d.get("bull_case") or []), bear_case=list(d.get("bear_case") or []),
            debate_verdict=d.get("debate_verdict"),
            scenarios=[dict(s) for s in (d.get("scenarios") or [])],
            expected_value_pct=d.get("expected_value_pct"),
            volume_tier=d.get("volume_tier"), liquidity_tier=d.get("liquidity_tier"),
            relative_strength_tier=d.get("relative_strength_tier"),
            relative_strength_excess_pct=d.get("relative_strength_excess_pct"),
            catalyst_summary=d.get("catalyst_summary"),
            news_impact_score=d.get("news_impact_score"),
            short_interest_tier=d.get("short_interest_tier"),
            short_percent_of_float=d.get("short_percent_of_float"),
            analyst_momentum=d.get("analyst_momentum"),
            risk_officer_verdict=d.get("risk_officer_verdict"),
            risk_officer_reason=d.get("risk_officer_reason"),
            idea_quality_score=d.get("idea_quality_score"),
            entry_quality_score=d.get("entry_quality_score"),
            level_quality_score=d.get("level_quality_score"),
            post_activation_entry_potential_score=d.get("post_activation_entry_potential_score"),
            risk_control_quality_score=d.get("risk_control_quality_score"),
            event_context=dict(d.get("event_context") or {}),
            levels_status=str(d.get("levels_status") or "CURRENT"),
            recalculation_required=bool(d.get("recalculation_required", False)),
            activation_allowed=bool(d.get("activation_allowed", True)),
            position_tranches=[dict(t) for t in (d.get("position_tranches") or [])],
            market_regime=d.get("market_regime"),
            confidence_breakdown=dict(d.get("confidence_breakdown") or {}),
            total_score=d.get("total_score"),
            total_score_breakdown=dict(d.get("total_score_breakdown") or {}),
            multi_timeframe_alignment=d.get("multi_timeframe_alignment"),
            market_structure_pattern=d.get("market_structure_pattern"),
            breakout_event=dict(d["breakout_event"]) if d.get("breakout_event") else None,
            fvg_nearest=dict(d["fvg_nearest"]) if d.get("fvg_nearest") else None,
            technical_score=dict(d["technical_score"]) if d.get("technical_score") else None,
            data_source=d.get("data_source"), data_timestamp=d.get("data_timestamp"),
            data_age_seconds=d.get("data_age_seconds"), market_session=d.get("market_session"),
            data_freshness=d.get("data_freshness"),
            data_conflict=dict(d["data_conflict"]) if d.get("data_conflict") else None,
            execution_venue=d.get("execution_venue"), analysis_ticker=d.get("analysis_ticker"),
            liquidity_zones=dict(d["liquidity_zones"]) if d.get("liquidity_zones") else None,
            order_blocks=[dict(b) for b in (d.get("order_blocks") or [])],
            intraday_timeframes=dict(d.get("intraday_timeframes") or {}),
            intraday_conflict=bool(d.get("intraday_conflict", False)),
            corporate_action_flag=dict(d["corporate_action_flag"]) if d.get("corporate_action_flag") else None,
            chase_risk=d.get("chase_risk"),
            market_structure_detail=dict(d["market_structure_detail"]) if d.get("market_structure_detail") else None,
            support_resistance=dict(d["support_resistance"]) if d.get("support_resistance") else None,
            indicators=dict(d["indicators"]) if d.get("indicators") else None,
            mtf_detail=dict(d["mtf_detail"]) if d.get("mtf_detail") else None,
            reward_risk=_reward_risk_mapping(d.get("reward_risk")),
            signal_status=str(d.get("signal_status") or "READY"),
            precision_allowed=bool(d.get("precision_allowed", True)),
            volume_confirmation=dict(d.get("volume_confirmation") or {}),
            reward_risk_by_tier={
                key: dict(value)
                for key, value in (d.get("reward_risk_by_tier") or {}).items()
            },
            target_source=d.get("target_source"),
            target_confidence=d.get("target_confidence"),
            setup_regime_compatibility=d.get("setup_regime_compatibility"),
            compatibility_penalty=float(d.get("compatibility_penalty") or 0.0),
            compatibility_reason=d.get("compatibility_reason"),
            chase_inputs=dict(d.get("chase_inputs") or {}),
            execution_quality=(
                dict(d["execution_quality"]) if d.get("execution_quality") else None
            ),
            data_integrity_audit=dict(d.get("data_integrity_audit") or {}),
            global_risk_regime=d.get("global_risk_regime"),
            global_risk_score=d.get("global_risk_score"),
            global_structural_risk_score=d.get("global_structural_risk_score"),
            global_tactical_risk_score=d.get("global_tactical_risk_score"),
            global_tactical_regime=d.get("global_tactical_regime"),
            global_policy_basis=d.get("global_policy_basis"),
            global_risk_multiplier=(
                float(d["global_risk_multiplier"])
                if d.get("global_risk_multiplier") is not None else 1.0
            ),
            global_policy_impact=d.get("global_policy_impact"),
            strategic_entry_quality_score=d.get("strategic_entry_quality_score"),
            current_entry_timing_score=d.get("current_entry_timing_score"),
            core_portfolio_context=dict(d.get("core_portfolio_context") or {}),
        )


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def _get(quote: Any, attr: str) -> Any:
    if quote is None:
        return None
    if isinstance(quote, dict):
        return quote.get(attr)
    return getattr(quote, attr, None)


def _number(value: Any) -> float | None:
    try:
        parsed = float(value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def _non_speculative_entry_tiers(price: Any, *, ma20: Any = None,
                                 ma50: Any = None) -> dict[str, float]:
    """Small deterministic execution ladder for non-speculative ideas too."""
    current = _number(price)
    if current is None:
        return {}
    moving_average = _number(ma20) or _number(ma50)
    preferred = current * 0.98
    confirmation = current * 1.01
    if moving_average:
        if current < moving_average:
            confirmation = moving_average
        else:
            preferred = min(preferred, moving_average)
            confirmation = max(confirmation, moving_average)
    return {
        "aggressive": round(current, 4),
        "preferred": round(preferred, 4),
        "confirmation": round(confirmation, 4),
    }


def _non_speculative_idea_entry_quality(mode: str, candidate: dict[str, Any],
                                        rule_score: float) -> tuple[float, float]:
    """Expose independent thesis and entry axes without raising discovery bars."""
    idea = _clamp(float(rule_score))
    entry = 45.0
    rsi = candidate.get("rsi")
    drawdown = candidate.get("drawdown_pct")
    price = _number(candidate.get("price"))
    ma20 = _number(candidate.get("ma20"))
    ma50 = _number(candidate.get("ma50"))
    try:
        rsi_value = float(rsi)
        if 35 <= rsi_value <= 60:
            entry += 25
        elif 30 <= rsi_value < 70:
            entry += 15
        elif rsi_value >= 75:
            entry -= 20
    except (TypeError, ValueError):
        pass
    try:
        dd = abs(float(drawdown))
        if 8 <= dd <= 25:
            entry += 20
        elif 3 <= dd < 8:
            entry += 10
    except (TypeError, ValueError):
        pass
    if price and ma20:
        entry += 8 if price >= ma20 else -8
    if price and ma50:
        entry += 7 if price >= ma50 else -7
    if mode == CORE:
        # A paced CORE build can tolerate a neutral technical entry, but the
        # score is still explicit rather than presented as tactical certainty.
        entry = max(entry, 55.0)
    return round(idea, 1), round(_clamp(entry), 1)


def _entry_construction_state(signal: TradeSignal) -> tuple[float, list[str]]:
    """Score whether levels are sufficiently built to call an entry actionable.

    An attractive RSI/drawdown is an *idea* input.  It is not a complete trade
    plan until the invalidation, first target and tier-specific R:R exist.
    """
    issues: list[str] = []
    has_entry = bool(signal.entry_tiers) or signal.entry_price is not None
    if not has_entry:
        issues.append("entry levels unavailable")
    if signal.stop_price is None:
        issues.append("structural stop unavailable")
    if not signal.target_prices:
        issues.append("first target unavailable")
    rr_rows = signal.reward_risk_by_tier or {}
    has_valid_rr = any(
        row.get("status") == speculative_data_quality.PASS
        for row in rr_rows.values()
    )
    # Legacy CORE accumulation intentionally has no tactical stop/target plan;
    # it still cannot claim high *tactical* entry readiness.
    if not has_valid_rr:
        issues.append("tier-specific reward/risk unavailable")
    if not has_entry:
        return 0.0, issues
    if not issues:
        return 100.0, issues
    if len(issues) == 1:
        return 65.0, issues
    return 45.0, issues


def apply_event_risk_and_entry_consistency(signal: TradeSignal,
                                           calendar_risk: dict[str, Any] | None = None) -> TradeSignal:
    """Apply deterministic entry-readiness caps after every review stage.

    This is intentionally downstream of LLM text: agents may explain or
    downgrade an idea, but numeric readiness, activation and event gates have
    one authoritative, rule-based owner.
    """
    risk = calendar_risk or signal.ai_review_details.get("calendar_risk") or {}
    if calendar_risk:
        signal.ai_review_details["calendar_risk"] = calendar_risk
    event = dict(risk.get("event_policy") or signal.event_context or {})
    if not event:
        event = {
            "event_state": "CLEAR", "event_block": False,
            "activation_allowed": True, "precise_entry_allowed": True,
            "readiness_cap": 100.0, "levels_status": "CURRENT",
            "recalculation_required": False,
        }
    signal.event_context = event
    signal.ai_review_details["event_context"] = event

    post_event = dict((signal.ai_review_details or {}).get("post_earnings_assessment") or {})
    post_classification = str(post_event.get("classification") or "")
    post_blocks_entry = post_classification in {
        "FUNDAMENTAL_RESET", "FUNDAMENTALS_UNVERIFIED",
        "PRICE_OVERREACTION_WAIT_FOR_BASE",
    }
    if post_blocks_entry:
        # A post-reset company remains research-visible, but no lower scoring
        # layer may resurrect old-regime levels as a mean-reversion purchase.
        signal.action = (
            "risk_review" if post_classification == "FUNDAMENTAL_RESET" else "watch"
        )
        signal.amount_usd = 0.0
        signal.activation_allowed = False
        signal.precision_allowed = False
        signal.signal_status = (
            "FUNDAMENTAL_RESET_DETECTED"
            if post_classification == "FUNDAMENTAL_RESET"
            else "POST_EARNINGS_REBUILD_REQUIRED"
        )
        signal.levels_status = str(post_event.get("levels_status") or "POST_GAP_BASE_PENDING")
        signal.recalculation_required = True
        signal.entry_tiers = {}
        signal.target_prices = []
        signal.stop_price = None
        signal.reward_risk_by_tier = {}
        reason = str(post_event.get("watch_reason") or "wait for post-event fundamentals and structure")
        if reason not in signal.risks:
            signal.risks.append(reason)
        signal.ai_review_details["post_earnings_safety"] = {
            "entry_blocked": True,
            "reason": reason,
            "analyst_target_status": post_event.get("analyst_target_status"),
        }

    base_readiness = float(signal.entry_quality_score or 0.0)
    level_quality, construction_issues = _entry_construction_state(signal)
    signal.level_quality_score = min(level_quality, base_readiness) if base_readiness else level_quality
    issues = list(construction_issues)

    # A display score can never exceed the actual quality of the levels. This
    # fixes the old NVO behaviour where 90/100 was produced from RSI/drawdown
    # despite no stop, target or R:R.
    readiness = min(base_readiness, signal.level_quality_score)
    if construction_issues:
        readiness = min(readiness, 60.0)
    valuation = (signal.ai_review_details or {}).get("valuation_context") or {}
    valuation_status = str(valuation.get("status") or "").upper()
    if valuation_status == "UNAVAILABLE":
        readiness = min(readiness, 80.0)
        issues.append("valuation context unavailable")
    elif valuation_status == "UNCERTAIN":
        readiness = min(readiness, 35.0)
        issues.append("valuation requires post-reset normalization")

    try:
        event_cap = float(event.get("readiness_cap", 100.0))
    except (TypeError, ValueError):
        event_cap = 100.0
    readiness = min(readiness, event_cap)
    event_block = bool(event.get("event_block", False)) or post_blocks_entry
    if event_block:
        issues.append(str(event.get("event_tradability") or "binary event blocks entry"))
        signal.activation_allowed = False
        signal.precision_allowed = False
        signal.signal_status = signal.signal_status if post_blocks_entry else str(
            event.get("event_state") or "EVENT_BLOCKED"
        )
        signal.levels_status = signal.levels_status if post_blocks_entry else str(
            event.get("levels_status") or "PRE_EVENT"
        )
        signal.recalculation_required = True if post_blocks_entry else bool(
            event.get("recalculation_required", True)
        )
        # A direct order-like action must never survive a known binary block.
        if signal.action == "buy":
            arm_watch_signal(
                None, signal,
                reason="Binary event risk blocks entry; rebuild levels after the event.",
                source="event_risk_gate",
                conditions=["wait for the event", "rebuild the trade plan from fresh structure"],
            )
    else:
        signal.activation_allowed = bool(event.get("activation_allowed", True))
        signal.precision_allowed = bool(event.get("precise_entry_allowed", True))
        signal.levels_status = str(event.get("levels_status") or "CURRENT")
        signal.recalculation_required = bool(event.get("recalculation_required", False))

    # Normalising the former ambiguous "Risk" axis: it measures the quality
    # of risk controls, not the probability that nothing bad can happen.
    prior_risk = float((signal.confidence_breakdown or {}).get("risk", 65.0))
    risk_control = prior_risk
    if signal.stop_price is None:
        risk_control = min(risk_control, 55.0)
    if construction_issues:
        risk_control = min(risk_control, 50.0)
    if str(event.get("event_risk", "")).upper() == "HIGH" or post_blocks_entry:
        risk_control = min(risk_control, 35.0)
    signal.risk_control_quality_score = round(max(0.0, risk_control), 1)
    signal.entry_quality_score = round(max(0.0, readiness), 1)
    signal.post_activation_entry_potential_score = round(
        max(signal.entry_quality_score, min(85.0, base_readiness)), 1
    )
    signal.confidence_breakdown["entry"] = signal.entry_quality_score
    signal.confidence_breakdown["risk"] = signal.risk_control_quality_score
    signal.data_integrity_audit.setdefault("consistency", {}).update({
        "issues": issues,
        "level_quality_score": signal.level_quality_score,
        "current_entry_readiness_score": signal.entry_quality_score,
        "risk_control_quality_score": signal.risk_control_quality_score,
        "event_state": event.get("event_state"),
        "activation_allowed": signal.activation_allowed,
        "post_earnings_classification": post_classification or None,
    })
    return signal


def arm_watch_signal(cfg, signal: TradeSignal, *, reason: str,
                     source: str, conditions: list[str] | None = None) -> TradeSignal:
    """Route a viable but early idea into a Telegram-delivered ARMED WATCH."""
    if signal.mode == OPPORTUNITY:
        from services import opportunity_capital_safety
        safety = (signal.ai_review_details or {}).get("capital_safety") or {}
        construction = opportunity_capital_safety.trade_construction_status(
            entry_price=signal.entry_price, stop_price=signal.stop_price,
            target_prices=signal.target_prices,
            direction=str(((signal.ai_review_details or {}).get("trade_construction") or {}).get(
                "direction") or "long"),
        )
        signal.ai_review_details["trade_construction"] = construction
        signal.ai_review_details["capital_safety"] = safety
        safety["trade_construction"] = construction
        safety["trade_construction_required"] = True
        safety["trade_construction_sufficient"] = bool(construction.get("sufficient"))
        if not construction.get("sufficient"):
            safety["can_allocate_capital"] = False
            safety["deterministic_max_amount_usd"] = 0.0
            missing = list(safety.get("missing_requirements") or [])
            missing.append("complete trade construction: " + ", ".join(construction.get("missing") or []))
            safety["missing_requirements"] = list(dict.fromkeys(missing))
        if (not safety.get("can_allocate_capital")
                or not construction.get("sufficient", False)):
            signal.amount_usd = 0.0
            signal.action = str(safety.get("fallback_action") or "research_required").lower()
            signal.activation_allowed = False
            signal.ai_verdict = "watch"
            signal.ai_reason = reason
            signal.ai_review_details.pop("armed_watch", None)
            return signal
    if signal.action != "armed_watch":
        settings = getattr(cfg, "trade_signals_cfg", {}) if cfg is not None else {}
        size_pct = float(settings.get("armed_watch_size_pct", 0.5) or 0.5)
        min_trade = float(settings.get("min_trade_usd", 10) or 10)
        original_amount = max(float(signal.amount_usd or 0.0), 0.0)
        reduced_amount = original_amount * min(max(size_pct, 0.1), 1.0)
        # Armed Watch is a downgrade layer. A practical-order floor may stop
        # a positive proposal from shrinking, but it must never create or
        # increase capital that the deterministic layer did not authorize.
        signal.amount_usd = round(
            min(original_amount, max(min_trade, reduced_amount))
            if original_amount > 0 else 0.0,
            2,
        )
        signal.action = "armed_watch"
    signal.urgency = "Watch"
    signal.ai_verdict = "watch"
    signal.ai_reason = reason
    watch = signal.ai_review_details.setdefault("armed_watch", {})
    watch["source"] = source
    watch["conditions"] = list(conditions or watch.get("conditions") or [])
    if not watch["conditions"]:
        confirmation = signal.entry_tiers.get("confirmation") if signal.entry_tiers else None
        preferred = signal.entry_tiers.get("preferred") if signal.entry_tiers else None
        if confirmation:
            watch["conditions"].append(f"price confirms above {confirmation:g}")
        if preferred:
            watch["conditions"].append(f"or pulls back near {preferred:g} and holds")
        if not watch["conditions"]:
            watch["conditions"].append("fresh technical confirmation on the next scan")
    warning = "ARMED WATCH only — do not enter until an activation condition is met"
    if warning not in signal.risks:
        signal.risks.append(warning)
    return signal


def apply_opportunity_capital_safety(
    cfg, conn, signal: TradeSignal, *, bundle: dict[str, Any] | None = None,
    state: Any | None = None, candidate: dict[str, Any] | None = None,
) -> TradeSignal:
    """Apply the one canonical evidence-for-capital boundary.

    This helper is intentionally called before and after non-deterministic
    review. Missing bundle state can preserve a research idea, but can never
    preserve dollars.
    """
    if signal.mode != OPPORTUNITY:
        return signal
    from services import opportunity_capital_safety, opportunity_research

    details = signal.ai_review_details or {}
    stored_candidate = details.get("capital_safety_candidate") or {}
    candidate = dict(candidate or stored_candidate)
    candidate.setdefault("subtype", (details.get("opportunity_v2") or {}).get("subtype"))
    candidate.setdefault("opportunity_quality", signal.idea_quality_score or signal.score)
    candidate.setdefault("current_entry_timing", signal.entry_quality_score)
    candidate.setdefault("timing_confidence", (
        details.get("opportunity_v2") or {}).get("timing_confidence")
    )
    details["capital_safety_candidate"] = {
        key: candidate.get(key) for key in (
            "subtype", "type", "drawdown_pct", "opportunity_quality",
            "current_entry_timing", "timing_confidence", "news_triggered",
            "post_earnings_assessment", "institutional",
        )
    }
    if not bundle:
        post_event = candidate.get("post_earnings_assessment") or {}
        negative_reset = str(post_event.get("classification") or "").upper() == "FUNDAMENTAL_RESET"
        safety = {
            "version": "opportunity_capital_safety_v1",
            "can_allocate_capital": False,
            "fallback_action": "risk_review" if negative_reset else "research_required",
            "display_subtype": (
                "QUALITY_DIP_CANDIDATE"
                if str(candidate.get("subtype") or "").upper() == "QUALITY_DIP"
                else str(candidate.get("subtype") or "OPPORTUNITY").upper()
            ),
            "security_identity_status": "UNVERIFIED",
            "business_evidence_confidence": "UNAVAILABLE",
            "valuation_confidence": "UNAVAILABLE",
            "fundamental_reset_status": "UNKNOWN",
            "timing_confidence": str(candidate.get("timing_confidence") or "UNAVAILABLE").upper(),
            "opportunity_quality_state": "PRELIMINARY",
            "opportunity_quality_confidence": "UNAVAILABLE",
            "overall_opportunity_confidence": "UNAVAILABLE",
            "missing_requirements": ["evidence-grounded Opportunity research bundle"],
            "deterministic_max_amount_usd": 0.0,
        }
        details["capital_safety"] = safety
        signal.ai_review_details = details
        return opportunity_capital_safety.clamp_signal(signal)

    bundle["entry_timing"] = {
        **(bundle.get("entry_timing") or {}),
        "score": (bundle.get("entry_timing") or {}).get("score")
                 if (bundle.get("entry_timing") or {}).get("score") is not None
                 else candidate.get("current_entry_timing"),
        "confidence": (bundle.get("entry_timing") or {}).get("confidence")
                      or candidate.get("timing_confidence"),
    }
    if not bundle.get("opportunity_quality"):
        bundle["opportunity_quality"] = candidate.get("opportunity_quality")
    portfolio_context = opportunity_research.build_portfolio_context(
        cfg, conn, signal.ticker, state=state, proposed_amount=signal.amount_usd,
        sector=signal.sector or (bundle.get("classification") or {}).get("sector"),
        cluster=(bundle.get("classification") or {}).get("cluster"),
    )
    bundle["portfolio_context"] = portfolio_context
    capital_intended = (
        float(signal.amount_usd or 0.0) > 0
        or str(signal.action or "").lower() in opportunity_capital_safety.CAPITAL_ACTIONS
    )
    construction = None
    if capital_intended:
        construction = opportunity_capital_safety.trade_construction_status(
            entry_price=signal.entry_price, stop_price=signal.stop_price,
            target_prices=signal.target_prices,
            direction=str((details.get("trade_construction") or {}).get("direction") or "long"),
        )
    safety = opportunity_capital_safety.assess(
        cfg, bundle, candidate=candidate, proposed_amount=signal.amount_usd,
        trade_construction=construction,
    )
    bundle_valuation = bundle.get("valuation_context") or {}
    # Telegram and downstream agent reviews must describe the same valuation
    # object used by the deterministic safety gate, never a stale pre-bundle
    # candidate field.
    details["valuation_context"] = {
        "status": bundle_valuation.get("valuation_status", "UNAVAILABLE"),
        "source": bundle_valuation.get("valuation_source"),
        "timestamp": bundle_valuation.get("valuation_timestamp"),
        "reason": bundle_valuation.get("valuation_reason"),
        "metrics": dict(bundle_valuation.get("metrics") or {}),
        "normalization": dict(bundle_valuation.get("normalization") or {}),
    }
    if (bundle.get("classification") or {}).get("sector"):
        signal.sector = str(bundle["classification"]["sector"])
    details["capital_safety"] = safety
    if construction is not None:
        details["trade_construction"] = construction
    details["opportunity_research_bundle_fingerprint"] = bundle.get("bundle_fingerprint")
    details.setdefault("opportunity_v2", {})["portfolio_context"] = portfolio_context
    details["opportunity_v2"]["quality_confidence"] = safety.get(
        "opportunity_quality_confidence"
    )
    details["opportunity_v2"]["discovery_source"] = safety.get("discovery_source")
    details["opportunity_v2"]["display_subtype"] = safety.get("display_subtype")
    details["opportunity_v2"]["research_completeness"] = bundle.get(
        "research_completeness"
    ) or {}
    details["opportunity_v2"]["classification"] = bundle.get("classification") or {}
    details["opportunity_v2"]["event_context"] = bundle.get("event_context") or {}
    details["opportunity_v2"]["entry_timing"] = bundle.get("entry_timing") or {}
    details["opportunity_v2"]["price_response"] = bundle.get("price_response") or {}
    details["opportunity_v2"]["opportunity_quality"] = bundle.get("opportunity_quality")
    for key in ("discovery_trigger", "validated_thesis", "forward_fundamentals",
                "rerating_diagnostics", "why_now"):
        details["opportunity_v2"][key] = bundle.get(key)
    details["deterministic_max_amount_usd"] = safety.get("deterministic_max_amount_usd", 0.0)
    confidence_values = {"HIGH": 90.0, "MEDIUM": 65.0, "LOW": 35.0, "UNAVAILABLE": 0.0}
    confidence_dimensions = {
        "data": safety.get("overall_opportunity_confidence", "UNAVAILABLE"),
        "business": safety.get("business_evidence_confidence", "UNAVAILABLE"),
        "valuation": safety.get("valuation_confidence", "UNAVAILABLE"),
        "timing": safety.get("timing_confidence", "UNAVAILABLE"),
    }
    details["confidence_contract"] = {
        "version": "opportunity_confidence_v2",
        "dimensions": confidence_dimensions,
        "overall": safety.get("overall_opportunity_confidence", "UNAVAILABLE"),
    }
    # ``score`` remains the opportunity ranking.  The user-facing confidence
    # now represents evidence confidence rather than a duplicate of the score.
    signal.confidence = confidence_values.get(
        str(safety.get("overall_opportunity_confidence") or "UNAVAILABLE").upper(), 0.0
    )
    signal.ai_review_details = details
    opportunity_capital_safety.clamp_signal(signal)
    final_context = opportunity_research.build_portfolio_context(
        cfg, conn, signal.ticker, state=state, proposed_amount=signal.amount_usd,
        sector=signal.sector or (bundle.get("classification") or {}).get("sector"),
        cluster=(bundle.get("classification") or {}).get("cluster"),
    )
    details["opportunity_v2"]["portfolio_context"] = final_context
    bundle["portfolio_context"] = final_context
    return signal


def require_agent_confirmation_for_direct_buy(cfg, signal: TradeSignal) -> TradeSignal:
    """Final delivery-only guard for automated SPECULATIVE actions.

    Candidate construction happens before the agent chain, so the chain's
    status is only known immediately before persistence.  A temporary quota,
    provider, or schema failure must leave a viable idea visible as an Armed
    Watch, never silently upgrade it to a rules-only BUY.
    """
    if signal.mode != SPECULATIVE or signal.action != "buy":
        return signal
    settings = cfg.speculative_cfg.get("trade_construction", {})
    if bool(settings.get("allow_rules_only_direct_buy", False)):
        return signal
    trace = signal.ai_review_details.get("decision_trace", {}) or {}
    status = str(trace.get("agent_pipeline_status") or "").lower()
    if status in {"applied", "enriched", "partial"}:
        # The generic final reviewer may be available while the
        # mode-specific veto agent was rate-limited. A speculative BUY still
        # needs the validator's explicit approval; otherwise it stays a
        # reviewable Armed Watch.
        technical_spec = signal.ai_review_details.get("spec_lane") == intraday_setup.TECHNICAL_SPEC
        if signal.ai_verdict in {"approve", "send"} and (
                technical_spec or signal.ai_review_details.get("catalyst_quality")):
            return signal
    return arm_watch_signal(
        cfg, signal,
        reason="Agent review is pending; direct entry stays blocked until a reviewed scan confirms it.",
        source="agent_delivery_guard",
        conditions=["fresh agent-reviewed scan confirms the entry"],
    )


def _as_negative_number(value: Any) -> bool:
    try:
        return float(value) < 0
    except (TypeError, ValueError):
        return False


def _is_etf(cfg, ticker: str) -> bool:
    try:
        return ticker.upper() in cfg.etf_tickers()
    except (AttributeError, TypeError):
        return False


def _ticker_trade_cap(cfg, ticker: str, mode: str) -> float | None:
    caps = getattr(cfg, "trade_signals_cfg", {}).get("ticker_trade_caps_usd", {})
    ticker_caps = caps.get(ticker.upper()) or caps.get(ticker) or {}
    try:
        cap = ticker_caps.get(mode)
        return float(cap) if cap is not None else None
    except (AttributeError, TypeError, ValueError):
        return None


def _ownership_evidence_line(evidence: dict[str, Any]) -> str:
    source = str(evidence.get("source") or "SEC ownership filing")
    actor = str(evidence.get("actor") or "unknown filer")
    direction = str(evidence.get("direction") or "unknown")
    filed_at = evidence.get("filed_at") or "unknown date"
    delta_pct = evidence.get("delta_pct")
    try:
        change = "" if delta_pct is None else f" ({float(delta_pct):+.1f}%)"
    except (TypeError, ValueError):
        change = ""
    url = evidence.get("url")
    suffix = f" {url}" if url else ""
    return f"{source}: {actor} {direction}{change}, filed {filed_at}{suffix}"


def _audit(audit: list[dict[str, Any]] | None, *, ticker: str, mode: str,
           score: float | None, passed: bool, reason: str | None,
           price: float | None = None, rsi: float | None = None,
           drawdown: float | None = None, valuation: str | None = None,
           macro_active: bool = False,
           features: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if audit is None:
        return None
    record = {
        "ticker": ticker.upper(), "mode": mode, "candidate_score": score,
        "passed_hard_gates": bool(passed), "rejected_reason": reason,
        "price_at_decision": price, "rsi": rsi, "drawdown_pct": drawdown,
        "valuation_state": valuation,
        "macro_state": "active" if macro_active else "inactive",
        "selected": False, "features": features or {},
    }
    audit.append(record)
    return record


def _cap_first(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


_LABEL_WORD_OVERRIDES = {"ai": "AI", "etf": "ETF"}


def _sector_label(sector: str | None) -> str:
    if not sector:
        return "unassigned"
    words = sector.replace("_", " ").split(" ")
    return " ".join(_LABEL_WORD_OVERRIDES.get(w, w) for w in words)


# --- TradingView link builder -------------------------------------------------
# Best-effort exchange map for the static watchlist (data/watchlist.yaml).
# TradingView resolves a bare symbol reasonably well on its own, so an
# unmapped ticker (e.g. a fresh /watch add) still gets a usable link — this
# map only makes the KNOWN tickers resolve straight to the right chart
# instead of a search/disambiguation page. Not guaranteed 100% correct.
TICKER_EXCHANGE: dict[str, str] = {
    # ETFs
    "XLV": "AMEX", "VHT": "AMEX", "URA": "AMEX", "URNM": "AMEX", "GRID": "AMEX",
    "PAVE": "AMEX", "ITA": "AMEX", "XAR": "AMEX", "SMH": "NASDAQ", "SOXX": "NASDAQ",
    "SOXQ": "NASDAQ", "CIBR": "NASDAQ", "HACK": "AMEX", "BUG": "AMEX", "COPX": "AMEX",
    "PICK": "AMEX", "REMX": "AMEX", "PHO": "AMEX", "FIW": "AMEX", "EEM": "AMEX",
    "VWO": "AMEX", "FXI": "AMEX", "XLF": "AMEX", "KBE": "AMEX", "EUFN": "AMEX",
    "VOO": "AMEX", "IVV": "AMEX", "SPY": "AMEX", "VT": "AMEX", "ACWI": "NASDAQ",
    # stocks
    "MDT": "NYSE", "TMO": "NYSE", "ABT": "NYSE", "DHR": "NYSE", "SYK": "NYSE",
    "ISRG": "NASDAQ", "LLY": "NYSE", "NVO": "NYSE", "CCJ": "NYSE", "CEG": "NASDAQ",
    "VST": "NYSE", "ETN": "NYSE", "ABBNY": "OTC", "PWR": "NYSE", "GEV": "NYSE",
    "VRT": "NYSE", "DUK": "NYSE", "ETR": "NYSE", "LMT": "NYSE", "RTX": "NYSE",
    "NOC": "NYSE", "GD": "NYSE", "LHX": "NYSE", "TDG": "NYSE", "HII": "NYSE",
    "PLTR": "NYSE", "NVDA": "NASDAQ", "ASML": "NASDAQ", "TSM": "NYSE", "AVGO": "NASDAQ",
    "AMD": "NASDAQ", "MU": "NASDAQ", "AMAT": "NASDAQ", "LRCX": "NASDAQ", "MRVL": "NASDAQ",
    "INTC": "NASDAQ", "PANW": "NASDAQ", "FTNT": "NASDAQ", "CRWD": "NASDAQ", "ZS": "NASDAQ",
    "CYBR": "NASDAQ", "NET": "NYSE", "OKTA": "NASDAQ", "S": "NYSE", "FCX": "NYSE",
    "BHP": "NYSE", "RIO": "NYSE", "SCCO": "NYSE", "MP": "NYSE", "ALB": "NYSE",
    "XYL": "NYSE", "ECL": "NYSE", "AWK": "NYSE", "RKLB": "NASDAQ", "IRDM": "NASDAQ",
    "ASTS": "NASDAQ", "IBM": "NYSE", "GOOGL": "NASDAQ", "MSFT": "NASDAQ", "INFY": "NYSE",
    "BABA": "NYSE", "JPM": "NYSE", "GS": "NYSE", "MS": "NYSE", "BAC": "NYSE",
    "WFC": "NYSE", "IONQ": "NYSE", "RGTI": "NASDAQ", "QBTS": "NYSE",
    "SBGSY": "OTC", "SMEGF": "OTC", "SNPS": "NASDAQ", "CDNS": "NASDAQ",
}

# Synthetic Yahoo symbols are excellent data references but not valid
# TradingView symbols.  Use the continuous futures chart in the signal.
TICKER_TRADINGVIEW_SYMBOL: dict[str, str] = {
    "CL=F": "NYMEX:CL1!",       # WTI Crude Oil continuous futures
    "BZ=F": "TVC:UKOIL",        # Brent Crude Oil CFD/reference chart
}


def tradingview_url(ticker: str) -> str:
    t = ticker.upper()
    symbol = TICKER_TRADINGVIEW_SYMBOL.get(t)
    if not symbol:
        exch = TICKER_EXCHANGE.get(t)
        symbol = f"{exch}:{t}" if exch else t
    return f"https://www.tradingview.com/chart/?symbol={symbol}"


# --- budget helpers (independent per lane, §2 / trade_budgets) --------------
def _month_start() -> str:
    return date.today().replace(day=1).isoformat()


def remaining_core_budget(cfg, conn) -> float:
    monthly = cfg.trade_budgets_cfg.get("core_monthly_usd")
    if monthly is None:
        monthly = cfg.budgeting_cfg.get("monthly_core_budget_usd", 0)
    spent = db.core_buy_total_since(conn, _month_start())
    return max(float(monthly or 0) - spent, 0.0)


def remaining_opportunity_budget(cfg, conn) -> float:
    explicit = cfg.trade_budgets_cfg.get("opportunity_monthly_usd")
    if explicit is None:
        # Budget separation is an invariant. A missing amount must never spend
        # CORE capacity under an OPPORTUNITY label.
        return 0.0
    spent = db.buy_total_since(conn, OPPORTUNITY, _month_start())
    return max(float(explicit) - spent, 0.0)


# --- CORE lane ----------------------------------------------------------------
def _core_hard_gate(cfg, cand: dict, macro_active: bool, guardrail,
                    *, pacing_live: bool = False,
                    pacing_plan: dict[str, Any] | None = None) -> str | None:
    """Returns a rejection reason string, or None if the candidate survives."""
    ticker = str(cand.get("ticker") or "").upper()
    eligibility = getattr(cfg, "strategy", {}).get("core_eligibility", {})
    excluded = {str(value).upper() for value in eligibility.get("excluded_tickers", [])}
    if ticker in excluded:
        return ("core eligibility policy excludes this ticker; evaluate it only in its "
                "configured opportunity/speculative lane")
    if cand.get("core_policy_eligible") is False:
        reasons = cand.get("core_policy_reasons") or ["CORE v2 policy rejected this asset"]
        return "core strategy policy: " + "; ".join(str(value) for value in reasons)
    overrides = {str(value).upper()
                 for value in eligibility.get("non_earnings_override_tickers", [])}
    fundamentals = cand.get("sec_fundamentals") or {}
    requires_profitability = bool(
        eligibility.get("require_positive_earnings_and_fcf_for_individual_stocks", False)
    )
    if requires_profitability and ticker not in overrides and not _is_etf(cfg, ticker):
        if _as_negative_number(fundamentals.get("net_income")):
            return "core eligibility failed: latest SEC net income is negative"
        if _as_negative_number(fundamentals.get("free_cash_flow")):
            return "core eligibility failed: latest SEC free cash flow is negative"
    blocked_event_types = {str(value).lower()
                           for value in eligibility.get("blocked_event_types", [])}
    candidate_events = {str(value).lower()
                        for value in cand.get("negative_event_types", [])}
    if ticker not in overrides and blocked_event_types & candidate_events:
        event_type = sorted(blocked_event_types & candidate_events)[0]
        return f"core eligibility failed: recent {event_type} event requires human review"
    if cand.get("calendar_block_reason"):
        return f"binary event risk — {cand['calendar_block_reason']}"
    if cand.get("freshness_block_reason"):
        return f"data freshness gate — {cand['freshness_block_reason']}"
    if cand.get("price_ok") is False or str(cand.get("data_freshness") or "FRESH").upper() in {
            "STALE", "UNAVAILABLE", "CONFLICT"}:
        return "capital safety: fresh price is required for a CORE recommendation"
    thesis = core_capital_safety.canonical_thesis_status(cand.get("thesis_status"))
    role = str(cand.get("core_policy_role") or "")
    if thesis == "BROKEN":
        return "capital safety: BROKEN thesis requires THESIS REVIEW"
    if thesis == "UNKNOWN" and role in {
            core_strategy.CONVICTION_UPGRADE, core_strategy.STRATEGIC_SATELLITE}:
        return "capital safety: UNKNOWN thesis blocks a conviction purchase"
    if pacing_live:
        if pacing_plan is None:
            return "no sector pacing tranche for this candidate"
        if pacing_plan.get("blocked_reason"):
            return f"core pacing blocked: {pacing_plan['blocked_reason']}"
        if float(pacing_plan.get("cycle_tranche_usd") or 0.0) <= 0:
            return "no CORE pacing tranche is due this cycle"
    else:
        rsi_ob = float(cfg.technical_thresholds.get("rsi_overbought", 70))
        if cand.get("rsi") is not None and cand["rsi"] >= rsi_ob:
            return f"RSI {cand['rsi']:.0f} >= overbought {rsi_ob:.0f} — not a good entry right now"
    if cand.get("valuation") == "failed":
        return "valuation gate failed — already excluded upstream, defensive re-check"
    # The old sector aggregate is a diagnostic, not a proxy for every
    # instrument's capex sensitivity.  Only the configured AI-buildout
    # sectors retain the macro freeze; effective AI-cycle exposure adjusts
    # priority/sizing upstream in the CORE manager.
    cycle_cfg = (getattr(cfg, "core_strategy_cfg", {}) or {}).get("ai_cycle", {}) or {}
    buildout_sectors = set(cycle_cfg.get("new_buy_brake_sectors") or [])
    if cand.get("sector") in buildout_sectors:
        if macro_active:
            return "macro_kill_switch is ACTIVE — new direct AI-buildout buys are frozen"
    return None


def _core_score(cand: dict, rsi_ob: float,
                pacing_plan: dict[str, Any] | None = None) -> float:
    total = 40.0 if cand.get("action") == "starter_buy" else 25.0    # missing vs underweight
    dd = cand.get("drawdown_pct")
    if dd is not None:
        total += _clamp(abs(dd), 0, 30)                              # deeper dip -> more points, capped
    rsi = cand.get("rsi")
    if rsi is not None:
        total += 15.0 if 35 <= rsi <= 55 else (5.0 if rsi < rsi_ob else 0.0)
    if cand.get("valuation") == "passed":
        total += 10.0
    total += min(10.0, abs(cand.get("delta") or 0.0))                 # bigger underweight gap
    if pacing_plan:
        total += float(pacing_plan.get("pacing_urgency") or 0.0)
        total += float(pacing_plan.get("drawdown_score_bonus") or 0.0)
    total -= float(cand.get("core_overlap_penalty") or 0.0)
    return _clamp(total)


def _core_thesis(cand: dict, remaining_budget: float,
                 pacing_plan: dict[str, Any] | None = None) -> list[str]:
    label = _sector_label(cand.get("sector"))
    gap = ("is missing" if cand.get("action") == "starter_buy" else "is under target")
    lines = [f"{_cap_first(label)} sector {gap}: {cand.get('actual_pct', 0):.1f}% "
             f"vs {cand.get('target_pct', 0):.1f}% target",
             "This buy helps build the target long-term allocation"]
    role = cand.get("core_policy_role")
    if role in {core_strategy.CORE_DEFAULT, core_strategy.DEFAULT_ALTERNATIVE}:
        lines.append("CORE v2 role: diversified ETF default for this sector")
    elif role == core_strategy.CONVICTION_UPGRADE:
        advantage = cand.get("core_conviction_score_advantage")
        reference = cand.get("core_default_reference_ticker")
        lines.append(
            f"CORE v2 role: conviction upgrade; deterministic score advantage "
            f"{float(advantage or 0):+.1f} vs {reference or 'sector ETF'}"
        )
    elif role == core_strategy.STRATEGIC_SATELLITE:
        lines.append("CORE v2 role: bounded strategic satellite, not the sector anchor")
    if cand.get("drawdown_pct") is not None:
        lines.append(f"Price is {cand['drawdown_pct']:.1f}% from 52w high")
    if cand.get("rsi") is not None:
        if cand["rsi"] >= 70 and pacing_plan:
            lines.append(
                f"RSI {cand['rsi']:.0f} is a timing warning, not a veto for the "
                "small scheduled accumulation tranche"
            )
        else:
            lines.append(f"RSI {cand['rsi']:.0f}, not overheated")
    if pacing_plan:
        lines.append(
            f"CORE pacing month {pacing_plan['vintage_month']}/"
            f"{pacing_plan['vintage_months']}: sector is "
            f"{pacing_plan['target_progress_pct']:.0f}% of its final target"
        )
        lines.append(
            f"Planned {pacing_plan['tranche_type']} tranche "
            f"${pacing_plan['cycle_tranche_usd']:.2f}; "
            f"{pacing_plan['months_behind']} month(s) behind target path"
        )
        if pacing_plan.get("accelerated"):
            lines.append(
                f"Persistent {pacing_plan['effective_drawdown_tier']} drawdown "
                f"accelerates the tranche x{pacing_plan['drawdown_multiplier']:g}"
            )
    lines.append(f"Monthly CORE budget remaining: ${remaining_budget:,.2f}")
    val = cand.get("valuation")
    lines.append("Valuation gate passed (fwd P/E within range)" if val == "passed"
                 else "No valuation red flag / ETF exempt" if val in ("neutral", None)
                 else "Valuation neutral")
    return lines


def _core_risks(cand: dict, guardrail,
                pacing_plan: dict[str, Any] | None = None) -> list[str]:
    lines = ["Monthly CORE budget limit — position should be built gradually over 12-24 months"]
    cluster = set()
    if cand.get("sector") and guardrail is not None:
        lines.append(f"AI-capex cluster currently {guardrail.combined_weight:.1f}% / "
                     f"{guardrail.max_combined:.0f}%"
                     if cand["sector"] in (guardrail.cluster or []) else
                     "Not part of the AI-capex correlation cluster")
    if pacing_plan:
        lines.append(
            f"Pacing remains capped by monthly budget and "
            f"${pacing_plan['cycle_tranche_usd']:.2f} cycle tranche; manual execution only"
        )
    if cand.get("core_overlap_penalty"):
        lines.append(
            f"CORE v2 overlap penalty: -{float(cand['core_overlap_penalty']):g} score points"
        )
        lines.extend(str(value) for value in cand.get("core_overlap_reasons", []))
    return lines


def build_core_signals(cfg, candidates: list[dict], conn, macro_active: bool, guardrail,
                       score_multiplier: float = 1.0,
                       audit: list[dict[str, Any]] | None = None,
                       max_candidates: int = 1) -> list[TradeSignal]:
    if core_ig_qs.enabled(cfg):
        for candidate in candidates:
            _audit(
                audit, ticker=str(candidate.get("ticker") or "").upper(),
                mode=CORE, score=None, passed=False,
                reason="legacy CORE signal lane disabled; IG-QS is the active CORE review route",
                price=candidate.get("price"), rsi=candidate.get("rsi"),
                drawdown=candidate.get("drawdown_pct"),
                valuation=candidate.get("valuation"), macro_active=macro_active,
                features=dict(candidate),
            )
        return []
    ts_cfg = cfg.trade_signals_cfg
    min_score = float(ts_cfg.get("min_score_core", 70)) * score_multiplier
    min_trade = float(ts_cfg.get("min_trade_usd", 10))
    pct = float(ts_cfg.get("max_core_trade_pct_of_remaining_monthly_budget", 1.0))
    max_trade = float(ts_cfg.get("max_core_trade_usd", float("inf")) or float("inf"))
    rsi_ob = float(cfg.technical_thresholds.get("rsi_overbought", 70))

    remaining = remaining_core_budget(cfg, conn)
    pacing_enabled = core_pacing.active(cfg)
    pacing_live = pacing_enabled and core_pacing.rollout_stage(cfg) == "live"
    try:
        holdings = db.rows_to_dicts(db.get_holdings(conn, include_zero=False))
    except Exception:
        log.exception("CORE v2 holding context unavailable; using empty overlap context")
        holdings = []
    for candidate in candidates:
        ticker = str(candidate.get("ticker") or "").upper()
        sector = str(candidate.get("sector") or "")
        role = core_strategy.asset_role(cfg, ticker, sector, candidate.get("asset_kind"))
        assessment = core_capital_safety.resolve_thesis_status(
            conn, cfg, ticker, sector=sector,
            asset_kind=candidate.get("asset_kind"), role=role,
        )
        candidate["thesis_status"] = assessment["status"]
        candidate["thesis_assessment"] = assessment
        if role in {core_strategy.CONVICTION_UPGRADE, core_strategy.STRATEGIC_SATELLITE}:
            facts = db.latest_company_facts(conn, ticker)
            candidate["sec_fundamentals"] = dict(facts) if facts is not None else {}
    candidates = core_strategy.annotate_candidates(cfg, candidates, holdings)
    pacing_inputs = [
        {**cand, "pacing_rank_score": _core_score(cand, rsi_ob)}
        for cand in candidates if cand.get("core_policy_eligible") is not False
    ]
    pacing_plans = (
        core_pacing.get_cycle_tranches(
            cfg, conn, pacing_inputs,
            remaining_core_budget=remaining, persist=True,
        )
        if pacing_enabled else []
    )
    if pacing_live and core_portfolio_manager.settings(cfg).get("enabled", True):
        core_portfolio_manager.prepare_plans(
            cfg, conn, pacing_plans, pacing_inputs, guardrail
        )
    pacing_by_ticker = {
        str(plan.get("ticker") or "").upper(): plan
        for plan in pacing_plans if plan.get("ticker")
    }

    if remaining <= 0 or (remaining < min_trade and not pacing_live):
        for cand in candidates:
            _audit(audit, ticker=cand["ticker"], mode=CORE, score=None, passed=False,
                   reason="monthly core budget exhausted", price=cand.get("price"),
                   rsi=cand.get("rsi"), drawdown=cand.get("drawdown_pct"),
                   valuation=cand.get("valuation"), macro_active=macro_active,
                   features=dict(cand))
        return []    # hard gate: nothing meaningful to propose this month

    ranked = []
    for cand in candidates:
        plan = pacing_by_ticker.get(str(cand.get("ticker") or "").upper())
        reason = _core_hard_gate(
            cfg, cand, macro_active, guardrail,
            pacing_live=pacing_live, pacing_plan=plan,
        )
        if reason is not None:
            _audit(audit, ticker=cand["ticker"], mode=CORE, score=None, passed=False,
                   reason=reason, price=cand.get("price"), rsi=cand.get("rsi"),
                   drawdown=cand.get("drawdown_pct"), valuation=cand.get("valuation"),
                   macro_active=macro_active,
                   features={**dict(cand), "core_pacing": plan})
            continue
        score = _core_score(cand, rsi_ob, plan if pacing_live else None)
        clears_threshold = score >= min_score or pacing_live
        record = _audit(
            audit, ticker=cand["ticker"], mode=CORE, score=score, passed=True,
            reason=(f"score {score:.1f} below threshold {min_score:.1f}"
                    if not clears_threshold else None),
            price=cand.get("price"), rsi=cand.get("rsi"),
            drawdown=cand.get("drawdown_pct"), valuation=cand.get("valuation"),
            macro_active=macro_active,
            features={
                **dict(cand),
                "core_pacing": plan,
                "core_pacing_rollout_stage": (
                    core_pacing.rollout_stage(cfg) if pacing_enabled else "disabled"
                ),
            },
        )
        ranked.append((score, cand, record, plan))
    if not ranked:
        return []
    ranked.sort(key=lambda x: -x[0])
    selected_ranked = [
        item for item in ranked if item[0] >= min_score or pacing_live
    ][
        :max(int(max_candidates), 1)
    ]
    if not selected_ranked:
        return []
    selected_records = {id(item[2]) for item in selected_ranked if item[2] is not None}
    for _, _, record, _ in selected_ranked:
        if record is not None:
            record["selected"] = True
            record["rejected_reason"] = None
    for _, _, record, _ in ranked:
        if record is not None and id(record) in selected_records:
            continue
        if record is not None and not record.get("rejected_reason"):
            record["rejected_reason"] = "lower-ranked core candidate"

    amount = min(remaining * pct, remaining, max_trade)
    signals: list[TradeSignal] = []
    for score, candidate, _, plan in selected_ranked:
        manager_context = (
            dict(plan.get("portfolio_manager") or {})
            if pacing_live and plan else {}
        )
        candidate_amount = (
            float(manager_context.get("executed_tranche_usd") or 0.0)
            if manager_context else
            float(plan.get("cycle_tranche_usd") or 0.0)
            if pacing_live and plan else amount
        )
        planned_amount = (
            float(manager_context.get("planned_tranche_usd") or 0.0)
            if manager_context else candidate_amount
        )
        ticker_cap = _ticker_trade_cap(cfg, candidate["ticker"], CORE)
        if ticker_cap is not None:
            candidate_amount = min(candidate_amount, ticker_cap)
        if not pacing_live:
            candidate_amount = max(candidate_amount, min_trade)
        if planned_amount <= 0:
            continue
        idea_quality, entry_quality = _non_speculative_idea_entry_quality(CORE, candidate, score)
        if manager_context:
            idea_quality = float(manager_context["idea_quality_score"])
            entry_quality = float(manager_context["current_entry_timing_score"])
            manager_context["executed_tranche_usd"] = round(max(candidate_amount, 0.0), 2)
            manager_context["queued_tranche_usd"] = round(
                max(planned_amount - candidate_amount, 0.0), 2
            )
        action = "buy" if candidate_amount > 0 else "watch"
        signal = TradeSignal(
            ticker=candidate["ticker"], mode=CORE,
            amount_usd=round(candidate_amount, 2), score=score, confidence=score,
            horizon=HORIZON_CORE,
            thesis=_core_thesis(candidate, remaining, plan if pacing_live else None),
            risks=_core_risks(candidate, guardrail, plan if pacing_live else None),
            sector=candidate.get("sector"),
            urgency="Medium", tradingview_url=tradingview_url(candidate["ticker"]),
            portfolio_phase=("Accumulation"
                             if cfg.accumulation_phase_cfg.get("enabled") else None),
            action=action,
            entry_price=_number(candidate.get("price")),
            entry_tiers=_non_speculative_entry_tiers(
                candidate.get("price"), ma20=candidate.get("ma20"),
                ma50=candidate.get("ma50"),
            ),
            idea_quality_score=idea_quality, entry_quality_score=entry_quality,
            strategic_entry_quality_score=manager_context.get("strategic_entry_quality_score"),
            current_entry_timing_score=manager_context.get("current_entry_timing_score"),
            level_quality_score=manager_context.get("level_quality_score"),
            post_activation_entry_potential_score=manager_context.get(
                "post_activation_potential_score"
            ),
            core_portfolio_context=manager_context,
            confidence_breakdown={
                "technical": entry_quality,
                "fundamental": round(_clamp(score * 0.95), 1),
                "catalyst": 45.0,
                "risk": round(_clamp(100 - max(0.0, abs(float(candidate.get("drawdown_pct") or 0)) - 20) * 2), 1),
                "entry": entry_quality,
            },
        )
        signal = apply_event_risk_and_entry_consistency(
            signal, candidate.get("calendar_risk")
        )
        core_portfolio_manager.reconcile_signal(conn, signal)
        signals.append(signal)
    return signals


def build_core_signal(cfg, candidates: list[dict], conn, macro_active: bool, guardrail,
                      score_multiplier: float = 1.0,
                      audit: list[dict[str, Any]] | None = None) -> TradeSignal | None:
    signals = build_core_signals(
        cfg, candidates, conn, macro_active, guardrail,
        score_multiplier=score_multiplier, audit=audit, max_candidates=1,
    )
    return signals[0] if signals else None


# --- OPPORTUNITY lane -----------------------------------------------------------
def _opportunity_hard_gate(cfg, o: dict, sector_status: dict[str, str],
                           macro_active: bool, cluster: set[str]) -> str | None:
    if o.get("calendar_block_reason"):
        return f"binary event risk — {o['calendar_block_reason']}"
    if o.get("freshness_block_reason"):
        return f"data freshness gate — {o['freshness_block_reason']}"
    if o.get("news_triggered") and not (
            o.get("news_reviewed") and o.get("news_review_approved")):
        return "news catalyst was not approved by the structured news review"
    # Opportunity is an independent sleeve. CORE target pacing cannot veto it;
    # projected all-sleeve concentration is enforced after sizing instead.
    near_high = float(cfg.technical_thresholds.get("near_high_pct", -5))
    rsi = o.get("rsi")
    dd = o.get("drawdown_pct")
    # Overextension changes Current Entry Timing; it does not invalidate a
    # genuine expectation-change thesis.
    if False and ((rsi is not None and rsi > 75) or (dd is not None and dd >= near_high)):
        return "valuation/technical extreme — too extended for a new opportunity entry"
    if o.get("sector") in cluster and macro_active:
        return "macro_kill_switch is ACTIVE — new ai_capex_cluster buys are frozen"
    return None


def _opportunity_score(o: dict) -> float:
    if o.get("opportunity_quality") is not None:
        return _clamp(float(o["opportunity_quality"]))
    total = 0.0
    if o.get("type") == "quality_dip":
        total += 30.0
    if o.get("type") == "post_earnings_overreaction":
        total += 25.0
    if o.get("institutional"):
        total += 30.0
    if o.get("news_triggered"):
        total += 35.0
        catalyst = o.get("news_catalyst") or {}
        if catalyst.get("event_strength") == "high":
            total += 10.0
        if catalyst.get("catalyst_quality") == "strong":
            total += 10.0
        if o.get("technical_support"):
            total += 10.0
    if o.get("drawdown_pct") is not None:
        total += _clamp(abs(o["drawdown_pct"]), 0, 15)
    total += 10.0    # strong_sector_thesis: only watchlist-derived tickers reach this lane
    return _clamp(total)


def build_opportunity_signals(cfg, opportunities: list[dict], conn,
                              sector_status: dict[str, str], macro_active: bool,
                              cluster: set[str], score_multiplier: float = 1.0,
                              audit: list[dict[str, Any]] | None = None,
                              max_candidates: int = 1,
                              state: Any | None = None,
                              research_bundles: dict[str, dict[str, Any]] | None = None,
                              narrative_by_ticker: dict[str, Any] | None = None,
                              ) -> list[TradeSignal]:
    ts_cfg = cfg.trade_signals_cfg
    min_score = float(
        _opportunity_v2_cfg(cfg).get("signal_review_quality_min", 60)
        if _opportunity_v2_cfg(cfg).get("enabled", True)
        else ts_cfg.get("min_score_opportunity", 75)
    ) * score_multiplier
    min_trade = float(ts_cfg.get("min_trade_usd", 10))
    pct = float(ts_cfg.get("max_opportunity_trade_pct_of_remaining_monthly_budget", 0.5))

    budget_base = remaining_opportunity_budget(cfg, conn)
    if budget_base < min_trade:
        for item in opportunities:
            _audit(audit, ticker=item["ticker"], mode=OPPORTUNITY, score=None,
                   passed=False, reason="monthly opportunity budget exhausted",
                   price=item.get("price"), rsi=item.get("rsi"),
                   drawdown=item.get("drawdown_pct"), valuation=item.get("valuation"),
                   macro_active=macro_active, features=dict(item))
        return []

    ranked = []
    for o in opportunities:
        reason = _opportunity_hard_gate(cfg, o, sector_status, macro_active, cluster)
        if reason is not None:
            _audit(audit, ticker=o["ticker"], mode=OPPORTUNITY, score=None,
                   passed=False, reason=reason, price=o.get("price"), rsi=o.get("rsi"),
                   drawdown=o.get("drawdown_pct"), valuation=o.get("valuation"),
                   macro_active=macro_active, features=dict(o))
            continue
        score = _opportunity_score(o)
        record = _audit(
            audit, ticker=o["ticker"], mode=OPPORTUNITY, score=score, passed=True,
            reason=(f"score {score:.1f} below threshold {min_score:.1f}"
                    if score < min_score else None),
            price=o.get("price"), rsi=o.get("rsi"), drawdown=o.get("drawdown_pct"),
            valuation=o.get("valuation"), macro_active=macro_active, features=dict(o),
        )
        discovery_priority = float(o.get("discovery_priority") or 0.0)
        business_change = o.get("business_change") or {}
        discovery_confidence = _number(
            o.get("discovery_confidence")
            if o.get("discovery_confidence") is not None
            else business_change.get("discovery_confidence")
        )
        discovery_confidence_floor = float(
            getattr(cfg, "opportunity_discovery_v3_cfg", {}).get(
                "telegram_discovery_min_confidence", 45
            )
        )
        discovery_research = bool(
            str(o.get("expectation_decision") or "") == "RESEARCH_NOW"
            and discovery_priority >= float(
                getattr(cfg, "opportunity_discovery_v3_cfg", {}).get(
                    "research_priority_min", 58
                )
            )
            and (discovery_confidence or 0.0) >= discovery_confidence_floor
            and str(business_change.get("company_quality_floor") or "PASS").upper() == "PASS"
        )
        o["discovery_research_candidate"] = discovery_research
        o["discovery_delivery_eligible"] = discovery_research
        ranked.append((score, o, record))
    if not ranked:
        return []
    ranked.sort(key=lambda x: -x[0])
    lane_limit = max(int(max_candidates), 1)
    selected_ranked = [item for item in ranked if item[0] >= min_score][:lane_limit]
    discovery_slots = min(
        int(getattr(cfg, "opportunity_discovery_v3_cfg", {}).get(
            "research_review_slots", 2
        )), lane_limit,
    )
    discovery_ranked = sorted(
        [item for item in ranked
         if item[1].get("discovery_research_candidate") and item not in selected_ranked],
        key=lambda item: -float(item[1].get("discovery_priority") or 0),
    )
    # Reserve bounded research capacity for business-leading-consensus cases.
    # Their displayed Opportunity Quality remains unchanged and they are WATCH,
    # so Discovery Priority never masquerades as an investable score.
    if discovery_ranked:
        retained_quality = selected_ranked[:max(lane_limit - discovery_slots, 0)]
        selected_ranked = retained_quality + discovery_ranked[:discovery_slots]
    # A fundamental reset is not an investable opportunity, but it is a
    # meaningful diagnostic. Keep one such case visible as a zero-capital
    # turnaround watch instead of silently discarding it behind a score bar.
    post_reset_watches = [
        item for item in ranked if item[1].get("post_earnings_watch_only")
    ]
    if post_reset_watches and not any(item[1].get("post_earnings_watch_only")
                                      for item in selected_ranked):
        selected_ranked.append(post_reset_watches[0])
    if not selected_ranked:
        return []
    selected_records = {id(item[2]) for item in selected_ranked if item[2] is not None}
    for _, _, record in selected_ranked:
        if record is not None:
            record["selected"] = True
            record["rejected_reason"] = None
    for score, candidate, record in ranked:
        if record is not None and id(record) in selected_records:
            continue
        if record is not None and not record.get("rejected_reason"):
            if (str(candidate.get("expectation_decision") or "") == "RESEARCH_NOW"
                    and float(score) < min_score
                    and not candidate.get("discovery_research_candidate")):
                record["rejected_reason"] = (
                    "early discovery confidence below user-facing research threshold"
                )
            else:
                record["rejected_reason"] = "lower-ranked opportunity candidate"

    amount = min(budget_base * pct, budget_base)
    signals: list[TradeSignal] = []
    for score, candidate, _ in selected_ranked:
        post_event = dict(candidate.get("post_earnings_assessment") or {})
        timing_score = _number(candidate.get("current_entry_timing"))
        timing_decision = str(candidate.get("timing_decision") or "").upper()
        watch_only = bool(
            candidate.get("post_earnings_watch_only")
            or candidate.get("discovery_research_candidate") and score < min_score
            or str(candidate.get("expectation_decision") or "") == "RISK_REVIEW"
            or timing_decision in {"WAIT", "POST_EVENT_BASE_REQUIRED"}
            or (timing_score is not None and timing_score < 58.0)
        )
        candidate_amount = 0.0 if watch_only else amount
        if not watch_only:
            ticker_cap = _ticker_trade_cap(cfg, candidate["ticker"], OPPORTUNITY)
            if ticker_cap is not None:
                candidate_amount = min(candidate_amount, ticker_cap)
            from services import opportunity_research
            projected = opportunity_research.build_portfolio_context(
                cfg, conn, candidate["ticker"], state=state,
                proposed_amount=candidate_amount,
                sector=candidate.get("sector"),
            )
            if (not projected.get("projected_exposure_available")
                    or not projected.get("sector_exposure_available")):
                watch_only = True
                candidate_amount = 0.0
            else:
                candidate_amount = min(
                    candidate_amount, float(projected.get("max_safe_amount_usd") or 0.0)
                )
                if candidate_amount < min_trade:
                    watch_only = True
                    candidate_amount = 0.0
            candidate["portfolio_context"] = opportunity_research.build_portfolio_context(
                cfg, conn, candidate["ticker"], state=state,
                proposed_amount=candidate_amount,
                sector=candidate.get("sector"),
            )
        label = _sector_label(candidate.get("sector"))
        thesis = [
            f"{candidate.get('type', 'setup').replace('_', ' ')} detected in {label}"
        ]
        if post_event.get("classification") == "FUNDAMENTAL_RESET":
            thesis = ["Fundamental reset detected after earnings"]
        elif post_event.get("classification") == "FUNDAMENTALS_UNVERIFIED":
            thesis = ["Post-earnings dislocation needs source-backed fundamental review"]
        if candidate.get("drawdown_pct") is not None:
            thesis.append(f"Price is {candidate['drawdown_pct']:.1f}% from 52w high")
        for evidence in (candidate.get("institutional_evidence") or [])[:2]:
            thesis.append("Delayed ownership confirmation only: " + _ownership_evidence_line(evidence))
        catalyst = candidate.get("news_catalyst") or {}
        if candidate.get("news_triggered"):
            thesis.append(
                f"Reviewed catalyst: {catalyst.get('headline', 'material positive update')} "
                f"({catalyst.get('source', 'trusted source')})"
            )
        thesis.append(f"Opportunity budget available: ${budget_base:,.2f}")
        if str(candidate["ticker"]).upper() in (narrative_by_ticker or {}):
            thesis.append("Narrative acceleration detected")
        risks = [
            "Mid-term thesis, not a long-term core position — exit on mean reversion or thesis break",
            "Uses the independent OPPORTUNITY monthly budget, not the CORE budget",
        ]
        for evidence in (candidate.get("ownership_red_flags") or [])[:2]:
            risks.append(f"Ownership caution: {_ownership_evidence_line(evidence)}")
        idea_quality, entry_quality = _non_speculative_idea_entry_quality(OPPORTUNITY, candidate, score)
        idea_quality = round(float(candidate.get("opportunity_quality") or idea_quality), 1)
        if timing_score is not None:
            entry_quality = round(timing_score, 1)
        post_tiers = post_event.get("entry_tiers")
        tiers = (dict(post_tiers) if isinstance(post_tiers, dict) else {}) if post_event else \
            _non_speculative_entry_tiers(
                candidate.get("price"), ma20=candidate.get("ma20"), ma50=candidate.get("ma50"),
            )
        tier_sanity = post_earnings.validate_entry_tiers(
            tiers, atr=(post_event.get("technical") or {}).get("atr_14"),
            settings=cfg.event_calendar_cfg.get("post_earnings_safety", {}) or {},
        ) if tiers else {"valid": False, "status": "LEVEL_UNAVAILABLE", "reasons": [
            "post-gap entry levels are unavailable",
        ]}
        if not tier_sanity["valid"]:
            tiers = {}
            candidate["entry_tier_sanity"] = tier_sanity
        signal = TradeSignal(
            ticker=candidate["ticker"], mode=OPPORTUNITY,
            action="watch" if watch_only else "buy",
            amount_usd=round(candidate_amount, 2), score=score, confidence=score,
            horizon=HORIZON_OPPORTUNITY, thesis=thesis, risks=risks,
            sector=candidate.get("sector"), urgency="Medium",
            tradingview_url=tradingview_url(candidate["ticker"]),
            entry_price=_number(candidate.get("price")),
            entry_tiers=tiers,
            idea_quality_score=idea_quality, entry_quality_score=entry_quality,
            confidence_breakdown={
                "technical": entry_quality,
                "fundamental": round(_clamp(score * 0.9), 1),
                "catalyst": 75.0 if candidate.get("news_catalyst") else 45.0,
                "risk": round(_clamp(100 - max(0.0, abs(float(candidate.get("drawdown_pct") or 0)) - 25) * 2), 1),
                "entry": entry_quality,
            },
        )
        signal.ai_review_details["source_quality"] = {
            "institutional_confirmation": (
                "timely_form4" if candidate.get("timing_ownership_confirmation")
                else "delayed_context" if candidate.get("ownership_context") else "none"
            ),
            "fresh_news_catalyst": bool(candidate.get("news_triggered")),
            "valuation_state": candidate.get("valuation"),
        }
        evidence_rows = (
            ((candidate.get("business_change") or {}).get("latest_snapshot") or {}).get(
                "evidence"
            ) or []
        )
        provenance = []
        seen_provenance = set()
        for row in evidence_rows:
            if str(row.get("field_state") or "") != "AVAILABLE":
                continue
            source = str(row.get("source_document") or "").strip()
            if not source or source in seen_provenance:
                continue
            seen_provenance.add(source)
            provenance.append({
                "source_document": source[:240],
                "source_type": row.get("source_type"),
                "source_timestamp": row.get("source_timestamp"),
                "confidence": row.get("confidence"),
            })
            if len(provenance) >= 3:
                break
        signal.ai_review_details["opportunity_v2"] = {
            "subtype": candidate.get("subtype"),
            "opportunity_quality": idea_quality,
            "current_entry_timing": entry_quality,
            "timing_decision": timing_decision or None,
            "timing_confidence": candidate.get("timing_confidence"),
            "expectation_change": candidate.get("expectation_change") or {},
            "business_change": candidate.get("business_change") or {},
            "discovery_priority": candidate.get("discovery_priority"),
            "discovery_stage": candidate.get("discovery_stage"),
            "portfolio_context": candidate.get("portfolio_context") or {},
            "provenance": provenance,
        }
        signal.ai_review_details["valuation_context"] = {
            "status": candidate.get("valuation_status", "UNAVAILABLE"),
            "source": candidate.get("valuation_source"),
            "timestamp": candidate.get("valuation_timestamp"),
            "reason": candidate.get("valuation_reason"),
            "metrics": (candidate.get("valuation_context") or {}).get("metrics", {}),
            "normalization": (candidate.get("valuation_context") or {}).get("normalization", {}),
        }
        if post_event:
            signal.ai_review_details["post_earnings_assessment"] = post_event
            signal.ai_review_details["entry_tier_sanity"] = tier_sanity
            signal.ai_review_details["analyst_target_status"] = post_event.get(
                "analyst_target_status"
            )
        if candidate.get("news_triggered"):
            signal.ai_review_details["news_triggered"] = True
            signal.ai_review_details["news_catalyst"] = catalyst
            signal.ai_review_details["mandatory_agent_review"] = True
        signal = apply_event_risk_and_entry_consistency(signal, candidate.get("calendar_risk"))
        signal = apply_opportunity_capital_safety(
            cfg, conn, signal,
            bundle=(research_bundles or {}).get(signal.ticker.upper()),
            state=state, candidate=candidate,
        )
        signals.append(signal)
    return signals


def build_opportunity_signal(cfg, opportunities: list[dict], conn,
                             sector_status: dict[str, str], macro_active: bool,
                             cluster: set[str], score_multiplier: float = 1.0,
                             audit: list[dict[str, Any]] | None = None,
                             narrative_by_ticker: dict[str, Any] | None = None,
                             ) -> TradeSignal | None:
    signals = build_opportunity_signals(
        cfg, opportunities, conn, sector_status, macro_active, cluster,
        score_multiplier=score_multiplier, audit=audit, max_candidates=1,
        narrative_by_ticker=narrative_by_ticker,
    )
    return signals[0] if signals else None


# --- SPECULATIVE lane -------------------------------------------------------
def _spec_horizon(feats: dict[str, bool], spec_cfg: dict[str, Any]) -> str:
    horizons = spec_cfg.get("horizons", {})
    if feats.get("oil_supply_catalyst_confirmed"):
        return str(horizons.get("oil", "1-7 days"))
    if feats.get("insider_buying") or feats.get("whale_activity"):
        return str(horizons.get("swing", "2-7 days"))
    if feats.get("narrative_acceleration"):
        return str(horizons.get("intraday", "same session"))
    # Without a specific intraday catalyst this is a multi-session setup.
    # Calling a 2-7d structural plan a "1-6 hours" scalp was misleading and
    # made otherwise sane stops look far too wide for the stated horizon.
    return str(horizons.get("swing", "2-7 days"))


def _horizon_for_plan(feats: dict[str, bool], spec_cfg: dict[str, Any],
                      construction: dict[str, Any], entry_price: float) -> str:
    horizon = _spec_horizon(feats, spec_cfg)
    stop_pct = abs(float(construction.get("stop_pct") or 0.0))
    entry = _number(entry_price)
    tp1 = _number(construction.get("tp1_price"))
    target_pct = ((tp1 / entry - 1.0) * 100.0) if entry and tp1 else None
    if ("hour" in horizon.lower()
            and (stop_pct > 4.0 or (target_pct is not None and target_pct > 6.0))):
        return str(spec_cfg.get("horizons", {}).get("swing", "2-7 days"))
    return horizon


def _spec_score(feats: dict[str, bool], *, discovery_bonus_points: float = 10.0) -> float:
    total = 0.0
    total += 20.0 if feats.get("unusual_volume") else 0.0
    total += 25.0 if feats.get("breakout_setup") else 0.0
    total += 15.0 if feats.get("whale_activity") else 0.0
    total += 20.0 if feats.get("insider_buying") else 0.0
    total += 10.0 if feats.get("narrative_acceleration") else 0.0
    # A price/volume move is discovery evidence, not a verified catalyst.
    # It may earn a small shortlist bonus, but it must never by itself turn
    # into the old 55/80-point "event" BUY path.
    total += 10.0 if feats.get("event_momentum") else 0.0
    total += 45.0 if feats.get("event_catalyst") else 0.0
    # Scout only widens the review shortlist. Its bounded bonus cannot clear
    # the live threshold without independent catalyst or technical evidence.
    total += float(discovery_bonus_points) if feats.get("discovery_scout") else 0.0
    # A supply-disruption headline earns credit only when both WTI and Brent
    # technically confirm it and the WTI contract has above-normal volume.
    total += 45.0 if feats.get("oil_supply_catalyst_confirmed") else 0.0
    total += 10.0     # clean stop/TP geometry — always computable for a spec candidate
    return _clamp(total)


def _technical_first_pass_score(quote: Any) -> float:
    """Cheap daily/quote prefilter; it can shortlist, never create a trade."""
    price = _number(_get(quote, "price"))
    ma20 = _number(_get(quote, "ma20"))
    ma50 = _number(_get(quote, "ma50"))
    rsi = _number(_get(quote, "rsi"))
    volume = _number(_get(quote, "volume_ratio"))
    if price is None:
        return 0.0
    score = 10.0
    if ma20 and ma50 and price >= ma20 >= ma50:
        score += 20.0
    elif ma20 and abs(price / ma20 - 1.0) <= 0.025:
        score += 15.0
    if volume is not None:
        score += min(max((volume - 0.8) * 15.0, 0.0), 20.0)
    if rsi is not None and 35 <= rsi <= 70:
        score += 10.0
    if _number(_get(quote, "return_20d_pct")) is not None:
        score += 5.0
    return _clamp(score)


_POSITIVE_EVENT_CATALYSTS = {
    "contract", "federal_contract", "acquisition", "insider_buy",
    "breakthrough", "approval",
}


def _oil_supply_features(cfg, conn, ticker: str, quote: Any,
                         quotes: dict[str, Any]) -> dict[str, Any]:
    """Return a tightly-scoped crude-oil catalyst feature set.

    Telegram macro headlines are not traded directly.  A recent classified
    supply-disruption item must be corroborated by WTI *and* Brent trend and
    by above-normal WTI volume before it can add score.
    """
    instrument = cfg.speculative_market_instrument(ticker)
    if not instrument or str(instrument.get("asset_class") or "").lower() != "crude_oil":
        return {}

    category = str(instrument.get("macro_category") or "oil_supply_disruption")
    try:
        lookback_hours = max(int(instrument.get("macro_lookback_hours", 48)), 1)
    except (TypeError, ValueError):
        lookback_hours = 48
    since = (datetime.now() - timedelta(hours=lookback_hours)).isoformat(timespec="seconds")
    rows = db.macro_signals_since(conn, since, candidates_only=False)
    related = [row for row in rows if category in {
        part.strip() for part in str(row["categories"] or "").split(",") if part.strip()
    }]
    if not related:
        return {"oil_supply_catalyst": False, "oil_supply_catalyst_confirmed": False}

    confirmation_ticker = str(instrument.get("confirmation_ticker") or "").upper()
    confirmation = quotes.get(confirmation_ticker)
    try:
        rsi_low = float(instrument.get("confirmation_rsi_low", 50))
        rsi_high = float(instrument.get("confirmation_rsi_high", 75))
        min_volume = float(instrument.get("min_relative_volume", 1.2))
    except (TypeError, ValueError):
        rsi_low, rsi_high, min_volume = 50.0, 75.0, 1.2

    def trend_ok(item: Any) -> bool:
        try:
            return bool(getattr(item, "ok", False) if not isinstance(item, dict) else item.get("ok", False)) and (
                float(_get(item, "price")) > float(_get(item, "ma20"))
                and rsi_low <= float(_get(item, "rsi")) <= rsi_high
            )
        except (TypeError, ValueError):
            return False

    price_confirmation = trend_ok(quote) and trend_ok(confirmation)
    try:
        volume_confirmation = float(_get(quote, "volume_ratio")) >= min_volume
    except (TypeError, ValueError):
        volume_confirmation = False
    latest = related[0]
    return {
        "oil_supply_catalyst": True,
        "oil_price_confirmation": price_confirmation,
        "oil_volume_confirmation": volume_confirmation,
        "oil_supply_catalyst_confirmed": price_confirmation and volume_confirmation,
        "oil_macro_headline": str(latest["headline"] or "")[:220],
        "oil_macro_source": str(latest["channel"] or ""),
    }


def _catalyst_summary(quote: Any) -> str | None:
    """Catalyst Intelligence / Earnings Risk (v2.0): pure surfacing of data
    that's already flowing into the pipeline — event_calendar.py::apply_risks
    sets quote.calendar_risk for every speculative quote before candidates
    reach this module, and speculative_catalyst_validator.py already reads
    the same data as `upcoming_calendar_risk` context for its LLM call. This
    just makes the nearest earnings date visible on the signal itself. Any
    earnings close enough to hard-block (block_days_before_earnings) already
    filtered the candidate out upstream, so what's left here is always a
    softer, informational heads-up, never the reason a candidate is here."""
    risk = _get(quote, "calendar_risk")
    if not risk:
        return None
    if risk.get("calendar_status") == "UNAVAILABLE":
        return "Event calendar: UNAVAILABLE — no known earnings or corporate-action date"
    events = risk.get("events") if isinstance(risk, dict) else None
    earnings = next((e for e in (events or []) if e.get("event_type") == "earnings"), None)
    if earnings is None or earnings.get("days") is None:
        return None
    days = int(earnings["days"])
    if days >= 0:
        return f"Next earnings in {days}d ({earnings['event_date']}) — binary event risk"
    return f"Last earnings {abs(days)}d ago ({earnings['event_date']})"


def _entry_tiers(quote: Any, cfg, intraday_context: dict[str, Any] | None = None) -> dict[str, float]:
    """3-tier entry ladder: aggressive pullback limit / current entry /
    confirmation above the current price.

    ``aggressive`` retains its existing internal meaning (trying to catch a
    lower pullback), while Telegram labels now say that explicitly rather than
    incorrectly calling it a market buy.

    `intraday_context` (Batch 18): when 1H/4H/15m/5m conflict with the
    daily trend, both the aggressive pullback and confirmation buffer
    widen by `intraday_conflict_widen_multiplier` (default 1.5x) — an
    unstable immediate tape means "better price" needs to be genuinely
    further away to be safer, and "confirmed breakout" needs a stronger
    move to be believed. Real price-level changes, not just a label."""
    price = _get(quote, "price")
    if not price:
        return {}
    price = float(price)
    eo_cfg = cfg.speculative_cfg.get("entry_optimization", {})
    confirmation_buffer_pct = float(eo_cfg.get("confirmation_buffer_pct", 1.0))
    aggressive_pullback_pct = float(eo_cfg.get("aggressive_pullback_pct", 3.0))
    if intraday_context and intraday_context.get("intraday_conflict"):
        widen = float(eo_cfg.get("intraday_conflict_widen_multiplier", 1.5))
        confirmation_buffer_pct *= widen
        aggressive_pullback_pct *= widen
    aggressive_price = price * (1 - aggressive_pullback_pct / 100.0)
    ma20 = _get(quote, "ma20")
    if ma20 is not None and price > float(ma20) > aggressive_price:
        aggressive_price = float(ma20)
    return {
        "aggressive": round(aggressive_price, 2),
        "preferred": round(price, 2),
        "confirmation": round(price * (1 + confirmation_buffer_pct / 100.0), 2),
    }


def _numeric_levels(values: Any) -> list[float]:
    """Read positive price levels from optional market-structure payloads."""
    out: list[float] = []
    for value in values or []:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            out.append(number)
    return out


def _structure_entry_tiers(entry_price: float, generic: dict[str, float],
                           market_data: dict[str, Any], cfg) -> dict[str, float]:
    """Anchor pullback and breakout entries to available structure.

    This is advisory only. It avoids presenting an arbitrary percentage as
    "support" when the scanner already knows nearby FVG/SR/order-block levels.
    """
    supports: list[float] = []
    for level in _numeric_levels((market_data.get("support_resistance") or {}).get("support")):
        if level < entry_price:
            supports.append(level)
    for level in _numeric_levels((market_data.get("liquidity_zones") or {}).get("equal_lows")):
        if level < entry_price:
            supports.append(level)
    fvg = market_data.get("fvg") or {}
    if fvg.get("type") == "bullish":
        for level in _numeric_levels([fvg.get("top"), fvg.get("bottom")]):
            if level < entry_price:
                supports.append(level)
    for block in market_data.get("order_blocks") or []:
        if block.get("type") == "bullish":
            for level in _numeric_levels([block.get("top"), block.get("bottom")]):
                if level < entry_price:
                    supports.append(level)

    resistances: list[float] = []
    for level in _numeric_levels((market_data.get("support_resistance") or {}).get("resistance")):
        if level > entry_price:
            resistances.append(level)
    for level in _numeric_levels((market_data.get("liquidity_zones") or {}).get("equal_highs")):
        if level > entry_price:
            resistances.append(level)
    for block in market_data.get("order_blocks") or []:
        if block.get("type") == "bearish":
            for level in _numeric_levels([block.get("bottom"), block.get("top")]):
                if level > entry_price:
                    resistances.append(level)

    preferred = max((level for level in supports if level < entry_price), default=None)
    confirmation = min((level for level in resistances if level > entry_price), default=None)
    buffer_pct = float(cfg.speculative_cfg.get("entry_optimization", {}).get(
        "confirmation_buffer_pct", 1.0))
    return {
        "aggressive": round(preferred if preferred is not None else generic["aggressive"], 2),
        "preferred": round(entry_price, 2),
        "confirmation": round(
            (confirmation * (1 + buffer_pct / 100.0)) if confirmation is not None
            else generic["confirmation"],
            2,
        ),
    }


def _construct_speculative_trade_plan(cfg, entry_price: float,
                                      profile: dict[str, float | int],
                                      market_data: dict[str, Any]) -> dict[str, Any]:
    """Create a bounded, structure-first plan for a 1h-7d speculative trade.

    The static percentage profile remains a fail-safe for missing technical
    data, but regular signals use support/FVG/order-block invalidation plus an
    ATR buffer and real overhead levels. A plan with no viable first target is
    marked non-direct: it can still become an ARMED WATCH, never a confident
    market buy.
    """
    settings = cfg.speculative_cfg.get("trade_construction", {})
    generic = speculative_risk.levels(entry_price, profile)
    min_stop_pct = float(settings.get("min_stop_pct", 2.5))
    max_stop_pct = float(settings.get("max_stop_pct", 8.0))
    fallback_stop_pct = min(abs(float(profile["stop_loss_pct"])),
                            float(settings.get("fallback_stop_pct", 7.0)))
    fallback_tp1_pct = min(float(profile["tp1_pct"]), float(settings.get("fallback_tp1_pct", 10.0)))
    fallback_tp2_pct = min(float(profile["tp2_pct"]), float(settings.get("fallback_tp2_pct", 16.0)))
    min_rr = float(settings.get("min_rr_to_tp1", 1.2))
    atr = _number((market_data.get("indicators") or {}).get("atr_14"))
    atr_buffer = (atr or 0.0) * float(settings.get("atr_stop_buffer", 0.35))

    stop_candidates: list[tuple[float, str]] = []
    for level in _numeric_levels((market_data.get("support_resistance") or {}).get("support")):
        if level < entry_price:
            stop_candidates.append((level - atr_buffer, f"support {level:g}"))
    for level in _numeric_levels((market_data.get("liquidity_zones") or {}).get("equal_lows")):
        if level < entry_price:
            stop_candidates.append((level - atr_buffer, f"equal-low liquidity {level:g}"))
    fvg = market_data.get("fvg") or {}
    if fvg.get("type") == "bullish":
        bottom = _number(fvg.get("bottom"))
        top = _number(fvg.get("top"))
        if bottom and bottom < entry_price:
            stop_candidates.append((bottom - atr_buffer,
                                    f"bullish FVG {bottom:g}-{(top or bottom):g}"))
    for block in market_data.get("order_blocks") or []:
        if block.get("type") != "bullish":
            continue
        bottom = _number(block.get("bottom"))
        top = _number(block.get("top"))
        if bottom and bottom < entry_price:
            stop_candidates.append((bottom - atr_buffer,
                                    f"bullish order block {bottom:g}-{(top or bottom):g}"))

    nearest_structural = sorted(stop_candidates, key=lambda item: -item[0])
    min_stop_price = entry_price * (1 - min_stop_pct / 100.0)
    max_stop_price = entry_price * (1 - max_stop_pct / 100.0)
    usable_stops = [item for item in nearest_structural if max_stop_price <= item[0] <= min_stop_price]
    warnings: list[str] = []
    source = "structure_atr"
    direct_valid = True
    if usable_stops:
        stop_price, stop_basis = usable_stops[0]
    elif nearest_structural:
        # The nearest true invalidation is wider than the allowed tactical
        # risk. Do not pretend that a random tighter percentage is equivalent.
        stop_price = entry_price * (1 - fallback_stop_pct / 100.0)
        stop_basis = "nearest structural invalidation is too wide"
        source = "structure_too_wide"
        direct_valid = False
        warnings.append(f"nearest structural stop exceeds the {max_stop_pct:g}% tactical cap")
    else:
        stop_price = entry_price * (1 - fallback_stop_pct / 100.0)
        stop_basis = "bounded fallback; no usable market structure"
        source = "bounded_percentage_fallback"
        warnings.append("no usable support/FVG/order-block level was available")

    risk_per_share = entry_price - stop_price
    if risk_per_share <= 0:
        stop_price = entry_price * (1 - fallback_stop_pct / 100.0)
        risk_per_share = entry_price - stop_price
        source = "bounded_percentage_fallback"
        direct_valid = False
        warnings.append("invalid structural stop; bounded fallback used")

    target_candidates: list[tuple[float, str]] = []
    for level in _numeric_levels((market_data.get("support_resistance") or {}).get("resistance")):
        if level > entry_price:
            target_candidates.append((level, f"resistance {level:g}"))
    for level in _numeric_levels((market_data.get("liquidity_zones") or {}).get("equal_highs")):
        if level > entry_price:
            target_candidates.append((level, f"equal-high liquidity {level:g}"))
    if fvg.get("type") == "bearish":
        for level in _numeric_levels([fvg.get("bottom"), fvg.get("top")]):
            if level > entry_price:
                target_candidates.append((level, f"bearish FVG {level:g}"))
    for block in market_data.get("order_blocks") or []:
        if block.get("type") != "bearish":
            continue
        for level in _numeric_levels([block.get("bottom"), block.get("top")]):
            if level > entry_price:
                target_candidates.append((level, f"bearish order block {level:g}"))
    targets_by_price: dict[float, str] = {}
    for level, basis in target_candidates:
        targets_by_price.setdefault(round(level, 4), basis)
    ordered_targets = sorted(targets_by_price.items())
    viable_targets = [(level, basis) for level, basis in ordered_targets
                      if (level - entry_price) / risk_per_share >= min_rr]

    if viable_targets:
        tp1, tp1_basis = viable_targets[0]
        later = [(level, basis) for level, basis in viable_targets[1:] if level > tp1]
        if later:
            tp2, tp2_basis = later[0]
        else:
            tp2, tp2_basis = tp1 + risk_per_share, "runner one R beyond TP1"
    else:
        tp1 = entry_price * (1 + fallback_tp1_pct / 100.0)
        tp2 = entry_price * (1 + fallback_tp2_pct / 100.0)
        tp1_basis = "bounded fallback target"
        tp2_basis = "bounded fallback runner target"
        direct_valid = False
        warnings.append(f"no structural target offered at least {min_rr:g}:1 reward:risk")

    stop_pct = (stop_price / entry_price - 1.0) * 100.0
    rr_tp1 = (tp1 - entry_price) / risk_per_share if risk_per_share > 0 else 0.0
    result = {
        "source": source,
        "direct_entry_valid": bool(direct_valid and rr_tp1 >= min_rr),
        "stop_price": round(stop_price, 4),
        "stop_pct": round(stop_pct, 2),
        "stop_basis": stop_basis,
        "tp1_price": round(tp1, 4),
        "tp1_basis": tp1_basis,
        "tp2_price": round(tp2, 4),
        "tp2_basis": tp2_basis,
        "reward_risk_tp1": round(rr_tp1, 2),
        "atr_14": round(atr, 4) if atr is not None else None,
        "warnings": warnings,
    }
    target_source, target_confidence = speculative_data_quality.target_quality(result)
    result["target_source"] = target_source
    result["target_confidence"] = target_confidence
    if target_source == "FALLBACK":
        result["direct_entry_valid"] = False
    return result


def _apply_speculative_volatility_contract(
        construction: dict[str, Any], *, entry_price: float, direction: str,
        reference_atr: float | None, horizon_key: str | None,
        settings: dict[str, Any]) -> dict[str, Any]:
    """Apply one stop-noise and TP1-travel contract to every Momentum plan.

    Discovery remains high recall.  A plan outside the contract is kept as a
    conditional watch, while a distant structural target can be converted to
    a nearer management TP1 when that level still clears minimum R:R.
    """
    result = dict(construction)
    warnings = list(result.get("warnings") or [])
    result["warnings"] = warnings
    stop = _number(result.get("stop_price"))
    tp1 = _number(result.get("tp1_price"))
    tp2 = _number(result.get("tp2_price"))
    if entry_price <= 0 or stop is None or tp1 is None:
        result["direct_entry_valid"] = False
        warnings.append("volatility contract could not validate entry/stop/TP1")
        return result

    short = str(direction).lower() == "short"
    risk = (stop - entry_price) if short else (entry_price - stop)
    stop_floor = speculative_data_quality.effective_stop_floor(
        entry_price=entry_price,
        atr=reference_atr,
        configured_min_pct=float(settings.get("min_stop_pct", 2.5)),
        min_atr_multiple=float(settings.get("min_stop_atr", 0.5)),
    )
    result["stop_noise_floor"] = stop_floor
    stop_pct = risk / entry_price * 100.0 if risk > 0 else 0.0
    result["stop_distance_pct"] = round(stop_pct, 4)
    result["stop_atr_multiple"] = (
        round(risk / reference_atr, 4) if reference_atr and reference_atr > 0 else None
    )
    minimum = float(stop_floor["effective_min_pct"])
    maximum = float(settings.get("max_stop_pct", 8.0))
    if risk <= 0 or stop_pct < minimum or stop_pct > maximum:
        result["direct_entry_valid"] = False
        result["direct_entry_reason"] = (
            f"structural stop {stop_pct:.2f}% is outside the effective "
            f"{minimum:.2f}-{maximum:.2f}% volatility range"
        )
        warnings.append(result["direct_entry_reason"])

    intraday = str(horizon_key or "").upper() == "INTRADAY"
    max_target_atr = float(settings.get(
        "same_session_max_tp1_atr" if intraday else "multi_session_max_tp1_atr",
        1.5 if intraday else 4.0,
    ))
    travel = speculative_data_quality.target_travel_contract(
        entry_price=entry_price, target_price=tp1, atr=reference_atr,
        direction=direction, max_atr_multiple=max_target_atr,
    )
    result["target_travel"] = travel
    if travel["status"] == speculative_data_quality.UNAVAILABLE:
        if bool(settings.get("require_atr_for_direct_entry", True)):
            result["direct_entry_valid"] = False
            warnings.append("TP1 horizon cannot be validated without reference ATR")
        return result
    if travel["status"] != speculative_data_quality.BLOCKED:
        return result

    max_distance = _number(travel.get("max_target_distance"))
    min_rr = float(settings.get("min_rr_to_tp1", 1.2))
    if max_distance is None or risk <= 0 or max_distance / risk < min_rr:
        result["direct_entry_valid"] = False
        warnings.append(str(travel.get("reason") or "TP1 exceeds the tactical horizon"))
        return result

    bounded_tp1 = entry_price - max_distance if short else entry_price + max_distance
    old_tp1 = tp1
    result["tp1_price"] = round(bounded_tp1, 4)
    result["tp1_basis"] = "volatility-bounded management target"
    if tp2 is None or (short and tp2 >= bounded_tp1) or (not short and tp2 <= bounded_tp1):
        result["tp2_price"] = round(old_tp1, 4)
        result["tp2_basis"] = "original structural TP1 retained as runner"
    result["reward_risk_tp1"] = round(max_distance / risk, 2)
    result["target_rebased"] = True
    warnings.append(
        f"TP1 was rebased from {old_tp1:g} to {bounded_tp1:g} to fit the stated horizon"
    )
    result["target_travel"] = speculative_data_quality.target_travel_contract(
        entry_price=entry_price, target_price=bounded_tp1, atr=reference_atr,
        direction=direction, max_atr_multiple=max_target_atr,
    )
    return result


def _dynamic_exit_plan_summary(plan: dict[str, Any], profile: dict[str, float | int]) -> str:
    trail_pct = abs(float(profile["trailing_stop_pct"]))
    hold_days = float(profile["max_holding_hours"]) / 24.0
    return (
        f"Exit plan: TP1 {plan['tp1_price']:g} ({plan['tp1_basis']}) -> "
        f"trail stop {trail_pct:g}% -> "
        f"TP2 {plan['tp2_price']:g} ({plan['tp2_basis']}); time-stop {hold_days:g}d"
    )


def _apply_speculative_trade_policy(cfg, signal: "TradeSignal",
                                    feats: dict[str, Any],
                                    volume_ratio: float | None) -> "TradeSignal":
    """Route a weak/early tactical plan to ARMED WATCH before any LLM runs.

    This is intentionally a delivery policy, not a new discovery hard gate:
    useful ideas still arrive in Telegram, but they cannot be styled as a
    high-urgency BUY when the rule score, participation, entry timing, or
    trade construction says the market needs to prove more first.
    """
    settings = cfg.speculative_cfg.get("trade_construction", {})
    construction = signal.ai_review_details.get("trade_construction", {})
    min_score = float(settings.get("direct_buy_min_rule_score", 60))
    min_entry = float(settings.get("direct_buy_min_entry_quality", 65))
    min_idea = float(settings.get("direct_buy_min_idea_quality", 58))
    min_total = float(settings.get("direct_buy_min_total_score", 64))
    min_technical = float(settings.get("direct_buy_min_technical_score", 58))
    min_volume = float(settings.get("direct_buy_min_volume_ratio", 1.0))
    reason = None
    is_momentum_breakout = "momentum" in str(signal.setup_type or "").lower() or (
        "breakout" in str(signal.setup_type or "").lower()
    )
    shared_setup = signal.ai_review_details.get("intraday_setup_v2") or {}
    technical_confirmation_pending = bool(
        shared_setup.get("lane") == intraday_setup.TECHNICAL_SPEC
        and shared_setup.get("setup_type") not in {None, "NONE"}
        and not shared_setup.get("activation_ready", False)
    )
    volume_status = signal.volume_confirmation.get("relative_volume_status")
    setup_rvol = _number((shared_setup.get("rvol_tod") or {}).get("value"))
    observed_rvol = setup_rvol if setup_rvol is not None else _number(
        signal.volume_confirmation.get("relative_volume")
    )
    is_technical_momentum = shared_setup.get("lane") == intraday_setup.TECHNICAL_SPEC
    weak_activation_volume = bool(
        is_technical_momentum
        and not feats.get("event_catalyst")
        and (
            volume_status != speculative_data_quality.AVAILABLE
            or observed_rvol is None
            or observed_rvol < min_volume
        )
    )
    passing_rr = [
        row for row in signal.reward_risk_by_tier.values()
        if row.get("status") == speculative_data_quality.PASS
    ]
    if signal.signal_status != "READY" or not signal.precision_allowed:
        signal.action = "data_blocked"
        signal.urgency = "Low"
        return signal
    if not passing_rr:
        reason = "no entry tier clears the minimum reward/risk threshold"
    elif signal.setup_regime_compatibility == "BLOCKED":
        reason = signal.compatibility_reason or "setup is incompatible with the market regime"
    elif signal.execution_quality is not None and not signal.execution_quality.get(
        "activation_allowed", False
    ):
        reason = "execution quality is unavailable or blocked"
    elif technical_confirmation_pending:
        state = str((shared_setup.get("directional_evidence") or {}).get("state") or "pending")
        reason = f"technical setup is {state.lower()}; fresh confirmation is still required"
    elif weak_activation_volume:
        reason = (
            "technical participation is weak or unavailable; use confirmation-only entry"
        )
    elif signal.chase_risk == "high":
        reason = "breakout is overextended; wait for a retest or a new base"
    elif signal.target_source == "FALLBACK":
        reason = "targets are fallback estimates rather than structural levels"
    elif not construction.get("direct_entry_valid", False):
        reason = "trade construction needs a closer structural stop or a viable first target"
    elif not bool(settings.get("allow_rules_only_direct_buy", False)) and (
        str(signal.ai_review_details.get("decision_trace", {}).get("agent_pipeline_status", ""))
        in {"fallback_rules", "rules_only", "agent_unavailable"}
    ):
        reason = "agent review is pending; rules-only candidates remain monitored but are not direct BUY signals"
    elif signal.score < min_score:
        reason = f"rule score {signal.score:.0f}/100 is below the {min_score:.0f} direct-buy floor"
    elif signal.idea_quality_score is not None and signal.idea_quality_score < min_idea:
        reason = f"idea quality {signal.idea_quality_score:.0f}/100 lacks enough independent evidence"
    elif signal.entry_quality_score is not None and signal.entry_quality_score < min_entry:
        reason = f"entry quality {signal.entry_quality_score:.0f}/100 needs a better pullback or confirmation"
    elif signal.total_score is not None and signal.total_score < min_total:
        reason = f"total score {signal.total_score:.0f}/100 is below the direct-action floor"
    elif (signal.technical_score or {}).get("total") is not None and (
        float((signal.technical_score or {})["total"]) < min_technical
    ):
        reason = f"technical score {(signal.technical_score or {})['total']:.0f}/100 needs confirmation"
    elif signal.intraday_conflict and not bool(settings.get("allow_intraday_conflict_direct_buy", False)):
        reason = "intraday structure conflicts with the broader setup"
    elif feats.get("event_momentum") and not feats.get("event_catalyst"):
        event = signal.ai_review_details.get("market_event", {}) or {}
        move = abs(float(event.get("change_pct") or 0.0))
        max_move = float(settings.get("max_unverified_momentum_move_pct", 6.0))
        if move > max_move:
            reason = (
                f"unverified price move {move:.1f}% exceeds the {max_move:.1f}% direct-action limit"
            )
    if reason:
        confirmation_only = bool(weak_activation_volume)
        if confirmation_only:
            signal.ai_review_details["entry_confirmation_policy"] = {
                "mode": "CONFIRMATION_ONLY",
                "reason": reason,
                "min_activation_rvol": min_volume,
                "observed_rvol": observed_rvol,
                "require_volume_expansion": True,
            }
        setup_specific_ready = (
            not _speculative_v2_cfg(cfg).get("enabled", True)
            or (
                shared_setup.get("setup_type") not in {None, "NONE"}
                and bool((shared_setup.get("trade") or {}).get("valid"))
            )
        )
        confirmation_row = (signal.reward_risk_by_tier or {}).get("confirmation") or {}
        can_arm = (
            bool(passing_rr)
            and setup_specific_ready
            and signal.setup_regime_compatibility != "BLOCKED"
            and (signal.execution_quality is None
                 or signal.execution_quality.get("activation_allowed", False))
            and signal.target_source != "FALLBACK"
            and signal.chase_risk != "high"
            and (
                not confirmation_only
                or confirmation_row.get("status") == speculative_data_quality.PASS
            )
        )
        preferred = signal.entry_tiers.get("preferred") if signal.entry_tiers else None
        confirmation = signal.entry_tiers.get("confirmation") if signal.entry_tiers else None
        direction = str(shared_setup.get("direction") or "long").lower()
        conditions = []
        if shared_setup.get("setup_type") == "LEVEL_REVERSAL":
            evidence = shared_setup.get("directional_evidence") or {}
            level = _number(evidence.get("level_price"))
            trigger = _number(evidence.get("confirmation_level"))
            if level is not None:
                conditions.append(
                    f"strong level {level:g} remains reclaimed"
                    if direction == "long" else
                    f"strong level {level:g} remains rejected"
                )
            if trigger is not None:
                conditions.append(
                    f"fresh close above reversal trigger {trigger:g}"
                    if direction == "long" else
                    f"fresh close below reversal trigger {trigger:g}"
                )
            conditions.append("post-test structure and volume confirmation remain valid")
        elif direction == "short":
            if preferred:
                conditions.append(f"pullback rejects near {preferred:g}")
            if confirmation:
                conditions.append(
                    f"or breakdown below {confirmation:g} with fresh price structure"
                )
        else:
            if preferred:
                conditions.append(f"pullback holds near {preferred:g}")
            if confirmation:
                conditions.append(
                    f"or breakout above {confirmation:g} with fresh price structure"
                )
        if can_arm:
            arm_watch_signal(
                cfg, signal, reason=reason, source="trade_construction",
                conditions=conditions,
            )
            construction["delivery"] = "armed_watch"
        else:
            signal.action = "watch"
            signal.urgency = "Low"
            signal.ai_review_details.setdefault("watch", {}).update({
                "reason": reason, "activation_allowed": False,
            })
            construction["delivery"] = "watch"
        construction["delivery_reason"] = reason
        return signal

    high_urgency_score = float(settings.get("high_urgency_min_rule_score", 75))
    has_confirmation = bool(feats.get("event_catalyst") or feats.get("event_momentum")
                            or (volume_ratio is not None and volume_ratio >= min_volume))
    if signal.score >= high_urgency_score and has_confirmation:
        signal.urgency = "High"
    else:
        signal.urgency = "Medium"
    construction["delivery"] = "buy"
    return signal


def apply_speculative_event_provenance_policy(cfg, signal: "TradeSignal") -> "TradeSignal":
    """Prevent a large unexplained move from becoming a direct entry.

    This is deliberately a delivery guard. A useful breakout remains an Armed
    Watch and is eligible for a new scan once a ticker-scoped event review or
    a clean retest exists. A batch-level ``preclassified`` status is not
    evidence that this particular issuer was checked.
    """
    if signal.mode != SPECULATIVE or signal.action != "buy":
        return signal
    details = signal.ai_review_details or {}
    market_event = details.get("market_event") or {}
    try:
        change_pct = abs(float(market_event.get("change_pct") or 0.0))
    except (TypeError, ValueError):
        change_pct = 0.0
    settings = cfg.speculative_cfg.get("trade_construction", {})
    threshold = float(settings.get("max_unverified_momentum_move_pct", 6.0))
    if change_pct <= threshold:
        return signal
    check = details.get("event_check") or {}
    provenance = str(check.get("provenance") or "").upper()
    checked_ticker = bool(check.get("ticker_scoped")) and provenance in {
        "TICKER_SCOPED_REVIEW", "TICKER_SCOPED_PRECLASSIFIED"
    }
    source_tier = str(check.get("best_source_tier") or "").lower()
    trusted_source = source_tier in {"primary", "official", "tier1", "trusted", "high_quality"}
    if checked_ticker and trusted_source:
        return signal
    reason = (
        f"{change_pct:.1f}% price move exceeds the {threshold:.1f}% direct-entry limit "
        "without a ticker-scoped reviewed source"
    )
    details["event_provenance_gate"] = {
        "passed": False,
        "move_pct": round(change_pct, 3),
        "threshold_pct": threshold,
        "provenance": provenance or "UNAVAILABLE",
        "best_source_tier": source_tier or "UNAVAILABLE",
        "reason": reason,
    }
    return arm_watch_signal(
        cfg, signal, reason=reason, source="event_provenance_gate",
        conditions=[
            "ticker-scoped event/news review confirms the move or clears event risk",
            "fresh two-close technical trigger confirms the entry",
        ],
    )


def _position_tranches(final_amount: float, entry_tiers: dict[str, float],
                       cfg, reward_risk_by_tier: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Trade Construction Engine (v3.0) — splits the already-sized
    final_amount across the existing _entry_tiers price ladder into a
    suggested scale-in plan. Purely informational: this project never
    places orders, manual confirmation is always required, so this is a
    suggestion for how a user MIGHT choose to scale in, not an instruction
    the system acts on."""
    if not entry_tiers or final_amount <= 0:
        return []
    w = cfg.speculative_cfg.get("entry_optimization", {}).get("position_tranches", {})
    weights = {
        "aggressive": float(w.get("aggressive_pct", 30)),
        "preferred": float(w.get("preferred_pct", 40)),
        "confirmation": float(w.get("confirmation_pct", 30)),
    }
    total = sum(weights.values())
    if total <= 0:
        return []
    allowed = reward_risk_by_tier or {}
    valid_tiers = [
        (tier, pct) for tier, pct in weights.items()
        if entry_tiers.get(tier) is not None and (
            not allowed or (allowed.get(tier) or {}).get("status") == speculative_data_quality.PASS
        )
    ]
    valid_total = sum(pct for _, pct in valid_tiers)
    if valid_total <= 0:
        return []
    return [
        {"tier": tier, "price": entry_tiers.get(tier),
         "pct": round(pct / valid_total * 100.0, 1),
         "amount_usd": round(final_amount * pct / valid_total, 2)}
        for tier, pct in valid_tiers
    ]


def _idea_entry_quality(feats: dict[str, Any], si_tier: str | None, ar_tier: str | None,
                        rel_strength_tier: str | None, rsi: float | None,
                        volume_tier: str | None, cfg,
                        intraday_context: dict[str, Any] | None = None) -> dict[str, float]:
    """Idea Quality vs Entry Quality (v3.0) — separates 'is this a good
    asset' (thesis strength: smart-money/catalyst/momentum signals, price-
    independent) from 'is now a good moment to buy it' (how extended price
    already is). Rule-based weighted heuristic, same spirit as
    speculative_score's own configured weights in strategy.yaml — every
    input here is already computed elsewhere in _make_speculative_signal,
    this just recombines it along a different axis. Not a new data source.

    Deliberately does NOT penalize already_pumped_too_much/poor_liquidity/
    RSI>=already_pumped_rsi (80 by default). Already-pumped remains a hard
    veto upstream; average dollar volume is informational only for the small
    manual sleeve, so neither feature belongs in entry-quality scoring.

    `intraday_context` (Batch 18): a real penalty on entry_quality_score
    (not just idea_quality, which stays price/timing-independent by
    design) when 1H/4H/15m/5m conflict with the daily trend — "is now a
    good moment" genuinely gets worse when the immediate tape disagrees
    with the bigger picture, even if the underlying asset thesis (idea)
    hasn't changed at all."""
    w = cfg.speculative_cfg.get("entry_optimization", {}).get("idea_entry_quality", {})

    idea = float(w.get("idea_base", 50.0))
    if feats.get("whale_activity"):
        idea += float(w.get("whale_activity_pts", 15))
    if feats.get("insider_buying"):
        idea += float(w.get("insider_buying_pts", 10))
    if feats.get("narrative_acceleration"):
        idea += float(w.get("narrative_pts", 10))
    if feats.get("event_catalyst") or feats.get("oil_supply_catalyst_confirmed"):
        idea += float(w.get("catalyst_pts", 15))
    if si_tier == "High":
        idea += float(w.get("short_interest_high_pts", 5))
    if ar_tier == "Upgrade momentum":
        idea += float(w.get("analyst_upgrade_pts", 10))
    if rel_strength_tier == "Leading":
        idea += float(w.get("relative_strength_leading_pts", 10))
    idea = max(0.0, min(100.0, idea))

    entry = float(w.get("entry_base", 100.0))
    rsi_overbought = float(w.get("rsi_overbought", 75))
    if rsi is not None and rsi >= rsi_overbought:
        entry -= float(w.get("rsi_overbought_penalty", 20))
    if volume_tier == "Extreme":
        entry -= float(w.get("volume_extreme_penalty", 10))
    elif volume_tier == "Low":
        # A technical breakout without normal participation is a valid idea
        # to monitor, not a perfect immediate entry. This was the missing
        # distinction behind the BX-style 100/100 entry-quality result.
        entry -= float(w.get("low_volume_penalty", 30))
    if intraday_context and intraday_context.get("intraday_conflict"):
        entry -= float(w.get("intraday_conflict_penalty", 15))
    entry = max(0.0, min(100.0, entry))

    return {"idea_quality_score": round(idea, 1), "entry_quality_score": round(entry, 1)}


def _confidence_breakdown(feats: dict[str, Any], ar_tier: str | None,
                          rel_strength_tier: str | None, catalyst_summary: str | None,
                          risk_officer_verdict: str | None,
                          entry_quality_score: float | None, cfg) -> dict[str, float]:
    """Decision Confidence Breakdown (v3.0) — how much is actually KNOWN
    along 5 independent axes, instead of one blended confidence number.
    Distinct from _idea_entry_quality (which scores 'how good the
    opportunity is'): this scores 'how many independent confirmations
    exist behind it'. The entry axis reuses entry_quality_score directly
    rather than re-deriving the same concept a second way."""
    w = cfg.speculative_cfg.get("entry_optimization", {}).get("confidence_breakdown", {})
    base = float(w.get("base", 50.0))

    technical = base
    if feats.get("breakout_setup"):
        technical += float(w.get("breakout_confirmed_pts", 25))
    if rel_strength_tier == "Leading":
        technical += float(w.get("relative_strength_pts", 15))
    if feats.get("unusual_volume"):
        technical += float(w.get("unusual_volume_pts", 10))
    technical = max(0.0, min(100.0, technical))

    fundamental = base
    if feats.get("whale_activity"):
        fundamental += float(w.get("whale_pts", 20))
    if feats.get("insider_buying"):
        fundamental += float(w.get("insider_pts", 15))
    if ar_tier == "Upgrade momentum":
        fundamental += float(w.get("analyst_pts", 15))
    fundamental = max(0.0, min(100.0, fundamental))

    catalyst = base
    if feats.get("event_catalyst") or feats.get("oil_supply_catalyst_confirmed"):
        catalyst += float(w.get("confirmed_catalyst_pts", 35))
    elif catalyst_summary:
        catalyst += float(w.get("known_event_pts", 15))
    catalyst = max(0.0, min(100.0, catalyst))

    risk = float(w.get("risk_base", 100.0))
    if risk_officer_verdict == "reduce":
        risk -= float(w.get("risk_officer_reduce_penalty", 30))
    if feats.get("no_exit_plan"):
        risk -= float(w.get("no_exit_plan_penalty", 20))
    risk = max(0.0, min(100.0, risk))

    return {
        "technical": round(technical, 1), "fundamental": round(fundamental, 1),
        "catalyst": round(catalyst, 1), "risk": round(risk, 1),
        "entry": round(entry_quality_score, 1) if entry_quality_score is not None else base,
    }


def _total_score(idea_quality_score: float, entry_quality_score: float,
                 confidence_breakdown: dict[str, float], entry_price: float | None,
                 stop_price: float | None, tp1_price: float | None,
                 market_regime: str | None, cfg, *, direction: str = "long") -> dict[str, Any]:
    """Signal Quality Score Upgrade (v3.0) — TOTAL SCORE as a weighted
    blend of 5 dimensions (Idea/Entry/Catalyst/Risk-Reward/Market), shown
    ALONGSIDE the existing speculative_score rather than replacing it (see
    TradeSignal.total_score's docstring for why). Reuses idea_quality_score/
    entry_quality_score/confidence_breakdown['catalyst'] directly — no
    second formula for concepts that already exist."""
    w = cfg.speculative_cfg.get("entry_optimization", {}).get("total_score", {})
    idea_w = float(w.get("idea_weight_pct", 30))
    entry_w = float(w.get("entry_weight_pct", 25))
    catalyst_w = float(w.get("catalyst_weight_pct", 20))
    rr_w = float(w.get("risk_reward_weight_pct", 15))
    market_w = float(w.get("market_weight_pct", 10))
    catalyst_score = float(confidence_breakdown.get("catalyst", 50.0))

    rr_score = 50.0
    if entry_price and entry_price > 0 and stop_price and tp1_price:
        is_short = str(direction).lower() == "short"
        risk_pct = ((stop_price - entry_price) if is_short else
                    (entry_price - stop_price)) / entry_price * 100.0
        reward_pct = ((entry_price - tp1_price) if is_short else
                      (tp1_price - entry_price)) / entry_price * 100.0
        if risk_pct > 0:
            rr_ratio = reward_pct / risk_pct
            rr_score = max(0.0, min(100.0, rr_ratio * float(w.get("rr_ratio_scale", 33.3))))

    unfavorable = set(w.get("unfavorable_regimes", ["Bear", "High-vol"]))
    if market_regime is None:
        market_score = float(w.get("unknown_regime_score", 50.0))
    elif market_regime in unfavorable:
        market_score = float(w.get("unfavorable_regime_score", 30.0))
    else:
        market_score = float(w.get("favorable_regime_score", 80.0))

    weights_sum = idea_w + entry_w + catalyst_w + rr_w + market_w
    total = (
        (idea_quality_score * idea_w + entry_quality_score * entry_w +
         catalyst_score * catalyst_w + rr_score * rr_w + market_score * market_w)
        / weights_sum if weights_sum > 0 else 0.0
    )
    return {
        "total": round(total, 1),
        "idea_quality": round(idea_quality_score, 1),
        "entry_quality": round(entry_quality_score, 1),
        "catalyst": round(catalyst_score, 1),
        "risk_reward": round(rr_score, 1),
        "market": round(market_score, 1),
    }


def _reward_risk_ratio(entry_price: float | None, stop_price: float | None,
                       target_prices: list[float], *, direction: str = "long"
                       ) -> dict[str, Any] | None:
    """Plain reward:risk presentation — NOT a second scoring formula.
    Reuses the exact same entry/stop/target numbers _total_score's
    risk_reward axis already derives its 0-100 score from (see below);
    this just exposes the underlying ratio/pct values themselves for
    display, since a normalized score alone doesn't tell a reader "2.3:1".
    None when entry/stop/tp1 aren't all available — never fabricated."""
    if not entry_price or entry_price <= 0 or not stop_price or not target_prices:
        return None
    is_short = str(direction).lower() == "short"
    risk_per_share = ((stop_price - entry_price) if is_short else
                      (entry_price - stop_price))
    if risk_per_share <= 0:
        return None
    tp1 = target_prices[0]
    reward_per_share = (entry_price - tp1) if is_short else (tp1 - entry_price)
    return {
        "risk_per_share": round(risk_per_share, 4),
        "reward_per_share_tp1": round(reward_per_share, 4),
        "ratio_tp1": round(reward_per_share / risk_per_share, 2),
        "risk_pct": round(risk_per_share / entry_price * 100.0, 2),
        "reward_pct_tp1": round(reward_per_share / entry_price * 100.0, 2),
    }


def _technical_score(mtf_result: dict | None, structure: dict | None,
                     breakout: dict | None, volume_tier: str | None,
                     rsi: float | None, macd_result: dict | None,
                     stoch_rsi: float | None, entry_quality_score: float | None,
                     cfg) -> dict[str, Any] | None:
    """Module 16.8 Technical Score — 5 axes (Trend/Momentum/Volume/
    Structure/Entry), unweighted average by default (matches the spec's own
    worked example: 85+70+90+60+45 / 5 = 70). Entry reuses
    entry_quality_score directly, same 'no second formula for a concept
    that already exists' rule as _total_score's idea/entry axes. Any axis
    without enough data is excluded and the remaining weights renormalize
    — never fabricates a mid-point score for missing data."""
    w = cfg.speculative_cfg.get("entry_optimization", {}).get("technical_score", {})

    trend = None
    if mtf_result and mtf_result.get("daily"):
        daily = mtf_result["daily"]
        # Continuous, not just up/down/mixed: how far price sits above/below
        # its own long EMA, scaled so +/-10% maps to the 0-100 range. Falls
        # back to the flat direction read only if ema_long is degenerate.
        if daily.get("ema_long"):
            pct_from_baseline = (daily["price"] - daily["ema_long"]) / daily["ema_long"] * 100.0
            trend = _clamp(50.0 + pct_from_baseline * 5.0, 0.0, 100.0)
        else:
            trend = {"up": 100.0, "down": 0.0, "mixed": 50.0}.get(daily["direction"], 50.0)
        if mtf_result["alignment"] == "conflicting":
            trend = 50.0 + (trend - 50.0) * 0.3   # dampen toward neutral when timeframes disagree

    momentum_parts = []
    if rsi is not None:
        momentum_parts.append(float(rsi))
    if stoch_rsi is not None:
        momentum_parts.append(float(stoch_rsi))
    if macd_result is not None:
        momentum_parts.append(65.0 if macd_result["histogram"] > 0 else 35.0)
    momentum = sum(momentum_parts) / len(momentum_parts) if momentum_parts else None

    volume = {"Low": 25.0, "Normal": 50.0, "Elevated": 80.0, "Extreme": 100.0}.get(volume_tier or "")

    structure_score = None
    if structure:
        hi_label = structure["last_swing_high"]["label"]
        lo_label = structure["last_swing_low"]["label"]
        if hi_label == "HH" and lo_label == "HL":
            structure_score = 100.0
        elif hi_label == "LH" and lo_label == "LL":
            structure_score = 0.0
        else:
            structure_score = 50.0
        if breakout:
            bump = {"breakout": 10.0, "retest": 0.0, "false_breakout": -15.0}.get(breakout["event"], 0.0)
            structure_score = max(0.0, min(100.0, structure_score + bump))

    axes = {"trend": trend, "momentum": momentum, "volume": volume,
           "structure": structure_score, "entry": entry_quality_score}
    weights = {k: float(w.get(f"{k}_weight_pct", 20)) for k in axes}
    available = {k: v for k, v in axes.items() if v is not None}
    if not available:
        return None
    weight_sum = sum(weights[k] for k in available)
    total = sum(available[k] * weights[k] for k in available) / weight_sum if weight_sum > 0 else 0.0
    return {"total": round(total, 1), **{k: (round(v, 1) if v is not None else None) for k, v in axes.items()}}


def _intraday_context(ticker: str, daily_direction: str | None, cfg=None) -> dict[str, Any]:
    """Batch 17.6: sub-daily 1H/4H/15m/5m read + whether the MAJORITY of
    AVAILABLE timeframes move against the daily trend direction. False
    (not a conflict) whenever there's nothing to compare — no daily
    direction yet, or no intraday data available at all — never guessed.

    `cfg` (Batch 18.4): when given, enables the shared cache + rate limit
    (services/market_data_cache.py) at MARKET_DATA_CACHE_DIR — None (the
    default) preserves exact pre-Batch-18 behavior (always fresh)."""
    cache_dir = MARKET_DATA_CACHE_DIR if cfg is not None else None
    timeframes = intraday_timeframes.analyze_intraday(ticker, cfg=cfg, cache_dir=cache_dir)
    directions = [v["direction"] for tf, v in timeframes.items()
                 if tf != "_detail" and v != intraday_timeframes.UNAVAILABLE]
    conflict = False
    if daily_direction and directions:
        disagreeing = sum(1 for d in directions if d != daily_direction)
        conflict = disagreeing > len(directions) / 2.0
    return {"timeframes": timeframes, "conflict": conflict}


def _market_intraday_context(cfg, ticker: str) -> dict[str, Any]:
    """Batch 18 — the EARLY, setup/entry-relevant slice of the market data
    layer: OHLC fetch, daily trend direction, and the 1H/4H/15m/5m
    intraday read. Split out from _market_data_layer() (which still does
    the REST: structure/FVG/liquidity/order-blocks/technical-score/
    corporate-actions) specifically so setup_classifier/_entry_tiers/
    _idea_entry_quality can react to a real intraday conflict BEFORE those
    run, not just have it shown alongside afterward. Also returns
    ohlc/mtf_result so a later _market_data_layer(precomputed=...) call
    can reuse them instead of re-fetching/re-analyzing."""
    empty = {"ohlc": None, "mtf_result": None, "alignment": None,
            "intraday_timeframes": {}, "intraday_conflict": False}
    try:
        provider = prices_module.PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        ohlc = provider.get_ohlc_history(ticker)
    except Exception:
        ohlc = None
    if ohlc is None or len(ohlc) < 5:
        return empty
    mtf_result = multi_timeframe.analyze(ohlc)
    daily_direction = mtf_result["daily"]["direction"] if mtf_result and mtf_result.get("daily") else None
    intraday = _intraday_context(ticker, daily_direction, cfg=cfg)
    return {
        "ohlc": ohlc, "mtf_result": mtf_result,
        "alignment": mtf_result["alignment"] if mtf_result else None,
        "intraday_timeframes": intraday["timeframes"],
        "intraday_conflict": intraday["conflict"],
    }


def _market_data_layer(cfg, ticker: str, volume_tier: str | None,
                       entry_quality_score: float | None,
                       precomputed: dict[str, Any] | None = None) -> dict[str, Any]:
    """Module 16 (Advanced Market Data Layer) — fetches OHLC history and
    runs the Multi-Timeframe / Market Structure / FVG engines + Technical
    Score. get_ohlc_history() reuses the SAME price cache get_quote()
    already warmed for this ticker earlier in the run (see prices.py), so
    this is normally a cache hit, not a second network round-trip. Fails
    open to an all-None bundle — same convention as short_interest/
    analyst_revisions — when history isn't available (new/thin ticker).

    `precomputed` (Batch 18): pass _market_intraday_context()'s result to
    reuse its ohlc/mtf_result/intraday instead of re-fetching — used by
    _make_speculative_signal, which now needs the intraday read BEFORE
    this function runs (see module docstring above). Still works standalone
    with precomputed=None for any other caller/existing test."""
    empty = {"alignment": None, "structure_pattern": None, "structure_detail": None,
            "support_resistance": None, "breakout": None,
            "fvg": None, "technical_score": None, "indicators": None,
            "liquidity_zones": None, "order_blocks": [], "intraday_timeframes": {},
            "intraday_conflict": False, "corporate_action_flag": None, "mtf_detail": None}
    if precomputed is not None:
        ohlc = precomputed.get("ohlc")
        mtf_result = precomputed.get("mtf_result")
        intraday_timeframes_ = precomputed.get("intraday_timeframes", {})
        intraday_conflict = precomputed.get("intraday_conflict", False)
    else:
        try:
            provider = prices_module.PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
            ohlc = provider.get_ohlc_history(ticker)
        except Exception:
            ohlc = None
        mtf_result = multi_timeframe.analyze(ohlc) if ohlc is not None and len(ohlc) >= 5 else None
        daily_direction = mtf_result["daily"]["direction"] if mtf_result and mtf_result.get("daily") else None
        intraday = _intraday_context(ticker, daily_direction, cfg=cfg)
        intraday_timeframes_ = intraday["timeframes"]
        intraday_conflict = intraday["conflict"]
    if ohlc is None or len(ohlc) < 5:
        return empty

    struct = market_structure.structure_label(ohlc)
    sr_levels = market_structure.support_resistance(ohlc)
    breakout = market_structure.detect_breakout(ohlc, sr_levels) if sr_levels else None
    fvgs = liquidity_structure.detect_fvg(ohlc)
    nearest_unfilled = next((g for g in fvgs if g["filled_pct"] < 100.0), None)
    zones = liquidity_structure.liquidity_zones(ohlc)
    if not zones["equal_highs"] and not zones["equal_lows"]:
        zones = None
    order_blocks = liquidity_structure.detect_order_blocks(ohlc)

    close, high, low = ohlc["close"], ohlc["high"], ohlc["low"]
    # Computed ONCE here, reused both for _technical_score's existing
    # momentum axis below AND for the raw `indicators` bundle — no second
    # rsi()/macd()/stochastic_rsi() call for the same close series.
    rsi_val = technicals.rsi(close)
    macd_val = technicals.macd(close)
    stoch_rsi_val = technicals.stochastic_rsi(close)
    tech_score = _technical_score(
        mtf_result, struct, breakout, volume_tier, rsi_val,
        macd_val, stoch_rsi_val, entry_quality_score, cfg)
    indicators = {
        "rsi_14": rsi_val, "ema_20": technicals.ema(close, 20), "ema_50": technicals.ema(close, 50),
        "sma_20": technicals.sma(close, 20), "sma_50": technicals.sma(close, 50),
        "macd": macd_val, "bollinger_bands": technicals.bollinger_bands(close),
        "stochastic_rsi": stoch_rsi_val, "atr_14": technicals.atr(high, low, close),
        "adx_14": technicals.adx(high, low, close),
        "relative_volume": None,   # filled in by the caller from Quote.volume_ratio — not available from OHLC alone
    }

    structure_pattern = None
    if struct:
        structure_pattern = f"{struct['last_swing_high']['label']}+{struct['last_swing_low']['label']}"

    action_flag = corporate_actions.detect_discontinuity(ohlc)

    return {
        "alignment": mtf_result["alignment"] if mtf_result else None,
        "structure_pattern": structure_pattern,
        "structure_detail": struct,
        "support_resistance": sr_levels or None,
        "breakout": breakout,
        "fvg": nearest_unfilled,
        "technical_score": tech_score,
        "indicators": indicators,
        "liquidity_zones": zones,
        "order_blocks": order_blocks,
        "intraday_timeframes": intraday_timeframes_,
        "intraday_conflict": intraday_conflict,
        "corporate_action_flag": action_flag,
        "mtf_detail": mtf_result.get("detail") if mtf_result else None,
    }


def _intraday_chase_risk(entry_tiers: dict[str, float] | None, price: float | None,
                         intraday_conflict: bool) -> str:
    """Batch 18 — rule-based (no LLM) chase-risk read: how extended is the
    CURRENT price relative to the entry ladder, right now. Deliberately
    separate from the LLM-sourced chase_risk in speculative_catalyst_
    validator's structured output (services/agent_schemas.py) — that one
    reasons qualitatively over the whole thesis and only runs for
    candidates that reach the full agent pipeline; this one is always
    available (including for a one-off manual-chat lookup that never
    triggers the LLM agents) and is purely price-ladder arithmetic."""
    if not entry_tiers or not price:
        return "unknown"
    confirmation = entry_tiers.get("confirmation")
    preferred = entry_tiers.get("preferred")
    if confirmation and price > confirmation:
        base = "high"
    elif preferred and price > preferred:
        base = "medium"
    else:
        base = "low"
    if intraday_conflict and base != "high":
        base = "medium" if base == "low" else "high"
    return base


def _data_quality_blocks_entry(sig: "TradeSignal") -> bool:
    """Batch 17: stale or conflicting price data must never green-light an
    immediate ('buy now' / 'buy breakout') entry — see live_quote.py.
    Advisory data (missing entirely, freshness never checked) does NOT
    block — only a POSITIVE stale/conflict finding does."""
    return sig.data_freshness == "STALE" or sig.data_conflict is not None


def _final_decision(sig: "TradeSignal") -> str:
    """Collapses ai_verdict + risk_officer_verdict + data quality + chase
    risk into one APPROVE/REDUCE SIZE/WAIT/REJECT line. Priority: reject
    beats stale/conflicting data beats a high rule-based chase risk beats
    reduce beats watch. Untrustworthy price data and "price already ran
    past the entry ladder right now" both outrank a mere sizing concern
    (REDUCE SIZE) — a hard AI reject is the only thing that outranks
    either. Batch 18: chase_risk here is the rule-based
    _intraday_chase_risk reading, not the LLM-sourced one in
    ai_review_details (that one factors into ai_verdict upstream already,
    via speculative_catalyst_validator's own veto rules)."""
    if sig.ai_verdict == "reject":
        return "REJECT"
    if sig.action == "data_blocked":
        return "WAIT"
    if _data_quality_blocks_entry(sig):
        return "WAIT"
    if sig.chase_risk == "high":
        return "WAIT"
    if sig.action in {"watch", "armed_watch"}:
        return "WAIT"
    if sig.risk_officer_verdict == "reduce":
        return "REDUCE SIZE"
    if sig.ai_verdict == "watch":
        return "WAIT"
    return "APPROVE"


def _position_size(cfg, max_capital: float, ceiling_amount: float, score: float,
                   feats: dict[str, Any], stop_loss_pct: float) -> tuple[float, str, float]:
    """Risk-based sizing: risk_amount (a % of the independent speculative
    pool) / stop distance = position size. Can only SHRINK the trade below
    the existing ceiling_amount (flat/ticker/capital/monthly caps computed
    by the caller) — never grow past it, so every pre-existing safety
    invariant is preserved unchanged.

    On a small pool with a wide (volatile) stop, the pure risk% number can
    round below min_trade_usd — the caller already guarantees ceiling_amount
    itself is >= min_trade_usd (see build_speculative_signals's ticker_amount
    gate), so floor the risk-based number up to min_trade_usd rather than
    silently dropping every Conservative/Normal-tier candidate. High
    conviction still comes out meaningfully larger whenever the pool/stop
    allow it; tiers only compress together at this floor, they never invert."""
    ps_cfg = cfg.speculative_cfg.get("position_sizing", {})
    conservative_pct = float(ps_cfg.get("conservative_risk_pct", 0.25))
    normal_pct = float(ps_cfg.get("normal_risk_pct", 0.5))
    high_pct = float(ps_cfg.get("high_conviction_risk_pct", 1.0))
    high_min_score = float(ps_cfg.get("high_conviction_min_score", 92))
    conservative_max_score = float(ps_cfg.get("conservative_max_score", 85))

    confirming_feats = sum(1 for key in (
        "breakout_setup", "event_catalyst", "event_momentum",
        "narrative_acceleration", "whale_activity", "insider_buying",
    ) if feats.get(key))

    if score >= high_min_score and confirming_feats >= 2:
        tier, risk_pct = "High conviction", high_pct
    elif score <= conservative_max_score:
        tier, risk_pct = "Conservative", conservative_pct
    else:
        tier, risk_pct = "Normal", normal_pct

    stop_distance_pct = abs(stop_loss_pct) / 100.0
    if stop_distance_pct <= 0:
        return round(ceiling_amount, 2), tier, risk_pct
    risk_amount = max_capital * risk_pct / 100.0
    risk_based_size = risk_amount / stop_distance_pct
    min_trade = float(cfg.trade_signals_cfg.get("min_trade_usd", 10))
    floored_size = max(risk_based_size, min_trade)
    return round(min(ceiling_amount, floored_size), 2), tier, risk_pct


def _finish_spec_check(conn, result: dict[str, Any], start: float) -> dict[str, Any]:
    """Batch 19 — shared tail for every spec_check() return path (ok and
    not-ok alike): stamps `latency_ms`, logs one line (ticker/ok/
    precision_allowed/reason/latency — so a slow or failing manual check is
    visible in logs even though the chat only sees the returned dict), and
    — fail-open, a DB error must never break the check the user is waiting
    on — persists a snapshot via db.save_spec_check_snapshot when `conn` is
    given. Returns `result` (mutated in place with `latency_ms`) so call
    sites can just `return _finish_spec_check(conn, result, start)`."""
    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    log.info("spec_check ticker=%s ok=%s precision_allowed=%s reason=%s latency_ms=%s",
             result.get("ticker"), result.get("ok"), result.get("precision_allowed"),
             result.get("precision_denied_reason") or result.get("error"), result["latency_ms"])
    if conn is not None:
        try:
            db.save_spec_check_snapshot(conn, result)
        except Exception:
            log.exception("failed to persist spec_check snapshot for %s", result.get("ticker"))
    return result


def spec_check(cfg, ticker: str, *, provider=None, conn=None) -> dict[str, Any]:
    """Batch 18 — ad-hoc live entry check for the manual research chat
    ("should I buy TICKER right now"). NOT the full speculative pipeline:
    no whale/13F/insider/narrative/news scan, no LLM agents — those need
    the full spec-scan run. This is just live price + freshness +
    intraday-aware entry timing, reusing the SAME setup_classifier/
    _entry_tiers/_idea_entry_quality/_intraday_chase_risk machinery the
    automated pipeline uses, so an ad-hoc answer here is consistent with
    what a real signal would show for the same ticker at the same moment.
    idea_quality_score here only ever reflects RSI/volume (the
    catalyst/whale/insider inputs default to False/unknown) — stated
    explicitly in the result via `idea_quality_caveat` so the chat never
    overclaims a full thesis it didn't actually check.

    `precision_allowed` (Batch 18.3 rule, enforced in CLAUDE.md, not just
    here): False whenever 1H or 15m intraday data is UNAVAILABLE, or live
    price data is STALE, or there's a Finnhub/yfinance DATA CONFLICT —
    the manual chat must give a conditional plan ("IF price holds above
    X..."), never a precise "buy at Y now", when this is False.
    `precision_denied_reason` (Batch 19) spells out WHICH condition(s)
    failed, so the chat can say why instead of just citing a bare flag.

    Batch 19: `conn` (optional) persists a snapshot of this call for later
    comparison against what price actually did (`recent_spec_check_snapshots`,
    `python -m app.main spec-check-history`). The whole body is wrapped in a
    catch-all — Finnhub down, yfinance timeout, or any unexpected failure in
    a downstream helper degrades to an honest `ok=False` result instead of
    raising into the caller, so the manual chat's contract ("go conditional
    / say DATA UNAVAILABLE, never fall back to memory") holds even when the
    failure isn't one of the specific cases already handled below."""
    start = time.perf_counter()
    ticker = ticker.upper()
    try:
        provider = provider or prices_module.PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        quote = provider.get_quote(ticker)
        if not getattr(quote, "ok", False):
            result = {"ticker": ticker, "ok": False,
                     "error": _get(quote, "quote_unavailable_reason") or "price quote unavailable"}
            return _finish_spec_check(conn, result, start)

        early_market = _market_intraday_context(cfg, ticker)
        price, rsi, ma20, ma50 = (_get(quote, "price"), _get(quote, "rsi"),
                                  _get(quote, "ma20"), _get(quote, "ma50"))
        feats = {
            "whale_activity": False, "insider_buying": False, "narrative_acceleration": False,
            "event_catalyst": False, "event_momentum": False, "oil_supply_catalyst_confirmed": False,
            "unusual_volume": bool(_get(quote, "volume_ratio") and _get(quote, "volume_ratio") >= 2.0),
            "breakout_setup": bool(price and ma20 and ma50 and price > ma20 > ma50),
        }
        setup = setup_classifier.classify(feats, quote, cfg, intraday_context=early_market)
        volume_info = setup_classifier.classify_volume(quote, cfg)
        quality = _idea_entry_quality(feats, None, None, None, rsi, volume_info["volume_tier"], cfg,
                                      intraday_context=early_market)
        entry_tiers = _entry_tiers(quote, cfg, intraday_context=early_market)
        live_ctx = live_quote.build_live_quote_context(cfg, ticker, price, cache_dir=MARKET_DATA_CACHE_DIR)
        chase_risk = _intraday_chase_risk(entry_tiers, price, early_market["intraday_conflict"])

        tf = early_market["intraday_timeframes"]
        reasons = []
        if live_ctx["freshness"] == "STALE":
            reasons.append("live price data is STALE")
        if live_ctx["conflict"] is not None:
            c = live_ctx["conflict"]
            reasons.append(f"DATA CONFLICT (Finnhub ${c['finnhub_price']} vs yfinance "
                          f"${c['yfinance_price']}, {c['divergence_pct']}% apart)")
        if tf.get("1h") in (None, intraday_timeframes.UNAVAILABLE):
            reasons.append("1H intraday data UNAVAILABLE")
        if tf.get("15m") in (None, intraday_timeframes.UNAVAILABLE):
            reasons.append("15m intraday data UNAVAILABLE")

        result = {
            "ticker": ticker, "ok": True, "price": price,
            "data_source": live_ctx["source"], "data_freshness": live_ctx["freshness"],
            "data_age_seconds": live_ctx["data_age_seconds"], "market_session": live_ctx["session"],
            "data_conflict": live_ctx["conflict"],
            "intraday_timeframes": tf, "intraday_conflict": early_market["intraday_conflict"],
            "multi_timeframe_alignment": early_market["alignment"],
            "setup_type": setup["setup_type"], "setup_rationale": setup["rationale"],
            "idea_quality_score": quality["idea_quality_score"],
            "entry_quality_score": quality["entry_quality_score"],
            "idea_quality_caveat": ("idea_quality_score reflects only RSI/volume here — whale/"
                                    "insider/catalyst/news context needs the full pipeline "
                                    "(spec-scan), not checked by spec_check"),
            "entry_tiers": entry_tiers, "chase_risk": chase_risk,
            "precision_allowed": not reasons,
            "precision_denied_reason": "; ".join(reasons) if reasons else None,
        }
        return _finish_spec_check(conn, result, start)
    except Exception as exc:
        result = {"ticker": ticker, "ok": False, "error": f"spec_check failed unexpectedly: {exc}"}
        return _finish_spec_check(conn, result, start)


def _blocked_speculative_signal(cfg, spec_cfg: dict[str, Any], max_capital: float,
                                score: float, ticker: str, market_ticker: str,
                                live_ctx: dict[str, Any],
                                execution_quality: dict[str, Any] | None,
                                reason: str) -> TradeSignal:
    preflight = speculative_data_quality.live_preflight(live_ctx)
    audit = {
        "scan_timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "quote_timestamp": live_ctx.get("timestamp"),
        "data_age_seconds": live_ctx.get("data_age_seconds"),
        "cache_hit": live_ctx.get("cache_hit"),
        "cache_created_at": live_ctx.get("cache_created_at"),
        "fallback_used": live_ctx.get("fallback_used", False),
        "preflight": preflight,
        "execution_quality": execution_quality,
        "gate_decisions": {
            "fresh_underlying": preflight.get("underlying_freshness") == "FRESH",
            "no_data_conflict": live_ctx.get("conflict") is None,
            "execution_quality": (
                execution_quality is None
                or execution_quality.get("activation_allowed", False)
            ),
            "precision_allowed": False,
            "watch_created": False,
            "activation_allowed": False,
        },
    }
    return TradeSignal(
        ticker=ticker, mode=SPECULATIVE, action="data_blocked", amount_usd=0.0,
        score=score, confidence=min(float(score), 30.0),
        horizon=str(spec_cfg.get("horizons", {}).get("swing", "2-7 days")),
        thesis=["historical_context: a rule candidate existed, but no current trade plan was built"],
        risks=[
            reason,
            "Data blocked — watch was not armed. Refresh inputs before recalculating levels.",
        ],
        urgency="Low",
        tradingview_url=tradingview_url(market_ticker),
        signal_status="DATA_BLOCKED", precision_allowed=False,
        data_source=live_ctx.get("source"),
        data_timestamp=live_ctx.get("timestamp"),
        data_age_seconds=live_ctx.get("data_age_seconds"),
        market_session=live_ctx.get("session"),
        data_freshness=live_ctx.get("freshness"),
        data_conflict=live_ctx.get("conflict"),
        execution_venue="mexc" if mexc_stock_futures.is_mexc_stock_future(ticker) else None,
        analysis_ticker=market_ticker if mexc_stock_futures.is_mexc_stock_future(ticker) else None,
        execution_quality=execution_quality,
        data_integrity_audit=audit,
    )


def _make_speculative_signal(cfg, spec_cfg: dict[str, Any], max_capital: float,
                             open_specs: list[Any], score: float, ticker: str,
                             feats: dict[str, Any], quote: Any,
                             amount: float,
                             benchmark_return_pct: float | None = None,
                             market_regime: str | None = None,
                             event_features: dict[str, Any] | None = None) -> TradeSignal:
    sector = (tokenized_assets.sector_for(cfg, ticker) or _get(quote, "sector")
              or cfg.sector_of(_get(quote, "underlying_ticker") or ticker))
    profile = speculative_risk.profile_for(cfg, ticker, sector, _get(quote, "beta"))
    market_ticker = (_get(quote, "underlying_ticker") or mexc_stock_futures.underlying_from_ticker(ticker)
                     if mexc_stock_futures.is_mexc_stock_future(ticker) else ticker)
    # Data integrity is checked before setup classification, precise levels,
    # RVOL, chase risk, or ARMED WATCH construction.
    live_quote_ctx = live_quote.build_live_quote_context(
        cfg, market_ticker, _get(quote, "price"), cache_dir=MARKET_DATA_CACHE_DIR,
        yfinance_as_of=_get(quote, "market_as_of") or _get(quote, "as_of"),
        yfinance_source=str(_get(quote, "source") or "yfinance"),
    )
    preflight = speculative_data_quality.live_preflight(live_quote_ctx)
    if not preflight["precision_allowed"]:
        return _blocked_speculative_signal(
            cfg, spec_cfg, max_capital, score, ticker, str(market_ticker).upper(),
            live_quote_ctx, None,
            f"underlying market data blocked precise analysis: {', '.join(preflight['reasons'])}",
        )
    execution_quality = None
    if mexc_stock_futures.is_mexc_stock_future(ticker):
        execution_quality = mexc_stock_futures.fetch_execution_quality(
            cfg, ticker, live_quote_ctx.get("live_price"), position_usd=amount,
            contract_size=_get(quote, "mexc_contract_size"),
        )
        if not execution_quality.get("activation_allowed", False):
            return _blocked_speculative_signal(
                cfg, spec_cfg, max_capital, score, ticker, str(market_ticker).upper(),
                live_quote_ctx, execution_quality,
                "MEXC execution quality blocked precise analysis: "
                + "; ".join(execution_quality.get("reasons") or ["unavailable"]),
            )
    # Batch 18: fetched BEFORE setup/entry so intraday conflict can
    # genuinely change setup_type/entry_quality_score/entry_tiers below,
    # not just get shown alongside them afterward. _market_data_layer()
    # reuses this via precomputed= instead of re-fetching.
    # MEXC provides execution availability only. Every technical timeframe,
    # live price, volume, and entry decision comes from the listed underlying.
    early_market = _market_intraday_context(cfg, market_ticker)
    correlated_context = correlated_underlying.assess(
        cfg, industry=_get(quote, "industry"),
        description=_get(quote, "business_description"),
    )
    event_features = event_features or {}
    shared_setup: dict[str, Any] = {}
    if _speculative_v2_cfg(cfg).get("enabled", True):
        sector_etf = sector_context.sector_etf_for(sector)
        frame_tickers = [str(market_ticker).upper(), "SPY"]
        if sector_etf and sector_etf not in frame_tickers:
            frame_tickers.append(sector_etf)
        frames = intraday_data.shared_5m_frames(
            cfg, frame_tickers,
            outputsize=int(cfg.intraday_data_cfg.get("twelve_data", {}).get(
                "outputsize", 500
            )),
        )
        material_event = bool(
            feats.get("event_catalyst")
            or event_features.get("material_event")
            or event_features.get("event_type") in _POSITIVE_EVENT_CATALYSTS
        )
        event_risk = str(event_features.get("event_risk") or "NONE").upper()
        event_context = {
                "material": material_event,
                "risk": event_risk,
                "type": event_features.get("event_type"),
                "timestamp": event_features.get("published_at") or event_features.get("as_of"),
            }
        requested_direction = str(event_features.get("direction") or "").lower()
        if requested_direction in {"bearish", "down"}:
            requested_direction = "short"
        elif requested_direction in {"bullish", "up"}:
            requested_direction = "long"
        directions = (
            [requested_direction]
            if requested_direction in {"long", "short"} else ["long", "short"]
        )
        setup_cfg = dict(_speculative_v2_cfg(cfg))
        if mexc_stock_futures.is_mexc_stock_future(ticker):
            # MEXC equity futures can trade while the listed US security is
            # closed. Underlying-session RVOL is useful context then, but it
            # must not erase an otherwise valid MEXC-native opportunity.
            setup_cfg["rvol_informational_only"] = True
        if len(directions) == 2:
            bilateral = intraday_setup.analyze_bilateral(
                frames.get(str(market_ticker).upper()),
                market_frame=frames.get("SPY"),
                sector_frame=frames.get(sector_etf) if sector_etf else None,
                daily_atr=_get(quote, "atr"), event=event_context,
                trend_context=early_market.get("intraday_timeframes"),
                cfg=setup_cfg,
            )
            shared_setup = dict(bilateral["selected"])
            shared_setup["direction_comparison"] = {
                direction: {
                    "setup_type": item.get("setup_type"), "status": item.get("status"),
                    "score": item.get("score"), "activation_ready": item.get("activation_ready"),
                    "reasons": list(item.get("reasons") or []),
                    "activation_blockers": list(item.get("activation_blockers") or []),
                }
                for direction, item in (bilateral.get("directions") or {}).items()
            }
        else:
            shared_setup = intraday_setup.analyze(
                frames.get(str(market_ticker).upper()),
                market_frame=frames.get("SPY"),
                sector_frame=frames.get(sector_etf) if sector_etf else None,
                daily_atr=_get(quote, "atr"), event=event_context,
                direction=directions[0], trend_context=early_market.get("intraday_timeframes"),
                cfg=setup_cfg,
            )
        shared_setup = _apply_technical_context(
            shared_setup, market_regime, cfg, correlated_context
        )
    # A blocked bundle (5m frames unavailable — Twelve Data credit/rate
    # limit exhausted, Yahoo fallback also empty, stale candles, etc.)
    # still reports lane=TECHNICAL_SPEC (its default) with score=0.0 and
    # empty components — that is a "no data" marker, not a genuine 0/100
    # read. Treating it as authoritative below would silently discard the
    # real idea/entry quality already computed from feats/quote (RSI,
    # volume, SI/AR tiers — none of which depend on 5m bars) and replace
    # it with a fabricated zero. Only trust the shared setup's own
    # idea/entry/total/chase numbers when it actually ran.
    technical_spec_has_data = (
        shared_setup.get("lane") == intraday_setup.TECHNICAL_SPEC
        and shared_setup.get("status") != "DATA_BLOCKED"
    )
    setup = setup_classifier.classify(feats, quote, cfg, intraday_context=early_market)
    if shared_setup.get("setup_type") not in {None, "NONE"}:
        setup["setup_type"] = str(shared_setup["setup_type"]).replace("_", " ").title()
        setup["rationale"] = "; ".join(shared_setup.get("reasons") or [])
    volume_info = setup_classifier.classify_volume(quote, cfg)
    shared_rvol = (shared_setup.get("rvol_tod") or {}) if shared_setup else {}
    if shared_rvol.get("status") == "AVAILABLE":
        volume_confirmation = speculative_data_quality.relative_volume(
            shared_rvol.get("value"), status="AVAILABLE",
            reason="time-of-day normalized cumulative 5m volume",
            inputs=shared_rvol,
        )
    elif shared_setup.get("lane") == intraday_setup.TECHNICAL_SPEC:
        volume_confirmation = speculative_data_quality.relative_volume(
            None, status="UNAVAILABLE",
            reason=shared_rvol.get("reason") or "TOD RVOL unavailable",
            inputs=shared_rvol,
        )
    elif event_features.get("relative_volume_status"):
        volume_confirmation = speculative_data_quality.relative_volume(
            event_features.get("relative_volume"),
            status=event_features.get("relative_volume_status"),
            reason=event_features.get("relative_volume_reason"),
            inputs=event_features.get("relative_volume_inputs"),
        )
    elif event_features.get("relative_volume") is not None:
        volume_confirmation = speculative_data_quality.relative_volume(
            event_features.get("relative_volume"), status="AVAILABLE",
            inputs={"source": event_features.get("source"), "as_of": event_features.get("as_of")},
        )
    elif _get(quote, "volume_ratio") is not None:
        volume_confirmation = speculative_data_quality.relative_volume(
            _get(quote, "volume_ratio"), status="AVAILABLE",
            reason="daily volume / 20-day average; session-aware RVOL is unavailable",
            inputs={
                "calculation": "daily_volume_over_20d_average",
                "calculation_type": "DAILY",
            },
        )
    else:
        volume_confirmation = speculative_data_quality.relative_volume(
            None, status="UNAVAILABLE", reason="fresh intraday volume missing",
        )
    rel_strength = relative_strength.classify(
        _get(quote, "return_20d_pct"), benchmark_return_pct, cfg)
    catalyst_summary = _catalyst_summary(quote)
    si_data = short_interest.fetch(market_ticker)
    si_tier = short_interest.classify(si_data.get("short_percent_of_float"), cfg)
    ar_data = analyst_revisions.fetch(market_ticker)
    ar_tier = analyst_revisions.classify(ar_data.get("buy_share_delta_pct"), cfg)
    quality = _idea_entry_quality(
        feats, si_tier, ar_tier, rel_strength["tier"] if rel_strength else None,
        _get(quote, "rsi"), volume_info["volume_tier"], cfg, intraday_context=early_market)
    market_data = _market_data_layer(
        cfg, ticker, volume_info["volume_tier"], quality["entry_quality_score"],
        precomputed=early_market)
    if market_data.get("indicators") is not None:
        market_data["indicators"]["relative_volume"] = volume_confirmation.get("relative_volume")
        market_data["indicators"]["relative_volume_status"] = volume_confirmation.get(
            "relative_volume_status"
        )
    entry_price = float(_get(quote, "price") or 0.0)
    construction = _construct_speculative_trade_plan(cfg, entry_price, profile, market_data)
    shared_trade = shared_setup.get("trade") or {}
    shared_direction = str(shared_setup.get("direction") or "long").lower()
    stop_price = _number(shared_trade.get("stop")) if shared_trade.get("valid") else None
    tp1_price = _number(shared_trade.get("tp1")) if shared_trade.get("valid") else None
    tp2_price = _number(shared_trade.get("tp2")) if shared_trade.get("valid") else None
    # shared_trade's stop/tp1/tp2 are only self-consistent relative to
    # intraday_setup.analyze()'s own 5m-frame close (see construct_trade in
    # services/intraday_setup.py) — not the separately-fetched live
    # entry_price used everywhere else below. When the two data sources
    # drift apart (a slightly stale frame vs. a fresher quote, or vice
    # versa), a geometrically self-consistent trade can still land on the
    # wrong side of the *current* price: a long stop above entry, or
    # targets straddling entry inconsistently. Re-validate direction-aware
    # geometry against entry_price before trusting it, the same way
    # _recent_signal_levels() already does for reused signals
    # (services/speculative_risk.py) — short setups are a supported,
    # intentional feature (see test_short_orb_has_directional_rs_and_
    # valid_inverse_trade_geometry) and keep their inverted stop>entry>
    # targets ordering.
    if stop_price is not None and tp1_price is not None and tp2_price is not None and entry_price > 0:
        structural_geometry_valid = (
            stop_price < entry_price < tp1_price < tp2_price if shared_direction != "short"
            else stop_price > entry_price > tp1_price > tp2_price
        )
    else:
        structural_geometry_valid = False
    if structural_geometry_valid:
        construction = {
            "source": "shared_intraday_setup_v2", "direct_entry_valid": True,
            "stop_price": round(stop_price, 4),
            "stop_pct": round((stop_price / entry_price - 1.0) * 100.0, 2),
            "stop_basis": "fresh setup-specific structural invalidation",
            "tp1_price": round(tp1_price, 4), "tp1_basis": "structural R multiple",
            "tp2_price": round(tp2_price, 4), "tp2_basis": "structural runner",
            "reward_risk_tp1": max(
                (float(row.get("rr") or 0.0) for row in shared_trade.get("tiers") or []),
                default=0.0,
            ),
            "atr_14": shared_setup.get("atr"), "warnings": [],
            "target_source": "STRUCTURE", "target_confidence": "HIGH",
        }
        if shared_setup.get("lane") == intraday_setup.TECHNICAL_SPEC:
            score = float(shared_setup.get("score") or score)
    elif (shared_direction == "short"
          and shared_setup.get("status") != "DATA_BLOCKED"
          and _speculative_v2_cfg(cfg).get("enabled", True)):
        return _blocked_speculative_signal(
            cfg, spec_cfg, max_capital, score, ticker, str(market_ticker).upper(),
            live_quote_ctx, execution_quality,
            "SHORT setup has no direction-consistent structural levels at the current price; "
            "recalculate before creating a priced watch",
        )
    elif _speculative_v2_cfg(cfg).get("enabled", True):
        construction["direct_entry_valid"] = False
        reason = (
            "shared intraday structural levels were inconsistent with the current price"
            if shared_trade.get("valid")
            else "shared intraday setup did not produce structural execution levels"
        )
        construction.setdefault("warnings", []).append(reason)
    construction_cfg = cfg.speculative_cfg.get("trade_construction", {})
    reference_atr = (
        _number(_get(quote, "atr"))
        or _number((market_data.get("indicators") or {}).get("atr_14"))
        or _number(shared_setup.get("atr"))
    )
    construction = _apply_speculative_volatility_contract(
        construction,
        entry_price=entry_price,
        direction=shared_direction,
        reference_atr=reference_atr,
        horizon_key=str(shared_setup.get("horizon") or "SHORT_SWING"),
        settings=construction_cfg,
    )
    levels = {
        "stop": construction["stop_price"], "tp1": construction["tp1_price"],
        "tp2": construction["tp2_price"], "stop_pct": construction["stop_pct"],
    }
    if shared_trade.get("valid"):
        entry_tiers = {
            str(row["name"]): float(row["entry"])
            for row in shared_trade.get("tiers") or []
            if row.get("status") == "PASS"
        }
    else:
        entry_tiers = _structure_entry_tiers(
            entry_price, _entry_tiers(quote, cfg, intraday_context=early_market), market_data, cfg)
    min_rr = float(cfg.speculative_cfg.get("trade_construction", {}).get(
        "min_rr_to_tp1", 1.2
    ))
    rr_by_tier = speculative_data_quality.reward_risk_by_tier(
        entry_tiers, levels["stop"], [levels["tp1"], levels["tp2"]], min_rr=min_rr,
        direction=str(shared_setup.get("direction") or "long"),
    )
    compatibility = speculative_data_quality.setup_regime(
        setup.get("setup_type"), market_regime, volume_confirmation,
    )
    quality["entry_quality_score"] = max(
        0.0, float(quality["entry_quality_score"])
        - float(compatibility["compatibility_penalty"])
    )
    final_amount, size_tier, risk_pct = _position_size(
        cfg, max_capital, amount, score, feats, levels["stop_pct"])
    chase = speculative_data_quality.chase_assessment(
        price=_get(quote, "price"), breakout_event=market_data.get("breakout"),
        atr=(market_data.get("indicators") or {}).get("atr_14"),
        ema20=(market_data.get("indicators") or {}).get("ema_20"),
        ema50=(market_data.get("indicators") or {}).get("ema_50"),
        volume=volume_confirmation,
        intraday_conflict=market_data["intraday_conflict"],
    )
    chase_risk = chase["chase_risk"]
    if technical_spec_has_data:
        chase_risk = (
            "high" if (shared_setup.get("penalties") or {}).get("chase")
            else "medium" if abs(float(shared_setup.get("atr_extension") or 0.0)) > 1.5
            else "low"
        )
        chase = {
            **chase,
            "source": "intraday_setup_v2",
            "direction": shared_setup.get("direction"),
            "atr_extension": shared_setup.get("atr_extension"),
        }
    risk_review = speculative_risk.risk_officer_review(
        open_specs, sector, final_amount, cfg, market_regime,
        intraday_conflict=market_data["intraday_conflict"])
    if risk_review["size_multiplier"] != 1.0:
        final_amount = round(final_amount * risk_review["size_multiplier"], 2)
    tranches = _position_tranches(final_amount, entry_tiers, cfg, rr_by_tier)
    conf_breakdown = _confidence_breakdown(
        feats, ar_tier, rel_strength["tier"] if rel_strength else None, catalyst_summary,
        risk_review["verdict"], quality["entry_quality_score"], cfg)
    caps = speculative_data_quality.apply_score_caps(
        quality["entry_quality_score"], conf_breakdown.get("risk"),
        preflight=preflight, volume=volume_confirmation, rr_rows=rr_by_tier,
        execution=execution_quality,
        momentum_breakout=(
            "momentum" in str(setup.get("setup_type") or "").lower()
            or "breakout" in str(setup.get("setup_type") or "").lower()
        ),
    )
    quality["entry_quality_score"] = caps["entry_quality_score"]
    conf_breakdown["entry"] = caps["entry_quality_score"]
    conf_breakdown["risk"] = caps["risk_score"]
    if technical_spec_has_data:
        # Technical Spec has no fundamental/catalyst alpha weight. News may
        # only reroute or block it before this point.
        quality["idea_quality_score"] = round(float(shared_setup.get("score") or 0.0), 1)
        entry_component = float((shared_setup.get("components") or {}).get(
            "entry_quality", 0.0
        ))
        quality["entry_quality_score"] = round(min(entry_component / 15.0 * 100.0, 100.0), 1)
        conf_breakdown.update({
            "technical": round(float(shared_setup.get("score") or 0.0), 1),
            "fundamental": 0.0, "catalyst": 0.0,
            "entry": quality["entry_quality_score"],
        })
    total_score = _total_score(
        quality["idea_quality_score"], quality["entry_quality_score"], conf_breakdown,
        _get(quote, "price"), levels["stop"], levels["tp1"], market_regime, cfg,
        direction=str(shared_setup.get("direction") or "long"),
    )
    if technical_spec_has_data:
        total_score = {
            "total": round(float(shared_setup.get("score") or 0.0), 1),
            "source": "technical_spec_v2", "components": shared_setup.get("components") or {},
            "penalties": shared_setup.get("penalties") or {},
        }
    thesis: list[str] = []
    if feats["breakout_setup"]:
        thesis.append("Breakout/momentum setup confirmed")
    if feats.get("event_momentum"):
        thesis.append("Intraday price/relative-volume event cleared the deterministic trigger gate")
    if feats.get("event_catalyst"):
        thesis.append("High-priority news event cleared the deterministic trigger gate")
    if mexc_stock_futures.is_mexc_stock_future(ticker):
        underlying = str(_get(quote, "underlying_ticker")
                         or mexc_stock_futures.underlying_from_ticker(ticker))
        thesis.append(
            f"MEXC contract availability confirmed for {underlying}; analysis uses external underlying data"
        )
    if feats.get("oil_supply_catalyst_confirmed"):
        thesis.append("Recent oil-supply disruption was confirmed by WTI/Brent trend and WTI volume")
    if feats["narrative_acceleration"]:
        thesis.append("Narrative acceleration detected")
    if feats["unusual_volume"]:
        thesis.append("Volume above normal")
    if feats["whale_activity"] or feats["insider_buying"]:
        thesis.append("Ownership data present; treated as delayed confirmation, not a standalone catalyst")
    thesis.append(f"Uses the independent speculative pool (${max_capital:.0f} total cap)")
    thesis.append(f"Open speculative trades: {len(open_specs)}/{spec_cfg.get('max_open_spec_trades', 5)}")
    risks = [
        (f"Entry zone: around current price (${_get(quote, 'price'):.2f})"
         if _get(quote, "price") else "Entry: current price"),
        f"Stop: {levels['stop']:g} ({levels['stop_pct']:.1f}%; {construction['stop_basis']})",
        _dynamic_exit_plan_summary(construction, profile),
        "Invalidation: momentum fails or catalyst fades",
    ]
    risks.extend(f"Trade construction: {warning}" for warning in construction["warnings"])
    if cfg.speculative_market_instrument(ticker):
        risks.append(
            "Manual-only market reference: choose and execute your own oil instrument; no order is placed"
        )
    if mexc_stock_futures.is_mexc_stock_future(ticker):
        risks.append(
            "MEXC contract only: no order was placed; use the displayed contract and keep the stop plan"
        )
    if catalyst_summary:
        risks.append(catalyst_summary)
    if risk_review["reason"]:
        risks.append(f"Risk Officer: {risk_review['reason']}")
    chart_ticker = (_get(quote, "underlying_ticker")
                    if mexc_stock_futures.is_mexc_stock_future(ticker) else ticker)
    signal = TradeSignal(
        ticker=ticker, mode=SPECULATIVE, amount_usd=round(final_amount, 2),
        score=score, confidence=score,
        horizon=(
            str(_speculative_v2_cfg(cfg).get("horizons", {}).get(
                shared_setup.get("horizon"),
                "same session" if shared_setup.get("horizon") == "INTRADAY" else "1-7 days",
            ))
            if shared_setup.get("horizon") else
            _horizon_for_plan(feats, spec_cfg, construction, entry_price)
        ),
        thesis=thesis, risks=risks, sector=sector, urgency="Medium",
        tradingview_url=tradingview_url(str(chart_ticker or ticker)),
        entry_price=round(float(entry_price), 2) if entry_price else None,
        stop_price=round(float(levels["stop"]), 2),
        target_prices=[round(float(levels["tp1"]), 2), round(float(levels["tp2"]), 2)],
        setup_type=setup["setup_type"], entry_tiers=entry_tiers,
        position_size_tier=size_tier, risk_pct=risk_pct,
        volume_tier=volume_info["volume_tier"], liquidity_tier=volume_info["liquidity_tier"],
        relative_strength_tier=rel_strength["tier"] if rel_strength else None,
        relative_strength_excess_pct=rel_strength["excess_return_pct"] if rel_strength else None,
        catalyst_summary=catalyst_summary,
        short_interest_tier=si_tier,
        short_percent_of_float=si_data.get("short_percent_of_float"),
        analyst_momentum=ar_tier,
        risk_officer_verdict=risk_review["verdict"],
        risk_officer_reason=risk_review["reason"],
        ai_review_details={
            "trade_construction": construction,
            "spec_lane": shared_setup.get("lane") or intraday_setup.EVENT_SPEC,
            "intraday_setup_v2": shared_setup,
            "quote_reference": {
                "price": live_quote_ctx.get("live_price"),
                "timestamp": live_quote_ctx.get("timestamp"),
                "source": live_quote_ctx.get("source"),
                "freshness": live_quote_ctx.get("freshness"),
                "market_session": live_quote_ctx.get("session"),
                "data_age_seconds": live_quote_ctx.get("data_age_seconds"),
                "quote_type": "LIVE_SNAPSHOT",
            },
            "market_event": {
                key: event_features.get(key)
                for key in ("event_type", "change_pct", "relative_volume",
                            "relative_volume_status", "source", "as_of")
                if event_features.get(key) is not None
            },
        },
        idea_quality_score=quality["idea_quality_score"],
        entry_quality_score=quality["entry_quality_score"],
        position_tranches=tranches,
        market_regime=market_regime,
        confidence_breakdown=conf_breakdown,
        total_score=total_score["total"],
        total_score_breakdown=total_score,
        multi_timeframe_alignment=market_data["alignment"],
        market_structure_pattern=market_data["structure_pattern"],
        market_structure_detail=market_data.get("structure_detail"),
        support_resistance=market_data.get("support_resistance"),
        breakout_event=market_data["breakout"],
        fvg_nearest=market_data["fvg"],
        technical_score=market_data["technical_score"],
        indicators=market_data.get("indicators"),
        mtf_detail=market_data.get("mtf_detail"),
        liquidity_zones=market_data["liquidity_zones"],
        order_blocks=market_data["order_blocks"],
        intraday_timeframes=market_data["intraday_timeframes"],
        intraday_conflict=market_data["intraday_conflict"],
        corporate_action_flag=market_data["corporate_action_flag"],
        chase_risk=chase_risk,
        reward_risk=_reward_risk_ratio(
            round(float(entry_price), 2) if entry_price else None,
            round(float(levels["stop"]), 2),
            [round(float(levels["tp1"]), 2), round(float(levels["tp2"]), 2)],
            direction=str(shared_setup.get("direction") or "long")),
        data_source=live_quote_ctx["source"],
        data_timestamp=live_quote_ctx["timestamp"],
        data_age_seconds=live_quote_ctx["data_age_seconds"],
        market_session=live_quote_ctx["session"],
        data_freshness=live_quote_ctx["freshness"],
        data_conflict=live_quote_ctx["conflict"],
        execution_venue="mexc" if mexc_stock_futures.is_mexc_stock_future(ticker) else None,
        analysis_ticker=str(market_ticker).upper() if mexc_stock_futures.is_mexc_stock_future(ticker) else None,
        signal_status="READY",
        precision_allowed=True,
        volume_confirmation=volume_confirmation,
        reward_risk_by_tier=rr_by_tier,
        target_source=construction.get("target_source"),
        target_confidence=construction.get("target_confidence"),
        setup_regime_compatibility=compatibility["setup_regime_compatibility"],
        compatibility_penalty=compatibility["compatibility_penalty"],
        compatibility_reason=compatibility["compatibility_reason"],
        chase_inputs=chase,
        execution_quality=execution_quality,
        data_integrity_audit={
            "scan_timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "quote_timestamp": live_quote_ctx.get("timestamp"),
            "data_age_seconds": live_quote_ctx.get("data_age_seconds"),
            "cache_hit": live_quote_ctx.get("cache_hit"),
            "cache_created_at": live_quote_ctx.get("cache_created_at"),
            "fallback_used": live_quote_ctx.get("fallback_used", False),
            "rvol_inputs": volume_confirmation.get("inputs"),
            "reward_risk_by_tier": rr_by_tier,
            "chase_risk_inputs": chase,
            "setup_regime_compatibility": compatibility,
            "underlying_contract_basis": (
                execution_quality.get("basis_pct") if execution_quality else None
            ),
            "execution_quality": execution_quality,
            "score_caps": caps["caps"],
            "intraday_setup_v2": shared_setup,
            "input_status": {
                "short_interest": si_data.get("status", "UNAVAILABLE"),
                "analyst_momentum": ar_data.get("status", "UNAVAILABLE"),
                "institutional_ownership": (
                    "AVAILABLE" if feats.get("whale_activity") else "UNAVAILABLE"
                ),
                "liquidity": (
                    "AVAILABLE" if _get(quote, "avg_dollar_volume") is not None
                    else "UNAVAILABLE"
                ),
                "daily_volume": (
                    "AVAILABLE" if _get(quote, "volume_ratio") is not None
                    else "UNAVAILABLE"
                ),
                "funding": (
                    "NOT_APPLICABLE" if execution_quality is None
                    else ("AVAILABLE" if execution_quality.get("funding_rate") is not None
                          else "UNAVAILABLE")
                ),
                "open_interest": (
                    "NOT_APPLICABLE" if execution_quality is None
                    else ("AVAILABLE" if execution_quality.get("open_interest") is not None
                          else "UNAVAILABLE")
                ),
            },
            "gate_decisions": {
                "fresh_underlying": True,
                "no_data_conflict": True,
                "valid_setup_regime": (
                    compatibility["setup_regime_compatibility"] != "BLOCKED"
                ),
                "at_least_one_valid_rr_tier": any(
                    row.get("status") == speculative_data_quality.PASS
                    for row in rr_by_tier.values()
                ),
                "execution_quality": (
                    execution_quality is None
                    or execution_quality.get("activation_allowed", False)
                ),
            },
        },
    )
    signal = _apply_speculative_trade_policy(
        cfg, signal, feats, _number(_get(quote, "volume_ratio")))
    return apply_event_risk_and_entry_consistency(
        signal, _get(quote, "calendar_risk")
    )


def _finalize_spec_v2_signals(cfg, conn, audit: list[dict[str, Any]] | None,
                              signals: list[TradeSignal], *,
                              allow_mexc_offsession_candidates: bool = False) -> list[TradeSignal]:
    if (getattr(cfg, "mexc_stock_futures_cfg", {}) or {}).get(
        "analysis_source_policy", "external_underlying_only"
    ) == "external_underlying_only":
        allow_mexc_offsession_candidates = False
    if not _speculative_v2_cfg(cfg).get("enabled", True):
        return signals
    output: list[TradeSignal] = []
    for signal in signals:
        shared = signal.ai_review_details.get("intraday_setup_v2") or {}
        setup_type = shared.get("setup_type")
        if setup_type in {None, "NONE"} and shared.get("lane") != intraday_setup.EVENT_SPEC:
            reasons = list(shared.get("reasons") or [])
            if str(shared.get("status") or "").upper() == "DATA_BLOCKED":
                blocked_reason = "DATA_BLOCKED: " + "; ".join(
                    reasons or ["intraday technical data unavailable"]
                )
            else:
                blocked_reason = "no setup-specific intraday confirmation"
            # Outside regular equity hours an individual MEXC contract has a
            # separate, fresh 15m/1h confirmation source. An external setup
            # of ``NONE`` does not prove the contract has no setup: the
            # underlying exchange can be closed while MEXC still prints fresh
            # bars. Preserve the first-pass MEXC candidate for native
            # re-evaluation whether the external adapter reports ``NONE`` or
            # ``DATA_BLOCKED``. The caller must replace it with a valid MEXC
            # structural plan before it can become even a WARM watch.
            offsession_candidate = bool(
                allow_mexc_offsession_candidates
                and mexc_stock_futures.is_mexc_stock_future(signal.ticker)
            )
            for row in audit or []:
                if row.get("ticker") == signal.ticker and row.get("mode") == SPECULATIVE:
                    if offsession_candidate:
                        row["offsession_discovery_required"] = True
                        row["external_intraday_block_reason"] = blocked_reason
                    else:
                        row["selected"] = False
                        row["rejected_reason"] = blocked_reason
            if offsession_candidate:
                shared["offsession_discovery_required"] = True
                shared["external_intraday_block_reason"] = blocked_reason
                output.append(signal)
            continue
        try:
            fingerprint_payload = json.dumps({
                "ticker": signal.ticker, "timestamp": shared.get("last_timestamp"),
                "setup": setup_type, "status": shared.get("status"),
            }, sort_keys=True)
            fingerprint = hashlib.sha256(fingerprint_payload.encode("utf-8")).hexdigest()
            db.save_intraday_setup_state(conn, signal.ticker, shared, fingerprint)
        except Exception:
            log.exception("intraday setup persistence failed for %s", signal.ticker)
        output.append(signal)
    return output


def _make_mexc_offsession_provisional_signal(
        cfg, spec_cfg: dict[str, Any], max_capital: float, score: float,
        ticker: str, feats: dict[str, Any], quote: Any, amount: float,
        *, market_regime: str | None = None,
        event_features: dict[str, Any] | None = None) -> TradeSignal:
    """Preserve a MEXC candidate for venue-native 15m/1h discovery.

    When the underlying exchange is closed, a full-universe MEXC pass must
    not build a costly external 5m/1h bundle for every first-pass candidate
    before it is allowed to inspect the contract's own fresh bars.  This is
    deliberately a *non-precise*, non-activatable placeholder: the caller
    replaces its entry, stop, targets, freshness, and setup direction with
    fresh MEXC evidence before it can be routed even as a WARM watch.
    """
    event_features = event_features or {}
    requested_direction = str(event_features.get("direction") or "").lower()
    if requested_direction in {"bearish", "down"}:
        direction = "short"
    elif requested_direction in {"bullish", "up"}:
        direction = "long"
    else:
        # The deterministic first pass currently scores positive continuation
        # features.  A future bearish event supplies an explicit short above;
        # no guessed short thesis is created from missing intraday data.
        direction = "long"
    market_ticker = str(
        _get(quote, "underlying_ticker")
        or mexc_stock_futures.underlying_from_ticker(ticker)
        or ticker
    ).upper()
    sector = (
        tokenized_assets.sector_for(cfg, ticker)
        or _get(quote, "sector")
        or cfg.sector_of(market_ticker)
    )
    details = {
        "spec_lane": "MEXC_OFFSESSION_DISCOVERY",
        "intraday_setup_v2": {
            "status": "DEFERRED_NATIVE_MEXC",
            "lane": "MEXC_OFFSESSION_DISCOVERY",
            "direction": direction,
            "setup_type": None,
            "reasons": [
                "external intraday construction deferred to fresh MEXC 15m/1h discovery"
            ],
            "offsession_discovery_required": True,
        },
        "trade_construction": {
            "source": "mexc_offsession_pending",
            "direction": direction,
            "delivery": "warm_watch",
            "direct_entry_valid": False,
        },
        "decision_trace": {
            "mexc_offsession_provisional": True,
            "external_intraday_skipped": True,
        },
    }
    return TradeSignal(
        ticker=ticker,
        mode=SPECULATIVE,
        amount_usd=round(float(amount), 2),
        score=round(float(score), 1),
        confidence=round(min(float(score), 55.0), 1),
        horizon=str(spec_cfg.get("horizons", {}).get("swing", "2-7 days")),
        thesis=[
            "First-pass Momentum candidate; awaiting fresh MEXC-native structure",
            f"MEXC contract maps to underlying {market_ticker}",
            f"Uses the independent speculative pool (${max_capital:.0f} total cap)",
        ],
        risks=[
            "No entry, stop, or target exists until fresh MEXC 15m/1h validation completes",
            "Manual confirmation required; no order was placed",
        ],
        action="armed_watch",
        sector=sector,
        urgency="Watch",
        tradingview_url=tradingview_url(market_ticker),
        setup_type="MEXC Native Structure Pending",
        ai_review_details=details,
        entry_price=_number(_get(quote, "price")),
        market_regime=market_regime,
        data_source="mexc_native_pending",
        data_timestamp=None,
        data_age_seconds=None,
        market_session="MEXC_OFFSESSION",
        data_freshness="PENDING_NATIVE_RECHECK",
        execution_venue="mexc",
        analysis_ticker=market_ticker,
        signal_status="PENDING_NATIVE_MEXC",
        precision_allowed=False,
        activation_allowed=False,
        data_integrity_audit={
            "external_intraday_skipped": True,
            "required_next_step": "fresh_mexc_15m_1h_structure",
        },
    )


def build_speculative_signals(cfg, state, conn, quotes: dict[str, Any],
                              spec_universe: list[str],
                              whale_by_ticker: dict[str, list] | None = None,
                              insider_by_ticker: dict[str, list] | None = None,
                              narrative_by_ticker: dict[str, Any] | None = None,
                              tickers_with_thesis: set[str] | None = None,
                              macro_active: bool = False,
                              score_multiplier: float = 1.0,
                              audit: list[dict[str, Any]] | None = None,
                              event_features_by_ticker: dict[str, dict[str, Any]] | None = None,
                              max_candidates: int = 1,
                              benchmark_return_pct: float | None = None,
                              market_regime: str | None = None,
                              unbounded_candidates: bool = False,
                              require_configured_score_floor: bool = False,
                              allow_mexc_offsession_candidates: bool = False,
                              construction_deadline_at: float | None = None,
                              deep_priority_tickers: set[str] | None = None,
                              defer_unselected_reason: str | None = None) -> list[TradeSignal]:
    if (getattr(cfg, "mexc_stock_futures_cfg", {}) or {}).get(
        "analysis_source_policy", "external_underlying_only"
    ) == "external_underlying_only":
        allow_mexc_offsession_candidates = False
    ts_cfg = cfg.trade_signals_cfg
    spec_cfg = cfg.speculative_cfg
    min_score = float(ts_cfg.get("min_score_speculative", 80)) * score_multiplier
    thresholds = cfg.strategy.get("speculative_thresholds", {})
    whale_by_ticker = whale_by_ticker or {}
    insider_by_ticker = insider_by_ticker or {}
    narrative_by_ticker = narrative_by_ticker or {}
    tickers_with_thesis = tickers_with_thesis or set()
    event_features_by_ticker = event_features_by_ticker or {}
    deep_priority_tickers = {
        str(ticker).upper() for ticker in (deep_priority_tickers or set())
    }

    max_single_usd = float(spec_cfg.get("max_single_trade_usd", 50) or 50)
    open_specs = [p for p in state.positions if p.is_speculative and p.priced]
    spec_value = state.speculative_value
    book = state.long_term_book_value
    max_capital = float(spec_cfg.get("max_total_capital_usd", max_single_usd) or 0.0)
    capital_remaining = max(max_capital - spec_value, 0.0)
    monthly_cap = cfg.trade_budgets_cfg.get("speculative_monthly_usd")
    monthly_remaining = float("inf")
    if monthly_cap is not None:
        spent = db.buy_total_since(conn, SPECULATIVE, _month_start())
        monthly_remaining = max(float(monthly_cap) - spent, 0.0)
    proposed_amount = min(max_single_usd, capital_remaining, monthly_remaining)
    min_trade = float(ts_cfg.get("min_trade_usd", 10))
    if proposed_amount < min_trade:
        for ticker in spec_universe:
            _audit(audit, ticker=ticker, mode=SPECULATIVE, score=None, passed=False,
                   reason="independent speculative budget exhausted", macro_active=macro_active)
        return []

    ranked = []
    for ticker in spec_universe:
        if (tokenized_assets.is_configured_asset(cfg, ticker)
                and not tokenized_assets.signal_allowed(cfg, ticker)):
            _audit(audit, ticker=ticker, mode=SPECULATIVE, score=None, passed=False,
                   reason="tokenized asset is in dry-run; venue liquidity validation is not live",
                   macro_active=macro_active)
            continue
        q = quotes.get(ticker)
        if q is None or not getattr(q, "ok", False):
            _audit(audit, ticker=ticker, mode=SPECULATIVE, score=None, passed=False,
                   reason=(_get(q, "quote_unavailable_reason")
                           or "price/technical quote unavailable"),
                   macro_active=macro_active)
            continue
        calendar_block = _get(q, "calendar_block_reason")
        if calendar_block:
            _audit(audit, ticker=ticker, mode=SPECULATIVE, score=None, passed=False,
                   reason=f"binary event risk — {calendar_block}",
                   price=_get(q, "price"), rsi=_get(q, "rsi"),
                   drawdown=_get(q, "drawdown_pct"), macro_active=macro_active)
            continue
        freshness_block = _get(q, "freshness_block_reason")
        native_mexc_freshness_recheck = bool(
            freshness_block
            and allow_mexc_offsession_candidates
            and mexc_stock_futures.is_mexc_stock_future(ticker)
        )
        if freshness_block and not native_mexc_freshness_recheck:
            _audit(audit, ticker=ticker, mode=SPECULATIVE, score=None, passed=False,
                   reason=f"data freshness gate — {freshness_block}",
                   price=_get(q, "price"), rsi=_get(q, "rsi"),
                   drawdown=_get(q, "drawdown_pct"), macro_active=macro_active)
            continue
        ticker_cap = _ticker_trade_cap(cfg, ticker, SPECULATIVE)
        token_cap = tokenized_assets.risk_overrides(cfg, ticker).get("max_trade_usd")
        if token_cap is not None:
            ticker_cap = min(float(ticker_cap), float(token_cap)) if ticker_cap is not None else float(token_cap)
        ticker_amount = min(proposed_amount, ticker_cap) if ticker_cap is not None else proposed_amount
        if ticker_amount < min_trade:
            _audit(audit, ticker=ticker, mode=SPECULATIVE, score=None, passed=False,
                   reason="ticker-specific speculative cap is below the minimum trade",
                   price=_get(q, "price"), rsi=_get(q, "rsi"),
                   drawdown=_get(q, "drawdown_pct"), macro_active=macro_active)
            continue
        feats = speculative.build_speculative_features(
            q, ticker in whale_by_ticker, ticker in insider_by_ticker,
            ticker in narrative_by_ticker, ticker in tickers_with_thesis, thresholds)
        event_features = event_features_by_ticker.get(ticker, {})
        event_type = str(event_features.get("event_type") or "")
        feats["event_momentum"] = event_type == "speculative_momentum"
        feats["discovery_scout"] = bool(event_features.get("discovery_scout"))
        feats["event_catalyst"] = (
            event_type in _POSITIVE_EVENT_CATALYSTS
            or bool(event_features.get("scout_verified_catalyst"))
        )
        feats.update(_oil_supply_features(cfg, conn, ticker, q, quotes))
        # Event-monitor RVOL may corroborate the normal quote only when it is
        # an actual numeric observation. Missing/unavailable data never turns
        # into volume confirmation.
        event_rvol = _number(event_features.get("relative_volume"))
        event_rvol_status = str(event_features.get("relative_volume_status") or "").upper()
        if (event_rvol is not None and event_rvol_status != speculative_data_quality.UNAVAILABLE
                and event_rvol >= 2.0):
            feats["unusual_volume"] = True
        if (feats["already_pumped_too_much"]
                and not _speculative_v2_cfg(cfg).get("enabled", True)):
            _audit(audit, ticker=ticker, mode=SPECULATIVE, score=None, passed=False,
                   reason="already pumped too much", price=_get(q, "price"), rsi=_get(q, "rsi"),
                   drawdown=_get(q, "drawdown_pct"), macro_active=macro_active,
                   features={**feats, "volume_ratio": _get(q, "volume_ratio"),
                             "avg_dollar_volume": _get(q, "avg_dollar_volume"),
                             "beta": _get(q, "beta")})
            continue                                        # hard gate — never chase a blow-off top
        violations = speculative.check_add(
            book, len(open_specs), spec_value, ticker_amount,
            high_conviction=False, spec_cfg=spec_cfg)
        if violations:
            _audit(audit, ticker=ticker, mode=SPECULATIVE, score=None, passed=False,
                   reason="; ".join(str(v) for v in violations), price=_get(q, "price"),
                   rsi=_get(q, "rsi"), drawdown=_get(q, "drawdown_pct"),
                   macro_active=macro_active,
                   features={**feats, "volume_ratio": _get(q, "volume_ratio"),
                             "avg_dollar_volume": _get(q, "avg_dollar_volume"),
                             "beta": _get(q, "beta")})
            continue                                        # hard gate — would breach sleeve limits
        scout_bonus = float(cfg.agent_system_cfg.get("discovery_scout", {}).get(
            "speculative_shortlist_bonus_points", 10
        ))
        s = _spec_score(feats, discovery_bonus_points=scout_bonus)
        if _speculative_v2_cfg(cfg).get("enabled", True):
            s = max(s, _technical_first_pass_score(q))
        if s <= 0:
            _audit(audit, ticker=ticker, mode=SPECULATIVE, score=s, passed=True,
                   reason="no positive speculative setup features", price=_get(q, "price"),
                   rsi=_get(q, "rsi"), drawdown=_get(q, "drawdown_pct"),
                   macro_active=macro_active, features=dict(feats))
            continue
        feature_payload = {
            **feats, "price": _get(q, "price"), "rsi": _get(q, "rsi"),
            "ma20": _get(q, "ma20"), "ma50": _get(q, "ma50"),
            "ma200": _get(q, "ma200"), "volume_ratio": _get(q, "volume_ratio"),
            "avg_dollar_volume": _get(q, "avg_dollar_volume"), "beta": _get(q, "beta"),
            # An external daily/underlying quote can be stale while the MEXC
            # contract is printing.  This is never treated as fresh evidence:
            # it only allows a native 15m/1h recheck to decide whether a
            # conditional watch exists at all.
            "external_freshness_deferred_to_mexc": native_mexc_freshness_recheck,
            "external_freshness_block_reason": (
                freshness_block if native_mexc_freshness_recheck else None
            ),
        }
        feature_payload.update({
            key: value for key, value in event_features.items()
            if key not in {"event_type", "event_strength"} and value is not None
        })
        record = _audit(
            audit, ticker=ticker, mode=SPECULATIVE, score=s, passed=True,
            reason=(f"score {s:.1f} below threshold {min_score:.1f}"
                    if s < min_score else None),
            price=_get(q, "price"), rsi=_get(q, "rsi"),
            drawdown=_get(q, "drawdown_pct"), macro_active=macro_active,
            features=feature_payload,
        )
        ranked.append((s, ticker, feats, q, ticker_amount, record))
    if not ranked:
        return []
    ranked.sort(key=lambda x: -x[0])
    event_watch_floor = float(spec_cfg.get("trade_construction", {}).get(
        "event_watch_min_rule_score", min_score
    ))
    selection_floor = (
        min_score if require_configured_score_floor else
        float(_speculative_v2_cfg(cfg).get("first_pass_score_min", 25.0))
        if _speculative_v2_cfg(cfg).get("enabled", True) else min_score
    )
    eligible_ranked = [
        item for item in ranked
        if item[0] >= selection_floor or (
            item[2].get("event_momentum") and item[0] >= event_watch_floor
        )
    ]
    if deep_priority_tickers:
        # A deferred candidate is reviewed before a newly discovered peer on
        # the next run, but it must still clear today's deterministic floor.
        # Score order is preserved within both groups.
        eligible_ranked = sorted(
            eligible_ranked,
            key=lambda item: (str(item[1]).upper() not in deep_priority_tickers,
                              -float(item[0])),
        )
    deep_limit = (
        len(eligible_ranked)
        if unbounded_candidates else min(
            max(int(max_candidates), 1),
            max(int(_speculative_v2_cfg(cfg).get("deep_analysis_limit", max_candidates)), 1),
        )
    )
    selected_ranked = eligible_ranked[:deep_limit]
    if not selected_ranked:
        return []
    selected_records = {id(item[5]) for item in selected_ranked if item[5] is not None}
    eligible_records = {id(item[5]) for item in eligible_ranked if item[5] is not None}
    for _, _, _, _, _, record in selected_ranked:
        if record is not None:
            record["selected"] = True
            record["rejected_reason"] = None
    for _, _, _, _, _, record in ranked:
        if record is not None and id(record) in selected_records:
            continue
        if record is not None and not record.get("rejected_reason"):
            if defer_unselected_reason and id(record) in eligible_records:
                record["deferred"] = True
                record["rejected_reason"] = defer_unselected_reason
            else:
                record["rejected_reason"] = "lower-ranked speculative candidate"
    finalized = []
    for index, (score, ticker, feats, quote, amount, _) in enumerate(selected_ranked):
        if construction_deadline_at is not None and time.perf_counter() >= construction_deadline_at:
            for _, _, _, _, _, deferred_record in selected_ranked[index:]:
                if deferred_record is not None:
                    deferred_record["selected"] = False
                    deferred_record["deferred"] = True
                    deferred_record["rejected_reason"] = "deferred: construction deadline"
            break
        signal = (
            _make_mexc_offsession_provisional_signal(
                cfg, spec_cfg, max_capital, score, ticker, feats, quote, amount,
                market_regime=market_regime,
                event_features=event_features_by_ticker.get(ticker),
            )
            if allow_mexc_offsession_candidates
            and mexc_stock_futures.is_mexc_stock_future(ticker)
            else _make_speculative_signal(
                cfg, spec_cfg, max_capital, open_specs, score, ticker, feats, quote, amount,
                benchmark_return_pct, market_regime, event_features_by_ticker.get(ticker),
            )
        )
        finalized.append(signal)
    finalize_kwargs = (
        {"allow_mexc_offsession_candidates": True}
        if allow_mexc_offsession_candidates else {}
    )
    return _finalize_spec_v2_signals(cfg, conn, audit, finalized, **finalize_kwargs)


def build_speculative_signal(cfg, state, conn, quotes: dict[str, Any],
                             spec_universe: list[str],
                             whale_by_ticker: dict[str, list] | None = None,
                             insider_by_ticker: dict[str, list] | None = None,
                             narrative_by_ticker: dict[str, Any] | None = None,
                             tickers_with_thesis: set[str] | None = None,
                             macro_active: bool = False,
                             score_multiplier: float = 1.0,
                             audit: list[dict[str, Any]] | None = None,
                             event_features_by_ticker: dict[str, dict[str, Any]] | None = None,
                             benchmark_return_pct: float | None = None,
                             market_regime: str | None = None,
                             ) -> TradeSignal | None:
    signals = build_speculative_signals(
        cfg, state, conn, quotes, spec_universe, whale_by_ticker, insider_by_ticker,
        narrative_by_ticker, tickers_with_thesis, macro_active, score_multiplier,
        audit, event_features_by_ticker, 1, benchmark_return_pct, market_regime,
    )
    return signals[0] if signals else None


# --- top-level orchestration --------------------------------------------------
def _select_review_shortlist(cfg, signals: list[TradeSignal], *, lane_limit: int,
                             max_per_run: int) -> list[TradeSignal]:
    """Reserve bounded agent-review capacity for each active investment lane."""
    ordered = sorted(signals, key=lambda signal: -signal.score)
    if lane_limit <= 1 or max_per_run <= 0:
        return ordered[:max(max_per_run, 0)]
    raw_reservations = cfg.trade_signals_cfg.get(
        "review_candidate_reservations_by_mode", {}
    ) or {}
    selected: list[TradeSignal] = []
    selected_ids: set[int] = set()
    for mode in (CORE, OPPORTUNITY, SPECULATIVE):
        reservation = max(0, min(
            int(raw_reservations.get(mode, lane_limit) or 0), lane_limit
        ))
        if reservation <= 0:
            continue
        for signal in (item for item in ordered if item.mode == mode):
            if len(selected) >= max_per_run or reservation <= 0:
                break
            selected.append(signal)
            selected_ids.add(id(signal))
            reservation -= 1
    # Unused reservations are intentionally flexible: the strongest remaining
    # eligible candidates may use them, but never before every active lane got
    # its configured review chance.
    for signal in ordered:
        if len(selected) >= max_per_run:
            break
        if id(signal) in selected_ids:
            continue
        selected.append(signal)
        selected_ids.add(id(signal))
    return selected


def generate_signals(
    cfg, conn, report: dict, state, opportunities: list[dict],
    quotes: dict[str, Any], spec_universe: list[str] | None = None,
    whale_by_ticker: dict[str, list] | None = None,
    insider_by_ticker: dict[str, list] | None = None,
    narrative_by_ticker: dict[str, Any] | None = None,
    tickers_with_thesis: set[str] | None = None,
    score_multiplier: float = 1.0,
    audit: list[dict[str, Any]] | None = None,
    event_features_by_ticker: dict[str, dict[str, Any]] | None = None,
    max_candidates_per_lane: int = 1,
    speculative_score_multiplier: float | None = None,
) -> list[TradeSignal]:
    """Return a bounded, ranked rule-approved review shortlist.

    Direct callers keep the historical one-candidate default. Routine jobs
    request a larger shortlist so an AI ``watch`` on rank one does not suppress
    the whole lane. ``select_final_signals`` is still mandatory before storage.
    """
    from services import core_ig_qs, risk_manager

    macro_active = report.get("macro_kill_switch_active", False)
    guardrail_dict = report.get("correlation_guardrail", {})
    benchmark_return_pct = report.get("relative_strength_benchmark", {}).get("return_20d_pct")
    market_regime = report.get("market_regime", {}).get("regime")

    class _G:  # lightweight guardrail view — report already has it as a plain dict
        combined_weight = guardrail_dict.get("combined_weight", 0.0)
        max_combined = guardrail_dict.get("max_combined", 58.0)
        cluster = cfg.correlation_guardrail.get("ai_capex_cluster", [])

    sector_status = {sw["sector"]: sw["status"] for sw in report.get("sector_weights", [])}
    cluster = set(cfg.correlation_guardrail.get("ai_capex_cluster", []))

    signals: list[TradeSignal] = []

    lane_limit = max(int(max_candidates_per_lane), 1)
    core_candidates = (
        report.get("core_pacing_candidates", report.get("buy_candidates", []))
        if core_pacing.active(cfg) and core_pacing.rollout_stage(cfg) == "live"
        else report.get("buy_candidates", [])
    )
    core_candidates = [
        {**candidate, "market_regime": candidate.get("market_regime") or market_regime}
        for candidate in core_candidates
    ]
    if not core_ig_qs.enabled(cfg):
        signals.extend(build_core_signals(
            cfg, core_candidates, conn, macro_active, _G(),
            score_multiplier, audit, lane_limit,
        ))

    signals.extend(build_opportunity_signals(
        cfg, opportunities, conn, sector_status, macro_active, cluster,
        score_multiplier, audit, lane_limit, state,
        report.get("_opportunity_research_bundles") or {},
        narrative_by_ticker=narrative_by_ticker,
    ))

    signals.extend(build_speculative_signals(
        cfg, state, conn, quotes, spec_universe or [],
        whale_by_ticker, insider_by_ticker, narrative_by_ticker,
        tickers_with_thesis, macro_active,
        (score_multiplier if speculative_score_multiplier is None
         else speculative_score_multiplier),
        audit, event_features_by_ticker, lane_limit, benchmark_return_pct, market_regime,
    ))

    max_per_run = int(cfg.trade_signals_cfg.get(
        "max_review_candidates_per_run" if lane_limit > 1 else "max_signals_per_run",
        lane_limit * 3 if lane_limit > 1 else 3,
    ))
    # A global score-only cut used to let a busy speculative scan consume the
    # whole agent shortlist before CORE or Opportunity reached a reviewer. The
    # lanes still compete for surplus capacity, but each configured lane gets
    # a small reservation first. This is a research-fairness rule only; final
    # delivery/capital gates remain unchanged below and in select_final_signals.
    selected = _select_review_shortlist(
        cfg, signals, lane_limit=lane_limit, max_per_run=max_per_run
    )
    # One canonical, persisted policy for all lanes. Missing or failed risk
    # data is conservative; later layers can never restore the removed risk.
    try:
        from services import global_market_risk
        policy_snapshot = global_market_risk.latest_policy(conn, cfg)
        for signal in selected:
            global_market_risk.apply_signal_policy(signal, policy_snapshot)
            if signal.mode == OPPORTUNITY:
                apply_opportunity_capital_safety(
                    cfg, conn, signal,
                    bundle=(report.get("_opportunity_research_bundles") or {}).get(
                        signal.ticker.upper()
                    ),
                    state=state,
                )
            if signal.mode == CORE:
                core_portfolio_manager.reconcile_signal(
                    # This is only the pre-agent shortlist. A later agent or
                    # final lane cap can still remove the candidate, so it is
                    # not a user-facing CORE recommendation yet.
                    conn, signal, persist_recommendation=False
                )
    except Exception:
        log.exception("global market risk policy failed; applying unknown-risk envelope")
        from services import global_market_risk
        policy_snapshot = global_market_risk.unknown_policy(cfg)
        for signal in selected:
            global_market_risk.apply_signal_policy(signal, policy_snapshot)
            if signal.mode == OPPORTUNITY:
                apply_opportunity_capital_safety(
                    cfg, conn, signal,
                    bundle=(report.get("_opportunity_research_bundles") or {}).get(
                        signal.ticker.upper()
                    ),
                    state=state,
                )
    selected_keys = {(signal.ticker.upper(), signal.mode) for signal in selected}
    if audit is not None:
        for record in audit:
            if record.get("selected") and (record["ticker"], record["mode"]) not in selected_keys:
                record["selected"] = False
                record["rejected_reason"] = "max_signals_per_run cap"
    return selected


def _opportunity_watch_outbound_gate(cfg, signal: TradeSignal) -> tuple[bool, str | None]:
    """Keep weak research candidates internal instead of calling them signals."""
    if signal.mode != OPPORTUNITY:
        return True, None
    details = signal.ai_review_details or {}
    opportunity = details.get("opportunity_v2") or {}
    safety = details.get("capital_safety") or {}
    quality = _number(opportunity.get("opportunity_quality"))
    adjusted = _number(safety.get("confidence_adjusted_quality_score"))
    entry_quality = str(
        (details.get("opportunity_timing") or {}).get("entry_quality") or ""
    ).strip().lower()
    minimum_quality = float(cfg.trade_signals_cfg.get(
        "opportunity_watch_min_quality", 55.0
    ))
    minimum_adjusted = float(cfg.trade_signals_cfg.get(
        "opportunity_watch_min_confidence_adjusted_quality", 45.0
    ))
    blocked_entries = {
        str(value).strip().lower() for value in cfg.trade_signals_cfg.get(
            "opportunity_watch_blocked_entry_qualities", ["poor", "too_late"]
        )
    }
    if quality is None:
        return False, "opportunity quality unavailable"
    if quality < minimum_quality:
        return False, f"opportunity quality {quality:.1f} below watch floor {minimum_quality:.1f}"
    if adjusted is None:
        return False, "confidence-adjusted opportunity quality unavailable"
    if adjusted < minimum_adjusted:
        return False, (
            f"confidence-adjusted quality {adjusted:.1f} below watch floor "
            f"{minimum_adjusted:.1f}"
        )
    if entry_quality in blocked_entries:
        return False, f"entry quality {entry_quality} is not Telegram-worthy"
    return True, None


def select_final_signals(cfg, signals: list[TradeSignal]) -> list[TradeSignal]:
    """Keep one BUY and a bounded number of independent watches per lane.

    A watch is useful information rather than a rejected buy, so it has a
    separate small delivery allowance. This preserves the anti-spam BUY cap
    while avoiding the old behaviour where a good-but-early setup vanished.
    """
    selected: list[TradeSignal] = []
    seen_buy_modes: set[str] = set()
    watch_counts: dict[str, int] = {}
    max_per_run = max(int(cfg.trade_signals_cfg.get("max_signals_per_run", 3)), 0)
    for signal in sorted(signals, key=lambda item: -float(item.score)):
        if signal.action != "buy" or signal.mode in seen_buy_modes:
            continue
        selected.append(signal)
        seen_buy_modes.add(signal.mode)
        if len(seen_buy_modes) >= max_per_run:
            break
    max_watches = max(int(cfg.trade_signals_cfg.get("max_armed_watches_per_run", 3)), 0)
    per_mode = dict(cfg.trade_signals_cfg.get("max_watches_per_mode") or {})
    watch_selected = 0
    for signal in sorted(signals, key=lambda item: -float(item.score)):
        if signal.action not in {
                "armed_watch", "watch", "research_now", "research_required", "risk_review"
        }:
            continue
        eligible, reason = _opportunity_watch_outbound_gate(cfg, signal)
        if not eligible:
            signal.ai_review_details.setdefault("decision_trace", {})[
                "outbound_suppressed_reason"
            ] = reason
            continue
        lane_limit = max(int(per_mode.get(signal.mode, 1)), 0)
        if watch_counts.get(signal.mode, 0) >= lane_limit:
            continue
        selected.append(signal)
        watch_counts[signal.mode] = watch_counts.get(signal.mode, 0) + 1
        watch_selected += 1
        if watch_selected >= max_watches:
            break
    # DATA_BLOCKED is persisted in the audit trail and visible through
    # diagnostics, but never competes with an investable idea for Telegram.
    # A market-data outage should not create a stream of pseudo-signals.
    return selected


# --- Telegram rendering -------------------------------------------------------
def _render_core_portfolio_manager_v3_legacy(sig: TradeSignal, upgraded: bool = False) -> str:
    ctx = sig.core_portfolio_context
    decision = str(ctx.get("decision") or "WAIT")
    buy_today = float(ctx.get("executed_tranche_usd") or 0.0)
    queued = float(ctx.get("queued_tranche_usd") or 0.0)
    tier = int(ctx.get("sector_tier") or 4)
    stars = "★" * max(5 - tier + 1, 1) + "☆" * min(tier - 1, 4)
    role = str(ctx.get("asset_role") or "").replace("_", " ").title()
    headline = "CORE PORTFOLIO UPDATE" if upgraded else "CORE BUILD"
    lines = [
        f"💼 {headline}",
        f"{sig.ticker} · {role}",
        "━━━━━━━━━━━━━━",
        f"{ctx.get('sector_emoji', '📦')} {ctx.get('sector_label', sig.sector)}",
        f"Tier {tier}  {stars}",
        f"🎯 Strategic Need  {float(ctx.get('strategic_need_score') or 0):.0f}/100",
        f"⏰ Current Timing  {float(ctx.get('current_entry_timing_score') or 0):.0f}/100 · {float(ctx.get('timing_multiplier') or 0):.2f}×",
        f"💰 Buy Today  ${buy_today:,.2f}" if buy_today > 0 else "💰 Buy Today  $0 · WAIT",
        f"Queued  ${queued:,.2f}",
        "━━━━━━━━━━━━━━",
        "📊 Decision Quality",
        f"Idea {float(ctx.get('idea_quality_score') or 0):.0f} · Strategic {float(ctx.get('strategic_entry_quality_score') or 0):.0f}",
        f"Levels {float(ctx.get('level_quality_score') or 0):.0f} · Post-activation {float(ctx.get('post_activation_potential_score') or 0):.0f}",
        "📦 Portfolio",
        f"Position ${float(ctx.get('current_position_usd') or 0):,.0f} / Target ${float(ctx.get('target_position_usd') or 0):,.0f}",
        f"Completion {float(ctx.get('completion_pct') or 0):.0f}%",
        f"Sector {float(ctx.get('current_allocation_pct') or 0):.1f}% → {float(ctx.get('target_allocation_pct') or 0):.1f}% target",
    ]
    if buy_today > 0:
        lines.append(f"After recommendation ≈ {float(ctx.get('after_buy_allocation_pct') or 0):.1f}%")

    thesis = list(ctx.get("sector_thesis") or [])
    if thesis:
        lines += ["🌍 Why This Sector"] + [f"• {item}" for item in thesis[:3]]

    etf = ctx.get("etf_context") or {}
    if etf:
        holdings = ", ".join(str(item) for item in (etf.get("holdings") or [])[:3])
        exposures = ", ".join(str(item) for item in (etf.get("exposures") or [])[:3])
        lines += ["📊 ETF Reference"]
        if holdings:
            lines.append(f"Representative holdings: {holdings}")
        if exposures:
            lines.append(f"Exposure: {exposures}")
    profile = list(ctx.get("company_profile") or [])
    if profile:
        lines += ["🏢 Company"] + profile[:2]

    upgrade = ctx.get("conviction_upgrade")
    defaults = ", ".join(ctx.get("default_etfs") or [])
    if upgrade:
        if str(ctx.get("asset_role")) == core_strategy.CONVICTION_UPGRADE:
            conviction = f"{sig.ticker} may replace up to {float(ctx.get('conviction_replacement_max_pct') or 30):.0f}% of {defaults or 'the ETF'} exposure."
        else:
            conviction = f"Upgrade path: {upgrade}, only when it clearly beats {sig.ticker}."
        lines += ["🧩 Conviction Upgrade", conviction]

    div = ctx.get("diversification") or {}
    div_stars = "★" * int(div.get("stars") or 0) + "☆" * max(5 - int(div.get("stars") or 0), 0)
    lines += [
        "⚖ Diversification",
        f"{div.get('level', 'UNAVAILABLE')}  {div_stars}",
        str(div.get("reason") or "No assessment"),
        f"Cluster: {ctx.get('correlation_cluster') or 'UNAVAILABLE'} · {div.get('cluster_impact', 'Neutral')}",
    ]
    if sig.global_risk_regime:
        lines += [
            "🌍 Global Regime",
            f"{sig.global_risk_regime} · {sig.global_risk_multiplier:.2f}×",
            sig.global_policy_impact or "No downgrade",
        ]

    reason = "; ".join(str(item) for item in (ctx.get("decision_reasons") or [])[:3])
    lines += [
        "━━━━━━━━━━━━━━",
        f"Decision  {'BUY TODAY' if decision == 'BUY_TODAY' else 'WAIT'}",
        f"Reason  {reason}",
    ]
    if sig.ai_verdict and str(sig.ai_verdict).lower() not in {"send", "approve"}:
        lines.append(f"AI review: {str(sig.ai_verdict).upper()} · {sig.ai_reason or 'risk reduced'}")
    lines += [sig.tradingview_url, "Manual confirmation required. No auto-trading."]
    return "\n".join(lines)


def _render_core_portfolio_manager(sig: TradeSignal, upgraded: bool = False) -> str:
    """Phone-sized CORE advice; detail stays available through /core_detail."""
    ctx = sig.core_portfolio_context
    div = ctx.get("diversification") or {}
    metadata = ctx.get("etf_metadata") or {}
    holdings = metadata.get("top_holdings") or (ctx.get("etf_context") or {}).get("holdings") or []
    role = str(ctx.get("asset_role") or "UNAVAILABLE").replace("_", " ").title()
    decision = str(ctx.get("decision") or "WAIT").replace("_", " ")
    rsi = ctx.get("rsi")
    drawdown = ctx.get("drawdown_pct")
    timing_bits = [f"Current Timing {float(ctx.get('current_entry_timing_score') or 0):.0f}/100"]
    if rsi is not None:
        timing_bits.append(f"RSI {float(rsi):.0f}")
    if drawdown is not None:
        timing_bits.append(f"52w {float(drawdown):.1f}%")
    lines = [
        "💼 CORE PORTFOLIO UPDATE",
        f"{sig.ticker} · {ctx.get('sector_label', sig.sector)} · Tier {int(ctx.get('sector_tier') or 4)}",
        f"Role: {role}",
        "",
        "🎯 PORTFOLIO NEED",
        f"{float(ctx.get('current_allocation_pct') or 0):.1f}% now · {float(ctx.get('target_allocation_pct') or 0):.1f}% target · Strategic Need {float(ctx.get('strategic_need_score') or 0):.0f}/100",
        "⏰ " + " · ".join(timing_bits),
        "",
        "💰 EXECUTION",
        f"Base ${float(ctx.get('planned_tranche_usd') or 0):.2f} · Buy today ${float(ctx.get('executed_tranche_usd') or 0):.2f} · Queued ${float(ctx.get('queued_tranche_usd') or 0):.2f}",
        f"Global {ctx.get('global_regime') or 'UNKNOWN'} · {float(ctx.get('global_multiplier') or 1):.2f}x",
        "",
        "⚖️ DIVERSIFICATION",
        f"{div.get('level', 'UNAVAILABLE')} · {div.get('reason') or 'No assessment'}",
    ]
    if holdings:
        lines += ["📊 WHAT YOU BUY", "Reference holdings: " + " · ".join(map(str, holdings[:3]))]
    upgrade = ctx.get("conviction_upgrade")
    if upgrade:
        lines += ["🧩 CONVICTION UPGRADE", f"{upgrade} may receive up to {float(ctx.get('conviction_replacement_max_pct') or 30):.0f}% of future sector purchases."]
    reason = "; ".join(str(item) for item in (ctx.get("decision_reasons") or [])[:2])
    lines += ["", f"✅ DECISION · {decision}", reason, "Manual confirmation required. No trade was placed."]
    return "\n".join(lines)


def _render_core_portfolio_manager(sig: TradeSignal, upgraded: bool = False) -> str:
    """Capital-safety-first mobile render for CORE recommendations."""
    ctx = sig.core_portfolio_context or {}
    projected = ctx.get("projected_exposure") or {}
    div = ctx.get("diversification") or {}
    errors = list(ctx.get("consistency_errors") or [])
    decision = str(ctx.get("decision") or "WAIT").replace("_", " ")
    thesis = str(ctx.get("thesis_status") or "UNKNOWN")
    amount = float(ctx.get("executed_tranche_usd") or 0.0)
    blocked = amount <= 0 and (
        errors or thesis == "BROKEN" or str(ctx.get("decision")) in {
            "SAFETY_REVIEW", "THESIS_REVIEW", "REVIEW"
        }
    )
    if blocked:
        reason = (
            ctx.get("thesis_reason") if thesis == "BROKEN"
            else errors[0] if errors else "Critical safety input requires review"
        )
        return "\n".join([
            "🛑 CORE SAFETY BLOCK",
            f"Ticker: {sig.ticker}",
            f"Sector: {ctx.get('sector_label', sig.sector)}",
            f"Reason: {reason}",
            f"Thesis: {thesis}",
            "No additional capital recommended.",
            f"Decision: {decision}",
            "Manual review required. No trade was placed.",
        ])

    timing_bits = [f"{float(ctx.get('current_entry_timing_score') or 0):.0f}/100"]
    if ctx.get("rsi") is not None:
        timing_bits.append(f"RSI {float(ctx['rsi']):.0f}")
    confidence = (ctx.get("timing_confidence") or {}).get("level", "UNKNOWN")
    cluster_after = projected.get("cluster_weight_after_pct")
    metadata = ctx.get("etf_metadata") or {}
    holdings = metadata.get("top_holdings") or []
    tier_c = str(ctx.get("sector") or sig.sector) == "ai_productivity_tier_c"
    overlay = ctx.get("tier_c_research_overlay") or {}
    role_label = ctx.get("tier_c_role") or str(
        ctx.get("asset_role") or "UNAVAILABLE"
    ).replace("_", " ").title()
    lines = [
        "🧠 AI PRODUCTIVITY / TIER C" if tier_c else "💼 CORE PORTFOLIO UPDATE",
        f"{sig.ticker} · {ctx.get('sector_label', sig.sector)}",
        f"Role: {role_label}",
        "",
        "🎯 NEED",
        (f"Sector {float(ctx.get('current_allocation_pct') or 0):.1f}% → "
         f"{float(projected.get('sector_weight_after_pct') or 0):.1f}% projected "
         f"· Target {float(ctx.get('target_allocation_pct') or 0):.1f}%"),
        f"Strategic Need: {float(ctx.get('strategic_need_score') or 0):.0f}/100",
        "",
        "🧠 THESIS",
        thesis,
    ]
    if tier_c:
        lines.extend([
            "AI Cycle",
            (f"Productivity {float(overlay.get('ai_productivity') or 0):.0f}/100 · "
             f"AI-capex correlation {float(overlay.get('ai_capex_correlation') or 0):.0f}/100 · "
             f"Post-bubble resilience {float(overlay.get('post_bubble_resilience') or 0):.0f}/100"),
        ])
    lines.extend([
        "⏰ Current Timing",
        " · ".join(timing_bits) + f" · Confidence {confidence}",
        "",
        "⚖️ EXPOSURE",
        (f"Position → {float(projected.get('position_weight_after_pct') or 0):.1f}% "
         f"· Cluster → {float(cluster_after or 0):.1f}%"),
        f"Diversification: {div.get('level', 'UNAVAILABLE')}",
    ])
    if holdings:
        lines.extend(["📊 WHAT YOU BUY", "Reference holdings: " + " · ".join(
            str(value) for value in holdings[:3]
        )])
    lines.extend([
        "",
        "🌍 GLOBAL RISK",
        (f"{ctx.get('global_regime') or 'UNKNOWN'} · x"
         f"{float(ctx.get('global_multiplier') if ctx.get('global_multiplier') is not None else 0):.2f} "
         f"· Max ${float(ctx.get('deterministic_max_amount_usd') or 0):.2f}"),
        "",
        "💵 ACTION",
        (f"Buy today: ${amount:.2f} · "
         f"Queued: ${float(ctx.get('queued_tranche_usd') or 0):.2f}"),
        f"✅ DECISION · {decision}",
        "Manual confirmation required. No trade was placed.",
    ])
    return "\n".join(lines)


_TELEGRAM_MESSAGE_SOFT_LIMIT = 3900


def _compact_telegram_message(text: str, sig: TradeSignal) -> str:
    """Keep an advisory alert under Telegram's 4096-character hard limit.

    The renderer carries detailed diagnostics for attribution, but a delivery
    failure must never silently discard a valid trade or armed-watch alert.
    Preserve the decision and execution plan first; remove explanatory detail
    that remains available through the existing attribution command.
    """
    if len(text) <= _TELEGRAM_MESSAGE_SOFT_LIMIT:
        return text

    compacted: list[str] = []
    skip_section = False
    removed_detail = False
    for line in text.splitlines():
        if line.startswith("Structure confirmation ") or line.startswith(
            "Scenarios (qualitative LLM estimate"
        ):
            skip_section = True
            removed_detail = True
            continue
        if skip_section:
            if not line or not line.startswith("-"):
                skip_section = False
            else:
                continue
        if line.startswith("- Reason: ") and len(line) > 260:
            compacted.append("- Reason: detailed rationale is available in /attribution")
            removed_detail = True
            continue
        if len(line) > 360:
            compacted.append(line[:357].rsplit(" ", 1)[0] + "...")
            removed_detail = True
            continue
        compacted.append(line)

    marker = (
        f"Details compacted for Telegram. Full trace: /attribution {sig.ticker} {sig.mode}"
        if removed_detail else ""
    )
    if marker:
        for index, line in enumerate(compacted):
            if line == "TradingView:":
                compacted.insert(index, marker)
                compacted.insert(index + 1, "")
                break
        else:
            compacted.extend(["", marker])

    result = "\n".join(compacted)
    if len(result) <= _TELEGRAM_MESSAGE_SOFT_LIMIT:
        return result

    # A pathological provider/agent payload can still be very large. Keep the
    # opening decision block and closing chart/manual-confirmation block intact.
    lines = result.splitlines()
    tail_start = next((i for i, line in enumerate(lines) if line == "TradingView:"), len(lines))
    tail = "\n".join(lines[tail_start:]) if tail_start < len(lines) else ""
    suffix = ("\n...\n" + tail) if tail else "\n...\nManual confirmation required. No auto-trading."
    available = max(_TELEGRAM_MESSAGE_SOFT_LIMIT - len(suffix), 1)
    head = result[:available].rsplit("\n", 1)[0].rstrip()
    return head + suffix


def _render_opportunity_v2(sig: TradeSignal) -> str:
    review_details = sig.ai_review_details or {}
    details = review_details.get("opportunity_v2") or {}
    expectation = details.get("expectation_change") or {}
    business = details.get("business_change") or expectation.get("business_change") or {}
    components = expectation.get("components") or {}
    safety = (sig.ai_review_details or {}).get("capital_safety") or {}
    subtype = str(
        safety.get("display_subtype") or details.get("display_subtype")
        or details.get("subtype") or "OPPORTUNITY"
    ).upper()
    reasons = list(expectation.get("reasons") or [])
    business_reasons = [
        str(row.get("evidence") or row.get("class") or "").strip()
        for row in (business.get("triggers") or [])
        if str(row.get("direction") or "").upper() == "POSITIVE"
    ]
    why_now = list(dict.fromkeys([*business_reasons, *reasons]))
    structured_why = details.get("why_now") or {}
    valuation = (sig.ai_review_details or {}).get("valuation_context") or {}
    provenance = [row for row in details.get("provenance") or []
                  if str(row.get("source_document") or "").strip()][:2]
    analyst_actions = [row for row in expectation.get("analyst_actions") or []
                       if row.get("institution") and row.get("new_price_target") is not None][:1]
    classification = details.get("classification") or {}
    event_context = details.get("event_context") or {}
    decision_trace = review_details.get("decision_trace") or details.get("decision_trace") or {}
    timing_detail = details.get("entry_timing") or {}
    actionable_timing = safety.get("actionable_timing_score")
    if actionable_timing is None:
        actionable_timing = details.get("current_entry_timing")
    action_labels = {
        "buy": "MANUAL ENTRY REVIEW", "send": "MANUAL ENTRY REVIEW",
        "armed_watch": "ENTRY WATCH", "watch": "RESEARCH WATCH",
        "research_required": "RESEARCH REQUIRED",
    }
    status = action_labels.get(str(sig.action).lower(), str(sig.action).upper())
    positive = next((str(value).strip() for value in
                     (structured_why.get("positive") or why_now) if str(value).strip()),
                    "No current positive catalyst verified")
    negative = next((str(value).strip() for value in
                     (structured_why.get("negative") or sig.risks) if str(value).strip()),
                    "No material counterpoint provided")
    if len(positive) > 220:
        positive = positive[:217].rsplit(" ", 1)[0] + "..."
    if len(negative) > 180:
        negative = negative[:177].rsplit(" ", 1)[0] + "..."
    price_response = details.get("price_response") or {}
    current_price = (price_response.get("price") or timing_detail.get("reference_price")
                     or details.get("current_price"))
    quote_time = (price_response.get("price_timestamp") or timing_detail.get("price_timestamp")
                  or details.get("price_timestamp"))
    quote_source = (price_response.get("source") or timing_detail.get("price_source")
                    or details.get("price_source"))
    missing = list(safety.get("missing_requirements") or [])[:3]
    thesis = (details.get("validated_thesis") or sig.ai_reason
              or (sig.thesis[0] if sig.thesis else "Thesis under review"))
    thesis = str(thesis).strip()
    if len(thesis) > 240:
        thesis = thesis[:237].rsplit(" ", 1)[0] + "..."
    lines = [
        f"💡 OPPORTUNITY · {subtype}",
        f"{sig.ticker} · {sig.horizon} · {status}",
        f"Thesis: {thesis}",
        f"Opportunity Quality: {float(safety.get('confidence_adjusted_quality_score') or details.get('opportunity_quality') or sig.score):.0f}/100 · "
        f"confidence {safety.get('opportunity_quality_confidence') or safety.get('overall_opportunity_confidence') or 'unverified'}",
        f"Expectations {float(components.get('expectation_change') or 0):.0f}/100 · "
        f"fundamental inflection {float(components.get('fundamental_inflection') or 0):.0f}/100",
    ]
    if current_price is not None:
        quote_line = f"Reference quote: ${float(current_price):.2f}"
        if quote_source:
            quote_line += f" · {quote_source}"
        if quote_time:
            quote_line += f" · {quote_time}"
        lines.append(quote_line)
    if details.get("discovery_priority") is not None:
        lines.append(f"Discovery Priority: {float(details['discovery_priority']):.0f}/100")
    lines += [
        f"📍 Current Timing: {float(actionable_timing or 0):.0f}/100 · "
        f"{'ready for review' if timing_detail.get('is_actionable') else 'not actionable'}",
        f"🏷️ {classification.get('sector') or 'Sector unverified'} · "
        f"{classification.get('cluster') or 'cluster unverified'}",
        f"✅ Why now: {positive}",
        f"⚠️ Main risk: {negative}",
    ]
    if event_context.get("earnings_label"):
        lines.append(f"📅 {str(event_context['earnings_label'])[:160]}")
    agent_status = str(decision_trace.get("agent_pipeline_status") or "").upper()
    if agent_status and agent_status not in {"APPLIED", "ENRICHED"}:
        lines.append(f"Research chain: partial · {agent_status}")
    derating = details.get("rerating_diagnostics") or {}
    if derating.get("material_drawdown"):
        lines.append(f"📉 Derating: {str(derating.get('derating_cause') or 'under review')[:180]}")
    for action in analyst_actions:
        previous = action.get("previous_price_target")
        target = action.get("new_price_target")
        if previous is not None:
            lines.append(f"Analyst target · {str(action['institution'])[:60]}: {previous} → {target}")
        else:
            lines.append(f"Analyst target · {str(action['institution'])[:60]}: {target}")
        if not action.get("commentary"):
            lines.append("Reason from analyst: NOT AVAILABLE; why-now is system inference from company evidence.")
    if provenance:
        lines.append("SOURCES")
        for row in provenance:
            stamp = str(row.get("source_timestamp") or "")[:10]
            source = str(row.get("source_document") or "")[:180]
            lines.append(f"🔗 {row.get('source_type') or 'Source'}{f' · {stamp}' if stamp else ''}: "
                         f"{source}")
    if valuation.get("status") not in {None, "AVAILABLE", "PARTIAL"}:
        lines.append(f"Valuation: {valuation.get('status')}")
    if missing:
        lines.append("Open before capital: " + ", ".join(str(item) for item in missing))
    if structured_why.get("next_confirmation_or_invalidation"):
        lines.append(f"Next check: {str(structured_why['next_confirmation_or_invalidation'])[:180]}")
    lines += [
        f"Decision: {status} · ${float(sig.amount_usd or 0):.2f} proposed",
        f"Market risk: {sig.global_risk_regime or 'unavailable'} · {sig.global_risk_multiplier:.2f}x",
        "Manual confirmation required. No trade was placed.",
    ]
    return "\n".join(lines)


def _spec_origin_label(sig: TradeSignal) -> str:
    details = sig.ai_review_details or {}
    origin = str(
        details.get("spec_origin")
        or (details.get("armed_watch") or {}).get("origin")
        or "AUTO_SPEC"
    ).upper()
    return "MANUAL SPEC" if origin == "MANUAL_SPEC" else "AUTO SPEC"


def _render_speculative_v2(sig: TradeSignal) -> str:
    setup = (sig.ai_review_details or {}).get("intraday_setup_v2") or {}
    lane = str(setup.get("lane") or "EVENT_SPEC")
    event_check = (sig.ai_review_details or {}).get("event_check") or {}
    event_confirmed = (
        str(event_check.get("status") or "").upper() == "MATERIAL_EVENT_PRESENT"
        and bool(event_check.get("checked"))
        and bool(event_check.get("ticker_scoped"))
    )
    lane_label = (
        "TECHNICAL" if lane == intraday_setup.TECHNICAL_SPEC else
        "EVENT DRIVEN" if event_confirmed else "PRICE SCAN (CATALYST UNVERIFIED)"
    )
    relative = setup.get("relative_strength") or {}
    rvol = setup.get("rvol_tod") or {}
    vwap = setup.get("vwap") or {}
    trade = setup.get("trade") or {}
    tiers = trade.get("tiers") or []
    directional = setup.get("directional_evidence") or {}
    directional_reasons = list(directional.get("reasons") or setup.get("reasons") or [])
    counter_evidence = list(setup.get("counter_evidence") or [])
    blockers = list(setup.get("activation_blockers") or [])
    direction = str(setup.get("direction") or "long").upper()
    origin = _spec_origin_label(sig)
    is_entry_ready = sig.action in {"buy", "send"}
    is_live_armed_watch = sig.action == "armed_watch"
    headline = (
        f"🔥 {origin} ENTRY READY"
        if is_entry_ready else
        f"⚡ {origin} WATCH"
        if is_live_armed_watch else
        f"📝 {origin} RESEARCH QUEUE"
    )
    status = (
        "Entry condition: READY FOR MANUAL DECISION"
        if is_entry_ready else
        "Entry condition: NOT TRIGGERED — live Armed Watch is monitoring"
        if is_live_armed_watch else
        "Research only: no live Armed Watch or entry alert exists"
    )
    action_line = (
        f"Manual {direction} entry review"
        if is_entry_ready else
        "No action now; wait for ENTRY READY alert"
        if is_live_armed_watch else
        "No action; candidate is retained only for a later recalculation"
    )
    lines = [
        headline,
        sig.ticker,
        f"Lane: {lane_label}",
        f"Direction: {direction}",
        f"Setup: {str(setup.get('setup_type') or sig.setup_type or 'NONE').replace('_', ' ').title()}",
        f"Horizon: {sig.horizon}",
        status,
        "",
        "⚡ STRUCTURE",
        f"VWAP: {float(vwap['value']):.4f}" if vwap.get("value") is not None else "VWAP: UNAVAILABLE",
        f"RS vs market: {float(relative['market_pct']):+.2f}%" if relative.get("market_pct") is not None else "RS vs market: UNAVAILABLE",
        f"RS vs sector: {float(relative['sector_pct']):+.2f}%" if relative.get("sector_pct") is not None else "RS vs sector: UNAVAILABLE",
        "Directional evidence: " + "; ".join(directional_reasons[:3]) if directional_reasons else "Directional evidence: UNAVAILABLE",
        "",
        "📊 FLOW",
        f"TOD RVOL: {float(rvol['value']):.2f}x" if rvol.get("value") is not None else "TOD RVOL: UNAVAILABLE",
        f"Volume confidence: {rvol.get('confidence') or 'LOW'}",
        "",
        "🎯 TRADE",
    ]
    if setup.get("setup_type") == "LEVEL_REVERSAL":
        level = directional.get("level") or {}
        lines[lines.index("📊 FLOW"):lines.index("📊 FLOW")] = [
            f"Strong level: {float(directional['level_price']):.4f} "
            f"({level.get('primary_source') or 'UNAVAILABLE'}, "
            f"{float(directional.get('level_strength') or 0):.0f}/100)",
            f"Reversal state: {str(directional.get('state') or 'UNAVAILABLE').upper()}",
            f"Direction context: {str(directional.get('direction_alignment') or 'UNAVAILABLE').upper()}",
        ]
    if tiers:
        for row in tiers:
            lines.append(
                f"{str(row.get('name')).title()}: {float(row['entry']):.4f} | "
                f"Stop {float(row['stop']):.4f} | TP1 {float(row['tp1']):.4f} | "
                f"R:R {float(row['rr']):.2f}"
            )
    else:
        lines.append("Structural trade plan: UNAVAILABLE")
    lines += [
        "", "⚠️ RISK",
        f"Chase: {str(sig.chase_risk or 'UNKNOWN').upper()}",
        f"Event risk: {str((setup.get('event') or {}).get('risk') or 'UNAVAILABLE').upper()}",
        f"Global: {sig.market_regime or 'UNAVAILABLE'}",
    ]
    if sig.catalyst_summary:
        lines.append(sig.catalyst_summary)
    if sig.execution_quality is not None:
        lines.append(f"MEXC execution: {sig.execution_quality.get('status', 'UNAVAILABLE')}")
    if counter_evidence:
        lines += ["Counter-evidence:"] + [f"• {item}" for item in counter_evidence[:2]]
    delivery_reason = ((sig.ai_review_details or {}).get("trade_construction") or {}).get(
        "delivery_reason"
    )
    watch = (sig.ai_review_details or {}).get("armed_watch") or {}
    watch_conditions = list(watch.get("conditions") or [])
    if delivery_reason and not is_entry_ready:
        lines += ["", "⏳ WHY WATCH", str(delivery_reason)]
    if watch_conditions and not is_entry_ready:
        lines += ["Activation waits for:"] + [
            f"• {condition}" for condition in watch_conditions[:3]
        ]
    if blockers and not is_entry_ready:
        lines += ["Still blocked by:"] + [f"• {item}" for item in blockers[:3]]
    lines += [
        "", "✅ DECISION",
        "ENTRY READY" if is_entry_ready else "WATCH" if is_live_armed_watch else "RESEARCH QUEUED",
        f"Action: {action_line}",
    ]
    if tiers and (is_entry_ready or is_live_armed_watch):
        lines.append(
            f"Planned size{' after activation' if not is_entry_ready else ''}: "
            f"${float(sig.amount_usd or 0):.2f}"
        )
    lines.append("Manual confirmation required. No auto-trading.")
    return "\n".join(lines)


def render_telegram(sig: TradeSignal, upgraded: bool = False) -> str:
    """Short and actionable by construction: fixed field list, bullet thesis/
    risk lines already capped by the lane builders (no wall of text). The
    speculative lane additionally gets a "📈 SPEC TRADING" lead-in line — a
    same-chat, same-bot visual separator from core/opportunity alerts (no
    second Telegram bot/channel) — and, when entry_price/stop_price/
    target_prices are populated (see _make_speculative_signal), explicit
    Entry/Stop/Targets lines instead of only prose inside the Trade plan
    bullets below. v2.0: setup_type/entry_tiers/position_size_tier/
    bull_case/bear_case/debate_verdict/scenarios/expected_value_pct/
    volume_tier/liquidity_tier/relative_strength_tier/short_interest_tier/
    analyst_momentum are speculative-only and stay None/empty for
    core/opportunity, so their rendering is unchanged. The Scenarios block always carries a hardcoded "qualitative
    LLM estimate, not a calibrated probability" disclaimer — it is not
    LLM-controlled and cannot be dropped by a model response."""
    if sig.mode == CORE and sig.core_portfolio_context and sig.action != "data_blocked":
        return _render_core_portfolio_manager(sig, upgraded=upgraded)
    if sig.action != "data_blocked" and sig.mode == OPPORTUNITY and (
            (sig.ai_review_details or {}).get("opportunity_v2")):
        return _render_opportunity_v2(sig)
    if sig.action != "data_blocked" and sig.mode == SPECULATIVE and (
            (sig.ai_review_details or {}).get("intraday_setup_v2")):
        return _render_speculative_v2(sig)

    emoji = "⚡" if sig.mode == SPECULATIVE else "🚨"
    label = _LANE_LABEL.get(sig.mode, sig.mode.upper())
    is_watch = sig.action in {"armed_watch", "watch"}
    if sig.action == "data_blocked":
        age_txt = (
            f"{sig.data_age_seconds:.0f}s"
            if sig.data_age_seconds is not None else "UNAVAILABLE"
        )
        blocked_kind = (
            "STALE"
            if str(sig.data_freshness or "").upper() != "FRESH"
            else "EXECUTION"
            if sig.execution_quality is not None
            else "CONFLICT"
            if sig.data_conflict is not None
            else "UNAVAILABLE"
        )
        lines = [
            f"DATA STATUS: BLOCKED - {blocked_kind}",
            "WATCH CREATED: NO",
            "ACTIVATION ALLOWED: NO",
            "",
            f"Ticker: {sig.ticker}",
        ]
        if sig.analysis_ticker:
            lines.append(f"Underlying: {sig.analysis_ticker}")
        lines.append(
            f"Underlying freshness: {sig.data_freshness or 'UNAVAILABLE'} (age {age_txt})"
        )
        if sig.execution_quality is not None:
            quality = sig.execution_quality
            lines += [
                f"MEXC execution quality: {quality.get('status', 'UNAVAILABLE')}",
                "Basis: " + (
                    f"{float(quality['basis_pct']):+.2f}%"
                    if quality.get("basis_pct") is not None else "UNAVAILABLE"
                ),
                "Spread: " + (
                    f"{float(quality['spread_pct']):.2f}%"
                    if quality.get("spread_pct") is not None else "UNAVAILABLE"
                ),
            ]
        refresh_lines = (
            [
                "DATA STALE - watch was not armed.",
                "Refresh market data before recalculating levels.",
            ]
            if blocked_kind == "STALE"
            else [
                "EXECUTION DATA BLOCKED - watch was not armed.",
                "Refresh and validate execution inputs before recalculating levels.",
            ]
        )
        lines += [
            "Volume confirmation: UNAVAILABLE",
            "",
            *refresh_lines,
            "",
            "No automatic trade. No precise levels were created.",
        ]
        return "\n".join(lines)
    header = f"{emoji} {'SIGNAL UPGRADED' if upgraded else 'BUY SIGNAL'} — {label}"
    lines: list[str] = []
    event = sig.event_context or (sig.ai_review_details or {}).get("event_context") or {}
    post_event = (sig.ai_review_details or {}).get("post_earnings_assessment") or {}
    post_classification = str(post_event.get("classification") or "")
    if post_classification in {
        "FUNDAMENTAL_RESET", "FUNDAMENTALS_UNVERIFIED",
        "PRICE_OVERREACTION_WAIT_FOR_BASE",
    }:
        status = (
            "FUNDAMENTAL RESET DETECTED"
            if post_classification == "FUNDAMENTAL_RESET"
            else "POST-EARNINGS FUNDAMENTALS UNVERIFIED"
            if post_classification == "FUNDAMENTALS_UNVERIFIED"
            else "POST-GAP BASE REQUIRED"
        )
        reset_labels = ", ".join(
            str(value).replace("_", " ") for value in post_event.get("reset_indicators", [])
        ) or "earnings result requires normalization"
        return "\n".join([
            f"TURNAROUND / POST-EARNINGS WATCH - {label}",
            f"Ticker: {sig.ticker}",
            f"Status: {status}",
            f"Event: earnings {post_event.get('event_age_trading_days', 'recent')} trading day(s) ago",
            f"Fundamental read: {post_event.get('fundamentals_status', 'UNVERIFIED')}",
            f"Reset indicators: {reset_labels}",
            f"Levels: {post_event.get('levels_status', 'POST_GAP_BASE_PENDING')}",
            "Activation allowed: NO",
            "Analyst targets: " + str(post_event.get("analyst_target_status") or "POST-EVENT REVIEW REQUIRED"),
            "Valuation: " + str(((sig.ai_review_details or {}).get("valuation_context") or {}).get(
                "status", "UNCERTAIN"
            )),
            "",
            "Action:",
            str(post_event.get("watch_reason") or "Wait for normalized fundamentals and a post-gap base."),
            "No purchase or Armed Watch activation was created.",
            "Manual confirmation required. No automatic trading.",
        ])
    if bool(event.get("event_block", False)):
        days = event.get("event_trading_days")
        days_text = (
            f"{int(days)} trading day(s)"
            if isinstance(days, (int, float)) else "scheduled"
        )
        event_type = str(event.get("event_type") or "binary event").upper()
        return "\n".join([
            f"ARMED WATCH - {label}",
            f"Ticker: {sig.ticker}",
            "Status: EVENT BLOCKED",
            f"{event_type.title()}: {days_text}",
            "Activation allowed: NO",
            f"Levels status: {sig.levels_status or 'PRE-EVENT'} / REFERENCE ONLY",
            f"Idea Quality: {float(sig.idea_quality_score or 0):.0f}/100",
            f"Current Entry Readiness: {float(sig.entry_quality_score or 0):.0f}/100",
            "Post-Event Potential: " + (
                f"{float(sig.post_activation_entry_potential_score):.0f}/100"
                if sig.post_activation_entry_potential_score is not None else "UNAVAILABLE"
            ),
            "R:R: UNAVAILABLE UNTIL POST-EVENT RECALCULATION",
            "",
            "Action:",
            "Wait for the event and rebuild the trade plan from fresh structure.",
            "Manual confirmation required. No automatic trading.",
        ])
    if sig.action == "armed_watch":
        header = f"{emoji} ARMED WATCH - {label}"
    elif sig.action == "watch":
        header = f"{emoji} WATCH - {label}"
    if sig.mode == SPECULATIVE:
        lines.append("📈 SPEC TRADING")
    lines += [header, "",
             f"Ticker: {sig.ticker}"]
    if sig.execution_venue == "mexc" and sig.analysis_ticker:
        lines.append(
            f"Analysis: {sig.analysis_ticker} external market data; MEXC is execution availability only"
        )
    if sig.mode == SPECULATIVE and sig.data_freshness:
        age_txt = f"{sig.data_age_seconds:.0f}s" if sig.data_age_seconds is not None else "n/a"
        lines.append(
            f"Data: {sig.data_freshness} ({sig.data_source}, age {age_txt}, "
            f"session {sig.market_session})"
        )
        if sig.data_conflict:
            dc = sig.data_conflict
            lines.append(
                f"DATA CONFLICT: Finnhub {dc['finnhub_price']:g} vs yfinance "
                f"{dc['yfinance_price']:g} ({dc['divergence_pct']:+.1f}%)"
            )
    if sig.mode == SPECULATIVE:
        lines.append(
            f"DATA STATUS: {sig.signal_status} | "
            f"PRECISION: {'ALLOWED' if sig.precision_allowed else 'BLOCKED'}"
        )
        volume = sig.volume_confirmation or {}
        if volume.get("relative_volume_status"):
            value = volume.get("relative_volume")
            value_text = f"{float(value):.2f}x" if value is not None else "UNAVAILABLE"
            lines.append(
                f"Volume confirmation: {volume.get('relative_volume_status')} ({value_text})"
            )
        if sig.execution_quality is not None:
            quality = sig.execution_quality
            basis = (
                f"{float(quality['basis_pct']):+.2f}%"
                if quality.get("basis_pct") is not None else "UNAVAILABLE"
            )
            spread = (
                f"{float(quality['spread_pct']):.2f}%"
                if quality.get("spread_pct") is not None else "UNAVAILABLE"
            )
            lines.append(
                f"MEXC execution: {quality.get('status')} | Basis {basis} | Spread {spread}"
            )
    if sig.corporate_action_flag:
        caf = sig.corporate_action_flag
        lines.append(
            f"CORPORATE ACTION CHECK: {caf['change_pct']:+.1f}% on {caf['date']} vs "
            f"typical {caf['typical_daily_move_pct']:.1f}%/day — {caf['note']}"
        )
    if sig.setup_type:
        lines.append(f"Setup: {sig.setup_type}")
    if sig.mode == SPECULATIVE:
        volume_label = (
            sig.volume_tier if sig.volume_tier not in (None, "Unknown") else "UNAVAILABLE"
        )
        # Average dollar-volume is not a constraint for this small, manually
        # executed sleeve, so do not present it as a decision criterion.
        lines.append(f"Volume: {volume_label}")
    elif sig.volume_tier not in (None, "Unknown") or sig.liquidity_tier not in (None, "Unknown"):
        lines.append(f"Volume: {sig.volume_tier} | Liquidity: {sig.liquidity_tier}")
    if sig.relative_strength_tier:
        lines.append(
            f"Relative Strength: {sig.relative_strength_tier} SPY by "
            f"{sig.relative_strength_excess_pct:+.1f}% (20d)"
        )
    if sig.multi_timeframe_alignment:
        lines.append(f"Trend alignment (D/W/M): {sig.multi_timeframe_alignment.capitalize()}")
    if sig.intraday_timeframes:
        parts = []
        for tf in ("1h", "4h", "15m", "5m"):
            v = sig.intraday_timeframes.get(tf)
            if v == intraday_timeframes.UNAVAILABLE or v is None:
                parts.append(f"{tf} n/a")
            else:
                parts.append(f"{tf} {v['direction']}")
        lines.append(f"Intraday (1H/4H/15m/5m): {' / '.join(parts)}")
        if sig.intraday_conflict:
            lines.append("- Recent intraday price action conflicts with the daily trend")
    if sig.market_structure_pattern:
        lines.append(f"Structure: {sig.market_structure_pattern}")
    if sig.breakout_event:
        be = sig.breakout_event
        event_label = {"breakout": "Broke through", "false_breakout": "False breakout at",
                      "retest": "Retesting"}.get(be["event"], be["event"])
        lines.append(
            f"{event_label} {be['level_type']} {be['level']:g} ({be['distance_pct']:+.1f}%)"
        )
    if sig.fvg_nearest or sig.liquidity_zones or sig.order_blocks:
        lines.append("Structure confirmation (heuristic, not a primary signal):")
        if sig.fvg_nearest:
            fvg = sig.fvg_nearest
            lines.append(
                f"- {fvg['type'].capitalize()} FVG: {fvg['bottom']:g}-{fvg['top']:g} "
                f"(distance {fvg['distance_pct']:+.1f}%)"
            )
        if sig.liquidity_zones:
            lz = sig.liquidity_zones
            if lz.get("equal_highs"):
                lines.append(f"- Equal highs (liquidity): {', '.join(f'{v:g}' for v in lz['equal_highs'])}")
            if lz.get("equal_lows"):
                lines.append(f"- Equal lows (liquidity): {', '.join(f'{v:g}' for v in lz['equal_lows'])}")
        if sig.order_blocks:
            ob = sig.order_blocks[0]
            lines.append(f"- {ob['type'].capitalize()} order block: {ob['bottom']:g}-{ob['top']:g}")
    if sig.short_interest_tier:
        pct_suffix = (f" ({sig.short_percent_of_float:.1f}% of float)"
                     if sig.short_percent_of_float is not None else "")
        lines.append(f"Short Interest: {sig.short_interest_tier}{pct_suffix}")
    elif sig.mode == SPECULATIVE:
        lines.append("Short Interest: UNAVAILABLE")
    if sig.analyst_momentum:
        lines.append(f"Analyst Momentum: {sig.analyst_momentum}")
    elif sig.mode == SPECULATIVE:
        lines.append("Analyst Momentum: UNAVAILABLE")
    if sig.risk_officer_verdict == "reduce":
        lines.append(f"Risk Officer: REDUCED SIZE — {sig.risk_officer_reason}")
    if sig.idea_quality_score is not None and sig.entry_quality_score is not None:
        lines.append(
            f"Idea Quality: {sig.idea_quality_score:.0f}/100 | "
            f"Current Entry Readiness: {sig.entry_quality_score:.0f}/100"
        )
        if sig.level_quality_score is not None:
            lines.append(f"Level Quality: {sig.level_quality_score:.0f}/100")
        if sig.post_activation_entry_potential_score is not None:
            lines.append(
                f"Post-Activation Potential: {sig.post_activation_entry_potential_score:.0f}/100"
            )
        if sig.risk_control_quality_score is not None:
            lines.append(f"Risk Control Quality: {sig.risk_control_quality_score:.0f}/100")
    if sig.confidence_breakdown:
        cb = sig.confidence_breakdown
        lines.append(
            "Confidence breakdown: "
            f"Technical {cb.get('technical', 0):.0f} | Fundamental {cb.get('fundamental', 0):.0f} | "
            f"Catalyst {cb.get('catalyst', 0):.0f} | Risk Control {cb.get('risk', 0):.0f} | "
            f"Entry {cb.get('entry', 0):.0f}"
        )
    if sig.entry_tiers:
        blocked = _data_quality_blocks_entry(sig)
        aggressive_label = "DATA STALE — do not chase" if blocked else "pullback limit"
        preferred_label = "DATA STALE — do not chase" if blocked else "preferred entry if setup holds"
        confirmation_label = "DATA STALE — do not chase" if blocked else "buy breakout"
        lines.append(
            f"Entry — Aggressive: {sig.entry_tiers.get('aggressive', 0):g} ({aggressive_label}) / "
            f"Preferred: {sig.entry_tiers.get('preferred', 0):g} ({preferred_label}) / "
            f"Confirmation: {sig.entry_tiers.get('confirmation', 0):g} ({confirmation_label})"
        )
    elif sig.entry_price:
        lines.append(f"Entry: {sig.entry_price:g}")
    if is_watch:
        conditions = (sig.ai_review_details.get("armed_watch", {}) or {}).get("conditions") or []
        if conditions:
            lines.append("Activation: " + "; ".join(str(item) for item in conditions[:2]))
    if sig.chase_risk:
        lines.append(f"Chase risk (rule-based): {sig.chase_risk}")
        extension = (sig.chase_inputs or {}).get("breakout_extension_pct")
        extension_atr = (sig.chase_inputs or {}).get("breakout_extension_atr")
        if extension is not None:
            atr_text = (
                f" / {float(extension_atr):.2f} ATR"
                if extension_atr is not None else ""
            )
            lines.append(f"Breakout extension: {float(extension):+.2f}%{atr_text}")
    if sig.setup_regime_compatibility:
        lines.append(
            f"Setup/regime: {sig.setup_regime_compatibility} "
            f"(-{sig.compatibility_penalty:g}) - {sig.compatibility_reason}"
        )
    if sig.position_tranches:
        lines.append("Scale-in plan (suggestion, not an order):")
        for t in sig.position_tranches:
            lines.append(
                f"  - {t['tier'].capitalize()}: ${t['amount_usd']:,.0f} "
                f"({t['pct']:g}%) @ {t['price']:g}"
            )
    if sig.stop_price:
        construction = (sig.ai_review_details or {}).get("trade_construction", {})
        stop_suffix = ""
        if construction.get("stop_pct") is not None:
            stop_suffix += f" ({float(construction['stop_pct']):+.1f}%)"
        if construction.get("stop_basis"):
            stop_suffix += f" — {construction['stop_basis']}"
        lines.append(f"Stop: {sig.stop_price:g}{stop_suffix}")
    if sig.target_prices:
        target_text = f"Targets: {' / '.join(f'{t:g}' for t in sig.target_prices)}"
        if sig.target_source or sig.target_confidence:
            target_text += (
                f" [{sig.target_source or 'UNAVAILABLE'} / "
                f"{sig.target_confidence or 'LOW'}]"
            )
        lines.append(target_text)
    if sig.reward_risk_by_tier:
        lines.append("R:R by entry tier:")
        for tier in ("aggressive", "preferred", "confirmation"):
            row = sig.reward_risk_by_tier.get(tier) or {}
            if row.get("entry") is None:
                continue
            rr1 = (
                f"{float(row['rr_tp1']):.2f}"
                if row.get("rr_tp1") is not None else "UNAVAILABLE"
            )
            stop_text = (
                f"{float(row['stop']):g}" if row.get("stop") is not None else "UNAVAILABLE"
            )
            tp1_text = (
                f"{float(row['tp1']):g}" if row.get("tp1") is not None else "UNAVAILABLE"
            )
            lines.append(
                f"- {tier.capitalize()}: {float(row['entry']):g} | "
                f"Stop {stop_text} | TP1 {tp1_text} | R:R {rr1} - {row.get('status')}"
            )
    if sig.position_size_tier:
        lines.append(
            f"Position size: ${sig.amount_usd:,.0f} "
            f"({sig.position_size_tier} — {sig.risk_pct:g}% risk)"
        )
    elif is_watch:
        watch_label = "ARMED WATCH" if sig.action == "armed_watch" else "WATCH"
        lines.append(
            f"Action: {watch_label} — planned starter ${sig.amount_usd:,.0f} "
            f"{'only after activation' if sig.action == 'armed_watch' else '(not armed)'}"
        )
    else:
        lines.append(f"Action: Buy ${sig.amount_usd:,.0f}")
    lines.append(f"Mode: {sig.mode.upper()}")
    if sig.portfolio_phase:
        lines.append(f"Portfolio phase: {sig.portfolio_phase}")
    if sig.market_regime:
        lines.append(f"Market regime: {sig.market_regime}")
    horizon_label = "Holding" if sig.mode == SPECULATIVE else "Time horizon"
    lines += [f"{horizon_label}: {sig.horizon}",
              f"Urgency: {sig.urgency}",
              f"Rule score: {sig.score:.0f}/100"]
    if sig.total_score is not None:
        tb = sig.total_score_breakdown
        lines.append(
            f"Total Score: {sig.total_score:.0f}/100 — "
            f"Idea {tb.get('idea_quality', 0):.0f} (30%) | Entry {tb.get('entry_quality', 0):.0f} (25%) | "
            f"Catalyst {tb.get('catalyst', 0):.0f} (20%) | R:R {tb.get('risk_reward', 0):.0f} (15%) | "
            f"Market {tb.get('market', 0):.0f} (10%)"
        )
    if sig.technical_score is not None:
        tsc = sig.technical_score
        def _axis(name: str) -> str:
            v = tsc.get(name)
            return f"{v:.0f}" if v is not None else "n/a"
        lines.append(
            f"Technical Score: {tsc['total']:.0f}/100 — "
            f"Trend {_axis('trend')} | Momentum {_axis('momentum')} | "
            f"Volume {_axis('volume')} | Structure {_axis('structure')} | "
            f"Entry {_axis('entry')}"
        )
    lines += ["", ("Why buy:" if sig.mode == SPECULATIVE else "Why now:")]
    lines += [f"- {t}" for t in sig.thesis]
    lines += ["", ("Why not / trade plan:" if sig.mode == SPECULATIVE else "Risk:")]
    lines += [f"- {r}" for r in sig.risks]
    if sig.ai_verdict:
        lines += ["", f"AI Review: {sig.ai_verdict.upper()}"]
        details = sig.ai_review_details or {}
        if details.get("catalyst_quality"):
            lines.append(f"- Catalyst quality: {details['catalyst_quality']}")
        if details.get("chase_risk"):
            lines.append(f"- Chase risk: {details['chase_risk']}")
        if details.get("review_confidence") is not None:
            lines.append(f"- AI confidence: {float(details['review_confidence']):.0f}/100")
        if sig.ai_red_flags:
            lines.append(f"- Main red flag: {sig.ai_red_flags[0]}")
        if sig.ai_reason:
            lines.append(f"- Reason: {sig.ai_reason}")
        if sig.bull_case:
            lines.append(f"- Bull case: {sig.bull_case[0]}")
        if sig.bear_case:
            lines.append(f"- Bear case: {sig.bear_case[0]}")
        if sig.debate_verdict:
            lines.append(f"- Debate result: {sig.debate_verdict.replace('_', ' ')}")
        if sig.news_impact_score is not None:
            lines.append(f"- News impact: {sig.news_impact_score:+d}/5")
    if sig.scenarios:
        order = {"bull": 0, "base": 1, "bear": 2}
        ordered = sorted(sig.scenarios, key=lambda s: order.get(s.get("name"), 99))
        lines += ["", "Scenarios (qualitative LLM estimate, not a calibrated probability):"]
        lines += [
            f"- {str(s.get('name', '?')).capitalize()} {float(s.get('probability_pct', 0)):g}%: "
            f"${float(s.get('price_target', 0)):g} — {s.get('rationale', '')}"
            for s in ordered
        ]
        if sig.expected_value_pct is not None:
            lines.append(f"Expected Value: {sig.expected_value_pct:+.1f}%")
    if sig.mode == SPECULATIVE:
        lines += ["", f"Final Decision: {_final_decision(sig)}",
                  f"Agents Impact: see /attribution {sig.ticker} {sig.mode}"]
    if sig.global_risk_regime:
        lines += [
            "",
            f"Global regime: {sig.global_risk_regime} "
            f"({sig.global_risk_score:.0f}/100)"
            if sig.global_risk_score is not None
            else f"Global regime: {sig.global_risk_regime}",
            f"Global risk multiplier: {sig.global_risk_multiplier:.2f}x",
            f"Structural heat: "
            f"{sig.global_structural_risk_score:.0f}/100 | Tactical stress: "
            f"{sig.global_tactical_risk_score:.0f}/100 "
            f"({sig.global_tactical_regime or 'UNAVAILABLE'})"
            if (sig.global_structural_risk_score is not None
                and sig.global_tactical_risk_score is not None)
            else "Structural/tactical split: UNAVAILABLE",
            f"Global-policy impact: {sig.global_policy_impact or 'No downgrade'}",
        ]
    lines += ["", "TradingView:", sig.tradingview_url, "",
              "Manual confirmation required. No auto-trading."]
    return _compact_telegram_message("\n".join(lines), sig)


def render_no_trade(job_name: str) -> str:
    return (f"ℹ️ {job_name}: no signal cleared the bar this run. "
            "No trade today. No automatic trading.")


# --- dedupe / upgrade (DB-aware) --------------------------------------------
def enforce_opportunity_delivery_contract(cfg, conn, signal: TradeSignal) -> TradeSignal:
    """Make the capital/research boundary explicit immediately before storage.

    This is intentionally a second deterministic guard.  A reconstructed
    handoff, cached agent response, or older caller cannot persist an
    opportunity ``ARMED_WATCH`` with dollars unless its current bundle safety
    result and complete entry/stop/target plan are both present.
    """
    if signal.mode != OPPORTUNITY:
        return signal
    from services import opportunity_capital_safety

    details = signal.ai_review_details or {}
    safety = details.get("capital_safety") or {}
    if not safety:
        apply_opportunity_capital_safety(cfg, conn, signal)
        details = signal.ai_review_details or {}
        safety = details.get("capital_safety") or {}
    capital_action = str(signal.action or "").lower() in opportunity_capital_safety.CAPITAL_ACTIONS
    construction = opportunity_capital_safety.trade_construction_status(
        entry_price=signal.entry_price, stop_price=signal.stop_price,
        target_prices=signal.target_prices,
        direction=str((details.get("trade_construction") or {}).get("direction") or "long"),
    ) if capital_action else None
    if construction is not None:
        details["trade_construction"] = construction
        safety["trade_construction"] = construction
        safety["trade_construction_required"] = True
        safety["trade_construction_sufficient"] = bool(construction.get("sufficient"))
        if not construction["sufficient"]:
            missing = list(safety.get("missing_requirements") or [])
            missing.append("complete trade construction: " + ", ".join(construction.get("missing") or []))
            safety["missing_requirements"] = list(dict.fromkeys(missing))
            safety["deterministic_max_amount_usd"] = 0.0
            safety["can_allocate_capital"] = False
    construction_ok = bool((construction or {}).get("sufficient")) if capital_action else True
    if capital_action and (not safety.get("can_allocate_capital") or not construction_ok):
        signal.amount_usd = 0.0
        signal.action = str(safety.get("fallback_action") or "research_required").lower()
        signal.activation_allowed = False
    if str(signal.action or "").lower() not in opportunity_capital_safety.CAPITAL_ACTIONS:
        signal.amount_usd = 0.0
        signal.activation_allowed = False
        # A research action has no executable construction.  This eliminates
        # the misleading historical state ``precision_allowed=true`` beside
        # no stop or target.
        signal.precision_allowed = False
        signal.data_integrity_audit.setdefault("opportunity_delivery", {}).update({
            "contract_version": "trade_signal_v2",
            "trade_plan": "NOT_APPLICABLE_RESEARCH_ACTION",
            "capital_amount": 0.0,
        })
    else:
        signal.precision_allowed = True
        signal.data_integrity_audit.setdefault("opportunity_delivery", {}).update({
            "contract_version": "trade_signal_v2",
            "trade_plan": "COMPLETE",
            "capital_amount": round(float(signal.amount_usd or 0.0), 2),
        })
    signal.ai_review_details = details
    return opportunity_capital_safety.clamp_signal(signal)


def quarantine_inverted_speculative_plan(sig: TradeSignal) -> bool:
    """Keep contradictory priced levels out of persisted speculative plans."""
    if sig.mode != SPECULATIVE:
        return False
    details = sig.ai_review_details or {}
    setup = details.get("intraday_setup_v2") or {}
    construction = details.get("trade_construction") or {}
    direction = str(setup.get("direction") or construction.get("direction") or "").lower()
    entry = _number(sig.entry_price)
    stop = _number(sig.stop_price)
    targets = [_number(value) for value in sig.target_prices or []]
    if direction not in {"long", "short"} or entry is None or stop is None or not targets:
        return False
    valid = (
        stop < entry and all(value is not None and value > entry for value in targets)
        if direction == "long" else
        stop > entry and all(value is not None and value < entry for value in targets)
    )
    if valid:
        return False
    audit = {
        "reason_code": "INVERTED_DIRECTIONAL_LEVELS",
        "direction": direction, "entry": entry, "stop": stop, "targets": targets,
    }
    sig.data_integrity_audit = {**sig.data_integrity_audit, "directional_geometry": audit}
    details["directional_geometry"] = audit
    sig.ai_review_details = details
    sig.action = "data_blocked"
    sig.amount_usd = 0.0
    sig.signal_status = "DATA_BLOCKED"
    sig.activation_allowed = False
    sig.precision_allowed = False
    sig.entry_price = None
    sig.stop_price = None
    sig.target_prices = []
    sig.entry_tiers = {}
    sig.reward_risk = None
    sig.reward_risk_by_tier = {}
    sig.risks = [*sig.risks, "Stored directional entry, stop or target was inconsistent"]
    return True


def notification_state_fingerprint(sig: TradeSignal) -> str:
    """Fingerprint only material state changes that warrant another alert."""
    details = sig.ai_review_details or {}
    opportunity = details.get("opportunity_v2") or {}
    safety = details.get("capital_safety") or {}
    event = opportunity.get("event_context") or sig.event_context or {}
    construction = details.get("trade_construction") or {}
    if sig.mode == OPPORTUNITY:
        actionable = bool(safety.get("can_allocate_capital")) and str(sig.action).lower() in {
            "buy", "partial", "send", "armed_watch",
        }
        state: dict[str, Any] = {
            "contract": "opportunity_notification_v3",
            "ticker": sig.ticker.upper(), "mode": sig.mode,
            "action": str(sig.action).lower() if actionable else "research_only",
            "capital_allowed": actionable,
            "evidence_ids": sorted(str(item) for item in safety.get("material_evidence_ids") or []),
            "discovery_source": safety.get("discovery_source"),
            "classification": {
                "sector": (opportunity.get("classification") or {}).get("sector"),
                "cluster": (opportunity.get("classification") or {}).get("cluster"),
            } if actionable else None,
            "event": {key: event.get(key) for key in ("status", "earnings_label", "event_policy")}
            if actionable else str(event.get("status") or "").upper() in {
                "MATERIAL_EVENT_PRESENT", "EVENT_BLOCKED",
            },
            "confidence": (details.get("confidence_contract") or {}).get("overall")
            if actionable else None,
            "construction": construction if actionable else None,
        }
    else:
        state = {
            "contract": "signal_notification_v2", "ticker": sig.ticker.upper(),
            "mode": sig.mode, "action": str(sig.action).lower(),
            "entry": sig.entry_price, "stop": sig.stop_price,
            "targets": list(sig.target_prices or []), "event": event.get("status"),
        }
    encoded = json.dumps(state, sort_keys=True, ensure_ascii=True, default=str)
    fingerprint = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    details["notification_state_fingerprint"] = fingerprint
    sig.ai_review_details = details
    return fingerprint


def dedupe_and_persist(cfg, conn, signals: list[TradeSignal]) -> list[tuple[TradeSignal, int, bool, bool]]:
    """For each signal: upsert against any pending signal for the same
    (ticker, mode, action) within trade_signals.dedupe_window_hours. Returns
    (signal, db_id, is_new, is_upgrade) tuples — the caller sends to Telegram
    only when `is_new or is_upgrade` is True."""
    ts_cfg = cfg.trade_signals_cfg
    window_h = float(ts_cfg.get("dedupe_window_hours", 48))
    upgrade_delta = float(ts_cfg.get("upgrade_score_delta", 10))
    since = (datetime.now(timezone.utc) - timedelta(hours=window_h)).isoformat(timespec="seconds")
    db.expire_pending_trade_signals_before(conn, since)

    out = []
    for sig in signals:
        if sig.mode == OPPORTUNITY:
            enforce_opportunity_delivery_contract(cfg, conn, sig)
        notification_state_fingerprint(sig)
        sid, is_new, is_upgrade = db.upsert_trade_signal(
            conn, {**sig.as_dict(), "amount_usd": sig.amount_usd}, since, upgrade_delta)
        out.append((sig, sid, is_new, is_upgrade))
    return out
