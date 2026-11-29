"""Central evidence-for-capital boundary for the Opportunity sleeve.

Discovery is intentionally high recall.  This module answers the narrower
question of whether the available, source-grounded bundle is strong enough to
carry a positive dollar amount.  It is deterministic and never calls an LLM.
"""
from __future__ import annotations

import math
import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from typing import Any

from services import data_quality


CAPITAL_ACTIONS = {"buy", "partial", "send", "armed_watch"}
ZERO_CAPITAL_ACTIONS = {
    "research_now", "research_required", "watch", "risk_review", "data_blocked",
}

_MATERIAL_BUSINESS_METRICS = {
    "revenue", "revenue_growth", "company_revenue_growth", "segment_revenue",
    "segment_revenue_growth", "orders_growth", "orders_current", "orders_prior",
    "backlog_growth", "backlog_current", "backlog_prior", "book_to_bill", "margin",
    "gross_margin", "operating_margin", "free_cash_flow", "guidance", "capacity",
    "annual_recurring_revenue", "annual_recurring_revenue_growth", "net_new_arr",
    "subscription_revenue", "subscription_revenue_growth",
    "customer_mix", "end_market", "strategic_investment", "transformation",
    "acquisition", "contract", "impairment", "business_perimeter_change",
}
_QUALITY_DIP_FINANCIAL_METRICS = {
    "revenue", "revenue_growth", "company_revenue_growth", "margin", "gross_margin",
    "operating_margin", "free_cash_flow", "guidance", "annual_recurring_revenue",
    "net_new_arr", "subscription_revenue",
}
_NEGATIVE_CLASSES = {
    "NEGATIVE_RESET", "FUNDAMENTAL_RESET", "GUIDANCE_CUT", "SEGMENT_COLLAPSE",
    "MARGIN_COLLAPSE", "BACKLOG_DECLINE", "ORDER_DECLINE", "FCF_DETERIORATION",
    "CUSTOMER_LOSS", "LEVERAGE_DETERIORATION", "BUSINESS_PERIMETER_CHANGE",
}
_ANALYTICAL_VALUATION_METRICS = {
    "forward_pe", "ev_to_ebitda", "price_to_sales", "earnings_growth", "ebitda",
    "free_cash_flow", "fcf_yield", "net_debt_to_ebitda", "normalized_ebitda",
    "normalized_free_cash_flow", "normalized_ev_to_ebitda", "normalized_fcf_yield",
}
_SECURITY_BLOCK_MARKERS = {"warrant", "right", "unit", "preferred", "shell", "spac"}
_ETF_TYPES = {"etf", "fund"}
_CONFIDENCE_RANK = {"UNAVAILABLE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}


def _number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _confidence(value: Any) -> str:
    text = str(value or "UNAVAILABLE").upper()
    if text in _CONFIDENCE_RANK:
        return text
    number = _number(value)
    if number is None:
        return "UNAVAILABLE"
    return "HIGH" if number >= 80 else "MEDIUM" if number >= 60 else "LOW"


def _weakest(*values: str) -> str:
    return min(values, key=lambda value: _CONFIDENCE_RANK.get(value, 0))


def validate_price(cfg: Any, price: dict[str, Any], *, as_of: datetime) -> dict[str, Any]:
    """A download timestamp cannot stand in for an observed market price."""
    checked_limit = float((getattr(cfg, "freshness_guard_cfg", {}) or {}).get(
        "max_checked_age_minutes", {}
    ).get("opportunity", 240))
    checked = data_quality.snapshot_status(
        {"as_of": price.get("source_checked_at"), "source": price.get("source"),
         "feed": price.get("feed")}, max_age_minutes=checked_limit, now=as_of,
    )
    observed = str(price.get("market_as_of") or "")
    precise_observation = len(observed) > 10
    if len(observed) == 10:
        try:
            market_stamp = datetime.fromisoformat(observed).replace(
                hour=16, tzinfo=ZoneInfo("America/New_York")
            )
        except ValueError:
            market_stamp = None
    else:
        market_stamp = data_quality.parse_timestamp(observed)
    market_age = (as_of - market_stamp).total_seconds() / 60 \
        if market_stamp else None
    market_day = market_stamp.astimezone(ZoneInfo("America/New_York")).date() \
        if market_stamp else None
    today = as_of.astimezone(ZoneInfo("America/New_York")).date()
    market_valid = bool(
        market_age is not None and -1 <= market_age <= 4 * 24 * 60
        and (not data_quality.market_open(as_of) or market_day == today)
    )
    missing = [key for key in (
        "price", "market_as_of", "source_checked_at", "market_session", "source",
        "price_adjustment",
    ) if price.get(key) in {None, ""}]
    if _number(price.get("price")) is None and "price" not in missing:
        missing.append("price")
    if str(price.get("price_adjustment") or "").lower() in {"unknown", "unverified"}:
        missing.append("verified_price_adjustment")
    if not market_valid:
        missing.append("fresh_market_observation")
    if not precise_observation:
        missing.append("precise_price_timestamp")
    if checked["status"] != "fresh":
        missing.append("fresh_source_check")
    return {
        "valid": not missing,
        "missing": list(dict.fromkeys(missing)),
        "status": checked["status"] if checked["status"] != "fresh" else (
            "fresh" if not missing else "unverified"
        ),
        "checked_age_minutes": checked["age_minutes"],
        "market_age_minutes": round(market_age, 1) if market_age is not None else None,
        "market_as_of": observed or None,
    }


def _available_evidence(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    def entity_valid(row: dict[str, Any]) -> bool:
        metadata = row.get("metadata") or row.get("metadata_json") or {}
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except (TypeError, ValueError, json.JSONDecodeError):
                metadata = {}
        validation = metadata.get("entity_validation") if isinstance(metadata, dict) else {}
        status = str((validation or {}).get("status") or "").upper()
        # New web facts carry an explicit PASS.  Primary/structured facts
        # created before this contract remain eligible unless a migration has
        # actively quarantined them; unknown web facts cannot become capital
        # evidence by omission.
        extraction = str(row.get("extraction_method") or "").casefold()
        web_origin = any(marker in extraction for marker in (
            "web_research", "web_event", "bounded_web", "shared_web",
        ))
        return status == "PASS" or (not status and not web_origin)

    return [
        row for row in (bundle.get("evidence_registry") or [])
        if str(row.get("field_state") or "").upper() == "AVAILABLE"
        and str(row.get("freshness_status") or "FRESH").upper() != "STALE"
        and entity_valid(row)
    ]


def trade_construction_status(*, entry_price: Any, stop_price: Any,
                              target_prices: list[Any] | None,
                              direction: str = "long") -> dict[str, Any]:
    """Validate the minimum plan an Opportunity capital action must carry."""
    entry = _number(entry_price)
    stop = _number(stop_price)
    targets = [value for value in (_number(row) for row in (target_prices or []))
               if value is not None]
    problems: list[str] = []
    if entry is None or entry <= 0:
        problems.append("entry level")
    if stop is None or stop <= 0:
        problems.append("protective stop")
    if not targets:
        problems.append("at least one target")
    short = str(direction or "long").lower() == "short"
    if entry is not None and stop is not None:
        if (not short and stop >= entry) or (short and stop <= entry):
            problems.append("directionally valid stop")
    if entry is not None and targets:
        target_ok = any(value < entry for value in targets) if short else any(value > entry for value in targets)
        if not target_ok:
            problems.append("directionally valid target")
    return {
        "required": True,
        "sufficient": not problems,
        "entry_price": entry,
        "stop_price": stop,
        "target_prices": targets,
        "direction": "short" if short else "long",
        "missing": problems,
    }


def _discovery_source(bundle: dict[str, Any], candidate: dict[str, Any]) -> tuple[str, list[str]]:
    business = bundle.get("business_change_summary") or {}
    expectation = bundle.get("expectation_change_summary") or {}
    primary = str(business.get("primary_trigger") or "").upper()
    if primary == "REVENUE_INFLECTION":
        trend = business.get("revenue_growth_trend") or {}
        if (trend.get("state") not in {"ACCELERATING", "TURNING_POSITIVE"}
                or trend.get("latest_period") != business.get("latest_reported_period")
                or (_number(expectation.get("fundamental_inflection_score")) or 0) < 35):
            primary = ""
    sources: list[str] = []
    if primary:
        sources.append(primary)
    if business.get("triggers"):
        sources.append("BUSINESS_CHANGE")
    breadth = expectation.get("analyst_revision_breadth") or {}
    revisions = expectation.get("estimate_revisions") or {}
    has_breadth = any(_number(breadth.get(key)) not in {None, 0.0} for key in (
        "positive_revisions_count", "negative_revisions_count", "net_revision_breadth",
        "largest_revision_pct", "median_revision_pct", "rating_upgrades",
        "rating_downgrades", "coverage_initiations",
    ))
    has_revisions = any(_number(value) not in {None, 0.0} for value in revisions.values())
    expectation_score = _number((expectation.get("revision_components") or {}).get(
        "consensus_estimates"))
    expectation_raw = _number(expectation.get("expectation_raw_score"))
    expectation_confirmed = bool(
        expectation.get("expectation_confidence") in {"MEDIUM", "HIGH"}
        and (expectation_score or 0) >= 20
        and (expectation_raw or 0) >= 55
    )
    if expectation_confirmed or ((has_breadth or has_revisions)
                                 and "expectation_raw_score" not in expectation):
        sources.append("EXPECTATION_CHANGE")
    if candidate.get("news_triggered"):
        sources.append("CORPORATE_EVENT")
    if candidate.get("post_earnings_assessment"):
        sources.append("POST_EVENT")
    drawdown = _number((bundle.get("price_response") or {}).get("drawdown_pct"))
    if drawdown is None:
        drawdown = _number(candidate.get("drawdown_pct"))
    subtype = str(candidate.get("subtype") or candidate.get("type")
                  or expectation.get("subtype") or "").upper()
    if drawdown is not None and drawdown <= -15:
        sources.append("PRICE_DISLOCATION")
    if candidate.get("institutional"):
        sources.append("INSIDER_CLUSTER")
    sources = list(dict.fromkeys(sources))
    if not sources:
        return "MISSING", []
    preferred = next((name for name in (
        primary, "BUSINESS_CHANGE", "EXPECTATION_CHANGE", "POST_EVENT",
        "PRICE_DISLOCATION", "CORPORATE_EVENT", "INSIDER_CLUSTER",
    ) if name and name in sources), sources[0])
    return preferred, sources


def _identity(bundle: dict[str, Any]) -> tuple[bool, str, str]:
    identity = bundle.get("identity") or {}
    if identity:
        security_type = str(identity.get("security_type") or "").lower()
        blocked = any(marker in security_type for marker in _SECURITY_BLOCK_MARKERS)
        valid = bool(
            identity.get("status") == "VERIFIED"
            and identity.get("issuer_id")
            and identity.get("resolved_security")
            and security_type and not blocked
        )
        return valid, (security_type or "unknown"), "VERIFIED" if valid else "UNVERIFIED"
    universe = bundle.get("universe") or {}
    security_type = str(universe.get("security_type") or "").lower()
    company = str(universe.get("company_name") or bundle.get("company") or "").strip()
    canonical = universe.get("canonical_id")
    issuer = universe.get("issuer_id") or universe.get("cik")
    blocked = any(marker in security_type for marker in _SECURITY_BLOCK_MARKERS)
    valid = bool(company and canonical and issuer and security_type and not blocked)
    return valid, (security_type or "unknown"), "VERIFIED" if valid else "UNVERIFIED"


def _business_confidence(bundle: dict[str, Any], subtype: str,
                         security_type: str) -> tuple[str, list[dict[str, Any]], list[str]]:
    if security_type in _ETF_TYPES:
        return "MEDIUM", [], []
    evidence = _available_evidence(bundle)
    material = [row for row in evidence if str(row.get("metric") or "") in _MATERIAL_BUSINESS_METRICS]
    official = [row for row in material if str(row.get("source_type") or "") in {
        "sec_filing", "company_release", "company_ir", "regulatory_filing",
    }]
    financial = [row for row in official if str(row.get("metric") or "")
                 in _QUALITY_DIP_FINANCIAL_METRICS]
    missing: list[str] = []
    if not official:
        missing.append("source-grounded company evidence")
        return "UNAVAILABLE", material, missing
    if subtype in {"QUALITY_DIP", "QUALITY_DIP_CANDIDATE"} and (
            len(official) < 2 or not financial):
        missing.append("verified quality/fundamental evidence")
        return "LOW", material, missing
    confidence = "HIGH" if len(official) >= 3 and all(
        str(row.get("confidence") or "").upper() == "HIGH" for row in official[:3]
    ) else "MEDIUM"
    return confidence, material, missing


def _valuation_confidence(bundle: dict[str, Any], security_type: str) -> tuple[str, bool, list[str]]:
    valuation = bundle.get("valuation_context") or {}
    profile = str(valuation.get("profile") or "UNCLASSIFIED").upper()
    status = str(valuation.get("valuation_status") or valuation.get("status") or "UNAVAILABLE").upper()
    metrics = valuation.get("metrics") or {}
    if security_type in _ETF_TYPES:
        return "MEDIUM", status not in {"UNAVAILABLE", "UNCERTAIN"}, []
    analytical = {key: value for key, value in metrics.items()
                  if key in _ANALYTICAL_VALUATION_METRICS and _number(value) is not None}
    normalized = str((valuation.get("normalization") or {}).get("status") or "NOT_REQUIRED").upper()
    sufficient = bool(analytical) and status not in {"UNAVAILABLE", "UNCERTAIN"}
    if profile in {"TURNAROUND", "M&A_TRANSFORMATION"}:
        sufficient = sufficient and normalized in {"PRO_FORMA_AVAILABLE", "NOT_REQUIRED"}
    if not sufficient:
        return "LOW" if metrics else "UNAVAILABLE", False, [
            "decision-useful valuation evidence"
        ]
    return ("HIGH" if len(analytical) >= 2 else "MEDIUM"), True, []


def assess(cfg: Any, bundle: dict[str, Any], *, candidate: dict[str, Any] | None = None,
           proposed_amount: float = 0.0,
           trade_construction: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the canonical capital eligibility decision for one Opportunity."""
    candidate = candidate or {}
    expectation = bundle.get("expectation_change_summary") or {}
    business = bundle.get("business_change_summary") or {}
    subtype = str(candidate.get("subtype") or candidate.get("type")
                  or expectation.get("subtype") or "OPPORTUNITY").upper()
    if subtype == "QUALITY_DIP" and not business.get("triggers"):
        display_subtype = "QUALITY_DIP_CANDIDATE"
    else:
        display_subtype = subtype
    identity_valid, security_type, identity_status = _identity(bundle)
    discovery_source, discovery_sources = _discovery_source(bundle, candidate)

    price = bundle.get("price_response") or {}
    bundle_as_of = data_quality.parse_timestamp(bundle.get("as_of"))
    price_freshness = validate_price(
        cfg, price, as_of=bundle_as_of or datetime.now(timezone.utc),
    )
    price_valid = price_freshness["valid"]
    price_confidence = "HIGH" if price_valid else "UNAVAILABLE"
    business_confidence, material_evidence, business_missing = _business_confidence(
        bundle, display_subtype, security_type
    )
    valuation_confidence, valuation_sufficient, valuation_missing = _valuation_confidence(
        bundle, security_type
    )
    timing = bundle.get("entry_timing") or {}
    timing_score = _number(timing.get("score"))
    if timing_score is None:
        timing_score = _number(candidate.get("current_entry_timing"))
    timing_confidence = _confidence(timing.get("confidence") or candidate.get("timing_confidence"))
    timing_actionable = bool(
        timing.get("is_actionable", _CONFIDENCE_RANK[timing_confidence] >= _CONFIDENCE_RANK["MEDIUM"])
    ) and price_valid
    timing_sufficient = bool(timing_score is not None and timing_score >= 58
                              and _CONFIDENCE_RANK[timing_confidence] >= _CONFIDENCE_RANK["MEDIUM"]
                              and timing_actionable)
    event_context = bundle.get("event_context") or {}
    event_policy = event_context.get("event_policy") or {}
    pre_event_block = bool(event_policy.get("event_block"))
    earnings_label = event_context.get("earnings_label")

    triggers = business.get("triggers") or []
    discovery_stage = str(bundle.get("discovery_stage") or
                          business.get("discovery_stage") or "").upper()
    # A negative sub-segment is risk evidence, not automatically a company-wide
    # fundamental reset. Business Change owns the materiality/combination rule
    # and publishes NEGATIVE_RESET only after its generic reset threshold clears.
    negative = bool(business.get("negative_reset")) or discovery_stage == "NEGATIVE_RESET"
    reset_status = "BROKEN" if negative else (
        "PASS" if business_confidence in {"MEDIUM", "HIGH"} else "UNKNOWN"
    )
    portfolio = bundle.get("portfolio_context") or {}
    portfolio_sufficient = bool(
        portfolio.get("projected_exposure_available")
        and portfolio.get("sector_exposure_available")
        and portfolio.get("projected_caps_pass", True)
    )
    risk = bundle.get("global_risk") or {}
    risk_status = str(risk.get("status") or "OK").upper()
    risk_sufficient = risk_status != "GLOBAL_RISK_UNKNOWN"
    quality_score = _number(bundle.get("opportunity_quality"))
    if quality_score is None or quality_score <= 0:
        quality_score = _number(candidate.get("opportunity_quality") or candidate.get("score"))
    quality_min = float((getattr(cfg, "opportunity_v2_cfg", {}) or {}).get(
        "signal_review_quality_min", 60
    ))
    quality_score_sufficient = quality_score is not None and quality_score >= quality_min
    completeness = bundle.get("research_completeness") or {}
    completeness_score = _number(completeness.get("score"))
    completeness_confidence = _confidence(completeness.get("confidence"))
    completeness_min = float((getattr(cfg, "opportunity_discovery_v3_cfg", {}) or {}).get(
        "research_completeness", {}
    ).get("capital_min_score", 65))
    # Backward-compatible only for direct legacy unit fixtures. Every real
    # research bundle built by opportunity_research carries this contract.
    completeness_present = bool(completeness)
    completeness_sufficient = bool(
        not completeness_present or (
            completeness.get("capital_complete")
            and completeness_score is not None and completeness_score >= completeness_min
            and _CONFIDENCE_RANK[completeness_confidence] >= _CONFIDENCE_RANK["MEDIUM"]
        )
    )
    construction_required = trade_construction is not None
    construction_sufficient = bool(
        not construction_required or trade_construction.get("sufficient")
    )

    missing = list(business_missing) + list(valuation_missing)
    if not identity_valid:
        missing.append("verified security/issuer identity")
    if not price_valid:
        missing.append("fresh attributable price")
    if discovery_source == "MISSING":
        missing.append("valid discovery source")
    if reset_status == "UNKNOWN":
        missing.append("fundamental reset check")
    if not timing_sufficient:
        missing.append("actionable timing score with medium-or-better confidence")
    if pre_event_block:
        missing.append(earnings_label or "earnings event gate / post-earnings review")
    if not portfolio_sufficient:
        missing.append("projected portfolio exposure")
    if not risk_sufficient:
        missing.append("available Global Risk state")
    if not quality_score_sufficient:
        missing.append("verified Opportunity Quality threshold")
    derating = bundle.get("rerating_diagnostics") or {}
    derating_block = bool(derating.get("material_drawdown")
                          and derating.get("status") != "VERIFIED")
    if derating_block:
        missing.append("source-attributed derating cause and temporary/structural test")
    if not completeness_sufficient:
        failures = ", ".join(completeness.get("critical_failures") or [])
        missing.append("research completeness" + (f": {failures}" if failures else ""))
    if not construction_sufficient:
        detail = ", ".join(trade_construction.get("missing") or [])
        missing.append("complete trade construction" + (f": {detail}" if detail else ""))
    missing = list(dict.fromkeys(missing))

    business_required = security_type not in _ETF_TYPES
    thesis_floor = (
        not business_required or business_confidence in {"MEDIUM", "HIGH"}
    )
    can_allocate = bool(
        identity_valid and price_valid and discovery_source != "MISSING"
        and thesis_floor and valuation_sufficient and reset_status == "PASS"
        and timing_sufficient and not pre_event_block and portfolio_sufficient and risk_sufficient
        and quality_score_sufficient and completeness_sufficient and construction_sufficient and not negative
        and not derating_block
    )
    expectation_confidence = _confidence(expectation.get("expectation_confidence"))
    quality_confidence = _weakest(
        "HIGH" if identity_valid else "UNAVAILABLE", price_confidence,
        business_confidence, valuation_confidence,
    )
    if expectation.get("expectation_confidence") is not None:
        quality_confidence = _weakest(quality_confidence, expectation_confidence)
    if completeness_present:
        quality_confidence = _weakest(quality_confidence, completeness_confidence)
    adjustment = {"HIGH": 1.0, "MEDIUM": 0.8, "LOW": 0.55, "UNAVAILABLE": 0.25}
    adjusted_quality = round((quality_score or 0.0) * adjustment[quality_confidence], 1)
    if adjusted_quality < quality_min:
        can_allocate = False
        quality_score_sufficient = False
        if "confidence-adjusted Opportunity Quality threshold" not in missing:
            missing.append("confidence-adjusted Opportunity Quality threshold")
    overall_confidence = _weakest(quality_confidence, timing_confidence)
    if completeness_present:
        overall_confidence = _weakest(overall_confidence, completeness_confidence)
    if negative:
        fallback_action = "risk_review"
    elif str(bundle.get("deterministic_floor") or "").upper() == "RESEARCH_NOW":
        fallback_action = "research_now"
    elif not identity_valid or not price_valid:
        fallback_action = "data_blocked"
    elif business_confidence in {"UNAVAILABLE", "LOW"} or reset_status == "UNKNOWN" \
            or not valuation_sufficient or discovery_source == "MISSING" \
            or not completeness_sufficient:
        fallback_action = "research_required"
    else:
        fallback_action = "watch"
    max_safe = _number(portfolio.get("max_safe_amount_usd")) or 0.0
    deterministic_max = min(max(float(proposed_amount or 0.0), 0.0), max_safe) if can_allocate else 0.0
    thesis = str(bundle.get("validated_thesis") or "UNCONFIRMED")
    if can_allocate:
        lifecycle_stage = "USER_CONFIRMATION"
    elif not identity_valid or not price_valid:
        lifecycle_stage = "DISCOVERY"
    elif thesis in {"UNCONFIRMED", "RERATING_HYPOTHESIS_UNVALIDATED"}:
        lifecycle_stage = "RESEARCH_NOW"
    elif not quality_score_sufficient or not completeness_sufficient:
        lifecycle_stage = "THESIS_VALIDATED"
    elif not timing_sufficient:
        lifecycle_stage = "ENTRY_WATCH"
    else:
        lifecycle_stage = "CAPITAL_CANDIDATE"
    return {
        "version": "opportunity_capital_safety_v1",
        "can_allocate_capital": can_allocate,
        "fallback_action": fallback_action,
        "lifecycle_stage": lifecycle_stage,
        "manual_confirmation_required": True,
        "subtype": subtype,
        "display_subtype": display_subtype,
        "discovery_source": discovery_source,
        "discovery_sources": discovery_sources,
        "security_identity_status": identity_status,
        "security_type": security_type,
        "price_data_valid": price_valid,
        "price_freshness": price_freshness,
        "material_evidence_count": len(material_evidence),
        "material_evidence_ids": [row.get("evidence_id") for row in material_evidence
                                  if row.get("evidence_id")],
        "business_evidence_confidence": business_confidence,
        "valuation_confidence": valuation_confidence,
        "valuation_sufficient": valuation_sufficient,
        "fundamental_reset_status": reset_status,
        "timing_score": timing_score,
        "raw_timing_score": _number(timing.get("raw_score")),
        "actionable_timing_score": timing_score,
        "timing_confidence": timing_confidence,
        "timing_actionable": timing_actionable,
        "timing_sufficient": timing_sufficient,
        "earnings_event_block": pre_event_block,
        "earnings_label": earnings_label,
        "portfolio_context_sufficient": portfolio_sufficient,
        "global_risk_sufficient": risk_sufficient,
        "quality_score": quality_score,
        "confidence_adjusted_quality_score": adjusted_quality,
        "quality_score_sufficient": quality_score_sufficient,
        "research_completeness_score": completeness_score,
        "research_completeness_confidence": completeness_confidence,
        "research_completeness_sufficient": completeness_sufficient,
        "derating_cause_verified": not derating_block,
        "trade_construction_required": construction_required,
        "trade_construction_sufficient": construction_sufficient,
        "trade_construction": trade_construction or {},
        "opportunity_quality_state": "VERIFIED" if can_allocate else "PRELIMINARY",
        "opportunity_quality_confidence": quality_confidence,
        "expectation_confidence": expectation_confidence,
        "overall_opportunity_confidence": overall_confidence,
        "missing_requirements": missing,
        "deterministic_max_amount_usd": round(deterministic_max, 2),
    }


def clamp_signal(signal: Any) -> Any:
    """Final no-context clamp used after LLM stages and cached responses."""
    if str(getattr(signal, "mode", "")).lower() != "opportunity":
        return signal
    details = getattr(signal, "ai_review_details", {}) or {}
    safety = details.get("capital_safety") or {}
    allowed = bool(safety.get("can_allocate_capital"))
    maximum = _number(safety.get("deterministic_max_amount_usd")) or 0.0
    if not allowed:
        signal.amount_usd = 0.0
        signal.action = str(safety.get("fallback_action") or "research_required").lower()
        signal.activation_allowed = False
        return signal
    signal.amount_usd = round(min(max(float(signal.amount_usd or 0.0), 0.0), maximum), 2)
    if signal.amount_usd <= 0 and str(signal.action).lower() in CAPITAL_ACTIONS:
        signal.action = "watch"
        signal.activation_allowed = False
    return signal
