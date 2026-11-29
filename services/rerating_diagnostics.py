"""Source-limited diagnostics for a drawdown-based rerating hypothesis."""
from __future__ import annotations

from typing import Any


def _number(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def forward_context(bundle: dict[str, Any]) -> dict[str, Any]:
    expectation = bundle.get("expectation_change_summary") or {}
    revisions = expectation.get("estimate_revisions") or {}
    current = revisions.get("current") or {}
    valuation = (bundle.get("valuation_context") or {}).get("metrics") or {}
    guidance = next((row for row in bundle.get("evidence_registry") or []
                     if row.get("metric") == "guidance"
                     and row.get("field_state") == "AVAILABLE"
                     and row.get("source_type") in {"sec_filing", "company_release", "company_ir"}), None)
    fields = {
        "fy_revenue_consensus": (current.get("fy1") or {}).get("revenue"),
        "fy_eps_consensus": (current.get("fy1") or {}).get("eps"),
        "next_fy_eps_consensus": (current.get("fy2") or {}).get("eps"),
        "next_quarter_revenue_consensus": None,
        "next_quarter_eps_consensus": None,
        "revision_windows": {key: (revisions.get("periods") or {}).get(key)
                             for key in ("30", "60", "90")},
        "management_guidance": guidance.get("value") if guidance else None,
        "management_guidance_source": guidance.get("source_document") if guidance else None,
        "forward_pe": valuation.get("forward_pe"),
        "ev_to_ebitda": valuation.get("ev_to_ebitda"),
        "fcf_yield": valuation.get("fcf_yield"),
        "historical_valuation_range": None,
        "peer_relative_valuation": None,
        "historical_beat_miss": None,
    }
    required = ("fy_revenue_consensus", "fy_eps_consensus", "next_fy_eps_consensus",
                "management_guidance", "historical_valuation_range")
    return {"fields": fields, "missing": [key for key in required if fields[key] is None],
            "consensus_source": current.get("source"),
            "revision_confidence": expectation.get("revision_confidence")}


def assess(bundle: dict[str, Any]) -> dict[str, Any]:
    price = bundle.get("price_response") or {}
    drawdown = _number(price.get("drawdown_pct"))
    material = drawdown is not None and drawdown <= -15
    trend = (bundle.get("business_change_summary") or {}).get("revenue_growth_trend") or {}
    expectation = bundle.get("expectation_change_summary") or {}
    drivers: list[dict[str, Any]] = []
    if trend.get("state") == "DECELERATING":
        drivers.append({
            "category": "FUNDAMENTAL", "observation": "TOP_LINE_DECELERATING",
            "latest_growth": trend.get("latest_growth"),
            "previous_growth": trend.get("previous_comparable_growth"),
            "causality": "NOT_ESTABLISHED", "evidence": trend.get("observations") or [],
        })
    momentum = _number(expectation.get("expectation_momentum"))
    if momentum is not None and momentum <= -2:
        drivers.append({
            "category": "FUNDAMENTAL", "observation": "FORWARD_ESTIMATES_DECLINING",
            "revision_pct": momentum, "causality": "NOT_ESTABLISHED",
        })
    if material:
        drivers.append({
            "category": "VALUATION", "observation": "PRICE_DRAWDOWN",
            "drawdown_pct": drawdown, "causality": "MULTIPLE_COMPRESSION_NOT_PROVEN",
        })
    return {
        "status": "UNVERIFIED" if material else "NOT_REQUIRED",
        "material_drawdown": material,
        "derating_cause": "UNDETERMINED" if material else "NOT_APPLICABLE",
        "derating_severity": "MATERIAL" if material else "NOT_MATERIAL",
        "temporary_or_structural": "UNDETERMINED" if material else "NOT_APPLICABLE",
        "evidence_confidence": "LOW" if material else "UNAVAILABLE",
        "candidate_drivers": drivers,
        "unverified_categories": ["INDUSTRY", "MACRO", "COMPANY_SPECIFIC",
                                  "VALUATION_MULTIPLE", "NARRATIVE_STRUCTURAL"] if material else [],
        "missing": ["source-attributed drawdown cause", "historical multiple comparison",
                    "temporary-versus-structural test"] if material else [],
    }


def validated_thesis(bundle: dict[str, Any]) -> str:
    business = bundle.get("business_change_summary") or {}
    expectation = bundle.get("expectation_change_summary") or {}
    derating = bundle.get("rerating_diagnostics") or {}
    source = str(business.get("primary_trigger") or "")
    if source and source in {str(row.get("class")) for row in business.get("triggers") or []}:
        return source
    if derating.get("material_drawdown"):
        if (derating.get("status") == "VERIFIED"
                and _number(expectation.get("expectation_momentum")) is not None
                and expectation["expectation_momentum"] > 0):
            return "VALIDATED_RERATING"
        return "RERATING_HYPOTHESIS_UNVALIDATED"
    return "UNCONFIRMED"


def why_now(bundle: dict[str, Any]) -> dict[str, Any]:
    business = bundle.get("business_change_summary") or {}
    trend = business.get("revenue_growth_trend") or {}
    derating = bundle.get("rerating_diagnostics") or {}
    expectation = bundle.get("expectation_change_summary") or {}
    positive: list[str] = []
    negative: list[str] = []
    positive_evidence: list[dict[str, Any]] = []
    if trend.get("latest_growth") is not None and trend["latest_growth"] > 0:
        positive.append(f"Latest comparable revenue growth remains positive: "
                        f"{trend['latest_growth']:.1f}% ({trend.get('latest_period')})")
    if trend.get("state") == "DECELERATING":
        negative.append(f"Revenue growth slowed from "
                        f"{trend['previous_comparable_growth']:.1f}% to "
                        f"{trend['latest_growth']:.1f}%")
    latest_period = str(trend.get("latest_period") or "")
    fiscal_quarter = None
    if len(latest_period) >= 7:
        try:
            fiscal_quarter = f"Q{(int(latest_period[5:7]) - 1) // 3 + 1}_{latest_period[:4]}"
        except ValueError:
            pass
    for metric, label in (
        ("adjusted_eps_growth", "adjusted EPS"),
        ("adjusted_ebitda_growth", "adjusted EBITDA"),
        ("free_cash_flow_growth", "free cash flow"),
    ):
        fact = next((row for row in bundle.get("evidence_registry") or []
                     if row.get("metric") == metric
                     and row.get("field_state") == "AVAILABLE"
                     and row.get("source_type") in {"sec_filing", "company_release"}
                     and (row.get("metadata") or {}).get("fiscal_period") == fiscal_quarter
                     and _number(row.get("value")) is not None), None)
        if fact:
            positive.append(f"{fiscal_quarter} {label} {_number(fact['value']):+g}% YoY")
            positive_evidence.append({"metric": metric,
                                      "fiscal_period": fiscal_quarter,
                                      "source": fact.get("source_document")})
    guidance = ((bundle.get("forward_fundamentals") or {}).get("fields") or {}).get(
        "management_guidance") or []
    guidance_rows = guidance if isinstance(guidance, list) else [guidance]
    for guidance in guidance_rows:
        if not isinstance(guidance, dict) or not (
            guidance.get("metric") == "revenue_growth"
            and _number(guidance.get("growth_low_pct")) is not None
            and _number(guidance.get("growth_high_pct")) is not None
        ):
            continue
        low = _number(guidance["growth_low_pct"])
        high = _number(guidance["growth_high_pct"])
        label = (f"Official {guidance.get('period')} revenue-growth guidance: "
                 f"{low:g}-{high:g}%")
        if (trend.get("latest_growth") is not None
                and high < trend["latest_growth"]):
            negative.append(label + ", below the latest reported pace")
        else:
            positive.append(label)
    if derating.get("material_drawdown"):
        negative.append("Material price drawdown; cause and multiple compression unverified")
    momentum = _number(expectation.get("expectation_momentum"))
    if momentum is not None and momentum <= 0:
        negative.append("Consensus estimates are not currently rising")
    return {
        "positive": positive, "negative": negative,
        "positive_evidence": positive_evidence,
        "what_changed_recently": "Current-period fundamentals and estimate revisions rechecked",
        "what_market_appears_to_price": "UNVERIFIED",
        "next_confirmation_or_invalidation": "Next official results and guidance; verify derating cause",
    }
