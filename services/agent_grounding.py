"""Deterministic evidence validation for Opportunity-agent claims."""
from __future__ import annotations

from typing import Any


def evidence_index(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = payload.get("evidence_registry")
    if rows is None:
        bundle = payload.get("opportunity_research_bundle") or {}
        rows = bundle.get("evidence_registry")
    return {
        str(row.get("evidence_id")): row for row in (rows or [])
        if row.get("evidence_id")
    }


def validate_claims(claims: list[dict[str, Any]] | None,
                    evidence: dict[str, dict[str, Any]]) -> dict[str, Any]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for claim in claims or []:
        row = dict(claim)
        claim_type = str(row.get("claim_type") or "").upper()
        ids = [str(value) for value in row.get("evidence_ids") or []]
        missing = [value for value in ids if value not in evidence]
        unavailable = [
            value for value in ids if value in evidence
            and str(evidence[value].get("field_state")) != "AVAILABLE"
        ]
        if claim_type == "FACT" and (not ids or missing or unavailable):
            rejected.append({
                **row, "grounding_error": (
                    "FACT requires at least one AVAILABLE evidence_id"
                    if not ids else f"missing={missing}, unavailable={unavailable}"
                ),
            })
            continue
        if claim_type == "INFERENCE" and (missing or unavailable):
            rejected.append({**row, "grounding_error": "INFERENCE references unavailable evidence"})
            continue
        accepted.append(row)
    return {"accepted": accepted, "rejected": rejected,
            "grounded_fact_count": sum(row.get("claim_type") == "FACT" for row in accepted)}


def reconcile_revenue_acceleration(output: dict[str, Any], payload: dict[str, Any]) -> dict:
    if output.get("change_type") != "REVENUE_ACCELERATION":
        return output
    deterministic = (payload.get("candidate_pack") or {}).get("deterministic") or {}
    features = (deterministic.get("change_detector") or {}).get("features") or {}
    revenue = features.get("revenue") or {}
    current, prior = revenue.get("primary") or {}, revenue.get("prior_same_basis") or {}
    if not all(row.get("verified") is True and row.get("comparison_basis") == "YOY"
               and row.get("period_kind") == "QUARTER" for row in (current, prior)):
        return output
    latest_rate, prior_rate = current.get("growth_pct"), prior.get("growth_pct")
    if not all(type(rate) in {float, int} for rate in (latest_rate, prior_rate)):
        return output
    if not latest_rate <= prior_rate:
        return output
    return {
        **output, "change_type": "OTHER",
        "reasoning_summary": (
            f"Verified quarterly YoY revenue growth did not accelerate "
            f"({latest_rate:g}% versus {prior_rate:g}%). "
            + str(output.get("reasoning_summary") or "")
        )[:1200],
        "grounding": {**(output.get("grounding") or {}),
                      "change_type_correction": "YOY_REVENUE_NOT_ACCELERATING"},
    }


def enforce(output: dict[str, Any], payload: dict[str, Any], *,
            agent_name: str) -> dict[str, Any]:
    """Ignore unsupported claims and prevent them from strengthening a verdict."""
    if agent_name in {
        "emerging_discovery_analyst", "emerging_theme_mapper",
        "emerging_business_analyst",
    }:
        index = evidence_index(payload)
        sanitized = dict(output)
        rejected: list[str] = []

        def grounded_ids(values: list[Any] | None) -> list[str]:
            accepted = []
            for value in values or []:
                evidence_id = str(value)
                row = index.get(evidence_id)
                if row and str(row.get("field_state")) == "AVAILABLE":
                    accepted.append(evidence_id)
                else:
                    rejected.append(evidence_id)
            return list(dict.fromkeys(accepted))

        for key in ("evidence_ids", "counterevidence_ids"):
            if key in sanitized:
                sanitized[key] = grounded_ids(sanitized.get(key))
        if agent_name == "emerging_theme_mapper":
            themes = []
            for theme in sanitized.get("themes") or []:
                row = dict(theme)
                row["evidence_ids"] = grounded_ids(row.get("evidence_ids"))
                row["counterevidence_ids"] = grounded_ids(row.get("counterevidence_ids"))
                if not row["evidence_ids"]:
                    row["confidence"] = min(float(row.get("confidence") or 0), 40.0)
                themes.append(row)
            sanitized["themes"] = themes
        if agent_name == "emerging_business_analyst":
            milestones = []
            for milestone in sanitized.get("milestones") or []:
                row = dict(milestone)
                row["evidence_ids"] = grounded_ids(row.get("evidence_ids"))
                milestones.append(row)
            sanitized["milestones"] = milestones
            if rejected or not sanitized.get("evidence_ids"):
                if sanitized.get("decision") == "PROMOTE_TO_OPPORTUNITY":
                    sanitized["decision"] = "DEEP_RESEARCH"
                sanitized["evidence_quality_score"] = min(
                    float(sanitized.get("evidence_quality_score") or 0), 40.0
                )
        if agent_name == "emerging_discovery_analyst" and (
                rejected or not sanitized.get("evidence_ids")):
            if sanitized.get("business_change") == "YES":
                sanitized["business_change"] = "UNCLEAR"
            sanitized["causal_confidence"] = min(
                float(sanitized.get("causal_confidence") or 0), 40.0
            )
            sanitized["deeper_research_required"] = True
        sanitized["grounding"] = {
            "status": "PASS" if not rejected else "REJECTED_UNSUPPORTED_EVIDENCE_IDS",
            "rejected_evidence_ids": sorted(set(rejected)),
        }
        if agent_name == "emerging_discovery_analyst":
            return reconcile_revenue_acceleration(sanitized, payload)
        return sanitized
    if agent_name == "signal_review_agent":
        sanitized = dict(output)
        evidence_by_candidate: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        for candidate in payload.get("candidates") or []:
            key = (
                str(candidate.get("ticker") or "").upper(),
                str(candidate.get("mode") or "").lower(),
            )
            evidence = evidence_by_candidate.setdefault(key, {})
            for row in (candidate.get("review_bundle") or {}).get("evidence_registry") or []:
                if row.get("evidence_id"):
                    evidence[str(row["evidence_id"])] = row
        decisions = []
        for decision in output.get("decisions") or []:
            row = dict(decision)
            key = (
                str(row.get("ticker") or "").upper(),
                str(row.get("mode") or "").lower(),
            )
            evidence = evidence_by_candidate.get(key, {})
            result = validate_claims(row.get("claims"), evidence)
            row["claims"] = result["accepted"]
            row["grounding"] = {
                "status": "PASS" if not result["rejected"] else "REJECTED_UNSUPPORTED_FACTS",
                "rejected_claims": result["rejected"],
            }
            if result["rejected"] and str(
                    row.get("decision") or row.get("verdict") or "").lower() == "send":
                row["decision"] = "watch"
                row["adjusted_amount_usd"] = None
                row["adjusted_confidence"] = min(
                    float(row.get("adjusted_confidence") or 40), 40.0
                )
                row["reason"] = "Unsupported factual claim blocked SEND. " + str(
                    row.get("reason") or ""
                )
            decisions.append(row)
        sanitized["decisions"] = decisions
        return sanitized
    if not payload.get("grounding_required"):
        return output
    index = evidence_index(payload)
    result = validate_claims(output.get("claims"), index)
    sanitized = dict(output)
    sanitized["claims"] = result["accepted"]
    sanitized["grounding"] = {
        "status": "PASS" if not result["rejected"] else "REJECTED_UNSUPPORTED_FACTS",
        "rejected_claims": result["rejected"],
        "grounded_fact_count": result["grounded_fact_count"],
    }
    if result["rejected"]:
        if agent_name == "research_agent":
            sanitized["decision_support"] = "neutral"
        elif agent_name == "opportunity_catalyst_valuation" and sanitized.get("verdict") == "supports":
            sanitized["verdict"] = "neutral"
        sanitized["confidence"] = min(float(sanitized.get("confidence") or 0), 40.0)
    # Opportunity agents may return no factual claims when they only express a
    # scenario. That is allowed, but an empty claim set cannot strengthen the
    # deterministic investment case.
    if not result["accepted"] and agent_name == "opportunity_catalyst_valuation" \
            and sanitized.get("verdict") == "supports":
        sanitized["verdict"] = "neutral"
        sanitized["confidence"] = min(float(sanitized.get("confidence") or 0), 50.0)
    return sanitized
