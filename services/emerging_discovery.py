"""Evidence-first Emerging Business Discovery upstream of Opportunity.

This module can discover, triage, enrich and promote a falsifiable research
hypothesis.  It cannot create a trade signal, Armed Watch, transaction or
position size.  Promotion only writes a changed-ticker handoff consumed by the
existing Opportunity pipeline and all of its capital-safety gates.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Iterable

from services import (db, issuer_identity, opportunity_classification,
                      opportunity_evidence, sec_companyfacts, web_research_gateway)
from services import emerging_research_integrity as research_integrity
from services.agent_runner import AgentRunner


VERSION = "2.2"
RESEARCH_REFRESH_VERSION = "EBD-RESEARCH-REFRESH-v2"
PROMPT_VERSIONS = {
    "emerging_discovery_analyst": "2.2",
    "emerging_theme_mapper": "2.1",
    "emerging_business_analyst": "2.3",
}


def _emerging_model_versions() -> dict[str, str]:
    from services import llm_router
    task_types = {
        "emerging_discovery_analyst": "emerging_business_change_analysis",
        "emerging_theme_mapper": "emerging_theme_causal_analysis",
        "emerging_business_analyst": "emerging_business_thesis",
    }
    return {
        name: llm_router.select_route(
            llm_router.task_context(name, task_type)
        ).selected_model
        for name, task_type in task_types.items()
    }
DECISIONS = {"DROP", "WATCH", "DEEP_RESEARCH", "PROMOTE_TO_OPPORTUNITY"}
STATES = {
    "DISCOVERED", "TRIAGED", "THEME_VALIDATED", "BUSINESS_VALIDATED",
    "DEEP_RESEARCH", "WATCHLIST", "ENTRY_READY", "POSITION",
    "THESIS_MONITORING", "DROPPED", "COOLDOWN", "WATCH_FOR_RESET",
    "INVALIDATED",
}
TERMINAL_RESEARCH_STATES = {"DROPPED", "COOLDOWN", "INVALIDATED"}
ALLOWED_TRANSITIONS = {
    None: {"DISCOVERED"},
    "DISCOVERED": {"TRIAGED"},
    "TRIAGED": {"THEME_VALIDATED", "WATCHLIST", "WATCH_FOR_RESET", "DROPPED", "INVALIDATED"},
    "THEME_VALIDATED": {"BUSINESS_VALIDATED", "WATCHLIST", "DROPPED", "INVALIDATED"},
    "BUSINESS_VALIDATED": {"DEEP_RESEARCH", "WATCHLIST", "WATCH_FOR_RESET",
                           "DROPPED", "INVALIDATED"},
    "DEEP_RESEARCH": {"DEEP_RESEARCH", "WATCHLIST", "WATCH_FOR_RESET",
                      "DROPPED", "INVALIDATED", "TRIAGED"},
    "WATCHLIST": {"WATCHLIST", "DEEP_RESEARCH", "WATCH_FOR_RESET",
                  "DROPPED", "INVALIDATED", "TRIAGED"},
    "WATCH_FOR_RESET": {"WATCH_FOR_RESET", "WATCHLIST", "DEEP_RESEARCH",
                        "DROPPED", "INVALIDATED", "TRIAGED"},
    "DROPPED": {"COOLDOWN"},
    "COOLDOWN": {"COOLDOWN", "TRIAGED"},
    "INVALIDATED": {"INVALIDATED", "TRIAGED"},
    "ENTRY_READY": {"POSITION", "INVALIDATED", "THESIS_MONITORING"},
    "POSITION": {"THESIS_MONITORING", "INVALIDATED"},
    "THESIS_MONITORING": {"THESIS_MONITORING", "INVALIDATED"},
}
PRIMARY_TIERS = {"TIER_1", "TIER_2"}
MATERIAL_METRICS = {
    "revenue", "revenue_growth", "annual_recurring_revenue",
    "annual_recurring_revenue_growth", "net_new_arr", "subscription_revenue",
    "subscription_revenue_growth", "orders_current", "orders_growth",
    "backlog_current", "backlog_unfunded", "backlog_delivery_schedule",
    "backlog_cancellation_rights", "backlog_order_type", "backlog_segment_mix",
    "broker_dealer_funding", "pershing_clearing_funding",
    "cibc_convertible_funding", "revolver_availability", "short_term_financing",
    "regulatory_net_capital", "backlog_growth", "book_to_bill", "gross_margin",
    "operating_margin", "free_cash_flow", "operating_cash_flow", "cash",
    "debt", "total_assets", "total_liabilities", "guidance", "contract",
    "capacity", "customer_mix", "end_market",
    "acquisition", "regulatory_milestone", "trial_phase",
    "strategic_investment", "commercialization_stage", "customer_validation",
    "government_award", "share_count", "stock_based_compensation",
    "capital_expenditures", "working_capital", "debt_maturities",
    "post_period_capital_event",
    "customer_prepayments", "grants", "atm_remaining", "shelf_capacity",
    "funding_required_to_next_milestone", "funding_required_to_scale",
    "enterprise_value", "market_cap", "price_to_sales", "ev_to_revenue",
    "net_income", "equity", "shareholders_equity", "regulatory_capital", "net_capital",
    "client_assets", "funded_accounts", "net_new_assets", "advisory_revenue",
    "underwriting_revenue", "compensation_ratio", "organic_revenue_growth",
    "acquisition_revenue_contribution", "one_off_benefit", "tariff_refund",
}
PLAYBOOKS = {
    "ADVANCED_AIR_MOBILITY": {
        "terms": ("advanced air mobility", "electric vertical takeoff", "evtol", "urban air mobility",
                  "air taxi aircraft"),
        "metrics": ("regulatory_milestone", "commercialization_stage", "customer_validation",
                    "cash", "free_cash_flow", "share_count", "capital_expenditures"),
    },
    "SOLAR_EQUIPMENT": {
        "terms": ("solar tracker", "solar tracking", "photovoltaic tracking"),
        "metrics": ("revenue", "orders_current", "backlog_current", "gross_margin",
                    "operating_margin", "cash", "debt", "share_count"),
    },
    "ENVIRONMENTAL_INDUSTRIAL": {
        "terms": ("environmental industrial", "emissions control", "industrial air quality",
                  "environmental technologies", "pollution control equipment"),
        "metrics": ("revenue", "organic_revenue_growth", "acquisition_revenue_contribution",
                    "orders_current", "backlog_current", "operating_margin",
                    "free_cash_flow", "cash", "debt"),
    },
    "SPECIALTY_CHEMICALS": {
        "terms": ("specialty chemicals", "adhesive solutions", "specialty adhesives", "industrial adhesives",
                  "adhesives and sealants"),
        "metrics": ("revenue", "organic_revenue_growth", "acquisition_revenue_contribution",
                    "gross_margin", "operating_margin", "free_cash_flow", "cash", "debt"),
    },
    "DIGITAL_BROKERAGE": {
        "terms": ("digital brokerage", "digitalized securities brokerage",
                  "securities brokerage", "online brokerage", "retail brokerage platform",
                  "funded accounts", "wealth management platform",
                  "wealth management product distribution"),
        "metrics": ("revenue", "net_income", "client_assets", "funded_accounts",
                    "net_new_assets", "equity", "regulatory_capital", "share_count"),
    },
    "CAPITAL_MARKETS": {
        "terms": ("investment banking", "institutional brokerage", "capital markets advisory",
                  "public finance advisory", "institutional securities"),
        "metrics": ("revenue", "net_income", "advisory_revenue", "underwriting_revenue",
                    "compensation_ratio", "equity", "regulatory_capital", "share_count"),
    },
    "DIGITAL_CONSUMER_PLATFORM": {
        "terms": ("super app", "super-app", "ride-hailing", "ride hailing",
                  "food delivery", "mobility platform", "digital marketplace"),
        "metrics": ("revenue", "gross_merchandise_value", "monthly_transacting_users",
                    "operating_margin", "free_cash_flow", "cash", "debt"),
    },
    "SAAS_SECURITY": {
        # "Cloud" alone is not discriminative: consumer marketplaces,
        # mobility platforms and industrial issuers all describe cloud usage.
        "terms": ("software", "saas", "cyber", "cybersecurity", "cyber security"),
        "metrics": ("annual_recurring_revenue", "net_new_arr", "rpo",
                    "gross_margin", "free_cash_flow", "customer_validation"),
    },
    "COMMERCIAL_AEROSPACE": {
        "terms": ("commercial aerospace", "commercial transport", "commercial aircraft",
                  "cabin electrification", "seat motion", "ifec", "in-flight entertainment"),
        "metrics": ("revenue", "revenue_share", "book_to_bill", "backlog_current",
                    "backlog_conversion_12m_pct", "operating_margin", "free_cash_flow",
                    "customer_concentration"),
    },
    "DEFENSE": {
        "terms": ("defense", "military aircraft", "government contract"),
        "metrics": ("backlog_current", "government_award", "contract",
                    "commercialization_stage", "customer_concentration"),
    },
    "SPACE": {
        "terms": ("space", "satellite", "launch"),
        "metrics": ("backlog_current", "mission_success", "capacity", "capex",
                    "commercialization_stage"),
    },
    "SEMICONDUCTOR": {
        "terms": ("semiconductor", "chip", "wafer"),
        "metrics": ("design_win", "qualification", "capacity", "gross_margin",
                    "customer_concentration", "inventory"),
    },
    "INDUSTRIAL": {
        "terms": ("industrial", "manufacturing", "automation"),
        "metrics": ("capacity", "utilization", "book_to_bill", "backlog_current",
                    "working_capital", "capex", "operating_margin"),
    },
    "DIGITAL_ASSET_INFRASTRUCTURE": {
        # Research taxonomy only: this does not create a CORE allocation
        # sector or relax capital-permission gates for crypto-linked equities.
        "terms": ("bitcoin mining", "bitcoin miner", "digital asset mining",
                  "cryptocurrency mining", "hash rate", "hashrate"),
        "metrics": ("revenue", "capacity", "capital_expenditures",
                    "free_cash_flow", "cash", "debt", "share_count"),
    },
    "MINING": {
        "terms": ("mining", "minerals", "copper", "uranium", "gold"),
        "metrics": ("resource", "grade", "permit", "capex", "cash", "debt",
                    "commercialization_stage"),
    },
    "BIOTECH": {
        "terms": ("biotech", "clinical", "therapeutic", "pharmaceutical"),
        "metrics": ("trial_phase", "regulatory_milestone", "cash", "cash_runway_months",
                    "dilution", "partnership"),
    },
}


def _utc(value: datetime | None = None) -> datetime:
    current = value or datetime.now(timezone.utc)
    return current.replace(tzinfo=timezone.utc) if current.tzinfo is None \
        else current.astimezone(timezone.utc)


def _number(value: Any) -> float | None:
    if isinstance(value, dict):
        for key in ("committed_value", "value", "amount", "current"):
            if key in value:
                return _number(value.get(key))
        return None
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(str(value).replace(",", "").replace("%", "").strip())
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _parse_time(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return _utc(parsed)
    except (TypeError, ValueError):
        return None


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=True, default=str,
    ).encode("utf-8")).hexdigest()


def _compact_evidence(rows: Iterable[dict[str, Any]], limit: int = 100
                      ) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    unique: dict[str, dict[str, Any]] = {}
    anonymous = 0
    for source in rows:
        row = dict(source)
        key = str(row.get("evidence_id") or row.get("fingerprint") or "")
        if not key:
            anonymous += 1
            key = f"anonymous:{anonymous}"
        # Later rows are typically the just-refreshed SEC or web evidence and
        # must replace an older copy carrying the same evidence identity.
        unique[key] = row

    essential = {
        "revenue", "net_income", "gross_margin", "operating_margin",
        "operating_cash_flow", "capital_expenditures", "free_cash_flow",
        "cash", "debt", "share_count", "stockholders_equity",
    }
    state_rank = {
        "AVAILABLE": 5, "NOT_DISCLOSED": 4, "NOT_APPLICABLE": 3,
        "EXTRACTION_FAILED": 2, "UNAVAILABLE": 1,
    }
    tier_rank = {"TIER_1": 4, "TIER_2": 3, "TIER_3": 2, "TIER_4": 1}
    confidence_rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}

    def rank(row: dict[str, Any]) -> tuple[Any, ...]:
        stamp = _parse_time(row.get("period") or row.get("source_timestamp"))
        retrieved = _parse_time(row.get("retrieved_at"))
        return (
            state_rank.get(str(row.get("field_state") or "").upper(), 0),
            tier_rank.get(str(row.get("source_tier") or "").upper(), 0),
            int(str(row.get("provenance_status") or "").upper() == "VERIFIED"),
            int(str(row.get("freshness_status") or "").upper()
                not in {"STALE", "HISTORICAL", "UNAVAILABLE"}),
            confidence_rank.get(str(row.get("confidence") or "").upper(), 0),
            retrieved.timestamp() if retrieved else 0.0,
            stamp.timestamp() if stamp else 0.0,
        )

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in unique.values():
        metric = str(row.get("metric") or "__unclassified__")
        grouped.setdefault(metric, []).append(row)
    for values in grouped.values():
        values.sort(key=rank, reverse=True)

    # Round-robin preserves both breadth and comparable history.  The prior
    # first-N truncation could retain dozens of revenue observations while
    # silently dropping the latest cash, capex and share-count facts.
    metrics = sorted(
        grouped,
        key=lambda metric: (
            metric not in essential,
            tuple(-value if isinstance(value, (int, float)) else value
                  for value in rank(grouped[metric][0])),
            metric,
        ),
    )
    selected: list[dict[str, Any]] = []
    depth = 0
    while len(selected) < limit:
        added = False
        for metric in metrics:
            values = grouped[metric]
            if depth < len(values):
                selected.append(values[depth])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        depth += 1

    fields = (
        "evidence_id", "ticker", "issuer_id", "metric", "scope", "entity",
        "value", "unit", "period", "field_state", "source_type",
        "source_document", "source_section", "source_span", "source_timestamp",
        "retrieved_at", "freshness_status", "confidence", "source_tier",
        "evidence_kind", "provenance_status", "metadata",
    )
    return [
        {key: row.get(key) for key in fields if row.get(key) is not None}
        for row in selected
    ]


def _available(rows: Iterable[dict[str, Any]], metric: str | None = None
               ) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("field_state")) == "AVAILABLE"
            and (metric is None or str(row.get("metric")) == metric)]


def _series(rows: Iterable[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    selected: dict[str, tuple[tuple[int, int, int], dict[str, Any]]] = {}
    for row in _available(rows, metric):
        if metric in research_integrity.MONETARY_METRICS and row.get("scope") != "company":
            continue
        number = research_integrity.normalized_numeric(row)
        stamp = _parse_time(row.get("period"))
        if number is None or stamp is None:
            continue
        metadata = row.get("metadata") or {}
        status = str(metadata.get("reconciliation_status") or "")
        rank = (2 if status in {"VERIFIED", "DERIVED_VERIFIED"} else 0,
                1 if row.get("source_tier") == "TIER_1" else 0,
                1 if row.get("source_type") == "sec_filing" else 0)
        key = stamp.date().isoformat()
        item = {"value": number, "timestamp": stamp, "evidence_id": row.get("evidence_id")}
        if key not in selected or rank > selected[key][0]:
            selected[key] = (rank, item)
    return [selected[key][1] for key in sorted(selected)]


def _pct_change(current: float | None, previous: float | None) -> float | None:
    if current is None or previous in {None, 0}:
        return None
    return round((current / previous - 1.0) * 100.0, 2)


def change_detector(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    return research_integrity.change_detector(evidence)


def scale_mismatch(evidence: list[dict[str, Any]], *, market_cap: float | None = None
                   ) -> dict[str, Any]:
    revenue_series = research_integrity.typed_series(evidence, "revenue")
    annualized = []
    for observation in revenue_series:
        value, basis = research_integrity._annualized_observation_value(observation)
        if value is not None:
            annualized.append((observation, value, basis))
    denominator_observation, revenue, revenue_basis = (
        annualized[-1] if annualized else (None, None, "UNAVAILABLE")
    )
    candidates = []
    for row in _available(evidence):
        metric = str(row.get("metric") or "")
        if metric not in {"contract", "committed_contract_value", "government_award",
                          "backlog_current", "capacity"}:
            continue
        value = row.get("value")
        metadata = row.get("metadata") or {}
        committed = _number(metadata.get("committed_value"))
        if committed is None and isinstance(value, dict):
            committed = _number(value.get("committed_value"))
        headline = _number(metadata.get("headline_value"))
        if headline is None and isinstance(value, dict):
            headline = _number(value.get("headline_value"))
        if metric == "backlog_current" and committed is None:
            committed = _number(value)
        delivery_months = _number(metadata.get("delivery_period_months"))
        if metric == "backlog_current":
            comparability = "HIGH"
        elif delivery_months is not None and delivery_months <= 18:
            comparability = "HIGH"
        elif committed is not None:
            comparability = "MEDIUM"
        else:
            comparability = "LOW"
        ratio = round(committed / revenue, 3) if committed is not None and revenue else None
        candidates.append({
            "metric": metric, "committed_value": committed,
            "headline_value": headline, "evidence_id": row.get("evidence_id"),
            "committed_to_revenue": ratio,
            "committed_to_annualized_revenue": ratio,
            "committed_to_market_cap": round(committed / market_cap, 3)
                                       if committed is not None and market_cap else None,
            "headline_is_not_committed": headline is not None and committed is None,
            "delivery_period_months": delivery_months,
            "comparability": comparability,
        })
    valid_ratios = [
        float(row["committed_to_revenue"]) * (
            1.0 if row.get("comparability") == "HIGH" else 0.75
        )
        for row in candidates
        if row.get("committed_to_revenue") is not None
        and row.get("comparability") in {"HIGH", "MEDIUM"}
    ]
    score = min(max((max(valid_ratios) * 50 + 40) if valid_ratios else 0, 0), 100)
    return {
        "status": "AVAILABLE" if candidates else "UNAVAILABLE",
        "score": round(score, 1), "revenue_denominator": revenue,
        "revenue_denominator_basis": revenue_basis,
        "revenue_denominator_period": (
            denominator_observation.get("period_end") if denominator_observation else None
        ),
        "market_cap_denominator": market_cap, "observations": candidates,
        "headline_only_count": sum(row["headline_is_not_committed"] for row in candidates),
        "rule": "Committed value is compared with annualized period-matched revenue; headline ceilings are excluded.",
    }


_STAGE_TERMS = (
    (6, ("established production", "commercial scale", "scaled production")),
    (5, ("scale-up", "ramp production", "volume production", "repeat order")),
    (4, ("initial commercial", "first commercial", "purchase order", "initial order")),
    (3, ("qualification", "qualified", "design win", "validation complete")),
    (2, ("paid pilot", "pilot program", "field trial")),
    (1, ("prototype", "proof of concept", "proof-of-concept")),
)


def commercialization(evidence: list[dict[str, Any]], *,
                      maturity: dict[str, Any] | None = None,
                      playbook: dict[str, Any] | None = None) -> dict[str, Any]:
    best = 0
    evidence_ids = []
    signals = []
    for row in _available(evidence):
        text = " ".join(str(row.get(key) or "") for key in (
            "metric", "value", "source_span",
        )).casefold()
        for stage, terms in _STAGE_TERMS:
            matches = [term for term in terms if term in text]
            if matches:
                best = max(best, stage)
                signals.append({"stage": stage, "terms": matches,
                                "evidence_id": row.get("evidence_id")})
                if row.get("evidence_id"):
                    evidence_ids.append(str(row["evidence_id"]))
    maturity = maturity or {}
    playbook_name = str((playbook or {}).get("name") or "")
    maturity_label = str(maturity.get("label") or "")
    # Established operating companies do not revert to a prototype label merely
    # because a filing omitted commercialization vocabulary. Pre-commercial
    # playbooks remain evidence-driven so ancillary revenue cannot imply scale.
    if playbook_name not in {"ADVANCED_AIR_MOBILITY", "BIOTECH", "SPACE"}:
        maturity_stage = {
            "ESTABLISHED": 6, "TURNAROUND": 6, "SCALING": 5,
            "EARLY_COMMERCIAL": 4,
        }.get(maturity_label, 0)
        if maturity_stage > best:
            best = maturity_stage
            maturity_ids = [str(value) for value in maturity.get("evidence_ids") or [] if value]
            evidence_ids.extend(maturity_ids)
            signals.append({
                "stage": maturity_stage, "terms": ["business_maturity_override"],
                "evidence_id": maturity_ids[-1] if maturity_ids else None,
                "method": "PERIOD_TYPED_REVENUE_HISTORY",
            })
    labels = {
        0: "RESEARCH", 1: "PROTOTYPE", 2: "PILOT", 3: "QUALIFICATION",
        4: "INITIAL_COMMERCIAL", 5: "SCALE_UP", 6: "ESTABLISHED",
    }
    grounded = [row for row in signals if row.get("evidence_id")]
    confidence = "HIGH" if len(grounded) >= 2 else "MEDIUM" if grounded else "LOW"
    next_stage = min(best + 1, 6)
    requirements = {
        1: ["working prototype"], 2: ["paid pilot or field validation"],
        3: ["customer qualification"], 4: ["committed commercial order"],
        5: ["repeat orders and production capacity"],
        6: ["durable scaled revenue and margins"],
    }
    return {
        "stage": best, "current_stage": best, "previous_stage": None,
        "stage_changed_at": None, "stage_confidence": confidence,
        "label": labels[best], "signals": signals,
        "business_maturity": maturity_label or "UNVERIFIED",
        "playbook": playbook_name or "UNRESOLVED",
        "blocking_requirements": requirements.get(next_stage, []),
        "next_stage_requirements": requirements.get(next_stage, []),
        "evidence_ids": list(dict.fromkeys(evidence_ids)),
    }


def customer_validation(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    hierarchy = (
        (7, "DIVERSIFIED_EXPANSION", ("expanding customers", "diversified customers")),
        (6, "REPEAT_ORDER", ("repeat order", "follow-on order")),
        (5, "COMMITTED_MULTI_YEAR", ("multi-year contract", "non-cancellable")),
        (4, "INITIAL_ORDER", ("purchase order", "initial order")),
        (3, "PAID_PILOT", ("paid pilot",)), (2, "UNPAID_PILOT", ("pilot",)),
        (1, "MOU_LOI", ("memorandum of understanding", "letter of intent", "mou", "loi")),
    )
    best = (0, "NONE", None)
    for row in _available(evidence):
        text = f"{row.get('value')} {row.get('source_span')}".casefold()
        for score, label, terms in hierarchy:
            if score > best[0] and any(term in text for term in terms):
                best = (score, label, row.get("evidence_id"))
    return {"stage": best[0], "label": best[1],
            "evidence_ids": [best[2]] if best[2] else []}


def government_validation(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    observations = []
    for row in _available(evidence, "government_award"):
        value = row.get("value")
        ceiling = _number(value.get("ceiling_value")) if isinstance(value, dict) else None
        funded = _number(value.get("funded_value")) if isinstance(value, dict) else None
        committed = _number(value.get("committed_value")) if isinstance(value, dict) else None
        observations.append({
            "ceiling_value": ceiling, "funded_value": funded,
            "committed_value": committed, "evidence_id": row.get("evidence_id"),
            "validation_level": "FUNDED" if funded not in {None, 0} else
                                "COMMITTED" if committed not in {None, 0} else
                                "CEILING_ONLY" if ceiling not in {None, 0} else "UNRESOLVED",
        })
    best = next((level for level in ("FUNDED", "COMMITTED", "CEILING_ONLY", "UNRESOLVED")
                 if any(row["validation_level"] == level for row in observations)), "NONE")
    return {"status": best, "observations": observations,
            "ceiling_is_not_revenue": True,
            "evidence_ids": [row["evidence_id"] for row in observations
                             if row.get("evidence_id")]}


def tam_accessibility(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    fields = {}
    evidence_ids = []
    aliases = {
        "headline_tam": {"tam", "total_addressable_market", "headline_tam"},
        "serviceable_market": {"serviceable_market", "sam"},
        "capacity": {"capacity", "production_capacity"},
        "distribution": {"distribution", "sales_channels"},
        "addressable_revenue": {"incremental_addressable_revenue"},
    }
    for name, metrics in aliases.items():
        rows = [row for row in _available(evidence) if str(row.get("metric")) in metrics]
        if rows:
            fields[name] = rows[-1].get("value")
            evidence_ids.extend(str(row["evidence_id"]) for row in rows if row.get("evidence_id"))
    accessible = all(name in fields for name in ("serviceable_market", "capacity", "distribution"))
    return {
        "status": "ACCESSIBLE_PATH_EVIDENCED" if accessible else
                  "HEADLINE_ONLY" if "headline_tam" in fields else "UNAVAILABLE",
        "fields": fields, "headline_tam_is_not_accessible_tam": True,
        "evidence_ids": list(dict.fromkeys(evidence_ids)),
    }


def management_credibility(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    promises, achieved, missed = [], [], []
    for row in _available(evidence):
        text = f"{row.get('metric')} {row.get('value')} {row.get('source_span')}".casefold()
        target = None
        if any(term in text for term in ("expects to", "target by", "guidance", "committed to")):
            target = promises
        if any(term in text for term in ("achieved", "completed", "delivered on")):
            target = achieved
        if any(term in text for term in ("missed", "delayed", "pushed out", "guidance cut")):
            target = missed
        if target is not None and row.get("evidence_id"):
            target.append(str(row["evidence_id"]))
    denominator = len(achieved) + len(missed)
    hit_rate = round(len(achieved) / denominator * 100, 1) if denominator else None
    return {
        "status": "AVAILABLE" if promises or denominator else "UNAVAILABLE",
        "promise_count": len(promises), "achieved_count": len(achieved),
        "missed_count": len(missed), "historical_hit_rate_pct": hit_rate,
        "evidence_ids": list(dict.fromkeys(promises + achieved + missed)),
    }


def ownership_validation(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    open_market, planned, institutional = [], [], []
    for row in _available(evidence):
        metric = str(row.get("metric") or "")
        value = row.get("value")
        text = f"{value} {row.get('source_span')}".casefold()
        if metric in {"insider_transaction", "form4"}:
            planned_trade = (isinstance(value, dict) and bool(value.get("is_10b5_1"))) \
                or "10b5-1" in text
            transaction = planned if planned_trade else open_market
            if row.get("evidence_id"):
                transaction.append(str(row["evidence_id"]))
        if metric in {"institutional_ownership", "institutional_position_change"} \
                and row.get("evidence_id"):
            institutional.append(str(row["evidence_id"]))
    return {
        "open_market_insider_evidence_ids": open_market,
        "planned_10b5_1_evidence_ids": planned,
        "institutional_curve_evidence_ids": institutional,
        "open_market_is_stronger_than_planned": True,
    }


def acquisition_optionality(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in _available(evidence) if str(row.get("metric")) in {
        "strategic_investment", "acquisition_interest", "partnership", "acquisition",
    }]
    return {
        "status": "OPTIONAL_CONTEXT" if rows else "UNAVAILABLE",
        "evidence_ids": [str(row["evidence_id"]) for row in rows if row.get("evidence_id")],
        "may_not_be_primary_thesis": True,
    }


def milestone_graph(commercial: dict[str, Any], customers: dict[str, Any],
                    quality: dict[str, Any]) -> dict[str, Any]:
    stage = int(commercial.get("stage") or 0)
    labels = {
        1: "PROTOTYPE", 2: "PILOT", 3: "QUALIFICATION", 4: "INITIAL_COMMERCIAL",
        5: "SCALE_UP", 6: "ESTABLISHED",
    }
    next_stage = min(stage + 1, 6)
    evidence_ids = list(dict.fromkeys(
        list(commercial.get("evidence_ids") or []) + list(customers.get("evidence_ids") or [])
    ))
    base_probability = 35 + stage * 7 + min(int(customers.get("stage") or 0) * 3, 15)
    if quality.get("confidence") == "LOW":
        base_probability = min(base_probability, 45)
    milestones = [] if stage >= 6 else [{
        "milestone_id": f"COMMERCIAL_STAGE_{next_stage}",
        "description": f"Advance from {commercial.get('label')} to {labels[next_stage]}",
        "status": "PENDING", "probability": min(float(base_probability), 85.0),
        "expected_by": None, "dependencies": ["customer validation", "financing capacity"],
        "evidence_ids": evidence_ids,
    }]
    return {"current_stage": stage, "milestones": milestones,
            "probabilities_are_research_estimates": True}


def contradiction_detector(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    rows = _available(evidence)

    def traits(row: dict[str, Any]) -> tuple[str, float | None, str, bool, bool]:
        metric = str(row.get("metric") or "")
        value = _number(row.get("value"))
        text = f"{metric} {row.get('value')} {row.get('source_span')}".casefold()
        is_claim = metric in {"guidance", "management_claim", "production_timeline"} \
            or any(term in text for term in ("expects to", "on schedule", "on track", "target by"))
        is_negative = (
            any(term in text for term in (
                "delayed", "missed", "pushed out", "guidance cut", "cancelled",
                "deterioration", "impairment", "below plan",
            ))
            or (value is not None and "growth" in metric and value < 0)
        )
        return metric, value, text, is_claim, is_negative

    management_claims = [
        str(row["evidence_id"]) for row in rows
        if row.get("evidence_id") and traits(row)[3] and not traits(row)[4]
    ]
    supports, direct_conflicts, mixed_negatives = [], [], []
    for row in rows:
        metric, value, text, is_claim, is_negative = traits(row)
        evidence_id = str(row.get("evidence_id") or "")
        if not evidence_id:
            continue
        is_observable_support = any(term in text for term in (
            "achieved", "completed", "delivered", "repeat order", "qualified",
        )) or metric in {"revenue", "backlog_current", "orders_current", "free_cash_flow"}
        direct_conflict = metric in {"guidance_miss", "milestone_status"} or any(
            term in text for term in (
                "delayed", "missed", "pushed out", "guidance cut", "cancelled",
                "below plan", "off schedule", "target withdrawn",
            )
        )
        if is_negative:
            if management_claims and direct_conflict:
                direct_conflicts.append(evidence_id)
            else:
                mixed_negatives.append(evidence_id)
        elif is_observable_support:
            supports.append(evidence_id)
    # A weak quarter alongside unrelated good facts is MIXED, not a proven
    # contradiction. Capital blocking requires a claim-vs-observation conflict.
    contradictory = bool(management_claims and direct_conflicts)
    status = "CONTRADICTORY" if contradictory else \
        "MIXED" if direct_conflicts or mixed_negatives else \
        "CONFIRMED" if supports else "UNAVAILABLE"
    severity = min(len(direct_conflicts) * 35 + len(mixed_negatives) * 12, 100)
    return {
        "status": status, "management_claim_evidence_ids": management_claims,
        "positive_evidence_ids": list(dict.fromkeys(supports)),
        "counterevidence_ids": list(dict.fromkeys(direct_conflicts + mixed_negatives)),
        "severity": severity,
        "unresolved_questions": (["Management claim conflicts with observed outcome."]
                                 if contradictory else []),
        "capital_block": contradictory and severity >= 60,
    }


def financing_and_dilution(evidence: list[dict[str, Any]], *,
                           current_price: float | None = None) -> dict[str, Any]:
    latest = {}
    evidence_ids = []
    revenue_series = _series(evidence, "revenue")
    financial_period = revenue_series[-1]["timestamp"] if revenue_series else None
    stale_financial_fields: list[str] = []
    for metric in ("cash", "debt", "free_cash_flow", "operating_cash_flow",
                   "capital_expenditures", "share_count", "stock_based_compensation",
                   "revenue", "working_capital", "debt_maturities", "grants",
                   "customer_prepayments", "atm_remaining", "shelf_capacity",
                   "funding_required_to_next_milestone", "funding_required_to_scale"):
        values = _series(evidence, metric)
        if values:
            if metric in {"cash", "debt", "free_cash_flow", "operating_cash_flow",
                          "capital_expenditures"} and financial_period and \
                    values[-1]["timestamp"] < financial_period:
                stale_financial_fields.append(metric)
                continue
            latest[metric] = values[-1]["value"]
            evidence_ids.append(values[-1].get("evidence_id"))
    cash = latest.get("cash")
    fcf = latest.get("free_cash_flow")
    fcf_observations = research_integrity.typed_series(evidence, "free_cash_flow")
    annualized_fcf, annualized_fcf_basis = research_integrity._annualized_observation_value(
        fcf_observations[-1] if fcf_observations and "free_cash_flow" not in stale_financial_fields
        else None
    )
    annual_burn = abs(float(annualized_fcf)) if annualized_fcf is not None \
        and float(annualized_fcf) < 0 else 0.0
    runway = round(float(cash) / annual_burn * 12, 1) \
        if cash is not None and annual_burn > 0 else None
    shares = _series(evidence, "share_count")
    dilution = _pct_change(shares[-1]["value"], shares[-2]["value"]) if len(shares) >= 2 else None
    sbc_ratio = (latest.get("stock_based_compensation") / latest["revenue"] * 100
                 if latest.get("stock_based_compensation") is not None and latest.get("revenue") else None)
    explicit_next = latest.get("funding_required_to_next_milestone")
    explicit_scale = latest.get("funding_required_to_scale")
    # Reported FCF already deducts capital expenditure; counting it again
    # fabricates a funding gap. When FCF is unavailable, capex remains an
    # independently visible cash need rather than silently disappearing.
    committed_outflows = max(float(latest.get("debt_maturities") or 0), 0)
    if annualized_fcf is None:
        committed_outflows += max(float(latest.get("capital_expenditures") or 0), 0)
    committed_offsets = sum(max(float(latest.get(metric) or 0), 0) for metric in (
        "grants", "customer_prepayments",
    ))
    derived_next_need = max(annual_burn + committed_outflows - committed_offsets, 0.0)
    gap_to_next = (
        max(float(explicit_next) - float(cash or 0), 0.0)
        if explicit_next is not None else
        max(derived_next_need - float(cash or 0), 0.0)
        if cash is not None and (annual_burn or committed_outflows) else None
    )
    gap_to_scale = (
        max(float(explicit_scale) - float(cash or 0), 0.0)
        if explicit_scale is not None else None
    )
    funding_gap = bool(
        (runway is not None and runway < 12)
        or (gap_to_next is not None and gap_to_next > 0)
    )
    share_count = shares[-1]["value"] if shares else None
    base_new_shares = (
        gap_to_next / current_price
        if share_count is not None and gap_to_next not in {None, 0}
        and current_price not in {None, 0} else 0.0 if share_count is not None else None
    )
    bear_gap = gap_to_scale if gap_to_scale is not None else gap_to_next
    bear_new_shares = (
        bear_gap / current_price
        if share_count is not None and bear_gap not in {None, 0}
        and current_price not in {None, 0} else base_new_shares
    )
    scenarios = {
        "bear_share_count": round(share_count + bear_new_shares, 2)
                            if share_count is not None and bear_new_shares is not None else None,
        "base_share_count": round(share_count + base_new_shares, 2)
                            if share_count is not None and base_new_shares is not None else None,
        "bull_share_count": share_count,
        "method": "funding_gap_divided_by_current_price" if current_price else
                  "UNAVAILABLE_WITHOUT_PRICE_OR_GAP",
    }
    financing_dependency = None
    if gap_to_next is not None and cash is not None:
        financing_dependency = min(max(gap_to_next / max(float(cash), 1.0) * 50, 0), 100)
    available_sources = []
    if latest.get("atm_remaining"):
        available_sources.append("ATM")
    if latest.get("shelf_capacity"):
        available_sources.append("SHELF")
    if latest.get("grants"):
        available_sources.append("GRANTS")
    if latest.get("customer_prepayments"):
        available_sources.append("CUSTOMER_PREPAYMENTS")
    return {
        "status": "AVAILABLE" if latest else "UNAVAILABLE", "latest": latest,
        "financial_period": financial_period.date().isoformat() if financial_period else None,
        "stale_financial_fields": stale_financial_fields,
        "cash_runway_months": runway, "share_count_growth_pct": dilution,
        "annualized_free_cash_flow": annualized_fcf,
        "annualized_free_cash_flow_basis": annualized_fcf_basis,
        "sbc_to_revenue_pct": round(sbc_ratio, 2) if sbc_ratio is not None else None,
        "funding_gap_before_milestone": funding_gap,
        "funding_gap_to_next_major_milestone": gap_to_next,
        "funding_gap_to_scale": gap_to_scale,
        "financing_dependency_score": round(financing_dependency, 1)
                                      if financing_dependency is not None else None,
        "available_financing_sources": available_sources,
        "forward_dilution_scenarios": scenarios,
        "hard_block": bool(funding_gap or (dilution is not None and dilution > 35)),
        "evidence_ids": [value for value in evidence_ids if value],
    }


def anti_shitco(evidence: list[dict[str, Any]], financing: dict[str, Any], *,
                hard_flags: Iterable[str] | None = None) -> dict[str, Any]:
    flags = []
    terms = {
        "ATM_ACTIVE": ("at-the-market", "atm offering"),
        "GOING_CONCERN": ("going concern",),
        "REVERSE_SPLIT": ("reverse stock split", "reverse split"),
        "AUDITOR_ISSUE": ("auditor resignation", "material weakness"),
        "RELATED_PARTY": ("related party",),
        "SERIAL_PIVOT": ("changed our business focus", "strategic pivot", "new corporate focus"),
        "PROMOTIONAL_LANGUAGE": ("transformational opportunity", "unlimited potential"),
    }
    for row in evidence:
        text = f"{row.get('value')} {row.get('source_span')}".casefold()
        for flag, words in terms.items():
            if any(word in text for word in words):
                flags.append({"flag": flag, "evidence_id": row.get("evidence_id")})
    if (financing.get("sbc_to_revenue_pct") or 0) > 30:
        flags.append({"flag": "EXCESSIVE_SBC", "evidence_id": None})
    if (financing.get("share_count_growth_pct") or 0) > 25:
        flags.append({"flag": "CHRONIC_DILUTION", "evidence_id": None})
    for row in _available(evidence, "customer_concentration"):
        concentration = _number(row.get("value"))
        if concentration is not None and concentration > 50:
            flags.append({"flag": "EXTREME_CUSTOMER_CONCENTRATION",
                          "evidence_id": row.get("evidence_id")})
    severe = set(hard_flags or {"GOING_CONCERN", "REVERSE_SPLIT", "AUDITOR_ISSUE"})
    return {"flags": flags, "severe": any(row["flag"] in severe for row in flags),
            "hard_block": any(row["flag"] in severe for row in flags)
                          or bool(financing.get("hard_block")),
            "hard_stop_flags": sorted(severe)}


def evidence_quality(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    return research_integrity.evidence_quality(evidence)


def expectations_gap(conn: Any, ticker: str, change: dict[str, Any], quote: dict[str, Any],
                     evidence: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    packet = research_integrity.expectations_packet(conn, ticker, evidence or [], quote)
    return research_integrity.score_expectations_gap(
        packet, float(change.get("score") or 0)
    )


def market_awareness(conn: Any, ticker: str, triggers: list[dict[str, Any]],
                     quote: dict[str, Any]) -> dict[str, Any]:
    revision = db.latest_opportunity_revision_state(conn, ticker) or {}
    analyst_events = db.opportunity_expectation_events(conn, ticker, limit=50)
    independent_sources = {
        str(row.get("source") or "") for row in triggers
        if str(row.get("source") or "").lower() not in {"sec", "sec edgar", "company ir"}
    }
    price_response = abs(float(_number(quote.get("return_20d_pct")) or 0))
    score = min(len(analyst_events) * 6 + len(independent_sources) * 8 + price_response, 100)
    return {
        "score": round(score, 1),
        "status": "HIGH" if score >= 70 else "MEDIUM" if score >= 40 else "LOW",
        "analyst_action_count": len(analyst_events),
        "independent_source_count": len(independent_sources),
        "price_response_20d_abs_pct": price_response,
        "expectation_feed_available": bool(revision),
    }


def freshness(evidence: list[dict[str, Any]], quote: dict[str, Any], *, now: datetime
              ) -> dict[str, Any]:
    return research_integrity.freshness(evidence, quote, now=now)


def _playbook(universe: dict[str, Any], classification: dict[str, Any],
              evidence: list[dict[str, Any]]) -> dict[str, Any]:
    classification_text = " ".join(str(value or "") for value in (
        classification.get("sector"), classification.get("industry"),
        classification.get("primary_theme"),
    )).casefold()
    text = " ".join(str(value or "") for value in (
        universe.get("company_name"), classification.get("sector"),
        classification.get("industry"), classification.get("primary_theme"),
        " ".join(str(row.get("source_span") or "")[:250] for row in evidence[:30]),
    )).casefold()
    mix = research_integrity.segment_mix(evidence)
    weighted_drivers = [row for row in (
        mix.get("primary_driver"), mix.get("secondary_driver"), mix.get("emerging_driver")
    ) if row]
    primary_driver_text = str(
        (mix.get("primary_driver") or {}).get("driver") or ""
    ).casefold()
    classification_reliable = (
        str(classification.get("status") or "").upper() == "AVAILABLE"
        and str(classification.get("confidence") or "").upper() in {"HIGH", "MEDIUM"}
        and not classification.get("conflicts")
    )
    weighted_text = " ".join(
        str(row.get("driver") or "") for row in weighted_drivers
    ).casefold()
    selected = "GENERAL_OPERATING_COMPANY"
    metrics: tuple[str, ...] = ("revenue", "gross_margin", "free_cash_flow", "cash", "debt")

    def term_matches(haystack: str, term: str) -> bool:
        haystack = re.sub(r"[^a-z0-9]+", " ", haystack.casefold()).strip()
        term = re.sub(r"[^a-z0-9]+", " ", term.casefold()).strip()
        return re.search(
            rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])",
            haystack,
        ) is not None

    for name, spec in PLAYBOOKS.items():
        searchable = text
        # Aerospace descriptions routinely say "aerospace and defense" even
        # when commercial transport supplies most revenue. Resolve these two
        # playbooks only from weighted segment/end-market evidence.
        if name in {"COMMERCIAL_AEROSPACE", "DEFENSE"}:
            if mix.get("status") != "AVAILABLE":
                continue
            searchable = primary_driver_text
        matched_terms = [
            term for term in spec["terms"] if term_matches(searchable, term)
        ]
        if name == "SAAS_SECURITY" and matched_terms:
            strong_match = any(term.casefold() != "software" for term in matched_terms)
            classified_as_software = classification_reliable and any(
                term_matches(classification_text, term)
                for term in ("software", "saas", "cyber", "cybersecurity")
            )
            if not strong_match and not classified_as_software:
                continue
        if matched_terms:
            selected, metrics = name, spec["metrics"]
            break
    aliases = {
        "capex": {"capex", "capital_expenditures"},
        "capital_expenditures": {"capex", "capital_expenditures"},
        "equity": {"equity", "shareholders_equity", "stockholders_equity"},
        "gross_margin": {"gross_margin", "operating_margin"},
        "operating_margin": {"operating_margin", "gross_margin"},
        "capacity": {"capacity", "operating_capacity", "production_capacity"},
    }
    available_metrics = {str(row.get("metric")) for row in _available(evidence)}
    not_disclosed = {
        str(row.get("metric")) for row in evidence
        if str(row.get("field_state") or "").upper() == "NOT_DISCLOSED"
        and str(row.get("source_tier") or "").upper() == "TIER_1"
        and str(row.get("source_type") or "").lower() in {
            "sec_filing", "company_release", "company_ir", "official_document",
        }
    }

    def is_available(metric: str) -> bool:
        return bool(aliases.get(metric, {metric}).intersection(available_metrics))

    def is_not_disclosed(metric: str) -> bool:
        # Capital-critical fields remain unresolved until structured facts and
        # a primary filing support the absence. A single document omission is
        # not enough to conclude that cash, debt or FCF is unavailable.
        return metric not in {"cash", "debt", "free_cash_flow"} and bool(
            aliases.get(metric, {metric}).intersection(not_disclosed)
        )

    missing_metrics = [metric for metric in metrics if not is_available(metric)]
    not_disclosed_metrics = [
        metric for metric in missing_metrics if is_not_disclosed(metric)
    ]
    unresolved_metrics = [
        metric for metric in missing_metrics if metric not in not_disclosed_metrics
    ]
    return {"name": selected, "required_metrics": list(metrics),
            "missing_metrics": unresolved_metrics,
            "not_disclosed_metrics": not_disclosed_metrics,
            "available_metrics": [metric for metric in metrics if is_available(metric)],
            "classification_basis": (
                "WEIGHTED_REVENUE_MIX" if selected in {"COMMERCIAL_AEROSPACE", "DEFENSE"}
                else "BUSINESS_EVIDENCE"
            ),
            "primary_driver": mix.get("primary_driver"),
            "secondary_driver": mix.get("secondary_driver"),
            "emerging_driver": mix.get("emerging_driver"),
            "weighted_driver_text": weighted_text or None,
            "theme_confidence": "HIGH" if selected in {
                "COMMERCIAL_AEROSPACE", "DEFENSE"
            } else "UNRESOLVED" if "aerospace" in text and mix.get("status") != "AVAILABLE"
            else "MEDIUM"}


def _research_completeness(identity: dict[str, Any], quality: dict[str, Any],
                           playbook: dict[str, Any], financing: dict[str, Any],
                           classification: dict[str, Any]) -> dict[str, Any]:
    gaps = []
    if identity.get("status") not in {"RESOLVED", "VERIFIED"} or not identity.get("issuer_id"):
        gaps.append({"field": "company_identity", "gap_class": "ENTITY_MAPPING_MISS",
                     "required_for_capital": True, "reason": "issuer identity unresolved"})
    if not classification.get("sector"):
        gaps.append({
            "field": "portfolio_sector_mapping", "gap_class": "NOT_APPLICABLE",
            "required_for_capital": True,
            "reason": (
                "the research theme is classified, but no approved CORE allocation bucket "
                "applies; downstream Opportunity must map exposure before capital review"
            ),
        })
    field_map = {
        "revenue": "latest_revenue", "gross_margin": "gross_or_operating_margin",
        "operating_margin": "gross_or_operating_margin", "free_cash_flow": "free_cash_flow",
        "cash": "cash", "debt": "debt", "capex": "capital_expenditures",
        "capital_expenditures": "capital_expenditures",
        "capacity": "operating_capacity", "share_count": "share_count_and_dilution",
        "net_income": "net_income", "client_assets": "client_assets",
        "funded_accounts": "funded_accounts", "net_new_assets": "net_new_assets",
        "equity": "shareholders_equity", "regulatory_capital": "regulatory_capital",
        "advisory_revenue": "advisory_revenue",
        "underwriting_revenue": "underwriting_revenue",
        "compensation_ratio": "compensation_ratio",
    }
    for metric in playbook.get("missing_metrics") or []:
        field = field_map.get(metric, "latest_company_evidence")
        gaps.append({"field": field, "metric": metric, "gap_class": "DOCUMENT_MISS",
                     "required_for_capital": metric in {"cash", "debt", "free_cash_flow"},
                     "reason": f"{playbook['name']} playbook metric not available"})
    for metric in playbook.get("not_disclosed_metrics") or []:
        field = field_map.get(metric, "latest_company_evidence")
        gaps.append({
            "field": field, "metric": metric, "gap_class": "TRULY_NOT_DISCLOSED",
            "required_for_capital": False,
            "reason": (
                f"{playbook['name']} playbook metric was not disclosed in the "
                "reviewed current first-party documents"
            ),
        })
    if financing.get("status") == "UNAVAILABLE":
        gaps.append({"field": "cash", "gap_class": "DOCUMENT_MISS",
                     "required_for_capital": True, "reason": "survivability evidence missing"})
    identity_points = 15 if identity.get("issuer_id") else 0
    classification_points = 10 if classification.get("sector") else \
        6 if classification.get("industry") and classification.get("primary_theme") else 0
    evidence_points = min(float(quality.get("score") or 0) * 0.55, 55)
    uncovered = len(playbook.get("missing_metrics") or []) + len(
        playbook.get("not_disclosed_metrics") or []
    )
    coverage = len(playbook.get("required_metrics") or []) - uncovered
    playbook_points = 20 * coverage / max(len(playbook.get("required_metrics") or []), 1)
    score = round(identity_points + classification_points + evidence_points + playbook_points, 1)
    return {"score": min(score, 100.0), "confidence": "HIGH" if score >= 80 else
            "MEDIUM" if score >= 60 else "LOW", "gap_audit": gaps}


def _quote_dict(quote: Any) -> dict[str, Any]:
    if quote is None:
        return {}
    if isinstance(quote, dict):
        return dict(quote)
    if hasattr(quote, "as_dict"):
        return quote.as_dict()
    return {key: getattr(quote, key, None) for key in (
        "ticker", "ok", "price", "market_as_of", "as_of", "rsi", "ma20", "ma50",
        "ma200", "drawdown_pct", "return_20d_pct", "volume_ratio", "avg_dollar_volume",
        "return_3m_pct", "return_6m_pct", "return_1y_pct",
        "market_cap",
        "industry", "business_description",
    )}


def _historical_quote(provider: Any, ticker: str, as_of: datetime) -> dict[str, Any]:
    """Build a quote only from bars at or before ``as_of``; never use live price."""
    if provider is None or not hasattr(provider, "get_ohlc_history"):
        return {"ticker": ticker, "ok": False,
                "historical_status": "PROVIDER_NO_HISTORICAL_BARS"}
    try:
        frame = provider.get_ohlc_history(ticker, use_cache=True)
    except Exception as exc:
        return {"ticker": ticker, "ok": False,
                "historical_status": "HISTORICAL_FETCH_FAILED", "error": str(exc)[:300]}
    if frame is None or getattr(frame, "empty", True):
        return {"ticker": ticker, "ok": False,
                "historical_status": "HISTORICAL_BARS_UNAVAILABLE"}
    rows = []
    for stamp, row in frame.iterrows():
        parsed = _parse_time(stamp)
        if parsed is not None and parsed <= as_of:
            rows.append((parsed, row))
    if not rows:
        return {"ticker": ticker, "ok": False,
                "historical_status": "NO_BAR_AT_OR_BEFORE_AS_OF"}
    rows.sort(key=lambda item: item[0])
    latest_at, latest = rows[-1]
    closes = [float(item[1]["close"]) for item in rows if _number(item[1].get("close")) is not None]
    volumes = [float(item[1].get("volume") or 0) for item in rows[-20:]]
    price = float(latest["close"])
    return_20d = ((price / closes[-21] - 1) * 100) if len(closes) >= 21 else None
    trailing_year = rows[-252:]
    return {
        "ticker": ticker, "ok": True, "price": price,
        "market_as_of": latest_at.isoformat(timespec="seconds"),
        "as_of": as_of.isoformat(timespec="seconds"),
        "return_20d_pct": round(return_20d, 2) if return_20d is not None else None,
        "high_52w": max(float(item[1]["high"]) for item in trailing_year),
        "low_52w": min(float(item[1]["low"]) for item in trailing_year),
        "avg_dollar_volume": round(sum(volumes) / len(volumes) * price, 2)
                             if volumes else None,
        "historical_status": "POINT_IN_TIME",
    }


def _path_drawdown(provider: Any, ticker: str, start: datetime,
                   end: datetime) -> float | None:
    if provider is None or not hasattr(provider, "get_ohlc_history"):
        return None
    try:
        frame = provider.get_ohlc_history(ticker, use_cache=True)
    except Exception:
        return None
    if frame is None or getattr(frame, "empty", True):
        return None
    closes = []
    for stamp, row in frame.iterrows():
        parsed = _parse_time(stamp)
        value = _number(row.get("close"))
        if parsed is not None and start <= parsed <= end and value is not None:
            closes.append(float(value))
    if not closes:
        return None
    peak = closes[0]
    maximum_drawdown = 0.0
    for value in closes:
        peak = max(peak, value)
        maximum_drawdown = min(maximum_drawdown, value / peak - 1.0)
    return round(maximum_drawdown * 100.0, 2)


def _strict_historical_identity(ticker: str, universe: dict[str, Any]) -> dict[str, Any]:
    issuer_id = universe.get("issuer_id")
    security_id = universe.get("canonical_id")
    status = "VERIFIED" if issuer_id and security_id else "UNRESOLVED"
    return {
        "status": status, "identity_valid": status == "VERIFIED",
        "requested_symbol": ticker, "resolved_symbol": ticker,
        "issuer_id": issuer_id, "security_id": security_id,
        "resolution_reason": "point-in-time universe snapshot",
        "issuer": {"issuer_id": issuer_id, "common_name": universe.get("company_name")},
        "resolved_security": {
            "security_id": security_id, "ticker": ticker,
            "exchange": universe.get("exchange"),
            "security_type": universe.get("security_type"),
        },
    }


def _verified_filing_publication_overrides(root: str | Path, *,
                                           as_of: datetime) -> dict[str, dict[str, Any]]:
    path = Path(root) / "data" / "sec_filing_publication_corrections.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if data.get("schema_version") != "SEC-FILING-PUBLICATION-CORRECTIONS-v1":
        return {}
    output = {}
    for row in data.get("records") or []:
        if not isinstance(row, dict):
            continue
        source = str(row.get("document_url") or "")
        index = str(row.get("filing_index_url") or "")
        accession = str(row.get("accession") or "")
        try:
            verified = _parse_time(row.get("verified_at"))
            filed = _parse_time(row.get("filed_at"))
        except (TypeError, ValueError):
            continue
        source_match = re.match(
            r"https://www\.sec\.gov/Archives/edgar/data/(\d+)/(\d{18})/",
            source, re.I,
        )
        if (not source_match or not index.startswith(
                "https://www.sec.gov/Archives/edgar/data/")
                or source_match.group(2) != accession.replace("-", "")
                or not verified or verified > as_of
                or not filed or filed > as_of):
            continue
        output[source] = row
    return output


def _cached_quarterly_release_evidence(
        conn: Any, ticker: str, *, as_of: datetime, structured_end: str,
        issuer_id: str | None = None,
        publication_overrides: dict[str, dict[str, Any]] | None = None
        ) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    point = as_of.isoformat(timespec="seconds")
    documents = db.opportunity_recent_documents(
        conn, ticker, as_of=point, limit=32)
    # Older primary records may not have been fetched recently; retain a small
    # publication-ordered tail while deduplicating by immutable document ID.
    documents += db.opportunity_documents(conn, ticker, as_of=point, limit=12)
    documents = list({str(row.get("document_id")): row for row in documents
                      if row.get("document_id")}.values())
    overrides = publication_overrides or {}
    for document in documents:
        url = str(document.get("source_url") or "")
        if ticker.upper() == "MTRN" and url.startswith(
                "https://investor.materion.com/news/"):
            if structured_end <= "2026-07-03":
                output.extend(opportunity_evidence.extract_materion_quarterly_fcf(
                    ticker, {"text": document.get("content_text"), "url": url,
                             "published_at": document.get("publication_timestamp"),
                             "period_end": "2026-07-03"}, now=as_of))
            continue
        if not url.startswith("https://www.sec.gov/Archives/"):
            continue
        content = str(document.get("content_text") or "")
        override = overrides.get(url) or {}
        metadata = document.get("metadata") or {}
        published_at = str(override.get("accepted_at") or
                           document.get("publication_timestamp") or "")
        filing_index = str(override.get("filing_index_url") or metadata.get("index_url") or "")
        if re.search(r"(?:exhibit|ex)[-_]?99|exx991", url, re.I):
            match = re.search(
                r"Three\s+Months\s+Ended\s+([A-Z][a-z]+)\s+(\d{1,2}),?\s*(20\d{2})",
                content, re.I,
            )
            if match:
                try:
                    end = datetime.strptime(" ".join(match.groups()), "%B %d %Y").date()
                except ValueError:
                    end = None
                if end:
                    end_iso = end.isoformat()
                    if (end_iso >= structured_end and end_iso <= as_of.date().isoformat()
                            and published_at[:10] > end_iso):
                        start_month = end.month - 2
                        start_year = end.year
                        if start_month <= 0:
                            start_month += 12
                            start_year -= 1
                        parsed = opportunity_evidence.extract_document_evidence(ticker, {
                            "source": "SEC filing", "source_tier": "official", "url": url,
                            "published_at": published_at,
                            "period_start": f"{start_year:04d}-{start_month:02d}-01",
                            "period_end": end_iso, "period_kind": "quarter",
                            "text": content[:10000],
                        }, now=as_of)
                        output.extend({**row, "source_tier": "TIER_1",
                                       "evidence_kind": "FACT",
                                       "provenance_status": "VERIFIED"}
                                      for row in parsed.get("evidence") or []
                                      if row.get("field_state") == "AVAILABLE"
                                      and row.get("scope") == "company"
                                      and row.get("source_span"))
                        output.extend(opportunity_evidence.extract_quarterly_financial_tables(
                            ticker, {"text": content, "url": url,
                                     "published_at": published_at,
                                     "period_start": f"{start_year:04d}-{start_month:02d}-01",
                                     "period_end": end_iso}, now=as_of,
                        ))
        if filing_index and issuer_id and published_at:
            output.extend(opportunity_evidence.extract_sec_filing_research_evidence(
                ticker, document, filed_at=published_at,
                filing_index_url=filing_index, issuer_id=issuer_id, now=as_of,
            ))
    if structured_end:
        output = [row for row in output
                  if str(row.get("period") or "") >= structured_end
                  or row.get("metadata", {}).get("period_kind") == "post_period_event"]
    return list({str(row.get("evidence_id")): row for row in output
                 if row.get("evidence_id")}.values())


def build_candidate_pack(cfg: Any, conn: Any, ticker: str, *,
                         quote: Any = None, triggers: list[dict[str, Any]] | None = None,
                         as_of: datetime | None = None,
                         additional_evidence: list[dict[str, Any]] | None = None,
                         persist_classification: bool = True,
                         strict_point_in_time: bool = False,
                         ) -> dict[str, Any]:
    current = _utc(as_of)
    ticker = ticker.upper()
    historical_universe = db.global_discovery_security(
        conn, ticker, as_of=current.isoformat(timespec="seconds")
    )
    universe = historical_universe or (
        None if strict_point_in_time else db.global_discovery_security(conn, ticker)
    ) or {"ticker": ticker}
    resolution = (
        _strict_historical_identity(ticker, universe)
        if strict_point_in_time else issuer_identity.resolve(conn, ticker, cfg=cfg)
    )
    issuer_id = resolution.get("issuer_id") or universe.get("issuer_id")
    evidence = issuer_identity.issuer_evidence(
        conn, str(issuer_id), as_of=current.isoformat(timespec="seconds")
    ) if issuer_id else db.opportunity_evidence(
        conn, ticker, as_of=current.isoformat(timespec="seconds"), limit=250
    )
    source_date_exclusions = []
    admissible = []
    for row in evidence:
        suspect = (
            str(row.get("source_document") or "").startswith(
                "https://www.sec.gov/Archives/edgar/data/")
            and str(row.get("metric") or "") in {
                "revenue", "cash", "debt", "operating_cash_flow",
                "capital_expenditures", "free_cash_flow", "net_income",
                "gross_margin", "operating_margin", "backlog_current",
            }
            and bool(str(row.get("period") or "")[:10])
            and str(row.get("source_timestamp") or "")[:10]
                <= str(row.get("period") or "")[:10]
        )
        if suspect:
            source_date_exclusions.append({
                "evidence_id": row.get("evidence_id"),
                "source_document": row.get("source_document"),
                "source_timestamp": row.get("source_timestamp"),
                "period": row.get("period"),
                "reason": "SEC_PUBLICATION_DATE_UNVERIFIED",
            })
        elif (str(row.get("source_document") or "").startswith("derived:")
              and str(row.get("metric") or "") in {
                  "fcf_yield", "ev_to_sales", "ev_to_revenue", "price_to_sales",
              }
              and str((row.get("metadata") or {}).get("comparison_basis") or
                      (row.get("metadata") or {}).get("period_kind") or "").upper()
              not in {"ANNUAL", "TTM", "FY"}):
            source_date_exclusions.append({
                "evidence_id": row.get("evidence_id"),
                "metric": row.get("metric"),
                "source_document": row.get("source_document"),
                "source_timestamp": row.get("source_timestamp"),
                "period": row.get("period"),
                "reason": "UNQUALIFIED_FINANCIAL_PERIOD",
            })
        else:
            admissible.append(row)
    evidence = admissible
    if not strict_point_in_time:
        facts = sec_companyfacts.context_for(conn, [ticker]).get(ticker) or {}
        historical_facts = sec_companyfacts.history_context_for(
            conn, ticker, as_of=current.isoformat(timespec="seconds"),
            limit=int(cfg.sec_companyfacts_cfg.get("history_periods", 16)),
        )
        reconciled_periods = {
            str(snapshot.get("period_end")) for snapshot in historical_facts
            if snapshot.get("reconciliation_version") ==
            sec_companyfacts.RECONCILIATION_VERSION
        }
        local_sec = [row for snapshot in historical_facts
                     for row in opportunity_evidence.companyfacts_evidence(
                         ticker, snapshot, issuer_id=issuer_id, now=current)]
        structured_end = str(facts.get("period_end") or "")
        local_primary = _cached_quarterly_release_evidence(
            conn, ticker, as_of=current, structured_end=structured_end,
            issuer_id=issuer_id,
            publication_overrides=_verified_filing_publication_overrides(
                cfg.root, as_of=current),
        )
        if structured_end:
            for document in db.opportunity_recent_documents(
                    conn, ticker, as_of=current.isoformat(timespec="seconds"), limit=32):
                local_primary.extend(opportunity_evidence.extract_post_period_capital_events(
                    ticker, document, balance_sheet_end=structured_end, now=current,
                ))
                if facts.get("debt"):
                    continue
                local_primary.extend(opportunity_evidence.extract_filed_notes_payable(
                    ticker, document, period_end=structured_end, now=current,
                ))
        local_by_period: dict[tuple[str, str], dict[str, Any]] = {}
        for row in local_sec:
            key = (str(row.get("metric") or ""), str(row.get("period") or ""))
            if key not in local_by_period:
                local_by_period[key] = row
        report_end = str(facts.get("period_end") or "")
        cleaned = []
        for row in evidence:
            metric = str(row.get("metric") or "")
            source = str(row.get("source_document") or "")
            period = str(row.get("period") or "")
            local = local_by_period.get((metric, period))
            superseded_companyfact = bool(
                "/api/xbrl/companyfacts/" in source and
                ((report_end and period and period > report_end) or
                 local is not None or
                 (period in reconciled_periods and metric in {
                     "operating_cash_flow", "capital_expenditures", "free_cash_flow", "debt"
                 }))
            )
            if not superseded_companyfact:
                cleaned.append(row)
        evidence = cleaned + local_sec + local_primary
    if additional_evidence:
        evidence = list(evidence) + list(additional_evidence)
        evidence = list({str(row.get("evidence_id") or row.get("fingerprint")): row
                         for row in evidence
                         if row.get("evidence_id") or row.get("fingerprint")}.values())
    evidence = _compact_evidence(evidence, limit=120)
    quote_row = _quote_dict(quote)
    # The identity universe deliberately starts cheap and omits market data.
    # Focused quotes are the bounded enrichment layer; never let a missing
    # static universe field silently bypass the Emerging market-cap band.
    quote_market_cap = _number(quote_row.get("market_cap"))
    if not strict_point_in_time and quote_market_cap is not None:
        universe = {**universe, "market_cap": quote_market_cap,
                    "market_cap_source": quote_row.get("source") or "focused_quote"}
    classification = opportunity_classification.classify(
        cfg, ticker, universe_row=universe, metadata={
            "industry": quote_row.get("industry"),
            "longBusinessSummary": quote_row.get("business_description"),
        }, evidence=evidence, conn=None if strict_point_in_time else conn,
        issuer_id=issuer_id, persist=persist_classification and not strict_point_in_time,
    )
    change = change_detector(evidence)
    playbook = _playbook(universe, classification, evidence)
    maturity = research_integrity.business_maturity(evidence, change)
    scale = scale_mismatch(evidence, market_cap=_number(universe.get("market_cap")))
    commercial = commercialization(evidence, maturity=maturity, playbook=playbook)
    customers = customer_validation(evidence)
    contradiction = contradiction_detector(evidence)
    financing = financing_and_dilution(
        evidence, current_price=_number(quote_row.get("price"))
    )
    anti = anti_shitco(
        evidence, financing,
        hard_flags=cfg.emerging_discovery_cfg.get("anti_shitco_hard_flags"),
    )
    quality = evidence_quality(evidence)
    government = government_validation(evidence)
    tam = tam_accessibility(evidence)
    management = management_credibility(evidence)
    ownership = ownership_validation(evidence)
    acquisition = acquisition_optionality(evidence)
    milestones = milestone_graph(commercial, customers, quality)
    gap = expectations_gap(conn, ticker, change, quote_row, evidence)
    awareness = market_awareness(conn, ticker, triggers or [], quote_row)
    fresh = freshness(evidence, quote_row, now=current)
    dossier = research_integrity.build_dossier(
        conn, ticker, evidence, quote_row, classification, universe,
        now=current, change=change, financing=financing,
        playbook_name=playbook.get("name"),
    )
    gap = dossier["current_expectations"]
    quality = dossier["evidence_quality"]
    completeness = _research_completeness(
        resolution, quality, playbook, financing, classification
    )
    dossier_gaps = list(dossier.get("gap_audit") or [])
    completeness["gap_audit"] = list(completeness.get("gap_audit") or []) + dossier_gaps
    if dossier_gaps:
        completeness["score"] = min(float(completeness.get("score") or 0), 79.0)
        completeness["confidence"] = "MEDIUM" if completeness["score"] >= 60 else "LOW"
    survivability = 50.0
    if financing.get("cash_runway_months") is not None:
        survivability = min(max(float(financing["cash_runway_months"]) * 4, 0), 100)
    elif (financing.get("latest") or {}).get("free_cash_flow") is not None \
            and float(financing["latest"]["free_cash_flow"]) >= 0 \
            and (financing.get("latest") or {}).get("cash") is not None:
        debt = float((financing.get("latest") or {}).get("debt") or 0)
        cash = float(financing["latest"]["cash"])
        survivability = 85.0 if cash >= debt else 70.0
    elif financing.get("status") == "UNAVAILABLE":
        survivability = 25.0
    if financing.get("hard_block"):
        survivability = min(survivability, 20.0)
    classification_ready = (
        str(classification.get("status") or "").upper() == "AVAILABLE"
        and str(classification.get("confidence") or "").upper() in {"HIGH", "MEDIUM"}
        and not classification.get("conflicts")
    )
    portfolio_fit = 55.0 if classification_ready else 20.0
    hard_blockers = []
    if strict_point_in_time and not historical_universe:
        hard_blockers.append("POINT_IN_TIME_UNIVERSE_UNAVAILABLE")
    if not issuer_id or resolution.get("status") not in {"RESOLVED", "VERIFIED"}:
        hard_blockers.append("ISSUER_IDENTITY_UNRESOLVED")
    if not classification_ready:
        hard_blockers.append("CLASSIFICATION_UNRESOLVED_OR_CONFLICT")
    if not classification.get("sector"):
        hard_blockers.append("PORTFOLIO_SECTOR_UNMAPPED")
    if str(universe.get("security_type") or "equity").lower() != "equity":
        hard_blockers.append("NOT_OPERATING_EQUITY")
    if anti.get("hard_block"):
        hard_blockers.append("ANTI_SHITCO_OR_FINANCING_BLOCK")
    if contradiction.get("capital_block"):
        hard_blockers.append("CONTRADICTORY_EVIDENCE")
    missing = [gap_row["field"] for gap_row in completeness["gap_audit"]]
    candidate_id = "emd_" + _hash({"issuer": issuer_id or ticker})[:24]
    return {
        "version": VERSION, "as_of": current.isoformat(timespec="seconds"),
        "candidate_id": candidate_id, "ticker": ticker, "issuer_id": issuer_id,
        "security_id": resolution.get("security_id"), "identity": resolution,
        "universe": universe, "classification": classification, "quote": quote_row,
        "triggers": triggers or [], "evidence_registry": evidence,
        "source_date_exclusions": source_date_exclusions,
        "deterministic": {
            "change_detector": change, "scale_mismatch": scale,
            "commercialization": commercial, "customer_validation": customers,
            "government_validation": government, "tam_accessibility": tam,
            "management_credibility": management, "ownership_validation": ownership,
            "acquisition_optionality": acquisition,
            "milestone_graph": milestones,
            "contradiction": contradiction, "financing_and_dilution": financing,
            "anti_shitco": anti, "expectations_gap": gap, "freshness": fresh,
            "market_awareness": awareness,
            "evidence_quality": quality, "survivability_score": round(survivability, 1),
            "portfolio_fit_score": portfolio_fit, "hard_blockers": hard_blockers,
            "business_maturity": dossier.get("business_maturity") or maturity,
            "deep_research_dossier": dossier,
        },
        "playbook": playbook, "research_completeness": completeness,
        "missing_information": missing,
        "capital_permission": "NONE", "proposed_amount": 0,
        "automatic_trades": 0,
    }


def _apply_commercialization_history(pack: dict[str, Any],
                                     previous: dict[str, Any] | None,
                                     as_of: datetime) -> None:
    current = pack["deterministic"]["commercialization"]
    prior = ((previous or {}).get("candidate_pack") or {}).get("deterministic", {}).get(
        "commercialization", {}
    )
    previous_stage = prior.get("current_stage", prior.get("stage"))
    current_stage = current.get("current_stage", current.get("stage", 0))
    current["previous_stage"] = previous_stage
    if previous_stage is None or int(previous_stage) != int(current_stage):
        current["stage_changed_at"] = as_of.isoformat(timespec="seconds")
    else:
        current["stage_changed_at"] = prior.get("stage_changed_at") or (
            (previous or {}).get("created_at")
        )


def _material_pack_evidence_ids(pack: dict[str, Any]) -> set[str]:
    return {
        str(row["evidence_id"]) for row in pack.get("evidence_registry") or []
        if row.get("evidence_id")
        and str(row.get("field_state") or "").upper() == "AVAILABLE"
        and str(row.get("metric") or "") in MATERIAL_METRICS
    }


def _research_fingerprint(pack: dict[str, Any], cfg: Any) -> str:
    """Hash research inputs, excluding quote movement and retrieval timestamps."""
    price_metrics = {"market_cap", "enterprise_value", "price_to_sales",
                     "ev_to_revenue", "fcf_yield"}
    material = []
    for row in pack.get("evidence_registry") or []:
        if row.get("metric") not in MATERIAL_METRICS - price_metrics:
            continue
        metadata = row.get("metadata") or {}
        material.append({
            key: row.get(key) for key in (
                "evidence_id", "metric", "scope", "entity", "value", "unit",
                "period", "field_state", "source_document", "source_timestamp",
            )
        } | {"reconciliation_status": metadata.get("reconciliation_status"),
             "transformation": metadata.get("transformation")})
    prompt_root = Path(__file__).resolve().parents[1] / "prompts" / "agents"
    prompts = {}
    for name in PROMPT_VERSIONS:
        path = prompt_root / f"{name}.md"
        prompts[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    payload_contract = Path(__file__).resolve().parents[1] / "services" / "agents" / "emerging_common.py"
    payload_contract_hash = (hashlib.sha256(payload_contract.read_bytes()).hexdigest()
                             if payload_contract.is_file() else None)
    det = pack.get("deterministic") or {}
    dossier = det.get("deep_research_dossier") or {}
    expectations = det.get("expectations_gap") or {}
    cfg_eit = getattr(cfg, "emerging_inflection_trading_cfg", {}) or {}
    return _hash({
        "version": RESEARCH_REFRESH_VERSION,
        "ebd_version": VERSION,
        "eit_version": cfg_eit.get("version"),
        "financial_version": sec_companyfacts.RECONCILIATION_VERSION,
        "prompt_versions": PROMPT_VERSIONS,
        "prompt_hashes": prompts,
        "agent_payload_contract_hash": payload_contract_hash,
        "models": _emerging_model_versions(),
        "policy": {key: cfg.emerging_discovery_cfg.get(key) for key in (
            "promotion_business_discovery_min", "promotion_survivability_min",
            "promotion_evidence_quality_min", "anti_shitco_hard_flags",
        )},
        "issuer_id": pack.get("issuer_id"),
        "playbook": (pack.get("playbook") or {}).get("name"),
        "evidence": sorted(material, key=lambda item: _hash(item)),
        "source_date_exclusions": sorted(
            (item for item in pack.get("source_date_exclusions") or []
             if item.get("reason") != "UNQUALIFIED_FINANCIAL_PERIOD"),
            key=lambda item: _hash(item)),
        "excluded_valuation_period_metrics": sorted({
            str(item.get("metric")) for item in pack.get("source_date_exclusions") or []
            if item.get("reason") == "UNQUALIFIED_FINANCIAL_PERIOD"
        }),
        "financial_period": (dossier.get("financing_snapshot") or {}).get("financial_period"),
        "financial_latest": (dossier.get("financing_snapshot") or {}).get("latest"),
        "expectation_revisions": expectations.get("revision_state"),
        "hard_blockers": sorted(det.get("hard_blockers") or []),
        "gaps": sorted((str(item.get("field")), str(item.get("gap_class")))
                       for item in (pack.get("research_completeness") or {}).get("gap_audit") or []),
    })


def _research_refresh_gate(previous: dict[str, Any] | None, fingerprint: str,
                           current: datetime, *, force: bool = False,
                           max_age_days: float = 10.0,
                           retry_delay_hours: float = 12.0) -> str:
    if not previous:
        return "NEW_CANDIDATE"
    prior_pack = previous.get("candidate_pack") or {}
    refresh = prior_pack.get("research_refresh") or {}
    if not refresh.get("fingerprint"):
        return "NO_VALID_PRIOR_ATTEMPT"
    if refresh.get("fingerprint") != fingerprint:
        return "MATERIAL_EVIDENCE_CHANGED"
    attempted = _parse_time(refresh.get("last_attempt"))
    if attempted is None or attempted > current:
        return "NO_VALID_PRIOR_ATTEMPT"
    if force and int(refresh.get("override_count") or 0) < 1:
        return "EXPLICIT_CORRECTION_OVERRIDE"
    if refresh.get("status") == "COMPLETE":
        return ("REUSE_COMPLETED" if (current - attempted).total_seconds()
                < max(max_age_days, 0.0) * 86400 else "PERIODIC_REVALIDATION")
    if int(refresh.get("attempt_count") or 0) >= 2:
        return "DEFER_UNCHANGED_INCOMPLETE"
    if (current - attempted).total_seconds() < max(retry_delay_hours, 0.0) * 3600:
        return "DEFER_RETRY_BACKOFF"
    return "RETRY_INCOMPLETE"


def _fallback_discovery(pack: dict[str, Any]) -> dict[str, Any]:
    deterministic = pack["deterministic"]
    change = deterministic["change_detector"]
    ids = change.get("evidence_ids") or []
    return {
        "business_change": "YES" if change.get("score", 0) >= 65 and ids else
                           "UNCLEAR" if ids else "NO",
        "change_type": "OTHER" if ids else "NONE",
        "materiality": float(change.get("score") or 0), "novelty": 40.0,
        "durability": 40.0, "causal_confidence": min(float(change.get("score") or 0), 45.0),
        "expected_impact": "Deterministic evidence requires semantic validation.",
        "horizon": "unknown", "reasoning_summary": "Agent unavailable; no semantic promotion.",
        "evidence_ids": ids, "counterevidence_ids": deterministic["contradiction"].get(
            "counterevidence_ids") or [],
        "falsification_conditions": [], "missing_information": pack["missing_information"],
        "deeper_research_required": True, "fallback": True,
    }


def _fallback_theme(pack: dict[str, Any]) -> dict[str, Any]:
    """Record an unresolved semantic stage without inventing a Theme Graph node."""
    return {"themes": [], "primary_theme_id": None, "rescan_actions": [],
            "fallback": True, "reason": "THEME_SEMANTICS_UNRESOLVED"}


def _theme_is_grounded(theme: dict[str, Any]) -> bool:
    primary = str(theme.get("primary_theme_id") or "")
    if not primary or theme.get("fallback"):
        return False
    return any(
        str(row.get("theme_id") or "") == primary and row.get("evidence_ids")
        for row in theme.get("themes") or []
    )


def _fallback_analyst(pack: dict[str, Any], discovery: dict[str, Any],
                      theme: dict[str, Any]) -> dict[str, Any]:
    det = pack["deterministic"]
    blocked = bool(det["hard_blockers"])
    decision = "DROP" if det["anti_shitco"].get("hard_block") else \
        "WATCH" if blocked or discovery.get("business_change") != "YES" else "DEEP_RESEARCH"
    if discovery.get("fallback"):
        thesis = "Automated business-change review was unavailable; deterministic evidence is retained for retry."
    elif discovery.get("business_change") != "YES":
        thesis = "Current evidence did not yet confirm a durable business change; keep the issuer in research watch."
    elif theme.get("fallback"):
        thesis = "A possible business change was found, but its causal theme is not yet validated."
    else:
        thesis = "The business-change and theme stages passed, but the full mini-thesis is incomplete."
    return {
        "decision": decision, "idea_type": str(pack.get("playbook", {}).get("name") or "OTHER"),
        "thesis": thesis,
        "business_discovery_score": float(det["change_detector"].get("score") or 0),
        "survivability_score": float(det.get("survivability_score") or 0),
        "expectations_gap_score": det["expectations_gap"].get("score"),
        "expectations_gap_status": det["expectations_gap"].get("status"),
        "freshness_score": det["freshness"].get("score"),
        "evidence_quality_score": float(det["evidence_quality"].get("score") or 0),
        "primary_source_quality_score": det["evidence_quality"].get("primary_source_quality"),
        "data_consistency_score": det["evidence_quality"].get("data_consistency"),
        "causal_thesis_confidence_score": det["evidence_quality"].get("causal_thesis_confidence"),
        "expectations_evidence_quality_score": det["evidence_quality"].get(
            "expectations_evidence_quality"
        ),
        "portfolio_fit_score": float(det.get("portfolio_fit_score") or 0),
        "evidence_ids": discovery.get("evidence_ids") or [],
        "counterevidence_ids": discovery.get("counterevidence_ids") or [],
        "open_questions": pack["missing_information"], "milestones": [],
        "falsification_conditions": discovery.get("falsification_conditions") or [],
        "handoff_hypothesis": "No handoff until semantic validation succeeds.",
        "label": "REJECT_SHITCO" if det["anti_shitco"].get("hard_block") else "TOO_EARLY",
        "fallback": True,
    }


def _validated_discovery_score(pack: dict[str, Any], discovery: dict[str, Any],
                               analyst: dict[str, Any]) -> dict[str, Any]:
    """Confidence-adjust the research priority without hiding the raw trigger."""
    det = pack.get("deterministic") or {}
    dossier = det.get("deep_research_dossier") or {}
    quality = det.get("evidence_quality") or {}
    raw = _number(analyst.get("business_discovery_score"))
    if raw is None:
        raw = _number((det.get("change_detector") or {}).get("score")) or 0.0
    quality_score = min(max(float(quality.get("score") or 0), 0), 100)
    adjusted = float(raw) * (0.55 + quality_score / 100.0 * 0.45)
    adjustments: list[dict[str, Any]] = []

    bridge = ((dossier.get("growth") or {}).get("organic_vs_acquired") or {})
    bridge_values = bridge.get("values") or {}
    if (bridge_values.get("acquisition_contribution") is not None
            and bridge_values.get("organic_growth") is None):
        adjusted -= 10
        adjustments.append({
            "code": "M_AND_A_GROWTH_UNNORMALIZED", "points": -10,
            "reason": "reported growth includes acquisition contribution without a verified organic bridge",
        })
    if bridge_values.get("current_one_offs") is not None:
        adjusted -= 3
        adjustments.append({
            "code": "CURRENT_ONE_OFF_REQUIRES_NORMALIZATION", "points": -3,
            "reason": "a current-period one-off can distort earnings or margin interpretation",
        })

    maturity = det.get("business_maturity") or {}
    if str(maturity.get("label") or "") == "PRE_REVENUE_CORE_PRODUCT":
        adjusted -= 12
        adjustments.append({
            "code": "CORE_PRODUCT_REVENUE_UNVERIFIED", "points": -12,
            "reason": "reported revenue is attributable to ancillary/non-core operations",
        })

    causal = float(quality.get("causal_thesis_confidence") or 0)
    if causal < 25:
        adjusted -= 8
        adjustments.append({
            "code": "CAUSAL_CHAIN_WEAK", "points": -8,
            "reason": "too few links from business change to durable economics are verified",
        })
    freshness_score = _number((det.get("freshness") or {}).get("score"))
    if freshness_score is None:
        adjusted -= 8
        adjustments.append({
            "code": "FRESHNESS_UNVERIFIED", "points": -8,
            "reason": "the latest financial evidence date is not verified",
        })
    elif freshness_score < 50:
        adjusted -= 10
        adjustments.append({
            "code": "STALE_FINANCIAL_EVIDENCE", "points": -10,
            "reason": "the latest financial evidence is stale",
        })

    if discovery.get("business_change") != "YES":
        adjusted = min(adjusted, 69.0)
        adjustments.append({
            "code": "BUSINESS_CHANGE_NOT_VALIDATED", "points": 0,
            "reason": "research priority is capped until the current change is semantically confirmed",
        })
    if discovery.get("fallback"):
        adjusted = min(adjusted, 59.0)

    adjusted = round(min(max(adjusted, 0.0), 100.0), 1)
    confidence = (
        "HIGH" if quality_score >= 75 and not adjustments else
        "MEDIUM" if quality_score >= 55 else "LOW"
    )
    return {
        "raw_score": round(float(raw), 1),
        "confidence_adjusted_score": adjusted,
        "quality_confidence": confidence,
        "adjustments": adjustments,
        "rule": "raw discovery priority multiplied by evidence confidence, then explicit integrity penalties",
    }


def _clamp_decision(pack: dict[str, Any], discovery: dict[str, Any],
                    theme: dict[str, Any], analyst: dict[str, Any],
                    settings: dict[str, Any]) -> dict[str, Any]:
    output = dict(analyst)
    decision = str(output.get("decision") or "WATCH")
    if decision not in DECISIONS:
        decision = "WATCH"
    det = pack["deterministic"]
    evidence_floor = float(settings.get("promotion_evidence_quality_min", 60))
    survivability_floor = float(settings.get("promotion_survivability_min", 55))
    business_floor = float(settings.get("promotion_business_discovery_min", 65))
    dossier = det.get("deep_research_dossier") or {}
    # Deterministic research integrity owns these fields.  An agent may reason
    # over them, but cannot fabricate a score when the evidence packet is absent.
    output["expectations_gap_score"] = (det.get("expectations_gap") or {}).get("score")
    output["expectations_gap_status"] = (det.get("expectations_gap") or {}).get("status")
    output["freshness_score"] = (det.get("freshness") or {}).get("score")
    quality = det.get("evidence_quality") or {}
    output["evidence_quality_score"] = float(quality.get("score") or 0)
    output["primary_source_quality_score"] = quality.get("primary_source_quality")
    output["data_consistency_score"] = quality.get("data_consistency")
    output["causal_thesis_confidence_score"] = quality.get("causal_thesis_confidence")
    output["expectations_evidence_quality_score"] = quality.get("expectations_evidence_quality")
    validated = _validated_discovery_score(pack, discovery, output)
    output["raw_business_discovery_score"] = validated["raw_score"]
    output["confidence_adjusted_score"] = validated["confidence_adjusted_score"]
    output["business_discovery_score"] = validated["confidence_adjusted_score"]
    output["quality_confidence"] = validated["quality_confidence"]
    output["score_adjustments"] = validated["adjustments"]
    if det["anti_shitco"].get("hard_block"):
        decision, output["label"] = "DROP", "REJECT_SHITCO"
    elif det["freshness"].get("market_reset_status") == "WATCH_FOR_RESET":
        decision, output["label"] = "WATCH", "WATCH_FOR_RESET"
    elif output.get("fallback") or discovery.get("fallback") or theme.get("fallback"):
        # Deterministic evidence may keep a name in research, but a failed or
        # skipped semantic stage cannot create a high-signal handoff/alert.
        decision, output["label"] = "WATCH", "TOO_EARLY"
    elif decision in {"DEEP_RESEARCH", "PROMOTE_TO_OPPORTUNITY"} and (
            not dossier.get("promotion_ready", False)
            or len(output.get("falsification_conditions") or []) < 3
            or {str(row.get("name") or "").upper()
                for row in output.get("operating_scenarios") or []}
            != {"BULL", "BASE", "BEAR"}
            or not output.get("catalyst_calendar")):
        # A high-quality discovery can remain in validation, but the user-facing
        # DEEP_RESEARCH state requires the complete public-equity dossier.
        decision, output["label"] = "WATCH", "TOO_EARLY"
        output["open_questions"] = list(dict.fromkeys(
            list(output.get("open_questions") or [])
            + list((dossier.get("required_output_contract") or {}).get("missing") or [])
            + ([] if len(output.get("falsification_conditions") or []) >= 3
               else ["three observable thesis invalidation conditions"])
            + ([] if output.get("catalyst_calendar") else ["structured catalyst calendar"])
            + ([] if {str(row.get("name") or "").upper()
                      for row in output.get("operating_scenarios") or []}
               == {"BULL", "BASE", "BEAR"} else ["bull/base/bear operating scenarios"])
        ))[:20]
    elif decision == "PROMOTE_TO_OPPORTUNITY" and (
        discovery.get("business_change") != "YES"
        or not _theme_is_grounded(theme)
        or det["hard_blockers"]
        or float(output.get("business_discovery_score") or 0) < business_floor
        or float(output.get("survivability_score") or 0) < survivability_floor
        or float(output.get("evidence_quality_score") or 0) < evidence_floor
        or not output.get("evidence_ids")
        or output.get("fallback") or discovery.get("fallback") or theme.get("fallback")
    ):
        decision = "DEEP_RESEARCH"
    output["decision"] = decision
    output["capital_permission"] = "NONE"
    output["proposed_amount"] = 0
    return output


def _target_state(decision: str, pack: dict[str, Any], *, semantic_complete: bool) -> str:
    if decision == "DROP":
        return "COOLDOWN"
    if pack["deterministic"]["freshness"].get("market_reset_status") == "WATCH_FOR_RESET":
        return "WATCH_FOR_RESET"
    if not semantic_complete:
        return "TRIAGED"
    if decision in {"DEEP_RESEARCH", "PROMOTE_TO_OPPORTUNITY"}:
        return "DEEP_RESEARCH"
    return "WATCHLIST"


def _thesis_decay(previous: dict[str, Any] | None, pack: dict[str, Any],
                  analyst: dict[str, Any], now: datetime) -> dict[str, Any]:
    if not previous:
        return {"status": "NOT_APPLICABLE", "severity": 0, "reasons": []}
    reasons = []
    current_milestones = {
        str(row.get("milestone_id")): row for row in analyst.get("milestones") or []
        if row.get("milestone_id")
    }
    for prior in (previous.get("analyst_review") or {}).get("milestones") or []:
        due = _parse_time(prior.get("expected_by"))
        if not due or due >= now:
            continue
        current = current_milestones.get(str(prior.get("milestone_id")), prior)
        if str(current.get("status") or "UNKNOWN") not in {"ACHIEVED", "COMPLETED"}:
            reasons.append(f"OVERDUE_MILESTONE:{prior.get('milestone_id')}")
    prior_financing = ((previous.get("candidate_pack") or {}).get("deterministic") or {}).get(
        "financing_and_dilution", {}
    )
    current_financing = pack["deterministic"].get("financing_and_dilution") or {}
    prior_runway = _number(prior_financing.get("cash_runway_months"))
    current_runway = _number(current_financing.get("cash_runway_months"))
    if (prior_runway is not None and current_runway is not None
            and current_runway <= prior_runway - 6):
        reasons.append("CASH_RUNWAY_WORSENED")
    if current_financing.get("hard_block") and not prior_financing.get("hard_block"):
        reasons.append("NEW_FINANCING_HARD_BLOCK")
    prior_misses = _number((((previous.get("candidate_pack") or {}).get("deterministic") or {}).get(
        "management_credibility", {}) or {}).get("missed_count")) or 0
    current_misses = _number((pack["deterministic"].get("management_credibility") or {}).get(
        "missed_count")) or 0
    if current_misses > prior_misses:
        reasons.append("MANAGEMENT_MISS_COUNT_INCREASED")
    severity = min(len(reasons) * 35, 100)
    return {"status": "DECAYING" if reasons else "ON_TRACK",
            "severity": severity, "reasons": reasons}


def _thesis_status(previous: dict[str, Any] | None, pack: dict[str, Any],
                   analyst: dict[str, Any], now: datetime) -> str:
    if pack["deterministic"]["contradiction"].get("capital_block"):
        return "INVALIDATED"
    if not previous:
        pack["deterministic"]["thesis_decay"] = {
            "status": "NOT_APPLICABLE", "severity": 0, "reasons": [],
        }
        return "NEW"
    decay = _thesis_decay(previous, pack, analyst, now)
    pack["deterministic"]["thesis_decay"] = decay
    if decay["severity"] >= 35:
        return "WEAKENED"
    old = set(previous.get("evidence_ids") or [])
    new = set(analyst.get("evidence_ids") or [])
    old_score = float(previous.get("business_discovery_score") or 0)
    new_score = float(analyst.get("business_discovery_score") or 0)
    if new_score >= old_score + 8 or len(new - old) >= 2:
        return "STRENGTHENED"
    if new_score <= old_score - 12:
        return "WEAKENED"
    return "UNCHANGED"


def _decision_revision_snapshot(candidate: dict[str, Any]) -> dict[str, Any]:
    pack = candidate.get("candidate_pack") or {}
    dossier = ((pack.get("deterministic") or {}).get("deep_research_dossier") or {})
    finance = dossier.get("financing_snapshot") or {}
    period = finance.get("financial_period")
    material = {"revenue", "cash", "debt", "operating_cash_flow",
                "capital_expenditures", "free_cash_flow", "enterprise_value", "fcf_yield"}
    evidence = [{key: row.get(key) for key in (
        "evidence_id", "metric", "value", "unit", "period", "source_document",
        "source_timestamp", "metadata",
    )} for row in pack.get("evidence_registry") or []
        if row.get("metric") in material and
        (row.get("period") == period or
         row.get("metric") in {"enterprise_value", "fcf_yield"})]
    return {
        "updated_at": candidate.get("updated_at"), "ebd_version": VERSION,
        "decision": candidate.get("decision"), "state": candidate.get("current_state"),
        "score": candidate.get("business_discovery_score"),
        "survivability": candidate.get("survivability_score"),
        "evidence_quality": candidate.get("evidence_quality_score"),
        "thesis_fingerprint": candidate.get("thesis_fingerprint"),
        "evidence_ids": candidate.get("evidence_ids") or [],
        "financial_period": period,
        "financial_latest": finance.get("latest") or {},
        "stale_financial_fields": finance.get("stale_financial_fields") or [],
        "financial_evidence": evidence,
        "valuation": dossier.get("valuation_and_peers") or {},
        "expectations": dossier.get("current_expectations") or {},
        "discovery_review": candidate.get("discovery_review") or {},
        "analyst_review": candidate.get("analyst_review") or {},
    }


def _material_thesis_fingerprint(pack: dict[str, Any], discovery: dict[str, Any],
                                 theme: dict[str, Any], analyst: dict[str, Any],
                                 *, decision: str, semantic_status: str) -> str:
    """Fingerprint material thesis state, not evidence ordering or agent prose."""
    det = pack.get("deterministic") or {}
    revenue = (((det.get("change_detector") or {}).get("features") or {}).get(
        "revenue") or {}).get("primary") or {}
    score = float(analyst.get("business_discovery_score") or 0)
    primary_theme = theme.get("primary_theme_id") or (
        pack.get("classification") or {}
    ).get("primary_theme")
    return _hash({
        "ticker": pack.get("ticker"),
        "decision": decision,
        "semantic_status": semantic_status,
        "business_change": discovery.get("business_change"),
        "change_type": discovery.get("change_type"),
        "playbook": (pack.get("playbook") or {}).get("name"),
        "theme": primary_theme,
        "maturity": (det.get("business_maturity") or {}).get("label"),
        "score_band": int(score // 5) * 5,
        "revenue_period": revenue.get("period"),
        "revenue_growth": round(float(revenue.get("growth_pct") or 0), 1)
        if revenue else None,
        "hard_blockers": sorted(det.get("hard_blockers") or []),
        "anti_flags": sorted(str(row.get("flag")) for row in (
            (det.get("anti_shitco") or {}).get("flags") or []
        ) if row.get("flag")),
        "contradiction": (det.get("contradiction") or {}).get("status"),
        "score_adjustments": sorted(
            str(row.get("code")) for row in analyst.get("score_adjustments") or []
            if row.get("code")
        ),
    })


def _persist_state_path(conn: Any, candidate_id: str, ticker: str,
                        previous: str | None, target: str, as_of: str,
                        evidence_ids: list[str], *, semantic_complete: bool) -> None:
    path = []
    if previous is None:
        path.extend(["DISCOVERED", "TRIAGED"])
    elif previous in TERMINAL_RESEARCH_STATES and target not in {
            previous, "COOLDOWN", "INVALIDATED"}:
        path.append("TRIAGED")
    if semantic_complete and target in {"WATCHLIST", "DEEP_RESEARCH"}:
        # These states mean the causal-theme and mini-thesis stages actually
        # completed.  Do not manufacture them merely because a fallback WATCH
        # was persisted.
        if previous in {"WATCHLIST", "WATCH_FOR_RESET", "DEEP_RESEARCH"}:
            path.append("TRIAGED")
        if previous != "BUSINESS_VALIDATED":
            if previous != "THEME_VALIDATED":
                path.append("THEME_VALIDATED")
            path.append("BUSINESS_VALIDATED")
    if target == "COOLDOWN" and previous not in {"DROPPED", "COOLDOWN"} \
            and (not path or path[-1] != "DROPPED"):
        path.append("DROPPED")
    if not path or path[-1] != target:
        path.append(target)
    current = previous
    for state in path:
        if state == current:
            continue
        if state not in STATES:
            raise ValueError(f"invalid emerging state: {state}")
        if state not in ALLOWED_TRANSITIONS.get(current, set()):
            raise ValueError(f"invalid emerging transition: {current} -> {state}")
        fingerprint = _hash({"candidate": candidate_id, "from": current, "to": state,
                             "as_of": as_of, "evidence": evidence_ids})
        db.save_emerging_state_transition(conn, {
            "candidate_id": candidate_id, "ticker": ticker,
            "previous_state": current, "new_state": state,
            "reason": "bounded emerging-discovery evaluation",
            "as_of": as_of, "evidence_ids": evidence_ids,
            "metadata": {"version": VERSION, "automatic_trades": 0},
            "fingerprint": fingerprint,
        })
        current = state


def _reconcile_legacy_theme_fallbacks(conn: Any, *, as_of: datetime) -> dict[str, int]:
    """Requeue only current records tainted by retired v1.0 placeholder themes.

    Historical rows and links remain intact for audit.  Current candidates are
    made visibly incomplete rather than being presented as validated watches.
    """
    retired = set(db.retire_legacy_emerging_theme_fallbacks(
        conn, retired_at=as_of.isoformat(timespec="seconds")
    ))
    if not retired:
        return {"themes_retired": 0, "candidates_requeued": 0}
    requeued = 0
    for candidate in db.emerging_candidates(conn, limit=10_000):
        if str(candidate.get("primary_theme_id") or "") not in retired:
            continue
        previous = str(candidate.get("current_state") or "TRIAGED")
        review = dict(candidate.get("analyst_review") or {})
        review.update({
            "semantic_status": "LEGACY_REVALIDATION_REQUIRED",
            "legacy_revalidation_reason": "UNVALIDATED_THEME_FALLBACK_RETIRED",
        })
        candidate.update({
            "primary_theme_id": None,
            "current_state": "TRIAGED",
            "decision": "WATCH",
            "analyst_review": review,
            "updated_at": as_of.isoformat(timespec="seconds"),
            "automatic_trades": 0,
            "proposed_amount": 0,
        })
        if previous != "TRIAGED":
            _persist_state_path(
                conn, candidate["candidate_id"], candidate["ticker"], previous, "TRIAGED",
                as_of.isoformat(timespec="seconds"),
                list(candidate.get("evidence_ids") or []), semantic_complete=False,
            )
        db.upsert_emerging_candidate(conn, candidate)
        requeued += 1
    return {"themes_retired": len(retired), "candidates_requeued": requeued}


def _nightly_universe_prefilter(cfg: Any, conn: Any, *, as_of: datetime,
                                limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Screen every eligible member cheaply, then return only research-worthy rows."""
    settings = cfg.emerging_discovery_cfg
    universe = db.global_discovery_securities(
        conn, eligible_only=True,
        limit=max(int(settings.get("universe_scan_limit", 10000)), 1),
    )
    states = {str(row["ticker"]).upper(): dict(row) for row in conn.execute(
        "SELECT ticker,discovery_priority,discovery_stage,decision,primary_trigger,updated_at "
        "FROM business_change_state"
    ).fetchall()}
    evidence_since = (as_of - timedelta(days=float(
        settings.get("nightly_evidence_lookback_days", 45)
    ))).isoformat(timespec="seconds")
    evidence_counts = {
        str(row["ticker"]).upper(): dict(row) for row in conn.execute(
            """SELECT ticker,COUNT(*) AS evidence_count,
                      COUNT(DISTINCT source_document) AS source_count,
                      MAX(source_timestamp) AS latest_source
                 FROM opportunity_evidence_registry
                WHERE status='ACTIVE' AND field_state='AVAILABLE'
                  AND retrieved_at>=? AND source_timestamp<=?
                GROUP BY ticker""",
            (evidence_since, as_of.isoformat(timespec="seconds")),
        ).fetchall()
    }
    existing = {str(row["ticker"]).upper(): row for row in db.emerging_candidates(
        conn, limit=10_000
    )}
    market_cap_min = float(settings.get("market_cap_min", 150_000_000))
    market_cap_max = float(settings.get("market_cap_max", 15_000_000_000))
    minimum_liquidity = float(settings.get("minimum_avg_dollar_volume_usd", 100_000))
    hard_liquidity = bool(settings.get("liquidity_hard_filter", False))
    minimum_score = float(settings.get("nightly_prefilter_min", 12))
    ranked = []
    screened = 0
    for row in universe:
        if str(row.get("security_type") or "equity").casefold() != "equity":
            continue
        exchange = str(row.get("exchange") or "").upper()
        if exchange and exchange not in {"NYSE", "NASDAQ", "NYSE_AMERICAN"}:
            continue
        ticker = str(row["ticker"]).upper()
        previous = existing.get(ticker) or {}
        cap = _number(row.get("market_cap"))
        if cap is None:
            cap = _number(((previous.get("candidate_pack") or {}).get("quote") or {}).get(
                "market_cap"
            ))
        if cap is not None and not market_cap_min <= cap <= market_cap_max:
            continue
        liquidity = _number(row.get("avg_dollar_volume"))
        if hard_liquidity and liquidity is not None and liquidity < minimum_liquidity:
            continue
        screened += 1
        state = states.get(ticker, {})
        evidence = evidence_counts.get(ticker, {})
        priority = float(state.get("discovery_priority") or 0)
        priority += min(float(evidence.get("evidence_count") or 0) * 2.5, 25.0)
        priority += min(float(evidence.get("source_count") or 0) * 2.0, 8.0)
        if ticker not in existing and evidence:
            priority += 4.0
        if liquidity is not None and liquidity < minimum_liquidity:
            priority -= 8.0
        if priority < minimum_score:
            continue
        ranked.append({
            "ticker": ticker, "priority": round(priority, 2),
            "issuer_id": row.get("issuer_id"),
            "canonical_id": row.get("canonical_id"),
            "exchange": row.get("exchange"),
            "security_type": row.get("security_type"),
            "triggers": [{
                "type": "NIGHTLY_UNIVERSE_PREFILTER",
                "source": "global_discovery_universe",
                "timestamp": as_of.isoformat(timespec="seconds"),
                "metadata": {
                    "business_change_priority": state.get("discovery_priority"),
                    "business_change_stage": state.get("discovery_stage"),
                    "fresh_evidence_count": evidence.get("evidence_count", 0),
                    "fresh_source_count": evidence.get("source_count", 0),
                    "latest_source": evidence.get("latest_source"),
                    "avg_dollar_volume": liquidity,
                },
            }],
        })
    # Unknown-cap names are valid discovery leads, but a fixed alphabetical
    # tie-breaker can select the same ten every night while the rest never run.
    ranked.sort(key=lambda item: (
        -item["priority"],
        hashlib.sha256(f"{as_of.date()}:{item['ticker']}".encode()).hexdigest(),
    ))
    return ranked[:limit], {
        "universe_members": len(universe), "deterministically_screened": screened,
        "prefilter_passed": len(ranked), "shortlisted": min(len(ranked), limit),
    }


def _candidate_sources(cfg: Any, conn: Any, *, ticker: str | None,
                       as_of: datetime, limit: int,
                       full_universe: bool = False
                       ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    since = (as_of - timedelta(hours=float(
        cfg.emerging_discovery_cfg.get("event_lookback_hours", 96)
    ))).isoformat(timespec="seconds")
    grouped: dict[str, dict[str, Any]] = {}
    diagnostics = {"universe_members": 0, "deterministically_screened": 0,
                   "prefilter_passed": 0, "shortlisted": 0}
    requested = ticker.upper() if ticker else None
    if ticker:
        grouped[requested] = {"ticker": requested, "priority": 100.0, "triggers": []}
    for row in db.active_changed_tickers(conn, since=since,
                                         as_of=as_of.isoformat(timespec="seconds"),
                                         limit=max(limit * 8, 100)):
        symbol = str(row["ticker"]).upper()
        if requested and symbol != requested:
            continue
        entry = grouped.setdefault(symbol, {"ticker": symbol, "priority": 0.0, "triggers": []})
        try:
            metadata = json.loads(row.get("metadata_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            metadata = {}
        entry["priority"] = max(entry["priority"], float(row.get("priority_hint") or 0))
        entry["triggers"].append({
            "id": row.get("id"), "type": row.get("trigger_type"),
            "timestamp": row.get("trigger_timestamp"), "source": row.get("source"),
            "metadata": metadata,
        })
    for symbol in db.recent_business_change_candidate_tickers(conn, since=since, limit=limit * 4):
        if requested and symbol.upper() != requested:
            continue
        state = db.latest_business_change_state(conn, symbol) or {}
        entry = grouped.setdefault(symbol, {"ticker": symbol, "priority": 0.0, "triggers": []})
        entry["priority"] = max(entry["priority"], float(state.get("discovery_priority") or 0))
        entry["triggers"].append({"type": "BUSINESS_CHANGE", "source": "Opportunity v3",
                                  "state": state})
    if full_universe and not requested:
        # Triage is only a cheap first pass. Reserve nightly semantic slots for
        # recent, evidence-backed watches before sampling the broad universe.
        backlog = []
        recent = as_of - timedelta(days=7)
        settings = cfg.emerging_discovery_cfg
        for candidate in db.emerging_candidates(conn, limit=500):
            updated = _parse_time(candidate.get("updated_at"))
            if (candidate.get("decision") != "WATCH" or updated is None
                    or updated < recent or updated > as_of
                    or (candidate.get("analyst_review") or {}).get("semantic_status") == "COMPLETE"):
                continue
            cap = _number(((candidate.get("candidate_pack") or {}).get("quote") or {}).get(
                "market_cap"
            ))
            if (cap is None or not float(settings.get("market_cap_min", 150_000_000)) <= cap
                    <= float(settings.get("market_cap_max", 15_000_000_000))):
                continue
            business = float(candidate.get("business_discovery_score") or 0)
            evidence = float(candidate.get("evidence_quality_score") or 0)
            # This is a research-completion queue, not a promotion gate. Keep
            # promising watch candidates visible at the watch thresholds so a
            # strict capital threshold cannot starve their semantic review.
            if (business < float(settings.get("watch_business_discovery_min", 58))
                    or evidence < float(settings.get("watch_evidence_quality_min", 55))):
                continue
            backlog.append((business + evidence, candidate["ticker"]))
        backlog.sort(reverse=True)
        for combined, symbol in backlog[:max(limit * 3 // 5, 1)]:
            entry = grouped.setdefault(
                symbol, {"ticker": symbol, "priority": 0.0, "triggers": []}
            )
            entry["priority"] = max(entry["priority"], 120.0 + combined / 10.0)
            entry["triggers"].append({
                "type": "EMERGING_TRIAGE_BACKLOG", "source": "emerging_candidates",
                "timestamp": as_of.isoformat(timespec="seconds"),
            })
    if full_universe and not requested:
        scanned, diagnostics = _nightly_universe_prefilter(
            cfg, conn, as_of=as_of, limit=max(limit * 4, limit)
        )
        for row in scanned:
            entry = grouped.setdefault(
                row["ticker"], {"ticker": row["ticker"], "priority": 0.0, "triggers": []}
            )
            entry["issuer_id"] = row.get("issuer_id") or entry.get("issuer_id")
            entry["canonical_id"] = row.get("canonical_id") or entry.get("canonical_id")
            entry["exchange"] = row.get("exchange") or entry.get("exchange")
            entry["security_type"] = row.get("security_type") or entry.get("security_type")
            entry["priority"] = max(float(entry["priority"]), float(row["priority"]))
            entry["triggers"].extend(row["triggers"])
    ranked_sources = sorted(
        grouped.values(), key=lambda item: (-item["priority"], item["ticker"])
    )
    if full_universe and not requested:
        for entry in ranked_sources[:max(240, limit)]:
            if entry.get("issuer_id") and entry.get("exchange") and entry.get("security_type"):
                continue
            identity = db.global_discovery_security(
                conn, entry["ticker"], as_of=as_of.isoformat(timespec="seconds"),
            ) or {}
            for field in ("issuer_id", "canonical_id", "exchange", "security_type"):
                entry[field] = entry.get(field) or identity.get(field)
        frozen = ranked_sources[:max(240, limit)]
        if frozen:
            names = [entry["ticker"] for entry in frozen]
            placeholders = ",".join("?" for _ in names)
            references: dict[str, list[str]] = {name: [] for name in names}
            reference_counts = {name: 0 for name in names}
            reference_hashes = {name: hashlib.sha256() for name in names}
            evidence_since = (as_of - timedelta(days=float(
                cfg.emerging_discovery_cfg.get("nightly_evidence_lookback_days", 45)
            ))).isoformat(timespec="seconds")
            for evidence in conn.execute(
                f"""SELECT ticker,evidence_id FROM opportunity_evidence_registry
                    WHERE ticker IN ({placeholders}) AND status='ACTIVE'
                      AND source_timestamp<=?
                      AND COALESCE(NULLIF(retrieved_at,''),created_at)<=?
                      AND COALESCE(NULLIF(retrieved_at,''),created_at)>=?
                    ORDER BY ticker,evidence_id""",
                (*names, as_of.isoformat(timespec="seconds"),
                 as_of.isoformat(timespec="seconds"), evidence_since),
            ):
                name = evidence["ticker"].upper()
                identifier = str(evidence["evidence_id"])
                reference_counts[name] += 1
                reference_hashes[name].update(identifier.encode("utf-8") + b"\n")
                if len(references[name]) < 64:
                    references[name].append(identifier)
            for entry in frozen:
                name = entry["ticker"]
                entry["source_evidence_ids"] = references[name]
                entry["source_evidence_count"] = reference_counts[name]
                entry["source_evidence_fingerprint"] = reference_hashes[name].hexdigest()
        diagnostics["capacity_roster"] = ranked_sources[:max(240, limit)]
    selected = ranked_sources[:limit]
    diagnostics["shortlisted"] = len(selected)
    return selected, diagnostics


def _eligible(pack: dict[str, Any], settings: dict[str, Any], *, explicit: bool) -> tuple[bool, str]:
    universe = pack["universe"]
    if str(universe.get("security_type") or "equity").lower() != "equity":
        return False, "fund/non-operating security"
    exchange = str(universe.get("exchange") or "").upper()
    if exchange and exchange not in {"NYSE", "NASDAQ", "NYSE_AMERICAN"}:
        return False, "v1 supports NYSE/Nasdaq operating companies"
    cap = _number(universe.get("market_cap"))
    if cap is None:
        cap = _number((pack.get("quote") or {}).get("market_cap"))
    if cap is None:
        return (True, "manual market-cap unverified") if explicit else (
            False, "market-cap unverified"
        )
    if not (
        float(settings.get("market_cap_min", 150_000_000)) <= cap
        <= float(settings.get("market_cap_max", 15_000_000_000))
    ):
        return (True, "manual out-of-band research") if explicit else (False, "market-cap band")
    liquidity = _number(universe.get("avg_dollar_volume"))
    if liquidity is None:
        liquidity = _number((pack.get("quote") or {}).get("avg_dollar_volume"))
    floor = float(settings.get("minimum_avg_dollar_volume_usd", 100_000))
    if liquidity is not None and liquidity < floor:
        if settings.get("liquidity_hard_filter", False) and not explicit:
            return False, "liquidity floor"
        return True, "eligible with low-liquidity research penalty"
    if liquidity is None:
        return True, "eligible; liquidity unverified"
    return True, "eligible"


def _gateway_bundle(pack: dict[str, Any]) -> dict[str, Any]:
    evidence = list(pack["evidence_registry"])
    available = [
        row for row in evidence
        if str(row.get("field_state") or "").upper() == "AVAILABLE"
    ]

    def latest_row(*metrics: str, annual_only: bool = False) -> dict[str, Any] | None:
        wanted = set(metrics)
        matches = [item for item in available
                   if str(item.get("metric") or "") in wanted
                   and (not annual_only or str((item.get("metadata") or {}).get(
                       "period_kind") or "").upper() in {"ANNUAL", "TTM", "FY"})]
        return max(matches, key=lambda item: (str(item.get("period") or ""),
                                              str(item.get("source_timestamp") or "")),
                   default=None)

    def latest_value(*metrics: str) -> float | None:
        return _number((latest_row(*metrics) or {}).get("value"))

    annual_rows = {
        target: latest_row(*names, annual_only=True)
        for target, names in {
            "total_revenue": ("revenue", "total_revenue"),
            "free_cash_flow": ("free_cash_flow",),
            "operating_cash_flow": ("operating_cash_flow",),
            "capital_expenditures": ("capital_expenditures", "capex"),
        }.items()
    }
    metric_basis = {
        target: {"period_kind": row["metadata"]["period_kind"],
                 "period_end": row.get("period"), "evidence_id": row.get("evidence_id")}
        for target, row in annual_rows.items() if row is not None
    }
    financial_period = str((((pack.get("deterministic") or {}).get(
        "deep_research_dossier") or {}).get("financing_snapshot") or {}).get(
            "financial_period") or "")
    unreflected_capital_event = bool(financial_period) and any(
        row.get("metric") == "post_period_capital_event"
        and row.get("field_state") == "AVAILABLE"
        and (row.get("metadata") or {}).get("reconciliation_status") == "VERIFIED"
        and str(row.get("period") or "") > financial_period
        for row in evidence
    )
    if unreflected_capital_event:
        annual_rows["free_cash_flow"] = None
        annual_rows["operating_cash_flow"] = None
        annual_rows["capital_expenditures"] = None
        for key in ("free_cash_flow", "operating_cash_flow", "capital_expenditures"):
            metric_basis.pop(key, None)

    quote = pack.get("quote") or {}
    universe = pack.get("universe") or {}
    valuation_metrics = {
        "market_cap": _number(quote.get("market_cap")) or _number(universe.get("market_cap")),
        "enterprise_value": (None if unreflected_capital_event else
                             _number(quote.get("enterprise_value"))),
        "total_revenue": _number((annual_rows["total_revenue"] or {}).get("value")),
        "free_cash_flow": _number((annual_rows["free_cash_flow"] or {}).get("value")),
        "operating_cash_flow": _number((annual_rows["operating_cash_flow"] or {}).get("value")),
        "capital_expenditures": _number((annual_rows["capital_expenditures"] or {}).get("value")),
        "cash": None if unreflected_capital_event else latest_value("cash"),
        "debt": None if unreflected_capital_event else latest_value("debt", "total_debt"),
    }
    return {
        "ticker": pack["ticker"], "company": universe.get("company_name"),
        "universe": universe, "classification": pack["classification"],
        "valuation_context": {"company_metadata": {
            "longName": universe.get("company_name"),
        }, "metrics": {key: value for key, value in valuation_metrics.items()
                       if value is not None},
            "metric_basis": metric_basis,
            "capital_event_unreconciled": unreflected_capital_event,
            "current_price": _number(quote.get("price")),
            "price_timestamp": quote.get("market_as_of") or quote.get("as_of")},
        "quote": quote,
        "evidence_registry": evidence,
        "research_completeness": pack["research_completeness"],
        "provider_status": {}, "event_context": {}, "deterministic_floor": "RESEARCH_ONLY",
    }


def _outbound_quote_ready(candidate: dict[str, Any], settings: dict[str, Any]) -> bool:
    pack = candidate.get("candidate_pack") or {}
    freshness_row = (pack.get("deterministic") or {}).get("freshness") or {}
    quote = pack.get("quote") or {}
    if _number(quote.get("price")) is None:
        return False
    if str(freshness_row.get("quote_status") or "UNVERIFIED").upper() != "CURRENT":
        return False
    age = _number(freshness_row.get("quote_age_hours"))
    return age is not None and age <= float(settings.get("watch_quote_max_age_hours", 96))


def _watch_outbound_eligible(candidate: dict[str, Any], settings: dict[str, Any]) -> bool:
    """Expose strong research leads without weakening promotion/capital gates."""
    if not settings.get("watch_send_telegram", True):
        return False
    if candidate.get("decision") != "WATCH":
        return False
    allowed_stages = {
        str(value).lower() for value in settings.get("watch_allowed_stages", ["full"])
    }
    if str(candidate.get("analysis_stage") or "full").lower() not in allowed_stages:
        return False
    if settings.get("watch_quote_required", True) and not _outbound_quote_ready(candidate, settings):
        return False
    semantic_status = str(candidate.get("semantic_status") or "").upper()
    allowed_statuses = {
        str(value).upper() for value in settings.get(
            "watch_semantic_statuses", ["COMPLETE", "BUSINESS_CHANGE_UNCONFIRMED"]
        )
    }
    if semantic_status not in allowed_statuses:
        return False
    pack = candidate.get("candidate_pack") or {}
    deterministic = pack.get("deterministic") or {}
    anti = deterministic.get("anti_shitco") or {}
    configured_hard = {
        str(value).upper() for value in settings.get("anti_shitco_hard_flags", [])
    }
    observed_flags = {
        str(row.get("flag") or "").upper() for row in anti.get("flags") or []
    }
    if configured_hard & observed_flags:
        return False
    score_floor = float(settings.get("watch_business_discovery_min", 60))
    if semantic_status == "THEME_UNRESOLVED":
        score_floor = max(score_floor, float(settings.get("watch_theme_unresolved_min", 68)))
    return bool(
        float(candidate.get("business_discovery_score") or 0) >= score_floor
        and float(candidate.get("evidence_quality_score") or 0)
        >= float(settings.get("watch_evidence_quality_min", 60))
        and float(candidate.get("freshness_score") or 0)
        >= float(settings.get("watch_freshness_min", 50))
    )


def _render(candidate: dict[str, Any]) -> str:
    pack = candidate["candidate_pack"]
    analyst = candidate["analyst_review"]
    theme = candidate["theme_review"]
    det = pack["deterministic"]
    dossier = det.get("deep_research_dossier") or {}
    maturity = (det.get("business_maturity") or {}).get("label", "UNVERIFIED")
    mix = dossier.get("revenue_mix") or {}
    quality = det.get("evidence_quality") or {}
    expectations = det.get("expectations_gap") or {}
    freshness_row = det.get("freshness") or {}
    quote = pack.get("quote") or {}
    price = _number(quote.get("price"))
    price_text = f"${price:,.2f}" if price is not None else "UNAVAILABLE"
    quote_source = str(quote.get("source") or "unverified")
    quote_at = quote.get("market_as_of") or quote.get("as_of") or "timestamp unavailable"
    expectations_score = analyst.get("expectations_gap_score")
    expectations_text = (f"{float(expectations_score):.0f}/100"
                         if expectations_score is not None else "UNRATED / INSUFFICIENT_DATA")
    freshness_score = analyst.get("freshness_score")
    freshness_text = (f"{float(freshness_score):.0f}/100"
                      if freshness_score is not None else "UNVERIFIED")
    themes = [row.get("name") for row in theme.get("themes") or [] if row.get("name")]
    classification = pack.get("classification") or {}
    company = pack.get("universe", {}).get("company_name") or pack["ticker"]
    industry = classification.get("industry") or "Industry unverified"
    semantic_status = str(candidate.get("semantic_status") or "UNVERIFIED").upper()
    semantic_label = {
        "COMPLETE": "Validated research review",
        "BUSINESS_CHANGE_UNCONFIRMED": "Early watch: current change not yet confirmed",
        "THEME_UNRESOLVED": "Early watch: causal theme still under review",
        "BUSINESS_REVIEW_UNRESOLVED": "Early watch: mini-thesis still under review",
    }.get(semantic_status, semantic_status.replace("_", " ").title())
    milestone = next((row.get("description") for row in analyst.get("milestones") or []
                      if row.get("status") == "PENDING"), "not yet defined")
    risks = list(analyst.get("open_questions") or []) + list(det.get("hard_blockers") or [])
    selected_ids = set(str(value) for value in (
        analyst.get("evidence_ids")
        or candidate.get("discovery_review", {}).get("evidence_ids")
        or (det.get("change_detector") or {}).get("evidence_ids")
        or []
    ))
    sources = []
    for row in pack.get("evidence_registry") or []:
        if str(row.get("evidence_id")) not in selected_ids:
            continue
        locator = str(row.get("source_document") or "").strip()
        if (locator.lower().startswith(("https://", "http://"))
                and locator not in [source["url"] for source in sources]):
            sources.append({
                "url": locator,
                "type": row.get("source_type") or "Verified source",
                "timestamp": str(row.get("source_timestamp") or "")[:10],
            })
        if len(sources) >= 3:
            break
    raw_score = _number(analyst.get("raw_business_discovery_score"))
    if raw_score is None:
        raw_score = _number(candidate.get("raw_business_discovery_score"))
    validated_score = _number(analyst.get("confidence_adjusted_score"))
    if validated_score is None:
        validated_score = _number(candidate.get("business_discovery_score")) or 0.0
    market_cap = _number(pack.get("universe", {}).get("market_cap"))
    market_cap_text = f"${market_cap / 1_000_000_000:.2f}B" if market_cap is not None else "UNAVAILABLE"
    thesis = str(analyst.get("thesis") or "Research hypothesis requires validation").strip()
    thesis = thesis[:260].rsplit(" ", 1)[0] + "..." if len(thesis) > 260 else thesis
    main_risk = str((risks or ["Causal thesis not yet verified"])[0])
    main_risk = main_risk[:170].rsplit(" ", 1)[0] + "..." if len(main_risk) > 170 else main_risk
    milestone = str(milestone or "Not defined")[:150]
    lines = [
        ("🔬 EMERGING BUSINESS · RESEARCH WATCH"
         if candidate.get("decision") == "WATCH"
         else "🔬 EMERGING BUSINESS · RESEARCH REVIEW"),
        f"{pack['ticker']} · {company} · {industry}",
        f"{price_text} · {quote_source} · {quote_at} · market cap {market_cap_text}",
        f"Theme: {', '.join(themes[:2]) or classification.get('primary_theme') or 'unresolved'} · {maturity}",
        f"Status: {semantic_label}",
        f"Thesis: {thesis}",
        f"Discovery {float(raw_score or 0):.0f} raw → {float(validated_score):.0f}/100 adjusted · "
        f"evidence {float(candidate.get('evidence_quality_score') or quality.get('score') or 0):.0f}/100 · "
        f"confidence {analyst.get('quality_confidence') or 'unverified'}",
        f"Financial freshness: {freshness_text} · {freshness_row.get('status', 'UNVERIFIED')}",
        f"⚠️ Main risk: {main_risk}",
        f"📅 Next milestone: {milestone}",
    ]
    if expectations_text != "UNRATED / INSUFFICIENT_DATA":
        lines.append(f"Expectations gap: {expectations_text}")
    if sources:
        for source in sources[:2]:
            stamp = f" · {source['timestamp']}" if source["timestamp"] else ""
            lines.append(f"🔗 {source['type']}{stamp}: {source['url'][:500]}")
    lines.extend([
        f"Decision: {candidate['decision']} · proposed amount $0.00",
        "Research only · no entry signal or capital commitment. Opportunity gates apply.",
    ])
    return "\n".join(lines)


def _promotion_handoff(conn: Any, candidate: dict[str, Any], *, as_of: str) -> None:
    ticker = candidate["ticker"]
    analyst = candidate["analyst_review"]
    pack = candidate["candidate_pack"]
    deterministic = pack["deterministic"]
    handoff_context = {
        "candidate_id": candidate["candidate_id"],
        "discovery_reason": analyst.get("thesis"),
        "hypothesis": analyst.get("handoff_hypothesis"),
        "idea_type": analyst.get("idea_type"),
        "theme": candidate.get("theme_review") or {},
        "business_inflection": candidate.get("discovery_review") or {},
        "scale_mismatch": deterministic.get("scale_mismatch") or {},
        "commercialization": deterministic.get("commercialization") or {},
        "milestones": analyst.get("milestones") or [],
        "survivability": {
            "score": analyst.get("survivability_score"),
            "financing": deterministic.get("financing_and_dilution") or {},
            "anti_shitco": deterministic.get("anti_shitco") or {},
        },
        "expectations_gap": deterministic.get("expectations_gap") or {},
        "freshness": deterministic.get("freshness") or {},
        "deep_research_dossier": deterministic.get("deep_research_dossier") or {},
        "portfolio_fit_preliminary": analyst.get("portfolio_fit_score"),
        "open_questions": analyst.get("open_questions") or [],
        "falsification_criteria": analyst.get("falsification_conditions") or [],
        "evidence_ids": analyst.get("evidence_ids") or [],
        "capital_permission": "NONE", "automatic_trades": 0,
    }
    identity = {
        "issuer": candidate.get("issuer_id") or ticker,
        "thesis": candidate["thesis_fingerprint"], "as_of": as_of,
    }
    db.save_changed_ticker(conn, {
        "ticker": ticker, "trigger_type": "EMERGING_DISCOVERY_PROMOTION",
        "trigger_timestamp": as_of, "source": "emerging_business_discovery",
        "priority_hint": max(float(analyst.get("business_discovery_score") or 0), 70.0),
        "status": "NEW", "metadata": {
            "candidate_id": candidate["candidate_id"],
            "emerging_context": handoff_context,
            "capital_permission": "NONE", "automatic_trades": 0,
        }, "dedupe_key": _hash(identity),
    })
    db.save_opportunity_trace(conn, {
        "ticker": ticker, "as_of": as_of, "stage": "EMERGING_DISCOVERY_HANDOFF",
        "decision": "RESEARCH_NOW", "payload": {
            **handoff_context,
            "upstream_decision": "PROMOTE_TO_OPPORTUNITY",
            "proposed_amount": 0, "automatic_trades": 0,
        }, "fingerprint": _hash({"trace": identity}),
    })


def _latest_pack_metric(pack: dict[str, Any], metric: str) -> float | None:
    values = _series(pack.get("evidence_registry") or [], metric)
    return values[-1]["value"] if values else None


def _attribution_baseline(candidate: dict[str, Any]) -> dict[str, Any]:
    pack = candidate["candidate_pack"]
    quote = pack.get("quote") or {}
    gap = pack["deterministic"].get("expectations_gap") or {}
    return {
        "as_of": pack.get("as_of"), "price": _number(quote.get("price")),
        "market_as_of": quote.get("market_as_of") or quote.get("as_of"),
        "decision": candidate.get("decision"), "state": candidate.get("current_state"),
        "thesis_status": candidate.get("thesis_status"),
        "business_discovery_score": candidate.get("business_discovery_score"),
        "evidence_quality_score": candidate.get("evidence_quality_score"),
        "revenue": _latest_pack_metric(pack, "revenue"),
        "free_cash_flow": _latest_pack_metric(pack, "free_cash_flow"),
        "share_count": _latest_pack_metric(pack, "share_count"),
        "market_cap": _number(pack.get("universe", {}).get("market_cap")),
        "enterprise_value": _latest_pack_metric(pack, "enterprise_value"),
        "price_to_sales": _latest_pack_metric(pack, "price_to_sales"),
        "ev_to_revenue": _latest_pack_metric(pack, "ev_to_revenue"),
        "revision_state": gap.get("revision_state") or {},
        "milestones": [{
            "milestone_id": row.get("milestone_id"), "status": row.get("status"),
            "probability": row.get("probability"),
        } for row in candidate.get("analyst_review", {}).get("milestones") or []],
        "evidence_ids": list(candidate.get("evidence_ids") or []),
        "candidate_pack_fingerprint": _hash({
            "as_of": pack.get("as_of"),
            "evidence": [(row.get("evidence_id"), row.get("value"))
                         for row in pack.get("evidence_registry") or []],
        }),
    }


def run(cfg: Any, conn: Any, *, provider: Any | None = None,
        ticker: str | None = None, stage: str = "full", send: bool = False,
        dry_run: bool = False, as_of: datetime | None = None,
        client: Any | None = None, point_in_time: bool = False,
        job_name: str | None = None, force_research: bool = False) -> dict[str, Any]:
    """Run a bounded research cycle; always returns automatic_trades=0."""
    started = time.perf_counter()
    current = _utc(as_of)
    settings = cfg.emerging_discovery_cfg
    if not settings.get("enabled", False):
        return {"status": "disabled", "candidates": [], "automatic_trades": 0}
    stage = stage.lower()
    if stage not in {"triage", "full", "theme_review"}:
        raise ValueError(f"unsupported Emerging Discovery stage: {stage}")
    if force_research and (not ticker or stage != "full" or point_in_time):
        raise ValueError("force_research requires one current full-run ticker")
    legacy_reconciliation = (
        _reconcile_legacy_theme_fallbacks(conn, as_of=current)
        if not dry_run and not point_in_time else
        {"themes_retired": 0, "candidates_requeued": 0}
    )
    maximum = max(int(settings.get(
        "triage_candidate_limit" if stage == "triage" else "full_candidate_limit",
        12,
    )), 1)
    source_limit = maximum
    if stage == "full" and not ticker and not point_in_time:
        source_limit *= max(int(settings.get("full_source_oversample_factor", 1)), 1)
    sources, universe_diagnostics = _candidate_sources(
        cfg, conn, ticker=ticker, as_of=current, limit=source_limit,
        full_universe=(stage == "full" and not point_in_time
                       and settings.get("nightly_universe_scan_enabled", True)),
    )
    tickers = [row["ticker"] for row in sources]
    if point_in_time:
        quotes = {
            symbol: _historical_quote(provider, symbol, current) for symbol in tickers
        }
    else:
        quotes = provider.get_quotes(tickers, use_cache=True) if provider and tickers else {}
        if provider and stage == "full" and not ticker:
            metadata_targets = [
                symbol for symbol in tickers
                if _number(_quote_dict(quotes.get(symbol)).get("market_cap")) is None
            ][:max(int(settings.get("market_cap_enrichment_limit", 24)), 0)]
            if metadata_targets:
                parameters = inspect.signature(provider.get_quotes).parameters
                accepts_kwargs = any(
                    item.kind == inspect.Parameter.VAR_KEYWORD
                    for item in parameters.values()
                )
                enrichment_options: dict[str, Any] = {"use_cache": True}
                if accepts_kwargs or "max_workers" in parameters:
                    enrichment_options["max_workers"] = min(len(metadata_targets), 8)
                if accepts_kwargs or "include_metadata" in parameters:
                    enrichment_options["include_metadata"] = True
                quotes.update(provider.get_quotes(metadata_targets, **enrichment_options))
    runner = AgentRunner(
        cfg, conn, job_name=job_name or f"emerging_discovery_{stage}", client=client,
    )
    from services import agents
    from services.agents import (emerging_business_analyst,
                                 emerging_discovery_analyst,
                                 emerging_theme_mapper)
    output = []
    calls = 0
    cost = 0.0
    web_used = 0
    agent_statuses: dict[str, int] = {}
    web_statuses: dict[str, int] = {}
    semantic_skipped_runtime = 0
    semantic_not_escalated = 0
    semantic_skipped_provider = 0
    semantic_slots_used = 0
    web_candidates_used = 0
    web_capacity_blocked: set[str] = set()
    agent_circuit_failures = 0
    agent_circuit_open = False
    eligible_processed = 0
    considered_sources = 0
    degraded_prior_retained = 0
    research_reused = 0
    research_deferred = 0
    research_changed = 0
    research_forced = 0
    circuit_threshold = max(int(settings.get("agent_circuit_breaker_failures", 1)), 1)
    recoverable_agent_failures = {
        "api_error", "budget_exceeded", "client_unavailable", "timeout",
        "truncated", "invalid_json", "schema_error", "error",
    }

    def record_agent_result(result: dict[str, Any]) -> None:
        nonlocal calls, cost, agent_circuit_failures, agent_circuit_open
        calls += int(result.get("calls") or 0)
        cost += float(result.get("cost_usd") or 0.0)
        status = str(result.get("status") or "unknown")
        agent_statuses[status] = agent_statuses.get(status, 0) + 1
        if status in recoverable_agent_failures:
            agent_circuit_failures += 1
            if agent_circuit_failures >= circuit_threshold:
                agent_circuit_open = True

    for source in sources:
        symbol = source["ticker"]
        semantic_runtime_budget = max(float(settings.get(
            "semantic_runtime_budget_triage_seconds" if stage == "triage" else
            "semantic_runtime_budget_theme_seconds" if stage == "theme_review" else
            "semantic_runtime_budget_full_seconds",
            300 if stage == "triage" else 480 if stage == "theme_review" else 900,
        )), 0.0)
        semantic_limit = max(int(settings.get(
            "semantic_candidate_limit_triage" if stage == "triage" else
            "semantic_candidate_limit_theme" if stage == "theme_review" else
            "semantic_candidate_limit_full",
            6 if stage != "full" else 4,
        )), 0)
        pack = build_candidate_pack(
            cfg, conn, symbol, quote=quotes.get(symbol), triggers=source["triggers"],
            as_of=current, persist_classification=not dry_run,
            strict_point_in_time=point_in_time,
        )
        eligible, eligibility_reason = _eligible(
            pack, settings, explicit=bool(ticker)
        )
        pack["eligibility"] = {"eligible": eligible, "reason": eligibility_reason}
        if eligible and eligible_processed >= maximum:
            break
        considered_sources += 1
        if not eligible:
            output.append({"ticker": symbol, "decision": "DROP", "reason": eligibility_reason,
                           "candidate_pack": pack, "semantic_status": "INELIGIBLE",
                           "automatic_trades": 0})
            continue
        eligible_processed += 1
        previous_early = db.emerging_candidate(conn, symbol)
        _apply_commercialization_history(pack, previous_early, current)
        cooldown_until = _parse_time((previous_early or {}).get("cooldown_until"))
        prior_pack = (previous_early or {}).get("candidate_pack") or {}
        prior_ids = _material_pack_evidence_ids(prior_pack)
        current_ids = _material_pack_evidence_ids(pack)
        research_fp = _research_fingerprint(pack, cfg) if stage == "full" else None
        refresh_reason = "NOT_FULL_RESEARCH"
        if stage == "full" and not dry_run and not point_in_time:
            refresh_reason = _research_refresh_gate(
                previous_early, research_fp, current, force=force_research,
                max_age_days=float(settings.get("research_refresh_max_age_days", 10)),
                retry_delay_hours=float(settings.get("research_retry_delay_hours", 12)),
            )
            if refresh_reason in {"REUSE_COMPLETED", "DEFER_UNCHANGED_INCOMPLETE",
                                  "DEFER_RETRY_BACKOFF"}:
                retained = dict(previous_early)
                retained.update(research_gate_status=refresh_reason,
                                semantic_status=(previous_early.get("analyst_review") or {}).get(
                                    "semantic_status"),
                                automatic_trades=0, proposed_amount=0)
                output.append(retained)
                if refresh_reason == "REUSE_COMPLETED":
                    research_reused += 1
                else:
                    research_deferred += 1
                continue
            if refresh_reason == "MATERIAL_EVIDENCE_CHANGED":
                research_changed += 1
            elif refresh_reason == "EXPLICIT_CORRECTION_OVERRIDE":
                research_forced += 1
        if (stage == "triage" and previous_early
                and (previous_early.get("analyst_review") or {}).get("semantic_status") == "COMPLETE"
                and current_ids == prior_ids):
            # A bounded triage pass cannot invalidate a completed semantic
            # review when the material evidence itself has not changed.
            output.append({**previous_early, "automatic_trades": 0, "proposed_amount": 0})
            continue
        if (not ticker and cooldown_until and current < cooldown_until
                and current_ids == prior_ids):
            held = dict(previous_early)
            held_state = "INVALIDATED" if previous_early.get("current_state") == "INVALIDATED" \
                else "COOLDOWN"
            held.update(current_state=held_state, decision="DROP",
                        cooldown_reason="no material evidence change",
                        automatic_trades=0, proposed_amount=0)
            if not dry_run and previous_early.get("current_state") == "DROPPED":
                _persist_state_path(
                    conn, held["candidate_id"], symbol, "DROPPED", "COOLDOWN",
                    current.isoformat(timespec="seconds"), list(held.get("evidence_ids") or []),
                    semantic_complete=False,
                )
                db.upsert_emerging_candidate(conn, held)
            output.append(held)
            continue
        web_limit = max(int(settings.get("web_top_n", 3)), 0)
        if (stage == "full" and web_candidates_used < web_limit and not point_in_time
                and settings.get("web_enrichment_enabled", True)
                and pack["research_completeness"]["gap_audit"]):
            web_candidates_used += 1
            try:
                result = web_research_gateway.gateway(cfg, conn).enrich(
                    symbol, _gateway_bundle(pack), mode="EMERGING_DISCOVERY",
                    as_of=current, persist=not dry_run,
                    requester="emerging_discovery_gap_detector",
                )
                web_used += int(result.get("web_research_calls") or 0)
                web_status = str(result.get("status") or "unknown").lower()
                web_statuses[web_status] = web_statuses.get(web_status, 0) + 1
                if result.get("evidence"):
                    pack = build_candidate_pack(
                        cfg, conn, symbol, quote=quotes.get(symbol),
                        triggers=source["triggers"], as_of=current,
                        additional_evidence=result.get("evidence") if dry_run else None,
                        persist_classification=not dry_run,
                        strict_point_in_time=False,
                    )
                    _apply_commercialization_history(pack, previous_early, current)
                    pack["eligibility"] = {"eligible": eligible, "reason": eligibility_reason}
                    pack["web_research"] = {
                        "status": result.get("status"),
                        "evidence_ids": [row.get("evidence_id") for row in result["evidence"]],
                        "remaining_gaps": result.get("remaining_gaps") or [],
                    }
            except Exception as exc:
                pack["web_research"] = {"status": "DEGRADED", "error": str(exc)[:400]}
                web_statuses["degraded"] = web_statuses.get("degraded", 0) + 1
        elif point_in_time and pack["research_completeness"]["gap_audit"]:
            pack["web_research"] = {
                "status": "HISTORICAL_WEB_DISABLED",
                "reason": "Only evidence already observed by as_of may enter replay.",
            }
        elif (stage == "full" and not point_in_time
              and settings.get("web_enrichment_enabled", True)
              and pack["research_completeness"]["gap_audit"]
              and web_candidates_used >= web_limit):
            web_capacity_blocked.add(symbol)
        # Consume semantic capacity only after identity, market-cap and liquidity
        # eligibility are known.  Otherwise mega-caps or unresolved symbols can
        # starve valid early-stage candidates of the bounded agent budget.
        within_semantic_limit = semantic_slots_used < semantic_limit
        within_semantic_runtime = (time.perf_counter() - started) < semantic_runtime_budget
        semantic_eligible = (within_semantic_limit and within_semantic_runtime
                             and not agent_circuit_open)
        if semantic_eligible:
            semantic_slots_used += 1
        if not semantic_eligible:
            if agent_circuit_open:
                semantic_skipped_provider += 1
            elif within_semantic_limit and not within_semantic_runtime:
                semantic_skipped_runtime += 1
            else:
                semantic_not_escalated += 1
        if stage == "theme_review":
            previous = db.emerging_candidate(conn, symbol)
            business_review = (previous or {}).get("discovery_review") or _fallback_discovery(pack)
        elif semantic_eligible and agents.active(cfg, "emerging_discovery_analyst"):
            result = emerging_discovery_analyst.review(cfg, conn, runner, symbol, pack)
            record_agent_result(result)
            business_review = result.get("output") or _fallback_discovery(pack)
        else:
            business_review = _fallback_discovery(pack)
        if (stage != "triage" and semantic_eligible and not agent_circuit_open
                and not business_review.get("fallback")
                and business_review.get("business_change") == "YES"
                and agents.active(cfg, "emerging_theme_mapper")):
            result = emerging_theme_mapper.review(
                cfg, conn, runner, symbol, pack, business_review
            )
            record_agent_result(result)
            theme_review = result.get("output") or _fallback_theme(pack)
        else:
            prior_theme = (previous_early or {}).get("theme_review") or {}
            theme_review = (
                prior_theme if stage == "triage" and current_ids == prior_ids
                and _theme_is_grounded(prior_theme)
                else _fallback_theme(pack)
            )
        weighted_mix = (pack["deterministic"].get("deep_research_dossier") or {}).get(
            "revenue_mix", {}
        )
        theme_review["economic_drivers"] = {
            "status": weighted_mix.get("status") or "UNVERIFIED",
            "primary": weighted_mix.get("primary_driver"),
            "secondary": weighted_mix.get("secondary_driver"),
            "emerging": weighted_mix.get("emerging_driver"),
            "method": "REVENUE_EXPOSURE_WEIGHTED",
        }
        if not _theme_is_grounded(theme_review):
            theme_review = {
                **theme_review,
                "fallback": True,
                "reason": theme_review.get("reason") or "THEME_SEMANTICS_UNRESOLVED",
                "primary_theme_id": None,
            }
        if stage == "theme_review":
            previous = db.emerging_candidate(conn, symbol)
            analyst_review = (previous or {}).get("analyst_review") or _fallback_analyst(
                pack, business_review, theme_review
            )
        elif stage == "triage":
            analyst_review = _fallback_analyst(pack, business_review, theme_review)
            analyst_review["fallback"] = bool(business_review.get("fallback"))
            if (business_review.get("business_change") == "YES"
                    and not business_review.get("fallback")
                    and not pack["deterministic"]["hard_blockers"]):
                analyst_review["decision"] = "DEEP_RESEARCH"
                analyst_review["label"] = "RESEARCH_NOW"
        elif (semantic_eligible and not agent_circuit_open and not business_review.get("fallback")
              and not theme_review.get("fallback")
              and business_review.get("business_change") == "YES"
              and agents.active(cfg, "emerging_business_analyst")):
            result = emerging_business_analyst.review(
                cfg, conn, runner, symbol, pack, business_review, theme_review
            )
            record_agent_result(result)
            analyst_review = result.get("output") or _fallback_analyst(
                pack, business_review, theme_review
            )
        else:
            analyst_review = _fallback_analyst(pack, business_review, theme_review)
        analyst_review = _clamp_decision(
            pack, business_review, theme_review, analyst_review, settings
        )
        if not analyst_review.get("milestones"):
            analyst_review["milestones"] = list(
                pack["deterministic"]["milestone_graph"].get("milestones") or []
            )
        semantic_complete = bool(
            stage == "full" and semantic_eligible
            and business_review.get("business_change") == "YES"
            and not business_review.get("fallback")
            and not theme_review.get("fallback")
            and not analyst_review.get("fallback")
            and _theme_is_grounded(theme_review)
        )
        if agent_circuit_open and business_review.get("fallback"):
            semantic_status = "AGENT_PROVIDER_DEGRADED"
        elif stage == "triage":
            # Triage intentionally stops before causal-theme and mini-thesis
            # review.  This is a planned bounded state, not an agent failure.
            semantic_status = "TRIAGE_ONLY"
        elif not semantic_eligible:
            semantic_status = ("RUNTIME_BUDGET_EXHAUSTED" if within_semantic_limit
                               else "NOT_ESCALATED_BUDGET")
        elif business_review.get("fallback"):
            semantic_status = "DISCOVERY_UNRESOLVED"
        elif business_review.get("business_change") != "YES":
            semantic_status = "BUSINESS_CHANGE_UNCONFIRMED"
        elif theme_review.get("fallback"):
            semantic_status = "THEME_UNRESOLVED"
        elif analyst_review.get("fallback"):
            semantic_status = "BUSINESS_REVIEW_UNRESOLVED"
        elif semantic_complete:
            semantic_status = "COMPLETE"
        else:
            semantic_status = "TRIAGE_ONLY"
        prior_semantic_status = str(
            ((previous_early or {}).get("analyst_review") or {}).get(
                "semantic_status") or ""
        ).upper()
        if (stage == "full" and previous_early and current_ids == prior_ids
                and semantic_status in {
                    "AGENT_PROVIDER_DEGRADED", "DISCOVERY_UNRESOLVED",
                    "RUNTIME_BUDGET_EXHAUSTED", "BUSINESS_REVIEW_UNRESOLVED",
                }
                and prior_semantic_status in {
                    "COMPLETE", "BUSINESS_CHANGE_UNCONFIRMED", "THEME_UNRESOLVED",
                    "BUSINESS_REVIEW_UNRESOLVED",
                }):
            # A temporary provider/budget failure is run health, not new
            # company evidence. Preserve the last healthy thesis instead of
            # replacing it with a fallback generated from identical facts.
            retained = dict(previous_early)
            retained.update({
                "semantic_status": prior_semantic_status,
                "run_semantic_status": "DEGRADED_RETAINED_PRIOR",
                "automatic_trades": 0,
                "proposed_amount": 0,
            })
            output.append(retained)
            degraded_prior_retained += 1
            continue
        analyst_review["semantic_status"] = semantic_status
        decision = analyst_review["decision"]
        target_state = _target_state(decision, pack, semantic_complete=semantic_complete)
        previous = db.emerging_candidate(conn, symbol)
        thesis_status = _thesis_status(previous, pack, analyst_review, current)
        if thesis_status == "INVALIDATED":
            target_state, decision = "INVALIDATED", "DROP"
            analyst_review["decision"] = decision
        elif thesis_status == "WEAKENED" and decision == "PROMOTE_TO_OPPORTUNITY":
            target_state, decision = "DEEP_RESEARCH", "DEEP_RESEARCH"
            analyst_review["decision"] = decision
            analyst_review["label"] = "TOO_EARLY"
        thesis_fingerprint = _material_thesis_fingerprint(
            pack, business_review, theme_review, analyst_review,
            decision=decision, semantic_status=semantic_status,
        )
        if decision == "DROP":
            flags = [row.get("flag") for row in
                     pack["deterministic"]["anti_shitco"].get("flags") or []]
            analyst_review["rejection_reasons"] = list(dict.fromkeys(
                [value for value in flags if value]
                + list(pack["deterministic"].get("hard_blockers") or [])
            ))
            analyst_review["reopen_triggers"] = list(dict.fromkeys(
                list(analyst_review.get("open_questions") or [])
                + [row.get("description") for row in analyst_review.get("milestones") or []
                   if row.get("description")]
                + ["new primary evidence resolves the recorded rejection reason"]
            ))[:12]
        cooldown_until = None
        if decision == "DROP":
            cooldown_until = (current + timedelta(days=float(
                settings.get("cooldown_days", 30)
            ))).isoformat(timespec="seconds")
        if stage == "full":
            research_fp = _research_fingerprint(pack, cfg)
            prior_refresh = prior_pack.get("research_refresh") or {}
            same_research = prior_refresh.get("fingerprint") == research_fp
            completed_research = bool(
                semantic_status == "COMPLETE" and not analyst_review.get("fallback")
                or semantic_status == "BUSINESS_CHANGE_UNCONFIRMED"
                and business_review.get("business_change") == "NO"
                and not business_review.get("fallback")
                and (business_review.get("grounding") or {}).get("status") == "PASS"
            )
            pack["research_refresh"] = {
                "version": RESEARCH_REFRESH_VERSION,
                "fingerprint": research_fp,
                "status": "COMPLETE" if completed_research else "INCOMPLETE",
                "attempt_count": (1 if completed_research else
                                  int(prior_refresh.get("attempt_count") or 0) + 1
                                  if same_research else 1),
                "override_count": (int(prior_refresh.get("override_count") or 0)
                                   if same_research else 0) + int(
                                       refresh_reason == "EXPLICIT_CORRECTION_OVERRIDE"),
                "last_attempt": current.isoformat(timespec="seconds"),
                "last_attempt_reason": refresh_reason,
                "next_review_condition": (
                    "NEW_MATERIAL_EVIDENCE_OR_EXPLICIT_CORRECTION_OVERRIDE"
                    if not completed_research and
                    (int(prior_refresh.get("attempt_count") or 0) + 1
                     if same_research else 1) >= 2 else
                    "NEW_MATERIAL_EVIDENCE_OR_PERIODIC_REVALIDATION"
                    if completed_research else "RETRY_AFTER_BACKOFF_OR_NEW_MATERIAL_EVIDENCE"
                ),
            }
        candidate = {
            "candidate_id": pack["candidate_id"], "ticker": symbol,
            "analysis_stage": stage,
            "issuer_id": pack.get("issuer_id"), "security_id": pack.get("security_id"),
            "event_id": next((str(row.get("id")) for row in source["triggers"]
                              if row.get("id") is not None), None),
            "current_state": target_state, "decision": decision,
            "idea_type": analyst_review.get("idea_type"),
            "primary_theme_id": theme_review.get("primary_theme_id"),
            "business_discovery_score": analyst_review.get("business_discovery_score"),
            "raw_business_discovery_score": analyst_review.get("raw_business_discovery_score"),
            "confidence_adjusted_score": analyst_review.get("confidence_adjusted_score"),
            "quality_confidence": analyst_review.get("quality_confidence"),
            "survivability_score": analyst_review.get("survivability_score"),
            "expectations_gap_score": analyst_review.get("expectations_gap_score"),
            "freshness_score": analyst_review.get("freshness_score"),
            "evidence_quality_score": analyst_review.get("evidence_quality_score"),
            "portfolio_fit_score": analyst_review.get("portfolio_fit_score"),
            "thesis_fingerprint": thesis_fingerprint,
            "evidence_ids": analyst_review.get("evidence_ids") or [],
            "counterevidence_ids": analyst_review.get("counterevidence_ids") or [],
            "candidate_pack": pack, "discovery_review": business_review,
            "theme_review": theme_review, "analyst_review": analyst_review,
            "semantic_status": semantic_status,
            "thesis_status": thesis_status, "cooldown_until": cooldown_until,
            "last_notified_fingerprint": (previous or {}).get("last_notified_fingerprint"),
            "last_notified_at": (previous or {}).get("last_notified_at"),
            "created_at": (previous or {}).get("created_at") or current.isoformat(timespec="seconds"),
            "updated_at": current.isoformat(timespec="seconds"),
            "automatic_trades": 0, "proposed_amount": 0,
        }
        if not dry_run:
            # The FK-bound state history needs the candidate row to exist first.
            initial = dict(candidate)
            initial["current_state"] = (previous or {}).get("current_state") or "DISCOVERED"
            db.upsert_emerging_candidate(conn, initial)
            _persist_state_path(
                conn, candidate["candidate_id"], symbol,
                (previous or {}).get("current_state"), target_state,
                current.isoformat(timespec="seconds"), candidate["evidence_ids"],
                semantic_complete=semantic_complete,
            )
            db.upsert_emerging_candidate(conn, candidate)
            current_revision = _decision_revision_snapshot(candidate)
            previous_revision = _decision_revision_snapshot(previous) if previous else None
            if not previous_revision or any(
                    previous_revision.get(key) != current_revision.get(key)
                    for key in ("decision", "state", "score", "survivability",
                                "evidence_quality", "thesis_fingerprint",
                                "financial_period", "financial_latest",
                                "stale_financial_fields", "financial_evidence",
                                "discovery_review", "analyst_review")):
                reason = ("FINANCIAL_RECONCILIATION" if previous_revision and
                          (previous_revision["financial_latest"] !=
                           current_revision["financial_latest"] or
                           previous_revision["stale_financial_fields"] !=
                           current_revision["stale_financial_fields"])
                          else "RESEARCH_REFRESH" if previous_revision else "INITIAL_RESEARCH")
                db.save_emerging_decision_revision(
                    conn, candidate_id=candidate["candidate_id"], ticker=symbol,
                    observed_at=current.isoformat(timespec="seconds"),
                    revision_version="EBD-FINANCIAL-RECONCILIATION-v1",
                    reason=reason, previous=previous_revision,
                    current=current_revision,
                )
            for theme in theme_review.get("themes") or []:
                if not theme.get("evidence_ids"):
                    continue
                db.upsert_emerging_theme(conn, {**theme, "updated_at": current.isoformat(timespec="seconds")})
                if pack.get("issuer_id"):
                    db.upsert_emerging_theme_link(conn, {
                        "theme_id": theme["theme_id"], "issuer_id": pack["issuer_id"],
                        "ticker": symbol, "relevance": theme.get("relevance"),
                        "confidence": theme.get("confidence"),
                        "evidence_ids": theme.get("evidence_ids") or [],
                        "updated_at": current.isoformat(timespec="seconds"),
                    })
            for milestone in analyst_review.get("milestones") or []:
                milestone_item = {
                    "candidate_id": candidate["candidate_id"], **milestone,
                    "updated_at": current.isoformat(timespec="seconds"),
                }
                db.upsert_emerging_milestone(conn, milestone_item)
                db.save_emerging_milestone_history(conn, {
                    **milestone_item, "observed_at": current.isoformat(timespec="seconds"),
                })
            db.schedule_emerging_attribution(
                conn, candidate_id=candidate["candidate_id"], ticker=symbol,
                as_of=current.isoformat(timespec="seconds"),
                thesis_fingerprint=thesis_fingerprint,
                baseline=_attribution_baseline(candidate),
            )
            if decision == "PROMOTE_TO_OPPORTUNITY":
                _promotion_handoff(conn, candidate, as_of=current.isoformat(timespec="seconds"))
        output.append(candidate)
    outbound = sorted(
        [row for row in output if (
            row.get("decision") in {"DEEP_RESEARCH", "PROMOTE_TO_OPPORTUNITY"}
            and _outbound_quote_ready(row, settings)
        ) or _watch_outbound_eligible(row, settings)], key=lambda row: (
            {"PROMOTE_TO_OPPORTUNITY": 0, "DEEP_RESEARCH": 1, "WATCH": 2}.get(
                str(row.get("decision")), 3
            ),
            {"COMPLETE": 0, "BUSINESS_CHANGE_UNCONFIRMED": 1,
             "THEME_UNRESOLVED": 2, "BUSINESS_REVIEW_UNRESOLVED": 3}.get(
                 str(row.get("semantic_status") or "").upper(), 4
             ),
            -float(row.get("business_discovery_score") or 0),
            -float(row.get("evidence_quality_score") or 0),
        ),
    )[:max(int(settings.get("telegram_max_items", 3)), 0)]
    sent = 0
    if send and not dry_run and cfg.is_telegram_ready():
        from services import digest
        for candidate in outbound:
            previous = db.emerging_candidate(conn, candidate["ticker"]) or {}
            if previous.get("last_notified_fingerprint") == candidate["thesis_fingerprint"]:
                continue
            message = _render(candidate)
            delivered = digest.send_to_telegram(
                cfg.telegram_token, cfg.allowed_chat_id, message
            )
            db.add_alert(
                conn, mode="EMERGING_DISCOVERY", ticker=candidate["ticker"],
                sector=(candidate["candidate_pack"].get("classification") or {}).get("sector"),
                alert_type="emerging_business_discovery", message=message,
                score=float(candidate.get("business_discovery_score") or 0),
                sent_to_telegram=int(delivered), fingerprint=candidate["thesis_fingerprint"],
            )
            if delivered:
                sent += 1
                candidate["last_notified_fingerprint"] = candidate["thesis_fingerprint"]
                candidate["last_notified_at"] = current.isoformat(timespec="seconds")
                db.upsert_emerging_candidate(conn, candidate)
    completed = _utc()
    degraded_statuses = {
        "api_error", "budget_exceeded", "client_unavailable", "prompt_error",
        "schema_error", "timeout", "truncated", "invalid_json", "error",
    }
    degraded_web_statuses = {
        "degraded", "timeout", "web_research_timeout", "provider_unavailable",
        "unavailable", "error", "not_configured", "entitlement_blocked",
    }
    degraded_reasons = []
    if any(name in degraded_statuses for name in agent_statuses):
        degraded_reasons.append("AGENT_DEGRADED")
    if any(name in degraded_web_statuses for name in web_statuses):
        degraded_reasons.append("WEB_RESEARCH_DEGRADED")
    if semantic_skipped_runtime:
        degraded_reasons.append("SEMANTIC_RUNTIME_BUDGET_EXHAUSTED")
    if agent_circuit_open:
        degraded_reasons.append("AGENT_PROVIDER_CIRCUIT_OPEN")
    status = (
        "no_candidates" if not output else
        "degraded" if degraded_reasons else
        "ok"
    )
    fingerprint = _hash({"stage": stage, "as_of": current.isoformat(timespec="minutes"),
                         "tickers": tickers, "dry_run": dry_run})
    from services import emerging_limit_shadow
    capacity_roster = universe_diagnostics.pop("capacity_roster", [])
    stats = {
        "web_calls": web_used,
        "web_statuses": dict(sorted(web_statuses.items())),
        "agent_statuses": dict(sorted(agent_statuses.items())),
        "agent_degraded": status == "degraded",
        "degraded_reasons": degraded_reasons,
        "semantic_skipped_runtime": semantic_skipped_runtime,
        "semantic_skipped_provider": semantic_skipped_provider,
        "agent_circuit_open": agent_circuit_open,
        "semantic_not_escalated": semantic_not_escalated,
        "semantic_completed": sum(row.get("semantic_status") == "COMPLETE" for row in output),
        "eligible_candidates_processed": eligible_processed,
        "degraded_prior_retained": degraded_prior_retained,
        "research_refresh": {
            "reused_completed": research_reused,
            "deferred_incomplete": research_deferred,
            "material_changes": research_changed,
            "explicit_overrides": research_forced,
        },
        "watch_outbound_eligible": sum(
            _watch_outbound_eligible(row, settings) for row in output
        ),
        "legacy_reconciliation": legacy_reconciliation,
        "decisions": {decision: sum(row.get("decision") == decision for row in output)
                      for decision in sorted(DECISIONS)},
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "universe_snapshot_source": (
            "global_discovery_universe_history" if point_in_time
            else "global_discovery_universe"
        ),
        "universe_scan": universe_diagnostics,
        # Preserve lightweight per-candidate routing evidence in the run
        # record. Previously an early market-cap DROP existed only in the
        # transient return value, so a later quality audit could see the
        # aggregate count but not which ticker or filter consumed the slot.
        "candidate_decisions": [{
            "ticker": row.get("ticker"),
            "decision": row.get("decision"),
            "reason": row.get("reason"),
            "semantic_status": row.get("semantic_status") or
                               (row.get("analyst_review") or {}).get("semantic_status"),
            "routing_codes": emerging_limit_shadow.routing_codes(
                row, web_capacity_blocked=row.get("ticker") in web_capacity_blocked),
        } for row in output],
    }
    if stage == "full" and not ticker and not point_in_time:
        stats["limit_shadow"] = emerging_limit_shadow.snapshot(
            as_of=current.isoformat(timespec="seconds"),
            observed_at=completed.isoformat(timespec="seconds"),
            roster=capacity_roster, processed=output,
            control={
                "source_slots": source_limit, "research_slots": maximum,
                "semantic_slots": int(settings.get("semantic_candidate_limit_full", 20)),
                "web_slots": int(settings.get("web_top_n", 8)),
            },
            web_blocked_tickers=web_capacity_blocked,
        )
        stats["limit_shadow"]["prefilter_passed"] = universe_diagnostics.get(
            "prefilter_passed")
        stats["limit_shadow"]["unranked_prefilter_lower_bound"] = max(
            int(universe_diagnostics.get("prefilter_passed") or 0)
            - len(capacity_roster), 0)
    run_id = None
    if not dry_run:
        run_id = db.save_emerging_discovery_run(conn, {
            "created_at": current.isoformat(timespec="seconds"),
            "completed_at": completed.isoformat(timespec="seconds"),
            "stage": stage, "as_of": current.isoformat(timespec="seconds"),
            "status": status, "dry_run": False, "input_count": considered_sources,
            "candidate_count": len(output),
            "promoted_count": sum(row.get("decision") == "PROMOTE_TO_OPPORTUNITY"
                                  for row in output),
            "agent_calls": calls, "cost_usd": round(cost, 6),
            "telegram_sends": sent, "model_versions": _emerging_model_versions(),
            "prompt_versions": PROMPT_VERSIONS, "stats": stats,
            "fingerprint": fingerprint,
        })
    return {
        "status": status, "version": VERSION, "stage": stage,
        "run_id": run_id,
        "as_of": current.isoformat(timespec="seconds"), "candidates": output,
        "outbound": outbound, "agent_calls": calls, "cost_usd": round(cost, 6),
        "web_calls": web_used, "telegram_sends": sent, "dry_run": dry_run,
        "manual_confirmation_required": True, "automatic_trades": 0,
        "stats": stats, "legacy_reconciliation": legacy_reconciliation,
    }


def replay(cfg: Any, conn: Any, ticker: str, *, as_of: datetime,
           provider: Any | None = None) -> dict[str, Any]:
    """Point-in-time scaffold: no future evidence, no persistence, no send."""
    result = run(
        cfg, conn, provider=provider, ticker=ticker, stage="full", send=False,
        dry_run=True, as_of=as_of, point_in_time=True,
    )
    candidate = (result.get("candidates") or [{}])[0]
    quote = (candidate.get("candidate_pack") or {}).get("quote") or {}
    universe = (candidate.get("candidate_pack") or {}).get("universe") or {}
    result["replay"] = {
        "as_of_enforced": True, "future_evidence_rejected": True,
        "current_universe_fallback": False, "current_quote_fallback": False,
        "historical_universe_status": "AVAILABLE" if universe.get("canonical_id")
                                      else "UNAVAILABLE",
        "historical_market_data_status": quote.get("historical_status", "UNAVAILABLE"),
        "historical_web_status": "DISABLED_UNLESS_ALREADY_OBSERVED",
        "survivorship_note": (
            "Point-in-time membership is enforced. Full delisted/bankrupt/acquired "
            "coverage remains a v1.1/v2 data-provider extension."
        ),
    }
    return result


def evaluate_attribution(conn: Any, *, provider: Any | None = None,
                         as_of: datetime | None = None, limit: int = 100
                         ) -> dict[str, Any]:
    """Evaluate due 30/90/180/365-day research outcomes without execution."""
    current = _utc(as_of)
    rows = [dict(row) for row in conn.execute(
        """SELECT * FROM emerging_attribution
           WHERE status='PENDING' AND due_at<=? ORDER BY due_at LIMIT ?""",
        (current.isoformat(timespec="seconds"), max(int(limit), 1)),
    ).fetchall()]
    tickers = sorted({str(row["ticker"]).upper() for row in rows})
    quotes = provider.get_quotes(tickers, use_cache=True) if provider and tickers else {}
    evaluated = []
    unavailable = []
    for row in rows:
        candidate_row = conn.execute(
            "SELECT candidate_pack_json,decision,thesis_status FROM emerging_candidates "
            "WHERE candidate_id=?", (row["candidate_id"],),
        ).fetchone()
        if not candidate_row:
            unavailable.append({"id": row["id"], "reason": "candidate missing"})
            continue
        try:
            baseline = json.loads(row.get("baseline_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            baseline = {}
        if not baseline or not row.get("thesis_fingerprint"):
            conn.execute(
                "UPDATE emerging_attribution SET status='BASELINE_UNAVAILABLE' WHERE id=?",
                (row["id"],),
            )
            unavailable.append({"id": row["id"], "ticker": row["ticker"],
                                "reason": "immutable baseline unavailable"})
            continue
        pack = json.loads(candidate_row["candidate_pack_json"] or "{}")
        initial_price = _number(baseline.get("price"))
        current_price = _number(_quote_dict(quotes.get(row["ticker"])).get("price"))
        price_change = (
            round((current_price / initial_price - 1.0) * 100.0, 2)
            if initial_price not in {None, 0} and current_price is not None else None
        )
        metric_changes = {}
        for metric in ("revenue", "free_cash_flow", "share_count", "enterprise_value",
                       "price_to_sales", "ev_to_revenue"):
            before = _number(baseline.get(metric))
            after = _latest_pack_metric(pack, metric)
            metric_changes[metric] = {
                "before": before, "after": after,
                "change_pct": _pct_change(after, before),
            }
        current_revision = (
            pack.get("deterministic", {}).get("expectations_gap", {}).get("revision_state")
            or {}
        )
        revision_changes = {}
        for key in set((baseline.get("revision_state") or {})) | set(current_revision):
            before = _number((baseline.get("revision_state") or {}).get(key))
            after = _number(current_revision.get(key))
            revision_changes[key] = {"before": before, "after": after,
                                     "change": (after - before)
                                     if before is not None and after is not None else None}
        milestone_rows = [dict(item) for item in conn.execute(
            "SELECT milestone_id,status,probability,expected_by FROM emerging_milestones "
            "WHERE candidate_id=? ORDER BY milestone_id", (row["candidate_id"],)
        ).fetchall()]
        discovery_at = _parse_time(row.get("discovery_as_of"))
        drawdown = _path_drawdown(
            provider, row["ticker"], discovery_at, current
        ) if discovery_at else None
        outcome = {
            "initial_price": initial_price, "current_price": current_price,
            "price_change_pct": price_change,
            "maximum_drawdown_pct": drawdown,
            "original_decision": baseline.get("decision"),
            "original_state": baseline.get("state"),
            "original_thesis_status": baseline.get("thesis_status"),
            "current_thesis_status": candidate_row["thesis_status"],
            "horizon_days": row["horizon_days"],
            "fundamental_metric_changes": metric_changes,
            "estimate_revision_changes": revision_changes,
            "milestones": milestone_rows,
            "milestones_achieved": sum(item.get("status") == "ACHIEVED"
                                       for item in milestone_rows),
            "valuation_change_available": any(
                metric_changes[key]["change_pct"] is not None
                for key in ("enterprise_value", "price_to_sales", "ev_to_revenue")
            ),
            "business_thesis_still_valid": candidate_row["thesis_status"] not in {
                "INVALIDATED", "WEAKENED",
            },
            "evaluation_completeness": "FULL" if price_change is not None else "PARTIAL",
            "automatic_trades": 0,
        }
        conn.execute(
            """UPDATE emerging_attribution
               SET evaluated_at=?,outcome_json=?,status='EVALUATED' WHERE id=?""",
            (current.isoformat(timespec="seconds"), json.dumps(outcome), row["id"]),
        )
        evaluated.append({"ticker": row["ticker"], **outcome})
    conn.commit()
    return {"status": "ok", "evaluated": evaluated, "unavailable": unavailable,
            "automatic_trades": 0}


def status(conn: Any, *, limit: int = 30) -> dict[str, Any]:
    candidates = []
    for row in db.emerging_candidates(conn, limit=limit):
        item = {
            key: row.get(key) for key in (
                "candidate_id", "ticker", "issuer_id", "current_state", "decision",
                "idea_type", "primary_theme_id", "business_discovery_score",
                "survivability_score", "expectations_gap_score", "freshness_score",
                "evidence_quality_score", "portfolio_fit_score", "thesis_status",
                "cooldown_until", "updated_at",
            )
        }
        # It is deliberately stored with the agent record rather than inferred
        # from a WATCH state: a bounded triage is not a completed semantic pass.
        item["semantic_status"] = (row.get("analyst_review") or {}).get(
            "semantic_status", "LEGACY_UNKNOWN"
        )
        candidates.append(item)
    themes = [dict(row) for row in conn.execute(
        """SELECT theme_id,name,maturity,crowding,confidence,status,updated_at
             FROM emerging_themes ORDER BY updated_at DESC LIMIT ?""", (limit,)
    ).fetchall()]
    latest_run = conn.execute(
        "SELECT * FROM emerging_discovery_runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    run = dict(latest_run) if latest_run else None
    if run:
        for source, target in (("stats_json", "stats"),
                               ("model_versions_json", "model_versions"),
                               ("prompt_versions_json", "prompt_versions")):
            try:
                run[target] = json.loads(run.pop(source) or "{}")
            except (TypeError, json.JSONDecodeError):
                run[target] = {}
    return {
        "version": VERSION, "latest_run": run,
        "candidates": candidates, "themes": themes,
        "automatic_trades": 0,
    }
