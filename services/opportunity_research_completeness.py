"""Diagnose Opportunity research coverage independently from idea quality."""
from __future__ import annotations

import math
from typing import Any


GAP_CLASSES = {
    "TRULY_NOT_DISCLOSED", "PROVIDER_NO_COVERAGE", "PROVIDER_UNAVAILABLE",
    "EXTRACTION_MISS", "ENTITY_MAPPING_MISS", "DOCUMENT_MISS",
    "DERIVABLE_BUT_NOT_COMPUTED", "NOT_APPLICABLE", "WEB_RESEARCH_REQUIRED",
}
_RANK = {"UNAVAILABLE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}
_SCORE = {"UNAVAILABLE": 0.0, "LOW": 40.0, "MEDIUM": 72.0, "HIGH": 100.0}
_WEIGHTS = {
    "IDENTITY": 10, "BUSINESS": 15, "FINANCIALS": 15, "BALANCE_SHEET": 10,
    "VALUATION": 15, "EXPECTATIONS": 10, "EVENTS": 10,
    "PORTFOLIO_CLASSIFICATION": 5, "TIMING": 10,
}
_CRITICAL = {
    "OPERATING_COMPANY": {
        "IDENTITY", "BUSINESS", "FINANCIALS", "BALANCE_SHEET", "VALUATION",
        "EVENTS", "PORTFOLIO_CLASSIFICATION", "TIMING",
    },
    "CYCLICAL_MEMORY": {
        "IDENTITY", "BUSINESS", "FINANCIALS", "BALANCE_SHEET", "VALUATION",
        "EXPECTATIONS", "EVENTS", "PORTFOLIO_CLASSIFICATION", "TIMING",
    },
    "TURNAROUND": {
        "IDENTITY", "BUSINESS", "FINANCIALS", "BALANCE_SHEET", "VALUATION",
        "EVENTS", "PORTFOLIO_CLASSIFICATION", "TIMING",
    },
    "M&A_TRANSFORMATION": {
        "IDENTITY", "BUSINESS", "FINANCIALS", "BALANCE_SHEET", "VALUATION",
        "EVENTS", "PORTFOLIO_CLASSIFICATION", "TIMING",
    },
    "HIGH_GROWTH_UNPROFITABLE": {
        "IDENTITY", "BUSINESS", "FINANCIALS", "BALANCE_SHEET", "VALUATION",
        "EVENTS", "PORTFOLIO_CLASSIFICATION", "TIMING",
    },
    "HIGH_GROWTH_CAPITAL_INTENSIVE": {
        "IDENTITY", "BUSINESS", "FINANCIALS", "BALANCE_SHEET", "VALUATION",
        "EVENTS", "PORTFOLIO_CLASSIFICATION", "TIMING",
    },
    "COMMODITY_MINER": {
        "IDENTITY", "BUSINESS", "FINANCIALS", "BALANCE_SHEET", "VALUATION",
        "EVENTS", "PORTFOLIO_CLASSIFICATION", "TIMING",
    },
    "FINANCIAL": {
        "IDENTITY", "BUSINESS", "FINANCIALS", "BALANCE_SHEET", "VALUATION",
        "EVENTS", "PORTFOLIO_CLASSIFICATION", "TIMING",
    },
    "ETF": {"IDENTITY", "VALUATION", "EVENTS", "PORTFOLIO_CLASSIFICATION", "TIMING"},
}


def _number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _available(evidence: list[dict[str, Any]], metrics: set[str], *,
               scopes: set[str] | None = None) -> list[dict[str, Any]]:
    return [row for row in evidence
            if str(row.get("field_state") or "").upper() == "AVAILABLE"
            and str(row.get("freshness_status") or "FRESH").upper() != "STALE"
            and str(row.get("metric") or "") in metrics
            and (not scopes or str(row.get("scope") or "") in scopes)]


def _dimension(confidence: str, reason: str, *, sources: list[str] | None = None,
               critical: bool = False) -> dict[str, Any]:
    return {
        "status": "AVAILABLE" if confidence in {"MEDIUM", "HIGH"} else
                  "PARTIAL" if confidence == "LOW" else "UNAVAILABLE",
        "confidence": confidence, "critical": critical, "reason": reason,
        "sources": list(dict.fromkeys(sources or [])),
    }


def _gap(field: str, classification: str, reason: str, *, required: bool,
         current_status: str = "UNAVAILABLE", source: str | None = None) -> dict[str, Any]:
    if classification not in GAP_CLASSES:
        raise ValueError(f"invalid Opportunity research gap class: {classification}")
    return {
        "field": field, "current_status": current_status, "gap_class": classification,
        "reason": reason, "required_for_capital": required, "source": source,
    }


def assess(bundle: dict[str, Any], *, classification: dict[str, Any], profile: str,
           provider_status: dict[str, Any] | None = None,
           event_context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return completeness, confidence, dimensions, and diagnosed missing fields."""
    provider_status = provider_status or {}
    event_context = event_context or {}
    evidence = list(bundle.get("evidence_registry") or [])
    universe = bundle.get("universe") or {}
    valuation = bundle.get("valuation_context") or {}
    metrics = valuation.get("metrics") or {}
    metric_provenance = valuation.get("metric_provenance") or {}
    expectation = bundle.get("expectation_change_summary") or {}
    timing = bundle.get("entry_timing") or {}
    portfolio = bundle.get("portfolio_context") or {}
    critical = _CRITICAL.get(profile, _CRITICAL["OPERATING_COMPANY"])
    dimensions: dict[str, dict[str, Any]] = {}
    gaps: list[dict[str, Any]] = []

    identity_ok = bool(universe.get("canonical_id") and universe.get("issuer_id")
                       and universe.get("security_type") and bundle.get("company"))
    dimensions["IDENTITY"] = _dimension(
        "HIGH" if identity_ok else "UNAVAILABLE",
        "canonical security and issuer mapping verified" if identity_ok else
        "canonical security or issuer identity is incomplete",
        sources=[str(universe.get("source") or "global_universe")],
        critical="IDENTITY" in critical,
    )
    if not identity_ok:
        gaps.append(_gap("company_identity", "ENTITY_MAPPING_MISS",
                         "canonical security or issuer mapping incomplete", required=True))

    official_types = {"sec_filing", "company_release", "company_ir", "regulatory_filing"}
    business_rows = [row for row in _available(evidence, {
        "revenue_growth", "revenue", "annual_recurring_revenue",
        "annual_recurring_revenue_growth", "net_new_arr", "subscription_revenue",
        "subscription_revenue_growth", "orders_growth", "backlog_growth", "book_to_bill",
        "customer_mix", "end_market", "capacity", "contract", "transformation",
        "acquisition", "business_perimeter_change",
    }) if str(row.get("source_type") or "") in official_types]
    business_conf = "HIGH" if len(business_rows) >= 3 else "MEDIUM" if business_rows else "UNAVAILABLE"
    if profile == "ETF":
        business_conf = "MEDIUM"
    dimensions["BUSINESS"] = _dimension(
        business_conf, ("not applicable to a pooled fund" if profile == "ETF" else
                        f"{len(business_rows)} current first-party business fact(s)"),
        sources=[str(row.get("source_document")) for row in business_rows[:5]],
        critical="BUSINESS" in critical,
    )
    if not business_rows and profile != "ETF":
        sec_state = str(provider_status.get("sec") or "").upper()
        ir_state = str(provider_status.get("company_ir") or "").upper()
        gap_class = "PROVIDER_UNAVAILABLE" if any("UNAVAILABLE" in value for value in (sec_state, ir_state)) \
            else "DOCUMENT_MISS" if ir_state in {"SOURCE_NOT_CONFIGURED", "NO_DOCUMENTS"} \
            else "EXTRACTION_MISS"
        gaps.append(_gap("latest_company_evidence", gap_class,
                         "no current first-party business facts entered the bundle",
                         required="BUSINESS" in critical, source=f"SEC={sec_state};IR={ir_state}"))

    revenue_rows = _available(evidence, {
        "revenue", "revenue_growth", "subscription_revenue", "subscription_revenue_growth",
    }, scopes={"company"})
    margin_rows = _available(evidence, {"margin", "gross_margin", "operating_margin"})
    gross_margin_rows = [row for row in margin_rows if row.get("metric") == "gross_margin"
                         or (row.get("metric") == "margin" and isinstance(row.get("value"), dict)
                             and row["value"].get("type") == "gross")]
    operating_margin_rows = [row for row in margin_rows
                             if row.get("metric") == "operating_margin"
                             or (row.get("metric") == "margin" and isinstance(row.get("value"), dict)
                                 and row["value"].get("type") == "operating")]
    fcf_rows = _available(evidence, {"free_cash_flow"})
    inventory_rows = _available(evidence, {"inventory", "inventory_change"})
    capex_rows = _available(evidence, {"capital_expenditures", "capex"})
    pricing_rows = _available(evidence, {"pricing", "average_selling_price"})
    supply_rows = _available(evidence, {"supply_demand", "capacity"})
    provider_financials = {
        "revenue": _number(metrics.get("total_revenue")),
        "revenue_growth": _number(metrics.get("revenue_growth")),
        "gross_margin": _number(metrics.get("gross_margin")),
        "operating_margin": _number(metrics.get("operating_margin")),
        "free_cash_flow": _number(metrics.get("free_cash_flow")),
    }
    financial_count = len(revenue_rows) + len(margin_rows) + len(fcf_rows)
    provider_count = sum(value is not None for value in provider_financials.values())
    financial_conf = "HIGH" if financial_count >= 3 else "MEDIUM" if financial_count >= 1 \
        else "LOW" if provider_count >= 3 else "UNAVAILABLE"
    if profile == "ETF":
        financial_conf = "MEDIUM"
    dimensions["FINANCIALS"] = _dimension(
        financial_conf,
        ("company financial statements are not applicable to a pooled fund"
         if profile == "ETF" else
         f"first-party financial facts={financial_count}; structured fallback fields={provider_count}"),
        sources=[str(row.get("source_document")) for row in (revenue_rows + margin_rows + fcf_rows)[:5]]
                + ([str(valuation.get("valuation_source"))] if provider_count else []),
        critical="FINANCIALS" in critical,
    )
    for field, rows, fallback in (() if profile == "ETF" else (
        ("latest_revenue", revenue_rows, provider_financials["revenue"]),
        ("gross_or_operating_margin", margin_rows,
         provider_financials["gross_margin"] or provider_financials["operating_margin"]),
        ("free_cash_flow", fcf_rows, provider_financials["free_cash_flow"]),
    )):
        if rows:
            continue
        if fallback is not None:
            gaps.append(_gap(field, "EXTRACTION_MISS",
                             "structured provider has the field but primary-document extraction did not",
                             required="FINANCIALS" in critical, current_status="PARTIAL",
                             source=str(valuation.get("valuation_source"))))
        else:
            gaps.append(_gap(field, "TRULY_NOT_DISCLOSED",
                             "not present in accepted current evidence or structured provider",
                             required="FINANCIALS" in critical))

    cash = _number(metrics.get("cash"))
    debt = _number(metrics.get("debt"))
    net_debt = _number(metrics.get("net_debt"))
    if net_debt is None and cash is not None and debt is not None:
        net_debt = debt - cash
        metrics["net_debt"] = net_debt
    balance_conf = "HIGH" if cash is not None and debt is not None else \
        "MEDIUM" if cash is not None or debt is not None else "UNAVAILABLE"
    if profile == "ETF":
        balance_conf = "MEDIUM"
    balance_sources = [str((metric_provenance.get(key) or {}).get("source_document")
                           or valuation.get("valuation_source")) for key in ("cash", "debt")]
    dimensions["BALANCE_SHEET"] = _dimension(
        balance_conf, ("company balance sheet is not applicable to a pooled fund"
        if profile == "ETF" else "cash/debt/net debt available" if balance_conf == "HIGH" else
        "cash or debt coverage incomplete"), sources=balance_sources,
        critical="BALANCE_SHEET" in critical,
    )
    if cash is None and profile != "ETF":
        gaps.append(_gap("cash", "PROVIDER_NO_COVERAGE", "cash not returned by current providers",
                         required="BALANCE_SHEET" in critical))
    if debt is None and profile != "ETF":
        gaps.append(_gap("debt", "PROVIDER_NO_COVERAGE", "debt not returned by current providers",
                         required="BALANCE_SHEET" in critical))
    if net_debt is not None:
        bundle.setdefault("derived_metrics", {})["net_debt"] = net_debt
    elif cash is not None and debt is not None:
        gaps.append(_gap("net_debt", "DERIVABLE_BUT_NOT_COMPUTED",
                         "cash and debt are present", required="BALANCE_SHEET" in critical))

    valuation_status = str(valuation.get("valuation_status") or "UNAVAILABLE").upper()
    metric_candidates = (
        ("nav_price", "premium_discount_pct", "expense_ratio",
         "fund_total_assets", "holdings_count") if profile == "ETF" else
        ("forward_pe", "ev_to_ebitda", "price_to_sales", "fcf_yield")
    )
    decision_metrics = [key for key in metric_candidates
                        if _number(metrics.get(key)) is not None]
    required_count = 2 if profile == "ETF" else 2
    valuation_conf = "HIGH" if len(decision_metrics) >= required_count \
        and valuation_status == "AVAILABLE" else \
        "MEDIUM" if decision_metrics else "UNAVAILABLE"
    dimensions["VALUATION"] = _dimension(
        valuation_conf, f"decision-useful metrics: {', '.join(decision_metrics) or 'none'}",
        sources=[str(valuation.get("valuation_source"))], critical="VALUATION" in critical,
    )
    if not decision_metrics:
        gaps.append(_gap("valuation", "PROVIDER_NO_COVERAGE",
                         ("no NAV/fee/AUM fund metric available" if profile == "ETF" else
                          "no decision-useful valuation metric available"),
                         required="VALUATION" in critical))

    breadth = expectation.get("analyst_revision_breadth") or {}
    estimates = expectation.get("estimate_revisions") or {}
    feed = str((expectation.get("data_quality") or {}).get("analyst_revision_feed") or "UNAVAILABLE")
    has_expectations = bool(breadth or estimates)
    revision_conf = str(expectation.get("revision_confidence") or "LOW").upper()
    component_conf = str(expectation.get("expectation_confidence") or (
        "MEDIUM" if has_expectations else "UNAVAILABLE"
    )).upper()
    expectations_conf = "HIGH" if has_expectations and revision_conf == "HIGH" \
        and component_conf == "HIGH" else \
        "MEDIUM" if has_expectations and component_conf in {"MEDIUM", "HIGH"} else \
        "LOW" if has_expectations else "UNAVAILABLE"
    dimensions["EXPECTATIONS"] = _dimension(
        expectations_conf,
        f"analyst/estimate evidence present; own-history confidence={revision_conf}" if has_expectations
        else "no analyst or estimate evidence",
        sources=[feed], critical="EXPECTATIONS" in critical,
    )
    if not has_expectations:
        gap_class = "PROVIDER_UNAVAILABLE" if "UNAVAILABLE" in feed else "PROVIDER_NO_COVERAGE"
        gaps.append(_gap("analyst_and_estimate_context", gap_class,
                         "no normalized analyst/estimate evidence available",
                         required="EXPECTATIONS" in critical, source=feed))
    if has_expectations and revision_conf == "LOW":
        gaps.append(_gap("estimate_revision_history", "PROVIDER_NO_COVERAGE",
                         "own snapshot history is not yet deep enough for high-confidence windows",
                         required=False, current_status="LOW_CONFIDENCE", source=feed))

    event_status = str(event_context.get("status") or "NO_KNOWN_MATERIAL_EVENT").upper()
    pending = event_status in {"EVENT_PENDING", "POST_EVENT_DATA_PENDING",
                               "POST_EVENT_RESEARCH_REQUIRED", "DATA_DEGRADED"}
    earnings_status = str(event_context.get("earnings_status") or "").upper()
    event_conf = "LOW" if pending or earnings_status == "EARNINGS_DATE_SOURCE_UNAVAILABLE" \
        else "MEDIUM"
    dimensions["EVENTS"] = _dimension(
        event_conf, event_context.get("reason") or event_status,
        sources=list(event_context.get("sources") or []), critical="EVENTS" in critical,
    )
    if pending:
        gaps.append(_gap("material_event_state", "PROVIDER_UNAVAILABLE"
                         if event_status == "DATA_DEGRADED" else
                         "TRULY_NOT_DISCLOSED" if not event_context.get("sources")
                         else "DOCUMENT_MISS", event_context.get("reason") or event_status,
                         required="EVENTS" in critical, current_status=event_status,
                         source=", ".join(event_context.get("sources") or [])))
    if earnings_status == "EARNINGS_DATE_SOURCE_UNAVAILABLE":
        gaps.append(_gap("earnings_date", "PROVIDER_NO_COVERAGE",
                         "official or explicitly estimated earnings date unavailable",
                         required=False, source=", ".join(event_context.get("sources") or [])))

    classification_ok = classification.get("status") == "AVAILABLE" and classification.get("sector")
    class_conf = str(classification.get("confidence") or "LOW").upper() if classification_ok \
        else "UNAVAILABLE"
    dimensions["PORTFOLIO_CLASSIFICATION"] = _dimension(
        class_conf, "sector/theme mapping available" if classification_ok else
        "sector/theme mapping unavailable", sources=[str(classification.get("source"))],
        critical="PORTFOLIO_CLASSIFICATION" in critical,
    )
    if not classification_ok:
        gaps.append(_gap("sector_and_cluster", str(classification.get("gap_class") or
                         "ENTITY_MAPPING_MISS"), "portfolio taxonomy mapping unavailable",
                         required="PORTFOLIO_CLASSIFICATION" in critical))
    elif _RANK[class_conf] < _RANK["MEDIUM"]:
        gaps.append(_gap("sector_and_cluster", "ENTITY_MAPPING_MISS",
                         "portfolio taxonomy mapping is low-confidence and cannot drive capital math",
                         required="PORTFOLIO_CLASSIFICATION" in critical,
                         current_status="LOW_CONFIDENCE",
                         source=str(classification.get("source") or "")))

    timing_conf = str(timing.get("confidence") or "UNAVAILABLE").upper()
    if timing_conf not in _RANK:
        timing_conf = "LOW"
    dimensions["TIMING"] = _dimension(
        timing_conf, f"timing score={timing.get('score')}; decision={timing.get('decision')}",
        sources=[str((bundle.get("price_response") or {}).get("source"))],
        critical="TIMING" in critical,
    )

    score = round(sum(_WEIGHTS[name] * _SCORE[spec["confidence"]] / 100.0
                      for name, spec in dimensions.items()), 1)
    critical_failures = [name for name in critical
                         if _RANK[dimensions[name]["confidence"]] < _RANK["MEDIUM"]]
    derating = bundle.get("rerating_diagnostics") or {}
    if derating.get("material_drawdown") and derating.get("status") != "VERIFIED" \
            and profile != "ETF":
        critical_failures.append("DERATING_CAUSE")
        score = round(max(score - 10.0, 0.0), 1)
        gaps.append(_gap("derating_cause", "WEB_RESEARCH_REQUIRED",
                         "material drawdown lacks an attributable causal explanation",
                         required=True))
    if profile == "CYCLICAL_MEMORY":
        cyclical_requirements = {
            "CYCLICAL_INVENTORY": bool(inventory_rows),
            "CYCLICAL_CAPEX": bool(capex_rows),
            "CYCLICAL_PRICING_SUPPLY": bool(pricing_rows or supply_rows),
        }
        missing_cyclical = [name for name, available in cyclical_requirements.items()
                            if not available]
        critical_failures.extend(missing_cyclical)
        score = round(max(score - 5.0 * len(missing_cyclical), 0.0), 1)
    confidence = "HIGH" if score >= 85 and not critical_failures else \
        "MEDIUM" if score >= 65 and len(critical_failures) <= 1 else "LOW"
    def field_row(field: str, available: bool, source: str | None, *,
                  required: bool, gap_class: str = "TRULY_NOT_DISCLOSED",
                  confidence_value: str = "HIGH", detail: Any = None) -> dict[str, Any]:
        return {
            "field": field,
            "status": "AVAILABLE" if available else gap_class,
            "source": source, "required_for_capital": required,
            "confidence": confidence_value if available else "LOW",
            "detail": detail,
        }
    company_revenue = _available(evidence, {"revenue"}, scopes={"company"})
    company_growth = _available(evidence, {"revenue_growth"}, scopes={"company"})
    segment_mix = _available(evidence, {"revenue", "revenue_growth", "end_market"},
                             scopes={"segment", "customer_group", "end_market"})
    guidance_rows = _available(evidence, {"guidance"})
    reset_known = bool(business_rows) or profile == "ETF"
    field_audit = [
        field_row("company_identity", identity_ok, "global_universe", required=True,
                  gap_class="ENTITY_MAPPING_MISS"),
        field_row("sector", bool(classification.get("sector")), classification.get("source"),
                  required=True, gap_class="ENTITY_MAPPING_MISS",
                  confidence_value=class_conf,
                  detail=classification.get("sector")),
        field_row("industry", bool(classification.get("industry")), classification.get("source"),
                  required=False, gap_class="PROVIDER_NO_COVERAGE",
                  confidence_value=class_conf,
                  detail=classification.get("industry")),
        field_row("theme_cluster", bool(classification.get("primary_theme")),
                  classification.get("source"), required=True,
                  gap_class="ENTITY_MAPPING_MISS", confidence_value=class_conf, detail={
                      "primary": classification.get("primary_theme"),
                      "secondary": classification.get("secondary_themes"),
                      "cluster": classification.get("cluster"),
                  }),
        field_row("latest_revenue", bool(company_revenue) or provider_financials["revenue"] is not None,
                  str((company_revenue[0] if company_revenue else {}).get("source_document")
                      or valuation.get("valuation_source")), required="FINANCIALS" in critical,
                  gap_class="EXTRACTION_MISS" if provider_financials["revenue"] is not None
                  else "TRULY_NOT_DISCLOSED"),
        field_row("revenue_growth", bool(company_growth) or provider_financials["revenue_growth"] is not None,
                  str((company_growth[0] if company_growth else {}).get("source_document")
                      or valuation.get("valuation_source")), required="FINANCIALS" in critical,
                  gap_class="EXTRACTION_MISS" if provider_financials["revenue_growth"] is not None
                  else "TRULY_NOT_DISCLOSED"),
        field_row("segment_customer_mix", bool(segment_mix),
                  str((segment_mix[0] if segment_mix else {}).get("source_document") or ""),
                  required=profile == "CYCLICAL_MEMORY", gap_class="EXTRACTION_MISS"),
        field_row("gross_margin", bool(gross_margin_rows) or provider_financials["gross_margin"] is not None,
                  str((gross_margin_rows[0] if gross_margin_rows else {}).get("source_document")
                      or valuation.get("valuation_source")), required=profile == "CYCLICAL_MEMORY",
                  gap_class="EXTRACTION_MISS" if provider_financials["gross_margin"] is not None
                  else "TRULY_NOT_DISCLOSED"),
        field_row("operating_margin", bool(operating_margin_rows) or provider_financials["operating_margin"] is not None,
                  str((operating_margin_rows[0] if operating_margin_rows else {}).get("source_document")
                      or valuation.get("valuation_source")), required=False,
                  gap_class="EXTRACTION_MISS" if provider_financials["operating_margin"] is not None
                  else "TRULY_NOT_DISCLOSED"),
        field_row("free_cash_flow", bool(fcf_rows) or provider_financials["free_cash_flow"] is not None,
                  str((fcf_rows[0] if fcf_rows else {}).get("source_document")
                      or valuation.get("valuation_source")), required="FINANCIALS" in critical,
                  gap_class="EXTRACTION_MISS" if provider_financials["free_cash_flow"] is not None
                  else "TRULY_NOT_DISCLOSED"),
        field_row("cash", cash is not None, (metric_provenance.get("cash") or {}).get(
            "source_document", valuation.get("valuation_source")),
                  required="BALANCE_SHEET" in critical, gap_class="PROVIDER_NO_COVERAGE",
                  detail=cash),
        field_row("debt", debt is not None, (metric_provenance.get("debt") or {}).get(
            "source_document", valuation.get("valuation_source")),
                  required="BALANCE_SHEET" in critical, gap_class="PROVIDER_NO_COVERAGE",
                  detail=debt),
        field_row("net_cash_debt", net_debt is not None, "derived:cash-minus-debt",
                  required="BALANCE_SHEET" in critical,
                  gap_class="DERIVABLE_BUT_NOT_COMPUTED", detail=net_debt),
        field_row("guidance", bool(guidance_rows),
                  str((guidance_rows[0] if guidance_rows else {}).get("source_document") or ""),
                  required=profile in {"CYCLICAL_MEMORY", "TURNAROUND"},
                  gap_class="EXTRACTION_MISS"),
        field_row("eps_estimates", bool(estimates), feed, required=False,
                  gap_class="PROVIDER_NO_COVERAGE", confidence_value=expectations_conf),
        field_row("revenue_estimates", bool(estimates), feed, required=False,
                  gap_class="PROVIDER_NO_COVERAGE", confidence_value=expectations_conf),
        field_row("analyst_coverage", bool(breadth), feed, required=False,
                  gap_class="PROVIDER_NO_COVERAGE", confidence_value=expectations_conf),
        field_row("price_targets", bool(expectation.get("target_context") or breadth), feed,
                  required=False, gap_class="PROVIDER_NO_COVERAGE",
                  confidence_value=expectations_conf),
        field_row("valuation", bool(decision_metrics), valuation.get("valuation_source"),
                  required="VALUATION" in critical, gap_class="PROVIDER_NO_COVERAGE",
                  confidence_value=valuation_conf),
        field_row("earnings_calendar", bool(event_context.get("earnings_at")),
                  ", ".join(event_context.get("sources") or []), required=False,
                  gap_class="PROVIDER_NO_COVERAGE"),
        field_row("material_event_state", bool(event_context.get("status")),
                  ", ".join(event_context.get("sources") or []), required="EVENTS" in critical,
                  gap_class="PROVIDER_NO_COVERAGE", confidence_value=event_conf,
                  detail=event_status),
        field_row("fundamental_reset_status", reset_known,
                  str((business_rows[0] if business_rows else {}).get("source_document") or ""),
                  required=True, gap_class="DOCUMENT_MISS",
                  detail="BROKEN" if bundle.get("business_change_summary", {}).get(
                      "negative_reset") else "PASS" if reset_known else None),
        field_row("commercial_business_risk", bool(business_rows),
                  str((business_rows[0] if business_rows else {}).get("source_document") or ""),
                  required=False, gap_class="DOCUMENT_MISS"),
        field_row("customer_concentration", bool(_available(evidence, {"customer_concentration"})),
                  None, required=False, gap_class="TRULY_NOT_DISCLOSED"),
    ]
    if profile == "ETF":
        # Replace company accounting rows with the economics that actually
        # describe a pooled vehicle. Identity/taxonomy/event/timing remain in
        # the shared dimensions above.
        field_audit = field_audit[:4] + [
            field_row("nav_price", _number(metrics.get("nav_price")) is not None,
                      valuation.get("valuation_source"), required=True,
                      gap_class="PROVIDER_NO_COVERAGE", detail=metrics.get("nav_price")),
            field_row("premium_discount_pct",
                      _number(metrics.get("premium_discount_pct")) is not None,
                      valuation.get("valuation_source"), required=False,
                      gap_class="DERIVABLE_BUT_NOT_COMPUTED",
                      detail=metrics.get("premium_discount_pct")),
            field_row("expense_ratio", _number(metrics.get("expense_ratio")) is not None,
                      valuation.get("valuation_source"), required=True,
                      gap_class="PROVIDER_NO_COVERAGE", detail=metrics.get("expense_ratio")),
            field_row("fund_total_assets",
                      _number(metrics.get("fund_total_assets")) is not None,
                      valuation.get("valuation_source"), required=False,
                      gap_class="PROVIDER_NO_COVERAGE", detail=metrics.get("fund_total_assets")),
            field_row("holdings_count", _number(metrics.get("holdings_count")) is not None,
                      valuation.get("valuation_source"), required=False,
                      gap_class="PROVIDER_NO_COVERAGE", detail=metrics.get("holdings_count")),
            field_row("valuation", bool(decision_metrics), valuation.get("valuation_source"),
                      required=True, gap_class="PROVIDER_NO_COVERAGE",
                      confidence_value=valuation_conf),
            field_row("material_event_state", bool(event_context.get("status")),
                      ", ".join(event_context.get("sources") or []), required=True,
                      gap_class="PROVIDER_NO_COVERAGE", confidence_value=event_conf,
                      detail=event_status),
        ]
    if profile == "CYCLICAL_MEMORY":
        field_audit.extend([
            field_row("inventory_cycle", bool(inventory_rows),
                      str((inventory_rows[0] if inventory_rows else {}).get(
                          "source_document") or ""), required=True,
                      gap_class="DOCUMENT_MISS"),
            field_row("capital_expenditures", bool(capex_rows),
                      str((capex_rows[0] if capex_rows else {}).get(
                          "source_document") or ""), required=True,
                      gap_class="DOCUMENT_MISS"),
            field_row("pricing_supply_demand", bool(pricing_rows or supply_rows),
                      str(((pricing_rows or supply_rows)[0] if (pricing_rows or supply_rows)
                           else {}).get("source_document") or ""), required=True,
                      gap_class="DOCUMENT_MISS"),
        ])
        for field, rows in (
            ("inventory_cycle", inventory_rows),
            ("capital_expenditures", capex_rows),
            ("pricing_supply_demand", pricing_rows or supply_rows),
        ):
            if not rows:
                gaps.append(_gap(
                    field, "DOCUMENT_MISS",
                    "required cyclical-memory evidence is absent from accepted current documents",
                    required=True,
                ))
    elif profile == "HIGH_GROWTH_CAPITAL_INTENSIVE":
        field_audit.extend([
            field_row("capital_expenditures", bool(capex_rows),
                      str((capex_rows[0] if capex_rows else {}).get("source_document") or ""),
                      required=True, gap_class="DOCUMENT_MISS"),
            field_row("free_cash_flow", bool(fcf_rows),
                      str((fcf_rows[0] if fcf_rows else {}).get("source_document") or ""),
                      required=True, gap_class="DOCUMENT_MISS"),
        ])
        if not capex_rows:
            gaps.append(_gap(
                "capital_expenditures", "DOCUMENT_MISS",
                "capital-intensive profile requires current capex evidence", required=True,
            ))
    return {
        "version": "opportunity_research_completeness_v1",
        "profile": profile, "score": score, "confidence": confidence,
        "capital_complete": not critical_failures,
        "critical_failures": sorted(critical_failures), "dimensions": dimensions,
        "gap_audit": gaps, "field_audit": field_audit,
    }
