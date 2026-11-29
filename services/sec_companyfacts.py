"""Compact fundamentals extracted from first-party SEC Company Facts XBRL."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta
from typing import Any, Iterable

from services import db, sec_filings

log = logging.getLogger("sec_companyfacts")
RECONCILIATION_VERSION = "SEC-FACTS-RECONCILIATION-v1"

_TAGS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment",
              "PaymentsForAdditionsToPropertyPlantAndEquipment"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "stockholders_equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
}

_IFRS_TAGS = {
    "revenue": ["Revenue", "RevenueFromContractsWithCustomers"],
    "net_income": ["ProfitLoss", "ProfitLossAttributableToOwnersOfParent"],
    "operating_cash_flow": ["CashFlowsFromUsedInOperatingActivities"],
    "capex": ["PurchaseOfPropertyPlantAndEquipment",
              "PaymentsToAcquirePropertyPlantAndEquipment"],
    "cash": ["CashAndCashEquivalents"],
    "stockholders_equity": ["Equity", "EquityAttributableToOwnersOfParent"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["ProfitLossFromOperatingActivities"],
}

_METRIC_SOURCES = {
    name: [("us-gaap", tags), ("ifrs-full", _IFRS_TAGS.get(name, []))]
    for name, tags in _TAGS.items()
}


def _rows(payload: dict[str, Any], namespace: str, tags: Iterable[str],
          units: Iterable[str]) -> list[dict[str, Any]]:
    facts = payload.get("facts", {}).get(namespace, {})
    out: list[dict[str, Any]] = []
    for tag in tags:
        concept = facts.get(tag) or {}
        concept_units = concept.get("units") or {}
        for unit in units:
            for row in concept_units.get(unit, []) or []:
                item = dict(row)
                item["tag"] = tag
                item["unit"] = unit
                item["namespace"] = namespace
                out.append(item)
    return out


def _latest(payload: dict[str, Any], namespace: str, tags: Iterable[str],
            units: Iterable[str], forms: set[str]) -> dict[str, Any] | None:
    candidates = [row for row in _rows(payload, namespace, tags, units)
                  if str(row.get("form") or "").upper() in forms and row.get("val") is not None]
    if not candidates:
        return None
    candidates.sort(key=lambda row: (
        str(row.get("filed") or ""), str(row.get("end") or ""),
        str(row.get("accn") or "")
    ), reverse=True)
    return candidates[0]


def _duration_days(row: dict[str, Any]) -> int | None:
    try:
        return max((datetime.fromisoformat(str(row["end"]))
                    - datetime.fromisoformat(str(row["start"]))).days, 0)
    except (KeyError, TypeError, ValueError):
        return None


def _latest_flow(payload: dict[str, Any], namespace: str, tags: Iterable[str],
                 units: Iterable[str], forms: set[str]) -> tuple[dict[str, Any] | None, str]:
    """Prefer a true single-quarter flow over a cumulative 10-Q fact.

    SEC Company Facts often expose both three-month and year-to-date values
    with the same fiscal-period label. The former is what an agent may call
    "Q3"; the latter remains useful but is explicitly tagged year_to_date.
    """
    candidates = [row for row in _rows(payload, namespace, tags, units)
                  if str(row.get("form") or "").upper() in forms and row.get("val") is not None]
    if not candidates:
        return None, "unknown"
    candidates.sort(key=lambda row: (
        str(row.get("end") or ""), str(row.get("filed") or ""),
        str(row.get("accn") or "")
    ), reverse=True)
    latest_end = str(candidates[0].get("end") or "")
    latest_period = [row for row in candidates if str(row.get("end") or "") == latest_end]
    quarterly = [row for row in latest_period
                 if str(row.get("form") or "").upper() == "10-Q"
                 and (_duration_days(row) or 0) <= 120]
    if quarterly:
        return quarterly[0], "quarter"
    annual = [row for row in latest_period
              if str(row.get("form") or "").upper() in {"10-K", "20-F", "40-F"}
              and (_duration_days(row) or 0) >= 250]
    if annual:
        return annual[0], "annual"
    row = latest_period[0]
    days = _duration_days(row)
    if days is not None and days > 120:
        return row, "year_to_date"
    return row, "unknown"


def _latest_any(payload: dict[str, Any], sources: Iterable[tuple[str, Iterable[str]]],
                units: Iterable[str], forms: set[str]) -> dict[str, Any] | None:
    candidates = [
        row for namespace, tags in sources
        for row in _rows(payload, namespace, tags, units)
        if str(row.get("form") or "").upper() in forms and row.get("val") is not None
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda row: (
        str(row.get("filed") or ""), str(row.get("end") or ""),
        str(row.get("accn") or "")
    ), reverse=True)
    return candidates[0]


def _latest_flow_any(payload: dict[str, Any],
                     sources: Iterable[tuple[str, Iterable[str]]],
                     units: Iterable[str], forms: set[str]) -> tuple[dict[str, Any] | None, str]:
    candidates = [
        row for namespace, tags in sources
        for row in _rows(payload, namespace, tags, units)
        if str(row.get("form") or "").upper() in forms and row.get("val") is not None
    ]
    if not candidates:
        return None, "unknown"
    candidates.sort(key=lambda row: (
        str(row.get("end") or ""), str(row.get("filed") or ""),
        str(row.get("accn") or "")
    ), reverse=True)
    latest_end = str(candidates[0].get("end") or "")
    latest_period = [row for row in candidates if str(row.get("end") or "") == latest_end]
    quarterly = [row for row in latest_period
                 if str(row.get("form") or "").upper() in {"10-Q", "6-K"}
                 and (_duration_days(row) or 0) <= 120]
    if quarterly:
        return quarterly[0], "quarter"
    annual = [row for row in latest_period
              if str(row.get("form") or "").upper() in {"10-K", "20-F", "40-F"}
              and (_duration_days(row) or 0) >= 250]
    if annual:
        return annual[0], "annual"
    row = latest_period[0]
    days = _duration_days(row)
    return row, "year_to_date" if days is not None and days > 120 else "unknown"


def _flow_for_period(payload: dict[str, Any],
                     sources: Iterable[tuple[str, Iterable[str]]],
                     units: Iterable[str], forms: set[str], *,
                     period_end: str, period_start: str | None = None
                     ) -> tuple[dict[str, Any] | None, str]:
    """Select a flow fact from the revenue report's end date, never an older quarter."""
    candidates = [
        row for namespace, tags in sources
        for row in _rows(payload, namespace, tags, units)
        if str(row.get("form") or "").upper() in forms
        and row.get("val") is not None
        and str(row.get("end") or "") == period_end
    ]
    if not candidates:
        return None, "unavailable_for_latest_period"
    exact = [row for row in candidates if period_start and row.get("start") == period_start]
    row = max(exact or candidates, key=lambda item: (
        str(item.get("filed") or ""), str(item.get("accn") or "")
    ))
    days = _duration_days(row)
    form = str(row.get("form") or "").upper()
    kind = "quarter" if days is not None and days <= 120 else (
        "annual" if form in {"10-K", "20-F", "40-F"} and days is not None and days >= 250
        else "year_to_date"
    )
    return row, kind


def _latest_point_at(payload: dict[str, Any],
                     sources: Iterable[tuple[str, Iterable[str]]],
                     units: Iterable[str], forms: set[str], *,
                     period_end: str | None) -> dict[str, Any] | None:
    candidates = [
        row for namespace, tags in sources
        for row in _rows(payload, namespace, tags, units)
        if str(row.get("form") or "").upper() in forms
        and row.get("val") is not None
        and row.get("end")
        and (period_end is None or str(row["end"]) <= period_end)
    ]
    return max(candidates, key=lambda row: (
        str(row.get("end") or ""), str(row.get("filed") or ""),
        str(row.get("accn") or ""), abs(_value(row) or 0.0),
    ), default=None)


def _value(row: dict[str, Any] | None) -> float | None:
    if not row:
        return None
    try:
        return float(row["val"])
    except (TypeError, ValueError):
        return None


def _source(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return None
    return {key: row.get(key) for key in (
        "namespace", "tag", "unit", "form", "filed", "start", "end", "fy", "fp", "accn"
    )}


def _reconciled_flow(payload: dict[str, Any], sources: Iterable[tuple[str, Iterable[str]]],
                     *, start: str, end: str, forms: set[str]) -> tuple[dict[str, Any] | None, str]:
    row, kind = _flow_for_period(
        payload, sources, ("USD",), forms, period_end=end, period_start=start,
    )
    if not row:
        return None, "MISSING_CRITICAL_DATA"
    if row.get("start") == start:
        return row, "VERIFIED"
    if kind != "year_to_date" or not row.get("start") or str(row["start"]) >= start:
        return None, "PERIOD_MISMATCH"
    try:
        prior_end = (datetime.fromisoformat(start) - timedelta(days=1)).date().isoformat()
    except ValueError:
        return None, "PERIOD_MISMATCH"
    previous = [item for item in _rows(
        payload, str(row.get("namespace")), [str(row.get("tag"))], ("USD",)
    ) if item.get("start") == row.get("start") and item.get("end") == prior_end
                and str(item.get("form") or "").upper() in forms
                and str(item.get("filed") or "") <= str(row.get("filed") or "")]
    if not previous:
        return None, "PERIOD_MISMATCH"
    prior = max(previous, key=lambda item: (str(item.get("filed") or ""),
                                            str(item.get("accn") or "")))
    if _value(prior) is None:
        return None, "PERIOD_MISMATCH"
    derived = dict(row, val=float(row["val"]) - float(prior["val"]), start=start,
                   transformation="CURRENT_YTD_MINUS_PRIOR_YTD",
                   input_facts=[_source(row), _source(prior)])
    return derived, "DERIVED_VERIFIED"


def _capital_spending(payload: dict[str, Any], *, start: str, end: str,
                      forms: set[str]) -> tuple[dict[str, Any] | None, str]:
    ppe, status = _reconciled_flow(
        payload, _METRIC_SOURCES["capex"], start=start, end=end, forms=forms,
    )
    if not ppe:
        return None, status
    software, software_status = _reconciled_flow(
        payload, [("us-gaap", ["PaymentsToDevelopSoftware"])],
        start=start, end=end, forms=forms,
    )
    inputs = list(ppe.get("input_facts") or [_source(ppe)])
    if software:
        inputs.extend(software.get("input_facts") or [_source(software)])
    spending = abs(float(ppe["val"])) + (abs(float(software["val"])) if software else 0.0)
    row = dict(ppe, val=spending,
               tag="PPE_PLUS_CAPITALIZED_SOFTWARE" if software else ppe.get("tag"),
               transformation="SUM_ABSOLUTE_CAPITAL_SPENDING" if software else ppe.get("transformation"),
               input_facts=inputs,
               software_status=software_status)
    return row, "DERIVED_VERIFIED" if software or status == "DERIVED_VERIFIED" else status


def _debt_at(payload: dict[str, Any], *, end: str, forms: set[str]
             ) -> tuple[float | None, dict[str, Any]]:
    def point(tags: list[str]) -> dict[str, Any] | None:
        choices = [item for item in _rows(payload, "us-gaap", tags, ("USD",))
                   if item.get("end") == end and item.get("val") is not None
                   and str(item.get("form") or "").upper() in forms]
        if not choices:
            return None
        # Tag order is a precedence list, not an invitation to sum aliases.
        return min(choices, key=lambda item: (
            tags.index(str(item["tag"])),
            -int(str(item.get("filed") or "").replace("-", "") or 0),
        ))

    long_total = point(["LongTermDebt", "LongTermDebtAndFinanceLeaseObligations"])
    long_current = point(["LongTermDebtCurrent", "LongTermDebtAndFinanceLeaseObligationsCurrent"])
    long_noncurrent = point(["LongTermDebtNoncurrent", "LongTermDebtAndFinanceLeaseObligationsNoncurrent"])
    current_total = point(["DebtCurrent"])
    credit = point(["LinesOfCreditCurrent", "ShortTermBorrowings"])
    convertible_current = point(["ConvertibleDebtCurrent"])
    convertible_noncurrent = point(["ConvertibleDebtNoncurrent", "ConvertibleDebt"])
    instrument_carrying = point(["DebtInstrumentCarryingAmount"])
    components: list[dict[str, Any]] = []
    if long_total:
        components.append(long_total)
        if credit:
            components.append(credit)
        basis = "LONG_TERM_TOTAL_PLUS_SEPARATE_CREDIT"
    elif current_total and long_noncurrent:
        components = [current_total, long_noncurrent]
        basis = "CURRENT_TOTAL_PLUS_NONCURRENT"
    elif long_current and long_noncurrent:
        components = [long_current, long_noncurrent]
        if credit:
            components.append(credit)
        basis = "CURRENT_PLUS_NONCURRENT_PLUS_CREDIT"
    elif convertible_current or convertible_noncurrent:
        components = [item for item in (long_current, long_noncurrent,
                                        convertible_current, convertible_noncurrent, credit)
                      if item is not None]
        basis = "SEPARATE_CONVERTIBLE_AND_BORROWING_COMPONENTS"
    elif credit and not (long_current or long_noncurrent):
        components = [credit]
        basis = "CREDIT_ONLY_OTHER_BORROWINGS_UNVERIFIED"
    else:
        basis = "UNRESOLVED_INCOMPLETE_COMPONENTS"
    status = "VERIFIED" if components and not basis.endswith("UNVERIFIED") else "UNRESOLVED"
    value = sum(float(item["val"]) for item in components) if status == "VERIFIED" else None
    observed = [item for item in (long_total, long_current, long_noncurrent,
                                  current_total, credit, convertible_current,
                                  convertible_noncurrent, instrument_carrying) if item]
    return value, {"status": status, "basis": basis,
                   "components": [_source(item) | {"value": _value(item)} for item in components],
                   "observed_unreconciled": ([_source(item) | {"value": _value(item)}
                                             for item in observed] if status != "VERIFIED" else [])}


def _fingerprint(ticker: str, cik: str, period_start: str | None,
                 period_end: str | None, period_kind: str,
                 metrics: dict[str, Any]) -> str:
    material = json.dumps([RECONCILIATION_VERSION, ticker.upper(), cik, period_start,
                           period_end, period_kind, metrics], sort_keys=True, default=str)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def parse_company_facts(ticker: str, cik: str, payload: dict[str, Any],
                        *, accepted_forms: Iterable[str]) -> dict[str, Any]:
    forms = {str(form).upper() for form in accepted_forms}
    metrics: dict[str, dict[str, Any] | None] = {}
    metric_period_kind: dict[str, str] = {}
    revenue, revenue_kind = _latest_flow_any(
        payload, _METRIC_SOURCES["revenue"], ("USD",), forms
    )
    report_end = str(revenue.get("end") or "") if revenue else ""
    report_start = str(revenue.get("start") or "") if revenue else ""
    metrics["revenue"] = revenue
    metric_period_kind["revenue"] = revenue_kind
    reconciliation: dict[str, str] = {}
    for name in ("net_income", "operating_cash_flow", "gross_profit", "operating_income"):
        if report_end:
            metrics[name], reconciliation[name] = _reconciled_flow(
                payload, _METRIC_SOURCES[name], start=report_start,
                end=report_end, forms=forms,
            )
            metric_period_kind[name] = revenue_kind if metrics[name] else "unavailable_for_latest_period"
        else:
            metrics[name], metric_period_kind[name] = None, "unavailable_for_latest_period"
            reconciliation[name] = "MISSING_CRITICAL_DATA"
    metrics["capex"], reconciliation["capex"] = _capital_spending(
        payload, start=report_start, end=report_end, forms=forms,
    ) if report_end and report_start else (None, "MISSING_CRITICAL_DATA")
    metric_period_kind["capex"] = revenue_kind if metrics["capex"] else "unavailable_for_latest_period"
    for name in ("cash", "stockholders_equity"):
        metrics[name] = _latest_point_at(
            payload, _METRIC_SOURCES[name], ("USD",), forms,
            period_end=report_end or None,
        )
    shares_row = _latest(
        payload, "dei", ["EntityCommonStockSharesOutstanding"], ("shares",), forms
    ) or _latest(
        payload, "us-gaap", ["CommonStockSharesOutstanding",
                              "WeightedAverageNumberOfDilutedSharesOutstanding"],
        ("shares",), forms
    )
    debt, debt_bridge = _debt_at(payload, end=report_end, forms=forms)
    operating = _value(metrics["operating_cash_flow"])
    capex = _value(metrics["capex"])
    revenue_value = _value(metrics["revenue"])
    gross_profit = _value(metrics["gross_profit"])
    operating_income = _value(metrics["operating_income"])
    gross_margin = (
        (gross_profit / revenue_value) * 100.0
        if gross_profit is not None and revenue_value not in {None, 0} else None
    )
    operating_margin = (
        (operating_income / revenue_value) * 100.0
        if operating_income is not None and revenue_value not in {None, 0} else None
    )
    same_cash_flow_period = bool(
        metrics.get("operating_cash_flow") and metrics.get("capex")
        and metrics["operating_cash_flow"].get("start") == metrics["capex"].get("start")
        and metrics["operating_cash_flow"].get("end") == metrics["capex"].get("end")
    )
    free_cash_flow = operating - abs(capex) if (
        operating is not None and capex is not None and same_cash_flow_period
    ) else None
    reconciliation["free_cash_flow"] = "DERIVED_VERIFIED" if free_cash_flow is not None \
        else "PERIOD_MISMATCH"
    period_kind = revenue_kind if revenue else "unknown"
    period_start, period_end = report_start or None, report_end or None
    filed_at = str(revenue.get("filed") or "") if revenue else ""
    fiscal_year = revenue.get("fy") if revenue else None
    fiscal_period = revenue.get("fp") if revenue else None
    if revenue:
        filed_at = max((str(row.get("filed") or "") for row in metrics.values()
                        if row and str(row.get("end") or "") == report_end),
                       default=filed_at)
    filed_at = filed_at or None
    financial_values = {name: _value(row) for name, row in metrics.items()}
    fingerprint = _fingerprint(ticker, cik, period_start, period_end, period_kind,
                               {"filed_at": filed_at, "values": financial_values,
                                "debt": debt, "sources": {name: _source(row) for name, row in metrics.items()}})
    return {
        "ticker": ticker.upper(), "cik": str(cik).zfill(10), "filed_at": filed_at,
        "period_start": period_start, "period_end": period_end,
        "period_kind": period_kind,
        "fiscal_year": int(fiscal_year) if str(fiscal_year or "").isdigit() else None,
        "fiscal_period": fiscal_period, "revenue": revenue_value,
        "net_income": _value(metrics["net_income"]), "operating_cash_flow": operating,
        "capex": capex, "free_cash_flow": free_cash_flow, "cash": _value(metrics["cash"]),
        "debt": debt,
        "shares_outstanding": _value(shares_row),
        "stockholders_equity": _value(metrics["stockholders_equity"]),
        "gross_margin": gross_margin, "operating_margin": operating_margin,
        "source": "SEC Company Facts", "fingerprint": fingerprint,
        "payload": {
            "reconciliation_version": RECONCILIATION_VERSION,
            "reconciliation_status": reconciliation,
            "debt_reconciliation": debt_bridge,
            "entity_name": payload.get("entityName"),
            "additional_metrics": {
                "gross_margin": gross_margin,
                "operating_margin": operating_margin,
            },
            "metric_sources": {**{name: ({**_source(row),
                                       "value": _value(row),
                                       "reconciliation_status": reconciliation.get(name, "VERIFIED"),
                                       "transformation": row.get("transformation"),
                                       "input_facts": row.get("input_facts") or [_source(row)],
                                       "period_kind": metric_period_kind.get(name, "point_in_time"),
                                       "aligned_with_revenue_period": (
                                           not report_end or (
                                               str(row.get("end") or "") == report_end
                                               and (name not in {"revenue", "net_income", "operating_cash_flow", "capex",
                                                                 "gross_profit", "operating_income"}
                                                    or row.get("start") == report_start)
                                           )
                                       )}
                                      if row else None)
                               for name, row in metrics.items()},
                               "free_cash_flow": ({
                                   "namespace": "derived", "tag": "OCF_MINUS_CAPITAL_SPENDING",
                                   "unit": "USD", "filed": filed_at,
                                   "start": period_start, "end": period_end,
                                   "period_kind": period_kind,
                                   "reconciliation_status": reconciliation["free_cash_flow"],
                                   "transformation": "OPERATING_CASH_FLOW_MINUS_CAPITAL_SPENDING",
                                   "input_facts": [_source(metrics["operating_cash_flow"]),
                                                   *list((metrics["capex"] or {}).get("input_facts") or
                                                         [_source(metrics["capex"])])],
                               } if free_cash_flow is not None else None)},
        },
    }


def parse_company_facts_history(ticker: str, cik: str, payload: dict[str, Any], *,
                                accepted_forms: Iterable[str], limit: int = 16) -> list[dict[str, Any]]:
    """Build comparable period snapshots from one Company Facts response.

    Only exact-period flow facts are combined. Missing cash-flow facts remain
    missing instead of borrowing a cumulative or different-period value.
    """
    forms = {str(form).upper() for form in accepted_forms}
    flow_names = ("revenue", "net_income", "operating_cash_flow", "capex",
                  "gross_profit", "operating_income")
    rows_by_metric = {
        name: [
            row for namespace, tags in _METRIC_SOURCES[name]
            for row in _rows(payload, namespace, tags, ("USD",))
            if str(row.get("form") or "").upper() in forms and row.get("val") is not None
        ] for name in flow_names
    }
    anchors = []
    for row in rows_by_metric["revenue"]:
        days = _duration_days(row)
        form = str(row.get("form") or "").upper()
        if days is None:
            continue
        period_kind = (
            "quarter" if form in {"10-Q", "6-K"} and days <= 120 else
            "annual" if form in {"10-K", "20-F", "40-F"} and days >= 250 else None
        )
        if period_kind:
            anchors.append((row, period_kind))
    unique_anchors: dict[tuple[str, str, str], tuple[dict[str, Any], str]] = {}
    for row, kind in anchors:
        key = (str(row.get("start") or ""), str(row.get("end") or ""), kind)
        previous = unique_anchors.get(key)
        if previous is None or str(row.get("filed") or "") > str(previous[0].get("filed") or ""):
            unique_anchors[key] = (row, kind)

    def point_value(sources: Iterable[tuple[str, Iterable[str]]], end: str,
                    filed: str) -> dict[str, Any] | None:
        candidates = [
            row for namespace, tags in sources
            for row in _rows(payload, namespace, tags, ("USD",))
            if str(row.get("form") or "").upper() in forms
            and row.get("val") is not None and str(row.get("end") or "") == end
            and str(row.get("filed") or "") <= filed
        ]
        return max(candidates, key=lambda row: (
            str(row.get("filed") or ""), abs(_value(row) or 0.0)
        ), default=None)

    output = []
    ordered = sorted(unique_anchors.values(), key=lambda item: (
        str(item[0].get("end") or ""), str(item[0].get("filed") or "")
    ), reverse=True)[:max(int(limit), 1)]
    for anchor, period_kind in ordered:
        end, filed = str(anchor.get("end") or ""), str(anchor.get("filed") or "")
        start = str(anchor.get("start") or "")
        metric_rows: dict[str, dict[str, Any] | None] = {"revenue": anchor}
        reconciliation: dict[str, str] = {"revenue": "VERIFIED"}
        for name in flow_names:
            if name in {"revenue", "capex"}:
                continue
            metric_rows[name], reconciliation[name] = _reconciled_flow(
                payload, _METRIC_SOURCES[name], start=start, end=end, forms=forms,
            )
        metric_rows["capex"], reconciliation["capex"] = _capital_spending(
            payload, start=start, end=end, forms=forms,
        )
        cash = point_value(_METRIC_SOURCES["cash"], end, filed)
        equity = point_value(_METRIC_SOURCES["stockholders_equity"], end, filed)
        debt, debt_bridge = _debt_at(payload, end=end, forms=forms)
        operating, capex = _value(metric_rows["operating_cash_flow"]), _value(metric_rows["capex"])
        reconciliation["free_cash_flow"] = "DERIVED_VERIFIED" if operating is not None \
            and capex is not None else "PERIOD_MISMATCH"
        revenue_value = _value(metric_rows["revenue"])
        gross_profit = _value(metric_rows["gross_profit"])
        operating_income = _value(metric_rows["operating_income"])
        gross_margin = (
            (gross_profit / revenue_value) * 100.0
            if gross_profit is not None and revenue_value not in {None, 0} else None
        )
        operating_margin = (
            (operating_income / revenue_value) * 100.0
            if operating_income is not None and revenue_value not in {None, 0} else None
        )
        fingerprint = _fingerprint(ticker, cik, start, end, period_kind,
                                   {"filed_at": filed, "values": {
                                       name: _value(row) for name, row in metric_rows.items()},
                                    "debt": debt,
                                    "sources": {name: _source(row) for name, row in metric_rows.items()}})
        output.append({
            "ticker": ticker.upper(), "cik": str(cik).zfill(10), "filed_at": filed or None,
            "period_start": anchor.get("start"), "period_end": end or None,
            "period_kind": period_kind, "fiscal_year": anchor.get("fy"),
            "fiscal_period": anchor.get("fp"), "revenue": _value(metric_rows["revenue"]),
            "net_income": _value(metric_rows["net_income"]), "operating_cash_flow": operating,
            "capex": capex, "free_cash_flow": (
                operating - abs(capex) if operating is not None and capex is not None else None
            ), "cash": _value(cash), "debt": debt,
            "shares_outstanding": None, "stockholders_equity": _value(equity),
            "source": "SEC Company Facts", "fingerprint": fingerprint,
            "payload": {
                "entity_name": payload.get("entityName"), "historical_backfill": True,
                "reconciliation_version": RECONCILIATION_VERSION,
                "reconciliation_status": reconciliation,
                "debt_reconciliation": debt_bridge,
                "namespace": anchor.get("namespace"), "form": anchor.get("form"),
                "additional_metrics": {
                    "gross_margin": gross_margin,
                    "operating_margin": operating_margin,
                },
                "metric_sources": {**{
                    name: ({**_source(metric_rows[name]),
                            "value": _value(metric_rows[name]),
                            "period_kind": period_kind,
                            "reconciliation_status": reconciliation.get(name),
                            "transformation": metric_rows[name].get("transformation"),
                            "input_facts": metric_rows[name].get("input_facts") or
                            [_source(metric_rows[name])]}
                           if metric_rows.get(name) else None)
                    for name in flow_names},
                    "free_cash_flow": ({
                        "namespace": "derived", "tag": "OCF_MINUS_CAPITAL_SPENDING",
                        "unit": "USD", "filed": filed, "start": start, "end": end,
                        "period_kind": period_kind,
                        "reconciliation_status": reconciliation["free_cash_flow"],
                        "transformation": "OPERATING_CASH_FLOW_MINUS_CAPITAL_SPENDING",
                        "input_facts": [_source(metric_rows["operating_cash_flow"]),
                                        *list((metric_rows["capex"] or {}).get("input_facts") or
                                              [_source(metric_rows["capex"])])],
                    } if operating is not None and capex is not None else None)},
            },
        })
    return output


def fetch_ticker(cfg, ticker: str, *, session=None) -> dict[str, Any] | None:
    kwargs = {"session": session} if session is not None else {}
    ticker_map, _ = sec_filings.ticker_cik_maps(cfg.sec_contact_email, **kwargs)
    cik = ticker_map.get(ticker.upper())
    if not cik:
        return None
    payload = sec_filings.company_facts(cfg.sec_contact_email, cik, **kwargs)
    forms = cfg.sec_companyfacts_cfg.get(
        "accepted_forms", ["10-Q", "10-K", "6-K", "20-F", "40-F"]
    )
    latest = parse_company_facts(
        ticker, cik, payload,
        accepted_forms=forms,
    )
    latest["_history"] = parse_company_facts_history(
        ticker, cik, payload, accepted_forms=forms,
        limit=int(cfg.sec_companyfacts_cfg.get("history_periods", 16)),
    )
    return latest


def _due(conn, ticker: str, hours: float, now: datetime) -> bool:
    row = db.latest_company_facts(conn, ticker)
    if row is None:
        return True
    # Snapshots created before period_start/period_kind existed may have
    # cumulative 10-Q flows labelled only by fiscal period. Refresh them on
    # first use so agents never treat legacy data as a verified quarter.
    if not row["period_kind"]:
        return True
    try:
        stored_payload = json.loads(row["payload_json"] or "{}")
        if stored_payload.get("reconciliation_version") != RECONCILIATION_VERSION:
            return True
    except (TypeError, ValueError, json.JSONDecodeError):
        return True
    # Older parser versions could call a snapshot a single quarter even when
    # its revenue and cash-flow rows came from different filings. Refresh
    # those rows once so the new parser can mark them explicitly as mixed.
    try:
        sources = json.loads(row["payload_json"] or "{}").get("metric_sources", {})
        flow_periods = {
            (item.get("start"), item.get("end"))
            for name, item in sources.items()
            if name in {"revenue", "net_income", "operating_cash_flow", "capex"}
            and isinstance(item, dict) and item.get("start") and item.get("end")
        }
        if len(flow_periods) > 1 and row["period_kind"] != "mixed":
            return True
    except (TypeError, ValueError, json.JSONDecodeError):
        pass
    try:
        created = datetime.fromisoformat(row["created_at"])
        if now.tzinfo is not None and created.tzinfo is None:
            created = created.replace(tzinfo=now.tzinfo)
        elif now.tzinfo is None and created.tzinfo is not None:
            now = now.replace(tzinfo=created.tzinfo)
        return now - created >= timedelta(hours=hours)
    except ValueError:
        return True


def refresh(cfg, conn, tickers: Iterable[str], *, now: datetime | None = None,
            session=None) -> dict[str, Any]:
    settings = cfg.sec_companyfacts_cfg
    if not settings.get("enabled", True):
        return {"status": "disabled", "checked": 0, "saved": 0, "errors": 0}
    now = now or datetime.now()
    limit = max(int(settings.get("max_tickers_per_routine", 3)), 1)
    ttl = float(settings.get("refresh_hours", 24))
    due = [ticker for ticker in dict.fromkeys(str(t).upper() for t in tickers)
           if _due(conn, ticker, ttl, now)][:limit]
    saved = 0
    errors = 0
    for ticker in due:
        try:
            item = fetch_ticker(cfg, ticker, session=session)
            if item and any(item.get(key) is not None for key in
                            ("revenue", "net_income", "cash", "debt", "free_cash_flow")):
                for historical in item.pop("_history", []):
                    saved += int(db.save_company_facts_snapshot(conn, historical)[1])
                saved += int(db.save_company_facts_snapshot(conn, item)[1])
        except Exception as exc:
            errors += 1
            log.info("SEC Company Facts failed for %s: %s", ticker, exc)
    db.upsert_source_health(
        conn, source="sec_companyfacts", status="ok" if errors < max(len(due), 1) else "error",
        data_as_of=now.isoformat(timespec="seconds"), age_minutes=0,
        error=f"{errors} ticker fetch error(s)" if errors else None,
        metadata={"checked": len(due), "saved": saved, "errors": errors},
    )
    return {"status": "ok" if errors == 0 else "degraded", "checked": len(due),
            "saved": saved, "errors": errors}


def context_for(conn, tickers: Iterable[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for ticker in dict.fromkeys(str(t).upper() for t in tickers):
        row = db.latest_company_facts(conn, ticker)
        if row:
            data = dict(row)
            compact = {key: data.get(key) for key in (
                "ticker", "cik", "filed_at", "period_start", "period_end", "period_kind",
                "fiscal_year", "fiscal_period",
                "revenue", "net_income", "operating_cash_flow", "capex",
                "free_cash_flow", "cash", "debt", "shares_outstanding",
                "stockholders_equity", "source",
            )}
            try:
                payload = json.loads(data.get("payload_json") or "{}")
                compact["metric_sources"] = payload.get("metric_sources", {})
                compact["reconciliation_version"] = payload.get("reconciliation_version")
                compact["reconciliation_status"] = payload.get("reconciliation_status", {})
                compact["debt_reconciliation"] = payload.get("debt_reconciliation", {})
                compact.update(payload.get("additional_metrics") or {})
            except (TypeError, ValueError, json.JSONDecodeError):
                compact["metric_sources"] = {}
            out[ticker] = compact
    return out


def history_context_for(conn, ticker: str, *, as_of: str,
                        limit: int = 16) -> list[dict[str, Any]]:
    """Read persisted SEC periods available by the cutoff, without a network call."""
    output = []
    seen: set[tuple[str | None, str | None, str | None]] = set()
    stored = db.company_facts_history(conn, ticker, limit=max(limit * 5, 40), as_of=as_of)
    decoded = []
    for row in stored:
        try:
            payload = json.loads(row.get("payload_json") or "{}")
        except (TypeError, ValueError):
            payload = {}
        decoded.append((row, payload))
    reconciled_ends = {str(row.get("period_end")) for row, payload in decoded
                       if payload.get("reconciliation_version") == RECONCILIATION_VERSION}
    for row, payload in decoded:
        if str(row.get("period_end")) in reconciled_ends and \
                payload.get("reconciliation_version") != RECONCILIATION_VERSION:
            continue
        key = (row.get("period_start"), row.get("period_end"), row.get("period_kind"))
        if key in seen:
            continue
        seen.add(key)
        item = {key: row.get(key) for key in (
            "ticker", "cik", "filed_at", "period_start", "period_end",
            "period_kind", "fiscal_year", "fiscal_period", "revenue",
            "net_income", "operating_cash_flow", "capex", "free_cash_flow",
            "cash", "debt", "shares_outstanding", "stockholders_equity", "source",
        )}
        item["metric_sources"] = payload.get("metric_sources") or {}
        item["reconciliation_version"] = payload.get("reconciliation_version")
        item["reconciliation_status"] = payload.get("reconciliation_status") or {}
        item["debt_reconciliation"] = payload.get("debt_reconciliation") or {}
        item.update(payload.get("additional_metrics") or {})
        output.append(item)
        if len(output) >= limit:
            break
    return output
