"""Immutable, source-grounded facts for Opportunity Discovery."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import html as html_entities
import json
import math
import re
from typing import Any, Iterable


FIELD_STATES = {
    "AVAILABLE", "NOT_DISCLOSED", "EXTRACTION_FAILED",
    "PROVIDER_UNAVAILABLE", "NOT_APPLICABLE",
}
SCOPES = {"company", "segment", "customer_group", "geography", "product",
          "end_market", "unknown"}
CONFIDENCE = {"HIGH", "MEDIUM", "LOW"}
_COMPANY_NAMES = {"company", "group", "total", "net", "consolidated", "quarterly",
                  "second quarter", "first quarter", "third quarter", "fourth quarter",
                  "q1", "q2", "q3", "q4", "reported", "comparable",
                   "table of contents", "fiscal year", "fiscal quarter", "organic",
                   "organic growth", "organic sales"}
_NON_ENTITY_LABELS = {
    "not a meaningful figure", "not meaningful", "nm", "n/m", "n.a.", "n/a",
    "y/y", "q/q", "year over year", "quarter over quarter", "current period",
    "prior period", "revenue in millions", "revenue ($ in millions)",
    "annual recurring", "subscription", "business segment results",
    "organic growth guidance", "raises organic growth guidance",
}
_IMPORTANT = (
    "company_revenue_growth", "segment_revenue_growth", "orders_growth",
    "backlog_growth", "book_to_bill", "margin", "free_cash_flow", "guidance",
    "customer_mix", "end_market", "capacity", "inventory",
    "capital_expenditures", "pricing", "supply_demand", "annual_recurring_revenue",
    "net_new_arr", "subscription_revenue",
)


def _parse_time(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(str(value).replace(",", "").replace("%", "").strip())
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def freshness(source_timestamp: str, *, now: datetime | None = None) -> str:
    stamp = _parse_time(source_timestamp)
    if stamp is None:
        return "STALE"
    age = ((now or datetime.now(timezone.utc)) - stamp).total_seconds() / 86400.0
    if age <= 1:
        return "FRESH"
    if age <= 30:
        return "RECENT"
    if age <= 120:
        return "AGED"
    if age <= 550:
        return "STALE"
    return "HISTORICAL"


def make_evidence(*, ticker: str, metric: str, scope: str, value: Any,
                  source_document: str, source_timestamp: str,
                  field_state: str = "AVAILABLE", entity: str | None = None,
                  unit: str | None = None, period: str | None = None,
                  source_type: str = "official_document",
                  source_section: str | None = None, source_span: str | None = None,
                  confidence: str = "HIGH", extraction_method: str = "structured",
                  issuer_id: str | None = None, now: datetime | None = None,
                  metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    if field_state not in FIELD_STATES:
        raise ValueError(f"invalid field state: {field_state}")
    if scope not in SCOPES:
        raise ValueError(f"invalid evidence scope: {scope}")
    if confidence not in CONFIDENCE:
        raise ValueError(f"invalid evidence confidence: {confidence}")
    if field_state == "AVAILABLE" and isinstance(value, (int, float)) and not source_span:
        raise ValueError("numeric evidence requires source_span")
    identity = {
        "ticker": ticker.upper(), "metric": metric, "scope": scope,
        "entity": entity, "value": value, "unit": unit, "period": period,
        "source_document": source_document, "source_timestamp": source_timestamp,
        "source_span": source_span, "field_state": field_state,
    }
    fingerprint = hashlib.sha256(json.dumps(
        identity, sort_keys=True, ensure_ascii=True, default=str
    ).encode("utf-8")).hexdigest()
    retrieved = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    return {
        "evidence_id": "ev_" + fingerprint[:24], "fingerprint": fingerprint,
        "ticker": ticker.upper(), "issuer_id": issuer_id, "metric": metric,
        "scope": scope, "entity": entity, "value": value, "unit": unit,
        "period": period, "field_state": field_state, "source_type": source_type,
        "source_document": source_document, "source_section": source_section,
        "source_span": source_span, "source_timestamp": source_timestamp,
        "retrieved_at": retrieved, "freshness_status": freshness(source_timestamp, now=now),
        "confidence": confidence, "extraction_method": extraction_method,
        "metadata": dict(metadata or {}), "status": "ACTIVE",
    }


def companyfacts_evidence(ticker: str, fundamentals: dict[str, Any] | None, *,
                          issuer_id: str | None = None,
                          now: datetime | None = None) -> list[dict[str, Any]]:
    """Materialize first-party SEC Company Facts for a research bundle.

    Company Facts are already structured, issuer-specific SEC evidence.  A
    bundle must be able to consume those facts directly instead of asking the
    public-web fallback to rediscover a balance sheet that is locally present.
    The helper is deliberately read-only; callers decide whether to persist.
    """
    facts = dict(fundamentals or {})
    cik = str(facts.get("cik") or "").zfill(10)
    filed_at = str(facts.get("filed_at") or "")
    # A zero-filled placeholder is not a SEC issuer identity.  Treating it as
    # one creates a plausible-looking but ungrounded Company Facts URL.
    if not cik or set(cik) == {"0"} or not filed_at:
        return []
    source_document = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    period = str(facts.get("period_end") or facts.get("fiscal_period") or filed_at)
    source_map = dict(facts.get("metric_sources") or {})
    reconciliation = dict(facts.get("reconciliation_status") or {})
    debt_bridge = dict(facts.get("debt_reconciliation") or {})
    legacy_unreconciled = not facts.get("reconciliation_version")
    metric_map = {
        "revenue": ("revenue", "currency"),
        "net_income": ("net_income", "currency"),
        "operating_cash_flow": ("operating_cash_flow", "currency"),
        "capital_expenditures": ("capex", "currency"),
        "free_cash_flow": ("free_cash_flow", "currency"),
        "cash": ("cash", "currency"),
        "debt": ("debt", "currency"),
        "stockholders_equity": ("stockholders_equity", "currency"),
        "share_count": ("shares_outstanding", "shares"),
        "gross_margin": ("gross_margin", "percent"),
        "operating_margin": ("operating_margin", "percent"),
    }
    output: list[dict[str, Any]] = []
    for evidence_metric, (fact_key, unit) in metric_map.items():
        value = _number(facts.get(fact_key))
        if value is None:
            continue
        if legacy_unreconciled and fact_key in {
            "operating_cash_flow", "capex", "free_cash_flow", "debt"
        }:
            continue
        origin = dict(source_map.get(fact_key) or {})
        status = (debt_bridge.get("status") if fact_key == "debt" else
                  origin.get("reconciliation_status") or reconciliation.get(fact_key))
        if status and status not in {"VERIFIED", "DERIVED_VERIFIED"}:
            continue
        tag = str(origin.get("tag") or fact_key)
        start = str(origin.get("start") or (
            facts.get("period_start") if fact_key in {
                "revenue", "free_cash_flow", "gross_margin", "operating_margin"
            } else "") or "")
        end = str(origin.get("end") or facts.get("period_end") or "")
        period_kind = ("POINT_IN_TIME" if fact_key in {
            "cash", "debt", "stockholders_equity", "shares_outstanding"
        } else str(origin.get("period_kind") or facts.get("period_kind") or ""))
        span = (
            f"SEC Company Facts {tag}={value}; period "
            f"{start + ' to ' if start else ''}{end or period}; "
            f"filed {filed_at}"
        )
        row = make_evidence(
            ticker=ticker, issuer_id=issuer_id, metric=evidence_metric,
            scope="company", value=value, unit=unit, period=period,
            source_document=source_document, source_timestamp=filed_at,
            source_type="sec_filing", source_section="SEC Company Facts",
            source_span=span, confidence="HIGH",
            extraction_method="sec_companyfacts_structured", now=now,
            metadata={
                "period_start": start or None, "period_end": end or None,
                "period_kind": period_kind or None, "source_field": tag,
                "reconciliation_status": status or "LEGACY_UNVERIFIED",
                "reconciliation_version": facts.get("reconciliation_version"),
                "transformation": origin.get("transformation"),
                "input_facts": origin.get("input_facts") or [],
                "debt_reconciliation": debt_bridge if fact_key == "debt" else None,
            },
        )
        row.update(source_tier="TIER_1", evidence_kind="FACT",
                   provenance_status=("VERIFIED" if status in {"VERIFIED", "DERIVED_VERIFIED"}
                                      else "LEGACY_UNVERIFIED"))
        output.append(row)
    return output


def _span(match: re.Match[str]) -> str:
    return " ".join(match.group(0).split())[:500]


def _direction(word: str, value: float) -> float:
    return -abs(value) if word.casefold() in {"decreased", "declined", "fell", "down"} else abs(value)


def _valid_company_growth_link(text: str, match: re.Match[str]) -> bool:
    """Reject a percentage belonging to a nearby non-revenue metric or segment."""
    prefix = text[max(0, match.start() - 60):match.start()].casefold()
    before_direction = match.group(0)[:match.start(1) - match.start()].casefold()
    unrelated = (
        "subscriber", "operating profit", "gross profit", "net income",
        "operating income", "ebit", "earnings", "orders", "backlog",
        "annual recurring", "net-new arr", "net new arr",
    )
    return not (
        re.search(r"\bsegment\s*$", prefix)
        or any(term in prefix for term in (
            "annual recurring", "net-new arr", "net new arr",
        ))
        or "%" in before_direction
        or any(term in before_direction for term in unrelated)
    )


def _valid_segment_growth_link(match: re.Match[str]) -> bool:
    before_direction = match.group(0)[:match.start(2) - match.start()].casefold()
    without_decimals = re.sub(r"(?<=\d)\.(?=\d)", "", before_direction)
    return "." not in without_decimals and "%" not in before_direction


def _valid_named_scope(value: str) -> bool:
    name = " ".join(str(value or "").split()).strip(" -")
    low = name.casefold()
    rejected = (
        "financial results", "compared to", "reported", "comparable",
        "quarter ended", "six months ended", "year ended", "fueled by",
        "fuelled by", "driven by", "report for", "results for",
        "table of contents", "fiscal fourth quarter", "fiscal third quarter",
        "fiscal second quarter", "fiscal first quarter", "fiscal year",
    )
    period_heading = bool(re.match(
        r"^(?:q[1-4]|fy\d{0,4}|fiscal\b|y\s*/\s*y\b|q\s*/\s*q\b|"
        r"20\d{2}(?:\s+20\d{2})?)", low,
    ))
    generic_heading = (
        "guidance", "results", "organic growth", "quarter sales", "quarter revenue",
    )
    return bool(name and name[0].isupper() and len(name) <= 45
                and len(name.split()) <= 6 and not period_heading
                and low not in _COMPANY_NAMES
                and low not in _NON_ENTITY_LABELS
                and not any(label in low for label in ("not a meaningful figure", "not meaningful"))
                and not any(term in low for term in rejected)
                and not any(term in low for term in generic_heading))


def _normalize_named_scope(value: str) -> str:
    name = " ".join(str(value or "").split()).strip(" -")
    name = re.sub(r"^Table of Contents\s+", "", name, flags=re.I).strip()
    words = name.split()
    if len(words) % 2 == 0 and words[:len(words) // 2] == words[len(words) // 2:]:
        name = " ".join(words[:len(words) // 2])
    return re.sub(r"\s+segment$", "", name, flags=re.I).strip()


def extract_quarterly_financial_tables(ticker: str, document: dict[str, Any], *,
                                       now: datetime | None = None) -> list[dict[str, Any]]:
    """Read explicitly dated quarterly cash-flow and balance-sheet release tables.

    The tightly bounded labels deliberately exclude narrative FCF and YTD
    cash-flow rows. An incomplete table yields no financial fact.
    """
    text = str(document.get("text") or "")
    end = str(document.get("period_end") or "")
    start = str(document.get("period_start") or "")
    source = str(document.get("url") or "")
    published = str(document.get("published_at") or "")
    if (not re.fullmatch(r"20\d{2}-\d{2}-\d{2}", end) or not start
            or not source.startswith("https://www.sec.gov/Archives/") or not published):
        return []
    month = datetime.fromisoformat(end).strftime("%B")
    day = datetime.fromisoformat(end).day
    year = end[:4]
    period_label = rf"{month}\s+0?{day},?\s*{year}"
    output: list[dict[str, Any]] = []

    def add(metric: str, value: float, span: str, section: str,
            transformation: str) -> None:
        row = make_evidence(
            ticker=ticker, metric=metric, scope="company", value=value,
            unit="currency", period=end, source_type="sec_filing",
            source_document=source, source_timestamp=published,
            source_section=section, source_span=span[:250],
            extraction_method="dated_primary_table", now=now,
            metadata={"period_start": start, "period_end": end,
                      "period_kind": "quarter" if metric in {
                          "operating_cash_flow", "capital_expenditures", "free_cash_flow"
                      } else "instant", "raw_unit": "million" if section == "Free cash flow reconciliation" else "thousand",
                      "transformation": transformation,
                      "reconciliation_status": "VERIFIED"},
        )
        output.append({**row, "source_tier": "TIER_1", "evidence_kind": "FACT",
                       "provenance_status": "VERIFIED"})

    heading = re.search(
        rf"RECONCILIATION OF CONSOLIDATED FREE CASH FLOW.{{0,200}}?"
        rf"Three Months Ended\s+{period_label}", text, re.I | re.S,
    )
    if heading:
        section = text[heading.end():heading.end() + 400]
        amounts = re.search(
            r"Net Cash Provided By Operating Activities\$?([\d,.]+)\s+"
            r"Purchases of Property, Plant and Equipment\(?([\d,.]+)\)?\s*"
            r"Free Cash Flow\$?([\d,.]+)", section, re.I,
        )
        if amounts:
            cfo, capex, fcf = (float(value.replace(",", "")) * 1_000_000
                               for value in amounts.groups())
            if abs(cfo - capex - fcf) < 100_000:
                span = section[amounts.start():amounts.end()]
                for metric, value in (("operating_cash_flow", cfo),
                                      ("capital_expenditures", capex),
                                      ("free_cash_flow", fcf)):
                    add(metric, value, span, "Free cash flow reconciliation",
                        "Q2_STANDALONE_REPORTED; CFO - PPE_CAPEX = FCF")

    balance = re.search(
        rf"CONDENSED CONSOLIDATED BALANCE SHEETS\s*ASSETS\s*{period_label}"
        rf".{{0,120}}?\(In thousands\)", text, re.I | re.S,
    )
    if balance:
        section = text[balance.end():balance.end() + 3500]
        cash = re.search(r"Cash and cash equivalents\$?([\d,]+)", section, re.I)
        liabilities = re.search(r"LIABILITIES AND STOCKHOLDERS.? EQUITY", section, re.I)
        if cash:
            add("cash", float(cash.group(1).replace(",", "")) * 1_000,
                cash.group(0), "Consolidated balance sheet", "REPORTED_THOUSANDS_TO_USD")
        if liabilities:
            debt_section = section[liabilities.end():]
            debt = re.search(r"Long-Term Debt\s*\$?([\d,]+)", debt_section, re.I)
            current = debt_section[:debt.start()] if debt else ""
            if debt and not re.search(
                    r"(?:current portion of (?:long.term )?debt|short.term borrowings)\s*\$?[\d,]+",
                    current, re.I):
                add("debt", float(debt.group(1).replace(",", "")) * 1_000,
                    debt.group(0), "Consolidated balance sheet",
                    "REPORTED_LONG_TERM_DEBT; NO_SEPARATE_CURRENT_DEBT_ROW")
    return output


def extract_sec_filing_research_evidence(
        ticker: str, document: dict[str, Any], *, filed_at: str,
        filing_index_url: str, issuer_id: str, now: datetime | None = None
        ) -> list[dict[str, Any]]:
    """Extract bounded, issuer-verified facts from cached SEC quarterly filings.

    This path handles primary filing facts omitted by the Company Facts/release
    extractors: financial-services balance-sheet labels and backlog disclosure.
    It requires an independently verified SEC filing date and exact issuer CIK;
    retrieval time and the reporting-period date are never used as publication
    time.
    """
    current = now or datetime.now(timezone.utc)
    url = str(document.get("source_url") or document.get("url") or "")
    identity = re.match(
        r"https://www\.sec\.gov/Archives/edgar/data/(\d+)/(\d{18})/([^/?#]+)$",
        url, re.I,
    )
    expected_cik = re.fullmatch(r"CIK:(\d+)", str(issuer_id or ""), re.I)
    publication = _parse_time(filed_at)
    if (not identity or not expected_cik
            or str(int(identity.group(1))) != str(int(expected_cik.group(1)))
            or not filing_index_url.startswith("https://www.sec.gov/Archives/edgar/data/")
            or not publication or publication > current):
        return []
    index_match = re.search(r"/(\d{10}-\d{2}-\d{6})-index\.htm$",
                            filing_index_url, re.I)
    accession = identity.group(2)
    if not index_match or index_match.group(1).replace("-", "") != accession:
        return []

    raw = html_entities.unescape(str(document.get("content_text") or document.get("text") or ""))
    text = " ".join(raw.replace("\xa0", " ").split())
    if not re.search(r"\bFORM\s+10-Q\b", text, re.I):
        return []
    period_match = re.search(
        r"(?:quarterly period ended|period ended)\s+([A-Z][a-z]+\s+\d{1,2},?\s+20\d{2})",
        text, re.I,
    )
    if not period_match:
        return []
    try:
        period_end = datetime.strptime(
            period_match.group(1).replace(",", ""), "%B %d %Y"
        ).date().isoformat()
    except ValueError:
        return []
    if publication.date().isoformat() <= period_end:
        return []

    common_metadata = {
        "period_end": period_end, "period_kind": "instant",
        "filing_form": "10-Q", "filing_accession": index_match.group(1),
        "filing_index_url": filing_index_url,
        "reconciliation_status": "VERIFIED",
        "publication_date_basis": "SEC_ACCEPTED_FILING_METADATA",
    }
    output: list[dict[str, Any]] = []

    def add(metric: str, value: Any, span: str, *, scope: str = "company",
            entity: str | None = None, unit: str | None = None,
            section: str, metadata: dict[str, Any] | None = None,
            transformation: str | None = None) -> None:
        details = {**common_metadata, **(metadata or {})}
        if transformation:
            details["transformation"] = transformation
        row = make_evidence(
            ticker=ticker, metric=metric, scope=scope, entity=entity,
            value=value, unit=unit, period=period_end, source_type="sec_filing",
            source_document=url, source_timestamp=publication.isoformat(timespec="seconds"),
            source_section=section, source_span=span[:250],
            extraction_method="verified_sec_10q_text", issuer_id=issuer_id,
            now=current, metadata=details,
        )
        output.append({**row, "source_tier": "TIER_1", "evidence_kind": "FACT",
                       "provenance_status": "VERIFIED"})

    # Financial-institution statements use financing labels and regulatory
    # capital, not an industrial net-debt/FCF template.
    balance = None
    for match in re.finditer(r"Consolidated Statements of Financial Condition", text, re.I):
        section = text[match.start():match.start() + 8_000]
        if re.search(r"Amounts in thousands", section[:450], re.I) and re.search(
                r"Cash and cash equivalents\s+\$?\s*[\d,]+", section, re.I):
            balance = section
            break
    if balance:
        line_specs = (
            ("cash", r"Cash and cash equivalents\s+\$?\s*([\d,]+)",
             "currency", "BALANCE_SHEET_CASH"),
            ("debt", r"Short-term financing\s+\$?\s*([\d,]+)",
             "currency", "REPORTED_SHORT_TERM_FINANCING_ONLY"),
            ("equity", r"Total shareholders' equity\s+\$?\s*([\d,]+)",
             "currency", "REPORTED_TOTAL_SHAREHOLDERS_EQUITY"),
            ("total_assets", r"Total assets\s+\$?\s*([\d,]+)",
             "currency", "REPORTED_TOTAL_ASSETS"),
            ("total_liabilities", r"Total liabilities\s+\$?\s*([\d,]+)",
             "currency", "REPORTED_TOTAL_LIABILITIES_NOT_DEBT"),
        )
        for metric, pattern, unit, definition in line_specs:
            match = re.search(pattern, balance, re.I)
            if not match:
                continue
            amount = int(match.group(1).replace(",", "")) * 1_000
            span = match.group(0)
            add(metric, amount, span, unit=unit,
                section="Consolidated Statements of Financial Condition",
                metadata={"raw_unit": "thousand", "metric_definition": definition,
                          "financial_institution_basis": True},
                transformation="REPORTED_THOUSANDS_TO_USD")

        shares = re.search(r"Shares outstanding:\s*([\d,]+)", balance, re.I)
        if shares:
            add("share_count", int(shares.group(1).replace(",", "")),
                shares.group(0), unit="shares",
                section="Consolidated Statements of Financial Condition",
                metadata={"share_count_basis": "PERIOD_END"})

    # These are separate inventory-backed arrangements, not consolidated as
    # ordinary funded debt and not added to the face balance-sheet line.
    report_date = datetime.fromisoformat(period_end).strftime("%B %d, %Y")
    funding_specs = (
        ("pershing_clearing_funding", "Pershing Clearing Arrangement",
         r"Pershing Clearing Arrangement", "PERSHING_CLEARING"),
        ("cibc_convertible_funding", "Clearing Arrangement with Bank Financing",
         r"Clearing Arrangement with Bank Financing", "CIBC_CONVERTIBLE_INVENTORY"),
    )
    for metric, heading, heading_pattern, facility in funding_specs:
        for section_match in re.finditer(
                heading_pattern + r"(.*?)(?=\b(?:Clearing Arrangement with Bank Financing|"
                r"Unsecured Revolving Credit Facility|Secured Revolving Credit Facility|"
                r"NOTE\s+\d+)\b|$)", text, re.I):
            amount = re.search(
                rf"At\s+{re.escape(report_date)}\s*,?\s*(?:we|the Company)\s+had\s+"
                r"\$?\s*([\d,.]+)\s*million\s+of\s+financing outstanding",
                section_match.group(1), re.I,
            )
            if not amount:
                continue
            add(metric, round(float(amount.group(1).replace(",", ""))
                               * 1_000_000), amount.group(0),
                unit="currency", section=heading,
                metadata={"obligation_class": "INVENTORY_BACKED_CLEARING_FINANCING",
                          "facility": facility, "committed_credit": False,
                          "included_in_balance_sheet_broker_payables": True,
                          "not_added_to_reported_debt": True})
            break

    capital = re.search(
        r"At\s+the\s+SEC's\s+uniform\s+capital\s+rule.{0,500}?"
        r"(?:net capital under the SEC's uniform net capital rule was|net capital was)\s+"
        r"\$?\s*([\d,.]+)\s*million", text, re.I,
    )
    if capital:
        add("regulatory_net_capital", round(float(capital.group(1).replace(",", ""))
                                             * 1_000_000), capital.group(0),
            unit="currency", section="Net capital requirements",
            metadata={"capital_basis": "SEC_UNIFORM_NET_CAPITAL_RULE"})

    # Reportable product/segment revenue bridges in financial-services filings.
    finance_segments = (
        ("Investment Banking", r"investment banking revenues increased\s+"
         r"([\d.]+)\s*percent\s+to\s+\$?\s*([\d.]+)\s*million,?\s+"
         r"compared with\s+\$?\s*([\d.]+)\s*million"),
        ("Institutional Brokerage", r"institutional brokerage revenues\s+"
         r"(?:were|increased to)\s+\$?\s*([\d.]+)\s*million,?\s+"
         r"(?:up|down|increased|decreased)\s+([\d.]+)\s*percent\s+"
         r"compared with\s+\$?\s*([\d.]+)\s*million"),
        ("Advisory Services", r"advisory services revenues\s+were\s+\$?\s*"
         r"([\d.]+)\s*million,?\s+(up|down)\s+([\d.]+)\s*percent\s+"
         r"compared to\s+\$?\s*([\d.]+)\s*million"),
    )
    for entity, pattern in finance_segments:
        match = re.search(pattern, text, re.I)
        if not match:
            continue
        if entity == "Investment Banking":
            growth, current_revenue, prior_revenue = match.groups()
        elif entity == "Institutional Brokerage":
            current_revenue, direction, prior_revenue = match.groups()
            growth = str(float(direction) * (-1 if "down" in match.group(0).lower()
                                             or "decreased" in match.group(0).lower() else 1))
        else:
            current_revenue, direction, growth, prior_revenue = match.groups()
            growth = str(float(growth) * (-1 if direction.lower() == "down" else 1))
        add("revenue", round(float(current_revenue) * 1_000_000), match.group(0),
            scope="segment", entity=entity, unit="currency",
            section="Management discussion: financial-services revenue mix",
            metadata={"raw_unit": "million", "comparison_basis": "YOY",
                      "prior_period_value_usd": round(float(prior_revenue) * 1_000_000)})
        add("revenue_growth", float(growth), match.group(0), scope="segment",
            entity=entity, unit="percent",
            section="Management discussion: financial-services revenue mix",
            metadata={"comparison_basis": "YOY", "organic_status": "NOT_SEPARATELY_DISCLOSED"})

    # BWXT reports Government and Commercial Operations in a six-column
    # quarterly/YTD table. Keep the standalone quarter distinct from YTD.
    for entity in ("Government Operations", "Commercial Operations"):
        for header in re.finditer(
                re.escape(entity) + r"(?=\s*Three Months Ended)", text, re.I):
            tail = text[header.end():header.end() + 2_500]
            table_header = re.search(
                r"Three Months Ended\s*June 30,\s*Six Months Ended\s*June 30,"
                r".*?\(In thousands\)", tail, re.I,
            )
            if not table_header:
                continue
            section = tail[table_header.end():]
            next_segment = re.search(
                r"Government Operations|Commercial Operations|Unallocated Corporate",
                section, re.I,
            )
            if next_segment:
                section = section[:next_segment.start()]
            revenue_row = re.search(
                r"Revenues\s*\$?\s*([\d,]+)\s+\$?\s*([\d,]+)\s+"
                r"\$?\s*([\d,]+)\s+\$?\s*([\d,]+)\s+"
                r"\$?\s*([\d,]+)\s+\$?\s*([\d,]+)", section, re.I,
            )
            if not revenue_row:
                continue
            current_q, prior_q, delta_q, current_ytd, prior_ytd, delta_ytd = (
                int(value.replace(",", "")) * 1_000 for value in revenue_row.groups())
            if current_q - prior_q != delta_q:
                continue
            add("revenue", current_q, revenue_row.group(0), scope="segment",
                entity=entity, unit="currency",
                section=f"MD&A: {entity} results",
                metadata={"period_kind": "quarter", "raw_unit": "thousand",
                          "prior_period_end": f"{int(period_end[:4]) - 1}-06-30",
                          "prior_period_value_usd": prior_q,
                          "yoy_change_usd": delta_q,
                          "ytd_current_usd": current_ytd,
                          "ytd_prior_usd": prior_ytd,
                          "ytd_change_usd": delta_ytd,
                          "organic_status": "NOT_SEPARATELY_DISCLOSED"},
                transformation="REPORTED_THOUSANDS_TO_USD")
            add("revenue_growth", round((current_q / prior_q - 1) * 100, 2),
                revenue_row.group(0), scope="segment", entity=entity, unit="percent",
                section=f"MD&A: {entity} results",
                metadata={"comparison_basis": "YOY_STANDALONE_QUARTER",
                          "organic_status": "NOT_SEPARATELY_DISCLOSED"})
            break

    kinectrics = re.search(
        r"acquisition of Kinectrics, completed on May 20, 2025, which resulted in "
        r"an increase in revenues of\s*\$?\s*([\d,.]+)\s*million", text, re.I,
    )
    if kinectrics:
        add("acquisition_revenue_contribution",
            round(float(kinectrics.group(1).replace(",", "")) * 1_000_000),
            kinectrics.group(0), scope="segment", entity="Commercial Operations",
            unit="currency", section="MD&A: Kinectrics acquisition contribution",
            metadata={"period_kind": "quarter", "comparison_basis": "YOY",
                      "acquired_business": "Kinectrics",
                      "organic_growth_subtraction_not_performed": True},
            transformation="REPORTED_MILLIONS_TO_USD")

    # Backlog values are kept separate: headline RPO, specifically unfunded
    # government portion, segment split and the stated recognition horizon.
    backlog = re.search(
        r"As of\s+([A-Z][a-z]+\s+\d{1,2}),?\s+(20\d{2}),\s+our ending backlog was\s+"
        r"\$?\s*([\d,.]+)\s*million,?\s+which included\s+\$?\s*"
        r"([\d,.]+)\s*million of unfunded backlog related to U\.S\. Government contracts\.?\s+"
        r"We expect to recognize approximately\s+([\d.]+)%\s+of the revenue associated "
        r"with our backlog by the end of\s+(20\d{2})", text, re.I,
    )
    if backlog:
        month_day, year, total, unfunded, conversion_pct, conversion_year = backlog.groups()
        try:
            backlog_period = datetime.strptime(
                f"{month_day} {year}", "%B %d %Y").date().isoformat()
        except ValueError:
            backlog_period = None
        if backlog_period == period_end:
            total_usd = round(float(total.replace(",", "")) * 1_000_000)
            unfunded_usd = round(float(unfunded.replace(",", "")) * 1_000_000)
            backlog_metadata = {"period_end": period_end,
                                "period_kind": "instant",
                                "backlog_definition": "REMAINING_PERFORMANCE_OBLIGATIONS",
                                "funded_remainder_not_inferred": True}
            add("backlog_current", total_usd, backlog.group(0), unit="currency",
                section="MD&A: backlog and revenue recognition",
                metadata={**backlog_metadata, "raw_unit": "million"},
                transformation="REPORTED_MILLIONS_TO_USD")
            add("backlog_unfunded", unfunded_usd, backlog.group(0), unit="currency",
                section="MD&A: backlog and revenue recognition",
                metadata={**backlog_metadata, "raw_unit": "million",
                          "contract_scope": "U.S. GOVERNMENT"},
                transformation="REPORTED_MILLIONS_TO_USD")
            add("backlog_delivery_schedule", {
                    "revenue_pct": float(conversion_pct),
                    "expected_by": f"{conversion_year}-12-31"},
                backlog.group(0), unit="schedule",
                section="MD&A: backlog and revenue recognition",
                metadata={**backlog_metadata,
                          "horizon_is_not_12_months": True,
                          "conversion_year": int(conversion_year)})
            add("backlog_cancellation_rights",
                "The filing states backlog may be cancelled, modified or altered;"
                " U.S. Government work is subject to annual appropriations.",
                "Backlog may not be indicative of future operating results and projects in our backlog may be cancelled, modified or otherwise altered by customers.",
                unit="text", section="MD&A: backlog and revenue recognition",
                metadata={"assessment": "MATERIAL_CONTRACT_AND_APPROPRIATION_RISK"})
            add("backlog_order_type",
                "Remaining performance obligations for qualifying ASC 606 contracts;"
                " excludes unconsolidated joint venture contracts and unexercised options.",
                "Our backlog is equal to our remaining performance obligations under contracts that meet the criteria in Financial Accounting Standards Board Topic Revenue from Contracts with Customers.",
                unit="text", section="MD&A: backlog definition",
                metadata={"unexercised_options_excluded": True,
                          "unconsolidated_jv_contracts_excluded": True})

    segment_backlog = re.search(
        r"Government Operations\s*\$?\s*([\d,.]+)\s+\$?\s*([\d,.]+)\s+"
        r"Commercial Operations\s*\$?\s*([\d,.]+)\s+\$?\s*([\d,.]+)\s+"
        r"Total Backlog\s*\$?\s*([\d,.]+)\s+\$?\s*([\d,.]+)",
        text, re.I,
    )
    if segment_backlog and re.search(r"In approximate millions", text, re.I):
        government, government_prior, commercial, commercial_prior, total, total_prior = (
            float(value.replace(",", "")) for value in segment_backlog.groups())
        if abs(government + commercial - total) <= 2.0:
            for entity, amount, prior, share in (
                    ("Government Operations", government, government_prior,
                     government / total * 100),
                    ("Commercial Operations", commercial, commercial_prior,
                     commercial / total * 100)):
                add("backlog_segment_mix", {
                        "amount_usd": round(amount * 1_000_000),
                        "prior_amount_usd": round(prior * 1_000_000),
                        "share_pct": round(share, 2),
                        "yoy_change_pct": round((amount / prior - 1) * 100, 2)
                        if prior else None}, segment_backlog.group(0),
                    scope="segment", entity=entity, unit="currency",
                    section="MD&A: backlog by reportable segment",
                    metadata={"raw_unit": "million", "period_end": period_end,
                              "prior_period_end": "2025-12-31",
                              "total_current_million": total,
                              "total_prior_million": total_prior,
                              "mix_not_customer_concentration": True})

    return output


def extract_materion_quarterly_fcf(ticker: str, document: dict[str, Any], *,
                                   now: datetime | None = None) -> list[dict[str, Any]]:
    """Reconcile Materion's dated company-defined FCF from its primary table."""
    source = str(document.get("url") or "")
    published = str(document.get("published_at") or "")
    end = str(document.get("period_end") or "")
    if (ticker.upper() != "MTRN" or not source.startswith(
            "https://investor.materion.com/news/")
            or end != "2026-07-03" or not published
            or _parse_time(published) is None
            or _parse_time(published).date() <= datetime.fromisoformat(end).date()):
        return []
    text = " ".join(str(document.get("text") or "").split())
    heading = re.search(
        r"Reconciliation of Non-GAAP Measure\s*-\s*Operating Cash Flow to Free "
        r"Cash Flow.{0,150}?Second Quarter Ended.{0,100}?July 3, 2026",
        text, re.I,
    )
    if not heading:
        return []
    section = text[heading.end():heading.end() + 850]
    patterns = {
        "ocf": r"Net cash provided by \(used in\) operating activities\s*\$?\s*([\d,.]+)",
        "ppe": r"Payments for purchase of property, plant and equipment\s*\(?([\d,.]+)\)?",
        "mine": r"Payments for mine development\s*\(?([\d,.]+)\)?",
        "fcf": r"Free cash flow \(FCF\)\s*\$?\s*([\d,.]+)",
    }
    matches = {name: re.search(pattern, section, re.I)
               for name, pattern in patterns.items()}
    if any(match is None for match in matches.values()):
        return []
    values = {name: float(match.group(1).replace(",", ""))
              for name, match in matches.items()}
    if abs(values["ocf"] - values["ppe"] - values["mine"] - values["fcf"]) > 0.051:
        return []
    facts = {"operating_cash_flow": round(values["ocf"] * 1_000_000),
             "capital_expenditures": round(
                 (values["ppe"] + values["mine"]) * 1_000_000),
             "free_cash_flow": round(values["fcf"] * 1_000_000)}
    output = []
    spans = {"operating_cash_flow": matches["ocf"].group(0),
             "capital_expenditures": " ".join((matches["ppe"].group(0),
                                                   matches["mine"].group(0))),
             "free_cash_flow": matches["fcf"].group(0)}
    for metric, amount in facts.items():
        row = make_evidence(
            ticker="MTRN", metric=metric, scope="company", value=amount,
            unit="currency", period=end, source_type="company_release",
            source_document=source, source_timestamp=published,
            source_section="Attachment 9: quarterly cash-flow reconciliation",
            source_span=spans[metric], extraction_method="dated_primary_table",
            now=now, metadata={
                "period_end": end, "period_kind": "quarter", "raw_unit": "million",
                "reconciliation_status": "VERIFIED",
                "metric_basis": "COMPANY_DEFINED_NON_GAAP" if metric == "free_cash_flow"
                else "GAAP_CASH_FLOW_OR_REPORTED_CAPEX",
                "input_facts_million": values,
                "transformation": "Q2_STANDALONE; OCF - PPE_CAPEX - MINE_DEVELOPMENT = FCF",
            },
        )
        output.append({**row, "source_tier": "TIER_1", "evidence_kind": "FACT",
                       "provenance_status": "VERIFIED"})
    return output


def extract_filed_notes_payable(ticker: str, document: dict[str, Any], *,
                                period_end: str, now: datetime | None = None
                                ) -> list[dict[str, Any]]:
    """Reconcile gross notes payable with issuance costs and current portion."""
    metadata = document.get("metadata") or {}
    url = str(document.get("source_url") or "")
    index = str(metadata.get("index_url") or "")
    published = str(document.get("publication_timestamp") or "")
    if (metadata.get("form") not in {"10-Q", "10-Q/A", "10-K"}
            or not url.startswith("https://www.sec.gov/Archives/edgar/data/")
            or not index.startswith("https://www.sec.gov/Archives/edgar/data/")
            or url.rsplit("/", 1)[0] != index.rsplit("/", 1)[0]
            or not published or published[:10] <= period_end):
        return []
    clean = " ".join(html_entities.unescape(
        str(document.get("content_text") or "")).split())
    period_date = datetime.fromisoformat(period_end)
    section = re.search(
        rf"\bDebt\s+The Company.{{0,120}}?notes payable consisted of the following "
        rf"as of\s+{period_date.strftime('%B')}\s+0?{period_date.day},?\s*{period_end[:4]}"
        rf"(.{{0,1300}})", clean, re.I,
    )
    if not section or "(in thousands)" not in section.group(1).lower():
        return []
    body = section.group(1)
    patterns = {
        "term": r"Term note\s*\$?\s*([\d,]+)",
        "other": r"Other notes payable\s*\$?\s*([\d,]+)",
        "gross": r"Total notes payable\s*\$?\s*([\d,]+)",
        "issuance": r"Issuance costs\s*\(\s*([\d,]+)\s*\)",
        "current": r"Less:\s*current portion of notes payable\s*\(\s*([\d,]+)\s*\)",
        "long": r"Long-term notes payable\s*\$?\s*([\d,]+)",
    }
    matches = {name: re.search(pattern, body, re.I) for name, pattern in patterns.items()}
    if any(match is None for match in matches.values()):
        return []
    values = {name: int(match.group(1).replace(",", "")) for name, match in matches.items()}
    if (values["term"] + values["other"] != values["gross"] or
            values["gross"] - values["issuance"] - values["current"] != values["long"]):
        return []
    row = make_evidence(
        ticker=ticker, metric="debt", scope="company",
        value=values["gross"] * 1000, unit="currency", period=period_end,
        source_type="sec_filing", source_document=url,
        source_timestamp=published, source_section="Debt footnote: notes payable",
        source_span=body[matches["term"].start():matches["long"].end()][:250],
        extraction_method="filed_debt_note_reconciliation", now=now,
        metadata={"period_end": period_end, "period_kind": "instant",
                  "raw_unit": "thousand", "reconciliation_status": "VERIFIED",
                  "transformation": "GROSS_NOTES_PAYABLE_BEFORE_ISSUANCE_COSTS",
                  "input_facts_thousands": values, "filing_index_url": index,
                  "leases_excluded": True},
    )
    return [{**row, "source_tier": "TIER_1", "evidence_kind": "FACT",
             "provenance_status": "VERIFIED"}]


def extract_post_period_capital_events(ticker: str, document: dict[str, Any], *,
                                       balance_sheet_end: str,
                                       now: datetime | None = None
                                       ) -> list[dict[str, Any]]:
    """Identify filed financing/acquisition events without inventing a new balance sheet."""
    metadata = document.get("metadata") or {}
    url = str(document.get("source_url") or "")
    index = str(metadata.get("index_url") or "")
    published = str(document.get("publication_timestamp") or "")
    if (metadata.get("form") != "8-K"
            or not url.startswith("https://www.sec.gov/Archives/edgar/data/")
            or not index.startswith("https://www.sec.gov/Archives/edgar/data/")
            or url.rsplit("/", 1)[0] != index.rsplit("/", 1)[0]
            or not balance_sheet_end or published[:10] <= balance_sheet_end):
        return []
    clean = " ".join(html_entities.unescape(
        str(document.get("content_text") or "")).split())
    matches = [
        ("CONVERTIBLE_NOTES_ISSUED", re.search(
            r"completed its previously announced private offering.{0,100}?"
            r"of \$([\d,.]+)\s*(million|billion) aggregate principal amount"
            r".{0,70}?Convertible Senior Notes", clean, re.I)),
        ("ACQUISITION_COMPLETED", re.search(
            r"successful completion of its acquisition of.{0,160}?"
            r"all-cash transaction for \$([\d,.]+)\s*(million|billion)",
            clean, re.I)),
    ]
    rows = []
    for event_type, match in matches:
        if not match:
            continue
        scale = 1_000_000_000 if match.group(2).lower() == "billion" else 1_000_000
        amount = float(match.group(1).replace(",", "")) * scale
        row = make_evidence(
            ticker=ticker, metric="post_period_capital_event", scope="company",
            value={"event_type": event_type, "reported_amount_usd": amount},
            unit="event", period=published[:10], source_type="sec_filing",
            source_document=url, source_timestamp=published,
            source_section="Filed material capital event",
            source_span=match.group(0)[:250],
            extraction_method="filed_post_period_event", now=now,
            metadata={"balance_sheet_period": balance_sheet_end,
                      "reconciliation_status": "VERIFIED",
                      "capital_structure_reconciliation": "PENDING",
                      "filing_index_url": index},
        )
        rows.append({**row, "source_tier": "TIER_1", "evidence_kind": "FACT",
                     "provenance_status": "VERIFIED"})
    return rows


def extract_document_evidence(ticker: str, document: dict[str, Any], *,
                              now: datetime | None = None,
                              include_missing_states: bool | None = None) -> dict[str, Any]:
    """Extract atomic facts before any inflection conclusion is calculated."""
    current = now or datetime.now(timezone.utc)
    text = " ".join(str(document.get(key) or "") for key in
                    ("headline", "summary", "excerpt", "text"))
    clean = " ".join(text.split())
    source_document = str(document.get("url") or document.get("accession")
                          or document.get("headline") or "unknown_document")
    source_timestamp = str(document.get("published_at") or document.get("filed_at")
                           or document.get("document_date") or current.isoformat(timespec="seconds"))
    period = document.get("period_end")
    source_type = "sec_filing" if str(document.get("source") or "").upper().startswith("SEC") \
        else "company_release" if str(document.get("source_tier") or "").lower() in {"official", "primary"} \
        else "trusted_media"
    facts: list[dict[str, Any]] = []
    source_is_unverified = source_document == "unknown_document"

    def add(metric: str, scope: str, value: Any, match: re.Match[str] | None = None,
            *, entity: str | None = None, unit: str | None = None,
            confidence: str = "HIGH", method: str = "deterministic_text",
            explicit_span: str | None = None,
            metadata: dict[str, Any] | None = None) -> None:
        row = make_evidence(
            ticker=ticker, metric=metric, scope=scope, entity=entity, value=value,
            unit=unit, period=period, source_type=source_type,
            source_document=source_document, source_timestamp=source_timestamp,
            source_section=document.get("source_section"),
            source_span=explicit_span or (_span(match) if match else None),
            confidence=confidence, extraction_method=method,
            issuer_id=document.get("issuer_id"), now=current, metadata=metadata,
        )
        if source_is_unverified:
            row["confidence"] = "LOW"
            row["status"] = "INVALIDATED_PROVENANCE"
            row["provenance_status"] = "SOURCE_DOCUMENT_UNRESOLVED"
        facts.append(row)

    supplied = document.get("metrics") if isinstance(document.get("metrics"), dict) else {}
    group_growth = _number(supplied.get("group_revenue_growth_yoy")
                           or supplied.get("company_growth"))
    if group_growth is not None:
        add("revenue_growth", "company", group_growth, unit="percent",
            method="structured_input", explicit_span=str(
                supplied.get("group_revenue_source_span") or "structured company revenue field"
            ), metadata={
                "comparison_basis": "YOY",
                "period_start": document.get("period_start"),
                "period_end": document.get("period_end"),
                "source_field": "group_revenue_growth_yoy",
            })
    group_revenue = _number(supplied.get("group_revenue"))
    if group_revenue is not None:
        add("revenue", "company", group_revenue, unit="currency",
            method="structured_input", explicit_span=str(
                supplied.get("group_revenue_value_source_span") or "structured company revenue field"
            ), metadata={
                "period_start": document.get("period_start"),
                "period_end": document.get("period_end"),
                "period_kind": document.get("period_kind"),
                "source_field": "group_revenue",
            })

    group_pattern = re.compile(
        r"\b(?:group|company|total|consolidated)?\s*(?:net\s+)?(?:revenue|revenues|sales)"
        r"[^;\n]{0,120}?\b(grew|increased|rose|up|decreased|declined|fell|down)"
        r"\s+(?:by\s+)?(\d+(?:\.\d+)?)%", re.I,
    )
    if (group_growth is None and (match := group_pattern.search(clean))
            and _valid_company_growth_link(clean, match)):
        add("revenue_growth", "company", _direction(match.group(1), float(match.group(2))),
            match, unit="percent")
    # Organic growth is not interchangeable with reported revenue growth, but
    # is a material first-party measure of underlying demand for acquisitive or
    # FX-exposed companies. Keep it as a separate evidence metric.
    for match in re.finditer(
        r"\borganic\s+(?:sales\s+)?growth\s+(?:of\s+)?"
        r"(\d+(?:\.\d+)?)%", clean, re.I,
    ):
        add("organic_revenue_growth", "company", float(match.group(1)),
            match, unit="percent")
    if group_growth is None and (match := re.search(
        r"\b(?:net\s+)?revenue was\s+\$?(\d+(?:\.\d+)?)\s*million"
        r"[^.;]{0,80}?compared to\s+\$?(\d+(?:\.\d+)?)\s*million"
        r"[^.;]{0,45}?\b(?:increase|decrease) of\s+(\d+(?:\.\d+)?)%", clean, re.I,
    )):
        direction = -1 if "decrease" in match.group(0).casefold() else 1
        add("revenue_growth", "company", direction * float(match.group(3)),
            match, unit="percent")
        add("revenue", "company", float(match.group(1)), match, unit="million")
    if not any(row["metric"] == "revenue" and row["scope"] == "company" for row in facts):
        quarter_bullet = re.search(
            r"\b(?:[1-4]Q|Q[1-4])\s*(?:FY)?\d{2,4}\s+revenues?\s+of\s*\$"
            r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion)\b", clean, re.I,
        )
        if quarter_bullet:
            scale = 1_000_000 if quarter_bullet.group(2).casefold() == "million" else 1_000_000_000
            add("revenue", "company",
                float(quarter_bullet.group(1).replace(",", "")) * scale,
                quarter_bullet, unit="currency", metadata={
                    "period_start": document.get("period_start"),
                    "period_end": document.get("period_end"),
                    "period_kind": document.get("period_kind"),
                    "source_field": "quarterly_revenue_release_bullet",
                })
    if not any(row["metric"] == "revenue" and row["scope"] == "company" for row in facts):
        # Earnings releases commonly label the row ``Revenue: Total revenue
        # was $1.39 billion, a 26% increase``.  This is a company metric, not
        # a segment simply because the release later contains a revenue table.
        match = re.search(
            r"\b(?:revenue\s*:\s*)?(?:total\s+)?revenue\s+was\s+\$?"
            r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)\b"
            r"[^.;]{0,100}?\ba\s+(\d+(?:\.\d+)?)%\s+"
            r"(increase|decrease)", clean, re.I,
        )
        if match:
            amount = float(match.group(1).replace(",", "")) * {
                "million": 1_000_000.0, "m": 1_000_000.0,
                "billion": 1_000_000_000.0, "bn": 1_000_000_000.0,
            }[match.group(2).casefold()]
            add("revenue", "company", amount, match, unit="currency")
            if not any(row["metric"] == "revenue_growth" and row["scope"] == "company"
                       for row in facts):
                direction = -1 if match.group(4).casefold() == "decrease" else 1
                add("revenue_growth", "company", direction * float(match.group(3)),
                    match, unit="percent")
    if not any(row["metric"] == "revenue" and row["scope"] == "company" for row in facts):
        # Flattened first-party tables commonly lose cell separators. Keep the
        # scope at company and require the explicit Revenue row as provenance.
        table_revenue = re.search(
            r"\bRevenue\$([0-9][0-9,]*(?:\.\d+)?)\$([0-9][0-9,]*(?:\.\d+)?)"
            r"\s*(up|down)\s+(\d+(?:\.\d+)?)%", clean, re.I,
        )
        if table_revenue:
            add("revenue", "company", float(table_revenue.group(1).replace(",", "")),
                table_revenue, unit="million")
            if not any(row["metric"] == "revenue_growth" and row["scope"] == "company"
                       for row in facts):
                add("revenue_growth", "company",
                    _direction(table_revenue.group(3), float(table_revenue.group(4))),
                    table_revenue, unit="percent")

    # Subscription businesses often disclose their most decision-useful demand
    # indicators as ARR / net-new ARR, rather than orders or backlog.  These
    # narrowly scoped patterns keep such figures first-party facts without
    # inferring a number from generic "AI" language.
    currency_scale = {"million": 1_000_000.0, "m": 1_000_000.0,
                      "billion": 1_000_000_000.0, "bn": 1_000_000_000.0}
    arr_pattern = re.compile(
        r"(?:\bannual\s+recurring\s+revenue\b|(?<!net-new\x20)(?<!net\x20new\x20)\bARR\b)[^.;]{0,180}?"
        r"(?:was|of|to)\s*\$?([0-9][0-9,]*(?:\.\d+)?)\s*"
        r"(million|billion|m|bn)\b(?:[^.;]{0,180}?\b"
        r"(grew|increased|rose|up|decreased|declined|fell|down)\s+(?:by\s+)?"
        r"(\d+(?:\.\d+)?)%)?", re.I,
    )
    for match in arr_pattern.finditer(clean):
        amount = float(match.group(1).replace(",", "")) * currency_scale[match.group(2).casefold()]
        add("annual_recurring_revenue", "company", amount, match, unit="currency")
        if match.group(3) and match.group(4):
            add("annual_recurring_revenue_growth", "company",
                _direction(match.group(3), float(match.group(4))), match, unit="percent")
    for match in re.finditer(
        r"\bannual\s+recurring\s+revenue(?:\s*\(ARR\))?\s+"
        r"(grew|increased|rose|up|decreased|declined|fell|down)\s+(?:by\s+)?"
        r"(\d+(?:\.\d+)?)%[^.;]{0,180}?\bto\s*\$?"
        r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)\b", clean, re.I,
    ):
        amount = float(match.group(3).replace(",", "")) * currency_scale[match.group(4).casefold()]
        add("annual_recurring_revenue", "company", amount, match, unit="currency")
        add("annual_recurring_revenue_growth", "company",
            _direction(match.group(1), float(match.group(2))), match, unit="percent")
    for match in re.finditer(
        r"\bnet[- ]new\s+ARR\b[^.;]{0,100}?\b(?:was|of|to)\s*\$?"
        r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)\b", clean, re.I,
    ):
        amount = float(match.group(1).replace(",", "")) * currency_scale[match.group(2).casefold()]
        add("net_new_arr", "company", amount, match, unit="currency")
    for match in re.finditer(
        r"\bsubscription\s+revenue\b[^.;]{0,140}?\b(?:was|of|to)\s*\$?"
        r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)\b"
        r"(?:[^.;]{0,160}?\b(grew|increased|rose|up|decreased|declined|fell|down)"
        r"\s+(?:by\s+)?(\d+(?:\.\d+)?)%)?", clean, re.I,
    ):
        amount = float(match.group(1).replace(",", "")) * currency_scale[match.group(2).casefold()]
        add("subscription_revenue", "company", amount, match, unit="currency")
        if match.group(3) and match.group(4):
            add("subscription_revenue_growth", "company",
                _direction(match.group(3), float(match.group(4))), match, unit="percent")

    # Financial institutions require franchise and capital metrics rather than
    # industrial CFO-minus-capex FCF. Preserve these as separate company facts.
    for metric, source_key, unit in (
        ("net_income", "net_income", "currency"),
        ("client_assets", "client_assets", "currency"),
        ("funded_accounts", "funded_accounts", "count"),
        ("net_new_assets", "net_new_assets", "currency"),
        ("equity", "shareholders_equity", "currency"),
        ("regulatory_capital", "regulatory_capital", "currency"),
        ("compensation_ratio", "compensation_ratio", "percent"),
    ):
        value = _number(supplied.get(source_key))
        if value is not None:
            add(metric, "company", value, unit=unit, method="structured_input",
                explicit_span=str(supplied.get(f"{source_key}_source_span") or
                                  f"structured {source_key} field"),
                metadata={"source_field": source_key})

    financial_amount_patterns = (
        ("net_income", r"\bnet income(?: attributable to[^.;]{0,80})?\b[^$]{0,80}?\$([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)"),
        ("client_assets", r"\b(?:total\s+)?client assets\b[^$]{0,80}?\$([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)"),
        ("net_new_assets", r"\bnet new assets\b[^$]{0,80}?\$([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)"),
        ("equity", r"\b(?:total\s+)?(?:shareholders['’]?|stockholders['’]?) equity\b[^$]{0,80}?\$([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)"),
        ("regulatory_capital", r"\b(?:regulatory|net) capital\b[^$]{0,80}?\$([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)"),
    )
    for metric, pattern in financial_amount_patterns:
        if any(row.get("metric") == metric and row.get("scope") == "company" for row in facts):
            continue
        match = re.search(pattern, clean, re.I)
        if match:
            amount = float(match.group(1).replace(",", "")) * currency_scale[match.group(2).casefold()]
            add(metric, "company", amount, match, unit="currency")
    service_line_patterns = (
        ("advisory_revenue",
         r"\b(?:advisory|advisory services)\s+revenues?\b[^$]{0,100}?"
         r"\$([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)"),
        ("underwriting_revenue",
         r"\b(?:underwriting|corporate financing)\s+revenues?\b[^$]{0,100}?"
         r"\$([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)"),
    )
    for metric, pattern in service_line_patterns:
        if any(row.get("metric") == metric and row.get("scope") == "company"
               for row in facts):
            continue
        match = re.search(pattern, clean, re.I)
        if match:
            amount = float(match.group(1).replace(",", "")) * currency_scale[
                match.group(2).casefold()
            ]
            add(metric, "company", amount, match, unit="currency")
    if not any(row.get("metric") == "funded_accounts" for row in facts):
        match = re.search(
            r"\b(?:total\s+)?funded accounts\b[^0-9]{0,80}?"
            r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|thousand|m|k)?", clean, re.I,
        )
        if match:
            factor = {"million": 1_000_000, "m": 1_000_000,
                      "thousand": 1_000, "k": 1_000}.get(
                          str(match.group(2) or "").casefold(), 1
                      )
            add("funded_accounts", "company",
                float(match.group(1).replace(",", "")) * factor, match, unit="count")
    if not any(row.get("metric") == "compensation_ratio" for row in facts):
        match = re.search(r"\bcompensation ratio\b[^0-9]{0,50}?(\d+(?:\.\d+)?)%", clean, re.I)
        if match:
            add("compensation_ratio", "company", float(match.group(1)), match, unit="percent")

    if (re.search(r"\bairport operations?\b", clean, re.I)
            and re.search(r"\b(?:eVTOL|electric vertical takeoff|pre-commercial)\b", clean, re.I)):
        for row in facts:
            if row.get("metric") == "revenue" and row.get("scope") == "company":
                row["metadata"] = {**(row.get("metadata") or {}),
                                   "revenue_attribution": "ANCILLARY"}

    supplied_segments = supplied.get("segments") or []
    if isinstance(supplied_segments, dict):
        supplied_segments = [{"segment_name": key, **(value if isinstance(value, dict) else {})}
                             for key, value in supplied_segments.items()]
    for segment in supplied_segments:
        name = str(segment.get("segment_name") or "").strip()
        if not name or name.casefold() in _COMPANY_NAMES:
            continue
        value = _number(segment.get("segment_growth_yoy") or segment.get("growth_yoy"))
        if value is not None:
            add("revenue_growth", "segment", value, entity=name, unit="percent",
                method="structured_input", explicit_span=str(
                    segment.get("source_span") or f"structured segment field: {name}"
                ))
        revenue = _number(segment.get("segment_revenue") or segment.get("revenue"))
        if revenue is not None:
            add("revenue", "segment", revenue, entity=name, unit="currency",
                method="structured_input", explicit_span=str(
                    segment.get("revenue_source_span") or f"structured segment revenue: {name}"
                ))
        revenue_share = _number(segment.get("revenue_share_pct"))
        if revenue_share is not None:
            add("revenue_share", "segment", revenue_share, entity=name, unit="percent",
                method="structured_input", explicit_span=str(
                    segment.get("revenue_share_source_span") or f"structured segment revenue share: {name}"
                ))

    segment_patterns = (
        re.compile(
            r"\b([A-Z][A-Za-z0-9/&+ -]{1,45}?)\s+segment\s+(?:net\s+)?(?:revenue|sales)"
            r"[^;%\u2022]{0,120}?\b(grew|increased|rose|up|decreased|declined|fell|down)"
            r"\s+(?:by\s+)?(\d+(?:\.\d+)?)%", re.I,
        ),
        re.compile(
            r"\b(?:revenue|sales)\s+in\s+(?:the\s+)?([A-Z][A-Za-z0-9/&+ -]{1,45}?)\s+segment"
            r"[^.;]{0,45}?\b(grew|increased|rose|up|decreased|declined|fell|down)"
            r"\s+(?:by\s+)?(\d+(?:\.\d+)?)%", re.I,
        ),
        re.compile(
            r"\b([A-Z][A-Za-z0-9&/+ -]{1,45}?)\s+(?:net\s+)?(?:revenue|sales)"
            r"[^;%\u2022]{0,120}?\b(grew|increased|rose|up|decreased|declined|fell|down)"
            r"\s+(?:by\s+)?(\d+(?:\.\d+)?)%", re.I,
        ),
    )
    for pattern in segment_patterns:
        for match in pattern.finditer(clean):
            name = _normalize_named_scope(match.group(1))
            if not _valid_named_scope(name) or not _valid_segment_growth_link(match):
                continue
            prefix = clean[max(0, match.start() - 300):match.start()].casefold()
            scope = "end_market" if "end market summary" in prefix else "segment"
            add("revenue_growth", scope,
                _direction(match.group(2), float(match.group(3))), match,
                entity=name, unit="percent")

    # Explicit end-market table extraction. This prevents Datacenter/Edge rows
    # from being inferred as legal reporting segments merely because HTML table
    # separators disappeared during text normalization.
    end_market_block = re.search(
        r"End Market Summary(.{0,2400}?)(?:Business Outlook|Additional details)", clean, re.I,
    )
    if end_market_block:
        for match in re.finditer(
            r"\b([A-Z][A-Za-z&/+ -]{1,35})\$([0-9][0-9,]*(?:\.\d+)?)"
            r"\$([0-9][0-9,]*(?:\.\d+)?)\s*(up|down)\s+(\d+(?:\.\d+)?)%",
            end_market_block.group(1), re.I,
        ):
            name = _normalize_named_scope(match.group(1))
            table_prefix = end_market_block.group(1)[max(0, match.start() - 2):match.start()]
            if name[:1] in {"Q", "Y"} and table_prefix == name[0] + "/":
                name = name[1:].lstrip()
            if name.casefold() in {"total revenue", "revenue"} or not _valid_named_scope(name):
                continue
            add("revenue", "end_market", float(match.group(2).replace(",", "")),
                match, entity=name, unit="million")
            add("revenue_growth", "end_market",
                _direction(match.group(4), float(match.group(5))), match,
                entity=name, unit="percent")
            add("end_market", "end_market", {"name": name, "current_revenue_million":
                float(match.group(2).replace(",", ""))}, match, entity=name,
                confidence="HIGH")

    segment_growth = [row for row in facts
                      if row.get("metric") == "revenue_growth"
                      and row.get("scope") == "segment"]
    facts = [
        row for row in facts
        if not (
            row.get("metric") == "revenue_growth" and row.get("scope") == "company"
            and any(
                segment.get("value") == row.get("value")
                and (
                    str(row.get("source_span") or "") in str(segment.get("source_span") or "")
                    or str(segment.get("source_span") or "") in str(row.get("source_span") or "")
                )
                for segment in segment_growth
            )
        )
    ]

    customer_pattern = re.compile(
        r"\b(?:net\s+)?sales\s+to\s+([A-Z][A-Za-z0-9&/+ -]{1,55}?)\s+customers?"
        r"[^.;]{0,40}?\b(grew|increased|rose|up|decreased|declined|fell|down)"
        r"\s+(?:by\s+)?(\d+(?:\.\d+)?)%", re.I,
    )
    for match in customer_pattern.finditer(clean):
        if not _valid_named_scope(match.group(1)):
            continue
        add("revenue_growth", "customer_group",
            _direction(match.group(2), float(match.group(3))), match,
            entity=" ".join(match.group(1).split()), unit="percent")

    for metric, noun in (("orders_growth", "orders?"), ("backlog_growth", "backlog")):
        block = supplied.get("orders" if metric.startswith("orders") else "backlog") or {}
        value = _number(block.get("growth_yoy") if isinstance(block, dict) else block)
        if value is not None:
            add(metric, "company", value, unit="percent", method="structured_input",
                explicit_span=str((block.get("source_span") if isinstance(block, dict) else None)
                                  or f"structured {metric} field"))
            if isinstance(block, dict):
                stem = "orders" if metric.startswith("orders") else "backlog"
                for detail_key in ("current", "prior", "revenue_ratio"):
                    detail_value = _number(block.get(detail_key))
                    if detail_value is None:
                        continue
                    add(f"{stem}_{detail_key}", "company", detail_value,
                        unit="ratio" if detail_key == "revenue_ratio" else "currency",
                        method="structured_input", explicit_span=str(
                            block.get(f"{detail_key}_source_span")
                            or block.get("source_span") or f"structured {stem} {detail_key} field"
                        ))
        elif match := re.search(
            rf"\b{noun}\b[^.;]{{0,50}}?\b(grew|increased|rose|up|decreased|declined|fell|down)"
            rf"\s+(?:by\s+)?(\d+(?:\.\d+)?)%", clean, re.I,
        ):
            nearby = clean[match.start():match.end() + 100]
            named = re.search(r"\bin\s+([A-Z][A-Za-z0-9&/+ -]{1,55}?)(?=,|;|\.|\s+(?:with|and)\b|$)", nearby)
            entity = _normalize_named_scope(named.group(1)) if named else None
            if not entity:
                # A paragraph headed "Sales for the X segment" commonly
                # contains "total backlog ... up Y%" without repeating X.
                # Keep that disclosure at segment scope rather than promoting
                # it to the entire issuer.
                preceding = clean[max(0, match.start() - 1800):match.start()]
                contexts = list(re.finditer(
                    r"\bSales\s+for\s+the\s+([A-Z][A-Za-z0-9&/+ -]{1,55}?)\s+segment\b",
                    preceding, re.I,
                ))
                if contexts:
                    candidate = _normalize_named_scope(contexts[-1].group(1))
                    entity = candidate if _valid_named_scope(candidate) else None
            if entity and _valid_named_scope(entity):
                add(metric, "segment", _direction(match.group(1), float(match.group(2))),
                    match, entity=entity, unit="percent")
            else:
                add(metric, "company", _direction(match.group(1), float(match.group(2))),
                    match, unit="percent")

    # Preserve backlog economics separately from the headline.  Conversion is
    # materially different from an undated backlog total.
    backlog_delta_match = re.search(
        r"\b(?:total\s+)?backlog\b\s+"
        r"(increased|rose|grew|decreased|declined|fell)\s+by\s+\$"
        r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)\b",
        clean, re.I,
    )
    if backlog_delta_match:
        scale = (1_000_000_000 if backlog_delta_match.group(3).casefold() in
                 {"billion", "bn"} else 1_000_000)
        sign = (-1 if backlog_delta_match.group(1).casefold() in
                {"decreased", "declined", "fell"} else 1)
        add("backlog_change_amount", "company",
            sign * float(backlog_delta_match.group(2).replace(",", "")) * scale,
            backlog_delta_match, unit="currency")
    if not any(row.get("metric") == "backlog_current" for row in facts):
        backlog_match = re.search(
            r"\b(?:total\s+)?backlog\b\s+(?:was|is|of|stood\s+at|totaled|"
            r"amounted\s+to|reached|ended\s+at|increased\s+to|rose\s+to|"
            r"grew\s+to)\s+\$([0-9][0-9,]*(?:\.\d+)?)\s*"
            r"(million|billion|m|bn)\b", clean, re.I,
        )
        if backlog_match:
            scale = 1_000_000_000 if backlog_match.group(2).casefold() in {"billion", "bn"} else 1_000_000
            add("backlog_current", "company",
                float(backlog_match.group(1).replace(",", "")) * scale,
                backlog_match, unit="currency")
    conversion_amount_match = re.search(
        r"(?:expect|expected)[^.;]{0,100}?\$([0-9][0-9,]*(?:\.\d+)?)\s*"
        r"(million|billion|m|bn)[^.;]{0,120}?(?:backlog|revenue)[^.;]{0,100}?"
        r"(?:next|following)\s+(?:twelve|12)\s+months", clean, re.I,
    )
    if conversion_amount_match:
        scale = 1_000_000_000 if conversion_amount_match.group(2).casefold() in {"billion", "bn"} else 1_000_000
        add("backlog_conversion_12m_amount", "company",
            float(conversion_amount_match.group(1).replace(",", "")) * scale,
            conversion_amount_match, unit="currency")
    conversion_pct_match = re.search(
        r"(?:approximately|about)?\s*(\d+(?:\.\d+)?)%\s+of\s+(?:the|our)?\s*backlog"
        r"[^.;]{0,140}?(?:next|following)\s+(?:twelve|12)\s+months", clean, re.I,
    )
    if conversion_pct_match:
        add("backlog_conversion_12m_pct", "company",
            float(conversion_pct_match.group(1)), conversion_pct_match, unit="percent")

    # Acquisition and one-off bridges are facts, not durable organic growth.
    for match in re.finditer(
        r"\$([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)\s+"
        r"(?:of\s+)?(?:sales|revenue)[^.;]{0,100}?(?:from|related to)\s+(?:the\s+)?acquisition",
        clean, re.I,
    ):
        scale = 1_000_000_000 if match.group(2).casefold() in {"billion", "bn"} else 1_000_000
        add("acquisition_revenue_contribution", "company",
            float(match.group(1).replace(",", "")) * scale, match, unit="currency")
    for metric, pattern in (
        ("tariff_refund", r"(?:tariff|customs?)\s+refund[^$]{0,80}?\$([0-9][0-9,]*(?:\.\d+)?)\s*(million|m)"),
        ("restructuring_charge", r"restructuring[^$]{0,80}?\$([0-9][0-9,]*(?:\.\d+)?)\s*(million|m)"),
        ("litigation_charge", r"litigation[^$]{0,80}?\$([0-9][0-9,]*(?:\.\d+)?)\s*(million|m)"),
    ):
        for match in re.finditer(pattern, clean, re.I):
            add(metric, "company", float(match.group(1).replace(",", "")) * 1_000_000,
                match, unit="currency")

    reported_pair = re.search(
        r"\bRevenue was\s*\$([0-9][0-9,]*(?:\.\d+)?)\s*million"
        r"[^.]{0,120}?\bas compared to\s*\$([0-9][0-9,]*(?:\.\d+)?)\s*million",
        clean, re.I,
    )
    settlement_pair = re.search(
        r"\bExcluding\s*\$([0-9][0-9,]*(?:\.\d+)?)\s*million\s+and\s*"
        r"\$([0-9][0-9,]*(?:\.\d+)?)\s*million\s+of\s+non-recurring\s+revenue"
        r"[^.]{0,100}?patent\s+litigation\s+settlements",
        clean, re.I,
    )
    if reported_pair and settlement_pair:
        reported_current, reported_prior = (float(reported_pair.group(i).replace(",", ""))
                                            for i in (1, 2))
        one_off_current, one_off_prior = (float(settlement_pair.group(i).replace(",", ""))
                                          for i in (1, 2))
        normalized_current = reported_current - one_off_current
        normalized_prior = reported_prior - one_off_prior
        if normalized_current > 0 and normalized_prior > 0:
            bridge = {
                "reported_current_usd": reported_current * 1_000_000,
                "reported_prior_usd": reported_prior * 1_000_000,
                "one_off_current_usd": one_off_current * 1_000_000,
                "one_off_prior_usd": one_off_prior * 1_000_000,
                "normalized_current_usd": normalized_current * 1_000_000,
                "normalized_prior_usd": normalized_prior * 1_000_000,
                "comparison_basis": "YOY", "source_field": "patent_settlement_revenue_bridge",
                "normalization": "REPORTED_REVENUE_MINUS_PATENT_SETTLEMENT",
            }
            add("normalized_revenue_growth", "company",
                round((normalized_current / normalized_prior - 1) * 100, 2),
                settlement_pair, unit="percent", metadata=bridge)
            add("one_off_revenue_current", "company", one_off_current * 1_000_000,
                settlement_pair, unit="currency", metadata=bridge)
            add("one_off_revenue_prior", "company", one_off_prior * 1_000_000,
                settlement_pair, unit="currency", metadata=bridge)

    for match in re.finditer(
        r"([A-Z][A-Za-z0-9&/+ -]{2,60}?)\s+(?:represented|accounted for|comprised)\s+"
        r"(?:approximately\s+)?(\d+(?:\.\d+)?)%\s+of\s+(?:total\s+)?(?:sales|revenue)",
        clean, re.I,
    ):
        name = _normalize_named_scope(match.group(1))
        if _valid_named_scope(name):
            add("revenue_share", "end_market", float(match.group(2)), match,
                entity=name, unit="percent")

    # Some industrial issuers disclose demand inside a named segment paragraph:
    # "Sales for the X segment ... orders up Y%; backlog up Z%."  Retain the
    # segment scope instead of silently promoting it to company-wide demand.
    segment_headings = list(re.finditer(
        r"\bSales\s+for\s+the\s+([A-Z][A-Za-z0-9&/+ -]{1,55}?)\s+segment\b", clean, re.I,
    ))
    for index, block in enumerate(segment_headings):
        entity = _normalize_named_scope(block.group(1))
        if not _valid_named_scope(entity):
            continue
        next_start = (segment_headings[index + 1].start()
                      if index + 1 < len(segment_headings)
                      else min(len(clean), block.end() + 1800))
        body = clean[block.end():next_start]
        for metric, pattern in (
            ("orders_growth", r"\borders?\b[^.]{0,160}?\b(up|grew|increased|rose|down|declined|fell)\s+(?:by\s+)?(\d+(?:\.\d+)?)%"),
            ("backlog_growth", r"\b(?:total\s+)?backlog\b[^.]{0,180}?\b(up|grew|increased|rose|down|declined|fell)\s+(?:by\s+)?(\d+(?:\.\d+)?)%"),
        ):
            demand_match = re.search(pattern, body, re.I)
            if demand_match and not any(
                row.get("metric") == metric and row.get("scope") == "segment"
                and row.get("entity") == entity
                and row.get("value") == _direction(demand_match.group(1), float(demand_match.group(2)))
                for row in facts
            ):
                start = block.end() + demand_match.start()
                end = block.end() + demand_match.end()
                span = clean[max(block.start(), start - 180):min(len(clean), end + 80)]
                add(metric, "segment", _direction(demand_match.group(1), float(demand_match.group(2))),
                    entity=entity, unit="percent", explicit_span=span)

    order_value_match = re.search(
        r"\border intake\s+(?:was|of)?\s*(?:EUR|USD|\$|€)\s*"
        r"(\d+(?:\.\d+)?)\s*(billion|million|bn|m)\b", clean, re.I,
    )
    if order_value_match and not any(row["metric"] == "orders_current" for row in facts):
        scale = 1_000_000_000 if order_value_match.group(2).casefold() in {"billion", "bn"} else 1_000_000
        add("orders_current", "company", float(order_value_match.group(1)) * scale,
            order_value_match, unit="currency")
    conversion_match = re.search(
        r"(?:expect|expected)\s+(?:around\s+)?(half|\d+(?:\.\d+)?%)\s+of (?:these|the) orders"
        r"\s+to convert to revenue[^.;]{0,80}?(?:twelve|12) months", clean, re.I,
    )
    if conversion_match:
        conversion = 50.0 if conversion_match.group(1).casefold() == "half" \
            else float(conversion_match.group(1).replace("%", ""))
        add("orders_conversion_12m_pct", "company", conversion,
            conversion_match, unit="percent")
    if match := re.search(r"\bsecured long-term orders\b", clean, re.I):
        add("long_term_orders", "company", True, match, confidence="HIGH")

    fcf_match = re.search(
        r"free cash flow was\s+(negative\s+)?\$?(\d+(?:\.\d+)?)\s*million"
        r"[^.;]{0,120}?compared to\s+\$?(\d+(?:\.\d+)?)\s*million", clean, re.I,
    )
    if fcf_match and not any(row["metric"] == "free_cash_flow" for row in facts):
        current_fcf = float(fcf_match.group(2)) * (-1 if fcf_match.group(1) else 1)
        add("free_cash_flow", "company", current_fcf, fcf_match, unit="million")
        add("free_cash_flow_prior", "company", float(fcf_match.group(3)), fcf_match,
            unit="million")

    book_to_bill = _number(supplied.get("book_to_bill"))
    if book_to_bill is not None:
        supplied_scope = str(supplied.get("book_to_bill_scope") or "").lower()
        scope = supplied_scope if supplied_scope in {"company", "segment"} else "unknown"
        entity = str(supplied.get("book_to_bill_entity") or "").strip() or None
        if scope == "segment" and not entity:
            scope = "unknown"
        source_span = str(supplied.get("book_to_bill_source_span") or "")
        value_in_span = any(
            abs(float(token) - book_to_bill) < 0.0001
            for token in re.findall(r"(?<!\d)\d+(?:\.\d+)?(?!\d)", source_span)
        )
        scope_verified = value_in_span and bool(re.search(r"book[- ]to[- ]bill", source_span, re.I)) and (
            scope == "company" and bool(re.search(
                r"\b(?:company[- ]wide|consolidated|group[- ]wide|total company)\b",
                source_span, re.I,
            ))
            or scope == "segment" and bool(entity and entity.casefold() in source_span.casefold())
        )
        add("book_to_bill", scope, book_to_bill, entity=entity, unit="ratio",
            method="structured_input", explicit_span=str(
                supplied.get("book_to_bill_source_span") or "structured book-to-bill field"
            ), metadata={
                "period_kind": supplied.get("book_to_bill_period_kind"),
                "comparison_basis": supplied.get("book_to_bill_basis"),
                "scope_verified": scope_verified,
            })
    elif match := re.search(r"book[- ]to[- ]bill(?: ratio)?\s+(?:was|of|at)?\s*(\d+(?:\.\d+)?)", clean, re.I):
        context = clean[max(0, match.start() - 180):min(len(clean), match.end() + 100)]
        basis = "TTM" if re.search(
            r"\b(?:ttm|trailing twelve|rolling twelve|last four quarters)\b",
            context, re.I,
        ) else "QUARTERLY" if re.search(
            r"\bquarterly\s+book[- ]to[- ]bill\b", context, re.I,
        ) else None
        add("book_to_bill", "unknown", float(match.group(1)), unit="ratio",
            explicit_span=context, metadata={"comparison_basis": basis})

    margin = supplied.get("margin") or supplied.get("margins") or {}
    current_margin = _number(margin.get("current_pct") if isinstance(margin, dict) else None)
    previous_margin = _number(margin.get("previous_pct") if isinstance(margin, dict) else None)
    if current_margin is not None:
        add("margin", "company", {"current_pct": current_margin, "previous_pct": previous_margin},
            method="structured_input", explicit_span=str(
                margin.get("source_span") or "structured margin field"
            ), confidence="HIGH")
    elif match := re.search(
        r"\b(gross|operating|segment) margin[^.;]{0,35}?from\s+(\d+(?:\.\d+)?)%"
        r"[^.;]{0,25}?to\s+(\d+(?:\.\d+)?)%", clean, re.I,
    ):
        add("margin", "company", {"type": match.group(1).lower(),
                                    "previous_pct": float(match.group(2)),
                                    "current_pct": float(match.group(3))}, match)
    else:
        for match in re.finditer(
            r"\b(Gross|Operating) Margin\s*(\d+(?:\.\d+)?)%\s*"
            r"(\d+(?:\.\d+)?)%\s*(up|down)\s*(\d+(?:\.\d+)?)\s*ppt",
            clean, re.I,
        ):
            metric = "gross_margin" if match.group(1).casefold() == "gross" \
                else "operating_margin"
            add(metric, "company", {
                "previous_pct": float(match.group(3)),
                "current_pct": float(match.group(2)),
                "change_pp": _direction(match.group(4), float(match.group(5))),
            }, match)
    if not any(row["metric"] == "gross_margin" for row in facts):
        for match in re.finditer(
            r"\b(?:GAAP\s+|non[- ]GAAP\s+)?(?:subscription\s+)?gross\s+margin"
            r"\s*(?:was|of|is)?\s*(\d+(?:\.\d+)?)%", clean, re.I,
        ):
            add("gross_margin", "company", float(match.group(1)), match, unit="percent")

    fcf = supplied.get("fcf") or {}
    fcf_value = _number(fcf.get("value") if isinstance(fcf, dict) else fcf)
    if fcf_value is not None:
        basis = str(fcf.get("basis") or fcf.get("definition") or "").upper() \
            if isinstance(fcf, dict) else ""
        metric = "adjusted_free_cash_flow" if "ADJUSTED" in basis else "free_cash_flow"
        add(metric, "company", fcf_value, unit="currency",
            method="structured_input", explicit_span=str(
                (fcf.get("source_span") if isinstance(fcf, dict) else None)
                or "structured free cash flow field"
            ), metadata={"definition": basis or "UNSPECIFIED"})
    elif match := re.search(
        r"(?<!adjusted )(?<!non-GAAP )\bFree cash flow\s*\$?([0-9][0-9,]*(?:\.\d+)?)\s+"
        r"\$?([0-9][0-9,]*(?:\.\d+)?)", clean, re.I,
    ):
        add("free_cash_flow", "company", float(match.group(1).replace(",", "")),
            match, unit="million")
        add("free_cash_flow_prior", "company", float(match.group(2).replace(",", "")),
            match, unit="million")
    elif match := re.search(
        r"(?<!adjusted )(?<!non-GAAP )\bfree\s+cash\s+flow\s+was\s+(?:negative\s+)?\$?"
        r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)\b", clean, re.I,
    ):
        amount = float(match.group(1).replace(",", "")) * currency_scale[match.group(2).casefold()]
        if "negative" in match.group(0).casefold():
            amount = -amount
        add("free_cash_flow", "company", amount, match, unit="currency")
    if match := re.search(
        r"\badjusted\s+free\s+cash\s+flow\s+was\s+(?:negative\s+)?\$?"
        r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)\b", clean, re.I,
    ):
        amount = float(match.group(1).replace(",", "")) * currency_scale[match.group(2).casefold()]
        if "negative" in match.group(0).casefold():
            amount = -amount
        add("adjusted_free_cash_flow", "company", amount, match, unit="currency",
            metadata={"definition": "COMPANY_ADJUSTED_NON_GAAP"})

    for match in re.finditer(
        r"\bcash(?:,?\s*(?:and\s+)?cash\s*equivalents)?"
        r"(?:\s+and\s+short[- ]term\s+investments)?"
        r"\s+(?:were|was|of|totaled|totalled)\s*\$?([0-9][0-9,]*(?:\.\d+)?)"
        r"\s*(million|billion|m|bn)\b", clean, re.I,
    ):
        # ``paid cash of $X to acquire businesses`` is investing cash flow,
        # not a cash balance.  The narrow balance-sheet parser must not turn
        # it into a positive liquidity fact just because HTML table structure
        # was flattened.
        prefix = clean[max(0, match.start() - 70):match.start()].casefold()
        if re.search(r"\b(?:paid|payment|payments|acquir(?:e|ed|ing)|purchase[ds]?)\s+$", prefix):
            continue
        amount = float(match.group(1).replace(",", "")) * currency_scale[match.group(2).casefold()]
        add("cash", "company", amount, match, unit="currency")

    # Cyclical-company operating context. Exact statement/table labels keep
    # numeric precision high; ambiguous prose remains a data gap.
    if match := re.search(
        r"\bInventor(?:y|ies)\s*\$?([0-9][0-9,]*(?:\.\d+)?)\s+\$?"
        r"([0-9][0-9,]*(?:\.\d+)?)\b", clean, re.I,
    ):
        add("inventory", "company", {
            "current_million": float(match.group(1).replace(",", "")),
            "prior_million": float(match.group(2).replace(",", "")),
        }, match, unit="million")
    if match := re.search(
        r"\bPurchases of property, plant and equipment(?:, net)?"
        r"((?:\s*\(?\$?[0-9][0-9,]*(?:\.\d+)?\)?){2,6})", clean, re.I,
    ):
        reported = []
        for token in re.findall(r"\(?\$?([0-9][0-9,]*(?:\.\d+)?)\)?", match.group(1)):
            reported.append(float(token.replace(",", "")))
        if reported:
            add("capital_expenditures", "company", {
                "reported_values_million": reported,
            }, match, unit="million")
    for match in re.finditer(
        r"\b(?:average selling prices?|NAND pricing|flash pricing)\b"
        r"[^.;]{0,90}?\b(increased|rose|improved|decreased|declined|fell)"
        r"\s+(?:by\s+)?(\d+(?:\.\d+)?)%", clean, re.I,
    ):
        add("pricing", "company", {
            "change_pct": _direction(match.group(1), float(match.group(2))),
        }, match, unit="percent")
    if match := re.search(
        r"\b(supply constrained|capacity constrained|supply exceeds demand|"
        r"demand exceeds supply|tight supply|oversuppl(?:y|ied))\b", clean, re.I,
    ):
        add("supply_demand", "company", match.group(1).casefold(), match,
            confidence="MEDIUM")

    guidance = supplied.get("guidance") or document.get("guidance")
    split_match = re.search(
        r"\bOn\s+([A-Z][a-z]+\s+\d{1,2},\s+20\d{2})\b"
        r"[^.]{0,120}?\b(\d+)-for-(\d+)\s+stock split\b", clean, re.I,
    )
    if split_match:
        try:
            legal_date = datetime.strptime(split_match.group(1), "%B %d, %Y").date()
            denominator = int(split_match.group(3))
            if denominator > 0:
                add("stock_split", "company", {
                    "legal_effective_date": legal_date.isoformat(),
                    "factor": int(split_match.group(2)) / denominator,
                }, split_match, confidence="HIGH")
        except ValueError:
            pass
    results_table = re.search(
        r"\b(Q[1-4]\s+20\d{2})\s*\(#\)\s*\([^)]*Y/Y\)\s*(.{0,850})",
        clean, re.I,
    )
    if results_table:
        report_period = results_table.group(1).upper().replace(" ", "_")
        table_text = results_table.group(2)
        for metric, label in (
            ("room_nights_growth", "Room Nights"),
            ("gross_bookings_growth", "Gross Bookings"),
            ("adjusted_eps_growth", "Adjusted EPS"),
            ("adjusted_ebitda_growth", "Adjusted EBITDA"),
            ("free_cash_flow_growth", "Free Cash Flow"),
        ):
            value_match = re.search(
                rf"\b{label}\s+\$?[0-9][0-9.,]*[KMB]?\s+([+-]?\d+(?:\.\d+)?)%",
                table_text, re.I,
            )
            if value_match:
                add(metric, "company", float(value_match.group(1)),
                    unit="percent", metadata={"comparison_basis": "YOY",
                                              "fiscal_period": report_period},
                    explicit_span=value_match.group(0))
    if guidance:
        add("guidance", "company", guidance, confidence="HIGH",
            method="structured_input", explicit_span=str(
                guidance.get("source_span") if isinstance(guidance, dict) else "structured guidance field"
            ))
    elif match := re.search(
        r"\b((?:first|second|third|fourth)\s+quarter(?:\s+fiscal\s+year)?\s+20\d{2})\s+"
        r"revenue\s+guidance\s+of\s+(?:approximately\s+)?\$?"
        r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)\b",
        clean, re.I,
    ):
        scale = currency_scale[match.group(3).casefold()]
        nearby = clean[match.start():match.end() + 500]
        margin_match = re.search(
            r"(?:non-GAAP\s+)?operating\s+income\s+guidance\s+of\s+"
            r"(?:approximately\s+)?(\d+(?:\.\d+)?)\s*(?:%|percent)",
            nearby, re.I,
        )
        value = {
            "status": "ISSUED",
            "period": re.sub(r"\s+", "_", match.group(1).upper()),
            "metric": "revenue",
            "revenue_value": float(match.group(2).replace(",", "")) * scale,
        }
        if margin_match:
            value["non_gaap_operating_income_margin_pct"] = float(margin_match.group(1))
        add("guidance", "company", value, match, confidence="HIGH",
            explicit_span=nearby[:500])
    elif match := re.search(
        r"\bfor the ((?:first|second|third|fourth)\s+quarter\s+of\s+20\d{2})"
        r"[^.;]{0,100}?\b(?:expect|anticipate)\s+revenue\s+to\s+"
        r"(?:increase\s+to\s+)?(?:approximately\s+)?\$?"
        r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion)\b",
        clean, re.I,
    ):
        add("guidance", "company", {
            "status": "ISSUED", "period": re.sub(r"\s+", "_", match.group(1).upper()),
            "metric": "revenue", "revenue_value":
                float(match.group(2).replace(",", "")) * currency_scale[match.group(3).casefold()],
        }, match, confidence="HIGH", metadata={"guidance_type": "COMPANY_OUTLOOK",
                                                "forecast_not_actual": True})
    elif match := re.search(
        r"\b(?:guidance|outlook)\b[\s\S]{0,1800}?"
        r"\b(Q[1-4]\s+20\d{2})\b[\s\S]{0,700}?"
        r"\bRevenue Growth\b(?:\s*\(\d+\))?\s*"
        r"([+-]?\d+(?:\.\d+)?)\s*%\s*(?:to|[-\u2013])\s*"
        r"([+-]?\d+(?:\.\d+)?)\s*%",
        clean, re.I,
    ):
        add("guidance", "company", {
            "status": "ISSUED", "period": match.group(1).upper().replace(" ", "_"),
            "metric": "revenue_growth", "growth_low_pct": float(match.group(2)),
            "growth_high_pct": float(match.group(3)),
        }, match, confidence="HIGH", explicit_span=match.group(0)[-180:])
    elif match := re.search(
        r"Adjusted EBITDA of\s+\$?(\d+(?:\.\d+)?)\s*million\s+to\s+\$?"
        r"(\d+(?:\.\d+)?)\s*million.{0,900}?prior[^.]{0,100}?Adjusted EBITDA guidance of\s+\$?"
        r"(\d+(?:\.\d+)?)\s*million\s+to\s+\$?(\d+(?:\.\d+)?)\s*million",
        clean, re.I,
    ):
        new_mid = (float(match.group(1)) + float(match.group(2))) / 2.0
        old_mid = (float(match.group(3)) + float(match.group(4))) / 2.0
        add("guidance", "company", {
            "status": "CUT" if new_mid < old_mid else "RAISED",
            "metric": "adjusted_ebitda", "old_midpoint": old_mid,
            "new_midpoint": new_mid,
        }, match, confidence="HIGH")
    elif match := re.search(
        r"\b(?:guidance|outlook)\b[^.]{0,700}?\b(?:total\s+)?revenue\s*"
        r"(?:of|is|between|to)?\s*\$?([0-9][0-9,]*(?:\.\d+)?)\s*"
        r"(million|billion|m|bn)\s*(?:to|[-–])\s*\$?"
        r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)\b", clean, re.I,
    ):
        low = float(match.group(1).replace(",", "")) * currency_scale[match.group(2).casefold()]
        high = float(match.group(3).replace(",", "")) * currency_scale[match.group(4).casefold()]
        add("guidance", "company", {
            "status": "ISSUED", "period": "next_reported_period",
            "revenue_low": low, "revenue_high": high,
        }, match, confidence="HIGH")
    elif match := re.search(
        r"Business Outlook[^.]{0,500}?Revenue\$?([0-9][0-9,]*(?:\.\d+)?)\s*[-–]\s*\$?"
        r"([0-9][0-9,]*(?:\.\d+)?)[^%]{0,120}?Gross Margin"
        r"\s*(\d+(?:\.\d+)?)%\s*[-–]\s*(\d+(?:\.\d+)?)%",
        clean, re.I,
    ):
        add("guidance", "company", {
            "status": "ISSUED", "period": "next_quarter",
            "revenue_low_million": float(match.group(1).replace(",", "")),
            "revenue_high_million": float(match.group(2).replace(",", "")),
            "gross_margin_low_pct": float(match.group(3)),
            "gross_margin_high_pct": float(match.group(4)),
        }, match, confidence="HIGH")
    elif match := re.search(
        r"\b(?:financial\s+)?(?:guidance|outlook)\b[\s\S]{0,1800}?"
        # A flattened first table cell can run into the ``Total`` label
        # (``millionTotal revenue``), so do not require a word boundary here.
        r"total\s+revenue\s*\$?([0-9][0-9,]*(?:\.\d+)?)\s*(?:to|[-–])\s*\$?"
        r"([0-9][0-9,]*(?:\.\d+)?)\s*(million|billion|m|bn)\b", clean, re.I,
    ):
        # Flattened tables often put the unit only after the high end of the
        # range.  Apply that explicitly disclosed scale to both values.
        scale = currency_scale[match.group(3).casefold()]
        add("guidance", "company", {
            "status": "ISSUED", "period": "next_reported_period",
            "revenue_low": float(match.group(1).replace(",", "")) * scale,
            "revenue_high": float(match.group(2).replace(",", "")) * scale,
        }, match, confidence="HIGH")
    elif match := re.search(
        r"(?:guidance\s+for\s+)?(?:the\s+)?(?:full\s+year\s+\d{4}[^.]{0,240}?)?"
        r"organic\s+growth\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*%?\s*(?:to|[-\u2013])\s*"
        r"(\d+(?:\.\d+)?)%",
        clean, re.I,
    ):
        raised = bool(re.search(r"\b(?:raises?|raised)\s+(?:organic\s+growth\s+)?guidance\b", clean, re.I))
        add("guidance", "company", {
            "status": "RAISED" if raised else "ISSUED", "period": "full_year",
            "metric": "organic_growth", "organic_growth_low_pct": float(match.group(1)),
            "organic_growth_high_pct": float(match.group(2)),
        }, match, confidence="HIGH")

    agreement_match = re.search(
        r"signed\s+(\w+)\s+additional agreements?[^.;]{0,160}?"
        r"including\s+(\w+)\s+[^.;]{0,80}?new customers?",
        clean, re.I,
    )
    if agreement_match:
        words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                 "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
        count = words.get(agreement_match.group(1).casefold())
        customers = words.get(agreement_match.group(2).casefold())
        add("contract", "company", {
            "agreements_signed": count, "new_customers": customers,
            "economics_disclosed": False,
        }, agreement_match, confidence="MEDIUM")
        add("customer_mix", "customer_group", {
            "new_customers": customers, "agreement_count": count,
        }, agreement_match, confidence="MEDIUM")

    impairment_match = re.search(
        r"\$?(\d+(?:\.\d+)?)\s*million[^.;]{0,80}?"
        r"(?:write[- ]down|impairment)[^.;]{0,40}?(?:goodwill|assets?)", clean, re.I,
    )
    if impairment_match:
        add("impairment", "company", float(impairment_match.group(1)),
            impairment_match, unit="million")

    perimeter_match = re.search(
        r"(?:signed (?:a )?definitive agreement to|plans? to|completed (?:the )?)\s*"
        r"(divest|sell|dispose of|spin[- ]off)[^.;]{0,140}", clean, re.I,
    )
    if perimeter_match:
        add("business_perimeter_change", "company", {
            "type": "DIVESTITURE", "status": "ANNOUNCED",
        }, perimeter_match, confidence="HIGH")

    if match := re.search(r"(?:impacted|pressured|reduced)\s+(?:our\s+)?margins", clean, re.I):
        add("margin_deterioration", "company", True, match, confidence="MEDIUM")

    acquisition_match = re.search(
        r"\b(acquisition|integration) of\s+([A-Z][A-Za-z0-9&+ .-]{2,60})", clean,
    )
    if acquisition_match and not supplied.get("acquisition"):
        target = " ".join(acquisition_match.group(2).split())
        target = re.split(
            r"\.\s|\s+(?:using|which|was|is|in\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec))\b",
            target, maxsplit=1, flags=re.I,
        )[0].strip(" .,-")
        add("acquisition", "company", {
            "status": ("INTEGRATION" if acquisition_match.group(1).casefold() == "integration"
                       else "ACQUISITION_DISCLOSED"),
            "target": target,
        }, acquisition_match, confidence="MEDIUM")

    capacity_terms = [term for term in (
        "capacity constrained", "supply constrained", "sold out", "booked through",
        "capacity reservation", "customer prepayment", "long lead time",
        "expanding capacity", "capacity expansion", "plant expansion",
        "supply is the main constraint",
    ) if term in clean.casefold()]
    if capacity_terms and not supplied.get("supporting_language"):
        first = next((re.search(re.escape(term), clean, re.I) for term in capacity_terms), None)
        add("supporting_language", "company", capacity_terms,
            confidence="MEDIUM", method="deterministic_text",
            explicit_span=_span(first) if first else capacity_terms[0])

    for metric, source_key, scope in (
        ("customer_mix", "customer_mix", "customer_group"),
        ("end_market", "emerging_end_markets", "end_market"),
        ("capacity", "capacity", "company"),
    ):
        value = supplied.get(source_key) or document.get(source_key)
        if value:
            add(metric, scope, value, confidence="MEDIUM", method="structured_input",
                explicit_span=str((value.get("source_span") if isinstance(value, dict) else None)
                                  or f"structured {metric} field"))

    for metric, source_key in (
        ("legacy_end_markets", "legacy_end_markets"),
        ("incremental_growth_driver", "incremental_growth_driver"),
        ("strategic_investment", "strategic_investment"),
        ("transformation", "transformation"),
        ("acquisition", "acquisition"),
        ("contract", "contract"),
        ("event_type", "event_type"),
        ("supporting_language", "supporting_language"),
    ):
        value = supplied.get(source_key) if supplied.get(source_key) is not None else document.get(source_key)
        if value:
            add(metric, "company", value, confidence="HIGH" if metric == "event_type" else "MEDIUM",
                method="structured_input", explicit_span=str(
                    (value.get("source_span") if isinstance(value, dict) else None)
                    or f"structured {metric} field"
                ))

    present = {fact["metric"] for fact in facts if fact["field_state"] == "AVAILABLE"}
    state_map = {
        "company_revenue_growth": "revenue_growth" if any(
            fact["metric"] == "revenue_growth" and fact["scope"] == "company" for fact in facts
        ) else None,
        "segment_revenue_growth": "revenue_growth" if any(
            fact["metric"] == "revenue_growth" and fact["scope"] == "segment" for fact in facts
        ) else None,
        **{key: key for key in (
            "orders_growth", "backlog_growth", "book_to_bill", "margin",
            "free_cash_flow", "guidance", "customer_mix", "end_market", "capacity",
            "inventory", "capital_expenditures", "pricing", "supply_demand"
        )},
    }
    if any(fact["metric"] in {"gross_margin", "operating_margin"}
           and fact["field_state"] == "AVAILABLE" for fact in facts):
        state_map["margin"] = "gross_margin" if "gross_margin" in present else "operating_margin"
    provider_state = str(document.get("provider_status") or "").upper()
    missing_state = "PROVIDER_UNAVAILABLE" if provider_state in {
        "PROVIDER_UNAVAILABLE", "DEGRADED", "ERROR"
    } else "NOT_DISCLOSED"
    # Absence is meaningful for a primary business document or an explicit
    # provider outage. Ordinary news articles are not expected to disclose a
    # complete financial metric set, so persisting eleven NOT_DISCLOSED rows
    # for every headline would turn source scope into false company evidence.
    emit_missing = include_missing_states
    if emit_missing is None:
        emit_missing = source_type in {"sec_filing", "company_release"} or (
            missing_state == "PROVIDER_UNAVAILABLE"
        )
    if emit_missing:
        for field in _IMPORTANT:
            mapped = state_map.get(field)
            available = mapped in present if mapped else False
            if available:
                continue
            facts.append(make_evidence(
                ticker=ticker, metric=field, scope="unknown", value=None,
                field_state=missing_state, source_type=source_type,
                source_document=source_document, source_timestamp=source_timestamp,
                period=period, confidence="LOW", extraction_method="field_state",
                issuer_id=document.get("issuer_id"), now=current,
            ))
    unique = {row["evidence_id"]: row for row in facts}
    facts = list(unique.values())
    present = {fact["metric"] for fact in facts if fact["field_state"] == "AVAILABLE"}
    return {"evidence": facts, "status": "AVAILABLE" if present else missing_state,
            "available_metrics": sorted(present)}


def metrics_from_evidence(evidence: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Build compatibility metrics only after evidence has been validated."""
    rows = [row for row in evidence if row.get("field_state") == "AVAILABLE"]
    metrics: dict[str, Any] = {"segments": []}
    company_growth = next((row.get("value") for row in rows
                           if row.get("metric") == "revenue_growth"
                           and row.get("scope") == "company"), None)
    if company_growth is not None:
        metrics["group_revenue_growth_yoy"] = company_growth
    company_revenue = next((row.get("value") for row in rows
                            if row.get("metric") == "revenue"
                            and row.get("scope") == "company"), None)
    if company_revenue is not None:
        metrics["group_revenue"] = company_revenue
    segment_by_name: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("scope") != "segment" or not row.get("entity"):
            continue
        segment = segment_by_name.setdefault(str(row["entity"]), {"segment_name": row["entity"]})
        if row.get("metric") == "revenue_growth":
            segment["segment_growth_yoy"] = row.get("value")
        elif row.get("metric") == "revenue":
            segment["segment_revenue"] = row.get("value")
        elif row.get("metric") == "revenue_share":
            segment["revenue_share_pct"] = row.get("value")
    metrics["segments"] = list(segment_by_name.values())
    end_market_by_name: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("scope") != "end_market" or not row.get("entity"):
            continue
        market = end_market_by_name.setdefault(str(row["entity"]), {"name": row["entity"]})
        if row.get("metric") == "revenue_growth":
            market["growth_pct"] = row.get("value")
        elif row.get("metric") == "revenue":
            market["revenue"] = row.get("value")
    if end_market_by_name:
        markets = list(end_market_by_name.values())
        positive = [row for row in markets if _number(row.get("growth_pct")) is not None
                    and float(row["growth_pct"]) > 0]
        negative = [row for row in markets if _number(row.get("growth_pct")) is not None
                    and float(row["growth_pct"]) < 0]
        metrics["emerging_end_markets"] = positive
        if negative:
            metrics["legacy_end_markets"] = negative
        if positive:
            leader = max(positive, key=lambda row: float(row.get("growth_pct") or 0))
            metrics["incremental_growth_driver"] = leader.get("name")
            metrics["customer_mix"] = {
                "emerging_growth_pct": leader.get("growth_pct"),
                "customer_group": leader.get("name"),
            }
    elif row := next((item for item in rows if item.get("metric") == "end_market"), None):
        metrics["emerging_end_markets"] = row.get("value")
    mapping = {
        "orders_growth": ("orders", "growth_yoy"),
        "backlog_growth": ("backlog", "growth_yoy"),
        "book_to_bill": ("book_to_bill", None),
        "margin": ("margin", None),
        "free_cash_flow": ("fcf", "value"),
        "guidance": ("guidance", None),
        "customer_mix": ("customer_mix", None),
        "capacity": ("capacity", None),
        "inventory": ("inventory", None),
        "capital_expenditures": ("capital_expenditures", None),
        "pricing": ("pricing", None),
        "supply_demand": ("supply_demand", None),
        "legacy_end_markets": ("legacy_end_markets", None),
        "incremental_growth_driver": ("incremental_growth_driver", None),
        "strategic_investment": ("strategic_investment", None),
        "transformation": ("transformation", None),
        "acquisition": ("acquisition", None),
        "contract": ("contract", None),
        "event_type": ("event_type", None),
        "supporting_language": ("supporting_language", None),
        "impairment": ("impairment", None),
        "business_perimeter_change": ("business_perimeter_change", None),
        "margin_deterioration": ("margin_deterioration", None),
        "long_term_orders": ("long_term_orders", None),
    }
    for metric, (target, nested) in mapping.items():
        row = next((item for item in rows if item.get("metric") == metric
                    and (metric not in {"orders_growth", "backlog_growth"}
                         or item.get("scope") == "company")
                    and (metric != "book_to_bill" or (
                        item.get("scope") == "company"
                        and (item.get("metadata") or {}).get("scope_verified") is True
                    ))), None)
        if not row:
            continue
        if target in metrics and metric == "customer_mix":
            continue
        metrics[target] = {nested: row.get("value")} if nested else row.get("value")
    demand_segments = []
    for row in rows:
        if row.get("scope") != "segment" or row.get("metric") not in {
            "orders_growth", "backlog_growth"
        } or not row.get("entity"):
            continue
        demand_segments.append({
            "segment_name": row.get("entity"),
            "metric": row.get("metric"),
            "growth_yoy": row.get("value"),
        })
    if demand_segments:
        metrics["demand_segments"] = demand_segments
    if "margin" not in metrics:
        row = next((item for item in rows if item.get("metric") in {
            "gross_margin", "operating_margin"
        }), None)
        if row:
            metrics["margin"] = row.get("value")
    for stem in ("orders", "backlog"):
        block = metrics.setdefault(stem, {}) if any(
            row.get("metric", "").startswith(f"{stem}_") for row in rows
        ) else metrics.get(stem)
        if not isinstance(block, dict):
            continue
        for detail_key in ("current", "prior", "revenue_ratio"):
            row = next((item for item in rows
                        if item.get("metric") == f"{stem}_{detail_key}"), None)
            if row:
                block[detail_key] = row.get("value")
        if stem == "orders":
            conversion = next((item for item in rows
                               if item.get("metric") == "orders_conversion_12m_pct"), None)
            if conversion:
                block["conversion_12m_pct"] = conversion.get("value")
            long_term = next((item for item in rows
                              if item.get("metric") == "long_term_orders"), None)
            if long_term:
                block["long_term_orders"] = bool(long_term.get("value"))
    prior_fcf = next((item for item in rows
                      if item.get("metric") == "free_cash_flow_prior"), None)
    if prior_fcf and isinstance(metrics.get("fcf"), dict):
        metrics["fcf"]["previous"] = prior_fcf.get("value")
    customer_rows = [item for item in rows
                     if item.get("metric") == "revenue_growth"
                     and item.get("scope") == "customer_group"]
    if customer_rows:
        strongest = max(customer_rows, key=lambda item: abs(float(item.get("value") or 0)))
        metrics["customer_mix"] = {
            "emerging_growth_pct": strongest.get("value"),
            "customer_group": strongest.get("entity"),
        }
    metrics["evidence_ids"] = [row["evidence_id"] for row in rows]
    return metrics


def field_states(evidence: Iterable[dict[str, Any]]) -> dict[str, str]:
    states: dict[str, str] = {}
    priority = {"AVAILABLE": 5, "NOT_DISCLOSED": 4, "NOT_APPLICABLE": 3,
                "EXTRACTION_FAILED": 2, "PROVIDER_UNAVAILABLE": 1}
    for row in evidence:
        metric = str(row.get("metric") or "")
        state = str(row.get("field_state") or "EXTRACTION_FAILED")
        if not metric:
            continue
        if priority.get(state, 0) >= priority.get(states.get(metric, ""), 0):
            states[metric] = state
    return states
