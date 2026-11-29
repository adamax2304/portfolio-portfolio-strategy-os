"""CORE-only primary-filing reconciliation; never rewrites shared snapshots."""
from __future__ import annotations

import hashlib
import math
import re
import calendar
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests
from lxml import html

PRIMARY_FILINGS = {
    "PWR": {
        "url": "https://www.sec.gov/Archives/edgar/data/1050915/000119312526324855/d56853dex991.htm",
        "issuer": "Quanta Services", "period_end": "2026-06-30",
        "published_at": "2026-07-30", "currency": "USD",
    },
    "WMB": {
        "url": "https://www.sec.gov/Archives/edgar/data/107263/000010726326000026/wmb-20260630.htm",
        "issuer": "The Williams Companies", "period_end": "2026-06-30",
        "published_at": "2026-08-03", "currency": "USD",
    },
    "AVGO": {
        "url": "https://www.sec.gov/Archives/edgar/data/1730168/000173016826000080/avgo-20260802.htm",
        "issuer": "BROADCOM", "period_end": "2026-08-02",
        "published_at": "2026-09-10", "currency": "USD",
    },
    "BWXT": {
        "url": "https://www.sec.gov/Archives/edgar/data/1486957/000148695726000042/bwxt_63026x10qdocument.htm",
        "issuer": "BWX TECHNOLOGIES", "period_end": "2026-06-30",
        "published_at": "2026-08-03", "currency": "USD",
    },
}

OPERATING_SUPPLEMENTS = {
    "EQIX": {"url": "https://www.sec.gov/Archives/edgar/data/1101239/000110123926000145/a991eqix-q226xpr.htm",
             "issuer": "EQUINIX", "period_end": "2026-06-30", "published_at": "2026-07-29"},
    "KKR": {"url": "https://www.sec.gov/Archives/edgar/data/1404912/000140491226000022/q226earningsrelease_vf.htm",
            "issuer": "KKR", "period_end": "2026-06-30", "published_at": "2026-07-30"},
}

CURRENT_OPERATING_SUPPLEMENTS = {
    "HUBB": {"url": "https://www.sec.gov/Archives/edgar/data/48898/000162828026067421/exhibit991_10272026.htm",
             "issuer": "HUBBELL", "period_end": "2026-09-30", "published_at": "2026-10-27"},
    "EQIX": {"url": "https://www.sec.gov/Archives/edgar/data/1101239/000110123926000178/a991eqix-q326xpr.htm",
             "issuer": "EQUINIX", "period_end": "2026-09-30", "published_at": "2026-10-28"},
    "KKR": {"url": "https://www.sec.gov/Archives/edgar/data/1404912/000140491226000030/q326earningsrelease_vf.htm",
            "issuer": "KKR", "period_end": "2026-09-30", "published_at": "2026-11-09"},
}


def parse_operating_supplement(ticker, document, *, now=None, spec=None):
    spec = spec or OPERATING_SUPPLEMENTS[ticker]
    root = html.fromstring(document.encode("utf-8")); text = _text(root)
    if spec["issuer"].casefold() not in text.casefold() or "2026" not in text:
        raise ValueError("Operating supplement issuer/period not verified")
    if spec["period_end"] == "2026-09-30" and not re.search(
            r"(?:third\s+quarter\s+2026|september\s+30\s*,?\s*2026)", text, re.I):
        raise ValueError("Operating supplement Q3 period not verified")
    if spec["published_at"] > (now or datetime.now(timezone.utc)).date().isoformat():
        raise ValueError("Future operating disclosure is not point-in-time evidence")
    result = {"ticker": ticker, "issuer": spec["issuer"], "url": spec["url"],
              "period_end": spec["period_end"], "published_at": spec["published_at"],
              "document_sha256": hashlib.sha256(document.encode()).hexdigest(),
              "reconciliation_version": "OPERATING-SUPPLEMENT-v1.0", "currency": "USD", "facts": []}
    def fact(metric, value, unit, basis, span, **extra):
        is_quarter = basis.startswith("Q3_2026_")
        is_annual_guidance = basis.startswith("MANAGEMENT_FY2026_")
        result["facts"].append({"metric": metric, "value": value, "unit": unit,
            "period_end": "2026-12-31" if is_annual_guidance else spec["period_end"],
            "period_start": "2026-07-01" if is_quarter else "2026-01-01" if is_annual_guidance else None,
            "period_kind": "QUARTER" if is_quarter else "GUIDANCE" if "GUIDANCE" in basis else "TTM" if basis.startswith("TTM_") else "INSTANT",
            "accounting_basis": basis, "consolidation": "DISCLOSED_ISSUER_SCOPE", "status": "VERIFIED", "basis": basis,
            "source": spec["url"], "published_at": spec["published_at"],
            "definition": basis, "source_span": span, **extra})
    if ticker == "EQIX":
        guidance = _table(root, ("Revised FY 2026 Guidance", "AFFO per Share", "Recurring Capital Expenditures"))
        def row_text(label):
            matching = [" ".join(" ".join(row.xpath(".//text()")).split()) for row in guidance.xpath(".//tr")
                        if any(re.match(label, _text(cell), re.I) for cell in row.xpath("./td|./th"))]
            return min(matching, key=len) if matching else None
        affo_row = row_text(r"^AFFO per Share \(Diluted\)")
        if not affo_row:
            raise ValueError("EQIX revised annual AFFO guidance not found")
        pairs = re.findall(r"\$\s*([\d,.]+)\s*[-\u2013]\s*\$?\s*([\d,.]+)", affo_row)
        if len(pairs) != 2:
            raise ValueError("EQIX prior/revised guidance columns are ambiguous")
        low, high = map(lambda value: float(value.replace(",", "")), pairs[-1])
        fact("affo_per_share_guidance", (low + high) / 2, "USD_PER_SHARE",
             "MANAGEMENT_FY2026_NON_GAAP_AFFO_GUIDANCE_MIDPOINT_NOT_ACTUAL", affo_row,
             guidance_range={"low": low, "high": high})
        capex_row = row_text(r"^Recurring Capital Expenditures")
        pairs = re.findall(r"\$\s*([\d,.]+)\s*[-\u2013]\s*\$?\s*([\d,.]+)", capex_row) if capex_row else []
        if len(pairs) >= 3:
            low, high = [float(v.replace(",", "")) * 1e6 for v in pairs[1]]
            fact("recurring_capex_management_guidance", (low + high) / 2, "USD",
                 "MANAGEMENT_FY2026_MAINTENANCE_CAPEX_GUIDANCE_NOT_TOTAL_GROWTH_CAPEX", capex_row,
                 guidance_range={"low": low, "high": high})
        if spec["period_end"] == "2026-09-30":
            table = _table(root, ("Three Months Ended", "September 30, 2026",
                                  "Diluted AFFO per share", "Recurring capital expenditures"))
            rows = _rows(table)
            affo = _value(rows, r"Diluted AFFO per share(?:\s*\(\d+\))?", scale=1)
            recurring = abs(_value(rows, r"Recurring capital expenditures"))
            fact("quarter_affo_per_share", affo, "USD_PER_SHARE", "Q3_2026_NON_GAAP_DILUTED_AFFO_PER_SHARE_NOT_ANNUAL",
                 "Three months ended September 30, 2026: diluted AFFO per share")
            fact("recurring_capex_quarter", recurring, "USD", "Q3_2026_RECURRING_CAPEX_NOT_TOTAL_CAPEX",
                 "Three months ended September 30, 2026: recurring capital expenditures")
        result["cash_flow_warning"] = "AFFO is non-GAAP and deducts recurring capex, not all growth capex."
    elif ticker == "HUBB":
        growth = re.search(r"Q3 net sales\s*\+(\d+(?:\.\d+)?)%\s*\(organic\s*\+(\d+(?:\.\d+)?)%;\s*M&A\s*\+(\d+(?:\.\d+)?)%\)", text, re.I)
        guidance = re.search(r"raising adj\. diluted EPS to\s*\$([\d.]+)\s*[-\u2013]\s*\$([\d.]+)", text, re.I)
        if not growth or not guidance:
            raise ValueError("HUBB reported/organic/acquired growth or adjusted guidance unavailable")
        for metric, value, basis in (
                ("revenue_growth_yoy_pct", growth[1], "Q3_2026_REPORTED_NET_SALES_GROWTH_YOY"),
                ("organic_revenue_growth_yoy_pct", growth[2], "Q3_2026_COMPANY_DEFINED_ORGANIC_NET_SALES_GROWTH_YOY_NON_GAAP"),
                ("acquired_revenue_growth_contribution_pct", growth[3], "Q3_2026_COMPANY_REPORTED_MA_NET_SALES_GROWTH_CONTRIBUTION")):
            fact(metric, float(value), "PERCENT", basis, growth[0])
        low, high = float(guidance[1]), float(guidance[2])
        if not 0 < low <= high:
            raise ValueError("HUBB adjusted guidance range invalid")
        fact("adjusted_eps_guidance", (low + high) / 2, "USD_PER_SHARE",
             "MANAGEMENT_FY2026_NON_GAAP_ADJUSTED_DILUTED_EPS_GUIDANCE_NOT_CONSENSUS", guidance[0],
             guidance_range={"low": low, "high": high})
    elif ticker == "KKR":
        for metric, acronym in (("adjusted_net_income_per_share", "ANI"), ("fee_related_earnings_per_share", "FRE")):
            pattern = rf"{acronym} was \$[\d.]+ billion in the LTM \(\$([\d.]+)/adj\.\s*share\)"
            match = re.search(pattern, text, re.I)
            if not match:
                raise ValueError("KKR LTM per-adjusted-share definition unavailable")
            fact(metric, float(match.group(1)), "USD_PER_SHARE",
                 f"TTM_NON_GAAP_{acronym}_PER_ADJUSTED_SHARE_NOT_DISTRIBUTABLE_CASH", match.group(0))
        cash = re.search(r"Cash and Short-term Investments\s*\(3\)\s*\$\s*([\d,]+)", text)
        debt = re.search(r"Outstanding Debt \(at par\)\s*\(1\)\s*([\d,]+)", text)
        if not cash or not debt or "Does not include Global Atlantic or other debt" not in text:
            raise ValueError("KKR parent/insurance financing scope not verified")
        liquidity, borrowing = float(cash.group(1).replace(",", "")) * 1e6, float(debt.group(1).replace(",", "")) * 1e6
        fact("corporate_cash_and_short_term_investments", liquidity, "USD",
             "PARENT_LIQUIDITY_EXCLUDES_GLOBAL_ATLANTIC_NOT_CONSOLIDATED_CASH", cash.group(0))
        fact("corporate_debt_guaranteed", borrowing, "USD",
             "PARENT_ISSUED_OR_GUARANTEED_DEBT_AT_PAR_EXCLUDES_INSURANCE", debt.group(0))
        result["corporate_financing_bridge"] = {"liquidity_usd": liquidity, "debt_at_par_usd": borrowing,
            "scope": "PARENT_ISSUED_OR_GUARANTEED; INSURANCE_BALANCE_SHEET_SEPARATE",
            "undrawn_credit_is_not_cash": True, "strict_consolidated_ev_available": False}
        result["valuation_source_contract"] = {
            "method": "ADJUSTED_NET_INCOME", "metric": "adjusted_net_income_per_share",
            "basis": "ISSUER_TTM_NON_GAAP_ANI_PER_ADJUSTED_SHARE_NOT_DE_OR_FCF",
            "cautions": ["Realizations and insurance contribute to ANI; do not assume all ANI is recurring.",
                         "Do not capitalize a prospective USI sale gain as recurring earnings or add it to reported LTM ANI.",
                         "Parent debt excludes insurer obligations; no consolidated EV is verified."]}
    return result


def fetch_current_operating_supplement(cfg, ticker, *, now=None, session=requests):
    spec = CURRENT_OPERATING_SUPPLEMENTS[ticker.upper()]
    if spec["published_at"] > (now or datetime.now(timezone.utc)).date().isoformat():
        raise ValueError("Future operating disclosure is not point-in-time evidence")
    response = session.get(spec["url"], timeout=20, headers={
        "User-Agent": f"PortfolioStrategyOS research {cfg.sec_contact_email}"})
    response.raise_for_status()
    if len(response.content) > 8_000_000:
        raise ValueError("operating supplement exceeds bounded size")
    return parse_operating_supplement(ticker.upper(), response.text, now=now, spec=spec)


def merge_operating_supplement(primary, supplement, *, now=None):
    """Append a matching-period issuer supplement without replacing its filing."""
    if (not primary or primary.get("ticker") != supplement.get("ticker")
            or primary.get("period_end") != supplement.get("period_end")
            or supplement.get("published_at", "") > (now or datetime.now(timezone.utc)).date().isoformat()):
        raise ValueError("operating supplement issuer, period or publication mismatch")
    current = now or datetime.now(timezone.utc)
    new_facts = list(supplement.get("facts") or [])
    if not new_facts:
        raise ValueError("operating supplement has no verified facts")
    keys = {(row.get("metric"), row.get("period_end")) for row in new_facts}
    new_metrics = {row.get("metric") for row in new_facts}
    facts = [row for row in (primary.get("facts") or [])
             if (row.get("metric"), row.get("period_end")) not in keys
             and not (row.get("source") == supplement.get("url")
                      and row.get("metric") in new_metrics)]
    merged = {**primary, "facts": facts + new_facts,
              "operating_supplement_url": supplement["url"],
              "operating_supplement_schema": "2.2",
              "operating_supplement_sha256": supplement["document_sha256"],
              "operating_supplement_published_at": supplement["published_at"],
              "reconciliation_version": "CORE-OPERATING-SUPPLEMENT-v2.2",
              "retrieved_at": current.isoformat()}
    for key in ("corporate_financing_bridge", "cash_flow_warning", "valuation_source_contract"):
        if supplement.get(key):
            merged[key] = supplement[key]
    return merged


def reconcile_mu_maturity_schedule(document, primary, *, now=None):
    """Reconcile the disclosed notes/finance-lease schedule to the balance sheet."""
    current = now or datetime.now(timezone.utc)
    if (primary.get("ticker") != "MU" or primary.get("period_end") != "2026-09-03"
            or "/data/723125/" not in str(primary.get("url") or "")
            or str(primary.get("published_at") or "") > current.date().isoformat()):
        raise ValueError("MU issuer, period or publication mismatch")
    root = html.fromstring(document.encode("utf-8"))
    text = _text(root)
    if not re.search(r"as of September\s*3,\s*2026,\s*maturities of notes payable and finance lease liabilities", text, re.I):
        raise ValueError("MU debt maturity schedule not found")
    table = _table(root, ("Notes Payable", "Finance Leases", "Discounts and imputed interest"))
    rows = table.xpath(".//tr")
    cells = [_text(cell).replace(",", "").strip() for cell in rows[-1].xpath("./td|./th")]
    numbers = [float(cell) * 1_000_000 for cell in cells if re.fullmatch(r"\d+(?:\.\d+)?", cell)]
    if len(numbers) != 2:
        raise ValueError("MU notes and lease totals are ambiguous")
    notes, leases = numbers
    disclosed = [f for f in primary.get("facts") or []
                 if f.get("metric") == "debt_like_obligations" and f.get("period_end") == primary["period_end"]]
    if len(disclosed) != 1 or abs(float(disclosed[0]["value"]) - notes - leases) > 1:
        raise ValueError("MU maturity schedule does not reconcile to consolidated borrowings")
    facts = [f for f in primary.get("facts") or [] if f.get("metric") not in {"debt", "finance_lease_obligations"}]
    for metric, value, basis in (("debt", notes, "NOTES_PAYABLE_EXCLUDING_FINANCE_LEASES"),
                                 ("finance_lease_obligations", leases, "FINANCE_LEASE_LIABILITIES_INCLUDED_IN_DEBT_LIKE_OBLIGATIONS")):
        facts.append({"metric": metric, "value": value, "unit": "USD", "period_start": None,
                      "period_end": primary["period_end"], "period_kind": "INSTANT", "accounting_basis": "GAAP",
                      "consolidation": "CONSOLIDATED", "definition": basis, "source": primary["url"],
                      "published_at": primary["published_at"], "status": "DERIVED_VERIFIED"})
    return {**primary, "facts": facts, "reconciliation_version": "CORE-PRIMARY-v2.3-MU",
            "mu_maturity_schedule_version": "1.0", "mu_maturity_schedule_sha256": hashlib.sha256(document.encode()).hexdigest(),
            "retrieved_at": current.isoformat(),
            "debt_reconciliation": {"status": "DERIVED_VERIFIED", "total_debt": notes,
                "definition": "NOTES_PAYABLE_EXCLUDING_FINANCE_LEASES", "finance_leases": leases,
                "lease_liabilities_included": False, "period_end": primary["period_end"],
                "consolidation": "CONSOLIDATED", "source": primary["url"],
                "transformation": "NOTES_PLUS_FINANCE_LEASES_EQUAL_CONSOLIDATED_DEBT_LIKE_OBLIGATIONS"}}


def fetch_mu_maturity_reconciliation(cfg, primary, *, now=None, session=requests):
    url = str(primary.get("url") or "")
    if not url.startswith("https://www.sec.gov/Archives/edgar/data/723125/"):
        raise ValueError("MU primary URL not authorized")
    response = session.get(url, timeout=20, headers={"User-Agent": f"PortfolioStrategyOS research {cfg.sec_contact_email}"})
    response.raise_for_status()
    if len(response.content) > 8_000_000:
        raise ValueError("MU filing exceeds bounded size")
    return reconcile_mu_maturity_schedule(response.text, primary, now=now)


BWXT_H1_FILING = "https://www.sec.gov/Archives/edgar/data/1486957/000148695726000042/bwxt_63026x10qdocument.htm"
BWXT_Q3_FILING = "https://www.sec.gov/Archives/edgar/data/1486957/000148695726000051/bwxt-20260930.htm"


def reconcile_bwxt_quarter_cash_flow(q3_document, h1_document, primary, *, now=None):
    """Derive Q3 cash movements from matching nine- and six-month filings."""
    current = now or datetime.now(timezone.utc)
    if (primary.get("ticker") != "BWXT" or primary.get("url") != BWXT_Q3_FILING
            or primary.get("period_end") != "2026-09-30"
            or primary.get("published_at") != "2026-11-02"
            or current.date().isoformat() < "2026-11-02"):
        raise ValueError("BWXT issuer, period or publication mismatch")
    extracted = []
    for document, period in ((q3_document, r"Nine\s+Months\s+Ended\s+September\s+30,\s*2026"),
                             (h1_document, r"Six\s+Months\s+Ended\s+June\s+30,\s*2026")):
        root = html.fromstring(document.encode("utf-8"))
        table = _table(root, ("CASH FLOWS FROM OPERATING ACTIVITIES", "NET CASH PROVIDED BY OPERATING ACTIVITIES",
                              "Purchases of property, plant and equipment"))
        if not re.search(period, _text(table), re.I) or "In thousands" not in _text(table):
            raise ValueError("BWXT cash flow period or units mismatch")
        rows = _rows(table)
        ocf = _value(rows, r"NET CASH PROVIDED BY OPERATING ACTIVITIES", scale=1000)
        capex = -_value(rows, r"Purchases of property, plant and equipment", scale=1000)
        if capex < 0:
            raise ValueError("BWXT capex sign mismatch")
        extracted.append((ocf, capex))
    ocf = extracted[0][0] - extracted[1][0]
    capex = extracted[0][1] - extracted[1][1]
    if capex < 0:
        raise ValueError("BWXT six-month capex exceeds nine-month capex")
    facts = [f for f in primary.get("facts") or [] if f.get("metric") not in
             {"quarter_operating_cash_flow", "quarter_capex", "quarter_free_cash_flow"}]
    for metric, value, definition in (
        ("quarter_operating_cash_flow", ocf, "Q3_OPERATING_CASH_FLOW_NINE_MONTHS_LESS_SIX_MONTHS"),
        ("quarter_capex", capex, "Q3_PPE_PURCHASES_NINE_MONTHS_LESS_SIX_MONTHS"),
        ("quarter_free_cash_flow", ocf - capex, "Q3_DERIVED_OPERATING_CASH_FLOW_LESS_PPE_PURCHASES_NOT_COMPANY_GUIDANCE"),
    ):
        facts.append({"metric": metric, "value": value, "unit": "USD", "period_start": "2026-07-01",
                      "period_end": "2026-09-30", "period_kind": "QUARTER", "accounting_basis": "DERIVED_FROM_GAAP",
                      "consolidation": "CONSOLIDATED", "definition": definition, "source": BWXT_Q3_FILING,
                      "input_documents": [BWXT_H1_FILING, BWXT_Q3_FILING], "published_at": "2026-11-02",
                      "status": "DERIVED_VERIFIED"})
    return {**primary, "facts": facts, "reconciliation_version": "CORE-PRIMARY-v2.2-BWXT",
            "bwxt_cash_flow_version": "1.0", "retrieved_at": current.isoformat(),
            "cash_flow_input_sha256": [hashlib.sha256(d.encode()).hexdigest() for d in (h1_document, q3_document)]}


def fetch_bwxt_quarter_cash_flow(cfg, primary, *, now=None, session=requests):
    documents = []
    for url in (BWXT_Q3_FILING, BWXT_H1_FILING):
        response = session.get(url, timeout=20, headers={"User-Agent": f"PortfolioStrategyOS research {cfg.sec_contact_email}"})
        response.raise_for_status()
        if len(response.content) > 8_000_000:
            raise ValueError("BWXT filing exceeds bounded size")
        documents.append(response.text)
    result = reconcile_bwxt_quarter_cash_flow(*documents, primary, now=now)
    root = html.fromstring(documents[0].encode("utf-8"))
    text = _text(root)
    balance = _table(root, ("Total Current Liabilities", "Long-Term Debt", "Total Liabilities"))
    carrying = _value(_rows(balance), r"Long-Term Debt", scale=1000)
    if not re.search(r"We had no outstanding borrowings and \$1,248\.6 million available under the New Credit Facility", text):
        raise ValueError("BWXT current credit facility scope not verified")
    metrics = {"long_term_debt_noncurrent", "credit_facility_drawn"}
    result["facts"] = [f for f in result["facts"] if f.get("metric") not in metrics]
    for metric, value, definition in (("long_term_debt_noncurrent", carrying, "REPORTED_NONCURRENT_CARRYING_DEBT_NOT_TOTAL_CONSOLIDATED_DEBT"),
                                      ("credit_facility_drawn", 0.0, "EXPLICIT_NO_REVOLVER_BORROWINGS_NOT_ZERO_TOTAL_DEBT")):
        result["facts"].append({"metric": metric, "value": value, "unit": "USD", "period_start": None,
                      "period_end": "2026-09-30", "period_kind": "INSTANT", "accounting_basis": "GAAP",
                      "consolidation": "CONSOLIDATED", "definition": definition, "source": BWXT_Q3_FILING,
                      "published_at": "2026-11-02", "status": "VERIFIED"})
    result["reconciliation_version"] = "CORE-PRIMARY-v2.3-BWXT"
    result["bwxt_financing_detail_version"] = "1.0"
    result["financing_scope_caution"] = "Noncurrent carrying debt and explicitly undrawn revolver verified; do not assume omitted current/held-for-sale obligations are zero or invent consolidated EV."
    return result


GEV_H1_FILING = "https://www.sec.gov/Archives/edgar/data/1996810/000199681026000148/gev-20260630.htm"
GEV_Q3_FILING = "https://www.sec.gov/Archives/edgar/data/1996810/000199681026000163/gev-20260930.htm"


def reconcile_gev_quarter_cash_flow(q3_document, h1_document, primary, *, now=None):
    current = now or datetime.now(timezone.utc)
    if (primary.get("ticker") != "GEV" or primary.get("url") != GEV_Q3_FILING
            or primary.get("period_end") != "2026-09-30" or primary.get("published_at") != "2026-10-28"
            or current.date().isoformat() < "2026-10-28"):
        raise ValueError("GEV issuer, period or publication mismatch")
    extracted = []
    for document, period in ((q3_document, r"Nine\s+months\s+ended\s+September\s+30"),
                             (h1_document, r"Six\s+months\s+ended\s+June\s+30")):
        root = html.fromstring(document.encode("utf-8"))
        table = _table(root, ("CONSOLIDATED STATEMENT OF CASH FLOWS", "Additions to property, plant, and equipment and internal-use software"))
        header = _text(table)
        if not re.search(period, header, re.I) or "(In millions)20262025" not in header:
            raise ValueError("GEV cash flow period, column order or units mismatch")
        rows = _rows(table)
        ocf = _value(rows, r"Cash from \(used for\) operating activities", scale=1_000_000)
        capex = -_value(rows, r"Additions to property, plant, and equipment and internal-use software", scale=1_000_000)
        if capex < 0:
            raise ValueError("GEV additions sign mismatch")
        extracted.append((ocf, capex))
    ocf, capex = extracted[0][0] - extracted[1][0], extracted[0][1] - extracted[1][1]
    if capex < 0:
        raise ValueError("GEV six-month additions exceed nine-month additions")
    facts = [f for f in primary.get("facts") or [] if f.get("metric") not in
             {"quarter_operating_cash_flow", "quarter_capex", "quarter_free_cash_flow"}]
    for metric, value, basis in (
        ("quarter_operating_cash_flow", ocf, "Q3_GAAP_OPERATING_CASH_FLOW_NINE_MONTHS_LESS_SIX_MONTHS"),
        ("quarter_capex", capex, "Q3_PPE_AND_INTERNAL_SOFTWARE_ADDITIONS_NOT_PPE_ONLY"),
        ("quarter_free_cash_flow", ocf - capex, "Q3_DERIVED_ISSUER_STYLE_FCF_FROM_ROUNDED_MILLIONS"),
    ):
        facts.append({"metric": metric, "value": value, "unit": "USD", "period_start": "2026-07-01",
                      "period_end": "2026-09-30", "period_kind": "QUARTER", "accounting_basis": "DERIVED_FROM_GAAP",
                      "consolidation": "CONSOLIDATED", "definition": basis, "source": GEV_Q3_FILING,
                      "input_documents": [GEV_H1_FILING, GEV_Q3_FILING], "published_at": "2026-10-28",
                      "status": "DERIVED_VERIFIED", "rounding_caution": "Derived from amounts rounded to millions; not exact to the dollar."})
    return {**primary, "facts": facts, "reconciliation_version": "CORE-PRIMARY-v2.2-GEV",
            "gev_cash_flow_version": "1.0", "retrieved_at": current.isoformat(),
            "cash_flow_input_sha256": [hashlib.sha256(d.encode()).hexdigest() for d in (h1_document, q3_document)]}


def fetch_gev_quarter_cash_flow(cfg, primary, *, now=None, session=requests):
    documents = []
    for url in (GEV_Q3_FILING, GEV_H1_FILING):
        response = session.get(url, timeout=20, headers={"User-Agent": f"PortfolioStrategyOS research {cfg.sec_contact_email}"})
        response.raise_for_status()
        if len(response.content) > 8_000_000:
            raise ValueError("GEV filing exceeds bounded size")
        documents.append(response.text)
    cash_flow = reconcile_gev_quarter_cash_flow(*documents, primary, now=now)
    return reconcile_gev_borrowings(documents[0], cash_flow)


def reconcile_gev_borrowings(document, prior):
    """Use the matching consolidated lease note, not a zero-debt assumption."""
    root = html.fromstring(document.encode("utf-8")); text = _text(root)
    table = _table(root, ("4.250%", "4.875%", "5.500%", "Unamortized discount"))
    inclusive = _value(_rows(table), r"Total")
    end = prior.get("period_end")
    dates = {"2026-06-30": "June 30, 2026", "2026-09-30": "September 30, 2026"}
    if end not in dates:
        raise ValueError("Unsupported GEV debt-note period")
    lease = re.search(r"finance lease liabilities.{0,320}?were \$([\d,]+) million and \$[\d,]+ million as of " + re.escape(dates[end]), text, re.I)
    if not lease or "no borrowings outstanding on these facilities" not in text.casefold():
        raise ValueError("GEV lease/credit scope not reconciled")
    leases = float(lease.group(1).replace(",", "")) * 1e6
    if not 0 <= leases <= inclusive:
        raise ValueError("Finance leases exceed consolidated borrowing total")
    result = dict(prior)
    if end == "2026-09-30":
        rows = _rows(table)
        current = _value(rows, r"Less: Current maturities of long-term borrowings and finance leases")
        noncurrent = _value(rows, r"Total long-term borrowings")
        if abs(current + noncurrent - inclusive) > 1:
            raise ValueError("GEV current/noncurrent borrowing note does not reconcile")
    result["reconciliation_version"] = "CORE-PRIMARY-v2.4-GEV-NOTE14"
    result["debt_reconciliation"] = {"status": "DERIVED_VERIFIED", "total_debt": inclusive - leases,
        "definition": "CONSOLIDATED_CARRYING_BORROWINGS_EXCLUDING_FINANCE_LEASES",
        "currency": "USD", "period_end": end, "source": prior["url"],
        "components": [{"inclusive_borrowings_and_finance_leases": inclusive}, {"subtract_finance_leases": leases}],
        "undrawn_credit_is_not_cash": True}
    facts = [f for f in prior.get("facts") or [] if f.get("metric") not in {"debt", "finance_lease_obligations"}]
    for metric, value, definition in (("debt", inclusive - leases, "CARRYING_BORROWINGS_EXCLUDING_FINANCE_LEASES"),
                                      ("finance_lease_obligations", leases, "LEASES_ALREADY_INCLUDED_IN_DEBT_LIKE_OBLIGATIONS")):
        facts.append({"metric": metric, "value": value, "unit": "USD", "period_start": None,
                      "period_end": end, "period_kind": "INSTANT", "consolidation": "CONSOLIDATED",
                      "accounting_basis": "GAAP", "definition": definition, "source": prior["url"],
                      "published_at": prior.get("published_at"), "status": "DERIVED_VERIFIED"})
    result["facts"] = facts
    result["gev_debt_note_version"] = "1.0"
    result["earnings_normalization_warning"] = {**(prior.get("earnings_normalization_warning") or {}),
        "reason": "Material purchase/disposition/interest remeasurement cash-flow adjustment; normalized recurring earnings still required, not an automatic net-income subtraction."}
    return result


def _text(node) -> str:
    return " ".join(node.text_content().split())


def _rows(table) -> list[tuple[str, list[float]]]:
    rows = []
    for row in table.xpath(".//tr"):
        cells = [_text(cell) for cell in row.xpath("./td|./th")]
        if not cells:
            continue
        label = next((cell for cell in cells if re.search(r"[A-Za-z]", cell)), "")
        if not label:
            continue
        index = cells.index(label)
        values = []
        for cell in cells[index + 1:]:
            cleaned = cell.replace("$", "").replace(",", "").replace("%", "").strip()
            if re.fullmatch(r"\(?-?\d+(?:\.\d+)?\)?", cleaned):
                negative = cleaned.startswith("(")
                values.append(float(cleaned.strip("()")) * (-1 if negative else 1))
        rows.append((label, values))
    return rows


def _table(root, required: tuple[str, ...]):
    for table in root.xpath("//table"):
        text = _text(table).casefold()
        if all(term.casefold() in text for term in required):
            return table
    raise ValueError("required primary financial table unavailable")


def _value(rows, pattern: str, column: int = 0, *, scale=1_000_000) -> float:
    matches = [values for label, values in rows if re.fullmatch(pattern, label, re.I)]
    if len(matches) != 1 or len(matches[0]) <= column:
        raise ValueError(f"ambiguous or missing primary row: {pattern}")
    return matches[0][column] * scale


def reconcile_debt(components: list[dict[str, Any]], *, period_end: str,
                   source: str, currency: str = "USD") -> dict[str, Any]:
    """Require disjoint disclosed buckets; alias totals cannot be added."""
    required = {"CURRENT_LONG_TERM", "NONCURRENT_LONG_TERM", "COMMERCIAL_PAPER"}
    kinds = [str(row.get("kind")) for row in components]
    if (len(kinds) != len(set(kinds)) or set(kinds) != required
            or any(row.get("period_end") != period_end
                   or row.get("currency") != currency
                   or row.get("consolidation") != "CONSOLIDATED"
                   or row.get("value") is None or float(row["value"]) < 0
                   for row in components)):
        return {"status": "UNRESOLVED", "total_debt": None,
                "reason": "overlap, consolidation, currency or period not reconciled"}
    return {
        "status": "DERIVED_VERIFIED",
        "total_debt": sum(float(row["value"]) for row in components),
        "definition": "CONSOLIDATED_CARRYING_BORROWINGS_INCLUDING_COMMERCIAL_PAPER",
        "components": components, "period_end": period_end, "currency": currency,
        "source": source, "lease_liabilities_included": False,
        "transformation": "SUM_DISJOINT_CONSOLIDATED_BALANCE_SHEET_BUCKETS",
    }


def retain_reviewed_interpretation(previous, refreshed):
    """A refetch of identical bytes must not downgrade a reviewed reconciliation."""
    def version(value):
        match = re.search(r"\bv(\d+)(?:\.(\d+))?", str(value), re.I)
        return (int(match.group(1)), int(match.group(2) or 0)) if match else (0, 0)
    if (previous.get("document_sha256") == refreshed.get("document_sha256")
            and previous.get("url") == refreshed.get("url")
            and previous.get("period_end") == refreshed.get("period_end")
            and previous.get("reconciliation_version") != refreshed.get("reconciliation_version")
            and version(previous.get("reconciliation_version")) >= version(refreshed.get("reconciliation_version"))):
        return {**previous, "retrieved_at": refreshed.get("retrieved_at"),
                "refetch_status": "UNCHANGED_DOCUMENT_REVIEWED_INTERPRETATION_RETAINED"}
    return refreshed


def tsm_primary_route(record, primary, *, now=None):
    """TIFRS/NTD survivability and USD/ADR EPS are not a US-GAAP USD balance."""
    current = now or datetime.now(timezone.utc)
    contract = primary.get('valuation_source_contract') or {}
    bounds = primary.get('liquidity_survivability_bounds') or {}
    facts = primary.get('facts') or []
    latest_end = str((record.get('issuer_quarterly_results') or {}).get('period_end') or '')
    end = str(primary.get('period_end') or '')
    dated = datetime.fromisoformat(end).date() if end else None
    available = str(primary.get('published_at') or '')[:10]
    valid = bool(dated and 0 <= (current.date() - dated).days <= 120
        and available and available <= current.date().isoformat()
        and bounds.get('currency') == 'NTD' and contract.get('currency') == 'USD'
        and contract.get('adr_ratio') == 5 and contract.get('security') == 'NYSE TSM ADR'
        and any(f.get('metric') == 'cash' and f.get('unit') == 'NTD' for f in facts)
        and any(f.get('metric') == 'eps_ttm' and f.get('unit') == 'USD_PER_SHARE' for f in facts)
        and (not latest_end or latest_end <= end))
    return {'status': 'VERIFIED_TIFRS_ADR_BRIDGE' if valid else 'SECURITY_SPECIFIC_BRIDGE_REVIEW_DUE',
            'us_gaap_usd_inline_adapter': 'NOT_APPLICABLE', 'period_end': end,
            'latest_published_operating_period': latest_end,
            'reason': None if valid else 'Current TIFRS/NTD survivability and four-quarter USD/ADR bridge required'}


def parse_tsm_condensed_bridge(pages, quarterly, previous, *, source, source_sha256, now=None):
    """Read the issuer's explicit NTD columns, never translate a USD GAAP packet."""
    current = now or datetime.now(timezone.utc)
    end = datetime.fromisoformat(quarterly['period_end']).date()
    quarter = (end.month - 1) // 3 + 1
    title_date = f"{calendar.month_name[end.month]} {end.day}, {end.year}"
    if end > current.date() or len(pages) != 4:
        raise ValueError('Unavailable period or unsupported condensed statement layout')
    balance, income, _, cash_flow = [' '.join(p.split()) for p in pages]
    if ('TAIWAN SEMICONDUCTOR MANUFACTURING COMPANY LIMITED' not in balance
            or 'Consolidated Condensed Balance Sheet' not in balance
            or f'Millions of New Taiwan Dollars' not in balance or title_date not in balance
            or not re.search(r'ASSETS USD NTD\s+%', balance)
            or f'{quarter}Q {end.year}' not in income or 'USD NTD' not in income
            or '1 ADR equals 5 ordinary shares' not in income):
        raise ValueError('Issuer, units, period, column order or ADR ratio mismatch')
    if not source.startswith('https://investor.tsmc.com/'):
        raise ValueError('Unapproved issuer financial-statement source')
    spans = {}
    def values(text, label, count):
        number = r'\(?-?\d[\d,]*(?:\.\d+)?\)?'
        pattern = re.escape(label) + r'\s+' + r'\s+'.join(r'\$?\s*(' + number + ')' for _ in range(count))
        found = re.findall(pattern, text)
        if len(found) != 1:
            raise ValueError('Missing or ambiguous issuer statement row: ' + label)
        cells = (found[0],) if isinstance(found[0], str) else found[0]
        spans[label] = label + ' | ' + ' | '.join(cells)
        return [float(x.replace(',', '').replace('(', '-').replace(')', '')) for x in cells]
    cash = values(balance, 'Cash and Cash Equivalents', 2)[1] * 1e6
    liabilities = values(balance, 'Total Liabilities', 2)[1] * 1e6
    assets = values(balance, 'Total Assets', 2)[1] * 1e6
    equity = values(balance, "Total Shareholders' Equity", 2)[1] * 1e6
    if min(cash, liabilities, assets, equity) < 0 or abs(assets - liabilities - equity) > 3e6:
        raise ValueError('Issuer balance sheet does not reconcile')
    eps = values(income, 'Earnings per ADR - Diluted (2)', 1)[0]
    net_income = values(income, 'Shareholders of the Parent', 2)[1] * 1e6
    if 'Consolidated Condensed Cash Flow Statements' not in cash_flow:
        raise ValueError('Current cash flow statement missing')
    # Q2/Q3/Q4 start with YTD USD/NTD, then standalone-quarter NTD. Q1
    # has a different layout and remains explicitly unsupported here.
    if (quarter == 1 or f'{quarter}Q {end.year}' not in cash_flow
            or not re.search(rf'{quarter}Q {end.year - 1}\s+USD NTD NTD', cash_flow)):
        raise ValueError('Standalone-quarter cash flow column not established')
    ocf = values(cash_flow, 'Net Cash Generated by Operating Activities', 3)[2] * 1e6
    acquisitions = cash_flow.split('Proceeds from Disposal or Redemption of:')[0]
    capex = -values(acquisitions, 'Property, Plant and Equipment', 3)[2] * 1e6
    ending_cash = values(cash_flow, 'Cash and Cash Equivalents at End of Period', 3)[2] * 1e6
    if capex < 0 or abs(ending_cash - cash) > 1e6:
        raise ValueError('Cash flow, capex sign or ending cash does not reconcile')
    quarters = {q['end']: q for q in (previous.get('valuation_source_contract') or {}).get('quarterly_sources') or []}
    quarters[end.isoformat()] = {'end': end.isoformat(), 'published_at': current.isoformat(),
        'eps_usd_adr': eps, 'source': source, 'source_sha256': source_sha256}
    selected = []
    for offset in (3, 2, 1, 0):
        index = end.year * 4 + quarter - 1 - offset
        year, q = index // 4, index % 4 + 1
        month = q * 3
        key = f'{year}-{month:02d}-{calendar.monthrange(year, month)[1]}'
        point = quarters.get(key) or {}
        if (not isinstance(point.get('eps_usd_adr'), (int, float))
                or not str(point.get('source') or '').startswith('https://investor.tsmc.com/')
                or not point.get('source_sha256') or not point.get('published_at')
                or str(point['published_at'])[:10] > current.date().isoformat()):
            raise ValueError('Four consecutive sourced USD/ADR EPS quarters required')
        selected.append(point)
    facts = []
    def fact(metric, value, unit='NTD', period_kind='INSTANT', definition=None):
        facts.append({'metric': metric, 'value': value, 'unit': unit, 'period_end': end.isoformat(),
            'period_kind': period_kind, 'accounting_basis': 'TIFRS', 'consolidation': 'CONSOLIDATED',
            'definition': definition or metric, 'source': source, 'published_at': current.isoformat(),
            'status': 'DERIVED_VERIFIED' if metric in {'free_cash_flow', 'eps_ttm'} else 'VERIFIED'})
    fact('cash', cash)
    fact('total_liabilities', liabilities)
    fact('net_income', net_income, period_kind='QUARTER')
    fact('operating_cash_flow', ocf, period_kind='QUARTER')
    fact('capex', capex, period_kind='QUARTER')
    fact('free_cash_flow', ocf - capex, period_kind='QUARTER', definition='STANDALONE_QUARTER_OCF_MINUS_PPE; NOT ANNUALIZED')
    fact('eps_ttm', round(sum(q['eps_usd_adr'] for q in selected), 6), 'USD_PER_SHARE', 'TTM',
         'SUM_FOUR_REPORTED_DILUTED_USD_ADR_QUARTERS; EACH RETAINS ISSUER QUARTER FX')
    facts[-1]['source_components'] = selected
    return {'ticker': 'TSM', 'period_end': end.isoformat(), 'url': source,
        'published_at': current.isoformat(), 'retrieved_at': current.isoformat(),
        'document_sha256': source_sha256, 'reconciliation_version': 'TSM-ADR-NTD-v1.1',
        'facts': facts, 'source_spans': spans, 'current_quarter_cash_flow_verified': True,
        'liquidity_survivability_bounds': {'currency': 'NTD', 'cash': cash,
            'all_reported_liabilities': liabilities, 'liquidity_exceeds_all_reported_liabilities': cash > liabilities,
            'limitations': 'All-liabilities survivability bound, not exact funded debt or a USD EV. Unaudited issuer condensed statements.'},
        'valuation_source_contract': {'method': 'EPS', 'required_metric': 'eps_ttm', 'currency': 'USD',
            'security': 'NYSE TSM ADR', 'adr_ratio': 5, 'quarterly_sources': selected},
        'subsequent_event_caution': None}


def fetch_tsm_condensed_bridge(cfg, quarterly, previous, *, now=None, session=requests):
    from pypdf import PdfReader
    source = str(quarterly.get('financial_statements_url') or '')
    parsed = urlsplit(source)
    if (parsed.scheme != 'https' or parsed.netloc != 'investor.tsmc.com'
            or not parsed.path.startswith('/english/encrypt/files/') or not parsed.path.endswith('/FS.pdf')):
        raise ValueError('Current official TSM financial statements link missing')
    response = session.get(source, timeout=15, headers={'User-Agent': 'PortfolioStrategyOS CORE issuer research'})
    response.raise_for_status()
    if getattr(response, 'url', source) != source or len(response.content) > 6_000_000 or not response.content.startswith(b'%PDF'):
        raise ValueError('Unexpected issuer PDF response')
    document = PdfReader(BytesIO(response.content))
    if len(document.pages) != 4:
        raise ValueError('Unsupported issuer statement page count')
    sha = hashlib.sha256(response.content).hexdigest()
    result = parse_tsm_condensed_bridge([p.extract_text() for p in document.pages], quarterly, previous,
                                       source=source, source_sha256=sha, now=now)
    (Path(cfg.root) / 'cache' / f'core_primary_{sha}.pdf').write_bytes(response.content)
    return result


def parse_primary(ticker: str, document: str, *, now: datetime | None = None,
                  spec: dict[str, Any] | None = None) -> dict[str, Any]:
    symbol = ticker.upper()
    definition = dict(spec or PRIMARY_FILINGS[symbol])
    current = now or datetime.now(timezone.utc)
    if definition["published_at"] > current.date().isoformat():
        raise ValueError("primary source published after as-of")
    root = html.fromstring(document.encode("utf-8"))
    text = _text(root)
    if definition["issuer"].casefold() not in text.casefold():
        raise ValueError("primary issuer identity mismatch")
    base = {
        **definition, "ticker": symbol, "retrieved_at": current.isoformat(),
        "document_sha256": hashlib.sha256(document.encode()).hexdigest(),
        "reconciliation_version": "CORE-PRIMARY-v1", "facts": [],
    }
    def fact(metric, value, *, start=None, end=None, basis="GAAP", definition_=None, unit="USD"):
        row = {
            "metric": metric, "value": value, "unit": unit,
            "period_start": start, "period_end": end or definition["period_end"],
            "period_kind": "DURATION" if start else "INSTANT",
            "accounting_basis": basis, "consolidation": "CONSOLIDATED",
            "definition": definition_ or metric, "source": definition["url"],
            "published_at": definition["published_at"], "status": "VERIFIED",
        }
        base["facts"].append(row)
        return row
    if symbol == "PWR":
        table = _table(root, ("Current maturities of long-term debt and short-term debt",
                             "LONG-TERM DEBT, net of current maturities", "Total assets"))
        surrounding = _text(table.getparent())
        if "In thousands" not in surrounding or "June 30" not in surrounding or "2026" not in surrounding:
            raise ValueError("PWR balance-sheet units/period not verified")
        rows = _rows(table)
        short = _value(rows, r"Current maturities of long-term debt and short-term debt", scale=1000)
        long = _value(rows, r"LONG-TERM DEBT, net of current maturities", scale=1000)
        base["reconciliation_version"] = "CORE-PRIMARY-v1.2-PWR"
        base["debt_reconciliation"] = {
            "status": "DERIVED_VERIFIED", "total_debt": short + long,
            "definition": "CONSOLIDATED_REPORTED_CURRENT_TOTAL_PLUS_NONCURRENT_CARRYING_DEBT",
            "currency": "USD", "period_end": definition["period_end"],
            "components": [{"current_debt": short}, {"noncurrent_debt": long}],
            "lease_scope": "REPORTED_DEBT_MAY_INCLUDE_FINANCE_LEASES; OPERATING_LEASE_ROWS_NOT_ADDED",
            "undrawn_credit_is_not_cash": True}
        fact("cash", _value(rows, r"Cash and cash equivalents", scale=1000))
        fact("debt", short + long, definition_=base["debt_reconciliation"]["definition"])
        fact("total_liabilities", _value(rows, r"Total liabilities", scale=1000))
    elif symbol == "WMB":
        balance = _rows(_table(root, ("Commercial paper", "Long-term debt due within one year",
                                     "Total assets")))
        pieces = [
            ("CURRENT_LONG_TERM", _value(balance, r"Long-term debt due within one year")),
            ("NONCURRENT_LONG_TERM", _value(balance, r"Long-term debt")),
            ("COMMERCIAL_PAPER", _value(balance, r"Commercial paper")),
        ]
        components = [{"kind": kind, "value": value, "period_end": definition["period_end"],
                       "currency": "USD", "consolidation": "CONSOLIDATED",
                       "source": definition["url"]} for kind, value in pieces]
        bridge = reconcile_debt(components, period_end=definition["period_end"],
                                source=definition["url"])
        base["debt_reconciliation"] = bridge
        fact("debt", bridge["total_debt"], definition_=bridge["definition"])
        fact("cash", _value(balance, r"Cash and cash equivalents"))
        base["subsequent_event_caution"] = (
            "June balance sheet precedes July asset monetization and Momentum acquisition "
            "agreement; do not treat it as reconciled current enterprise value."
        )
    elif symbol == "AVGO":
        operations = _rows(_table(root, ("Fiscal Quarter Ended", "Total net revenue",
                                        "Weighted-average shares")))
        revenue = _value(operations, r"Total net revenue")
        prior = _value(operations, r"Total net revenue", 1)
        current_license = re.search(
            r"included upfront license revenue of \$([\d,]+) million and "
            r"\$([\d,]+) million,? respectively", text, re.I)
        prior_license = re.search(
            r"reclassified \$([\d,]+) million and \$([\d,]+) million of "
            r"upfront license revenue from", text, re.I)
        if not current_license or not prior_license:
            raise ValueError("upfront license comparison unavailable")
        license_value = float(current_license.group(1).replace(",", "")) * 1_000_000
        previous_license = float(prior_license.group(1).replace(",", "")) * 1_000_000
        fact("revenue", revenue, start="2026-05-04")
        fact("upfront_license_revenue", license_value, start="2026-05-04")
        base["revenue_quality_bridge"] = {
            "reported_revenue": revenue, "prior_reported_revenue": prior,
            "upfront_license_revenue": license_value,
            "prior_upfront_license_revenue": previous_license,
            "reported_growth_yoy_pct": round(100 * (revenue / prior - 1), 4),
            "ex_upfront_license_growth_yoy_pct": round(
                100 * ((revenue - license_value) / (prior - previous_license) - 1), 4),
            "current_upfront_share_pct": round(100 * license_value / revenue, 4),
            "prior_upfront_share_pct": round(100 * previous_license / prior, 4),
            "basis": "ANALYTICAL_COMPARISON_NOT_GAAP_REVENUE_OR_CASH_ADJUSTMENT",
            "cash_prepaid": "NOT_ESTABLISHED_BY_REVENUE_RECOGNITION",
            "one_time": "NOT_ESTABLISHED; licensing renewals existed in both periods",
        }
        cashflow = _rows(_table(root, ("Net cash provided by operating activities",
                                      "Purchases of property, plant and equipment")))
        ocf = _value(cashflow, r"Net cash provided by operating activities")
        capex = abs(_value(cashflow, r"Purchases of property, plant and equipment"))
        fact("operating_cash_flow", ocf, start="2025-11-03")
        fact("capex", capex, start="2025-11-03")
        fact("free_cash_flow", ocf - capex, start="2025-11-03",
             definition_="NINE_MONTH_GAAP_OCF_MINUS_PPE; NOT STANDALONE QUARTER")
        base["cash_flow_warning"] = (
            "Upfront license recognition is not proof of contemporaneous cash collection. "
            "Do not subtract license revenue from reported cash flow or label YTD FCF quarterly."
        )
    elif symbol == "BWXT":
        assets = _table(root, ("Cash and cash equivalents", "Total Current Assets"))
        liabilities = _table(root, ("Long-Term Debt", "Total Liabilities"))
        if "in thousands" not in _text(assets).casefold() or "in thousands" not in _text(liabilities).casefold():
            raise ValueError("BWXT balance-sheet scaling not verified")
        fact("cash", _value(_rows(assets), r"Cash and cash equivalents", scale=1000))
        fact("long_term_debt_noncurrent", _value(_rows(liabilities), r"Long-Term Debt", scale=1000),
             definition_="NONCURRENT_BALANCE_SHEET_BORROWINGS; NOT VERIFIED CURRENT_TOTAL_DEBT")
        fact("total_liabilities", _value(_rows(liabilities), r"Total Liabilities", scale=1000))
        flow = _table(root, ("NET CASH PROVIDED BY OPERATING ACTIVITIES", "CASH FLOWS FROM INVESTING ACTIVITIES"))
        if "Six Months Ended June 30" not in _text(flow) or "In thousands" not in _text(flow):
            raise ValueError("BWXT cash-flow period/scaling not verified")
        ocf = _value(_rows(flow), r"NET CASH PROVIDED BY OPERATING ACTIVITIES", scale=1000)
        capex = abs(_value(_rows(flow), r"Purchases of property, plant and equipment", scale=1000))
        fact("operating_cash_flow", ocf, start="2026-01-01")
        fact("capex", capex, start="2026-01-01")
        fact("free_cash_flow", ocf - capex, start="2026-01-01", definition_="SIX_MONTH_OCF_MINUS_PPE; NOT STANDALONE_QUARTER")
        backlog = re.search(r"ending backlog was \$([\d,.]+) million, which included \$([\d,.]+) million of unfunded backlog", text, re.I)
        conversion = re.search(r"recognize approximately (\d+)% of the revenue associated with our backlog by the end of (\d{4})", text, re.I)
        if backlog:
            fact("backlog", float(backlog.group(1).replace(",", "")) * 1e6,
                 definition_="REPORTED_BACKLOG; INCLUDES UNFUNDED GOVERNMENT COMPONENT")
            fact("unfunded_government_backlog", float(backlog.group(2).replace(",", "")) * 1e6)
        if conversion:
            fact("backlog_conversion_management_pct", float(conversion.group(1)), unit="PERCENT",
                 basis="MANAGEMENT_GUIDANCE", definition_=f"MANAGEMENT_EXPECTATION_BY_END_{conversion.group(2)}; NOT GUARANTEED_REVENUE")
        base["subsequent_event_caution"] = "June balance sheet precedes PCG acquisition; current liquidity/debt/EV require a dated financing bridge."
    else:
        raise ValueError("no verified primary-table mapping for this issuer")
    return base


def fetch_primary(cfg, ticker: str, *, now=None, session=requests) -> dict[str, Any]:
    spec = PRIMARY_FILINGS[ticker.upper()]
    sec_cfg = getattr(cfg, "sec_companyfacts_cfg", {}) or {}
    response = session.get(spec["url"], timeout=20, headers={
        "User-Agent": sec_cfg.get("user_agent") or "PortfolioStrategyOS research contact@example.com",
        "Accept": "text/html,application/xhtml+xml",
    })
    response.raise_for_status()
    if len(response.content) > 12_000_000:
        raise ValueError("primary document exceeds bounded size")
    return parse_primary(ticker, response.text, now=now, spec=spec)


def parse_inline_balance(ticker, document, *, cik, url, published_at, now=None):
    """Use consolidated instant contexts in the actual filed balance sheet."""
    current = now or datetime.now(timezone.utc)
    if published_at > current.date().isoformat() or not re.search(
            rf"/data/0*{int(cik)}/", url):
        raise ValueError("issuer mapping or publication cutoff mismatch")
    root = html.fromstring(document.encode())
    contexts = {}
    durations = {}
    usd_units = set()
    share_units = set()
    for node in root.iter():
        if str(node.tag).casefold().endswith("unit"):
            measures = [str(n.text or "").split(":")[-1].upper() for n in node.iter()
                        if str(n.tag).casefold().endswith("measure")]
            if measures == ["USD"]:
                usd_units.add(node.get("id"))
            if measures == ["SHARES"]:
                share_units.add(node.get("id"))
    for node in root.iter():
        if not str(node.tag).casefold().endswith("context"):
            continue
        identifier = next((n.text for n in node.iter()
                           if str(n.tag).casefold().endswith("identifier")), None)
        instant = next((n.text for n in node.iter()
                        if str(n.tag).casefold().endswith("instant")), None)
        start = next((n.text for n in node.iter()
                      if str(n.tag).casefold().endswith("startdate")), None)
        finish = next((n.text for n in node.iter()
                       if str(n.tag).casefold().endswith("enddate")), None)
        dimensional = any("member" in str(n.tag).casefold() for n in node.iter())
        if identifier and instant and not dimensional:
            try:
                if int(identifier) == int(cik) and instant <= current.date().isoformat():
                    contexts[node.get("id")] = instant
            except ValueError:
                continue
        if identifier and start and finish and not dimensional and int(identifier) == int(cik):
            durations[node.get("id")] = (start, finish)
    selected = ()
    split_statement = False
    tables = [
        (table, {str(n.get("name") or "").casefold() for n in table.iter()})
        for table in root.xpath("//table")
    ]
    totals = {"us-gaap:liabilitiesandstockholdersequity",
              "us-gaap:liabilitiesandpartnerscapital"}
    for index, (table, names) in enumerate(tables):
        table_text = _text(table).casefold()
        if ("us-gaap:assets" in names and any("liabilitiesandstockholders" in name or
                                            "liabilitiesandpartners" in name for name in names)) or (
                "total assets" in table_text and "total liabilities" in table_text
                and "cash" in table_text and "equity" in table_text):
            selected = (table,)
            break
        if ("us-gaap:assets" in names
                and "us-gaap:cashandcashequivalentsatcarryingvalue" in names
                and index + 1 < len(tables)):
            other, other_names = tables[index + 1]
            if "us-gaap:liabilities" in other_names and totals & other_names:
                selected = (table, other)
                split_statement = True
                break
    if not selected:
        raise ValueError("consolidated inline balance sheet unavailable")
    observed = []
    for node in root.iter():
        if not str(node.tag).casefold().endswith("nonfraction"):
            continue
        context = node.get("contextref") or node.get("contextRef")
        unit = node.get("unitref") or node.get("unitRef")
        if context not in contexts or unit not in usd_units:
            continue
        name = str(node.get("name") or "")
        text = _text(node).replace(",", "").replace("$", "").strip()
        if text in {"-", "--", "—", "–"}:
            value = 0.0
        else:
            try:
                value = float(text.strip("()"))
            except ValueError:
                continue
        value *= 10 ** int(node.get("scale") or 0)
        if node.get("sign") == "-" or text.startswith("("):
            value = -value
        row = next((a for a in node.iterancestors() if str(a.tag).casefold() == "tr"), None)
        label = ""
        if row is not None:
            cells = row.xpath("./td|./th")
            label = next((_text(cell) for cell in cells if re.search(r"[A-Za-z]", _text(cell))), "")
        observed.append({"tag": name.split(":")[-1], "value": value, "label": label,
                         "period_end": contexts[context], "context": context,
                         "balance_sheet": any(ancestor in selected
                                              for ancestor in node.iterancestors())})
    end = max((r["period_end"] for r in observed if r["balance_sheet"]), default="")
    if not end:
        raise ValueError("no consolidated USD balance-sheet facts")
    current_rows = [r for r in observed if r["period_end"] == end]
    if split_statement:
        def tagged_values(aliases):
            return {r["value"] for r in current_rows
                    if r["balance_sheet"] and r["tag"].casefold() in aliases}

        assets = tagged_values({"assets"})
        liabilities_equity = tagged_values({name.split(":")[1] for name in totals})
        if len(assets) != 1 or assets != liabilities_equity:
            raise ValueError("split balance sheet does not reconcile")

    def choose(aliases):
        for tag in aliases:
            values = [r for r in current_rows if r["tag"] == tag]
            balance_values = [r for r in values if r["balance_sheet"]]
            values = balance_values or values
            if values and len({r["value"] for r in values}) == 1:
                return values[0]
        return None
    cash = choose(["CashAndCashEquivalentsAtCarryingValue"])
    cash_scope = "CASH_AND_CASH_EQUIVALENTS"
    if cash is None:
        reported_cash = choose(["CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"])
        if (reported_cash and reported_cash["balance_sheet"]
                and re.fullmatch(r"Cash and cash equivalents", reported_cash["label"], re.I)):
            cash = reported_cash
            cash_scope = "AS_REPORTED_BALANCE_SHEET_CASH; RESTRICTIONS_NOT_SEPARATELY_QUANTIFIED"
    total = choose(["LongTermDebt"])
    long = choose(["LongTermDebtNoncurrent"])
    current_debt = choose(["LongTermDebtCurrent"])
    short_total = choose(["DebtCurrent"])
    commercial = choose(["CommercialPaper"])
    credit = choose(["ShortTermBorrowings", "LinesOfCreditCurrent"])
    lease_inclusive_noncurrent = choose(["LongTermDebtAndCapitalLeaseObligations"])
    lease_inclusive_current = choose(["LongTermDebtAndCapitalLeaseObligationsCurrent",
                                     "LongTermDebtAndFinanceLeaseObligationsCurrent"])
    components = []
    definition = "UNRESOLVED"
    if short_total and long:
        components, definition = [short_total, long], "CURRENT_TOTAL_PLUS_NONCURRENT"
    elif total:
        components, definition = [total], "LONG_TERM_INCLUDING_CURRENT"
        if commercial and commercial["balance_sheet"] and total["balance_sheet"]:
            components.append(commercial)
        if credit and credit["balance_sheet"] and total["balance_sheet"]:
            components.append(credit)
    elif current_debt and long:
        components, definition = [current_debt, long], "CURRENT_LONG_TERM_PLUS_NONCURRENT"
        if commercial:
            components.append(commercial)
        if credit:
            components.append(credit)
    custom_borrowings = [r for r in current_rows if r["balance_sheet"] and any(word in r["tag"].lower()
                        for word in ("debt", "borrowing")) and r not in components
                        and not any(word in r["tag"].lower() for word in ("securities", "otherthan"))
                        and r["tag"] not in {
                            "LongTermDebtCurrent", "LongTermDebtNoncurrent", "LongTermDebt",
                            "DebtCurrent", "DebtInstrumentUnamortizedDiscount",
                            "DebtInstrumentUnamortizedPremium", "DebtIssuanceCostNet"}]
    status = "DERIVED_VERIFIED" if components and not custom_borrowings else "UNRESOLVED"
    debt = sum(r["value"] for r in components) if status == "DERIVED_VERIFIED" else None
    debt_like = None
    if lease_inclusive_noncurrent and (current_debt or lease_inclusive_current or short_total):
        reported_parts = [lease_inclusive_noncurrent, short_total or current_debt or lease_inclusive_current]
        if not short_total:
            reported_parts.extend(r for r in (credit, commercial) if r and r["balance_sheet"])
        reported_parts = list({(r["tag"], r["context"]): r for r in reported_parts}.values())
        debt_like = sum(r["value"] for r in reported_parts)
        debt_labels = all(r["balance_sheet"] and re.search(r"\bdebt\b|commercial paper", r["label"], re.I)
                          and not re.search(r"lease", r["label"], re.I) for r in reported_parts)
        unaccounted = [r for r in custom_borrowings if r not in reported_parts]
        # Standard taxonomy aliases can include leases, despite the issuer's
        # explicit debt presentation. Preserve that scope, never add both aliases.
        if debt_labels and not unaccounted and (not total or abs(total["value"] - sum(
                r["value"] for r in reported_parts[:2])) <= max(1, total["value"] * 1e-8)):
            components, definition = reported_parts, "REPORTED_CONSOLIDATED_DEBT; TAXONOMY_MAY_INCLUDE_FINANCE_LEASES"
            status, debt = "DERIVED_VERIFIED", debt_like
    overlapping_short_buckets = bool(not short_total and credit and commercial
                                    and credit["value"] > 0 and commercial["value"] > 0)
    if overlapping_short_buckets:
        status, debt, debt_like = "UNRESOLVED", None, None
    liquid_securities = choose(["AvailableForSaleSecuritiesDebtSecuritiesCurrent", "ShortTermInvestments", "MarketableSecuritiesCurrent"])
    all_liabilities = choose(["Liabilities"])
    liquidity_bound = (cash["value"] + (liquid_securities["value"] if liquid_securities else 0)
                       if cash else None)
    result = {
        "ticker": ticker, "url": url, "period_end": end, "published_at": published_at,
        "retrieved_at": current.isoformat(), "document_sha256": hashlib.sha256(document.encode()).hexdigest(),
        "reconciliation_version": "CORE-CONSOLIDATED-INLINE-v1.3", "facts": [],
        "debt_reconciliation": {"status": status, "total_debt": debt,
            "definition": definition, "components": components,
            "unreconciled_custom_tags": [r for r in custom_borrowings if r not in components],
            "possible_short_term_bucket_overlap": overlapping_short_buckets,
            "consolidation": "CONSOLIDATED", "period_end": end,
            "strict_lease_excluded_ev_debt_verified": False if "TAXONOMY" in definition else status == "DERIVED_VERIFIED"},
        "liquidity_survivability_bounds": {
            "cash_and_current_securities": liquidity_bound,
            "cash_scope": cash_scope,
            "total_balance_sheet_liabilities": all_liabilities["value"] if all_liabilities else None,
            "liquidity_exceeds_all_reported_liabilities": bool(
                all_liabilities and liquidity_bound is not None and liquidity_bound > all_liabilities["value"]),
            "definition": "conservative liquidity comparison; debt remains unresolved, not zero"},
    }
    unusual_gains = []
    for node in root.iter():
        tag = str(node.get("name") or "")
        context = node.get("contextref") or node.get("contextRef")
        if ("gainloss" not in tag.casefold() or not any(term in tag.casefold() for term in ("saleofbusiness", "dispositionofbusiness"))
                or context not in durations or durations[context][1] != end
                or (node.get("unitref") or node.get("unitRef")) not in usd_units):
            continue
        try:
            amount = abs(float(_text(node).replace(",", "")) * 10 ** int(node.get("scale") or 0))
        except (TypeError, ValueError):
            continue
        if amount >= 500_000_000:
            unusual_gains.append({"tag": tag, "magnitude_usd": amount,
                                  "period_start": durations[context][0], "period_end": end,
                                  "source": url})
    if unusual_gains:
        result["earnings_normalization_warning"] = {
            "items": unusual_gains,
            "reason": "Material business-disposition cash-flow adjustment; reported earnings require a normalized bridge. This is not an automatic net-income subtraction."}
    for metric, value in (("cash", cash["value"] if cash else None), ("debt", debt),
                          ("debt_like_obligations", debt_like),
                          ("liquid_assets", liquidity_bound),
                          ("total_liabilities", all_liabilities["value"] if all_liabilities else None)):
        if value is not None:
            result["facts"].append({"metric": metric, "value": value, "unit": "USD",
                "period_start": None, "period_end": end, "period_kind": "INSTANT",
                "accounting_basis": "GAAP", "consolidation": "CONSOLIDATED",
                "definition": (definition if metric == "debt" else cash_scope if metric == "cash" else
                    "BORROWINGS_INCLUDING_FINANCE_LEASES; NOT STRICT TOTAL_DEBT"
                    if metric == "debt_like_obligations" else metric),
                "source": url, "published_at": published_at,
                "status": status if metric == "debt" else "DERIVED_VERIFIED"
                if metric in {"debt_like_obligations", "liquid_assets"} else "VERIFIED"})
    income_aliases = {"quarter_revenue": ("Revenues", "SalesRevenueNet", "RevenueFromContractWithCustomerExcludingAssessedTax"),
                      "quarter_net_income": ("NetIncomeLoss", "ProfitLoss")}
    for table, _ in tables:
        names = {str(n.get("name") or "").split(":")[-1] for n in table.iter()}
        if not (names.intersection(income_aliases["quarter_revenue"]) and names.intersection(income_aliases["quarter_net_income"])):
            continue
        found = {}
        for metric, aliases in income_aliases.items():
            for alias in aliases:
                values = []
                for node in table.iter():
                    duration = durations.get(node.get("contextref"))
                    if (str(node.get("name") or "").split(":")[-1] != alias or not duration
                            or duration[1] != end or node.get("unitref") not in usd_units
                            or not 60 <= (datetime.fromisoformat(duration[1]) - datetime.fromisoformat(duration[0])).days <= 105):
                        continue
                    text = _text(node).replace(",", "").replace("$", "")
                    try:
                        value = float(text.strip("()")) * 10 ** int(node.get("scale") or 0)
                    except ValueError:
                        continue
                    if node.get("sign") == "-" or text.startswith("("):
                        value = -value
                    values.append((duration[0], value))
                if values and len(set(values)) == 1:
                    start, value = values[0]; found[metric] = (start, value, alias); break
        if len(found) == 2:
            for metric, (start, value, alias) in found.items():
                result["facts"].append({"metric": metric, "value": value, "unit": "USD", "period_start": start,
                    "period_end": end, "period_kind": "QUARTER", "consolidation": "CONSOLIDATED", "accounting_basis": "GAAP",
                    "definition": "SELECTED_PRIMARY_INCOME_STATEMENT:" + alias, "source": url,
                    "published_at": published_at, "status": "VERIFIED"})
            break
    shares = []
    for node in root.iter():
        if (str(node.get("name") or "").split(":")[-1] != "EntityCommonStockSharesOutstanding"
                or node.get("contextref") not in contexts or node.get("unitref") not in share_units):
            continue
        try:
            shares.append((contexts[node.get("contextref")], float(_text(node).replace(",", "")) * 10 ** int(node.get("scale") or 0)))
        except ValueError:
            continue
    shares = [(date, value) for date, value in shares if end <= date <= published_at and value > 0]
    if shares:
        date = max(d for d, _ in shares); values = {v for d, v in shares if d == date}
        if len(values) == 1:
            result["facts"].append({"metric": "shares_outstanding", "value": next(iter(values)), "unit": "SHARES",
                "period_end": date, "period_kind": "INSTANT", "accounting_basis": "REPORTED", "consolidation": "CONSOLIDATED",
                "definition": "FILING_COVER_REPORTED_COMMON_SHARES; NOT_ISSUED_OR_WEIGHTED_SHARES", "source": url,
                "published_at": published_at, "status": "VERIFIED"})
    return result


def fetch_inline_balance(cfg, ticker, seed, cik, *, now=None, session=requests):
    response = session.get(seed["url"], timeout=20, headers={
        "User-Agent": f"PortfolioStrategyOS research {cfg.sec_contact_email}"})
    response.raise_for_status()
    if len(response.content) > 32_000_000:
        raise ValueError("primary response exceeds bounded size")
    return parse_inline_balance(ticker, response.text, cik=cik, url=seed["url"],
                                published_at=seed["filed_at"], now=now)


def fetch_quarter_cash_flow_bridge(cfg, primary, *, now=None, session=requests):
    from services import sec_filings
    filings = sec_filings.recent_company_filings(cfg.sec_contact_email, primary["ticker"], ("10-Q",), limit=8)
    preceding = next((f for f in filings if f.filed_at < primary["published_at"]), None)
    if preceding is None:
        raise ValueError("preceding quarterly filing unavailable")
    url = sec_filings.filing_document_url(preceding)
    pages = []
    for source in (primary["url"], url):
        response = session.get(source, timeout=20, headers={"User-Agent": f"PortfolioStrategyOS research {cfg.sec_contact_email}"})
        response.raise_for_status()
        if len(response.content) > 32_000_000:
            raise ValueError("cash-flow filing exceeds bounded size")
        pages.append(response.text)
    return reconcile_quarter_cash_flow(*pages, primary, preceding_source=url,
                                      preceding_published_at=preceding.filed_at, now=now)


def reconcile_bwxt_funded_debt(document, primary):
    """Reconcile reported funded borrowings, not a fabricated all-lease total."""
    if primary.get("ticker") != "BWXT" or primary.get("period_end") != "2026-09-30" or primary.get("url") != BWXT_Q3_FILING:
        raise ValueError("unsupported funded borrowing review")
    text = _text(html.fromstring(document.encode("utf-8")))
    principal = []
    for year in (2028, 2029, 2030):
        pattern = (r"issued \$([\d,.]+) (million|billion) aggregate principal amount of .{0,90}?"
                   r"(?:senior notes|Senior Notes) due " + str(year))
        if year == 2030:
            pattern = r"issued \$([\d,.]+) (million|billion) aggregate principal amount of 0% Convertible Senior Notes due 2030"
        found = re.findall(pattern, text, re.I)
        if len(found) != 1:
            raise ValueError("funded-note principal or maturity not unambiguous")
        amount, unit = found[0]
        principal.append({"maturity_year": year, "principal": float(amount.replace(",", "")) * (1e9 if unit.lower() == "billion" else 1e6)})
    credit = re.search(r"We had no outstanding borrowings and \$([\d,.]+) million available under the New Credit Facility", text, re.I)
    carrying = [f for f in primary.get("facts") or [] if f.get("metric") == "long_term_debt_noncurrent"
                and f.get("period_end") == primary["period_end"] and f.get("unit") == "USD"]
    if not credit or len(carrying) != 1:
        raise ValueError("current funded balance or undrawn facility not established")
    value = carrying[0]["value"]; gross = sum(f["principal"] for f in principal)
    if not 0 < value <= gross <= value * 1.1:
        raise ValueError("funded-note principal and carrying value do not bridge")
    definition = "REPORTED_CONSOLIDATED_FUNDED_BORROWINGS_CARRYING; NOT_TOTAL_LEASE_LIABILITIES"
    fact = {**carrying[0], "metric": "debt", "definition": definition, "status": "DERIVED_VERIFIED"}
    return {**primary, "reconciliation_version": "CORE-PRIMARY-v2.4-BWXT-FUNDED",
            "bwxt_funded_debt_version": "1.0", "facts": [f for f in primary["facts"] if f.get("metric") != "debt"] + [fact],
            "debt_reconciliation": {"status": "DERIVED_VERIFIED", "total_debt": value,
                "period_end": primary["period_end"], "definition": definition, "source": primary["url"],
                "principal_schedule": principal, "principal_less_carrying_adjustment": gross - value,
                "credit_facility_drawn": 0, "undrawn_capacity_not_cash": float(credit[1].replace(",", "")) * 1e6,
                "lease_scope": "Separate lease obligations not represented as zero; no strict lease-adjusted EV claim"}}


def reconcile_closed_acquisition(document, primary):
    if primary.get("ticker") != "WMB" or primary.get("period_end") != "2026-09-30":
        raise ValueError("unsupported acquisition evidence bridge")
    text = _text(html.fromstring(document.encode("utf-8")))
    match = re.search(r"On September 3, 2026, Williams closed on the acquisition of 100 percent of M6 Midstream LLC.{0,1800}?purchase price allocation\.", text, re.I)
    if not match:
        raise ValueError("closed acquisition financing paragraph unavailable")
    span = match[0]
    patterns = {
        "transaction_consideration": (r"approximately \$([\d.]+) billion", 1e9, "USD"),
        "transaction_shares_issued": (r"approximately ([\d.]+) million shares", 1e6, "SHARES"),
        "acquired_debt_principal": (r"retained \$([\d,]+) million outstanding principal", 1e6, "USD"),
        "transaction_cash_net_acquired": (r"includes \$([\d.]+) billion reflecting the cash purchase price", 1e9, "USD"),
    }
    facts = [f for f in primary.get("facts") or [] if f.get("metric") not in patterns]
    for metric, (pattern, scale, unit) in patterns.items():
        found = re.search(pattern, span, re.I)
        if not found:
            raise ValueError("missing acquisition financing component: " + metric)
        facts.append({"metric": metric, "value": float(found[1].replace(",", "")) * scale,
            "unit": unit, "period_end": "2026-09-03", "period_kind": "TRANSACTION",
            "accounting_basis": "REPORTED_TRANSACTION", "consolidation": "CONSOLIDATED",
            "definition": "CLOSED_MOMENTUM_TRANSACTION; ACQUIRED_DEBT_ALREADY_IN_QUARTER_END_BALANCE; DO_NOT_ADD_AGAIN",
            "source": primary["url"], "published_at": primary["published_at"], "status": "VERIFIED"})
    return {**primary, "facts": facts, "wmb_transaction_bridge_version": "1.0",
            "transaction_source_span": span, "subsequent_event_caution": None}


def reconcile_quarter_cash_flow(document, preceding_document, primary, *, preceding_source,
                               preceding_published_at, now=None):
    """Derive a quarter from two matching consolidated USD YTD statements."""
    current = now or datetime.now(timezone.utc)
    end = datetime.fromisoformat(primary["period_end"]).date()
    if end.month not in {6, 9} or end.day != calendar.monthrange(end.year, end.month)[1]:
        raise ValueError("only second/third-quarter YTD bridges are supported")
    previous_end = end.replace(month=end.month - 3, day=calendar.monthrange(end.year, end.month - 3)[1])
    cik = re.search(r"/data/(\d+)/", primary["url"])
    previous_cik = re.search(r"/data/(\d+)/", preceding_source)
    if (not cik or not previous_cik or cik[1] != previous_cik[1]
            or not preceding_source.startswith("https://www.sec.gov/Archives/")
            or not preceding_published_at < primary["published_at"] <= current.date().isoformat()):
        raise ValueError("cash-flow issuer or publication mismatch")

    def flows(page, point):
        root = html.fromstring(page.encode("utf-8")); contexts = set(); usd = set()
        for node in root.iter():
            name = str(node.tag).casefold()
            if name.endswith("unit") and [str(n.text or "").split(":")[-1] for n in node.iter()
                    if str(n.tag).casefold().endswith("measure")] == ["USD"]:
                usd.add(node.get("id"))
            if not name.endswith("context"):
                continue
            fields = {str(n.tag).casefold().split(":")[-1]: n.text for n in node.iter()}
            if (not any("member" in str(n.tag).casefold() for n in node.iter())
                    and fields.get("identifier", "").lstrip("0") == cik[1].lstrip("0")
                    and fields.get("startdate") == f"{end.year}-01-01"
                    and fields.get("enddate") == point.isoformat()):
                contexts.add(node.get("id"))
        amounts = {"ocf": set(), "capex": set()}
        for node in root.iter():
            if (not str(node.tag).casefold().endswith("nonfraction")
                    or node.get("contextref") not in contexts or node.get("unitref") not in usd):
                continue
            tag = str(node.get("name") or "").split(":")[-1]
            metric = "ocf" if tag == "NetCashProvidedByUsedInOperatingActivities" else "capex" if tag in {
                "PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"} else None
            if not metric:
                continue
            row = next((a for a in node.iterancestors() if str(a.tag).casefold() == "tr"), None)
            label = _text(row.xpath("./td|./th")[0]) if row is not None and row.xpath("./td|./th") else ""
            if row is None or (metric == "capex" and tag == "PaymentsToAcquireProductiveAssets"
                               and not (re.search(r"property.*plant.*equipment", label, re.I)
                                        or re.fullmatch(r"Capital expenditures\s*", label, re.I))):
                continue
            text = _text(node).replace(",", "").replace("$", "").strip()
            value = 0.0 if text in {"-", "--", "—", "–"} else float(text.strip("()")) * 10 ** int(node.get("scale") or 0)
            if metric == "ocf" and (node.get("sign") == "-" or text.startswith("(")):
                value = -value
            if not math.isfinite(value):
                raise ValueError("nonfinite cash-flow fact")
            amounts[metric].add(value)
        if any(len(v) != 1 for v in amounts.values()):
            raise ValueError("missing or conflicting consolidated USD cash-flow facts")
        return {key: next(iter(value)) for key, value in amounts.items()}

    latest, earlier = flows(document, end), flows(preceding_document, previous_end)
    ocf, capex = latest["ocf"] - earlier["ocf"], latest["capex"] - earlier["capex"]
    if capex < 0:
        raise ValueError("cumulative capex does not reconcile")
    start = previous_end + timedelta(days=1)
    facts = [f for f in primary.get("facts") or [] if f.get("metric") not in {
        "quarter_operating_cash_flow", "quarter_capex", "quarter_free_cash_flow"}]
    for metric, value in (("quarter_operating_cash_flow", ocf), ("quarter_capex", capex),
                          ("quarter_free_cash_flow", ocf - capex)):
        facts.append({"metric": metric, "value": value, "unit": "USD", "period_start": start.isoformat(),
            "period_end": end.isoformat(), "period_kind": "QUARTER", "accounting_basis": "DERIVED_FROM_GAAP",
            "consolidation": "CONSOLIDATED", "definition": "MATCHING_YTD_DIFFERENCE; OCF_LESS_REPORTED_CASH_CAPITAL_EXPENDITURES_FOR_FCF",
            "source": primary["url"], "input_documents": [preceding_source, primary["url"]],
            "published_at": primary["published_at"], "status": "DERIVED_VERIFIED"})
    return {**primary, "facts": facts, "quarter_cash_flow_bridge_version": "1.0",
            "cash_flow_input_sha256": [hashlib.sha256(d.encode()).hexdigest() for d in (preceding_document, document)]}
