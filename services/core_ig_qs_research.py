"""Source-backed, CORE-only research inputs for the IG-QS engine.

This module collects evidence, never classifies it as a capital approval.
Company Facts and mapped news have separate observation/publication dates;
issuer links are discovery pointers until their contents are verified.
"""
from __future__ import annotations

import csv
import calendar
import json
import hashlib
import math
import re
import time
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from io import BytesIO, StringIO
from typing import Any
from urllib.parse import urljoin

import requests
from lxml import html

from services import (db, news, opportunity_evidence, sec_companyfacts,
                      sec_filings, web_research_gateway)

EQUITIES = {
    "GEV", "ETN", "PWR", "AVGO", "TSM", "ANET", "MU", "BWXT",
    "WMB", "KKR", "ISRG", "EQIX",
    "HUBB",
}

FUND_ISSUERS = {
    "RSST": "https://www.returnstackedetfs.com/rsst-return-stacked-us-stocks-managed-futures/",
    "VEA": "https://investor.vanguard.com/investment-products/etfs/profile/vea",
    "IVV": "https://www.ishares.com/us/products/239726/ishares-core-sp-500-etf",
    "VTV": "https://investor.vanguard.com/investment-products/etfs/profile/vtv",
    "CIBR": "https://www.ftportfolios.com/Retail/Etf/EtfSummary.aspx?Ticker=CIBR",
    "XLV": "https://www.ssga.com/us/en/individual/etfs/state-street-health-care-select-sector-spdr-etf-xlv",
    "XAR": "https://www.ssga.com/us/en/individual/etfs/state-street-spdr-sp-aerospace-defense-etf-xar",
    "GLDM": "https://www.ssga.com/us/en/individual/etfs/spdr-gold-minishares-gldm",
    "SGOV": "https://www.ishares.com/us/products/314116/ishares-0-3-month-treasury-bond-etf",
    "DBMF": "https://www.imgp.com/us/fund/US53700T8273-imgp-dbi-managed-futures-strategy-etf/",
    "VGIT": "https://investor.vanguard.com/investment-products/etfs/profile/vgit",
    "KMLM": "https://kraneshares.com/etf/kmlm/",
    "GLD": "https://www.ssga.com/us/en/individual/etfs/spdr-gold-shares-gld",
}

ISHARES_HOLDINGS = {
    "IVV": "https://www.ishares.com/us/products/239726/ishares-core-s-p-500-etf/latest-holdings.csv",
    "SGOV": "https://www.ishares.com/us/products/314116/ishares-0-3-month-treasury-bond-etf/latest-holdings.csv",
    # Classification reference only; not a CORE constituent or purchase candidate.
    "IDEV": "https://www.ishares.com/us/products/286762/ishares-core-msci-international-developed-markets-etf/latest-holdings.csv",
}
ISHARES_TITLES = {
    "IVV": "iShares Core S&P 500 ETF",
    "SGOV": "iShares 0-3 Month Treasury Bond ETF",
    "IDEV": "iShares Core MSCI International Developed Markets ETF",
}

FIRST_TRUST_HOLDINGS = {
    "CIBR": "https://www.ftportfolios.com/Retail/Etf/EtfHoldings.aspx?Ticker=CIBR",
}
SSGA_TOP_HOLDINGS = {ticker: FUND_ISSUERS[ticker] for ticker in ("XLV", "XAR")}
VANGUARD_HOLDINGS = {
    ticker: f"https://investor.vanguard.com/irr/funds/profile/{ticker}-AdditionalFundData"
    for ticker in ("VEA", "VTV")
}
FUND_DATA_MODEL = {
    "RSST": {"asset_class": "US_EQUITY_PLUS_MANAGED_FUTURES",
             "holdings_type": "ACTIVE_FUTURES_OVERLAY",
             "holdings_note": "Exact daily futures exposure is strategy disclosure, not a static equity inventory."},
    "VEA": {"asset_class": "DEVELOPED_MARKETS_EQUITY", "holdings_type": "INDEX_EQUITY"},
    "IVV": {"asset_class": "US_LARGE_CAP_EQUITY", "holdings_type": "INDEX_EQUITY"},
    "VTV": {"asset_class": "US_VALUE_EQUITY", "holdings_type": "INDEX_EQUITY"},
    "CIBR": {"asset_class": "CYBERSECURITY_EQUITY", "holdings_type": "INDEX_EQUITY"},
    "XLV": {"asset_class": "US_HEALTHCARE_EQUITY", "holdings_type": "INDEX_EQUITY"},
    "XAR": {"asset_class": "US_AEROSPACE_DEFENSE_EQUITY", "holdings_type": "INDEX_EQUITY"},
    "GLDM": {"asset_class": "PHYSICAL_GOLD", "holdings_type": "BULLION_INVENTORY",
             "holdings_note": "Gold bar inventory is applicable; company equity holdings are not."},
    "SGOV": {"asset_class": "US_TREASURY_BILLS", "holdings_type": "TREASURY_INVENTORY"},
    "DBMF": {"asset_class": "MANAGED_FUTURES", "holdings_type": "ACTIVE_FUTURES_STRATEGY",
             "holdings_note": "Exact daily futures exposure is strategy disclosure, not a static equity inventory."},
    "VGIT": {"asset_class": "US_INTERMEDIATE_TREASURIES", "holdings_type": "TREASURY_INVENTORY"},
    "KMLM": {"asset_class": "NON_EQUITY_MANAGED_FUTURES", "holdings_type": "ACTIVE_FUTURES_STRATEGY"},
    "GLD": {"asset_class": "PHYSICAL_GOLD", "holdings_type": "BULLION_INVENTORY"},
}


def _as_of_date(value: str) -> str | None:
    for pattern, date_format in (
        (r"\b(\d{1,2}/\d{1,2}/\d{4})\b", "%m/%d/%Y"),
        (r"\b(\d{1,2}/\d{1,2}/\d{2})\b", "%m/%d/%y"),
        (r"\b([A-Z][a-z]{2} \d{1,2}, \d{4})\b", "%b %d, %Y"),
        (r"\b([A-Z][a-z]{2} \d{1,2} \d{4})\b", "%b %d %Y"),
        (r"\b([A-Z][a-z]+ \d{1,2}, \d{4})\b", "%B %d, %Y"),
    ):
        match = re.search(pattern, value)
        if match:
            try:
                return datetime.strptime(match.group(1), date_format).date().isoformat()
            except ValueError:
                continue
    return None


def parse_first_trust_holdings(ticker: str, page: str, *, now: datetime) -> dict[str, Any]:
    symbol = ticker.upper()
    if symbol not in FIRST_TRUST_HOLDINGS:
        raise ValueError("unsupported First Trust fund")
    tree = html.fromstring(page)
    body_text = " ".join(" ".join(tree.xpath("//body//text()")).split())
    holdings_date = re.search(
        r"Holdings of the Fund as of\s+(\d{1,2}/\d{1,2}/\d{4})", body_text, re.I
    )
    as_of = _as_of_date(holdings_date.group(1) if holdings_date else body_text)
    selected = None
    for row in tree.xpath("//tr"):
        cells = [" ".join(cell.text_content().split()) for cell in row.xpath("./th|./td")]
        if {"Security Name", "Identifier", "Weighting"}.issubset(set(cells)):
            selected = (cells, row)
            break
    if not as_of or not selected:
        raise ValueError("dated First Trust holdings table not found")
    headers, header_row = selected
    indexes = {name: headers.index(name) for name in ("Security Name", "Identifier", "Weighting")}
    holdings = []
    for row in header_row.xpath("following-sibling::tr"):
        cells = [" ".join(cell.text_content().split()) for cell in row.xpath("./th|./td")]
        if len(cells) <= max(indexes.values()):
            continue
        try:
            weight = float(cells[indexes["Weighting"]].replace("%", "").replace(",", ""))
        except ValueError:
            continue
        holdings.append({
            "name": cells[indexes["Security Name"]],
            "ticker": cells[indexes["Identifier"]], "weight_pct": weight,
        })
    weight_sum = sum(row["weight_pct"] for row in holdings)
    age_days = (now.date() - datetime.fromisoformat(as_of).date()).days
    if age_days < 0 or age_days > 45 or not holdings or not 95 <= weight_sum <= 105:
        raise ValueError("First Trust holdings are stale or fail reconciliation")
    return {
        "as_of": as_of, "age_days": age_days, "holding_count": len(holdings),
        "weight_sum_pct": round(weight_sum, 2), "scope": "FULL_HOLDINGS",
        "holdings": holdings,
        "top_10": sorted(holdings, key=lambda row: row["weight_pct"], reverse=True)[:10],
        "source_url": FIRST_TRUST_HOLDINGS[symbol],
    }


def parse_vanguard_holdings(ticker: str, payload: dict[str, Any], *,
                            now: datetime) -> dict[str, Any]:
    symbol = ticker.upper()
    if symbol not in VANGUARD_HOLDINGS:
        raise ValueError("unsupported Vanguard fund")
    detail = payload.get("holdingDetails") or {}
    try:
        as_of = datetime.strptime(str(detail["asOfDate"]), "%m/%d/%Y").date()
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Vanguard holdings date is missing") from exc
    age_days = (now.date() - as_of).days
    rows = [
        row for key in ("equityHoldings", "shortTermReservesHoldings", "derivativeHoldings")
        for row in detail.get(key, []) if isinstance(row, dict)
    ]
    holdings = []
    for row in rows:
        try:
            weight = float(str(row.get("marketValuePercentage") or "0")
                           .replace("%", "").replace(",", ""))
        except ValueError:
            continue
        holdings.append({
            "ticker": str(row.get("ticker") or ""),
            "name": str(row.get("securityLongDescription") or ""),
            "weight_pct": weight,
            "isin": str(row.get("isin") or ""),
            "sedol": str(row.get("sedol") or ""),
            "asset_class": str(row.get("securityMainType") or ""),
        })
    weight_sum = sum(row["weight_pct"] for row in holdings)
    if age_days < 0 or age_days > 45 or not holdings or not 95 <= weight_sum <= 105:
        raise ValueError("Vanguard holdings are stale or fail reconciliation")
    return {
        "as_of": as_of.isoformat(), "age_days": age_days,
        "holding_count": len(holdings), "weight_sum_pct": round(weight_sum, 2),
        "scope": "FULL_HOLDINGS",
        "holdings": holdings,
        "top_10": sorted(holdings, key=lambda row: row["weight_pct"], reverse=True)[:10],
        "source_url": VANGUARD_HOLDINGS[symbol],
    }


def parse_ssga_top_holdings(ticker: str, page: str, *, now: datetime) -> dict[str, Any]:
    symbol = ticker.upper()
    if symbol not in SSGA_TOP_HOLDINGS:
        raise ValueError("unsupported State Street fund")
    tree = html.fromstring(page)
    page_text = " ".join(" ".join(tree.xpath("//body//text()")).split())
    date_matches = re.findall(r"(?:Fund Top Holdings|Top Holdings) as of ([A-Z][a-z]{2} \d{1,2} \d{4})",
                              page_text)
    as_of = None
    for value in date_matches:
        try:
            as_of = datetime.strptime(value, "%b %d %Y").date().isoformat()
            break
        except ValueError:
            pass
    if not as_of:
        as_of = _as_of_date(page_text)
    if not as_of:
        raise ValueError("dated State Street holdings not found")
    holdings = []
    for table in tree.xpath("//table"):
        rows = table.xpath(".//tr")
        header = [" ".join(cell.text_content().split()).casefold()
                  for cell in (rows[0].xpath("./th|./td") if rows else [])]
        if not {"name", "weight"}.issubset(set(header)):
            continue
        name_i, weight_i = header.index("name"), header.index("weight")
        for row in rows[1:]:
            cells = [" ".join(cell.text_content().split()) for cell in row.xpath("./th|./td")]
            if len(cells) <= max(name_i, weight_i):
                continue
            try:
                weight = float(cells[weight_i].replace("%", "").replace(",", ""))
            except ValueError:
                continue
            holdings.append({"name": cells[name_i], "weight_pct": weight})
        if holdings:
            break
    age_days = (now.date() - datetime.fromisoformat(as_of).date()).days
    if age_days < 0 or age_days > 14 or len(holdings) < 5:
        raise ValueError("State Street top holdings are stale or incomplete")
    return {
        "as_of": as_of, "age_days": age_days, "holding_count": len(holdings),
        "scope": "ISSUER_TOP_HOLDINGS_ONLY", "top_holdings": holdings[:10],
        "source_url": SSGA_TOP_HOLDINGS[symbol],
    }


def parse_ssga_full_holdings(ticker: str, content: bytes, *, now: datetime) -> dict[str, Any]:
    """Read the issuer's dated OOXML inventory without executing spreadsheet code."""
    symbol = ticker.upper()
    if symbol not in SSGA_TOP_HOLDINGS or len(content) > 2_000_000:
        raise ValueError("unsupported or oversized State Street inventory")
    with zipfile.ZipFile(BytesIO(content)) as package:
        if sum(item.file_size for item in package.infolist()) > 12_000_000:
            raise ValueError("State Street inventory expands beyond limit")
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        strings = ["".join(node.itertext()) for node in ET.fromstring(
            package.read("xl/sharedStrings.xml")).findall("s:si", ns)]
        sheet = ET.fromstring(package.read("xl/worksheets/sheet1.xml"))
    rows = []
    for node in sheet.findall("s:sheetData/s:row", ns):
        row = {}
        for cell in node:
            value = cell.find("s:v", ns)
            if value is not None and value.text is not None:
                column = re.sub(r"\d", "", cell.get("r", ""))
                row[column] = strings[int(value.text)] if cell.get("t") == "s" else value.text
        rows.append(row)
    if not any(row.get("A") == "Ticker Symbol:" and row.get("B") == symbol for row in rows[:4]):
        raise ValueError("State Street inventory ticker mismatch")
    date_row = next((row for row in rows[:4] if row.get("A") == "Holdings:"), {})
    as_of = datetime.strptime(date_row.get("B", "").replace("As of ", ""), "%d-%b-%Y").date()
    age_days = (now.date() - as_of).days
    if not 0 <= age_days <= 14:
        raise ValueError("State Street inventory is stale or future-dated")
    header_index = next((index for index, row in enumerate(rows[:8])
                         if {"Name", "Ticker", "Weight"}.issubset(row.values())), None)
    if header_index is None:
        raise ValueError("State Street inventory header missing")
    columns = {value: key for key, value in rows[header_index].items()}
    holdings = []
    for row in rows[header_index + 1:]:
        raw = row.get(columns["Weight"])
        if raw is None:
            continue
        try:
            weight = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid State Street holding weight") from exc
        if not math.isfinite(weight) or abs(weight) > 100:
            raise ValueError("invalid State Street holding weight")
        holdings.append({"name": str(row.get(columns["Name"]) or ""),
                         "ticker": str(row.get(columns["Ticker"]) or ""),
                         "sedol": str(row.get(columns.get("SEDOL")) or ""),
                         "sector": str(row.get(columns.get("Sector")) or ""),
                         "weight_pct": weight})
    total = sum(row["weight_pct"] for row in holdings)
    if len(holdings) < 5 or not 98 <= total <= 102:
        raise ValueError("State Street inventory weights do not reconcile")
    source = f"https://www.ssga.com/library-content/products/fund-data/etfs/us/holdings-daily-us-en-{symbol.lower()}.xlsx"
    return {"as_of": as_of.isoformat(), "age_days": age_days,
            "holding_count": len(holdings), "weight_sum_pct": round(total, 6),
            "scope": "FULL_HOLDINGS", "holdings": holdings,
            "top_10": sorted(holdings, key=lambda row: row["weight_pct"], reverse=True)[:10],
            "source_url": source, "document_sha256": hashlib.sha256(content).hexdigest()}


def fetch_ssga_holdings(ticker: str, *, now: datetime, session=requests) -> dict[str, Any]:
    symbol = ticker.upper()
    if symbol not in SSGA_TOP_HOLDINGS:
        raise ValueError("unsupported State Street fund")
    url = f"https://www.ssga.com/library-content/products/fund-data/etfs/us/holdings-daily-us-en-{symbol.lower()}.xlsx"
    try:
        response = session.get(url, timeout=20)
        response.raise_for_status()
        return parse_ssga_full_holdings(symbol, response.content, now=now)
    except (ValueError, KeyError, IndexError, zipfile.BadZipFile, ET.ParseError,
            requests.RequestException) as exc:
        top = fetch_ssga_top_holdings(symbol, now=now, session=session)
        return {**top, "full_inventory_error": type(exc).__name__}


def parse_ishares_holdings(ticker: str, csv_text: str, *,
                           now: datetime) -> dict[str, Any]:
    """Accept only a dated, near-complete official holdings inventory."""
    rows = list(csv.reader(StringIO(csv_text.lstrip("\ufeff"))))
    if not rows or rows[0][0] != ISHARES_TITLES[ticker.upper()]:
        raise ValueError("unexpected iShares holdings document")
    as_of = None
    header_index = None
    weight_column = None
    for index, row in enumerate(rows[:15]):
        if row and row[0] == "Fund Holdings as of" and len(row) > 1:
            as_of = datetime.strptime(row[1], "%b %d, %Y").date()
        if "Sector" in row and "Asset Class" in row:
            weight_column = next((key for key in ("Weight (%)", "Market Weight")
                                  if key in row), None)
        if weight_column:
            header_index = index
            break
    if as_of is None or header_index is None:
        raise ValueError("holdings date or schema is missing")
    age_days = (now.date() - as_of).days
    if age_days < 0 or age_days > 7:
        raise ValueError("issuer holdings are stale or future-dated")
    header = rows[header_index]
    holdings = []
    for row in rows[header_index + 1:]:
        if len(row) != len(header):
            continue
        item = dict(zip(header, row))
        try:
            weight = float(item[weight_column].replace(",", ""))
        except (TypeError, ValueError):
            continue
        holdings.append({
            "ticker": str(item.get("Ticker") or ""),
            "name": str(item.get("Name") or ""),
            "sector": str(item["Sector"]),
            "location": str(item.get("Location") or ""),
            "asset_class": str(item["Asset Class"]),
            "weight_pct": weight,
        })
    weight_sum = sum(row["weight_pct"] for row in holdings)
    if not holdings or not 98 <= weight_sum <= 102:
        raise ValueError("issuer holdings weights do not reconcile")
    sector_weights: dict[str, float] = {}
    for item in holdings:
        sector = item["sector"]
        sector_weights[sector] = sector_weights.get(sector, 0) + item["weight_pct"]
    top = sorted(holdings, key=lambda item: item["weight_pct"], reverse=True)[:10]
    return {
        "as_of": as_of.isoformat(), "age_days": age_days,
        "holding_count": len(holdings), "weight_sum_pct": round(weight_sum, 2),
        "holdings": holdings,
        "top_10_pct": round(sum(item["weight_pct"] for item in top), 2),
        "top_10": top,
        "sector_weights_pct": {key: round(value, 2)
                               for key, value in sorted(sector_weights.items())},
    }


def fetch_ishares_holdings(ticker: str, *, now: datetime,
                           session: Any = requests) -> dict[str, Any]:
    symbol = ticker.upper()
    url = ISHARES_HOLDINGS[symbol]
    response = session.get(url, timeout=10, headers={
        "User-Agent": "PortfolioStrategyOS/1.0 CORE issuer holdings research",
    })
    response.raise_for_status()
    if len(response.content) > 2_000_000:
        raise ValueError("issuer holdings response is unexpectedly large")
    result = parse_ishares_holdings(symbol, response.text, now=now)
    result["source_url"] = url
    result["scope"] = "FULL_HOLDINGS"
    return result


def fetch_first_trust_holdings(ticker: str, *, now: datetime,
                               session: Any = requests) -> dict[str, Any]:
    url = FIRST_TRUST_HOLDINGS[ticker.upper()]
    response = session.get(url, timeout=15, headers={
        "User-Agent": "PortfolioStrategyOS/1.0 CORE issuer holdings research",
    })
    response.raise_for_status()
    if len(response.content) > 5_000_000:
        raise ValueError("First Trust holdings response is unexpectedly large")
    return parse_first_trust_holdings(ticker, response.text, now=now)


def fetch_vanguard_holdings(ticker: str, *, now: datetime,
                            session: Any = requests, contact_email=None) -> dict[str, Any]:
    url = VANGUARD_HOLDINGS[ticker.upper()]
    response = session.get(url, timeout=20, headers={
        "User-Agent": "PortfolioStrategyOS/1.0 CORE issuer holdings research",
        "Accept": "application/json",
    })
    response.raise_for_status()
    if len(response.content) > 8_000_000:
        raise ValueError("Vanguard holdings response is unexpectedly large")
    result = parse_vanguard_holdings(ticker, response.json(), now=now)
    if ticker.upper() == 'VTV' and contact_email:
        try:
            reference = fetch_ishares_holdings('IVV', now=now, session=session)
            result = enrich_holdings_classification(result, reference)
            result = enrich_us_primary_industries(result, contact_email, now=now, session=session)
        except (ValueError, RuntimeError, requests.RequestException) as exc:
            result['industry_classification_error'] = type(exc).__name__
    if ticker.upper() == "VEA":
        try:
            reference = fetch_ishares_holdings("IDEV", now=now, session=session)
            result = enrich_holdings_classification(result, reference)
        except (ValueError, requests.RequestException) as exc:
            result["classification_error"] = type(exc).__name__
        try:
            reference = fetch_developed_sector_reference(now=now, session=session)
            result['cross_inventory_bounds'] = cross_inventory_bounds(result, reference)
        except (ValueError, KeyError, requests.RequestException, zipfile.BadZipFile, ET.ParseError) as exc:
            result['cross_inventory_error'] = type(exc).__name__
    return result


def enrich_us_primary_industries(inventory, contact_email, *, now, session=requests, limit=20):
    """Bounded SEC primary-industry checks, not estimates of government revenue."""
    result = {**inventory, 'holdings': [dict(r) for r in inventory['holdings']]}
    hints = ('rail', 'parcel', 'waste', 'republic services', 'caterpillar', 'deere', 'fedex', 'carrier global')
    candidates = sorted([r for r in result['holdings'] if r.get('sector') == 'Industrials'
                         or any(term in r.get('name', '').casefold() for term in hints)],
                        key=lambda r: (not any(term in r.get('name', '').casefold() for term in hints), -r['weight_pct']))[:limit]
    mapping, _ = sec_filings.ticker_cik_maps(contact_email, session=session)
    deadline = time.monotonic() + 40
    for row in candidates:
        if time.monotonic() >= deadline:
            break
        ticker = row['ticker']
        previous = row.get('primary_industry') or {}
        previous_date = str(previous.get('as_of') or '')[:10]
        if (previous.get('ticker') == ticker and previous.get('source_url')
                and previous_date and 0 <= (now.date() - datetime.fromisoformat(previous_date).date()).days <= 45):
            continue
        cik = mapping.get(ticker)
        if not cik:
            continue
        url = f'https://data.sec.gov/submissions/CIK{str(cik).zfill(10)}.json'
        try:
            response = session.get(url, timeout=8, headers={'User-Agent': f'PortfolioStrategyOS research {contact_email}'})
            response.raise_for_status()
            payload = response.json()
            if ticker not in payload.get('tickers', []) or int(payload.get('cik', 0)) != int(cik):
                continue
            row['primary_industry'] = {'sic': str(payload.get('sic') or ''), 'description': payload.get('sicDescription'),
                'ticker': ticker, 'cik': cik, 'as_of': now.isoformat(), 'source_url': url,
                'basis': 'SEC_PRIMARY_INDUSTRY_CLASSIFICATION_NOT_GOVERNMENT_REVENUE'}
            from services.core_intelligence import NON_DEFENSE_INDUSTRIAL_SIC
            if not row.get('sector') and row['primary_industry']['sic'] in NON_DEFENSE_INDUSTRIAL_SIC:
                row.update(sector='Industrials', classification_source=url, classification_as_of=now.date().isoformat(),
                           classification_basis='SEC_PRIMARY_INDUSTRY_TO_SECTOR')
        except (ValueError, requests.RequestException):
            continue
        time.sleep(.12)
    return result


def fetch_developed_sector_reference(*, now, session=requests):
    """Official security IDs and aggregate sectors; reference fund is not a buy candidate."""
    url = 'https://www.ssga.com/us/en/individual/etfs/state-street-spdr-portfolio-developed-world-ex-us-etf-spdw'
    response = session.get(url, timeout=20)
    response.raise_for_status()
    tree = html.fromstring(response.content)
    sector_hash = hashlib.sha256(response.content).hexdigest()
    nodes = tree.xpath("//input[@id='fund-sector-breakdown']/@value")
    if not nodes or 'SPDW' not in tree.text_content():
        raise ValueError('Official classification reference identity missing')
    sector = json.loads(nodes[0])
    as_of = _as_of_date(sector.get('asOfDateSimple') or '')
    weights = {row['name']['value']: float(row['weight']['originalValue']) for row in sector['attrArray']}
    if not as_of or not 0 <= (now.date() - datetime.fromisoformat(as_of).date()).days <= 7 or not 98 <= sum(weights.values()) <= 102:
        raise ValueError('Reference aggregate is stale or unreconciled')
    links = tree.xpath("//a[contains(@href,'holdings-daily-us-en-spdw.xlsx')]/@href")
    if not links:
        raise ValueError('Official reference inventory link missing')
    inventory_url = urljoin(url, links[0])
    response = session.get(inventory_url, timeout=20)
    response.raise_for_status()
    if len(response.content) > 2_000_000:
        raise ValueError('Reference inventory too large')
    # Read only the bounded standard OOXML values; no spreadsheet execution.
    with zipfile.ZipFile(BytesIO(response.content)) as package:
        if sum(item.file_size for item in package.infolist()) > 12_000_000:
            raise ValueError('Reference inventory expands beyond limit')
        ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        shared = [''.join(node.itertext()) for node in ET.fromstring(package.read('xl/sharedStrings.xml')).findall('s:si', ns)]
        sheet = ET.fromstring(package.read('xl/worksheets/sheet1.xml'))
    rows = []
    for node in sheet.findall('s:sheetData/s:row', ns):
        row = {}
        for cell in node:
            value = cell.find('s:v', ns)
            if value is not None:
                row[re.sub(r'\d', '', cell.get('r', ''))] = shared[int(value.text)] if cell.get('t') == 's' else value.text
        rows.append(row)
    if not any(row.get('A') == 'Ticker Symbol:' and row.get('B') == 'SPDW' for row in rows[:4]):
        raise ValueError('Reference inventory issuer mismatch')
    date_row = next((r for r in rows[:4] if r.get('A') == 'Holdings:'), {})
    inventory_date = datetime.strptime(date_row.get('B', '').replace('As of ', ''), '%d-%b-%Y').date().isoformat()
    if inventory_date != as_of:
        raise ValueError('Reference weights and sectors have different dates')
    header = next((r for r in rows[:8] if r.get('A') == 'Name' and 'SEDOL' in r.values()), {})
    columns = {v: k for k, v in header.items()}
    holdings = []
    for row in rows[4:]:
        try:
            weight = float(row.get(columns.get('Weight')))
        except (ValueError, TypeError):
            continue
        if weight >= 0:
            holdings.append({'sedol': str(row.get(columns.get('SEDOL')) or ''), 'weight_pct': weight})
    if not 98 <= sum(r['weight_pct'] for r in holdings) <= 102:
        raise ValueError('Reference inventory weights fail reconciliation')
    return {'as_of': as_of, 'source_url': url, 'inventory_url': inventory_url,
            'sector_weights_pct': weights, 'holdings': holdings,
            'sector_document_sha256': sector_hash,
            'inventory_document_sha256': hashlib.sha256(response.content).hexdigest()}


def cross_inventory_bounds(inventory, reference):
    """Worst-case label assignment subject to another issuer's disclosed totals."""
    reference_weights = {}
    for row in reference['holdings']:
        key = str(row.get('sedol') or '')
        if re.fullmatch(r'[A-Z0-9]{7}', key):
            reference_weights[key] = reference_weights.get(key, 0) + row['weight_pct']
    matched = []
    uncovered = max(0, 100 - sum(max(0, r['weight_pct']) for r in inventory['holdings']))
    target_weights = {}
    classifications = {}
    for index, row in enumerate(inventory['holdings']):
        weight = max(0, row['weight_pct'])
        key = str(row.get('sedol') or '')
        if not re.fullmatch(r'[A-Z0-9]{7}', key):
            key = f'UNMATCHED:{index}'
        target_weights[key] = target_weights.get(key, 0) + weight
        if (row.get('classification_basis') == 'MATCHED_TICKER_AND_LEGAL_NAME_NOT_FUND_PROXY'
                and row.get('classification_as_of') == reference['as_of']):
            classifications.setdefault(key, set()).add(str(row.get('sector') or '').casefold())
    unmatched = uncovered
    for key, weight in target_weights.items():
        other = reference_weights.get(key, 0)
        if other > 0:
            matched.append((weight / other, weight, other, key))
        else:
            unmatched += weight
    groups = {'ai_compute_semiconductors': ('technology', 'communication'),
              'physical_ai_power': ('industrial', 'energy', 'utilit', 'real estate'),
              'healthcare': ('health',), 'defense': ('industrial', 'defense', 'aerospace')}
    sectors = reference['sector_weights_pct']
    residual = max(0, 100 - sum(sectors.values())) + sum(v for k, v in sectors.items() if 'unassigned' in k.casefold() or 'other' in k.casefold())
    bounds = {}
    for factor, names in groups.items():
        capacity = min(100, residual + .1 + sum(v for k, v in sectors.items() if any(n in k.casefold() for n in names)))
        def excluded(key):
            labels = classifications.get(key, set())
            known = {'financials', 'information technology', 'industrials', 'health care', 'materials',
                     'consumer discretionary', 'consumer staples', 'communication', 'communication services',
                     'energy', 'utilities', 'real estate', 'cash and/or derivatives'}
            return len(labels) == 1 and labels.issubset(known) and not any(n in next(iter(labels)) for n in names)
        bound = uncovered + sum(weight for key, weight in target_weights.items()
                                if not reference_weights.get(key, 0) and not excluded(key))
        for _, weight, other, key in sorted(matched, reverse=True):
            if excluded(key):
                continue
            take = min(capacity, other)
            bound += weight * take / other
            capacity -= take
        bounds[factor] = min(1, bound / 100)
    return {'as_of': reference['as_of'], 'source_url': reference['source_url'],
            'inventory_url': reference['inventory_url'], 'upper': bounds,
            'matched_weight_pct': sum(r[1] for r in matched), 'unmatched_weight_pct': unmatched,
            'basis': 'SEDOL_MATCHED_FRACTIONAL_KNAPSACK_UPPER_BOUND; NOT_PROXY_FUND_ALLOCATION',
            'reference_sector_weights_pct': sectors,
            'sector_document_sha256': reference.get('sector_document_sha256'),
            'inventory_document_sha256': reference.get('inventory_document_sha256')}


def enrich_holdings_classification(inventory, reference):
    """Join the same security, never substitute another ETF's asset weights."""
    def identity(row):
        name = re.sub(r"[^A-Z0-9 ]", " ", str(row.get("name") or "").upper())
        tokens = name.split()
        while tokens and tokens[-1] in {"INC", "INCORPORATED", "LTD", "LIMITED", "PLC", "AG", "NV", "SA", "CORP", "CORPORATION", "CO", "THE"}:
            tokens.pop()
        return str(row.get("ticker") or "").strip().upper(), " ".join(tokens)
    index = {}
    for row in reference.get("holdings") or []:
        key = identity(row)
        if key[0] and key[1] and row.get("sector"):
            index.setdefault(key, []).append(row)
    result = {**inventory, "holdings": [dict(r) for r in inventory.get("holdings") or []]}
    matched = 0.0
    for row in result["holdings"]:
        matches = index.get(identity(row), [])
        labels = {(r.get("sector"), r.get("location")) for r in matches}
        if len(labels) != 1:
            continue
        sector, location = next(iter(labels))
        row.update(sector=sector, location=location,
                   classification_as_of=reference["as_of"], classification_source=reference["source_url"],
                   classification_basis="MATCHED_TICKER_AND_LEGAL_NAME_NOT_FUND_PROXY")
        matched += row["weight_pct"]
    result["classification_coverage_pct"] = round(matched, 4)
    result["classification_source"] = reference["source_url"]
    result["classification_as_of"] = reference["as_of"]
    result["top_10"] = sorted(result["holdings"], key=lambda r: r["weight_pct"], reverse=True)[:10]
    return result


def fetch_ssga_top_holdings(ticker: str, *, now: datetime,
                            session: Any = requests) -> dict[str, Any]:
    url = SSGA_TOP_HOLDINGS[ticker.upper()]
    response = session.get(url, timeout=15, headers={
        "User-Agent": "PortfolioStrategyOS/1.0 CORE issuer holdings research",
    })
    response.raise_for_status()
    if len(response.content) > 3_000_000:
        raise ValueError("State Street page is unexpectedly large")
    return parse_ssga_top_holdings(ticker, response.text, now=now)


def parse_futures_holdings(ticker: str, page: str, *, now: datetime) -> dict[str, Any]:
    """Keep signed derivative notionals separate from cash-security market weights."""
    symbol = ticker.upper()
    if symbol not in {"RSST", "DBMF"}:
        raise ValueError("unsupported futures fund")
    root = html.fromstring(page)
    if symbol not in root.text_content():
        raise ValueError("futures fund identity mismatch")
    parsed = []
    for table in root.xpath("//table"):
        rows = table.xpath(".//tr")
        for index, row in enumerate(rows):
            headers = [" ".join(c.text_content().split()) for c in row.xpath("./td|./th")]
            required = {"Date", "SecurityName", "StockTicker", "MarketValue", "Weightings", "NetAssets"} if symbol == "RSST" else {
                "Date", "Security Name", "Ticker", "Market Value", "Weight"}
            if not required.issubset(headers):
                continue
            labels = {label: headers.index(label) for label in required}
            nav = None
            candidates = []
            for item in rows[index + 1:]:
                cells = [" ".join(c.text_content().split()) for c in item.xpath("./td|./th")]
                if len(cells) != len(headers):
                    continue
                if cells[labels["Date"]] == "Date":
                    continue
                if symbol == "DBMF" and "TOTAL NET ASSETS" in cells:
                    nav = float(cells[labels["Market Value"]].replace("$", "").replace(",", "").strip())
                    continue
                try:
                    date = _as_of_date(cells[labels["Date"]])
                    name = cells[labels["SecurityName" if symbol == "RSST" else "Security Name"]]
                    ticker_value = cells[labels["StockTicker" if symbol == "RSST" else "Ticker"]]
                    amount = float(cells[labels["MarketValue" if symbol == "RSST" else "Market Value"]].replace("$", "").replace(",", "").strip())
                    weight = float(cells[labels["Weightings" if symbol == "RSST" else "Weight"]].replace("%", ""))
                    if symbol == "RSST":
                        current_nav = float(cells[labels["NetAssets"]].replace(",", ""))
                        if nav is not None and abs(current_nav - nav) > .01:
                            raise ValueError("mixed futures-fund NAV")
                        nav = current_nav
                    candidates.append({"ticker": ticker_value, "name": name, "as_of": date,
                                       "reported_amount_usd": amount, "reported_weight": weight})
                except (ValueError, TypeError):
                    raise ValueError("invalid futures-fund holding")
            if candidates and nav and nav > 0:
                parsed, selected_nav = candidates, nav
                break
        if parsed:
            break
    if not parsed or len(parsed) < 4:
        raise ValueError("dated futures holdings unavailable")
    dates = {r["as_of"] for r in parsed}
    if len(dates) != 1 or None in dates:
        raise ValueError("mixed futures holdings dates")
    as_of = dates.pop()
    age = (now.date() - datetime.fromisoformat(as_of).date()).days
    if not 0 <= age <= 7:
        raise ValueError("futures holdings stale or future-dated")
    for row in parsed:
        ratio = row["reported_amount_usd"] / selected_nav
        disclosed = row["reported_weight"] / (100 if symbol == "RSST" else 1)
        if abs(disclosed - ratio) > .006:
            raise ValueError("futures weight/NAV units do not reconcile")
        name = row["name"].upper()
        derivative = any(k in name for k in ("FUT", "EMINI", "E-MINI", "IDX", "MSCI", "NOTE (", "BOND("))
        row.update(weight_pct=100 * ratio, instrument_type="FUTURES_NOTIONAL" if derivative else "CASH_SECURITY")
    gross = sum(abs(r["weight_pct"]) for r in parsed if r["instrument_type"] == "FUTURES_NOTIONAL")
    net = sum(r["weight_pct"] for r in parsed if r["instrument_type"] == "FUTURES_NOTIONAL")
    if not 0 < gross <= 2000:
        raise ValueError("unreasonable derivative gross exposure")
    return {"as_of": as_of, "scope": "SIGNED_DERIVATIVE_AND_COLLATERAL_INVENTORY",
            "holdings": parsed, "holding_count": len(parsed), "net_assets_usd": selected_nav,
            "gross_futures_notional_pct": gross, "net_futures_notional_pct": net,
            "weight_sum_pct": sum(r["weight_pct"] for r in parsed),
            "basis": "FUTURES_NOTIONAL_NOT_CASH_INVESTED; DO_NOT_NORMALIZE_TO_100",
            "source_url": FUND_ISSUERS[symbol]}


def fetch_fund_liquidity(ticker: str, *, now: datetime, history=None) -> dict[str, Any]:
    """Public daily-volume fallback; IEX venue volume is not total turnover."""
    import exchange_calendars as xcals
    if history is None:
        import yfinance as yf
        history = yf.Ticker(ticker).history(period='1mo', auto_adjust=True, timeout=10)
    calendar = xcals.get_calendar('XNYS')
    rows = []
    for index, row in history.iterrows():
        day = index.date()
        if calendar.is_session(day) and calendar.session_close(day).to_pydatetime() <= now:
            close, volume = float(row['Close']), float(row['Volume'])
            if close > 0 and volume >= 0 and math.isfinite(close * volume):
                rows.append((day, close * volume))
    rows = sorted(rows)[-20:]
    if len(rows) < 15 or not 0 <= (now.date() - rows[-1][0]).days <= 7:
        raise ValueError('Insufficient completed daily volume observations')
    return {'ticker': ticker, 'avg_dollar_volume': sum(value for _, value in rows) / len(rows),
        'as_of': rows[-1][0].isoformat(), 'retrieved_at': now.isoformat(), 'bar_count': len(rows),
        'source': 'yfinance_daily_reported_volume', 'source_url': f'https://finance.yahoo.com/quote/{ticker}/history/',
        'basis': 'MEAN_COMPLETED_DAILY_CLOSE_TIMES_REPORTED_VOLUME; NOT_REALTIME_SIP', 'source_tier': 'TIER_2'}


GLD_ARCHIVE_URL = "https://api.spdrgoldshares.com/api/v1/historical-archive?exchange=NYSE&lang=en&product=gld"


def parse_gld_tracking_archive(content: bytes, *, now: datetime) -> dict[str, Any]:
    """Read dated issuer observations, keeping London-fixing NAV apart from IIV."""
    if len(content) > 2_000_000:
        raise ValueError("gold archive exceeds download limit")
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(BytesIO(content)) as package:
        if sum(i.file_size for i in package.infolist()) > 16_000_000:
            raise ValueError("gold archive expands beyond limit")
        strings = ["".join(n.itertext()) for n in ET.fromstring(package.read("xl/sharedStrings.xml")).findall("s:si", ns)]
        book = ET.fromstring(package.read("xl/workbook.xml"))
        selected = next((s for s in book.findall("s:sheets/s:sheet", ns)
                         if s.get("name") == "US GLD Historical Archive"), None)
        if selected is None:
            raise ValueError("GLD archive identity not verified")
        rid = selected.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        relations = ET.fromstring(package.read("xl/_rels/workbook.xml.rels"))
        target = next((r.get("Target", "") for r in relations if r.get("Id") == rid), "")
        path = target.lstrip("/") if target.startswith("/") else "xl/" + target
        if ".." in path or not re.fullmatch(r"xl/worksheets/sheet\d+\.xml", path):
            raise ValueError("invalid gold archive worksheet relationship")
        sheet = ET.fromstring(package.read(path))
    rows = []
    for node in sheet.findall("s:sheetData/s:row", ns):
        row = {}
        for cell in node:
            value = cell.find("s:v", ns)
            if value is not None and value.text is not None:
                row[re.sub(r"\d", "", cell.get("r", ""))] = strings[int(value.text)] if cell.get("t") == "s" else value.text
        rows.append(row)
    expected = {"A": "Date", "B": "Closing Price", "C": "Ounces of Gold per Share",
                "D": "NAV/Share at 10:30am NYT", "E": "Indicative Price per Share at 4:15pm NYT",
                "F": "Mid point of bid/ask spread at 4:15pm NYT"}
    if not rows or any(rows[0].get(k) != label for k, label in expected.items()):
        raise ValueError("GLD archive valuation clocks/header changed")
    dated = []
    for row in rows[1:]:
        try:
            date = datetime.strptime(row.get("A", ""), "%d-%b-%Y").date()
        except ValueError:
            continue
        if date <= now.date():
            dated.append((date, row))
    if not dated:
        raise ValueError("gold archive has no point-in-time observation")
    date, row = max(dated, key=lambda item: item[0])
    if (now.date() - date).days > 7:
        raise ValueError("gold tracking archive is stale")
    values = {k: float(row[k]) for k in ("B", "C", "D", "E", "F", "G")}
    if any(not math.isfinite(v) for v in values.values()) or any(values[k] <= 0 for k in ("B", "C", "D", "E", "F")):
        raise ValueError("invalid gold archive value")
    calculated = 100 * (values["F"] / values["E"] - 1)
    if abs(calculated - values["G"]) > .02:
        raise ValueError("same-clock gold premium does not reconcile")
    return {"as_of": date.isoformat(), "close_usd": values["B"], "ounces_per_share": values["C"],
        "nav_morning_usd": values["D"], "indicative_value_1615_usd": values["E"],
        "midpoint_1615_usd": values["F"], "reported_premium_discount_pct": values["G"],
        "calculated_premium_discount_pct": calculated, "status": "RECONCILED_SAME_CLOCK",
        "basis": "NAV_1030_NY_IS_NOT_IIV_1615_NY; PREMIUM_USES_MIDPOINT_AND_IIV_1615",
        "source_url": GLD_ARCHIVE_URL, "document_sha256": hashlib.sha256(content).hexdigest(),
        "limitation": "Issuer bullion backing and tracking evidence, not an independent vault audit or spot-price feed"}


def parse_kmlm_holdings(content: str, *, nav: float, now: datetime, source_url: str) -> dict[str, Any]:
    rows = list(csv.reader(StringIO(content.lstrip("\ufeff"))))
    if not rows or rows[0][0] != "KMLM Holdings" or len(rows) > 250:
        raise ValueError("KMLM inventory identity/size invalid")
    date = datetime.strptime(rows[0][1], "As of %Y-%m-%d").date()
    if not 0 <= (now.date() - date).days <= 7 or not math.isfinite(nav) or nav <= 0:
        raise ValueError("KMLM inventory date or net assets invalid")
    required = {"Company Name", "% of Net Assets", "Ticker", "Type", "Shares Held", "Market Value($)", "Notional Value($)"}
    if len(rows) < 2 or not required.issubset(rows[1]):
        raise ValueError("KMLM inventory columns missing")
    headers = rows[1]; parsed = []; seen = set()
    for row in rows[2:]:
        if not any(row):
            continue
        if len(row) != len(headers):
            raise ValueError("KMLM inventory row truncated")
        data = dict(zip(headers, row)); kind = data["Type"]
        if kind not in {"Future", "Cash", "Treasury Bill", "Currency"}:
            raise ValueError("KMLM unknown instrument type")
        value, notional, shares = [float(data[k].replace(",", "")) for k in ("Market Value($)", "Notional Value($)", "Shares Held")]
        if not all(math.isfinite(v) for v in (value, notional, shares)):
            raise ValueError("KMLM nonfinite inventory")
        symbol = data["Ticker"].strip(); bucket = None
        identity = (kind, symbol or data["Company Name"])
        if identity in seen or (kind != "Future" and notional != 0):
            raise ValueError("KMLM duplicate holding or disguised derivative notional")
        seen.add(identity)
        if kind == "Future":
            if shares * notional <= 0:
                raise ValueError("KMLM futures direction does not reconcile")
            if re.match(r"^(SF|JY|EC|CD|BP|AD)", symbol): bucket = "currencies"
            elif re.match(r"^(UXY|G\s|RX|JB|CN)", symbol): bucket = "government_bonds"
            elif re.match(r"^(NG|C\s|W\s|SB|GC|CL|HO|XB|LC|S\s|HG)", symbol): bucket = "commodities"
            else: raise ValueError("KMLM future not covered by the verified non-equity mandate")
        ratio = 100 * (notional if kind == "Future" else value) / nav
        if kind != "Future" and abs(100 * value / nav - float(data["% of Net Assets"])) > .02:
            raise ValueError("KMLM collateral weight/NAV mismatch")
        parsed.append({"ticker": symbol, "name": data["Company Name"], "as_of": date.isoformat(),
            "instrument_type": "FUTURES_NOTIONAL" if kind == "Future" else "CASH_SECURITY",
            "weight_pct": ratio, "notional_usd": notional, "market_value_usd": value, "basket": bucket})
    futures = [r for r in parsed if r["instrument_type"] == "FUTURES_NOTIONAL"]
    collateral = sum(r["market_value_usd"] for r in parsed) / nav
    gross, net = sum(abs(r["weight_pct"]) for r in futures), sum(r["weight_pct"] for r in futures)
    if len(futures) < 22 or not .98 <= collateral <= 1.02 or not 0 < gross <= 2000:
        raise ValueError("KMLM inventory incomplete or economically inconsistent")
    buckets = {b: {"gross_pct_nav": sum(abs(r["weight_pct"]) for r in futures if r["basket"] == b),
                   "net_pct_nav": sum(r["weight_pct"] for r in futures if r["basket"] == b)}
               for b in ("commodities", "currencies", "government_bonds")}
    return {"as_of": date.isoformat(), "source_url": source_url, "holdings": parsed,
        "holding_count": len(parsed), "net_assets_usd": nav, "gross_futures_notional_pct": gross,
        "net_futures_notional_pct": net, "baskets": buckets, "scope": "SIGNED_DERIVATIVE_AND_COLLATERAL_INVENTORY",
        "basis": "SIGNED_FUTURES_NOTIONAL_NOT_CAPITAL_WEIGHT; COLLATERAL_NOT_ADDED_TO_GROSS_NOTIONAL",
        "document_sha256": hashlib.sha256(content.encode()).hexdigest()}


def kmlm_risk_statistics(profile, *, now, histories=None):
    """A dated descriptive return diagnostic; never a guaranteed portfolio hedge."""
    import numpy as np
    if histories is None:
        import yfinance as yf
        histories = {t: yf.Ticker(t).history(period="1y", auto_adjust=False, actions=True, timeout=15)
                     for t in ("KMLM", "IVV")}
    issuer = profile.get("distributions") or {}
    returns = {}
    corrections = []
    for ticker in ("KMLM", "IVV"):
        frame = histories[ticker].copy()
        if not {"Close", "Dividends", "Stock Splits"}.issubset(frame.columns):
            raise ValueError("Risk history omits required close/action fields")
        frame = frame.loc[[i.date() < now.date() for i in frame.index]]
        if len(frame) < 181 or (frame["Stock Splits"] != 0).any():
            raise ValueError("Insufficient completed unsplit risk-history observations")
        if ticker == "KMLM":
            for index, amount in frame["Dividends"].items():
                official = issuer.get(index.date().isoformat())
                if amount and official is None:
                    raise ValueError("KMLM distribution is not verified against the issuer")
                if official is not None:
                    if abs(float(amount) - official) > .01:
                        raise ValueError("Material KMLM distribution contradiction")
                    if float(amount) != official:
                        corrections.append({"date": index.date().isoformat(), "vendor": float(amount), "issuer": official})
                    frame.loc[index, "Dividends"] = official
        if (frame.Close <= 0).any() or not np.isfinite(frame.Close).all():
            raise ValueError("Invalid close in risk history")
        series = (frame.Close + frame.Dividends) / frame.Close.shift(1) - 1
        series.index = [i.date().isoformat() for i in series.index]
        returns[ticker] = series
    aligned = returns["KMLM"].rename("fund").to_frame().join(returns["IVV"].rename("benchmark"), how="inner").dropna()
    if len(aligned) < 180 or (now.date() - datetime.fromisoformat(aligned.index[-1]).date()).days > 7:
        raise ValueError("Risk history stale or poorly aligned")
    if not np.isfinite(aligned.to_numpy()).all() or (aligned <= -1).any().any():
        raise ValueError("Invalid aligned return series")
    wealth = np.r_[1.0, np.cumprod(1 + aligned.fund.to_numpy())]
    correlation = float(aligned.fund.corr(aligned.benchmark))
    if not math.isfinite(correlation):
        raise ValueError("Undefined historical correlation")
    return {"as_of": aligned.index[-1], "window_start": aligned.index[0], "observation_count": len(aligned),
        "equity_correlation": correlation, "equity_benchmark": "IVV_NOT_ACTUAL_PORTFOLIO",
        "max_drawdown_pct": float(100 * np.min(wealth / np.maximum.accumulate(wealth) - 1)),
        "volatility_pct": float(100 * aligned.fund.std(ddof=1) * math.sqrt(252)),
        "distribution_corrections": corrections, "basis": "DERIVED_TOTAL_RETURN_CLOSE_PLUS_DISTRIBUTIONS; NO_PREDICTION_OR_GUARANTEE",
        "source_url": "https://finance.yahoo.com/quote/KMLM/history/",
        "input_sources": ["https://finance.yahoo.com/quote/KMLM/history/", "https://finance.yahoo.com/quote/IVV/history/", FUND_ISSUERS["KMLM"]],
        "source_span": "Daily completed KMLM/IVV close-plus-distribution returns; KMLM distributions reconciled to issuer; no future bars"}


def fetch_fund_profile(ticker: str, *, now: datetime,
                       session: Any = requests) -> dict[str, Any]:
    """Fetch a bounded, first-party fund page and retain attributable facts."""
    symbol = ticker.upper()
    url = FUND_ISSUERS[symbol]
    response = session.get(url, timeout=20, headers={
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36"
        ),
        "X-Research-Client": "PortfolioStrategyOS/1.0",
        "Accept": "text/html,application/xhtml+xml",
    })
    response.raise_for_status()
    if len(response.content) > 8_000_000:
        raise ValueError("issuer profile response is unexpectedly large")
    root = html.fromstring(response.content)
    title_and_meta = " ".join(
        str(value) for value in root.xpath(
            "//title/text() | //meta[@name='description']/@content | "
            "//meta[@property='og:title']/@content | "
            "//meta[@property='og:description']/@content"
        ) if value
    )
    embedded: dict[str, Any] = {}
    embedded_nodes = root.xpath("//*[@data-vgn-funds-profile]")
    if embedded_nodes:
        try:
            candidate = json.loads(
                embedded_nodes[0].get("data-vgn-funds-profile") or "{}"
            )
            if isinstance(candidate, dict):
                embedded = candidate
        except (TypeError, ValueError, json.JSONDecodeError):
            embedded = {}
    for node in root.xpath("//script|//style|//noscript"):
        node.drop_tree()
    text = " ".join(" ".join(root.xpath("//body//text()")).split())
    identity_text = f"{title_and_meta} {text}"
    dashboard = embedded.get("dashboard") if isinstance(
        embedded.get("dashboard"), dict
    ) else {}
    overview = embedded.get("overview") if isinstance(
        embedded.get("overview"), dict
    ) else {}
    content = embedded.get("content") if isinstance(
        embedded.get("content"), dict
    ) else {}
    portfolio = embedded.get("portfolioComposition") if isinstance(
        embedded.get("portfolioComposition"), dict
    ) else {}
    embedded_ticker = str(dashboard.get("ticker") or "").upper()
    if embedded_ticker:
        identity_valid = embedded_ticker == symbol
    else:
        identity_valid = (
            symbol.casefold() in identity_text.casefold()
            and len(identity_text) >= 80
        )
    if not identity_valid:
        raise ValueError("issuer profile does not identify the requested fund")
    expense = None
    expense_as_of = None
    embedded_expense = dashboard.get("expenseRatio") or overview.get("expenseRatio")
    if embedded_expense is not None:
        try:
            expense = float(str(embedded_expense).replace("%", "").strip())
        except ValueError:
            expense = None
    embedded_expense_date = (
        dashboard.get("expenseRatioAsOfDate")
        or overview.get("expenseRatioAsOfDate")
    )
    if embedded_expense_date:
        expense_as_of = _as_of_date(str(embedded_expense_date))
    for pattern in (
        r"(?:Net\s+)?Expense Ratio\s*:?\s*([0-9]+(?:\.[0-9]+)?)%",
        r"Total Expense Ratio\s*([0-9]+(?:\.[0-9]+)?)%",
        r"Gross Expense Ratio.{0,350}?([0-9]+(?:\.[0-9]+)?)%",
    ):
        if expense is not None:
            break
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            expense = float(match.group(1))
            break
    embedded_strategy = str(
        content.get("strategy") or content.get("productSummary") or ""
    )
    if embedded_strategy:
        strategy_span = " ".join(
            html.fromstring(f"<div>{embedded_strategy}</div>").text_content().split()
        )[:1800]
    else:
        lowered = text.casefold()
        symbol_index = max(lowered.find(symbol.casefold()), 0)
        candidates = sorted(
            match.start()
            for term in (
                "investment case", "investment objective",
                "investment strategy", "fund overview",
            )
            for match in re.finditer(re.escape(term), lowered)
        )
        strategy_index = next(
            (index for index in candidates if index >= symbol_index),
            candidates[0] if candidates else symbol_index,
        )
        strategy_span = text[strategy_index:strategy_index + 1800]
    expense_span = None
    expense_source_url = url
    if expense is not None:
        match = re.search(
            r".{0,80}(?:Net\s+)?Expense Ratio\s*[0-9]+(?:\.[0-9]+)?%.{0,160}",
            text, flags=re.IGNORECASE,
        )
        expense_span = match.group(0) if match else (
            f"Expense Ratio {expense}%"
            + (f" as of {expense_as_of}" if expense_as_of else "")
        )
    if symbol == 'CIBR' and expense is None:
        prospectus_url = 'https://www.sec.gov/Archives/edgar/data/1364608/000144554626000842/etf2_497k.htm'
        prospectus = session.get(prospectus_url, timeout=20, headers={
            'User-Agent': 'PortfolioStrategyOS public fund research contact portfolio-os@example.com'})
        prospectus.raise_for_status()
        if len(prospectus.content) > 2_000_000:
            raise ValueError('Unexpected fund prospectus size')
        document = html.fromstring(prospectus.content)
        prose = ' '.join(document.text_content().split())
        dated = _as_of_date('February 2, 2026') if 'February 2, 2026' in prose else None
        if symbol in prose and dated and 0 <= (now.date() - datetime.fromisoformat(dated).date()).days <= 370:
            for row in document.xpath('//tr'):
                span = ' '.join(row.text_content().split())
                match = re.fullmatch(r'Total Annual Fund Operating Expenses\s+([0-9.]+)%', span)
                if match:
                    expense, expense_as_of, expense_span = float(match.group(1)), dated, span
                    expense_source_url = prospectus_url
                    break
    equity_characteristics = (
        (portfolio.get("characteristics") or {}).get("equityCharacteristic") or {}
    )
    fund_characteristics = equity_characteristics.get("fund") or {}
    valuation_as_of = _as_of_date(str(
        equity_characteristics.get("asOfDate")
        or fund_characteristics.get("priceEarningsRatioDate")
        or ""
    ))

    def numeric_metric(key: str) -> float | None:
        value = fund_characteristics.get(key)
        if value is None:
            return None
        match = re.search(r"-?[0-9]+(?:\.[0-9]+)?", str(value).replace(",", ""))
        return float(match.group(0)) if match else None

    valuation_metrics = {
        "price_earnings_ratio": numeric_metric("priceEarningsRatio"),
        "price_book_ratio": numeric_metric("priceBookRatio"),
        "earnings_growth_rate_pct": numeric_metric("earningsGrowthRate"),
        "return_on_equity_pct": numeric_metric("returnOnEquity"),
    }
    valuation_metrics = {
        key: value for key, value in valuation_metrics.items() if value is not None
    }
    foreign_weight = numeric_metric('foreignHolding')
    foreign_date = _as_of_date(str(fund_characteristics.get('foreignHoldingDate') or ''))
    foreign_allocation = ({'weight_pct': foreign_weight, 'as_of': foreign_date, 'source_url': url,
                           'basis': 'OFFICIAL_ISSUER_FOREIGN_HOLDINGS_AGGREGATE'}
                          if foreign_weight is not None and 0 <= foreign_weight <= 100 and foreign_date else None)
    weighted = portfolio.get("weightedExposures") or {}
    allocations = {}
    for output_key, input_key in (("countries", "markets"), ("sectors", "sectorExposure")):
        section = weighted.get(input_key) or {}
        if section.get("isavailable") is not True:
            continue
        try:
            weights = {str(row["name"]): float(str(row["value"]).replace("%", ""))
                       for row in section.get("exposure") or section.get("long") or []}
        except (KeyError, TypeError, ValueError):
            continue
        date = _as_of_date(str(section.get("asOfDate") or weighted.get("asOfDate") or ""))
        if date and weights and all(0 <= v <= 100 for v in weights.values()) and 95 <= sum(weights.values()) <= 105:
            allocations[output_key] = {"as_of": date, "weights_pct": weights,
                                       "source_url": url, "basis": "OFFICIAL_ISSUER_AGGREGATE"}
    valuation_spans: dict[str, str] = {}
    if symbol == "CIBR":
        industry = re.search(r"Top Industry Exposure\s*\(as of\s*(\d{1,2}/\d{1,2}/\d{4})\)\s*(.*?)Hypothetical Growth", text, re.I)
        if industry:
            dated_industry = _as_of_date(industry.group(1))
            pairs = re.findall(r"([A-Za-z][A-Za-z /&-]*?)\s+(\d+(?:\.\d+)?)%", industry.group(2))
            weights = {name.strip(): float(value) for name, value in pairs}
            if dated_industry and weights and 95 <= sum(weights.values()) <= 105:
                allocations['sectors'] = {'as_of': dated_industry, 'weights_pct': weights,
                    'source_url': url, 'basis': 'OFFICIAL_ISSUER_AGGREGATE', 'classification': 'ISSUER_INDUSTRY_NOT_EXACT_FACTOR'}
        dated_match = re.search(r"Fund Characteristics\s*\(as of\s*(\d{1,2}/\d{1,2}/\d{4})\)", text, re.I)
        dated = _as_of_date(dated_match.group(1)) if dated_match else None
        if dated and 0 <= (now.date() - datetime.fromisoformat(dated).date()).days <= 65:
            tables = root.xpath("//table[contains(@id,'FundCharacteristics_')]")
            labels = {"Price/Earnings": "price_earnings_ratio", "Price/Book": "price_book_ratio",
                      "Price/Cash Flow": "price_cash_flow_ratio", "Price/Sales": "price_sales_ratio"}
            for table in tables:
                for row in table.xpath(".//tr"):
                    cells = [" ".join(c.text_content().split()) for c in row.xpath("./td|./th")]
                    if len(cells) == 2 and cells[0] in labels and re.fullmatch(r"\d+(?:\.\d+)?", cells[1]):
                        metric = labels[cells[0]]
                        valuation_metrics[metric] = float(cells[1])
                        valuation_spans[metric] = f"{cells[0]} {cells[1]}; fund characteristics as of {dated}"
                if valuation_metrics:
                    valuation_as_of = dated
    if symbol in {"XLV", "XAR"}:
        for section in root.xpath("//section[@data-fundcomponent]"):
            heading = " ".join(section.xpath("./h2/text()"))
            if "Fund Characteristics" not in heading:
                continue
            dated = _as_of_date(" ".join(section.xpath("./h2//span[@class='date']/text()")))
            if not dated or not 0 <= (now.date() - datetime.fromisoformat(dated).date()).days <= 14:
                continue
            labels = {"Price/Earnings Ratio FY1": "price_earnings_ratio",
                      "Price/Book Ratio": "price_book_ratio",
                      "Est. 3-5 Year EPS Growth": "earnings_growth_rate_pct"}
            for tr in section.xpath(".//table//tr"):
                label = " ".join(" ".join(tr.xpath("./th/text()")).split())
                raw = " ".join(tr.xpath("./td//text()"))
                metric = labels.get(label)
                match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)%?\s*", raw)
                if metric and match:
                    valuation_metrics[metric] = float(match.group(1))
                    valuation_spans[metric] = f"{label}: {raw.strip()}; as of {dated}"
            if valuation_metrics:
                valuation_as_of = dated
            break
    if symbol == "IVV" and not valuation_metrics:
        for label, metric in (("P/E Ratio", "price_earnings_ratio"),
                              ("P/B Ratio", "price_book_ratio")):
            match = re.search(
                rf"\b{re.escape(label)}\s+(\d+(?:\.\d+)?)\s+as of\s+"
                r"([A-Z][a-z]{2} \d{1,2}, \d{4})\b",
                text,
            )
            if not match:
                continue
            dated = datetime.strptime(match.group(2), "%b %d, %Y").date()
            if not 0 <= (now.date() - dated).days <= 14:
                continue
            if valuation_as_of and valuation_as_of != dated.isoformat():
                continue
            valuation_as_of = dated.isoformat()
            valuation_metrics[metric] = float(match.group(1))
            valuation_spans[metric] = match.group(0)
    yield_match = re.search(
        r"(?:30\s*Day\s*SEC\s*Yield|30-Day\s*SEC\s*Yield|SEC\s*Yield)"
        r"\s*(?:\([^)]*\)\s*)?([0-9]+(?:\.[0-9]+)?)%", text, re.I,
    )
    if symbol in {"XLV", "XAR", "GLDM", "GLD"}:
        key_features = text.find("Key Features")
        if key_features >= 0:
            strategy_span = text[key_features:key_features + 1600]
    elif symbol in {"IVV", "SGOV"} and re.search(r"seeks|track|exposure", title_and_meta, re.I):
        strategy_span = title_and_meta[:1600]
    nav_match = re.search(r"\bNAV\s+NAV.{0,350}?\$([\d,]+(?:\.\d+)?)\s+as of\s+([A-Z][a-z]{2} \d{1,2},? \d{4})", text)
    nav = {"value_usd": float(nav_match.group(1).replace(",", "")), "as_of": _as_of_date(nav_match.group(2)),
           "basis": "OFFICIAL_NAV_NOT_CURRENT_INTRADAY_PRICE"} if nav_match else None
    if nav and symbol in {"GLD", "GLDM"}:
        premium = re.search(r"Premium/Discount\s+Premium/Discount.{0,650}?\)\.?\s*(-?\d+(?:\.\d+)?)%", text)
        if premium:
            nav["issuer_reported_premium_discount_pct"] = float(premium[1])
            nav["premium_source_span"] = premium[0]
    strategy_exposure = None
    strategy_exposure_error = None
    risk_statistics = None
    fixed_income = {}
    gold_trust_structure = None
    distributions = {}
    if symbol == "KMLM":
        for table in root.xpath("//table"):
            rows = table.xpath(".//tr")
            for i, row in enumerate(rows):
                headers = [" ".join(c.text_content().split()) for c in row.xpath("./td|./th")]
                if "Ex-Date" not in headers or "Amount" not in headers:
                    continue
                for item in rows[i + 1:]:
                    cells = [" ".join(c.text_content().split()) for c in item.xpath("./td|./th")]
                    if len(cells) == len(headers):
                        date = _as_of_date(cells[headers.index("Ex-Date")])
                        if date and date <= now.date().isoformat():
                            distributions[date] = float(cells[headers.index("Amount")].replace("$", "").replace(",", ""))
        quote = re.search(r"NAV as of\s*(\d{2}/\d{2}/\d{4})\s*\$([\d.]+)", text)
        market = re.search(r"Market Price\s*\$([\d.]+)", text)
        assets = re.search(r"Net Assets\s*\$([\d,]+)", text)
        link = next((urljoin(url, a.get("href")) for a in root.xpath("//a[@href]")
                     if re.fullmatch(r"https://kraneshares\.com/csv/\d{2}_\d{2}_\d{4}_kmlm_holdings\.csv",
                                     urljoin(url, a.get("href")))), "")
        try:
            if not quote or not market or not assets or not link:
                raise ValueError("KMLM dated NAV, price or full inventory link missing")
            dated = _as_of_date(quote[1]); nav_value = float(quote[2])
            if not dated or not 0 <= (now.date() - datetime.fromisoformat(dated).date()).days <= 7:
                raise ValueError("KMLM NAV stale or future-dated")
            inventory_response = session.get(link, timeout=20, headers={"User-Agent": "Mozilla/5.0 PortfolioStrategyOS/1.0"})
            inventory_response.raise_for_status()
            if len(inventory_response.content) > 1_000_000:
                raise ValueError("KMLM inventory exceeds limit")
            strategy_exposure = parse_kmlm_holdings(inventory_response.text, nav=float(assets[1].replace(",", "")), now=now, source_url=link)
            if strategy_exposure["as_of"] != dated:
                raise ValueError("KMLM NAV and inventory dates differ")
            nav = {"value_usd": nav_value, "as_of": dated, "issuer_market_price_usd": float(market[1]),
                "premium_discount_pct": 100 * (float(market[1]) / nav_value - 1),
                "basis": "ISSUER_SAME_DATE_NAV_AND_MARKET_CLOSE; NOT_REALTIME_EXECUTION_QUOTE"}
        except (ValueError, requests.RequestException) as exc:
            strategy_exposure = None
            strategy_exposure_error = str(exc)[:160]
    if symbol == "GLD":
        custody = re.search(r"Gold Custodians.{0,250}?HSBC Bank plc and JPMorgan Chase Bank, N\.A\.", text)
        if custody:
            gold_trust_structure = {
                "custodians": ["HSBC Bank plc", "JPMorgan Chase Bank, N.A."],
                "source_span": custody[0], "source_url": url,
                "basis": "ISSUER_STATED_CUSTODIANS_NOT_INDEPENDENT_CUSTODY_AUDIT"}
        try:
            archive = session.get(GLD_ARCHIVE_URL, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            archive.raise_for_status()
            tracking = parse_gld_tracking_archive(archive.content, now=now)
            gold_trust_structure = {**(gold_trust_structure or {}), "tracking": tracking}
            nav = {"value_usd": tracking["nav_morning_usd"], "as_of": tracking["as_of"],
                   "valuation_clock": "10:30 America/New_York", "premium_clock": "16:15 America/New_York",
                   "basis": tracking["basis"], "tracking": tracking}
        except (ValueError, KeyError, zipfile.BadZipFile, ET.ParseError, requests.RequestException) as exc:
            nav = {**(nav or {}), "comparison_status": "UNVERIFIED_CLOCKS", "tracking_error": type(exc).__name__}
    if symbol == "VGIT":
        price_data = embedded.get("price") or dashboard
        bond_data = ((portfolio.get("characteristics") or {}).get("fixedIncomeCharacteristic") or {}).get("fund") or {}
        for key, raw, date in (
                ("sec_yield_pct", price_data.get("secYield"), price_data.get("secYieldAsOfDate")),
                ("duration_years", bond_data.get("averageDuration"), bond_data.get("averageDurationDate")),
                ("yield_to_maturity_pct", bond_data.get("yieldToMaturity"), bond_data.get("yieldToMaturityDate"))):
            value = re.search(r"\d+(?:\.\d+)?", str(raw or ""))
            dated = _as_of_date(str(date or ""))
            if value and dated and 0 <= (now.date() - datetime.fromisoformat(dated).date()).days <= 65:
                fixed_income[key] = {"value": float(value[0]), "as_of": dated,
                    "source_span": f"{key}={raw}; as of {date}", "basis": "ISSUER_BOND_CHARACTERISTIC_NOT_GUARANTEED_RETURN"}
    if symbol in {"RSST", "DBMF"}:
        try:
            strategy_exposure = parse_futures_holdings(symbol, response.content, now=now)
        except ValueError as exc:
            strategy_exposure_error = str(exc)[:160]
    if symbol == "DBMF":
        match = re.search(r"Key Statistics as of\s*\((\d{1,2}/\d{1,2}/\d{4})\).*?Volatility ([\d.]+)%.*?Max Drawdown (-?[\d.]+)%.*?Beta to S&P500 (-?[\d.]+)", text)
        if match:
            risk_statistics = {"as_of": _as_of_date(match.group(1)), "volatility_pct": float(match.group(2)),
                "max_drawdown_pct": float(match.group(3)), "equity_beta": float(match.group(4)),
                "basis": "ISSUER_HISTORICAL_STATISTICS_NOT_FORECAST_OR_CORRELATION",
                "source_url": url, "source_span": match.group(0)}
            if not 0 <= (now.date() - datetime.fromisoformat(risk_statistics["as_of"]).date()).days <= 120:
                risk_statistics = None
    return {
        "ticker": symbol,
        "source_url": url,
        "retrieved_at": now.isoformat(timespec="seconds"),
        "source_as_of": now.date().isoformat(),
        "expense_ratio_pct": expense,
        "expense_as_of": expense_as_of,
        "expense_source_span": expense_span,
        "expense_source_url": expense_source_url,
        "strategy_source_span": strategy_span,
        "valuation_as_of": valuation_as_of,
        "valuation_metrics": valuation_metrics,
        "valuation_source_spans": valuation_spans,
        "yield_pct": float(yield_match.group(1)) if yield_match else None,
        "official_allocations": allocations,
        "foreign_allocation": foreign_allocation,
        "nav": nav,
        "strategy_exposure": strategy_exposure,
        "strategy_exposure_error": strategy_exposure_error,
        "risk_statistics": risk_statistics,
        "fixed_income": fixed_income,
        **({"distributions": distributions} if distributions else {}),
        **({"gold_trust_structure": gold_trust_structure} if gold_trust_structure else {}),
    }


def _persist_fund_profile_evidence(conn: Any, profile: dict[str, Any], *,
                                   now: datetime) -> list[str]:
    if conn is None:
        return []
    symbol = str(profile["ticker"]).upper()
    rows = [opportunity_evidence.make_evidence(
        ticker=symbol, metric="fund_strategy_profile", scope="product",
        value={"strategy": profile["strategy_source_span"][:1000]},
        source_document=profile["source_url"],
        source_timestamp=profile["source_as_of"], source_type="company_ir",
        source_section="Official issuer fund page",
        source_span=profile["strategy_source_span"][:1800],
        confidence="HIGH", extraction_method="issuer_page_deterministic",
        now=now,
    )]
    if profile.get("expense_ratio_pct") is not None:
        rows.append(opportunity_evidence.make_evidence(
            ticker=symbol, metric="expense_ratio", scope="product",
            value=float(profile["expense_ratio_pct"]), unit="percent",
            period=profile.get("expense_as_of") or profile["source_as_of"],
            source_document=profile.get("expense_source_url") or profile["source_url"],
            source_timestamp=profile.get("expense_as_of") or profile["source_as_of"],
            source_type="company_ir",
            source_section="Official issuer fund page",
            source_span=profile.get("expense_source_span"), confidence="HIGH",
            extraction_method="issuer_page_regex", now=now,
        ))
    for metric, value in (profile.get("valuation_metrics") or {}).items():
        rows.append(opportunity_evidence.make_evidence(
            ticker=symbol, metric=metric, scope="product",
            value=float(value), unit=(
                "percent" if metric.endswith("_pct") else "multiple"
            ),
            period=profile.get("valuation_as_of") or profile["source_as_of"],
            source_document=profile["source_url"],
            source_timestamp=(
                profile.get("valuation_as_of") or profile["source_as_of"]
            ),
            source_type="company_ir",
            source_section="Official issuer fund characteristics",
            source_span=(profile.get("valuation_source_spans") or {}).get(metric) or (
                f"{metric}={value}; as of "
                f"{profile.get('valuation_as_of') or profile['source_as_of']}"
            ),
            confidence="HIGH", extraction_method=(
                "issuer_page_dated_metric" if (profile.get("valuation_source_spans") or {}).get(metric)
                else "issuer_embedded_product_data"
            ),
            now=now,
        ))
    evidence_ids = []
    custody = profile.get("gold_trust_structure") or {}
    if custody:
        rows.append(opportunity_evidence.make_evidence(ticker=symbol, metric="gold_custodian_structure", scope="product",
            value=custody, source_document=profile["source_url"], source_timestamp=profile["source_as_of"],
            source_type="company_ir", source_section="Official gold custodians", source_span=custody.get("source_span") or str(custody.get("tracking")),
            confidence="HIGH", extraction_method="issuer_page_deterministic", now=now))
    tracking = ((profile.get("gold_trust_structure") or {}).get("tracking") or {})
    if tracking:
        rows.append(opportunity_evidence.make_evidence(ticker=symbol, metric="gold_same_clock_tracking", scope="product",
            value=tracking, source_document=tracking["source_url"], source_timestamp=tracking["as_of"],
            source_type="company_ir", source_section="Dated GLD archive, 10:30 NAV versus 16:15 IIV/midpoint",
            source_span=json.dumps(tracking, sort_keys=True), confidence="HIGH", extraction_method="issuer_archive_ooxml", now=now))
    if profile.get("nav") and symbol == "KMLM":
        rows.append(opportunity_evidence.make_evidence(ticker=symbol, metric="fund_nav_and_market_price", scope="product",
            value=profile["nav"], source_document=profile["source_url"], source_timestamp=profile["nav"]["as_of"],
            source_type="company_ir", source_section="Dated issuer daily NAV and price", source_span=json.dumps(profile["nav"], sort_keys=True),
            confidence="HIGH", extraction_method="issuer_dated_table", now=now))
    for metric, fact in (profile.get("fixed_income") or {}).items():
        rows.append(opportunity_evidence.make_evidence(ticker=symbol, metric=metric, scope="product",
            value=fact["value"], unit="years" if metric.endswith("years") else "percent",
            period=fact["as_of"], source_document=profile["source_url"], source_timestamp=fact["as_of"],
            source_type="company_ir", source_section="Official fixed income characteristics",
            source_span=fact["source_span"], confidence="HIGH", extraction_method="issuer_embedded_product_data", now=now))
    foreign = profile.get('foreign_allocation') or {}
    if foreign.get('basis') == 'OFFICIAL_ISSUER_FOREIGN_HOLDINGS_AGGREGATE':
        rows.append(opportunity_evidence.make_evidence(ticker=symbol, metric='foreign_holdings_pct', scope='product',
            value=foreign['weight_pct'], unit='percent', period=foreign['as_of'],
            source_document=foreign['source_url'], source_timestamp=foreign['as_of'], source_type='company_ir',
            source_section='Official fund equity characteristics',
            source_span=f"foreignHolding={foreign['weight_pct']}%; foreignHoldingDate={foreign['as_of']}",
            confidence='HIGH', extraction_method='issuer_embedded_product_data', now=now))
    exposure = profile.get("strategy_exposure") or {}
    statistics = profile.get("risk_statistics") or {}
    for metric, value, date, span in (
        ("gross_futures_notional_pct", exposure.get("gross_futures_notional_pct"), exposure.get("as_of"), exposure.get("basis")),
        ("net_futures_notional_pct", exposure.get("net_futures_notional_pct"), exposure.get("as_of"), exposure.get("basis")),
        ("historical_max_drawdown_pct", statistics.get("max_drawdown_pct"), statistics.get("as_of"), statistics.get("source_span")),
        ("historical_equity_beta", statistics.get("equity_beta"), statistics.get("as_of"), statistics.get("source_span")),
        ("historical_equity_correlation", statistics.get("equity_correlation"), statistics.get("as_of"), statistics.get("source_span")),
    ):
        if value is not None and date:
            rows.append(opportunity_evidence.make_evidence(ticker=symbol, metric=metric, scope="product",
                value=value, period=date, unit="ratio" if metric.endswith(("beta", "correlation")) else "percent",
                source_document=(statistics.get("source_url") if metric.startswith("historical_") else None) or profile["source_url"], source_timestamp=date, source_type="company_ir",
                source_section="Official signed futures inventory / historical statistics",
                source_span=f"{metric}={value}; as of {date}; {span}", confidence="HIGH",
                extraction_method="issuer_dated_table", now=now))
    for row in rows:
        row.update(source_tier="TIER_1", evidence_kind="FACT",
                   provenance_status="VERIFIED")
        if row.get("metric", "").startswith("historical_") and statistics.get("basis", "").startswith("DERIVED_TOTAL_RETURN"):
            row.update(source_tier="TIER_2", evidence_kind="DERIVED_FACT", source_type="market_metadata")
        db.save_opportunity_evidence(conn, row)
        evidence_ids.append(row["evidence_id"])
    return evidence_ids


def _fact_status(facts: dict[str, Any] | None, now: datetime,
                 max_age_days: float) -> str:
    if not facts:
        return "MISSING"
    try:
        filed = datetime.fromisoformat(str(facts["filed_at"])).date()
    except (KeyError, TypeError, ValueError):
        return "UNVERIFIED_DATE"
    if filed > now.date() or (now.date() - filed).days > max_age_days:
        return "STALE"
    if facts.get("period_kind") in {None, "unknown", "mixed"}:
        return "PARTIAL"
    sources = facts.get("metric_sources") or {}
    revenue_source = sources.get("revenue") if isinstance(sources, dict) else None
    if facts.get("revenue") is None:
        return "PARTIAL"
    if isinstance(revenue_source, dict):
        if "aligned_with_revenue_period" not in revenue_source:
            return "PARTIAL"
        try:
            metric_filed = datetime.fromisoformat(str(revenue_source["filed"])).date()
        except (KeyError, TypeError, ValueError):
            return "PARTIAL"
        if (metric_filed > now.date()
                or (now.date() - metric_filed).days > max_age_days
                or not revenue_source.get("end")):
            return "STALE"
    return "CURRENT"


def _source_anchor(item: dict[str, Any]) -> dict[str, Any]:
    """Evaluate primary-source availability using the instrument's own data model."""
    if item.get("kind") == "EQUITY":
        if item.get("company_facts_status") == "CURRENT":
            return {"status": "READY", "basis": "CURRENT_SEC_COMPANY_FACTS"}
        if item.get("official_filing_seeds"):
            return {"status": "READY", "basis": "CURRENT_SEC_OFFICIAL_FILING"}
        if item.get("company_facts"):
            return {"status": "PARTIAL", "basis": "NONCURRENT_SEC_COMPANY_FACTS"}
        return {"status": "INSUFFICIENT", "basis": "NO_PRIMARY_COMPANY_SOURCE"}
    profile = item.get("fund_profile") or {}
    holdings_type = str(profile.get("holdings_type") or "")
    holdings = item.get("fund_holdings") or {}
    if holdings:
        return {
            "status": "READY",
            "basis": str(holdings.get("scope") or "DATED_ISSUER_HOLDINGS"),
            "as_of": holdings.get("as_of"),
        }
    if item.get("issuer_reference") and holdings_type in {
        "ACTIVE_FUTURES_OVERLAY", "ACTIVE_FUTURES_STRATEGY", "BULLION_INVENTORY",
    }:
        return {
            "status": "READY",
            "basis": f"ISSUER_MANDATE_{holdings_type}",
            "note": profile.get("holdings_note"),
        }
    if item.get("issuer_reference"):
        return {"status": "PARTIAL", "basis": "ISSUER_REFERENCE_WITHOUT_DATED_HOLDINGS"}
    return {"status": "INSUFFICIENT", "basis": "NO_ISSUER_PRIMARY_SOURCE"}


def _recent_yoy_quarters(rows: list[dict[str, Any]], *,
                         now: datetime) -> list[dict[str, Any]]:
    """Compare dated SEC quarters only; never reuse an older inflection as current."""
    latest_by_period: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("period_kind") != "quarter":
            continue
        end, filed = str(row.get("period_end") or ""), str(row.get("filed_at") or "")
        revenue = row.get("revenue")
        if (not end or not filed or end > now.date().isoformat()
                or filed > now.date().isoformat()
                or not isinstance(revenue, (int, float)) or revenue <= 0):
            continue
        previous = latest_by_period.get(end)
        if previous is None or filed > str(previous.get("filed_at") or ""):
            latest_by_period[end] = row
    ordered = sorted(latest_by_period.values(),
                     key=lambda row: str(row["period_end"]), reverse=True)
    output = []
    for current in ordered[:3]:
        current_end = datetime.fromisoformat(str(current["period_end"])).date()
        comparable = next((row for row in ordered[1:]
                           if row is not current
                           and row.get("fiscal_period") == current.get("fiscal_period")
                           and 350 <= (current_end - datetime.fromisoformat(
                               str(row["period_end"])).date()).days <= 380), None)
        if not comparable:
            continue
        current_revenue = float(current["revenue"])
        prior_revenue = float(comparable["revenue"])
        item = {
            "period_end": current["period_end"],
            "prior_period_end": comparable["period_end"],
            "filed_at": current["filed_at"],
            "prior_filed_at": comparable["filed_at"],
            "revenue_growth_yoy_pct": round(
                (current_revenue / prior_revenue - 1) * 100, 2),
            "revenue": current_revenue, "prior_revenue": prior_revenue,
        }
        if isinstance(current.get("net_income"), (int, float)):
            item["net_margin_pct"] = round(
                float(current["net_income"]) / current_revenue * 100, 2)
        if isinstance(comparable.get("net_income"), (int, float)):
            item["prior_net_margin_pct"] = round(
                float(comparable["net_income"]) / prior_revenue * 100, 2)
        output.append(item)
    return output


def parse_tsm_monthly_revenue(page: str, *, now: datetime,
                              year: int) -> list[dict[str, Any]]:
    """Read reported consolidated monthly revenue from TSMC Investor Relations."""
    root = html.fromstring(page)
    if f"{year} Monthly Revenue" not in root.text_content():
        raise ValueError("TSMC year identity mismatch")
    month_numbers = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sept": 9, "sep": 9, "oct": 10,
        "nov": 11, "dec": 12,
    }
    rows = []
    for tr in root.xpath("//table//tr"):
        cells = [" ".join(cell.text_content().split())
                 for cell in tr.xpath("./th|./td")]
        if len(cells) < 3:
            continue
        month = month_numbers.get(cells[0].strip(". ").casefold())
        if not month:
            continue
        try:
            revenue = float(cells[1].replace(",", ""))
            growth = float(cells[2].replace("%", ""))
        except ValueError:
            continue
        period = f"{year}-{month:02d}"
        if revenue > 0 and period <= now.strftime("%Y-%m"):
            rows.append({"period": period, "revenue_m_ntd": revenue,
                         "revenue_growth_yoy_pct": growth,
                         "source_span": " | ".join(cells[:3])})
    rows.sort(key=lambda item: item["period"], reverse=True)
    return rows[:3]


def fetch_tsm_monthly_revenue(*, now: datetime,
                              session: Any = requests) -> dict[str, Any]:
    for year in (now.year, now.year - 1):
        url = f"https://investor.tsmc.com/english/monthly-revenue/{year}"
        response = session.get(url, timeout=15, headers={
            "User-Agent": "PortfolioStrategyOS/1.0 CORE issuer research",
        })
        response.raise_for_status()
        if len(response.content) > 2_000_000:
            raise ValueError("TSMC monthly report unexpectedly large")
        rows = parse_tsm_monthly_revenue(response.text, now=now, year=year)
        if rows and (now.year - int(rows[0]["period"][:4])) * 12 + now.month - int(
                rows[0]["period"][5:]) <= 2:
            return {"ticker": "TSM", "source_url": url,
                    "retrieved_at": now.isoformat(timespec="seconds"),
                    "observations": rows}
    raise ValueError("TSMC has no recent official monthly revenue")


def parse_tsm_quarterly_results(page: str, *, year: int,
                                quarter: int, url: str) -> dict[str, Any]:
    """Extract only published results, not a future call announcement page."""
    root = html.fromstring(page)
    title = " ".join(root.xpath("//title/text()"))
    if f"{year} Q{quarter} Quarterly Results" not in title:
        raise ValueError("TSMC quarterly report identity mismatch")
    releases = [urljoin(url, link.get("href")) for link in root.xpath("//a[@href]")
                if "Earnings Release" in " ".join(link.text_content().split())]
    statements = [urljoin(url, link.get("href")) for link in root.xpath("//a[@href]")
                  if "Financial Statements" in " ".join(link.text_content().split())]
    if not releases or not releases[0].startswith("https://investor.tsmc.com/"):
        raise ValueError("TSMC quarterly earnings release not yet published")
    rows = {}
    for tr in root.xpath("//table//tr"):
        cells = [" ".join(cell.text_content().split())
                 for cell in tr.xpath("./th|./td")]
        if len(cells) < 4:
            continue
        label = cells[0].casefold()
        if "net revenue" in label:
            rows["revenue"] = cells
        elif "gross margin" in label:
            rows["gross_margin"] = cells
        elif "operating margin" in label:
            rows["operating_margin"] = cells
    if set(rows) != {"revenue", "gross_margin", "operating_margin"}:
        raise ValueError("TSMC quarterly result fields unavailable")
    try:
        actual_revenue = float(rows["revenue"][1].replace(",", ""))
        gross_margin = float(rows["gross_margin"][1].replace("%", ""))
        operating_margin = float(rows["operating_margin"][1].replace("%", ""))
        guidance = [float(value) for value in re.findall(
            r"\d+(?:\.\d+)?", rows["revenue"][3]
        )]
    except ValueError as exc:
        raise ValueError("TSMC quarterly figures are not numeric") from exc
    if (actual_revenue <= 0 or not 0 <= gross_margin <= 100
            or not 0 <= operating_margin <= 100 or len(guidance) != 2
            or guidance[0] <= 0 or guidance[1] < guidance[0]):
        raise ValueError("TSMC quarterly figures failed sanity checks")
    month = 3 * quarter
    period_end = f"{year}-{month:02d}-{calendar.monthrange(year, month)[1]}"
    return {
        "ticker": "TSM", "quarter": f"{year}Q{quarter}",
        "period_end": period_end, "source_url": url,
        "earnings_release_url": releases[0],
        "financial_statements_url": statements[0] if statements else None,
        "actual_revenue_usd_b": actual_revenue,
        "gross_margin_pct": gross_margin,
        "operating_margin_pct": operating_margin,
        "next_quarter_revenue_guidance_usd_b": guidance,
        "guidance_period": f"{year + (quarter == 4)}Q{quarter % 4 + 1}",
        "source_spans": {key: " | ".join(row) for key, row in rows.items()},
    }


def fetch_tsm_quarterly_results(*, now: datetime,
                                session: Any = requests) -> dict[str, Any]:
    current_quarter = (now.month - 1) // 3 + 1
    for year, quarters in ((now.year, range(current_quarter, 0, -1)),
                           (now.year - 1, range(4, 0, -1))):
        for quarter in quarters:
            url = (f"https://investor.tsmc.com/english/quarterly-results/"
                   f"{year}/q{quarter}")
            response = session.get(url, timeout=15, headers={
                "User-Agent": "PortfolioStrategyOS/1.0 CORE issuer research",
            })
            if response.status_code == 404:
                continue
            response.raise_for_status()
            if len(response.content) > 2_000_000:
                raise ValueError("TSMC quarterly page unexpectedly large")
            try:
                result = parse_tsm_quarterly_results(
                    response.text, year=year, quarter=quarter, url=url,
                )
            except ValueError:
                continue
            if (now.date() - datetime.fromisoformat(result["period_end"]).date()).days <= 180:
                return result
    raise ValueError("TSMC has no recent published quarterly results")


def collect(cfg: Any, conn: Any, tickers: list[str], *,
            refresh_sec: bool = False, include_news: bool = True,
            now: datetime | None = None, sec_refresh_limit: int | None = None,
            include_fund_holdings: bool = True, progress_callback=None,
            deadline_seconds: float | None = None) -> dict[str, Any]:
    """Collect bounded public evidence; all errors remain explicit data gaps."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    current = current.astimezone(timezone.utc)
    ordered = list(dict.fromkeys(str(ticker).upper() for ticker in tickers))
    unknown = set(ordered) - EQUITIES - set(FUND_ISSUERS)
    if unknown:
        raise ValueError(f"not an IG-QS instrument: {sorted(unknown)}")
    max_age = float(cfg.strategy["core_ig_qs"]["max_research_age_days"])
    if sec_refresh_limit is None:
        sec_refresh_limit = max(int(cfg.sec_companyfacts_cfg.get(
            "max_tickers_per_routine", len(EQUITIES)
        )), 0)
    records: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    deadline = time.perf_counter() + deadline_seconds if deadline_seconds else None
    refreshed = 0
    for ticker in ordered:
        item: dict[str, Any] = {
            "ticker": ticker, "kind": "EQUITY" if ticker in EQUITIES else "FUND",
            "sources": [], "news": [], "open_gaps": [],
        }
        if deadline is not None and time.perf_counter() >= deadline:
            item["open_gaps"] = ["SOURCE_REFRESH_DEFERRED_TIME_BUDGET"]
            item["research_completion_status"] = "DEFERRED"
            records[ticker] = item
            errors[ticker] = "SOURCE_REFRESH_DEFERRED_TIME_BUDGET"
            continue
        if ticker in EQUITIES:
            facts = sec_companyfacts.context_for(conn, [ticker]).get(ticker)
            state = _fact_status(facts, current, max_age)
            if refresh_sec and refreshed < max(sec_refresh_limit, 0):
                refreshed += 1
                try:
                    fetched = sec_companyfacts.fetch_ticker(cfg, ticker)
                    if fetched:
                        history = fetched.pop("_history", [])
                        for historical in history:
                            db.save_company_facts_snapshot(conn, historical)
                        db.save_company_facts_snapshot(conn, fetched)
                        facts = sec_companyfacts.context_for(conn, [ticker]).get(ticker)
                        state = _fact_status(facts, current, max_age)
                        item["company_facts_refresh_status"] = "LIVE_REFRESH_OK"
                    else:
                        errors[ticker] = "SEC mapping or Company Facts unavailable"
                        state = "REFRESH_FAILED_CACHED"
                        item["company_facts_refresh_status"] = "NO_SEC_FACTS_RESPONSE"
                except Exception as exc:
                    errors[ticker] = f"SEC {type(exc).__name__}"
                    state = "REFRESH_FAILED_CACHED"
                    item["company_facts_refresh_status"] = "SEC_REQUEST_FAILED"
            item["company_facts_status"] = state
            if facts:
                stored = db.latest_company_facts(conn, ticker)
                cik = str(stored["cik"] if stored else "").zfill(10)
                url = sec_filings.COMPANY_FACTS_URL.format(cik=cik) if cik.strip("0") else None
                item["company_facts"] = {
                    key: facts.get(key) for key in (
                        "filed_at", "period_start", "period_end", "period_kind",
                        "revenue", "net_income", "operating_cash_flow", "capex",
                        "free_cash_flow", "cash", "debt", "shares_outstanding",
                        "gross_margin", "operating_margin",
                    )
                }
                item["company_facts"]["metric_sources"] = {
                    key: dict(value)
                    for key, value in (facts.get("metric_sources") or {}).items()
                    if isinstance(value, dict)
                }
                for key in ("reconciliation_status", "debt_reconciliation"):
                    item["company_facts"][key] = facts.get(key) or {}
                item["company_facts"]["metrics_not_available_for_latest_period"] = [
                    metric for metric in ("net_income", "operating_cash_flow", "capex",
                                          "free_cash_flow", "cash", "debt")
                    if facts.get(metric) is None
                ]
                comparisons = _recent_yoy_quarters(
                    db.company_facts_history(conn, ticker, limit=80), now=current,
                )
                item["company_facts"]["recent_yoy_quarters"] = comparisons
                if url:
                    item["sources"].append({
                        "type": "SEC_COMPANY_FACTS", "url": url,
                        "published_at": facts.get("filed_at"),
                        "retrieved_at": current.isoformat(timespec="seconds"),
                        "status": state,
                    })
                    if comparisons:
                        newest = comparisons[0]
                        evidence = opportunity_evidence.make_evidence(
                            ticker=ticker, metric="revenue_growth_yoy",
                            scope="company", value=newest["revenue_growth_yoy_pct"],
                            unit="percent", period=str(newest["period_end"]),
                            source_type="sec_filing", source_document=url,
                            source_timestamp=str(newest["filed_at"]),
                            source_section="Comparable SEC Company Facts quarters",
                            source_span=(
                                f"Derived revenue YoY {newest['period_end']} "
                                f"${newest['revenue']:.0f} vs "
                                f"{newest['prior_period_end']} "
                                f"${newest['prior_revenue']:.0f}."
                            ),
                            confidence="MEDIUM",
                            extraction_method="derived_from_structured_sec_facts",
                            now=current,
                        )
                        db.save_opportunity_evidence(conn, evidence)
                        item["company_facts"]["latest_growth_evidence_id"] = evidence[
                            "evidence_id"]
            if state != "CURRENT" or (bool((cfg.strategy.get("core_ig_qs", {}).get("intelligence") or {}).get("enabled"))
                                       and sec_filings.contact_is_configured(cfg.sec_contact_email)):
                if state != "CURRENT":
                    item["open_gaps"].append("current_company_facts")
                filing_seeds, filing_error = _official_filing_seeds(
                    cfg, ticker, now=current,
                )
                item["official_filing_seeds"] = filing_seeds
                item["official_filing_error"] = filing_error
                if filing_seeds:
                    if state != "CURRENT":
                        item["company_facts_fallback_status"] = "CURRENT_SEC_FILING_NOT_XBRL_FACTS"
                    item["sources"].extend({
                        "type": "SEC_OFFICIAL_FILING",
                        "url": seed["url"], "published_at": seed["filed_at"],
                        "retrieved_at": current.isoformat(timespec="seconds"),
                        "status": "PRIMARY_FILING_FOR_AGENT_EXTRACTION" if state != "CURRENT" else "LATEST_FILING_METADATA",
                    } for seed in filing_seeds)
                    if state != "CURRENT":
                        item["open_gaps"].append("latest_filing_requires_metric_extraction")
                elif filing_error:
                    errors[f"{ticker}.sec_filings"] = filing_error
            if ticker == "TSM":
                try:
                    monthly = fetch_tsm_monthly_revenue(now=current)
                    item["issuer_operating_update"] = monthly
                    newest = monthly["observations"][0]
                    item["sources"].append({
                        "type": "OFFICIAL_ISSUER_MONTHLY_REVENUE",
                        "url": monthly["source_url"],
                        "period": newest["period"],
                        "retrieved_at": monthly["retrieved_at"],
                        "status": "CURRENT_OPERATING_KPI_NOT_QUARTERLY_FINANCIALS",
                    })
                    evidence = opportunity_evidence.make_evidence(
                        ticker=ticker, metric="monthly_revenue_growth_yoy",
                        scope="company", value=newest["revenue_growth_yoy_pct"],
                        unit="percent", period=newest["period"],
                        source_type="company_ir",
                        source_document=monthly["source_url"],
                        source_timestamp=(
                            newest["period"] + "-" + str(calendar.monthrange(
                                int(newest["period"][:4]),
                                int(newest["period"][5:]))[1])
                        ),
                        source_section="Consolidated monthly revenue",
                        source_span=newest["source_span"], confidence="MEDIUM",
                        extraction_method="issuer_html_table",
                        metadata={"source_timestamp_basis": "reported_month_not_publication_date",
                                  "retrieved_at": monthly["retrieved_at"]},
                        now=current,
                    )
                    db.save_opportunity_evidence(conn, evidence)
                    item["issuer_operating_update"]["evidence_id"] = evidence[
                        "evidence_id"]
                except Exception as exc:
                    errors["TSM.monthly_revenue"] = type(exc).__name__
                try:
                    quarterly = fetch_tsm_quarterly_results(now=current)
                    item["issuer_quarterly_results"] = quarterly
                    item["company_facts_fallback_status"] = "CURRENT_IR_QUARTERLY_PARTIAL"
                    if "current_company_facts" in item["open_gaps"]:
                        item["open_gaps"].remove("current_company_facts")
                        item["open_gaps"].append(
                            "current_quarter_cash_flow_and_net_income")
                    item["sources"].append({
                        "type": "OFFICIAL_ISSUER_QUARTERLY_RESULTS",
                        "url": quarterly["source_url"],
                        "period": quarterly["quarter"],
                        "status": "REVENUE_MARGINS_GUIDANCE_VERIFIED_CASH_FLOW_PENDING",
                    })
                    first = conn.execute(
                        "SELECT MIN(source_timestamp) FROM opportunity_evidence_registry "
                        "WHERE ticker='TSM' AND source_document=? "
                        "AND extraction_method='issuer_html_table_period_v2' AND source_timestamp<=?",
                        (quarterly["source_url"], current.isoformat())).fetchone()
                    available_at = (first[0] if first and first[0] else current.isoformat())
                    for metric, value, span in (
                        ("revenue", quarterly["actual_revenue_usd_b"], "revenue"),
                        ("gross_margin", quarterly["gross_margin_pct"], "gross_margin"),
                        ("operating_margin", quarterly["operating_margin_pct"],
                         "operating_margin"),
                        ("guidance", quarterly["next_quarter_revenue_guidance_usd_b"],
                         "revenue"),
                    ):
                        evidence = opportunity_evidence.make_evidence(
                            ticker=ticker, metric=metric, scope="company",
                            value=value,
                            unit="USD billions" if metric in {"revenue", "guidance"}
                            else "percent",
                            period=quarterly["guidance_period"] if metric == "guidance" else quarterly["quarter"],
                            source_type="company_ir",
                            source_document=quarterly["source_url"],
                            source_timestamp=available_at,
                            source_section="Quarterly results and next-quarter guidance",
                            source_span=quarterly["source_spans"][span],
                            confidence="MEDIUM", extraction_method="issuer_html_table_period_v2",
                            metadata={"source_timestamp_basis": "first_observed_availability_not_publication_date",
                                      "earnings_release_url": quarterly["earnings_release_url"]},
                            now=current,
                        )
                        db.save_opportunity_evidence(conn, evidence)
                except Exception as exc:
                    errors["TSM.quarterly_results"] = type(exc).__name__
            item["open_gaps"].extend((
                "company_specific_guidance_and_revisions",
                "validated_business_thesis", "grounded_valuation_and_forward_return",
            ))
            if item.get("issuer_quarterly_results"):
                item["open_gaps"].remove("company_specific_guidance_and_revisions")
                item["open_gaps"].append("consensus_revisions_unverified")
        else:
            url = FUND_ISSUERS[ticker]
            profile = dict(FUND_DATA_MODEL[ticker])
            item["fund_profile"] = profile
            item["issuer_reference"] = url
            item["sources"].append({
                "type": "ISSUER_REFERENCE", "url": url,
                "status": "POINTER_NOT_VALIDATED_HOLDINGS",
            })
            item["sources"].append({
                "type": "INTERNAL_FUND_EXPOSURE_MODEL",
                "status": "ROLE_MAPPED_NOT_LIVE_HOLDINGS",
                "details": profile,
            })
            try:
                official_profile = fetch_fund_profile(ticker, now=current)
                if ticker == "KMLM":
                    from services import core_intelligence as ci
                    old_profile = ((ci.latest_cards(conn).get(ticker) or {}).get("research_record") or {}).get("fund_official_profile") or {}
                    old_statistics = old_profile.get("risk_statistics") or {}
                    age = ci.age_days(old_statistics.get("as_of"), current)
                    try:
                        official_profile["risk_statistics"] = (old_statistics if age is not None and 0 <= age <= 30
                            else kmlm_risk_statistics(official_profile, now=current))
                    except Exception as exc:
                        official_profile["risk_statistics_error"] = type(exc).__name__
                item["fund_official_profile"] = official_profile
                if official_profile.get("strategy_exposure"):
                    item["fund_holdings"] = official_profile["strategy_exposure"]
                elif ticker in {'RSST','DBMF','KMLM'} and (cfg.strategy.get('core_ig_qs', {}).get('intelligence') or {}).get('enabled'):
                    errors[f'{ticker}.strategy_exposure'] = official_profile.get('strategy_exposure_error') or 'Dated signed inventory unavailable'
                item["fund_official_profile"]["evidence_ids"] = (
                    _persist_fund_profile_evidence(conn, official_profile, now=current)
                )
                item["sources"].append({
                    "type": "OFFICIAL_ISSUER_PROFILE",
                    "url": official_profile["source_url"],
                    "published_at": official_profile["source_as_of"],
                    "retrieved_at": official_profile["retrieved_at"],
                    "status": "VERIFIED_PAGE",
                })
            except Exception as exc:
                errors[f"{ticker}.issuer_profile"] = (
                    f"issuer profile {type(exc).__name__}: {str(exc)[:120]}"
                )
            if profile["holdings_type"] in {"ACTIVE_FUTURES_OVERLAY", "ACTIVE_FUTURES_STRATEGY"}:
                item["open_gaps"].extend((
                    "latest_official_strategy_exposure_and_expense",
                    "fund_specific_valuation_and_forward_return",
                ))
            elif profile["holdings_type"] == "BULLION_INVENTORY":
                item["open_gaps"].extend((
                    "current_gold_per_share_and_expense_ratio",
                    "fund_specific_valuation_and_forward_return",
                ))
            else:
                item["open_gaps"].extend((
                    "dated_issuer_holdings", "current_expense_ratio",
                    "fund_specific_valuation_and_forward_return",
                ))
            official_profile = item.get("fund_official_profile") or {}
            if official_profile.get("expense_ratio_pct") is not None:
                for gap in ("current_expense_ratio",
                            "latest_official_strategy_exposure_and_expense"):
                    if gap in item["open_gaps"]:
                        item["open_gaps"].remove(gap)
            if ticker in {'RSST', 'KMLM'} and (cfg.strategy.get('core_ig_qs', {}).get('intelligence') or {}).get('enabled'):
                try:
                    item['fund_liquidity'] = fetch_fund_liquidity(ticker, now=current)
                except Exception as exc:
                    item['liquidity_refresh_error'] = type(exc).__name__
            if item.get("fund_holdings", {}).get("scope") == "SIGNED_DERIVATIVE_AND_COLLATERAL_INVENTORY":
                item["sources"].append({"type": "OFFICIAL_SIGNED_FUTURES_INVENTORY", "url": official_profile["source_url"],
                    "published_at": item["fund_holdings"]["as_of"], "status": "VERIFIED_GROSS_NOTIONAL_NOT_CAPITAL"})
            holdings_fetcher = (
                fetch_ishares_holdings if ticker in ISHARES_HOLDINGS else
                fetch_vanguard_holdings if ticker in VANGUARD_HOLDINGS else
                fetch_first_trust_holdings if ticker in FIRST_TRUST_HOLDINGS else
                fetch_ssga_holdings if ticker in SSGA_TOP_HOLDINGS else None
            )
            if include_fund_holdings and holdings_fetcher:
                try:
                    kwargs = {'contact_email': cfg.sec_contact_email} if holdings_fetcher is fetch_vanguard_holdings else {}
                    holdings = holdings_fetcher(ticker, now=current, **kwargs)
                    item["fund_holdings"] = holdings
                    if holdings.get("scope") == "FULL_HOLDINGS":
                        item["open_gaps"].remove("dated_issuer_holdings")
                    else:
                        item["open_gaps"].remove("dated_issuer_holdings")
                        item["open_gaps"].append("complete_holdings_inventory")
                    item["sources"].append({
                        "type": "OFFICIAL_ISSUER_HOLDINGS", "url": holdings["source_url"],
                        "published_at": holdings["as_of"],
                        "retrieved_at": current.isoformat(timespec="seconds"),
                        "status": holdings.get("scope", "CURRENT_HOLDINGS"),
                    })
                except Exception as exc:
                    errors[ticker] = f"issuer holdings {type(exc).__name__}: {str(exc)[:120]}"
        item["source_anchor"] = _source_anchor(item)
        item["research_completion_status"] = (
            "COMPLETE" if not item["open_gaps"] else "RESEARCH_PENDING"
        )
        records[ticker] = item
        if progress_callback:
            progress_callback(ticker, item)

    news_status: dict[str, Any] = {"alpaca": {"status": "NOT_REQUESTED"},
                                   "finnhub": {"status": "NOT_REQUESTED"},
                                   "yahoo": {"status": "NOT_REQUESTED"}}
    if include_news and ordered:
        settings = dict((cfg.news_cfg.get("providers") or {}).get("alpaca") or {})
        items, alpaca_status = news.collect_alpaca_news(
            ordered, settings, cfg=cfg, now=current,
        )
        news_status["alpaca"] = alpaca_status
        lacking = [ticker for ticker in ordered if ticker in EQUITIES
                   and ticker not in {entry.ticker for entry in items}][:12]
        if lacking:
            finnhub_settings = dict((cfg.news_cfg.get("providers") or {}).get("finnhub") or {})
            finnhub_settings.update(max_calls_per_run=min(len(lacking), 12), market_categories=[],
                                    limit_per_ticker=3)
            fallback, fallback_status = news.collect_finnhub(
                lacking, cfg.finnhub_api_key, finnhub_settings, now=current,
            )
            items.extend(fallback)
            news_status["finnhub"] = fallback_status
        still_lacking = [ticker for ticker in ordered
                         if ticker not in {entry.ticker for entry in items}][:8]
        if still_lacking:
            fallback, fallback_status = news.collect_yahoo_news(
                still_lacking, limit_per_ticker=3, timeout_seconds=4,
                deadline_at=time.perf_counter() + 12,
            )
            items.extend(fallback)
            news_status["yahoo"] = fallback_status
        for entry in items:
            if entry.ticker not in records or not entry.url:
                continue
            records[entry.ticker]["news"].append({
                "headline": entry.headline, "url": entry.url,
                "publisher": entry.source, "published_at": entry.published_at,
                "status": "HEADLINE_ONLY_NOT_VERIFIED",
            })
        for item in records.values():
            item["news"] = item["news"][:5]
            if not item["news"]:
                item["open_gaps"].append("recent_mapped_news_unavailable")

    for item in records.values():
        item["research_completion_status"] = (
            "COMPLETE" if not item["open_gaps"] else "RESEARCH_PENDING"
        )

    from services import core_intelligence
    if core_intelligence.enabled(cfg):
        from services import core_financial_reconciliation
        for symbol, item in list(records.items()):
            if symbol not in EQUITIES:
                continue
            primary = core_intelligence.latest_primary(conn, symbol)
            if symbol == 'TSM':
                route = core_financial_reconciliation.tsm_primary_route(item, primary, now=current)
                if refresh_sec and route['status'] != 'VERIFIED_TIFRS_ADR_BRIDGE':
                    try:
                        primary = core_financial_reconciliation.fetch_tsm_condensed_bridge(
                            cfg, item.get('issuer_quarterly_results') or {}, primary, now=current)
                        core_intelligence.save_primary(conn, primary)
                        route = core_financial_reconciliation.tsm_primary_route(item, primary, now=current)
                    except Exception as exc:
                        errors['TSM.primary'] = f"{type(exc).__name__}: current financial statements/ADR bridge unavailable"
                item['security_primary_status'] = route
                if route['status'] != 'VERIFIED_TIFRS_ADR_BRIDGE':
                    item['open_gaps'].append('current_tifrs_ntd_and_usd_adr_bridge_required')
                    primary = {**primary, 'subsequent_event_caution': route['reason']}
                    errors['TSM.primary'] = route['reason']
                elif primary.get('current_quarter_cash_flow_verified'):
                    item['open_gaps'] = [g for g in item['open_gaps'] if g not in {
                        'current_tifrs_ntd_and_usd_adr_bridge_required', 'current_quarter_cash_flow_and_net_income'}]
                    item['company_facts_fallback_status'] = 'CURRENT_IR_FINANCIALS_AND_ADR_VERIFIED'
                    for source in item.get('sources') or []:
                        if source.get('type') == 'OFFICIAL_ISSUER_QUARTERLY_RESULTS':
                            source['status'] = 'CURRENT_FINANCIALS_AND_USD_ADR_BRIDGE_VERIFIED'
                    errors.pop('TSM.primary', None)
                records[symbol] = core_intelligence.apply_primary(item, primary)
                continue
            age = core_intelligence.age_days(primary.get("retrieved_at"), current)
            special = symbol in core_financial_reconciliation.PRIMARY_FILINGS
            seeds = item.get("official_filing_seeds") or []
            latest_report = seeds[0] if seeds else None
            static = core_financial_reconciliation.PRIMARY_FILINGS.get(symbol) or {}
            dynamic_report = bool(latest_report and latest_report.get("filed_at", "") > static.get("published_at", ""))
            static_due = special and primary.get("published_at", "") <= static.get("published_at", "")
            needs_debt = (item.get("company_facts") or {}).get("debt") is None
            interpretation_changed = (not primary.get("reconciliation_version") or
                str(primary.get("reconciliation_version") or "").startswith("CORE-CONSOLIDATED-INLINE-v1.2") or
                (special and not dynamic_report and primary.get("url") != static["url"]
                 and primary.get("published_at", "") <= static.get("published_at", "")) or
                (symbol == 'PWR' and primary.get('reconciliation_version') != 'CORE-PRIMARY-v1.2-PWR'))
            newer_report = bool(latest_report and latest_report.get("filed_at", "") > primary.get("published_at", ""))
            if refresh_sec and (static_due or needs_debt or newer_report) and (age is None or age >= 1 or interpretation_changed or newer_report):
                try:
                    if static_due and not dynamic_report:
                        refreshed_primary = core_financial_reconciliation.fetch_primary(cfg, symbol, now=current)
                        primary = core_financial_reconciliation.retain_reviewed_interpretation(primary, refreshed_primary)
                    else:
                        seeds = item.get("official_filing_seeds")
                        if not seeds:
                            seeds, _ = _official_filing_seeds(cfg, symbol, now=current)
                        if not seeds:
                            raise ValueError("no verified current primary filing")
                        stored = db.latest_company_facts(conn, symbol)
                        refreshed_primary = core_financial_reconciliation.fetch_inline_balance(
                            cfg, symbol, seeds[0], str(stored["cik"]), now=current)
                        if refreshed_primary.get("period_end", "") < primary.get("period_end", ""):
                            raise ValueError("older filing cannot replace current primary reconciliation")
                        primary = refreshed_primary
                    core_intelligence.save_primary(conn, primary)
                except Exception as exc:
                    errors[f"{symbol}.primary"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            supplement = core_financial_reconciliation.CURRENT_OPERATING_SUPPLEMENTS.get(symbol)
            if (refresh_sec and symbol == "MU" and primary.get("period_end") == "2026-09-03"
                    and primary.get("mu_maturity_schedule_version") != "1.0"):
                try:
                    primary = core_financial_reconciliation.fetch_mu_maturity_reconciliation(cfg, primary, now=current)
                    core_intelligence.save_primary(conn, primary)
                except Exception as exc:
                    errors["MU.maturity_schedule"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            if (refresh_sec and symbol == "BWXT" and primary.get("period_end") == "2026-09-30"
                    and (primary.get("bwxt_cash_flow_version") != "1.0" or primary.get("bwxt_financing_detail_version") != "1.0")):
                try:
                    primary = core_financial_reconciliation.fetch_bwxt_quarter_cash_flow(cfg, primary, now=current)
                    core_intelligence.save_primary(conn, primary)
                except Exception as exc:
                    errors["BWXT.quarter_cash_flow"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            if (refresh_sec and symbol == "BWXT" and primary.get("period_end") == "2026-09-30"
                    and primary.get("bwxt_funded_debt_version") != "1.0"):
                try:
                    response = requests.get(primary["url"], timeout=20, headers={"User-Agent": f"PortfolioStrategyOS research {cfg.sec_contact_email}"})
                    response.raise_for_status()
                    primary = core_financial_reconciliation.reconcile_bwxt_funded_debt(response.text, primary)
                    core_intelligence.save_primary(conn, primary)
                except Exception as exc:
                    errors["BWXT.funded_debt"] = type(exc).__name__
            if (refresh_sec and symbol == "WMB" and primary.get("period_end") == "2026-09-30"
                    and primary.get("wmb_transaction_bridge_version") != "1.0"):
                try:
                    response = requests.get(primary["url"], timeout=20, headers={"User-Agent": f"PortfolioStrategyOS research {cfg.sec_contact_email}"})
                    response.raise_for_status()
                    primary = core_financial_reconciliation.reconcile_closed_acquisition(response.text, primary)
                    core_intelligence.save_primary(conn, primary)
                except Exception as exc:
                    errors["WMB.transaction_bridge"] = type(exc).__name__
            if (refresh_sec and symbol in {"ISRG", "WMB", "HUBB"} and primary.get("quarter_cash_flow_bridge_version") != "1.0"):
                try:
                    primary = core_financial_reconciliation.fetch_quarter_cash_flow_bridge(cfg, primary, now=current)
                    core_intelligence.save_primary(conn, primary)
                except Exception as exc:
                    errors[symbol + ".quarter_cash_flow"] = type(exc).__name__
            if (refresh_sec and symbol == "GEV" and primary.get("period_end") == "2026-09-30"
                    and (primary.get("gev_cash_flow_version") != "1.0" or primary.get("gev_debt_note_version") != "1.0")):
                try:
                    primary = core_financial_reconciliation.fetch_gev_quarter_cash_flow(cfg, primary, now=current)
                    core_intelligence.save_primary(conn, primary)
                except Exception as exc:
                    errors["GEV.quarter_cash_flow"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            if (refresh_sec and supplement and primary.get("period_end") == supplement["period_end"]
                    and (primary.get("operating_supplement_url") != supplement["url"]
                         or primary.get("operating_supplement_schema") != "2.2")):
                try:
                    operating = core_financial_reconciliation.fetch_current_operating_supplement(
                        cfg, symbol, now=current)
                    primary = core_financial_reconciliation.merge_operating_supplement(
                        primary, operating, now=current)
                    core_intelligence.save_primary(conn, primary)
                except Exception as exc:
                    errors[f"{symbol}.operating_supplement"] = (
                        f"{type(exc).__name__}: {str(exc)[:180]}")
            records[symbol] = core_intelligence.apply_primary(item, primary)
        if conn is not None:
            cached = core_intelligence.latest_cards(conn)
            proxy_record = records.get("IVV") or core_intelligence.stored_records(conn, cached).get("IVV")
            if proxy_record:
                proxy = core_intelligence.factor_profile("IVV", proxy_record, now=current)
                for symbol in ("RSST", "DBMF"):
                    if symbol in records:
                        records[symbol]["underlying_factor_bounds"] = {"IVV": proxy}
        records = {symbol: core_intelligence.attach_material_evidence(conn, symbol, item)
                   for symbol, item in records.items()}

    return {
        "as_of": current.isoformat(timespec="seconds"), "records": records,
        "sec_refresh_attempts": refreshed, "source_errors": errors,
        "news_provider": news_status,
        "coverage": {
            "company_facts_available": sum(
                bool(item.get("company_facts")) for item in records.values()
            ),
            "company_facts_current": sum(
                item.get("company_facts_status") == "CURRENT" for item in records.values()
            ),
            "company_facts_partial": sum(
                item.get("company_facts_status") == "PARTIAL" for item in records.values()
            ),
            "company_facts_total": sum(ticker in EQUITIES for ticker in ordered),
            "issuer_references": sum(ticker in FUND_ISSUERS for ticker in ordered),
            "dated_fund_holdings": sum(
                bool(item.get("fund_holdings")) for item in records.values()
            ),
            "full_fund_holdings": sum(
                item.get("fund_holdings", {}).get("scope") == "FULL_HOLDINGS"
                for item in records.values()
            ),
            "partial_fund_holdings": sum(
                item.get("fund_holdings", {}).get("scope") == "ISSUER_TOP_HOLDINGS_ONLY"
                for item in records.values()
            ),
            "mapped_news_tickers": sum(bool(item["news"]) for item in records.values()),
            "primary_source_anchor_ready": sum(
                item.get("source_anchor", {}).get("status") == "READY"
                for item in records.values()
            ),
            "primary_source_anchor_partial": sum(
                item.get("source_anchor", {}).get("status") == "PARTIAL"
                for item in records.values()
            ),
            "primary_source_anchor_insufficient": sum(
                item.get("source_anchor", {}).get("status") == "INSUFFICIENT"
                for item in records.values()
            ),
        },
    }


def assess_broad_fund_from_issuer(cfg: Any, conn: Any, ticker: str,
                                  record: dict[str, Any], *,
                                  now: datetime | None = None) -> dict[str, Any]:
    """Evidence-limited ETF assessment for bounded DCA, never a full approval."""
    from services import core_ig_qs

    symbol = ticker.upper()
    if symbol not in core_ig_qs.BASE_DCA_ETFS:
        raise ValueError("not an approved broad-index DCA fund")
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    profile = record.get("fund_official_profile") or {}
    holdings = record.get("fund_holdings") or {}
    metrics = profile.get("valuation_metrics") or {}
    pe = metrics.get("price_earnings_ratio")
    fee = profile.get("expense_ratio_pct")
    try:
        valuation_date = datetime.fromisoformat(str(profile.get("valuation_as_of"))).date()
        holdings_date = datetime.fromisoformat(str(holdings.get("as_of"))).date()
    except (TypeError, ValueError):
        valuation_date = holdings_date = None
    valuation_age = (current.date() - valuation_date).days if valuation_date else 999
    holdings_age = (current.date() - holdings_date).days if holdings_date else 999
    official = (
        profile.get("source_url") == FUND_ISSUERS[symbol]
        and holdings.get("source_url") == VANGUARD_HOLDINGS.get(
            symbol, ISHARES_HOLDINGS.get(symbol))
        and holdings.get("scope") == "FULL_HOLDINGS"
        and 0 <= holdings_age <= 65
        and 0 <= valuation_age <= 60
        and isinstance(fee, (int, float)) and 0 <= fee <= 0.25
        and isinstance(pe, (int, float)) and 0 < pe < 100
        and bool(profile.get("strategy_source_span"))
    )
    if not official:
        return {"ticker": symbol, "status": "INSUFFICIENT_ISSUER_EVIDENCE",
                "capital_readiness": "WATCH", "calls": 0}
    valuation = "FAIR" if pe <= 22 else "EXPENSIVE" if pe >= 25 else "UNKNOWN"
    ids = [str(value) for value in profile.get("evidence_ids") or [] if value]
    assessment = {
        "ticker": symbol, "assessment_kind": "FUND",
        "thesis_status": "THESIS_INTACT", "valuation_state": valuation,
        "revisions": "NOT_APPLICABLE", "holdings_fee_reviewed": True,
        "wrapper_exposure_reviewed": True, "fundamental_change_verified": False,
        "forward_return": {"base_5y_pct": None, "bear_5y_pct": None,
                           "bull_5y_pct": None, "assumptions": [], "source_as_of": None},
        "fundamental_change": (
            f"Issuer mandate and {holdings['holding_count']} holdings reviewed; "
            f"portfolio P/E {pe:.1f}x as of {valuation_date.isoformat()} "
            f"and fee {fee:.2f}%."
        ),
        "key_risk": "Index earnings may fall or the valuation multiple may compress.",
        "invalidation": "Issuer holdings or valuation become stale, or the fund turns expensive.",
        "why_not_wait": "A modest pullback can justify a small, manual core contribution.",
        "confidence": 80, "diversification_score": 85,
        "implementation_score": 90 if fee <= 0.10 else 80,
        "capital_readiness": "WATCH",
        "data_gaps": ["fund_specific_valuation_and_forward_return"],
        "validated_evidence_ids": ids,
        "issuer_sources": [profile["source_url"], holdings["source_url"]],
        "valuation_as_of": valuation_date.isoformat(),
        "holdings_as_of": holdings_date.isoformat(),
        "method": "BOUNDED_BROAD_ETF_DCA_ONLY", "calls": 0,
    }
    core_ig_qs.save_assessment(conn, symbol, assessment, assessed_at=current.isoformat())
    return {**assessment, "status": "WATCH"}


def deep_research(cfg: Any, conn: Any, ticker: str,
                  record: dict[str, Any], *, filing_seeds: list[dict[str, str]] | None = None
                  ) -> dict[str, Any]:
    """One bounded existing web-gateway round, with no direct LLM/web powers."""
    symbol = ticker.upper()
    if symbol not in EQUITIES | set(FUND_ISSUERS):
        raise ValueError("not an IG-QS instrument")
    filing_error = record.get("official_filing_error")
    if filing_seeds is None and isinstance(record.get("official_filing_seeds"), list):
        filing_seeds = record["official_filing_seeds"]
    if filing_seeds is None:
        filing_seeds, filing_error = _official_filing_seeds(cfg, symbol)
    bundle = _research_bundle(conn, symbol, record, filing_seeds=filing_seeds)
    question = (
        f"{symbol} official latest quarterly results guidance orders margins cash flow"
        if symbol in EQUITIES else
        f"{symbol} official issuer latest dated holdings expense ratio effective exposure"
    )
    result = web_research_gateway.gateway(cfg, conn).enrich(
        symbol, bundle, mode="CORE_MANUAL_DEEP", requester="core_ig_qs_research",
        explicit_question=question,
    )
    outcome = _research_outcome(result, question=question, llm_calls=0,
                                fallback_gaps=record.get("open_gaps") or [])
    outcome["official_filing_urls"] = [item["url"] for item in filing_seeds]
    outcome["filing_error"] = filing_error
    return outcome


def _research_bundle(conn: Any, symbol: str,
                     record: dict[str, Any], *,
                     filing_seeds: list[dict[str, str]] | None = None) -> dict[str, Any]:
    identity = db.global_discovery_security(conn, symbol) or {}
    seed_urls = [item["url"] for item in filing_seeds or []]
    seed_publications = {
        item["url"]: item["filed_at"] for item in filing_seeds or []
    }
    if symbol in FUND_ISSUERS:
        official_url = FUND_ISSUERS[symbol]
        seed_urls.append(official_url)
        profile = record.get("fund_official_profile") or {}
        if profile.get("source_as_of"):
            seed_publications[official_url] = profile["source_as_of"]
    return {
        "ticker": symbol, "company": identity.get("company_name") or symbol,
        "universe": identity,
        "valuation_context": {"company_metadata": {}, "metrics": {}},
        "evidence_registry": db.opportunity_evidence(conn, symbol, limit=40),
        "research_completeness": {"gap_audit": [{
            "field": "latest_company_evidence", "gap_class": "WEB_RESEARCH_REQUIRED",
            "required_for_capital": True, "reason": ", ".join(record.get("open_gaps") or []),
        }]},
        "deterministic_floor": "WATCH",
        "research_seed_urls": list(dict.fromkeys(seed_urls)),
        "research_seed_publications": seed_publications,
    }


def _official_filing_seeds(cfg: Any, symbol: str, *, now: datetime | None = None
                           ) -> tuple[list[dict[str, str]], str | None]:
    if symbol not in EQUITIES:
        return [], None
    current = (now or datetime.now(timezone.utc)).date()
    try:
        filings = sec_filings.recent_company_filings(
            cfg.sec_contact_email, symbol, ("10-Q", "10-K", "20-F", "40-F", "8-K", "6-K"),
            limit=30,
        )
    except Exception as exc:
        return [], f"SEC filings {type(exc).__name__}"

    def eligible(filing: Any) -> bool:
        try:
            filed_at = datetime.fromisoformat(filing.filed_at).date()
        except ValueError:
            return False
        return filed_at <= current

    valid = [filing for filing in filings if eligible(filing)]
    selected = []
    if symbol == "TSM":
        six_k = [filing for filing in valid if filing.form == "6-K"]
        revenue_update = next((filing for filing in six_k
                               if "revenue" in filing.primary_document.casefold()), None)
        quarterly_report = next((filing for filing in six_k
                                 if not any(term in filing.primary_document.casefold()
                                            for term in ("monthend", "revenue", "dividend",
                                                         "board", "fsx", "sony"))), None)
        selected = [filing for filing in (revenue_update, quarterly_report) if filing]
        current_updates = [filing for filing in six_k if not any(
            term in filing.primary_document.casefold()
            for term in ("monthend", "dividend", "board", "fsx", "sony"))]
        selected.extend(filing for filing in current_updates[:1] if filing not in selected)
    else:
        primary_report = next((filing for filing in valid
                               if filing.form in {"10-Q", "10-K", "20-F", "40-F"}), None)
        if primary_report:
            selected.append(primary_report)
            if primary_report.form == "10-Q":
                report_day = datetime.fromisoformat(primary_report.filed_at).date()
                releases = [
                    filing for filing in valid if filing.form == "8-K"
                    and abs((datetime.fromisoformat(filing.filed_at).date()
                             - report_day).days) <= 90
                ]
                paired_release = min(
                    releases,
                    key=lambda filing: abs((datetime.fromisoformat(filing.filed_at).date()
                                            - report_day).days),
                    default=None,
                )
                if paired_release:
                    selected.append(paired_release)
            latest_updates = [filing for filing in valid if filing.form == "8-K"
                              and filing.filed_at >= primary_report.filed_at
                              and filing not in selected]
            selected.extend(latest_updates[:max(0, 3 - len(selected))])
    seeds = []
    for filing in selected[:3]:
        url = sec_filings.filing_document_url(filing)
        if (filing.form == "8-K" and url
                and not re.search(r"(?:ex(?:hibit)?[-_]?99|ex99|earnings|press|results)",
                                  filing.primary_document, re.I)):
            try:
                items = sec_filings.filing_directory_items(
                    cfg.sec_contact_email, filing,
                )
                ranked = []
                for item in items:
                    name = str(item.get("name") or "")
                    low = name.casefold()
                    if not low.endswith((".htm", ".html", ".txt")):
                        continue
                    if re.search(r"(?:ex(?:hibit)?[-_]?99|ex99|991\.htm)", low):
                        ranked.append((2, int(item.get("size") or 0), name))
                    elif re.search(r"(?:earnings|financial[-_]?results|results[-_]?release)", low):
                        ranked.append((1, int(item.get("size") or 0), name))
                if ranked:
                    best_name = max(ranked)[2]
                    url = f"{url.rsplit('/', 1)[0]}/{best_name}"
            except Exception:
                pass
        if url and web_research_gateway.safe_public_url(url):
            seeds.append({"url": url, "filed_at": filing.filed_at})
    return seeds, None


def _research_outcome(result: dict[str, Any], *, question: str | None,
                      llm_calls: int, fallback_gaps: list[str]) -> dict[str, Any]:
    return {
        "status": result.get("status"), "question": question,
        "sources_checked": result.get("pages_reviewed", 0),
        "evidence_ids": [row.get("evidence_id") for row in result.get("evidence") or []],
        "documents": [{key: row.get(key) for key in (
            "url", "publication_timestamp", "source_tier", "evidence_count",
            "rejection_reason",
        )}
                      for row in (result.get("documents") or [])[:8]],
        "errors": (result.get("errors") or [])[:5],
        "remaining_gaps": result.get("remaining_gaps") or fallback_gaps,
        "unverified_questions": result.get("unverified_questions") or [],
        "source_attempts": result.get("source_attempts") or {},
        "capital_status": "WATCH_ONLY",
        "llm_calls": llm_calls,
    }


def next_daily_equity(cfg: Any, conn: Any, records: dict[str, Any], *,
                      today: str | None = None) -> str | None:
    """One scheduled CORE instrument question per day; oldest-researched first."""
    day = today or datetime.now().date().isoformat()
    if not bool(cfg.strategy["core_ig_qs"].get("daily_agent_research", False)):
        return None
    scheduled = conn.execute(
        "SELECT 1 FROM agent_runs WHERE agent_name=? AND job_name=? "
        "AND created_at LIKE ? LIMIT 1",
        ("core_ig_qs_research_planner", "core_ig_qs_shadow",
         day + "%"),
    ).fetchone()
    if scheduled:
        return None
    last_runs = {
        str(row["ticker"]): str(row["last_run"])
        for row in conn.execute(
            "SELECT ticker, MAX(created_at) AS last_run FROM agent_runs "
            "WHERE agent_name=? AND ticker IS NOT NULL GROUP BY ticker",
            ("core_ig_qs_research_planner",),
        )
    }
    targets = cfg.strategy["core_ig_qs"]["targets"]
    due = [ticker for ticker in EQUITIES | set(FUND_ISSUERS) if ticker in records
           and records[ticker].get("open_gaps")]
    if not due:
        return None
    return min(due, key=lambda ticker: (
        last_runs.get(ticker, ""), -float(targets[ticker]["target"]), ticker,
    ))


def next_daily_equities(cfg: Any, conn: Any, records: dict[str, Any], *,
                        limit: int = 3, today: str | None = None) -> list[str]:
    """Return a bounded daily assessment queue, prioritising missing sleeves."""
    if limit <= 0 or not bool(cfg.strategy["core_ig_qs"].get(
            "daily_agent_research", False)):
        return []
    from services import core_intelligence, core_strategy_context, core_ig_qs
    current_targets = core_ig_qs.research_tickers(cfg, conn)
    if core_intelligence.enabled(cfg):
        candidates = [ticker for ticker in current_targets
                      if ticker != "SGOV" and ticker in records
                      and core_intelligence.research_due(conn, ticker, records[ticker])[0]]
        priorities = {"WMB": 0, "AVGO": 1, "ETN": 2, "GEV": 3, "PWR": 4}
        return sorted(candidates, key=lambda t: (priorities.get(t, 10), t))[:limit]
    day = today or datetime.now().date().isoformat()
    targets = cfg.strategy["core_ig_qs"]["targets"]
    assessed_today = {
        str(row["ticker"]).upper() for row in conn.execute(
            "SELECT ticker FROM agent_runs WHERE agent_name=? "
            "AND created_at LIKE ? AND ticker IS NOT NULL "
            "AND status IN ('ok','cached') AND schema_valid=1",
            ("core_ig_qs_assessment", day + "%"),
        )
    }
    last_runs = {
        str(row["ticker"]).upper(): str(row["last_run"])
        for row in conn.execute(
            "SELECT ticker, MAX(created_at) AS last_run FROM agent_runs "
            "WHERE agent_name=? AND ticker IS NOT NULL "
            "AND status IN ('ok','cached') AND schema_valid=1 GROUP BY ticker",
            ("core_ig_qs_assessment",),
        )
    }
    from services import core_ig_qs
    observation = core_ig_qs.observed_summary(conn, core_ig_qs.validate(cfg))
    held = {str(row["target_sleeve"]).upper()
            for row in observation.get("positions") or []}
    assessed = {
        str(row["ticker"]).upper()
        for row in conn.execute("SELECT ticker FROM core_ig_qs_assessments")
    }
    due = [
        ticker for ticker in current_targets
        if ticker in targets and ticker != "SGOV" and ticker in records and ticker not in assessed_today
        and (records[ticker].get("broad_fund_assessment") or {}).get("status") != "WATCH"
    ]
    due.sort(key=lambda ticker: (
        ticker in assessed,
        ticker in held,
        last_runs.get(ticker, ""),
        -float(targets[ticker]["target"]),
        ticker,
    ))
    return due[:limit]


def _bounded(value: Any, *, depth: int = 0) -> Any:
    if depth >= 4:
        return str(value)[:300]
    if isinstance(value, dict):
        return {str(key): _bounded(item, depth=depth + 1)
                for key, item in list(value.items())[:24]}
    if isinstance(value, list):
        return [_bounded(item, depth=depth + 1) for item in value[:12]]
    if isinstance(value, str):
        return value[:700]
    return value


def _fund_inventory_agent_view(record: dict[str, Any], *, limit: int = 120) -> dict[str, Any] | None:
    inventory = record.get("fund_holdings") or {}
    rows = inventory.get("holdings") or []
    if inventory.get("scope") != "FULL_HOLDINGS" or not isinstance(rows, list):
        return None
    selected = [{key: row.get(key) for key in ("ticker", "name", "weight_pct")
                 if row.get(key) is not None} for row in rows[:limit] if isinstance(row, dict)]
    return {"as_of": inventory.get("as_of"), "source_url": inventory.get("source_url"),
            "weight_sum_pct": inventory.get("weight_sum_pct"),
            "holding_count": len(rows), "included_count": len(selected),
            "complete_in_agent_input": len(selected) == len(rows), "holdings": selected}


def _investment_research_gaps(cfg: Any, gaps: list[Any]) -> list[str]:
    """Keep broker execution checks from masquerading as research failures."""
    normalized = [str(value) for value in gaps if value]
    core_policy = (getattr(cfg, "strategy", {}) or {}).get("core_ig_qs", {}) or {}
    if (core_policy.get("position_snapshot_complete")
            and float(core_policy.get("monthly_contribution_usd", 0) or 0) > 0):
        execution_only = {
            "broker_cash_balance_unknown", "broker_cash_unknown",
            "cash_balance_unknown", "broker_cash_not_verified",
        }
        normalized = [value for value in normalized if value not in execution_only]
    return list(dict.fromkeys(normalized))


def _fund_policy_gaps(gaps):
    obsolete = {"fund_specific_valuation_and_forward_return", "five_year_forward_return",
                "analyst_consensus_unavailable"}
    return [value for value in gaps if value not in obsolete]


def _normalize_assessment_scores(output: dict[str, Any]) -> dict[str, Any]:
    """Normalize model-returned fractional scoring fields to percentages."""
    contract: dict[str, Any] = {}
    for key in ("diversification_score", "implementation_score"):
        raw = output.get(key)
        if not isinstance(raw, (int, float)):
            continue
        normalized = float(raw)
        scale = "PERCENT"
        if 0 < normalized <= 1:
            normalized = round(normalized * 100, 2)
            scale = "FRACTION_NORMALIZED"
        output[key] = normalized
        contract[key] = {
            "raw": raw, "normalized_percent": normalized, "scale": scale,
        }
    if contract:
        output["_score_contract"] = contract
    return output


def _assessment_evidence(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep current decision inputs visible inside the bounded agent context."""
    from services.agents.core_thesis_monitor import _compact_evidence

    priority_metrics = {
        "guidance", "forward_pe", "revenue", "revenue_growth",
        "revenue_growth_yoy", "monthly_revenue_growth_yoy",
        "free_cash_flow", "gross_margin", "operating_margin", "debt", "cash",
        "inventory", "orders_growth", "backlog_growth",
        "earnings_per_share_annual", "fcf_per_share_annual", "upfront_license_revenue",
        "affo_per_share_guidance", "distributable_earnings_per_share",
        "adjusted_net_income_per_share", "fee_related_earnings_per_share",
        "corporate_cash_and_short_term_investments", "corporate_debt_guaranteed",
        "financing", "acquisition", "funded_backlog",
        "gross_futures_notional_pct", "net_futures_notional_pct",
        "historical_max_drawdown_pct", "historical_equity_beta",
    }
    newest: dict[str, dict[str, Any]] = {}
    for row in rows:
        metric = str(row.get("metric") or "")
        if metric not in priority_metrics or row.get("field_state") != "AVAILABLE":
            continue
        previous = newest.get(metric)
        if previous is None or str(row.get("source_timestamp") or "") > str(
                previous.get("source_timestamp") or ""):
            newest[metric] = row
    priority_ids = {
        str(row.get("evidence_id") or row.get("fingerprint"))
        for row in newest.values()
        if row.get("evidence_id") or row.get("fingerprint")
    }
    return _compact_evidence(rows, priority_evidence_ids=priority_ids)


def _recover_core_schema_response(conn, ticker, packet_fp):
    """Revalidate a complete saved response after a format-only parser repair."""
    from services import agent_grounding, core_intelligence
    from services.agent_runner import AgentRunResult
    rows = conn.execute(
        "SELECT * FROM agent_runs WHERE agent_name='core_ig_qs_assessment' AND ticker=? "
        "AND status='schema_error' ORDER BY id DESC LIMIT 3", (ticker,)).fetchall()
    for row in rows:
        try:
            payload = json.loads(row["input_json"])
            if (payload.get("material_fingerprint") != packet_fp
                    or payload.get("prompt_version") != core_intelligence.PROMPT_VERSION):
                continue
            raw = json.loads(row["output_json"])["raw_text"]
            output = core_intelligence.InvestmentUpdate.model_validate_json(raw).model_dump()
            output = agent_grounding.enforce(output, payload, agent_name="core_ig_qs_assessment")
            return AgentRunResult(True, "ok", output, row["id"], row["model"], 0.0)
        except (TypeError, KeyError, ValueError):
            continue
    return None


def assess_for_accumulation(cfg: Any, conn: Any, ticker: str,
                            record: dict[str, Any], quote: dict[str, Any], *,
                            runner: Any = None,
                            gateway_service: Any = None) -> dict[str, Any]:
    """Produce and persist the missing grounded input to the CORE allocator."""
    from services.agent_runner import AgentRunner
    from services.agent_schemas import CoreIGQSAssessmentOutput
    from services import core_ig_qs
    from services import core_intelligence

    symbol = ticker.upper()
    cfg = core_ig_qs.current_config(cfg, conn)
    targets = dict(core_ig_qs.validate(cfg))
    if symbol not in targets and symbol in core_ig_qs.research_tickers(cfg, conn):
        targets[symbol] = core_ig_qs.research_definition(cfg, symbol)
    if symbol not in targets or symbol == "SGOV":
        raise ValueError("ticker is not eligible for an IG-QS equity assessment")
    intelligence = core_intelligence.enabled(cfg)
    recovered = None
    if intelligence:
        record = core_intelligence.apply_primary(
            record, core_intelligence.latest_primary(conn, symbol))
        record = core_intelligence.attach_material_evidence(conn, symbol, record)
        due, packet_fp, skip_reason = core_intelligence.research_due(conn, symbol, record)
        if skip_reason == "NEW_PRIMARY_PUBLICATION_REQUIRES_EXTRACTION":
            return {"status": "DATA_REFRESH_REQUIRED", "ticker": symbol, "calls": 0,
                    "capital_readiness": "WATCH", "reason": skip_reason,
                    "material_fingerprint": packet_fp}
        recovered = _recover_core_schema_response(conn, symbol, packet_fp)
        if not due and recovered is None:
            return {"status": "CACHED_UNCHANGED", "ticker": symbol, "calls": 0,
                    "capital_readiness": "WATCH", "reason": skip_reason,
                    "material_fingerprint": packet_fp}

    forward_pe = quote.get("forward_pe")
    metadata_source = str(quote.get("metadata_source") or "").strip()
    valuation_evidence: dict[str, Any] | None = None
    if isinstance(forward_pe, (int, float)) and forward_pe > 0 and metadata_source:
        metadata_as_of = str(
            quote.get("metadata_as_of") or quote.get("source_checked_at")
            or datetime.now(timezone.utc).isoformat(timespec="seconds")
        )
        valuation_evidence = opportunity_evidence.make_evidence(
            ticker=symbol,
            metric="forward_pe",
            scope="company",
            value=round(float(forward_pe), 2),
            unit="multiple",
            period="PROVIDER_FORWARD_PE; NUMERICAL_CONSENSUS_NOT_VERIFIED",
            source_type="market_metadata",
            source_document=f"provider:{metadata_source}",
            source_timestamp=metadata_as_of,
            source_span=f"Forward P/E: {float(forward_pe):.2f}x",
            confidence="MEDIUM",
            extraction_method="provider_structured",
            metadata={"secondary_source": True},
        )
        valuation_evidence["source_tier"] = "TIER_2"
        db.save_opportunity_evidence(conn, valuation_evidence)

    def payload_for(evidence_rows: list[dict[str, Any]], *,
                    research_round: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {
            "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ticker": symbol,
            "instrument_kind": "FUND" if symbol in FUND_ISSUERS else "OPERATING_COMPANY",
            "approved_strategy": {
                "target_pct": targets[symbol]["target"],
                "operating_band_pct": targets[symbol]["band"],
                "role": targets[symbol]["role"],
                "automatic_trades": False,
            },
            "quote": _bounded(quote),
            "portfolio_context": ({"allocation_status": "RESEARCH_ONLY_EXTENSION", "actual_weight": None}
                if symbol in core_ig_qs.RESEARCH_ONLY_EXTENSIONS else core_ig_qs.research_portfolio_context(
                conn, targets, symbol,
                position_snapshot_complete=bool(
                    core_ig_qs.settings(cfg).get("position_snapshot_complete")
                ),
            )),
            "approved_monthly_contribution_usd": float(
                core_ig_qs.settings(cfg).get("monthly_contribution_usd", 0) or 0
            ),
            "future_contribution_context": {
                "months_after_current": int(core_ig_qs.settings(cfg).get(
                    "forward_contribution_months", 0)),
                "approved_per_month_usd": float(core_ig_qs.settings(cfg).get(
                    "monthly_contribution_usd", 0) or 0),
                "spendable_now_usd": 0.0,
                "purpose": "planning and temporary target-weight drift only",
            },
            "source_record": _bounded({
                key: record.get(key) for key in (
                    "company_facts_status", "company_facts", "fund_holdings",
                    "fund_official_profile", "issuer_reference", "source_anchor",
                    "issuer_operating_update",
                    "issuer_quarterly_results",
                    "security_primary_status",
                    "news", "open_gaps", "data_freshness", "unreviewed_publications",
                    "material_events",
                )
            }),
            "factor_exposures": core_ig_qs.FACTOR_EXPOSURES.get(symbol, {}),
            "evidence_registry": _assessment_evidence(evidence_rows),
            "grounding_required": True,
        }
        if research_round:
            payload["research_round"] = research_round
        if symbol in FUND_ISSUERS:
            inventory_view = _fund_inventory_agent_view(record)
            if inventory_view:
                payload["fund_inventory_summary"] = inventory_view
        if intelligence:
            payload["event_context_contract"] = (
                "Material events are dated review hints, not verified financial facts. "
                "Challenge both positive and negative events. Use primary evidence for numeric claims; "
                "request targeted research or abstain when an event changes the thesis but is unresolved. "
                "Calendar dates marked medium/low confidence are estimates, not confirmed releases.")
            if symbol in {'MU', 'EQIX', 'KKR'}:
                payload['valuation_contract'] = {
                    'required_method': core_intelligence.METHODS[symbol],
                    'instruction': 'Use the supplied matching per-share evidence, not generic EPS. Derived historical normalization is INTERNAL_SCENARIO, not consensus; challenge its applicability.'}
            canonical_rows = [row for row in evidence_rows
                              if str(row.get("evidence_id") or "").startswith("core_")]
            compact_canonical = [{
                key: row.get(key) for key in (
                    "evidence_id", "metric", "value", "unit", "period", "field_state",
                    "source_type", "source_document", "source_timestamp", "source_tier",
                    )
            } for row in canonical_rows]
            for compact, original in zip(compact_canonical, canonical_rows):
                fact = (original.get("metadata") or {}).get("canonical_fact") or {}
                compact["accounting"] = {key: fact.get(key) for key in (
                    "period_start", "period_end", "period_kind", "accounting_basis",
                    "consolidation", "definition", "basis")}
                if original.get('metric') == 'mid_cycle_eps':
                    compact['normalization'] = {key: fact.get(key) for key in (
                        'formula_version', 'median_net_margin', 'current_revenue', 'share_count', 'inputs', 'counterevidence')}
            canonical_ids = {row["evidence_id"] for row in compact_canonical}
            payload["evidence_registry"] = compact_canonical + [
                row for row in payload["evidence_registry"] if row["evidence_id"] not in canonical_ids
            ][:16]
            payload["research_policy_version"] = core_intelligence.POLICY_VERSION
            payload["prompt_version"] = core_intelligence.PROMPT_VERSION
            payload["material_fingerprint"] = packet_fp
            payload["canonical_financials"] = {
                key: value for key, value in (record.get("company_facts") or {}).items()
                if key not in {"metric_sources", "debt_reconciliation"}}
            cf = record.get("company_facts") or {}
            cf_sources = cf.get("metric_sources") or {}
            if all((cf_sources.get(k) or {}).get("reconciliation_status") == "DERIVED_VERIFIED"
                   for k in ("capex", "free_cash_flow")):
                payload["cash_flow_evidence_contract"] = {
                    "version": "QUARTER_FROM_YTD-v1.0",
                    "instruction": "Quarterly SEC statements may be unaudited. Reconciled quarterly cash flow derived from two filed cumulative statements is not missing merely because a separate audited quarter was not published. Cite the dated canonical evidence, state the definition and rounding, and retain any genuinely unresolved debt or other risk.",
                    "capex_definition": (cf_sources.get("capex") or {}).get("tag"),
                    "fcf_definition": (cf_sources.get("free_cash_flow") or {}).get("tag"),
                    "rounding_caution": (cf_sources.get("free_cash_flow") or {}).get("rounding_caution"),
                    "input_documents": (cf_sources.get("free_cash_flow") or {}).get("input_facts"),
                }
            payload["source_record"].pop("company_facts", None)
            if symbol in FUND_ISSUERS:
                payload["legacy_collection_flags_optional"] = [
                    gap for gap in payload["source_record"].get("open_gaps") or []
                    if gap not in _fund_policy_gaps([gap])]
                payload["source_record"]["open_gaps"] = _fund_policy_gaps(
                    payload["source_record"].get("open_gaps") or [])
                payload["fund_research_contract"] = {
                    "version": "ASSET_ROLE_NOT_UNIVERSAL_CAGR-v1.1",
                    "five_year_cagr_required": False,
                    "consensus_required": False,
                    "mandate_fee_and_current_role_evidence_required": True,
                    "missing_optional_fields_do_not_complete_valuation_automatically": True}
                if symbol in core_ig_qs.RESEARCH_ONLY_EXTENSIONS:
                    payload["fund_research_contract"]["required_role_method"] = core_intelligence.METHODS.get(symbol)
                    payload["fund_research_contract"]["asset_specific_scope"] = (
                        "VGIT is intermediate Treasury duration risk, not cash or an earnings company. Use dated yield/duration, fees and rates; no guaranteed capital value. "
                        "KMLM is non-equity futures trend exposure, not DBMF's exact holdings or guaranteed zero correlation. "
                        "GLD is a distinct gold trust with its own fees; do not rename it GLDM or create a second gold target.")
                if symbol in {"GLD", "KMLM"}:
                    payload["fund_research_contract"]["tracking_contract_version"] = "FUND-TRACKING-v1.0"
                    payload["fund_research_contract"]["tracking_instruction"] = (
                        "Use the dated canonical NAV/tracking and signed inventory. GLD morning fixing NAV is not the 16:15 IIV; "
                        "compare only aligned midpoint/IIV observations. Reconciled issuer bullion backing is sufficient for this research role; "
                        "independent vault auditing and a separately licensed spot feed are confidence limitations, not universal prerequisites. "
                        "KMLM gross futures notional is not capital invested, collateral is not another futures overlay. "
                        "Measured correlation is descriptive, not a guarantee and not a solvency requirement; absent optional historical statistics "
                        "must remain explicit rather than imply missing dated inventory that is actually present.")
            payload["quote"] = {key: quote.get(key) for key in (
                "ticker", "price", "market_as_of", "forward_pe", "source", "metadata_source", "feed")}
            primary = record.get("primary_reconciliation") or {}
            payload["primary_reconciliation"] = {key: primary.get(key) for key in (
                "debt_reconciliation", "revenue_quality_bridge", "cash_flow_warning",
                "subsequent_event_caution", "liquidity_survivability_bounds",
                "earnings_normalization_warning", "corporate_financing_bridge", "valuation_source_contract", "financing_scope_caution",
                "period_end", "published_at", "url") if primary.get(key)}
            payload.pop("future_contribution_context", None)
            payload.pop("approved_monthly_contribution_usd", None)
            payload["previous_investment_card"] = {
                key: value for key, value in (core_intelligence.latest_cards(conn).get(symbol) or {}).items()
                if key in {"thesis", "valuation", "critical_gaps", "next_review_trigger"}}
            prior = core_intelligence.latest_cards(conn).get(symbol) or {}
            strategic_age = core_intelligence.age_days(prior.get("last_strategic_review"))
            payload["review_level"] = (
                "STRATEGIC" if strategic_age is None or strategic_age >= 270 else "VALUATION_UPDATE")
        return payload

    def current_evidence() -> list[dict[str, Any]]:
        rows = db.opportunity_evidence(conn, symbol, limit=100)
        if valuation_evidence and not any(
                row.get("evidence_id") == valuation_evidence["evidence_id"] for row in rows):
            rows.append(valuation_evidence)
        if intelligence:
            canonical = [
                *core_intelligence.canonical_evidence(symbol, record),
                *core_intelligence.primary_evidence(record.get("primary_reconciliation") or {}),
            ]
            if canonical:
                primary_metrics = {row["metric"] for row in canonical}
                rows = [row for row in rows if row.get("metric") not in primary_metrics]
                rows.extend(canonical)
            if ((record.get("company_facts") or {}).get("debt") is None
                    and (record.get("primary_reconciliation") or {}).get("debt_reconciliation", {}).get("status") != "DERIVED_VERIFIED"):
                rows = [row for row in rows if row.get("metric") != "debt"]
            rows.extend(core_intelligence.annual_metric_evidence(conn, symbol, record))
        return rows

    evidence = current_evidence()
    agent = runner or AgentRunner(cfg, conn, job_name="core_ig_qs_assessment")
    assessment_max_tokens = max(2200, min(4800, int(
        cfg.llm_budget_cfg.get("max_completion_tokens_by_task", {}).get(
            "core_ig_qs_assessment", 3600
        )
    )))
    payload = payload_for(evidence)
    if intelligence and isinstance(agent, AgentRunner):
        # Tune only the bounded CORE card update, never shared EBD/EIT settings.
        import copy
        card_cfg = copy.copy(cfg)
        card_cfg.strategy = copy.deepcopy(cfg.strategy)
        effort = str(core_intelligence.settings(cfg).get("assessment_reasoning_effort", "low"))
        if effort not in {"low", "medium"}:
            raise ValueError("unsupported CORE card reasoning effort")
        card_cfg.strategy["llm_router"]["reasoning"]["analyst"]["effort"] = effort
        agent = AgentRunner(card_cfg, conn, run_id=agent.run_id, job_name=agent.job_name, client=agent.client)
        payload["bounded_card_reasoning_effort"] = effort
    result = recovered or agent.run(
        agent_name="core_ig_qs_assessment",
        task_type="core_ig_qs_assessment",
        prompt_file=("prompts/agents/core_ig_qs_investment_update_v2.md" if intelligence
                     else "prompts/agents/core_ig_qs_assessment.md"),
        payload=payload, schema_model=core_intelligence.InvestmentUpdate if intelligence else CoreIGQSAssessmentOutput,
        max_tokens=assessment_max_tokens, ticker=symbol, mode="core",
        max_repair_attempts=0, allow_provider_retry=False,
        request_timeout_seconds=40,
    )
    calls = 0 if recovered else 1
    if (intelligence and result.ok and result.data and recovered is None
            and core_intelligence.cash_flow_gap_conflicts(result.data, record)):
        payload = {**payload, "consistency_feedback": {
            "issue": "AUDITED_QUARTER_REQUEST_CONTRADICTS_CURRENT_VERIFIED_CASH_FLOW",
            "conflicting_gaps": core_intelligence.cash_flow_gap_conflicts(result.data, record),
            "instruction": "Re-evaluate these gaps against the supplied canonical quarterly facts. A separate audited quarter is not required. Retain all unrelated debt, solvency and valuation uncertainty. No further model correction rounds."}}
        result = agent.run(
            agent_name="core_ig_qs_assessment", task_type="core_ig_qs_assessment",
            prompt_file="prompts/agents/core_ig_qs_investment_update_v2.md", payload=payload,
            schema_model=core_intelligence.InvestmentUpdate, max_tokens=assessment_max_tokens,
            ticker=symbol, mode="core", max_repair_attempts=0, allow_provider_retry=False,
            request_timeout_seconds=40)
        calls += 1
    if result.ok and result.data and result.data.get("research_requests") and recovered is None and calls < 2:
        service = gateway_service or web_research_gateway.gateway(cfg, conn)
        enrichment = service.resolve_agent_requests(
            symbol, _research_bundle(conn, symbol, record), mode="CORE_AUTO",
            requests_=result.data.get("research_requests") or [],
            requester="core_ig_qs_assessment",
        )
        new_rows = list(enrichment.get("evidence") or [])
        if new_rows:
            if intelligence:
                record = core_intelligence.attach_material_evidence(conn, symbol, record)
                packet_fp = core_intelligence.material_fingerprint(record)
            evidence = current_evidence()
            payload = payload_for(evidence, research_round={
                "round": 1, "status": enrichment.get("status"),
                "evidence_ids": [row.get("evidence_id") for row in new_rows],
                "no_more_research_rounds": True})
            if intelligence:
                payload["bounded_card_reasoning_effort"] = str(
                    core_intelligence.settings(cfg).get("assessment_reasoning_effort", "low"))
            rerun = agent.run(
                agent_name="core_ig_qs_assessment",
                task_type="core_ig_qs_assessment",
                prompt_file=("prompts/agents/core_ig_qs_investment_update_v2.md" if intelligence
                             else "prompts/agents/core_ig_qs_assessment.md"),
                payload=payload,
                schema_model=core_intelligence.InvestmentUpdate if intelligence else CoreIGQSAssessmentOutput,
                max_tokens=assessment_max_tokens, ticker=symbol, mode="core",
                max_repair_attempts=0, allow_provider_retry=False,
                request_timeout_seconds=40,
            )
            calls += 1
            if rerun.ok and rerun.data:
                result = rerun
            elif intelligence:
                failed = {"status": "ENRICHMENT_REASSESSMENT_FAILED", "ticker": symbol,
                          "calls": calls, "capital_readiness": "WATCH",
                          "provider_status": rerun.status}
                core_intelligence.record_attempt(conn, symbol, packet_fp, failed)
                return failed
    if not result.ok or not result.data:
        failed = {"status": str(result.status or "UNAVAILABLE").upper(),
                  "ticker": symbol, "calls": calls, "capital_readiness": "WATCH"}
        if intelligence:
            core_intelligence.record_attempt(conn, symbol, packet_fp, failed)
        return failed
    output = _normalize_assessment_scores(dict(result.data))
    if intelligence:
        output = core_intelligence.reconcile_assessment_gaps(output, record)
        conflicts = core_intelligence.cash_flow_gap_conflicts(output, record)
        if conflicts:
            output["evidence_consistency"] = {"status": "CONTRADICTORY_GAP", "gaps": conflicts}
            output["critical_evidence_gaps"] = [*output.get("critical_evidence_gaps", []),
                                                "agent_gap_contradicts_verified_quarter_cash_flow"]
        output.update({
            "capital_readiness": "WATCH", "forward_return": {
                "base_5y_pct": None, "bear_5y_pct": None, "bull_5y_pct": None,
                "assumptions": [], "source_as_of": None},
            "fundamental_change": output.get("persistence_mechanism"),
            "fundamental_change_verified": False, "holdings_fee_reviewed": False,
            "wrapper_exposure_reviewed": False, "data_gaps": output.get("critical_evidence_gaps") or [],
        })
        output["reference_quote"] = {"price": quote.get("price"), "market_as_of": quote.get("market_as_of")}
        if recovered:
            output["schema_recovery"] = {"source_agent_run_id": recovered.agent_run_id,
                                         "schema_version": "CORE-CARD-SCHEMA-v1.2", "new_model_calls": 0}
    if str(output.get("ticker") or "").upper() != symbol:
        return {"status": "TICKER_MISMATCH", "ticker": symbol, "calls": calls,
                "capital_readiness": "WATCH"}
    known_ids = {
        str(row.get("evidence_id") or row.get("fingerprint"))
        for row in (payload["evidence_registry"] if intelligence else evidence)
        if row.get("evidence_id") or row.get("fingerprint")
    }
    cited_ids = {
        str(evidence_id)
        for claim in output.get("claims") or []
        for evidence_id in claim.get("evidence_ids") or []
    }
    if intelligence:
        cited_ids.update(output.get("financial_evidence_ids") or [])
        cited_ids.update((output.get("valuation_inputs") or {}).get("evidence_ids") or [])
        cited_ids.update((output.get("asset_role_assessment") or {}).get("evidence_ids") or [])
    invalid_ids = sorted(cited_ids - known_ids)
    gaps = _investment_research_gaps(cfg, list(output.get("data_gaps") or []))
    forward = output.get("forward_return") or {}
    is_fund = symbol in FUND_ISSUERS
    ready_fields = (
        output.get("thesis_status") not in {None, "UNKNOWN"},
        output.get("valuation_state") not in {None, "UNKNOWN"},
        output.get("revisions") not in {None, "UNKNOWN"},
        all(isinstance(forward.get(key), (int, float))
            for key in ("base_5y_pct", "bear_5y_pct", "bull_5y_pct")),
        bool(forward.get("assumptions") and forward.get("source_as_of")),
        bool(output.get("holdings_fee_reviewed")) if is_fund
        else bool(output.get("fundamental_change_verified")),
        bool(output.get("key_risk") and output.get("invalidation")
             and output.get("why_not_wait")),
        bool(cited_ids),
        float(output.get("confidence") or 0) >= 60,
    )
    if intelligence:
        model = core_intelligence.valuation_model(
            output.get("valuation_inputs"), evidence_ids=known_ids)
        model_problem = core_intelligence.validate_model_facts(
            output.get("valuation_inputs"), evidence, ticker=symbol, record=record)
        critical = list(output.get("critical_evidence_gaps") or [])
        if is_fund:
            critical = _fund_policy_gaps(critical)
        critical.extend(core_intelligence.claim_period_issues(output, evidence))
        financial_gaps, financial_metrics = core_intelligence.financial_fact_check(
            output, evidence, record)
        critical.extend(financial_gaps)
        output["validated_financial_metrics"] = financial_metrics
        if financial_gaps:
            output["financial_status"] = "UNRESOLVED"
        if model_problem:
            critical.append(model_problem)
            output["valuation_inputs"] = None
        output["critical_evidence_gaps"] = list(dict.fromkeys(critical))
        ready_fields = (
            output.get("thesis_status") in {"THESIS_INTACT", "THESIS_STRENGTHENING"},
            output.get("financial_status") == "VERIFIED",
            (model.get("status") == "SCENARIO_DERIVED" and not model_problem)
            or core_intelligence.validate_role_assessment(
                output.get("asset_role_assessment"), record, known_ids, ticker=symbol),
            bool(output.get("key_risk") and output.get("invalidation")),
            bool(cited_ids), not critical,
            float(output.get("confidence") or 0) >= 70,
        )
        output["capital_readiness"] = "READY" if all(ready_fields) and not invalid_ids else (
            "BLOCKED" if output.get("financial_status") == "HARD_BLOCK" else "WATCH")
        # Missing optional consensus, peers or a five-year target remains advisory.
        gaps = critical
        output["material_fingerprint"] = packet_fp
        output["research_policy_version"] = core_intelligence.POLICY_VERSION
        output["review_level"] = payload["review_level"]
        output["prompt_version"] = core_intelligence.PROMPT_VERSION
        from pathlib import Path
        import hashlib
        output["prompt_sha256"] = hashlib.sha256(
            Path("prompts/agents/core_ig_qs_investment_update_v2.md").read_bytes()).hexdigest()
    if invalid_ids:
        gaps.append("unsupported_evidence_reference")
    if output.get("capital_readiness") == "READY" and (gaps or not all(ready_fields)):
        output["capital_readiness"] = "WATCH"
        gaps.append("capital_readiness_validation_failed")
    output["ticker"] = symbol
    output["data_gaps"] = list(dict.fromkeys(gaps))[:8]
    output["validated_evidence_ids"] = sorted(cited_ids & known_ids)
    output["invalid_evidence_ids"] = invalid_ids
    output["calls"] = calls
    output["status"] = output["capital_readiness"] if intelligence else (
        "READY" if output["capital_readiness"] == "READY" else "WATCH")
    core_ig_qs.save_assessment(
        conn, symbol, output, agent_run_id=getattr(result, "agent_run_id", None),
    )
    if intelligence:
        core_intelligence.record_attempt(conn, symbol, packet_fp, output)
    return output


def agent_research(cfg: Any, conn: Any, ticker: str,
                   record: dict[str, Any], *, runner: Any = None,
                   gateway_service: Any = None, force: bool = False) -> dict[str, Any]:
    """Let an agent request bounded source research, never a capital action."""
    from services.agent_runner import AgentRunner
    from services.agent_schemas import CoreIGQSResearchPlanOutput

    symbol = ticker.upper()
    if symbol not in EQUITIES | set(FUND_ISSUERS):
        raise ValueError("not an IG-QS instrument")
    from services import core_ig_qs
    portfolio_context = core_ig_qs.research_portfolio_context(
        conn, core_ig_qs.validate(cfg), symbol,
        position_snapshot_complete=bool(
            core_ig_qs.settings(cfg).get("position_snapshot_complete")
        ),
    )
    filing_seeds = record.get("official_filing_seeds")
    filing_error = record.get("official_filing_error")
    if not isinstance(filing_seeds, list):
        filing_seeds, filing_error = _official_filing_seeds(cfg, symbol)
    filing_urls = [item["url"] for item in filing_seeds]
    from services import core_intelligence
    intelligence = core_intelligence.enabled(cfg)
    if intelligence:
        record = core_intelligence.apply_primary(
            record, core_intelligence.latest_primary(conn, symbol))
        record = core_intelligence.attach_material_evidence(conn, symbol, record)
        due, _, reason = core_intelligence.research_due(conn, symbol, record, force=force)
        if not due:
            return {"status": "CACHED_UNCHANGED", "llm_calls": 0,
                    "evidence_ids": [], "capital_status": "WATCH_ONLY", "reason": reason}
    bundle = _research_bundle(conn, symbol, record, filing_seeds=filing_seeds)
    if intelligence and record.get("primary_reconciliation"):
        rows = [*(bundle.get("evidence_registry") or []),
                *core_intelligence.primary_evidence(record["primary_reconciliation"])]
        bundle["evidence_registry"] = list({
            str(row["evidence_id"]): row for row in rows if row.get("evidence_id")
        }.values())
    planner = runner or AgentRunner(cfg, conn, job_name="core_ig_qs_research")
    plan = planner.run(
        agent_name="core_ig_qs_research_planner",
        task_type="simple_financial_extraction",
        prompt_file=("prompts/agents/core_ig_qs_source_planner_v2.md" if intelligence else None),
        system_prompt=None if intelligence else (
            "You are the source-gap planner for a research-only long-term portfolio. "
            "Read the supplied source status, dated facts, open gaps, and partial "
            "portfolio context. Use the context only to prioritize research; never "
            "infer full-portfolio weights, cash, or unshown holdings. "
            "Prefer the supplied official_filing_documents as current primary-source "
            "anchors; do not describe stale XBRL facts as the latest reported quarter. "
            "Choose at most two material, answerable questions for this exact ticker. "
            "When open_gaps is nonempty, choose one or two questions; never return "
            "an empty research_requests list for unresolved capital-critical gaps. "
            "Write each question as a concise web search query of at most 15 words, "
            "including ticker, issuer, year, and the needed document or metric. "
            "Use categories business, financials, valuation, events, or "
            "drawdown_context. Ask for official issuer or SEC documents where possible. "
            "Do not claim to browse, invent facts, recommend a trade, or request secrets. "
            "Return only JSON matching the schema."
        ),
        payload={
            "ticker": symbol, "kind": record.get("kind"),
            "company_facts_status": record.get("company_facts_status"),
            "company_facts": record.get("company_facts"),
            "primary_reconciliation": _bounded(record.get("primary_reconciliation") or {}),
            "material_evidence": _bounded(record.get("material_evidence") or []),
            "primary_context_instruction": (
                "Review dated primary_reconciliation facts and material_evidence before asking "
                "for missing information. Distinguish borrowings from finance leases and "
                "avoid double counting. Unresolved reconciliations remain unresolved; "
                "do not treat related but differently defined amounts as contradictions "
                "without checking their accounting basis."),
            "planner_context_version": "CORE-PLANNER-PRIMARY-v1.1",
            "fund_holdings": record.get("fund_holdings"),
            "issuer_reference": record.get("issuer_reference"),
            "official_filing_documents": filing_seeds,
            "official_filing_error": filing_error,
            "portfolio_context": portfolio_context,
            "open_gaps": record.get("open_gaps") or [],
            "source_urls": [row.get("url") for row in record.get("sources") or []],
            "news_headlines_unverified": [
                row.get("headline") for row in (record.get("news") or [])[:3]
            ],
        },
        schema_model=CoreIGQSResearchPlanOutput,
        max_tokens=1400, ticker=symbol, mode="core",
        max_repair_attempts=0, allow_provider_retry=False,
        request_timeout_seconds=30,
    )
    if not plan.ok or not plan.data:
        fallback = deep_research(cfg, conn, symbol, record,
                                 filing_seeds=filing_seeds)
        fallback["status"] = (
            f"PLANNER_{str(plan.status or 'UNAVAILABLE').upper()}_FALLBACK_"
            f"{fallback.get('status') or 'NO_STATUS'}"
        )
        fallback["agent_status"] = plan.status
        fallback["llm_calls"] = 1
        fallback["official_filing_urls"] = filing_urls
        fallback["filing_error"] = filing_error
        return fallback
    if str(plan.data.get("ticker") or "").upper() != symbol:
        return {"status": "AGENT_TICKER_MISMATCH", "evidence_ids": [],
                "capital_status": "WATCH_ONLY", "llm_calls": 1,
                "official_filing_urls": filing_urls, "filing_error": filing_error}
    requests = plan.data.get("research_requests") or []
    if not requests:
        if record.get("open_gaps"):
            fallback = deep_research(cfg, conn, symbol, record,
                                     filing_seeds=filing_seeds)
            fallback["status"] = "PLANNER_EMPTY_FALLBACK_" + str(fallback["status"])
            fallback["llm_calls"] = 1
            fallback["unresolved_gaps"] = plan.data.get("unresolved_gaps") or []
            fallback["official_filing_urls"] = filing_urls
            fallback["filing_error"] = filing_error
            return fallback
        return {"status": "NO_MATERIAL_REQUEST", "evidence_ids": [],
            "unresolved_gaps": plan.data.get("unresolved_gaps") or [],
            "capital_status": "WATCH_ONLY", "llm_calls": 1,
            "official_filing_urls": filing_urls, "filing_error": filing_error}
    service = gateway_service or web_research_gateway.gateway(cfg, conn)
    result = service.resolve_agent_requests(
        symbol, bundle, mode="CORE_MANUAL_DEEP", requests_=requests,
        requester="core_ig_qs_research_planner",
    )
    outcome = _research_outcome(
        result, question=None, llm_calls=1,
        fallback_gaps=record.get("open_gaps") or [],
    )
    outcome["agent_requests"] = requests
    outcome["unresolved_gaps"] = plan.data.get("unresolved_gaps") or []
    outcome["official_filing_urls"] = filing_urls
    outcome["filing_error"] = filing_error
    return outcome
