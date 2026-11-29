"""SEC EDGAR discovery and ownership parsing using first-party public data."""
from __future__ import annotations

import hashlib
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

import requests

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
LATEST_FEED_URL = "https://www.sec.gov/cgi-bin/browse-edgar"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

_ticker_cache: tuple[datetime, dict[str, str], dict[str, str]] | None = None
_request_lock = threading.Lock()
_last_request_at = 0.0
_consecutive_failures = 0
_circuit_open_until = 0.0


class SECResourceUnavailable(RuntimeError):
    """A permanent response for one resource; it must not poison SEC globally."""


def contact_is_configured(contact_email: str) -> bool:
    value = str(contact_email or "").strip().casefold()
    return bool("@" in value and not value.endswith("@example.com")
                and value not in {"you@example.com", "portfolio-os@example.com"})


def headers(contact_email: str) -> dict[str, str]:
    contact = (contact_email or "portfolio-os@example.com").strip()
    return {
        "User-Agent": f"PortfolioStrategyOS/1.0 {contact}",
        "Accept-Encoding": "gzip, deflate",
    }


def _get(session: Any, url: str, contact_email: str, *, timeout: float = 25,
         params: dict[str, Any] | None = None, attempts: int = 3):
    """Rate-limited SEC GET with bounded exponential backoff."""
    global _last_request_at, _consecutive_failures, _circuit_open_until
    if not contact_is_configured(contact_email):
        raise RuntimeError("SEC_CONTACT_EMAIL is not configured with a real contact address")
    if _circuit_open_until > time.monotonic():
        raise RuntimeError("SEC provider circuit is open after repeated failures")
    last_error: Exception | None = None
    for attempt in range(max(int(attempts), 1)):
        with _request_lock:
            wait = max(0.0, 0.12 - (time.monotonic() - _last_request_at))
            if wait:
                time.sleep(wait)
            _last_request_at = time.monotonic()
        try:
            response = session.get(
                url, params=params, headers=headers(contact_email), timeout=timeout,
            )
            status = getattr(response, "status_code", None)
            if status in {400, 404, 410}:
                raise SECResourceUnavailable(f"SEC resource HTTP {status}: {url}")
            if status in {429, 500, 502, 503, 504}:
                raise requests.HTTPError(f"SEC transient HTTP {status}")
            response.raise_for_status()
            _consecutive_failures = 0
            return response
        except SECResourceUnavailable:
            # A foreign issuer without Company Facts or a stale CIK mapping is
            # a per-symbol absence, not a provider outage. Do not retry it and
            # do not open the shared circuit for valid issuers behind it.
            raise
        except Exception as exc:
            last_error = exc
            _consecutive_failures += 1
            if _consecutive_failures >= 5:
                _circuit_open_until = time.monotonic() + 300
            if attempt + 1 < attempts:
                time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"SEC request failed after {attempts} attempt(s): {last_error}")


def fingerprint(*parts: Any) -> str:
    value = "|".join(re.sub(r"\s+", " ", str(p or "").strip().lower()) for p in parts)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _local(tag: str) -> str:
    return tag.split("}")[-1]


def _first_text(node: ET.Element, name: str) -> str:
    for child in node.iter():
        if _local(child.tag) == name and child.text:
            return child.text.strip()
    return ""


def _field_value(node: ET.Element, name: str) -> str:
    for child in node.iter():
        if _local(child.tag) != name:
            continue
        direct = (child.text or "").strip()
        if direct:
            return direct
        return _first_text(child, "value")
    return ""


def _to_float(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(str(value).replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


def ticker_cik_maps(contact_email: str, *, session=requests,
                    max_age_hours: float = 24) -> tuple[dict[str, str], dict[str, str]]:
    """Return ticker->CIK and CIK->ticker maps with an in-process TTL."""
    global _ticker_cache
    now = datetime.now(timezone.utc)
    if _ticker_cache and now - _ticker_cache[0] < timedelta(hours=max_age_hours):
        return _ticker_cache[1], _ticker_cache[2]
    response = _get(session, TICKER_MAP_URL, contact_email)
    payload = response.json()
    ticker_to_cik: dict[str, str] = {}
    cik_to_ticker: dict[str, str] = {}
    for row in payload.values():
        ticker = str(row.get("ticker", "")).upper()
        try:
            cik = str(int(row.get("cik_str"))).zfill(10)
        except (TypeError, ValueError):
            continue
        if ticker:
            ticker_to_cik[ticker] = cik
            cik_to_ticker.setdefault(cik, ticker)
    _ticker_cache = (now, ticker_to_cik, cik_to_ticker)
    return ticker_to_cik, cik_to_ticker


def company_facts(contact_email: str, cik: str, *, session=requests) -> dict[str, Any]:
    response = _get(
        session, COMPANY_FACTS_URL.format(cik=str(cik).zfill(10)),
        contact_email, timeout=30,
    )
    return response.json()


@dataclass(frozen=True)
class SecFiling:
    ticker: str
    cik: str
    company: str
    form: str
    accession: str
    filed_at: str
    index_url: str
    primary_document: str = ""


def latest_filings(contact_email: str, universe: Iterable[str] | None, forms: Iterable[str],
                   *, count: int = 100, start: int = 0,
                   session=requests) -> list[SecFiling]:
    """Read the global latest-filings feed, optionally retaining watched issuers."""
    wanted = None if universe is None else {str(t).upper() for t in universe}
    wanted_forms = {str(form).upper() for form in forms}
    _, cik_to_ticker = ticker_cik_maps(contact_email, session=session)
    response = _get(
        session, LATEST_FEED_URL, contact_email,
        params={"action": "getcurrent", "type": "", "company": "", "dateb": "",
                "owner": "include", "start": max(int(start), 0),
                "count": count, "output": "atom"},
    )
    root = ET.fromstring(response.content)
    out: list[SecFiling] = []
    seen: set[str] = set()
    for entry in root.iter():
        if _local(entry.tag) != "entry":
            continue
        title = _first_text(entry, "title")
        match = re.match(
            r"^(.+?)\s+-\s+(.+?)\s+\((\d{10})\)\s+\((Issuer|Filer|Subject)\)$", title
        )
        if not match:
            continue
        form, company, cik, _role = match.groups()
        form = form.upper()
        ticker = cik_to_ticker.get(cik)
        if not ticker or (wanted is not None and ticker not in wanted) or form not in wanted_forms:
            continue
        accession = _first_text(entry, "id").split("accession-number=")[-1]
        if not accession or accession in seen:
            continue
        link = ""
        for child in entry:
            if _local(child.tag) == "link" and child.attrib.get("rel") == "alternate":
                link = child.attrib.get("href", "")
                break
        seen.add(accession)
        out.append(SecFiling(
            ticker=ticker, cik=cik, company=company, form=form, accession=accession,
            filed_at=_first_text(entry, "updated"), index_url=link,
        ))
    return out


def company_submissions(contact_email: str, cik: str, *, session=requests) -> dict[str, Any]:
    response = _get(
        session, SUBMISSIONS_URL.format(cik=str(cik).zfill(10)), contact_email,
    )
    return response.json()


def recent_company_filings(contact_email: str, ticker: str, forms: Iterable[str],
                           *, limit: int = 20, session=requests) -> list[SecFiling]:
    ticker_to_cik, _ = ticker_cik_maps(contact_email, session=session)
    ticker = ticker.upper()
    cik = ticker_to_cik.get(ticker)
    if not cik:
        return []
    payload = company_submissions(contact_email, cik, session=session)
    company = str(payload.get("name") or ticker)
    recent = (payload.get("filings", {}) or {}).get("recent", {})
    wanted = {str(form).upper() for form in forms}
    out: list[SecFiling] = []
    keys = (recent.get("form", []), recent.get("accessionNumber", []),
            recent.get("filingDate", []), recent.get("primaryDocument", []))
    for form, accession, filed_at, primary in zip(*keys):
        if str(form).upper() not in wanted:
            continue
        acc_no_dash = str(accession).replace("-", "")
        index_url = (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
                     f"{acc_no_dash}/{accession}-index.htm")
        out.append(SecFiling(
            ticker=ticker, cik=cik, company=company, form=str(form).upper(),
            accession=str(accession), filed_at=str(filed_at), index_url=index_url,
            primary_document=str(primary or ""),
        ))
        if len(out) >= limit:
            break
    return out


def _filing_directory(filing: SecFiling) -> str:
    return (f"https://www.sec.gov/Archives/edgar/data/{int(filing.cik)}/"
            f"{filing.accession.replace('-', '')}")


def filing_document_url(filing: SecFiling) -> str:
    if filing.primary_document:
        return f"{_filing_directory(filing)}/{filing.primary_document}"
    return ""


def filing_directory_items(contact_email: str, filing: SecFiling, *,
                           session=requests) -> list[dict[str, Any]]:
    """Return the filing manifest from EDGAR's first-party index JSON."""
    response = _get(
        session, f"{_filing_directory(filing)}/index.json", contact_email,
    )
    return [dict(item) for item in
            (response.json().get("directory", {}) or {}).get("item", [])]


def filing_text_document(contact_email: str, filing: SecFiling, *,
                         limit: int = 500_000, session=requests) -> dict[str, Any]:
    """Fetch the most useful primary/exhibit HTML and retain its exact URL.

    Earnings evidence is commonly attached as EX-99.1 to an 8-K.  Choosing a
    document by size alone can therefore return the legal wrapper rather than
    the results release.  Ranking is generic and filing-form aware.
    """
    candidates: list[tuple[int, int, str]] = []
    direct = filing_document_url(filing)
    if direct:
        candidates.append((350 if filing.form != "8-K" else 220, 0, direct))
    try:
        items = filing_directory_items(contact_email, filing, session=session)
    except Exception:
        items = []
    for item in items:
        name = str(item.get("name") or "")
        low = name.casefold()
        if not low.endswith((".htm", ".html", ".txt")) or "-index" in low:
            continue
        size = int(item.get("size") or 0)
        score = 100
        if re.search(r"(?:ex(?:hibit)?[-_]?99|ex99|991\.htm)", low):
            score = 500
        elif filing.form == "8-K" and re.search(
                r"(?:earnings?[-_]?release|financial[-_]?results|results?[-_]?release)", low):
            score = 480
        elif filing.primary_document and low == filing.primary_document.casefold():
            score = 350
        candidates.append((score, size, f"{_filing_directory(filing)}/{name}"))
    errors: list[str] = []
    for _score, _size, url in sorted(candidates, reverse=True):
        try:
            response = _get(session, url, contact_email, timeout=30)
            raw = response.text
            try:
                from lxml import html
                parsed = html.fromstring(raw)
                for node in parsed.xpath("//script|//style|//noscript"):
                    node.drop_tree()
                value = " ".join(parsed.text_content().split())
            except Exception:
                value = " ".join(re.sub(r"<[^>]+>", " ", raw).split())
            if value:
                return {"url": url, "text": value[:max(int(limit), 1)],
                        "content_type": response.headers.get("Content-Type"),
                        "status": "AVAILABLE"}
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    return {"url": filing.index_url, "text": "", "status": "EXTRACTION_FAILED",
            "errors": errors}


def parse_form4_xml(content: bytes, filing: SecFiling | None = None) -> list[dict[str, Any]]:
    root = ET.fromstring(content)
    if _local(root.tag) != "ownershipDocument":
        return []
    ticker = _first_text(root, "issuerTradingSymbol").upper()
    owner = _first_text(root, "rptOwnerName") or "insider"
    filed_at = filing.filed_at if filing else ""
    accession = filing.accession if filing else ""
    footnotes = {
        str(node.attrib.get("id") or ""): " ".join("".join(node.itertext()).split())
        for node in root.iter() if _local(node.tag) == "footnote" and node.attrib.get("id")
    }
    out: list[dict[str, Any]] = []
    for node in root.iter():
        if _local(node.tag) != "nonDerivativeTransaction":
            continue
        code = _first_text(node, "transactionCode").upper()
        acquired = _field_value(node, "transactionAcquiredDisposedCode").upper()
        direction = "buy" if code == "P" or acquired == "A" and code == "P" else (
            "sell" if code == "S" or acquired == "D" and code == "S" else "other"
        )
        if direction == "other":
            continue
        shares = _to_float(_field_value(node, "transactionShares"))
        price = _to_float(_field_value(node, "transactionPricePerShare"))
        transaction_date = _field_value(node, "transactionDate") or None
        value = shares * price if shares is not None and price is not None else None
        footnote_ids = list(dict.fromkeys(
            str(child.attrib.get("id") or "") for child in node.iter()
            if _local(child.tag) == "footnoteId" and child.attrib.get("id")
        ))
        transaction_footnotes = [footnotes[item] for item in footnote_ids if item in footnotes]
        footnote_text = " ".join(transaction_footnotes).lower()
        if any(phrase in footnote_text for phrase in (
                "initial public offering", "public offering")):
            transaction_context = "IPO_PARTICIPATION"
        elif any(phrase in footnote_text for phrase in (
                "automatically converted", "conversion of", "converted into")):
            transaction_context = "CONVERSION"
        elif code == "P" and price is not None and price > 0:
            transaction_context = "OPEN_MARKET"
        else:
            transaction_context = "UNVERIFIED_PURCHASE" if code == "P" else "OTHER"
        timing_signal_eligible = (
            direction == "buy" and transaction_context == "OPEN_MARKET"
            and price is not None and price > 0
        )
        detail = f"{owner}: {direction} {shares or 0:,.0f} shares"
        if price is not None:
            detail += f" at ${price:,.2f}"
        event = {
            "ticker": ticker or (filing.ticker if filing else ""),
            "source": "sec_form4", "actor": owner,
            "event_type": "form4_transaction", "direction": direction,
            "shares": shares, "delta_shares": shares if direction == "buy" else -(shares or 0),
            "price": price, "transaction_date": transaction_date,
            "delta_pct": None, "value_usd": value, "filed_at": filed_at,
            "accession": accession, "detail": detail,
            "transaction_context": transaction_context,
            "timing_signal_eligible": timing_signal_eligible,
            "footnotes": transaction_footnotes,
        }
        event["fingerprint"] = fingerprint(
            "form4", event["ticker"], accession, owner, direction, shares, price,
            transaction_context,
        )
        out.append(event)
    return out


def form4_transactions(contact_email: str, filing: SecFiling, *, session=requests) -> list[dict[str, Any]]:
    candidates: list[str] = []
    direct = filing_document_url(filing)
    if direct:
        candidates.append(direct)
    try:
        index = _get(
            session, f"{_filing_directory(filing)}/index.json", contact_email,
        )
        for item in (index.json().get("directory", {}) or {}).get("item", []):
            name = str(item.get("name", ""))
            if name.lower().endswith(".xml"):
                candidates.append(f"{_filing_directory(filing)}/{name}")
    except Exception:
        pass
    for url in dict.fromkeys(candidates):
        try:
            response = _get(session, url, contact_email)
            parsed = parse_form4_xml(response.content, filing)
            if parsed:
                return parsed
        except Exception:
            continue
    return []


def recent_form4_transactions(contact_email: str, ticker: str, *, days: int = 30,
                              limit: int = 10, session=requests) -> list[dict[str, Any]]:
    cutoff = datetime.now(timezone.utc).date() - timedelta(days=days)
    out: list[dict[str, Any]] = []
    for filing in recent_company_filings(
            contact_email, ticker, {"4", "4/A"}, limit=limit, session=session):
        try:
            filed = datetime.fromisoformat(filing.filed_at[:10]).date()
        except ValueError:
            filed = cutoff
        if filed < cutoff:
            continue
        out.extend(form4_transactions(contact_email, filing, session=session))
        if len(out) >= limit:
            break
    return out[:limit]


def filing_excerpt(contact_email: str, filing: SecFiling, *, limit: int = 3500,
                   session=requests) -> str:
    """Best-effort primary filing text for the classifier; never a fact source alone."""
    result = filing_text_document(
        contact_email, filing, limit=limit, session=session,
    )
    return str(result.get("text") or "")
