"""Triggered first-party document ingestion for Opportunity Discovery.

This service is a document sensor, not an investment agent.  It only fetches
SEC/issuer material for an already changed or manually requested ticker,
persists immutable documents, and returns source-grounded text to the existing
evidence extractor.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import logging
import re
import threading
import time
from typing import Any, Iterable
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from lxml import html

from services import db, sec_filings


log = logging.getLogger("company_ir")

_lock = threading.Lock()
_last_request_at: dict[str, float] = {}
_failures: dict[str, int] = {}
_circuit_until: dict[str, float] = {}
_DOCUMENT_WORDS = (
    "earnings", "results", "quarter", "financial-results", "interim-report",
    "annual-report", "investor-presentation", "results-presentation",
)
_MONTHS = {name.casefold(): index for index, name in enumerate((
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
), start=1)}


def _utc(value: datetime | None = None) -> datetime:
    current = value or datetime.now(timezone.utc)
    return current.replace(tzinfo=timezone.utc) if current.tzinfo is None else current.astimezone(timezone.utc)


def _host(url: str) -> str:
    return urlparse(url).hostname.casefold().removeprefix("www.") if urlparse(url).hostname else ""


def _allowed_host(candidate: str, official: str) -> bool:
    left, right = _host(candidate), _host(official)
    return bool(left and right and (left == right or left.endswith("." + right)
                                    or right.endswith("." + left)))


def _get(url: str, *, timeout: float = 20, attempts: int = 3,
         session: Any = requests) -> Any:
    host = _host(url)
    now = time.monotonic()
    if _circuit_until.get(host, 0.0) > now:
        raise RuntimeError(f"official IR circuit open for {host}")
    last_error: Exception | None = None
    for attempt in range(max(int(attempts), 1)):
        with _lock:
            wait = max(0.0, 0.25 - (time.monotonic() - _last_request_at.get(host, 0.0)))
            if wait:
                time.sleep(wait)
            _last_request_at[host] = time.monotonic()
        try:
            response = session.get(
                url, timeout=timeout, headers={
                    "User-Agent": "PortfolioStrategyOS/1.0 official-investor-research",
                    "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.8,*/*;q=0.5",
                },
            )
            if getattr(response, "status_code", None) in {429, 500, 502, 503, 504}:
                raise requests.HTTPError(f"official IR transient HTTP {response.status_code}")
            response.raise_for_status()
            _failures[host] = 0
            return response
        except Exception as exc:
            last_error = exc
            _failures[host] = _failures.get(host, 0) + 1
            if _failures[host] >= 5:
                _circuit_until[host] = time.monotonic() + 300
            if attempt + 1 < attempts:
                time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"official IR request failed after {attempts} attempt(s): {last_error}")


def _text(raw: str) -> tuple[str, Any]:
    tree = html.fromstring(raw)
    for node in tree.xpath("//script|//style|//noscript|//nav|//footer"):
        node.drop_tree()
    return " ".join(tree.text_content().split()), tree


def _pdf_text(raw: bytes, *, max_pages: int = 200,
              max_chars: int = 2_000_000) -> str:
    """Extract bounded text from a first-party PDF; never OCR or infer facts."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF parser dependency unavailable") from exc
    reader = PdfReader(BytesIO(raw), strict=False)
    parts: list[str] = []
    used = 0
    for page in reader.pages[:max(int(max_pages), 1)]:
        text = " ".join(str(page.extract_text() or "").split())
        if not text:
            continue
        remaining = max_chars - used
        if remaining <= 0:
            break
        parts.append(text[:remaining])
        used += len(parts[-1])
    return " ".join(parts)


def _publication_timestamp(raw: str, text: str, url: str) -> str | None:
    candidates = [
        r'<time[^>]+datetime=["\']([^"\']+)',
        r'"datePublished"\s*:\s*"([^"]+)"',
        r'(?:article:published_time|datePublished)[^>]{0,120}?content=["\']([^"\']+)',
    ]
    for pattern in candidates:
        match = re.search(pattern, raw, re.I)
        if match:
            try:
                parsed = datetime.fromisoformat(match.group(1).replace("Z", "+00:00"))
                return _utc(parsed).isoformat(timespec="seconds")
            except ValueError:
                pass
    visible_matches = list(re.finditer(
        r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2}),\s+(20\d{2})\b",
        text[:5000], re.I,
    ))
    if visible_matches:
        def visible_score(match: re.Match[str]) -> int:
            context = text[max(0, match.start() - 250):match.end() + 180].casefold()
            score = 0
            score += 5 * int(any(word in context for word in (
                "earnings", "results", "report for", "announces", "financial results",
            )))
            score += 2 * int(any(word in context for word in ("share facebook", "news release")))
            score -= 4 * int("effective " + match.group(0).casefold() in context)
            score -= 2 * int("quarter ended " + match.group(0).casefold() in context)
            return score
        visible = max(visible_matches, key=visible_score)
        return datetime(int(visible.group(3)), _MONTHS[visible.group(1).casefold()],
                        int(visible.group(2)), tzinfo=timezone.utc).isoformat(timespec="seconds")
    match = re.search(r"\b(20\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])\b", url)
    if match:
        return datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)),
                        tzinfo=timezone.utc).isoformat(timespec="seconds")
    return None


def _document_type(url: str, text: str) -> str:
    value = (url + " " + text[:2000]).casefold()
    if "/earnings/" in value:
        return "EARNINGS_RELEASE"
    if "annual report" in value:
        return "ANNUAL_REPORT"
    if "interim report" in value or "half year" in value:
        return "INTERIM_REPORT"
    if "presentation" in value:
        return "RESULTS_PRESENTATION"
    if any(term in value for term in ("quarter results", "quarterly results", "financial results",
                                      "announces first quarter", "announces second quarter",
                                      "announces third quarter", "announces fourth quarter")):
        return "EARNINGS_RELEASE"
    return "MATERIAL_PRESS_RELEASE"


def _identity(ticker: str, issuer_id: str | None, url: str, content: str,
              published_at: str, document_type: str, source: str,
              accession: str | None = None) -> dict[str, Any]:
    url = urldefrag(url)[0]
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    document_id = "doc_" + hashlib.sha256(
        f"{issuer_id}|{url}|{content_hash}".encode("utf-8")
    ).hexdigest()[:28]
    return {
        "document_id": document_id, "issuer_id": issuer_id,
        "ticker": ticker.upper(), "accession": accession,
        "document_type": document_type, "publication_timestamp": published_at,
        "period": None, "official_source": source, "source_url": url,
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "content_hash": content_hash, "content_text": content,
        "provider_status": "AVAILABLE", "extraction_status": "PENDING",
        "metadata": {},
    }


def as_business_document(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "ticker": str(row["ticker"]).upper(), "issuer_id": row.get("issuer_id"),
        "source": row.get("official_source"), "source_tier": "official",
        "document_type": row.get("document_type"),
        "form": (row.get("metadata") or {}).get("form"),
        "published_at": row.get("publication_timestamp"), "period_end": row.get("period"),
        "url": row.get("source_url"), "accession": row.get("accession"),
        "text": row.get("content_text") or "",
        "retrieved_at": row.get("retrieved_at"), "content_hash": row.get("content_hash"),
        "provider_status": row.get("provider_status", "AVAILABLE"),
        "document_id": row.get("document_id"),
        "metadata": row.get("metadata") or {},
    }


def register_source(conn: Any, *, issuer_id: str, company_name: str,
                    official_ir_url: str, official_newsroom_url: str | None = None,
                    earnings_source_url: str | None = None,
                    session: Any = requests) -> dict[str, Any]:
    """Validate and persist an issuer-level source without ticker-specific logic."""
    response = _get(official_ir_url, session=session)
    page_text, _tree = _text(response.text)
    meaningful = [part.casefold() for part in re.findall(r"[A-Za-z0-9]+", company_name)
                  if len(part) >= 4]
    matched = any(part in page_text.casefold() for part in meaningful[:4])
    status = "VERIFIED" if matched else "IDENTITY_UNCONFIRMED"
    row = {
        "issuer_id": issuer_id, "company_name": company_name,
        "official_ir_domain": _host(str(response.url)),
        "official_ir_url": str(response.url),
        "official_newsroom_url": official_newsroom_url,
        "earnings_source_url": earnings_source_url,
        "source_confidence": "HIGH" if matched else "LOW",
        "last_verified": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "metadata": {"http_status": response.status_code, "identity_matched": matched},
    }
    db.upsert_opportunity_issuer_source(conn, row)
    return row


def _issuer_row(conn: Any, ticker: str) -> tuple[str | None, dict[str, Any] | None]:
    security = db.global_discovery_security(conn, ticker)
    issuer_id = str((security or {}).get("issuer_id") or (security or {}).get("cik") or "") or None
    return issuer_id, db.opportunity_issuer_source(conn, issuer_id) if issuer_id else None


def ingest_sec(cfg: Any, conn: Any, ticker: str, *, as_of: datetime | None = None,
               persist: bool = True, limit: int = 6, session: Any = requests) -> dict[str, Any]:
    current = _utc(as_of)
    if not cfg.is_sec_ready():
        return {"status": "NOT_CONFIGURED", "documents": [], "errors": []}
    issuer_id, _source = _issuer_row(conn, ticker)
    errors: list[str] = []
    documents: list[dict[str, Any]] = []
    try:
        filings = sec_filings.recent_company_filings(
            cfg.sec_contact_email, ticker,
            {"8-K", "6-K", "10-Q", "10-K", "20-F", "40-F"},
            limit=max(int(limit), 1), session=session,
        )
    except Exception as exc:
        db.save_opportunity_provider_health(conn, {
            "provider": "SEC", "capability": "official_documents", "status": "PROVIDER_UNAVAILABLE",
            "requests": 1, "successes": 0, "timeouts": int("timeout" in str(exc).casefold()),
            "metadata": {"error_type": type(exc).__name__},
        })
        return {"status": "PROVIDER_UNAVAILABLE", "documents": [], "errors": [str(exc)]}
    for filing in filings:
        filed = str(filing.filed_at)
        try:
            filed_at = datetime.fromisoformat(filed[:10]).replace(tzinfo=timezone.utc)
        except ValueError:
            errors.append(f"{filing.accession}: invalid filing date")
            continue
        if filed_at > current:
            continue
        try:
            fetched = sec_filings.filing_text_document(
                cfg.sec_contact_email, filing, session=session,
            )
            content = str(fetched.get("text") or "")
            if not content:
                errors.append(f"{filing.accession}: {fetched.get('status')}")
                continue
            form_type = {
                "10-Q": "INTERIM_REPORT", "10-K": "ANNUAL_REPORT",
                "20-F": "ANNUAL_REPORT", "40-F": "ANNUAL_REPORT",
            }.get(filing.form)
            doc_type = form_type or _document_type(str(fetched.get("url") or ""), content)
            row = _identity(
                ticker, issuer_id, str(fetched.get("url") or filing.index_url), content,
                filed_at.isoformat(timespec="seconds"), doc_type, "SEC EDGAR", filing.accession,
            )
            row["metadata"] = {"form": filing.form, "company": filing.company,
                               "index_url": filing.index_url}
            if persist:
                db.save_opportunity_document(conn, row)
            documents.append(as_business_document(row))
        except Exception as exc:
            errors.append(f"{filing.accession}: {exc}")
    status = "AVAILABLE" if documents and not errors else "DATA_DEGRADED" if documents else "NO_RECENT_DOCUMENTS"
    db.save_opportunity_provider_health(conn, {
        "provider": "SEC", "capability": "official_documents", "status": status,
        "requests": 1 + len(filings), "successes": len(documents),
        "empty_results": int(not documents), "unique_tickers": int(bool(documents)),
        "metadata": {"ticker": ticker.upper(), "errors": len(errors)},
    })
    return {"status": status, "documents": documents, "errors": errors,
            "filings_seen": len(filings)}


def _candidate_links(base_url: str, raw: str, *, max_links: int = 12) -> list[str]:
    try:
        tree = html.fromstring(raw)
    except Exception:
        return []
    output: list[str] = []
    for node in tree.xpath("//a[@href]"):
        href = urldefrag(urljoin(base_url, str(node.get("href") or "")))[0]
        label = " ".join(node.text_content().split()).casefold()
        searchable = (label + " " + href).casefold()
        if not href.startswith("http") or not _allowed_host(href, base_url):
            continue
        if not any(word in searchable for word in _DOCUMENT_WORDS):
            continue
        if href not in output:
            output.append(href)
        if len(output) >= max(int(max_links), 1):
            break
    return output


def _is_listing_page(url: str) -> bool:
    path = urlparse(urldefrag(url)[0]).path.rstrip("/").casefold()
    leaf = path.rsplit("/", 1)[-1]
    return leaf in {
        "investors", "investor-relations", "newsroom", "earnings", "results-reports",
    }


def ingest_official_ir(cfg: Any, conn: Any, ticker: str, *,
                       as_of: datetime | None = None, persist: bool = True,
                       session: Any = requests) -> dict[str, Any]:
    current = _utc(as_of)
    issuer_id, source = _issuer_row(conn, ticker)
    if not source or source.get("status") != "VERIFIED":
        return {"status": "SOURCE_NOT_CONFIGURED", "documents": [], "errors": []}
    official_url = str(source.get("official_ir_url") or "")
    seed_urls = [url for url in (
        source.get("earnings_source_url"), official_url, source.get("official_newsroom_url")
    ) if url]
    errors: list[str] = []
    candidates: list[str] = []
    for seed in seed_urls:
        try:
            response = _get(str(seed), session=session)
            if not _allowed_host(str(response.url), official_url):
                raise RuntimeError("official source redirected outside the registered issuer domain")
            candidates.append(urldefrag(str(response.url))[0])
            candidates.extend(_candidate_links(str(response.url), response.text))
        except Exception as exc:
            errors.append(f"{seed}: {exc}")
    documents: list[dict[str, Any]] = []
    for url in list(dict.fromkeys(candidates))[:12]:
        if _is_listing_page(url):
            continue
        try:
            response = _get(url, session=session)
            content_type = str(response.headers.get("Content-Type") or "").casefold()
            if "pdf" in content_type or str(response.url).casefold().endswith(".pdf"):
                content = _pdf_text(bytes(response.content))
                if len(content) < 300:
                    errors.append(f"{url}: PDF contains no extractable text")
                    continue
            else:
                content, _tree = _text(response.text)
            if len(content) < 300:
                continue
            published = _publication_timestamp(
                "" if "pdf" in content_type else response.text,
                content, str(response.url),
            )
            if not published:
                errors.append(f"{url}: publication timestamp unavailable")
                continue
            if datetime.fromisoformat(published) > current:
                continue
            row = _identity(
                ticker, issuer_id, str(response.url), content, published,
                _document_type(str(response.url), content), "Official Company IR",
            )
            row["metadata"] = {"official_ir_domain": source.get("official_ir_domain")}
            if "pdf" in content_type or str(response.url).casefold().endswith(".pdf"):
                row["metadata"]["content_format"] = "PDF"
            if persist:
                db.save_opportunity_document(conn, row)
            documents.append(as_business_document(row))
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    status = "AVAILABLE" if documents and not errors else "AVAILABLE_WITH_GAPS" if documents else (
        "PROVIDER_UNAVAILABLE" if errors else "NO_DOCUMENTS"
    )
    db.save_opportunity_provider_health(conn, {
        "provider": "COMPANY_IR", "capability": "official_documents", "status": status,
        "requests": len(candidates) + len(seed_urls), "successes": len(documents),
        "empty_results": int(not documents), "unique_tickers": int(bool(documents)),
        "metadata": {"ticker": ticker.upper(), "errors": len(errors)},
    })
    return {"status": status, "documents": documents, "errors": errors,
            "urls_seen": len(candidates)}


def refresh_triggered(cfg: Any, conn: Any, tickers: Iterable[str], *,
                      as_of: datetime | None = None, persist: bool = True,
                      include_sec: bool = True, session: Any = requests) -> dict[str, Any]:
    settings = (getattr(cfg, "opportunity_discovery_v3_cfg", {}) or {}).get("official_documents", {})
    limit = max(int(settings.get("tickers_per_run", 12)), 1)
    documents: list[dict[str, Any]] = []
    results: dict[str, Any] = {}
    for ticker in list(dict.fromkeys(str(value).upper() for value in tickers if value))[:limit]:
        sec_result = ingest_sec(
            cfg, conn, ticker, as_of=as_of, persist=persist, session=session,
        ) if include_sec else {"status": "SKIPPED", "documents": [], "errors": []}
        ir_result = ingest_official_ir(
            cfg, conn, ticker, as_of=as_of, persist=persist, session=session,
        )
        ticker_docs = list(sec_result.get("documents") or []) + list(ir_result.get("documents") or [])
        documents.extend(ticker_docs)
        results[ticker] = {
            "sec": sec_result.get("status"), "ir": ir_result.get("status"),
            "documents": len(ticker_docs),
            "errors": [*(sec_result.get("errors") or []), *(ir_result.get("errors") or [])],
        }
    return {"status": "AVAILABLE" if documents else "DATA_DEGRADED",
            "tickers": len(results), "documents": documents, "results": results}
