"""Bounded public-web evidence enrichment for shortlisted Opportunities.

This service is a researcher, not a portfolio manager. It can return documents,
facts, gaps, and event state. Action words and position sizes are rejected at
the service boundary.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import ipaddress
import json
import re
import socket
import time
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse
from zoneinfo import ZoneInfo

import requests
from lxml import html

from services import db, opportunity_evidence, web_evidence_integrity


_CAPITAL_KEYS = {"buy", "sell", "send", "armed_watch", "position_size", "amount"}
_SOCIAL_HOSTS = web_evidence_integrity.SOCIAL_DOMAINS
_TRUSTED_MEDIA = web_evidence_integrity.TRUSTED_MEDIA
_MONTHS = {name.casefold(): index for index, name in enumerate((
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
), start=1)}


def _utc(value: datetime | None = None) -> datetime:
    current = value or datetime.now(timezone.utc)
    return current.replace(tzinfo=timezone.utc) if current.tzinfo is None \
        else current.astimezone(timezone.utc)


def _host(url: str) -> str:
    return web_evidence_integrity.domain_of(url)


def _error_detail(exc: Exception) -> str:
    """Exception class name, plus the real HTTP status code when the
    exception carries one (e.g. requests.HTTPError from raise_for_status())
    — without this, every fetch/search failure collapses to the same
    generic "HTTPError" string and web_provider_health's http_403/http_429
    counters (which substring-match "403"/"429" in this text) can never
    fire even when that is the actual cause."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return f"{type(exc).__name__} {status}" if status is not None else type(exc).__name__


def _safe_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.casefold()
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return False
    try:
        address = ipaddress.ip_address(host)
        return not (address.is_private or address.is_loopback or address.is_link_local
                    or address.is_reserved)
    except ValueError:
        pass
    # DNS rebinding protection. DNS failure is a normal unavailable source.
    try:
        for record in socket.getaddrinfo(host, None):
            address = ipaddress.ip_address(record[4][0])
            if address.is_private or address.is_loopback or address.is_link_local:
                return False
    except OSError:
        return False
    return True


def _source_tier(url: str, official_domains: set[str]) -> str:
    return web_evidence_integrity.source_tier(url, official_domains)


def _publication_timestamp(raw: str, visible: str) -> str | None:
    for pattern in (
        r'"datePublished"\s*:\s*"([^"]+)"',
        r'<time[^>]+datetime=["\']([^"\']+)',
        r'(?:article:published_time|datePublished)[^>]{0,120}?content=["\']([^"\']+)',
    ):
        match = re.search(pattern, raw, re.I)
        if not match:
            continue
        try:
            parsed = datetime.fromisoformat(match.group(1).replace("Z", "+00:00"))
            return _utc(parsed).isoformat(timespec="seconds")
        except ValueError:
            continue
    match = re.search(
        r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2}),\s+(20\d{2})\b",
        visible[:6000], re.I,
    )
    if match:
        return datetime(int(match.group(3)), _MONTHS[match.group(1).casefold()],
                        int(match.group(2)), tzinfo=timezone.utc).isoformat(timespec="seconds")
    return None


def _visible(raw: str) -> str:
    # SEC inline XBRL may declare its encoding even in a decoded HTTP response.
    tree = html.fromstring(raw.encode("utf-8"), parser=html.HTMLParser(encoding="utf-8"))
    for node in tree.xpath("//script|//style|//noscript|//nav|//footer"):
        node.drop_tree()
    return " ".join(tree.text_content().split())


def issuer_release_context(ticker: str, document: dict[str, Any], *,
                           now: datetime) -> list[dict[str, Any]]:
    """Supplement the generic parser with explicitly labelled issuer disclosures."""
    text = str(document.get("text") or "").replace("\u2212", "-")
    published = document.get("published_at")
    url = str(document.get("url") or "")
    try:
        if (_utc(datetime.fromisoformat(str(published))) > _utc(now)
                or document.get("source_tier") != "official"
                or not url.startswith("https://")):
            return []
    except ValueError:
        return []
    output = []

    def add(metric, value, match, *, period, unit, definition):
        output.append(opportunity_evidence.make_evidence(
            ticker=ticker, issuer_id=document.get("issuer_id"), metric=metric,
            scope="company", value=value, unit=unit, period=period,
            source_document=url, source_timestamp=published, source_span=match[0],
            source_type="sec_filing" if _host(url) == "sec.gov" else "company_release",
            confidence="HIGH",
            extraction_method="issuer_release_context_v1", now=now,
            metadata={"metric_definition": definition},
        ))

    quarters = {"first": 1, "second": 2, "third": 3, "fourth": 4}
    q = "first|second|third|fourth"
    title = re.search(rf"\breports\s+({q})\s+quarter\s+(20\d{{2}})\s+results\b",
                      text[:3500], re.I)
    bookings = re.search(r"\b(?:Total |Company-wide )?Bookings (increased|decreased) "
                         r"(\d+(?:\.\d+)?)% year-over-year\b", text)
    if title and bookings:
        value = float(bookings[2]) * (-1 if bookings[1] == "decreased" else 1)
        add("orders_growth", value, bookings,
            period=f"{title[2]}Q{quarters[title[1].lower()]}", unit="percent",
            definition="Issuer-reported bookings change year over year; not backlog or realized sales")

    outlook = re.search(
        rf"\bexpects\s+({q})\s+quarter\s+(20\d{{2}})\s+(?:net\s+)?sales\s+"
        r"[^.]{0,110}?\$([\d,]+(?:\.\d+)?)\s+million\s*(?:\+/-|\u00b1)\s*"
        r"\$([\d,]+(?:\.\d+)?)\s+million\b", text, re.I)
    if title and outlook:
        midpoint, half = (float(value.replace(",", "")) * 1_000_000
                          for value in outlook.group(3, 4))
        if midpoint > half > 0:
            period = f"{outlook[2]}Q{quarters[outlook[1].lower()]}"
            add("guidance", {"metric": "revenue", "low": midpoint - half,
                             "midpoint": midpoint, "high": midpoint + half,
                             "currency": "USD", "period": period}, outlook,
                period=period, unit="currency",
                definition="Issuer fiscal quarter sales guidance; not reported revenue or external consensus")

    upfront = re.search(
        r"fiscal quarter and three fiscal quarters ended ([A-Za-z]+ \d{1,2}, 20\d{2}),"
        r"\s+we included upfront license revenue of \$([\d,]+) million and "
        r"\$[\d,]+ million, respectively, within products revenue", text, re.I)
    if upfront:
        try:
            period = datetime.strptime(upfront[1], "%B %d, %Y").date().isoformat()
        except ValueError:
            return output
        add("upfront_license_revenue", float(upfront[2].replace(",", "")) * 1_000_000,
            upfront, period=period, unit="currency",
            definition="Quarterly revenue recognized upon transfer of control in products. "
                       "Not proof of same-period cash receipt or recurring run rate.")
    return output


def _unwrap_result(url: str) -> str:
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    if "uddg" in query:
        return unquote(query["uddg"][0])
    return url


def _duckduckgo(query: str, *, session: Any = requests, timeout: float = 10.0,
                limit: int = 5) -> list[str]:
    response = session.post(
        "https://html.duckduckgo.com/html/", data={"q": query}, timeout=timeout,
        headers={"User-Agent": "PortfolioStrategyOS/1.0 public-evidence-research"},
    )
    response.raise_for_status()
    tree = html.fromstring(response.text)
    output: list[str] = []
    for node in tree.xpath("//a[contains(@class,'result__a')]/@href"):
        url = _unwrap_result(str(node))
        if url not in output and _safe_url(url):
            output.append(url)
        if len(output) >= max(int(limit), 1):
            break
    return output


def _bing(query: str, *, session: Any = requests, timeout: float = 10.0,
          limit: int = 5) -> list[str]:
    response = session.get(
        "https://www.bing.com/search", params={"q": query}, timeout=timeout,
        headers={"User-Agent": "Mozilla/5.0 PortfolioStrategyOS/1.0"},
    )
    response.raise_for_status()
    tree = html.fromstring(response.text)
    output: list[str] = []
    for node in tree.xpath("//li[contains(@class,'b_algo')]//h2/a/@href"):
        url = str(node)
        if url not in output and _safe_url(url):
            output.append(url)
        if len(output) >= max(int(limit), 1):
            break
    return output


def _public_search(query: str, *, session: Any = requests, timeout: float = 10.0,
                   limit: int = 5) -> list[str]:
    results = _duckduckgo(query, session=session, timeout=timeout, limit=limit)
    if results:
        return results
    return _bing(query, session=session, timeout=timeout, limit=limit)


def _official_seed_urls(website: str) -> list[str]:
    parsed = urlparse(website)
    if not parsed.hostname:
        return []
    domain = parsed.hostname.casefold().removeprefix("www.")
    root = f"{parsed.scheme or 'https'}://{domain}"
    return list(dict.fromkeys([
        # IR subdomains vary; discover them generically before falling back to
        # a marketing-site root.  Search results are still preferred below.
        f"https://ir.{domain}/", f"https://investor.{domain}/", f"https://investors.{domain}/",
        root + "/investors", root + "/investor-relations", root + "/company/investors",
        root + "/company/newsroom", website,
    ]))


def _relevant_official_links(base_url: str, raw: str, official_domains: set[str],
                             limit: int = 10) -> list[str]:
    try:
        tree = html.fromstring(raw)
    except Exception:
        return []
    output: list[str] = []
    for node in tree.xpath("//a[@href]"):
        from urllib.parse import urljoin
        url = urljoin(base_url, str(node.get("href") or ""))
        label = " ".join(node.text_content().split()).casefold()
        searchable = (label + " " + url).casefold()
        if not _safe_url(url) or _source_tier(url, official_domains) != "TIER_1":
            continue
        if not any(term in searchable for term in (
            "earnings", "financial-results", "results", "investor-day",
            "investor day", "event", "presentation", "annual-report", "quarter",
        )):
            continue
        if url not in output:
            output.append(url)
        if len(output) >= limit:
            break
    return output


def _questions(ticker: str, company: str, gap_audit: list[dict[str, Any]],
               official_domain: str | None) -> list[dict[str, str]]:
    missing = {str(row.get("field") or "") for row in gap_audit
               if row.get("required_for_capital")}
    domain_filter = f" site:{official_domain}" if official_domain else ""
    output = [{
        "field": "latest_company_evidence",
        "question": f"{company} {ticker} latest official financial results earnings release{domain_filter}",
    }]
    if missing & {
        "latest_revenue", "gross_or_operating_margin", "free_cash_flow", "cash", "debt",
        "inventory_cycle", "capital_expenditures", "pricing_supply_demand",
    }:
        output.append({
            "field": "financials",
            "question": (
                f"{company} {ticker} official results revenue gross margin free cash flow "
                f"inventory capex pricing supply demand guidance{domain_filter}"
            ),
        })
    if "material_event_state" in missing or True:
        output.append({
            "field": "events",
            "question": f"{company} {ticker} official investor day presentation upcoming event{domain_filter}",
        })
    if "analyst_and_estimate_context" in missing:
        output.append({
            "field": "analyst_context",
            "question": f"{ticker} analyst target upgrade latest",
        })
    return output


def _cache_state(bundle: dict[str, Any]) -> str:
    """Material state only: trivial quote ticks must not invalidate web evidence."""
    price = bundle.get("price_response") or {}
    evidence = bundle.get("evidence_registry") or []
    material = {
        "ticker": bundle.get("ticker"),
        "evidence": sorted((
            str(row.get("evidence_id") or ""), str(row.get("source_timestamp") or "")
        ) for row in evidence if row.get("field_state") == "AVAILABLE"),
        "event": {
            key: (bundle.get("event_context") or {}).get(key)
            for key in ("status", "event_type", "event_at")
        },
        "expectation": {
            key: (bundle.get("expectation_change_summary") or {}).get(key)
            for key in ("updated_at", "expectation_score", "revision_history_days")
        },
        # Ten-point momentum buckets invalidate only after a material move.
        "price_bucket": round(float(price.get("momentum_20d") or 0.0) / 10.0),
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def _cache_key(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _event_context(text: str, url: str, published: str, as_of: datetime) -> dict[str, Any] | None:
    lower = text.casefold()
    event_type = next((label for label in (
        "investor day", "capital markets day", "analyst day",
    ) if label in lower), None)
    if not event_type:
        return None
    dates = list(re.finditer(
        r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2}),\s+(20\d{2})\b",
        text, re.I,
    ))
    event_at = None
    for match in dates:
        context_raw = text[max(0, match.start() - 180):match.end() + 260]
        context = context_raw.casefold()
        if event_type in context:
            hour, minute, zone = 23, 59, timezone.utc
            time_match = re.search(
                r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)\s*"
                r"(ET|EST|EDT|PT|PST|PDT|CT|CST|CDT|UTC|GMT)?\b",
                context_raw, re.I,
            )
            if time_match:
                hour = int(time_match.group(1)) % 12
                if time_match.group(3).casefold().startswith("p"):
                    hour += 12
                minute = int(time_match.group(2) or 0)
                zone_name = str(time_match.group(4) or "UTC").upper()
                zone = ZoneInfo({
                    "ET": "America/New_York", "EST": "America/New_York",
                    "EDT": "America/New_York", "PT": "America/Los_Angeles",
                    "PST": "America/Los_Angeles", "PDT": "America/Los_Angeles",
                    "CT": "America/Chicago", "CST": "America/Chicago",
                    "CDT": "America/Chicago",
                }.get(zone_name, "UTC"))
            event_at = datetime(
                int(match.group(3)), _MONTHS[match.group(1).casefold()],
                int(match.group(2)), hour, minute, tzinfo=zone,
            ).astimezone(timezone.utc)
            break
    if event_at is None:
        return None
    if event_at > as_of:
        status = "EVENT_PENDING"
    elif as_of - event_at <= timedelta(days=2):
        status = "POST_EVENT_DATA_PENDING"
    else:
        status = "EVENT_OCCURRED"
    return {
        "status": status, "event_type": event_type.upper().replace(" ", "_"),
        "event_at": event_at.isoformat(timespec="seconds"),
        "reason": f"official {event_type} lifecycle requires post-event research refresh",
        "sources": [url], "publication_timestamp": published,
    }


def validate_result(result: dict[str, Any]) -> dict[str, Any]:
    """Reject any accidental investment recommendation from the research boundary."""
    def keys(value: Any) -> list[str]:
        if isinstance(value, dict):
            return [str(key) for key in value] + [child for item in value.values()
                                                  for child in keys(item)]
        if isinstance(value, list):
            return [child for item in value for child in keys(item)]
        return []
    forbidden = sorted({key for key in keys(result) if key.casefold() in _CAPITAL_KEYS})
    if forbidden:
        raise ValueError(f"web researcher returned forbidden capital fields: {forbidden}")
    for item in result.get("evidence") or []:
        if not item.get("source_document"):
            raise ValueError("web evidence requires source_document")
        if item.get("field_state") == "AVAILABLE" and isinstance(item.get("value"), (int, float)) \
                and not item.get("source_span"):
            raise ValueError("numeric web fact requires source_span")
        if str(item.get("evidence_kind") or "FACT").upper() not in {
                "FACT", "INFERENCE", "SCENARIO"}:
            raise ValueError("invalid web evidence kind")
    return result


def _conflicts(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in evidence:
        if row.get("field_state") != "AVAILABLE":
            continue
        # A secondary page without a verifiable publication timestamp is a
        # research hint, not a peer of dated primary evidence.  It remains in
        # the registry at LOW confidence, but cannot manufacture a critical
        # conflict that suppresses a dated Tier-1 filing/release.
        if row.get("historical_provenance_uncertain") and str(
                row.get("source_tier") or "TIER_3") in {"TIER_3", "TIER_4"}:
            continue
        # Different reporting periods are not conflicting facts. Web pages
        # frequently omit a normalized fiscal period, so use the source date
        # as a conservative period proxy instead of grouping all history into
        # one empty-period bucket.
        period_key = str(row.get("period") or "") or \
            str(row.get("source_timestamp") or "")[:10]
        key = (str(row.get("metric")), str(row.get("scope")),
               str(row.get("entity") or ""), period_key)
        grouped.setdefault(key, []).append(row)
    output = []
    for key, rows in grouped.items():
        values = {json.dumps(row.get("value"), sort_keys=True, default=str) for row in rows}
        if len(values) <= 1:
            continue
        tiers = {str(row.get("source_tier") or "TIER_3") for row in rows}
        # A filing date is not a fiscal period, and several acquisitions can
        # occur in one filing. Keep the safety blocker, but do not assert that
        # distinct or undated events have been proven contradictory.
        comparability_unverified = (any(not row.get("period") for row in rows)
                                    or key[0] == "acquisition")
        output.append({
            "status": ("COMPARABILITY_UNVERIFIED" if comparability_unverified
                       else "CONFLICTING_EVIDENCE"),
            "metric": key[0], "scope": key[1],
            "entity": key[2] or None, "period": key[3] or None,
            "evidence_ids": [row.get("evidence_id") for row in rows],
            "resolution": "TIER_1_PREFERRED" if not comparability_unverified
                          and "TIER_1" in tiers and len(tiers) > 1
                          else "UNRESOLVED",
        })
    return output


def enrich(cfg: Any, conn: Any, ticker: str, bundle: dict[str, Any], *,
           as_of: datetime | None = None, mode: str = "MANUAL_DEEP_RESEARCH",
           persist: bool = True, session: Any = requests,
           search_fn: Callable[..., list[str]] | None = None,
           research_questions: list[dict[str, str]] | None = None,
           budget_override: dict[str, Any] | None = None) -> dict[str, Any]:
    """Search a bounded set of pages and return only evidence candidates."""
    started = time.monotonic()
    current = _utc(as_of)
    settings = (getattr(cfg, "opportunity_discovery_v3_cfg", {}) or {}).get(
        "web_enrichment", {}) or {}
    manual = mode == "MANUAL_DEEP_RESEARCH"
    override = budget_override or {}
    max_searches = int(override.get("max_searches", settings.get(
        "manual_max_searches" if manual else "auto_max_searches", 4 if manual else 2
    )))
    max_pages = int(override.get("max_pages", settings.get(
        "manual_max_pages" if manual else "auto_max_pages", 8 if manual else 4
    )))
    timeout = float(override.get("timeout_seconds", settings.get("timeout_seconds", 10)))
    max_runtime = float(override.get(
        "max_runtime_seconds", settings.get("max_runtime_seconds", 45 if manual else 20)
    ))
    cache_ttl_hours = max(float(settings.get("cache_ttl_hours", 24)), 0.0)
    cache_state = _cache_state(bundle)
    event_status = str((bundle.get("event_context") or {}).get("status") or "")
    force_refresh = event_status in {
        "EVENT_PENDING", "POST_EVENT_DATA_PENDING", "POST_EVENT_RESEARCH_REQUIRED",
    }
    metadata = (bundle.get("valuation_context") or {}).get("company_metadata") or {}
    issuer_id = (bundle.get("universe") or {}).get("issuer_id")
    source_row = db.opportunity_issuer_source(conn, issuer_id) if issuer_id else None
    issuer = db.issuer(conn, issuer_id) if issuer_id else None
    website = str(metadata.get("website") or "")
    official_domains = {_host(url) for url in (
        website, (source_row or {}).get("official_ir_url"),
        (source_row or {}).get("official_newsroom_url"),
        *(bundle.get("research_seed_urls") or []),
    ) if url and _host(url)}
    company = str(metadata.get("longName") or bundle.get("company") or ticker)
    questions = (research_questions or _questions(
        ticker.upper(), company, bundle.get("research_completeness", {}).get(
            "gap_audit", []), next(iter(official_domains), None)
    ))[:max_searches]
    search = search_fn or _public_search
    # Do not burn the finite fetch budget on guessed investor URLs before a
    # bounded search can return the issuer's actual results page.
    seed_urls = [url for url in _official_seed_urls(website) if _safe_url(url)]
    urls: list[tuple[str, str]] = []
    errors: list[str] = []
    search_calls = 0
    cache_hits = 0
    for task in questions:
        if time.monotonic() - started >= max_runtime:
            break
        try:
            key = _cache_key(ticker.upper(), "search", task["question"], cache_state)
            cached = None if force_refresh else db.opportunity_web_cache_get(
                conn, key, as_of=current.isoformat(timespec="seconds")
            )
            if cached:
                found = list((cached.get("payload") or {}).get("urls") or [])
                cache_hits += 1
            else:
                found = search(task["question"], session=session, timeout=timeout,
                               limit=max_pages)
                search_calls += 1
                if persist and cache_ttl_hours > 0:
                    db.save_opportunity_web_cache(conn, {
                        "cache_key": key, "ticker": ticker.upper(),
                        "question": task["question"], "source_url": None,
                        "content_hash": None, "publication_timestamp": None,
                        "created_at": current.isoformat(timespec="seconds"),
                        "expires_at": (current + timedelta(hours=cache_ttl_hours)).isoformat(
                            timespec="seconds"
                        ),
                        "payload": {"urls": found, "state": cache_state},
                    })
            for url in found:
                if all(url != previous for previous, _field in urls):
                    urls.append((url, task["field"]))
        except Exception as exc:
            search_calls += 1
            errors.append(f"{task['field']}: {_error_detail(exc)}")
    # Internal first-party seeds bypass search ranking, but still pass the
    # ordinary URL, fetch, date and issuer-validation checks below.
    for url in (bundle.get("research_seed_urls") or [])[:2]:
        if (isinstance(url, str)
                and _safe_url(url)
                and all(url != previous for previous, _field in urls)):
            field = (
                "official_sec_filing"
                if url.startswith("https://www.sec.gov/Archives/edgar/data/")
                else "official_issuer_seed"
            )
            urls.append((url, field))
    # Re-read already verified primary documents before trusting search
    # ranking.  This lets an improved parser recover segment, backlog or debt
    # details from the issuer's known 10-Q/IR package even when public search
    # is degraded, while preserving the same fetch and entity-validation
    # boundary.
    known_primary = sorted(
        (row for row in bundle.get("evidence_registry") or []
         if str(row.get("field_state") or "").upper() == "AVAILABLE"
         and str(row.get("source_tier") or "").upper() in {"TIER_1", "TIER_2"}
         and str(row.get("source_document") or "").startswith(("http://", "https://"))
         and _safe_url(str(row.get("source_document") or ""))
         and "/api/xbrl/companyfacts/" not in str(row.get("source_document") or "")),
        key=lambda row: str(row.get("source_timestamp") or ""), reverse=True,
    )
    known_publication_times: dict[str, str] = {}
    seeded_filing_publication_times: dict[str, str] = {}
    for url, filed_at in (bundle.get("research_seed_publications") or {}).items():
        if isinstance(url, str) and _safe_url(url):
            try:
                stamp = _utc(datetime.fromisoformat(str(filed_at)))
                if stamp <= current:
                    normalized_stamp = stamp.isoformat(timespec="seconds")
                    known_publication_times[url] = normalized_stamp
                    if url.startswith("https://www.sec.gov/Archives/edgar/data/"):
                        seeded_filing_publication_times[url] = normalized_stamp
            except ValueError:
                continue
    for row in known_primary:
        url = str(row.get("source_document"))
        try:
            parsed_stamp = datetime.fromisoformat(
                str(row.get("source_timestamp") or "").replace("Z", "+00:00")
            )
            parsed_stamp = _utc(parsed_stamp)
        except (TypeError, ValueError):
            parsed_stamp = None
        if parsed_stamp and parsed_stamp <= current:
            known_publication_times[url] = parsed_stamp.isoformat(timespec="seconds")
        if all(url != previous for previous, _field in urls):
            urls.append((url, "known_primary_source"))
        if sum(field == "known_primary_source" for _, field in urls) >= min(max_pages, 4):
            break
    for url in seed_urls:
        if all(url != previous for previous, _field in urls):
            urls.append((url, "official_source_discovery"))
    # Consume authoritative sources before aggregators. Search ranking is useful
    # for discovery, not an evidence hierarchy.
    urls.sort(key=lambda item: (
        0 if item[1] in {"official_sec_filing", "official_issuer_seed"} else 1,
        {"TIER_1": 0, "TIER_2": 1, "TIER_3": 2, "TIER_4": 3}.get(
            _source_tier(item[0], official_domains), 4
        ),
    ))
    evidence: list[dict[str, Any]] = []
    documents: list[dict[str, Any]] = []
    business_documents: list[dict[str, Any]] = []
    event_context: dict[str, Any] | None = None
    pages = 0
    page_requests = 0
    page_attempts = 0
    index = 0
    while index < len(urls) and page_attempts < max_pages:
        url, field = urls[index]
        index += 1
        if time.monotonic() - started >= max_runtime:
            errors.append("web enrichment runtime budget exhausted")
            break
        # Search URLs are only discovery hints.  The tier and issuer match are
        # determined again from the final fetched URL/content below.
        tier = _source_tier(url, official_domains)
        if tier == "TIER_4":
            continue
        try:
            if not _safe_url(url):
                raise ValueError("unsafe URL")
            page_attempts += 1
            key = _cache_key(ticker.upper(), "page", field, url, cache_state)
            cached = None if force_refresh else db.opportunity_web_cache_get(
                conn, key, as_of=current.isoformat(timespec="seconds")
            )
            if cached:
                payload = cached.get("payload") or {}
                raw = str(payload.get("raw") or "")
                text = str(payload.get("text") or "")
                final_url = str(payload.get("final_url") or url)
                published = cached.get("publication_timestamp")
                provenance_uncertain = bool(payload.get("historical_provenance_uncertain"))
                cache_hits += 1
            else:
                page_requests += 1
                response = session.get(
                    url, timeout=timeout, headers={
                        "User-Agent": "PortfolioStrategyOS/1.0 public-evidence-research",
                        "Accept": "text/html,application/xhtml+xml",
                    },
                )
                response.raise_for_status()
                if "html" not in str(response.headers.get("Content-Type") or "html").casefold():
                    continue
                raw = response.text[:2_000_000]
                text = _visible(raw)
                final_url = str(response.url)
                published = getattr(response, "published_at", None) or _publication_timestamp(raw, text)
                provenance_uncertain = published is None
            # The evidence registry may already contain a verified filing or
            # IR publication timestamp even when the issuer's HTML omits
            # datePublished metadata. Reuse that audited timestamp only for
            # the exact known document URL; retrieval time is never promoted
            # to publication time.
            known_published = known_publication_times.get(url) or \
                known_publication_times.get(final_url)
            seeded_filing_date = seeded_filing_publication_times.get(url) or \
                seeded_filing_publication_times.get(final_url)
            if (seeded_filing_date
                    and final_url.startswith("https://www.sec.gov/Archives/edgar/data/")):
                # SEC filing date is distinct from the quarter-end date often
                # embedded in an earnings report's HTML metadata.
                published = seeded_filing_date
                provenance_uncertain = False
            elif final_url.startswith("https://www.sec.gov/Archives/edgar/data/"):
                # Filing HTML can advertise the reporting period as a page
                # publication date. Only an independently seeded filing date
                # can make a SEC archive document point-in-time admissible.
                published = None
                provenance_uncertain = True
            elif provenance_uncertain and known_published:
                published = known_published
                provenance_uncertain = False
            if len(text) < 250:
                continue
            # Cache the bounded fetched document before issuer validation.  A
            # rejected page is never attached as evidence, but retaining its
            # raw public content prevents the same search collision from
            # consuming another fetch on every cycle.  Validation still runs
            # on every cache read, so a cached page cannot become evidence by
            # omission.
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            cache_published = published or current.isoformat(timespec="seconds")
            if (not cached and persist and cache_ttl_hours > 0
                    and datetime.fromisoformat(cache_published) <= current):
                db.save_opportunity_web_cache(conn, {
                    "cache_key": key, "ticker": ticker.upper(), "question": field,
                    "source_url": final_url, "content_hash": content_hash,
                    "publication_timestamp": cache_published,
                    "created_at": current.isoformat(timespec="seconds"),
                    "expires_at": (current + timedelta(hours=cache_ttl_hours)).isoformat(
                        timespec="seconds"
                    ),
                    "payload": {
                        "raw": raw, "text": text, "final_url": final_url,
                        "historical_provenance_uncertain": provenance_uncertain,
                        "state": cache_state,
                    },
                })
            tier = _source_tier(final_url, official_domains)
            entity_validation = web_evidence_integrity.validate_entity(
                ticker=ticker.upper(), company=company, issuer=issuer,
                final_url=final_url, title="", content=text,
                official_domains=official_domains,
            )
            if entity_validation["status"] != "PASS":
                # Retain a diagnostic page record, but never attach its
                # document or facts to the requested issuer.  This is the
                # capital-safety boundary for search collisions.
                documents.append({
                    "url": final_url, "source_tier": tier,
                    "publication_timestamp": published,
                    "historical_provenance_uncertain": provenance_uncertain,
                    "evidence_count": 0,
                    "entity_validation": entity_validation,
                    "rejection_reason": entity_validation["reason"],
                })
                continue
            for linked in reversed(_relevant_official_links(
                    final_url, raw, official_domains, limit=max_pages)):
                if all(linked != previous for previous, _field in urls):
                    # A relevant official result found from an IR landing page
                    # must be read before unrelated secondary search results.
                    urls.insert(index, (linked, "official_link_discovery"))
            if provenance_uncertain:
                # Retrieval time is not publication time.  A source without a
                # date may remain a diagnostic/search hint, but cannot enter
                # the earnings history or become a capital-relevant FACT.
                # Otherwise an old IR page can masquerade as a fresh quarter.
                documents.append({
                    "url": final_url, "source_tier": tier,
                    "publication_timestamp": None,
                    "historical_provenance_uncertain": True,
                    "evidence_count": 0, "entity_validation": entity_validation,
                    "rejection_reason": "page_without_publication_timestamp",
                })
                pages += 1
                continue
            if datetime.fromisoformat(published) > current:
                continue
            document = {
                "ticker": ticker.upper(), "issuer_id": issuer_id,
                "source": "WEB_OFFICIAL" if tier == "TIER_1" else "WEB_RESEARCH",
                "source_tier": "official" if tier == "TIER_1" else "trusted_media",
                "document_type": "MATERIAL_PRESS_RELEASE", "published_at": published,
                "url": final_url, "text": text, "provider_status": "AVAILABLE",
                "metadata": {"source_tier": tier, "question_field": field,
                             "historical_provenance_uncertain": provenance_uncertain,
                             "entity_validation": entity_validation},
            }
            if persist:
                db.save_opportunity_document(conn, {
                    "document_id": "doc_web_" + hashlib.sha256(
                        f"{issuer_id}|{final_url}|{content_hash}".encode("utf-8")
                    ).hexdigest()[:24],
                    "issuer_id": issuer_id, "ticker": ticker.upper(), "accession": None,
                    "document_type": "MATERIAL_PRESS_RELEASE",
                    "publication_timestamp": published, "period": None,
                    "official_source": "Official Company Web" if tier == "TIER_1"
                    else "Public Web Research", "source_url": final_url,
                    "retrieved_at": current.isoformat(timespec="seconds"),
                    "content_hash": content_hash, "content_text": text,
                    "provider_status": "AVAILABLE", "extraction_status": "PENDING",
                    "metadata": {"source_tier": tier, "question_field": field,
                                 "historical_provenance_uncertain": provenance_uncertain,
                                 "entity_validation": entity_validation},
                })
            business_documents.append(document)
            extracted = opportunity_evidence.extract_document_evidence(
                ticker.upper(), document, now=current, include_missing_states=False,
            )
            accepted = []
            extra = issuer_release_context(ticker.upper(), document, now=current)
            for row in [*(extracted.get("evidence") or []), *extra]:
                row["source_tier"] = tier
                row["provenance_status"] = (
                    "HISTORICAL_PROVENANCE_UNCERTAIN" if provenance_uncertain else "VERIFIED"
                )
                row["metadata"] = {
                    **(row.get("metadata") or {}),
                    "entity_validation": entity_validation,
                }
                row["historical_provenance_uncertain"] = provenance_uncertain
                if provenance_uncertain:
                    row["confidence"] = "LOW"
                if tier == "TIER_3" and str(row.get("confidence")) == "HIGH":
                    row["confidence"] = "MEDIUM"
                accepted.append(row)
                if persist:
                    db.save_opportunity_evidence(conn, row)
            evidence.extend(accepted)
            event = _event_context(text, final_url, published, current)
            if event and tier == "TIER_1":
                event_context = event
                event_fact = opportunity_evidence.make_evidence(
                    ticker=ticker.upper(), metric="event_type", scope="company",
                    value={"type": event["event_type"], "status": event["status"],
                           "event_at": event["event_at"]},
                    source_document=final_url, source_timestamp=published,
                    source_type="company_release", source_section="event announcement",
                    source_span=f"{event['event_type']} {event['event_at']}", confidence="HIGH",
                    extraction_method="bounded_web_research", issuer_id=issuer_id, now=current,
                )
                event_fact["source_tier"] = tier
                evidence.append(event_fact)
                if persist:
                    db.save_opportunity_evidence(conn, event_fact)
            documents.append({"url": final_url, "source_tier": tier,
                               "publication_timestamp": published,
                               "historical_provenance_uncertain": provenance_uncertain,
                               "evidence_count": len(accepted),
                               "entity_validation": entity_validation})
            pages += 1
            final_host = _host(final_url)
            if (tier == "TIER_1" and issuer_id and not source_row and official_domains
                    and final_host != "sec.gov" and not final_host.endswith(".sec.gov")):
                company_terms = [part.casefold() for part in re.findall(r"[A-Za-z0-9]+", company)
                                 if len(part) >= 4]
                if any(term in text.casefold() for term in company_terms[:4]):
                    parsed_url = urlparse(final_url)
                    root = f"{parsed_url.scheme}://{parsed_url.netloc}/"
                    db.upsert_opportunity_issuer_source(conn, {
                        "issuer_id": issuer_id, "company_name": company,
                        "official_ir_domain": _host(root), "official_ir_url": root,
                        "source_confidence": "HIGH", "last_verified":
                            current.isoformat(timespec="seconds"), "status": "VERIFIED",
                        "metadata": {"discovered_by": "bounded_web_research",
                                     "evidence_url": final_url},
                    })
                    source_row = db.opportunity_issuer_source(conn, issuer_id)
        except Exception as exc:
            errors.append(f"{_host(url) or url}: {_error_detail(exc)}")
    conflicts = _conflicts(evidence)
    result = {
        "status": "FOUND" if evidence else "INSUFFICIENT" if pages else "NOT_FOUND",
        "mode": mode, "ticker": ticker.upper(), "questions": questions,
        "documents": documents, "evidence": evidence, "event_context": event_context or {},
        "web_research_calls": search_calls, "pages_reviewed": pages,
        "page_attempts": page_attempts, "page_requests": page_requests,
        "cache_hits": cache_hits, "cache_state": cache_state,
        "llm_calls": 0, "cost_usd": 0.0,
        "elapsed_ms": round((time.monotonic() - started) * 1000),
        "errors": errors, "budget": {
            "max_searches": max_searches, "max_pages": max_pages,
            "max_runtime_seconds": max_runtime,
            "cache_ttl_hours": cache_ttl_hours,
        },
        "conflicts": conflicts,
    }
    result["_business_documents"] = business_documents
    return validate_result(result)
