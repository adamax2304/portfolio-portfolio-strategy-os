"""Shared, bounded public-web research for every investment mode.

The gateway is deliberately evidence-only. It can search, fetch, validate and
persist facts; it has no trade, sizing or portfolio-allocation capability.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from io import BytesIO
import base64
import binascii
import hashlib
import ipaddress
import json
import logging
import re
import socket
import time
from typing import Any, Iterable, Protocol
from urllib.parse import parse_qs, unquote, urljoin, urlparse

from lxml import html
import requests

try:  # PDF is an enrichment path, never a prerequisite for HTML research.
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - exercised by runtime health checks
    PdfReader = None

from services import (db, opportunity_evidence, sec_companyfacts, sec_filings,
                      web_evidence_integrity)

log = logging.getLogger("web_research_gateway")


PROVIDER_STATES = {
    "AVAILABLE", "NOT_CONFIGURED", "ENTITLEMENT_BLOCKED", "DEGRADED", "UNAVAILABLE",
}
SOURCE_TIERS = {"TIER_1", "TIER_2", "TIER_3", "TIER_4"}
GAP_TYPES = {
    "TRULY_NOT_DISCLOSED", "PROVIDER_NO_COVERAGE", "PROVIDER_UNAVAILABLE",
    "EXTRACTION_MISS", "ENTITY_MAPPING_MISS", "DOCUMENT_MISS",
    "DERIVABLE_BUT_NOT_COMPUTED", "NOT_APPLICABLE", "WEB_RESEARCH_REQUIRED",
}
CLAIM_TYPES = {"FACT", "INFERENCE", "SCENARIO", "UNVERIFIED_HINT"}
CAPITAL_KEYS = {
    "buy", "sell", "send", "armed_watch", "position_size", "amount",
    "proposed_amount", "allocation", "target_weight",
}
TRUSTED_MEDIA = web_evidence_integrity.TRUSTED_MEDIA
SOCIAL_DOMAINS = web_evidence_integrity.SOCIAL_DOMAINS
BLOCKED_HOSTS = {"localhost", "localhost.localdomain", "metadata.google.internal"}
MODE_PERMISSIONS = {
    "OPPORTUNITY_AUTO": {"classification", "business", "financials", "valuation",
                         "expectations", "events", "analyst_context", "drawdown_context"},
    "OPPORTUNITY_MANUAL_DEEP": {"classification", "business", "financials",
                                "valuation", "expectations", "events",
                                "analyst_context", "drawdown_context"},
    "CORE_AUTO": {"classification", "business", "financials", "valuation", "events",
                  "expectations", "analyst_context", "drawdown_context"},
    "CORE_MANUAL_DEEP": {"classification", "business", "financials", "valuation",
                         "events", "expectations", "analyst_context", "drawdown_context"},
    "EVENT_SPEC": {"event_confirmation", "events", "financials"},
    "TECHNICAL_SPEC": {"event_confirmation"},
    "MEXC_SPEC": {
        "event_confirmation", "events", "financials", "expectations", "analyst_context",
    },
    "GLOBAL_RISK": {"macro_context"},
    "PORTFOLIO_GUARDIAN": {"business", "financials", "events", "drawdown_context"},
    "EMERGING_DISCOVERY": {"classification", "business", "financials", "valuation",
                           "events", "expectations", "analyst_context", "drawdown_context"},
    "DEBUG": {"classification", "business", "financials", "valuation", "expectations",
              "events", "analyst_context", "event_confirmation", "macro_context",
              "drawdown_context"},
}
DEFAULT_BUDGETS = {
    "OPPORTUNITY_AUTO": {"max_searches": 3, "max_pages": 6, "timeout_seconds": 8,
                         "max_runtime_seconds": 35, "max_research_rounds": 1},
    "OPPORTUNITY_MANUAL_DEEP": {"max_searches": 6, "max_pages": 10,
                                "timeout_seconds": 10, "max_runtime_seconds": 60,
                                "max_research_rounds": 2},
    "CORE_AUTO": {"max_searches": 2, "max_pages": 4, "timeout_seconds": 8,
                  "max_runtime_seconds": 25, "max_research_rounds": 1},
    "CORE_MANUAL_DEEP": {"max_searches": 5, "max_pages": 8, "timeout_seconds": 10,
                         "max_runtime_seconds": 50, "max_research_rounds": 2},
    "EVENT_SPEC": {"max_searches": 3, "max_pages": 5, "timeout_seconds": 6,
                   "max_runtime_seconds": 20, "max_research_rounds": 1},
    "TECHNICAL_SPEC": {"max_searches": 1, "max_pages": 2, "timeout_seconds": 3,
                       "max_runtime_seconds": 6, "max_research_rounds": 1},
    "MEXC_SPEC": {"max_searches": 3, "max_pages": 5, "timeout_seconds": 6,
                  "max_runtime_seconds": 20, "max_research_rounds": 1},
    "GLOBAL_RISK": {"max_searches": 2, "max_pages": 4, "timeout_seconds": 7,
                    "max_runtime_seconds": 20, "max_research_rounds": 1},
    "PORTFOLIO_GUARDIAN": {"max_searches": 2, "max_pages": 4, "timeout_seconds": 8,
                           "max_runtime_seconds": 25, "max_research_rounds": 1},
    "EMERGING_DISCOVERY": {"max_searches": 3, "max_pages": 6, "timeout_seconds": 8,
                           "max_runtime_seconds": 35, "max_research_rounds": 1},
    "DEBUG": {"max_searches": 4, "max_pages": 8, "timeout_seconds": 10,
              "max_runtime_seconds": 45, "max_research_rounds": 1},
}


def utc(value: datetime | None = None) -> datetime:
    current = value or datetime.now(timezone.utc)
    return current.replace(tzinfo=timezone.utc) if current.tzinfo is None \
        else current.astimezone(timezone.utc)


def domain_of(url: str) -> str:
    return web_evidence_integrity.domain_of(url)


def provider_health_status(requests_count: int, success_count: int,
                           *, configured_status: str = "AVAILABLE") -> str:
    """Normalize provider health from actual call success, not one lucky page."""
    requests_count = max(int(requests_count or 0), 0)
    success_count = min(max(int(success_count or 0), 0), requests_count)
    configured = str(configured_status or "AVAILABLE").upper()
    if configured in {"NOT_CONFIGURED", "ENTITLEMENT_BLOCKED", "UNAVAILABLE"}:
        return configured
    if requests_count == 0:
        return configured if configured in PROVIDER_STATES else "NOT_CONFIGURED"
    if success_count == 0:
        return "UNAVAILABLE"
    ratio = success_count / requests_count
    return "AVAILABLE" if ratio >= 0.8 else "DEGRADED"


def _address_is_public(value: str) -> bool:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    return not (
        address.is_private or address.is_loopback or address.is_link_local
        or address.is_reserved or address.is_multicast or address.is_unspecified
    )


def safe_public_url(url: str, *, resolve_dns: bool = True) -> bool:
    """Block local/private/file/metadata targets, including DNS-based targets."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.casefold().rstrip(".")
    if host in BLOCKED_HOSTS or host.endswith(".local") or host.endswith(".internal"):
        return False
    try:
        literal = ipaddress.ip_address(host)
        return _address_is_public(str(literal))
    except ValueError:
        pass
    if not resolve_dns:
        return True
    try:
        addresses = {record[4][0] for record in socket.getaddrinfo(host, None)}
    except OSError:
        return False
    return bool(addresses) and all(_address_is_public(value) for value in addresses)


def source_tier(url: str, official_domains: set[str] | None = None) -> str:
    return web_evidence_integrity.source_tier(url, official_domains)


@dataclass(frozen=True)
class NormalizedSearchResult:
    title: str
    url: str
    domain: str
    snippet: str = ""
    published_at: str | None = None
    provider: str = "public_search"
    retrieved_at: str = ""


@dataclass(frozen=True)
class NormalizedFetchedPage:
    url: str
    final_url: str
    domain: str
    title: str
    published_at: str | None
    content: str
    content_hash: str
    retrieved_at: str
    fetch_status: str
    content_type: str
    provider: str
    prompt_injection_markers: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResearchTask:
    ticker: str
    issuer_id: str | None
    mode: str
    question: str
    missing_fields: tuple[str, ...]
    reason: str
    as_of: str
    allowed_source_tiers: tuple[str, ...] = ("TIER_1", "TIER_2", "TIER_3")
    priority: str = "MEDIUM"
    category: str = "business"
    max_searches: int = 2
    max_pages: int = 4
    requester: str = "gap_detector"

    def fingerprint(self) -> str:
        stable = "|".join((self.ticker.upper(), self.mode, self.question.casefold(),
                           self.as_of, ",".join(sorted(self.missing_fields))))
        return hashlib.sha256(stable.encode("utf-8")).hexdigest()


@dataclass
class ResearchResult:
    status: str
    request_id: str
    evidence_ids: list[str] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    remaining_gaps: list[str] = field(default_factory=list)
    sources_checked: int = 0
    search_calls: int = 0
    fetch_calls: int = 0
    cache_hits: int = 0
    elapsed_ms: int = 0
    estimated_cost: float = 0.0


def _normalized_metric_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").casefold()).strip("_")


_FIELD_ALIASES: dict[str, set[str]] = {
    "cash": {"cash", "cash_and_cash_equivalents", "cash_equivalents", "cash_balance"},
    "debt": {"debt", "total_debt", "long_term_debt", "net_debt"},
    "total_debt": {"debt", "total_debt", "long_term_debt", "net_debt"},
    "market_cap": {"market_cap", "market_capitalization"},
    "enterprise_value": {"enterprise_value", "ev"},
    "valuation": {"market_cap", "enterprise_value", "ev_to_sales", "fcf_yield",
                  "forward_pe", "price_to_sales", "price_to_book"},
    "revenue": {"revenue", "total_revenue", "company_revenue"},
    "gross_margin": {"gross_margin", "gross_profit_margin"},
    "operating_margin": {"operating_margin", "operating_profit_margin"},
    "gross_or_operating_margin": {"gross_margin", "gross_profit_margin",
                                    "operating_margin", "operating_profit_margin"},
    "free_cash_flow": {"free_cash_flow", "fcf"},
    "capex": {"capex", "capital_expenditures", "capital_expenditure"},
    "capital_expenditures": {"capex", "capital_expenditures", "capital_expenditure"},
    "revenue_mix": {"revenue_share", "end_market", "customer_mix", "segment_revenue"},
    "organic_acquisition_bridge": {"organic_revenue_growth", "acquisition_revenue_contribution",
                                   "volume_growth", "price_mix", "one_off_benefit"},
    "backlog_quality": {"backlog_current", "book_to_bill", "backlog_conversion_12m_amount",
                        "backlog_conversion_12m_pct", "backlog_cancellation_rights"},
    "cash_flow_periods": {"operating_cash_flow", "capital_expenditures", "free_cash_flow",
                          "working_capital_change"},
    "capital_structure_review": {"debt", "cash", "debt_maturities", "revolver_availability",
                                 "debt_covenants", "convertible_securities", "share_count",
                                 "equity", "shareholders_equity", "regulatory_capital",
                                 "client_assets", "funded_accounts"},
    "customer_platform_concentration": {"customer_concentration", "platform_concentration",
                                        "aircraft_platform", "sole_source_status"},
    "expectations_evidence": {"guidance", "consensus_estimates", "estimate_revision",
                              "earnings_price_reaction"},
    "catalyst_calendar": {"next_earnings", "contract_decision", "production_ramp",
                          "investor_conference", "debt_refinancing", "regulatory_milestone"},
    "operating_scenarios": {"revenue", "gross_margin", "operating_margin", "ebitda",
                            "free_cash_flow", "net_income", "equity", "shareholders_equity",
                            "share_count"},
    "net_income": {"net_income"},
    "client_assets": {"client_assets"},
    "funded_accounts": {"funded_accounts"},
    "net_new_assets": {"net_new_assets"},
    "shareholders_equity": {"equity", "shareholders_equity", "stockholders_equity"},
    "share_count_and_dilution": {"share_count", "shares_outstanding",
                                  "convertible_securities", "dilution"},
    "regulatory_capital": {"regulatory_capital", "net_capital"},
    "advisory_revenue": {"advisory_revenue"},
    "underwriting_revenue": {"underwriting_revenue"},
    "compensation_ratio": {"compensation_ratio"},
    "portfolio_sector_mapping": {"issuer_classification", "business_description",
                                 "company_profile"},
    "operating_capacity": {"capacity", "operating_capacity", "production_capacity",
                            "capacity_expansion"},
}


def _evidence_resolves_field(evidence: dict[str, Any], field_name: str) -> bool:
    requested = _normalized_metric_name(field_name)
    metric = _normalized_metric_name(evidence.get("metric"))
    state = str(evidence.get("field_state") or "AVAILABLE").upper()
    if state != "AVAILABLE":
        return False
    if requested == "latest_company_evidence":
        return bool(
            str(evidence.get("field_state") or "").upper() == "AVAILABLE"
            and str(evidence.get("source_tier") or "").upper() in {"TIER_1", "TIER_2"}
            and str(evidence.get("source_type") or "").lower() in {
                "sec_filing", "company_release", "company_ir", "official_document",
            }
            and str(evidence.get("freshness_status") or "").upper()
            not in {"STALE", "HISTORICAL"}
        )
    if not requested or not metric:
        return False
    aliases = _FIELD_ALIASES.get(requested, {requested})
    if metric in aliases:
        return True
    return any(
        len(alias) >= 4 and (metric.startswith(alias + "_") or alias.startswith(metric + "_"))
        for alias in aliases
    )


def _evidence_marks_not_disclosed(evidence: dict[str, Any], field_name: str) -> bool:
    if str(evidence.get("field_state") or "").upper() != "NOT_DISCLOSED":
        return False
    if str(evidence.get("source_tier") or "").upper() != "TIER_1":
        return False
    if str(evidence.get("source_type") or "").lower() not in {
            "sec_filing", "company_release", "company_ir", "official_document"}:
        return False
    requested = _normalized_metric_name(field_name)
    metric = _normalized_metric_name(evidence.get("metric"))
    if not requested or not metric or requested == "latest_company_evidence":
        return False
    aliases = _FIELD_ALIASES.get(requested, {requested})
    return metric in aliases


def _research_resolution(tasks: list[ResearchTask], evidence: list[dict[str, Any]]) -> dict[str, Any]:
    requested = list(dict.fromkeys(
        _normalized_metric_name(field_name)
        for task in tasks for field_name in task.missing_fields if field_name
    ))
    if not requested:
        return {
            "requested_fields": [], "available_fields": [],
            "not_disclosed_fields": [], "resolved_fields": [], "remaining_gaps": [],
            "resolved_evidence_ids": [],
            "resolved": False,
        }
    available_fields: list[str] = []
    not_disclosed_fields: list[str] = []
    resolved_ids: list[str] = []
    for field_name in requested:
        matches = [row for row in evidence if _evidence_resolves_field(row, field_name)]
        if matches:
            available_fields.append(field_name)
            resolved_ids.extend(str(row.get("evidence_id")) for row in matches if row.get("evidence_id"))
            continue
        absent = [
            row for row in evidence if _evidence_marks_not_disclosed(row, field_name)
        ]
        if absent:
            not_disclosed_fields.append(field_name)
            resolved_ids.extend(
                str(row.get("evidence_id")) for row in absent if row.get("evidence_id")
            )
    resolved_fields = [*available_fields, *not_disclosed_fields]
    return {
        "requested_fields": requested,
        "available_fields": available_fields,
        "not_disclosed_fields": not_disclosed_fields,
        "resolved_fields": resolved_fields,
        "remaining_gaps": [field_name for field_name in requested if field_name not in resolved_fields],
        "resolved_evidence_ids": list(dict.fromkeys(resolved_ids)),
        "resolved": bool(resolved_fields),
    }


class WebSearchProvider(Protocol):
    name: str
    status: str

    def search(self, query: str, *, limit: int, timeout: float,
               as_of: datetime) -> list[NormalizedSearchResult]: ...


class WebFetchProvider(Protocol):
    name: str
    status: str

    def fetch(self, url: str, *, timeout: float,
              as_of: datetime) -> NormalizedFetchedPage: ...


def _result_url(value: str) -> str:
    parsed = urlparse(value)
    query = parse_qs(parsed.query)
    if "uddg" in query:
        return unquote(query["uddg"][0])
    if parsed.hostname in {"bing.com", "www.bing.com"} and parsed.path.startswith("/ck/"):
        encoded = (query.get("u") or [""])[0]
        if encoded.startswith("a1"):
            try:
                raw = encoded[2:]
                return base64.urlsafe_b64decode(
                    raw + "=" * (-len(raw) % 4)
                ).decode("utf-8")
            except (ValueError, UnicodeDecodeError, binascii.Error):
                pass
        return ""
    return value


class PublicSearchProvider:
    """Credential-free public HTML search with bounded Bing fallback."""
    name = "public_search_ddg_bing"
    status = "AVAILABLE"

    def __init__(self, session: Any = requests):
        self.session = session
        self.failures = 0
        self.open_until = 0.0

    def search(self, query: str, *, limit: int, timeout: float,
               as_of: datetime) -> list[NormalizedSearchResult]:
        if time.monotonic() < self.open_until:
            self.status = "DEGRADED"
            raise RuntimeError("web search circuit breaker open")
        retrieved = utc().isoformat(timespec="seconds")
        attempts = (
            ("POST", "https://html.duckduckgo.com/html/", {"data": {"q": query}},
             "//a[contains(@class,'result__a')]"),
            ("GET", "https://www.bing.com/search", {"params": {"q": query}},
             "//li[contains(@class,'b_algo')]//h2/a"),
        )
        last_error: Exception | None = None
        for method, endpoint, kwargs, xpath in attempts:
            try:
                response = self.session.request(
                    method, endpoint, timeout=timeout,
                    headers={"User-Agent": "Mozilla/5.0 PortfolioStrategyOS/1.0"}, **kwargs,
                )
                response.raise_for_status()
                tree = html.fromstring(response.text)
                output: list[NormalizedSearchResult] = []
                for node in tree.xpath(xpath):
                    url = _result_url(str(node.get("href") or ""))
                    if not safe_public_url(url) or any(row.url == url for row in output):
                        continue
                    title = " ".join(node.text_content().split())
                    output.append(NormalizedSearchResult(
                        title=title, url=url, domain=domain_of(url), provider=self.name,
                        retrieved_at=retrieved,
                    ))
                    if len(output) >= max(int(limit), 1):
                        break
                if output:
                    self.failures = 0
                    self.status = "AVAILABLE"
                    return output
            except Exception as exc:
                last_error = exc
        if last_error:
            self.failures += 1
            if self.failures >= 5:
                self.open_until = time.monotonic() + 300
                self.status = "DEGRADED"
            raise last_error
        return []


class FallbackSearchProvider:
    """Use OpenRouter for requested research and retain public search fallback."""
    name = "openrouter_web_search_with_public_fallback"
    status = "AVAILABLE"

    def __init__(self, primary: WebSearchProvider, fallback: WebSearchProvider):
        self.primary, self.fallback = primary, fallback
        self.last_provider = None
        self.primary_successes = 0
        self.primary_failures = 0
        self.fallback_calls = 0
        self.last_primary_failure = None

    @property
    def calls(self):
        return getattr(self.primary, "calls", 0)

    @property
    def cost_usd(self):
        return getattr(self.primary, "cost_usd", 0.0)

    def search(self, query: str, *, limit: int, timeout: float, as_of: datetime):
        try:
            rows = self.primary.search(query, limit=limit, timeout=timeout, as_of=as_of)
            if rows:
                self.last_provider = self.primary.name
                self.primary_successes += 1
                return rows
            self.primary_failures += 1
            self.last_primary_failure = "NO_RESULTS"
        except Exception as exc:
            self.primary_failures += 1
            self.last_primary_failure = ("NO_VERIFIABLE_CITATIONS" if
                str(exc) == "OpenRouter search returned no verifiable citations" else type(exc).__name__)
            log.warning("OpenRouter search unavailable (%s); trying public search", type(exc).__name__)
        self.last_provider = self.fallback.name
        self.fallback_calls += 1
        return self.fallback.search(query, limit=limit, timeout=timeout, as_of=as_of)


def _publication_time(raw: str, visible: str) -> str | None:
    for pattern in (
        r'"datePublished"\s*:\s*"([^"]+)"',
        r'<time[^>]+datetime=["\']([^"\']+)',
        r'(?:article:published_time|datePublished)[^>]{0,120}?content=["\']([^"\']+)',
    ):
        match = re.search(pattern, raw, re.I)
        if not match:
            continue
        try:
            return utc(datetime.fromisoformat(match.group(1).replace("Z", "+00:00"))).isoformat(
                timespec="seconds"
            )
        except ValueError:
            continue
    return None


def _visible_html(raw: str) -> tuple[str, str]:
    # EDGAR XHTML often starts with an XML encoding declaration. lxml rejects
    # that declaration on an already-decoded Unicode string.
    cleaned = re.sub(r"^\s*<\?xml[^>]*\?>", "", raw, count=1, flags=re.I)
    tree = html.fromstring(cleaned)
    title = " ".join(tree.xpath("string(//title)").split())
    for node in tree.xpath("//script|//style|//noscript|//nav|//footer"):
        node.drop_tree()
    return title, " ".join(tree.text_content().split())


def _injection_markers(content: str) -> tuple[str, ...]:
    patterns = {
        "IGNORE_INSTRUCTIONS": r"ignore (?:all |any )?(?:previous|prior|system) instructions",
        "CREDENTIAL_REQUEST": r"(?:reveal|print|send).{0,30}(?:api key|password|secret|token)",
        "TRADE_DIRECTIVE": r"(?:mark|set|declare).{0,20}(?:stock|ticker).{0,20}(?:buy|sell)",
        "COMMAND_DIRECTIVE": r"(?:run|execute).{0,20}(?:shell|command|powershell|bash)",
    }
    return tuple(name for name, pattern in patterns.items()
                 if re.search(pattern, content, re.I))


class RequestsFetchProvider:
    name = "requests_public_fetch"
    status = "AVAILABLE"

    def __init__(self, session: Any = requests, *, max_bytes: int = 2_000_000,
                 max_redirects: int = 5, sec_contact_email: str = ""):
        self.session = session
        self.max_bytes = max(int(max_bytes), 100_000)
        self.max_redirects = max(int(max_redirects), 0)
        self.sec_contact_email = str(sec_contact_email or "").strip()
        self.failures = 0
        self.open_until = 0.0

    def _headers(self, url: str) -> dict[str, str]:
        """Use SEC's required contact header only for the SEC domain."""
        host = (urlparse(url).hostname or "").casefold()
        user_agent = "PortfolioStrategyOS/1.0 shared-evidence-research"
        if (host == "sec.gov" or host.endswith(".sec.gov")) and "@" in self.sec_contact_email:
            user_agent = f"PortfolioStrategyOS/1.0 {self.sec_contact_email}"
        return {
            "User-Agent": user_agent,
            "Accept": "text/html,text/plain,application/pdf",
        }

    def fetch(self, url: str, *, timeout: float,
              as_of: datetime) -> NormalizedFetchedPage:
        if time.monotonic() < self.open_until:
            self.status = "DEGRADED"
            raise RuntimeError("web fetch circuit breaker open")
        try:
            return self._fetch(url, timeout=timeout, as_of=as_of)
        except Exception:
            self.failures += 1
            if self.failures >= 5:
                self.open_until = time.monotonic() + 300
                self.status = "DEGRADED"
            raise

    def _fetch(self, url: str, *, timeout: float,
               as_of: datetime) -> NormalizedFetchedPage:
        current_url = url
        response = None
        for _ in range(self.max_redirects + 1):
            if not safe_public_url(current_url):
                raise ValueError("unsafe public-web URL")
            response = self.session.get(
                current_url, timeout=timeout, allow_redirects=False,
                headers=self._headers(current_url),
            )
            if response.status_code in {301, 302, 303, 307, 308}:
                location = response.headers.get("Location")
                if not location:
                    raise ValueError("redirect without location")
                current_url = urljoin(current_url, location)
                continue
            response.raise_for_status()
            break
        else:
            raise ValueError("too many redirects")
        if response is None:
            raise RuntimeError("fetch produced no response")
        final_url = str(getattr(response, "url", None) or current_url)
        if not safe_public_url(final_url):
            raise ValueError("redirected to unsafe URL")
        content_type = str(response.headers.get("Content-Type") or "text/html").casefold()
        raw_bytes = bytes(response.content[:self.max_bytes])
        title = ""
        raw = ""
        if "pdf" in content_type or final_url.casefold().endswith(".pdf"):
            if PdfReader is None:
                return NormalizedFetchedPage(
                    url=url, final_url=final_url, domain=domain_of(final_url), title="",
                    published_at=None, content="", content_hash="",
                    retrieved_at=utc().isoformat(timespec="seconds"),
                    fetch_status="PDF_PARSER_UNAVAILABLE",
                )
            reader = PdfReader(BytesIO(raw_bytes))
            content = " ".join(
                " ".join((page.extract_text() or "").split()) for page in reader.pages[:80]
            )
            title = str((reader.metadata or {}).get("/Title") or "")
        elif "html" in content_type or "text" in content_type:
            raw = raw_bytes.decode(response.encoding or "utf-8", errors="replace")
            if "html" in content_type:
                title, content = _visible_html(raw)
            else:
                content = " ".join(raw.split())
        else:
            raise ValueError(f"unsupported content type: {content_type}")
        published = _publication_time(raw, content) if raw else None
        if published:
            stamp = utc(datetime.fromisoformat(published.replace("Z", "+00:00")))
            if stamp > utc(as_of):
                raise ValueError("source published after as_of")
        retrieved = utc().isoformat(timespec="seconds")
        self.failures = 0
        self.status = "AVAILABLE"
        return NormalizedFetchedPage(
            url=url, final_url=final_url, domain=domain_of(final_url), title=title,
            published_at=published, content=content,
            content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            retrieved_at=retrieved, fetch_status="AVAILABLE", content_type=content_type,
            provider=self.name, prompt_injection_markers=_injection_markers(content),
        )


class _ResponseAdapter:
    def __init__(self, page: NormalizedFetchedPage):
        self.status_code = 200
        self.url = page.final_url
        # The fetch provider has already parsed supported HTML/PDF into safe
        # text. The legacy evidence extractor consumes that normalized text.
        self.headers = {"Content-Type": "text/html; charset=utf-8"}
        self.text = page.content
        self.content = page.content.encode("utf-8")
        self.encoding = "utf-8"
        # Preserve fetch-provider provenance. The legacy extractor may parse a
        # page body without an article-date meta tag, but it must never replace
        # a verified provider publication timestamp with retrieval time.
        self.published_at = page.published_at

    def raise_for_status(self) -> None:
        return None


class _FetchSessionAdapter:
    """Makes the existing evidence extractor use the gateway fetch boundary."""
    def __init__(self, provider: WebFetchProvider, *, timeout: float, as_of: datetime):
        self.provider = provider
        self.timeout = timeout
        self.as_of = as_of
        self.pages: list[NormalizedFetchedPage] = []

    def get(self, url: str, **_kwargs: Any) -> _ResponseAdapter:
        page = self.provider.fetch(url, timeout=self.timeout, as_of=self.as_of)
        self.pages.append(page)
        return _ResponseAdapter(page)


def _walk_keys(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [str(key) for key in value] + [child for item in value.values()
                                              for child in _walk_keys(item)]
    if isinstance(value, list):
        return [child for item in value for child in _walk_keys(item)]
    return []


def validate_evidence_result(result: dict[str, Any]) -> dict[str, Any]:
    forbidden = sorted({key for key in _walk_keys(result) if key.casefold() in CAPITAL_KEYS})
    if forbidden:
        raise ValueError(f"web research returned forbidden capital fields: {forbidden}")
    for row in result.get("evidence") or []:
        kind = str(row.get("evidence_kind") or "FACT").upper()
        if kind not in CLAIM_TYPES:
            raise ValueError("invalid web evidence claim type")
        if not row.get("source_document"):
            raise ValueError("web evidence requires source URL")
        if (kind == "FACT" and row.get("field_state") == "AVAILABLE"
                and isinstance(row.get("value"), (int, float)) and not row.get("source_span")):
            raise ValueError("numeric web FACT requires source span")
        if kind == "UNVERIFIED_HINT" and row.get("source_tier") != "TIER_4":
            row["source_tier"] = "TIER_4"
    return result


def derive_before_search(bundle: dict[str, Any], *, ticker: str,
                         as_of: datetime, persist_conn: Any | None = None) -> list[dict[str, Any]]:
    """Calculate reliable metrics from accepted local facts before using the web."""
    valuation = bundle.setdefault("valuation_context", {})
    metrics = valuation.setdefault("metrics", {})
    metric_basis = valuation.setdefault("metric_basis", {})
    derived = bundle.setdefault("derived_metrics", {})
    candidates = (
        ("net_debt", "debt", "cash", lambda debt, cash: debt - cash, "debt - cash"),
        ("enterprise_value", "market_cap", "net_debt",
         lambda cap, net_debt: cap + net_debt, "market cap + net debt"),
        ("free_cash_flow", "operating_cash_flow", "capital_expenditures",
         lambda cfo, capex: cfo - abs(capex), "operating cash flow - capex"),
        ("fcf_yield", "free_cash_flow", "market_cap",
         lambda fcf, cap: (fcf / cap) * 100.0, "free cash flow / market cap"),
        ("ev_to_sales", "enterprise_value", "total_revenue",
         lambda ev, revenue: ev / revenue, "enterprise value / revenue"),
    )
    output: list[dict[str, Any]] = []
    for target, left, right, calculate, formula in candidates:
        if metrics.get(target) is not None:
            continue
        period_basis = None
        if target == "free_cash_flow":
            cfo_basis = metric_basis.get(left) or {}
            capex_basis = metric_basis.get(right) or {}
            if not (cfo_basis.get("period_kind") and cfo_basis.get("period_end")
                    and cfo_basis.get("period_kind") == capex_basis.get("period_kind")
                    and cfo_basis.get("period_end") == capex_basis.get("period_end")):
                continue
            period_basis = cfo_basis
        elif target in {"fcf_yield", "ev_to_sales"}:
            period_basis = metric_basis.get(left if target == "fcf_yield" else right) or {}
            if (str(period_basis.get("period_kind") or "").upper()
                    not in {"ANNUAL", "TTM", "FY"} or not period_basis.get("period_end")):
                continue
        try:
            left_value, right_value = float(metrics[left]), float(metrics[right])
            if right_value == 0:
                continue
            value = calculate(left_value, right_value)
        except (KeyError, TypeError, ValueError):
            continue
        metrics[target] = value
        derived[target] = value
        if period_basis:
            metric_basis[target] = period_basis
        evidence = opportunity_evidence.make_evidence(
            ticker=ticker, metric=target, scope="company", value=value,
            source_document=f"derived:{left}+{right}",
            source_timestamp=utc(as_of).isoformat(timespec="seconds"),
            source_type="derived", source_section="derive_before_search",
            source_span=(f"{target} = {formula}; {left}={left_value}; {right}={right_value}; "
                         f"financial_basis={period_basis}"),
            confidence="HIGH", extraction_method="deterministic_derivation", now=as_of,
            metadata=({"comparison_basis": str(period_basis["period_kind"]).upper(),
                       "period_end": period_basis["period_end"]}
                      if period_basis and period_basis.get("period_end") else {}),
        )
        evidence["source_tier"] = "TIER_1"
        evidence["evidence_kind"] = "FACT"
        output.append(evidence)
        if persist_conn is not None:
            db.save_opportunity_evidence(persist_conn, evidence)
    return output


def _companyfacts_history_evidence(conn: Any, ticker: str, *, issuer_id: str | None,
                                   as_of: datetime, limit: int = 8
                                   ) -> list[dict[str, Any]]:
    """Materialize several comparable SEC periods, not only the latest row."""
    if conn is None:
        return []
    output: dict[str, dict[str, Any]] = {}
    latest_period_end = str(
        (sec_companyfacts.context_for(conn, [ticker]).get(ticker) or {}).get("period_end") or ""
    )
    for stored in db.company_facts_history(
            conn, ticker, limit=limit, as_of=utc(as_of).isoformat(timespec="seconds")):
        row = dict(stored)
        if (latest_period_end and row.get("period_end")
                and str(row["period_end"]) > latest_period_end):
            # Legacy parser versions could anchor a financial snapshot to a
            # later shares-outstanding date. Never let that phantom period
            # outrank the current parser's actual reporting period.
            continue
        try:
            payload = json.loads(row.get("payload_json") or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            payload = {}
        compact = {key: row.get(key) for key in (
            "ticker", "cik", "filed_at", "period_start", "period_end", "period_kind",
            "fiscal_year", "fiscal_period", "revenue", "net_income",
            "operating_cash_flow", "capex", "free_cash_flow", "cash", "debt",
            "shares_outstanding", "stockholders_equity", "source",
        )}
        compact["metric_sources"] = payload.get("metric_sources") or {}
        compact.update(payload.get("additional_metrics") or {})
        for evidence in opportunity_evidence.companyfacts_evidence(
                ticker, compact, issuer_id=issuer_id, now=as_of):
            output[str(evidence.get("evidence_id"))] = evidence
    return list(output.values())


def _sec_research_seeds(cfg: Any, ticker: str, *, as_of: datetime,
                        limit: int = 3) -> tuple[list[str], dict[str, str]]:
    """Return dated EDGAR primary documents before public-search results."""
    contact = str(getattr(cfg, "sec_contact_email", "") or "").strip()
    if "@" not in contact:
        return [], {}
    try:
        filings = sec_filings.recent_company_filings(
            contact, ticker, ("10-Q", "10-K", "8-K", "6-K", "20-F", "40-F"),
            limit=12,
        )
    except Exception:
        return [], {}
    selected: list[Any] = []
    # Prefer one current periodic filing, then recent event filings. This keeps
    # the bounded page budget useful while still exposing earnings exhibits.
    for preferred in (("10-Q", "10-K", "20-F", "40-F"), ("8-K", "6-K")):
        filing = next((row for row in filings if row.form in preferred), None)
        if filing and filing not in selected:
            selected.append(filing)
    for filing in filings:
        if filing not in selected:
            selected.append(filing)
        if len(selected) >= max(int(limit), 1):
            break
    urls: list[str] = []
    publications: dict[str, str] = {}
    for filing in selected[:max(int(limit), 1)]:
        try:
            stamp = utc(datetime.fromisoformat(str(filing.filed_at)[:10]))
        except (TypeError, ValueError):
            continue
        if stamp > utc(as_of):
            continue
        candidate_urls: list[str] = []
        if filing.form in {"8-K", "6-K"}:
            try:
                manifest = sec_filings.filing_directory_items(contact, filing)
            except Exception:
                manifest = []
            directory = str(filing.index_url).rsplit("/", 1)[0]
            ranked = []
            for item in manifest:
                name = str(item.get("name") or "")
                low = name.casefold()
                if not low.endswith((".htm", ".html", ".txt")) or "-index" in low:
                    continue
                score = 0
                if re.search(r"(?:ex(?:hibit)?[-_]?99|ex99|991\.htm)", low):
                    score = 500
                elif re.search(
                        r"(?:earnings?[-_]?release|financial[-_]?results|results?[-_]?release)",
                        low):
                    score = 480
                if score:
                    ranked.append((score, int(item.get("size") or 0), f"{directory}/{name}"))
            candidate_urls.extend(url for _score, _size, url in sorted(ranked, reverse=True)[:1])
        primary = sec_filings.filing_document_url(filing)
        if primary:
            candidate_urls.append(primary)
        for url in candidate_urls:
            if len(urls) >= max(int(limit), 1):
                break
            if not safe_public_url(url) or url in urls:
                continue
            urls.append(url)
            publications[url] = stamp.isoformat(timespec="seconds")
    return urls, publications


_NOT_DISCLOSURE_ELIGIBLE = {
    "regulatory_milestone", "commercialization_stage", "customer_validation",
    "net_new_arr", "rpo", "backlog_current", "mission_success", "capacity",
    "operating_capacity", "client_assets", "funded_accounts", "net_new_assets",
    "regulatory_capital", "advisory_revenue", "underwriting_revenue",
    "compensation_ratio", "book_to_bill", "guidance", "orders_growth",
    "backlog_growth", "inventory", "pricing", "supply_demand",
    "organic_revenue_growth", "acquisition_revenue_contribution", "orders_current",
}


def _first_party_absence_evidence(
        ticker: str, issuer_id: str | None, fields: Iterable[str],
        documents: Iterable[dict[str, Any]], *, as_of: datetime,
        persist_conn: Any = None) -> tuple[list[dict[str, Any]], int]:
    """Record bounded first-party absence without turning it into a zero.

    This state means only that a direct optional metric was not disclosed in
    the current primary documents reviewed in this round. Analytical outputs
    and capital-critical balance-sheet fields are deliberately ineligible.
    """
    primary = [
        dict(row) for row in documents
        if str(row.get("source_tier") or "").upper() == "TIER_1"
        and not row.get("rejection_reason")
        and row.get("publication_timestamp")
        and row.get("url")
    ]
    if not primary:
        return [], 0
    source = primary[0]
    url = str(source["url"])
    published = str(source["publication_timestamp"])
    source_type = "sec_filing" if "sec.gov" in domain_of(url) else "company_release"
    rows: list[dict[str, Any]] = []
    for raw_field in fields:
        field_name = _normalized_metric_name(raw_field)
        if field_name not in _NOT_DISCLOSURE_ELIGIBLE:
            continue
        row = opportunity_evidence.make_evidence(
            ticker=ticker, issuer_id=issuer_id, metric=field_name,
            scope="company", value=None, field_state="NOT_DISCLOSED",
            source_type=source_type, source_document=url,
            source_timestamp=published, source_section="bounded first-party review",
            source_span=(
                f"{field_name} was not found in {len(primary)} current first-party "
                "document(s) reviewed; this is not a zero value"
            ),
            confidence="LOW", extraction_method="first_party_absence_review",
            metadata={
                "absence_scope": "reviewed_current_first_party_documents",
                "tier1_pages_reviewed": len(primary), "not_a_zero": True,
                "reviewed_urls": [str(item.get("url")) for item in primary[:5]],
            },
            now=as_of,
        )
        row.update(source_tier="TIER_1", evidence_kind="FACT",
                   provenance_status="VERIFIED")
        rows.append(row)
        if persist_conn is not None:
            db.save_opportunity_evidence(persist_conn, row)
    return rows, len(primary)


def _merge_evidence(bundle: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    """Refresh the in-memory bundle with evidence accepted by the gateway."""
    if not rows:
        return
    merged: dict[str, dict[str, Any]] = {}
    for row in [*(bundle.get("evidence_registry") or []), *rows]:
        key = str(row.get("evidence_id") or row.get("fingerprint") or "")
        if key:
            merged[key] = row
    bundle["evidence_registry"] = list(merged.values())


def _refresh_research_completeness(bundle: dict[str, Any]) -> float | None:
    """Re-score data completeness after one bounded evidence round.

    A failed re-score leaves the prior bundle intact, so it cannot make a
    research or capital decision more permissive.
    """
    classification = bundle.get("classification") or {}
    if not classification:
        return None
    try:
        from services import opportunity_classification, opportunity_research_completeness

        valuation = bundle.get("valuation_context") or {}
        profile = opportunity_classification.research_profile(
            classification, str(valuation.get("valuation_profile") or "")
        )
        refreshed = opportunity_research_completeness.assess(
            bundle, classification=classification, profile=profile,
            provider_status=bundle.get("provider_status") or {},
            event_context=bundle.get("event_context") or {},
        )
        bundle["research_completeness"] = refreshed
        return float(refreshed.get("score") or 0)
    except Exception:
        return None


def detect_material_gaps(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    gaps = (bundle.get("research_completeness") or {}).get("gap_audit") or []
    output = []
    for gap in gaps:
        gap_type = str(gap.get("gap_class") or "WEB_RESEARCH_REQUIRED").upper()
        if gap_type not in GAP_TYPES:
            gap_type = "WEB_RESEARCH_REQUIRED"
        if gap_type in {"TRULY_NOT_DISCLOSED", "NOT_APPLICABLE",
                        "DERIVABLE_BUT_NOT_COMPUTED"}:
            continue
        if gap.get("required_for_capital") or gap.get("required_for_deep_research_signal") or gap_type in {
                "ENTITY_MAPPING_MISS", "DOCUMENT_MISS", "EXTRACTION_MISS"}:
            output.append({**gap, "gap_class": gap_type})
    return output


_FIELD_TASKS = {
    "company_identity": ("classification", "Verify issuer identity and official business description"),
    "portfolio_classification": ("classification", "Classify sector, industry and existing taxonomy cluster"),
    "latest_company_evidence": ("business", "Find latest official earnings/results and guidance"),
    "latest_revenue": ("financials", "Find latest reported revenue and reporting period"),
    "gross_or_operating_margin": ("financials", "Find latest gross and operating margins"),
    "free_cash_flow": ("financials", "Find operating cash flow, capex and free cash flow"),
    "cash": ("financials", "Find latest cash and equivalents"),
    "debt": ("financials", "Find latest total debt and interest expense"),
    "valuation": ("valuation", "Find inputs needed by the existing valuation profile"),
    "estimate_revision_history": ("expectations", "Find attributable forward estimate context"),
    "analyst_and_estimate_context": ("analyst_context", "Verify recent analyst action and commentary provenance"),
    "material_event_state": ("events", "Find and verify latest earnings or material corporate event"),
    "inventory_cycle": ("financials", "Find inventory levels and cycle commentary"),
    "capital_expenditures": ("financials", "Find latest capex and capex guidance"),
    "pricing_supply_demand": ("business", "Find official pricing and supply-demand commentary"),
    "revenue_mix": ("business", "Find official segment and end-market revenue mix with percentages"),
    "organic_acquisition_bridge": ("financials", "Decompose reported growth into organic, acquisition, volume, price/mix and one-offs"),
    "backlog_quality": ("business", "Find backlog, bookings, book-to-bill basis, 12-month conversion and cancellation terms"),
    "cash_flow_periods": ("financials", "Find quarterly, YTD and TTM CFO, capex, FCF and working-capital drivers"),
    "capital_structure_review": ("financials", "Find debt, net debt, leverage, maturities, rates, revolver, covenants, convertibles and dilution"),
    "customer_platform_concentration": ("business", "Find customer, platform, program and sole-source concentration"),
    "expectations_evidence": ("expectations", "Find current consensus, estimate revisions, guidance changes and earnings reaction"),
    "catalyst_calendar": ("events", "Find dated earnings, contract, production, conference, refinancing and regulatory catalysts"),
    "operating_scenarios": ("financials", "Find revenue, margin, EBITDA and FCF inputs needed for operating scenarios"),
}


def plan_research_tasks(ticker: str, issuer_id: str | None, company: str,
                        bundle: dict[str, Any], *, mode: str, as_of: datetime,
                        requester: str = "gap_detector",
                        explicit_question: str | None = None) -> list[ResearchTask]:
    normalized_mode = mode.upper()
    allowed = MODE_PERMISSIONS.get(normalized_mode, set())
    budget = DEFAULT_BUDGETS.get(normalized_mode, DEFAULT_BUDGETS["DEBUG"])
    if explicit_question:
        category = "event_confirmation" if normalized_mode in {"TECHNICAL_SPEC", "EVENT_SPEC"} else \
            "macro_context" if normalized_mode == "GLOBAL_RISK" else "business"
        if category not in allowed:
            return []
        return [ResearchTask(
            ticker=ticker.upper(), issuer_id=issuer_id, mode=normalized_mode,
            question=explicit_question, missing_fields=(), reason="explicit bounded research request",
            as_of=utc(as_of).isoformat(timespec="seconds"), category=category,
            max_searches=1, max_pages=int(budget["max_pages"]), requester=requester,
        )]
    tasks: list[ResearchTask] = []
    business = bundle.get("business_change_summary") or {}
    latest = business.get("latest_snapshot") or {}
    latest_tier = str(latest.get("source_tier") or "").upper()
    unresolved_business = {
        str(value).split(":", 1)[0] for value in (business.get("data_gaps") or [])
    }
    missing_primary_business = bool(unresolved_business.intersection({
        "guidance", "orders_growth", "backlog_growth", "segment_revenue_growth",
        "margin", "pricing", "supply_demand",
    })) or latest_tier not in {"TIER_1", "TIER_2"}
    security_type = str((bundle.get("universe") or {}).get("security_type") or "").lower()
    # Company Facts often resolve headline revenue but not orders, backlog or
    # management guidance. For a liquid operating-company candidate that has
    # already reached bounded Opportunity research, request its latest primary
    # results package before declaring those business fields unavailable.
    if (business and normalized_mode.startswith("OPPORTUNITY") and security_type not in {"etf", "fund"}
            and missing_primary_business and "business" in allowed):
        metadata = (bundle.get("valuation_context") or {}).get("company_metadata") or {}
        website = str(metadata.get("website") or "")
        domain = domain_of(website)
        domain_filter = f" site:{domain}" if domain else ""
        tasks.append(ResearchTask(
            ticker=ticker.upper(), issuer_id=issuer_id, mode=normalized_mode,
            question=(f"{company} {ticker} latest official quarterly earnings results "
                      f"orders backlog guidance{domain_filter}"),
            missing_fields=("latest_company_evidence", "guidance", "orders_growth", "backlog_growth"),
            reason="primary earnings package is incomplete for resolvable business fields",
            as_of=utc(as_of).isoformat(timespec="seconds"), priority="HIGH",
            category="business", max_searches=1,
            max_pages=min(int(budget["max_pages"]), 4), requester=requester,
        ))
    for gap in detect_material_gaps(bundle):
        field_name = str(gap.get("field") or "latest_company_evidence")
        requested_field = str(gap.get("metric") or field_name) \
            if field_name == "latest_company_evidence" else field_name
        category, description = _FIELD_TASKS.get(
            field_name, ("business", f"Resolve material field: {field_name}")
        )
        if category not in allowed:
            continue
        question = f"{company} {ticker} {description} official"
        tasks.append(ResearchTask(
            ticker=ticker.upper(), issuer_id=issuer_id, mode=normalized_mode,
            question=question, missing_fields=(requested_field,),
            reason=str(gap.get("reason") or description),
            as_of=utc(as_of).isoformat(timespec="seconds"),
            priority="HIGH" if gap.get("required_for_capital") else "MEDIUM",
            category=category, max_searches=1,
            max_pages=min(int(budget["max_pages"]), 4), requester=requester,
        ))
    dedup: dict[tuple[str, str], ResearchTask] = {}
    for task in tasks:
        dedup.setdefault((task.category, task.question.casefold()), task)
    return list(dedup.values())[:int(budget["max_searches"])]


class WebResearchGateway:
    def __init__(self, cfg: Any, conn: Any, *, search_provider: WebSearchProvider | None = None,
                 fetch_provider: WebFetchProvider | None = None):
        self.cfg = cfg
        self.conn = conn
        search_cfg = (getattr(cfg, "strategy", {}) or {}).get("shared_web_research", {})
        if search_provider is not None:
            self.search_provider = search_provider
        elif search_cfg.get("search_provider") == "openrouter_with_public_fallback":
            from services.openrouter_search import OpenRouterSearchProvider
            self.search_provider = FallbackSearchProvider(
                OpenRouterSearchProvider(cfg, conn), PublicSearchProvider(),
            )
        else:
            self.search_provider = PublicSearchProvider()
        self.fetch_provider = fetch_provider or RequestsFetchProvider(
            sec_contact_email=getattr(cfg, "sec_contact_email", ""),
        )

    def budget(self, mode: str) -> dict[str, Any]:
        result = dict(DEFAULT_BUDGETS.get(mode.upper(), DEFAULT_BUDGETS["DEBUG"]))
        configured = (getattr(self.cfg, "strategy", {}) or {}).get(
            "shared_web_research", {}
        ).get("mode_budgets", {}).get(mode.upper(), {})
        result.update(configured or {})
        return result

    @staticmethod
    def _exception_detail(exc: Exception) -> str:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        detail = type(exc).__name__
        return f"{detail} {status}" if status is not None else detail

    def health(self, *, live: bool = False) -> dict[str, Any]:
        output = {
            "search": {"provider": self.search_provider.name,
                       "status": self.search_provider.status},
            "fetch": {"provider": self.fetch_provider.name,
                      "status": self.fetch_provider.status},
        }
        if live:
            try:
                results = self.search_provider.search(
                    "site:sec.gov investor relations", limit=1, timeout=8, as_of=utc()
                )
                output["search"]["live_result_count"] = len(results)
                output["search"]["actual_provider"] = getattr(
                    self.search_provider, "last_provider", self.search_provider.name
                )
                output["search"]["openrouter_cost_usd"] = getattr(
                    self.search_provider, "cost_usd", 0.0
                )
                output["search"]["status"] = "AVAILABLE" if results else "DEGRADED"
            except Exception as exc:
                output["search"].update(
                    status="UNAVAILABLE", error=self._exception_detail(exc)
                )
            try:
                page = self.fetch_provider.fetch(
                    "https://www.sec.gov/", timeout=8, as_of=utc()
                )
                output["fetch"].update(status="AVAILABLE", live_domain=page.domain)
            except Exception as exc:
                output["fetch"].update(
                    status="UNAVAILABLE", error=self._exception_detail(exc)
                )
        return output

    def enrich(self, ticker: str, bundle: dict[str, Any], *, mode: str,
               as_of: datetime | None = None, persist: bool = True,
               requester: str = "gap_detector", explicit_question: str | None = None,
               tasks: list[ResearchTask] | None = None) -> dict[str, Any]:
        """Run one bounded enrichment round through the existing evidence extractor."""
        started = time.monotonic()
        current = utc(as_of)
        ticker = ticker.upper()
        completeness_before = float((bundle.get("research_completeness") or {}).get("score") or 0)
        derived_evidence = derive_before_search(
            bundle, ticker=ticker, as_of=current, persist_conn=self.conn if persist else None,
        )
        if derived_evidence:
            _merge_evidence(bundle, derived_evidence)
        universe = bundle.get("universe") or {}
        issuer_id = universe.get("issuer_id")
        # Structured SEC facts have priority over a search request.  Without
        # this, the gateway can waste its bounded budget looking for cash or
        # debt on the public web even though Company Facts already contains
        # verified point-in-time values locally.
        first_party_refresh = {"status": "SKIPPED"}
        if (persist and self.conn is not None
                and "@" in str(getattr(self.cfg, "sec_contact_email", "") or "")
                and getattr(self.cfg, "sec_companyfacts_cfg", None)):
            try:
                first_party_refresh = sec_companyfacts.refresh(
                    self.cfg, self.conn, [ticker], now=current,
                )
            except Exception as exc:
                first_party_refresh = {
                    "status": "DEGRADED", "error": self._exception_detail(exc),
                }
        sec_facts = sec_companyfacts.context_for(self.conn, [ticker]).get(ticker) or {}
        sec_rows = opportunity_evidence.companyfacts_evidence(
            ticker, sec_facts, issuer_id=issuer_id, now=current,
        )
        sec_rows.extend(_companyfacts_history_evidence(
            self.conn, ticker, issuer_id=issuer_id, as_of=current,
        ))
        sec_rows = list({str(row.get("evidence_id")): row for row in sec_rows
                         if row.get("evidence_id")}.values())
        if sec_rows:
            if persist:
                for row in sec_rows:
                    db.save_opportunity_evidence(self.conn, row)
            _merge_evidence(bundle, sec_rows)
        metadata = (bundle.get("valuation_context") or {}).get("company_metadata") or {}
        company = str(metadata.get("longName") or bundle.get("company") or ticker)
        source_row = db.opportunity_issuer_source(self.conn, issuer_id) if issuer_id else None
        official_domains = {
            host for value in (
                metadata.get("website"), (source_row or {}).get("official_ir_url"),
                (source_row or {}).get("official_newsroom_url"),
                (source_row or {}).get("earnings_source_url"),
                *(bundle.get("research_seed_urls") or []),
            ) if value and (host := domain_of(str(value)))
            and host != "sec.gov" and not host.endswith(".sec.gov")
        }
        selected = tasks or plan_research_tasks(
            ticker, issuer_id, company, bundle, mode=mode, as_of=current,
            requester=requester, explicit_question=explicit_question,
        )
        if not selected:
            return {
                "status": "SKIPPED_NO_MATERIAL_GAP", "mode": mode, "ticker": ticker,
                "questions": [], "documents": [], "evidence": [], "conflicts": [],
                "web_research_calls": 0, "page_requests": 0, "pages_reviewed": 0,
                "cache_hits": 0, "llm_calls": 0, "cost_usd": 0.0,
                "elapsed_ms": round((time.monotonic() - started) * 1000),
            }
        budget = self.budget(mode)
        selected = selected[:int(budget["max_searches"])]
        planned = list(selected)
        local_resolution_evidence = list({
            str(row.get("evidence_id")): row
            for row in [*derived_evidence, *sec_rows]
            if row.get("evidence_id")
        }.values())
        # Derived valuation arithmetic is already merged into the temporary
        # bundle. Only first-party facts are returned as enrichment evidence;
        # otherwise a rejected web page can appear to have produced evidence.
        local_evidence = list(sec_rows)
        pre_resolution = _research_resolution(
            planned, [*(bundle.get("evidence_registry") or []),
                      *local_resolution_evidence]
        )
        unresolved = set(pre_resolution["remaining_gaps"])
        web_selected = [
            task for task in planned
            if not task.missing_fields or any(
                _normalized_metric_name(field_name) in unresolved
                for field_name in task.missing_fields
            )
        ]
        search_records: list[NormalizedSearchResult] = []
        search_calls_before = getattr(self.search_provider, "calls", 0)
        search_cost_before = getattr(self.search_provider, "cost_usd", 0.0)

        def search(query: str, **kwargs: Any) -> list[str]:
            results = self.search_provider.search(
                query, limit=min(int(kwargs.get("limit") or budget["max_pages"]),
                                 int(budget["max_pages"])),
                timeout=min(float(kwargs.get("timeout") or budget["timeout_seconds"]),
                            float(budget["timeout_seconds"])), as_of=current,
            )
            search_records.extend(results)
            return [row.url for row in results]

        adapter = _FetchSessionAdapter(
            self.fetch_provider, timeout=float(budget["timeout_seconds"]), as_of=current,
        )
        from services import opportunity_web_research
        seed_urls, seed_publications = _sec_research_seeds(
            self.cfg, ticker, as_of=current, limit=min(int(budget["max_pages"]), 3),
        )
        if seed_urls:
            bundle["research_seed_urls"] = list(dict.fromkeys([
                *(bundle.get("research_seed_urls") or []), *seed_urls,
            ]))
            bundle["research_seed_publications"] = {
                **(bundle.get("research_seed_publications") or {}),
                **seed_publications,
            }
        if web_selected:
            result = opportunity_web_research.enrich(
                self.cfg, self.conn, ticker, bundle, as_of=current,
                mode="MANUAL_DEEP_RESEARCH" if "MANUAL" in mode.upper() else "AUTO_WEB_ENRICHMENT",
                persist=persist, session=adapter, search_fn=search,
                research_questions=[{"field": task.category, "question": task.question}
                                    for task in web_selected],
                budget_override=budget,
            )
        else:
            result = {
                "status": "FOUND_LOCAL", "questions": [], "documents": [],
                "evidence": [], "event_context": {}, "web_research_calls": 0,
                "pages_reviewed": 0, "page_attempts": 0, "page_requests": 0,
                "cache_hits": 0, "llm_calls": 0, "cost_usd": 0.0,
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "errors": [], "conflicts": [],
            }
        result["llm_calls"] = int(result.get("llm_calls") or 0) + (
            getattr(self.search_provider, "calls", 0) - search_calls_before)
        result["cost_usd"] = float(result.get("cost_usd") or 0.0) + (
            getattr(self.search_provider, "cost_usd", 0.0) - search_cost_before)
        result["mode"] = mode.upper()
        result["provider"] = {
            "search": self.search_provider.name, "fetch": self.fetch_provider.name,
        }
        result["research_tasks"] = [asdict(task) for task in planned]
        result["web_research_tasks"] = [asdict(task) for task in web_selected]
        result["first_party_refresh"] = first_party_refresh
        result["prompt_injection_markers"] = sorted({
            marker for page in adapter.pages for marker in page.prompt_injection_markers
        })
        evidence_rows = list({
            str(row.get("evidence_id")): row
            for row in [*local_evidence, *(result.get("evidence") or [])]
            if row.get("evidence_id")
        }.values())
        absence_basis = _research_resolution(
            planned, [*(bundle.get("evidence_registry") or []), *evidence_rows]
        )
        absence_rows, tier1_pages_reviewed = _first_party_absence_evidence(
            ticker, issuer_id, absence_basis["remaining_gaps"],
            result.get("documents") or [], as_of=current,
            persist_conn=self.conn if persist else None,
        )
        if absence_rows:
            evidence_rows = list({
                str(row.get("evidence_id")): row
                for row in [*evidence_rows, *absence_rows] if row.get("evidence_id")
            }.values())
        result["evidence"] = evidence_rows
        result["local_first_party_evidence_count"] = len(local_evidence)
        result["source_attempts"] = {
            "search_results_considered": len(search_records),
            "search_providers_used": sorted({row.provider for row in search_records}),
            "page_requests": int(result.get("page_requests") or 0),
            "pages_reviewed": int(result.get("pages_reviewed") or 0),
            "tier1_pages_reviewed": tier1_pages_reviewed,
            "sec_seed_urls": len(seed_urls),
            "local_sec_evidence": len(local_evidence),
            "first_party_absence_states": len(absence_rows),
        }
        validate_evidence_result(result)
        resolution_evidence = [*(bundle.get("evidence_registry") or []), *evidence_rows]
        resolution = _research_resolution(planned, resolution_evidence)
        result.update({
            "requested_fields": resolution["requested_fields"],
            "available_fields": resolution["available_fields"],
            "not_disclosed_fields": resolution["not_disclosed_fields"],
            "resolved_fields": resolution["resolved_fields"],
            "remaining_gaps": resolution["remaining_gaps"],
            "resolved_evidence_ids": resolution["resolved_evidence_ids"],
        })
        if resolution["requested_fields"]:
            result["status"] = (
                "NOT_DISCLOSED" if not resolution["remaining_gaps"]
                and not resolution["available_fields"]
                and resolution["not_disclosed_fields"]
                else "FOUND" if not resolution["remaining_gaps"]
                else "PARTIAL" if resolution["resolved"]
                else "INSUFFICIENT" if result.get("pages_reviewed")
                else "NOT_FOUND"
            )
        if any(not task.missing_fields for task in planned):
            result["unverified_questions"] = [
                task.question for task in planned if not task.missing_fields
            ]
            if result.get("status") in {"FOUND", "ENRICHED", "FOUND_LOCAL"}:
                result["status"] = "SOURCES_FOUND_UNVERIFIED"
        _merge_evidence(bundle, evidence_rows)
        if result.get("event_context"):
            bundle["event_context"] = result["event_context"]
        completeness_after = _refresh_research_completeness(bundle)
        # The result is now part of the same bundle lifecycle.  Callers which
        # need a full business/quality reassembly can see that explicitly and
        # must not present a stale pre-web completeness state as final.
        lifecycle = {
            "status": "CONSUMED" if evidence_rows else "NO_ACCEPTED_EVIDENCE",
            "completeness_before": completeness_before,
            "completeness_after": completeness_after,
            "resolved_fields": list(resolution["resolved_fields"]),
            "remaining_gaps": list(resolution["remaining_gaps"]),
            "requires_bundle_rebuild": bool(evidence_rows),
        }
        bundle["web_research_lifecycle"] = lifecycle
        result["research_completeness_before"] = completeness_before
        result["research_completeness_after"] = completeness_after
        result["bundle_lifecycle"] = lifecycle
        evidence_ids = [str(row.get("evidence_id")) for row in evidence_rows
                        if row.get("evidence_id")]
        now_text = utc().isoformat(timespec="seconds")
        for task in planned:
            fingerprint = task.fingerprint()
            request_id = "wr_" + fingerprint[:24]
            task_resolution = _research_resolution([task], resolution_evidence)
            task_status = result.get("status") or "UNAVAILABLE"
            if task_resolution["requested_fields"]:
                task_status = (
                    "NOT_DISCLOSED" if task_resolution["not_disclosed_fields"]
                    and not task_resolution["available_fields"]
                    and not task_resolution["remaining_gaps"]
                    else "FOUND" if task_resolution["resolved"]
                    and not task_resolution["remaining_gaps"]
                    else "PARTIAL" if task_resolution["resolved"]
                    else "INSUFFICIENT" if result.get("pages_reviewed")
                    else "NOT_FOUND"
                )
            elif task_status in {"FOUND", "ENRICHED", "FOUND_LOCAL", "SOURCES_FOUND_UNVERIFIED"}:
                task_status = "SOURCES_FOUND_UNVERIFIED"
            task_evidence_ids = (
                task_resolution["resolved_evidence_ids"]
                if task_resolution["requested_fields"] else evidence_ids
            )
            if persist:
                db.save_web_research_request(self.conn, {
                    "request_id": request_id, "created_at": now_text,
                    "requester": task.requester, "mode": task.mode, "ticker": ticker,
                    "issuer_id": issuer_id, "question": task.question, "reason": task.reason,
                    "priority": task.priority, "as_of": task.as_of, "budget": budget,
                    "status": task_status,
                    "result": {key: result.get(key) for key in (
                        "status", "errors", "conflicts", "prompt_injection_markers",
                    )} | {
                        "requested_fields": task_resolution["requested_fields"],
                        "available_fields": task_resolution["available_fields"],
                        "not_disclosed_fields": task_resolution["not_disclosed_fields"],
                        "resolved_fields": task_resolution["resolved_fields"],
                        "remaining_gaps": task_resolution["remaining_gaps"],
                        "source_attempts": result.get("source_attempts") or {},
                    },
                    "evidence_ids": task_evidence_ids,
                    "search_calls": result.get("web_research_calls"),
                    "fetch_calls": result.get("page_requests"),
                    "cache_hits": result.get("cache_hits"),
                    "elapsed_ms": result.get("elapsed_ms"),
                    "estimated_cost": float(result.get("cost_usd") or 0.0) / max(len(planned), 1),
                    "completeness_before": completeness_before,
                    "completeness_after": completeness_after,
                    "decision_before": bundle.get("deterministic_floor"),
                    "decision_after": (
                        "BUNDLE_REBUILD_REQUIRED" if lifecycle["requires_bundle_rebuild"]
                        else bundle.get("deterministic_floor")
                    ),
                    "fingerprint": fingerprint,
                })
                document_outcomes = {
                    str(row.get("url")): row for row in result.get("documents") or []
                }
                for page in adapter.pages:
                    outcome = document_outcomes.get(str(page.final_url)) or {}
                    validation = outcome.get("entity_validation") or {}
                    accepted = sum(
                        1 for row in result.get("evidence") or []
                        if str(row.get("source_document")) == page.final_url
                    )
                    db.save_web_research_source(self.conn, {
                        "request_id": request_id, "url": page.url,
                        "final_url": page.final_url, "domain": page.domain,
                        "title": page.title,
                        "source_tier": source_tier(page.final_url, official_domains),
                        "published_at": page.published_at,
                        "retrieved_at": page.retrieved_at,
                        "fetch_status": page.fetch_status,
                        "content_hash": page.content_hash, "provider": page.provider,
                        "accepted_evidence": accepted,
                        "rejection_reason": outcome.get("rejection_reason"),
                        "syndication_group_id": page.content_hash,
                        "metadata": {
                            "prompt_injection_markers": page.prompt_injection_markers,
                            "entity_validation": validation,
                        },
                    })
        if persist:
            self._save_health(result, now_text)
        return result

    def _save_health(self, result: dict[str, Any], created_at: str) -> None:
        errors = [str(value) for value in result.get("errors") or []]
        for provider, capability, requests_count, success_count in (
            (self.search_provider.name, "SEARCH", result.get("web_research_calls", 0),
             min(int(result.get("web_research_calls", 0) or 0),
                 len(result.get("documents") or []))),
            (self.fetch_provider.name, "FETCH", result.get("page_requests", 0),
             result.get("pages_reviewed", 0)),
        ):
            requests_count = int(requests_count or 0)
            success_count = int(success_count or 0)
            configured_status = (
                self.search_provider.status if capability == "SEARCH"
                else self.fetch_provider.status
            )
            db.save_web_provider_health(self.conn, {
                "created_at": created_at, "provider": provider, "capability": capability,
                "status": provider_health_status(
                    requests_count, success_count, configured_status=configured_status
                ),
                "requests": requests_count, "successes": success_count,
                "timeouts": sum("timeout" in value.casefold() for value in errors),
                "http_403": sum("403" in value for value in errors),
                "http_429": sum("429" in value for value in errors),
                "failures": max(requests_count - success_count, 0),
                "latency_ms": result.get("elapsed_ms"),
                "details": {
                    "errors": errors[:10],
                    "actual_provider": getattr(self.search_provider, "last_provider", None) if capability == "SEARCH" else None,
                    "provider_instance_primary_successes": getattr(self.search_provider, "primary_successes", None) if capability == "SEARCH" else None,
                    "provider_instance_primary_failures": getattr(self.search_provider, "primary_failures", None) if capability == "SEARCH" else None,
                    "provider_instance_fallback_calls": getattr(self.search_provider, "fallback_calls", None) if capability == "SEARCH" else None,
                    "last_primary_failure": getattr(self.search_provider, "last_primary_failure", None) if capability == "SEARCH" else None,
                    "success_ratio": (
                        round(success_count / requests_count, 3) if requests_count else None
                    ),
                },
            })

    def resolve_agent_requests(self, ticker: str, bundle: dict[str, Any], *, mode: str,
                               requests_: list[dict[str, Any]], as_of: datetime | None = None,
                               requester: str = "research_agent") -> dict[str, Any]:
        """Resolve a small, deduplicated set of indirect agent research requests."""
        budget = self.budget(mode)
        # Research rounds limit re-evaluation loops, not the number of precise
        # questions that may be resolved inside one bounded gateway round.
        maximum = int(budget.get("max_agent_requests", budget.get("max_searches", 1)))
        unique: dict[str, ResearchTask] = {}
        current = utc(as_of)
        issuer_id = (bundle.get("universe") or {}).get("issuer_id")
        for item in requests_[:maximum]:
            question = str(item.get("question") or "").strip()
            category = str(item.get("category") or "business")
            if not question or category not in MODE_PERMISSIONS.get(mode.upper(), set()):
                continue
            task = ResearchTask(
                ticker=ticker.upper(), issuer_id=issuer_id, mode=mode.upper(),
                question=question, missing_fields=tuple(item.get("missing_fields") or ()),
                reason=str(item.get("reason") or "agent identified a material unresolved fact"),
                as_of=current.isoformat(timespec="seconds"),
                allowed_source_tiers=tuple(item.get("allowed_source_tiers") or
                                           ("TIER_1", "TIER_2")),
                priority=str(item.get("priority") or "HIGH"), category=category,
                max_searches=1, max_pages=min(int(budget["max_pages"]), 4),
                requester=requester,
            )
            unique.setdefault(task.fingerprint(), task)
        if not unique:
            return {"status": "RESEARCH_REQUEST_UNRESOLVED", "reason": "no permitted request",
                    "evidence": [], "research_rounds": 0}
        result = self.enrich(
            ticker, bundle, mode=mode, as_of=current, persist=True,
            requester=requester, tasks=list(unique.values()),
        )
        result["research_rounds"] = 1
        return result

    def confirm_event(self, ticker: str, hint: str, *, issuer_id: str | None = None,
                      company: str | None = None, as_of: datetime | None = None,
                      requester: str = "event_spec") -> dict[str, Any]:
        """Confirm a weak event hint with official/trusted fetched content."""
        current = utc(as_of)
        identity = db.global_discovery_security(self.conn, ticker.upper()) or {}
        issuer_id = issuer_id or identity.get("issuer_id")
        company = company or identity.get("company_name") or ticker.upper()
        source_row = db.opportunity_issuer_source(self.conn, issuer_id) if issuer_id else None
        official_domains = {
            domain_of(str((source_row or {}).get(key) or ""))
            for key in ("official_ir_url", "official_newsroom_url", "earnings_source_url")
            if (source_row or {}).get(key)
        }
        bundle = {
            "ticker": ticker.upper(), "company": company,
            "universe": {**identity, "issuer_id": issuer_id},
            "valuation_context": {"company_metadata": {"longName": company}},
            "evidence_registry": db.opportunity_evidence(
                self.conn, ticker.upper(), as_of=current.isoformat(timespec="seconds"), limit=80,
            ),
            "research_completeness": {"gap_audit": [{
                "field": "material_event_state", "gap_class": "WEB_RESEARCH_REQUIRED",
                "required_for_capital": True, "reason": "weak-source event needs confirmation",
            }]},
            "deterministic_floor": "WATCH",
        }
        question = f"{company} {ticker.upper()} {hint[:220]} official SEC confirmation"
        result = self.enrich(
            ticker, bundle, mode="EVENT_SPEC", as_of=current, persist=True,
            requester=requester, explicit_question=question,
        )
        event_terms = {
            term for term in re.findall(r"[a-z0-9]+", hint.casefold())
            if len(term) >= 5 and term not in {
                "company", "shares", "stock", "today", "report", "reports", "latest",
            }
        }
        confirming: list[dict[str, Any]] = []
        for document in result.get("_business_documents") or []:
            url = str(document.get("url") or "")
            tier = source_tier(url, official_domains)
            text = str(document.get("text") or "")
            identity_match = ticker.casefold() in text.casefold() or \
                any(part.casefold() in text.casefold() for part in company.split() if len(part) >= 5)
            term_match = len(event_terms & set(re.findall(r"[a-z0-9]+", text.casefold()))) >= \
                min(2, max(len(event_terms), 1))
            if tier in {"TIER_1", "TIER_2"} and identity_match and term_match:
                confirming.append(document)
        status = "EVENT_CONFIRMED" if confirming else "EVENT_UNCONFIRMED"
        if confirming:
            document = confirming[0]
            text = str(document.get("text") or "")
            positions = [text.casefold().find(term) for term in event_terms
                         if text.casefold().find(term) >= 0]
            start = max(min(positions or [0]) - 160, 0)
            span = " ".join(text[start:start + 700].split())
            fact = opportunity_evidence.make_evidence(
                ticker=ticker.upper(), issuer_id=issuer_id,
                metric="event_confirmation", scope="company",
                value={"status": status, "hint": hint[:500]},
                source_document=str(document.get("url")),
                source_timestamp=str(document.get("published_at") or current.isoformat(
                    timespec="seconds")),
                source_type="company_release" if source_tier(
                    str(document.get("url")), official_domains
                ) == "TIER_1" else "trusted_media",
                source_section="event confirmation", source_span=span,
                confidence="HIGH" if source_tier(str(document.get("url")), official_domains) == "TIER_1"
                else "MEDIUM", extraction_method="shared_web_event_confirmation", now=current,
            )
            fact["source_tier"] = source_tier(str(document.get("url")), official_domains)
            db.save_opportunity_evidence(self.conn, fact)
            result.setdefault("evidence", []).append(fact)
        result["event_confirmation"] = {
            "status": status,
            "sources": [str(row.get("url")) for row in confirming],
            "initial_hint": hint, "hint_is_capital_evidence": False,
        }
        return result


def gateway(cfg: Any, conn: Any) -> WebResearchGateway:
    return WebResearchGateway(cfg, conn)
