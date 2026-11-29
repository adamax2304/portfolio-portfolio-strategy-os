"""News intelligence pipeline (ТЗ §13).

Finnhub/yfinance -> dedupe -> relevance_score -> top_n_filter -> (send_to_llm).

The pre-filter matters: on 50+ tickers the raw feed is far too big and too
expensive to hand to the LLM directly, so only the top-N most relevant items
per day survive (§13 step_4). Scoring is impact x affects_thesis x recency.

Only the provider collectors touch the network. Every scoring/dedupe function
is pure and unit-tested. Finnhub is primary when configured; yfinance remains a
per-ticker fallback so a provider outage never blocks a routine.
"""
from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from typing import Any, Iterable
from xml.etree import ElementTree

import requests

from services import alpaca_market_data

log = logging.getLogger("news")
FINNHUB_API_URL = "https://finnhub.io/api/v1"
YAHOO_SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"
_US_LISTING_COUNTRIES = {"US", "USA", "US_LISTED", "UNITED STATES"}
_US_LISTING_EXCHANGES = {"NASDAQ", "NYSE", "NYSE ARCA", "NYSEAMERICAN", "AMEX", "BATS", "CBOE"}
_SIMPLE_US_SYMBOL = re.compile(r"^[A-Z]{1,5}(?:-[A-Z])?$")


def published_at_datetime(value: Any) -> datetime | None:
    """Parse API and RSS timestamps into a timezone-aware UTC datetime."""
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError):
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def freshness(value: Any, *, now: datetime | None = None,
              max_age_minutes: float) -> dict[str, Any]:
    """Return a deterministic freshness verdict for a published timestamp."""
    parsed = published_at_datetime(value)
    if parsed is None:
        return {"status": "unavailable", "age_minutes": None, "published_at": None}
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    age = max((current.astimezone(timezone.utc) - parsed).total_seconds() / 60.0, 0.0)
    status = "fresh" if age <= max(float(max_age_minutes), 0.0) else "stale"
    return {
        "status": status,
        "age_minutes": round(age, 3),
        "published_at": parsed.isoformat().replace("+00:00", "Z"),
    }


@dataclass
class NewsItem:
    ticker: str
    headline: str
    url: str = ""
    source: str = ""
    published_at: str = ""          # ISO8601
    sector: str | None = None
    relevance: float = 0.0
    sentiment: str = "unknown"
    source_tier: str = "secondary"
    ingest_provider: str = ""
    freshness_status: str = "unknown"
    age_minutes: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker, "headline": self.headline, "url": self.url,
            "source": self.source, "published_at": self.published_at,
            "sector": self.sector, "relevance": self.relevance, "sentiment": self.sentiment,
            "source_tier": self.source_tier,
            "ingest_provider": self.ingest_provider,
            "freshness_status": self.freshness_status,
            "age_minutes": self.age_minutes,
        }


# --- step 1: collect (network) ---------------------------------------------
def _normalize(raw: dict, ticker: str) -> NewsItem | None:
    """yfinance changed its news shape across versions — handle both."""
    content = raw.get("content") if isinstance(raw, dict) else None
    if isinstance(content, dict):  # newer yfinance (>=0.2.40)
        headline = content.get("title") or ""
        url = ((content.get("canonicalUrl") or {}).get("url")
               or (content.get("clickThroughUrl") or {}).get("url") or "")
        source = (content.get("provider") or {}).get("displayName", "")
        published = content.get("pubDate") or content.get("displayTime") or ""
    else:  # legacy shape
        headline = raw.get("title") or ""
        url = raw.get("link") or ""
        source = raw.get("publisher") or ""
        ts = raw.get("providerPublishTime")
        published = (
            datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
            if isinstance(ts, (int, float)) else ""
        )
    if not headline:
        return None
    return NewsItem(ticker=ticker.upper(), headline=headline.strip(),
                    url=url, source=source, published_at=str(published),
                    ingest_provider="yfinance")


def collect_yahoo_news(tickers: Iterable[str], limit_per_ticker: int = 8, *,
                       session=requests, timeout_seconds: float = 8.0,
                       deadline_at: float | None = None,
                       ) -> tuple[list[NewsItem], dict[str, Any]]:
    """Fetch Yahoo Finance headlines through its public search endpoint.

    ``yfinance.Ticker(...).news`` has no request-timeout control and can hold a
    whole routine indefinitely when Yahoo stalls. This remains a Yahoo
    fallback, but makes the network boundary explicit, bounded and observable.
    """
    ordered = list(dict.fromkeys(str(ticker).upper() for ticker in tickers if ticker))
    status: dict[str, Any] = {
        "status": "disabled", "calls": 0, "successful_calls": 0,
        "failed_calls": 0, "items": 0, "tickers_with_items": [],
        "latest_at": None, "error": None, "backend": "yahoo_search_http",
    }
    if not ordered:
        return [], status

    timeout = max(float(timeout_seconds), 1.0)
    out: list[NewsItem] = []
    errors: list[str] = []
    for ticker in ordered:
        remaining = (
            float(deadline_at) - time.perf_counter()
            if deadline_at is not None else None
        )
        if remaining is not None and remaining <= 0:
            status["deadline_exceeded"] = True
            break
        status["calls"] += 1
        try:
            response = session.get(
                YAHOO_SEARCH_URL,
                params={"q": ticker, "quotesCount": 0,
                        "newsCount": max(int(limit_per_ticker), 1)},
                timeout=min(timeout, max(remaining, 0.1)) if remaining is not None else timeout,
                headers={"User-Agent": "PortfolioStrategyOS/1.0 (+local advisory research)"},
            )
            response.raise_for_status()
            payload = response.json()
            raw_items = payload.get("news") if isinstance(payload, dict) else []
            if not isinstance(raw_items, list):
                raise ValueError("Yahoo search returned non-list news payload")
        except Exception as exc:
            status["failed_calls"] += 1
            errors.append(f"{ticker}: {type(exc).__name__}: {str(exc)[:160]}")
            log.info("Yahoo Finance news fetch failed for %s: %s", ticker, exc)
            continue
        status["successful_calls"] += 1
        for item in raw_items[:limit_per_ticker]:
            norm = _normalize(item, ticker)
            if norm and headline_matches_ticker(norm.headline, ticker):
                norm.ingest_provider = "yahoo_finance"
                out.append(norm)

    published = [item.published_at for item in out if item.published_at]
    status.update({
        "status": "ok" if status["successful_calls"] and not status["failed_calls"]
        else "degraded" if status["successful_calls"] or status.get("deadline_exceeded")
        else "error",
        "items": len(out),
        "tickers_with_items": sorted({item.ticker for item in out}),
        "latest_at": max(published, default=None),
        "error": "; ".join(errors)[:500] or None,
    })
    return out, status


def collect_raw(tickers: Iterable[str], limit_per_ticker: int = 8) -> list[NewsItem]:
    """Backward-compatible Yahoo Finance fallback collector."""
    items, _ = collect_yahoo_news(tickers, limit_per_ticker)
    return items


def _normalize_finnhub(raw: dict[str, Any], ticker: str) -> NewsItem | None:
    headline = str(raw.get("headline") or "").strip()
    if not headline:
        return None
    published = ""
    timestamp = raw.get("datetime")
    if isinstance(timestamp, (int, float)) and timestamp > 0:
        published = datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()
    return NewsItem(
        ticker=ticker.upper(), headline=headline, url=str(raw.get("url") or ""),
        source=str(raw.get("source") or "Finnhub"), published_at=published,
        ingest_provider="finnhub",
    )


def _normalize_alpaca_news(raw: dict[str, Any], ticker: str) -> NewsItem | None:
    headline = str(raw.get("headline") or "").strip()
    if not headline:
        return None
    return NewsItem(
        ticker=str(ticker).upper(), headline=headline,
        url=str(raw.get("url") or ""), source=str(raw.get("source") or "Alpaca News"),
        published_at=str(raw.get("created_at") or raw.get("updated_at") or ""),
        ingest_provider="alpaca_news",
    )


def collect_alpaca_news(
    tickers: Iterable[str], settings: dict[str, Any], *, cfg: Any = None,
    session=requests, now: datetime | None = None, deadline_at: float | None = None,
) -> tuple[list[NewsItem], dict[str, Any]]:
    """Collect symbol-mapped Alpaca news without guessing entity identity.

    Alpaca supplies the symbols associated with each story.  We retain only
    those explicit mappings, which is materially safer than assigning a broad
    market headline to every similarly named ticker.
    """
    ordered = list(dict.fromkeys(str(ticker).upper() for ticker in tickers if ticker))
    status: dict[str, Any] = {
        "status": "disabled", "calls": 0, "items": 0, "raw_items": 0,
        "tickers_with_items": [], "latest_at": None, "error": None,
        "backend": "alpaca_market_data",
    }
    if not settings.get("enabled", False):
        return [], status
    if cfg is None or not alpaca_market_data.configured(cfg):
        status["status"] = "unconfigured"
        return [], status
    if not ordered:
        status["status"] = "empty"
        return [], status
    if deadline_at is not None and time.perf_counter() >= deadline_at:
        status.update({"status": "degraded", "deadline_exceeded": True,
                       "error": "news source deadline reached before Alpaca"})
        return [], status
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    lookback_hours = max(float(settings.get("lookback_hours", 72)), 1.0)
    max_pages = max(min(int(settings.get("max_pages", 2)), 10), 1)
    max_symbols = max(min(int(settings.get("max_symbols_per_request", 50)), 100), 1)
    max_requests = max(int(settings.get("max_requests_per_run", 8)), 1)
    allowed = set(ordered)
    items: list[NewsItem] = []
    try:
        batches = [ordered[index:index + max_symbols]
                   for index in range(0, len(ordered), max_symbols)]
        for symbols in batches:
            if status["calls"] >= max_requests:
                status["request_budget_exhausted"] = True
                break
            params: dict[str, Any] = {
                "symbols": ",".join(symbols),
                "start": (current.astimezone(timezone.utc) - timedelta(hours=lookback_hours)).isoformat(),
                "end": current.astimezone(timezone.utc).isoformat(),
                # Alpaca News currently accepts at most 50 records per request.
                "limit": max(min(int(settings.get("limit", 50)), 50), 1),
                "sort": "desc", "include_content": "false",
            }
            for _ in range(max_pages):
                if status["calls"] >= max_requests:
                    status["request_budget_exhausted"] = True
                    break
                if deadline_at is not None and time.perf_counter() >= deadline_at:
                    status["deadline_exceeded"] = True
                    break
                remaining = (
                    max(deadline_at - time.perf_counter(), 0.1)
                    if deadline_at is not None else float(settings.get("request_timeout_seconds", 10))
                )
                status["calls"] += 1
                payload = alpaca_market_data.get_json(
                    cfg, "/v1beta1/news", params=params, session=session,
                    timeout=min(float(settings.get("request_timeout_seconds", 10)), remaining),
                )
                rows = payload.get("news") or []
                if not isinstance(rows, list):
                    raise ValueError("Alpaca news response contains a non-list news field")
                status["raw_items"] += len(rows)
                for raw in rows:
                    if not isinstance(raw, dict):
                        continue
                    mapped = {str(value).upper() for value in raw.get("symbols") or []}
                    for ticker in sorted(mapped & allowed):
                        item = _normalize_alpaca_news(raw, ticker)
                        if item is not None:
                            items.append(item)
                token = payload.get("next_page_token")
                if not token:
                    break
                params["page_token"] = token
            if status.get("deadline_exceeded") or status.get("request_budget_exhausted"):
                break
    except Exception as exc:
        status.update({"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:240]}"})
        log.info("Alpaca news fetch failed: %s", exc)
        return [], status
    published = [item.published_at for item in items if item.published_at]
    status.update({
        "status": "degraded" if (status.get("deadline_exceeded")
                                    or status.get("request_budget_exhausted")) else ("ok" if items else "empty"),
        "items": len(items), "tickers_with_items": sorted({item.ticker for item in items}),
        "latest_at": max(published, default=None),
    })
    return items, status


def _finnhub_company_news_eligibility(
        tickers: Iterable[str], securities: list[dict[str, Any]] | None = None,
) -> tuple[list[str], list[str]]:
    """Split company-news symbols by a capability we can establish locally.

    Finnhub's company-news entitlement is materially different for local and
    foreign listing aliases. Sending an arbitrary ``0700.HK`` or ``005930.KS``
    first wastes the short live-news deadline on predictable 403 responses and
    starves the supported US symbols/Yahoo fallback. A verified US listing is
    always eligible; without security metadata, only a plain US-style ticker is
    tried. Everything else remains researchable through the downstream
    providers and is reported explicitly as unsupported by Finnhub.
    """
    metadata = {
        str(item.get("ticker") or item.get("symbol") or "").upper(): item
        for item in (securities or [])
        if item.get("ticker") or item.get("symbol")
    }
    eligible: list[str] = []
    unsupported: list[str] = []
    for ticker in dict.fromkeys(str(value).upper() for value in tickers if value):
        item = metadata.get(ticker) or {}
        country = str(item.get("country") or "").upper()
        exchange = str(item.get("exchange") or "").upper()
        security_type = str(item.get("security_type") or "equity").lower()
        verified_us_listing = country in _US_LISTING_COUNTRIES or exchange in _US_LISTING_EXCHANGES
        simple_unverified_symbol = bool(_SIMPLE_US_SYMBOL.fullmatch(ticker))
        if security_type in {"crypto", "etf", "fund", "index"}:
            unsupported.append(ticker)
        elif verified_us_listing or simple_unverified_symbol:
            eligible.append(ticker)
        else:
            unsupported.append(ticker)
    return eligible, unsupported


def _related_tickers(raw: dict[str, Any], universe: set[str]) -> list[str]:
    related = str(raw.get("related") or "").upper()
    tokens = {token for token in re.split(r"[^A-Z0-9.\-]+", related) if token}
    return sorted(tokens & universe)


_RSS_TAG_RE = re.compile(r"<[^>]+>")
_RSS_TICKER_PATTERNS = (
    re.compile(r"\$([A-Z][A-Z0-9.\-]{0,9})\b"),
    re.compile(r"\b(?:NASDAQ|NYSE|NYSEAMERICAN|AMEX|OTC)\s*[:\-]?\s*([A-Z][A-Z0-9.\-]{0,9})\b", re.I),
    re.compile(r"\(([A-Z][A-Z0-9.\-]{0,9})\)"),
)


def _local_name(element: Any) -> str:
    return str(getattr(element, "tag", "")).rsplit("}", 1)[-1].lower()


def _rss_child_text(entry: Any, names: set[str]) -> str:
    for child in entry:
        if _local_name(child) in names:
            return " ".join("".join(child.itertext()).split())
    return ""


def _rss_tickers(text: str, universe: set[str]) -> list[str]:
    """Map only explicit symbols from a press-release title/summary.

    Generic company-name matching is intentionally avoided here: a clean
    primary feed must not turn a word such as "ON" or "ALL" into a ticker.
    """
    found: list[str] = []
    for pattern in _RSS_TICKER_PATTERNS:
        for match in pattern.finditer(text.upper()):
            ticker = match.group(1).upper()
            if ticker in universe and ticker not in found:
                found.append(ticker)
    return found


def _rss_stock_categories(entry: Any) -> str:
    """Return exchange-qualified symbols supplied by a distribution feed."""
    values: list[str] = []
    for child in entry:
        if _local_name(child) != "category":
            continue
        domain = str(getattr(child, "attrib", {}).get("domain") or "").lower()
        value = " ".join("".join(child.itertext()).split())
        if value and (not domain or "stock" in domain):
            values.append(value)
    return " ".join(values)


def headline_explicit_tickers(text: str) -> list[str]:
    """Return symbols explicitly written in a headline without name guessing.

    Market-wide Finnhub stories may list several related symbols.  We only map
    those stories to an instrument when the title itself explicitly identifies
    the symbol, or when Finnhub supplies a single unambiguous in-universe one.
    """
    found: list[str] = []
    for pattern in _RSS_TICKER_PATTERNS:
        for match in pattern.finditer(text.upper()):
            ticker = match.group(1).upper()
            if ticker not in found:
                found.append(ticker)
    return found


def headline_matches_ticker(text: str, ticker: str) -> bool:
    """Conservative identity check for noisy per-ticker fallback feeds."""
    symbol = str(ticker or "").upper().strip()
    if not symbol:
        return False
    if symbol in headline_explicit_tickers(text):
        return True
    # Short symbols such as T/ON/ALL are ordinary words and require an
    # exchange/cashtag/parenthesized form. Longer symbols may safely match as
    # a standalone token (for example "AMD stock" or "ABNB raises guidance").
    if len(symbol) < 3:
        return False
    return bool(re.search(
        rf"(?<![A-Z0-9]){re.escape(symbol)}(?![A-Z0-9])", str(text or "").upper()
    ))


def collect_primary_rss(tickers: Iterable[str], settings: dict[str, Any], *,
                        session=requests, now: datetime | None = None,
                        securities: list[dict[str, Any]] | None = None,
                        ) -> tuple[list[NewsItem], dict[str, Any]]:
    """Collect fresh, explicitly mapped issuer press releases from RSS.

    These are a separate, fail-open layer beside Finnhub.  The feeds are only
    allowed to contribute items carrying an explicit exchange/cashtag symbol
    and a parseable recent timestamp; generic press-release noise never enters
    the trading event queue.
    """
    ordered = list(dict.fromkeys(str(ticker).upper() for ticker in tickers if ticker))
    status: dict[str, Any] = {
        "status": "disabled", "calls": 0, "items": 0, "raw_items": 0,
        "stale_filtered": 0, "unmapped_filtered": 0, "invalid_filtered": 0,
        "entity_mapped": 0, "entity_ambiguous": 0,
        "tickers_with_items": [], "latest_at": None, "error": None,
        "feed_statuses": [],
    }
    if not settings.get("enabled", False) or not ordered:
        return [], status

    feeds = [feed for feed in settings.get("feeds", []) if isinstance(feed, dict)
             and feed.get("url")]
    if not feeds:
        status.update(status="empty", error="no RSS feeds configured")
        return [], status

    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    max_age_minutes = max(float(settings.get("max_age_hours", 48)) * 60.0, 1.0)
    timeout = max(float(settings.get("request_timeout_seconds", 12)), 1.0)
    limit = max(int(settings.get("max_items_per_feed", 80)), 1)
    universe = set(ordered)
    out: list[NewsItem] = []
    errors: list[str] = []
    live_feed_count = 0
    status["calls"] = len(feeds)

    def fetch_feed(index: int, feed: dict[str, Any]) -> tuple[int, str, Any, Exception | None]:
        label = str(feed.get("source") or feed.get("name") or "Primary RSS")
        try:
            response = session.get(
                str(feed["url"]), timeout=timeout,
                headers={
                    "User-Agent": "PortfolioStrategyOS/1.0 (+local advisory research)",
                    "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml",
                },
            )
            response.raise_for_status()
            body = getattr(response, "content", None) or getattr(response, "text", "")
            return index, label, ElementTree.fromstring(body), None
        except Exception as exc:  # Becomes source health, never a routine failure.
            return index, label, None, exc

    # A blocked distribution host used to make every configured feed wait
    # serially. Fetch independently, parse in configured order, and cap the
    # full RSS stage to the slowest individual request.
    max_workers = min(len(feeds), max(int(settings.get("max_parallel_feeds", 4)), 1))
    fetched: dict[int, tuple[str, Any, Exception | None]] = {}
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="primary-rss") as executor:
        futures = [executor.submit(fetch_feed, index, feed) for index, feed in enumerate(feeds)]
        for future in as_completed(futures):
            index, label, root, error = future.result()
            fetched[index] = (label, root, error)

    for index, _feed in enumerate(feeds):
        label, root, error = fetched[index]
        if error is not None:
            exc = error
            errors.append(f"{label}: {type(exc).__name__}: {str(exc)[:160]}")
            status["feed_statuses"].append({
                "source": label, "status": "error", "raw_items": 0,
                "error": f"{type(exc).__name__}: {str(exc)[:160]}",
            })
            continue

        entries = [node for node in root.iter() if _local_name(node) in {"item", "entry"}]
        feed_raw_items = len(entries[:limit])
        if feed_raw_items:
            live_feed_count += 1
        status["feed_statuses"].append({
            "source": label,
            "status": "ok" if feed_raw_items else "empty",
            "raw_items": feed_raw_items,
            "error": None,
        })
        for entry in entries[:limit]:
            headline = _rss_child_text(entry, {"title"})
            if not headline:
                status["invalid_filtered"] += 1
                continue
            description = _RSS_TAG_RE.sub(" ", _rss_child_text(entry, {"description", "summary", "content"}))
            link = _rss_child_text(entry, {"link"})
            if not link:
                for child in entry:
                    if _local_name(child) == "link" and getattr(child, "attrib", {}).get("href"):
                        link = str(child.attrib["href"])
                        break
            published = _rss_child_text(entry, {"pubdate", "published", "updated", "date"})
            quality = freshness(published, now=current, max_age_minutes=max_age_minutes)
            status["raw_items"] += 1
            if quality["status"] != "fresh":
                status["stale_filtered"] += 1
                continue
            categories = _rss_stock_categories(entry)
            mapped = _rss_tickers(f"{headline} {description} {categories}", universe)
            if not mapped and securities:
                from services import opportunity_universe
                resolution = opportunity_universe.resolve_entities(
                    f"{headline} {description}", securities
                )
                if resolution.get("status") == "MAPPED" \
                        and resolution.get("ticker") in universe:
                    mapped = [resolution["ticker"]]
                    status["entity_mapped"] += 1
                elif resolution.get("status") == "AMBIGUOUS":
                    status["entity_ambiguous"] += 1
            if not mapped:
                status["unmapped_filtered"] += 1
                continue
            for ticker in mapped:
                out.append(NewsItem(
                    ticker=ticker, headline=headline, url=link, source=label,
                    published_at=str(quality["published_at"]), ingest_provider="primary_rss",
                    freshness_status="fresh", age_minutes=quality["age_minutes"],
                ))

    latest = [item.published_at for item in out if item.published_at]
    # A live distribution feed can have no fresh release for this bounded
    # ticker universe. That is a healthy/no-match state, not an outage.
    if errors:
        collector_status = "degraded" if live_feed_count else "error"
    elif live_feed_count:
        collector_status = "ok"
    else:
        collector_status = "empty"
    status.update({
        "status": collector_status,
        "items": len(out), "tickers_with_items": sorted({item.ticker for item in out}),
        "latest_at": max(latest, default=None), "error": "; ".join(errors)[:500] or None,
    })
    return out, status


def collect_finnhub(tickers: Iterable[str], api_key: str, settings: dict[str, Any], *,
                    session=requests, now: datetime | None = None,
                    deadline_at: float | None = None,
                    securities: list[dict[str, Any]] | None = None,
                    ) -> tuple[list[NewsItem], dict[str, Any]]:
    """Collect company and mapped market news without putting the key in URLs/logs."""
    ordered = list(dict.fromkeys(str(ticker).upper() for ticker in tickers if ticker))
    status: dict[str, Any] = {
        "status": "disabled", "calls": 0, "items": 0, "tickers_with_items": [],
        "company_tickers_checked": [], "unsupported_company_tickers": [],
        "market_ambiguous_filtered": 0,
        "latest_at": None, "error": None,
    }
    if not api_key or not settings.get("enabled", True) or not ordered:
        return [], status

    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    lookback = max(int(settings.get("lookback_days", 2)), 1)
    limit = max(int(settings.get("limit_per_ticker", 8)), 1)
    max_calls = min(max(int(settings.get("max_calls_per_run", 55)), 1), 60)
    timeout = max(float(settings.get("request_timeout_seconds", 12)), 1.0)
    start = (current.date() - timedelta(days=lookback)).isoformat()
    end = current.date().isoformat()
    headers = {"X-Finnhub-Token": api_key}
    out: list[NewsItem] = []
    errors: list[str] = []
    tickers_with_items: set[str] = set()
    rate_limited = False
    deadline_exceeded = False

    def request_items(path: str, params: dict[str, Any], label: str) -> list[dict[str, Any]]:
        nonlocal rate_limited, deadline_exceeded
        remaining = (
            float(deadline_at) - time.perf_counter()
            if deadline_at is not None else None
        )
        if remaining is not None and remaining <= 0:
            deadline_exceeded = True
            return []
        status["calls"] += 1
        try:
            response = session.get(
                f"{FINNHUB_API_URL}/{path}", headers=headers, params=params,
                timeout=min(timeout, max(remaining, 0.1)) if remaining is not None else timeout,
            )
            if getattr(response, "status_code", None) == 429:
                rate_limited = True
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list):
                raise ValueError("expected a JSON list")
            return [item for item in payload if isinstance(item, dict)]
        except Exception as exc:
            errors.append(f"{label}: {type(exc).__name__}: {str(exc)[:160]}")
            return []

    company_tickers, unsupported_tickers = _finnhub_company_news_eligibility(
        ordered, securities
    )
    status["unsupported_company_tickers"] = unsupported_tickers
    categories = list(settings.get("market_categories", ["general", "merger"]))
    company_call_limit = max(max_calls - len(categories), 0)
    for ticker in company_tickers:
        if status["calls"] >= company_call_limit or deadline_exceeded:
            break
        status["company_tickers_checked"].append(ticker)
        rows = request_items(
            "company-news", {"symbol": ticker, "from": start, "to": end}, ticker
        )
        for raw in rows[:limit]:
            item = _normalize_finnhub(raw, ticker)
            if item:
                out.append(item)
                tickers_with_items.add(ticker)
        if rate_limited:
            break

    universe = set(ordered)
    if not rate_limited and not deadline_exceeded:
        for category in categories:
            if status["calls"] >= max_calls or deadline_exceeded:
                break
            rows = request_items("news", {"category": str(category), "minId": 0},
                                 f"market:{category}")
            for raw in rows:
                related = _related_tickers(raw, universe)
                explicit = set(headline_explicit_tickers(str(raw.get("headline") or "")))
                explicit_related = [ticker for ticker in related if ticker in explicit]
                if explicit_related:
                    targets = explicit_related
                elif len(related) == 1:
                    targets = related
                else:
                    # A generic market story with multiple mapped companies is
                    # context, not company-specific evidence for every ticker.
                    status["market_ambiguous_filtered"] += 1
                    continue
                for ticker in targets:
                    item = _normalize_finnhub(raw, ticker)
                    if item:
                        out.append(item)
                        tickers_with_items.add(ticker)
            if rate_limited:
                break

    published = [item.published_at for item in out if item.published_at]
    status.update({
        "status": ("degraded" if deadline_exceeded or (errors and out) else "error" if errors else
                   "ok" if out else "empty"),
        "items": len(out), "tickers_with_items": sorted(tickers_with_items),
        "latest_at": max(published, default=None),
        "error": "; ".join(errors)[:500] or None,
        "deadline_exceeded": deadline_exceeded,
    })
    return out, status


# --- step 2: dedupe ---------------------------------------------------------
def dedupe(items: list[NewsItem], title_threshold: float = 0.85) -> list[NewsItem]:
    seen_urls: set[str] = set()
    kept: list[NewsItem] = []
    for it in items:
        if it.url and it.url in seen_urls:
            continue
        norm_title = it.headline.lower().strip()
        if any(SequenceMatcher(None, norm_title, k.headline.lower().strip()).ratio()
               >= title_threshold for k in kept):
            continue
        if it.url:
            seen_urls.add(it.url)
        kept.append(it)
    return kept


# --- step 3: relevance ------------------------------------------------------
def impact_weight(headline: str, keywords: dict[str, list[str]]) -> float:
    h = headline.lower()
    if any(k in h for k in keywords.get("high", [])):
        return 3.0
    if any(k in h for k in keywords.get("medium", [])):
        return 1.5
    return 1.0


def recency_weight(published_at: str, max_age_days: float, now: datetime) -> float:
    if not published_at:
        return 0.5
    dt = published_at_datetime(published_at)
    if dt is None:
        return 0.5
    # Feed timestamps are mixed: Finnhub/RSS are timezone-aware while legacy
    # Yahoo payloads can be naive.  Compare them in UTC rather than stripping
    # tzinfo, which both caused hot-news crashes and subtly mis-ranked stories.
    current = now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
    age_days = (current.astimezone(timezone.utc) - dt).total_seconds() / 86400.0
    if age_days < 0:
        age_days = 0.0
    return max(0.0, 1.0 - age_days / max_age_days)


def affects_thesis_weight(ticker: str, holdings: set[str], watchlist: set[str]) -> float:
    t = ticker.upper()
    if t in holdings:
        return 1.5
    if t in watchlist:
        return 1.2
    return 1.0


def source_tier(source: str, news_cfg: dict[str, Any]) -> str:
    """Map publisher labels to a conservative, configuration-owned trust tier."""
    normalized = " ".join(str(source or "").casefold().split())
    quality = news_cfg.get("source_quality", {})
    candidates: list[tuple[str, str]] = []
    for tier in ("official", "trusted", "secondary", "opinion", "social"):
        for label in quality.get(tier, []):
            candidate = " ".join(str(label).casefold().split())
            if candidate:
                candidates.append((candidate, tier))
            if candidate and normalized == candidate:
                return tier
    for candidate, tier in sorted(candidates, key=lambda item: len(item[0]), reverse=True):
        if candidate in normalized:
            return tier
    return str(quality.get("default_tier", "secondary"))


def source_weight(tier: str, news_cfg: dict[str, Any]) -> float:
    weights = news_cfg.get("source_quality", {}).get("weights", {})
    defaults = {
        "official": 1.25,
        "trusted": 1.10,
        "secondary": 0.90,
        "opinion": 0.65,
        "social": 0.45,
    }
    return max(0.0, float(weights.get(tier, defaults.get(tier, 0.75))))


def classify_sentiment(headline: str, positive: list[str], negative: list[str]) -> str:
    h = headline.lower()
    pos = sum(1 for w in positive if w in h)
    neg = sum(1 for w in negative if w in h)
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "neutral"


# News Impact Scoring (v2.0): deterministic -5..+5 mapping of the two
# categoricals news_event_classifier already produces on every classified
# item (NewsEventReview.sentiment/event_strength) — no new data, just a
# numeric read of data that already exists. "mixed"/"neutral" always score
# 0 regardless of strength (a strong-but-mixed signal isn't directionally
# actionable, so it shouldn't move the score either way).
_IMPACT_SCORE_TABLE = {
    ("positive", "high"): 5, ("positive", "medium"): 3, ("positive", "low"): 1,
    ("negative", "low"): -1, ("negative", "medium"): -3, ("negative", "high"): -5,
}


def impact_score(sentiment: str | None, event_strength: str | None) -> int:
    return _IMPACT_SCORE_TABLE.get((sentiment, event_strength), 0)


def score_item(item: NewsItem, holdings: set[str], watchlist: set[str],
               news_cfg: dict[str, Any], now: datetime) -> NewsItem:
    kw = news_cfg.get("impact_keywords", {})
    max_age = float(news_cfg.get("max_age_days", 5))
    impact = impact_weight(item.headline, kw)
    recency = recency_weight(item.published_at, max_age, now)
    thesis = affects_thesis_weight(item.ticker, holdings, watchlist)
    item.source_tier = source_tier(item.source, news_cfg)
    quality = source_weight(item.source_tier, news_cfg)
    item.relevance = round(impact * recency * thesis * quality, 3)
    item.sentiment = classify_sentiment(
        item.headline,
        news_cfg.get("positive_words", []),
        news_cfg.get("negative_words", []),
    )
    return item


# --- step 4 + orchestration -------------------------------------------------
def filter_top_n(items: list[NewsItem], top_n: int) -> list[NewsItem]:
    ranked = sorted(items, key=lambda i: i.relevance, reverse=True)
    return [i for i in ranked if i.relevance > 0][:top_n]


def persist_provider_health(conn, provider_status: dict[str, dict[str, Any]]) -> None:
    from services import db

    for provider, result in provider_status.items():
        if result.get("status") == "disabled":
            continue
        metadata = {
            key: value for key, value in result.items()
            if key not in {"status", "latest_at", "error", "tickers_with_items"}
        }
        metadata["tickers_with_items"] = len(result.get("tickers_with_items", []))
        if isinstance(metadata.get("company_tickers_checked"), list):
            metadata["company_tickers_checked"] = len(metadata["company_tickers_checked"])
        db.upsert_source_health(
            conn, source=f"news_{provider}", status=str(result.get("status") or "unknown"),
            data_as_of=result.get("latest_at"), error=result.get("error"), metadata=metadata,
        )
        # `source_health` is intentionally overwritten by the latest check.
        # Preserve an aggregate, credential-free ledger as well, so source
        # cost/quota economics can be audited alongside LLM spend.
        db.record_provider_usage(
            conn, provider=f"news_{provider}", operation="news_ingestion",
            status=str(result.get("status") or "unknown"),
            calls=int(result.get("calls") or 0), items=int(result.get("items") or 0),
            estimated_cost_usd=float(result.get("estimated_cost_usd") or 0.0),
            quota_remaining=result.get("quota_remaining"), metadata=metadata,
        )


def run_pipeline(news_cfg: dict[str, Any], tickers: Iterable[str],
                 holdings: set[str], watchlist: set[str],
                 sector_of=None, now: datetime | None = None, *,
                 finnhub_api_key: str = "", session=requests,
                 alpaca_cfg: Any = None,
                 provider_status: dict[str, dict[str, Any]] | None = None,
                 securities: list[dict[str, Any]] | None = None,
                 deadline_seconds: float | None = None,
                 ) -> list[NewsItem]:
    now = now or datetime.now()
    ordered = list(dict.fromkeys(str(ticker).upper() for ticker in tickers if ticker))
    providers = news_cfg.get("providers", {})
    statuses = provider_status if provider_status is not None else {}
    deadline_at = (
        time.perf_counter() + max(float(deadline_seconds), 0.0)
        if deadline_seconds is not None else None
    )

    primary_settings = dict(providers.get("primary_rss", {}))
    if deadline_at is not None:
        remaining = max(deadline_at - time.perf_counter(), 0.1)
        primary_settings["request_timeout_seconds"] = min(
            float(primary_settings.get("request_timeout_seconds", 8)), remaining
        )
    primary_items, primary_status = collect_primary_rss(
        ordered, primary_settings, session=session, now=now,
        securities=securities,
    )
    statuses["primary_rss"] = primary_status

    alpaca_settings = dict(providers.get("alpaca", {}))
    alpaca_items, alpaca_status = collect_alpaca_news(
        ordered, alpaca_settings, cfg=alpaca_cfg, session=session, now=now,
        deadline_at=deadline_at,
    )
    statuses["alpaca"] = alpaca_status

    finnhub_settings = providers.get("finnhub", {})
    if deadline_at is not None and time.perf_counter() >= deadline_at:
        finnhub_items = []
        finnhub_status = {
            "status": "degraded", "calls": 0, "items": 0,
            "tickers_with_items": [], "company_tickers_checked": [],
            "latest_at": None, "error": "news source deadline reached before Finnhub",
            "deadline_exceeded": True,
        }
    else:
        finnhub_items, finnhub_status = collect_finnhub(
            ordered, finnhub_api_key, finnhub_settings, session=session, now=now,
            deadline_at=deadline_at, securities=securities,
        )
    statuses["finnhub"] = finnhub_status

    covered = (set(primary_status.get("tickers_with_items", []))
               | set(alpaca_status.get("tickers_with_items", []))
               | set(finnhub_status.get("tickers_with_items", [])))
    checked = set(finnhub_status.get("company_tickers_checked", []))
    unsupported = set(finnhub_status.get("unsupported_company_tickers", []))
    if finnhub_status.get("status") == "disabled":
        fallback_pool = [ticker for ticker in ordered if ticker not in covered]
    else:
        # Checked (supported) symbols are first, then aliases Finnhub cannot
        # cover. This gives the short Yahoo allocation to usable US symbols
        # before foreign/local listings, while preserving an explicit fallback
        # route for every unsupported instrument.
        fallback_pool = [
            ticker for ticker in ordered
            if ticker in checked and ticker not in covered
        ] + [
            ticker for ticker in ordered
            if ticker in unsupported and ticker not in covered and ticker not in checked
        ]
    fallback_limit = max(int(providers.get(
        "yfinance_max_fallback_tickers_per_run", 12
    )), 0)
    fallback_tickers = fallback_pool[:fallback_limit]
    yfinance_items: list[NewsItem] = []
    yfinance_stale_filtered = 0
    yfinance_unavailable_filtered = 0
    yahoo_status: dict[str, Any] = {"status": "disabled", "calls": 0, "items": 0}
    if (providers.get("yfinance_fallback", True) and fallback_tickers
            and (deadline_at is None or time.perf_counter() < deadline_at)):
        yfinance_items, yahoo_status = collect_yahoo_news(
            fallback_tickers,
            timeout_seconds=float(providers.get("yfinance_request_timeout_seconds", 8)),
            session=session,
            deadline_at=deadline_at,
        )
    elif fallback_tickers and deadline_at is not None:
        yahoo_status = {
            "status": "degraded", "calls": 0, "items": 0,
            "deadline_exceeded": True,
            "error": "news source deadline reached before Yahoo fallback",
        }
        max_yfinance_age = max(float(providers.get("yfinance_max_age_hours", 36)) * 60.0, 1.0)
        fresh_yfinance: list[NewsItem] = []
        for item in yfinance_items:
            quality = freshness(item.published_at, now=now, max_age_minutes=max_yfinance_age)
            item.freshness_status = str(quality["status"])
            item.age_minutes = quality["age_minutes"]
            if quality["status"] == "fresh":
                item.published_at = str(quality["published_at"])
                fresh_yfinance.append(item)
            elif quality["status"] == "stale":
                yfinance_stale_filtered += 1
            else:
                yfinance_unavailable_filtered += 1
        yfinance_items = fresh_yfinance
    published = [item.published_at for item in yfinance_items if item.published_at]
    statuses["yfinance"] = {
        **yahoo_status,
        "status": yahoo_status.get("status", "disabled") if fallback_tickers else "disabled",
        "calls": int(yahoo_status.get("calls", 0)), "items": len(yfinance_items),
        "tickers_with_items": sorted({item.ticker for item in yfinance_items}),
        "latest_at": max(published, default=None), "error": None,
        "stale_filtered": yfinance_stale_filtered,
        "unavailable_timestamp_filtered": yfinance_unavailable_filtered,
    }

    # Keep primary items first: dedupe then preserves the direct press-release
    # source when a slower syndication API carries the same headline.
    raw = primary_items + alpaca_items + finnhub_items + yfinance_items
    deduped = dedupe(raw, float(news_cfg.get("title_similarity_threshold", 0.85)))
    for it in deduped:
        quality = freshness(
            it.published_at, now=now,
            max_age_minutes=max(float(news_cfg.get("max_age_days", 5)) * 1440.0, 1.0),
        )
        it.freshness_status = str(quality["status"])
        it.age_minutes = quality["age_minutes"]
        if quality["published_at"]:
            it.published_at = str(quality["published_at"])
        score_item(it, holdings, watchlist, news_cfg, now)
        if sector_of:
            it.sector = sector_of(it.ticker)
    return filter_top_n(deduped, int(news_cfg.get("top_n", 35)))
