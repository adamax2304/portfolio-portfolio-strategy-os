"""Cheap market-wide identity universe and changed-ticker sensor.

The universe contains identities, not investment approval. Market-cap,
liquidity and price-history checks are deferred to bounded enrichment so a
3k-8k symbol refresh never becomes thousands of quote requests.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Iterable

import requests

from app.config import PROJECT_ROOT
from services import db, issuer_identity


NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

_CACHE = PROJECT_ROOT / "cache" / "opportunity_universe"
_EXCLUDED_NAME = re.compile(
    r"\b(?:warrants?|rights?|units?|preferred|depositary shares? each representing|"
    r"acquisition corp\.?|blank check|test issue)\b",
    re.IGNORECASE,
)
_LEGAL_SUFFIX = re.compile(
    r"\b(?:incorporated|inc\.?|corporation|corp\.?|company|co\.?|limited|ltd\.?|"
    r"plc|s\.a\.?|n\.v\.?|ag|se|holdings?|group)\b",
    re.IGNORECASE,
)
_GENERIC_NAMES = {"global", "international", "capital", "energy", "financial", "technology"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _cache_path(name: str) -> Path:
    _CACHE.mkdir(parents=True, exist_ok=True)
    return _CACHE / name


def _read_cached(name: str, max_age_hours: float) -> str | None:
    path = _cache_path(name)
    try:
        age = (_now().timestamp() - path.stat().st_mtime) / 3600.0
        return path.read_text(encoding="utf-8") if age <= max_age_hours else None
    except OSError:
        return None


def _fetch_text(url: str, *, user_agent: str, cache_name: str,
                max_age_hours: float = 24, timeout: float = 20,
                session=requests) -> tuple[str, str]:
    cached = _read_cached(cache_name, max_age_hours)
    if cached is not None:
        return cached, "cache"
    error: Exception | None = None
    for attempt in range(3):
        try:
            response = session.get(
                url, timeout=timeout,
                headers={"User-Agent": user_agent, "Accept": "text/plain,application/json"},
            )
            response.raise_for_status()
            text = response.text
            _cache_path(cache_name).write_text(text, encoding="utf-8")
            return text, "network"
        except Exception as exc:
            error = exc
            if attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
    stale = _read_cached(cache_name, 24 * 30)
    if stale is not None:
        return stale, "stale_cache"
    raise RuntimeError(f"universe provider unavailable: {error}")


def _rows(text: str) -> list[dict[str, str]]:
    lines = [line.strip("\r") for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return []
    headers = lines[0].split("|")
    output = []
    for line in lines[1:]:
        values = line.split("|")
        if values[0].startswith("File Creation Time") or len(values) < len(headers):
            continue
        output.append(dict(zip(headers, values)))
    return output


def _normalized_name(value: str) -> str:
    clean = re.sub(r"[^a-z0-9 ]+", " ", value.casefold())
    clean = _LEGAL_SUFFIX.sub(" ", clean)
    clean = re.sub(r"\b(?:n v|s a|p l c)\b", " ", clean)
    return " ".join(clean.split())


def _security(ticker: str, name: str, exchange: str, *, etf: bool,
              test_issue: bool, cik: str | None, source: str,
              verified_at: str) -> dict[str, Any]:
    symbol = ticker.strip().upper()
    excluded_reason = None
    if etf:
        excluded_reason = "fund"
    elif test_issue:
        excluded_reason = "test_issue"
    elif not symbol or any(char in symbol for char in ("$", "^", "/")):
        excluded_reason = "unsupported_security_symbol"
    elif _EXCLUDED_NAME.search(name):
        excluded_reason = "non_common_equity"
    issuer_id = f"CIK:{int(cik):010d}" if cik and str(cik).isdigit() else (
        "NAME:" + hashlib.sha256(_normalized_name(name).encode("utf-8")).hexdigest()[:16]
    )
    canonical = f"{issuer_id}:{exchange}:{symbol}"
    return {
        "canonical_id": canonical,
        "ticker": symbol,
        "company_name": name.strip(),
        "exchange": exchange,
        "country": "US_LISTED",
        "security_type": "etf" if etf else "equity",
        "issuer_id": issuer_id,
        "cik": str(cik) if cik else None,
        "source": source,
        "last_verified": verified_at,
        "eligibility_status": "EXCLUDED" if excluded_reason else "PENDING_MARKET_DATA",
        "eligibility_reason": excluded_reason or "soft market-data floor pending enrichment",
        "metadata": {"is_adr_possible": bool(re.search(r"\bADR\b|Depositary", name, re.I))},
    }


def refresh(cfg: Any, conn: Any, *, session=requests,
            now: datetime | None = None, force: bool = False) -> dict[str, Any]:
    current = now or _now()
    settings = (getattr(cfg, "opportunity_discovery_v3_cfg", {}) or {}).get(
        "global_universe", {}
    )
    ttl = 0 if force else float(settings.get("refresh_hours", 24))
    user_agent = f"PortfolioStrategyOS/3.1 {getattr(cfg, 'sec_contact_email', '')}".strip()
    statuses: dict[str, str] = {}
    try:
        nasdaq_text, statuses["nasdaq"] = _fetch_text(
            NASDAQ_LISTED_URL, user_agent=user_agent,
            cache_name="nasdaqlisted.txt", max_age_hours=ttl, session=session,
        )
        other_text, statuses["other"] = _fetch_text(
            OTHER_LISTED_URL, user_agent=user_agent,
            cache_name="otherlisted.txt", max_age_hours=ttl, session=session,
        )
        from services import sec_filings
        if sec_filings.contact_is_configured(getattr(cfg, "sec_contact_email", "")):
            sec_text, statuses["sec"] = _fetch_text(
                SEC_TICKERS_URL, user_agent=user_agent,
                cache_name="company_tickers.json", max_age_hours=ttl, session=session,
            )
        else:
            sec_text = "{}"
            statuses["sec"] = "NOT_CONFIGURED"
    except Exception as exc:
        existing = db.global_discovery_securities(conn, eligible_only=False, limit=10000)
        return {
            "status": "degraded" if existing else "error", "count": len(existing),
            "eligible": sum(row["eligibility_status"] != "EXCLUDED" for row in existing),
            "error": str(exc), "providers": statuses,
        }
    sec_payload = json.loads(sec_text)
    cik_by_ticker = {
        str(row.get("ticker") or "").upper(): str(row.get("cik_str") or "")
        for row in (sec_payload.values() if isinstance(sec_payload, dict) else sec_payload)
    }
    verified_at = current.isoformat(timespec="seconds")
    items: list[dict[str, Any]] = []
    for row in _rows(nasdaq_text):
        items.append(_security(
            row.get("Symbol", ""), row.get("Security Name", ""), "NASDAQ",
            etf=row.get("ETF") == "Y", test_issue=row.get("Test Issue") == "Y",
            cik=cik_by_ticker.get(row.get("Symbol", "").upper()),
            source="NASDAQ_TRADER+SEC", verified_at=verified_at,
        ))
    exchange_map = {"N": "NYSE", "A": "NYSE_AMERICAN", "P": "NYSE_ARCA",
                    "Z": "CBOE", "V": "IEX"}
    for row in _rows(other_text):
        ticker = row.get("ACT Symbol", "")
        items.append(_security(
            ticker, row.get("Security Name", ""), exchange_map.get(row.get("Exchange"),
                                                                     row.get("Exchange", "OTHER")),
            etf=row.get("ETF") == "Y", test_issue=row.get("Test Issue") == "Y",
            cik=cik_by_ticker.get(ticker.upper()), source="NASDAQ_TRADER+SEC",
            verified_at=verified_at,
        ))
    # Keep explicitly configured foreign Yahoo securities discoverable without
    # pretending they passed US listing validation.
    for ticker in sorted({
        str(value).upper() for section in getattr(cfg, "watchlist", {}).values()
        if isinstance(section, dict)
        for value in [*(section.get("stocks") or []), *(section.get("etfs") or [])]
        if "." in str(value)
    }):
        items.append(_security(
            ticker, ticker, "YAHOO_FOREIGN", etf=False, test_issue=False, cik=None,
            source="STRATEGY_FOREIGN", verified_at=verified_at,
        ))
    unique = {item["canonical_id"]: item for item in items}
    db.replace_global_discovery_universe(conn, list(unique.values()))
    eligible = sum(item["eligibility_status"] != "EXCLUDED" for item in unique.values())
    return {
        "status": "ok", "count": len(unique), "eligible": eligible,
        "excluded": len(unique) - eligible, "providers": statuses,
    }


def ingest_changed_pool(conn: Any, *, documents: Iterable[dict[str, Any]] = (),
                        as_of: datetime | None = None, lookback_hours: float = 36,
                        limit: int = 500, cfg: Any | None = None,
                        include_market_events: bool = True) -> dict[str, Any]:
    current = as_of or _now()
    current = current.astimezone(timezone.utc)
    lookback = current - timedelta(hours=max(lookback_hours, 1))
    universe = {row["ticker"] for row in db.global_discovery_securities(conn, limit=100000)}
    inserted = 0
    by_ticker: dict[str, list[str]] = {}

    def save(ticker: str, trigger: str, stamp: str, source: str,
             priority: float, metadata: dict[str, Any]) -> None:
        nonlocal inserted
        requested_symbol = ticker.upper()
        resolution = issuer_identity.resolve(conn, requested_symbol, cfg=cfg)
        symbol = str(resolution.get("resolved_symbol") or requested_symbol).upper()
        if symbol not in universe:
            return
        metadata = {
            **metadata, "requested_symbol": requested_symbol,
            "issuer_id": resolution.get("issuer_id"),
            "identity_status": resolution.get("status"),
        }
        identity = json.dumps({"issuer": resolution.get("issuer_id") or symbol,
                               "trigger": trigger, "stamp": stamp,
                               "source": source, "id": metadata.get("accession")
                               or metadata.get("fingerprint") or metadata.get("url")},
                              sort_keys=True, default=str)
        _, created = db.save_changed_ticker(conn, {
            "ticker": symbol, "trigger_type": trigger, "trigger_timestamp": stamp,
            "source": source, "priority_hint": priority, "metadata": metadata,
            "dedupe_key": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
        })
        inserted += int(created)
        by_ticker.setdefault(symbol, []).append(trigger)

    def save_document(document: dict[str, Any]) -> None:
        ticker = str(document.get("ticker") or "").upper()
        stamp = str(document.get("published_at") or document.get("filed_at")
                    or current.isoformat(timespec="seconds"))
        source = str(document.get("source") or "UNKNOWN")
        form = str(document.get("form") or "").upper()
        event_type = str(document.get("event_type") or "").upper()
        if form:
            trigger = f"FILING_{form}"
            priority = 75 if form in {"8-K", "6-K", "10-Q", "10-K", "20-F"} else 55
        else:
            trigger = f"NEWS_{event_type or 'CORPORATE'}"
            priority = 75 if str(document.get("severity") or "").lower() in {
                "high", "critical"
            } else 60
            if str(document.get("source_tier") or "").lower() in {
                    "hint", "social", "opinion"}:
                priority = min(priority, 40)
        save(ticker, trigger, stamp, source, priority, dict(document))

    for document in documents:
        save_document(document)
    if include_market_events:
        # The event inbox stores naive host-local receipt times; the changed pool uses UTC.
        def local_receipt_time(value: datetime) -> str:
            return value.astimezone().replace(tzinfo=None).isoformat(timespec="seconds")

        rows = conn.execute(
            """SELECT * FROM market_events
               WHERE created_at>=? AND created_at<=? AND ticker!=''
                 AND gate_status!='historical_context'
               ORDER BY severity='critical' DESC,id DESC LIMIT ?""",
            (local_receipt_time(lookback), local_receipt_time(current), max(int(limit), 1)),
        ).fetchall()
        for row in rows:
            event = dict(row)
            try:
                occurred = datetime.fromisoformat(
                    str(event["occurred_at"] or event["created_at"]).replace("Z", "+00:00")
                ).astimezone(timezone.utc)
            except ValueError:
                continue
            if not lookback <= occurred <= current:
                continue
            if event["event_kind"] == "sec":
                document = json.loads(event["payload_json"] or "{}")
                if document.get("form") and document.get("accession"):
                    save_document(document)
                    continue
            save(event["ticker"], str(event["event_type"] or "MARKET_EVENT").upper(),
                 occurred.isoformat(timespec="seconds"),
                 str(event["source"] or event["event_kind"]),
                 85 if event["severity"] in {"high", "critical"} else 50, event)
    since = lookback.isoformat(timespec="seconds")
    active = db.active_changed_tickers(
        conn, since=since, as_of=current.isoformat(timespec="seconds"), limit=limit
    )
    return {"inserted": inserted, "active": len(active), "tickers": sorted(by_ticker),
            "triggers": by_ticker}


def resolve_entities(text: str, securities: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Conservative company-name resolver for broad RSS items."""
    haystack = " " + re.sub(r"[^a-z0-9$.-]+", " ", str(text).casefold()) + " "
    explicit = {match.group(1).upper() for match in re.finditer(r"\$([A-Za-z][A-Za-z0-9.-]{0,9})\b", text)}
    matches: dict[str, list[str]] = {}
    rows_by_ticker: dict[str, dict[str, Any]] = {}
    for security in securities:
        ticker = str(security.get("ticker") or "").upper()
        rows_by_ticker[ticker] = security
        if ticker in explicit:
            matches.setdefault(ticker, []).append("cashtag")
            continue
        name = _normalized_name(str(security.get("company_name") or ""))
        if len(name) < 5 or name in _GENERIC_NAMES:
            continue
        if f" {name} " in haystack:
            matches.setdefault(ticker, []).append("legal_name")
    if matches:
        by_issuer: dict[str, list[str]] = {}
        for ticker in matches:
            issuer_id = str(rows_by_ticker[ticker].get("issuer_id") or ticker)
            by_issuer.setdefault(issuer_id, []).append(ticker)
        if len(by_issuer) == 1:
            issuer_id, tickers = next(iter(by_issuer.items()))
            explicit_matches = [ticker for ticker in tickers if ticker in explicit]
            preferred = explicit_matches[0] if explicit_matches else sorted(
                tickers,
                key=lambda symbol: (
                    not bool((rows_by_ticker[symbol].get("metadata") or {}).get(
                        "user_accessible")),
                    rows_by_ticker[symbol].get("eligibility_status") != "ELIGIBLE",
                    symbol,
                ),
            )[0]
            methods = sorted({method for ticker in tickers for method in matches[ticker]})
            return {
                "status": "MAPPED", "ticker": preferred, "methods": methods,
                "issuer_id": issuer_id, "matched_listings": sorted(tickers),
            }
        return {"status": "AMBIGUOUS", "tickers": sorted(matches)}
    return {"status": "UNMAPPED", "tickers": []}
