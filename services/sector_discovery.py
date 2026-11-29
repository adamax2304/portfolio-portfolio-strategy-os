"""Bounded liquid-mover discovery inside the portfolio's target themes."""
from __future__ import annotations

import hashlib
import logging
import math
from datetime import datetime, timedelta
from typing import Any

from services import db

log = logging.getLogger("sector_discovery")


def _num(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _query(settings: dict[str, Any], industries: list[str], *, yf_module):
    EquityQuery = yf_module.EquityQuery
    industry_parts = [EquityQuery("eq", ["industry", industry]) for industry in industries]
    industry_query = industry_parts[0] if len(industry_parts) == 1 else EquityQuery(
        "or", industry_parts
    )
    return EquityQuery("and", [
        EquityQuery("eq", ["region", "us"]),
        EquityQuery("is-in", ["exchange", *settings.get(
            "exchanges", ["NMS", "NYQ", "ASE", "NGM", "NCM"]
        )]),
        EquityQuery("gte", ["intradayprice", float(settings.get("min_price_usd", 3))]),
        EquityQuery("gte", ["intradaymarketcap", float(
            settings.get("min_market_cap_usd", 300_000_000)
        )]),
        EquityQuery("gte", ["avgdailyvol3m", float(
            settings.get("min_avg_volume_3m", 300_000)
        )]),
        industry_query,
    ])


def _passes_keyword_filter(sector: str, quote: dict[str, Any], settings: dict[str, Any]) -> bool:
    keywords = [str(value).lower() for value in
                settings.get("name_keyword_filters", {}).get(sector, [])]
    if not keywords:
        return True
    text = " ".join(str(quote.get(key) or "") for key in
                    ("shortName", "longName", "displayName", "symbol")).lower()
    return any(keyword in text for keyword in keywords)


def _candidate(sector: str, quote: dict[str, Any], settings: dict[str, Any],
               now: datetime) -> dict[str, Any] | None:
    ticker = str(quote.get("symbol") or "").upper().strip()
    if not ticker or any(char in ticker for char in ("/", "^", "=")):
        return None
    price = _num(quote.get("regularMarketPrice"))
    change = _num(quote.get("regularMarketChangePercent"))
    day_volume = _num(quote.get("regularMarketVolume"))
    avg_volume = _num(quote.get("averageDailyVolume3Month"))
    market_cap = _num(quote.get("marketCap"))
    reasons: list[str] = []
    eligible = True
    checks = (
        (price is not None and price >= float(settings.get("min_price_usd", 3)), "price"),
        (market_cap is not None and market_cap >= float(
            settings.get("min_market_cap_usd", 300_000_000)), "market_cap"),
        (avg_volume is not None and avg_volume >= float(
            settings.get("min_avg_volume_3m", 300_000)), "avg_volume"),
        (day_volume is not None and day_volume >= float(
            settings.get("min_day_volume", 100_000)), "day_volume"),
        (change is not None and abs(change) >= float(
            settings.get("min_abs_change_pct", 2.0)), "price_move"),
        (_passes_keyword_filter(sector, quote, settings), "theme_keyword"),
    )
    for passed, label in checks:
        if not passed:
            eligible = False
            reasons.append(f"{label}_gate")
    volume_ratio = day_volume / avg_volume if day_volume and avg_volume else 0.0
    score = ((abs(change) if change is not None else 0.0) * 10.0
             + min(volume_ratio, 5.0) * 10.0
             + min(math.log10(max(market_cap or 1, 1)) - 8.0, 4.0) * 2.0)
    fingerprint = hashlib.sha256(
        f"{now.date()}|{sector}|{ticker}".encode("utf-8")
    ).hexdigest()
    return {
        "observed_at": now.isoformat(timespec="seconds"), "ticker": ticker,
        "sector": sector, "source": "yfinance_equity_screener", "price": price,
        "change_pct": change, "day_volume": day_volume, "avg_volume_3m": avg_volume,
        "market_cap": market_cap, "volume_ratio": round(volume_ratio, 3),
        "discovery_score": round(score, 3), "eligible": eligible,
        "reason": "eligible liquid sector mover" if eligible else ", ".join(reasons),
        "payload": {key: quote.get(key) for key in (
            "symbol", "shortName", "exchange", "quoteType", "regularMarketPrice",
            "regularMarketChangePercent", "regularMarketVolume",
            "averageDailyVolume3Month", "marketCap")},
        "fingerprint": fingerprint,
    }


def scan(cfg, *, now: datetime | None = None, yf_module=None) -> dict[str, Any]:
    settings = cfg.sector_discovery_cfg
    if not settings.get("enabled", True):
        return {"status": "disabled", "candidates": [], "errors": []}
    if yf_module is None:
        import yfinance as yf_module
    now = now or datetime.now()
    size = max(int(settings.get("screen_size_per_direction", 10)), 1)
    max_sector = max(int(settings.get("max_per_sector", 5)), 1)
    candidates: list[dict[str, Any]] = []
    errors: list[str] = []
    for sector, industries in settings.get("industry_profiles", {}).items():
        try:
            query = _query(settings, list(industries), yf_module=yf_module)
            quotes: dict[str, dict[str, Any]] = {}
            for ascending in (False, True):
                response = yf_module.screen(
                    query, size=size, sortField="percentchange", sortAsc=ascending
                )
                for quote in response.get("quotes", []):
                    symbol = str(quote.get("symbol") or "").upper()
                    if symbol:
                        quotes[symbol] = quote
            rows = [row for quote in quotes.values()
                    if (row := _candidate(sector, quote, settings, now)) is not None]
            eligible_rows = [item for item in rows if item["eligible"]]
            eligible_rows.sort(key=lambda item: -float(item["discovery_score"]))
            candidates.extend(eligible_rows[:max_sector])
        except Exception as exc:
            errors.append(f"{sector}: {exc}")
            log.info("sector discovery failed for %s: %s", sector, exc)
    deduped: dict[str, dict[str, Any]] = {}
    for item in sorted(candidates, key=lambda value: -float(value["discovery_score"])):
        deduped.setdefault(item["ticker"], item)
    maximum = max(int(settings.get("max_total_candidates", 30)), 1)
    selected = list(deduped.values())[:maximum]
    return {"status": "ok" if selected else ("error" if errors else "empty"),
            "candidates": selected, "errors": errors}


def refresh(cfg, conn, *, force: bool = False, now: datetime | None = None,
            yf_module=None) -> dict[str, Any]:
    settings = cfg.sector_discovery_cfg
    if not settings.get("enabled", True):
        return {"status": "disabled", "candidates": [], "inserted": 0}
    now = now or datetime.now()
    last = db.get_setting(conn, "sector_discovery_checked_at")
    if last and not force:
        try:
            if now - datetime.fromisoformat(last) < timedelta(
                    hours=float(settings.get("refresh_hours", 6))):
                rows = load_recent(cfg, conn)
                return {"status": "cached", "candidates": rows, "inserted": 0}
        except ValueError:
            pass
    result = scan(cfg, now=now, yf_module=yf_module)
    inserted = 0
    for item in result["candidates"]:
        inserted += int(db.save_discovered_ticker(conn, item)[1])
        if item["eligible"]:
            cfg.register_dynamic_sector(item["ticker"], item["sector"])
    if result["status"] != "error":
        db.set_setting(conn, "sector_discovery_checked_at", now.isoformat(timespec="seconds"))
    db.upsert_source_health(
        conn, source="sector_discovery", status=result["status"],
        data_as_of=now.isoformat(timespec="seconds"), age_minutes=0,
        error="; ".join(result["errors"])[:500] or None,
        metadata={"candidates": len(result["candidates"]), "inserted": inserted},
    )
    return {**result, "inserted": inserted}


def load_recent(cfg, conn, *, now: datetime | None = None) -> list[dict[str, Any]]:
    """Load fresh discovery rows, with a bounded outage-only stale fallback.

    A discovery record contributes only a ticker and its theme. Prices, news,
    calendar risk and all signal gates are fetched again in the current run, so
    retaining this small universe during a screener outage cannot turn an old
    mover into an unchecked trade.
    """
    hours = float(cfg.sector_discovery_cfg.get("retention_hours", 36))
    rows = [dict(row) for row in db.recent_discovered_tickers(conn, hours=hours, now=now)]
    if not rows:
        health = conn.execute(
            "SELECT status FROM source_health WHERE source='sector_discovery'"
        ).fetchone()
        if health is not None and str(health["status"]).lower() == "error":
            fallback_hours = max(float(cfg.sector_discovery_cfg.get(
                "stale_retention_hours_on_error", 72
            )), hours)
            rows = [dict(row) for row in db.recent_discovered_tickers(
                conn, hours=fallback_hours, now=now
            )]
            if rows:
                log.warning("using %d cached discovery ticker(s) during screener outage", len(rows))
    cfg.dynamic_sectors.clear()
    for row in rows:
        cfg.register_dynamic_sector(row["ticker"], row["sector"])
    return rows
