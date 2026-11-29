"""Strict point-in-time Opportunity replay with no current-state fallback."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from services import (business_change, company_ir, db, expectation_change, global_market_risk,
                      opportunity_research, technicals)
from services.prices import Quote


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def historical_quote(provider: Any, ticker: str, *, as_of: datetime) -> Quote:
    frame = provider.get_ohlc_history(ticker, use_cache=True)
    if frame is None or frame.empty:
        return Quote(ticker=ticker.upper(), ok=False, source="historical_ohlcv")
    cutoff = pd.Timestamp(_utc(as_of))
    index = pd.to_datetime(frame.index, utc=True)
    mask = index <= cutoff
    bounded = frame.loc[mask].copy()
    bounded.index = index[mask]
    if bounded.empty:
        return Quote(ticker=ticker.upper(), ok=False, source="historical_ohlcv")
    close = bounded["close"].dropna().astype(float)
    indicators = technicals.compute_all(close)
    atr = None
    if len(bounded) >= 15:
        atr = technicals.atr(
            bounded["high"].astype(float), bounded["low"].astype(float), close
        )
    volume = bounded.get("volume")
    avg_volume = technicals.avg_volume(volume.astype(float)) if volume is not None else None
    volume_ratio = technicals.volume_ratio(volume.astype(float)) if volume is not None else None
    market_as_of = bounded.index[-1].isoformat()
    return Quote(
        ticker=ticker.upper(), ok=indicators["price"] is not None,
        source="historical_ohlcv", as_of=_utc(as_of).isoformat(timespec="seconds"),
        market_as_of=market_as_of, source_checked_at=market_as_of,
        data_age_minutes=0.0, atr=atr,
        volume=float(volume.iloc[-1]) if volume is not None and len(volume) else None,
        avg_volume_20d=avg_volume, volume_ratio=volume_ratio,
        avg_dollar_volume=(round(avg_volume * indicators["price"], 2)
                           if avg_volume and indicators["price"] else None),
        **indicators,
    )


def replay(cfg: Any, conn: Any, provider: Any, ticker: str, *,
           as_of: datetime) -> dict[str, Any]:
    """Rebuild only from records and bars whose timestamps do not exceed as_of."""
    current = _utc(as_of)
    symbol = ticker.upper()
    quote = historical_quote(provider, symbol, as_of=current)
    official = company_ir.refresh_triggered(
        cfg, conn, [symbol], as_of=current, persist=False, include_sec=True,
    )
    business = business_change.scan_universe(
        cfg, conn, [symbol], {symbol: quote},
        documents=list(official.get("documents") or []), now=current, persist=False
    ).get(symbol) or {}
    expectation = expectation_change.scan_universe(
        cfg, conn, [symbol], {symbol: quote}, business_by_ticker={symbol: business},
        now=current, persist=False, use_live_providers=False,
    ).get(symbol) or {}
    business = business_change.rescore_with_expectations(
        cfg, conn, {symbol: business}, {symbol: expectation}, {symbol: quote},
        now=current, persist=False,
    ).get(symbol) or business
    stamp = current.isoformat(timespec="seconds")
    risk = global_market_risk.latest_policy(conn, cfg, as_of=stamp)
    universe = db.global_discovery_security(conn, symbol, as_of=stamp)
    if universe is None and any(
            str(row.get("source") or "").upper().startswith("SEC")
            for row in official.get("documents") or []):
        universe = {
            "ticker": symbol, "company_name": symbol,
            "eligibility_status": "EVENT_FEED_ELIGIBLE",
            "source": "SEC historical filing feed",
            "eligibility_reason": "first-party filing existed at replay timestamp",
        }
    valuation = {
        "valuation_status": "UNAVAILABLE", "valuation_source": None,
        "valuation_timestamp": stamp,
        "valuation_reason": "no point-in-time valuation snapshot available",
        "metrics": {}, "normalization": {"status": "NOT_REQUIRED"},
    }
    bundle = opportunity_research.assemble_bundle(
        cfg, conn, symbol, quote=quote, business_state=business,
        expectation_state=expectation, valuation=valuation, state=None,
        as_of=current, universe_row=universe, global_risk_snapshot=risk,
    )
    bundle["replay_integrity"] = {
        "as_of": stamp, "future_records_allowed": False,
        "official_documents_as_of": len(official.get("documents") or []),
        "official_provider_status": official.get("status"),
        "portfolio_state": "DATA_GAP_NO_POINT_IN_TIME_SNAPSHOT",
        "valuation_state": "DATA_GAP_NO_POINT_IN_TIME_SNAPSHOT",
    }
    return bundle
