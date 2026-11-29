"""Read-only crypto market data and deterministic Armed Watch checks.

Binance is used only as the liquid external analysis venue. MEXC is queried
only to make sure the manually executable spot pair is close enough and has a
reasonable spread. This module never submits an order or uses an LLM.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from statistics import mean
from typing import Any

import requests

from services import db

log = logging.getLogger("crypto_market")

BINANCE_BASE_URL = "https://api.binance.com/api/v3"
MEXC_BASE_URL = "https://api.mexc.com/api/v3"
TICKER_PREFIX = "CRYPTO:"


def config(cfg) -> dict[str, Any]:
    value = getattr(cfg, "crypto_armed_watch_cfg", None)
    if isinstance(value, dict):
        return value
    strategy = getattr(cfg, "strategy", {}) or {}
    value = strategy.get("crypto_armed_watch", {})
    return value if isinstance(value, dict) else {}


def is_crypto_ticker(cfg, ticker: str) -> bool:
    symbol = str(ticker).upper().removeprefix(TICKER_PREFIX)
    return (str(ticker).upper().startswith(TICKER_PREFIX)
            and isinstance(config(cfg).get("plans", {}).get(symbol), dict))


def symbol_for_ticker(ticker: str) -> str:
    return str(ticker).upper().removeprefix(TICKER_PREFIX)


def _get(session, url: str, *, params: dict[str, Any]) -> Any:
    response = session.get(url, params=params, timeout=15)
    response.raise_for_status()
    return response.json()


def _closed_candles(session, symbol: str, interval: str, *, limit: int,
                    now_ms: int) -> list[dict[str, float]]:
    rows = _get(session, f"{BINANCE_BASE_URL}/klines", params={
        "symbol": symbol, "interval": interval, "limit": limit,
    })
    candles = [
        {
            "open": float(row[1]), "high": float(row[2]), "low": float(row[3]),
            "close": float(row[4]), "volume": float(row[5]),
            "close_time_ms": int(row[6]),
        }
        for row in rows
        if int(row[6]) < now_ms
    ]
    return candles


def _relative_volume(candles: list[dict[str, float]], lookback: int = 20) -> float | None:
    if len(candles) < lookback + 1:
        return None
    baseline = [row["volume"] for row in candles[-lookback - 1:-1]]
    if not baseline or mean(baseline) <= 0:
        return None
    return round(candles[-1]["volume"] / mean(baseline), 3)


def fetch_snapshot(symbol: str, *, session=requests,
                   now: datetime | None = None) -> dict[str, Any]:
    """Fetch fresh external spot data plus closed 5m/15m candles."""
    now = now or datetime.now(timezone.utc)
    now_utc = now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)
    now_ms = int(now_utc.timestamp() * 1000)
    symbol = str(symbol).upper()
    try:
        ticker = _get(session, f"{BINANCE_BASE_URL}/ticker/24hr", params={"symbol": symbol})
        price = float(ticker["lastPrice"])
        close_time_ms = int(ticker.get("closeTime") or now_ms)
        age_seconds = max((now_ms - close_time_ms) / 1000.0, 0.0)
        candles_5m = _closed_candles(session, symbol, "5m", limit=30, now_ms=now_ms)
        candles_15m = _closed_candles(session, symbol, "15m", limit=30, now_ms=now_ms)
    except Exception as exc:
        log.info("crypto market data unavailable for %s: %s", symbol, exc)
        return {"ok": False, "symbol": symbol, "error": str(exc)}

    return {
        "ok": True,
        "symbol": symbol,
        "price": price,
        "timestamp_ms": close_time_ms,
        "age_seconds": round(age_seconds, 3),
        "fresh": age_seconds <= 90,
        "volume_ratio_5m": _relative_volume(candles_5m),
        "volume_ratio_15m": _relative_volume(candles_15m),
        "candles_5m": candles_5m,
        "candles_15m": candles_15m,
    }


def execution_quality(symbol: str, reference_price: float, *, session=requests) -> dict[str, Any]:
    """MEXC spot execution guard. It verifies a venue, never trades there."""
    try:
        book = _get(session, f"{MEXC_BASE_URL}/ticker/bookTicker", params={"symbol": symbol})
        bid = float(book["bidPrice"])
        ask = float(book["askPrice"])
        if bid <= 0 or ask <= 0 or ask < bid or reference_price <= 0:
            raise ValueError("invalid MEXC book")
        mid = (bid + ask) / 2.0
        return {
            "ok": True,
            "symbol": symbol,
            "bid": bid,
            "ask": ask,
            "spread_pct": round((ask - bid) / mid * 100.0, 4),
            "basis_pct": round((mid - reference_price) / reference_price * 100.0, 4),
        }
    except Exception as exc:
        log.info("MEXC execution check unavailable for %s: %s", symbol, exc)
        return {"ok": False, "symbol": symbol, "error": str(exc)}


def _closed_above(candles: list[dict[str, float]], level: float, *, count: int) -> bool:
    return len(candles) >= count and all(row["close"] > level for row in candles[-count:])


def _support_held(candles: list[dict[str, float]], support: float, reclaim: float) -> bool:
    return (len(candles) >= 3
            and min(row["low"] for row in candles[-3:]) >= support
            and candles[-1]["close"] >= reclaim)


def evaluate_plan(plan: dict[str, Any], snapshot: dict[str, Any],
                  execution: dict[str, Any]) -> str | None:
    """Return an activation reason only when every deterministic gate passes."""
    if not snapshot.get("ok") or not snapshot.get("fresh") or not execution.get("ok"):
        return None
    max_basis = float(plan.get("max_execution_basis_pct", 0.25))
    max_spread = float(plan.get("max_execution_spread_pct", 0.15))
    if abs(float(execution.get("basis_pct") or 0.0)) > max_basis:
        return None
    if float(execution.get("spread_pct") or 999.0) > max_spread:
        return None

    entry = plan.get("entry", {}) or {}
    setup_kind = str(entry.get("kind") or "").lower()
    price = float(snapshot["price"])
    if setup_kind == "pullback_reclaim":
        zone_low = float(entry["zone_low"])
        zone_high = float(entry["zone_high"])
        support = float(entry["support_level"])
        reclaim = float(entry["reclaim_level"])
        min_rvol = float(entry.get("min_5m_volume_ratio", 0.8))
        rvol = snapshot.get("volume_ratio_5m")
        if (zone_low <= price <= zone_high
                and rvol is not None and float(rvol) >= min_rvol
                and _support_held(snapshot.get("candles_5m", []), support, reclaim)):
            return f"5m pullback held {support:g} and reclaimed {reclaim:g} with {float(rvol):.2f}x volume"
        return None
    if setup_kind == "breakout":
        level = float(entry["confirmation_level"])
        min_rvol = float(entry.get("min_15m_volume_ratio", 1.25))
        max_extension = float(entry.get("max_extension_pct", 1.0))
        rvol = snapshot.get("volume_ratio_15m")
        if (price > level and price <= level * (1.0 + max_extension / 100.0)
                and rvol is not None and float(rvol) >= min_rvol
                and _closed_above(snapshot.get("candles_15m", []), level, count=1)):
            return f"15m breakout above {level:g} with {float(rvol):.2f}x volume"
    return None


def check_watch(cfg, row: Any, *, session=requests,
                now: datetime | None = None) -> dict[str, Any]:
    """Evaluate a persisted crypto Armed Watch without changing any state."""
    symbol = symbol_for_ticker(row["ticker"])
    settings = config(cfg)
    plan = (settings.get("plans", {}) or {}).get(symbol)
    if not isinstance(plan, dict) or not plan.get("enabled", False):
        return {"ok": False, "error": "crypto plan is disabled or missing"}
    effective_plan = {
        "max_execution_basis_pct": settings.get("max_execution_basis_pct", 0.25),
        "max_execution_spread_pct": settings.get("max_execution_spread_pct", 0.15),
        **plan,
    }
    snapshot = fetch_snapshot(symbol, session=session, now=now)
    if not snapshot.get("ok"):
        return {"ok": False, "error": snapshot.get("error"), "snapshot": snapshot}
    execution = execution_quality(symbol, float(snapshot["price"]), session=session)
    reason = evaluate_plan(effective_plan, snapshot, execution)
    return {
        "ok": True,
        "price": float(snapshot["price"]),
        "reason": reason,
        "snapshot": snapshot,
        "execution": execution,
    }


def seed_armed_watches(cfg, conn, *, created_at: datetime | None = None) -> list[dict[str, Any]]:
    """Persist configured manual crypto plans as durable, deduplicated watches."""
    settings = config(cfg)
    if not settings.get("enabled", False):
        return []
    created_at = created_at or datetime.now(timezone.utc)
    created: list[dict[str, Any]] = []
    for symbol, plan in (settings.get("plans", {}) or {}).items():
        if not isinstance(plan, dict) or not plan.get("enabled", False):
            continue
        symbol = str(symbol).upper()
        entry = plan.get("entry", {}) or {}
        setup_kind = str(entry.get("kind") or "").lower()
        if setup_kind == "pullback_reclaim":
            preferred = float(entry["zone_low"])
            confirmation = float(entry["reclaim_level"])
        elif setup_kind == "breakout":
            preferred = None
            confirmation = float(entry["confirmation_level"])
        else:
            continue
        expiry_hours = max(int(plan.get("expiry_hours", 24)), 1)
        item = {
            "ticker": f"{TICKER_PREFIX}{symbol}",
            "mode": "speculative",
            "setup_type": str(plan.get("setup_type") or "crypto setup"),
            "created_at": created_at.isoformat(timespec="seconds"),
            "expires_at": (created_at + timedelta(hours=expiry_hours)).isoformat(
                timespec="seconds"
            ),
            "conditions": {
                "crypto": {"symbol": symbol, "entry": entry},
                "data": {"require_fresh": True, "analysis_venue": "binance",
                         "execution_venue": "mexc_spot"},
            },
            "preferred_entry": preferred,
            "confirmation_entry": confirmation,
            "stop_level": float(plan["stop_level"]),
            "targets": [float(value) for value in plan.get("targets", [])],
            "source_signal_id": None,
        }
        watch_id, is_new = db.upsert_armed_watch(conn, item)
        created.append({"watch_id": watch_id, "symbol": symbol, "created": is_new})
    return created


def render_activation(row: Any, result: dict[str, Any]) -> str:
    execution = result.get("execution") or {}
    targets = ", ".join(
        f"{float(value):g}" for value in json.loads(row["targets_json"] or "[]")
    ) or "not set"
    return (
        "⚡ CRYPTO ARMED WATCH ACTIVATED\n\n"
        f"Pair: {symbol_for_ticker(row['ticker'])}\n"
        "Mode: SPECULATIVE\n"
        f"Condition: {result['reason']}\n"
        f"Binance reference: {result['price']:g}\n"
        f"MEXC bid/ask: {execution.get('bid', 0):g} / {execution.get('ask', 0):g}\n"
        f"MEXC spread: {execution.get('spread_pct', 0):.3f}% | basis: {execution.get('basis_pct', 0):+.3f}%\n\n"
        f"Stop: {float(row['stop_level']):g}\n"
        f"Targets: {targets}\n\n"
        "Action: MANUAL LONG REVIEW\n"
        "Automatic trade: NO"
    )
