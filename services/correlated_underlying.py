"""Generic correlated-underlying context for Technical Spec.

The context is a downgrade-only risk input.  It is inferred from business
description/industry rather than a ticker list, and never creates a trade by
itself.  A miner can therefore still short on clear equity-specific weakness,
but a strong Bitcoin move is visible counter-evidence instead of being ignored.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from services import crypto_market, prices


_RULES = (
    {
        "kind": "DIGITAL_ASSET_MINER", "proxy": "BTCUSDT", "source": "crypto_market",
        "terms": ("bitcoin mining", "bitcoin miner", "digital asset mining", "cryptocurrency mining"),
    },
    {
        "kind": "OIL_PRODUCER", "proxy": "CL=F", "source": "listed_market",
        "terms": ("oil and gas exploration", "oil producer", "petroleum exploration"),
    },
    {
        "kind": "GOLD_MINER", "proxy": "GC=F", "source": "listed_market",
        "terms": ("gold mining", "gold miner", "precious metals mining"),
    },
)


def resolve(*, industry: Any = None, description: Any = None) -> dict[str, Any]:
    text = " ".join(str(value or "") for value in (industry, description)).casefold()
    for rule in _RULES:
        matched = [term for term in rule["terms"] if term in text]
        if matched:
            return {
                "status": "MAPPED", "kind": rule["kind"], "proxy": rule["proxy"],
                "source": rule["source"], "matched_terms": matched,
            }
    return {"status": "NOT_APPLICABLE", "kind": None, "proxy": None,
            "source": None, "matched_terms": []}


def _crypto_direction(snapshot: dict[str, Any]) -> dict[str, Any]:
    def movement(rows: list[dict[str, Any]]) -> float | None:
        if len(rows) < 2 or not rows[0].get("close"):
            return None
        return round((float(rows[-1]["close"]) / float(rows[0]["close"]) - 1.0) * 100.0, 3)
    move_5m = movement(list(snapshot.get("candles_5m") or []))
    move_15m = movement(list(snapshot.get("candles_15m") or []))
    values = [value for value in (move_5m, move_15m) if value is not None]
    direction = "MIXED"
    if values and all(value > 0 for value in values):
        direction = "BULLISH"
    elif values and all(value < 0 for value in values):
        direction = "BEARISH"
    return {
        "status": "AVAILABLE" if values else "UNAVAILABLE", "direction": direction,
        "return_5m_window_pct": move_5m, "return_15m_window_pct": move_15m,
        "price": snapshot.get("price"), "timestamp_ms": snapshot.get("timestamp_ms"),
        "fresh": bool(snapshot.get("fresh")),
        "volume_ratio_5m": snapshot.get("volume_ratio_5m"),
        "volume_ratio_15m": snapshot.get("volume_ratio_15m"),
    }


def assess(cfg: Any, *, industry: Any = None, description: Any = None,
           now: datetime | None = None) -> dict[str, Any]:
    """Return a bounded, fresh context or an explicit unavailable state."""
    mapping = resolve(industry=industry, description=description)
    if mapping["status"] != "MAPPED":
        return mapping
    if mapping["source"] == "crypto_market":
        snapshot = crypto_market.fetch_snapshot(mapping["proxy"], now=now or datetime.now(timezone.utc))
        if not snapshot.get("ok"):
            return {**mapping, "status": "UNAVAILABLE", "reason": snapshot.get("error")}
        return {**mapping, **_crypto_direction(snapshot)}
    try:
        provider = prices.PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        quote = provider.get_quote(str(mapping["proxy"]), include_metadata=False)
        direction = "BULLISH" if float(quote.return_20d_pct or 0.0) > 0 else "BEARISH"
        return {
            **mapping, "status": "AVAILABLE", "direction": direction,
            "return_20d_pct": quote.return_20d_pct, "price": quote.price,
            "timestamp": quote.market_as_of, "fresh": bool(quote.ok),
        }
    except Exception as exc:
        return {**mapping, "status": "UNAVAILABLE", "reason": str(exc)}


def conflicts(direction: str, context: dict[str, Any] | None) -> bool:
    value = context or {}
    if str(value.get("status") or "").upper() != "AVAILABLE":
        return False
    trend = str(value.get("direction") or "").upper()
    return (str(direction).lower() == "short" and trend == "BULLISH") or (
        str(direction).lower() == "long" and trend == "BEARISH"
    )
