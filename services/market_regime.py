"""Market regime detection (user-set enhancement) — a fast, rule-based,
zero-cost classifier: no LLM call, no new external dependency, no budget.
VIX level + QQQ trend feed a Bull/Bear/Range/High-volatility label plus a
short "preferred strategy" hint into every agent that already reads the
digest's `report` dict (services/digest.py::build_digest wires this in as
`report["market_regime"]` — every consumer of `report` gets it for free).

Deliberately NOT an agent: same philosophy as macro_kill_switch/
valuation_gate — a rule-based read computed once per run, not something an
LLM call decides, and never a hard gate on its own (callers treat a missing
regime read as "no opinion", not as blocking).
"""
from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("market_regime")

VIX_TICKER = "^VIX"
TREND_TICKER = "QQQ"

_PREFERRED_STRATEGY = {
    ("bull", "low"): "Buy dips / breakouts — favorable conditions",
    ("bull", "medium"): "Buy dips selectively — stay disciplined on entries",
    ("bull", "high"): "Reduce size — bullish trend but volatility elevated",
    ("bear", "low"): "Avoid new longs — trend is down despite a calm tape",
    ("bear", "medium"): "Avoid longs / wait for confirmation",
    ("bear", "high"): "Avoid longs — high risk, capital preservation mode",
    ("range", "low"): "Range-bound — be selective, fade extremes",
    ("range", "medium"): "Range-bound — be selective",
    ("range", "high"): "Range-bound but volatile — reduce size, be selective",
}


def _vix_level(price: float | None, thresholds: dict[str, Any]) -> str | None:
    if price is None:
        return None
    low = float(thresholds.get("vix_low", 15))
    high = float(thresholds.get("vix_high", 25))
    if price < low:
        return "low"
    if price > high:
        return "high"
    return "medium"


def _trend(quote: Any) -> str | None:
    price = getattr(quote, "price", None)
    ma50 = getattr(quote, "ma50", None)
    ma200 = getattr(quote, "ma200", None)
    if price is None or ma50 is None or ma200 is None:
        return None
    if price > ma50 > ma200:
        return "bull"
    if price < ma50 < ma200:
        return "bear"
    return "range"


def detect(cfg, provider) -> dict[str, Any]:
    """Never raises — any fetch failure degrades to status='error'/'partial'
    with regime=None, matching this project's established graceful-
    degradation philosophy (macro/news/whale scans all fail open the same
    way) rather than blocking the routine run that called it."""
    thresholds = cfg.strategy.get("market_regime", {})
    try:
        vix_quote = provider.get_quote(VIX_TICKER, include_metadata=False)
        trend_quote = provider.get_quote(TREND_TICKER, include_metadata=False)
    except Exception as exc:
        log.info("market_regime: fetch failed: %s", exc)
        return {"status": "error", "regime": None, "vix_level": None, "trend": None,
               "preferred_strategy": None, "vix_price": None, "error": str(exc)}

    vix_price = getattr(vix_quote, "price", None) if getattr(vix_quote, "ok", False) else None
    vix_level = _vix_level(vix_price, thresholds)
    trend = _trend(trend_quote) if getattr(trend_quote, "ok", False) else None

    if vix_level is None or trend is None:
        return {"status": "partial", "regime": None, "vix_level": vix_level,
               "trend": trend, "preferred_strategy": None,
               "vix_price": vix_price, "error": None}

    regime = "high_volatility" if vix_level == "high" else trend
    preferred = _PREFERRED_STRATEGY.get(
        (trend, vix_level), "No strong bias — use standard rules"
    )
    return {"status": "ok", "regime": regime, "vix_level": vix_level, "trend": trend,
           "preferred_strategy": preferred, "vix_price": vix_price, "error": None}
