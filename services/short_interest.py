"""Short Interest Intelligence (v2.0) — free via yfinance's `.info` dict
(sharesShort/shortRatio/shortPercentOfFloat), a library this project already
depends on. Deliberately not folded into PriceProvider/Quote: `.info` is a
large, separate yfinance call unrelated to the price/technicals pipeline —
fetched only for the handful of candidates that reach _make_speculative_signal,
not for the whole quote universe. Rule-based, no LLM, informational only.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

log = logging.getLogger("short_interest")


def _fetch_info(ticker: str) -> dict[str, Any]:
    import yfinance as yf
    return yf.Ticker(ticker).info


def fetch(ticker: str, *, info_fetcher: Callable[[str], dict[str, Any]] = _fetch_info
         ) -> dict[str, Any]:
    """Never raises — any fetch/parse failure degrades to status='error'/
    'partial' with short_percent_of_float=None, matching this project's
    established graceful-degradation shape (market_regime, relative_strength)."""
    try:
        info = info_fetcher(ticker) or {}
    except Exception as exc:
        log.info("short_interest: fetch failed for %s: %s", ticker, exc)
        return {"status": "error", "short_percent_of_float": None,
               "short_ratio": None, "error": str(exc)}
    short_pct = info.get("shortPercentOfFloat")
    short_ratio = info.get("shortRatio")
    if short_pct is None:
        return {"status": "partial", "short_percent_of_float": None,
               "short_ratio": short_ratio, "error": None}
    # yfinance reports this as a fraction (0.096 == 9.6% of float short).
    return {"status": "ok", "short_percent_of_float": round(float(short_pct) * 100.0, 2),
           "short_ratio": short_ratio, "error": None}


def classify(short_percent_of_float: float | None, cfg=None) -> str | None:
    """None when data is missing — never fabricates a tier without a number."""
    if short_percent_of_float is None:
        return None
    thresholds = cfg.strategy.get("short_interest", {}) if cfg is not None else {}
    elevated_min = float(thresholds.get("elevated_pct", 10.0))
    high_min = float(thresholds.get("high_pct", 20.0))
    if short_percent_of_float >= high_min:
        return "High"
    if short_percent_of_float >= elevated_min:
        return "Elevated"
    return "Low"
