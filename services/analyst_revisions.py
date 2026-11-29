"""Analyst Revision Engine (v2.0) — tracks rating CHANGES, not just the
current snapshot. Free via yfinance's `.recommendations` DataFrame (already
a project dependency), which returns a monthly-binned strongBuy/buy/hold/
sell/strongSell distribution with `-1m`/`-2m`/`-3m` history built in — no new
data source, no paid API. Rule-based, no LLM, informational only.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

log = logging.getLogger("analyst_revisions")

_RATING_COLUMNS = ("strongBuy", "buy", "hold", "sell", "strongSell")


def _fetch_recommendations(ticker: str) -> Any:
    import yfinance as yf
    return yf.Ticker(ticker).recommendations


def _buy_share_pct(row: Any) -> float | None:
    try:
        total = sum(float(row[col]) for col in _RATING_COLUMNS)
        if total <= 0:
            return None
        return (float(row["strongBuy"]) + float(row["buy"])) / total * 100.0
    except (KeyError, TypeError, ValueError):
        return None


def fetch(ticker: str, *,
          recommendations_fetcher: Callable[[str], Any] = _fetch_recommendations
          ) -> dict[str, Any]:
    """Never raises — degrades to status='error'/'partial' with
    buy_share_delta_pct=None on any fetch/parse failure or missing period."""
    try:
        df = recommendations_fetcher(ticker)
    except Exception as exc:
        log.info("analyst_revisions: fetch failed for %s: %s", ticker, exc)
        return {"status": "error", "latest_buy_share_pct": None,
               "buy_share_delta_pct": None, "error": str(exc)}
    if df is None or getattr(df, "empty", True) or "period" not in df.columns:
        return {"status": "partial", "latest_buy_share_pct": None,
               "buy_share_delta_pct": None, "error": None}
    latest_rows = df[df["period"] == "0m"]
    prior_rows = df[df["period"] == "-3m"]
    if latest_rows.empty or prior_rows.empty:
        return {"status": "partial", "latest_buy_share_pct": None,
               "buy_share_delta_pct": None, "error": None}
    latest_share = _buy_share_pct(latest_rows.iloc[0])
    prior_share = _buy_share_pct(prior_rows.iloc[0])
    if latest_share is None or prior_share is None:
        return {"status": "partial", "latest_buy_share_pct": None,
               "buy_share_delta_pct": None, "error": None}
    return {"status": "ok", "latest_buy_share_pct": round(latest_share, 1),
           "buy_share_delta_pct": round(latest_share - prior_share, 1), "error": None}


def classify(buy_share_delta_pct: float | None, cfg=None) -> str | None:
    """None when data is missing — never fabricates momentum without a number."""
    if buy_share_delta_pct is None:
        return None
    thresholds = cfg.strategy.get("analyst_revisions", {}) if cfg is not None else {}
    upgrade_min = float(thresholds.get("upgrade_min_delta_pct", 5.0))
    downgrade_max = float(thresholds.get("downgrade_max_delta_pct", -5.0))
    if buy_share_delta_pct >= upgrade_min:
        return "Upgrade momentum"
    if buy_share_delta_pct <= downgrade_max:
        return "Downgrade momentum"
    return "Stable"
