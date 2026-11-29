"""Multi-Timeframe Technical Engine (Module 16.2) — Daily/Weekly/Monthly
trend alignment from the SAME OHLC history prices.get_ohlc_history() already
fetches (pandas .resample(), no new data source, no new network call).

4H/1H/15m/5m are deliberately NOT implemented here: this project has no
reliable free source for those (yfinance intraday is short-lookback/gappy,
see services/intraday_data.py's own docstring) — a hard blocker flagged to
the user, not silently skipped. Revisit if/when a live intraday feed is
wired in.

"Trend" per timeframe is EMA(short) vs EMA(long) vs price, same style as
setup_classifier's breakout definition (price > ma20 > ma50). Window
lengths are scaled per timeframe to what a realistic ~2y daily history can
actually support once resampled — stated explicitly here, not presented as
the one true definition:
    Daily:   EMA20  / EMA50
    Weekly:  EMA10  / EMA20
    Monthly: EMA6   / EMA12
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from services import technicals

_WINDOWS = {
    "daily": (20, 50),
    "weekly": (10, 20),
    "monthly": (6, 12),
}

# How long a timeframe's latest bar stays "FRESH"/"DELAYED" before reading
# STALE — deliberately separate from live_quote.classify_freshness's
# thresholds (60s/900s), which are calibrated for a real-time quote, not a
# daily/weekly/monthly candle where "yesterday's close" is completely
# normal. Roughly one bar's natural cadence plus slack for a weekend/
# holiday, stated explicitly here rather than silently reusing the wrong
# thresholds.
_FRESHNESS_SECONDS = {
    "daily": (129_600, 302_400),      # <=1.5d FRESH, <=3.5d DELAYED
    "weekly": (777_600, 1_555_200),   # <=9d FRESH, <=18d DELAYED
    "monthly": (3_456_000, 5_875_200),  # <=40d FRESH, <=68d DELAYED
}


def _resample(ohlc: pd.DataFrame, rule: str) -> pd.DataFrame:
    return ohlc.resample(rule).agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna(subset=["close"])


def _classify_freshness(timeframe: str, age_seconds: float | None) -> str:
    if age_seconds is None:
        return "UNAVAILABLE"
    fresh_max, delayed_max = _FRESHNESS_SECONDS[timeframe]
    if age_seconds <= fresh_max:
        return "FRESH"
    if age_seconds <= delayed_max:
        return "DELAYED"
    return "STALE"


def _frame_detail(timeframe: str, frame: pd.DataFrame, *, now=None) -> dict[str, Any]:
    """candle_count/last_candle_timestamp/latest_ohlcv/freshness for one
    already-fetched/resampled frame — pure metadata capture over data the
    caller already has in memory, no new fetch, no recomputation."""
    if frame.empty:
        return {"source": "yfinance (resampled from daily history)",
               "availability": "UNAVAILABLE", "candle_count": 0,
               "last_candle_timestamp": None, "latest_ohlcv": "UNAVAILABLE",
               "freshness": "UNAVAILABLE"}
    last = frame.iloc[-1]
    last_ts = frame.index[-1]
    if now is None:
        now = pd.Timestamp.now(tz=last_ts.tz)
    try:
        age_seconds = (now - last_ts).total_seconds()
    except TypeError:
        age_seconds = None
    return {
        "source": "yfinance (resampled from daily history)",
        "availability": "available",
        "candle_count": int(len(frame)),
        "last_candle_timestamp": last_ts.isoformat(),
        "latest_ohlcv": {
            "open": round(float(last["open"]), 4), "high": round(float(last["high"]), 4),
            "low": round(float(last["low"]), 4), "close": round(float(last["close"]), 4),
            "volume": float(last["volume"]) if "volume" in frame.columns else None,
        },
        "freshness": _classify_freshness(timeframe, age_seconds),
    }


def trend_for(close: pd.Series, short_window: int, long_window: int) -> dict | None:
    ema_short = technicals.ema(close, short_window)
    ema_long = technicals.ema(close, long_window)
    if ema_short is None or ema_long is None:
        return None
    price = float(close.iloc[-1])
    if price > ema_short > ema_long:
        direction = "up"
    elif price < ema_short < ema_long:
        direction = "down"
    else:
        direction = "mixed"
    return {
        "direction": direction, "price": round(price, 4),
        "ema_short": ema_short, "ema_long": ema_long,
    }


def classify_alignment(directions: list[str]) -> str:
    """Combine per-timeframe directions into one label. Pulled out as its
    own pure function so the aggregation rule is independently testable
    without having to hand-craft OHLC series that hit every branch."""
    if not directions:
        return "insufficient_data"
    if len(set(directions)) == 1:
        return "aligned"
    if "up" in directions and "down" in directions:
        return "conflicting"
    return "mixed"


def analyze(ohlc: pd.DataFrame | None, *, now=None) -> dict[str, Any] | None:
    """Returns {"daily": {...}|None, "weekly": {...}|None, "monthly": {...}|None,
    "alignment": "aligned"|"mixed"|"conflicting"|"insufficient_data",
    "detail": {"daily"/"weekly"/"monthly": {source/availability/candle_count/
    last_candle_timestamp/latest_ohlcv/freshness}}. Any timeframe without
    enough history for its own EMA windows degrades to None individually
    rather than failing the whole call. `detail` is purely additive — it
    captures candle_count/timestamp/OHLCV/freshness from the SAME already-
    resampled frames used for `daily`/`weekly`/`monthly` above, no second
    fetch or resample; existing callers reading only the top-level trend
    keys are unaffected. `now` is injectable for deterministic tests."""
    if ohlc is None or ohlc.empty:
        return None

    daily = trend_for(ohlc["close"], *_WINDOWS["daily"])
    weekly_df = _resample(ohlc, "W")
    monthly_df = _resample(ohlc, "ME")
    weekly = trend_for(weekly_df["close"], *_WINDOWS["weekly"]) if not weekly_df.empty else None
    monthly = trend_for(monthly_df["close"], *_WINDOWS["monthly"]) if not monthly_df.empty else None

    directions = [tf["direction"] for tf in (daily, weekly, monthly) if tf is not None]
    alignment = classify_alignment(directions)
    detail = {
        "daily": _frame_detail("daily", ohlc, now=now),
        "weekly": _frame_detail("weekly", weekly_df, now=now),
        "monthly": _frame_detail("monthly", monthly_df, now=now),
    }

    return {"daily": daily, "weekly": weekly, "monthly": monthly, "alignment": alignment,
           "detail": detail}
