"""FVG / Liquidity / Order Block Engine (Module 16.4) — pure functions over
the OHLC DataFrame from prices.get_ohlc_history(). Confirmation-only
context for the speculative pipeline, exactly like market_structure.py —
never a gate, never presented as THE canonical definition of any of these
(there isn't one universally agreed one in retail SMC literature; the
specific rule used is stated in each docstring below).

Definitions used:
- FVG (Fair Value Gap): a 3-candle imbalance. Bullish when candle[i-1]'s
  high is below candle[i+1]'s low (price skipped that zone on the way up);
  bearish the mirror. The zone is [candle[i-1].high, candle[i+1].low] (or
  the bearish equivalent). filled_pct = how much of that zone price has
  retraced into since it formed (0 = untouched, 100 = fully closed).
- Liquidity zone (equal highs/lows): >=2 swing highs (or lows) within a
  tight tolerance of each other — a classic proxy for where retail stop
  clusters likely sit just beyond.
- Order block: the last opposite-color candle immediately before an
  "impulse" candle (range >= impulse_mult x the recent average true
  range). A bullish order block is the last down-candle before a strong
  up-impulse (proxy for institutional demand); mirrored for bearish.
"""
from __future__ import annotations

import pandas as pd

from services import market_structure


def detect_fvg(ohlc: pd.DataFrame, max_results: int = 5) -> list[dict]:
    """Scans the whole series for 3-candle imbalances. Returns the most
    recent `max_results`, newest first, with size/fill state as of the
    LAST bar in `ohlc`."""
    high = ohlc["high"].to_numpy()
    low = ohlc["low"].to_numpy()
    close_last = float(ohlc["close"].iloc[-1])
    n = len(ohlc)
    gaps = []
    for i in range(1, n - 1):
        if high[i - 1] < low[i + 1]:
            top, bottom, kind = float(low[i + 1]), float(high[i - 1]), "bullish"
        elif low[i - 1] > high[i + 1]:
            top, bottom, kind = float(low[i - 1]), float(high[i + 1]), "bearish"
        else:
            continue
        if top <= bottom:
            continue
        since = low[i + 1:] if kind == "bullish" else high[i + 1:]
        if kind == "bullish":
            deepest_retrace = float(since.min()) if len(since) else top
            filled = max(0.0, min(1.0, (top - deepest_retrace) / (top - bottom)))
        else:
            deepest_retrace = float(since.max()) if len(since) else bottom
            filled = max(0.0, min(1.0, (deepest_retrace - bottom) / (top - bottom)))
        gaps.append({
            "type": kind, "top": round(top, 4), "bottom": round(bottom, 4),
            "size_pct": round((top - bottom) / close_last * 100.0, 2),
            "filled_pct": round(filled * 100.0, 1),
            "distance_pct": round((close_last - (top + bottom) / 2) / close_last * 100.0, 2),
        })
    gaps.reverse()
    return gaps[:max_results]


def _cluster_equal(points: list[float], tolerance_pct: float, min_touches: int) -> list[float]:
    levels = []
    for p in sorted(points):
        if levels and abs(p - levels[-1]["sum"] / levels[-1]["count"]) / p * 100.0 <= tolerance_pct:
            levels[-1]["sum"] += p
            levels[-1]["count"] += 1
        else:
            levels.append({"sum": p, "count": 1})
    return [round(lv["sum"] / lv["count"], 4) for lv in levels if lv["count"] >= min_touches]


def liquidity_zones(ohlc: pd.DataFrame, lookback: int = 3,
                    tolerance_pct: float = 0.3, min_touches: int = 2) -> dict:
    """Equal-highs / equal-lows clusters — a TIGHTER tolerance than
    market_structure.support_resistance's S/R clustering on purpose (equal
    highs/lows is a narrower, more literal concept than a general S/R zone)."""
    swings = market_structure.swing_points(ohlc, lookback=lookback)
    equal_highs = _cluster_equal(swings.loc[swings["swing_high"], "high"].tolist(),
                                 tolerance_pct, min_touches)
    equal_lows = _cluster_equal(swings.loc[swings["swing_low"], "low"].tolist(),
                                tolerance_pct, min_touches)
    return {"equal_highs": equal_highs, "equal_lows": equal_lows}


def detect_order_blocks(ohlc: pd.DataFrame, atr_period: int = 14,
                        impulse_mult: float = 1.5, max_results: int = 3) -> list[dict]:
    """Bullish order block: last down-candle (close<open) immediately
    before an up-impulse candle (range >= impulse_mult x ATR, closing in
    the top third of its own range). Bearish is the mirror."""
    if len(ohlc) < atr_period + 2:
        return []
    avg_range = (ohlc["high"] - ohlc["low"]).rolling(atr_period).mean()
    o, h, l, c = (ohlc["open"].to_numpy(), ohlc["high"].to_numpy(),
                 ohlc["low"].to_numpy(), ohlc["close"].to_numpy())
    n = len(ohlc)
    blocks = []
    for i in range(atr_period, n):
        baseline = avg_range.iloc[i - 1]
        if pd.isna(baseline) or baseline <= 0:
            continue
        candle_range = h[i] - l[i]
        if candle_range < impulse_mult * baseline:
            continue
        is_up_impulse = c[i] > o[i] and (c[i] - l[i]) >= 0.66 * candle_range
        is_down_impulse = c[i] < o[i] and (h[i] - c[i]) >= 0.66 * candle_range
        prev_is_down = c[i - 1] < o[i - 1]
        prev_is_up = c[i - 1] > o[i - 1]
        if is_up_impulse and prev_is_down:
            blocks.append({"type": "bullish", "top": round(float(o[i - 1]), 4),
                          "bottom": round(float(l[i - 1]), 4), "impulse_index": i})
        elif is_down_impulse and prev_is_up:
            blocks.append({"type": "bearish", "top": round(float(h[i - 1]), 4),
                          "bottom": round(float(o[i - 1]), 4), "impulse_index": i})
    blocks.reverse()
    return blocks[:max_results]
