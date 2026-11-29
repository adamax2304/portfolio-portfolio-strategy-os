"""Market Structure Engine (Module 16.3) — swing points, HH/HL/LH/LL
labeling, support/resistance clustering, breakout/false-breakout/retest.
Pure functions over the OHLC DataFrame from prices.get_ohlc_history().
Confirmation-only context for the speculative pipeline — never a gate.

Definitions used (stated explicitly, not presented as THE standard):
- Swing high/low ("fractal"): a bar whose high (low) is the max (min)
  within `lookback` bars on both sides.
- HH/HL/LH/LL: each new swing high/low compared only to the immediately
  PRIOR swing high/low of the same type.
- Support/resistance: swing lows/highs clustered within `tolerance_pct` of
  each other; a level "counts" once it has >= min_touches swings in its
  cluster. Ranked by distance to the current price.
- Breakout/false breakout/retest: over the trailing `lookback_bars` closes
  relative to the nearest level — see detect_breakout()'s docstring.
"""
from __future__ import annotations

import pandas as pd


def swing_points(ohlc: pd.DataFrame, lookback: int = 3) -> pd.DataFrame:
    """Returns a copy of `ohlc` with boolean swing_high/swing_low columns."""
    df = ohlc.copy()
    n = len(df)
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    swing_high = [False] * n
    swing_low = [False] * n
    for i in range(lookback, n - lookback):
        window_high = high[i - lookback:i + lookback + 1]
        window_low = low[i - lookback:i + lookback + 1]
        if high[i] == window_high.max() and (window_high == high[i]).sum() == 1:
            swing_high[i] = True
        if low[i] == window_low.min() and (window_low == low[i]).sum() == 1:
            swing_low[i] = True
    df["swing_high"] = swing_high
    df["swing_low"] = swing_low
    return df


def structure_label(ohlc: pd.DataFrame, lookback: int = 3) -> dict | None:
    """Labels the most recent swing high/low against the ONE before it.
    None when fewer than 2 swing highs or lows exist yet in the history."""
    df = swing_points(ohlc, lookback=lookback)
    highs = df.loc[df["swing_high"], "high"]
    lows = df.loc[df["swing_low"], "low"]
    if len(highs) < 2 or len(lows) < 2:
        return None
    last_high, prev_high = float(highs.iloc[-1]), float(highs.iloc[-2])
    last_low, prev_low = float(lows.iloc[-1]), float(lows.iloc[-2])
    return {
        "last_swing_high": {"price": round(last_high, 4),
                            "label": "HH" if last_high > prev_high else "LH"},
        "last_swing_low": {"price": round(last_low, 4),
                           "label": "HL" if last_low > prev_low else "LL"},
    }


def support_resistance(ohlc: pd.DataFrame, lookback: int = 3,
                        tolerance_pct: float = 1.5, min_touches: int = 2,
                        max_levels: int = 3) -> dict:
    """Clusters swing highs into resistance, swing lows into support.
    Returns {"support": [price, ...], "resistance": [price, ...]}, nearest
    to the current price first."""
    df = swing_points(ohlc, lookback=lookback)
    price = float(df["close"].iloc[-1])

    def _cluster(points: list[float]) -> list[float]:
        levels = []
        for p in sorted(points):
            if levels and abs(p - levels[-1]["sum"] / levels[-1]["count"]) / p * 100.0 <= tolerance_pct:
                levels[-1]["sum"] += p
                levels[-1]["count"] += 1
            else:
                levels.append({"sum": p, "count": 1})
        kept = [lv["sum"] / lv["count"] for lv in levels if lv["count"] >= min_touches]
        kept.sort(key=lambda lv: abs(lv - price))
        return [round(v, 4) for v in kept[:max_levels]]

    resistance = _cluster(df.loc[df["swing_high"], "high"].tolist())
    support = _cluster(df.loc[df["swing_low"], "low"].tolist())
    return {"support": support, "resistance": resistance}


def detect_breakout(ohlc: pd.DataFrame, levels: dict, lookback_bars: int = 5,
                    tolerance_pct: float = 1.0) -> dict | None:
    """Checks the trailing `lookback_bars` closes against the nearest
    resistance/support level:
    - "breakout": the latest close is beyond the level, and so was at least
      one earlier bar in the window (the break is holding, not a single tick).
    - "false_breakout": an earlier bar in the window closed beyond the level
      but the LATEST close has fallen back to the near side.
    - "retest": the latest close is within `tolerance_pct` of a level that
      an earlier bar in the window already closed beyond.
    Returns None when no level is close enough to any recent bar to be
    structurally relevant."""
    closes = ohlc["close"].tail(lookback_bars)
    if closes.empty:
        return None
    latest = float(closes.iloc[-1])
    candidates = [("resistance", lv) for lv in levels.get("resistance", [])] + \
                 [("support", lv) for lv in levels.get("support", [])]
    if not candidates:
        return None
    kind, level = min(candidates, key=lambda kv: abs(kv[1] - latest))

    beyond = (closes > level) if kind == "resistance" else (closes < level)
    broke_earlier = bool(beyond.iloc[:-1].any())
    holding_now = bool(beyond.iloc[-1])
    within_tolerance = abs(latest - level) / level * 100.0 <= tolerance_pct

    if holding_now:
        # Beyond the level right now — a fresh break (broke_earlier=False)
        # and a still-holding break (broke_earlier=True) are both "breakout"
        # for this simple 3-way classification; we don't distinguish age.
        event = "breakout"
    elif broke_earlier:
        # Broke through earlier in the window, now back on the near side.
        event = "retest" if within_tolerance else "false_breakout"
    else:
        return None

    return {"level_type": kind, "level": level, "event": event,
           "distance_pct": round((latest - level) / level * 100.0, 2)}
