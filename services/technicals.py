"""Technical indicators (ТЗ §7.1 / §11): RSI, moving averages, drawdown.

Pure functions over a pandas Close series. No network here — prices.py feeds
the series in.
"""
from __future__ import annotations

import pandas as pd

TRADING_DAYS_52W = 252


def rsi(close: pd.Series, period: int = 14) -> float | None:
    if close is None or len(close) < period + 1:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    last_gain = avg_gain.iloc[-1]
    last_loss = avg_loss.iloc[-1]
    if pd.isna(last_gain) or pd.isna(last_loss):
        return None
    if last_loss == 0:
        return 100.0
    rs = last_gain / last_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def sma(close: pd.Series, window: int) -> float | None:
    if close is None or len(close) < window:
        return None
    val = close.rolling(window).mean().iloc[-1]
    return None if pd.isna(val) else round(float(val), 4)


def high_low_52w(close: pd.Series) -> tuple[float | None, float | None]:
    if close is None or close.empty:
        return None, None
    window = close.iloc[-TRADING_DAYS_52W:]
    return round(float(window.max()), 4), round(float(window.min()), 4)


def drawdown_from_high(close: pd.Series) -> float | None:
    """Percent below the trailing 52w high (negative number, e.g. -12.4)."""
    if close is None or close.empty:
        return None
    high, _ = high_low_52w(close)
    last = float(close.iloc[-1])
    if not high:
        return None
    return round((last / high - 1.0) * 100.0, 2)


def return_over_pct(close: pd.Series, window: int = 20) -> float | None:
    """Percent change from `window` trading days ago to the latest close —
    used by Relative Strength (services/relative_strength.py) to compare a
    candidate's own momentum against a benchmark's over the same window."""
    if close is None or len(close) < window + 1:
        return None
    start = close.iloc[-(window + 1)]
    end = close.iloc[-1]
    if pd.isna(start) or pd.isna(end) or start == 0:
        return None
    return round((float(end) / float(start) - 1.0) * 100.0, 2)


def weekly_rsi(close: pd.Series, period: int = 14) -> float | None:
    """RSI from weekly closes; missing history remains explicitly unavailable."""
    if close is None or close.empty:
        return None
    if isinstance(close.index, pd.DatetimeIndex):
        weekly = close.sort_index().resample("W-FRI").last().dropna()
    else:
        weekly = close.iloc[4::5]
    return rsi(weekly, period=period)


def compute_all(close: pd.Series) -> dict:
    """Bundle every indicator used by the digest into one dict."""
    high, low = high_low_52w(close)
    last = float(close.iloc[-1]) if close is not None and not close.empty else None
    return {
        "price": None if last is None else round(last, 4),
        "high_52w": high,
        "low_52w": low,
        "rsi": rsi(close),
        "weekly_rsi": weekly_rsi(close),
        "ma20": sma(close, 20),
        "ma50": sma(close, 50),
        "ma200": sma(close, 200),
        "drawdown_pct": drawdown_from_high(close),
        "return_20d_pct": return_over_pct(close),
    }


def avg_volume(volume: pd.Series, window: int = 20) -> float | None:
    """Rolling average volume over the `window` days BEFORE the latest one
    (excludes today so today can't inflate its own baseline)."""
    if volume is None or len(volume) < window + 1:
        return None
    val = volume.iloc[-(window + 1):-1].mean()
    return None if pd.isna(val) or val <= 0 else round(float(val), 2)


def volume_ratio(volume: pd.Series, window: int = 20) -> float | None:
    """Latest day's volume / trailing average — a simple unusual-volume proxy
    (ТЗ §18 speculative_score.unusual_volume)."""
    avg = avg_volume(volume, window)
    if avg is None or volume is None or volume.empty:
        return None
    latest = float(volume.iloc[-1])
    if pd.isna(latest):
        return None
    return round(latest / avg, 2)


# --- Module 16: Advanced Market Data Layer — extended indicator set --------
# Speculative-only. Deliberately kept OUT of compute_all()/Quote (which feed
# every mode) — these are only ever called from the speculative pipeline via
# a fresh OHLC history fetch, same reasoning as setup_classifier/relative_strength.
def ema(close: pd.Series, window: int) -> float | None:
    if close is None or len(close) < window:
        return None
    val = close.ewm(span=window, adjust=False).mean().iloc[-1]
    return None if pd.isna(val) else round(float(val), 4)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> dict | None:
    """Standard MACD: EMA(fast) - EMA(slow), signal = EMA(signal) of that
    difference line. Returns the latest macd/signal/histogram values."""
    if close is None or len(close) < slow + signal:
        return None
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    if pd.isna(macd_line.iloc[-1]) or pd.isna(signal_line.iloc[-1]):
        return None
    return {
        "macd": round(float(macd_line.iloc[-1]), 4),
        "signal": round(float(signal_line.iloc[-1]), 4),
        "histogram": round(float(hist.iloc[-1]), 4),
    }


def bollinger_bands(close: pd.Series, window: int = 20, num_std: float = 2.0) -> dict | None:
    if close is None or len(close) < window:
        return None
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    if pd.isna(mid.iloc[-1]) or pd.isna(std.iloc[-1]):
        return None
    return {
        "upper": round(float(mid.iloc[-1] + num_std * std.iloc[-1]), 4),
        "middle": round(float(mid.iloc[-1]), 4),
        "lower": round(float(mid.iloc[-1] - num_std * std.iloc[-1]), 4),
    }


def stochastic_rsi(close: pd.Series, period: int = 14, smooth_k: int = 3) -> float | None:
    """StochRSI %K (0-100): RSI's own position within its rolling min/max
    range over `period`, smoothed by `smooth_k`. Distinct from raw RSI —
    reacts faster, spends more time at the 0/100 extremes."""
    if close is None or len(close) < period * 2:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, float("nan"))
    rsi_series = 100.0 - (100.0 / (1.0 + rs))
    rsi_series = rsi_series.fillna(100.0)
    lo = rsi_series.rolling(period).min()
    hi = rsi_series.rolling(period).max()
    span = (hi - lo).replace(0.0, float("nan"))
    stoch = ((rsi_series - lo) / span * 100.0).fillna(50.0)
    val = stoch.rolling(smooth_k).mean().iloc[-1]
    return None if pd.isna(val) else round(float(val), 2)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float | None:
    """Average True Range (Wilder): rolling mean of max(H-L, |H-prevC|, |L-prevC|)."""
    if high is None or low is None or close is None or len(close) < period + 1:
        return None
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    val = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean().iloc[-1]
    return None if pd.isna(val) else round(float(val), 4)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float | None:
    """Average Directional Index (Wilder's standard formula) — trend
    STRENGTH regardless of direction (0-100; >25 conventionally 'trending')."""
    if high is None or low is None or close is None or len(close) < period * 2:
        return None
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_s = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_s
    minus_di = 100.0 * minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_s
    denom = (plus_di + minus_di).replace(0.0, float("nan"))
    dx = (plus_di - minus_di).abs() / denom * 100.0
    val = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean().iloc[-1]
    return None if pd.isna(val) else round(float(val), 2)
