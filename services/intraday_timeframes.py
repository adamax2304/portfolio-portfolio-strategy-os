"""Sub-daily timeframes (Batch 17.5) — 1H/4H/15m/5m via yfinance's native
intraday intervals. Separate from services/multi_timeframe.py's Daily/
Weekly/Monthly (those resample the SAME 2y daily fetch; sub-daily bars
can't be resampled from daily data — they need their own fetch).

Real, confirmed-live limits (tested directly against Yahoo, not assumed
from documentation): 5m/15m capped at 60 days of history, 1h at 730 days,
4h at 60 days. A period beyond the real limit returns an EMPTY DataFrame
from yfinance (not an exception, despite a scary "possibly delisted" log
line) -- treated as unavailable, never fabricated or zero-filled.
"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from services import market_data_cache, multi_timeframe

UNAVAILABLE = "UNAVAILABLE"

_SPECS = {
    "1h": {"interval": "1h", "period": "730d", "short": 20, "long": 50},
    "4h": {"interval": "4h", "period": "60d", "short": 20, "long": 50},
    "15m": {"interval": "15m", "period": "60d", "short": 20, "long": 50},
    "5m": {"interval": "5m", "period": "60d", "short": 20, "long": 50},
}

# How long a timeframe's latest bar stays FRESH/DELAYED before STALE — a
# small multiple of the bar's own interval (plus after-hours/weekend
# slack), deliberately separate from live_quote's real-time-quote
# thresholds. Stated explicitly, not presented as a universal standard.
_FRESHNESS_SECONDS = {
    "1h": (7_200, 21_600), "4h": (21_600, 72_000),
    "15m": (1_800, 5_400), "5m": (900, 2_700),
}


def _classify_freshness(timeframe: str, age_seconds: float | None) -> str:
    if age_seconds is None:
        return "UNAVAILABLE"
    fresh_max, delayed_max = _FRESHNESS_SECONDS[timeframe]
    if age_seconds <= fresh_max:
        return "FRESH"
    if age_seconds <= delayed_max:
        return "DELAYED"
    return "STALE"


def _timeframe_provider(cfg) -> str:
    if cfg is None:
        return "yfinance"
    settings = getattr(cfg, "intraday_data_cfg", None)
    if settings is None:
        settings = getattr(cfg, "strategy", {}).get("intraday_data", {})
    return str((settings or {}).get("timeframe_provider") or
               (settings or {}).get("primary_provider") or "yfinance").lower()


def fetch_intraday_frame(ticker: str, timeframe: str, *, yf_module=None, cfg=None,
                         timeout: float = 10.0, allow_twelve: bool = True) -> pd.DataFrame | None:
    """One timeframe's OHLCV bars, or None if yfinance can't provide them
    (unsupported timeframe key, period beyond the real limit, network
    error/timeout, or an empty result for any other reason).

    `timeout` (Batch 19, confirmed live that yfinance's `.history()` accepts
    this kwarg directly): without it a hung Yahoo connection could block the
    manual research chat indefinitely instead of degrading to
    INTRADAY DATA UNAVAILABLE like every other failure mode here."""
    spec = _SPECS.get(timeframe)
    if spec is None:
        return None
    primary = (getattr(cfg, "intraday_data_cfg", {}) or {}).get("primary_provider") if cfg is not None else None
    if cfg is not None and timeframe == "1h" and primary == "alpaca":
        from services import alpaca_market_data
        if alpaca_market_data.configured(cfg):
            try:
                now = datetime.now(timezone.utc)
                feed = alpaca_market_data.feed(cfg)
                payload = alpaca_market_data.get_json(
                    cfg, f"/v2/stocks/{ticker.upper()}/bars",
                    params={
                        "timeframe": "1Hour",
                        "start": (now - timedelta(days=7)).isoformat(),
                        "end": now.isoformat(),
                        "adjustment": "all", "feed": feed,
                        "sort": "asc", "limit": 1000,
                    },
                    timeout=timeout,
                )
                rows = payload.get("bars") or []
                frame = pd.DataFrame([{
                    "timestamp": row.get("t"), "open": row.get("o"),
                    "high": row.get("h"), "low": row.get("l"),
                    "close": row.get("c"), "volume": row.get("v"),
                } for row in rows])
                if not frame.empty:
                    frame["timestamp"] = pd.to_datetime(
                        frame["timestamp"], utc=True, errors="coerce"
                    )
                    frame = frame.dropna(subset=["timestamp", "close"])
                    frame = frame.set_index("timestamp").sort_index()
                    frame.attrs.update({"source": "alpaca_intraday", "feed": feed})
                    return frame
            except Exception:
                pass
    if (allow_twelve and _timeframe_provider(cfg) in {"twelve_data", "alpaca"}
            and getattr(cfg, "twelve_data_api_key", "")):
        try:
            from services import intraday_data
            outputsize = max(spec["long"] * (4 if timeframe == "4h" else 2), 120)
            frame = intraday_data.fetch_twelve_data_frame(
                cfg, ticker, interval=spec["interval"], outputsize=outputsize,
            )
            if frame is not None and not frame.empty:
                return frame.rename(columns=str.lower)
        except Exception:
            # The provider reserves a credit before each attempt. Do not retry
            # it here; use Yahoo once as the conservative fallback.
            pass
    if yf_module is None:
        import yfinance as yf_module
    try:
        hist = yf_module.Ticker(ticker).history(
            interval=spec["interval"], period=spec["period"], auto_adjust=True, timeout=timeout)
    except Exception:
        return None
    if hist is None or hist.empty:
        return None
    df = hist.rename(columns=str.lower)
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    return df[cols].dropna(subset=["close"])


def _unavailable_detail(reason: str = "intraday provider could not serve this resolution",
                        source: str = "yfinance") -> dict[str, Any]:
    return {"source": source, "availability": "UNAVAILABLE", "candle_count": 0,
           "last_candle_timestamp": None, "latest_ohlcv": "UNAVAILABLE",
           "freshness": "UNAVAILABLE", "reason": reason}


def _frame_detail(tf: str, frame: pd.DataFrame, *, now=None) -> dict[str, Any]:
    """candle_count/last_candle_timestamp/latest_ohlcv/freshness captured
    from the SAME already-fetched frame used for the trend calc — no
    second yfinance call."""
    last = frame.iloc[-1]
    last_ts = frame.index[-1]
    if now is None:
        now = pd.Timestamp.now(tz=last_ts.tz)
    try:
        age_seconds = (now - last_ts).total_seconds()
    except TypeError:
        age_seconds = None
    return {
        "source": frame.attrs.get("source", "yfinance"),
        "feed": frame.attrs.get("feed"), "availability": "available",
        "candle_count": int(len(frame)), "last_candle_timestamp": last_ts.isoformat(),
        "latest_ohlcv": {
            "open": round(float(last["open"]), 4), "high": round(float(last["high"]), 4),
            "low": round(float(last["low"]), 4), "close": round(float(last["close"]), 4),
            "volume": float(last["volume"]) if "volume" in frame.columns else None,
        },
        "freshness": _classify_freshness(tf, age_seconds),
    }


def _resample_twelve_frame(frame: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Build higher timeframes from one regular-session 5-minute source.

    It avoids spending four Twelve Data credits for one candidate while
    keeping each day's bars separate, so an overnight gap never becomes a
    synthetic 1h/4h candle.
    """
    if timeframe == "5m":
        return frame
    rule = {"15m": "15min", "1h": "1h", "4h": "4h"}.get(timeframe)
    if not rule or frame.empty:
        return pd.DataFrame()
    pieces: list[pd.DataFrame] = []
    aggregation = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    for _, session in frame.groupby(frame.index.date):
        bars = session.resample(rule, origin="start_day", offset="30min").agg(aggregation)
        pieces.append(bars.dropna(subset=["close"]))
    result = pd.concat(pieces).sort_index() if pieces else pd.DataFrame()
    result.attrs.update(frame.attrs)
    return result


def _twelve_timeframe_frames(cfg, ticker: str) -> dict[str, pd.DataFrame]:
    if (_timeframe_provider(cfg) != "twelve_data"
            or not getattr(cfg, "twelve_data_api_key", "")):
        return {}
    try:
        from services import intraday_data
        settings = getattr(cfg, "intraday_data_cfg", {}) or {}
        twelve = settings.get("twelve_data") or {}
        base = intraday_data.fetch_twelve_data_frame(
            cfg, ticker, interval="5min",
            outputsize=int(twelve.get("timeframe_outputsize", 2600)),
        )
        if base is None or base.empty:
            return {}
        base = base.rename(columns=str.lower)
        return {tf: _resample_twelve_frame(base, tf) for tf in _SPECS}
    except Exception:
        return {}


def _analyze_intraday_uncached(ticker: str, *, yf_module=None, cfg=None,
                               timeout: float = 10.0, now=None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    detail: dict[str, Any] = {}
    twelve_frames = _twelve_timeframe_frames(cfg, ticker)
    for tf, spec in _SPECS.items():
        frame = twelve_frames.get(tf)
        if frame is None or len(frame) < spec["long"]:
            frame = fetch_intraday_frame(
                ticker, tf, yf_module=yf_module, cfg=cfg, timeout=timeout,
                allow_twelve=not bool(twelve_frames),
            )
        if frame is None or len(frame) < spec["long"]:
            out[tf] = UNAVAILABLE
            detail[tf] = _unavailable_detail(
                "no bars returned" if frame is None else
                f"only {len(frame)} bars, need >= {spec['long']}")
            continue
        trend = multi_timeframe.trend_for(frame["close"], spec["short"], spec["long"])
        out[tf] = trend if trend is not None else UNAVAILABLE
        detail[tf] = _frame_detail(tf, frame, now=now)
    out["_detail"] = detail
    return out


def analyze_intraday(ticker: str, *, yf_module=None, cfg=None,
                     cache_dir: Path | None = None, timeout: float = 10.0,
                     now=None) -> dict[str, Any]:
    """{"1h": {...}|"UNAVAILABLE", "4h": ..., "15m": ..., "5m": ...,
    "_detail": {"1h": {source/availability/candle_count/
    last_candle_timestamp/latest_ohlcv/freshness}, ...}} — each timeframe's
    top-level value is either a trend dict (multi_timeframe.trend_for's
    shape) or the literal string UNAVAILABLE, exactly as before; `_detail`
    is purely additive (existing consumers reading only the plain
    "1h"/"4h"/"15m"/"5m" keys are unaffected) and is built from the SAME
    fetched frame as the trend calc, no second fetch.

    `cache_dir` (Batch 18.4): opt-in shared cache + rate limit, same
    None-preserves-exact-prior-behavior convention as
    live_quote.fetch_finnhub_quote. Cached as ONE entry per ticker
    (covering all 4 timeframes together) rather than per-timeframe,
    since fetch_intraday_frame's raw DataFrame isn't JSON-serializable but
    this function's already-computed trend dicts are, and the 4 yfinance
    calls are naturally a single unit of work per candidate anyway.
    `cfg` supplies the TTL/rate-limit config when cache_dir is given
    (services/trade_signals.py already has cfg in scope at the call site).
    `timeout` (Batch 19): forwarded to each fetch_intraday_frame call.
    `now` is injectable for deterministic freshness tests."""
    def _do_analyze() -> dict[str, Any]:
        if cache_dir is not None and cfg is not None:
            rl_cfg = cfg.strategy.get("intraday_timeframes", {}).get("rate_limit", {})
            limiter = market_data_cache.RateLimiter(
                "yfinance_intraday", max_calls=int(rl_cfg.get("max_calls", 60)),
                per_seconds=float(rl_cfg.get("per_seconds", 60)), cache_dir=cache_dir)
            if not limiter.allow():
                return {**{tf: UNAVAILABLE for tf in _SPECS},
                       "_detail": {tf: _unavailable_detail("rate limited") for tf in _SPECS}}
        return _analyze_intraday_uncached(ticker, yf_module=yf_module, cfg=cfg,
                                          timeout=timeout, now=now)

    if cache_dir is None:
        return _do_analyze()
    ttl = float((cfg.strategy.get("intraday_timeframes", {}).get("cache_ttl_seconds", 45))
               if cfg is not None else 45)
    return market_data_cache.cached_call(
        f"intraday_{ticker.upper()}", ttl, _do_analyze, cache_dir=cache_dir)
