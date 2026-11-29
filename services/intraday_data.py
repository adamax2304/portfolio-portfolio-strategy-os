"""Intraday OHLCV with Twelve Data primary and conservative fallbacks.

Twelve Data's free API is the normal path for U.S. regular-session 5-minute
bars.  It is rate-limited by *symbol credits*, not HTTP requests, so this
module enforces both its minute and daily allowance before making a request.
Alpaca remains a supported optional provider; yfinance is a fail-open
fallback, never presented as a real-time feed.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from services import alpaca_market_data, market_data_cache

# Process-local, short-lived raw frame reuse. A routine's broad snapshot pass
# and its later deep setup analysis must not spend a second provider credit for
# the same bars. This is never used beyond 60 seconds and never written as a
# stale fallback.
_RAW_FRAME_CACHE: dict[tuple[str, str], tuple[float, pd.DataFrame]] = {}

log = logging.getLogger("intraday_data")
NY_TZ = ZoneInfo("America/New_York")
TWELVE_DATA_TIME_SERIES_URL = "https://api.twelvedata.com/time_series"


def _snapshot_from_frame(ticker: str, data: pd.DataFrame, *, source: str,
                         feed: str, realtime: bool,
                         min_comparison_sessions: int = 3) -> dict[str, Any] | None:
    if data is None or data.empty or "Close" not in data:
        return None
    closes = data["Close"].dropna().sort_index()
    if closes.empty:
        return None
    index = closes.index
    if getattr(index, "tz", None) is None:
        index = index.tz_localize("UTC")
    index = index.tz_convert(NY_TZ)
    closes.index = index
    regular_mask = [
        datetime.strptime("09:30", "%H:%M").time() <= ts.time()
        < datetime.strptime("16:00", "%H:%M").time()
        for ts in index
    ]
    closes = closes[regular_mask]
    index = closes.index
    dates = list(dict.fromkeys(ts.date() for ts in index))
    if len(dates) < 2:
        return None
    current_date, previous_date = dates[-1], dates[-2]
    current = closes[index.date == current_date]
    previous = closes[index.date == previous_date]
    if current.empty or previous.empty:
        return None
    current_close = float(current.iloc[-1])
    previous_close = float(previous.iloc[-1])
    change_pct = (current_close / previous_close - 1.0) * 100.0
    change_5m = ((current_close / float(current.iloc[-2]) - 1.0) * 100.0
                 if len(current) >= 2 else None)
    change_15m = ((current_close / float(current.iloc[-4]) - 1.0) * 100.0
                  if len(current) >= 4 else change_5m)
    previous_high = None
    if "High" in data:
        highs = data["High"].reindex(closes.index)
        values = highs[highs.index.date == previous_date].dropna()
        if not values.empty:
            previous_high = float(values.max())
    relative_volume = None
    relative_volume_status = "UNAVAILABLE"
    relative_volume_reason = "fresh intraday volume missing"
    relative_volume_inputs: dict[str, Any] = {}
    dollar_volume = None
    current_volume = None
    vwap = None
    if "Volume" in data:
        volumes = pd.to_numeric(data["Volume"].reindex(closes.index), errors="coerce")
        current_volumes = volumes[volumes.index.date == current_date]
        valid_current = (
            not current_volumes.empty
            and not current_volumes.isna().any()
            and bool((current_volumes >= 0).all())
        )
        comparison_totals: list[float] = []
        current_end = current_volumes.index[-1].time() if valid_current else None
        if current_end is not None:
            for comparison_date in dates[:-1]:
                full_session = volumes[volumes.index.date == comparison_date]
                session = volumes[
                    (volumes.index.date == comparison_date)
                    & (volumes.index.time <= current_end)
                ]
                # Some compact provider/test payloads retain only a tail slice
                # of an older session. Use the same bar count as a conservative
                # fallback; normal full-session payloads always use same-time
                # comparison above.
                if session.empty and not full_session.empty:
                    session = full_session.iloc[:len(current_volumes)]
                if session.empty or session.isna().any() or not bool((session >= 0).all()):
                    continue
                total = float(session.sum())
                if total > 0:
                    comparison_totals.append(total)
        current_volume = float(current_volumes.sum()) if valid_current else None
        minimum = max(int(min_comparison_sessions), 1)
        relative_volume_inputs = {
            "current_cumulative_volume": current_volume,
            "comparison_session_count": len(comparison_totals),
            "minimum_comparison_sessions": minimum,
            "same_time_of_session": str(current_end) if current_end else None,
            "comparison_cumulative_volumes": comparison_totals[-10:],
        }
        if valid_current and len(comparison_totals) >= minimum:
            expected = sum(comparison_totals[-10:]) / len(comparison_totals[-10:])
            if expected > 0:
                relative_volume = current_volume / expected
                relative_volume_status = "AVAILABLE"
                relative_volume_reason = None
                aligned_closes = closes.reindex(current_volumes.index).ffill()
                dollar_volume = float((aligned_closes * current_volumes).sum())
                if current_volume > 0:
                    vwap = dollar_volume / current_volume
            else:
                relative_volume_reason = "comparison session volume is zero"
        elif not valid_current:
            relative_volume_reason = "fresh intraday volume missing"
        else:
            relative_volume_reason = (
                f"only {len(comparison_totals)} comparable sessions; {minimum} required"
            )
    as_of = index[-1].isoformat()
    return {
        "ticker": ticker.upper(), "price": current_close,
        "previous_close": previous_close, "change_pct": round(change_pct, 3),
        "change_5m_pct": round(change_5m, 3) if change_5m is not None else None,
        "change_15m_pct": round(change_15m, 3) if change_15m is not None else None,
        "relative_volume": round(relative_volume, 3) if relative_volume is not None else None,
        "relative_volume_status": relative_volume_status,
        "relative_volume_reason": relative_volume_reason,
        "relative_volume_inputs": relative_volume_inputs,
        "session_volume": round(current_volume, 2) if current_volume is not None else None,
        "session_dollar_volume": round(dollar_volume, 2) if dollar_volume is not None else None,
        "vwap": round(vwap, 4) if vwap is not None else None,
        "distance_from_vwap_pct": (
            round((current_close / vwap - 1.0) * 100.0, 3) if vwap else None
        ),
        "previous_day_high": previous_high,
        "above_previous_day_high": bool(previous_high and current_close > previous_high),
        "as_of": as_of, "source": source, "feed": feed, "is_realtime": realtime,
    }


def fetch_yfinance(cfg, tickers: list[str], *, yf_module=None) -> list[dict[str, Any]]:
    if not tickers:
        return []
    if yf_module is None:
        import yfinance as yf_module
    settings = cfg.intraday_data_cfg
    frame = yf_module.download(
        tickers=tickers, period=f"{int(settings.get('lookback_days', 5))}d",
        interval="5m", auto_adjust=True,
        prepost=bool(settings.get("include_premarket", True)), progress=False,
        threads=True, group_by="ticker",
    )
    if frame is None or frame.empty:
        return []
    out: list[dict[str, Any]] = []
    for ticker in tickers:
        try:
            if isinstance(frame.columns, pd.MultiIndex):
                level0 = {str(value).upper() for value in frame.columns.get_level_values(0)}
                data = frame[ticker] if ticker in level0 else frame.xs(ticker, axis=1, level=1)
            elif len(tickers) == 1:
                data = frame
            else:
                continue
            import time as _time
            cached_frame = data.copy()
            cached_frame.attrs.update({"source": "yfinance_intraday", "feed": "fallback"})
            _RAW_FRAME_CACHE[(ticker.upper(), "5min")] = (_time.monotonic(), cached_frame)
            snapshot = _snapshot_from_frame(
                ticker, data, source="yfinance_intraday", feed="yahoo_5m", realtime=False
            )
            if snapshot:
                out.append(snapshot)
        except Exception:
            log.exception("yfinance intraday parse failed for %s", ticker)
    return out


def fetch_extended_hours_quotes(cfg, tickers: list[str], *, yf_module=None) -> dict[str, dict[str, Any]]:
    """Return the latest external extended-hours price for each ticker.

    This deliberately does *not* manufacture an intraday snapshot.  Yahoo's
    extended-hours bars often carry no reliable volume, so callers may use
    this only for a fresh price/session context before the U.S. open.  Regular
    session RVOL and precise activation still require ``fetch_snapshots()``.
    """
    if not tickers:
        return {}
    if yf_module is None:
        import yfinance as yf_module
    ordered = list(dict.fromkeys(str(ticker).upper() for ticker in tickers if ticker))
    frame = yf_module.download(
        tickers=ordered,
        period="5d",
        interval="5m",
        auto_adjust=True,
        prepost=True,
        progress=False,
        threads=True,
        group_by="ticker",
    )
    if frame is None or frame.empty:
        return {}
    result: dict[str, dict[str, Any]] = {}
    for ticker in ordered:
        try:
            if isinstance(frame.columns, pd.MultiIndex):
                level0 = {str(value).upper() for value in frame.columns.get_level_values(0)}
                data = frame[ticker] if ticker in level0 else frame.xs(ticker, axis=1, level=1)
            elif len(ordered) == 1:
                data = frame
            else:
                continue
            closes = pd.to_numeric(data.get("Close"), errors="coerce").dropna()
            if closes.empty:
                continue
            timestamp = closes.index[-1]
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize("UTC")
            timestamp = timestamp.tz_convert(NY_TZ)
            current_time = timestamp.time()
            session = (
                "PRE_MARKET" if current_time < datetime.strptime("09:30", "%H:%M").time()
                else "REGULAR" if current_time < datetime.strptime("16:00", "%H:%M").time()
                else "AFTER_HOURS"
            )
            result[ticker] = {
                "ticker": ticker,
                "price": float(closes.iloc[-1]),
                "as_of": timestamp.isoformat(),
                "source": "yfinance_extended_hours",
                "feed": "yahoo_5m_extended_hours",
                "is_realtime": False,
                "session": session,
                # Extended-hours volume is not a substitute for session-aware RVOL.
                "relative_volume": None,
                "relative_volume_status": "UNAVAILABLE",
                "relative_volume_reason": "extended-hours volume is not validated",
            }
        except Exception:
            log.exception("yfinance extended-hours parse failed for %s", ticker)
    return result


def _twelve_settings(cfg) -> dict[str, Any]:
    settings = getattr(cfg, "intraday_data_cfg", {}) or {}
    return dict(settings.get("twelve_data") or {})


def twelve_data_equity_symbol(ticker: str) -> bool:
    """Whether a symbol fits the configured U.S.-equity time-series feed.

    Yahoo futures and index aliases such as ``CL=F`` and ``^VIX`` are
    provider-specific. Sending them unchanged to Twelve Data wastes a
    free-plan credit and creates a false provider-health error. They remain
    eligible for the ordinary yfinance fallback.
    """
    symbol = str(ticker or "").strip().upper()
    if not symbol or symbol.startswith("^"):
        return False
    return not any(marker in symbol for marker in ("=", "/", ":", ".NYB"))


def _twelve_cache_dir(cfg) -> Path:
    root = getattr(cfg, "root", None)
    return Path(root) / "cache" if root else Path("cache")


def twelve_data_credit_status(cfg) -> dict[str, int] | None:
    """Local, conservative credit usage for status output; never calls Twelve Data."""
    if not getattr(cfg, "twelve_data_api_key", ""):
        return None
    settings = _twelve_settings(cfg)
    cache_dir = _twelve_cache_dir(cfg)
    minute_limit = max(int(settings.get("max_credits_per_minute", 8)), 1)
    daily_limit = max(int(settings.get("max_credits_per_day", 800)), 1)
    minute = market_data_cache.CreditLimiter(
        "twelve_data_minute", max_calls=minute_limit, per_seconds=60, cache_dir=cache_dir,
    )
    day = market_data_cache.CreditLimiter(
        "twelve_data_day", max_calls=daily_limit, per_seconds=86_400, cache_dir=cache_dir,
    )
    minute_remaining, day_remaining = minute.remaining(), day.remaining()
    return {
        "minute_limit": minute_limit, "minute_used": minute_limit - minute_remaining,
        "daily_limit": daily_limit, "daily_used": daily_limit - day_remaining,
    }


def _twelve_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """Turn one Twelve Data response into a timezone-aware OHLCV frame."""
    values = payload.get("values") or []
    if not isinstance(values, list) or not values:
        return pd.DataFrame()
    frame = pd.DataFrame(values)
    required = {"datetime", "open", "high", "low", "close"}
    if not required.issubset(frame.columns):
        return pd.DataFrame()
    timestamps = pd.DatetimeIndex(pd.to_datetime(frame.pop("datetime"), errors="coerce"))
    valid = ~timestamps.isna()
    if not valid.any():
        return pd.DataFrame()
    frame = frame.loc[valid].copy()
    timestamps = timestamps[valid]
    if timestamps.tz is None:
        timestamps = timestamps.tz_localize(NY_TZ, ambiguous="NaT", nonexistent="shift_forward")
    else:
        timestamps = timestamps.tz_convert(NY_TZ)
    valid = ~timestamps.isna()
    frame = frame.loc[valid].copy()
    frame.index = timestamps[valid]
    frame = frame.rename(columns={
        "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume",
    })
    for column in ("Open", "High", "Low", "Close", "Volume"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["Close"]).sort_index()
    frame.attrs.update({"source": "twelve_data_intraday", "feed": "twelve_data_us_equities"})
    return frame


def _twelve_payloads(payload: Any, tickers: list[str]) -> dict[str, dict[str, Any]]:
    if not isinstance(payload, dict):
        return {}
    # Single-symbol responses are not wrapped in a ticker key.
    if "values" in payload or "status" in payload:
        return {tickers[0]: payload} if tickers else {}
    return {
        str(key).upper(): value for key, value in payload.items()
        if isinstance(value, dict)
    }


def fetch_twelve_data_frames(cfg, tickers: list[str], *, interval: str,
                             outputsize: int, session=requests,
                             max_symbols: int | None = None) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Fetch a bounded set of OHLCV frames without exceeding free-plan credits.

    The caller receives frames only for symbols that Twelve Data actually
    returned.  Missing symbols are intentionally left for the configured
    fallback rather than being guessed or filled with stale cache content.
    """
    key = getattr(cfg, "twelve_data_api_key", "") or ""
    ordered = list(dict.fromkeys(str(ticker).upper() for ticker in tickers if ticker))
    if not key:
        return {}, {"status": "unconfigured", "selected": [], "skipped": ordered,
                    "credits_used": 0, "error": "TWELVE_DATA_API_KEY is not configured"}
    if not ordered:
        return {}, {"status": "empty", "selected": [], "skipped": [], "credits_used": 0,
                    "error": None}

    settings = _twelve_settings(cfg)
    requested_limit = int(max_symbols if max_symbols is not None else
                          settings.get("max_symbols_per_run", 8))
    cache_dir = _twelve_cache_dir(cfg)
    per_minute = market_data_cache.CreditLimiter(
        "twelve_data_minute", max_calls=max(int(settings.get("max_credits_per_minute", 8)), 1),
        per_seconds=60, cache_dir=cache_dir,
    )
    per_day = market_data_cache.CreditLimiter(
        "twelve_data_day", max_calls=max(int(settings.get("max_credits_per_day", 800)), 1),
        per_seconds=86_400, cache_dir=cache_dir,
    )
    minute_remaining = per_minute.remaining()
    # Broad snapshot scans run before final candidate construction. Hold a
    # small slice of the 8/minute allowance for the later entry-quality read
    # of shortlisted signals. Explicit one-symbol timeframe calls may use it.
    if max_symbols is None:
        reserve = max(int(settings.get("reserved_credits_for_timeframes", 0)), 0)
        minute_remaining = max(minute_remaining - reserve, 0)
    allowed = min(max(requested_limit, 0), minute_remaining, per_day.remaining(), len(ordered))
    selected, skipped = ordered[:allowed], ordered[allowed:]
    if not selected:
        return {}, {"status": "budget_limited", "selected": [], "skipped": skipped,
                    "credits_used": 0, "error": "Twelve Data local credit limit reached"}
    # Reserve before the request. A failed request may still be counted by the provider.
    if not per_minute.consume(len(selected)) or not per_day.consume(len(selected)):
        return {}, {"status": "budget_limited", "selected": [], "skipped": ordered,
                    "credits_used": 0, "error": "Twelve Data local credit limit reached"}

    try:
        response = session.get(
            TWELVE_DATA_TIME_SERIES_URL,
            params={"symbol": ",".join(selected), "interval": interval,
                    "outputsize": int(outputsize), "order": "asc", "timezone": "America/New_York"},
            headers={"Authorization": f"apikey {key}"},
            timeout=float(settings.get("timeout_seconds", 15)),
        )
        response.raise_for_status()
        payloads = _twelve_payloads(response.json(), selected)
    except Exception as exc:
        return {}, {"status": "error", "selected": selected, "skipped": skipped,
                    "credits_used": len(selected), "error": f"Twelve Data: {exc}"}

    frames: dict[str, pd.DataFrame] = {}
    errors: list[str] = []
    for ticker in selected:
        item = payloads.get(ticker)
        if not item:
            errors.append(f"{ticker}: response missing")
            continue
        if str(item.get("status", "ok")).lower() == "error":
            errors.append(f"{ticker}: {item.get('message') or 'provider error'}")
            continue
        frame = _twelve_frame(item)
        if frame.empty:
            errors.append(f"{ticker}: no OHLCV bars")
            continue
        frames[ticker] = frame
        import time as _time
        _RAW_FRAME_CACHE[(ticker, interval.lower())] = (_time.monotonic(), frame.copy())
    status = "ok" if frames else "empty"
    return frames, {"status": status, "selected": selected, "skipped": skipped,
                    "credits_used": len(selected), "error": "; ".join(errors) or None}


def fetch_twelve_data_frame(cfg, ticker: str, *, interval: str, outputsize: int,
                            session=requests) -> pd.DataFrame | None:
    """One bounded frame for manual/multi-timeframe analysis."""
    import time as _time
    key = (str(ticker).upper(), interval.lower())
    cached = _RAW_FRAME_CACHE.get(key)
    if cached and _time.monotonic() - cached[0] <= 60.0:
        return cached[1].copy()
    frames, _ = fetch_twelve_data_frames(
        cfg, [ticker], interval=interval, outputsize=outputsize, session=session, max_symbols=1,
    )
    return frames.get(str(ticker).upper())


def shared_5m_frames(cfg, tickers: list[str], *, outputsize: int = 500,
                     yf_module=None) -> dict[str, pd.DataFrame]:
    """Return canonical 5m frames, reusing the broad-scan raw frame cache.

    Missing symbols are fetched together within the local Twelve Data credit
    guard. Yahoo is a one-shot fallback and is never presented as realtime.
    """
    import time as _time
    ordered = list(dict.fromkeys(str(value).upper() for value in tickers if value))
    output: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for ticker in ordered:
        cached = _RAW_FRAME_CACHE.get((ticker, "5min"))
        if cached and _time.monotonic() - cached[0] <= 60.0:
            output[ticker] = cached[1].copy()
        else:
            missing.append(ticker)
    if missing and getattr(cfg, "twelve_data_api_key", ""):
        frames, _ = fetch_twelve_data_frames(
            cfg, missing, interval="5min", outputsize=outputsize,
            max_symbols=len(missing),
        )
        output.update(frames)
        missing = [ticker for ticker in missing if ticker not in output]
    if missing:
        if yf_module is None:
            try:
                import yfinance as yf_module
            except Exception:
                yf_module = None
        if yf_module is not None:
            try:
                downloaded = yf_module.download(
                    tickers=missing, interval="5m", period="30d", auto_adjust=True,
                    prepost=False, progress=False, threads=True, group_by="ticker",
                    timeout=10,
                )
            except Exception:
                downloaded = pd.DataFrame()
            for ticker in missing:
                try:
                    if downloaded is None or downloaded.empty:
                        continue
                    if isinstance(downloaded.columns, pd.MultiIndex):
                        level0 = {str(value).upper() for value in downloaded.columns.get_level_values(0)}
                        frame = (downloaded[ticker] if ticker in level0
                                 else downloaded.xs(ticker, axis=1, level=1))
                    elif len(missing) == 1:
                        frame = downloaded
                    else:
                        continue
                    if frame is not None and not frame.empty:
                        frame = frame.rename(columns=str.lower)
                        frame.attrs.update({"source": "yfinance", "feed": "fallback"})
                        output[ticker] = frame
                        _RAW_FRAME_CACHE[(ticker, "5min")] = (_time.monotonic(), frame.copy())
                except Exception:
                    continue
    return output


def fetch_twelve_data(cfg, tickers: list[str], *, session=requests) -> dict[str, Any]:
    """Return 5-minute snapshots derived from Twelve Data's regular-session bars."""
    settings = _twelve_settings(cfg)
    frames, info = fetch_twelve_data_frames(
        cfg, tickers, interval=str(settings.get("interval", "5min")),
        outputsize=int(settings.get("outputsize", 500)), session=session,
    )
    snapshots: list[dict[str, Any]] = []
    for ticker, frame in frames.items():
        snapshot = _snapshot_from_frame(
            ticker, frame, source="twelve_data_intraday", feed="twelve_data_us_equities",
            realtime=True,
            min_comparison_sessions=int(settings.get("rvol_min_comparison_sessions", 1)),
        )
        if snapshot:
            snapshots.append(snapshot)
    return {**info, "snapshots": snapshots}


def _bars_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame([{
        "timestamp": row.get("t"), "Open": row.get("o"), "High": row.get("h"),
        "Low": row.get("l"), "Close": row.get("c"), "Volume": row.get("v"),
    } for row in rows])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).set_index("timestamp")
    # The latest minuteBar may repeat the final historical bar; one timestamp
    # must represent one interval for RVOL and aligned OHLCV calculations.
    return frame.loc[~frame.index.duplicated(keep="first")].sort_index()


def fetch_alpaca(cfg, tickers: list[str], *, session=requests,
                 now: datetime | None = None) -> list[dict[str, Any]]:
    if not alpaca_market_data.configured(cfg) or not tickers:
        return []
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    settings = cfg.intraday_data_cfg
    feed = alpaca_market_data.feed(cfg, settings)
    # Yahoo aliases and foreign symbols are not stock symbols on Alpaca. One
    # invalid symbol makes its entire multi-symbol request fail with HTTP 400.
    eligible = list(dict.fromkeys(
        ticker for ticker in tickers
        if re.fullmatch(r"[A-Z][A-Z0-9]*(?:[.-][A-Z0-9]+)?", ticker)
    ))
    if not eligible:
        return []
    bars: dict[str, list[dict[str, Any]]] = {ticker: [] for ticker in eligible}

    def request_with_symbol_recovery(path: str, params: dict[str, Any],
                                     symbols: list[str], timeout: float
                                     ) -> tuple[dict[str, Any], list[str]]:
        active = list(symbols)
        while active:
            params["symbols"] = ",".join(active)
            try:
                return alpaca_market_data.get_json(
                    cfg, path, params=params, session=session, timeout=timeout,
                ), active
            except requests.HTTPError as exc:
                response = exc.response
                message = response.text if response is not None else ""
                invalid = re.search(r"invalid symbol:\s*([A-Za-z0-9.^=/\-]+)", message)
                symbol = invalid.group(1).upper() if invalid else ""
                if response is None or response.status_code != 400 or symbol not in active:
                    raise
                active.remove(symbol)
                log.info("Alpaca rejected unsupported stock symbol %s", symbol)
        return {}, []

    # Alpaca pages are sorted by symbol and the 10,000-bar limit is shared
    # across the request, so bound each group to keep later symbols covered.
    for offset in range(0, len(eligible), 24):
        group = eligible[offset:offset + 24]
        params: dict[str, Any] = {
            "timeframe": str(settings.get("interval", "5Min")),
            "start": (now - timedelta(days=int(settings.get("lookback_days", 5)))).isoformat(),
            "end": now.isoformat(), "adjustment": "all", "feed": feed,
            "sort": "asc", "limit": 10000,
        }
        try:
            for _ in range(8):
                payload, group = request_with_symbol_recovery(
                    "/v2/stocks/bars", params, group, 30,
                )
                if not group:
                    break
                for ticker, rows in (payload.get("bars") or {}).items():
                    bars.setdefault(ticker.upper(), []).extend(rows or [])
                token = payload.get("next_page_token")
                if not token:
                    break
                params["page_token"] = token
            if not group:
                continue
            payload, _ = request_with_symbol_recovery(
                "/v2/stocks/snapshots", {"feed": feed}, group, 20,
            )
            for ticker, snapshot in payload.get("snapshots", payload).items():
                minute = (snapshot or {}).get("minuteBar")
                if minute:
                    bars.setdefault(ticker.upper(), []).append(minute)
        except Exception as exc:
            log.info("Alpaca intraday group unavailable: %s", exc)
    out: list[dict[str, Any]] = []
    for ticker in eligible:
        frame = _bars_frame(bars.get(ticker, []))
        if not frame.empty:
            import time as _time
            cached_frame = frame.copy()
            cached_frame.attrs.update({"source": "alpaca_intraday", "feed": feed})
            _RAW_FRAME_CACHE[(ticker, "5min")] = (_time.monotonic(), cached_frame)
        snapshot = _snapshot_from_frame(
            ticker, frame, source="alpaca_intraday",
            feed=feed, realtime=True,
        )
        if snapshot:
            out.append(snapshot)
    return out


def fetch_snapshots(cfg, tickers: list[str], *, now: datetime | None = None,
                    session=requests, yf_module=None) -> dict[str, Any]:
    settings = cfg.intraday_data_cfg
    if not settings.get("enabled", True):
        return {"status": "disabled", "provider": None, "snapshots": [], "error": None}
    tickers = list(dict.fromkeys(str(ticker).upper() for ticker in tickers))
    primary = str(settings.get("primary_provider", "twelve_data")).lower()
    errors: list[str] = []
    if primary == "twelve_data":
        twelve_tickers = [ticker for ticker in tickers if twelve_data_equity_symbol(ticker)]
        fallback_only = [ticker for ticker in tickers if ticker not in twelve_tickers]
        twelve = fetch_twelve_data(cfg, twelve_tickers, session=session)
        primary_snapshots = list(twelve.get("snapshots") or [])
        covered = {str(item.get("ticker") or "").upper() for item in primary_snapshots}
        missing = [ticker for ticker in tickers if ticker not in covered]
        if primary_snapshots and not missing:
            return {"status": "ok", "provider": "twelve_data", "snapshots": primary_snapshots,
                    "error": twelve.get("error"), "credits_used": twelve.get("credits_used", 0),
                    "skipped_primary_tickers": twelve.get("skipped", [])}
        if twelve.get("error") and twelve_tickers:
            errors.append(str(twelve["error"]))
        if primary_snapshots:
            # Keep verified Twelve Data bars for the high-priority portion,
            # then fill only the untouched/missing symbols from the fallback.
            try:
                fallback = fetch_yfinance(cfg, missing, yf_module=yf_module)
                return {"status": "ok", "provider": "twelve_data+yfinance",
                        "snapshots": primary_snapshots + fallback,
                        "error": "; ".join(errors) or None,
                        "credits_used": twelve.get("credits_used", 0),
                        "skipped_primary_tickers": (list(twelve.get("skipped", []))
                                                    + fallback_only)}
            except Exception as exc:
                errors.append(f"yfinance: {exc}")
                return {"status": "ok", "provider": "twelve_data", "snapshots": primary_snapshots,
                    "error": "; ".join(errors), "credits_used": twelve.get("credits_used", 0),
                    "skipped_primary_tickers": (list(twelve.get("skipped", []))
                                                + fallback_only)}
        # No Twelve Data bars were available. Continue to yfinance below.
    if primary == "alpaca":
        primary_snapshots: list[dict[str, Any]] = []
        try:
            primary_snapshots = fetch_alpaca(cfg, tickers, session=session, now=now)
            if not primary_snapshots:
                errors.append("Alpaca returned no snapshots")
        except Exception as exc:
            errors.append(f"Alpaca: {exc}")
            log.info("Alpaca intraday unavailable: %s", exc)
        covered = {str(item.get("ticker") or "").upper() for item in primary_snapshots}
        missing = [ticker for ticker in tickers if ticker not in covered]
        if not missing:
            return {"status": "ok", "provider": "alpaca", "snapshots": primary_snapshots,
                    "error": "; ".join(errors) or None}

        # Alpaca IEX is the fast primary source.  A partial entitlement or an
        # unavailable IEX symbol must not erase the independent 5-minute
        # coverage already supplied by Twelve Data.
        twelve_tickers = [ticker for ticker in missing if twelve_data_equity_symbol(ticker)]
        twelve = fetch_twelve_data(cfg, twelve_tickers, session=session) if twelve_tickers else {
            "snapshots": [], "error": None, "credits_used": 0, "skipped": [],
        }
        twelve_snapshots = list(twelve.get("snapshots") or [])
        covered.update(str(item.get("ticker") or "").upper() for item in twelve_snapshots)
        missing = [ticker for ticker in tickers if ticker not in covered]
        if twelve.get("error"):
            errors.append(f"Twelve Data: {twelve['error']}")
        combined = primary_snapshots + twelve_snapshots
        if combined and not missing:
            return {
                "status": "ok", "provider": "alpaca+twelve_data", "snapshots": combined,
                "error": "; ".join(errors) or None,
                "credits_used": twelve.get("credits_used", 0),
                "skipped_primary_tickers": twelve.get("skipped", []),
            }
        if combined:
            try:
                fallback = fetch_yfinance(cfg, missing, yf_module=yf_module)
            except Exception as exc:
                errors.append(f"yfinance: {exc}")
                fallback = []
            return {
                "status": "ok", "provider": "alpaca+twelve_data+yfinance",
                "snapshots": combined + fallback,
                "error": "; ".join(errors) or None,
                "credits_used": twelve.get("credits_used", 0),
                "skipped_primary_tickers": twelve.get("skipped", []),
            }
    try:
        snapshots = fetch_yfinance(cfg, tickers, yf_module=yf_module)
        return {"status": "ok" if snapshots else "empty", "provider": "yfinance",
                "snapshots": snapshots, "error": "; ".join(errors) or None}
    except Exception as exc:
        errors.append(f"yfinance: {exc}")
        return {"status": "error", "provider": None, "snapshots": [],
                "error": "; ".join(errors)}
