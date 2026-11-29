"""Live Quote Cross-Check (Batch 17) — Finnhub /quote (confirmed live: free
tier serves a real-time snapshot, NOT historical candles — see
services/short_interest.py-style module docstring convention) compared
against the yfinance-derived Quote.price already used everywhere else in
this project, to detect stale or conflicting price data before it reaches
an entry-timing recommendation.

Deliberately separate from services/data_quality.py's existing freshness
guard. A rule candidate may reach this cross-check, but speculative signal
construction calls it before setup classification, precise levels, RVOL,
chase risk, or ARMED WATCH persistence. A stale/conflicting result therefore
produces only a deduplicated DATA_BLOCKED notice, never a current trade plan.
"""
from __future__ import annotations

from datetime import datetime, time, timezone
from pathlib import Path
from typing import Any

import requests

from services import alpaca_market_data, market_data_cache
from services.data_quality import NY_TZ, parse_timestamp

FINNHUB_QUOTE_URL = "https://finnhub.io/api/v1/quote"


def fetch_alpaca_quote(cfg, ticker: str, *, session=requests,
                       timeout: float = 10.0) -> dict[str, Any]:
    """Fetch a read-only Alpaca IEX snapshot for a U.S. equity.

    This is intentionally a market-data call, never a paper-account or order
    call.  The caller still cross-checks it with the independent Finnhub feed
    when available.
    """
    if not alpaca_market_data.configured(cfg):
        return {"status": "unconfigured", "price": None, "timestamp": None,
                "feed": None, "error": None}
    try:
        feed = alpaca_market_data.feed(cfg)
        payload = alpaca_market_data.get_json(
            cfg, f"/v2/stocks/{str(ticker).upper()}/snapshot",
            params={"feed": feed}, session=session, timeout=timeout,
        )
        trade = payload.get("latestTrade") or {}
        minute = payload.get("minuteBar") or {}
        daily = payload.get("dailyBar") or {}
        price = trade.get("p") if trade.get("p") is not None else minute.get("c")
        timestamp_value = trade.get("t") or minute.get("t") or daily.get("t")
        timestamp = parse_timestamp(timestamp_value)
        if price is None or timestamp is None:
            return {"status": "empty", "price": None, "timestamp": None,
                    "feed": feed, "error": None}
        return {
            "status": "ok", "price": float(price),
            "timestamp": int(timestamp.astimezone(timezone.utc).timestamp()),
            "high": daily.get("h"), "low": daily.get("l"), "open": daily.get("o"),
            "prev_close": (payload.get("prevDailyBar") or {}).get("c"),
            "feed": feed, "error": None,
        }
    except Exception as exc:
        return {"status": "error", "price": None, "timestamp": None,
                "feed": alpaca_market_data.feed(cfg), "error": str(exc)}


def fetch_finnhub_quote(cfg, ticker: str, *, session=requests, timeout: float = 10.0,
                        cache_dir: Path | None = None,
                        include_cache_metadata: bool = False) -> dict[str, Any]:
    """Real-time quote snapshot only (confirmed live: /stock/candle returns
    403 on the free tier, /quote does not). Fails open — never raises.

    `cache_dir` (Batch 18.4): opt-in shared cache + rate limit — None (the
    default) preserves the exact pre-Batch-18 behavior (always a fresh
    network call), unaffected for every existing caller/test. Passing a
    real cache_dir (as _make_speculative_signal now does) reuses a quote
    fetched by ANY caller (automated pipeline, manual chat, or a different
    pipeline stage) within `live_quote.cache_ttl_seconds` (default 45s,
    at/below classify_freshness's own FRESH cutoff so caching itself never
    becomes a source of staleness), and caps real Finnhub calls to
    `live_quote.rate_limit.max_calls` per `rate_limit.per_seconds`."""
    key = getattr(cfg, "finnhub_api_key", "") or ""
    if not key:
        return {"status": "unconfigured", "price": None, "timestamp": None, "error": None}

    def _do_fetch() -> dict[str, Any]:
        if cache_dir is not None:
            rl_cfg = cfg.strategy.get("live_quote", {}).get("rate_limit", {})
            limiter = market_data_cache.RateLimiter(
                "finnhub", max_calls=int(rl_cfg.get("max_calls", 50)),
                per_seconds=float(rl_cfg.get("per_seconds", 60)), cache_dir=cache_dir)
            if not limiter.allow():
                return {"status": "rate_limited", "price": None, "timestamp": None, "error": None}
        try:
            r = session.get(FINNHUB_QUOTE_URL, params={"symbol": ticker, "token": key}, timeout=timeout)
            r.raise_for_status()
            data = r.json()
        except Exception as exc:
            return {"status": "error", "price": None, "timestamp": None, "error": str(exc)}
        price = data.get("c")
        ts = data.get("t")
        if not price:
            return {"status": "empty", "price": None, "timestamp": None, "error": None}
        return {
            "status": "ok", "price": float(price), "timestamp": int(ts) if ts else None,
            "high": data.get("h"), "low": data.get("l"), "open": data.get("o"),
            "prev_close": data.get("pc"), "error": None,
        }

    if cache_dir is None:
        value = _do_fetch()
        return ({**value, "cache_hit": False, "cache_created_at": None}
                if include_cache_metadata else value)
    ttl = float(cfg.strategy.get("live_quote", {}).get("cache_ttl_seconds", 45))
    value, metadata = market_data_cache.cached_call(
        f"finnhub_quote_{ticker.upper()}", ttl, _do_fetch, cache_dir=cache_dir,
        return_metadata=True,
    )
    return {**value, **metadata} if include_cache_metadata else value


def classify_freshness(data_age_seconds: float | None, cfg) -> str:
    """FRESH/DELAYED/STALE — config-driven thresholds (default: <=60s
    FRESH, <=900s DELAYED, older or unknown age STALE)."""
    thresholds = cfg.strategy.get("live_quote", {}).get("freshness_seconds", {})
    fresh_max = float(thresholds.get("fresh_max", 60))
    delayed_max = float(thresholds.get("delayed_max", 900))
    if data_age_seconds is None:
        return "STALE"
    if data_age_seconds <= fresh_max:
        return "FRESH"
    if data_age_seconds <= delayed_max:
        return "DELAYED"
    return "STALE"


def market_session(now: datetime | None = None) -> str:
    """PRE_MARKET / REGULAR / AFTER_HOURS / CLOSED (ET). Extends
    data_quality.market_open()'s plain open/closed boolean with the two
    extended-hours states most US brokers distinguish: 4:00-9:30 pre,
    16:00-20:00 after. Weekends always CLOSED (no holiday calendar —
    same scope limitation data_quality.market_open() already has)."""
    now = now or datetime.now(NY_TZ)
    et = now.astimezone(NY_TZ) if now.tzinfo else now.replace(tzinfo=NY_TZ)
    if et.weekday() >= 5:
        return "CLOSED"
    t = et.time()
    if time(4, 0) <= t < time(9, 30):
        return "PRE_MARKET"
    if time(9, 30) <= t <= time(16, 0):
        return "REGULAR"
    if time(16, 0) < t <= time(20, 0):
        return "AFTER_HOURS"
    return "CLOSED"


def detect_conflict(finnhub_price: float | None, yfinance_price: float | None, cfg) -> dict | None:
    """Flags a conflict when the two independent sources disagree beyond a
    threshold (default 2%, config-driven) — None means no conflict OR one
    side is unavailable (can't compare against nothing)."""
    if finnhub_price is None or yfinance_price is None or yfinance_price == 0:
        return None
    divergence_pct = abs(finnhub_price - yfinance_price) / yfinance_price * 100.0
    threshold = float(cfg.strategy.get("live_quote", {}).get("conflict_threshold_pct", 2.0))
    if divergence_pct <= threshold:
        return None
    return {"finnhub_price": finnhub_price, "yfinance_price": yfinance_price,
           "divergence_pct": round(divergence_pct, 2), "threshold_pct": threshold}


def build_live_quote_context(cfg, ticker: str, yfinance_price: float | None,
                             *, session=requests, now: datetime | None = None,
                             cache_dir: Path | None = None,
                             yfinance_as_of: Any = None,
                             yfinance_source: str = "yfinance") -> dict[str, Any]:
    """Bundles source/timestamp/data_age_seconds/session/freshness/conflict
    into one dict for TradeSignal. Fails open: Finnhub down or unconfigured
    never blocks the pipeline — degrades to source='yfinance', age unknown
    (STALE, the conservative default) rather than fabricating a fresh age
    from a fetch that didn't actually happen. `cache_dir` (Batch 18.4):
    forwarded to fetch_finnhub_quote — see that function's docstring."""
    now_utc = (now or datetime.now(timezone.utc))
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    alpaca = fetch_alpaca_quote(cfg, ticker, session=session)
    fh = fetch_finnhub_quote(
        cfg, ticker, session=session, cache_dir=cache_dir,
        include_cache_metadata=True,
    )
    yf_timestamp = None
    yf_age_seconds = None
    if yfinance_as_of:
        parsed = parse_timestamp(yfinance_as_of)
        if parsed is not None:
            yf_timestamp = int(parsed.astimezone(timezone.utc).timestamp())
            yf_age_seconds = max((now_utc - parsed.astimezone(timezone.utc)).total_seconds(), 0.0)

    if alpaca["status"] == "ok" and alpaca["timestamp"]:
        alpaca_age_seconds = max((now_utc - datetime.fromtimestamp(
            alpaca["timestamp"], tz=timezone.utc)).total_seconds(), 0.0)
    else:
        alpaca_age_seconds = None
    if fh["status"] == "ok" and fh["timestamp"]:
        quote_dt = datetime.fromtimestamp(fh["timestamp"], tz=timezone.utc)
        finnhub_age_seconds = max((now_utc - quote_dt).total_seconds(), 0.0)
    else:
        finnhub_age_seconds = None

    # A newer external price wins over a stale quote response.  In
    # particular, this prevents last regular-session Finnhub data from
    # "conflicting" with a genuine current premarket/after-hours bar.
    alpaca_freshness = classify_freshness(alpaca_age_seconds, cfg)
    finnhub_freshness = classify_freshness(finnhub_age_seconds, cfg)
    yfinance_freshness = classify_freshness(yf_age_seconds, cfg)
    use_alpaca = (
        alpaca["status"] == "ok"
        and alpaca_freshness in {"FRESH", "DELAYED"}
        and (finnhub_freshness == "STALE"
             or finnhub_age_seconds is None
             or alpaca_age_seconds is not None and alpaca_age_seconds <= finnhub_age_seconds)
    )
    use_yfinance = (
        yfinance_price is not None
        and yfinance_freshness in {"FRESH", "DELAYED"}
        and alpaca_freshness == "STALE"
        and finnhub_freshness == "STALE"
    )
    if use_alpaca:
        source = "alpaca"
        live_price = alpaca["price"]
        timestamp = alpaca["timestamp"]
        age_seconds = alpaca_age_seconds
    elif use_yfinance:
        source = yfinance_source
        live_price = yfinance_price
        timestamp = yf_timestamp
        age_seconds = yf_age_seconds
    elif fh["status"] == "ok" and fh["timestamp"]:
        source = "finnhub"
        live_price = fh["price"]
        timestamp = fh["timestamp"]
        age_seconds = finnhub_age_seconds
    else:
        source = yfinance_source
        live_price = yfinance_price
        timestamp = yf_timestamp
        age_seconds = yf_age_seconds
    conflict = (
        detect_conflict(fh.get("price"), yfinance_price, cfg)
        if fh["status"] == "ok" and finnhub_freshness == "FRESH"
        # Legacy callers did not supply a yfinance timestamp. Preserve their
        # established cross-check behavior; timestamp-aware callers get the
        # stricter freshness-aware comparison above.
        and (yfinance_as_of is None or yfinance_freshness == "FRESH")
        else None
    )
    return {
        "source": source, "live_price": live_price,
        "timestamp": timestamp, "data_age_seconds": age_seconds,
        "session": market_session(now_utc.astimezone(NY_TZ)),
        "freshness": classify_freshness(age_seconds, cfg),
        "conflict": conflict,
        "cache_hit": bool(fh.get("cache_hit", False)),
        "cache_created_at": fh.get("cache_created_at"),
        "cache_age_seconds": fh.get("cache_age_seconds"),
        "fallback_used": source not in {"alpaca", "finnhub"},
        "fetch_status": fh.get("status"),
        "alpaca_status": alpaca.get("status"),
        "alpaca_feed": alpaca.get("feed"),
    }
