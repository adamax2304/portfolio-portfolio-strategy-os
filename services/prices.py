"""Price pipeline with fallback + cache (ТЗ §11).

Order: Alpaca IEX -> yfinance -> stooq CSV -> alpha_vantage free tier.
If ALL sources fail for a ticker: return an ok=False Quote, log, and let the
caller skip that ticker WITHOUT blocking the whole run (§19 step 4a).

Cache: cache/<TICKER>.json holds the close series + fundamentals + fetched_at.
Reused while younger than data_source_resilience.cache_ttl_hours.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
import io
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from app.config import CACHE_DIR
from services import alpaca_market_data, technicals

log = logging.getLogger("prices")


def _market_age_minutes(value: Any, now: datetime | None = None) -> float | None:
    """Age of the latest market observation, not cache-fetch time."""
    if value in (None, ""):
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        observed = datetime.fromisoformat(text)
        if len(text) <= 10:
            observed = observed.replace(hour=16, tzinfo=ZoneInfo("America/New_York"))
    except ValueError:
        try:
            observed = datetime.strptime(text[:10], "%Y-%m-%d").replace(
                hour=16, tzinfo=ZoneInfo("America/New_York")
            )
        except ValueError:
            return None
    if observed.tzinfo is None:
        observed = observed.replace(tzinfo=ZoneInfo("America/New_York"))
    current = now or datetime.now(ZoneInfo("UTC"))
    return round(max((current.astimezone(ZoneInfo("UTC"))
                      - observed.astimezone(ZoneInfo("UTC"))).total_seconds() / 60.0, 0.0), 1)


@dataclass
class Quote:
    ticker: str
    ok: bool = False
    source: str = ""
    as_of: str = ""
    market_as_of: str = ""
    source_checked_at: str = ""
    feed: str = ""
    market_session: str = ""
    price_adjustment: str = ""
    is_realtime: bool = False
    data_age_minutes: float | None = None
    price: float | None = None
    high_52w: float | None = None
    low_52w: float | None = None
    rsi: float | None = None
    weekly_rsi: float | None = None
    ma20: float | None = None
    ma50: float | None = None
    ma200: float | None = None
    drawdown_pct: float | None = None
    return_20d_pct: float | None = None  # Relative Strength input (services/relative_strength.py)
    return_3m_pct: float | None = None
    return_6m_pct: float | None = None
    return_1y_pct: float | None = None
    market_cap: float | None = None
    forward_pe: float | None = None
    metadata_source: str = ""
    metadata_as_of: str = ""
    beta: float | None = None
    volume: float | None = None
    avg_volume_20d: float | None = None
    volume_ratio: float | None = None       # latest / avg_volume_20d
    avg_dollar_volume: float | None = None  # avg_volume_20d * price — liquidity proxy
    industry: str | None = None
    business_description: str | None = None

    atr: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class PriceProvider:
    def __init__(self, alpha_vantage_key: str = "", cache_ttl_hours: float = 12.0,
                 cache_dir: Path = CACHE_DIR, cfg: Any | None = None):
        self.av_key = alpha_vantage_key
        self.ttl = timedelta(hours=cache_ttl_hours)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self._tokenized_market = None

    # --- public ------------------------------------------------------------
    def get_quote(self, ticker: str, use_cache: bool = True,
                  include_metadata: bool = True) -> Quote:
        ticker = ticker.upper()
        include_metadata = include_metadata and self._company_metadata_applicable(ticker)
        tokenized = self._tokenized_quote(ticker, use_cache=use_cache)
        if tokenized is not None:
            return tokenized
        payload = self._from_cache(ticker) if use_cache else None
        if payload is None:
            payload = self._fetch(ticker, include_metadata=include_metadata)
            if payload is not None:
                if include_metadata and (
                        "market_cap" not in payload
                        or "industry" not in payload
                        or (payload.get("forward_pe") is not None
                            and not payload.get("metadata_source"))):
                    # Alpaca supplies the fast, adjusted OHLCV series.  Company
                    # metadata remains a separate, lower-frequency concern.
                    payload = self._enrich_cached_metadata(ticker, payload)
                self._to_cache(ticker, payload)
        elif include_metadata and (
                payload.get("metadata_skipped")
                or "market_cap" not in payload
                or "industry" not in payload
                or "business_description" not in payload
                or (payload.get("forward_pe") is not None
                    and not payload.get("metadata_source"))):
            payload = self._enrich_cached_metadata(ticker, payload)
        if payload is None:
            log.warning("all price sources failed for %s — skipping", ticker)
            return Quote(ticker=ticker, ok=False)

        close = self._closes_to_series(payload["closes"])
        ind = technicals.compute_all(close)
        atr_value = None
        if payload.get("highs") and payload.get("lows"):
            high = self._closes_to_series(payload["highs"])
            low = self._closes_to_series(payload["lows"])
            common = close.index.intersection(high.index).intersection(low.index)
            if len(common) >= 15:
                atr_value = technicals.atr(high.loc[common], low.loc[common], close.loc[common])

        vol_ratio = avg_vol = dollar_vol = latest_vol = None
        volumes = payload.get("volumes")
        if volumes:
            vol_series = self._closes_to_series(volumes)
            avg_vol = technicals.avg_volume(vol_series)
            vol_ratio = technicals.volume_ratio(vol_series)
            latest_vol = float(vol_series.iloc[-1]) if not vol_series.empty else None
            if avg_vol is not None and ind.get("price") is not None:
                dollar_vol = round(avg_vol * ind["price"], 2)

        live_trade = None
        if not use_cache and payload.get("source") == "alpaca_daily":
            live_trade = self._alpaca_latest_trade(ticker, feed=str(payload.get("feed") or "iex"))
            if live_trade:
                ind["price"] = live_trade["price"]
                high_52w = ind.get("high_52w")
                if high_52w:
                    ind["drawdown_pct"] = round((live_trade["price"] / high_52w - 1) * 100, 2)

        def period_return(sessions: int) -> float | None:
            if len(close) <= sessions or float(close.iloc[-sessions - 1]) == 0:
                return None
            return round((float(close.iloc[-1]) / float(close.iloc[-sessions - 1]) - 1) * 100, 2)

        return Quote(
            ticker=ticker,
            ok=ind["price"] is not None,
            source="alpaca_latest_trade" if live_trade else payload.get("source", ""),
            as_of=live_trade["checked_at"] if live_trade else payload.get("fetched_at", ""),
            market_as_of=live_trade["timestamp"] if live_trade else payload.get("market_as_of", ""),
            source_checked_at=live_trade["checked_at"] if live_trade else payload.get("fetched_at", ""),
            feed=payload.get("feed", ""),
            market_session=live_trade["session"] if live_trade else payload.get("market_session", ""),
            price_adjustment="current_split_basis" if live_trade else payload.get("price_adjustment", ""),
            data_age_minutes=_market_age_minutes(
                live_trade["timestamp"] if live_trade else payload.get("market_as_of")
            ),
            market_cap=payload.get("market_cap"),
            forward_pe=payload.get("forward_pe"),
            metadata_source=payload.get("metadata_source", ""),
            metadata_as_of=payload.get("metadata_as_of", ""),
            beta=payload.get("beta"),
            industry=payload.get("industry"),
            business_description=payload.get("business_description"),
            volume=latest_vol,
            avg_volume_20d=avg_vol,
            volume_ratio=vol_ratio,
            avg_dollar_volume=dollar_vol,
            return_3m_pct=period_return(63),
            return_6m_pct=period_return(126),
            return_1y_pct=period_return(252),
            atr=atr_value,
            **ind,
        )

    def _company_metadata_applicable(self, ticker: str) -> bool:
        """Company profile and forward-P/E fields do not apply to funds."""
        if self.cfg is None:
            return True
        symbol = str(ticker or "").upper()
        configured_funds: set[str] = set()
        etf_tickers = getattr(self.cfg, "etf_tickers", None)
        if callable(etf_tickers):
            configured_funds.update(etf_tickers())
        strategy = getattr(self.cfg, "strategy", {}) or {}
        configured_funds.update(
            str(value).upper() for value in (
                strategy.get("issuer_taxonomy", {}).get("fund_classifications", {})
                or {}
            )
        )
        return symbol not in configured_funds

    def _tokenized_quote(self, ticker: str, *, use_cache: bool) -> Quote | None:
        """Route only explicitly-declared tokenized assets away from equity APIs."""
        if self.cfg is None:
            return None
        from services import tokenized_assets
        if not tokenized_assets.is_configured_asset(self.cfg, ticker):
            return None
        if self._tokenized_market is None:
            self._tokenized_market = tokenized_assets.TokenizedMarketData(self.cfg)
        return self._tokenized_market.get_quote(ticker, use_cache=use_cache)

    def get_ohlc_history(self, ticker: str, use_cache: bool = True) -> pd.DataFrame | None:
        """Full OHLCV history (Module 16) from the SAME cached payload
        get_quote() already fetches — no new network call, no new cache
        file. Returns None when opens/highs/lows weren't captured (e.g. a
        stale cache entry from before this was added, or a source that
        never provided them) so callers degrade gracefully rather than
        building indicators off partial candles."""
        ticker = ticker.upper()
        payload = self._from_cache(ticker) if use_cache else None
        if payload is None:
            payload = self._fetch(ticker, include_metadata=False)
            if payload is not None:
                self._to_cache(ticker, payload)
        if not payload or not payload.get("opens") or not payload.get("highs") or not payload.get("lows"):
            return None
        df = pd.DataFrame({
            "open": self._closes_to_series(payload["opens"]),
            "high": self._closes_to_series(payload["highs"]),
            "low": self._closes_to_series(payload["lows"]),
            "close": self._closes_to_series(payload["closes"]),
            "volume": self._closes_to_series(payload.get("volumes") or {}),
        })
        return df.dropna(subset=["open", "high", "low", "close"])

    def get_quotes(self, tickers: list[str], use_cache: bool = True, *,
                   max_workers: int | None = None,
                   deadline_seconds: float | None = None,
                   include_metadata: bool | None = None) -> dict[str, Quote]:
        """Fetch a quote set without letting one slow symbol serialize a scan.

        ``deadline_seconds`` is intentionally a data-coverage budget, not a
        market-data fallback: unfinished symbols return an explicit unusable
        quote and can be retried from cache/provider on the next cycle. This
        lets a full MEXC universe scan finish its current candidates rather
        than falsely reporting that the entire market had no setups.
        """
        started = time.monotonic()
        out: dict[str, Quote] = {}
        ordered = list(dict.fromkeys(x.upper() for x in tickers))
        threshold = 25
        configured_workers = 8
        if self.cfg is not None:
            threshold = max(int(self.cfg.strategy.get("strategic_universe", {}).get(
                "bulk_skip_metadata_threshold", 25
            )), 1)
            configured_workers = max(int(self.cfg.strategy.get("strategic_universe", {}).get(
                "bulk_quote_max_workers", 8
            ) or 8), 1)
        fetch_metadata = (
            len(ordered) < threshold if include_metadata is None
            else bool(include_metadata)
        )
        workers = max(int(max_workers if max_workers is not None else configured_workers), 1)
        if (use_cache and len(ordered) >= threshold and self.cfg is not None
                and alpaca_market_data.configured(self.cfg)):
            missing = [ticker for ticker in ordered
                       if self._alpaca_eligible_equity(ticker)
                       and self._from_cache(ticker) is None]
            if len(missing) >= 8:
                prefetch_budget = (None if deadline_seconds is None else min(
                    30.0, max(float(deadline_seconds) * 0.4, 0.1)
                ))
                self._prefetch_alpaca_batches(
                    missing, max_workers=min(workers, 6),
                    deadline_seconds=prefetch_budget,
                )

        def _fetch_one(ticker: str) -> Quote:
            try:
                return self.get_quote(
                    ticker, use_cache=use_cache, include_metadata=fetch_metadata
                )
            except Exception as exc:  # never let one ticker kill the run
                log.exception("quote failed for %s: %s", ticker, exc)
                return Quote(ticker=ticker, ok=False)

        remaining_deadline = (None if deadline_seconds is None else max(
            float(deadline_seconds) - (time.monotonic() - started), 0.1
        ))
        if len(ordered) <= 1 or workers == 1:
            for ticker in ordered:
                out[ticker] = _fetch_one(ticker)
            return out

        executor = ThreadPoolExecutor(
            max_workers=min(workers, len(ordered)), thread_name_prefix="price-bulk"
        )
        futures = {executor.submit(_fetch_one, ticker): ticker for ticker in ordered}
        try:
            if remaining_deadline is None:
                completed = set(futures)
                pending = set()
            else:
                completed, pending = wait(
                    futures, timeout=remaining_deadline
                )
            for future in completed:
                ticker = futures[future]
                try:
                    out[ticker] = future.result()
                except Exception as exc:  # defensive: worker already catches
                    log.exception("bulk quote worker failed for %s: %s", ticker, exc)
                    out[ticker] = Quote(ticker=ticker, ok=False)
            for future in pending:
                ticker = futures[future]
                future.cancel()
                quote = Quote(ticker=ticker, ok=False)
                quote.quote_unavailable_reason = (
                    "bulk market-data deadline reached before this symbol completed"
                )
                quote.data_coverage_status = "DEFERRED_PROVIDER_RETRY"
                out[ticker] = quote
        finally:
            # Do not make a caller wait for a slow third-party request after
            # its coverage deadline. Pending workers are never used as data.
            executor.shutdown(wait=remaining_deadline is None, cancel_futures=True)
        return {ticker: out.get(ticker, Quote(ticker=ticker, ok=False)) for ticker in ordered}

    def _prefetch_alpaca_batches(self, tickers: list[str], *, max_workers: int,
                                 deadline_seconds: float | None) -> None:
        """Warm the ordinary quote cache with a bounded number of IEX calls."""
        now = datetime.now(timezone.utc)
        groups = [tickers[index:index + 12] for index in range(0, len(tickers), 12)]

        def fetch_group(group: list[str]) -> dict[str, dict]:
            params: dict[str, Any] = {
                "timeframe": "1Day",
                "start": (now - timedelta(days=760)).isoformat(),
                "end": now.isoformat(), "adjustment": "all",
                "feed": alpaca_market_data.feed(self.cfg),
                "sort": "asc", "limit": 10000,
            }
            provider_to_original = {
                self._alpaca_symbol(ticker): ticker for ticker in group
            }
            rows: dict[str, list[dict[str, Any]]] = {ticker: [] for ticker in group}
            active = list(provider_to_original)
            for _ in range(4):
                while active:
                    params["symbols"] = ",".join(active)
                    try:
                        response = alpaca_market_data.get_json(
                            self.cfg, "/v2/stocks/bars", params=params, timeout=20,
                        )
                        break
                    except requests.HTTPError as exc:
                        body = exc.response.text if exc.response is not None else ""
                        invalid = re.search(r"invalid symbol:\s*([A-Za-z0-9.^=/\-]+)", body)
                        symbol = invalid.group(1).upper() if invalid else ""
                        if (exc.response is None or exc.response.status_code != 400
                                or symbol not in active):
                            raise
                        active.remove(symbol)
                        original = provider_to_original.pop(symbol, None)
                        if original:
                            rows.pop(original, None)
                        params.pop("page_token", None)
                        log.info("Alpaca rejected unsupported stock symbol %s", symbol)
                if not active:
                    break
                for provider_symbol, bars in (response.get("bars") or {}).items():
                    original = provider_to_original.get(provider_symbol.upper())
                    if original in rows:
                        rows[original].extend(bars or [])
                token = response.get("next_page_token")
                if not token:
                    break
                params["page_token"] = token
            return {ticker: payload for ticker, bars in rows.items()
                    if (payload := self._alpaca_payload_from_rows(
                        bars, now=now, feed=alpaca_market_data.feed(self.cfg)
                    )) is not None}

        executor = ThreadPoolExecutor(
            max_workers=min(max_workers, len(groups)), thread_name_prefix="alpaca-batch"
        )
        futures = [executor.submit(fetch_group, group) for group in groups]
        try:
            completed, pending = wait(futures, timeout=deadline_seconds)
            for future in completed:
                try:
                    for ticker, payload in future.result().items():
                        self._to_cache(ticker, payload)
                except Exception as exc:
                    log.info("Alpaca batch history unavailable: %s", exc)
            if pending:
                log.warning("Alpaca batch history deferred for %d group(s)", len(pending))
        finally:
            executor.shutdown(wait=deadline_seconds is None, cancel_futures=True)

    # --- cache -------------------------------------------------------------
    def _cache_path(self, ticker: str) -> Path:
        return self.cache_dir / f"{ticker}.json"

    def _from_cache(self, ticker: str) -> dict | None:
        path = self._cache_path(ticker)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            fetched = datetime.fromisoformat(payload["fetched_at"])
            now = datetime.now(fetched.tzinfo) if fetched.tzinfo else datetime.now()
            if now - fetched > self.ttl:
                return None
            return payload
        except Exception:
            return None

    def _to_cache(self, ticker: str, payload: dict) -> None:
        try:
            self._cache_path(ticker).write_text(
                json.dumps(payload), encoding="utf-8"
            )
        except Exception as exc:  # cache write must never be fatal
            log.warning("cache write failed for %s: %s", ticker, exc)

    @staticmethod
    def _closes_to_series(closes: dict[str, float]) -> pd.Series:
        s = pd.Series(closes, dtype="float64")
        s.index = pd.to_datetime(s.index)
        return s.sort_index()

    # --- fetch with fallback ----------------------------------------------
    def _fetch(self, ticker: str, *, include_metadata: bool = True) -> dict | None:
        fetchers = (
            lambda value: self._fetch_alpaca(value, include_metadata=include_metadata),
            lambda value: self._fetch_yfinance(value, include_metadata=include_metadata),
            self._fetch_stooq,
            self._fetch_alpha_vantage,
        )
        for fn in fetchers:
            try:
                payload = fn(ticker)
                if payload and payload.get("closes"):
                    return payload
            except Exception as exc:
                log.info("%s failed for %s: %s", fn.__name__, ticker, exc)
        return None

    @staticmethod
    def _alpaca_eligible_equity(ticker: str) -> bool:
        """Avoid spending a U.S.-equity Alpaca request on provider aliases."""
        return bool(re.fullmatch(r"[A-Z]{1,5}(?:-[A-Z])?", str(ticker or "").upper()))

    @staticmethod
    def _alpaca_symbol(ticker: str) -> str:
        """Translate Yahoo-style US class shares to Alpaca's dot notation."""
        value = str(ticker or "").upper()
        if re.fullmatch(r"[A-Z]{1,4}-[A-Z]", value):
            return value.replace("-", ".")
        return value

    def _alpaca_latest_trade(self, ticker: str, *, feed: str) -> dict[str, Any] | None:
        if self.cfg is None or not alpaca_market_data.configured(self.cfg):
            return None
        try:
            provider_ticker = self._alpaca_symbol(ticker)
            payload = alpaca_market_data.get_json(
                self.cfg, f"/v2/stocks/{provider_ticker}/trades/latest",
                params={"feed": feed}, timeout=8,
            )
            return self._parse_latest_trade(payload.get("trade") or {})
        except (TypeError, ValueError, OverflowError, KeyError) as exc:
            log.info("Alpaca latest trade invalid for %s: %s", ticker, exc)
        except Exception as exc:
            log.info("Alpaca latest trade unavailable for %s: %s", ticker, exc)
        return None

    @staticmethod
    def _parse_latest_trade(trade: dict[str, Any]) -> dict[str, Any] | None:
        try:
            observed = pd.to_datetime(trade.get("t"), utc=True)
            price = float(trade.get("p"))
            if pd.isna(observed) or price <= 0 or observed > pd.Timestamp.now(tz="UTC"):
                return None
            local = observed.tz_convert("America/New_York")
            regular = (local.hour, local.minute) >= (9, 30) and (local.hour, local.minute) < (16, 0)
            return {"price": price, "timestamp": observed.isoformat(),
                    "session": "regular_trade" if regular else "extended_trade",
                    "checked_at": datetime.now(timezone.utc).isoformat()}
        except (TypeError, ValueError, OverflowError, KeyError):
            return None

    def refresh_quotes_with_latest_trades(self, quotes: dict[str, Quote],
                                          tickers: list[str]) -> dict[str, Quote]:
        """Upgrade selected research candidates with exact-time IEX trades."""
        if self.cfg is None or not alpaca_market_data.configured(self.cfg):
            return quotes
        eligible = list(dict.fromkeys(ticker.upper() for ticker in tickers
            if self._alpaca_eligible_equity(ticker)
            and (quote := quotes.get(ticker.upper())) is not None
            and quote.ok and quote.source == "alpaca_daily"))
        upgraded = dict(quotes)
        feed = alpaca_market_data.feed(self.cfg)
        for start in range(0, len(eligible), 100):
            group = eligible[start:start + 100]
            provider_to_original = {
                self._alpaca_symbol(ticker): ticker for ticker in group
            }
            try:
                payload = alpaca_market_data.get_json(
                    self.cfg, "/v2/stocks/trades/latest",
                    params={"symbols": ",".join(provider_to_original), "feed": feed},
                    timeout=10,
                )
            except Exception as exc:
                log.info("Alpaca batch latest trades unavailable: %s", exc)
                continue
            trades = payload.get("trades") or {}
            for provider_symbol, ticker in provider_to_original.items():
                trade = self._parse_latest_trade(trades.get(provider_symbol) or {})
                if not trade:
                    continue
                original = quotes[ticker]
                try:
                    bar_day = datetime.fromisoformat(original.market_as_of[:10]).date()
                    trade_day = datetime.fromisoformat(trade["timestamp"]).date()
                    if not 0 <= (trade_day - bar_day).days <= 4:
                        continue
                except ValueError:
                    continue
                high = original.high_52w
                drawdown = round((trade["price"] / high - 1) * 100, 2) if high else None
                upgraded[ticker] = replace(
                    original, source="alpaca_latest_trade", price=trade["price"],
                    as_of=trade["checked_at"], source_checked_at=trade["checked_at"],
                    market_as_of=trade["timestamp"], market_session=trade["session"],
                    price_adjustment="current_split_basis",
                    data_age_minutes=_market_age_minutes(trade["timestamp"]),
                    drawdown_pct=drawdown,
                )
        return upgraded

    def _fetch_alpaca(self, ticker: str, *, include_metadata: bool = True) -> dict | None:
        """Read adjusted daily OHLCV from Alpaca before slower public feeds.

        IEX is explicitly labelled in the payload.  A short/incomplete response
        is rejected rather than becoming a synthetic two-year price chart.
        """
        if self.cfg is None or not alpaca_market_data.configured(self.cfg):
            return None
        if not self._alpaca_eligible_equity(ticker):
            return None
        now = datetime.now(timezone.utc)
        provider_ticker = self._alpaca_symbol(ticker)
        params: dict[str, Any] = {
            "symbols": provider_ticker,
            "timeframe": "1Day",
            "start": (now - timedelta(days=760)).isoformat(),
            "end": now.isoformat(),
            "adjustment": "all",
            "feed": alpaca_market_data.feed(self.cfg),
            "sort": "asc",
            "limit": 10000,
        }
        rows: list[dict[str, Any]] = []
        for _ in range(4):
            payload = alpaca_market_data.get_json(
                self.cfg, "/v2/stocks/bars", params=params, timeout=20,
            )
            bars = payload.get("bars") or {}
            rows.extend(bars.get(provider_ticker, []) if isinstance(bars, dict) else [])
            token = payload.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
        return self._alpaca_payload_from_rows(
            rows, now=now, feed=alpaca_market_data.feed(self.cfg)
        )

    @staticmethod
    def _alpaca_payload_from_rows(rows: list[dict[str, Any]], *, now: datetime,
                                  feed: str) -> dict | None:
        if not rows:
            return None
        closes: dict[str, float] = {}
        opens: dict[str, float] = {}
        highs: dict[str, float] = {}
        lows: dict[str, float] = {}
        volumes: dict[str, float] = {}
        for row in rows:
            try:
                timestamp = pd.to_datetime(row.get("t"), utc=True)
                if pd.isna(timestamp):
                    continue
                date_key = timestamp.date().isoformat()
                closes[date_key] = float(row["c"])
                opens[date_key] = float(row["o"])
                highs[date_key] = float(row["h"])
                lows[date_key] = float(row["l"])
                volumes[date_key] = float(row.get("v") or 0.0)
            except (KeyError, TypeError, ValueError):
                continue
        # A daily indicator chain needs materially more than a trailing month.
        if len(closes) < 120:
            return None
        return {
            "source": "alpaca_daily",
            "feed": feed,
            "market_session": "regular_daily",
            "price_adjustment": "split_and_dividend_adjusted",
            "fetched_at": now.isoformat(timespec="seconds"),
            "market_as_of": max(closes),
            "closes": closes, "volumes": volumes,
            "opens": opens, "highs": highs, "lows": lows,
            # Metadata is filled by the existing low-frequency enrichment path.
            "metadata_skipped": True,
        }

    def _fetch_yfinance(self, ticker: str, *, include_metadata: bool = True) -> dict | None:
        import yfinance as yf

        t = yf.Ticker(ticker)
        # Batch 19: explicit timeout so a hung Yahoo connection falls through
        # to stooq/alpha_vantage (see _fetch's try/except loop above) instead
        # of blocking the manual research chat indefinitely.
        hist = t.history(period="2y", auto_adjust=True, timeout=10)
        if hist is None or hist.empty or "Close" not in hist:
            return None
        closes = {d.strftime("%Y-%m-%d"): float(v) for d, v in hist["Close"].items()
                  if pd.notna(v)}
        volumes = {}
        if "Volume" in hist:
            volumes = {d.strftime("%Y-%m-%d"): float(v) for d, v in hist["Volume"].items()
                      if pd.notna(v)}
        opens = highs = lows = {}
        if "Open" in hist and "High" in hist and "Low" in hist:
            opens = {d.strftime("%Y-%m-%d"): float(v) for d, v in hist["Open"].items() if pd.notna(v)}
            highs = {d.strftime("%Y-%m-%d"): float(v) for d, v in hist["High"].items() if pd.notna(v)}
            lows = {d.strftime("%Y-%m-%d"): float(v) for d, v in hist["Low"].items() if pd.notna(v)}
        forward_pe = beta = market_cap = None
        industry = business_description = None
        # Synthetic references such as CL=F have no company fundamentals.
        # Skipping ``Ticker.info`` avoids an unnecessary Yahoo 404 while
        # preserving all price/volume indicators used by the spec engine.
        is_market_reference = bool(
            self.cfg is not None and self.cfg.speculative_market_instrument(ticker)
        )
        if include_metadata and not is_market_reference:
            try:  # .info is flaky — never fatal
                info = t.info or {}
                market_cap = info.get("marketCap")
                forward_pe = info.get("forwardPE")
                beta = info.get("beta")
                industry = info.get("industry")
                business_description = info.get("longBusinessSummary")
            except Exception:
                pass
        return {
            "source": "yfinance",
            "feed": "yfinance_daily",
            "market_session": "regular_daily",
            "price_adjustment": "split_and_dividend_adjusted",
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "market_as_of": max(closes) if closes else None,
            "closes": closes,
            "volumes": volumes,
            "opens": opens,
            "highs": highs,
            "lows": lows,
            "market_cap": market_cap,
            "forward_pe": forward_pe,
            "metadata_source": "yfinance_quote_summary" if include_metadata else "",
            "metadata_as_of": datetime.now(timezone.utc).isoformat(timespec="seconds")
            if include_metadata else "",
            "beta": beta,
            "industry": industry,
            "business_description": business_description,
            "metadata_skipped": bool(not include_metadata and not is_market_reference),
        }

    def _enrich_cached_metadata(self, ticker: str, payload: dict) -> dict:
        """Fill slow yfinance metadata only when a later focused call needs it."""
        try:
            import yfinance as yf
            info = yf.Ticker(ticker).info or {}
            payload = dict(payload)
            payload["market_cap"] = info.get("marketCap")
            payload["forward_pe"] = info.get("forwardPE")
            payload["metadata_source"] = "yfinance_quote_summary"
            payload["metadata_as_of"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            payload["beta"] = info.get("beta")
            payload["industry"] = info.get("industry")
            payload["business_description"] = info.get("longBusinessSummary")
            payload["metadata_skipped"] = False
            self._to_cache(ticker, payload)
        except Exception as exc:
            log.info("metadata enrichment failed for %s: %s", ticker, exc)
        return payload

    def _fetch_stooq(self, ticker: str) -> dict | None:
        url = f"https://stooq.com/q/d/l/?s={ticker.lower()}.us&i=d"
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        text = r.text.strip()
        if not text or text.lower().startswith("<") or "Date,Open" not in text:
            return None
        df = pd.read_csv(io.StringIO(text))
        if df.empty or "Close" not in df:
            return None
        df = df.dropna(subset=["Close"]).tail(520)  # ~2y
        closes = {str(d): float(c) for d, c in zip(df["Date"], df["Close"])}
        volumes = {}
        if "Volume" in df:
            volumes = {str(d): float(v) for d, v in zip(df["Date"], df["Volume"])
                      if pd.notna(v)}
        opens = highs = lows = {}
        if "Open" in df and "High" in df and "Low" in df:
            opens = {str(d): float(v) for d, v in zip(df["Date"], df["Open"]) if pd.notna(v)}
            highs = {str(d): float(v) for d, v in zip(df["Date"], df["High"]) if pd.notna(v)}
            lows = {str(d): float(v) for d, v in zip(df["Date"], df["Low"]) if pd.notna(v)}
        return {
            "source": "stooq",
            "feed": "stooq_daily",
            "market_session": "regular_daily",
            "price_adjustment": "unknown",
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "market_as_of": max(closes) if closes else None,
            "closes": closes,
            "volumes": volumes,
            "opens": opens,
            "highs": highs,
            "lows": lows,
            "forward_pe": None,
            "beta": None,
        }

    def _fetch_alpha_vantage(self, ticker: str) -> dict | None:
        if not self.av_key:
            return None
        url = (
            "https://www.alphavantage.co/query?function=TIME_SERIES_DAILY"
            f"&symbol={ticker}&outputsize=full&apikey={self.av_key}"
        )
        r = requests.get(url, timeout=25)
        r.raise_for_status()
        data = r.json()
        series = data.get("Time Series (Daily)")
        if not series:
            return None
        items = sorted(series.items())[-520:]
        closes = {d: float(v["4. close"]) for d, v in items}
        volumes = {d: float(v["5. volume"]) for d, v in items if "5. volume" in v}
        opens = {d: float(v["1. open"]) for d, v in items if "1. open" in v}
        highs = {d: float(v["2. high"]) for d, v in items if "2. high" in v}
        lows = {d: float(v["3. low"]) for d, v in items if "3. low" in v}
        return {
            "source": "alpha_vantage",
            "feed": "alpha_vantage_daily",
            "market_session": "regular_daily",
            "price_adjustment": "unknown",
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "market_as_of": max(closes) if closes else None,
            "closes": closes,
            "volumes": volumes,
            "opens": opens,
            "highs": highs,
            "lows": lows,
            "forward_pe": None,
            "beta": None,
        }
