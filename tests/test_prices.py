"""Price-provider edge cases for non-equity market references."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import requests
import time

from app.config import Config
from services import alpaca_market_data
from services.prices import PriceProvider, Quote


def test_alpaca_symbol_normalizes_us_class_share_notation():
    assert PriceProvider._alpaca_symbol("BRK-B") == "BRK.B"
    assert PriceProvider._alpaca_symbol("BF-A") == "BF.A"
    assert PriceProvider._alpaca_symbol("AAPL") == "AAPL"


def test_selected_opportunity_quotes_use_batch_trade_timestamps(tmp_path, monkeypatch):
    cfg = Config(load_env=False)
    cfg.alpaca_api_key = "test-key"
    cfg.alpaca_api_secret = "test-secret"
    provider = PriceProvider(cache_dir=tmp_path, cfg=cfg)
    timestamp = datetime.now(timezone.utc).isoformat()
    calls = []

    def fake_get_json(_cfg, path, *, params, timeout):
        calls.append((path, params["symbols"], timeout))
        return {"trades": {"CASE": {"p": 160.5, "t": timestamp}}}

    monkeypatch.setattr(alpaca_market_data, "get_json", fake_get_json)
    quotes = {"CASE": Quote(ticker="CASE", ok=True, price=160,
                            source="alpaca_daily", feed="iex",
                            market_as_of=timestamp[:10], high_52w=200)}
    result = provider.refresh_quotes_with_latest_trades(quotes, ["CASE"])
    assert calls == [("/v2/stocks/trades/latest", "CASE", 10)]
    assert result["CASE"].source == "alpaca_latest_trade"
    assert result["CASE"].price == 160.5
    assert result["CASE"].market_as_of == timestamp
    assert result["CASE"].price_adjustment == "current_split_basis"
    assert quotes["CASE"].source == "alpaca_daily"


def test_bulk_quote_deadline_returns_explicit_deferred_quotes(tmp_path, monkeypatch):
    """A slow provider cannot serialize a full-universe scan indefinitely."""
    provider = PriceProvider(cache_dir=tmp_path, cfg=Config(load_env=False))

    def slow_quote(ticker, **_kwargs):
        time.sleep(0.5)
        return Quote(ticker=ticker, ok=True, price=1.0)

    monkeypatch.setattr(provider, "get_quote", slow_quote)
    quotes = provider.get_quotes(
        ["AAA", "BBB"], max_workers=2, deadline_seconds=0.01,
    )

    assert set(quotes) == {"AAA", "BBB"}
    assert all(not quote.ok for quote in quotes.values())
    assert all(getattr(quote, "data_coverage_status", None) == "DEFERRED_PROVIDER_RETRY"
               for quote in quotes.values())


def test_bulk_quotes_can_force_metadata_for_a_focused_second_pass(tmp_path, monkeypatch):
    provider = PriceProvider(cache_dir=tmp_path, cfg=Config(load_env=False))
    observed = []

    def quote(ticker, **kwargs):
        observed.append((ticker, kwargs.get("include_metadata")))
        return Quote(ticker=ticker, ok=True, price=10.0)

    monkeypatch.setattr(provider, "get_quote", quote)
    provider.get_quotes(
        [f"T{index}" for index in range(30)], max_workers=4,
        include_metadata=True,
    )

    assert len(observed) == 30
    assert all(include_metadata is True for _, include_metadata in observed)


def test_wti_market_reference_skips_yfinance_company_fundamentals(tmp_path, monkeypatch):
    """CL=F has useful price history but no Yahoo company profile/forward P-E."""
    index = pd.date_range("2025-01-01", periods=220, freq="D")
    history = pd.DataFrame({
        "Close": [70.0 + index_value * 0.05 for index_value in range(len(index))],
        "Volume": [1_000_000] * len(index),
    }, index=index)

    class _Ticker:
        def history(self, **_kwargs):
            return history

        @property
        def info(self):
            raise AssertionError("company fundamentals must not be requested for CL=F")

    fake_yfinance = SimpleNamespace(Ticker=lambda _ticker: _Ticker())
    monkeypatch.setitem(sys.modules, "yfinance", fake_yfinance)
    cfg = Config(load_env=False)
    provider = PriceProvider(cache_dir=tmp_path, cfg=cfg)

    payload = provider._fetch_yfinance("CL=F")

    assert payload is not None
    assert payload["forward_pe"] is None
    assert payload["beta"] is None
    assert len(payload["closes"]) == len(index)


def test_etf_quote_skips_company_fundamentals_but_keeps_price_history(tmp_path, monkeypatch):
    index = pd.date_range("2025-01-01", periods=220, freq="D")
    history = pd.DataFrame({
        "Close": [50.0 + i * 0.02 for i in range(len(index))],
        "Volume": [500_000] * len(index),
    }, index=index)

    class _Ticker:
        def history(self, **_kwargs):
            return history

        @property
        def info(self):
            raise AssertionError("ETF must not request company fundamentals")

    monkeypatch.setitem(
        sys.modules, "yfinance", SimpleNamespace(Ticker=lambda _ticker: _Ticker())
    )
    cfg = Config(load_env=False)
    provider = PriceProvider(cache_dir=tmp_path, cfg=cfg)

    quote = provider.get_quote("PAVE", use_cache=False)

    assert quote.ok is True
    assert quote.price is not None
    assert quote.forward_pe is None
    assert quote.market_cap is None


def test_fetch_yfinance_passes_explicit_timeout(tmp_path, monkeypatch):
    """Batch 19: a hung Yahoo connection must not block indefinitely — it
    should fall through to stooq/alpha_vantage instead (see _fetch's
    try/except loop), which requires an explicit timeout on .history()."""
    index = pd.date_range("2025-01-01", periods=220, freq="D")
    history = pd.DataFrame({
        "Close": [70.0 + i * 0.05 for i in range(len(index))],
        "Volume": [1_000_000] * len(index),
    }, index=index)
    calls = []

    class _Ticker:
        def history(self, **kwargs):
            calls.append(kwargs)
            return history

    fake_yfinance = SimpleNamespace(Ticker=lambda _ticker: _Ticker())
    monkeypatch.setitem(sys.modules, "yfinance", fake_yfinance)
    cfg = Config(load_env=False)
    provider = PriceProvider(cache_dir=tmp_path, cfg=cfg)

    provider._fetch_yfinance("AAPL")

    assert len(calls) == 1
    assert calls[0]["timeout"] == 10


def test_alpaca_daily_bars_form_a_complete_ohlcv_chart(tmp_path, monkeypatch):
    from services import alpaca_market_data

    cfg = SimpleNamespace(
        alpaca_api_key="key", alpaca_api_secret="secret", alpaca_feed="iex",
        alpaca_data_base_url="https://data.alpaca.markets",
    )
    provider = PriceProvider(cache_dir=tmp_path, cfg=cfg)
    rows = [
        {"t": f"2025-01-{(index % 28) + 1:02d}T00:00:00Z", "o": 100 + index,
         "h": 101 + index, "l": 99 + index, "c": 100.5 + index, "v": 1_000_000}
        for index in range(125)
    ]
    # Unique dates keep the test focused on parsing rather than the calendar.
    rows = [
        {**row, "t": timestamp.isoformat().replace("+00:00", "Z")}
        for row, timestamp in zip(rows, pd.date_range("2025-01-01", periods=125, freq="D", tz="UTC"))
    ]
    monkeypatch.setattr(alpaca_market_data, "get_json", lambda *_args, **_kwargs: {"bars": {"AAPL": rows}})

    payload = provider._fetch_alpaca("AAPL")

    assert payload is not None
    assert payload["source"] == "alpaca_daily"
    assert payload["feed"] == "iex"
    assert len(payload["closes"]) == 125
    assert payload["highs"]["2025-01-01"] > payload["lows"]["2025-01-01"]


def test_bulk_quotes_prefetch_alpaca_history_in_symbol_batches(tmp_path, monkeypatch):
    from services import alpaca_market_data

    cfg = Config(load_env=False)
    cfg.alpaca_api_key = "test-key"
    cfg.alpaca_api_secret = "test-secret"
    provider = PriceProvider(cache_dir=tmp_path, cfg=cfg)
    tickers = [f"A{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(26)]
    rows = [
        {"t": day.isoformat().replace("+00:00", "Z"), "o": 100.0,
         "h": 101.0, "l": 99.0, "c": 100.5, "v": 1000}
        for day in pd.date_range("2025-01-01", periods=125, freq="D", tz="UTC")
    ]
    calls = []

    def fake_get_json(_cfg, _path, *, params, **_kwargs):
        symbols = params["symbols"].split(",")
        calls.append(symbols)
        return {"bars": {symbol: rows for symbol in symbols}}

    monkeypatch.setattr(alpaca_market_data, "get_json", fake_get_json)
    quotes = provider.get_quotes(
        tickers, use_cache=True, max_workers=4, deadline_seconds=20,
    )

    assert len(calls) == 3
    assert all(len(group) <= 12 for group in calls)
    assert all(quotes[ticker].ok and quotes[ticker].source == "alpaca_daily"
               for ticker in tickers)


def test_bulk_alpaca_failure_keeps_existing_quote_fallback(tmp_path, monkeypatch):
    from services import alpaca_market_data

    cfg = Config(load_env=False)
    cfg.alpaca_api_key = "test-key"
    cfg.alpaca_api_secret = "test-secret"
    provider = PriceProvider(cache_dir=tmp_path, cfg=cfg)
    tickers = [f"A{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(26)]

    def batch_failure(*_args, **_kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(alpaca_market_data, "get_json", batch_failure)
    monkeypatch.setattr(provider, "get_quote", lambda ticker, **_kwargs: Quote(
        ticker=ticker, ok=True, source="backup", price=10.0,
    ))

    quotes = provider.get_quotes(tickers, max_workers=4, deadline_seconds=20)

    assert len(quotes) == len(tickers)
    assert all(quote.ok and quote.source == "backup" for quote in quotes.values())


def test_alpaca_daily_batch_recovers_valid_symbols_after_one_invalid(tmp_path, monkeypatch):
    from services import alpaca_market_data

    cfg = Config(load_env=False)
    cfg.alpaca_api_key = "test-key"
    cfg.alpaca_api_secret = "test-secret"
    provider = PriceProvider(cache_dir=tmp_path, cfg=cfg)
    bars = [
        {"t": day.isoformat().replace("+00:00", "Z"), "o": 100.0,
         "h": 101.0, "l": 99.0, "c": 100.5, "v": 1000}
        for day in pd.date_range("2025-01-01", periods=125, freq="D", tz="UTC")
    ]
    calls = []

    def fake_get_json(_cfg, _path, *, params, **_kwargs):
        symbols = params["symbols"].split(",")
        calls.append(symbols)
        if "BAD" in symbols:
            response = requests.Response()
            response.status_code = 400
            response._content = b'{"message":"invalid symbol: BAD"}'
            raise requests.HTTPError("invalid symbol", response=response)
        return {"bars": {symbol: bars for symbol in symbols}}

    monkeypatch.setattr(alpaca_market_data, "get_json", fake_get_json)
    provider._prefetch_alpaca_batches(
        ["AAPL", "BAD", "MSFT"], max_workers=1, deadline_seconds=5,
    )

    assert calls == [["AAPL", "BAD", "MSFT"], ["AAPL", "MSFT"]]
    assert provider._from_cache("AAPL") is not None
    assert provider._from_cache("MSFT") is not None
    assert provider._from_cache("BAD") is None


# --- Module 16: get_ohlc_history() -------------------------------------------
def _fake_full_ohlc_yfinance(monkeypatch, n=60):
    index = pd.date_range("2025-01-01", periods=n, freq="D")
    history = pd.DataFrame({
        "Open": [100.0 + i for i in range(n)],
        "High": [105.0 + i for i in range(n)],
        "Low": [95.0 + i for i in range(n)],
        "Close": [100.0 + i for i in range(n)],
        "Volume": [1_000_000] * n,
    }, index=index)

    class _Ticker:
        def history(self, **_kwargs):
            return history

    fake_yfinance = SimpleNamespace(Ticker=lambda _ticker: _Ticker())
    monkeypatch.setitem(sys.modules, "yfinance", fake_yfinance)
    return index


def test_get_ohlc_history_returns_full_ohlcv_dataframe(tmp_path, monkeypatch):
    index = _fake_full_ohlc_yfinance(monkeypatch)
    cfg = Config(load_env=False)
    # This test deliberately exercises the yfinance parsing path.  Real local
    # Alpaca credentials may already have been loaded by an earlier test.
    cfg.alpaca_api_key = ""
    cfg.alpaca_api_secret = ""
    provider = PriceProvider(cache_dir=tmp_path, cfg=cfg)

    df = provider.get_ohlc_history("AAPL", use_cache=False)

    assert df is not None
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == len(index)
    assert df["high"].iloc[-1] > df["low"].iloc[-1]


def test_get_ohlc_history_reuses_the_same_cache_as_get_quote(tmp_path, monkeypatch):
    """No second network fetch — get_quote() and get_ohlc_history() share one
    cached payload, same as volumes already do."""
    _fake_full_ohlc_yfinance(monkeypatch)
    cfg = Config(load_env=False)
    cfg.alpaca_api_key = ""
    cfg.alpaca_api_secret = ""
    provider = PriceProvider(cache_dir=tmp_path, cfg=cfg)

    quote = provider.get_quote("AAPL", include_metadata=False)
    assert quote.ok

    def _boom(*_a, **_kw):
        raise AssertionError("get_ohlc_history must reuse get_quote's cache, not refetch")
    monkeypatch.setattr(provider, "_fetch", _boom)

    df = provider.get_ohlc_history("AAPL")
    assert df is not None
    assert len(df) > 0


def test_get_ohlc_history_none_when_source_never_captured_highs_lows(tmp_path, monkeypatch):
    """Graceful degradation: a cache payload from before opens/highs/lows
    existed (or a source that never provides them) returns None, not a
    partial/broken frame."""
    provider = PriceProvider(cache_dir=tmp_path, cfg=Config(load_env=False))
    provider._to_cache("AAPL", {
        "source": "stub", "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "market_as_of": "2026-01-01",
        "closes": {"2026-01-01": 100.0}, "volumes": {"2026-01-01": 1000.0},
        "forward_pe": None, "beta": None,
    })
    assert provider.get_ohlc_history("AAPL") is None
