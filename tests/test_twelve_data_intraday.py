from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import requests

from services import alpaca_market_data, intraday_data, intraday_timeframes


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _Session:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        return _Response(self.payload)


def _cfg(tmp_path, *, max_symbols=8, max_daily=800):
    return SimpleNamespace(
        root=tmp_path,
        twelve_data_api_key="test-key",
        intraday_data_cfg={
            "enabled": True,
            "primary_provider": "twelve_data",
            "timeframe_provider": "twelve_data",
            "twelve_data": {
                "interval": "5min", "outputsize": 500,
                "max_symbols_per_run": max_symbols,
                "max_credits_per_minute": 8,
                "max_credits_per_day": max_daily,
                "timeout_seconds": 3,
            },
        },
        strategy={},
    )


def _bars():
    return [
        {"datetime": "2026-07-13 15:50:00", "open": "10.0", "high": "10.1", "low": "9.9", "close": "10.0", "volume": "100"},
        {"datetime": "2026-07-13 15:55:00", "open": "10.0", "high": "10.2", "low": "10.0", "close": "10.1", "volume": "100"},
        {"datetime": "2026-07-14 09:30:00", "open": "10.2", "high": "10.4", "low": "10.1", "close": "10.3", "volume": "150"},
        {"datetime": "2026-07-14 09:35:00", "open": "10.3", "high": "10.6", "low": "10.2", "close": "10.5", "volume": "250"},
    ]


def test_twelve_data_uses_header_auth_and_builds_timestamped_ohlcv_snapshot(tmp_path):
    cfg = _cfg(tmp_path)
    session = _Session({"AAPL": {"status": "ok", "values": _bars()}})

    result = intraday_data.fetch_twelve_data(cfg, ["AAPL"], session=session)

    assert result["status"] == "ok"
    assert result["credits_used"] == 1
    snapshot = result["snapshots"][0]
    assert snapshot["source"] == "twelve_data_intraday"
    assert snapshot["feed"] == "twelve_data_us_equities"
    assert snapshot["is_realtime"] is True
    assert snapshot["relative_volume"] > 1
    assert snapshot["vwap"] is not None
    assert snapshot["as_of"].endswith("-04:00")
    assert "apikey" not in session.calls[0]["params"]
    assert session.calls[0]["headers"]["Authorization"] == "apikey test-key"


def test_twelve_data_limits_symbols_before_request(tmp_path):
    cfg = _cfg(tmp_path, max_symbols=1)
    session = _Session({"AAPL": {"status": "ok", "values": _bars()}})

    frames, info = intraday_data.fetch_twelve_data_frames(
        cfg, ["AAPL", "MSFT"], interval="5min", outputsize=120, session=session,
    )

    assert list(frames) == ["AAPL"]
    assert info["skipped"] == ["MSFT"]
    assert session.calls[0]["params"]["symbol"] == "AAPL"


def test_twelve_data_credit_limit_prevents_second_request(tmp_path):
    cfg = _cfg(tmp_path, max_daily=1)
    session = _Session({"AAPL": {"status": "ok", "values": _bars()}})

    first, first_info = intraday_data.fetch_twelve_data_frames(
        cfg, ["AAPL"], interval="5min", outputsize=120, session=session,
    )
    second, second_info = intraday_data.fetch_twelve_data_frames(
        cfg, ["MSFT"], interval="5min", outputsize=120, session=session,
    )

    assert first and first_info["status"] == "ok"
    assert second == {}
    assert second_info["status"] == "budget_limited"
    assert len(session.calls) == 1


def test_yahoo_futures_symbol_skips_twelve_data_and_uses_fallback(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    twelve_calls = []
    fallback_calls = []

    def _twelve(_cfg, tickers, **_kwargs):
        twelve_calls.append(tickers)
        return {"status": "ok", "snapshots": [], "error": None, "credits_used": 0,
                "skipped": []}

    def _fallback(_cfg, tickers, **_kwargs):
        fallback_calls.append(tickers)
        return [{"ticker": ticker, "price": 75.0} for ticker in tickers]

    monkeypatch.setattr(intraday_data, "fetch_twelve_data", _twelve)
    monkeypatch.setattr(intraday_data, "fetch_yfinance", _fallback)
    result = intraday_data.fetch_snapshots(cfg, ["AAPL", "CL=F", "^VIX"])

    assert twelve_calls == [["AAPL"]]
    assert fallback_calls == [["AAPL", "CL=F", "^VIX"]]
    assert result["status"] == "ok"
    assert "Twelve Data" not in str(result.get("error"))


def test_multi_timeframe_prefers_twelve_data_when_available(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    index = pd.date_range("2026-07-14 09:30", periods=60, freq="5min", tz="America/New_York")
    closes = pd.Series(range(100, 160), index=index, dtype=float)
    frame = pd.DataFrame({"Open": closes, "High": closes + 0.2, "Low": closes - 0.2,
                          "Close": closes, "Volume": 1000.0}, index=index)
    frame.attrs.update({"source": "twelve_data_intraday", "feed": "twelve_data_us_equities"})
    calls = []
    def _fetch(*args, **kwargs):
        calls.append((args, kwargs))
        return frame
    monkeypatch.setattr(intraday_data, "fetch_twelve_data_frame", _fetch)

    result = intraday_timeframes.analyze_intraday("AAPL", cfg=cfg)

    assert result["5m"] != intraday_timeframes.UNAVAILABLE
    assert result["_detail"]["5m"]["source"] == "twelve_data_intraday"
    assert len(calls) == 1


def test_alpaca_primary_falls_back_to_twelve_data_for_uncovered_symbols(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cfg.alpaca_api_key = "key"
    cfg.alpaca_api_secret = "secret"
    cfg.alpaca_feed = "iex"
    cfg.alpaca_data_base_url = "https://data.alpaca.markets"
    cfg.intraday_data_cfg["primary_provider"] = "alpaca"

    monkeypatch.setattr(intraday_data, "fetch_alpaca", lambda *_args, **_kwargs: [
        {"ticker": "AAPL", "price": 100.0, "source": "alpaca_intraday"},
    ])
    monkeypatch.setattr(intraday_data, "fetch_twelve_data", lambda *_args, **_kwargs: {
        "snapshots": [{"ticker": "MSFT", "price": 200.0, "source": "twelve_data_intraday"}],
        "error": None, "credits_used": 1, "skipped": [],
    })

    result = intraday_data.fetch_snapshots(cfg, ["AAPL", "MSFT"])

    assert result["provider"] == "alpaca+twelve_data"
    assert {item["ticker"] for item in result["snapshots"]} == {"AAPL", "MSFT"}


def test_alpaca_intraday_recovers_valid_symbols_from_invalid_batch(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cfg.alpaca_api_key = "key"
    cfg.alpaca_api_secret = "secret"
    cfg.alpaca_feed = "iex"
    calls = []

    def get_json(_cfg, path, *, params, **_kwargs):
        symbols = params["symbols"].split(",")
        calls.append((path, symbols))
        if "BAD" in symbols:
            response = requests.Response()
            response.status_code = 400
            response._content = b'{"message":"invalid symbol: BAD"}'
            raise requests.HTTPError("invalid symbol", response=response)
        if path.endswith("/snapshots"):
            return {"snapshots": {}}
        bars = [
            {"t": "2026-09-28T19:55:00Z", "o": 100, "h": 101,
             "l": 99, "c": 100, "v": 100},
            {"t": "2026-09-29T13:30:00Z", "o": 101, "h": 102,
             "l": 100, "c": 101, "v": 120},
        ]
        return {"bars": {ticker: bars for ticker in symbols}, "next_page_token": None}

    monkeypatch.setattr(alpaca_market_data, "get_json", get_json)
    result = intraday_data.fetch_alpaca(
        cfg, ["AAPL", "BAD", "MSFT", "CL=F", "HPS-A.TO"],
        now=datetime(2026, 9, 29, 16, tzinfo=timezone.utc),
    )

    assert {item["ticker"] for item in result} == {"AAPL", "MSFT"}
    assert calls[0][1] == ["AAPL", "BAD", "MSFT"]
    assert calls[1][1] == ["AAPL", "MSFT"]
    assert all("CL=F" not in symbols and "HPS-A.TO" not in symbols
               for _, symbols in calls)


def test_alpaca_intraday_splits_large_symbol_sets(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cfg.alpaca_api_key = "key"
    cfg.alpaca_api_secret = "secret"
    groups = []

    def get_json(_cfg, path, *, params, **_kwargs):
        if path.endswith("/bars"):
            groups.append(params["symbols"].split(","))
            return {"bars": {}, "next_page_token": None}
        return {"snapshots": {}}

    monkeypatch.setattr(alpaca_market_data, "get_json", get_json)
    intraday_data.fetch_alpaca(
        cfg, [f"SYM{i}" for i in range(30)],
        now=datetime(2026, 9, 29, 16, tzinfo=timezone.utc),
    )

    assert [len(group) for group in groups] == [24, 6]


def test_alpaca_duplicate_snapshot_bar_keeps_historical_interval(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cfg.alpaca_api_key = "key"
    cfg.alpaca_api_secret = "secret"

    def get_json(_cfg, path, *, params, **_kwargs):
        if path.endswith("/snapshots"):
            return {"snapshots": {"AAPL": {"minuteBar": {
                "t": "2026-09-29T13:30:00Z", "o": 101, "h": 102,
                "l": 100, "c": 999, "v": 5,
            }}}}
        return {"bars": {"AAPL": [
            {"t": "2026-09-28T19:55:00Z", "o": 100, "h": 101,
             "l": 99, "c": 100, "v": 100},
            {"t": "2026-09-29T13:30:00Z", "o": 101, "h": 102,
             "l": 100, "c": 101, "v": 120},
        ]}}

    monkeypatch.setattr(alpaca_market_data, "get_json", get_json)
    result = intraday_data.fetch_alpaca(
        cfg, ["AAPL"], now=datetime(2026, 9, 29, 16, tzinfo=timezone.utc),
    )

    assert len(result) == 1
    assert result[0]["price"] == 101
