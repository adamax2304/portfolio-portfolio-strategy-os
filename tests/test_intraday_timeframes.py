"""Sub-daily timeframes (Batch 17.5) — 1H/4H/15m/5m via yfinance, honest
UNAVAILABLE when a resolution/lookback genuinely can't be served."""
from types import SimpleNamespace

import pandas as pd

from services import intraday_timeframes as it


def _frame(n, start=100.0, step=0.5):
    idx = pd.date_range("2026-06-01", periods=n, freq="h")
    close = pd.Series([start + i * step for i in range(n)], index=idx)
    return pd.DataFrame({"Open": close, "High": close + 0.2, "Low": close - 0.2,
                         "Close": close, "Volume": 1000.0}, index=idx)


class _FakeYF:
    """Maps interval -> DataFrame (or None -> empty, simulating an
    exceeded-period response, or a sentinel to raise). `calls`, if passed,
    records every history() kwargs dict across all Ticker() instances —
    for tests asserting what actually reached yfinance (e.g. timeout)."""
    def __init__(self, by_interval, calls=None):
        self._by_interval = by_interval
        self._calls = calls

    def Ticker(self, _ticker):
        return _FakeTicker(self._by_interval, calls=self._calls)


class _FakeTicker:
    def __init__(self, by_interval, calls=None):
        self._by_interval = by_interval
        self._calls = calls if calls is not None else []

    def history(self, *, interval, period, auto_adjust, timeout=None):
        self._calls.append({"interval": interval, "period": period, "timeout": timeout})
        result = self._by_interval.get(interval, "EMPTY")
        if isinstance(result, str) and result == "RAISE":
            raise ConnectionError("boom")
        if result is None or (isinstance(result, str) and result == "EMPTY"):
            return pd.DataFrame()
        return result


# --- fetch_intraday_frame ----------------------------------------------------
def test_fetch_intraday_frame_unknown_timeframe_is_none():
    assert it.fetch_intraday_frame("AAPL", "3d", yf_module=_FakeYF({})) is None


def test_fetch_intraday_frame_returns_lowercase_ohlcv_columns():
    fake = _FakeYF({"1h": _frame(60)})
    df = it.fetch_intraday_frame("AAPL", "1h", yf_module=fake)
    assert df is not None
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 60


def test_fetch_intraday_frame_none_when_yfinance_returns_empty():
    fake = _FakeYF({"5m": "EMPTY"})
    assert it.fetch_intraday_frame("AAPL", "5m", yf_module=fake) is None


def test_fetch_intraday_frame_none_on_network_error():
    fake = _FakeYF({"1h": "RAISE"})
    assert it.fetch_intraday_frame("AAPL", "1h", yf_module=fake) is None


def test_fetch_intraday_frame_passes_default_timeout_to_yfinance():
    calls = []
    fake = _FakeYF({"1h": _frame(60)}, calls=calls)
    it.fetch_intraday_frame("AAPL", "1h", yf_module=fake)
    assert calls == [{"interval": "1h", "period": "730d", "timeout": 10.0}]


def test_fetch_intraday_frame_forwards_custom_timeout():
    calls = []
    fake = _FakeYF({"1h": _frame(60)}, calls=calls)
    it.fetch_intraday_frame("AAPL", "1h", yf_module=fake, timeout=3.5)
    assert calls[0]["timeout"] == 3.5


def test_analyze_intraday_forwards_timeout_to_every_timeframe_fetch():
    calls = []
    fake = _FakeYF({"1h": _frame(60), "4h": _frame(60), "15m": _frame(60), "5m": _frame(60)}, calls=calls)
    it.analyze_intraday("AAPL", yf_module=fake, timeout=7.0)
    assert len(calls) == 4
    assert all(c["timeout"] == 7.0 for c in calls)


# --- analyze_intraday ---------------------------------------------------------
def test_analyze_intraday_all_four_timeframes_available():
    fake = _FakeYF({
        "1h": _frame(60), "4h": _frame(60), "15m": _frame(60), "5m": _frame(60),
    })
    result = it.analyze_intraday("AAPL", yf_module=fake)
    assert set(result.keys()) == {"1h", "4h", "15m", "5m", "_detail"}
    for tf in ("1h", "4h", "15m", "5m"):
        assert result[tf] != it.UNAVAILABLE
        assert result[tf]["direction"] == "up"   # _frame() is monotonically increasing


def test_analyze_intraday_detail_has_candle_count_timestamp_ohlcv_freshness():
    fake = _FakeYF({"1h": _frame(60), "4h": _frame(60), "15m": _frame(60), "5m": _frame(60)})
    result = it.analyze_intraday("AAPL", yf_module=fake)
    detail = result["_detail"]["1h"]
    assert detail["source"] == "yfinance"
    assert detail["availability"] == "available"
    assert detail["candle_count"] == 60
    assert detail["last_candle_timestamp"]
    assert set(detail["latest_ohlcv"]) == {"open", "high", "low", "close", "volume"}
    assert detail["freshness"] in ("FRESH", "DELAYED", "STALE")


def test_analyze_intraday_detail_unavailable_carries_a_reason_not_silently_omitted():
    fake = _FakeYF({"1h": _frame(60), "4h": _frame(60), "15m": _frame(60), "5m": "EMPTY"})
    result = it.analyze_intraday("AAPL", yf_module=fake)
    assert result["5m"] == it.UNAVAILABLE
    detail = result["_detail"]["5m"]
    assert detail["availability"] == "UNAVAILABLE"
    assert detail["candle_count"] == 0
    assert detail["latest_ohlcv"] == "UNAVAILABLE"
    assert detail["freshness"] == "UNAVAILABLE"
    assert detail["reason"]


def test_analyze_intraday_marks_unavailable_when_period_exceeded():
    """5m with an EMPTY response simulates yfinance's real behavior when a
    period beyond the true 60-day limit is requested."""
    fake = _FakeYF({"1h": _frame(60), "4h": _frame(60), "15m": _frame(60), "5m": "EMPTY"})
    result = it.analyze_intraday("AAPL", yf_module=fake)
    assert result["5m"] == it.UNAVAILABLE
    assert result["1h"] != it.UNAVAILABLE


def test_analyze_intraday_marks_unavailable_when_too_few_rows_for_long_window():
    fake = _FakeYF({"1h": _frame(10), "4h": "EMPTY", "15m": "EMPTY", "5m": "EMPTY"})
    result = it.analyze_intraday("AAPL", yf_module=fake)
    assert result["1h"] == it.UNAVAILABLE   # 10 rows < long window (50)


def test_analyze_intraday_never_fabricates_a_value_for_a_genuinely_missing_timeframe():
    fake = _FakeYF({})   # every interval returns empty
    result = it.analyze_intraday("BRANDNEW", yf_module=fake)
    assert all(result[tf] == it.UNAVAILABLE for tf in ("1h", "4h", "15m", "5m"))
    assert all(d["availability"] == "UNAVAILABLE" for d in result["_detail"].values())


# --- Batch 18.4: opt-in cache_dir (shared cache + rate limit) ----------------
def test_analyze_intraday_without_cache_dir_always_refetches():
    calls = []
    class _CountingFakeYF(_FakeYF):
        def Ticker(self, ticker):
            calls.append(1)
            return super().Ticker(ticker)
    fake = _CountingFakeYF({"1h": _frame(60), "4h": _frame(60), "15m": _frame(60), "5m": _frame(60)})
    it.analyze_intraday("AAPL", yf_module=fake)
    it.analyze_intraday("AAPL", yf_module=fake)
    assert len(calls) == 8   # 2 calls x 4 timeframes each -- no caching without cache_dir


def test_analyze_intraday_with_cache_dir_dedupes_within_ttl(tmp_path):
    from types import SimpleNamespace
    calls = []
    class _CountingFakeYF(_FakeYF):
        def Ticker(self, ticker):
            calls.append(1)
            return super().Ticker(ticker)
    fake = _CountingFakeYF({"1h": _frame(60), "4h": _frame(60), "15m": _frame(60), "5m": _frame(60)})
    cfg = SimpleNamespace(strategy={})
    first = it.analyze_intraday("AAPL", yf_module=fake, cfg=cfg, cache_dir=tmp_path)
    second = it.analyze_intraday("AAPL", yf_module=fake, cfg=cfg, cache_dir=tmp_path)
    assert len(calls) == 4   # only the FIRST analyze_intraday call actually fetched
    assert first["1h"]["direction"] == second["1h"]["direction"]


def test_analyze_intraday_rate_limited_returns_all_unavailable():
    from types import SimpleNamespace
    fake = _FakeYF({"1h": _frame(60), "4h": _frame(60), "15m": _frame(60), "5m": _frame(60)})
    cfg = SimpleNamespace(strategy={"intraday_timeframes": {"rate_limit": {"max_calls": 1, "per_seconds": 60}}})
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        ok = it.analyze_intraday("AAPL", yf_module=fake, cfg=cfg, cache_dir=d)
        limited = it.analyze_intraday("MSFT", yf_module=fake, cfg=cfg, cache_dir=d)
        assert ok["1h"] != it.UNAVAILABLE
        assert all(limited[tf] == it.UNAVAILABLE for tf in ("1h", "4h", "15m", "5m"))
        assert all(d_["availability"] == "UNAVAILABLE" for d_ in limited["_detail"].values())
