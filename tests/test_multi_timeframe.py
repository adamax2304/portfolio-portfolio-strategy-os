"""Multi-Timeframe Technical Engine (Module 16.2) — Daily/Weekly/Monthly
trend alignment from a resampled OHLC history."""
import pandas as pd

from services import multi_timeframe as mtf


def _ohlc(closes, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(closes), freq="D")
    s = pd.Series(closes, index=idx, dtype="float64")
    return pd.DataFrame({"open": s, "high": s * 1.01, "low": s * 0.99,
                         "close": s, "volume": 1_000_000.0})


def test_analyze_none_when_no_history():
    assert mtf.analyze(None) is None
    assert mtf.analyze(pd.DataFrame()) is None


def test_analyze_insufficient_data_degrades_all_timeframes_to_none():
    df = _ohlc([100.0, 101.0, 102.0, 101.5, 103.0])
    result = mtf.analyze(df)
    assert result["daily"] is None
    assert result["weekly"] is None
    assert result["monthly"] is None
    assert result["alignment"] == "insufficient_data"
    # detail is independent of whether the EMA windows had enough history —
    # daily/weekly/monthly frames themselves are non-empty here, so detail
    # still reports real candle_count/timestamp/OHLCV.
    assert result["detail"]["daily"]["availability"] == "available"
    assert result["detail"]["daily"]["candle_count"] == 5


def test_analyze_detail_has_candle_count_timestamp_ohlcv_freshness():
    closes = [100.0 + i * 0.3 for i in range(500)]
    now = pd.Timestamp("2024-01-01") + pd.Timedelta(days=500)
    result = mtf.analyze(_ohlc(closes), now=now)
    daily_detail = result["detail"]["daily"]
    assert daily_detail["source"]
    assert daily_detail["availability"] == "available"
    assert daily_detail["candle_count"] == 500
    assert daily_detail["last_candle_timestamp"]
    ohlcv = daily_detail["latest_ohlcv"]
    assert set(ohlcv) == {"open", "high", "low", "close", "volume"}
    assert daily_detail["freshness"] in ("FRESH", "DELAYED", "STALE")


def test_analyze_detail_unavailable_when_no_history():
    assert mtf.analyze(None) is None


def test_analyze_detail_freshness_stale_for_old_last_candle():
    closes = [100.0 + i * 0.3 for i in range(60)]
    now = pd.Timestamp("2030-01-01")   # far beyond the fixture's dates
    result = mtf.analyze(_ohlc(closes), now=now)
    assert result["detail"]["daily"]["freshness"] == "STALE"


def test_analyze_clean_long_uptrend_aligns_all_three_timeframes():
    closes = [100.0 + i * 0.3 for i in range(500)]
    result = mtf.analyze(_ohlc(closes))
    assert result["daily"]["direction"] == "up"
    assert result["weekly"]["direction"] == "up"
    assert result["monthly"]["direction"] == "up"
    assert result["alignment"] == "aligned"


def test_analyze_clean_long_downtrend_aligns_all_three_timeframes():
    closes = [500.0 - i * 0.3 for i in range(500)]
    result = mtf.analyze(_ohlc(closes))
    assert result["daily"]["direction"] == "down"
    assert result["weekly"]["direction"] == "down"
    assert result["alignment"] == "aligned"


def test_analyze_partial_history_gives_daily_but_not_weekly_or_monthly():
    # Enough for daily EMA20/50 (>=50 rows), not enough for a single
    # complete weekly/monthly resampled bucket to matter either way here
    # since resample always returns *some* buckets — but not enough of
    # them for weekly EMA10/monthly EMA6 to compute.
    closes = [100.0 + i * 0.5 for i in range(60)]
    result = mtf.analyze(_ohlc(closes))
    assert result["daily"] is not None
    assert result["weekly"] is None
    assert result["monthly"] is None
    assert result["alignment"] == "aligned"   # only one direction present (daily's)


# --- classify_alignment() — pure aggregation logic, independently tested ---
def test_classify_alignment_empty_is_insufficient_data():
    assert mtf.classify_alignment([]) == "insufficient_data"


def test_classify_alignment_all_same_is_aligned():
    assert mtf.classify_alignment(["up", "up", "up"]) == "aligned"
    assert mtf.classify_alignment(["down"]) == "aligned"


def test_classify_alignment_up_and_down_present_is_conflicting():
    assert mtf.classify_alignment(["up", "down", "mixed"]) == "conflicting"
    assert mtf.classify_alignment(["up", "down"]) == "conflicting"


def test_classify_alignment_partial_disagreement_without_opposite_extremes_is_mixed():
    assert mtf.classify_alignment(["up", "mixed"]) == "mixed"
    assert mtf.classify_alignment(["mixed", "down"]) == "mixed"
