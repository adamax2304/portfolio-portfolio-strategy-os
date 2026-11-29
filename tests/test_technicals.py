"""Volume indicators — unusual_volume proxy for speculative_score (§18)."""
import pandas as pd

from services import technicals


def _series(values):
    idx = pd.date_range("2026-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=idx, dtype="float64")


def test_avg_volume_excludes_today():
    # 20 days of 100, then a 21st (latest) day of 1000 — avg must stay ~100
    vol = _series([100.0] * 20 + [1000.0])
    avg = technicals.avg_volume(vol, window=20)
    assert avg == 100.0


def test_avg_volume_none_when_insufficient_history():
    vol = _series([100.0] * 5)
    assert technicals.avg_volume(vol, window=20) is None


def test_volume_ratio_flags_spike():
    vol = _series([100.0] * 20 + [500.0])   # 5x the 20d average
    ratio = technicals.volume_ratio(vol, window=20)
    assert ratio == 5.0


def test_volume_ratio_normal_day():
    vol = _series([100.0] * 21)
    assert technicals.volume_ratio(vol, window=20) == 1.0


def test_volume_ratio_none_when_avg_unavailable():
    vol = _series([100.0] * 3)
    assert technicals.volume_ratio(vol, window=20) is None


# --- return_over_pct (v2.0 Relative Strength input) -------------------------
def test_return_over_pct_computes_percent_change():
    close = _series([100.0] * 20 + [110.0])   # 20 trading days ago -> +10%
    assert technicals.return_over_pct(close, window=20) == 10.0


def test_return_over_pct_negative():
    close = _series([100.0] * 20 + [90.0])
    assert technicals.return_over_pct(close, window=20) == -10.0


def test_return_over_pct_none_when_insufficient_history():
    close = _series([100.0] * 10)
    assert technicals.return_over_pct(close, window=20) is None


def test_return_over_pct_none_when_start_price_is_zero():
    close = _series([0.0] * 20 + [10.0])
    assert technicals.return_over_pct(close, window=20) is None


def test_compute_all_includes_return_20d_pct():
    close = _series([100.0 + i for i in range(201)])   # 200 days of history
    result = technicals.compute_all(close)
    assert "return_20d_pct" in result
    assert result["return_20d_pct"] is not None


# --- Module 16: extended indicator set (EMA/MACD/Bollinger/StochRSI/ATR/ADX)
def test_ema_none_when_insufficient_history():
    assert technicals.ema(_series([100.0] * 5), window=20) is None


def test_ema_of_flat_series_equals_the_flat_value():
    close = _series([50.0] * 30)
    assert technicals.ema(close, window=20) == 50.0


def test_macd_none_when_insufficient_history():
    assert technicals.macd(_series([100.0] * 10)) is None


def test_macd_positive_histogram_on_sustained_uptrend():
    close = _series([100.0 + i for i in range(60)])
    result = technicals.macd(close)
    assert result is not None
    assert result["macd"] > 0          # fast EMA pulls above slow EMA
    assert result["histogram"] > 0     # macd line above its own signal line


def test_bollinger_bands_none_when_insufficient_history():
    assert technicals.bollinger_bands(_series([100.0] * 5), window=20) is None


def test_bollinger_bands_flat_series_collapses_to_a_single_value():
    close = _series([80.0] * 25)
    bands = technicals.bollinger_bands(close, window=20)
    assert bands == {"upper": 80.0, "middle": 80.0, "lower": 80.0}


def test_bollinger_bands_upper_above_middle_above_lower_when_volatile():
    close = _series([100.0, 105.0, 95.0, 110.0, 90.0] * 5)
    bands = technicals.bollinger_bands(close, window=20)
    assert bands["upper"] > bands["middle"] > bands["lower"]


def test_stochastic_rsi_none_when_insufficient_history():
    assert technicals.stochastic_rsi(_series([100.0] * 20), period=14) is None


def test_stochastic_rsi_higher_on_uptrend_than_downtrend():
    # One small opposite-direction tick near the start (keeps avg_loss/gain
    # nonzero, avoiding the permanent 0/0 case) then an uninterrupted climb
    # (or decline) through the end — RSI lands freshly at its OWN recent
    # window's high (or low) right at the last observation.
    up = _series([100.0, 99.0] + [99.0 + i for i in range(1, 39)])
    down = _series([100.0, 101.0] + [101.0 - i for i in range(1, 39)])
    up_stoch = technicals.stochastic_rsi(up, period=14)
    down_stoch = technicals.stochastic_rsi(down, period=14)
    assert up_stoch is not None and down_stoch is not None
    assert 0.0 <= up_stoch <= 100.0
    assert 0.0 <= down_stoch <= 100.0
    assert up_stoch > down_stoch


def test_stochastic_rsi_degenerate_range_falls_back_to_neutral():
    """A strictly monotonic series saturates RSI at exactly 100 for the whole
    rolling window, making the min-max range zero (undefined position within
    it) — documented fallback is neutral 50, not a guess at either extreme."""
    close = _series([100.0 + i for i in range(50)])
    assert technicals.stochastic_rsi(close, period=14) == 50.0


def test_atr_none_when_insufficient_history():
    assert technicals.atr(_series([105.0] * 5), _series([95.0] * 5), _series([100.0] * 5), period=14) is None


def test_atr_converges_to_constant_true_range():
    n = 30
    high = _series([105.0] * n)
    low = _series([95.0] * n)
    close = _series([100.0] * n)
    assert technicals.atr(high, low, close, period=14) == 10.0


def test_adx_none_when_insufficient_history():
    s = _series([100.0] * 10)
    assert technicals.adx(s, s, s, period=14) is None


def test_adx_higher_for_clean_trend_than_choppy_range():
    import math
    n = 40
    up_high = _series([100.0 + i * 2 for i in range(n)])
    up_low = _series([99.0 + i * 2 for i in range(n)])
    up_close = _series([99.5 + i * 2 for i in range(n)])
    trending_adx = technicals.adx(up_high, up_low, up_close, period=14)

    # Irregular bounded oscillation (varying phase/amplitude) rather than a
    # perfectly mirrored +1/-1 zigzag — the latter makes +DM and -DM cancel
    # to exactly zero on every bar, which is its own (correctly None) case,
    # not a representative "choppy but still has some daily direction" market.
    choppy_high = _series([101.0 + math.sin(i * 1.3) * 3 for i in range(n)])
    choppy_low = _series([99.0 + math.sin(i * 1.3 + 0.7) * 3 for i in range(n)])
    choppy_close = _series([100.0 + math.sin(i * 1.1) * 2 for i in range(n)])
    choppy_adx = technicals.adx(choppy_high, choppy_low, choppy_close, period=14)

    assert trending_adx is not None and choppy_adx is not None
    assert trending_adx > choppy_adx


def test_adx_none_on_perfectly_mirrored_moves_no_directional_dominance():
    """+DM and -DM cancel exactly on every bar (a perfectly symmetric
    high/low zigzag) — no directional dominance ever exists, so None
    ('undefined') is the correct result, not a crash."""
    n = 40
    high = _series(([102.0, 101.0] * 20)[:n])
    low = _series(([98.0, 99.0] * 20)[:n])
    close = _series(([100.0, 100.0] * 20)[:n])
    assert technicals.adx(high, low, close, period=14) is None
