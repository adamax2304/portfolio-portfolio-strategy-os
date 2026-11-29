"""Corporate Actions Safety Check (Batch 17.8) — anomalous single-day
discontinuity detection, relative to a ticker's OWN recent volatility."""
import pandas as pd

from services import corporate_actions as ca


def _ohlc(closes):
    idx = pd.date_range("2026-01-01", periods=len(closes), freq="D")
    s = pd.Series(closes, index=idx, dtype="float64")
    return pd.DataFrame({"open": s, "high": s * 1.01, "low": s * 0.99,
                         "close": s, "volume": 1_000_000.0}, index=idx)


def test_detect_discontinuity_none_on_quiet_series():
    closes = [100.0 * (1.001 ** i) for i in range(65)]   # smooth ~0.1%/day drift
    assert ca.detect_discontinuity(_ohlc(closes)) is None


def test_detect_discontinuity_flags_anomalous_jump_on_a_quiet_ticker():
    closes = [100.0] * 64 + [150.0]   # flat, then +50% on the last day
    result = ca.detect_discontinuity(_ohlc(closes))
    assert result is not None
    assert result["change_pct"] == 50.0
    assert result["typical_daily_move_pct"] == 0.0


def test_detect_discontinuity_does_not_flag_a_ticker_that_is_normally_volatile():
    # alternating +/-10% swings all along, then a 45% move on the last day —
    # 45 / 10 = 4.5x, below the 5x-of-typical bar, so NOT flagged even
    # though 45% alone clears the flat threshold_pct.
    closes = [100.0]
    for i in range(64):
        closes.append(closes[-1] * (1.10 if i % 2 == 0 else 1 / 1.10))
    closes.append(closes[-1] * 1.45)
    result = ca.detect_discontinuity(_ohlc(closes))
    assert result is None


def test_detect_discontinuity_none_below_flat_threshold():
    closes = [100.0] * 64 + [120.0]   # +20%, below the default 40% threshold
    assert ca.detect_discontinuity(_ohlc(closes)) is None


def test_detect_discontinuity_none_on_too_short_history():
    closes = [100.0] * 10 + [150.0]
    assert ca.detect_discontinuity(_ohlc(closes), lookback=60) is None


def test_detect_discontinuity_respects_custom_threshold():
    closes = [100.0] * 64 + [125.0]   # +25%
    assert ca.detect_discontinuity(_ohlc(closes), threshold_pct=40.0) is None
    result = ca.detect_discontinuity(_ohlc(closes), threshold_pct=20.0)
    assert result is not None
