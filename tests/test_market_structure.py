"""Market Structure Engine (Module 16.3) — swing points, HH/HL/LH/LL,
support/resistance clustering, breakout/false-breakout/retest."""
import numpy as np
import pandas as pd

from services import market_structure as ms


def _ohlc(level, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(level), freq="D")
    level = np.array(level, dtype="float64")
    return pd.DataFrame({"open": level, "high": level + 2, "low": level - 2,
                         "close": level, "volume": 1_000_000.0}, index=idx)


def _rising_zigzag():
    """Envelope: 100 -> 120(peak) -> 105(trough) -> 130(peak) -> 112(trough)
    -> 140(peak) -> 118(trough) -> 150(peak), 6 bars/leg — a clean HH+HL
    uptrend structure with 3 confirmable swing highs and 3 swing lows."""
    anchors = [100, 120, 105, 130, 112, 140, 118, 150]
    level = []
    for a, b in zip(anchors[:-1], anchors[1:]):
        level += list(np.linspace(a, b, 6))[:-1]
    level.append(anchors[-1])
    return level


# --- swing_points -------------------------------------------------------
def test_swing_points_detects_rising_peaks_and_troughs():
    df = ms.swing_points(_ohlc(_rising_zigzag()), lookback=2)
    highs = df.loc[df["swing_high"], "high"].tolist()
    lows = df.loc[df["swing_low"], "low"].tolist()
    assert highs == sorted(highs)          # each swing high > the previous
    assert lows == sorted(lows)            # each swing low > the previous
    assert len(highs) >= 3
    assert len(lows) >= 3


def test_swing_points_flat_series_has_no_swings():
    df = ms.swing_points(_ohlc([100.0] * 20), lookback=2)
    assert not df["swing_high"].any()
    assert not df["swing_low"].any()


# --- structure_label ------------------------------------------------------
def test_structure_label_none_with_too_little_history():
    assert ms.structure_label(_ohlc([100.0] * 5), lookback=2) is None


def test_structure_label_hh_hl_on_rising_zigzag():
    label = ms.structure_label(_ohlc(_rising_zigzag()), lookback=2)
    assert label["last_swing_high"]["label"] == "HH"
    assert label["last_swing_low"]["label"] == "HL"


def test_structure_label_lh_ll_on_falling_zigzag():
    falling = [200.0 - (level_value - 100.0) for level_value in _rising_zigzag()]
    label = ms.structure_label(_ohlc(falling), lookback=2)
    assert label["last_swing_high"]["label"] == "LH"
    assert label["last_swing_low"]["label"] == "LL"


# --- support_resistance -----------------------------------------------------
def test_support_resistance_ranks_nearest_to_current_price_first():
    levels = ms.support_resistance(_ohlc(_rising_zigzag()), lookback=2, min_touches=1)
    assert levels["resistance"] == sorted(levels["resistance"], reverse=True)
    assert levels["support"] == sorted(levels["support"], reverse=True)
    assert levels["resistance"][0] == 142.0
    assert levels["support"][0] == 116.0


def test_support_resistance_min_touches_filters_single_touch_levels():
    levels = ms.support_resistance(_ohlc(_rising_zigzag()), lookback=2, min_touches=5)
    assert levels == {"support": [], "resistance": []}


# --- detect_breakout ---------------------------------------------------------
def _levels_from_base_zigzag():
    return ms.support_resistance(_ohlc(_rising_zigzag()), lookback=2, min_touches=1)


def test_detect_breakout_holding_above_resistance():
    df = _ohlc(_rising_zigzag())   # ends at 150, already above the 142 level
    result = ms.detect_breakout(df, _levels_from_base_zigzag(), lookback_bars=5)
    assert result["event"] == "breakout"
    assert result["level"] == 142.0


def test_detect_breakout_false_breakout_when_pullback_holds_below():
    tail = [148, 143, 139, 138, 138]   # broke 142, then settled clearly below it
    df = _ohlc(_rising_zigzag() + tail)
    result = ms.detect_breakout(df, _levels_from_base_zigzag(), lookback_bars=5)
    assert result == {"level_type": "resistance", "level": 142.0,
                      "event": "false_breakout", "distance_pct": -2.82}


def test_detect_breakout_retest_when_pullback_holds_near_the_level():
    tail = [148, 145, 143, 142.5, 141.8]   # broke 142, pulled back to hover right at it
    df = _ohlc(_rising_zigzag() + tail)
    result = ms.detect_breakout(df, _levels_from_base_zigzag(), lookback_bars=5)
    assert result["event"] == "retest"
    assert result["level"] == 142.0


def test_detect_breakout_none_when_price_stays_well_inside_the_range():
    tail = [126, 127, 128, 126, 127]   # nowhere near any level
    df = _ohlc(_rising_zigzag() + tail)
    result = ms.detect_breakout(df, _levels_from_base_zigzag(), lookback_bars=5)
    assert result is None


def test_detect_breakout_none_when_no_levels_supplied():
    df = _ohlc(_rising_zigzag())
    assert ms.detect_breakout(df, {"support": [], "resistance": []}) is None
