"""FVG / Liquidity / Order Block Engine (Module 16.4)."""
import pandas as pd

from services import liquidity_structure as ls


def _bars(rows, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(rows), freq="D")
    o = [r[0] for r in rows]; h = [r[1] for r in rows]
    l = [r[2] for r in rows]; c = [r[3] for r in rows]
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c,
                         "volume": [1_000_000.0] * len(rows)}, index=idx)


# --- detect_fvg ---------------------------------------------------------
def test_detect_fvg_finds_unfilled_bullish_gap():
    rows = [
        (95, 100, 94, 99),
        (99, 110, 98, 109),      # impulse up
        (109, 115, 106, 113),    # low 106 > candle0 high 100 -> gap [100,106]
        (113, 114, 109, 110),    # consolidate, stays above the gap
        (110, 112, 109, 111),
    ]
    result = ls.detect_fvg(_bars(rows))
    assert result == [{"type": "bullish", "top": 106.0, "bottom": 100.0,
                       "size_pct": 5.41, "filled_pct": 0.0, "distance_pct": 7.21}]


def test_detect_fvg_marks_gap_as_fully_filled_after_retrace():
    rows = [
        (95, 100, 94, 99),
        (99, 110, 98, 109),
        (109, 115, 106, 113),
        (113, 114, 109, 110),
        (110, 112, 109, 111),
        (111, 111, 96, 97),   # dives back below the gap's bottom (100)
    ]
    result = ls.detect_fvg(_bars(rows))
    assert result[0]["filled_pct"] == 100.0


def test_detect_fvg_finds_bearish_gap():
    rows = [
        (110, 112, 108, 109),
        (109, 110, 95, 96),      # impulse down
        (96, 100, 90, 92),       # high 100 < candle0 low 108 -> gap [100,108]
        (92, 97, 91, 93),
    ]
    result = ls.detect_fvg(_bars(rows))
    assert result == [{"type": "bearish", "top": 108.0, "bottom": 100.0,
                       "size_pct": 8.6, "filled_pct": 0.0, "distance_pct": -11.83}]


def test_detect_fvg_empty_when_no_gaps():
    rows = [(100, 101, 99, 100.5) for _ in range(10)]
    assert ls.detect_fvg(_bars(rows)) == []


# --- liquidity_zones --------------------------------------------------------
def test_liquidity_zones_clusters_near_equal_swing_highs():
    level_path = ([100, 102, 101, 103] + [100, 110, 120, 115, 105] +
                  [108, 112, 120.2, 116, 106] + [109, 111, 113])
    rows = [(lv, lv + 1, lv - 1, lv + 0.5) for lv in level_path]
    zones = ls.liquidity_zones(_bars(rows), lookback=2, tolerance_pct=0.5, min_touches=2)
    assert zones["equal_highs"] == [121.1]


def test_liquidity_zones_empty_when_nothing_clusters():
    rows = [(100 + i, 101 + i, 99 + i, 100.5 + i) for i in range(10)]  # monotonic, no repeats
    zones = ls.liquidity_zones(_bars(rows), lookback=2, tolerance_pct=0.3, min_touches=2)
    assert zones == {"equal_highs": [], "equal_lows": []}


# --- detect_order_blocks -----------------------------------------------------
def test_detect_order_blocks_finds_bullish_block_before_up_impulse():
    baseline = [(100 + i * 0.1, 100 + i * 0.1 + 2, 100 + i * 0.1 - 2, 100 + i * 0.1 + 0.5)
               for i in range(16)]
    down_candle = (114.0, 114.5, 111.0, 111.5)
    impulse_up = (111.5, 125.0, 111.0, 124.0)
    result = ls.detect_order_blocks(_bars(baseline + [down_candle, impulse_up]),
                                    atr_period=14, impulse_mult=1.5)
    assert result == [{"type": "bullish", "top": 114.0, "bottom": 111.0, "impulse_index": 17}]


def test_detect_order_blocks_empty_on_quiet_market():
    rows = [(100 + i * 0.1, 100 + i * 0.1 + 1, 100 + i * 0.1 - 1, 100 + i * 0.1 + 0.2)
           for i in range(25)]
    assert ls.detect_order_blocks(_bars(rows)) == []


def test_detect_order_blocks_empty_on_too_short_history():
    rows = [(100, 101, 99, 100.5)] * 5
    assert ls.detect_order_blocks(_bars(rows), atr_period=14) == []
