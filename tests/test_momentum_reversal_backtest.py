from zoneinfo import ZoneInfo

import pandas as pd

from services import momentum_reversal_backtest as sut


NY = ZoneInfo("America/New_York")


def _history() -> pd.DataFrame:
    rows = []
    index = []
    for day in ("2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06", "2026-08-07"):
        for offset in range(12):
            close = 100.0 + offset * 0.01
            rows.append({
                "open": close, "high": close + 0.10, "low": close - 0.10,
                "close": close, "volume": 100.0,
            })
            index.append(pd.Timestamp(f"{day} 09:30", tz=NY) + pd.Timedelta(minutes=5 * offset))
    closes = [100.30, 100.15, 99.82, 99.95, 100.12, 100.40, 101.30, 102.20]
    for offset, close in enumerate(closes):
        rows.append({
            "open": closes[max(0, offset - 1)], "high": close + 0.10,
            "low": close - 0.10, "close": close, "volume": 300.0,
        })
        index.append(pd.Timestamp("2026-08-10 09:30", tz=NY) + pd.Timedelta(minutes=5 * offset))
    frame = pd.DataFrame(rows, index=pd.DatetimeIndex(index))
    frame.attrs.update({"source": "fixture", "feed": "historical_replay"})
    return frame


def test_replay_uses_production_engine_and_classifies_future_path():
    frame = _history()
    report = sut.replay_frames(
        {"TEST": frame, "SPY": frame.assign(close=100.0, open=100.0, high=100.1, low=99.9)},
        tickers=["TEST"],
        settings={
            "max_candle_age_minutes": 10_000_000,
            "candidate_score_min": 55,
            "min_rvol": 1.25,
            "level_reversal_min_strength": 70,
            "level_reversal_countertrend_min_strength": 82,
            "level_reversal_confirmation_bars": 2,
            "allow_statistical_mean_reversion": False,
            "min_rr": 1.4, "tp1_r": 1.8, "tp2_r": 2.8,
            "stop_buffer_atr": 0.15,
        },
    )
    reversals = [
        item for item in report["trades"] if item["setup_type"] == "LEVEL_REVERSAL"
    ]
    assert reversals
    assert reversals[0]["timestamp"] < frame.index[-1].isoformat()
    assert reversals[0]["outcome"] in {"TP1", "OPEN_HORIZON"}
    assert report["summary"]["all"]["by_setup"]["LEVEL_REVERSAL"]["signals"] >= 1


def test_metrics_never_treat_same_bar_stop_and_target_as_a_win():
    metrics = sut._metrics([{
        "outcome": "AMBIGUOUS_SAME_BAR", "result_r": 0.0, "mfe_r": 2.0, "mae_r": 1.0,
    }])
    assert metrics["resolved"] == 0
    assert metrics["win_rate_pct"] is None
    assert metrics["ambiguous"] == 1


def test_short_swing_outcome_uses_later_sessions_but_intraday_does_not():
    frame = _history()
    signal_time = frame[frame.index.date == pd.Timestamp("2026-08-10").date()].index[-2]
    next_day = pd.DataFrame(
        [{"open": 102.0, "high": 104.0, "low": 101.8, "close": 103.8, "volume": 300.0}],
        index=pd.DatetimeIndex([pd.Timestamp("2026-08-11 09:30", tz=NY)]),
    )
    extended = pd.concat([frame, next_day]).sort_index()
    base = {
        "direction": "long",
        "trade": {"tiers": [{"entry": 102.0, "stop": 100.0, "tp1": 103.6}]},
    }
    intraday = sut._outcome(extended, signal_time, {**base, "horizon": "INTRADAY"})
    swing = sut._outcome(extended, signal_time, {**base, "horizon": "SHORT_SWING"})
    assert intraday["outcome"] == "OPEN_EOD"
    assert swing["outcome"] == "TP1"


def test_news_overlay_is_point_in_time_and_excludes_future_headlines():
    class _Result:
        def fetchall(self):
            return [
                {
                    "ticker": "TEST", "published_at": "2026-08-10T13:00:00Z",
                    "headline": "known before signal", "event_strength": "medium",
                    "sentiment": "positive",
                },
                {
                    "ticker": "TEST", "published_at": "2026-08-10T15:00:00Z",
                    "headline": "future leak", "event_strength": "high",
                    "sentiment": "positive",
                },
            ]

    class _Conn:
        def execute(self, *_args, **_kwargs):
            return _Result()

    report = {"trades": [{"ticker": "TEST", "timestamp": "2026-08-10T10:00:00-04:00"}]}
    sut.attach_persisted_news(_Conn(), report)
    headlines = report["trades"][0]["news_context"]
    assert headlines
    assert {row["headline"] for row in headlines} == {"known before signal"}
    assert report["news_overlay"]["effect_on_scores"] == "NONE"
