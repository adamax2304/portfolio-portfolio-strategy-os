from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd

from app.config import Config
from services import db, intraday_setup as sut, portfolio, trade_signals


NY = ZoneInfo("America/New_York")
NOW = datetime(2026, 8, 12, 10, 0, tzinfo=NY)


def _frame(current_closes, *, current_volume=300.0, prior_volume=100.0,
           long_prior_tail=False):
    rows = []
    index = []
    prior_dates = ["2026-08-07", "2026-08-10", "2026-08-11"]
    for date in prior_dates:
        count = 12 if long_prior_tail else len(current_closes)
        for offset in range(count):
            ts = pd.Timestamp(f"{date} 09:30", tz=NY) + pd.Timedelta(minutes=5 * offset)
            close = 100.0 + offset * 0.01
            rows.append({
                "open": close - 0.02, "high": close + 0.10,
                "low": close - 0.10, "close": close,
                "volume": prior_volume if offset < len(current_closes) else 10_000.0,
            })
            index.append(ts)
    date = "2026-08-12"
    for offset, close in enumerate(current_closes):
        ts = pd.Timestamp(f"{date} 09:30", tz=NY) + pd.Timedelta(minutes=5 * offset)
        previous = current_closes[max(0, offset - 1)]
        rows.append({
            "open": float(previous), "high": float(close) + 0.10,
            "low": float(close) - 0.10, "close": float(close),
            "volume": current_volume,
        })
        index.append(ts)
    frame = pd.DataFrame(rows, index=pd.DatetimeIndex(index))
    frame.attrs.update({"source": "fixture", "feed": "realtime"})
    return frame


def _benchmark(closes):
    return _frame(closes, current_volume=100.0, prior_volume=100.0)


def test_tod_rvol_uses_same_minute_not_full_day_volume():
    frame = _frame([100, 100.1, 100.2, 100.4, 100.8, 102],
                   current_volume=200, long_prior_tail=True)
    result = sut.time_of_day_rvol(frame)
    assert result["status"] == "AVAILABLE"
    assert result["value"] == 2.0
    assert result["comparison_sessions"] == 3


def test_or5_or15_or30_are_available():
    result = sut.opening_ranges(_frame([100, 100.1, 100.2, 100.4, 100.8, 102]))
    assert set(result) == {"OR5", "OR15", "OR30"}
    assert all(result[key]["status"] == "AVAILABLE" for key in result)
    assert result["OR5"]["volume"] == 300.0
    assert result["OR15"]["volume"] == 900.0


def test_passed_breakout_level_is_not_a_future_confirmation_entry():
    settings = {"min_stop_pct": 0, "min_stop_atr": 0, "tp1_r": 1.8,
                "tp2_r": 2.8, "min_rr": 1.2, "stop_buffer_atr": 0.1}
    long_plan = sut.construct_trade(
        "OPENING_RANGE_BREAKOUT", _frame([49.055]), close=49.055,
        support=48.4, resistance=49.025, vwap=48.7, avwap=None, atr=1.0,
        direction="long", settings=settings,
    )
    short_plan = sut.construct_trade(
        "MOMENTUM_BREAKOUT", _frame([100.0]), close=100.0,
        support=100.2, resistance=100.6, vwap=100.4, avwap=None, atr=1.0,
        direction="short", settings=settings,
    )

    assert long_plan["valid"] is True
    assert [tier["name"] for tier in long_plan["tiers"]] == ["preferred"]
    assert short_plan["valid"] is True
    assert [tier["name"] for tier in short_plan["tiers"]] == ["preferred"]


def test_strong_level_map_uses_preexisting_daily_and_hourly_levels():
    levels = sut.strong_level_map(
        _frame([100.3, 100.15, 99.82, 99.95, 100.12, 100.4]),
        atr=1.0,
    )
    assert levels
    previous_low = next(
        level for level in levels if "PREVIOUS_DAY_LOW" in level["sources"]
    )
    assert previous_low["role"] == "support"
    assert previous_low["strength"] >= 70
    assert previous_low["primary_timeframe"] == "1D"


def test_failed_breakdown_reversal_requires_reclaim_structure_and_trigger_close():
    frame = _frame([100.3, 100.15, 99.82, 99.95, 100.12, 100.4])
    result = sut.analyze(
        frame, market_frame=_benchmark([100] * 6), daily_atr=1.0,
        direction="long",
        trend_context={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
        now=NOW,
    )
    assert result["setup_type"] == "LEVEL_REVERSAL"
    assert result["activation_ready"] is True
    evidence = result["directional_evidence"]
    assert evidence["state"] == "CONFIRMED"
    assert evidence["subtype"] == "FAILED_BREAKDOWN_REVERSAL"
    assert evidence["sweep"] is True
    assert evidence["level_strength"] >= 70
    assert result["trade"]["stop_basis"] == "level-test rejection extreme"
    assert result["trade"]["stop"] < evidence["structural_invalidation"]
    assert result["trade"]["tiers"][0]["name"] == "preferred"


def test_reclaimed_level_without_trigger_break_is_watch_not_entry_ready():
    frame = _frame([100.3, 100.15, 99.82, 99.95, 100.05, 100.10])
    result = sut.analyze(
        frame, market_frame=_benchmark([100] * 6), daily_atr=1.0,
        direction="long", now=NOW,
    )
    assert result["setup_type"] == "LEVEL_REVERSAL"
    assert result["status"] == "WATCH"
    assert result["activation_ready"] is False
    assert result["directional_evidence"]["state"] == "RECLAIMED"
    assert result["trade"]["valid"] is True
    assert result["trade"]["tiers"][0]["name"] == "confirmation"
    assert "not confirmed" in " ".join(result["activation_blockers"])


def test_single_touch_without_rejection_is_not_a_level_reversal_setup():
    frame = _frame([100.3, 100.2, 100.1, 99.82, 99.78, 99.75])
    result = sut.analyze(
        frame, market_frame=_benchmark([100] * 6), daily_atr=1.0,
        direction="long", now=NOW,
    )
    assert result["setup_type"] != "LEVEL_REVERSAL"
    assert result["activation_ready"] is False


def test_failed_breakout_reversal_is_symmetric_for_shorts():
    frame = _frame([99.8, 100.0, 100.25, 100.10, 99.95, 99.70])
    result = sut.analyze(
        frame, market_frame=_benchmark([100] * 6), daily_atr=1.0,
        direction="short",
        trend_context={"1h": {"direction": "down"}, "15m": {"direction": "down"}},
        now=NOW,
    )
    assert result["setup_type"] == "LEVEL_REVERSAL"
    assert result["activation_ready"] is True
    evidence = result["directional_evidence"]
    assert evidence["state"] == "CONFIRMED"
    assert evidence["subtype"] == "FAILED_BREAKOUT_REVERSAL"
    assert result["trade"]["stop"] > evidence["structural_invalidation"]
    assert result["trade"]["tp1"] < result["trade"]["tiers"][0]["entry"]


def test_level_reversal_low_rvol_remains_watch_only():
    frame = _frame(
        [100.3, 100.15, 99.82, 99.95, 100.12, 100.4], current_volume=40,
    )
    result = sut.analyze(
        frame, market_frame=_benchmark([100] * 6), daily_atr=1.0,
        direction="long",
        trend_context={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
        now=NOW,
    )
    assert result["setup_type"] == "LEVEL_REVERSAL"
    assert result["directional_evidence"]["state"] == "CONFIRMED"
    assert result["activation_ready"] is False
    assert "TOD RVOL is below the configured confirmation floor" in result["activation_blockers"]


def test_confirmed_reversal_without_15m_alignment_remains_watch():
    result = sut.analyze(
        _frame([100.3, 100.15, 99.82, 99.95, 100.12, 100.4]),
        market_frame=_benchmark([100] * 6), daily_atr=1.0,
        direction="long",
        trend_context={"1h": {"direction": "mixed"}, "15m": {"direction": "down"}},
        now=NOW,
    )
    assert result["setup_type"] == "LEVEL_REVERSAL"
    assert result["directional_evidence"]["state"] == "CONFIRMED"
    assert result["activation_ready"] is False
    assert "15m trend has not confirmed" in " ".join(result["activation_blockers"])


def test_rejection_without_liquidity_sweep_is_watch_not_entry():
    frame = _frame([100.30, 100.20, 100.08, 100.08, 100.12, 100.40])
    current = sut._sessions(sut._normalise_frame(frame))[-1].copy()
    current.iloc[2, current.columns.get_loc("low")] = 99.97
    current.iloc[2, current.columns.get_loc("high")] = 100.10
    level = {
        "level_id": "fixture-support", "price": 100.0, "primary_price": 100.0,
        "role": "support", "strength": 90.0, "primary_source": "DAILY_SWING_LOW",
        "primary_timeframe": "1D", "confluence_count": 1,
    }
    evidence = sut._detect_level_reversal(
        current, levels=[level], direction="long", atr=1.0,
        trend_context={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
        settings={
            "level_reversal_require_15m_hold": False,
            "level_reversal_min_local_volume_ratio": 0.0,
            "level_reversal_require_sweep_for_entry": True,
        },
        rvol_value=2.0,
    )
    assert evidence["state"] == "CONFIRMED"
    assert evidence["watchable"] is True
    assert evidence["sweep"] is False
    assert evidence["valid"] is False
    assert "liquidity sweep" in " ".join(evidence["blockers"])


def test_orb_rvol_rs_vwap_creates_structural_candidate():
    stock = _frame([100, 100.1, 100.2, 100.4, 100.8, 102])
    market = _benchmark([100, 100, 100, 100, 100, 100])
    sector = _benchmark([100, 100, 100.1, 100.1, 100.2, 100.3])
    result = sut.analyze(
        stock, market_frame=market, sector_frame=sector,
        daily_atr=1.0, now=NOW,
    )
    assert result["setup_type"] == "OPENING_RANGE_BREAKOUT"
    assert result["rvol_tod"]["value"] == 3.0
    assert result["relative_strength"]["market_pct"] > 0
    assert result["trade"]["valid"] is True
    assert result["activation_ready"] is True


def test_stale_opening_range_breakout_cannot_remain_a_direct_candidate():
    # Seven successive closes above OR15 are a trend state, not a fresh ORB
    # entry. A new pullback/re-break may later create a different setup.
    result = sut.analyze(
        _frame([100, 100.1, 100.2, 100.5, 100.8, 101.0, 101.2, 101.4, 101.2, 101.1]),
        market_frame=_benchmark([100] * 10), daily_atr=1.0, now=NOW,
    )
    assert result["setup_type"] == "NONE"
    assert result["activation_ready"] is False
    freshness = result["breakout_freshness"]
    assert freshness["valid"] is False
    assert freshness["confirmed_bars"] > freshness["max_age_bars"]


def test_breakout_with_low_tod_rvol_is_not_candidate():
    result = sut.analyze(
        _frame([100, 100.1, 100.2, 100.4, 100.8, 102], current_volume=80),
        market_frame=_benchmark([100, 100, 100, 100, 100, 100]),
        daily_atr=1.0, now=NOW,
    )
    assert result["setup_type"] != "OPENING_RANGE_BREAKOUT"
    assert result["activation_ready"] is False


def test_mexc_policy_keeps_low_rvol_informational_not_a_setup_veto():
    frame = _frame([100, 100.1, 100.2, 100.4, 100.8, 102], current_volume=80)
    market = _benchmark([100, 100, 100, 100, 100, 100])
    cfg = {"rvol_informational_only": True, "candidate_score_min": 58}
    result = sut.analyze(
        frame, market_frame=market,
        daily_atr=1.0, now=NOW,
        cfg=cfg,
    )
    assert result["setup_type"] == "OPENING_RANGE_BREAKOUT"
    assert result["activation_ready"] is True
    assert result["data_quality"]["volume_policy"] == "INFORMATIONAL"
    assert result["data_quality"]["volume_confirmed"] is False
    assert result["data_quality"]["volume_gate_passed"] is True
    assert "RVOL informational" in result["reasons"]
    activation = sut.evaluate_activation(result, frame, market_frame=market, cfg=cfg, now=NOW)
    assert activation["activated"] is True
    assert activation["checks"]["volume_confirmed"] is False
    assert activation["checks"]["volume_gate_passed"] is True


def test_breakout_four_atr_from_vwap_is_chase_blocked():
    result = sut.analyze(
        _frame([100, 100.1, 100.2, 100.4, 100.8, 102]),
        market_frame=_benchmark([100, 100, 100, 100, 100, 100]),
        daily_atr=0.20, now=NOW,
    )
    assert abs(result["atr_extension"]) > 4
    assert result["activation_ready"] is False
    assert result["penalties"]["chase"] > 0


def test_pltr_pullback_archetype_requires_hold_not_price_touch():
    valid = _frame([100, 102, 103, 102.5, 102.0, 102.2])
    market = _benchmark([100, 100, 100, 100, 100, 100])
    bundle = sut.analyze(valid, market_frame=market, daily_atr=1.0, now=NOW)
    assert bundle["setup_type"] == "PULLBACK_CONTINUATION"

    failed = valid.copy()
    failed.iloc[-1, failed.columns.get_loc("low")] = 101.5
    failed.iloc[-1, failed.columns.get_loc("close")] = 101.7
    activation = sut.evaluate_activation(
        bundle, failed, market_frame=market, now=NOW,
    )
    assert activation["activated"] is False
    assert activation["checks"]["same_setup"] is False


def test_vwap_cross_without_volume_is_not_signal():
    frame = _frame([100, 99.8, 99.6, 99.7, 99.9, 100.1], current_volume=60)
    result = sut.analyze(
        frame, market_frame=_benchmark([100, 100, 100, 100, 100, 100]),
        daily_atr=1.0, now=NOW,
    )
    assert result["setup_type"] != "VWAP_RECLAIM"
    assert result["activation_ready"] is False


def test_relative_strength_can_be_positive_market_but_negative_sector():
    result = sut.intraday_relative_strength(
        _frame([100, 100.2, 100.4, 100.6, 100.8, 101.0]),
        _benchmark([100, 100, 100, 100, 100, 100]),
        _benchmark([100, 100.3, 100.6, 100.9, 101.2, 101.5]),
    )
    assert result["market_pct"] > 0
    assert result["sector_pct"] < 0


def test_short_orb_has_directional_rs_and_valid_inverse_trade_geometry():
    result = sut.analyze(
        _frame([100, 99.9, 99.8, 99.6, 99.2, 98]),
        market_frame=_benchmark([100, 100, 100, 100, 100, 100]),
        daily_atr=1.0, direction="short", now=NOW,
    )
    assert result["setup_type"] == "OPENING_RANGE_BREAKOUT"
    assert result["direction"] == "short"
    assert result["components"]["relative_strength"] > 0
    assert result["trade"]["valid"] is True
    for tier in result["trade"]["tiers"]:
        assert tier["tp1"] < tier["entry"] < tier["stop"]


def test_invalid_rr_tiers_are_removed_from_execution_plan():
    current = sut._sessions(_frame([100, 100.2, 100.4, 100.6, 100.8, 101]))[-1]
    trade = sut.construct_trade(
        "MOMENTUM_BREAKOUT", current, close=101.0, support=100.0,
        resistance=100.9, vwap=100.2, avwap=100.1, atr=1.0,
        direction="long", settings={"min_rr": 3.0, "tp1_r": 1.8, "tp2_r": 2.8},
    )
    assert trade["valid"] is False
    assert trade["tiers"] == []


def test_fresh_secondary_offering_reroutes_or_blocks_technical_spec():
    result = sut.analyze(
        _frame([100, 100.1, 100.2, 100.4, 100.8, 102]),
        market_frame=_benchmark([100, 100, 100, 100, 100, 100]),
        daily_atr=1.0,
        event={"material": True, "risk": "HIGH", "type": "secondary_offering"},
        now=NOW,
    )
    assert result["lane"] == sut.EVENT_SPEC


def test_stale_intraday_frame_is_data_blocked():
    result = sut.analyze(
        _frame([100, 100.1, 100.2, 100.4, 100.8, 102]),
        market_frame=_benchmark([100, 100, 100, 100, 100, 100]),
        now=datetime(2026, 8, 12, 13, 0, tzinfo=NY),
    )
    assert result["status"] == "DATA_BLOCKED"
    assert result["data_quality"]["candles"] == "STALE"


def test_timestamp_column_fallback_is_parsed():
    frame = _frame([100, 100.1, 100.2, 100.4, 100.8, 102]).reset_index()
    frame = frame.rename(columns={"index": "timestamp"})
    assert sut.time_of_day_rvol(frame)["status"] == "AVAILABLE"


def test_automatic_speculative_pipeline_uses_shared_technical_engine(monkeypatch):
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    state = portfolio.build_state([], {}, cfg.target_allocations)
    stock = _frame([100, 100.1, 100.2, 100.4, 100.8, 102])
    market = _benchmark([100, 100, 100, 100, 100, 100])
    fixed_now = stock.index[-1].to_pydatetime()

    class _FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(trade_signals.intraday_setup, "datetime", _FixedDateTime)
    quote = SimpleNamespace(
        ok=True, price=102.0, rsi=64.0, ma20=100.0, ma50=98.0,
        ma200=90.0, beta=1.2, volume_ratio=3.0,
        avg_dollar_volume=5_000_000.0, return_20d_pct=8.0, atr=1.0,
        sector=None, underlying_ticker=None,
    )

    frame_map = {"IONQ": stock, "SPY": market}
    monkeypatch.setattr(
        trade_signals.intraday_data, "shared_5m_frames",
        lambda cfg, tickers, **kwargs: {
            ticker: frame_map.get(ticker, market) for ticker in tickers
        },
    )
    monkeypatch.setattr(trade_signals, "_market_intraday_context", lambda *a, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": None,
        "intraday_timeframes": {}, "intraday_conflict": False,
    })
    monkeypatch.setattr(trade_signals, "_market_data_layer", lambda *a, **kw: {
        "alignment": None, "structure_pattern": None, "structure_detail": None,
        "support_resistance": None, "breakout": None, "fvg": None,
        "technical_score": None, "indicators": None, "liquidity_zones": None,
        "order_blocks": [], "intraday_timeframes": {}, "intraday_conflict": False,
        "corporate_action_flag": None, "mtf_detail": None,
    })
    monkeypatch.setattr(
        trade_signals.live_quote, "build_live_quote_context",
        lambda cfg, ticker, yfinance_price, **kw: {
            "source": "fixture", "live_price": yfinance_price,
            "timestamp": frame_map["IONQ"].index[-1].isoformat(), "data_age_seconds": 1.0,
            "session": "REGULAR", "freshness": "FRESH", "conflict": None,
        },
    )
    monkeypatch.setattr(trade_signals.short_interest, "fetch", lambda *a, **kw: {
        "status": "partial", "short_percent_of_float": None, "short_ratio": None,
    })
    monkeypatch.setattr(trade_signals.analyst_revisions, "fetch", lambda *a, **kw: {
        "status": "partial", "latest_buy_share_pct": None, "buy_share_delta_pct": None,
    })

    signal = trade_signals.build_speculative_signal(
        cfg, state, conn, {"IONQ": quote}, ["IONQ"], market_regime="bull",
    )

    assert signal is not None
    shared = signal.ai_review_details["intraday_setup_v2"]
    assert shared["lane"] == sut.TECHNICAL_SPEC
    assert shared["setup_type"] == "OPENING_RANGE_BREAKOUT"
    assert signal.total_score_breakdown["source"] == "technical_spec_v2"
    assert signal.confidence_breakdown["fundamental"] == 0.0
    assert signal.confidence_breakdown["catalyst"] == 0.0
    assert signal.horizon == "same session"
    assert signal.entry_tiers
    assert all(row["status"] == "PASS" for row in signal.reward_risk_by_tier.values()
               if row["entry"] is not None)
    assert conn.execute("SELECT COUNT(*) FROM intraday_setup_state").fetchone()[0] == 1

    bearish = _frame([100, 99.9, 99.8, 99.6, 99.2, 98])
    frame_map["IONQ"] = bearish
    short_quote = SimpleNamespace(
        **{**quote.__dict__, "price": 98.0, "rsi": 45.0, "ma20": 100.0,
           "ma50": 102.0, "return_20d_pct": -8.0}
    )
    short_signal = trade_signals.build_speculative_signal(
        cfg, state, conn, {"IONQ": short_quote}, ["IONQ"], market_regime="bear",
    )
    assert short_signal is not None
    short_setup = short_signal.ai_review_details["intraday_setup_v2"]
    assert short_setup["direction"] == "short"
    assert short_signal.stop_price > short_signal.entry_tiers["preferred"]
    assert short_signal.target_prices[0] < short_signal.entry_tiers["preferred"]


def test_shared_structural_levels_never_invert_for_a_stale_live_price(monkeypatch):
    """Regression (2026-08-12 spec_consult stop-above-entry bug): construct_trade()
    in services/intraday_setup.py anchors stop/tp1/tp2 to the 5m frame's own
    close, not the separately-fetched live quote price that _make_speculative_
    signal() uses as entry_price everywhere else. Confirmed live on EAT, CRWV,
    HPE, AU — when the two prices drift apart (a slightly-stale frame vs. a
    fresher/lower live quote), a *geometrically self-consistent* long
    structural trade can still report a stop above the live price, or targets
    straddling it. The construction must fall back to the safe,
    entry_price-anchored percentage plan instead of surfacing those inverted
    levels; short setups keep their intentionally-inverted geometry (see
    test_short_orb_has_directional_rs_and_valid_inverse_trade_geometry above)
    and are untouched by this guard."""
    from services import speculative

    cfg = Config(load_env=False)
    stock = _frame([100, 100.1, 100.2, 100.4, 100.8, 102])
    market = _benchmark([100, 100, 100, 100, 100, 100])
    fixed_now = stock.index[-1].to_pydatetime()

    class _FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(trade_signals.intraday_setup, "datetime", _FixedDateTime)

    # The 5m frame still closed at $102 (structurally valid stop/tp1/tp2 of
    # 100.43/104.82/106.39 relative to that close), but the live quote has
    # since dropped to $99 -- putting the "valid" structural stop above the
    # actual current price for what is otherwise a clean long setup.
    quote = SimpleNamespace(
        ok=True, price=99.0, rsi=64.0, ma20=100.0, ma50=98.0,
        ma200=90.0, beta=1.2, volume_ratio=3.0,
        avg_dollar_volume=5_000_000.0, return_20d_pct=8.0, atr=1.0,
        sector=None, underlying_ticker=None,
    )
    frame_map = {"IONQ": stock, "SPY": market}
    monkeypatch.setattr(
        trade_signals.intraday_data, "shared_5m_frames",
        lambda cfg, tickers, **kwargs: {
            ticker: frame_map.get(ticker, market) for ticker in tickers
        },
    )
    monkeypatch.setattr(trade_signals, "_market_intraday_context", lambda *a, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": None,
        "intraday_timeframes": {}, "intraday_conflict": False,
    })
    monkeypatch.setattr(trade_signals, "_market_data_layer", lambda *a, **kw: {
        "alignment": None, "structure_pattern": None, "structure_detail": None,
        "support_resistance": None, "breakout": None, "fvg": None,
        "technical_score": None, "indicators": None, "liquidity_zones": None,
        "order_blocks": [], "intraday_timeframes": {}, "intraday_conflict": False,
        "corporate_action_flag": None, "mtf_detail": None,
    })
    monkeypatch.setattr(
        trade_signals.live_quote, "build_live_quote_context",
        lambda cfg, ticker, yfinance_price, **kw: {
            "source": "fixture", "live_price": yfinance_price,
            "timestamp": stock.index[-1].isoformat(), "data_age_seconds": 1.0,
            "session": "REGULAR", "freshness": "FRESH", "conflict": None,
        },
    )
    monkeypatch.setattr(trade_signals.short_interest, "fetch", lambda *a, **kw: {
        "status": "partial", "short_percent_of_float": None, "short_ratio": None,
    })
    monkeypatch.setattr(trade_signals.analyst_revisions, "fetch", lambda *a, **kw: {
        "status": "partial", "latest_buy_share_pct": None, "buy_share_delta_pct": None,
    })

    thresholds = cfg.strategy.get("speculative_thresholds", {})
    feats = speculative.build_speculative_features(
        quote, False, False, False, False, thresholds)
    score = trade_signals._spec_score(feats)
    spec_cfg = cfg.speculative_cfg

    signal = trade_signals._make_speculative_signal(
        cfg, spec_cfg, 50.0, [], score, "IONQ", feats, quote, 25.0,
        benchmark_return_pct=0.0, market_regime="bull",
    )

    shared = signal.ai_review_details["intraday_setup_v2"]
    assert shared["direction"] == "long"
    assert shared["trade"]["valid"] is True
    # Confirms this test actually exercises the drifted-price path: the raw
    # structural candidate really was above the live quote.
    assert shared["trade"]["stop"] > quote.price

    construction = signal.ai_review_details.get("trade_construction") or {}
    assert construction.get("source") != "shared_intraday_setup_v2"
    assert construction.get("direct_entry_valid") is False

    assert signal.stop_price < signal.entry_price < min(signal.target_prices)


def test_short_without_structural_levels_never_inherits_long_fallback(monkeypatch):
    from services import speculative

    cfg = Config(load_env=False)
    quote = SimpleNamespace(
        ok=True, price=14.12, rsi=76.0, ma20=13.0, ma50=12.0,
        ma200=11.0, beta=1.0, volume_ratio=0.56,
        avg_dollar_volume=5_000_000.0, return_20d_pct=8.0, atr=0.5,
        sector=None, underlying_ticker=None,
    )
    monkeypatch.setattr(
        trade_signals.live_quote, "build_live_quote_context",
        lambda cfg, ticker, price, **kw: {
            "source": "fixture", "live_price": price,
            "timestamp": NOW.isoformat(), "data_age_seconds": 1.0,
            "session": "REGULAR", "freshness": "FRESH", "conflict": None,
        },
    )
    monkeypatch.setattr(trade_signals.intraday_data, "shared_5m_frames",
                        lambda *a, **kw: {})
    monkeypatch.setattr(trade_signals.intraday_setup, "analyze_bilateral",
                        lambda *a, **kw: {"selected": {
                            "direction": "short", "lane": sut.TECHNICAL_SPEC,
                            "status": "WATCH", "setup_type": "LEVEL_REVERSAL",
                            "score": 45, "trade": {"valid": False},
                        }, "directions": {}})
    monkeypatch.setattr(trade_signals, "_market_intraday_context", lambda *a, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": None,
        "intraday_timeframes": {}, "intraday_conflict": False,
    })
    monkeypatch.setattr(trade_signals, "_market_data_layer", lambda *a, **kw: {
        "alignment": None, "structure_pattern": None, "structure_detail": None,
        "support_resistance": None, "breakout": None, "fvg": None,
        "technical_score": None, "indicators": None, "liquidity_zones": None,
        "order_blocks": [], "intraday_timeframes": {}, "intraday_conflict": False,
        "corporate_action_flag": None, "mtf_detail": None,
    })
    monkeypatch.setattr(trade_signals.short_interest, "fetch", lambda *a, **kw: {
        "status": "partial", "short_percent_of_float": None,
    })
    monkeypatch.setattr(trade_signals.analyst_revisions, "fetch", lambda *a, **kw: {
        "status": "partial", "buy_share_delta_pct": None,
    })
    feats = speculative.build_speculative_features(
        quote, False, False, False, False,
        cfg.strategy.get("speculative_thresholds", {}),
    )
    signal = trade_signals._make_speculative_signal(
        cfg, cfg.speculative_cfg, 50.0, [], 45.0, "USDE", feats,
        quote, 10.0, benchmark_return_pct=0.0, market_regime="bull",
    )
    assert signal.action == "data_blocked"
    assert signal.signal_status == "DATA_BLOCKED"
    assert signal.entry_price is None
    assert signal.stop_price is None
    assert signal.target_prices == []
    assert signal.amount_usd == 0.0


def test_blocked_shared_setup_does_not_zero_idea_entry_scores(monkeypatch):
    """Regression (spec_consult zero-score bug, 2026-08-12): when
    shared_5m_frames comes back empty for every symbol (Twelve Data
    credit/rate limit exhausted, Yahoo fallback also empty, etc.),
    intraday_setup.analyze() returns a DATA_BLOCKED bundle whose default
    lane is still TECHNICAL_SPEC with score=0.0 and empty components.

    spec_consult.consult() calls _make_speculative_signal() directly
    (not build_speculative_signal(), which has its own unrelated
    no-setup-confirmation filter) — this is the exact path that produced
    idea_quality_score=entry_quality_score=total_score=0.0 for every
    ticker regardless of how strong the underlying technical setup was.
    Before the fix, the blocked bundle was treated as authoritative
    purely from `lane`, discarding the real idea/entry quality already
    computed from feats/quote (RSI, volume, SI/AR tiers — none of which
    depend on 5m bars) and replacing it with a fabricated 0/100 read. It
    must instead fall back to the deterministic quality/_total_score
    computation."""
    from services import speculative

    cfg = Config(load_env=False)
    quote = SimpleNamespace(
        ok=True, price=102.0, rsi=64.0, ma20=100.0, ma50=98.0,
        ma200=90.0, beta=1.2, volume_ratio=3.0,
        avg_dollar_volume=5_000_000.0, return_20d_pct=8.0, atr=1.0,
        sector=None, underlying_ticker=None,
    )

    # No frames for any requested symbol — exactly what a Twelve Data
    # budget_limited response plus an empty Yahoo fallback looks like.
    monkeypatch.setattr(
        trade_signals.intraday_data, "shared_5m_frames",
        lambda cfg, tickers, **kwargs: {},
    )
    monkeypatch.setattr(trade_signals, "_market_intraday_context", lambda *a, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": None,
        "intraday_timeframes": {}, "intraday_conflict": False,
    })
    monkeypatch.setattr(trade_signals, "_market_data_layer", lambda *a, **kw: {
        "alignment": None, "structure_pattern": None, "structure_detail": None,
        "support_resistance": None, "breakout": None, "fvg": None,
        "technical_score": None, "indicators": None, "liquidity_zones": None,
        "order_blocks": [], "intraday_timeframes": {}, "intraday_conflict": False,
        "corporate_action_flag": None, "mtf_detail": None,
    })
    monkeypatch.setattr(
        trade_signals.live_quote, "build_live_quote_context",
        lambda cfg, ticker, yfinance_price, **kw: {
            "source": "fixture", "live_price": yfinance_price,
            "timestamp": None, "data_age_seconds": 1.0,
            "session": "REGULAR", "freshness": "FRESH", "conflict": None,
        },
    )
    monkeypatch.setattr(trade_signals.short_interest, "fetch", lambda *a, **kw: {
        "status": "partial", "short_percent_of_float": None, "short_ratio": None,
    })
    monkeypatch.setattr(trade_signals.analyst_revisions, "fetch", lambda *a, **kw: {
        "status": "partial", "latest_buy_share_pct": None, "buy_share_delta_pct": None,
    })

    thresholds = cfg.strategy.get("speculative_thresholds", {})
    feats = speculative.build_speculative_features(
        quote, False, False, False, False, thresholds)
    score = trade_signals._spec_score(feats)
    spec_cfg = cfg.speculative_cfg

    signal = trade_signals._make_speculative_signal(
        cfg, spec_cfg, 50.0, [], score, "IONQ", feats, quote, 25.0,
        benchmark_return_pct=0.0, market_regime="bull",
    )

    shared = signal.ai_review_details["intraday_setup_v2"]
    assert shared["status"] == "DATA_BLOCKED"
    assert shared["lane"] == sut.TECHNICAL_SPEC
    assert shared["score"] == 0.0

    # The blocked bundle must NOT have been allowed to overwrite the real,
    # feats/quote-derived scores with its own 0.0.
    assert signal.idea_quality_score > 0.0
    assert signal.entry_quality_score > 0.0
    assert signal.total_score > 0.0
    assert signal.total_score_breakdown.get("source") != "technical_spec_v2"
    assert "market" in signal.total_score_breakdown


def test_compact_technical_spec_render_surfaces_execution_metrics():
    bundle = sut.analyze(
        _frame([100, 100.1, 100.2, 100.4, 100.8, 102]),
        market_frame=_benchmark([100, 100, 100, 100, 100, 100]),
        daily_atr=1.0, now=NOW,
    )
    signal = trade_signals.TradeSignal(
        ticker="PLTR", mode=trade_signals.SPECULATIVE, action="armed_watch",
        amount_usd=10.0, score=80.0, confidence=80.0, horizon="same session",
        thesis=[], risks=[], setup_type="Opening Range Breakout",
        chase_risk="low", market_regime="ELEVATED",
        ai_review_details={"intraday_setup_v2": bundle},
    )
    rendered = trade_signals.render_telegram(signal)
    assert "AUTO SPEC WATCH" in rendered
    assert "Lane: TECHNICAL" in rendered
    assert "TOD RVOL: 3.00x" in rendered
    assert "VWAP:" in rendered
    assert "RS vs market:" in rendered
    assert "R:R" in rendered
    assert "Manual confirmation required" in rendered


def test_short_pullback_requires_directional_impulse_failed_vwap_reclaim_and_pivot_stop():
    # Initial decline -> lower rebound high near VWAP -> renewed selling.
    result = sut.analyze(
        _frame([100, 99, 97.5, 98.5, 99, 98.8, 98.6, 98.3]),
        market_frame=_benchmark([100] * 8), daily_atr=1.0,
        direction="short", now=NOW,
    )
    assert result["setup_type"] == "PULLBACK_CONTINUATION"
    assert result["status"] == "CANDIDATE"
    evidence = result["directional_evidence"]
    assert evidence["vwap_behaviour"] == "failed_reclaim"
    assert evidence["rebound_high"] < evidence["origin_price"]
    assert result["trade"]["stop_basis"] == "directional pullback pivot"
    assert result["trade"]["stop"] > evidence["structural_invalidation"]


def test_low_rvol_can_be_watch_but_cannot_be_technical_entry_candidate():
    result = sut.analyze(
        _frame([100, 99, 97.5, 98.5, 99, 98.8, 98.6, 98.3], current_volume=10),
        market_frame=_benchmark([100] * 8), daily_atr=1.0,
        direction="short", now=NOW,
    )
    assert result["setup_type"] == "PULLBACK_CONTINUATION"
    assert result["status"] == "WATCH"
    assert result["activation_ready"] is False
    assert result["rvol_tod"]["value"] < 1.25
    assert "TOD RVOL is below the configured confirmation floor" in result["activation_blockers"]


def test_bullish_higher_timeframe_transition_invalidates_old_short_thesis():
    reversal = _frame([100, 101, 102, 103, 102.6, 102.2, 102.4, 102.8, 102.9])
    result = sut.analyze(
        reversal, market_frame=_benchmark([100] * 9), daily_atr=1.0,
        direction="short", trend_context={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
        now=NOW,
    )
    assert result["setup_type"] == "NONE"
    assert "bullish transition" in result["reasons"][0]

    old_short = sut.analyze(
        _frame([100, 99, 97.5, 98.5, 99, 98.8, 98.6, 98.3]),
        market_frame=_benchmark([100] * 8), daily_atr=1.0, direction="short", now=NOW,
    )
    activation = sut.evaluate_activation(
        old_short, reversal, market_frame=_benchmark([100] * 9),
        trend_context={"1h": {"direction": "up"}, "15m": {"direction": "up"}}, now=NOW,
    )
    assert activation["activated"] is False
    assert activation["recalculation_required"] is True
    assert activation["directional_comparison"]["directions"]["long"]["setup_type"] != "NONE"


def test_changed_feed_cannot_recalculate_watch_from_impossibly_lower_session_volume(monkeypatch):
    stored = {
        "direction": "long", "setup_type": "MOMENTUM_BREAKOUT",
        "data_quality": {"source": "yfinance_intraday"},
        "rvol_tod": {
            "timestamp": "2026-09-25T10:40:00-04:00",
            "current_cumulative_volume": 470_000,
        },
    }
    fresh = {
        "direction": "long", "setup_type": "NONE", "status": "WATCH",
        "data_quality": {"source": "twelve_data_intraday"},
        "rvol_tod": {
            "timestamp": "2026-09-25T10:45:00-04:00",
            "current_cumulative_volume": 38_000,
            "status": "AVAILABLE", "value": 0.169,
        },
    }
    monkeypatch.setattr(sut, "analyze_bilateral", lambda *args, **kwargs: {
        "directions": {"long": fresh}, "selected": fresh,
    })

    result = sut.evaluate_activation(stored, None)

    assert result["data_quality_degraded"] is True
    assert result["activated"] is False
    assert result["recalculation_required"] is False
    assert result["volume_disagreement"]["fresh_to_stored_ratio"] == 0.0809


def test_volume_feed_guard_does_not_ignore_new_session_or_same_source():
    stored = {
        "data_quality": {"source": "yfinance_intraday"},
        "rvol_tod": {
            "timestamp": "2026-09-25T15:55:00-04:00",
            "current_cumulative_volume": 470_000,
        },
    }
    fresh = {
        "data_quality": {"source": "twelve_data_intraday"},
        "rvol_tod": {
            "timestamp": "2026-09-28T09:35:00-04:00",
            "current_cumulative_volume": 38_000,
        },
    }
    assert sut._same_session_volume_disagreement(stored, fresh) is None
    fresh["rvol_tod"]["timestamp"] = "2026-09-25T15:55:00-04:00"
    fresh["data_quality"]["source"] = "yfinance_intraday"
    assert sut._same_session_volume_disagreement(stored, fresh) is None


def test_bilateral_rescore_considers_long_and_short_without_directional_anchor():
    result = sut.analyze_bilateral(
        _frame([100, 101, 102, 103, 102.6, 102.2, 102.4, 102.8, 102.9]),
        market_frame=_benchmark([100] * 9), daily_atr=1.0,
        trend_context={"1h": {"direction": "up"}, "15m": {"direction": "up"}}, now=NOW,
    )
    assert set(result["directions"]) == {"long", "short"}
    assert result["selected"]["direction"] == "long"
    assert result["directions"]["short"]["setup_type"] == "NONE"


def test_correlated_underlying_context_is_generic_and_downgrade_only():
    from services import correlated_underlying

    mapped = correlated_underlying.resolve(description="The company operates Bitcoin mining data centers")
    assert mapped["kind"] == "DIGITAL_ASSET_MINER"
    assert mapped["proxy"] == "BTCUSDT"
    assert correlated_underlying.resolve(description="enterprise workflow software")["status"] == "NOT_APPLICABLE"

    bundle = {"direction": "short", "score": 70.0, "status": "CANDIDATE", "activation_ready": True}
    adjusted = trade_signals._apply_technical_context(
        bundle, "bull", Config(load_env=False),
        {"status": "AVAILABLE", "proxy": "BTCUSDT", "direction": "BULLISH"},
    )
    assert adjusted["score"] < bundle["score"]
    assert "countertrend_market_regime" in adjusted["penalties"]
    assert "correlated_underlying" in adjusted["penalties"]


def test_strong_equity_specific_short_can_survive_bullish_underlying_penalty():
    """BTC context raises the bar; it cannot categorically forbid a short."""
    bundle = {"direction": "short", "score": 82.0, "status": "CANDIDATE", "activation_ready": True}
    adjusted = trade_signals._apply_technical_context(
        bundle, "bull", Config(load_env=False),
        {"status": "AVAILABLE", "proxy": "BTCUSDT", "direction": "BULLISH"},
    )
    assert adjusted["score"] == 67.0
    assert adjusted["status"] == "CANDIDATE"
    assert adjusted["activation_ready"] is True
