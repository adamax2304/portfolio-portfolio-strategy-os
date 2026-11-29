"""Batch 20 (+ Batch 23 finalization) — spec_consult.py: single-ticker
orchestration entrypoint.

Network/LLM boundaries are stubbed (same convention as
test_trade_signals.py's _no_network_intelligence_fetches); the
deterministic signal-construction path (_make_speculative_signal,
_spec_score, _final_decision, etc.) runs for real so these tests exercise
the actual orchestration logic, not a reimplementation of it.
"""
from __future__ import annotations

from types import SimpleNamespace
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from app.config import Config
from services import db, mexc_stock_futures, sector_context, spec_consult as sc
from services import trade_signals as ts


def _cfg():
    cfg = Config(load_env=False)
    # Preserve the pre-v2 response contract in this legacy orchestration
    # suite; shared-engine behavior is covered with canonical 5m frames.
    cfg.strategy.setdefault("speculative_v2", {})["enabled"] = False
    return cfg


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _quote(**overrides):
    base = dict(ok=True, ticker="AAPL", price=100.0, rsi=50.0, ma20=95.0, ma50=90.0,
               volume_ratio=1.0, avg_dollar_volume=10_000_000.0, beta=1.2,
               return_20d_pct=2.0, sector=None, underlying_ticker=None,
               quote_unavailable_reason=None)
    base.update(overrides)
    return SimpleNamespace(**base)


class _FakeProvider:
    def __init__(self, quote):
        self._quote = quote

    def get_quote(self, ticker, **kw):
        return self._quote

    def get_quotes(self, tickers, **kw):
        return {t: self._quote for t in tickers}


_EMPTY_MARKET_DATA = {
    "alignment": None, "structure_pattern": None, "structure_detail": None,
    "support_resistance": None, "breakout": None, "fvg": None, "technical_score": None,
    "indicators": None, "liquidity_zones": None, "order_blocks": [], "intraday_timeframes": {},
    "intraday_conflict": False, "corporate_action_flag": None, "mtf_detail": None,
}


@pytest.fixture(autouse=True)
def _stub_network(monkeypatch):
    """Every network-touching call spec_consult.consult() can reach,
    stubbed to a safe no-data response — mirrors
    test_trade_signals.py's _no_network_intelligence_fetches fixture,
    extended to spec_consult's own direct calls."""
    monkeypatch.setattr(sc.market_regime_module, "detect",
                        lambda cfg, provider: {"status": "ok", "regime": "bull"})
    monkeypatch.setattr(sc.relative_strength, "compute",
                        lambda cfg, provider, benchmark_ticker="SPY": {
                            "status": "ok", "return_20d_pct": 3.0, "benchmark_ticker": benchmark_ticker})
    monkeypatch.setattr(sc.sector_context, "compute_for_ticker", lambda cfg, provider, ticker, ret: {
        "sector": sector_context.UNAVAILABLE, "sector_etf": sector_context.UNAVAILABLE,
        "vs_spy": None, "vs_qqq": None, "vs_sector_etf": None,
        "sector_trend": sector_context.UNAVAILABLE, "sector_alignment": sector_context.UNAVAILABLE})
    monkeypatch.setattr(sc.db, "recent_smart_money_events",
                        lambda conn, ticker=None, limit=20: [])
    monkeypatch.setattr(sc.insider_form4, "scan", lambda tickers, email: {})
    monkeypatch.setattr(sc.sec_companyfacts, "refresh",
                        lambda cfg, conn, tickers, **kw: {"status": "ok"})
    monkeypatch.setattr(sc.sec_companyfacts, "context_for", lambda conn, tickers: {})
    monkeypatch.setattr(sc.event_calendar, "refresh",
                        lambda cfg, conn, tickers, **kw: {"status": "ok"})
    monkeypatch.setattr(sc.event_calendar, "risk_for_ticker",
                        lambda cfg, conn, ticker, mode, **kw: {
                            "hard_block": False, "reason": None, "events": []})
    monkeypatch.setattr(sc.news_module, "run_pipeline", lambda *a, **kw: [])
    # _make_speculative_signal's own network calls (yfinance intraday/OHLC,
    # Finnhub live quote, short interest/analyst revisions .info lookups).
    monkeypatch.setattr(sc.ts, "_market_intraday_context", lambda cfg, ticker, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": None,
        "intraday_timeframes": {}, "intraday_conflict": False})
    monkeypatch.setattr(sc.ts, "_market_data_layer",
                        lambda cfg, ticker, volume_tier, entry_quality_score, **kw: dict(_EMPTY_MARKET_DATA))
    monkeypatch.setattr(sc.ts.live_quote, "build_live_quote_context",
                        lambda cfg, ticker, yfinance_price, **kw: {
                            "source": "yfinance", "live_price": yfinance_price, "timestamp": None,
                            "data_age_seconds": None, "session": "REGULAR",
                            "freshness": "FRESH", "conflict": None})
    monkeypatch.setattr(sc.ts.short_interest, "fetch", lambda ticker, **kw: {
        "status": "partial", "short_percent_of_float": None, "short_ratio": None, "error": None})
    monkeypatch.setattr(sc.ts.analyst_revisions, "fetch", lambda ticker, **kw: {
        "status": "partial", "latest_buy_share_pct": None, "buy_share_delta_pct": None, "error": None})


def _skipped_reasons(result, key="modules_skipped"):
    return {m["module"]: m["reason"] for m in result[key]}


def _run_names(result):
    return {m["module"] for m in result["modules_run"]}


def _shared_engine_frame(closes, *, volume=300.0):
    ny = ZoneInfo("America/New_York")
    today = datetime.now(ny).date()
    current_start = pd.Timestamp(f"{today.isoformat()} 09:30", tz=ny)
    rows, index = [], []
    for day_offset in (3, 2, 1):
        session_start = current_start - pd.Timedelta(days=day_offset)
        for offset in range(len(closes)):
            timestamp = session_start + pd.Timedelta(minutes=5 * offset)
            close = 100.0 + offset * 0.01
            rows.append({"open": close, "high": close + 0.1, "low": close - 0.1,
                         "close": close, "volume": 100.0})
            index.append(timestamp)
    for offset, close in enumerate(closes):
        timestamp = current_start + pd.Timedelta(minutes=5 * offset)
        previous = closes[max(0, offset - 1)]
        rows.append({"open": previous, "high": close + 0.1, "low": close - 0.1,
                     "close": close, "volume": volume})
        index.append(timestamp)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(index))


def test_manual_consult_uses_same_intraday_setup_bundle(monkeypatch):
    cfg = _cfg()
    cfg.strategy["speculative_v2"]["enabled"] = True
    conn = _conn()
    stock = _shared_engine_frame([100, 100.1, 100.2, 100.4, 100.8, 102])
    market = _shared_engine_frame([100, 100, 100, 100, 100, 100], volume=100.0)
    fixed_now = stock.index[-1].to_pydatetime()

    class _FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(sc.ts.intraday_setup, "datetime", _FixedDateTime)
    monkeypatch.setattr(
        sc.ts.intraday_data, "shared_5m_frames",
        lambda cfg, tickers, **kwargs: {
            ticker: (stock if ticker == "AAPL" else market) for ticker in tickers
        },
    )
    result = sc.consult(
        cfg, conn,
        _FakeProvider(_quote(price=102.0, rsi=64.0, ma20=100.0, ma50=98.0,
                             volume_ratio=3.0, atr=1.0)),
        "AAPL", mode="stops",
    )
    shared = result["intraday_setup_v2"]
    assert result["ok"] is True
    assert shared["lane"] == "TECHNICAL_SPEC"
    assert shared["setup_type"] == "OPENING_RANGE_BREAKOUT"
    assert result["entry_analysis"]["shared_intraday_setup"] == shared
    assert result["manual_llm_api_calls"] == 0


# --- mode gating ---------------------------------------------------------
def test_consult_stops_mode_skips_all_network_and_llm_stages():
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    result = sc.consult(cfg, conn, provider, "aapl", mode="stops")
    assert result["ok"] is True
    assert result["ticker"] == "AAPL"
    skipped = _skipped_reasons(result)
    for name in ("institutional_13f", "institutional_form4", "fundamentals",
                "event_calendar", "news", "catalyst_validator", "signal_review"):
        assert name in skipped
        assert "not needed for --mode stops" in skipped[name]
    ran = _run_names(result)
    for name in ("live_quote", "market_regime", "relative_strength", "setup_classifier",
                "entry_timing", "technical_structure", "risk_officer", "total_score"):
        assert name in ran
    assert result["deterministic_decision"] in ("APPROVE", "WAIT", "REDUCE SIZE", "REJECT")
    # stops mode never fetches these — must come back empty, not stale/missing keys
    assert result["fundamentals"] is None
    assert result["whale_events"] == []
    assert result["insider_events"] == []
    assert result["calendar_risk"] is None
    assert result["news_items"] == []


def test_consult_full_mode_surfaces_raw_research_data_for_the_manual_chat_to_use():
    """2026-07-24: fundamentals/whale/insider/calendar/news are fetched
    regardless (used internally to build feats/scores) but must also be
    returned to the caller — previously they were fetched then discarded,
    which would have made it impossible for the manual chat to do the
    research_agent/news_event_classifier synthesis job itself."""
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    assert result["ok"] is True
    assert "fundamentals" in result
    assert "whale_events" in result
    assert "insider_events" in result
    assert "calendar_risk" in result
    assert "news_items" in result
    # this fixture's stubs return no data for any of them, but the KEYS must
    # be present and the values must be the honest empty shape, not omitted
    assert result["fundamentals"] is None
    assert result["whale_events"] == []
    assert result["calendar_risk"] == {"hard_block": False, "reason": None, "events": []}


def test_consult_mexc_contract_uses_external_underlying_data_not_mexc_market_data(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    ticker = "MEXC:APLDSTOCK_USDT"
    external_quote = _quote(
        ticker="APLD", source="alpaca", price=28.25, data_age_minutes=0.1,
        is_realtime=True, market_as_of="2026-07-27T22:00:00+00:00",
    )
    provider = _FakeProvider(external_quote)
    db.upsert_mexc_stock_futures(conn, [{
        "symbol": "APLDSTOCK_USDT", "ticker": ticker, "underlying_ticker": "APLD",
        "quote_coin": "USDT", "active": 1, "contract_size": 0.01, "max_leverage": 20,
    }])
    monkeypatch.setattr(sc.mexc_stock_futures, "refresh_universe",
                        lambda cfg, conn: {"status": "ok"})
    monkeypatch.setattr(sc.intraday_data, "fetch_extended_hours_quotes", lambda cfg, tickers: {})
    result = sc.consult(cfg, conn, provider, ticker, mode="stops")

    assert result["ok"] is True
    assert result["research_ticker"] == "APLD"
    assert result["price"] == 28.25
    assert result["data_source"] == "yfinance"
    assert result["data_freshness"] == "FRESH"


def test_consult_mexc_premarket_price_replaces_yesterdays_daily_close_without_rvol(monkeypatch):
    """A fresh external premarket price is useful context, but must not be
    presented as validated regular-session volume or an MEXC market price."""
    from datetime import datetime, timezone

    cfg = _cfg()
    conn = _conn()
    ticker = "MEXC:APLDSTOCK_USDT"
    provider = _FakeProvider(_quote(
        ticker="APLD", price=28.25, source="daily_provider",
        market_as_of="2026-07-27T16:00:00-04:00", data_age_minutes=1_000.0,
    ))
    db.upsert_mexc_stock_futures(conn, [{
        "symbol": "APLDSTOCK_USDT", "ticker": ticker, "underlying_ticker": "APLD",
        "quote_coin": "USDT", "active": 1, "contract_size": 0.01, "max_leverage": 20,
    }])
    monkeypatch.setattr(sc.mexc_stock_futures, "refresh_universe", lambda cfg, conn: {"status": "ok"})
    monkeypatch.setattr(sc.intraday_data, "fetch_extended_hours_quotes", lambda cfg, tickers: {
        "APLD": {
            "ticker": "APLD", "price": 31.5,
            "as_of": datetime.now(timezone.utc).isoformat(),
            "source": "yfinance_extended_hours", "feed": "yahoo_5m_extended_hours",
            "is_realtime": False, "session": "PRE_MARKET",
            "relative_volume": None, "relative_volume_status": "UNAVAILABLE",
            "relative_volume_reason": "extended-hours volume is not validated",
        }
    })

    quote, research_ticker = sc._consult_quote(cfg, conn, provider, ticker)

    assert research_ticker == "APLD"
    assert quote.price == 31.5
    assert quote.source == "yfinance_extended_hours"
    assert quote.market_session == "PRE_MARKET"
    assert quote.volume_ratio is None
    assert quote.relative_volume_status == "UNAVAILABLE"


def test_consult_full_mode_never_calls_openrouter_for_speculative(monkeypatch):
    """2026-07-24 decision: spec-consult must never call OpenRouter for a
    speculative candidate (the automated spec-scan pipeline is unaffected
    and keeps calling speculative_catalyst_validator/signal_review_agent
    exactly as before — this is spec-consult-specific). Patch both agent
    functions to raise if called at all, proving consult() genuinely never
    reaches them, not just that it ignores their result."""
    cfg = _cfg()
    monkeypatch.setattr(cfg, "is_openrouter_ready", lambda: True)  # even if it WERE ready
    conn = _conn()
    provider = _FakeProvider(_quote())

    from services.agents import speculative_catalyst_validator, signal_review_agent

    def _must_not_be_called(*a, **kw):
        raise AssertionError("spec-consult must not call OpenRouter for speculative candidates")

    monkeypatch.setattr(speculative_catalyst_validator, "validate", _must_not_be_called)
    monkeypatch.setattr(signal_review_agent, "review", _must_not_be_called)

    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    assert result["ok"] is True
    ran = _run_names(result)
    skipped = _skipped_reasons(result)
    for name in ("institutional_13f", "institutional_form4", "fundamentals",
                "event_calendar", "news"):
        assert name in ran or name in skipped
    assert "not called by spec-consult, by design" in skipped["catalyst_validator"]
    assert "not called by spec-consult, by design" in skipped["signal_review"]
    assert result["catalyst_quality"] == "unknown"
    assert result["debate_verdict"] is None
    assert result["manual_llm_api_calls"] == 0
    assert result["claude_review_required"] is True


def test_consult_idea_mode_also_never_calls_openrouter(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(cfg, "is_openrouter_ready", lambda: True)
    conn = _conn()
    provider = _FakeProvider(_quote())

    from services.agents import speculative_catalyst_validator, signal_review_agent
    monkeypatch.setattr(speculative_catalyst_validator, "validate",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not be called")))
    monkeypatch.setattr(signal_review_agent, "review",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not be called")))

    result = sc.consult(cfg, conn, provider, "AAPL", mode="idea")
    assert result["ok"] is True
    assert "not called by spec-consult, by design" in _skipped_reasons(result)["catalyst_validator"]
    assert result["manual_llm_api_calls"] == 0


def test_consult_institutional_13f_reports_data_not_available_when_empty():
    """An empty-but-successful fetch is still RUN (the lookup genuinely
    executed) — DATA NOT AVAILABLE is carried as that RUN entry's reason,
    not miscategorized as a skip or a failure."""
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    ran = {m["module"]: m for m in result["modules_run"]}
    assert "institutional_13f" in ran
    assert "institutional_form4" in ran
    assert "DATA NOT AVAILABLE" in ran["institutional_form4"]["reason"]
    assert result["modules_failed"] == []


# --- honest module telemetry (Batch 23) ---------------------------------------
def test_modules_run_entries_have_full_telemetry_shape():
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    for entry in result["modules_run"]:
        assert set(entry) >= {"module", "status", "source", "latency_ms", "timestamp", "reason", "fallback_used"}
        assert entry["status"] == "RUN"


def test_a_genuinely_failed_fetch_lands_in_modules_failed_not_modules_run(monkeypatch):
    """Don't mark a module RUN if its underlying fetch actually errored —
    the acceptance audit's own explicit instruction."""
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    monkeypatch.setattr(sc.sec_companyfacts, "refresh",
                        lambda cfg, conn, tickers, **kw: (_ for _ in ()).throw(RuntimeError("SEC EDGAR down")))
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    failed = {m["module"]: m for m in result["modules_failed"]}
    assert "fundamentals" in failed
    assert "SEC EDGAR down" in failed["fundamentals"]["reason"]
    assert "fundamentals" not in _run_names(result)
    assert "fundamentals" not in _skipped_reasons(result)


def test_modules_failed_entries_are_empty_list_when_nothing_failed():
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    assert result["modules_failed"] == []


# --- structured Claude bundle (Batch 23) --------------------------------------
def test_manual_claude_review_stub_never_contains_generated_verdict_text():
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    review = result["manual_claude_review"]
    assert review["required"] is True
    assert set(review) == {"required", "research_inputs", "bull_case_inputs", "bear_case_inputs",
                           "risk_review_inputs", "final_judgement_inputs"}
    # bull/bear inputs are the SAME why_buy/why_not bullets, not a separate
    # LLM-flavored verdict string
    assert review["bull_case_inputs"] == result["why_buy"]
    assert review["bear_case_inputs"] == result["why_not"]


def test_data_quality_idea_analysis_entry_analysis_sections_present():
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    dq = result["data_quality"]
    assert dq["price"] == result["price"]
    assert dq["freshness"] == result["data_freshness"]
    assert "precision_allowed" in dq
    assert "precision_denied_reason" in dq

    idea = result["idea_analysis"]
    assert idea["idea_quality_score"] == result["idea_quality_score"]
    assert idea["sector_context"] == result["sector_context"]
    assert "portfolio_exposure_correlation" in idea

    entry = result["entry_analysis"]
    assert entry["entry_quality_score"] == result["entry_quality_score"]
    assert entry["stop_price"] == result["stop_price"]
    assert entry["reward_risk"] == result["reward_risk"]


def test_sector_context_threaded_through_when_available(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    fake_sector = {"sector": "ai_semiconductors", "sector_etf": "SMH",
                   "vs_spy": {"tier": "Leading", "excess_return_pct": 5.0, "benchmark_ticker": "SPY"},
                   "vs_qqq": None, "vs_sector_etf": None, "sector_trend": "up", "sector_alignment": "aligned"}
    monkeypatch.setattr(sc.sector_context, "compute_for_ticker",
                        lambda cfg, provider, ticker, ret: fake_sector)
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    assert result["sector_context"] == fake_sector
    assert "sector_context" in _run_names(result)


def test_sector_context_skipped_when_sector_unavailable():
    cfg = _cfg()   # default stub already returns UNAVAILABLE sector
    conn = _conn()
    provider = _FakeProvider(_quote())
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    assert result["sector_context"]["sector"] == sector_context.UNAVAILABLE
    assert "sector_context" in _skipped_reasons(result)


# --- surfaced technical/structure fields (Batch 23, Critical Finding #1) -----
def test_technical_and_structure_fields_pass_through_from_the_signal(monkeypatch):
    populated = {
        "alignment": "aligned", "structure_pattern": "HH+HL",
        "structure_detail": {"last_swing_high": {"price": 105.0, "label": "HH"},
                             "last_swing_low": {"price": 98.0, "label": "HL"}},
        "support_resistance": {"support": [95.0], "resistance": [110.0]},
        "breakout": {"level_type": "resistance", "level": 110.0, "event": "breakout", "distance_pct": 1.2},
        "fvg": {"type": "bullish", "top": 103.0, "bottom": 100.0, "size_pct": 3.0, "filled_pct": 20.0},
        "technical_score": {"total": 70.0, "trend": 80.0, "momentum": 60.0, "volume": 50.0,
                            "structure": 90.0, "entry": 70.0},
        "indicators": {"rsi_14": 55.0, "ema_20": 99.0, "ema_50": 95.0, "sma_20": 98.5, "sma_50": 94.0,
                      "macd": {"macd": 1.0, "signal": 0.5, "histogram": 0.5},
                      "bollinger_bands": {"upper": 105.0, "middle": 100.0, "lower": 95.0},
                      "stochastic_rsi": 60.0, "atr_14": 2.0, "adx_14": 25.0, "relative_volume": 1.0},
        "liquidity_zones": {"equal_highs": [110.0], "equal_lows": []},
        "order_blocks": [{"type": "bullish", "top": 100.0, "bottom": 98.0}],
        "intraday_timeframes": {"1h": {"direction": "up"}, "4h": {"direction": "up"},
                                "15m": {"direction": "up"}, "5m": {"direction": "up"},
                                "_detail": {"1h": {"source": "yfinance", "availability": "available",
                                                   "candle_count": 60, "last_candle_timestamp": "2026-01-01T00:00:00",
                                                   "latest_ohlcv": {"open": 1, "high": 2, "low": 0.5, "close": 1.5,
                                                                    "volume": 1000}, "freshness": "FRESH"}}},
        "intraday_conflict": False, "corporate_action_flag": None,
        "mtf_detail": {"daily": {"candle_count": 400, "last_candle_timestamp": "2026-01-01T00:00:00",
                                 "latest_ohlcv": {"open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 1000},
                                 "freshness": "FRESH", "source": "yfinance", "availability": "available"}},
    }
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    import services.trade_signals as tsmod
    monkeypatch.setattr(tsmod, "_market_data_layer",
                        lambda cfg, ticker, volume_tier, entry_quality_score, **kw: dict(populated))
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    assert result["technical_score"] == populated["technical_score"]
    assert result["indicators"]["rsi_14"] == 55.0
    assert result["indicators"]["relative_volume"] == 1.0   # filled from quote.volume_ratio
    assert result["multi_timeframe_alignment"] == "aligned"
    assert result["mtf_detail"] == populated["mtf_detail"]
    assert result["market_structure_pattern"] == "HH+HL"
    assert result["market_structure_detail"] == populated["structure_detail"]
    assert result["support_resistance"] == populated["support_resistance"]
    assert result["breakout_event"] == populated["breakout"]
    assert result["fvg_nearest"] == populated["fvg"]
    assert result["liquidity_zones"] == populated["liquidity_zones"]
    assert result["order_blocks"] == populated["order_blocks"]
    assert result["intraday_timeframes"]["_detail"]["1h"]["candle_count"] == 60
    assert result["position_tranches"] is not None or result["position_tranches"] == []
    assert result["reward_risk"] is not None


def test_reward_risk_and_position_tranches_present_in_full_mode():
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote(price=100.0))
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    assert "reward_risk" in result
    assert "position_tranches" in result


# --- deterministic_decision (renamed from final_decision, Batch 23) ----------
def test_deterministic_decision_key_present_not_final_decision():
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    assert "deterministic_decision" in result
    assert "final_decision" not in result
    assert result["deterministic_decision"] in ("APPROVE", "WAIT", "REDUCE SIZE", "REJECT")
    assert isinstance(result["deterministic_decision_reasons"], list)


def test_combine_deterministic_decision_folds_a_real_reject_verdict_on_top_of_approve():
    """Regression test for a real bug caught during live verification
    before this dict was always empty: trade_signals._final_decision(sig)
    reads sig.ai_verdict, but signal_review_agent.apply_decisions() only
    mutates that field on a "send" verdict — a real "reject" verdict from
    a live GOOGL call produced FINAL DECISION: APPROVE. Reproduced here
    with the same shape of signal/outcome that caused it."""
    cfg = _cfg()
    signal = ts.TradeSignal(
        ticker="GOOGL", mode="speculative", amount_usd=250.0, score=25.0, confidence=25.0,
        horizon="1-6h", thesis=[], risks=[], ai_verdict=None,
        risk_officer_verdict="approve", chase_risk="low",
        data_freshness="FRESH", data_conflict=None,
        intraday_timeframes={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
    )
    assert ts._final_decision(signal) == "APPROVE"  # the rule-based view alone, blind to the LLM
    review_outcome = {"verdict": "reject", "reason": "technicals contradict the thesis"}
    decision, reasons = sc._combine_deterministic_decision(
        cfg, signal, {}, review_outcome, intraday_timeframes=signal.intraday_timeframes,
        reward_risk=None, gate_check={"would_pass_automated_gates": True, "blocked_reasons": []})
    assert decision == "REJECT"


def test_combine_deterministic_decision_watch_downgrades_an_approve_to_wait():
    cfg = _cfg()
    signal = ts.TradeSignal(
        ticker="AAPL", mode="speculative", amount_usd=250.0, score=25.0, confidence=25.0,
        horizon="1-6h", thesis=[], risks=[], ai_verdict=None,
        risk_officer_verdict="approve", chase_risk="low",
        data_freshness="FRESH", data_conflict=None,
        intraday_timeframes={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
    )
    decision, _ = sc._combine_deterministic_decision(
        cfg, signal, {}, {"verdict": "watch"}, intraday_timeframes=signal.intraday_timeframes,
        reward_risk=None, gate_check={"would_pass_automated_gates": True, "blocked_reasons": []})
    assert decision == "WAIT"


def test_combine_deterministic_decision_empty_outcomes_falls_back_to_rule_based():
    cfg = _cfg()
    signal = ts.TradeSignal(
        ticker="AAPL", mode="speculative", amount_usd=250.0, score=25.0, confidence=25.0,
        horizon="1-6h", thesis=[], risks=[], ai_verdict=None,
        risk_officer_verdict="reduce", chase_risk="low",
        data_freshness="FRESH", data_conflict=None,
        intraday_timeframes={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
    )
    decision, reasons = sc._combine_deterministic_decision(
        cfg, signal, {}, {}, intraday_timeframes=signal.intraday_timeframes,
        reward_risk=None, gate_check={"would_pass_automated_gates": True, "blocked_reasons": []})
    assert decision == ts._final_decision(signal) == "REDUCE SIZE"
    assert reasons == []


def test_combine_deterministic_decision_downgrades_approve_when_1h_15m_unavailable():
    cfg = _cfg()
    import services.intraday_timeframes as it_module
    signal = ts.TradeSignal(
        ticker="AAPL", mode="speculative", amount_usd=250.0, score=25.0, confidence=25.0,
        horizon="1-6h", thesis=[], risks=[], risk_officer_verdict="approve", chase_risk="low",
        data_freshness="FRESH", data_conflict=None,
    )
    assert ts._final_decision(signal) == "APPROVE"
    decision, reasons = sc._combine_deterministic_decision(
        cfg, signal, {}, {}, intraday_timeframes={"1h": it_module.UNAVAILABLE, "15m": it_module.UNAVAILABLE},
        reward_risk=None, gate_check={"would_pass_automated_gates": True, "blocked_reasons": []})
    assert decision == "WAIT"
    assert any("UNAVAILABLE" in r for r in reasons)


def test_combine_deterministic_decision_rejects_on_non_positive_reward_risk():
    cfg = _cfg()
    signal = ts.TradeSignal(
        ticker="AAPL", mode="speculative", amount_usd=250.0, score=25.0, confidence=25.0,
        horizon="1-6h", thesis=[], risks=[], risk_officer_verdict="approve", chase_risk="low",
        data_freshness="FRESH", data_conflict=None,
        intraday_timeframes={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
    )
    decision, reasons = sc._combine_deterministic_decision(
        cfg, signal, {}, {}, intraday_timeframes=signal.intraday_timeframes,
        reward_risk={"ratio_tp1": -0.5}, gate_check={"would_pass_automated_gates": True, "blocked_reasons": []})
    assert decision == "REJECT"
    assert any("reward:risk" in r for r in reasons)


def test_combine_deterministic_decision_waits_on_poor_but_positive_reward_risk():
    cfg = _cfg()
    signal = ts.TradeSignal(
        ticker="AAPL", mode="speculative", amount_usd=250.0, score=25.0, confidence=25.0,
        horizon="1-6h", thesis=[], risks=[], risk_officer_verdict="approve", chase_risk="low",
        data_freshness="FRESH", data_conflict=None,
        intraday_timeframes={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
    )
    decision, reasons = sc._combine_deterministic_decision(
        cfg, signal, {}, {}, intraday_timeframes=signal.intraday_timeframes,
        reward_risk={"ratio_tp1": 0.3}, gate_check={"would_pass_automated_gates": True, "blocked_reasons": []})
    assert decision == "WAIT"
    assert any("floor" in r for r in reasons)


def test_combine_deterministic_decision_good_reward_risk_does_not_downgrade():
    cfg = _cfg()
    signal = ts.TradeSignal(
        ticker="AAPL", mode="speculative", amount_usd=250.0, score=25.0, confidence=25.0,
        horizon="1-6h", thesis=[], risks=[], risk_officer_verdict="approve", chase_risk="low",
        data_freshness="FRESH", data_conflict=None,
        intraday_timeframes={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
    )
    decision, reasons = sc._combine_deterministic_decision(
        cfg, signal, {}, {}, intraday_timeframes=signal.intraday_timeframes,
        reward_risk={"ratio_tp1": 2.5}, gate_check={"would_pass_automated_gates": True, "blocked_reasons": []})
    assert decision == "APPROVE"
    assert reasons == []


def test_combine_deterministic_decision_calendar_hard_block_rejects():
    cfg = _cfg()
    signal = ts.TradeSignal(
        ticker="AAPL", mode="speculative", amount_usd=250.0, score=25.0, confidence=25.0,
        horizon="1-6h", thesis=[], risks=[], risk_officer_verdict="approve", chase_risk="low",
        data_freshness="FRESH", data_conflict=None,
        intraday_timeframes={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
    )
    decision, reasons = sc._combine_deterministic_decision(
        cfg, signal, {}, {}, intraday_timeframes=signal.intraday_timeframes, reward_risk=None,
        gate_check={"would_pass_automated_gates": False,
                   "blocked_reasons": ["event calendar gate: earnings in 2 days"]})
    assert decision == "REJECT"


def test_combine_deterministic_decision_non_calendar_hard_gate_waits():
    cfg = _cfg()
    signal = ts.TradeSignal(
        ticker="AAPL", mode="speculative", amount_usd=250.0, score=25.0, confidence=25.0,
        horizon="1-6h", thesis=[], risks=[], risk_officer_verdict="approve", chase_risk="low",
        data_freshness="FRESH", data_conflict=None,
        intraday_timeframes={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
    )
    decision, reasons = sc._combine_deterministic_decision(
        cfg, signal, {}, {}, intraday_timeframes=signal.intraday_timeframes, reward_risk=None,
        gate_check={"would_pass_automated_gates": False, "blocked_reasons": ["already pumped too much"]})
    assert decision == "WAIT"


def test_combine_deterministic_decision_never_upgrades_past_a_reject():
    """All three new downgrade checks are downgrade-only — a REJECT from
    the LLM-fold step (or a hard gate) must never be upgraded back up."""
    cfg = _cfg()
    signal = ts.TradeSignal(
        ticker="AAPL", mode="speculative", amount_usd=250.0, score=25.0, confidence=25.0,
        horizon="1-6h", thesis=[], risks=[], risk_officer_verdict="approve", chase_risk="low",
        data_freshness="FRESH", data_conflict=None,
        intraday_timeframes={"1h": {"direction": "up"}, "15m": {"direction": "up"}},
    )
    decision, _ = sc._combine_deterministic_decision(
        cfg, signal, {}, {"verdict": "reject"}, intraday_timeframes=signal.intraday_timeframes,
        reward_risk={"ratio_tp1": 5.0}, gate_check={"would_pass_automated_gates": True, "blocked_reasons": []})
    assert decision == "REJECT"


# --- error handling --------------------------------------------------------
def test_consult_quote_unavailable_returns_ok_false():
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote(ok=False, quote_unavailable_reason="all sources failed"))
    result = sc.consult(cfg, conn, provider, "NOPE", mode="full")
    assert result["ok"] is False
    assert result["ticker"] == "NOPE"
    assert result["error"] == "all sources failed"
    assert result["modules_run"] == []
    assert len(result["modules_failed"]) == 1
    assert result["modules_failed"][0]["module"] == "live_quote"
    assert isinstance(result["latency_ms"], float)


def test_consult_unexpected_exception_degrades_to_ok_false(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())

    def _boom(*a, **kw):
        raise RuntimeError("portfolio state explosion")

    monkeypatch.setattr(sc.portfolio, "build_state", _boom)
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    assert result["ok"] is False
    assert "portfolio state explosion" in result["error"]
    assert isinstance(result["latency_ms"], float)


def test_consult_get_quote_raising_degrades_to_ok_false():
    cfg = _cfg()
    conn = _conn()

    class _ExplodingProvider:
        def get_quote(self, ticker, **kw):
            raise ConnectionError("network unreachable")

    result = sc.consult(cfg, conn, _ExplodingProvider(), "AAPL", mode="stops")
    assert result["ok"] is False
    assert "network unreachable" in result["error"]


def test_consult_db_write_failure_does_not_break_the_analysis(monkeypatch):
    """DB errors must not break the analysis, but must be honestly logged
    (not silently swallowed) — same fail-open contract as spec_check's
    save_spec_check_snapshot."""
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    monkeypatch.setattr(sc.db, "save_spec_consult_snapshot",
                        lambda conn, result: (_ for _ in ()).throw(RuntimeError("disk full")))
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    assert result["ok"] is True
    assert result["deterministic_decision"] in ("APPROVE", "WAIT", "REDUCE SIZE", "REJECT")
    assert result["consult_id"] is None


# --- persistence (Batch 23) -----------------------------------------------
def test_consult_persists_a_spec_consult_log_row_with_a_real_conn():
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    result = sc.consult(cfg, conn, provider, "AAPL", mode="full")
    assert result["consult_id"] is not None
    rows = db.recent_spec_consult_snapshots(conn, "AAPL")
    assert len(rows) == 1
    assert rows[0]["id"] == result["consult_id"]
    assert rows[0]["deterministic_decision"] == result["deterministic_decision"]


def test_consult_does_not_create_agent_runs_rows():
    """No external API agents ran in manual mode — must not leave an
    agent_runs row behind that would misleadingly suggest one did."""
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    before = conn.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0]
    sc.consult(cfg, conn, provider, "AAPL", mode="full")
    after = conn.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0]
    assert after == before


# --- hold mode ---------------------------------------------------------------
def test_consult_hold_mode_no_open_position():
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    result = sc.consult(cfg, conn, provider, "AAPL", mode="hold")
    assert result["ok"] is True
    assert result["hold_check"] is None
    skipped = _skipped_reasons(result)
    assert "not an open speculative position" in (result.get("note") or "").lower() \
        or "no open speculative position" in skipped.get("position_monitor", "").lower()
    assert result["deterministic_decision"] == "REJECT"


def test_consult_hold_mode_with_open_position(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    db.record_buy(conn, "AAPL", 90.0, 1.0, sector="ai_semiconductors", mode="speculative")
    provider = _FakeProvider(_quote(price=100.0))

    from services.agents import speculative_position_monitor
    observed = {}
    def _run(cfg, conn, provider, **kw):
        observed.update(kw)
        return {
        "status": "ok", "calls": 1, "cost_usd": 0.001,
        "reviews": [{"ticker": "AAPL", "recommended_action": "hold", "reason": "thesis intact"}],
        "alerts": [],
        }
    monkeypatch.setattr(speculative_position_monitor, "run", _run)

    result = sc.consult(cfg, conn, provider, "AAPL", mode="hold")
    assert result["ok"] is True
    assert result["hold_check"]["recommended_action"] == "hold"
    assert result["deterministic_decision"] == "HOLD"
    assert "position_monitor" in _run_names(result)
    assert observed["tickers"] == ["AAPL"]
    assert result["manual_llm_api_calls"] == 1
    assert result["manual_llm_cost_usd"] == 0.001


def test_consult_hold_mode_persists_too():
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(_quote())
    result = sc.consult(cfg, conn, provider, "AAPL", mode="hold")
    assert result["consult_id"] is not None


# --- pure helper unit tests ---------------------------------------------------
def test_hard_gate_check_ignores_poor_liquidity_but_keeps_pump_gate():
    cfg = _cfg()
    feats = {"already_pumped_too_much": True, "poor_liquidity": True}
    state = SimpleNamespace(positions=[], long_term_book_value=1000.0, speculative_value=0.0)
    spec_cfg = cfg.speculative_cfg
    result = sc._hard_gate_check(cfg, feats, None, state, spec_cfg, 50.0)
    assert result["would_pass_automated_gates"] is False
    assert any("pumped" in r for r in result["blocked_reasons"])
    assert not any("liquidity" in r for r in result["blocked_reasons"])


def test_hard_gate_check_flags_calendar_hard_block():
    cfg = _cfg()
    feats = {"already_pumped_too_much": False, "poor_liquidity": False}
    state = SimpleNamespace(positions=[], long_term_book_value=1000.0, speculative_value=0.0)
    calendar_risk = {"hard_block": True, "reason": "earnings in 2 days"}
    result = sc._hard_gate_check(cfg, feats, calendar_risk, state, cfg.speculative_cfg, 50.0)
    assert result["would_pass_automated_gates"] is False
    assert any("earnings in 2 days" in r for r in result["blocked_reasons"])


def test_hard_gate_check_clean_candidate_passes():
    cfg = _cfg()
    feats = {"already_pumped_too_much": False, "poor_liquidity": False}
    state = SimpleNamespace(positions=[], long_term_book_value=1000.0, speculative_value=0.0)
    result = sc._hard_gate_check(cfg, feats, None, state, cfg.speculative_cfg, 50.0)
    assert result["would_pass_automated_gates"] is True
    assert result["blocked_reasons"] == []


def test_intraday_precision_allowed_true_when_1h_and_15m_present():
    allowed, reason = sc._intraday_precision_allowed({"1h": {"direction": "up"}, "15m": {"direction": "up"}})
    assert allowed is True
    assert reason is None


def test_intraday_precision_allowed_false_when_15m_unavailable():
    import services.intraday_timeframes as it_module
    allowed, reason = sc._intraday_precision_allowed({"1h": {"direction": "up"}, "15m": it_module.UNAVAILABLE})
    assert allowed is False
    assert "15M" in reason


def test_precision_is_denied_when_live_sources_conflict_even_with_intraday_data():
    allowed, reason = sc._intraday_precision_allowed(
        {"1h": {"direction": "up"}, "15m": {"direction": "up"}},
        data_freshness="FRESH",
        data_conflict={"finnhub_price": 110.0, "yfinance_price": 100.0, "divergence_pct": 10.0},
    )
    assert allowed is False
    assert "DATA CONFLICT" in reason
