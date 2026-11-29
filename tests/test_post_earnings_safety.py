from datetime import datetime
import sys
import types

import pandas as pd

from app.config import Config
from services import db, post_earnings, trade_signals, valuation_context


def _ohlc() -> pd.DataFrame:
    # The 8/4 bar is a material -35% earnings reset.  Pre-gap price history
    # deliberately sits near $10 so the test catches accidental MA reuse.
    index = pd.to_datetime([
        "2026-07-30", "2026-07-31", "2026-08-03", "2026-08-04",
        "2026-08-05", "2026-08-06", "2026-08-07", "2026-08-10", "2026-08-11",
    ])
    return pd.DataFrame({
        "open": [10.0, 10.1, 10.0, 6.8, 6.3, 6.0, 6.2, 6.4, 6.5],
        "high": [10.3, 10.2, 10.1, 7.2, 6.8, 6.5, 6.7, 6.9, 7.0],
        "low": [9.8, 9.9, 9.7, 5.2, 5.7, 5.4, 5.8, 5.5, 5.9],
        "close": [10.0, 10.0, 10.0, 6.5, 6.1, 6.3, 6.6, 6.7, 6.6],
        "volume": [100, 100, 100, 1400, 900, 700, 650, 600, 550],
    }, index=index)


def _candidate(price=6.6):
    return {
        "ticker": "AHCO", "price": price, "type": "post_earnings_overreaction",
        "score": 4, "calendar_risk": {
            "event_policy": {"event_type": "earnings", "event_date": "2026-08-04"},
        },
    }


def test_ahco_style_guidance_cut_is_fundamental_reset_not_overreaction():
    cfg = Config(load_env=False)
    assessment = post_earnings.assess_candidate(
        cfg, _candidate(), [{
            "ticker": "AHCO", "source_tier": "official", "event_type": "earnings",
            "headline": "AdaptHealth slashes guidance after Q2 loss and diabetes divestiture",
            "summary": "Unexpected manufacturer price increase caused margin pressure.",
        }], ohlc=_ohlc(), now=datetime(2026, 8, 11),
    )

    assert assessment is not None
    assert assessment["classification"] == "FUNDAMENTAL_RESET"
    assert assessment["allow_overreaction_bonus"] is False
    assert {"guidance_cut", "business_perimeter_change", "margin_deterioration"} <= set(
        assessment["reset_indicators"]
    )
    assert assessment["analyst_target_status"] == "STALE_PRE_RESET"


def test_post_gap_levels_ignore_contaminated_pre_gap_moving_averages():
    cfg = Config(load_env=False)
    levels = post_earnings.post_gap_technical(
        _ohlc(), datetime(2026, 8, 4).date(), 6.6,
            cfg.event_calendar_cfg["post_earnings_safety"],
    )

    assert levels["technical_mode"] == "POST_GAP"
    assert levels["entry_tiers"] is not None
    assert levels["entry_tiers"]["confirmation"] < 7.2
    assert levels["sanity"]["valid"] is True


def test_ahco_wide_confirmation_is_rejected_as_regime_break():
    cfg = Config(load_env=False)
    sanity = post_earnings.validate_entry_tiers(
        {"aggressive": 5.3, "preferred": 5.43, "confirmation": 9.40},
        atr=0.45, settings=cfg.event_calendar_cfg["post_earnings_safety"],
    )

    assert sanity["valid"] is False
    assert sanity["status"] == "REGIME_BREAK_LEVEL_INVALID"
    assert sanity["distance_pct"] > 15


def test_reset_watch_cannot_be_rearmed_as_a_buy_after_review():
    assessment = {
        "classification": "FUNDAMENTAL_RESET",
        "fundamentals_status": "RESET_DETECTED",
        "reset_indicators": ["guidance_cut", "business_perimeter_change"],
        "analyst_target_status": "STALE_PRE_RESET",
        "levels_status": "POST_GAP_BASE_PENDING",
        "watch_reason": "wait for normalized fundamentals and a post-gap base",
        "event_age_trading_days": 2,
    }
    signal = trade_signals.TradeSignal(
        ticker="AHCO", mode=trade_signals.OPPORTUNITY, action="buy", amount_usd=25,
        score=82, confidence=82, horizon="1-6 months", thesis=["dip"], risks=[],
        entry_price=6.6, entry_tiers={"aggressive": 6.4, "preferred": 6.5, "confirmation": 6.7},
        stop_price=6.1, target_prices=[7.3],
        reward_risk_by_tier={"preferred": {"status": "PASS"}},
        idea_quality_score=80, entry_quality_score=75,
        confidence_breakdown={"risk": 80, "entry": 75},
        ai_review_details={
            "post_earnings_assessment": assessment,
            "valuation_context": {"status": "UNCERTAIN"},
        },
    )

    trade_signals.apply_event_risk_and_entry_consistency(signal)

    assert signal.action == "risk_review"
    assert signal.amount_usd == 0
    assert signal.activation_allowed is False
    assert signal.precision_allowed is False
    assert signal.entry_tiers == {}
    assert signal.target_prices == []
    assert signal.stop_price is None
    assert signal.entry_quality_score <= 35
    rendered = trade_signals.render_telegram(signal)
    assert "FUNDAMENTAL RESET DETECTED" in rendered
    assert "No purchase or Armed Watch activation was created." in rendered


def test_historical_ahco_replay_becomes_turnaround_watch_not_buy():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidate = {
        **_candidate(), "sector": "healthcare_medtech_pharma", "drawdown_pct": -51.46,
        "rsi": 19.97, "ma20": 10.3048, "ma50": 10.1449,
        "institutional": False, "technical_support": False,
    }
    post_earnings.enrich_opportunities(
        cfg, [candidate], {}, [{
            "ticker": "AHCO", "source_tier": "official", "event_type": "earnings",
            "headline": "AdaptHealth slashes guidance after Q2 loss and diabetes divestiture",
            "summary": "Unexpected manufacturer price increase caused margin pressure.",
        }], now=datetime(2026, 8, 11), history_loader=lambda _: _ohlc(),
    )

    signal = trade_signals.build_opportunity_signal(
        cfg, [candidate], conn, {"healthcare_medtech_pharma": "underweight"}, False, set(),
    )

    assert signal is not None
    assert signal.action == "risk_review"
    assert signal.amount_usd == 0
    assert signal.ai_review_details["post_earnings_assessment"]["classification"] == "FUNDAMENTAL_RESET"
    assert signal.entry_tiers == {}
    conn.close()


def test_reset_valuation_is_uncertain_not_unavailable(monkeypatch):
    cfg = Config(load_env=False)
    cfg.finnhub_api_key = ""
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(
        Ticker=lambda ticker: types.SimpleNamespace(info={
            "enterpriseValue": 920_000_000, "marketCap": 880_000_000,
            "totalDebt": 1_100_000_000, "totalCash": 90_000_000,
            "ebitda": 300_000_000, "freeCashflow": 120_000_000,
        })
    ))

    result = valuation_context.resolve(
        cfg, "AHCO", sec_fundamentals={"cash": 100_000_000, "debt": 1_050_000_000},
        post_earnings_assessment={"classification": "FUNDAMENTAL_RESET", "event_date": "2026-08-04"},
    )

    assert result["valuation_status"] == "UNCERTAIN"
    assert result["normalization"]["status"] == "RECONSTRUCTION_REQUIRED"
    assert result["metrics"]["net_debt"] == 1_010_000_000
    assert "normaliz" in result["valuation_reason"].lower()
