from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from app.config import Config
from services import db, expectation_change as ec, trade_signals


NOW = datetime(2026, 8, 12, 14, 0, tzinfo=timezone.utc)


def _quote(**overrides):
    values = {
        "ok": True, "price": 10.0, "rsi": 50.0, "weekly_rsi": 52.0,
        "ma20": 9.8, "ma50": 9.5, "ma200": 8.0, "drawdown_pct": -12.0,
        "return_20d_pct": -10.0, "atr": 0.5, "forward_pe": 16.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _action(**overrides):
    row = {
        "ticker": "NOK", "institution": "JPMorgan", "previous_rating": "Hold",
        "new_rating": "Buy", "previous_price_target": 5.0,
        "new_price_target": 7.5, "action": "upgrade",
        "action_date": (NOW - timedelta(days=2)).isoformat(), "source": "test",
    }
    row.update(overrides)
    return ec.normalize_analyst_actions([row], now=NOW)[0]


def _revisions(old_eps=1.0, new_eps=1.2, old_revenue=100.0, new_revenue=108.0):
    return ec.estimate_revision(
        {"eps": new_eps, "revenue": new_revenue, "ebitda": 22.0},
        {30: {"eps": old_eps, "revenue": old_revenue, "ebitda": 20.0}},
    )


def test_large_price_target_action_alone_never_creates_a_buy():
    result = ec.evaluate(
        ticker="NOK", quote=_quote(return_20d_pct=0.0),
        analyst_actions=[_action()], target_revision_30d=50.0,
    )
    assert result["decision"] in {ec.IGNORE, ec.WATCH, ec.RESEARCH_NOW}
    assert result["timing_decision"] != "SEND"


def test_estimates_and_price_divergence_create_research_trigger():
    result = ec.evaluate(
        ticker="NOK", quote=_quote(return_20d_pct=-25.0),
        revisions=_revisions(), inflections=[{
            "tag": "SEGMENT_ACCELERATION", "confidence": "HIGH",
            "source": "company_ir", "timestamp": NOW.isoformat(),
        }],
    )
    assert result["decision"] == ec.RESEARCH_NOW
    assert result["divergence_type"] == ec.DIVERGENCE_POSITIVE_NEGATIVE


def test_falling_estimates_and_falling_price_are_not_quality_dip():
    result = ec.evaluate(
        ticker="FALL", quote=_quote(return_20d_pct=-25.0),
        revisions=_revisions(old_eps=1.0, new_eps=0.75, old_revenue=100, new_revenue=90),
    )
    assert result["decision"] == ec.RISK_REVIEW
    assert result["subtype"] == "TURNAROUND"


def test_pre_reset_analyst_target_is_stale():
    reset_at = (NOW - timedelta(days=1)).isoformat()
    action = ec.normalize_analyst_actions(
        [{**_action(), "action_date": (NOW - timedelta(days=3)).isoformat()}],
        now=NOW, reset_at=reset_at,
    )[0]
    assert action["analyst_freshness"] == "STALE"
    assert action["pre_event"] is True


def test_structured_hidden_segment_inflection_is_detected():
    rows = ec.derive_business_inflections({
        "segment_growth_pct": 100.0, "group_revenue_growth_pct": 5.0,
    }, source="official_ir", timestamp=NOW.isoformat())
    assert rows[0]["tag"] == "SEGMENT_ACCELERATION"
    assert rows[0]["confidence"] == "HIGH"


def test_contract_headline_without_economics_is_weak_but_prepayment_is_strong():
    rows = ec.contract_signals([
        {"tag": "PARTNERSHIP_HEADLINE", "source": "wire"},
        {"tag": "CUSTOMER_PREPAYMENT", "prepayment_usd": 100_000_000,
         "source": "official_ir"},
    ])
    assert rows[0]["strength"] == "WEAK"
    assert rows[1]["strength"] == "STRONG"


def test_nokia_rerating_archetype_enters_research_now():
    actions = [_action(), _action(
        institution="Goldman Sachs", previous_price_target=4.0,
        new_price_target=6.0, action_date=(NOW - timedelta(days=4)).isoformat(),
    )]
    result = ec.evaluate(
        ticker="NOK", quote=_quote(return_20d_pct=-18.0),
        analyst_actions=actions, revisions=_revisions(),
        inflections=ec.derive_business_inflections({
            "segment_growth_pct": 75.0, "group_revenue_growth_pct": 7.0,
            "backlog_growth_pct": 28.0,
        }, source="official_ir", timestamp=NOW.isoformat()),
        valuation_score=70.0,
    )
    assert result["decision"] == ec.RESEARCH_NOW
    assert result["subtype"] == "RERATING"


def test_ahco_fundamental_reset_requires_post_event_base():
    result = ec.evaluate(
        ticker="AHCO", quote=_quote(drawdown_pct=-45, return_20d_pct=-45, rsi=24),
        analyst_actions=[_action(ticker="AHCO")], fundamental_reset=True,
    )
    assert result["decision"] == ec.RISK_REVIEW
    assert result["subtype"] == "TURNAROUND"
    assert result["timing_decision"] == "POST_EVENT_BASE_REQUIRED"
    assert result["current_entry_timing"] == 15.0


def test_scan_persists_state_and_deduped_events_without_trading():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)

    def provider(_cfg, ticker):
        return {
            "analyst_actions": [{**_action(), "ticker": ticker}],
            "estimate_snapshots": [{
                "date": "2027-12-31", "eps": 1.2, "revenue": 108.0,
                "ebitda": 22.0, "source": "fixture",
            }],
            "target_snapshots": [{"date": NOW.isoformat(), "mean": 7.5, "source": "fixture"}],
            "providers": {"fixture": {"status": "ok"}}, "feed_status": "AVAILABLE",
        }

    first = ec.scan_universe(
        cfg, conn, ["NOK"], {"NOK": _quote()}, now=NOW, provider_fetcher=provider,
    )
    second = ec.scan_universe(
        cfg, conn, ["NOK"], {"NOK": _quote()}, now=NOW, provider_fetcher=provider,
    )
    assert first["NOK"]["ticker"] == "NOK"
    assert second["NOK"]["fingerprint"] == first["NOK"]["fingerprint"]
    assert conn.execute("SELECT COUNT(*) FROM opportunity_expectation_events").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM opportunity_revision_state").fetchone()[0] == 1


def test_business_leading_consensus_survives_revision_provider_outage():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    business_state = {
        "ticker": "NOK", "decision": "RESEARCH_NOW",
        "discovery_priority": 88.0, "discovery_stage": "BUSINESS_LEADS",
        "updated_at": NOW.isoformat(),
        "triggers": [{
            "class": "SEGMENT_INFLECTION", "direction": "POSITIVE",
            "strength": "STRONG", "score": 92.0,
        }, {
            "class": "ORDER_INFLECTION", "direction": "POSITIVE",
            "strength": "STRONG", "score": 86.0,
        }],
    }

    result = ec.scan_universe(
        cfg, conn, ["NOK"], {"NOK": _quote()}, now=NOW,
        business_by_ticker={"NOK": business_state},
        provider_fetcher=lambda *_: (_ for _ in ()).throw(TimeoutError("provider down")),
    )["NOK"]

    assert result["decision"] == ec.RESEARCH_NOW
    assert result["business_change"]["discovery_stage"] == "BUSINESS_LEADS"
    assert result["data_quality"]["analyst_revision_feed"] == "DEGRADED"


def test_estimate_revision_tracks_fy1_and_fy2_separately():
    current = {
        "fy1": {"eps": 1.10, "revenue": 105.0, "ebitda": 21.0},
        "fy2": {"eps": 1.40, "revenue": 125.0, "ebitda": 27.0},
    }
    previous = {
        "fy1": {"eps": 1.00, "revenue": 100.0, "ebitda": 20.0},
        "fy2": {"eps": 1.20, "revenue": 115.0, "ebitda": 24.0},
    }
    result = ec.estimate_revision(current, {30: previous})["periods"]["30"]
    assert result["eps_pct"] == pytest.approx(10.0)
    assert result["eps_fy2_pct"] == pytest.approx(16.6667, rel=1e-3)
    assert result["revenue_fy2_pct"] == pytest.approx(8.6957, rel=1e-3)


def test_missing_valuation_and_quality_do_not_add_neutral_points():
    result = ec.evaluate(
        ticker="NOK", quote=_quote(forward_pe=None),
        analyst_actions=[_action()], valuation_score=None, company_quality=None,
    )
    assert result["components"]["valuation"] == 0.0
    assert result["components"]["company_quality"] == 0.0
    assert result["component_availability"]["valuation"] is False


def test_opportunity_timing_penalizes_near_high_overextension_despite_uptrend():
    result = ec.current_entry_timing(_quote(
        price=120.0, ma20=108.0, ma50=100.0, ma200=80.0,
        rsi=78.0, weekly_rsi=73.0, atr=4.0, high_52w=121.0,
        drawdown_pct=-0.8, volume_ratio=5.0,
    ))
    assert result["decision"] == "WAIT"
    assert result["score"] <= 30


def test_premarket_provider_pass_does_not_query_daily_estimates():
    cfg = Config(load_env=False)
    result = ec.collect_provider_data(cfg, "NOK", include_estimates=False)
    assert result["estimate_feed_status"] == "UNAVAILABLE"
    estimate_rows = {
        key: value for key, value in result["providers"].items()
        if key.endswith(":estimates")
    }
    assert estimate_rows
    assert all(row["status"] == "not_queried" for row in estimate_rows.values())


def test_fund_provider_data_is_not_applicable_without_network_calls(monkeypatch):
    cfg = Config(load_env=False)
    monkeypatch.setattr(
        ec.YahooRevisionProvider, "analyst_actions",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("fund must not query analysts")),
    )
    monkeypatch.setattr(
        ec.YahooRevisionProvider, "estimates",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("fund must not query estimates")),
    )
    monkeypatch.setattr(
        ec.YahooRevisionProvider, "price_targets",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("fund must not query targets")),
    )

    result = ec.collect_provider_data(cfg, "PAVE", instrument_type="etf")

    assert result["feed_status"] == "NOT_APPLICABLE"
    assert result["analyst_feed_status"] == "NOT_APPLICABLE"
    assert result["estimate_feed_status"] == "NOT_APPLICABLE"
    assert result["target_feed_status"] == "NOT_APPLICABLE"
    assert result["providers"] == {}


def test_yahoo_free_fallback_exposes_actions_estimates_and_targets(monkeypatch):
    class FakeTicker:
        upgrades_downgrades = pd.DataFrame([{
            "Firm": "JPMorgan", "ToGrade": "Buy", "FromGrade": "Hold",
            "Action": "up", "priceTargetAction": "up",
            "currentPriceTarget": 7.5, "priorPriceTarget": 5.0,
        }], index=[pd.Timestamp("2026-08-11T12:00:00")])
        earnings_estimate = pd.DataFrame(
            {"avg": [1.20, 1.50]}, index=["0y", "+1y"]
        )
        revenue_estimate = pd.DataFrame(
            {"avg": [100.0, 115.0]}, index=["0y", "+1y"]
        )
        eps_trend = pd.DataFrame({
            "current": [1.20, 1.50], "7daysAgo": [1.18, 1.45],
            "30daysAgo": [1.00, 1.25], "60daysAgo": [0.95, 1.20],
            "90daysAgo": [0.90, 1.10],
        }, index=["0y", "+1y"])
        analyst_price_targets = {
            "mean": 7.0, "high": 8.0, "low": 5.5, "median": 7.1,
        }

    monkeypatch.setattr(
        ec.YahooRevisionProvider, "_ticker", staticmethod(lambda _ticker: FakeTicker())
    )
    provider = ec.YahooRevisionProvider()
    actions = provider.analyst_actions("NOK")
    estimates = provider.estimates("NOK")
    targets = provider.price_targets("NOK")
    assert actions["status"] == "ok" and len(actions["data"]) == 1
    assert estimates["status"] == "ok" and len(estimates["data"]) == 2
    assert targets["data"][0]["mean"] == 7.0

    current = ec._current_forward_estimate(estimates["data"], now=NOW)
    revisions = ec.estimate_revision(current, {})["periods"]["30"]
    assert revisions["eps_pct"] == pytest.approx(20.0)
    assert revisions["eps_fy2_pct"] == pytest.approx(20.0)


def test_provider_priority_is_configured_and_yahoo_is_always_a_fallback(monkeypatch):
    cfg = Config(load_env=False)
    cfg.strategy["opportunity_v2"]["provider_priority"] = ["yahoo"]
    monkeypatch.setattr(
        ec.YahooRevisionProvider, "analyst_actions",
        lambda self, ticker: ec._provider_result("yahoo", status="ok"),
    )
    monkeypatch.setattr(
        ec.YahooRevisionProvider, "estimates",
        lambda self, ticker: ec._provider_result("yahoo", status="ok"),
    )
    monkeypatch.setattr(
        ec.YahooRevisionProvider, "price_targets",
        lambda self, ticker: ec._provider_result("yahoo", status="ok"),
    )
    result = ec.collect_provider_data(cfg, "NOK")
    assert list(result["providers"]) == [
        "yahoo:analyst", "yahoo:estimates", "yahoo:targets", "yahoo:splits",
    ]


def test_known_finnhub_entitlement_gaps_are_not_queried(monkeypatch):
    cfg = Config(load_env=False)
    cfg.strategy["opportunity_v2"]["provider_priority"] = ["finnhub", "yahoo"]
    cfg.strategy["opportunity_v2"]["provider_disabled_capabilities"] = {
        "finnhub": ["analyst_actions", "price_targets"],
    }
    monkeypatch.setattr(
        ec.FinnhubRevisionProvider, "analyst_actions",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not query 403 endpoint")),
    )
    monkeypatch.setattr(
        ec.FinnhubRevisionProvider, "price_targets",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not query 403 endpoint")),
    )
    monkeypatch.setattr(
        ec.YahooRevisionProvider, "analyst_actions",
        lambda self, ticker: ec._provider_result("yahoo", status="ok"),
    )
    monkeypatch.setattr(
        ec.YahooRevisionProvider, "price_targets",
        lambda self, ticker: ec._provider_result("yahoo", status="ok"),
    )
    monkeypatch.setattr(
        ec.YahooRevisionProvider, "estimates",
        lambda self, ticker: ec._provider_result("yahoo", status="ok"),
    )

    result = ec.collect_provider_data(cfg, "NOK")

    assert result["providers"]["finnhub:analyst"]["status"] == "entitlement_blocked"
    assert result["providers"]["finnhub:targets"]["status"] == "entitlement_blocked"
    assert result["providers"]["yahoo:analyst"]["status"] == "ok"


def test_same_to_same_target_is_not_a_positive_revision():
    action = _action(previous_rating="Buy", new_rating="Buy",
                     previous_price_target=250, new_price_target=250,
                     action="reit", reason=None)
    assert action["price_target_delta"] == 0
    assert action["price_target_change_pct"] == 0
    assert ec._analyst_score([action])[0] == 0


def test_bkng_split_mixed_basis_is_normalized_before_target_delta():
    now = datetime(2026, 5, 1, tzinfo=timezone.utc)
    actions = ec.normalize_analyst_actions([{
        "ticker": "BKNG", "institution": "Deutsche Bank", "source": "yahoo",
        "previous_rating": "Buy", "new_rating": "Buy", "action": "main",
        "action_date": "2026-04-21T10:53:24",
        "previous_price_target": 5713, "new_price_target": 210,
    }], now=now, split_events=[{
        "effective_date": "2026-04-06", "factor": 25, "source": "yfinance_splits",
    }])

    assert actions[0]["target_basis_status"] == "MIXED_BASIS_CORRECTED"
    assert actions[0]["previous_price_target_normalized"] == pytest.approx(228.52)
    assert -10 < actions[0]["price_target_change_pct"] < 0


def test_unattributed_target_breadth_cannot_create_perfect_expectation_score():
    actions = ec.normalize_analyst_actions([{
        "ticker": "CASE", "institution": f"Firm {index}", "source": "yahoo",
        "previous_rating": "Buy", "new_rating": "Buy", "action": "main",
        "action_date": NOW.isoformat(), "previous_price_target": 100,
        "new_price_target": 110,
    } for index in range(16)], now=NOW)
    from services import business_change
    result = ec.evaluate(
        ticker="CASE", quote=_quote(), analyst_actions=actions,
        revisions=_revisions(1, 1, 100, 100),
        analyst_breadth=business_change.analyst_revision_breadth(actions),
        data_quality={"estimate_revision_feed": "AVAILABLE"},
    )

    assert result["expectation_confidence"] == "MEDIUM"
    assert result["components"]["expectation_change"] < 75
    assert result["expectation_raw_score"] < 100


def test_compact_opportunity_render_separates_quality_from_timing():
    signal = trade_signals.TradeSignal(
        ticker="NOK", mode=trade_signals.OPPORTUNITY, action="watch",
        amount_usd=0.0, score=82.0, confidence=82.0,
        horizon="1-24 months (sweet spot 3-12 months)", thesis=[], risks=[],
        ai_review_details={"opportunity_v2": {
            "subtype": "RERATING", "opportunity_quality": 88.0,
            "current_entry_timing": 34.0, "timing_confidence": "HIGH",
            "expectation_change": {
                "components": {"expectation_change": 90, "fundamental_inflection": 75},
                "divergence_type": "POSITIVE_EXPECTATION_NEGATIVE_PRICE",
                "data_quality": {"analyst_revision_feed": "AVAILABLE"},
                "reasons": ["EPS FY2 revisions improved while price declined"],
            },
        }},
    )
    rendered = trade_signals.render_telegram(signal)
    assert "OPPORTUNITY · RERATING" in rendered
    assert "Opportunity Quality: 88/100" in rendered
    assert "Current Timing: 34/100" in rendered
    assert "Manual confirmation required" in rendered
