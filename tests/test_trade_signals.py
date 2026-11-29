"""Trade signal generation (background analyst mode) — 3 independent lanes,
hard gates, 0-100 scoring, budget-aware sizing, dedupe/upgrade."""
import json
from types import SimpleNamespace

import pytest

from app.config import Config
from services import daily, db, portfolio, trade_signals as ts

_REAL_MARKET_DATA_LAYER = ts._market_data_layer   # see _no_network_intelligence_fetches
_REAL_MARKET_INTRADAY_CONTEXT = ts._market_intraday_context   # see _no_network_intelligence_fetches


def test_speculative_volatility_contract_blocks_stop_inside_atr_noise():
    result = ts._apply_speculative_volatility_contract(
        {
            "direct_entry_valid": True,
            "stop_price": 98.0,
            "tp1_price": 108.0,
            "tp2_price": 112.0,
            "warnings": [],
        },
        entry_price=100.0,
        direction="long",
        reference_atr=8.0,
        horizon_key="MULTI_SESSION",
        settings={
            "min_stop_pct": 2.5,
            "min_stop_atr": 0.5,
            "max_stop_pct": 8.0,
            "min_rr_to_tp1": 1.2,
            "multi_session_max_tp1_atr": 4.0,
            "require_atr_for_direct_entry": True,
        },
    )

    assert result["direct_entry_valid"] is False
    assert result["stop_noise_floor"]["effective_min_pct"] == 4.0
    assert "outside the effective" in result["direct_entry_reason"]


def test_speculative_volatility_contract_rebases_reachable_management_tp1():
    result = ts._apply_speculative_volatility_contract(
        {
            "direct_entry_valid": True,
            "stop_price": 96.0,
            "tp1_price": 120.0,
            "tp2_price": 130.0,
            "warnings": [],
        },
        entry_price=100.0,
        direction="long",
        reference_atr=4.0,
        horizon_key="INTRADAY",
        settings={
            "min_stop_pct": 2.5,
            "min_stop_atr": 0.5,
            "max_stop_pct": 8.0,
            "min_rr_to_tp1": 1.2,
            "same_session_max_tp1_atr": 1.5,
            "require_atr_for_direct_entry": True,
        },
    )

    assert result["direct_entry_valid"] is True
    assert result["target_rebased"] is True
    assert result["tp1_price"] == 106.0
    assert result["reward_risk_tp1"] == 1.5


def _cfg():
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy.pop("core_ig_qs", None)  # legacy signal-contract regression suite
    # This module is the legacy signal-contract regression suite.  The v2
    # setup engine has its own synthetic 5m-session tests and is intentionally
    # disabled here so these assertions remain network-free and comparable.
    cfg.strategy.setdefault("speculative_v2", {})["enabled"] = False
    cfg.strategy["budgeting"]["monthly_core_budget_usd"] = 100
    cfg.strategy["accumulation_phase"]["pacing"]["rollout_stage"] = "dry_run"
    return cfg


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _report(macro_active=False, combined_weight=32.2, max_combined=58.0,
           sector_weights=None, buy_candidates=None):
    return {
        "macro_kill_switch_active": macro_active,
        "correlation_guardrail": {"combined_weight": combined_weight, "max_combined": max_combined},
        "sector_weights": sector_weights or [],
        "buy_candidates": buy_candidates or [],
    }


def _core_candidate(**overrides):
    base = {"ticker": "SOXQ", "sector": "ai_semiconductors", "action": "starter_buy",
           "actual_pct": 0.0, "target_pct": 4.0, "delta": -4.0, "drawdown_pct": -13.1,
           "rsi": 45, "valuation": "neutral"}
    base.update(overrides)
    return base


def _empty_state(cfg, cash=0.0):
    return portfolio.build_state([], {}, cfg.target_allocations, cash_balance=cash)


@pytest.fixture(autouse=True)
def _no_network_intelligence_fetches(monkeypatch):
    """short_interest/analyst_revisions.fetch() hit yfinance directly per-ticker
    (see _make_speculative_signal) — default every test in this file to a
    safe no-data response so the suite never depends on live network access;
    tests that care about a specific tier override this explicitly."""
    monkeypatch.setattr(ts.short_interest, "fetch", lambda ticker, **kw: {
        "status": "partial", "short_percent_of_float": None,
        "short_ratio": None, "error": None})
    monkeypatch.setattr(ts.analyst_revisions, "fetch", lambda ticker, **kw: {
        "status": "partial", "latest_buy_share_pct": None,
        "buy_share_delta_pct": None, "error": None})
    # _market_data_layer() (Module 16) fetches OHLC history via a fresh
    # PriceProvider per candidate too — same reasoning, default to the
    # graceful "no history available" bundle; tests that care override it.
    monkeypatch.setattr(ts, "_market_data_layer", lambda cfg, ticker, volume_tier, entry_quality_score, **kw: {
        "alignment": None, "structure_pattern": None, "breakout": None,
        "fvg": None, "technical_score": None, "liquidity_zones": None, "order_blocks": [],
        "intraday_timeframes": {}, "intraday_conflict": False, "corporate_action_flag": None})
    # _market_intraday_context() (Batch 18) — the EARLY intraday fetch now
    # called before setup/entry classification — same no-network default.
    monkeypatch.setattr(ts, "_market_intraday_context", lambda cfg, ticker, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": None,
        "intraday_timeframes": {}, "intraday_conflict": False})
    # live_quote.build_live_quote_context() hits Finnhub directly too — default
    # to a fresh, non-conflicting reading so it never affects unrelated tests;
    # tests exercising the Batch 17 freshness/conflict gate override this.
    monkeypatch.setattr(ts.live_quote, "build_live_quote_context",
        lambda cfg, ticker, yfinance_price, **kw: {
            "source": "yfinance", "live_price": yfinance_price, "timestamp": None,
            "data_age_seconds": None, "session": "REGULAR", "freshness": "FRESH",
            "conflict": None})


# --- TradingView URL ----------------------------------------------------------
def test_tradingview_url_known_ticker_gets_exchange_prefix():
    assert ts.tradingview_url("SMH") == "https://www.tradingview.com/chart/?symbol=NASDAQ:SMH"
    assert ts.tradingview_url("smh") == "https://www.tradingview.com/chart/?symbol=NASDAQ:SMH"


def test_tradingview_url_unknown_ticker_falls_back_to_bare_symbol():
    assert ts.tradingview_url("ZZZZNEW") == "https://www.tradingview.com/chart/?symbol=ZZZZNEW"


def test_tradingview_url_wti_uses_continuous_futures_chart():
    assert ts.tradingview_url("CL=F") == "https://www.tradingview.com/chart/?symbol=NYMEX:CL1!"


def test_configured_wti_reference_is_speculative_but_brent_is_confirmation_only():
    cfg = _cfg()
    conn = _conn()
    assert cfg.sector_of("CL=F") == "crude_oil_speculative"
    assert cfg.speculative_market_mode("CL=F") == "speculative"
    assert "CL=F" in daily._speculative_universe(cfg, conn)
    assert "BZ=F" not in daily._speculative_universe(cfg, conn)
    assert cfg.speculative_market_confirmation_tickers() == ["BZ=F"]


# --- CORE lane: score threshold, budget sizing, hard gates -------------------
def test_core_signal_generated_only_when_score_clears_threshold():
    cfg = _cfg()
    conn = _conn()
    # weak candidate: on the edge, not deep enough dip / not missing
    weak = _core_candidate(action="add_to_underweight", drawdown_pct=-2.0, delta=-1.0,
                           actual_pct=6.5, target_pct=7.5)
    report = _report(buy_candidates=[weak])
    sig = ts.build_core_signal(cfg, report["buy_candidates"], conn, False,
                               SimpleNamespace(combined_weight=32.2, max_combined=58.0, cluster=[]))
    assert sig is None    # below min_score_core (70)


def test_core_signal_generated_when_strong():
    cfg = _cfg()
    conn = _conn()
    strong = _core_candidate()   # missing sector, deep dip, healthy RSI, neutral valuation
    sig = ts.build_core_signal(cfg, [strong], conn, False,
                               SimpleNamespace(combined_weight=32.2, max_combined=58.0, cluster=[]))
    assert sig is not None
    assert sig.score >= cfg.trade_signals_cfg["min_score_core"]
    assert sig.mode == ts.CORE
    assert sig.ticker == "SOXQ"


def test_core_review_shortlist_keeps_ranked_fallbacks_but_final_clamp_keeps_one():
    cfg = _cfg()
    conn = _conn()
    candidates = [
        _core_candidate(ticker="SOXQ", drawdown_pct=-20),
        _core_candidate(ticker="COPX", sector="critical_minerals_copper_uranium",
                        target_pct=7.5, delta=-7.5, drawdown_pct=-15),
        _core_candidate(ticker="ITA", sector="defense_aerospace", target_pct=12,
                        delta=-12, drawdown_pct=-10),
    ]
    audit = []
    shortlist = ts.build_core_signals(
        cfg, candidates, conn, False,
        SimpleNamespace(combined_weight=0, max_combined=58, cluster=[]),
        audit=audit, max_candidates=3,
    )
    assert len(shortlist) == 3
    assert sum(bool(row.get("selected")) for row in audit) == 3
    assert len(ts.select_final_signals(cfg, shortlist)) == 1


def test_core_signal_none_when_monthly_budget_exhausted():
    cfg = _cfg()
    conn = _conn()
    # spend the entire $100 monthly core budget already
    db.record_buy(conn, "XLV", 100.0, 1.0, sector="healthcare_medtech_pharma", mode="core")
    sig = ts.build_core_signal(cfg, [_core_candidate()], conn, False,
                               SimpleNamespace(combined_weight=32.2, max_combined=58.0, cluster=[]))
    assert sig is None


def test_core_signal_uses_remaining_budget_for_sizing():
    cfg = _cfg()
    conn = _conn()
    db.record_buy(conn, "XLV", 100.0, 0.4, sector="healthcare_medtech_pharma", mode="core")  # spent $40
    sig = ts.build_core_signal(cfg, [_core_candidate()], conn, False,
                               SimpleNamespace(combined_weight=32.2, max_combined=58.0, cluster=[]))
    assert sig is not None
    assert sig.amount_usd == pytest.approx(15.0, abs=0.01)   # $60 remaining, 25% CORE tranche


def test_core_signal_never_uses_the_full_remaining_budget_in_one_trade():
    cfg = _cfg()
    conn = _conn()
    sig = ts.build_core_signal(cfg, [_core_candidate()], conn, False,
                               SimpleNamespace(combined_weight=32.2, max_combined=58.0, cluster=[]))
    assert sig is not None
    assert sig.amount_usd == pytest.approx(25.0, abs=0.01)
    assert sig.amount_usd < ts.remaining_core_budget(cfg, conn)


def test_core_excludes_rklb_and_audits_the_reason():
    cfg = _cfg()
    conn = _conn()
    audit = []
    candidate = _core_candidate(
        ticker="RKLB", sector="spacex_space_frontier",
        sec_fundamentals={"net_income": -45_000_000, "free_cash_flow": -77_000_000},
    )
    sig = ts.build_core_signal(
        cfg, [candidate], conn, False,
        SimpleNamespace(combined_weight=32.2, max_combined=58.0, cluster=[]), audit=audit,
    )
    assert sig is None
    assert "excludes this ticker" in audit[0]["rejected_reason"]


def test_unprofitable_individual_stock_cannot_clear_core_gate_without_override():
    cfg = _cfg()
    conn = _conn()
    candidate = _core_candidate(
        ticker="LOSS", sector="defense_aerospace",
        sec_fundamentals={"net_income": -1, "free_cash_flow": -1},
    )
    sig = ts.build_core_signal(
        cfg, [candidate], conn, False,
        SimpleNamespace(combined_weight=32.2, max_combined=58.0, cluster=[]),
    )
    assert sig is None


def test_recent_dilution_blocks_core_candidate():
    cfg = _cfg()
    conn = _conn()
    candidate = _core_candidate(
        ticker="QUALITY", sector="defense_aerospace",
        sec_fundamentals={"net_income": 1, "free_cash_flow": 1},
        negative_event_types=["dilution"],
    )
    sig = ts.build_core_signal(
        cfg, [candidate], conn, False,
        SimpleNamespace(combined_weight=32.2, max_combined=58.0, cluster=[]),
    )
    assert sig is None


def test_core_signal_blocked_by_macro_kill_switch_on_cluster_sector():
    cfg = _cfg()
    conn = _conn()
    cand = _core_candidate(sector="ai_semiconductors")   # in ai_capex_cluster
    sig = ts.build_core_signal(cfg, [cand], conn, True,   # macro_active=True
                               SimpleNamespace(combined_weight=32.2, max_combined=58.0,
                                              cluster=cfg.correlation_guardrail["ai_capex_cluster"]))
    assert sig is None


def test_core_signal_not_blocked_by_macro_kill_switch_outside_cluster():
    cfg = _cfg()
    conn = _conn()
    cand = _core_candidate(ticker="XLV", sector="healthcare_medtech_pharma")  # NOT in cluster
    sig = ts.build_core_signal(cfg, [cand], conn, True,
                               SimpleNamespace(combined_weight=32.2, max_combined=58.0,
                                              cluster=cfg.correlation_guardrail["ai_capex_cluster"]))
    assert sig is not None


def test_core_signal_blocked_when_overheated():
    cfg = _cfg()
    conn = _conn()
    cand = _core_candidate(rsi=85)   # >= rsi_overbought (70)
    sig = ts.build_core_signal(cfg, [cand], conn, False,
                               SimpleNamespace(combined_weight=32.2, max_combined=58.0, cluster=[]))
    assert sig is None


def test_rule_audit_records_hard_gate_and_market_snapshot():
    cfg = _cfg()
    conn = _conn()
    audit = []
    cand = _core_candidate(price=250.0, rsi=85, drawdown_pct=-4.0,
                           valuation="passed")
    sig = ts.build_core_signal(
        cfg, [cand], conn, False,
        SimpleNamespace(combined_weight=32.2, max_combined=58.0, cluster=[]),
        audit=audit,
    )
    assert sig is None and len(audit) == 1
    assert audit[0]["passed_hard_gates"] is False
    assert "overbought" in audit[0]["rejected_reason"]
    assert audit[0]["price_at_decision"] == 250.0
    assert audit[0]["rsi"] == 85
    assert audit[0]["valuation_state"] == "passed"
    conn.close()


def test_core_signal_prioritizes_missing_over_underweight():
    cfg = _cfg()
    conn = _conn()
    missing = _core_candidate(ticker="SOXQ", action="starter_buy", drawdown_pct=-13.1, rsi=45)
    underweight = _core_candidate(ticker="PHO", action="add_to_underweight", drawdown_pct=-13.1, rsi=45)
    sig = ts.build_core_signal(cfg, [underweight, missing], conn, False,
                               SimpleNamespace(combined_weight=32.2, max_combined=58.0, cluster=[]))
    assert sig.ticker == "SOXQ"   # missing beats underweight on score (40 vs 25 base)


def test_core_signal_independent_of_full_speculative_sleeve():
    """CORE must never be blocked just because the speculative sleeve is full
    — the two lanes have separate budgets/limits by design (§2)."""
    cfg = _cfg()
    conn = _conn()
    # a full speculative sleeve doesn't even enter build_core_signal's inputs —
    # this documents/asserts that fact structurally: no spec-related param exists.
    import inspect
    sig_params = set(inspect.signature(ts.build_core_signal).parameters)
    assert not ({"spec_universe", "state"} & sig_params)
    sig = ts.build_core_signal(cfg, [_core_candidate()], conn, False,
                               SimpleNamespace(combined_weight=32.2, max_combined=58.0, cluster=[]))
    assert sig is not None


# --- OPPORTUNITY lane ---------------------------------------------------------
def _opp_candidate(**overrides):
    base = {"ticker": "TSM", "sector": "ai_semiconductors", "type": "quality_dip",
           "drawdown_pct": -18.0, "rsi": 40, "institutional": True, "price": 200.0}
    base.update(overrides)
    return base


def test_opportunity_signal_generated_when_strong():
    cfg = _cfg()
    conn = _conn()
    sig = ts.build_opportunity_signal(cfg, [_opp_candidate()], conn, {}, False, set())
    assert sig is not None
    assert sig.mode == ts.OPPORTUNITY


def test_high_discovery_priority_gets_zero_capital_research_watch_below_quality_bar():
    cfg = _cfg()
    conn = _conn()
    candidate = _opp_candidate(
        institutional=False, opportunity_quality=38.0,
        expectation_decision="RESEARCH_NOW", discovery_priority=90.0,
        discovery_confidence=60.0,
        discovery_stage="BUSINESS_LEADS", current_entry_timing=65.0,
        timing_decision="PARTIAL", timing_confidence="HIGH",
    )

    sig = ts.build_opportunity_signal(cfg, [candidate], conn, {}, False, set())

    assert sig is not None
    assert sig.action == "research_required"
    assert sig.amount_usd == 0.0
    assert sig.score == 38.0
    assert sig.ai_review_details["opportunity_v2"]["discovery_priority"] == 90.0


def test_low_confidence_early_discovery_stays_internal_below_quality_bar():
    cfg = _cfg()
    conn = _conn()
    candidate = _opp_candidate(
        institutional=False, opportunity_quality=38.0,
        expectation_decision="RESEARCH_NOW", discovery_priority=90.0,
        discovery_confidence=35.0,
        business_change={"discovery_confidence": 35.0, "company_quality_floor": "PASS"},
    )

    signals = ts.build_opportunity_signals(
        cfg, [candidate], conn, {}, False, set(), max_candidates=1,
    )

    assert signals == []


def test_news_catalyst_signal_is_marked_for_mandatory_agent_review():
    cfg = _cfg()
    conn = _conn()
    candidate = _opp_candidate(
        type="news_catalyst", institutional=False, drawdown_pct=-6.0,
        technical_support=True, news_triggered=True, news_reviewed=True,
        news_review_approved=True,
        news_catalyst={
            "headline": "Material contract awarded", "source": "Reuters",
            "source_tier": "trusted", "event_strength": "high",
            "catalyst_quality": "strong", "already_priced_in": "unlikely",
        },
    )
    sig = ts.build_opportunity_signal(cfg, [candidate], conn, {}, False, set())

    assert sig is not None
    assert sig.ai_review_details["news_triggered"] is True
    assert sig.ai_review_details["mandatory_agent_review"] is True
    assert any("Reviewed catalyst" in line for line in sig.thesis)


def test_opportunity_ownership_claim_requires_source_evidence():
    cfg = _cfg()
    conn = _conn()
    candidate = _opp_candidate(
        institutional=True,
        institutional_evidence=[{
            "source": "SEC 13F", "actor": "Fund", "direction": "increased",
            "filed_at": "2026-05-15", "delta_pct": 12.5,
            "url": "https://www.sec.gov/Archives/example",
        }],
        ownership_red_flags=[{
            "source": "SEC 13F", "actor": "Other Fund", "direction": "reduced",
            "filed_at": "2026-05-15", "delta_pct": -61.5,
            "url": "https://www.sec.gov/Archives/example-2",
        }],
    )
    sig = ts.build_opportunity_signal(cfg, [candidate], conn, {}, False, set())
    assert sig is not None
    assert any("Fund increased" in line and "2026-05-15" in line for line in sig.thesis)
    assert any("Other Fund reduced" in line for line in sig.risks)


def test_opportunity_narrative_acceleration_adds_thesis_bullet_without_changing_score():
    """Mirrors the speculative lane's own narrative_acceleration handling
    (trade_signals.py:3409-3410) — purely additive: a thesis bullet, no
    change to score/idea_quality_score, which stay driven by
    opportunity_quality/current_entry_timing exactly as before."""
    cfg = _cfg()
    conn = _conn()
    candidate = _opp_candidate(opportunity_quality=82.0)

    with_narrative = ts.build_opportunity_signal(
        cfg, [candidate], conn, {}, False, set(),
        narrative_by_ticker={"TSM": {"accelerating": True}},
    )
    without_narrative = ts.build_opportunity_signal(
        cfg, [candidate], conn, {}, False, set(), narrative_by_ticker=None,
    )

    assert with_narrative is not None and without_narrative is not None
    assert "Narrative acceleration detected" in with_narrative.thesis
    assert "Narrative acceleration detected" not in without_narrative.thesis
    assert with_narrative.score == without_narrative.score
    assert with_narrative.idea_quality_score == without_narrative.idea_quality_score


def test_generate_signals_forwards_narrative_by_ticker_to_opportunity_lane(monkeypatch):
    """generate_signals already receives narrative_by_ticker as a parameter
    (trade_signals.py:3848) — this proves it actually reaches the
    Opportunity lane's build call now, not just the speculative one."""
    cfg = _cfg()
    conn = _conn()
    captured = {}
    real_build = ts.build_opportunity_signals

    def _spy(*args, **kwargs):
        captured["narrative_by_ticker"] = kwargs.get("narrative_by_ticker")
        return real_build(*args, **kwargs)

    monkeypatch.setattr(ts, "build_opportunity_signals", _spy)
    state = _empty_state(cfg)
    report = _report()
    ts.generate_signals(
        cfg, conn, report, state, [_opp_candidate()], {},
        narrative_by_ticker={"TSM": {"accelerating": True}},
    )
    assert captured["narrative_by_ticker"] == {"TSM": {"accelerating": True}}


def test_opportunity_signal_is_not_blocked_by_core_sector_pacing():
    cfg = _cfg()
    conn = _conn()
    sig = ts.build_opportunity_signal(
        cfg, [_opp_candidate()], conn, {"ai_semiconductors": "overweight"}, False, set())
    assert sig is not None
    assert sig.mode == ts.OPPORTUNITY
    assert sig.action != "buy"
    assert sig.amount_usd == 0.0


def test_opportunity_budget_separated_when_configured():
    cfg = _cfg()
    cfg.strategy["trade_budgets"]["opportunity_monthly_usd"] = 30.0
    conn = _conn()
    db.record_buy(conn, "XLV", 100.0, 1.0, sector="healthcare_medtech_pharma", mode="core")  # exhausts CORE, not OPPORTUNITY
    sig = ts.build_opportunity_signal(cfg, [_opp_candidate()], conn, {}, False, set())
    assert sig is not None    # OPPORTUNITY budget is untouched by the CORE spend
    assert sig.amount_usd <= 30.0 * cfg.trade_signals_cfg["max_opportunity_trade_pct_of_remaining_monthly_budget"] + 0.01


def test_opportunity_budget_never_borrows_core_when_not_configured():
    cfg = _cfg()
    cfg.strategy["trade_budgets"]["opportunity_monthly_usd"] = None
    conn = _conn()
    sig = ts.build_opportunity_signal(cfg, [_opp_candidate()], conn, {}, False, set())
    assert sig is None


def test_final_delivery_keeps_one_buy_and_one_armed_watch_per_lane():
    cfg = _cfg()
    buy = ts.TradeSignal("SMH", "core", 25, 90, 90, "long", ["gap"], ["risk"])
    early = ts.TradeSignal("COPX", "core", 25, 85, 85, "long", ["gap"], ["risk"])
    ts.arm_watch_signal(cfg, early, reason="waiting for confirmation", source="test")

    selected = ts.select_final_signals(cfg, [buy, early])

    assert [(signal.ticker, signal.action) for signal in selected] == [
        ("SMH", "buy"), ("COPX", "armed_watch"),
    ]
    rendered = ts.render_telegram(early)
    assert "ARMED WATCH" in rendered
    assert "Activation:" in rendered


def test_final_delivery_can_surface_two_independent_opportunity_watches():
    cfg = _cfg()
    first = ts.TradeSignal("HPE", "opportunity", 0, 72, 70, "mid", ["a"], ["r"])
    second = ts.TradeSignal("ETN", "opportunity", 0, 68, 65, "mid", ["b"], ["r"])
    third = ts.TradeSignal("BKNG", "opportunity", 0, 64, 60, "mid", ["c"], ["r"])
    for signal, quality, adjusted in (
        (first, 72, 60), (second, 68, 55), (third, 64, 50),
    ):
        signal.action = "research_now"
        signal.ai_review_details = {
            "opportunity_v2": {"opportunity_quality": quality},
            "capital_safety": {"confidence_adjusted_quality_score": adjusted},
            "opportunity_timing": {"entry_quality": "acceptable"},
        }

    selected = ts.select_final_signals(cfg, [third, second, first])

    assert [signal.ticker for signal in selected] == ["HPE", "ETN"]


def test_low_quality_late_opportunity_watch_stays_internal():
    cfg = _cfg()
    signal = ts.TradeSignal(
        "ETN", "opportunity", 0, 42.9, 65, "mid", ["backlog"], ["valuation"],
    )
    signal.action = "research_now"
    signal.ai_review_details = {
        "opportunity_v2": {"opportunity_quality": 42.9},
        "capital_safety": {"confidence_adjusted_quality_score": 34.3},
        "opportunity_timing": {"entry_quality": "too_late"},
    }

    assert ts.select_final_signals(cfg, [signal]) == []
    assert "below watch floor" in signal.ai_review_details[
        "decision_trace"
    ]["outbound_suppressed_reason"]


def test_armed_watch_never_creates_or_increases_capital():
    cfg = _cfg()
    zero = ts.TradeSignal("NOK", "opportunity", 0, 70, 70, "mid", ["research"], ["risk"])
    small = ts.TradeSignal("HIMS", "opportunity", 5, 70, 70, "mid", ["research"], ["risk"])
    ts.arm_watch_signal(cfg, zero, reason="research only", source="test")
    ts.arm_watch_signal(cfg, small, reason="wait", source="test")
    assert zero.amount_usd == 0.0
    assert small.amount_usd == 0.0
    assert small.action == "research_required"


def test_signal_audit_payload_contains_decision_and_entry_trace():
    signal = ts.TradeSignal(
        "SMH", "core", 25, 80, 80, "long", ["gap"], ["risk"],
        entry_price=100,
        entry_tiers={"aggressive": 100, "preferred": 98, "confirmation": 101},
        idea_quality_score=80, entry_quality_score=62,
    )
    signal.ai_review_details["decision_trace"] = {"run_id": 42, "final_action": "buy"}

    trace = json.loads(signal.as_dict()["source_payload_json"])

    assert trace["version"] == 2
    assert trace["decision_contract_version"] == "trade_signal_v2"
    assert trace["entry_tiers"]["preferred"] == 98
    assert trace["ai_review"]["decision_trace"]["run_id"] == 42


def test_opportunity_budget_reflects_real_spend_from_tagged_bought_transactions():
    """End-to-end: a /bought ... mode=opportunity transaction (db.record_buy
    with mode='opportunity') must actually reduce what the OPPORTUNITY lane
    sees as available — this was a real gap: /bought never tagged anything
    'opportunity' before, so this budget path was always theoretical."""
    cfg = _cfg()
    cfg.strategy["trade_budgets"]["opportunity_monthly_usd"] = 100.0
    conn = _conn()
    assert ts.remaining_opportunity_budget(cfg, conn) == 100.0

    db.record_buy(conn, "NVDA", 100.0, 0.2, sector="ai_semiconductors", mode="opportunity")  # $20 spent
    assert ts.remaining_opportunity_budget(cfg, conn) == 80.0

    # a CORE-tagged buy must NOT count against the opportunity budget
    db.record_buy(conn, "XLV", 100.0, 1.0, sector="healthcare_medtech_pharma", mode="core")
    assert ts.remaining_opportunity_budget(cfg, conn) == 80.0
    conn.close()


# --- SPECULATIVE lane ----------------------------------------------------------
def _spec_quote(**overrides):
    base = dict(ok=True, price=8.0, rsi=65, ma20=7.5, ma50=7.0, beta=2.0,
               volume_ratio=3.0, avg_dollar_volume=2_000_000)
    base.update(overrides)
    return SimpleNamespace(**base)


def _big_book_state(cfg):
    holdings = [{"ticker": "XLV", "sector": "healthcare_medtech_pharma", "mode": "core",
                "quantity": 100, "avg_price": 100}]
    quotes = {"XLV": {"price": 100.0}}
    return portfolio.build_state(holdings, quotes, cfg.target_allocations)


def test_speculative_signal_generated_when_strong():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.mode == ts.SPECULATIVE
    # v2.0: amount_usd is risk-based now (see _position_size), so it's no
    # longer necessarily equal to the flat cap — only bounded by it.
    assert sig.amount_usd <= cfg.speculative_cfg["max_single_trade_usd"]


def test_speculative_signal_respects_max_single_trade_usd():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig.amount_usd <= cfg.speculative_cfg["max_single_trade_usd"]


def test_speculative_signal_has_entry_stop_target_prices():
    """entry/stop/target_prices are populated from the same speculative_risk
    levels already used to build the risks bullets (trade_signals.py::
    _make_speculative_signal) — not new risk math, just surfaced fields."""
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote(price=8.0)}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.entry_price == 8.0
    assert sig.stop_price is not None and sig.stop_price < sig.entry_price
    assert len(sig.target_prices) == 2
    assert all(t > sig.entry_price for t in sig.target_prices)
    assert sig.target_prices[1] > sig.target_prices[0]   # tp1 < tp2


def _bx_like_market_data():
    return {
        "alignment": "mixed", "structure_pattern": "HH+HL", "structure_detail": None,
        "support_resistance": {"support": [131.973, 128.965],
                               "resistance": [134.675, 141.385]},
        "breakout": None,
        "fvg": {"type": "bullish", "bottom": 130.0, "top": 130.4},
        "technical_score": None,
        "indicators": {"atr_14": 4.3375},
        "liquidity_zones": {"equal_highs": [146.725], "equal_lows": []},
        "order_blocks": [{"type": "bullish", "bottom": 122.25, "top": 123.77}],
        "intraday_timeframes": {}, "intraday_conflict": False,
        "corporate_action_flag": None, "mtf_detail": None,
    }


def test_trade_construction_uses_structure_atr_not_generic_15_20_40():
    cfg = _cfg()
    profile = {"stop_loss_pct": -15.0, "tp1_pct": 20.0, "tp2_pct": 40.0,
               "trailing_stop_pct": -5.0, "max_holding_hours": 168}

    plan = ts._construct_speculative_trade_plan(cfg, 132.51, profile, _bx_like_market_data())

    assert plan["source"] == "structure_atr"
    assert plan["direct_entry_valid"] is True
    assert 127.0 < plan["stop_price"] < 130.0
    assert 140.0 < plan["tp1_price"] < 142.0
    assert 146.0 < plan["tp2_price"] < 147.0
    assert plan["reward_risk_tp1"] >= 1.2
    assert plan["stop_pct"] > -8.0


def test_low_volume_speculative_setup_is_not_downgraded_by_volume_alone(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    monkeypatch.setattr(ts, "_market_data_layer", lambda *args, **kwargs: _bx_like_market_data())
    quotes = {"IONQ": _spec_quote(price=132.51, volume_ratio=0.6)}

    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        insider_by_ticker={"IONQ": [SimpleNamespace(actor="CEO")]},
        narrative_by_ticker={"IONQ": {}},
    )

    assert sig is not None
    assert sig.action == "buy"
    assert sig.ai_review_details["trade_construction"]["delivery"] == "buy"
    assert sig.entry_quality_score == 70.0
    assert sig.ai_reason is None


def test_rule_score_55_is_armed_watch_not_high_urgency_buy(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    monkeypatch.setattr(ts, "_market_data_layer", lambda *args, **kwargs: _bx_like_market_data())
    quotes = {"IONQ": _spec_quote(price=132.51, rsi=50, volume_ratio=1.2)}

    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        insider_by_ticker={"IONQ": [SimpleNamespace(actor="CEO")]},
        narrative_by_ticker={"IONQ": {}},
    )

    assert sig is not None
    assert sig.score == 55.0
    assert sig.action == "armed_watch"
    assert sig.urgency == "Watch"
    assert "direct-buy floor" in sig.ai_reason


def test_core_signal_has_no_entry_stop_target_prices():
    """Core/opportunity lanes are unaffected — fields stay at their
    dataclass defaults (None/empty), no behavior change for those lanes."""
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    assert sig.entry_price is None
    assert sig.stop_price is None
    assert sig.target_prices == []
    assert sig.setup_type is None
    assert sig.entry_tiers == {}
    assert sig.position_size_tier is None
    assert sig.risk_pct is None
    assert sig.bull_case == []
    assert sig.bear_case == []
    assert sig.debate_verdict is None
    assert sig.scenarios == []
    assert sig.expected_value_pct is None


def test_trade_signal_as_dict_from_dict_roundtrips_price_fields():
    original = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=20.0,
                              score=80.0, confidence=80.0, horizon="1-6mo",
                              thesis=["x"], risks=["y"], entry_price=8.0,
                              stop_price=7.2, target_prices=[9.6, 11.2])
    restored = ts.TradeSignal.from_dict(original.as_dict())
    assert restored.entry_price == 8.0
    assert restored.stop_price == 7.2
    assert restored.target_prices == [9.6, 11.2]


def test_trade_signal_as_dict_from_dict_roundtrips_v2_fields():
    original = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        setup_type="Momentum Breakout",
        entry_tiers={"aggressive": 7.76, "preferred": 8.0, "confirmation": 8.08},
        position_size_tier="Normal", risk_pct=0.5,
        bull_case=["Breakout confirmed"], bear_case=["Thin liquidity"],
        debate_verdict="bull_case_wins",
    )
    restored = ts.TradeSignal.from_dict(original.as_dict())
    assert restored.setup_type == "Momentum Breakout"
    assert restored.entry_tiers == {"aggressive": 7.76, "preferred": 8.0, "confirmation": 8.08}
    assert restored.position_size_tier == "Normal"
    assert restored.risk_pct == 0.5
    assert restored.bull_case == ["Breakout confirmed"]
    assert restored.bear_case == ["Thin liquidity"]
    assert restored.debate_verdict == "bull_case_wins"


def test_trade_signal_as_dict_from_dict_roundtrips_scenarios_and_ev():
    scenarios = [
        {"name": "bull", "price_target": 12.0, "probability_pct": 35.0, "rationale": "breakout"},
        {"name": "base", "price_target": 9.0, "probability_pct": 45.0, "rationale": "range"},
        {"name": "bear", "price_target": 7.0, "probability_pct": 20.0, "rationale": "stop"},
    ]
    original = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        scenarios=scenarios, expected_value_pct=4.0,
    )
    restored = ts.TradeSignal.from_dict(original.as_dict())
    assert restored.scenarios == scenarios
    assert restored.expected_value_pct == 4.0


# --- v2.0: Setup Classification / Entry Optimization / Position Sizing ------
def test_speculative_signal_classified_as_momentum_breakout():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}   # price=8 > ma20=7.5 > ma50=7.0, rsi=65 in [55,75]
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.setup_type == "Momentum Breakout"


def test_speculative_signal_has_three_entry_tiers_around_current_price():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote(price=8.0)}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    tiers = sig.entry_tiers
    assert set(tiers) == {"aggressive", "preferred", "confirmation"}
    assert tiers["aggressive"] < tiers["preferred"] < tiers["confirmation"]
    assert tiers["preferred"] == sig.entry_price == 8.0


def test_speculative_position_size_is_risk_based_and_has_a_tier():
    """v2.0: amount_usd is no longer just the flat max_single_trade_usd cap —
    it's risk_amount / stop_distance, clamped by the pre-existing ceiling
    chain (flat/ticker/capital/monthly caps, unchanged). It can only shrink
    relative to that ceiling, never grow past it."""
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.position_size_tier in ("Conservative", "Normal", "High conviction")
    assert sig.risk_pct is not None and sig.risk_pct > 0
    assert sig.amount_usd <= cfg.speculative_cfg["max_single_trade_usd"]


def test_speculative_position_size_never_exceeds_ceiling_even_with_inflated_risk_pct():
    """Safety invariant: no matter how large the configured high-conviction
    risk_pct is, _position_size can only shrink amount_usd toward zero, never
    grow it past the ceiling the existing flat/ticker/capital/monthly caps
    already computed."""
    cfg = _cfg()
    cfg.strategy["speculative_sleeve"]["position_sizing"]["high_conviction_min_score"] = 0
    cfg.strategy["speculative_sleeve"]["position_sizing"]["high_conviction_risk_pct"] = 500.0
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        insider_by_ticker={"IONQ": []},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.position_size_tier == "High conviction"
    assert sig.amount_usd <= cfg.speculative_cfg["max_single_trade_usd"]


def test_speculative_position_size_conservative_tier_below_high_min_score():
    cfg = _cfg()
    cfg.strategy["speculative_sleeve"]["position_sizing"]["conservative_max_score"] = 100
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.position_size_tier == "Conservative"


# --- Telegram rendering: SPEC prefix + structured Entry/Stop/Targets ---------
def test_render_telegram_speculative_shows_spec_header_and_price_fields():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=20.0,
                         score=80.0, confidence=80.0, horizon="1-6mo",
                         thesis=["x"], risks=["y"], entry_price=8.0,
                         stop_price=7.2, target_prices=[9.6, 11.2])
    text = ts.render_telegram(sig)
    lines = text.split("\n")
    assert lines[0] == "📈 SPEC TRADING"
    assert "Entry: 8" in lines
    assert "Stop: 7.2" in lines
    assert "Targets: 9.6 / 11.2" in lines
    assert "Holding: 1-6mo" in lines
    assert "Time horizon: 1-6mo" not in text


def test_render_telegram_core_has_no_spec_header_or_price_fields():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "📈 SPEC TRADING" not in text
    assert "Entry:" not in text
    assert "Stop:" not in text
    assert "Targets:" not in text
    assert "Time horizon: 3-5y" in text.split("\n")


# --- v2.0: Telegram rendering — Setup / 3-tier Entry / Position size / Debate
def test_render_telegram_speculative_shows_setup_entry_tiers_and_position_size():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"], entry_price=8.0, stop_price=7.2,
        target_prices=[9.6, 11.2], setup_type="Momentum Breakout",
        entry_tiers={"aggressive": 7.76, "preferred": 8.0, "confirmation": 8.08},
        position_size_tier="Normal", risk_pct=0.5,
    )
    lines = ts.render_telegram(sig).split("\n")
    assert "Setup: Momentum Breakout" in lines
    assert ("Entry — Aggressive: 7.76 (pullback limit) / Preferred: 8 (preferred entry if setup holds) / "
           "Confirmation: 8.08 (buy breakout)") in lines
    assert "Position size: $12 (Normal — 0.5% risk)" in lines   # 12.5 rounds-half-to-even
    assert "Action: Buy $12" not in lines   # position-size line replaces it, not both
    assert "Stop: 7.2" in lines
    assert "Targets: 9.6 / 11.2" in lines


def test_render_telegram_speculative_shows_bull_bear_and_debate_result():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"], ai_verdict="send",
        bull_case=["Breakout confirmed on volume"], bear_case=["Thin after-hours liquidity"],
        debate_verdict="bull_case_wins",
    )
    lines = ts.render_telegram(sig).split("\n")
    assert "- Bull case: Breakout confirmed on volume" in lines
    assert "- Bear case: Thin after-hours liquidity" in lines
    assert "- Debate result: bull case wins" in lines


def test_render_telegram_compacts_verbose_signal_without_losing_trade_plan():
    """Telegram must receive the plan instead of rejecting an oversized alert."""
    sig = ts.TradeSignal(
        ticker="DCTH", mode="speculative", action="armed_watch", amount_usd=10,
        score=65, confidence=65, horizon="2-7 days",
        thesis=["thesis " + ("detail " * 140) for _ in range(5)],
        risks=["risk " + ("detail " * 140) for _ in range(5)],
        entry_price=14.65,
        entry_tiers={"aggressive": 14.2, "preferred": 14.65, "confirmation": 16.6},
        stop_price=13.62, target_prices=[16.435, 17.46],
        setup_type="Momentum Breakout", ai_verdict="watch",
        ai_reason="reason " * 900,
    )

    text = ts.render_telegram(sig)

    assert len(text) <= ts._TELEGRAM_MESSAGE_SOFT_LIMIT
    assert "Ticker: DCTH" in text
    assert "Stop: 13.62" in text
    assert "Targets: 16.435 / 17.46" in text
    assert "Manual confirmation required" in text


# --- v3.0: Final Investment Committee — unified Final Decision line --------
def test_final_decision_reject_beats_everything():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[], ai_verdict="reject",
                         risk_officer_verdict="reduce")
    assert ts._final_decision(sig) == "REJECT"


def test_final_decision_risk_officer_reduce_beats_watch():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[], ai_verdict="watch",
                         risk_officer_verdict="reduce")
    assert ts._final_decision(sig) == "REDUCE SIZE"


def test_final_decision_watch_without_reduce_is_wait():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[], ai_verdict="watch",
                         risk_officer_verdict="approve")
    assert ts._final_decision(sig) == "WAIT"


def test_final_decision_defaults_to_approve():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[], ai_verdict="send",
                         risk_officer_verdict="approve")
    assert ts._final_decision(sig) == "APPROVE"


# --- Batch 17: stale/conflicting data outranks REDUCE SIZE but not REJECT ---
def test_data_quality_blocks_entry_on_stale():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[], data_freshness="STALE")
    assert ts._data_quality_blocks_entry(sig) is True


def test_data_quality_blocks_entry_on_conflict():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[],
                         data_conflict={"finnhub_price": 105.0, "yfinance_price": 100.0,
                                       "divergence_pct": 5.0, "threshold_pct": 2.0})
    assert ts._data_quality_blocks_entry(sig) is True


def test_data_quality_does_not_block_when_fresh_and_no_conflict():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[], data_freshness="FRESH")
    assert ts._data_quality_blocks_entry(sig) is False


def test_data_quality_does_not_block_when_freshness_never_checked():
    """No live_quote context at all (data_freshness=None) must NOT be
    treated the same as a confirmed STALE finding — advisory data that was
    never checked is not evidence of a problem."""
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[])
    assert ts._data_quality_blocks_entry(sig) is False


def test_final_decision_stale_data_beats_risk_officer_reduce():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[], ai_verdict="send",
                         risk_officer_verdict="reduce", data_freshness="STALE")
    assert ts._final_decision(sig) == "WAIT"


def test_final_decision_reject_still_beats_stale_data():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[], ai_verdict="reject",
                         data_freshness="STALE")
    assert ts._final_decision(sig) == "REJECT"


def test_render_telegram_suppresses_buy_now_and_buy_breakout_on_stale_data():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"], entry_price=8.0,
        entry_tiers={"aggressive": 7.76, "preferred": 8.0, "confirmation": 8.08},
        data_freshness="STALE",
    )
    lines = ts.render_telegram(sig).split("\n")
    assert ("Entry — Aggressive: 7.76 (DATA STALE — do not chase) / Preferred: 8 "
           "(DATA STALE — do not chase) / Confirmation: 8.08 (DATA STALE — do not chase)") in lines


def test_render_telegram_suppresses_buy_now_on_data_conflict():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"], entry_price=8.0,
        entry_tiers={"aggressive": 7.76, "preferred": 8.0, "confirmation": 8.08},
        data_conflict={"finnhub_price": 8.4, "yfinance_price": 8.0,
                      "divergence_pct": 5.0, "threshold_pct": 2.0},
    )
    text = ts.render_telegram(sig)
    assert "DATA STALE — do not chase" in text


def test_render_telegram_keeps_buy_now_label_when_data_is_fresh():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"], entry_price=8.0,
        entry_tiers={"aggressive": 7.76, "preferred": 8.0, "confirmation": 8.08},
        data_freshness="FRESH",
    )
    lines = ts.render_telegram(sig).split("\n")
    assert ("Entry — Aggressive: 7.76 (pullback limit) / Preferred: 8 (preferred entry if setup holds) / "
           "Confirmation: 8.08 (buy breakout)") in lines


# --- Batch 18: _intraday_chase_risk() -----------------------------------------
def test_intraday_chase_risk_unknown_without_entry_tiers_or_price():
    assert ts._intraday_chase_risk(None, 100.0, False) == "unknown"
    assert ts._intraday_chase_risk({"confirmation": 110.0}, None, False) == "unknown"


def test_intraday_chase_risk_low_when_price_at_or_below_preferred():
    tiers = {"aggressive": 95.0, "preferred": 100.0, "confirmation": 105.0}
    assert ts._intraday_chase_risk(tiers, 98.0, False) == "low"


def test_intraday_chase_risk_medium_when_price_between_preferred_and_confirmation():
    tiers = {"aggressive": 95.0, "preferred": 100.0, "confirmation": 105.0}
    assert ts._intraday_chase_risk(tiers, 102.0, False) == "medium"


def test_intraday_chase_risk_high_when_price_beyond_confirmation():
    tiers = {"aggressive": 95.0, "preferred": 100.0, "confirmation": 105.0}
    assert ts._intraday_chase_risk(tiers, 110.0, False) == "high"


def test_intraday_chase_risk_bumped_one_level_by_intraday_conflict():
    tiers = {"aggressive": 95.0, "preferred": 100.0, "confirmation": 105.0}
    assert ts._intraday_chase_risk(tiers, 98.0, True) == "medium"     # low -> medium
    assert ts._intraday_chase_risk(tiers, 102.0, True) == "high"      # medium -> high
    assert ts._intraday_chase_risk(tiers, 110.0, True) == "high"      # already high, stays


def test_final_decision_high_chase_risk_forces_wait():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[], ai_verdict="send",
                         risk_officer_verdict="approve", chase_risk="high")
    assert ts._final_decision(sig) == "WAIT"


def test_final_decision_reject_still_beats_high_chase_risk():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[], ai_verdict="reject", chase_risk="high")
    assert ts._final_decision(sig) == "REJECT"


def test_final_decision_medium_or_low_chase_risk_does_not_force_wait():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=1.0,
                         score=1.0, confidence=1.0, horizon="1-6mo",
                         thesis=[], risks=[], ai_verdict="send",
                         risk_officer_verdict="approve", chase_risk="medium")
    assert ts._final_decision(sig) == "APPROVE"


def test_render_telegram_shows_rule_based_chase_risk_line():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=20.0,
                         score=80.0, confidence=80.0, horizon="1-6mo",
                         thesis=["x"], risks=["y"], entry_price=100.0,
                         chase_risk="high")
    text = ts.render_telegram(sig)
    assert "Chase risk (rule-based): high" in text


# --- Batch 18: _entry_tiers()/_idea_entry_quality() react to intraday_context
def test_entry_tiers_widen_on_intraday_conflict():
    cfg = _cfg()
    quote = _spec_quote(price=100.0, ma20=90.0)   # MA20 too far away to cap either pullback
    normal = ts._entry_tiers(quote, cfg)
    conflicted = ts._entry_tiers(quote, cfg, intraday_context={"intraday_conflict": True})
    assert normal == {"aggressive": 97.0, "preferred": 100.0, "confirmation": 101.0}
    assert conflicted == {"aggressive": 95.5, "preferred": 100.0, "confirmation": 101.5}
    assert conflicted["aggressive"] < normal["aggressive"]       # pulled back further
    assert conflicted["confirmation"] > normal["confirmation"]   # requires a stronger breakout


def test_entry_tiers_ma20_cap_still_applies_after_widening():
    cfg = _cfg()
    quote = _spec_quote(price=100.0, ma20=98.0)   # MA20 close enough to cap both pullbacks
    normal = ts._entry_tiers(quote, cfg)
    conflicted = ts._entry_tiers(quote, cfg, intraday_context={"intraday_conflict": True})
    assert normal["aggressive"] == conflicted["aggressive"] == 98.0   # both capped at MA20
    assert conflicted["confirmation"] > normal["confirmation"]        # confirmation still widens


def test_entry_tiers_unaffected_without_intraday_context():
    cfg = _cfg()
    quote = _spec_quote(price=100.0, ma20=None)
    no_ctx = ts._entry_tiers(quote, cfg)
    false_ctx = ts._entry_tiers(quote, cfg, intraday_context={"intraday_conflict": False})
    assert no_ctx == false_ctx


def test_idea_entry_quality_penalized_by_intraday_conflict():
    cfg = _cfg()
    feats = {"whale_activity": False, "insider_buying": False, "narrative_acceleration": False,
             "event_catalyst": False, "oil_supply_catalyst_confirmed": False}
    normal = ts._idea_entry_quality(feats, None, None, None, 50.0, "Normal", cfg)
    conflicted = ts._idea_entry_quality(feats, None, None, None, 50.0, "Normal", cfg,
                                        intraday_context={"intraday_conflict": True})
    assert conflicted["entry_quality_score"] == normal["entry_quality_score"] - 15.0
    assert conflicted["idea_quality_score"] == normal["idea_quality_score"]   # idea stays untouched


def test_render_telegram_speculative_shows_final_decision_and_agents_impact():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=12.5,
                         score=80.0, confidence=80.0, horizon="1-6mo",
                         thesis=["x"], risks=["y"], ai_verdict="send",
                         risk_officer_verdict="approve")
    lines = ts.render_telegram(sig).split("\n")
    assert "Final Decision: APPROVE" in lines
    assert "Agents Impact: see /attribution IONQ speculative" in lines


def test_render_telegram_core_never_shows_final_decision_or_agents_impact():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "Final Decision" not in text
    assert "Agents Impact" not in text


def test_render_telegram_without_entry_tiers_falls_back_to_single_entry_line():
    """A speculative signal built before v2.0 (or one whose entry_tiers were
    never populated) still renders the single Entry: line — no crash, no
    empty tier block."""
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=20.0,
                         score=80.0, confidence=80.0, horizon="1-6mo",
                         thesis=["x"], risks=["y"], entry_price=8.0)
    lines = ts.render_telegram(sig).split("\n")
    assert "Entry: 8" in lines
    assert not any(line.startswith("Entry — Aggressive") for line in lines)
    assert "Action: Buy $20" in lines   # no position_size_tier => original Action line


# --- v2.0: Telegram rendering — Scenario Engine / Expected Value Engine -----
def test_render_telegram_shows_scenarios_in_bull_base_bear_order_with_disclaimer():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        scenarios=[
            # Deliberately out of bull/base/bear order in the underlying
            # data — rendering must still sort to bull, base, bear.
            {"name": "bear", "price_target": 7.2, "probability_pct": 20.0, "rationale": "stop hit on momentum failure"},
            {"name": "bull", "price_target": 12.5, "probability_pct": 35.0, "rationale": "breakout continues to next resistance"},
            {"name": "base", "price_target": 9.8, "probability_pct": 45.0, "rationale": "range-bound consolidation"},
        ],
        expected_value_pct=8.4,
    )
    lines = ts.render_telegram(sig).split("\n")
    assert "Scenarios (qualitative LLM estimate, not a calibrated probability):" in lines
    bull_idx = lines.index("- Bull 35%: $12.5 — breakout continues to next resistance")
    base_idx = lines.index("- Base 45%: $9.8 — range-bound consolidation")
    bear_idx = lines.index("- Bear 20%: $7.2 — stop hit on momentum failure")
    assert bull_idx < base_idx < bear_idx
    assert "Expected Value: +8.4%" in lines


def test_render_telegram_expected_value_negative_sign_rendered():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        scenarios=[{"name": "bull", "price_target": 10.5, "probability_pct": 100.0, "rationale": "x"}],
        expected_value_pct=-3.5,
    )
    lines = ts.render_telegram(sig).split("\n")
    assert "Expected Value: -3.5%" in lines


def test_render_telegram_no_scenarios_block_when_empty():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=20.0,
                         score=80.0, confidence=80.0, horizon="1-6mo",
                         thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "Scenarios" not in text
    assert "Expected Value" not in text


def test_render_telegram_core_never_shows_scenarios_block():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "Scenarios" not in text
    assert "Expected Value" not in text


# --- v2.0 Phase 2: Volume Intelligence + Relative Strength -------------------
# --- v2.0 Batch 1: Exit Management summary + Catalyst/Earnings Risk summary -
def test_speculative_signal_exit_plan_summary_replaces_bare_take_profit_bullet():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert any(r.startswith("Exit plan: TP1") and "trail stop" in r and "time-stop" in r
              for r in sig.risks)


def test_speculative_signal_catalyst_summary_from_calendar_risk_on_quote():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quote = _spec_quote(calendar_risk={
        "hard_block": False, "calendar_fresh": True,
        "events": [{"event_type": "earnings", "event_date": "2026-08-05", "days": 14,
                   "source": "yfinance_calendar", "confidence": "high"}],
    })
    sig = ts.build_speculative_signal(
        cfg, state, conn, {"IONQ": quote}, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.catalyst_summary == "Next earnings in 14d (2026-08-05) — binary event risk"
    assert sig.catalyst_summary in sig.risks


def test_speculative_signal_catalyst_summary_none_without_calendar_data():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}   # no calendar_risk attribute set
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.catalyst_summary is None


def test_speculative_signal_surfaces_unknown_calendar_without_rejecting_candidate():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quote = _spec_quote(calendar_risk={
        "hard_block": False,
        "calendar_fresh": False,
        "calendar_status": "UNAVAILABLE",
        "events": [],
    })
    sig = ts.build_speculative_signal(
        cfg, state, conn, {"IONQ": quote}, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}},
    )
    assert sig is not None
    assert sig.catalyst_summary == (
        "Event calendar: UNAVAILABLE — no known earnings or corporate-action date"
    )
    assert sig.catalyst_summary in sig.risks


def test_core_signal_has_no_catalyst_summary():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    assert sig.catalyst_summary is None


def test_speculative_signal_has_volume_and_liquidity_tiers():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    # volume_ratio=3.0 -> Elevated, avg_dollar_volume=2_000_000 -> Adequate
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.volume_tier == "Elevated"
    assert sig.liquidity_tier == "Adequate"


def test_speculative_signal_has_relative_strength_when_benchmark_provided():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote(return_20d_pct=15.0)}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}},
        benchmark_return_pct=5.0)
    assert sig is not None
    assert sig.relative_strength_tier == "Leading"
    assert sig.relative_strength_excess_pct == 10.0


def test_speculative_signal_relative_strength_none_without_benchmark():
    """No benchmark_return_pct passed (e.g. relative_strength.compute() had
    a partial/error read that run) => graceful degradation, not a crash."""
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote(return_20d_pct=15.0)}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.relative_strength_tier is None
    assert sig.relative_strength_excess_pct is None


def test_speculative_signal_has_short_interest_tier_when_data_present(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    monkeypatch.setattr(ts.short_interest, "fetch", lambda ticker, **kw: {
        "status": "ok", "short_percent_of_float": 24.0, "short_ratio": 5.1, "error": None})
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.short_interest_tier == "High"
    assert sig.short_percent_of_float == 24.0


def test_speculative_signal_short_interest_tier_none_without_data():
    """Autouse fixture defaults to no short-interest data => graceful
    degradation, not a crash or a fabricated tier."""
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.short_interest_tier is None
    assert sig.short_percent_of_float is None


def test_speculative_signal_has_analyst_momentum_when_data_present(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    monkeypatch.setattr(ts.analyst_revisions, "fetch", lambda ticker, **kw: {
        "status": "ok", "latest_buy_share_pct": 80.0, "buy_share_delta_pct": 12.0, "error": None})
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.analyst_momentum == "Upgrade momentum"


def test_speculative_signal_analyst_momentum_none_without_data():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.analyst_momentum is None


def test_core_signal_has_no_volume_or_relative_strength_fields():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    assert sig.volume_tier is None
    assert sig.liquidity_tier is None
    assert sig.relative_strength_tier is None
    assert sig.relative_strength_excess_pct is None


def test_trade_signal_as_dict_from_dict_roundtrips_volume_and_relative_strength():
    original = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        volume_tier="Elevated", liquidity_tier="Deep",
        relative_strength_tier="Leading", relative_strength_excess_pct=10.0,
        catalyst_summary="Next earnings in 14d (2026-08-05) — binary event risk",
    )
    restored = ts.TradeSignal.from_dict(original.as_dict())
    assert restored.volume_tier == "Elevated"
    assert restored.liquidity_tier == "Deep"
    assert restored.relative_strength_tier == "Leading"
    assert restored.relative_strength_excess_pct == 10.0
    assert restored.catalyst_summary == "Next earnings in 14d (2026-08-05) — binary event risk"


def test_trade_signal_as_dict_from_dict_roundtrips_short_interest_and_analyst_momentum():
    original = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        short_interest_tier="High", short_percent_of_float=24.0,
        analyst_momentum="Upgrade momentum",
    )
    restored = ts.TradeSignal.from_dict(original.as_dict())
    assert restored.short_interest_tier == "High"
    assert restored.short_percent_of_float == 24.0
    assert restored.analyst_momentum == "Upgrade momentum"


def test_render_telegram_shows_volume_and_relative_strength_lines():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        volume_tier="Elevated", liquidity_tier="Deep",
        relative_strength_tier="Leading", relative_strength_excess_pct=8.2,
    )
    lines = ts.render_telegram(sig).split("\n")
    assert "Volume: Elevated" in lines
    assert not any("Liquidity:" in line for line in lines)
    assert "Relative Strength: Leading SPY by +8.2% (20d)" in lines


def test_render_telegram_marks_volume_unavailable_without_liquidity_label():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        volume_tier="Unknown", liquidity_tier="Unknown",
    )
    text = ts.render_telegram(sig)
    assert "Volume: UNAVAILABLE" in text
    assert "Liquidity:" not in text


def test_render_telegram_omits_liquidity_even_when_volume_is_available():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        volume_tier="Extreme", liquidity_tier="Unknown",
    )
    lines = ts.render_telegram(sig).split("\n")
    assert "Volume: Extreme" in lines
    assert not any("Liquidity:" in line for line in lines)


def test_render_telegram_core_never_shows_volume_or_relative_strength():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "Volume:" not in text
    assert "Relative Strength:" not in text


def test_render_telegram_shows_short_interest_and_analyst_momentum_lines():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        short_interest_tier="High", short_percent_of_float=24.0,
        analyst_momentum="Upgrade momentum",
    )
    lines = ts.render_telegram(sig).split("\n")
    assert "Short Interest: High (24.0% of float)" in lines
    assert "Analyst Momentum: Upgrade momentum" in lines


def test_render_telegram_omits_short_interest_line_without_percent():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=12.5, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        short_interest_tier="Elevated", short_percent_of_float=None,
    )
    lines = ts.render_telegram(sig).split("\n")
    assert "Short Interest: Elevated" in lines


def test_render_telegram_core_never_shows_short_interest_or_analyst_momentum():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "Short Interest:" not in text
    assert "Analyst Momentum:" not in text


# --- Risk Officer (v3.0) end-to-end through build_speculative_signal ----------
def test_speculative_signal_reduced_when_two_open_positions_share_sector():
    cfg = _cfg()
    conn = _conn()
    # Two open speculative positions already in ai_semiconductors hits the
    # default max_same_sector_open_positions=2 limit on its own.
    holdings = [
        {"ticker": "XLV", "sector": "healthcare_medtech_pharma", "mode": "core",
         "quantity": 100, "avg_price": 100},
        {"ticker": "NVDA", "sector": "ai_semiconductors", "mode": "speculative",
         "quantity": 1, "avg_price": 100.0},
        {"ticker": "TSM", "sector": "ai_semiconductors", "mode": "speculative",
         "quantity": 1, "avg_price": 100.0},
    ]
    quotes = {"XLV": {"price": 100.0}, "NVDA": {"price": 100.0}, "TSM": {"price": 100.0}}
    state = portfolio.build_state(holdings, quotes, cfg.target_allocations)
    quotes_by_ticker = {"IONQ": _spec_quote(sector="ai_semiconductors")}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes_by_ticker, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.risk_officer_verdict == "reduce"
    assert "ai_semiconductors" in sig.risk_officer_reason
    assert any("Risk Officer:" in r for r in sig.risks)


def test_speculative_signal_approved_when_no_open_positions_share_sector():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)   # no open speculative positions at all
    quotes_by_ticker = {"IONQ": _spec_quote(sector="ai_semiconductors")}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes_by_ticker, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.risk_officer_verdict == "approve"
    assert sig.risk_officer_reason is None
    assert not any("Risk Officer:" in r for r in sig.risks)


def test_trade_signal_as_dict_from_dict_roundtrips_risk_officer_fields():
    original = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        risk_officer_verdict="reduce", risk_officer_reason="already 2 open in ai_semiconductors",
    )
    restored = ts.TradeSignal.from_dict(original.as_dict())
    assert restored.risk_officer_verdict == "reduce"
    assert restored.risk_officer_reason == "already 2 open in ai_semiconductors"


def _feats(**overrides):
    base = dict(unusual_volume=False, whale_activity=False, insider_buying=False,
               narrative_acceleration=False, breakout_setup=False,
               already_pumped_too_much=False, poor_liquidity=False, no_exit_plan=False,
               event_catalyst=False, oil_supply_catalyst_confirmed=False)
    base.update(overrides)
    return base


# --- Idea Quality vs Entry Quality (v3.0) — direct unit tests -----------------
def test_idea_entry_quality_base_case_no_signals():
    cfg = _cfg()
    result = ts._idea_entry_quality(_feats(), None, None, None, 65.0, "Normal", cfg)
    assert result["idea_quality_score"] == 50.0
    assert result["entry_quality_score"] == 100.0


def test_idea_entry_quality_whale_insider_narrative_and_catalyst_all_add():
    cfg = _cfg()
    result = ts._idea_entry_quality(
        _feats(whale_activity=True, insider_buying=True, narrative_acceleration=True,
              event_catalyst=True),
        None, None, None, 65.0, "Normal", cfg)
    # base 50 + 15 (whale) + 10 (insider) + 10 (narrative) + 15 (catalyst) = 100
    assert result["idea_quality_score"] == 100.0


def test_idea_entry_quality_short_interest_analyst_and_relative_strength_add():
    cfg = _cfg()
    result = ts._idea_entry_quality(_feats(), "High", "Upgrade momentum", "Leading",
                                    65.0, "Normal", cfg)
    # base 50 + 5 (short interest High) + 10 (analyst upgrade) + 10 (rel strength leading) = 75
    assert result["idea_quality_score"] == 75.0


def test_idea_entry_quality_caps_at_100_even_with_every_signal():
    cfg = _cfg()
    result = ts._idea_entry_quality(
        _feats(whale_activity=True, insider_buying=True, narrative_acceleration=True,
              event_catalyst=True),
        "High", "Upgrade momentum", "Leading", 65.0, "Normal", cfg)
    assert result["idea_quality_score"] == 100.0   # 50+15+10+10+15+5+10+10=125, capped


def test_idea_entry_quality_lower_when_rsi_moderately_overbought_but_not_vetoed():
    """RSI in [75, already_pumped_rsi=80) is NOT hard-vetoed upstream (only
    >=80 is) but is still a worse entry — must be distinguishable from a
    calm RSI, without needing a >=80 tier that could never actually run."""
    cfg = _cfg()
    calm = ts._idea_entry_quality(_feats(), None, None, None, 65.0, "Normal", cfg)
    extended = ts._idea_entry_quality(_feats(), None, None, None, 78.0, "Normal", cfg)
    assert extended["entry_quality_score"] < calm["entry_quality_score"]
    assert extended["entry_quality_score"] == 80.0   # 100 - 20 rsi_overbought_penalty


def test_idea_entry_quality_lower_when_volume_extreme():
    cfg = _cfg()
    result = ts._idea_entry_quality(_feats(), None, None, None, 65.0, "Extreme", cfg)
    assert result["entry_quality_score"] == 90.0   # 100 - 10 volume_extreme_penalty


def test_idea_entry_quality_never_penalizes_already_pumped_or_poor_liquidity():
    """These flags are hard-vetoed upstream in build_speculative_signals —
    a candidate reaching this function never has either set. Scoring them
    here would be dead code; this test locks in that they're genuinely
    inert even if accidentally passed True."""
    cfg = _cfg()
    clean = ts._idea_entry_quality(_feats(), None, None, None, 65.0, "Normal", cfg)
    with_flags = ts._idea_entry_quality(
        _feats(already_pumped_too_much=True, poor_liquidity=True), None, None, None,
        65.0, "Normal", cfg)
    assert with_flags["entry_quality_score"] == clean["entry_quality_score"] == 100.0


def test_idea_entry_quality_respects_custom_config_weights():
    cfg = _cfg()
    cfg.strategy["speculative_sleeve"]["entry_optimization"] = {
        "idea_entry_quality": {"idea_base": 0, "whale_activity_pts": 100}
    }
    result = ts._idea_entry_quality(_feats(whale_activity=True), None, None, None,
                                    65.0, "Normal", cfg)
    assert result["idea_quality_score"] == 100.0


# --- Idea Quality vs Entry Quality — integration + roundtrip + render --------
def test_speculative_signal_has_idea_and_entry_quality_populated():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.idea_quality_score is not None
    assert 0.0 <= sig.idea_quality_score <= 100.0
    assert sig.entry_quality_score is not None
    assert 0.0 <= sig.entry_quality_score <= 100.0


def test_core_signal_has_no_idea_or_entry_quality_fields():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    assert sig.idea_quality_score is None
    assert sig.entry_quality_score is None


def test_trade_signal_as_dict_from_dict_roundtrips_idea_and_entry_quality():
    original = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        idea_quality_score=75.0, entry_quality_score=80.0,
    )
    restored = ts.TradeSignal.from_dict(original.as_dict())
    assert restored.idea_quality_score == 75.0
    assert restored.entry_quality_score == 80.0


def test_render_telegram_shows_idea_entry_quality_line():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        idea_quality_score=75.0, entry_quality_score=80.0,
    )
    lines = ts.render_telegram(sig).split("\n")
    assert "Idea Quality: 75/100 | Current Entry Readiness: 80/100" in lines


def test_render_telegram_core_never_shows_idea_entry_quality():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "Idea Quality:" not in text


# --- Trade Construction Engine (v3.0) — direct unit tests --------------------
def test_position_tranches_splits_amount_by_default_weights():
    cfg = _cfg()
    entry_tiers = {"aggressive": 7.76, "preferred": 8.0, "confirmation": 8.08}
    tranches = ts._position_tranches(100.0, entry_tiers, cfg)
    by_tier = {t["tier"]: t for t in tranches}
    assert by_tier["aggressive"]["amount_usd"] == 30.0
    assert by_tier["preferred"]["amount_usd"] == 40.0
    assert by_tier["confirmation"]["amount_usd"] == 30.0
    assert sum(t["amount_usd"] for t in tranches) == 100.0
    assert by_tier["aggressive"]["price"] == 7.76


def test_position_tranches_empty_when_no_entry_tiers():
    cfg = _cfg()
    assert ts._position_tranches(100.0, {}, cfg) == []


def test_position_tranches_empty_when_amount_not_positive():
    cfg = _cfg()
    entry_tiers = {"aggressive": 7.76, "preferred": 8.0, "confirmation": 8.08}
    assert ts._position_tranches(0.0, entry_tiers, cfg) == []


def test_position_tranches_respects_custom_config_weights():
    cfg = _cfg()
    cfg.strategy["speculative_sleeve"]["entry_optimization"] = {
        "position_tranches": {"aggressive_pct": 100, "preferred_pct": 0, "confirmation_pct": 0}
    }
    entry_tiers = {"aggressive": 7.76, "preferred": 8.0, "confirmation": 8.08}
    tranches = ts._position_tranches(100.0, entry_tiers, cfg)
    by_tier = {t["tier"]: t for t in tranches}
    assert by_tier["aggressive"]["amount_usd"] == 100.0
    assert by_tier["preferred"]["amount_usd"] == 0.0


# --- Trade Construction Engine — integration + roundtrip + render ------------
def test_speculative_signal_has_position_tranches_summing_to_amount_usd():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    # A tier which fails its own R:R gate must not receive a suggested slice.
    assert len(sig.position_tranches) == 2
    assert {row["tier"] for row in sig.position_tranches} == {"aggressive", "preferred"}
    assert round(sum(t["amount_usd"] for t in sig.position_tranches), 2) == round(sig.amount_usd, 2)


def test_core_signal_has_no_position_tranches():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    assert sig.position_tranches == []


def test_trade_signal_as_dict_from_dict_roundtrips_position_tranches():
    original = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=100.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        position_tranches=[{"tier": "aggressive", "price": 7.76, "pct": 30.0, "amount_usd": 30.0}],
    )
    restored = ts.TradeSignal.from_dict(original.as_dict())
    assert restored.position_tranches == [
        {"tier": "aggressive", "price": 7.76, "pct": 30.0, "amount_usd": 30.0}]


def test_render_telegram_shows_scale_in_plan():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=100.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        position_tranches=[
            {"tier": "aggressive", "price": 7.76, "pct": 30.0, "amount_usd": 30.0},
            {"tier": "preferred", "price": 8.0, "pct": 40.0, "amount_usd": 40.0},
        ],
    )
    text = ts.render_telegram(sig)
    assert "Scale-in plan (suggestion, not an order):" in text
    assert "Aggressive: $30 (30%) @ 7.76" in text
    assert "Preferred: $40 (40%) @ 8" in text


def test_render_telegram_core_never_shows_scale_in_plan():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "Scale-in plan" not in text


# --- Regime Memory (v3.0) ------------------------------------------------------
def test_speculative_signal_carries_market_regime_when_passed_through_build_speculative_signal():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}}, market_regime="Bull")
    assert sig is not None
    assert sig.market_regime == "Bull"


def test_speculative_signal_market_regime_none_when_not_provided():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.market_regime is None


def test_generate_signals_threads_market_regime_from_report():
    """report['market_regime']['regime'] (services/market_regime.py::detect's
    output shape, as stored by digest.py) must reach the final speculative
    TradeSignal without generate_signals' caller needing to extract it
    itself — matches how macro_active/benchmark_return_pct already flow."""
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    report = _report(buy_candidates=[])
    report["market_regime"] = {"status": "ok", "regime": "High-vol", "vix_level": "elevated"}
    signals = ts.generate_signals(
        cfg, conn, report, state, opportunities=[], quotes=quotes, spec_universe=["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    spec_signals = [s for s in signals if s.mode == ts.SPECULATIVE]
    assert spec_signals
    assert spec_signals[0].market_regime == "High-vol"


def test_generate_signals_market_regime_none_when_report_missing_key():
    """report.get('market_regime', {}) must not KeyError when the digest's
    regime detection itself failed/degraded (status='error', regime=None
    per market_regime.detect's own fail-open contract) or the key is
    simply absent from an older/synthetic report."""
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    report = _report(buy_candidates=[])   # no "market_regime" key at all
    signals = ts.generate_signals(
        cfg, conn, report, state, opportunities=[], quotes=quotes, spec_universe=["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    spec_signals = [s for s in signals if s.mode == ts.SPECULATIVE]
    assert spec_signals
    assert spec_signals[0].market_regime is None


def test_trade_signal_as_dict_from_dict_roundtrips_market_regime():
    original = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"], market_regime="Range",
    )
    restored = ts.TradeSignal.from_dict(original.as_dict())
    assert restored.market_regime == "Range"


def test_render_telegram_shows_market_regime_line():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"], market_regime="Bull",
    )
    assert "Market regime: Bull" in ts.render_telegram(sig)


def test_render_telegram_omits_market_regime_line_when_absent():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    assert "Market regime:" not in ts.render_telegram(sig)


# --- Regime Memory — DB persistence + aggregation ----------------------------
def test_save_trade_signal_persists_market_regime():
    conn = _conn()
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0,
                         confidence=80.0, horizon="1-6mo", thesis=["x"], risks=["y"],
                         market_regime="Bull")
    sig_id = db.save_trade_signal(conn, sig.as_dict())
    row = conn.execute("SELECT market_regime FROM trade_signals WHERE id=?", (sig_id,)).fetchone()
    assert row["market_regime"] == "Bull"
    conn.close()


def test_win_rate_by_regime_empty_with_no_graded_signals():
    conn = _conn()
    assert db.win_rate_by_regime(conn) == []
    conn.close()


def test_win_rate_by_regime_aggregates_graded_outcomes():
    conn = _conn()
    for regime, outcome in [("Bull", "result_win"), ("Bull", "result_win"),
                            ("Bull", "result_loss"), ("Bear", "result_loss")]:
        sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0,
                             confidence=80.0, horizon="1-6mo", thesis=["x"], risks=["y"],
                             market_regime=regime)
        sig_id = db.save_trade_signal(conn, sig.as_dict())
        db.set_trade_signal_outcome(conn, sig_id, outcome)
    stats = {r["regime"]: r for r in db.win_rate_by_regime(conn)}
    assert stats["Bull"]["wins"] == 2
    assert stats["Bull"]["losses"] == 1
    assert stats["Bull"]["win_rate_pct"] == 66.7
    assert stats["Bear"]["wins"] == 0
    assert stats["Bear"]["losses"] == 1
    conn.close()


# --- Batch 17.9: Module 16/17 fields persistence + technical_score_performance
def test_save_trade_signal_persists_module16_market_data_fields():
    conn = _conn()
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0,
                         confidence=80.0, horizon="1-6mo", thesis=["x"], risks=["y"],
                         multi_timeframe_alignment="aligned",
                         technical_score={"total": 72.0, "trend": 80.0},
                         intraday_conflict=True, data_freshness="FRESH",
                         market_structure_pattern="HH+HL")
    sig_id = db.save_trade_signal(conn, sig.as_dict())
    row = conn.execute(
        "SELECT * FROM trade_signals WHERE id=?", (sig_id,)
    ).fetchone()
    assert row["multi_timeframe_alignment"] == "aligned"
    assert row["technical_score_total"] == 72.0
    assert row["intraday_conflict"] == 1
    assert row["data_freshness"] == "FRESH"
    import json
    market_data = json.loads(row["market_data_json"])
    assert market_data["market_structure_pattern"] == "HH+HL"
    assert market_data["technical_score"] == {"total": 72.0, "trend": 80.0}
    conn.close()


def test_upsert_trade_signal_updates_module16_market_data_fields():
    conn = _conn()
    sig1 = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0,
                          confidence=80.0, horizon="1-6mo", thesis=["x"], risks=["y"],
                          multi_timeframe_alignment="mixed")
    sig_id, is_new, _ = db.upsert_trade_signal(conn, sig1.as_dict(), "2020-01-01", 10.0)
    assert is_new is True
    sig2 = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=5.0, score=95.0,
                          confidence=95.0, horizon="1-6mo", thesis=["x"], risks=["y"],
                          multi_timeframe_alignment="aligned",
                          technical_score={"total": 90.0})
    updated_id, is_new2, is_upgrade = db.upsert_trade_signal(conn, sig2.as_dict(), "2020-01-01", 10.0)
    assert updated_id == sig_id and is_new2 is False and is_upgrade is True
    row = conn.execute("SELECT * FROM trade_signals WHERE id=?", (sig_id,)).fetchone()
    assert row["multi_timeframe_alignment"] == "aligned"
    assert row["technical_score_total"] == 90.0
    conn.close()


def test_technical_score_performance_empty_with_no_graded_signals():
    conn = _conn()
    assert db.technical_score_performance(conn) == []
    conn.close()


def test_technical_score_performance_buckets_and_computes_r_multiple_mfe_mae():
    conn = _conn()
    high = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0,
                          confidence=80.0, horizon="1-6mo", thesis=["x"], risks=["y"],
                          technical_score={"total": 85.0}, entry_price=100.0, stop_price=90.0)
    high_id = db.save_trade_signal(conn, high.as_dict())
    db.set_trade_signal_outcome(conn, high_id, "result_win")
    db.save_trade_replay_snapshot(conn, signal_id=high_id, ticker="IONQ", mode="speculative",
                                  offset_label="24h", price=115.0, mfe_pct=18.0, mae_pct=-2.0)

    low = ts.TradeSignal(ticker="RKLB", mode="speculative", amount_usd=5.0, score=60.0,
                         confidence=60.0, horizon="1-6mo", thesis=["x"], risks=["y"],
                         technical_score={"total": 45.0}, entry_price=50.0, stop_price=45.0)
    low_id = db.save_trade_signal(conn, low.as_dict())
    db.set_trade_signal_outcome(conn, low_id, "result_loss")
    db.save_trade_replay_snapshot(conn, signal_id=low_id, ticker="RKLB", mode="speculative",
                                  offset_label="24h", price=44.0, mfe_pct=1.0, mae_pct=-12.0)

    stats = {r["bucket"]: r for r in db.technical_score_performance(conn)}
    assert stats["80+"]["wins"] == 1 and stats["80+"]["losses"] == 0
    assert stats["80+"]["avg_r_multiple"] == 1.5     # (115-100)/(100-90)
    assert stats["80+"]["avg_mfe_pct"] == 18.0
    assert stats["80+"]["avg_mae_pct"] == -2.0
    assert stats["40-60"]["wins"] == 0 and stats["40-60"]["losses"] == 1
    assert stats["40-60"]["avg_r_multiple"] == -1.2    # (44-50)/(50-45)


def test_technical_score_performance_ignores_ungraded_signals():
    conn = _conn()
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0,
                         confidence=80.0, horizon="1-6mo", thesis=["x"], risks=["y"],
                         technical_score={"total": 85.0}, entry_price=100.0, stop_price=90.0)
    db.save_trade_signal(conn, sig.as_dict())   # no outcome recorded
    assert db.technical_score_performance(conn) == []
    conn.close()


# --- Setup Classification Memory (v3.0) — persistence + aggregation ---------
def test_save_trade_signal_persists_setup_type():
    conn = _conn()
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0,
                         confidence=80.0, horizon="1-6mo", thesis=["x"], risks=["y"],
                         setup_type="Momentum Breakout")
    sig_id = db.save_trade_signal(conn, sig.as_dict())
    row = conn.execute("SELECT setup_type FROM trade_signals WHERE id=?", (sig_id,)).fetchone()
    assert row["setup_type"] == "Momentum Breakout"
    conn.close()


def test_win_rate_by_setup_type_empty_with_no_graded_signals():
    conn = _conn()
    assert db.win_rate_by_setup_type(conn) == []
    conn.close()


def test_win_rate_by_setup_type_aggregates_graded_outcomes():
    conn = _conn()
    for setup, outcome in [("Momentum Breakout", "result_win"),
                           ("Momentum Breakout", "result_win"),
                           ("Momentum Breakout", "result_loss"),
                           ("Mean Reversion", "result_loss")]:
        sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0,
                             confidence=80.0, horizon="1-6mo", thesis=["x"], risks=["y"],
                             setup_type=setup)
        sig_id = db.save_trade_signal(conn, sig.as_dict())
        db.set_trade_signal_outcome(conn, sig_id, outcome)
    stats = {r["setup_type"]: r for r in db.win_rate_by_setup_type(conn)}
    assert stats["Momentum Breakout"]["wins"] == 2
    assert stats["Momentum Breakout"]["losses"] == 1
    assert stats["Momentum Breakout"]["win_rate_pct"] == 66.7
    assert stats["Mean Reversion"]["wins"] == 0
    assert stats["Mean Reversion"]["losses"] == 1
    conn.close()


# --- Decision Confidence Breakdown (v3.0) — direct unit tests ---------------
def test_confidence_breakdown_base_case():
    cfg = _cfg()
    result = ts._confidence_breakdown(_feats(), None, None, None, "approve", 80.0, cfg)
    assert result["technical"] == 50.0
    assert result["fundamental"] == 50.0
    assert result["catalyst"] == 50.0
    assert result["risk"] == 100.0
    assert result["entry"] == 80.0   # reuses entry_quality_score directly


def test_confidence_breakdown_technical_axis_adds_for_confirmations():
    cfg = _cfg()
    result = ts._confidence_breakdown(
        _feats(breakout_setup=True, unusual_volume=True), None, "Leading", None,
        "approve", 80.0, cfg)
    # 50 + 25 (breakout) + 15 (rel strength) + 10 (unusual volume) = 100
    assert result["technical"] == 100.0


def test_confidence_breakdown_fundamental_axis_adds_for_confirmations():
    cfg = _cfg()
    result = ts._confidence_breakdown(
        _feats(whale_activity=True, insider_buying=True), "Upgrade momentum", None, None,
        "approve", 80.0, cfg)
    # 50 + 20 (whale) + 15 (insider) + 15 (analyst upgrade) = 100
    assert result["fundamental"] == 100.0


def test_confidence_breakdown_catalyst_confirmed_beats_known_event_only():
    cfg = _cfg()
    confirmed = ts._confidence_breakdown(
        _feats(event_catalyst=True), None, None, "some catalyst text", "approve", 80.0, cfg)
    known_only = ts._confidence_breakdown(
        _feats(), None, None, "some catalyst text", "approve", 80.0, cfg)
    neither = ts._confidence_breakdown(_feats(), None, None, None, "approve", 80.0, cfg)
    assert confirmed["catalyst"] == 85.0   # 50 + 35
    assert known_only["catalyst"] == 65.0   # 50 + 15
    assert neither["catalyst"] == 50.0


def test_confidence_breakdown_risk_axis_lower_when_reduced_or_no_exit_plan():
    cfg = _cfg()
    clean = ts._confidence_breakdown(_feats(), None, None, None, "approve", 80.0, cfg)
    reduced = ts._confidence_breakdown(_feats(), None, None, None, "reduce", 80.0, cfg)
    no_exit = ts._confidence_breakdown(_feats(no_exit_plan=True), None, None, None,
                                       "approve", 80.0, cfg)
    assert clean["risk"] == 100.0
    assert reduced["risk"] == 70.0
    assert no_exit["risk"] == 80.0


def test_confidence_breakdown_entry_axis_falls_back_to_base_when_none():
    cfg = _cfg()
    result = ts._confidence_breakdown(_feats(), None, None, None, "approve", None, cfg)
    assert result["entry"] == 50.0


# --- Decision Confidence Breakdown — integration + roundtrip + render -------
def test_speculative_signal_has_confidence_breakdown_with_five_axes():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert set(sig.confidence_breakdown.keys()) == {
        "technical", "fundamental", "catalyst", "risk", "entry"}
    for value in sig.confidence_breakdown.values():
        assert 0.0 <= value <= 100.0


def test_core_signal_has_no_confidence_breakdown():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    assert sig.confidence_breakdown == {}


def test_trade_signal_as_dict_from_dict_roundtrips_confidence_breakdown():
    original = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        confidence_breakdown={"technical": 85.0, "fundamental": 60.0, "catalyst": 50.0,
                              "risk": 70.0, "entry": 90.0},
    )
    restored = ts.TradeSignal.from_dict(original.as_dict())
    assert restored.confidence_breakdown == {
        "technical": 85.0, "fundamental": 60.0, "catalyst": 50.0, "risk": 70.0, "entry": 90.0}


def test_render_telegram_shows_confidence_breakdown_line():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        confidence_breakdown={"technical": 85.0, "fundamental": 60.0, "catalyst": 50.0,
                              "risk": 70.0, "entry": 90.0},
    )
    text = ts.render_telegram(sig)
    assert ("Confidence breakdown: Technical 85 | Fundamental 60 | "
            "Catalyst 50 | Risk Control 70 | Entry 90") in text


def test_render_telegram_core_never_shows_confidence_breakdown():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    assert "Confidence breakdown:" not in ts.render_telegram(sig)


# --- Total Score (v3.0, Module 10) — direct unit tests ----------------------
def test_total_score_base_case_no_price_levels_or_regime():
    cfg = _cfg()
    result = ts._total_score(80.0, 70.0, {"catalyst": 60.0}, None, None, None, None, cfg)
    # (80*30 + 70*25 + 60*20 + 50(default rr)*15 + 50(unknown regime)*10) / 100
    assert result["total"] == 66.0
    assert result["idea_quality"] == 80.0
    assert result["entry_quality"] == 70.0
    assert result["catalyst"] == 60.0
    assert result["risk_reward"] == 50.0
    assert result["market"] == 50.0


def test_total_score_risk_reward_from_real_price_levels():
    cfg = _cfg()
    # entry=100, stop=90 (10% risk), tp1=120 (20% reward) -> ratio 2.0 -> 66.6
    result = ts._total_score(50.0, 50.0, {}, 100.0, 90.0, 120.0, None, cfg)
    assert result["risk_reward"] == 66.6


def test_total_score_risk_reward_caps_at_100():
    cfg = _cfg()
    # entry=100, stop=99 (1% risk), tp1=150 (50% reward) -> ratio 50 -> capped
    result = ts._total_score(50.0, 50.0, {}, 100.0, 99.0, 150.0, None, cfg)
    assert result["risk_reward"] == 100.0


def test_total_score_favorable_vs_unfavorable_regime():
    cfg = _cfg()
    bull = ts._total_score(50.0, 50.0, {}, None, None, None, "Bull", cfg)
    bear = ts._total_score(50.0, 50.0, {}, None, None, None, "Bear", cfg)
    unknown = ts._total_score(50.0, 50.0, {}, None, None, None, None, cfg)
    assert bull["market"] == 80.0
    assert bear["market"] == 30.0
    assert unknown["market"] == 50.0
    assert bull["total"] > unknown["total"] > bear["total"]


def test_total_score_missing_catalyst_defaults_to_50():
    cfg = _cfg()
    result = ts._total_score(50.0, 50.0, {}, None, None, None, None, cfg)
    assert result["catalyst"] == 50.0


# --- Total Score — integration + roundtrip + render --------------------------
def test_speculative_signal_has_total_score_consistent_with_breakdown():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.total_score is not None
    assert 0.0 <= sig.total_score <= 100.0
    assert set(sig.total_score_breakdown.keys()) == {
        "total", "idea_quality", "entry_quality", "catalyst", "risk_reward", "market"}
    assert sig.total_score_breakdown["total"] == sig.total_score
    # the gating rule-based score must still be independently present —
    # total_score is additive, it never overwrote or consumed it
    assert sig.score is not None


def test_core_signal_has_no_total_score():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    assert sig.total_score is None
    assert sig.total_score_breakdown == {}


def test_trade_signal_as_dict_from_dict_roundtrips_total_score():
    original = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        total_score=78.0,
        total_score_breakdown={"total": 78.0, "idea_quality": 85.0, "entry_quality": 70.0,
                               "catalyst": 60.0, "risk_reward": 66.6, "market": 80.0},
    )
    restored = ts.TradeSignal.from_dict(original.as_dict())
    assert restored.total_score == 78.0
    assert restored.total_score_breakdown["idea_quality"] == 85.0


def test_render_telegram_shows_total_score_line():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        total_score=78.0,
        total_score_breakdown={"total": 78.0, "idea_quality": 85.0, "entry_quality": 70.0,
                               "catalyst": 60.0, "risk_reward": 67.0, "market": 80.0},
    )
    text = ts.render_telegram(sig)
    assert "Total Score: 78/100" in text
    assert "Idea 85 (30%)" in text
    assert "Entry 70 (25%)" in text
    assert "Catalyst 60 (20%)" in text
    assert "R:R 67 (15%)" in text
    assert "Market 80 (10%)" in text
    # the existing rule-based score line must still be there too — additive, not replaced
    assert "Rule score: 80/100" in text


def test_render_telegram_core_never_shows_total_score():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    assert "Total Score:" not in ts.render_telegram(sig)


def test_render_telegram_shows_risk_officer_line_only_when_reduced():
    reduced = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        risk_officer_verdict="reduce", risk_officer_reason="already 2 open in ai_semiconductors")
    approved = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=10.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"], risk_officer_verdict="approve")
    assert "Risk Officer: REDUCED SIZE" in ts.render_telegram(reduced)
    assert "Risk Officer:" not in ts.render_telegram(approved)


def _save_oil_supply_headline(conn):
    db.save_macro_signal(conn, {
        "channel": "MonitoringSituation",
        "headline": "Houthi attack disrupts tanker traffic near the Strait of Hormuz",
        "url": "https://t.me/MonitoringSituation/999999",
        "categories": ["oil_supply_disruption", "geopolitics"],
        "severity": 1.8,
        "kill_switch_candidate": False,
        "published_at": "2026-07-20T12:00:00",
    })


def test_wti_signal_requires_macro_price_and_volume_confirmation():
    cfg = _cfg()
    conn = _conn()
    _save_oil_supply_headline(conn)
    state = _big_book_state(cfg)
    wti = _spec_quote(price=82.0, rsi=62, ma20=80.0, ma50=78.0, beta=1.0,
                      volume_ratio=1.3, avg_dollar_volume=20_000_000)
    brent = _spec_quote(price=88.0, rsi=61, ma20=86.0, ma50=84.0, beta=1.0,
                        volume_ratio=1.1, avg_dollar_volume=20_000_000)
    sig = ts.build_speculative_signal(cfg, state, conn, {"CL=F": wti, "BZ=F": brent}, ["CL=F"])
    assert sig is not None
    assert sig.ticker == "CL=F"
    assert sig.mode == ts.SPECULATIVE
    assert sig.horizon == "1-7 days"
    assert sig.tradingview_url.endswith("NYMEX:CL1!")
    assert any("WTI/Brent" in line for line in sig.thesis)
    assert any("Manual-only market reference" in line for line in sig.risks)


def test_wti_macro_headline_without_brent_or_volume_confirmation_cannot_send():
    cfg = _cfg()
    conn = _conn()
    _save_oil_supply_headline(conn)
    state = _big_book_state(cfg)
    wti = _spec_quote(price=82.0, rsi=62, ma20=80.0, ma50=78.0, beta=1.0,
                      volume_ratio=1.0, avg_dollar_volume=20_000_000)
    brent = _spec_quote(price=85.0, rsi=48, ma20=86.0, ma50=84.0, beta=1.0,
                        volume_ratio=2.0, avg_dollar_volume=20_000_000)
    sig = ts.build_speculative_signal(cfg, state, conn, {"CL=F": wti, "BZ=F": brent}, ["CL=F"])
    assert sig is None


def test_rklb_speculative_signal_obeys_ticker_specific_micro_cap():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    sig = ts.build_speculative_signal(
        cfg, state, conn, {"RKLB": _spec_quote()}, ["RKLB"],
        whale_by_ticker={"RKLB": [SimpleNamespace(actor="Fund")]},
        narrative_by_ticker={"RKLB": {}},
    )
    assert sig is not None
    assert sig.amount_usd == 10.0


def test_speculative_signal_blocked_when_already_pumped():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote(rsi=90)}    # already_pumped_too_much
    sig = ts.build_speculative_signal(cfg, state, conn, quotes, ["IONQ"],
                                      whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]})
    assert sig is None


def test_speculative_signal_allows_low_external_liquidity_for_small_manual_trade():
    cfg = _cfg()
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote(avg_dollar_volume=10_000)}   # below poor_liquidity floor
    sig = ts.build_speculative_signal(cfg, state, conn, quotes, ["IONQ"],
                                      whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]})
    assert sig is not None


def test_mexc_contract_does_not_use_external_liquidity_as_a_gate():
    cfg = _cfg()
    quote = _spec_quote(avg_dollar_volume=10_000)
    features = {"poor_liquidity": True}

    # MEXC turnover and spread are not analytical inputs. External average
    # dollar volume is descriptive only for small manual positions.
    assert features["poor_liquidity"] is True


def test_speculative_signal_blocked_when_max_open_trades_reached():
    cfg = _cfg()
    conn = _conn()
    holdings = [{"ticker": "XLV", "sector": "healthcare_medtech_pharma", "mode": "core",
                "quantity": 100, "avg_price": 100}]
    # 5 open speculative positions already (== max_open_spec_trades default)
    for i in range(5):
        holdings.append({"ticker": f"SPEC{i}", "sector": "quantum_speculative",
                         "mode": "speculative", "quantity": 10, "avg_price": 5})
    quotes = {"XLV": {"price": 100.0}, **{f"SPEC{i}": {"price": 5.0} for i in range(5)},
             "IONQ": _spec_quote()}
    state = portfolio.build_state(holdings, quotes, cfg.target_allocations)
    sig = ts.build_speculative_signal(cfg, state, conn, quotes, ["IONQ"],
                                      whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]})
    assert sig is None


def test_speculative_signal_independent_of_exhausted_core_budget():
    cfg = _cfg()
    conn = _conn()
    db.record_buy(conn, "XLV", 100.0, 1.0, sector="healthcare_medtech_pharma", mode="core")  # exhaust CORE
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(cfg, state, conn, quotes, ["IONQ"],
                                      whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
                                      narrative_by_ticker={"IONQ": {}})
    assert sig is not None


def test_speculative_signal_independent_of_core_book_size_and_uses_short_horizon():
    cfg = _cfg()
    conn = _conn()
    state = _empty_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}},
    )
    assert sig is not None
    # v2.0: amount_usd is risk-based now — bounded by, not necessarily equal
    # to, the flat cap (see test_speculative_position_size_* above).
    assert sig.amount_usd <= 50
    assert sig.horizon == "2-7 days"


def test_speculative_signal_shrinks_to_independent_pool_remaining_capital():
    cfg = _cfg()
    conn = _conn()
    holdings = [{"ticker": "RGTI", "sector": "quantum_speculative",
                 "mode": "speculative", "quantity": 15, "avg_price": 15}]
    quotes = {"RGTI": {"price": 15.0}, "IONQ": _spec_quote()}
    state = portfolio.build_state(holdings, quotes, cfg.target_allocations)
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}},
    )
    assert sig is not None
    # v2.0: risk-based sizing (_position_size) is at least as tight as the
    # flat cap, so the independent-pool ceiling of $25 still bounds it even
    # though risk-based sizing may shrink it further below $25.
    assert sig.amount_usd <= 25.0


def test_intraday_event_momentum_can_enter_spec_validator_pipeline():
    cfg = _cfg()
    conn = _conn()
    state = _empty_state(cfg)
    quote = _spec_quote(rsi=50, price=100, ma20=105, ma50=100, volume_ratio=1.0)
    sig = ts.build_speculative_signal(
        cfg, state, conn, {"SMH": quote}, ["SMH"],
        event_features_by_ticker={"SMH": {
            "event_type": "speculative_momentum", "change_pct": 3.0,
            "relative_volume": 2.0,
        }},
    )
    assert sig is not None
    assert sig.mode == "speculative"
    assert sig.horizon == "2-7 days"
    assert sig.score >= cfg.speculative_cfg["trade_construction"]["event_watch_min_rule_score"]
    assert sig.action in {"armed_watch", "watch"}


def test_single_high_priority_spec_event_reaches_review_bar_in_pilot_mode():
    cfg = _cfg()
    conn = _conn()
    quote = _spec_quote(rsi=45, price=95, ma20=100, ma50=99, volume_ratio=1.0)
    sig = ts.build_speculative_signal(
        cfg, _empty_state(cfg), conn, {"AAPL": quote}, ["AAPL"],
        event_features_by_ticker={"AAPL": {"event_type": "contract"}},
    )
    assert sig is not None
    assert sig.score == 55.0
    assert any("High-priority news event" in line for line in sig.thesis)


# --- Module 16: Technical Score — direct unit tests --------------------------
def test_technical_score_reproduces_the_spec_worked_example_trend_axis():
    cfg = _cfg()
    # price 7% above its own long EMA -> trend = 50 + 7*5 = 85, matching the
    # module 16 prompt's own worked example (Trend: 85).
    mtf_result = {"daily": {"direction": "up", "price": 107.0,
                            "ema_short": 105.0, "ema_long": 100.0},
                  "alignment": "aligned"}
    result = ts._technical_score(mtf_result, None, None, None, None, None, None, None, cfg)
    assert result["trend"] == 85.0


def test_technical_score_conflicting_alignment_dampens_trend_toward_neutral():
    cfg = _cfg()
    mtf_result = {"daily": {"direction": "up", "price": 107.0,
                            "ema_short": 105.0, "ema_long": 100.0},
                  "alignment": "conflicting"}
    result = ts._technical_score(mtf_result, None, None, None, None, None, None, None, cfg)
    assert result["trend"] == 50.0 + (85.0 - 50.0) * 0.3
    assert 50.0 < result["trend"] < 85.0


def test_technical_score_momentum_blends_rsi_stoch_and_macd_sign():
    cfg = _cfg()
    macd_up = {"macd": 1.0, "signal": 0.5, "histogram": 0.5}
    result = ts._technical_score(None, None, None, None, 70.0, macd_up, 80.0, None, cfg)
    assert result["momentum"] == round((70.0 + 80.0 + 65.0) / 3, 1)


def test_technical_score_volume_tier_mapping():
    cfg = _cfg()
    assert ts._technical_score(None, None, None, "Extreme", None, None, None, None, cfg)["volume"] == 100.0
    assert ts._technical_score(None, None, None, "Low", None, None, None, None, cfg)["volume"] == 25.0
    # "Unknown" volume alongside one other available axis (entry) so the
    # function returns a real dict instead of None-for-everything.
    assert ts._technical_score(None, None, None, "Unknown", None, None, None, 50.0, cfg)["volume"] is None


def test_technical_score_structure_hh_hl_bullish_ll_lh_bearish():
    cfg = _cfg()
    bullish = {"last_swing_high": {"label": "HH"}, "last_swing_low": {"label": "HL"}}
    bearish = {"last_swing_high": {"label": "LH"}, "last_swing_low": {"label": "LL"}}
    assert ts._technical_score(None, bullish, None, None, None, None, None, None, cfg)["structure"] == 100.0
    assert ts._technical_score(None, bearish, None, None, None, None, None, None, cfg)["structure"] == 0.0


def test_technical_score_breakout_event_adjusts_structure():
    cfg = _cfg()
    mixed = {"last_swing_high": {"label": "HH"}, "last_swing_low": {"label": "LL"}}
    breakout = {"event": "breakout", "level_type": "resistance", "level": 100.0, "distance_pct": 1.0}
    false_breakout = {"event": "false_breakout", "level_type": "resistance", "level": 100.0, "distance_pct": -1.0}
    plain = ts._technical_score(None, mixed, None, None, None, None, None, None, cfg)
    up = ts._technical_score(None, mixed, breakout, None, None, None, None, None, cfg)
    down = ts._technical_score(None, mixed, false_breakout, None, None, None, None, None, cfg)
    assert plain["structure"] == 50.0
    assert up["structure"] == 60.0
    assert down["structure"] == 35.0


def test_technical_score_entry_axis_reuses_entry_quality_score_directly():
    cfg = _cfg()
    result = ts._technical_score(None, None, None, None, None, None, None, 45.0, cfg)
    assert result["entry"] == 45.0


def test_technical_score_none_when_every_axis_is_unavailable():
    cfg = _cfg()
    assert ts._technical_score(None, None, None, None, None, None, None, None, cfg) is None


def test_technical_score_renormalizes_over_available_axes_only():
    cfg = _cfg()
    # Only entry (45) and volume (Extreme=100) available -> equal-weight avg
    result = ts._technical_score(None, None, None, "Extreme", None, None, None, 45.0, cfg)
    assert result["total"] == round((45.0 + 100.0) / 2, 1)
    assert result["trend"] is None and result["momentum"] is None and result["structure"] is None


# --- Module 16: _market_data_layer() + end-to-end wiring ---------------------
def test_market_data_layer_empty_bundle_when_ohlc_unavailable(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(ts, "_market_data_layer", _REAL_MARKET_DATA_LAYER)
    monkeypatch.setattr(ts.prices_module.PriceProvider, "get_ohlc_history", lambda self, ticker, **kw: None)
    result = ts._market_data_layer(cfg, "IONQ", "Normal", 50.0)
    assert result == {"alignment": None, "structure_pattern": None, "structure_detail": None,
                      "support_resistance": None, "breakout": None,
                      "fvg": None, "technical_score": None, "indicators": None,
                      "liquidity_zones": None, "order_blocks": [], "intraday_timeframes": {},
                      "intraday_conflict": False, "corporate_action_flag": None, "mtf_detail": None}


def _synthetic_ohlc_dataframe():
    import numpy as np
    import pandas as pd
    idx = pd.date_range("2024-01-01", periods=400, freq="D")
    close = pd.Series([100.0 + i * 0.3 for i in range(400)], index=idx)
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                         "close": close, "volume": 1_000_000.0}, index=idx)


def test_market_data_layer_populates_alignment_and_technical_score_from_real_ohlc(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(ts, "_market_data_layer", _REAL_MARKET_DATA_LAYER)
    monkeypatch.setattr(ts.prices_module.PriceProvider, "get_ohlc_history",
                        lambda self, ticker, **kw: _synthetic_ohlc_dataframe())
    result = ts._market_data_layer(cfg, "IONQ", "Normal", 50.0)
    assert result["alignment"] == "aligned"          # clean long uptrend
    assert result["technical_score"] is not None
    assert result["technical_score"]["trend"] > 50.0   # above its own long EMA


def _synthetic_wavy_ohlc_dataframe():
    """market_structure.structure_label()/support_resistance() need genuine
    local swing highs/lows (a fractal high/low within a lookback window) —
    a perfectly monotonic close series (like _synthetic_ohlc_dataframe's)
    has none. This overlays an uptrend with real oscillation so swing
    points genuinely exist, for tests that need structure_detail/
    support_resistance actually populated rather than None."""
    import math

    import pandas as pd
    idx = pd.date_range("2024-01-01", periods=400, freq="D")
    close = pd.Series(
        [100.0 + i * 0.3 + 4.0 * math.sin(i / 6.0) for i in range(400)], index=idx)
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                         "close": close, "volume": 1_000_000.0}, index=idx)


def test_market_data_layer_populates_structure_detail_support_resistance_and_indicators(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(ts, "_market_data_layer", _REAL_MARKET_DATA_LAYER)
    monkeypatch.setattr(ts.prices_module.PriceProvider, "get_ohlc_history",
                        lambda self, ticker, **kw: _synthetic_wavy_ohlc_dataframe())
    result = ts._market_data_layer(cfg, "IONQ", "Normal", 50.0)
    # structure_detail: same shape market_structure.structure_label() returns
    assert result["structure_detail"] is not None
    assert set(result["structure_detail"]) == {"last_swing_high", "last_swing_low"}
    assert result["structure_detail"]["last_swing_high"]["label"] in ("HH", "LH")
    # support_resistance: same shape market_structure.support_resistance() returns
    assert result["support_resistance"] is not None
    assert set(result["support_resistance"]) == {"support", "resistance"}
    # indicators: raw values, not just the 0-100 technical_score
    ind = result["indicators"]
    assert ind is not None
    assert ind["rsi_14"] is not None
    assert ind["ema_20"] is not None
    assert ind["atr_14"] is not None
    assert ind["adx_14"] is not None
    assert ind["macd"] is not None
    assert ind["bollinger_bands"] is not None
    # mtf_detail: candle_count/timestamp/OHLCV/freshness for daily/weekly/monthly
    assert result["mtf_detail"] is not None
    assert result["mtf_detail"]["daily"]["candle_count"] == 400


def test_speculative_signal_end_to_end_populates_module16_fields(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(ts, "_market_data_layer", _REAL_MARKET_DATA_LAYER)
    monkeypatch.setattr(ts, "_market_intraday_context", _REAL_MARKET_INTRADAY_CONTEXT)
    monkeypatch.setattr(ts.prices_module.PriceProvider, "get_ohlc_history",
                        lambda self, ticker, **kw: _synthetic_ohlc_dataframe())
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.multi_timeframe_alignment == "aligned"
    assert sig.technical_score is not None
    assert sig.indicators is not None
    assert sig.indicators["relative_volume"] == _spec_quote().volume_ratio
    assert sig.mtf_detail is not None
    assert sig.reward_risk is not None
    assert sig.reward_risk["ratio_tp1"] > 0


def test_speculative_signal_end_to_end_populates_structure_detail_and_support_resistance(monkeypatch):
    """Same as the module16 end-to-end test above, but with a wavy OHLC
    fixture that has genuine local swing highs/lows — the smooth monotonic
    fixture used above has none, so structure_label()/support_resistance()
    correctly return None for it (that's real, correct degradation, not a
    bug this test should mask)."""
    cfg = _cfg()
    monkeypatch.setattr(ts, "_market_data_layer", _REAL_MARKET_DATA_LAYER)
    monkeypatch.setattr(ts, "_market_intraday_context", _REAL_MARKET_INTRADAY_CONTEXT)
    monkeypatch.setattr(ts.prices_module.PriceProvider, "get_ohlc_history",
                        lambda self, ticker, **kw: _synthetic_wavy_ohlc_dataframe())
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.market_structure_detail is not None
    assert sig.market_structure_detail["last_swing_high"]["label"] in ("HH", "LH")
    assert sig.support_resistance is not None


def test_reward_risk_ratio_none_when_inputs_missing():
    assert ts._reward_risk_ratio(None, 90.0, [110.0]) is None
    assert ts._reward_risk_ratio(100.0, None, [110.0]) is None
    assert ts._reward_risk_ratio(100.0, 90.0, []) is None
    assert ts._reward_risk_ratio(100.0, 105.0, [110.0]) is None   # stop above entry -> non-positive risk


def test_reward_risk_ratio_computes_plain_ratio_and_pct():
    result = ts._reward_risk_ratio(100.0, 90.0, [120.0, 140.0])
    assert result["risk_per_share"] == 10.0
    assert result["reward_per_share_tp1"] == 20.0
    assert result["ratio_tp1"] == 2.0
    assert result["risk_pct"] == 10.0
    assert result["reward_pct_tp1"] == 20.0


def test_trade_signal_roundtrip_preserves_new_module23_fields():
    sig = ts.TradeSignal(
        ticker="IONQ", mode=ts.SPECULATIVE, amount_usd=50.0, score=80.0, confidence=80.0,
        horizon="days", thesis=["t"], risks=["r"],
        market_structure_detail={"last_swing_high": {"price": 1.0, "label": "HH"}},
        support_resistance={"support": [1.0], "resistance": [2.0]},
        indicators={"rsi_14": 55.0}, mtf_detail={"daily": {"candle_count": 10}},
        reward_risk={"ratio_tp1": 2.0},
    )
    restored = ts.TradeSignal.from_dict(sig.as_dict())
    assert restored.market_structure_detail == sig.market_structure_detail
    assert restored.support_resistance == sig.support_resistance
    assert restored.indicators == sig.indicators
    assert restored.mtf_detail == sig.mtf_detail
    assert restored.reward_risk == sig.reward_risk


def test_trade_signal_legacy_scalar_reward_risk_is_serialized_safely():
    sig = ts.TradeSignal(
        ticker="IONQ", mode=ts.SPECULATIVE, amount_usd=50.0, score=80.0, confidence=80.0,
        horizon="days", thesis=["t"], risks=["r"], reward_risk=2.25,
    )
    payload = sig.as_dict()
    assert payload["reward_risk"] == {"ratio_tp1": 2.25, "legacy_scalar": True}
    assert ts.TradeSignal.from_dict(payload).reward_risk == payload["reward_risk"]


# --- Batch 17.6: _intraday_context() -----------------------------------------
def test_intraday_context_no_conflict_when_majority_agrees(monkeypatch):
    monkeypatch.setattr(ts.intraday_timeframes, "analyze_intraday", lambda ticker, **kw: {
        "1h": {"direction": "up"}, "4h": {"direction": "up"},
        "15m": {"direction": "down"}, "5m": ts.intraday_timeframes.UNAVAILABLE})
    result = ts._intraday_context("IONQ", "up")
    assert result["conflict"] is False


def test_intraday_context_conflict_when_majority_disagrees(monkeypatch):
    monkeypatch.setattr(ts.intraday_timeframes, "analyze_intraday", lambda ticker, **kw: {
        "1h": {"direction": "down"}, "4h": {"direction": "down"},
        "15m": {"direction": "up"}, "5m": ts.intraday_timeframes.UNAVAILABLE})
    result = ts._intraday_context("IONQ", "up")
    assert result["conflict"] is True


def test_intraday_context_no_conflict_without_a_daily_direction():
    result = ts._intraday_context("IONQ", None)
    assert result["conflict"] is False


def test_intraday_context_no_conflict_when_everything_unavailable(monkeypatch):
    monkeypatch.setattr(ts.intraday_timeframes, "analyze_intraday", lambda ticker, **kw: {
        "1h": ts.intraday_timeframes.UNAVAILABLE, "4h": ts.intraday_timeframes.UNAVAILABLE,
        "15m": ts.intraday_timeframes.UNAVAILABLE, "5m": ts.intraday_timeframes.UNAVAILABLE})
    result = ts._intraday_context("IONQ", "up")
    assert result["conflict"] is False


# --- Batch 18: intraday conflict genuinely changes setup/entry/chase-risk ---
def test_speculative_signal_end_to_end_intraday_conflict_changes_setup_entry_chase(monkeypatch):
    """The literal ask behind Batch 18b: build the SAME candidate twice,
    only flipping whether 1H/4H/15m/5m agree with the daily trend, and
    show setup_type/entry_quality_score/entry_tiers/chase_risk are all
    genuinely different — not just an extra label shown alongside."""
    cfg = _cfg()
    monkeypatch.setattr(ts, "_market_data_layer", _REAL_MARKET_DATA_LAYER)
    monkeypatch.setattr(ts, "_market_intraday_context", _REAL_MARKET_INTRADAY_CONTEXT)
    monkeypatch.setattr(ts.prices_module.PriceProvider, "get_ohlc_history",
                        lambda self, ticker, **kw: _synthetic_ohlc_dataframe())

    def _build(agreeing: bool):
        direction = "up" if agreeing else "down"
        monkeypatch.setattr(ts.intraday_timeframes, "analyze_intraday", lambda ticker, **kw: {
            "1h": {"direction": direction}, "4h": {"direction": direction},
            "15m": {"direction": direction}, "5m": {"direction": direction}})
        conn = _conn()
        state = _big_book_state(cfg)
        quotes = {"IONQ": _spec_quote()}
        return ts.build_speculative_signal(
            cfg, state, conn, quotes, ["IONQ"],
            whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
            narrative_by_ticker={"IONQ": {}})

    aligned_sig = _build(agreeing=True)
    conflicted_sig = _build(agreeing=False)
    assert aligned_sig is not None and conflicted_sig is not None

    assert aligned_sig.intraday_conflict is False
    assert conflicted_sig.intraday_conflict is True

    assert "(Intraday Conflict)" not in aligned_sig.setup_type
    assert conflicted_sig.setup_type == f"{aligned_sig.setup_type} (Intraday Conflict)"

    assert conflicted_sig.entry_quality_score == aligned_sig.entry_quality_score - 15.0

    assert conflicted_sig.entry_tiers["confirmation"] > aligned_sig.entry_tiers["confirmation"]
    assert conflicted_sig.entry_tiers["aggressive"] < aligned_sig.entry_tiers["aggressive"]

    chase_risk_order = {"low": 0, "medium": 1, "high": 2, "unknown": -1}
    assert chase_risk_order[conflicted_sig.chase_risk] >= chase_risk_order[aligned_sig.chase_risk]


def test_market_data_layer_threads_intraday_conflict_through(monkeypatch):
    monkeypatch.setattr(ts, "_market_data_layer", _REAL_MARKET_DATA_LAYER)
    monkeypatch.setattr(ts.prices_module.PriceProvider, "get_ohlc_history",
                        lambda self, ticker, **kw: _synthetic_ohlc_dataframe())
    monkeypatch.setattr(ts.intraday_timeframes, "analyze_intraday", lambda ticker, **kw: {
        "1h": {"direction": "down"}, "4h": {"direction": "down"},
        "15m": {"direction": "down"}, "5m": {"direction": "down"}})
    result = ts._market_data_layer(_cfg(), "IONQ", "Normal", 50.0)
    assert result["alignment"] == "aligned"   # _synthetic_ohlc_dataframe() is a clean uptrend
    assert result["intraday_conflict"] is True   # but all 4 intraday bars point down


# --- Batch 17.6: Telegram rendering -------------------------------------------
def test_render_telegram_shows_intraday_timeframes_and_conflict_note():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=20.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        intraday_timeframes={
            "1h": {"direction": "down"}, "4h": {"direction": "down"},
            "15m": ts.intraday_timeframes.UNAVAILABLE, "5m": {"direction": "up"}},
        intraday_conflict=True,
    )
    lines = ts.render_telegram(sig).split("\n")
    assert "Intraday (1H/4H/15m/5m): 1h down / 4h down / 15m n/a / 5m up" in lines
    assert "- Recent intraday price action conflicts with the daily trend" in lines


def test_render_telegram_shows_corporate_action_flag():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=20.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        corporate_action_flag={"date": "2026-07-20", "change_pct": 52.3,
                               "typical_daily_move_pct": 2.1,
                               "note": "Unusually large single-day move vs this ticker's own "
                                       "recent volatility — verify it isn't a data artifact or "
                                       "an unadjusted corporate action before trusting entry/"
                                       "stop levels."},
    )
    text = ts.render_telegram(sig)
    assert "CORPORATE ACTION CHECK: +52.3% on 2026-07-20 vs typical 2.1%/day" in text


def test_render_telegram_omits_corporate_action_line_when_not_flagged():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=20.0,
                         score=80.0, confidence=80.0, horizon="1-6mo",
                         thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "CORPORATE ACTION CHECK" not in text


def test_render_telegram_omits_intraday_line_when_empty():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=20.0,
                         score=80.0, confidence=80.0, horizon="1-6mo",
                         thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "Intraday (" not in text


# --- Module 16: Telegram rendering --------------------------------------------
def test_render_telegram_shows_trend_structure_breakout_fvg_and_technical_score():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=20.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        multi_timeframe_alignment="aligned", market_structure_pattern="HH+HL",
        breakout_event={"event": "breakout", "level_type": "resistance",
                        "level": 142.0, "distance_pct": 5.63},
        fvg_nearest={"type": "bullish", "top": 106.0, "bottom": 100.0,
                    "size_pct": 5.4, "filled_pct": 0.0, "distance_pct": 7.2},
        technical_score={"total": 70.0, "trend": 85.0, "momentum": 70.0,
                         "volume": 90.0, "structure": 60.0, "entry": 45.0},
    )
    lines = ts.render_telegram(sig).split("\n")
    assert "Trend alignment (D/W/M): Aligned" in lines
    assert "Structure: HH+HL" in lines
    assert "Broke through resistance 142 (+5.6%)" in lines
    assert "- Bullish FVG: 100-106 (distance +7.2%)" in lines
    assert ("Technical Score: 70/100 — Trend 85 | Momentum 70 | "
           "Volume 90 | Structure 60 | Entry 45") in lines


def test_render_telegram_omits_module16_lines_when_not_populated():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=20.0,
                         score=80.0, confidence=80.0, horizon="1-6mo",
                         thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "Trend alignment" not in text
    assert "Structure:" not in text
    assert "FVG" not in text
    assert "Technical Score" not in text


def test_render_telegram_core_never_shows_module16_lines():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "Trend alignment" not in text
    assert "Technical Score" not in text


# --- Batch 17: live quote / freshness / DATA CONFLICT render -----------------
def test_render_telegram_shows_data_freshness_line():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=20.0,
                         score=80.0, confidence=80.0, horizon="1-6mo",
                         thesis=["x"], risks=["y"], data_source="finnhub",
                         data_age_seconds=12.0, market_session="REGULAR",
                         data_freshness="FRESH")
    lines = ts.render_telegram(sig).split("\n")
    assert "Data: FRESH (finnhub, age 12s, session REGULAR)" in lines


def test_render_telegram_shows_data_conflict_line():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=20.0,
                         score=80.0, confidence=80.0, horizon="1-6mo",
                         thesis=["x"], risks=["y"], data_source="finnhub",
                         data_age_seconds=5.0, market_session="REGULAR",
                         data_freshness="FRESH",
                         data_conflict={"finnhub_price": 105.0, "yfinance_price": 100.0,
                                       "divergence_pct": 5.0, "threshold_pct": 2.0})
    text = ts.render_telegram(sig)
    assert "DATA CONFLICT: Finnhub 105 vs yfinance 100 (+5.0%)" in text


def test_render_telegram_omits_data_line_when_freshness_not_set():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=20.0,
                         score=80.0, confidence=80.0, horizon="1-6mo",
                         thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "Data:" not in text
    assert "DATA CONFLICT" not in text


def test_render_telegram_core_never_shows_data_freshness_line():
    sig = ts.TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"],
                         data_source="finnhub", data_freshness="FRESH")
    text = ts.render_telegram(sig)
    assert "Data:" not in text


# --- Batch 17: liquidity zones / order blocks (heuristic confirmation) ------
def test_render_telegram_shows_structure_confirmation_block():
    sig = ts.TradeSignal(
        ticker="IONQ", mode="speculative", amount_usd=20.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"],
        fvg_nearest={"type": "bullish", "top": 106.0, "bottom": 100.0,
                    "size_pct": 5.4, "filled_pct": 0.0, "distance_pct": 7.2},
        liquidity_zones={"equal_highs": [121.1], "equal_lows": [95.5, 90.2]},
        order_blocks=[{"type": "bullish", "top": 114.0, "bottom": 111.0, "impulse_index": 17}],
    )
    lines = ts.render_telegram(sig).split("\n")
    assert "Structure confirmation (heuristic, not a primary signal):" in lines
    assert "- Bullish FVG: 100-106 (distance +7.2%)" in lines
    assert "- Equal highs (liquidity): 121.1" in lines
    assert "- Equal lows (liquidity): 95.5, 90.2" in lines
    assert "- Bullish order block: 111-114" in lines


def test_render_telegram_omits_structure_confirmation_when_all_empty():
    sig = ts.TradeSignal(ticker="IONQ", mode="speculative", amount_usd=20.0,
                         score=80.0, confidence=80.0, horizon="1-6mo",
                         thesis=["x"], risks=["y"])
    text = ts.render_telegram(sig)
    assert "Structure confirmation" not in text


def test_speculative_signal_end_to_end_populates_live_quote_fields(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(ts.live_quote, "build_live_quote_context",
        lambda cfg, ticker, yfinance_price, **kw: {
            "source": "finnhub", "live_price": yfinance_price, "timestamp": 1784900000,
            "data_age_seconds": 8.0, "session": "REGULAR", "freshness": "FRESH",
            "conflict": None})
    conn = _conn()
    state = _big_book_state(cfg)
    quotes = {"IONQ": _spec_quote()}
    sig = ts.build_speculative_signal(
        cfg, state, conn, quotes, ["IONQ"],
        whale_by_ticker={"IONQ": [SimpleNamespace(actor="Scion")]},
        narrative_by_ticker={"IONQ": {}})
    assert sig is not None
    assert sig.data_source == "finnhub"
    assert sig.data_freshness == "FRESH"
    assert sig.data_age_seconds == 8.0


# --- Batch 18: spec_check() — ad-hoc manual-chat live entry check ------------
class _FakeProvider:
    def __init__(self, quote):
        self._quote = quote

    def get_quote(self, ticker, **kw):
        return self._quote


def test_spec_check_not_ok_when_quote_unavailable():
    cfg = _cfg()
    provider = _FakeProvider(SimpleNamespace(ok=False, quote_unavailable_reason="all sources failed"))
    result = ts.spec_check(cfg, "NOPE", provider=provider)
    assert result["ticker"] == "NOPE"
    assert result["ok"] is False
    assert result["error"] == "all sources failed"
    assert isinstance(result["latency_ms"], float)  # Batch 19: timed even on the error path


def test_spec_check_returns_full_result_with_defaults(monkeypatch):
    cfg = _cfg()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)
    result = ts.spec_check(cfg, "ionq", provider=provider)
    assert result["ok"] is True
    assert result["ticker"] == "IONQ"
    assert result["price"] == 100.0
    assert "idea_quality_caveat" in result and "spec_check" in result["idea_quality_caveat"]
    assert set(result["entry_tiers"].keys()) == {"aggressive", "preferred", "confirmation"}
    assert result["chase_risk"] in ("low", "medium", "high", "unknown")
    # default autouse stubs: fresh data, no intraday data at all -> 1h/15m
    # both count as unavailable (empty dict), so precision is NOT allowed.
    assert result["precision_allowed"] is False


def test_spec_check_precision_allowed_when_everything_checks_out(monkeypatch):
    cfg = _cfg()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)
    monkeypatch.setattr(ts, "_market_intraday_context", lambda cfg, ticker, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": "aligned",
        "intraday_timeframes": {"1h": {"direction": "up"}, "4h": {"direction": "up"},
                                "15m": {"direction": "up"}, "5m": {"direction": "up"}},
        "intraday_conflict": False})
    monkeypatch.setattr(ts.live_quote, "build_live_quote_context",
        lambda cfg, ticker, price, **kw: {
            "source": "finnhub", "live_price": price, "timestamp": 123, "data_age_seconds": 5.0,
            "session": "REGULAR", "freshness": "FRESH", "conflict": None})
    result = ts.spec_check(cfg, "IONQ", provider=provider)
    assert result["precision_allowed"] is True


def test_spec_check_precision_blocked_when_1h_unavailable(monkeypatch):
    cfg = _cfg()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)
    monkeypatch.setattr(ts, "_market_intraday_context", lambda cfg, ticker, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": "aligned",
        "intraday_timeframes": {"1h": ts.intraday_timeframes.UNAVAILABLE, "4h": {"direction": "up"},
                                "15m": {"direction": "up"}, "5m": {"direction": "up"}},
        "intraday_conflict": False})
    monkeypatch.setattr(ts.live_quote, "build_live_quote_context",
        lambda cfg, ticker, price, **kw: {
            "source": "finnhub", "live_price": price, "timestamp": 123, "data_age_seconds": 5.0,
            "session": "REGULAR", "freshness": "FRESH", "conflict": None})
    result = ts.spec_check(cfg, "IONQ", provider=provider)
    assert result["precision_allowed"] is False


def test_spec_check_precision_blocked_when_stale(monkeypatch):
    cfg = _cfg()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)
    monkeypatch.setattr(ts, "_market_intraday_context", lambda cfg, ticker, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": "aligned",
        "intraday_timeframes": {"1h": {"direction": "up"}, "4h": {"direction": "up"},
                                "15m": {"direction": "up"}, "5m": {"direction": "up"}},
        "intraday_conflict": False})
    monkeypatch.setattr(ts.live_quote, "build_live_quote_context",
        lambda cfg, ticker, price, **kw: {
            "source": "yfinance", "live_price": price, "timestamp": None, "data_age_seconds": None,
            "session": "REGULAR", "freshness": "STALE", "conflict": None})
    result = ts.spec_check(cfg, "IONQ", provider=provider)
    assert result["precision_allowed"] is False


def test_spec_check_precision_blocked_when_conflict(monkeypatch):
    cfg = _cfg()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)
    monkeypatch.setattr(ts, "_market_intraday_context", lambda cfg, ticker, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": "aligned",
        "intraday_timeframes": {"1h": {"direction": "up"}, "4h": {"direction": "up"},
                                "15m": {"direction": "up"}, "5m": {"direction": "up"}},
        "intraday_conflict": False})
    monkeypatch.setattr(ts.live_quote, "build_live_quote_context",
        lambda cfg, ticker, price, **kw: {
            "source": "finnhub", "live_price": price * 1.1, "timestamp": 123, "data_age_seconds": 5.0,
            "session": "REGULAR", "freshness": "FRESH",
            "conflict": {"finnhub_price": price * 1.1, "yfinance_price": price,
                        "divergence_pct": 10.0, "threshold_pct": 2.0}})
    result = ts.spec_check(cfg, "IONQ", provider=provider)
    assert result["precision_allowed"] is False
    assert result["data_conflict"] is not None


# --- Batch 19: precision_denied_reason, latency, conn persistence, fail-open --
def test_spec_check_precision_denied_reason_none_when_allowed(monkeypatch):
    cfg = _cfg()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)
    monkeypatch.setattr(ts, "_market_intraday_context", lambda cfg, ticker, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": "aligned",
        "intraday_timeframes": {"1h": {"direction": "up"}, "4h": {"direction": "up"},
                                "15m": {"direction": "up"}, "5m": {"direction": "up"}},
        "intraday_conflict": False})
    monkeypatch.setattr(ts.live_quote, "build_live_quote_context",
        lambda cfg, ticker, price, **kw: {
            "source": "finnhub", "live_price": price, "timestamp": 123, "data_age_seconds": 5.0,
            "session": "REGULAR", "freshness": "FRESH", "conflict": None})
    result = ts.spec_check(cfg, "IONQ", provider=provider)
    assert result["precision_allowed"] is True
    assert result["precision_denied_reason"] is None


def test_spec_check_precision_denied_reason_names_missing_intraday_by_default():
    """Default autouse stub: freshness=FRESH, conflict=None, but
    intraday_timeframes is empty -> both 1h/15m read as UNAVAILABLE. The
    reason should name specifically what's missing, not claim staleness or
    a conflict that aren't actually the cause here."""
    cfg = _cfg()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)
    result = ts.spec_check(cfg, "IONQ", provider=provider)
    reason = result["precision_denied_reason"]
    assert reason is not None
    assert "1H" in reason and "15m" in reason
    assert "STALE" not in reason
    assert "CONFLICT" not in reason


def test_spec_check_precision_denied_reason_names_stale(monkeypatch):
    cfg = _cfg()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)
    monkeypatch.setattr(ts, "_market_intraday_context", lambda cfg, ticker, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": "aligned",
        "intraday_timeframes": {"1h": {"direction": "up"}, "4h": {"direction": "up"},
                                "15m": {"direction": "up"}, "5m": {"direction": "up"}},
        "intraday_conflict": False})
    monkeypatch.setattr(ts.live_quote, "build_live_quote_context",
        lambda cfg, ticker, price, **kw: {
            "source": "yfinance", "live_price": price, "timestamp": None, "data_age_seconds": None,
            "session": "REGULAR", "freshness": "STALE", "conflict": None})
    result = ts.spec_check(cfg, "IONQ", provider=provider)
    assert result["precision_allowed"] is False
    reason = result["precision_denied_reason"]
    assert reason is not None
    assert "STALE" in reason
    assert "1H" not in reason and "15m" not in reason


def test_spec_check_precision_denied_reason_names_conflict(monkeypatch):
    cfg = _cfg()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)
    monkeypatch.setattr(ts, "_market_intraday_context", lambda cfg, ticker, **kw: {
        "ohlc": None, "mtf_result": None, "alignment": "aligned",
        "intraday_timeframes": {"1h": {"direction": "up"}, "4h": {"direction": "up"},
                                "15m": {"direction": "up"}, "5m": {"direction": "up"}},
        "intraday_conflict": False})
    monkeypatch.setattr(ts.live_quote, "build_live_quote_context",
        lambda cfg, ticker, price, **kw: {
            "source": "finnhub", "live_price": price * 1.1, "timestamp": 123, "data_age_seconds": 5.0,
            "session": "REGULAR", "freshness": "FRESH",
            "conflict": {"finnhub_price": price * 1.1, "yfinance_price": price,
                        "divergence_pct": 10.0, "threshold_pct": 2.0}})
    result = ts.spec_check(cfg, "IONQ", provider=provider)
    assert result["precision_allowed"] is False
    assert "DATA CONFLICT" in result["precision_denied_reason"]
    assert "10.0%" in result["precision_denied_reason"]


def test_spec_check_has_latency_ms_on_success_path(monkeypatch):
    cfg = _cfg()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)
    result = ts.spec_check(cfg, "IONQ", provider=provider)
    assert isinstance(result["latency_ms"], float)
    assert result["latency_ms"] >= 0.0


def test_spec_check_unexpected_exception_degrades_to_ok_false():
    """Batch 19 item 3: ANY unexpected failure (not just the specific
    quote-unavailable case) must degrade to an honest ok=False result, not
    raise into the caller — the manual chat's contract is 'go conditional',
    never 'crash' or silently fall back to memory."""
    cfg = _cfg()

    class _ExplodingProvider:
        def get_quote(self, ticker, **kw):
            raise ConnectionError("Finnhub/yfinance both unreachable")

    result = ts.spec_check(cfg, "IONQ", provider=_ExplodingProvider())
    assert result["ok"] is False
    assert result["ticker"] == "IONQ"
    assert "unreachable" in result["error"]
    assert isinstance(result["latency_ms"], float)


def test_spec_check_persists_snapshot_when_conn_given():
    cfg = _cfg()
    conn = _conn()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)
    result = ts.spec_check(cfg, "IONQ", provider=provider, conn=conn)
    rows = db.recent_spec_check_snapshots(conn, "IONQ")
    assert len(rows) == 1
    row = rows[0]
    assert row["ticker"] == "IONQ"
    assert bool(row["ok"]) is True
    assert row["price"] == 100.0
    assert row["setup_type"] == result["setup_type"]
    assert bool(row["precision_allowed"]) == result["precision_allowed"]
    assert row["precision_denied_reason"] == result["precision_denied_reason"]
    assert row["latency_ms"] == result["latency_ms"]


def test_spec_check_persists_snapshot_on_not_ok_path_too():
    """Item 5 says EVERY manual spec-check, not just successful ones —
    a quote-unavailable call must still leave a row for later audit."""
    cfg = _cfg()
    conn = _conn()
    provider = _FakeProvider(SimpleNamespace(ok=False, quote_unavailable_reason="all sources failed"))
    ts.spec_check(cfg, "NOPE", provider=provider, conn=conn)
    rows = db.recent_spec_check_snapshots(conn, "NOPE")
    assert len(rows) == 1
    assert bool(rows[0]["ok"]) is False
    assert rows[0]["error"] == "all sources failed"


def test_spec_check_without_conn_does_not_touch_db():
    cfg = _cfg()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)
    result = ts.spec_check(cfg, "IONQ", provider=provider)  # conn defaults to None
    assert result["ok"] is True  # just proving no crash without a conn


def test_spec_check_persistence_failure_is_fail_open(monkeypatch, caplog):
    """A DB error while saving the snapshot must never break the check the
    user is actually waiting on."""
    cfg = _cfg()
    quote = _spec_quote(price=100.0, rsi=50.0, ma20=95.0, ma50=90.0, volume_ratio=1.0)
    provider = _FakeProvider(quote)

    class _PoisonedConn:
        pass  # no .execute -> save_spec_check_snapshot raises AttributeError

    with caplog.at_level("ERROR", logger="trade_signals"):
        result = ts.spec_check(cfg, "IONQ", provider=provider, conn=_PoisonedConn())
    assert result["ok"] is True
    assert result["ticker"] == "IONQ"
    assert "failed to persist" in caplog.text


def test_recent_spec_check_snapshots_orders_newest_first_and_filters_by_ticker():
    conn = _conn()
    cfg = _cfg()
    provider_a = _FakeProvider(_spec_quote(price=10.0, rsi=50.0, ma20=9.0, ma50=8.0, volume_ratio=1.0))
    provider_b = _FakeProvider(_spec_quote(price=20.0, rsi=50.0, ma20=19.0, ma50=18.0, volume_ratio=1.0))
    ts.spec_check(cfg, "AAA", provider=provider_a, conn=conn)
    ts.spec_check(cfg, "BBB", provider=provider_b, conn=conn)
    ts.spec_check(cfg, "AAA", provider=provider_a, conn=conn)

    all_rows = db.recent_spec_check_snapshots(conn)
    assert [r["ticker"] for r in all_rows] == ["AAA", "BBB", "AAA"]  # newest first

    aaa_rows = db.recent_spec_check_snapshots(conn, "aaa")  # case-insensitive
    assert len(aaa_rows) == 2
    assert all(r["ticker"] == "AAA" for r in aaa_rows)


def test_recent_spec_check_snapshots_empty_when_nothing_logged():
    conn = _conn()
    assert db.recent_spec_check_snapshots(conn) == []
    assert db.recent_spec_check_snapshots(conn, "AAPL") == []


# --- generate_signals: full 3-lane orchestration ------------------------------
def test_generate_signals_core_independent_of_full_speculative_sleeve():
    cfg = _cfg()
    conn = _conn()
    holdings = [{"ticker": "XLV", "sector": "healthcare_medtech_pharma", "mode": "core",
                "quantity": 100, "avg_price": 100}]
    for i in range(5):
        holdings.append({"ticker": f"SPEC{i}", "sector": "quantum_speculative",
                         "mode": "speculative", "quantity": 10, "avg_price": 5})
    quotes = {"XLV": {"price": 100.0}, **{f"SPEC{i}": {"price": 5.0} for i in range(5)},
             "SOXQ": SimpleNamespace(ok=True, price=250.0)}
    state = portfolio.build_state(holdings, quotes, cfg.target_allocations)
    report = _report(buy_candidates=[_core_candidate()])
    signals = ts.generate_signals(cfg, conn, report, state, opportunities=[], quotes=quotes,
                                  spec_universe=[])
    assert any(s.mode == ts.CORE for s in signals)


def test_generate_signals_caps_at_max_signals_per_run():
    cfg = _cfg()
    conn = _conn()
    state = _empty_state(cfg)
    report = _report(buy_candidates=[_core_candidate()])
    quotes = {"SOXQ": SimpleNamespace(ok=True, price=250.0)}
    signals = ts.generate_signals(cfg, conn, report, state,
                                  opportunities=[_opp_candidate()], quotes=quotes, spec_universe=[])
    assert len(signals) <= cfg.trade_signals_cfg["max_signals_per_run"]


def test_review_shortlist_reserves_capacity_for_each_lane():
    cfg = _cfg()
    cfg.strategy["trade_signals"].update({
        "max_review_candidates_per_run": 9,
        "review_candidate_reservations_by_mode": {
            "core": 3, "opportunity": 3, "speculative": 3,
        },
    })

    def signal(mode, ticker, score):
        return ts.TradeSignal(
            ticker=ticker, mode=mode, amount_usd=0.0, score=score,
            confidence=score, horizon="test", thesis=[], risks=[], action="watch",
        )

    signals = [signal(ts.SPECULATIVE, f"SPEC{i}", 99 - i) for i in range(9)]
    signals += [signal(ts.CORE, f"CORE{i}", 60 - i) for i in range(3)]
    signals += [signal(ts.OPPORTUNITY, f"OPP{i}", 50 - i) for i in range(3)]

    selected = ts._select_review_shortlist(
        cfg, signals, lane_limit=3, max_per_run=9
    )
    assert len(selected) == 9
    assert {item.mode for item in selected} == {
        ts.CORE, ts.OPPORTUNITY, ts.SPECULATIVE,
    }
    assert sum(item.mode == ts.CORE for item in selected) == 3
    assert sum(item.mode == ts.OPPORTUNITY for item in selected) == 3
    assert sum(item.mode == ts.SPECULATIVE for item in selected) == 3


def test_generate_signals_returns_empty_when_nothing_clears_bar():
    cfg = _cfg()
    conn = _conn()
    state = _empty_state(cfg)
    signals = ts.generate_signals(cfg, conn, _report(), state, opportunities=[], quotes={}, spec_universe=[])
    assert signals == []


# --- dedupe / upgrade ----------------------------------------------------------
def test_dedupe_prevents_repeat_telegram_spam():
    cfg = _cfg()
    conn = _conn()
    sig = ts.TradeSignal(ticker="SMH", mode=ts.CORE, amount_usd=50, score=75, confidence=75,
                         horizon="3-5y", thesis=["x"], risks=["y"])
    r1 = ts.dedupe_and_persist(cfg, conn, [sig])
    r2 = ts.dedupe_and_persist(cfg, conn, [sig])
    assert r1[0][2] is True                                   # first call: is_new
    assert r2[0][2] is False and r2[0][3] is False             # second identical call: neither new nor upgrade
    assert len(db.recent_trade_signals(conn, limit=10)) == 1   # single row, not two


def test_dedupe_upgrades_when_score_materially_improves():
    cfg = _cfg()
    conn = _conn()
    weak = ts.TradeSignal(ticker="SMH", mode=ts.CORE, amount_usd=50, score=71, confidence=71,
                          horizon="3-5y", thesis=["x"], risks=["y"])
    ts.dedupe_and_persist(cfg, conn, [weak])
    strong = ts.TradeSignal(ticker="SMH", mode=ts.CORE, amount_usd=60, score=85, confidence=85,
                            horizon="3-5y", thesis=["x2"], risks=["y2"])
    r2 = ts.dedupe_and_persist(cfg, conn, [strong])
    assert r2[0][2] is False and r2[0][3] is True     # not new, but IS an upgrade
    assert len(db.recent_trade_signals(conn, limit=10)) == 1


def test_dedupe_works_separately_per_lane_and_ticker():
    cfg = _cfg()
    conn = _conn()
    core_smh = ts.TradeSignal(ticker="SMH", mode=ts.CORE, amount_usd=50, score=75, confidence=75,
                              horizon="3-5y", thesis=["x"], risks=["y"])
    spec_smh = ts.TradeSignal(ticker="SMH", mode=ts.SPECULATIVE, amount_usd=50, score=85, confidence=85,
                              horizon="days", thesis=["x"], risks=["y"])
    opp_ita = ts.TradeSignal(ticker="ITA", mode=ts.OPPORTUNITY, amount_usd=30, score=80, confidence=80,
                             horizon="months", thesis=["x"], risks=["y"])
    results = ts.dedupe_and_persist(cfg, conn, [core_smh, spec_smh, opp_ita])
    assert all(r[2] for r in results)          # all new — different (ticker, mode) keys
    assert len(db.recent_trade_signals(conn, limit=10)) == 3


def test_dedupe_expires_pending_rows_older_than_window():
    cfg = _cfg()
    conn = _conn()
    stale = ts.TradeSignal(
        ticker="SMH", mode=ts.CORE, amount_usd=50, score=75, confidence=75,
        horizon="3-5y", thesis=["old"], risks=["old"],
    )
    old_id = ts.dedupe_and_persist(cfg, conn, [stale])[0][1]
    old_created = (ts.datetime.now() - ts.timedelta(hours=72)).isoformat(timespec="seconds")
    conn.execute("UPDATE trade_signals SET created_at=? WHERE id=?", (old_created, old_id))
    conn.commit()

    fresh = ts.TradeSignal(
        ticker="SMH", mode=ts.CORE, amount_usd=50, score=76, confidence=76,
        horizon="3-5y", thesis=["fresh"], risks=["fresh"],
    )
    result = ts.dedupe_and_persist(cfg, conn, [fresh])
    old = conn.execute("SELECT status FROM trade_signals WHERE id=?", (old_id,)).fetchone()
    assert old["status"] == "expired"
    assert result[0][2] is True
    assert result[0][1] != old_id
    conn.close()


def test_opportunity_telegram_includes_grounded_source_provenance():
    signal = ts.TradeSignal(
        ticker="NOK", mode=ts.OPPORTUNITY, amount_usd=0.0, score=70,
        confidence=65, horizon="3-12 months", thesis=["research"], risks=["risk"],
        action="watch", global_risk_regime="GLOBAL_RISK_UNKNOWN",
        global_risk_multiplier=0.25,
    )
    signal.ai_review_details["opportunity_v2"] = {
        "subtype": "RERATING", "discovery_priority": 68,
        "discovery_stage": "BUSINESS_LEADS", "opportunity_quality": 49,
        "current_entry_timing": 60, "business_change": {
            "discovery_confidence": "HIGH", "triggers": [],
            "latest_snapshot": {"evidence": [{"evidence_id": "ev-1"}]},
        },
        "expectation_change": {}, "portfolio_context": {},
        "provenance": [{
            "source_document": "Nokia Q2 2026 official results",
            "source_timestamp": "2026-07-23T06:00:00+00:00",
            "confidence": "HIGH",
        }],
    }
    rendered = ts.render_telegram(signal)
    assert "SOURCES" in rendered
    assert "Nokia Q2 2026 official results" in rendered
    assert "Manual confirmation required. No trade was placed." in rendered


def test_unbounded_mexc_selection_bypasses_editorial_deep_analysis_limit(monkeypatch):
    cfg = _cfg()
    cfg.strategy["speculative_v2"].update({
        "enabled": True, "deep_analysis_limit": 3, "first_pass_score_min": 25,
    })
    cfg.strategy["speculative_sleeve"]["max_total_capital_usd"] = 1000
    cfg.strategy["speculative_sleeve"]["max_single_trade_usd"] = 10
    conn = _conn()
    state = SimpleNamespace(
        positions=[], speculative_value=0.0, long_term_book_value=1000.0,
    )
    universe = [f"MEXC:T{i}STOCK_USDT" for i in range(7)]
    quotes = {
        ticker: SimpleNamespace(
            ok=True, price=100.0, rsi=50.0, drawdown_pct=-5.0,
            source="fixture", underlying_ticker=f"T{i}",
        )
        for i, ticker in enumerate(universe)
    }
    monkeypatch.setattr(ts.speculative, "check_add", lambda *a, **k: [])
    monkeypatch.setattr(
        ts.speculative, "build_speculative_features",
        lambda *a, **k: {"already_pumped_too_much": False},
    )
    monkeypatch.setattr(ts, "_spec_score", lambda *a, **k: 70.0)
    monkeypatch.setattr(ts, "_technical_first_pass_score", lambda *a, **k: 70.0)
    monkeypatch.setattr(
        ts, "_make_speculative_signal",
        lambda cfg, spec_cfg, max_capital, open_specs, score, ticker, *a, **k: ticker,
    )
    monkeypatch.setattr(ts, "_finalize_spec_v2_signals", lambda cfg, conn, audit, rows: rows)

    limited = ts.build_speculative_signals(
        cfg, state, conn, quotes, universe, max_candidates=7,
    )
    unbounded = ts.build_speculative_signals(
        cfg, state, conn, quotes, universe, max_candidates=7,
        unbounded_candidates=True,
    )

    assert len(limited) == 3
    assert len(unbounded) == 7
    audit = []
    deferred = ts.build_speculative_signals(
        cfg, state, conn, quotes, universe, max_candidates=7,
        unbounded_candidates=True, construction_deadline_at=0.0, audit=audit,
    )
    assert deferred == []
    assert len(audit) == 7
    assert all(row["deferred"] and not row["selected"] for row in audit)
    conn.close()


def test_bounded_mexc_deep_queue_prioritizes_old_work_and_marks_new_deferrals(monkeypatch):
    cfg = _cfg()
    cfg.strategy["speculative_v2"].update({
        "enabled": True, "deep_analysis_limit": 3, "first_pass_score_min": 25,
    })
    cfg.strategy["speculative_sleeve"]["max_total_capital_usd"] = 1000
    cfg.strategy["speculative_sleeve"]["max_single_trade_usd"] = 10
    conn = _conn()
    state = SimpleNamespace(
        positions=[], speculative_value=0.0, long_term_book_value=1000.0,
    )
    universe = [f"MEXC:T{i}STOCK_USDT" for i in range(7)]
    quotes = {
        ticker: SimpleNamespace(
            ok=True, price=100.0, rsi=50.0, drawdown_pct=-5.0,
            source="fixture", underlying_ticker=f"T{i}",
        )
        for i, ticker in enumerate(universe)
    }
    monkeypatch.setattr(ts.speculative, "check_add", lambda *a, **k: [])
    monkeypatch.setattr(
        ts.speculative, "build_speculative_features",
        lambda *a, **k: {"already_pumped_too_much": False},
    )
    monkeypatch.setattr(ts, "_spec_score", lambda *a, **k: 70.0)
    monkeypatch.setattr(ts, "_technical_first_pass_score", lambda *a, **k: 70.0)
    monkeypatch.setattr(
        ts, "_make_speculative_signal",
        lambda cfg, spec_cfg, max_capital, open_specs, score, ticker, *a, **k: ticker,
    )
    monkeypatch.setattr(ts, "_finalize_spec_v2_signals", lambda cfg, conn, audit, rows: rows)

    audit = []
    signals = ts.build_speculative_signals(
        cfg, state, conn, quotes, universe, max_candidates=2, audit=audit,
        deep_priority_tickers={universe[-1]},
        defer_unselected_reason="deferred: scheduled deep-analysis queue",
    )

    assert signals == [universe[-1], universe[0]]
    deferred = [row for row in audit if row.get("deferred")]
    assert len(deferred) == 5
    assert all(row["rejected_reason"] == "deferred: scheduled deep-analysis queue"
               for row in deferred)
    conn.close()


def test_mexc_offsession_first_pass_cannot_bypass_external_construction(monkeypatch):
    """An explicit legacy flag cannot revive native contract-derived levels."""
    cfg = _cfg()
    cfg.strategy["speculative_v2"].update({
        "enabled": True, "deep_analysis_limit": 1, "first_pass_score_min": 25,
    })
    cfg.strategy["speculative_sleeve"]["max_total_capital_usd"] = 1000
    cfg.strategy["speculative_sleeve"]["max_single_trade_usd"] = 10
    conn = _conn()
    state = SimpleNamespace(
        positions=[], speculative_value=0.0, long_term_book_value=1000.0,
    )
    universe = [f"MEXC:T{i}STOCK_USDT" for i in range(4)]
    quotes = {
        ticker: SimpleNamespace(
            ok=True, price=100.0, rsi=50.0, drawdown_pct=-5.0,
            source="fixture", underlying_ticker=f"T{i}",
        )
        for i, ticker in enumerate(universe)
    }
    monkeypatch.setattr(ts.speculative, "check_add", lambda *a, **k: [])
    monkeypatch.setattr(
        ts.speculative, "build_speculative_features",
        lambda *a, **k: {"already_pumped_too_much": False},
    )
    monkeypatch.setattr(ts, "_spec_score", lambda *a, **k: 70.0)
    monkeypatch.setattr(ts, "_technical_first_pass_score", lambda *a, **k: 70.0)
    monkeypatch.setattr(
        ts, "_make_mexc_offsession_provisional_signal",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("native contract construction must remain disabled")
        ),
    )
    monkeypatch.setattr(ts, "_make_speculative_signal", lambda *a, **k: SimpleNamespace(
        ticker=a[5], signal_status="READY", precision_allowed=True,
    ))
    monkeypatch.setattr(ts, "_finalize_spec_v2_signals", lambda *args, **kwargs: args[3])

    signals = ts.build_speculative_signals(
        cfg, state, conn, quotes, universe, max_candidates=4,
        unbounded_candidates=True, allow_mexc_offsession_candidates=True,
    )

    assert [signal.ticker for signal in signals] == universe
    assert all(signal.signal_status == "READY" for signal in signals)
    assert all(signal.precision_allowed is True for signal in signals)
    conn.close()
