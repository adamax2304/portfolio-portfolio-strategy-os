"""Deterministic risk plans must work without an agent or a broker."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.config import Config
from services import db, speculative_risk, tokenized_assets, trade_signals
from services.prices import Quote
from services.tokenized_assets import TokenizedMarketData


def _cfg(tmp_path):
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy["mode_lifecycle"]["swing"]["status"] = "ACTIVE"
    cfg.strategy["speculative_risk_monitor"]["enabled"] = True
    cfg.db_path = str(tmp_path / "risk.db")
    return cfg


def _conn(cfg):
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    return conn


class _Provider:
    def __init__(self, quote):
        self.quote = quote

    def get_quotes(self, tickers, use_cache=True):
        return {ticker: self.quote for ticker in tickers}


# --- exit_plan_summary (v2.0 Exit Management) -------------------------------
def test_exit_plan_summary_surfaces_tp1_trail_tp2_and_time_stop():
    profile = {"stop_loss_pct": -10.0, "tp1_pct": 20.0, "tp2_pct": 40.0,
              "trailing_stop_pct": -5.0, "max_holding_hours": 168}
    levels = speculative_risk.levels(10.0, profile)
    summary = speculative_risk.exit_plan_summary(profile, levels)
    assert "TP1 12" in summary
    assert "trail stop 5%" in summary
    assert "TP2 14" in summary
    assert "time-stop 7d" in summary


def test_manual_non_tokenized_spec_plan_uses_bounded_fallback(tmp_path):
    cfg = _cfg(tmp_path)

    profile = speculative_risk.profile_for(cfg, "IONQ", "quantum_speculative", beta=2.0)

    assert profile["stop_loss_pct"] == -7.0
    assert profile["tp1_pct"] == 10.0
    assert profile["tp2_pct"] == 16.0


def test_swing_profile_uses_style_specific_twenty_day_time_stop(tmp_path):
    cfg = _cfg(tmp_path)
    profile = speculative_risk.profile_for(
        cfg, "MU", "ai_semiconductors", style="SWING"
    )
    assert profile["max_holding_hours"] == 20 * 24


def _xaut_quote(price):
    return Quote(ticker="XAUT", ok=True, source="test", is_realtime=True,
                 data_age_minutes=0.0, price=price)


def test_speculative_buy_creates_tokenized_risk_plan_and_tp1_trails(tmp_path):
    cfg = _cfg(tmp_path)
    conn = _conn(cfg)
    try:
        db.record_buy(conn, "XAUT", 100.0, 0.2, sector="tokenized_commodities",
                      mode="speculative")
        plan = speculative_risk.sync_after_buy(cfg, conn, "XAUT")
        assert plan is not None
        assert plan["initial_stop_price"] == 96.0
        assert plan["tp1_price"] == 106.0
        assert plan["tp2_price"] == 110.0

        result = speculative_risk.run_monitor(
            cfg, conn, _Provider(_xaut_quote(107.0)), send=False,
            now=datetime.now(),
        )
        assert [item["event_type"] for item in result["alerts"]] == ["TP1_HIT"]
        trailed = db.get_speculative_risk_plan(conn, "XAUT")
        assert trailed["tp1_reached"] == 1
        assert trailed["active_stop_price"] == pytest.approx(103.79)
    finally:
        conn.close()


def test_recorded_buy_reuses_fresh_validated_signal_plan(tmp_path):
    cfg = _cfg(tmp_path)
    conn = _conn(cfg)
    try:
        signal = trade_signals.TradeSignal(
            ticker="IONQ", mode="speculative", amount_usd=10.0,
            score=72.0, confidence=72.0, horizon="2-7 days", thesis=["x"], risks=["y"],
            entry_price=100.0, stop_price=96.0, target_prices=[108.0, 112.0],
            ai_review_details={"trade_construction": {
                "direct_entry_valid": True,
                "stop_price": 96.0, "tp1_price": 108.0, "tp2_price": 112.0,
                "stop_basis": "support 97", "source": "structure_atr",
            }},
        )
        db.save_trade_signal(conn, signal.as_dict())
        db.record_buy(conn, "IONQ", 100.0, 0.2, sector="quantum_speculative", mode="speculative")

        plan = speculative_risk.sync_after_buy(cfg, conn, "IONQ")

        assert plan is not None
        assert plan["initial_stop_price"] == 96.0
        assert plan["tp1_price"] == 108.0
        assert plan["tp2_price"] == 112.0
    finally:
        conn.close()


def test_stop_never_widens_after_adding_to_a_speculative_position(tmp_path):
    cfg = _cfg(tmp_path)
    conn = _conn(cfg)
    try:
        db.record_buy(conn, "XAUT", 100.0, 0.2, sector="tokenized_commodities",
                      mode="speculative")
        speculative_risk.sync_after_buy(cfg, conn, "XAUT")
        speculative_risk.run_monitor(cfg, conn, _Provider(_xaut_quote(107.0)), send=False)
        before = db.get_speculative_risk_plan(conn, "XAUT")["active_stop_price"]

        db.record_buy(conn, "XAUT", 50.0, 0.2, sector="tokenized_commodities",
                      mode="speculative")
        after = speculative_risk.sync_after_buy(cfg, conn, "XAUT")
        assert after["active_stop_price"] >= before
    finally:
        conn.close()


def test_full_manual_sell_closes_the_risk_plan(tmp_path):
    cfg = _cfg(tmp_path)
    conn = _conn(cfg)
    try:
        db.record_buy(conn, "XAUT", 100.0, 0.2, sector="tokenized_commodities",
                      mode="speculative")
        speculative_risk.sync_after_buy(cfg, conn, "XAUT")
        ok, _ = db.record_sell(conn, "XAUT", 101.0, 0.2)
        assert ok is True
        assert db.get_speculative_risk_plan(conn, "XAUT")["status"] == "closed"
    finally:
        conn.close()


def test_oil_stays_blocked_until_a_concrete_asset_is_verified(tmp_path):
    cfg = _cfg(tmp_path)
    assert tokenized_assets.manual_trade_error(cfg, "OIL")
    assert tokenized_assets.manual_trade_error(cfg, "XAUT") is None


def test_manual_wti_reference_gets_a_risk_plan_and_accepts_a_fresh_intraday_review_quote(tmp_path):
    cfg = _cfg(tmp_path)
    conn = _conn(cfg)
    try:
        db.record_buy(conn, "CL=F", 100.0, 0.5, sector="crude_oil_speculative",
                      mode="speculative")
        plan = speculative_risk.sync_after_buy(cfg, conn, "CL=F")
        assert plan is not None
        assert plan["asset_type"] == "market_reference"
        quote = {"price": 89.0, "as_of": datetime.now().isoformat(timespec="seconds"),
                 "is_realtime": False}
        outcome = speculative_risk.evaluate_plan(cfg, dict(plan), quote, now=datetime.now())
        assert outcome["reason"] is None
        assert outcome["event_type"] == "STOP_HIT"
    finally:
        conn.close()


def test_mexc_stock_future_gets_the_same_mandatory_manual_stop_plan(tmp_path):
    cfg = _cfg(tmp_path)
    conn = _conn(cfg)
    try:
        ticker = "MEXC:IONQSTOCK_USDT"
        db.record_buy(conn, ticker, 100.0, 0.2, sector="mexc_stock_futures",
                      mode="speculative")
        plan = speculative_risk.sync_after_buy(cfg, conn, ticker)
        assert plan is not None
        assert plan["asset_type"] == "mexc_stock_future"
        quote = Quote(ticker=ticker, ok=True, source="test", is_realtime=True,
                      data_age_minutes=0.0, price=84.0)
        outcome = speculative_risk.evaluate_plan(cfg, dict(plan), quote, now=datetime.now())
        assert outcome["event_type"] == "STOP_HIT"
    finally:
        conn.close()


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _CoinGeckoSession:
    def get(self, url, params=None, timeout=None):
        if url.endswith("simple/price"):
            return _Response({"tether-gold": {"usd": 100.0, "last_updated_at": int(datetime.now(timezone.utc).timestamp())}})
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        prices = [((start + timedelta(days=index)).timestamp() * 1000, 80 + index * 0.1)
                  for index in range(250)]
        return _Response({"prices": prices})


def test_xaut_public_adapter_builds_a_fresh_reference_quote(tmp_path):
    cfg = _cfg(tmp_path)
    provider = TokenizedMarketData(cfg, session=_CoinGeckoSession(), cache_dir=tmp_path)
    quote = provider.get_quote("XAUT", use_cache=False)
    assert quote.ok is True
    assert quote.price == 100.0
    assert quote.is_realtime is True
    assert quote.source == "coingecko"


# --- Risk Officer (v3.0) — correlation/sector concentration -----------------
def _open_position(ticker, sector, market_value):
    return SimpleNamespace(ticker=ticker, sector=sector, market_value=market_value)


def test_risk_officer_approves_when_no_open_positions():
    cfg = Config(load_env=False)
    result = speculative_risk.risk_officer_review([], "ai_semiconductors", 10.0, cfg)
    assert result["verdict"] == "approve"
    assert result["size_multiplier"] == 1.0
    assert result["reason"] is None


def test_risk_officer_approves_first_trade_in_sector_regardless_of_projected_pct():
    """A brand-new sector position is trivially '100% of the sector' against
    an empty-in-that-sector sleeve — that must never trigger a reduction on
    its own; concentration only means something once there's an EXISTING
    same-sector position to pile onto. Single-trade sizing is already
    speculative.check_add()'s job, not this check's."""
    cfg = Config(load_env=False)
    open_specs = [_open_position("XLV", "healthcare_medtech_pharma", 500.0)]
    result = speculative_risk.risk_officer_review(open_specs, "ai_semiconductors", 50.0, cfg)
    assert result["verdict"] == "approve"
    assert result["size_multiplier"] == 1.0


def test_risk_officer_ignores_positions_in_a_different_sector():
    cfg = Config(load_env=False)
    open_specs = [_open_position("XLV", "healthcare_medtech_pharma", 500.0),
                 _open_position("URA", "critical_minerals_uranium", 500.0)]
    result = speculative_risk.risk_officer_review(open_specs, "ai_semiconductors", 50.0, cfg)
    assert result["verdict"] == "approve"


def test_risk_officer_reduces_when_open_position_count_at_sector_limit():
    cfg = Config(load_env=False)
    # A large unrelated-sector position dilutes the sleeve total so only the
    # COUNT threshold trips here, not the pct one too (isolates the two
    # conditions — see the "severe" test below for both-at-once).
    open_specs = [_open_position("NVDA", "ai_semiconductors", 10.0),
                 _open_position("TSM", "ai_semiconductors", 10.0),
                 _open_position("URA", "critical_minerals_uranium", 200.0)]
    result = speculative_risk.risk_officer_review(open_specs, "ai_semiconductors", 10.0, cfg)
    assert result["verdict"] == "reduce"
    assert result["size_multiplier"] == 0.5
    assert "already 2 open in ai_semiconductors" in result["reason"]
    assert result["correlated_tickers"] == ["NVDA", "TSM"]


def test_risk_officer_reduces_when_sector_pct_exceeded_with_one_existing_position():
    cfg = Config(load_env=False)
    open_specs = [_open_position("NVDA", "ai_semiconductors", 100.0)]
    # existing 100 + proposed 100 = 200, vs total sleeve 100+100=200 -> 100% > 50% cap
    result = speculative_risk.risk_officer_review(open_specs, "ai_semiconductors", 100.0, cfg)
    assert result["verdict"] == "reduce"
    assert result["size_multiplier"] == 0.5
    assert "ai_semiconductors would be" in result["reason"]


def test_risk_officer_severe_reduction_when_both_thresholds_breached():
    cfg = Config(load_env=False)
    open_specs = [_open_position("NVDA", "ai_semiconductors", 100.0),
                 _open_position("TSM", "ai_semiconductors", 100.0)]
    result = speculative_risk.risk_officer_review(open_specs, "ai_semiconductors", 100.0, cfg)
    assert result["verdict"] == "reduce"
    assert result["size_multiplier"] == 0.25
    assert "already 2 open" in result["reason"]
    assert "would be" in result["reason"]


def test_risk_officer_approves_when_candidate_has_no_sector():
    cfg = Config(load_env=False)
    open_specs = [_open_position("NVDA", "ai_semiconductors", 100.0),
                 _open_position("TSM", "ai_semiconductors", 100.0)]
    result = speculative_risk.risk_officer_review(open_specs, None, 10.0, cfg)
    assert result["verdict"] == "approve"


def test_risk_officer_reduces_on_unfavorable_market_regime_alone():
    cfg = Config(load_env=False)
    result = speculative_risk.risk_officer_review(
        [], "ai_semiconductors", 10.0, cfg, market_regime="Bear")
    assert result["verdict"] == "reduce"
    assert result["size_multiplier"] == 0.5
    assert "Bear" in result["reason"]


def test_risk_officer_approves_on_favorable_or_unknown_regime():
    cfg = Config(load_env=False)
    bull = speculative_risk.risk_officer_review(
        [], "ai_semiconductors", 10.0, cfg, market_regime="Bull")
    unknown = speculative_risk.risk_officer_review(
        [], "ai_semiconductors", 10.0, cfg, market_regime=None)
    assert bull["verdict"] == "approve"
    assert unknown["verdict"] == "approve"


def test_risk_officer_severe_when_regime_stacks_with_correlation():
    cfg = Config(load_env=False)
    open_specs = [_open_position("NVDA", "ai_semiconductors", 10.0),
                 _open_position("TSM", "ai_semiconductors", 10.0),
                 _open_position("URA", "critical_minerals_uranium", 200.0)]
    result = speculative_risk.risk_officer_review(
        open_specs, "ai_semiconductors", 10.0, cfg, market_regime="High-vol")
    assert result["verdict"] == "reduce"
    assert result["size_multiplier"] == 0.25   # 2 factors triggered: count + regime
    assert "already 2 open" in result["reason"]
    assert "High-vol" in result["reason"]


def test_risk_officer_regime_check_applies_even_without_a_sector():
    """Regime risk is orthogonal to sector concentration — a candidate
    whose sector couldn't be resolved should still get flagged during an
    unfavorable regime, not silently pass through."""
    cfg = Config(load_env=False)
    result = speculative_risk.risk_officer_review(
        [], None, 10.0, cfg, market_regime="Bear")
    assert result["verdict"] == "reduce"


# --- Batch 17.6: intraday_conflict — one more stacking factor ----------------
def test_risk_officer_reduces_on_intraday_conflict_alone():
    cfg = Config(load_env=False)
    result = speculative_risk.risk_officer_review(
        [], "ai_semiconductors", 10.0, cfg, intraday_conflict=True)
    assert result["verdict"] == "reduce"
    assert result["size_multiplier"] == 0.5
    assert "intraday" in result["reason"]


def test_risk_officer_approves_without_intraday_conflict():
    cfg = Config(load_env=False)
    result = speculative_risk.risk_officer_review(
        [], "ai_semiconductors", 10.0, cfg, intraday_conflict=False)
    assert result["verdict"] == "approve"


def test_risk_officer_severe_when_intraday_conflict_stacks_with_regime():
    cfg = Config(load_env=False)
    result = speculative_risk.risk_officer_review(
        [], "ai_semiconductors", 10.0, cfg, market_regime="Bear", intraday_conflict=True)
    assert result["verdict"] == "reduce"
    assert result["size_multiplier"] == 0.25   # 2 factors: regime + intraday
    assert "Bear" in result["reason"]
    assert "intraday" in result["reason"]


def test_risk_officer_respects_custom_thresholds_from_config():
    cfg = Config(load_env=False)
    cfg.strategy["risk_officer"] = {"max_same_sector_open_positions": 1,
                                    "max_same_sector_pct": 90, "reduce_size_multiplier": 0.7,
                                    "severe_reduce_size_multiplier": 0.1}
    open_specs = [_open_position("NVDA", "ai_semiconductors", 10.0),
                 _open_position("URA", "critical_minerals_uranium", 200.0)]
    result = speculative_risk.risk_officer_review(open_specs, "ai_semiconductors", 10.0, cfg)
    assert result["verdict"] == "reduce"   # count limit of 1 already met, pct still under 90
    assert result["size_multiplier"] == 0.7


def test_open_trade_moves_manual_risk_contract_to_breakeven_at_point_eight_r(tmp_path):
    cfg = _cfg(tmp_path)
    now = datetime(2026, 9, 18, 12, 0, tzinfo=timezone.utc)
    plan = {
        "ticker": "TEST",
        "entry_price": 100.0,
        "initial_stop_price": 95.0,
        "active_stop_price": 95.0,
        "highest_price": 100.0,
        "tp1_price": 108.0,
        "tp2_price": 112.0,
        "tp1_reached": 0,
        "trailing_stop_pct": -5.0,
        "max_holding_until": (now + timedelta(days=5)).isoformat(),
    }
    quote = Quote(
        ticker="TEST", ok=True, source="test", is_realtime=True,
        data_age_minutes=0.0, price=104.0,
    )

    result = speculative_risk.evaluate_plan(cfg, plan, quote, now=now)

    assert result["event_type"] == "PROTECT_PROFIT_REVIEW"
    assert result["r_multiple"] == 0.8
    assert result["active_stop_price"] == 100.0
    assert result["update"]["active_stop_price"] == 100.0
