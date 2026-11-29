"""Digest-level integration checks that don't fit a single-service test file."""
from types import SimpleNamespace

from app.config import Config
from services import core_ig_qs, db, digest, portfolio


def test_valuation_gates_never_fail_for_etf_sector_leads_no_network():
    """Regression for a live bug: a sector lead ETF got a
    forward P/E of 770.8588 from yfinance and landed in do_not_buy. The gate
    for an ETF sector lead must resolve to neutral without ever touching the
    network — proven here by NOT mocking anything and still getting a clean
    result (a real, unmocked network call would either fail in CI or return
    unpredictable live data; this only works because is_etf short-circuits)."""
    cfg = Config(load_env=False)
    state = portfolio.build_state([], {}, cfg.target_allocations)   # everything "missing"
    quotes = {"SOXQ": SimpleNamespace(ok=True, price=50.0)}
    gates = digest._valuation_gates(cfg, state, quotes)
    assert "SOXQ" in gates
    assert gates["SOXQ"].state == "neutral"
    assert gates["SOXQ"].method == "etf_exempt"


def test_cash_balance_flows_into_portfolio_book_value():
    cfg = Config(load_env=False)
    holdings = [{"ticker": "XLV", "sector": "healthcare_medtech_pharma", "mode": "core",
                "quantity": 10, "avg_price": 100}]
    quotes = {"XLV": {"price": 100.0}}
    state = portfolio.build_state(holdings, quotes, cfg.target_allocations, cash_balance=500.0)
    assert state.long_term_book_value == 1500.0   # 1000 stock + 500 cash
    cash_sw = state.sector_map()["cash_gold_reserve"]
    assert cash_sw.market_value == 500.0
    assert cash_sw.status != "missing"


def test_ig_qs_price_scan_uses_current_strategy_universe_not_legacy_watchlist():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "FTNT", 100.0, 1.0, sector="cybersecurity", mode="core")
    core_ig_qs.reconcile_position(cfg, conn, "AVGO", 0.1, 350.0, "active screenshot")

    holdings = core_ig_qs.active_portfolio_holdings(cfg, conn)
    tickers = set(digest.collect_tickers(cfg, holdings))

    assert {row["ticker"] for row in holdings if row["mode"] == "core"} == {"AVGO"}
    assert "AVGO" in tickers and "BWXT" in tickers
    assert not tickers.intersection({"AMKR", "SOXQ", "LLY", "MDT", "FTNT"})
    conn.close()
