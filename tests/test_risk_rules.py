"""Single-position / sleeve limits (ТЗ §8): core stock cap, spacex cap, quantum=0."""
from services import db, portfolio, risk_manager

RISK = {
    "max_single_core_stock_weight": 7,
    "ticker_max_core_weight_pct": {"UUUU": 1},
    "max_spacex_weight": 5,
    "max_quantum_total_weight": 0,
}
TARGETS = {"ai_semiconductors": 7.5, "broad_index": 5, "spacex_space_frontier": 4}


def _state():
    holdings = [
        {"ticker": "NVDA", "sector": "ai_semiconductors", "mode": "core", "quantity": 80, "avg_price": 100},
        {"ticker": "VOO", "sector": "broad_index", "mode": "core", "quantity": 20, "avg_price": 100},
        {"ticker": "RKLB", "sector": "spacex_space_frontier", "mode": "core", "quantity": 6, "avg_price": 100},
        {"ticker": "IONQ", "sector": "quantum_speculative", "mode": "core", "quantity": 5, "avg_price": 100},
    ]
    quotes = {t: {"price": 100.0} for t in ("NVDA", "VOO", "RKLB", "IONQ")}
    return portfolio.build_state(holdings, quotes, TARGETS)


def test_violations_detected():
    viol = risk_manager.position_limit_violations(_state(), RISK, TARGETS)
    rules = {v.rule for v in viol}
    assert "max_single_core_stock_weight" in rules   # NVDA ~72%
    assert "max_spacex_weight" in rules              # RKLB ~5.4%
    assert "max_quantum_total_weight" in rules       # IONQ in core > 0


def test_broad_index_not_flagged_as_single_name():
    viol = risk_manager.position_limit_violations(_state(), RISK, TARGETS)
    single = [v for v in viol if v.rule == "max_single_core_stock_weight"]
    assert all("VOO" not in (v.detail or "") for v in single)
    assert any("NVDA" in (v.detail or "") for v in single)


def test_clean_portfolio_has_no_violations():
    # XLV is a sector ETF at 50% of a 2-position book — that is sector overweight,
    # NOT a single-STOCK concentration breach. ETFs are exempt from the 7% cap (§8).
    holdings = [
        {"ticker": "XLV", "sector": "healthcare_medtech_pharma", "mode": "core", "quantity": 10, "avg_price": 100},
        {"ticker": "VOO", "sector": "broad_index", "mode": "core", "quantity": 10, "avg_price": 100},
    ]
    quotes = {"XLV": {"price": 100.0}, "VOO": {"price": 100.0}}
    state = portfolio.build_state(holdings, quotes, {"healthcare_medtech_pharma": 20})
    assert risk_manager.position_limit_violations(
        state, RISK, TARGETS, etf_tickers={"XLV", "VOO"}) == []


def test_large_etf_not_flagged_but_large_stock_is():
    holdings = [
        {"ticker": "SMH", "sector": "ai_semiconductors", "mode": "core", "quantity": 60, "avg_price": 100},
        {"ticker": "NVDA", "sector": "ai_semiconductors", "mode": "core", "quantity": 40, "avg_price": 100},
    ]
    quotes = {"SMH": {"price": 100.0}, "NVDA": {"price": 100.0}}   # 60% ETF, 40% stock
    state = portfolio.build_state(holdings, quotes, {"ai_semiconductors": 7.5})
    viol = risk_manager.position_limit_violations(state, RISK, TARGETS, etf_tickers={"SMH"})
    flagged = {v.ticker for v in viol if v.rule == "max_single_core_stock_weight"}
    assert flagged == {"NVDA"}   # ETF exempt, single stock capped


def test_ticker_specific_core_cap_is_stricter_than_generic_stock_cap():
    holdings = [
        {"ticker": "UUUU", "sector": "critical_minerals_copper_uranium", "mode": "core", "quantity": 2, "avg_price": 100},
        {"ticker": "VOO", "sector": "broad_index", "mode": "core", "quantity": 98, "avg_price": 100},
    ]
    quotes = {"UUUU": {"price": 100.0}, "VOO": {"price": 100.0}}
    state = portfolio.build_state(holdings, quotes, {"critical_minerals_copper_uranium": 9})
    violations = risk_manager.position_limit_violations(
        state, RISK, TARGETS, etf_tickers={"VOO"}
    )
    uuuu = next(row for row in violations if row.ticker == "UUUU")
    assert uuuu.rule == "ticker_max_core_weight_pct"
    assert "> 1%" in uuuu.detail


def test_speculative_sleeve_status():
    holdings = [
        {"ticker": "XLV", "sector": "healthcare_medtech_pharma", "mode": "core", "quantity": 100, "avg_price": 100},
        {"ticker": "IONQ", "sector": "quantum_speculative", "mode": "speculative", "quantity": 100, "avg_price": 10},
    ]
    quotes = {"XLV": {"price": 100.0}, "IONQ": {"price": 15.0}}
    state = portfolio.build_state(holdings, quotes, {"healthcare_medtech_pharma": 20})
    strategy = {"speculative_sleeve": {"max_total_weight": 10}}
    status = risk_manager.speculative_sleeve_status(state, strategy)
    # book 10000, spec 1500 -> 15% of book, over the 10% ceiling
    assert status["weight_pct_of_book"] == 15.0
    assert status["exceeded"] is True


def test_macro_kill_switch_falls_back_to_yaml_seed_when_no_db_override():
    conn = db.connect(":memory:")
    db.init_db(conn)
    assert risk_manager.macro_kill_switch_active(conn, {"macro_kill_switch": {"state": "inactive"}}) is False
    assert risk_manager.macro_kill_switch_active(conn, {"macro_kill_switch": {"state": "active"}}) is True
    conn.close()


def test_macro_kill_switch_db_setting_overrides_yaml_without_restart():
    conn = db.connect(":memory:")
    db.init_db(conn)
    strategy = {"macro_kill_switch": {"state": "inactive"}}   # YAML still says inactive
    db.set_setting(conn, risk_manager.MACRO_KILL_SWITCH_SETTING_KEY, "active")
    assert risk_manager.macro_kill_switch_active(conn, strategy) is True   # DB wins
    db.set_setting(conn, risk_manager.MACRO_KILL_SWITCH_SETTING_KEY, "inactive")
    assert risk_manager.macro_kill_switch_active(conn, strategy) is False
    conn.close()
