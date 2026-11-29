"""Sector weight math + the ТЗ §4 invariant: target_allocations sum to exactly 100."""
from app.config import Config
from services import portfolio


def test_target_allocations_sum_to_100():
    cfg = Config(load_env=False)
    total = sum(cfg.target_allocations.values())
    assert abs(total - 100.0) < 1e-6, f"targets must sum to 100, got {total}"


def _holdings():
    return [
        {"ticker": "XLV", "sector": "healthcare_medtech_pharma", "mode": "core", "quantity": 100, "avg_price": 130},
        {"ticker": "URA", "sector": "energy_nuclear_grid_datacenters", "mode": "core", "quantity": 200, "avg_price": 30},
        {"ticker": "FCX", "sector": "critical_minerals_copper_uranium", "mode": "core", "quantity": 50, "avg_price": 40},
    ]


def _quotes():
    return {
        "XLV": {"price": 150.0},   # mv 15000, +2000
        "URA": {"price": 35.0},    # mv 7000,  +1000
        "FCX": {"price": 45.0},    # mv 2250,  +250
    }


TARGETS = {
    "healthcare_medtech_pharma": 20,
    "energy_nuclear_grid_datacenters": 15,
    "critical_minerals_copper_uranium": 6,
    "water_infrastructure": 3.5,   # no holding -> missing
}


def test_book_value_and_pnl():
    state = portfolio.build_state(_holdings(), _quotes(), TARGETS)
    assert state.long_term_book_value == 24250.0
    assert state.total_cost_core == 21000.0
    assert state.total_pnl_core == 3250.0
    assert round(state.total_pnl_pct_core, 2) == 15.48


def test_sector_weights_sum_to_100_over_held_sectors():
    state = portfolio.build_state(_holdings(), _quotes(), TARGETS)
    held = [sw.actual_pct for sw in state.sector_weights if sw.market_value > 0]
    assert abs(sum(held) - 100.0) < 0.1


def test_over_and_missing_flags():
    state = portfolio.build_state(_holdings(), _quotes(), TARGETS)
    smap = state.sector_map()
    assert smap["healthcare_medtech_pharma"].status == "overweight"      # ~61.9% vs 20
    assert smap["water_infrastructure"].status == "missing"              # target 3.5, held 0
    assert smap["critical_minerals_copper_uranium"].actual_pct > 0


def test_unpriced_positions_are_excluded_from_book():
    holdings = _holdings() + [
        {"ticker": "ZZZZ", "sector": "broad_index", "mode": "core", "quantity": 10, "avg_price": 100}
    ]
    quotes = _quotes()  # no price for ZZZZ
    state = portfolio.build_state(holdings, quotes, TARGETS)
    assert "ZZZZ" in state.unpriced
    assert state.long_term_book_value == 24250.0  # unchanged


def test_speculative_excluded_from_core_book():
    holdings = _holdings() + [
        {"ticker": "IONQ", "sector": "quantum_speculative", "mode": "speculative", "quantity": 100, "avg_price": 10}
    ]
    quotes = {**_quotes(), "IONQ": {"price": 12.0}}
    state = portfolio.build_state(holdings, quotes, TARGETS)
    assert state.long_term_book_value == 24250.0     # spec not in core book
    assert state.speculative_value == 1200.0
