"""ai_capex_cluster aggregate weight vs ceiling (ТЗ §4, §7.1, §10)."""
from services.portfolio import SectorWeight
from services import risk_manager

CLUSTER = [
    "energy_nuclear_grid_datacenters", "defense_aerospace", "ai_semiconductors",
    "cybersecurity", "critical_minerals_copper_uranium", "spacex_space_frontier",
]
CFG = {"ai_capex_cluster": CLUSTER, "max_combined_weight": 58,
       "action_if_exceeded": "trim into underweight non-cluster sector"}


def _sw(sector, actual):
    return SectorWeight(sector=sector, target_pct=0, actual_pct=actual,
                        market_value=actual, delta=actual, status="x")


def test_cluster_exceeded():
    weights = [
        _sw("energy_nuclear_grid_datacenters", 30),
        _sw("defense_aerospace", 20),
        _sw("ai_semiconductors", 10),
        _sw("healthcare_medtech_pharma", 40),  # non-cluster, ignored
    ]
    res = risk_manager.correlation_guardrail(weights, CFG)
    assert res.combined_weight == 60
    assert res.exceeded is True
    assert res.over_by == 2
    assert "trim" in res.suggestion


def test_cluster_within_limit():
    weights = [
        _sw("energy_nuclear_grid_datacenters", 20),
        _sw("defense_aerospace", 10),
        _sw("healthcare_medtech_pharma", 70),
    ]
    res = risk_manager.correlation_guardrail(weights, CFG)
    assert res.combined_weight == 30
    assert res.exceeded is False
    assert res.over_by == -28


def test_non_cluster_sectors_do_not_count():
    weights = [_sw("healthcare_medtech_pharma", 90), _sw("financials_banks", 10)]
    res = risk_manager.correlation_guardrail(weights, CFG)
    assert res.combined_weight == 0
    assert res.exceeded is False
