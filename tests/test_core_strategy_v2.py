import pytest

from app.config import Config
from services import core_strategy, db, strategic_universe


def _cfg():
    return Config(load_env=False)


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _semi_candidates(stock_score=9.0):
    return [
        {"ticker": "SOXQ", "sector": "ai_semiconductors", "asset_kind": "etf", "score": 7.0},
        {"ticker": "AMKR", "sector": "ai_semiconductors", "asset_kind": "stock", "score": stock_score},
    ]


def test_v32_allocations_sum_to_100_and_match_final_sector_structure():
    cfg = _cfg()
    assert sum(float(value) for value in cfg.target_allocations.values()) == 100.0
    assert cfg.target_allocations["healthcare_medtech_pharma"] == 18
    assert cfg.target_allocations["defense_aerospace"] == 12
    assert cfg.target_allocations["cybersecurity"] == 10
    assert cfg.target_allocations["energy_nuclear_grid_datacenters"] == 16
    assert cfg.target_allocations["critical_minerals_copper_uranium"] == 7.5
    assert cfg.target_allocations["ai_semiconductors"] == 4
    assert cfg.target_allocations["robotics_physical_automation"] == 4
    assert cfg.target_allocations["financials_banks"] == 0
    assert cfg.target_allocations["broad_index"] == 0
    assert cfg.target_allocations["cash_gold_reserve"] == 6
    assert cfg.target_allocations["ai_productivity_tier_c"] == 10
    assert cfg.target_allocations["technology_users_outside_software"] == 2.5
    assert cfg.correlation_guardrail["max_combined_weight"] == 62


def test_sector_defaults_and_conviction_lists_are_explicit():
    cfg = _cfg()
    policies = cfg.core_strategy_cfg["sector_policies"]
    assert policies["ai_semiconductors"]["core_default"] == ["SOXQ"]
    assert policies["ai_semiconductors"]["conviction_upgrades"] == ["TSM", "ASML", "AMKR"]
    assert policies["critical_minerals_copper_uranium"]["core_default"] == ["PICK", "COPX"]
    assert policies["critical_minerals_copper_uranium"]["conviction_upgrades"] == ["RIO", "BHP", "FCX", "NEO.TO"]
    assert policies["energy_nuclear_grid_datacenters"]["core_default"] == ["GRID", "ZAP", "URA", "TAN"]
    assert policies["energy_nuclear_grid_datacenters"]["suballocation_pct"] == {
        "grid_infrastructure": 40,
        "electrification_value_chain": 30,
        "nuclear_uranium": 20,
        "solar_value_chain": 10,
        "legacy_broad_infrastructure": 0,
    }
    assert cfg.sector_lead_ticker("energy_nuclear_grid_datacenters") == "GRID"
    assert cfg.sector_lead_ticker("ai_semiconductors") == "SOXQ"


def test_semiconductor_core_universe_is_etf_first_and_bounded():
    cfg = _cfg()
    core = set(strategic_universe.tickers(cfg, "core"))
    assert {"SOXQ", "TSM", "ASML", "AMKR"} <= core
    assert {"SMH", "NVDA", "AVGO", "AMD", "MU", "LITE", "COHR", "FN", "SOXX"}.isdisjoint(core)
    assert {"RKLB", "ASTS", "IONQ", "RGTI", "QBTS"}.isdisjoint(core)


def test_conviction_upgrade_must_beat_default_etf_score():
    cfg = _cfg()
    approved = core_strategy.annotate_candidates(cfg, _semi_candidates(9.0))
    amkr = next(row for row in approved if row["ticker"] == "AMKR")
    assert amkr["core_policy_eligible"] is True
    assert amkr["core_conviction_score_advantage"] == 2.0

    rejected = core_strategy.annotate_candidates(cfg, _semi_candidates(8.0))
    amkr = next(row for row in rejected if row["ticker"] == "AMKR")
    assert amkr["core_policy_eligible"] is False
    assert any("must beat SOXQ" in reason for reason in amkr["core_policy_reasons"])


def test_existing_soxq_applies_overlap_penalty_without_absolute_block():
    cfg = _cfg()
    conn = _conn()
    db.record_buy(conn, "SOXQ", 100.0, 0.1, sector="ai_semiconductors", mode="core")
    holdings = db.rows_to_dicts(db.get_holdings(conn, include_zero=False))
    rows = core_strategy.annotate_candidates(cfg, _semi_candidates(9.0), holdings)
    amkr = next(row for row in rows if row["ticker"] == "AMKR")
    assert amkr["core_policy_eligible"] is True
    assert amkr["core_overlap_penalty"] == 8.0
    assert "SOXQ" in " ".join(amkr["core_overlap_reasons"])


def test_third_semiconductor_conviction_position_is_blocked():
    cfg = _cfg()
    conn = _conn()
    db.record_buy(conn, "TSM", 100.0, 0.1, sector="ai_semiconductors", mode="core")
    db.record_buy(conn, "ASML", 100.0, 0.1, sector="ai_semiconductors", mode="core")
    holdings = db.rows_to_dicts(db.get_holdings(conn, include_zero=False))
    rows = core_strategy.annotate_candidates(cfg, _semi_candidates(9.0), holdings)
    amkr = next(row for row in rows if row["ticker"] == "AMKR")
    assert amkr["core_policy_eligible"] is False
    assert any("max 2" in reason for reason in amkr["core_policy_reasons"])


def test_multi_theme_attribution_is_informational_and_counted_once():
    cfg = _cfg()
    rows = core_strategy.annotate_candidates(cfg, [{
        "ticker": "ABBNY",
        "sector": "energy_nuclear_grid_datacenters",
        "asset_kind": "stock",
        "score": 9.0,
    }])
    abb = rows[0]
    assert abb["core_primary_sector"] == "energy_nuclear_grid_datacenters"
    assert abb["core_theme_attribution"] == ["grid_infrastructure", "industrial_automation"]
    assert abb["core_allocation_counted_once"] is True


def test_high_risk_satellite_is_monitoring_only_with_explicit_cap():
    cfg = _cfg()
    assert core_strategy.asset_role(
        cfg, "UUUU", "critical_minerals_copper_uranium", "stock"
    ) == core_strategy.MONITORING_ONLY
    assert cfg.strategy["risk_rules"]["ticker_max_core_weight_pct"]["UUUU"] == 1.0


def test_specialty_materials_conviction_has_a_hard_position_cap():
    cfg = _cfg()
    assert cfg.strategy["risk_rules"]["ticker_max_core_weight_pct"]["NEO.TO"] == 1.0


def test_pltr_is_not_a_defense_core_conviction_replacement():
    cfg = _cfg()
    assert core_strategy.asset_role(
        cfg, "PLTR", "defense_aerospace", "stock"
    ) == core_strategy.MONITORING_ONLY


@pytest.mark.parametrize(("ticker", "sector", "kind", "expected_role", "eligible"), [
    ("PICK", "critical_minerals_copper_uranium", "etf", core_strategy.CORE_DEFAULT, True),
    ("GRID", "energy_nuclear_grid_datacenters", "etf", core_strategy.CORE_DEFAULT, True),
    ("GEV", "energy_nuclear_grid_datacenters", "stock", core_strategy.MONITORING_ONLY, False),
    ("AMKR", "ai_semiconductors", "stock", core_strategy.CONVICTION_UPGRADE, True),
    ("RIO", "critical_minerals_copper_uranium", "stock", core_strategy.CONVICTION_UPGRADE, True),
    ("UUUU", "critical_minerals_copper_uranium", "stock", core_strategy.MONITORING_ONLY, False),
])
def test_v3_requested_purchase_scenarios_keep_their_intended_roles(
        ticker, sector, kind, expected_role, eligible):
    cfg = _cfg()
    policy = core_strategy.sector_policy(cfg, sector)
    rows = [
        {"ticker": default, "sector": sector, "asset_kind": "etf", "score": 7.0}
        for default in policy.get("core_default", [])
    ]
    rows.append({"ticker": ticker, "sector": sector, "asset_kind": kind, "score": 9.0})
    result = core_strategy.annotate_candidates(cfg, rows)
    candidate = next(row for row in result if row["ticker"] == ticker)
    assert candidate["core_policy_role"] == expected_role
    assert candidate["core_policy_eligible"] is eligible


def test_existing_china_satellite_penalizes_more_fxi_until_broad_em_is_built():
    cfg = _cfg()
    conn = _conn()
    db.record_buy(conn, "FXI", 35.0, 1.0, sector="emerging_markets", mode="core")
    holdings = db.rows_to_dicts(db.get_holdings(conn, include_zero=False))
    candidates = [
        {"ticker": "EEM", "sector": "emerging_markets", "asset_kind": "etf", "score": 7.0},
        {"ticker": "FXI", "sector": "emerging_markets", "asset_kind": "etf", "score": 9.0},
    ]
    rows = core_strategy.annotate_candidates(cfg, candidates, holdings)
    fxi = next(row for row in rows if row["ticker"] == "FXI")
    assert fxi["core_policy_role"] == core_strategy.STRATEGIC_SATELLITE
    assert fxi["core_satellite_current_share_pct"] == 100.0
    assert fxi["core_overlap_penalty"] == 10.0


def test_priority_tiers_affect_core_pacing_only():
    cfg = _cfg()
    assert core_strategy.strategic_tier(cfg, "energy_nuclear_grid_datacenters") == 1
    assert core_strategy.strategic_priority_score(cfg, "energy_nuclear_grid_datacenters") == 4
    assert core_strategy.strategic_tier(cfg, "emerging_markets") == 2
    assert core_strategy.strategic_priority_score(cfg, "emerging_markets") == 2
