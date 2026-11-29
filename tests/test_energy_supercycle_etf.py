import json
from types import SimpleNamespace

from app.config import Config
from services import core_ai_cycle, core_strategy, db, issuer_identity, opportunity_classification


def _cfg():
    return Config(load_env=False)


def _positions():
    return [
        SimpleNamespace(ticker="URA", sector="energy_nuclear_grid_datacenters",
                        mode="core", market_value=38.97, quantity=1, avg_price=38.97),
        SimpleNamespace(ticker="PAVE", sector="energy_nuclear_grid_datacenters",
                        mode="core", market_value=23.68, quantity=1, avg_price=23.68),
    ]


def test_energy_suballocation_is_complete_and_prevents_overfull_adds():
    cfg = _cfg()
    policy = core_strategy.sector_policy(cfg, "energy_nuclear_grid_datacenters")
    assert sum(policy["suballocation_pct"].values()) == 100

    positions = _positions()
    assert not core_strategy.suballocation_allows_add(
        cfg, "energy_nuclear_grid_datacenters", "URA", positions
    )
    assert not core_strategy.suballocation_allows_add(
        cfg, "energy_nuclear_grid_datacenters", "PAVE", positions
    )
    for ticker in ("GRID", "ZAP", "TAN"):
        assert core_strategy.suballocation_allows_add(
            cfg, "energy_nuclear_grid_datacenters", ticker, positions
        )


def test_energy_funds_have_distinct_configured_taxonomy_and_sensitivity():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    issuer_identity.bootstrap(conn)
    expected = {
        "GRID": ("power_grid_infrastructure", ["AI_CAPEX_TIER_B_INFRASTRUCTURE"], 30),
        "ZAP": ("energy_infrastructure", ["AI_CAPEX_TIER_B_INFRASTRUCTURE"], 15),
        "URA": ("nuclear_uranium_fuel_cycle", ["NON_AI_OTHER"], 5),
        "TAN": ("solar_generation_value_chain", ["NON_AI_OTHER"], 5),
        "PAVE": ("broad_infrastructure", ["NON_AI_OTHER"], 5),
    }
    for ticker, (theme, clusters, sensitivity) in expected.items():
        result = opportunity_classification.classify(
            cfg, ticker, conn=conn, force_refresh=True,
            universe_row=db.global_discovery_security(conn, ticker),
        )
        context = core_ai_cycle.candidate_context(
            cfg, ticker, "energy_nuclear_grid_datacenters", conn
        )
        assert result["sector"] == "energy_nuclear_grid_datacenters"
        assert result["primary_theme"] == theme
        assert result["economic_clusters"] == clusters
        assert result["method"] == "configured_fund_taxonomy"
        assert context["ai_capex_sensitivity"] == sensitivity


def test_energy_migration_invalidates_stale_queue_instrument_without_deleting_intent():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.upsert_core_accumulation_queue(conn, {
        "sector": "energy_nuclear_grid_datacenters",
        "ticker": "URA",
        "queued_amount_usd": 18.62,
        "queued_tranche_usd": 18.62,
        "capital_intent_usd": 18.62,
        "status": "WAITING",
    })
    core_ai_cycle.persist_migration(cfg, conn)
    row = db.get_core_accumulation_queue(conn)[0]
    assert row["ticker"] is None
    assert row["status"] == "WAITING"
    assert row["decision"] == "REVALIDATION_REQUIRED"
    assert float(row["capital_intent_usd"]) == 18.62


def test_energy_migration_reinvalidates_queue_written_by_stale_strategy_profile():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    core_ai_cycle.persist_migration(cfg, conn)
    db.upsert_core_accumulation_queue(conn, {
        "sector": "energy_nuclear_grid_datacenters",
        "ticker": "URA",
        "queued_amount_usd": 18.62,
        "queued_tranche_usd": 18.62,
        "capital_intent_usd": 18.62,
        "preferred_universe": ["PAVE", "URA", "GEV", "ABBNY"],
        "status": "WAITING",
    })

    core_ai_cycle.persist_migration(cfg, conn)
    row = db.get_core_accumulation_queue(conn)[0]
    assert row["ticker"] is None
    assert row["decision"] == "REVALIDATION_REQUIRED"
    assert float(row["capital_intent_usd"]) == 18.62
    assert json.loads(row["preferred_universe_json"]) == ["GRID", "ZAP", "URA", "TAN"]
