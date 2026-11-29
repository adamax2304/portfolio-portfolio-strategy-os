from types import SimpleNamespace

from app.config import Config
from services import digest, portfolio, strategic_universe
from services.prices import Quote


def test_mode_owned_universes_cover_all_configured_strategy_assets():
    cfg = Config(load_env=False)
    core = set(strategic_universe.tickers(cfg, "core"))
    opportunity = set(strategic_universe.tickers(cfg, "opportunity"))

    assert {"XLV", "SOXQ", "RELX", "TRI", "TSM", "ASML"} <= core
    assert {"VOO", "IVV", "XLF", "KBE", "NOW", "DASTY", "WTKWY"}.isdisjoint(core)
    assert {"VOO", "IVV", "SPY", "VT", "ACWI"}.isdisjoint(opportunity)
    assert {"NVDA", "AVGO", "SOXX"}.isdisjoint(core)
    assert {"NVDA", "AVGO", "SOXX"} <= set(strategic_universe.monitoring_tickers(cfg))
    assert "RKLB" not in core
    assert "RKLB" in opportunity
    assert "IONQ" not in core and "IONQ" not in opportunity
    assert len(core) > 40 and len(opportunity) > 70


def test_two_daily_news_batches_cover_the_full_opportunity_universe():
    cfg = Config(load_env=False)
    expected = set(strategic_universe.tickers(cfg, "opportunity"))
    pre = set(strategic_universe.rotating_news_universe(
        cfg, [], [], job_name="pre_market"
    ))
    mid = set(strategic_universe.rotating_news_universe(
        cfg, [], [], job_name="mid_session"
    ))

    assert expected <= pre | mid
    assert len(pre) <= 52 and len(mid) <= 52


def test_robotics_is_etf_first_and_single_names_are_monitoring_only():
    cfg = Config(load_env=False)
    core = set(strategic_universe.tickers(cfg, "core"))
    monitored = set(strategic_universe.monitoring_tickers(cfg))
    assert {"BOTZ", "ROBO"} <= core
    assert {"ROK", "CGNX", "6324.T", "6268.T"}.isdisjoint(core)
    assert {"ROK", "CGNX", "6324.T", "6268.T"} <= monitored


def test_core_prescreen_keeps_an_etf_default_when_only_one_asset_is_allowed():
    cfg = Config(load_env=False)
    cfg.strategy["strategic_universe"]["core_preselect_per_sector"] = 1
    cfg.strategy["strategic_universe"]["core_deep_review_limit"] = 5
    quotes = {
        "SOXQ": Quote(ticker="SOXQ", ok=True, price=100, high_52w=101,
                     drawdown_pct=-1, rsi=60),
        "AMD": Quote(ticker="AMD", ok=True, price=70, high_52w=100,
                     drawdown_pct=-30, rsi=42),
    }
    state = portfolio.build_state([], quotes, cfg.target_allocations)
    pool = digest._core_review_pool(cfg, state, quotes)

    assert len(pool) <= 5
    assert any(row["ticker"] == "SOXQ" for row in pool)
    assert not any(row["ticker"] == "AMD" for row in pool)


def test_multisector_candidate_uses_largest_current_strategy_gap():
    cfg = Config(load_env=False)
    mapping = strategic_universe.primary_sector_map(cfg, "opportunity", [
        {"sector": "ai_semiconductors", "status": "underweight", "delta": -1},
        {"sector": "emerging_markets", "status": "missing", "delta": -10},
    ])
    assert mapping["TSM"] == "emerging_markets"


def test_monitoring_only_assets_get_data_coverage_without_entering_core():
    cfg = Config(load_env=False)
    core = set(strategic_universe.tickers(cfg, "core"))
    monitored = set(strategic_universe.monitoring_tickers(cfg))
    assert {"SNPS", "CDNS", "SMEGF", "HPS-A.TO", "MOD", "UUUU", "NEO.TO"} <= monitored
    assert {"SNPS", "CDNS", "HPS-A.TO", "MOD", "UUUU"}.isdisjoint(core)
    assert "NEO.TO" in core


def test_universe_gap_additions_are_monitored_not_promoted_to_core():
    cfg = Config(load_env=False)
    core = set(strategic_universe.tickers(cfg, "core"))
    monitored = set(strategic_universe.monitoring_tickers(cfg))

    assert {"BWXT", "KLAC", "SPGI", "PLTR"}.isdisjoint(core)
    assert {"BWXT", "KLAC", "SPGI", "PLTR"} <= monitored


def test_existing_gld_holding_has_an_approved_cash_gold_sector_mapping():
    cfg = Config(load_env=False)
    assert cfg.sector_of("GLD") == "cash_gold_reserve"
    assert "GLD" in strategic_universe.tickers(cfg, "core")
