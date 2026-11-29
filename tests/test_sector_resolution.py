"""Ambiguous ticker -> sector resolution (ТЗ §6): TSM, URA, CCJ each appear in
two sector pools in watchlist.yaml. `sector_of` must never silently pick the
first YAML-iteration match; `resolve_sector` must also honor dynamic /watch
overrides from the DB."""
from app.config import Config
from services import db


def _cfg():
    return Config(load_env=False)


def test_sectors_of_reports_all_ambiguous_candidates():
    cfg = _cfg()
    assert set(cfg.sectors_of("TSM")) == {"ai_semiconductors", "emerging_markets"}
    assert set(cfg.sectors_of("URA")) == {"energy_nuclear_grid_datacenters",
                                          "critical_minerals_copper_uranium"}
    assert set(cfg.sectors_of("CCJ")) == {"energy_nuclear_grid_datacenters",
                                          "critical_minerals_copper_uranium"}
    assert cfg.sectors_of("XLV") == ["healthcare_medtech_pharma"]
    assert cfg.sectors_of("NOSUCHTICKER") == []


def test_sector_of_refuses_to_guess_for_genuinely_ambiguous_tickers():
    cfg = _cfg()
    # TSM / CCJ have no preferred_sectors override — no defensible single
    # answer, so sector_of must return None rather than silently picking
    # whichever sector happens to be declared first in watchlist.yaml.
    assert cfg.sector_of("TSM") is None
    assert cfg.sector_of("CCJ") is None


def test_sector_of_uses_explicit_preferred_override_for_ura():
    cfg = _cfg()
    # URA has a preferred_sectors override (matches how `seed` already seeds
    # it) — that's real existing intent, not a guess, so it DOES resolve.
    assert cfg.sector_of("URA") == "energy_nuclear_grid_datacenters"


def test_sector_of_unambiguous_ticker_still_resolves():
    cfg = _cfg()
    assert cfg.sector_of("XLV") == "healthcare_medtech_pharma"
    assert cfg.sector_of("NOSUCHTICKER") is None


def test_resolve_sector_without_conn_matches_sector_of_plus_candidates():
    cfg = _cfg()
    sector, candidates = cfg.resolve_sector("TSM")
    assert sector is None
    assert set(candidates) == {"ai_semiconductors", "emerging_markets"}

    sector, candidates = cfg.resolve_sector("XLV")
    assert sector == "healthcare_medtech_pharma"
    assert candidates == ["healthcare_medtech_pharma"]


def test_resolve_sector_dynamic_watch_override_wins_even_for_ambiguous_ticker():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.add_watch(conn, "TSM", "ai_semiconductors", note="explicit call")
    sector, candidates = cfg.resolve_sector("TSM", conn=conn)
    assert sector == "ai_semiconductors"
    assert candidates == ["ai_semiconductors"]
    conn.close()


def test_resolve_sector_dynamic_watch_covers_unknown_tickers_too():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.add_watch(conn, "ZZZZ", "broad_index", note="not in any static pool")
    sector, candidates = cfg.resolve_sector("ZZZZ", conn=conn)
    assert sector == "broad_index"
    conn.close()
