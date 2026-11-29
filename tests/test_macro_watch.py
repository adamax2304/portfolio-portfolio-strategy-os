"""Macro news watch (Telegram) — pure classification + DB layer. No network."""
from services import db, macro_watch

CATEGORIES = {
    "hyperscaler_capex": ["capex", "data center", "hyperscaler"],
    "tariffs_trade": ["tariff", "trade war", "export control"],
    "geopolitics": ["war", "invasion", "strike"],
}
WEIGHTS = {"hyperscaler_capex": 1.5, "tariffs_trade": 1.0, "geopolitics": 0.8}
MW_CFG = {
    "keyword_categories": CATEGORIES,
    "severity_weights": WEIGHTS,
    "kill_switch_candidate_threshold": 2.0,
    "low_signal_patterns": ["^/", "join our", "airdrop"],
}


def test_is_low_signal():
    assert macro_watch.is_low_signal("", MW_CFG["low_signal_patterns"]) is True
    assert macro_watch.is_low_signal("   ", MW_CFG["low_signal_patterns"]) is True
    assert macro_watch.is_low_signal("/start trading now", MW_CFG["low_signal_patterns"]) is True
    assert macro_watch.is_low_signal("Join our VIP group for airdrop", MW_CFG["low_signal_patterns"]) is True
    assert macro_watch.is_low_signal("Fed cuts rates by 50bps", MW_CFG["low_signal_patterns"]) is False


def test_classify_headline_matches_categories():
    cats = macro_watch.classify_headline(
        "US imposes new export control on China chip tariff", CATEGORIES)
    assert set(cats) == {"tariffs_trade"}

    cats2 = macro_watch.classify_headline(
        "Microsoft raises hyperscaler capex guidance for data center buildout", CATEGORIES)
    assert set(cats2) == {"hyperscaler_capex"}

    assert macro_watch.classify_headline("Local bakery wins award", CATEGORIES) == []


def test_oil_supply_disruption_keywords_are_classified_without_triggering_a_trade():
    categories = {**CATEGORIES, "oil_supply_disruption": ["houthi", "strait of hormuz", "tanker", "хуситы"]}
    cats = macro_watch.classify_headline(
        "Houthi attack on tanker near the Strait of Hormuz", categories)
    assert cats == ["oil_supply_disruption"]
    assert macro_watch.classify_headline("Хуситы атаковали танкер", categories) == ["oil_supply_disruption"]


def test_reclassify_recent_updates_existing_rows_after_keyword_policy_change():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.save_macro_signal(conn, {
        "channel": "MonitoringSituation", "headline": "Хуситы атаковали танкер",
        "url": "https://t.me/MonitoringSituation/42", "categories": ["geopolitics"],
        "severity": 0.8, "kill_switch_candidate": False, "published_at": "2026-07-20T12:00:00",
    })
    cfg = {
        "keyword_categories": {"oil_supply_disruption": ["хуситы", "танкер"]},
        "severity_weights": {"oil_supply_disruption": 1.0},
        "kill_switch_candidate_threshold": 2.0,
        "low_signal_patterns": [],
    }
    assert macro_watch.reclassify_recent(conn, cfg) == 1
    row = db.recent_macro_signals(conn, 1)[0]
    assert row["categories"] == "oil_supply_disruption"
    assert row["severity"] == 1.0
    conn.close()


def test_severity_score_sums_matched_categories():
    assert macro_watch.severity_score(["hyperscaler_capex"], WEIGHTS) == 1.5
    assert macro_watch.severity_score(["hyperscaler_capex", "tariffs_trade"], WEIGHTS) == 2.5
    assert macro_watch.severity_score([], WEIGHTS) == 0.0
    assert macro_watch.severity_score(["unknown_category"], WEIGHTS) == 1.0   # default weight 1.0


def test_build_signal_low_signal_returns_none():
    assert macro_watch.build_signal("WalterBloomberg", "Join our airdrop giveaway",
                                    "https://t.me/x/1", "2026-07-08T10:00:00", MW_CFG) is None


def test_build_signal_flags_kill_switch_candidate_above_threshold():
    sig = macro_watch.build_signal(
        "WalterBloomberg", "China announces new export control and tariff on chips",
        "https://t.me/WalterBloomberg/123", "2026-07-08T10:00:00", MW_CFG)
    assert sig is not None
    assert sig["categories"] == ["tariffs_trade"]
    assert sig["severity"] == 1.0
    assert sig["kill_switch_candidate"] is False   # below threshold 2.0


def test_build_signal_multi_category_crosses_threshold():
    sig = macro_watch.build_signal(
        "zerohedge", "Hyperscaler capex slows as new export control tariff tightens",
        "https://t.me/zerohedge/456", "2026-07-08T10:00:00", MW_CFG)
    assert set(sig["categories"]) == {"hyperscaler_capex", "tariffs_trade"}
    assert sig["severity"] == 2.5
    assert sig["kill_switch_candidate"] is True


# --- DB layer ----------------------------------------------------------------
def test_save_and_query_macro_signals():
    conn = db.connect(":memory:")
    db.init_db(conn)
    sig = macro_watch.build_signal(
        "WalterBloomberg", "Fed signals capex slowdown amid trade war tariffs",
        "https://t.me/WalterBloomberg/1", "2026-07-08T10:00:00", MW_CFG)
    db.save_macro_signal(conn, sig)
    db.save_macro_signal(conn, sig)   # dedupe on url — second insert is a no-op

    rows = db.recent_macro_signals(conn)
    assert len(rows) == 1
    assert rows[0]["kill_switch_candidate"] == 1

    candidates = db.macro_signals_since(conn, "2000-01-01T00:00:00", candidates_only=True)
    assert len(candidates) == 1
    conn.close()


def test_macro_signals_since_window_and_candidate_filter():
    conn = db.connect(":memory:")
    db.init_db(conn)
    low_sev = macro_watch.build_signal(
        "forexlive", "Minor war headline only", "https://t.me/forexlive/1",
        "2026-07-08T10:00:00", MW_CFG)
    db.save_macro_signal(conn, low_sev)   # geopolitics only, severity 0.8, not a candidate

    all_rows = db.macro_signals_since(conn, "2000-01-01T00:00:00", candidates_only=False)
    candidate_rows = db.macro_signals_since(conn, "2000-01-01T00:00:00", candidates_only=True)
    assert len(all_rows) == 1
    assert len(candidate_rows) == 0
    conn.close()


def test_settings_get_default_and_set():
    conn = db.connect(":memory:")
    db.init_db(conn)
    assert db.get_setting(conn, "nope", default="fallback") == "fallback"
    db.set_setting(conn, "macro_kill_switch_state", "active")
    assert db.get_setting(conn, "macro_kill_switch_state") == "active"
    db.set_setting(conn, "macro_kill_switch_state", "inactive")   # upsert overwrites
    assert db.get_setting(conn, "macro_kill_switch_state") == "inactive"
    conn.close()
