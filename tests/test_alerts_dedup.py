"""Alert dedup / upsert (ТЗ §16 feedback loop) — repeated digest/analyze runs
must not pile up duplicate pending alerts for the same recurring signal."""
from services import db


def test_add_alert_upserts_identical_pending_alert_same_day():
    conn = db.connect(":memory:")
    db.init_db(conn)
    id1 = db.add_alert(conn, mode="CORE", ticker="SMH", sector="ai_semiconductors",
                       alert_type="starter_buy", message="v1", score=5.0)
    id2 = db.add_alert(conn, mode="CORE", ticker="SMH", sector="ai_semiconductors",
                       alert_type="starter_buy", message="v2 (refreshed)", score=7.0)
    assert id1 == id2                          # same row, not a new one
    rows = db.recent_alerts(conn, limit=10)
    assert len(rows) == 1
    assert rows[0]["message"] == "v2 (refreshed)"
    assert rows[0]["score"] == 7.0
    conn.close()


def test_add_alert_repeated_digest_run_produces_no_duplicates():
    """Direct simulation of 'run digest twice' — the exact scenario the audit
    flagged: every run used to insert a fresh row for the same signals."""
    conn = db.connect(":memory:")
    db.init_db(conn)

    def _one_run():
        db.add_alert(conn, mode="CORE", ticker="SMH", sector="ai_semiconductors",
                     alert_type="starter_buy", message="buy SMH", score=5.0)
        db.add_alert(conn, mode="CORE", ticker=None, sector="ai_capex_cluster",
                     alert_type="correlation_guardrail", message="cluster over cap")
        db.add_alert(conn, mode="SPECULATIVE", ticker="IONQ", sector="quantum_speculative",
                     alert_type="speculative_candidate", message="IONQ setup", score=8.0)

    _one_run()
    _one_run()
    _one_run()
    assert len(db.recent_alerts(conn, limit=100)) == 3   # not 9
    conn.close()


def test_add_alert_opens_new_row_once_prior_one_has_an_outcome():
    conn = db.connect(":memory:")
    db.init_db(conn)
    id1 = db.add_alert(conn, mode="CORE", ticker="SMH", sector="ai_semiconductors",
                       alert_type="starter_buy", message="v1")
    db.set_alert_outcome(conn, id1, "followed")
    id2 = db.add_alert(conn, mode="CORE", ticker="SMH", sector="ai_semiconductors",
                       alert_type="starter_buy", message="v2 (new occurrence)")
    assert id2 != id1
    rows = db.recent_alerts(conn, limit=10)
    assert len(rows) == 2
    conn.close()


def test_add_alert_different_ticker_or_type_does_not_collide():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.add_alert(conn, mode="CORE", ticker="SMH", sector="ai_semiconductors",
                alert_type="starter_buy", message="a")
    db.add_alert(conn, mode="CORE", ticker="ITA", sector="defense_aerospace",
                alert_type="starter_buy", message="b")             # different ticker
    db.add_alert(conn, mode="CORE", ticker="SMH", sector="ai_semiconductors",
                alert_type="add_to_underweight", message="c")       # different alert_type
    assert len(db.recent_alerts(conn, limit=10)) == 3
    conn.close()


def test_add_alert_different_sector_same_ticker_and_type_does_not_collide():
    """A ticker relevant to two different sector contexts on the same day is
    two genuinely different alerts, not a duplicate — e.g. TSM as an
    ai_semiconductors quality_dip vs an emerging_markets quality_dip."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    id1 = db.add_alert(conn, mode="OPPORTUNITY", ticker="TSM", sector="ai_semiconductors",
                       alert_type="quality_dip", message="AI capex demand dip")
    id2 = db.add_alert(conn, mode="OPPORTUNITY", ticker="TSM", sector="emerging_markets",
                       alert_type="quality_dip", message="EM currency-driven dip")
    assert id1 != id2
    assert len(db.recent_alerts(conn, limit=10)) == 2
    conn.close()


def test_add_alert_fingerprint_disambiguates_same_key_different_reason():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.add_alert(conn, mode="CORE", ticker="MDT", sector=None,
                alert_type="max_single_core_stock_weight", message="breach A",
                fingerprint="breach-a")
    db.add_alert(conn, mode="CORE", ticker="MDT", sector=None,
                alert_type="max_single_core_stock_weight", message="breach B",
                fingerprint="breach-b")
    assert len(db.recent_alerts(conn, limit=10)) == 2

    # a repeat with the SAME fingerprint still upserts into its own row, not a 3rd
    db.add_alert(conn, mode="CORE", ticker="MDT", sector=None,
                alert_type="max_single_core_stock_weight", message="breach A refreshed",
                fingerprint="breach-a")
    rows = db.recent_alerts(conn, limit=10)
    assert len(rows) == 2
    assert any(r["message"] == "breach A refreshed" for r in rows)
    conn.close()


def test_set_alert_outcome_updates_row():
    conn = db.connect(":memory:")
    db.init_db(conn)
    alert_id = db.add_alert(conn, mode="CORE", ticker="SMH", sector="ai_semiconductors",
                            alert_type="starter_buy", message="a")
    ok = db.set_alert_outcome(conn, alert_id, "result_win")
    assert ok is True
    row = db.recent_alerts(conn, limit=1)[0]
    assert row["outcome"] == "result_win"
    assert row["outcome_updated_at"] is not None
    conn.close()


def test_set_alert_outcome_returns_false_for_unknown_id():
    conn = db.connect(":memory:")
    db.init_db(conn)
    ok = db.set_alert_outcome(conn, 999999, "result_win")
    assert ok is False
    conn.close()


# --- cleanup_duplicate_pending_alerts (idempotent maintenance) --------------
def _seed_pre_fix_duplicates(conn, n=5):
    """Simulate the OLD (pre-dedupe-fix) behavior: N plain INSERTs for the
    exact same signal on the same day, all still 'pending'."""
    for i in range(n):
        conn.execute(
            "INSERT INTO alerts (mode, ticker, sector, alert_type, message, outcome, created_at) "
            "VALUES ('CORE','SMH','ai_semiconductors','starter_buy', ?, 'pending', ?)",
            (f"run {i}", f"2026-07-08T{10+i:02d}:00:00"),
        )
    conn.commit()


def test_cleanup_duplicate_pending_alerts_keeps_newest_marks_rest_ignored():
    conn = db.connect(":memory:")
    db.init_db(conn)
    _seed_pre_fix_duplicates(conn, n=5)
    resolved = db.cleanup_duplicate_pending_alerts(conn)
    assert resolved == 4                          # keeps 1, resolves the other 4

    rows = conn.execute("SELECT * FROM alerts ORDER BY id").fetchall()
    pending = [r for r in rows if r["outcome"] == "pending"]
    ignored = [r for r in rows if r["outcome"] == "ignored"]
    assert len(pending) == 1 and len(ignored) == 4
    assert pending[0]["message"] == "run 4"        # newest id kept
    assert all("[duplicate, superseded by #" in r["message"] for r in ignored)
    conn.close()


def test_cleanup_duplicate_pending_alerts_is_idempotent():
    conn = db.connect(":memory:")
    db.init_db(conn)
    _seed_pre_fix_duplicates(conn, n=3)
    first = db.cleanup_duplicate_pending_alerts(conn)
    second = db.cleanup_duplicate_pending_alerts(conn)
    assert first == 2
    assert second == 0                             # nothing left to collapse
    conn.close()


def test_cleanup_duplicate_pending_alerts_does_not_touch_distinct_sectors_or_fingerprints():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.add_alert(conn, mode="OPPORTUNITY", ticker="TSM", sector="ai_semiconductors",
                alert_type="quality_dip", message="a")
    db.add_alert(conn, mode="OPPORTUNITY", ticker="TSM", sector="emerging_markets",
                alert_type="quality_dip", message="b")
    resolved = db.cleanup_duplicate_pending_alerts(conn)
    assert resolved == 0
    assert len(db.recent_alerts(conn, limit=10)) == 2
    conn.close()
