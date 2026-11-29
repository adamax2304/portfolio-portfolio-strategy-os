"""Social watch (Reddit) — pure classification + DB layer. No network."""
from services import db, social_watch


def test_mention_ratio_computes_against_baseline():
    assert social_watch.mention_ratio(10, [5, 5]) == 2.0
    assert social_watch.mention_ratio(0, [5, 5]) == 0.0
    assert social_watch.mention_ratio(10, []) is None
    assert social_watch.mention_ratio(10, [0, 0]) is None


def test_is_narrative_accelerating_requires_absolute_floor():
    # ratio is "infinite" (1 -> 2) but below the min_mentions floor
    assert social_watch.is_narrative_accelerating(2, [1], threshold=2.0, min_mentions=3) is False
    # crosses both the floor and the ratio threshold
    assert social_watch.is_narrative_accelerating(10, [3, 4], threshold=2.0, min_mentions=3) is True
    # floor met but ratio too low
    assert social_watch.is_narrative_accelerating(5, [4, 6], threshold=2.0, min_mentions=3) is False


def test_ticker_mentioned_word_boundary():
    assert social_watch.ticker_mentioned("Loading up on $IONQ calls", "IONQ") is True
    assert social_watch.ticker_mentioned("IONQ to the moon", "IONQ") is True
    # word-boundary: must not match inside another word (same lesson as macro_watch)
    assert social_watch.ticker_mentioned("This ionqology thing is fake news", "IONQ") is False
    assert social_watch.ticker_mentioned("", "IONQ") is False


# --- DB layer ----------------------------------------------------------------
def test_save_and_history_excludes_today():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.save_social_mentions(conn, "IONQ", "reddit", 3, "2026-07-05")
    db.save_social_mentions(conn, "IONQ", "reddit", 5, "2026-07-06")
    db.save_social_mentions(conn, "IONQ", "reddit", 20, "2026-07-08")   # "today"

    history = db.social_mentions_history(conn, "IONQ", "reddit", "2026-07-08", limit=14)
    assert sorted(history) == [3, 5]   # today's own count excluded
    conn.close()


def test_save_social_mentions_upserts_same_day():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.save_social_mentions(conn, "IONQ", "reddit", 3, "2026-07-08")
    db.save_social_mentions(conn, "IONQ", "reddit", 7, "2026-07-08")   # re-run same day
    rows = conn.execute("SELECT mention_count FROM social_mentions").fetchall()
    assert len(rows) == 1 and rows[0]["mention_count"] == 7
    conn.close()


def test_scan_narrative_skips_when_not_configured():
    class _Cfg:
        social_watch_cfg = {"enabled": True}
        def is_reddit_configured(self): return False

    conn = db.connect(":memory:")
    db.init_db(conn)
    assert social_watch.scan_narrative(_Cfg(), conn, ["IONQ"]) == {}
    conn.close()
