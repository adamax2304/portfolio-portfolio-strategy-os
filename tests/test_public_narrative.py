from datetime import datetime, timedelta, timezone

from services import db, public_narrative


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _insert(conn, ticker, headline, url, source, created_at, sentiment="positive",
            ignore_duplicate=False):
    verb = "INSERT OR IGNORE" if ignore_duplicate else "INSERT"
    conn.execute(
        f"""{verb} INTO news_items
           (ticker, headline, url, source, sentiment, created_at)
           VALUES (?,?,?,?,?,?)""",
        (ticker, headline, url, source, sentiment, created_at.isoformat(timespec="seconds")),
    )
    conn.commit()


def test_media_velocity_requires_mentions_and_independent_sources():
    conn = _conn()
    now = datetime(2026, 7, 13, 12, 0)
    _insert(conn, "IONQ", "old", "old", "wire-a", now - timedelta(hours=10))
    _insert(conn, "IONQ", "one", "1", "wire-a", now - timedelta(minutes=30))
    _insert(conn, "IONQ", "two", "2", "wire-b", now - timedelta(minutes=20))
    _insert(conn, "IONQ", "three", "3", "wire-c", now - timedelta(minutes=10))
    cfg = {"window_minutes": 60, "baseline_hours": 24, "acceleration_threshold": 2,
           "min_mentions": 3, "min_independent_sources": 2, "snapshot_bucket_minutes": 10}
    result = public_narrative.velocity_snapshot(conn, "IONQ", cfg, now=now)
    assert result["accelerating"] is True
    assert result["mention_count"] == 3 and result["source_count"] == 3
    assert db.recent_narrative_snapshots(conn)[0]["accelerating"] == 1
    conn.close()


def test_media_velocity_deduplicates_syndicated_url():
    conn = _conn()
    now = datetime(2026, 7, 13, 12, 0)
    _insert(conn, "IONQ", "same 1", "shared", "wire-a", now - timedelta(minutes=20))
    _insert(conn, "IONQ", "same 2", "shared", "wire-b", now - timedelta(minutes=10),
            ignore_duplicate=True)
    cfg = {"window_minutes": 60, "baseline_hours": 24, "min_mentions": 2,
           "min_independent_sources": 2}
    result = public_narrative.velocity_snapshot(conn, "IONQ", cfg, now=now)
    assert result["mention_count"] == 1
    assert result["accelerating"] is False
    conn.close()


def test_media_velocity_uses_event_time_and_ignores_suppressed_events():
    conn = _conn()
    now = datetime(2026, 7, 13, 12, 0)
    base = {
        "event_kind": "official", "ticker": "IONQ", "modes_json": '["speculative"]',
        "event_type": "federal_contract", "severity": "high", "source": "official",
        "payload_json": "{}", "trigger_reason": "test",
    }
    db.save_market_event(conn, {
        **base, "occurred_at": (now - timedelta(days=3)).isoformat(),
        "headline": "stale", "url": "stale", "fingerprint": "stale",
        "gate_status": "eligible",
    })
    db.save_market_event(conn, {
        **base, "occurred_at": (now - timedelta(minutes=10)).isoformat(),
        "headline": "suppressed", "url": "suppressed", "fingerprint": "suppressed",
        "gate_status": "suppressed",
    })
    assert public_narrative.collected_mentions(
        conn, "IONQ", now - timedelta(hours=24)
    ) == []
    conn.close()


def test_negative_velocity_is_stored_but_never_improves_scoring():
    conn = _conn()
    now = datetime(2026, 7, 13, 12, 0)
    for idx, source in enumerate(("wire-a", "wire-b", "wire-c")):
        _insert(conn, "IONQ", f"bad {idx}", str(idx), source,
                now - timedelta(minutes=10 + idx), sentiment="negative")

    class Cfg:
        public_narrative_cfg = {"window_minutes": 60, "baseline_hours": 24,
                                "min_mentions": 3, "min_independent_sources": 2}

    assert public_narrative.scan_narrative(Cfg(), conn, ["IONQ"], now=now) == {}
    stored = db.recent_narrative_snapshots(conn)[0]
    assert stored["accelerating"] == 1 and stored["negative_count"] == 3
    conn.close()


def test_read_only_velocity_snapshot_does_not_persist():
    conn = _conn()
    now = datetime(2026, 7, 13, 12, 0)
    for idx, source in enumerate(("wire-a", "wire-b", "wire-c")):
        _insert(conn, "IONQ", f"good {idx}", str(idx), source,
                now - timedelta(minutes=10 + idx), sentiment="positive")
    cfg = {"window_minutes": 60, "baseline_hours": 24,
           "min_mentions": 3, "min_independent_sources": 2}

    result = public_narrative.velocity_snapshot(
        conn, "IONQ", cfg, now=now, persist=False
    )

    assert result["accelerating"] is True
    assert db.recent_narrative_snapshots(conn) == []
    conn.close()


def test_broad_scan_prefilter_returns_only_recent_allowed_mentions():
    conn = _conn()
    now = datetime(2026, 7, 13, 12, 0)
    _insert(conn, "IONQ", "fresh", "fresh", "wire-a", now - timedelta(minutes=10))
    _insert(conn, "OLD", "stale", "stale", "wire-a", now - timedelta(days=3))

    result = public_narrative.active_mention_tickers(
        conn, ["IONQ", "OLD", "EMPTY"], {"baseline_hours": 24}, now=now
    )

    assert result == ["IONQ"]
    conn.close()


def test_velocity_snapshot_accepts_timezone_aware_scheduler_time():
    conn = _conn()
    now = datetime(2026, 8, 19, 12, 0, tzinfo=timezone.utc)
    result = public_narrative.velocity_snapshot(
        conn, "IONQ", {"window_minutes": 60, "baseline_hours": 24},
        now=now, persist=False,
    )
    assert result["ticker"] == "IONQ"
    assert "+" not in result["observed_at"]
    conn.close()
