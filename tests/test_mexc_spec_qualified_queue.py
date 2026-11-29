"""services/db.py's mexc_spec_qualified_queue table + helpers — plain DB
round-trip tests, independent of the routine job that populates it."""
from services import db


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _item(**overrides):
    value = dict(
        ticker="MEXC:MUSTOCK_USDT", contract="MEXC:MUSTOCK_USDT",
        underlying_ticker="MU", mode="speculative", setup_type="mexc_spec",
        sector="ai_semiconductors", source_job="mexc_spec_premarket",
        updated_at="2026-08-13T08:05:00-04:00",
        expires_at="2026-08-15T08:05:00-04:00",
        reason="already 2 open in ai_semiconductors (AVGO, NVDA)",
        occupying_tickers=["AVGO", "NVDA"],
        catalyst_summary="breakout setup", evidence_refs=[],
        payload={"score": 71.0},
    )
    value.update(overrides)
    return value


def test_insert_creates_a_new_queued_row():
    conn = _conn()
    entry_id, is_new = db.upsert_mexc_spec_qualified_queue(conn, _item())
    assert is_new is True
    rows = db.mexc_spec_qualified_queue(conn, status="QUEUED")
    assert len(rows) == 1
    assert rows[0]["ticker"] == "MEXC:MUSTOCK_USDT"
    assert rows[0]["status"] == "QUEUED"
    conn.close()


def test_repeat_upsert_refreshes_the_same_row_not_a_duplicate():
    conn = _conn()
    id1, new1 = db.upsert_mexc_spec_qualified_queue(conn, _item(reason="reason A"))
    id2, new2 = db.upsert_mexc_spec_qualified_queue(conn, _item(reason="reason B"))
    assert id1 == id2
    assert new1 is True and new2 is False
    rows = db.mexc_spec_qualified_queue(conn, status="QUEUED")
    assert len(rows) == 1
    assert rows[0]["reason"] == "reason B"
    conn.close()


def test_different_setup_type_is_a_distinct_queue_entry():
    conn = _conn()
    db.upsert_mexc_spec_qualified_queue(conn, _item(setup_type="mexc_spec"))
    db.upsert_mexc_spec_qualified_queue(conn, _item(setup_type="mexc_spec_capacity"))
    rows = db.mexc_spec_qualified_queue(conn, status="QUEUED")
    assert len(rows) == 2
    conn.close()


def test_expire_moves_past_expiry_rows_out_of_the_queued_view():
    conn = _conn()
    db.upsert_mexc_spec_qualified_queue(conn, _item(
        expires_at="2020-01-01T00:00:00-04:00",
    ))
    expired_count = db.expire_mexc_spec_qualified_queue(conn, "2026-08-13T08:05:00-04:00")
    assert expired_count == 1
    assert db.mexc_spec_qualified_queue(conn, status="QUEUED") == []
    assert len(db.mexc_spec_qualified_queue(conn, status="EXPIRED")) == 1
    conn.close()


def test_expire_leaves_future_expiry_rows_untouched():
    conn = _conn()
    db.upsert_mexc_spec_qualified_queue(conn, _item(
        expires_at="2030-01-01T00:00:00-04:00",
    ))
    expired_count = db.expire_mexc_spec_qualified_queue(conn, "2026-08-13T08:05:00-04:00")
    assert expired_count == 0
    assert len(db.mexc_spec_qualified_queue(conn, status="QUEUED")) == 1
    conn.close()


def test_resolve_marks_promoted_and_removes_from_queued_view():
    conn = _conn()
    entry_id, _ = db.upsert_mexc_spec_qualified_queue(conn, _item())
    ok = db.resolve_mexc_spec_qualified_queue_entry(conn, entry_id, "PROMOTED")
    assert ok is True
    assert db.mexc_spec_qualified_queue(conn, status="QUEUED") == []
    assert db.mexc_spec_qualified_queue(conn, status="PROMOTED")[0]["id"] == entry_id


def test_resolve_is_idempotent_second_call_returns_false():
    conn = _conn()
    entry_id, _ = db.upsert_mexc_spec_qualified_queue(conn, _item())
    db.resolve_mexc_spec_qualified_queue_entry(conn, entry_id, "CANCELLED")
    ok_again = db.resolve_mexc_spec_qualified_queue_entry(conn, entry_id, "CANCELLED")
    assert ok_again is False
    conn.close()


def test_occupying_tickers_and_payload_round_trip_as_json():
    conn = _conn()
    db.upsert_mexc_spec_qualified_queue(conn, _item(
        occupying_tickers=["AVGO", "NVDA"], payload={"score": 71.0, "setup_type": "breakout"},
    ))
    row = db.mexc_spec_qualified_queue(conn, status="QUEUED")[0]
    import json
    assert json.loads(row["occupying_tickers_json"]) == ["AVGO", "NVDA"]
    assert json.loads(row["payload_json"])["score"] == 71.0
    conn.close()
