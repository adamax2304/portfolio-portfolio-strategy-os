"""Batch 23 — spec_consult_log / spec_consult_replay_snapshots persistence
layer. Pure DB-layer tests (no network, no spec_consult.consult() call) —
mirrors tests/test_trade_signals.py's spec_check_log coverage shape."""
import sqlite3

import pytest

from services import db


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    db.init_db(c)
    yield c
    c.close()


def _result(**overrides):
    base = {
        "ticker": "aapl", "mode": "full", "ok": True, "price": 233.5,
        "deterministic_decision": "WAIT", "idea_quality_score": 70.0,
        "entry_quality_score": 55.0, "setup_type": "Momentum Breakout",
        "entry_tiers": {"aggressive": 230.0, "preferred": 233.5, "confirmation": 237.0},
        "stop_price": 220.0, "target_prices": [245.0, 255.0],
        "data_source": "finnhub", "data_freshness": "STALE",
        "data_age_seconds": 3000.0, "market_session": "AFTER_HOURS",
        "data_conflict": None,
        "modules_run": ["live_quote", "market_regime"],
        "modules_skipped": [{"module": "news", "reason": "not needed"}],
        "modules_failed": [],
        "manual_llm_api_calls": 0, "latency_ms": 1234.5,
    }
    base.update(overrides)
    return base


def test_save_spec_consult_snapshot_round_trips_core_fields(conn):
    consult_id = db.save_spec_consult_snapshot(conn, _result())
    assert consult_id > 0
    rows = db.recent_spec_consult_snapshots(conn, "AAPL")
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == consult_id
    assert row["ticker"] == "AAPL"
    assert row["deterministic_decision"] == "WAIT"
    assert row["idea_quality_score"] == 70.0
    assert row["manual_llm_api_calls"] == 0
    assert row["full_bundle_json"]   # complete bundle stored for later inspection


def test_recent_spec_consult_snapshots_filters_by_ticker(conn):
    db.save_spec_consult_snapshot(conn, _result(ticker="aapl"))
    db.save_spec_consult_snapshot(conn, _result(ticker="msft"))
    assert len(db.recent_spec_consult_snapshots(conn, "AAPL")) == 1
    assert len(db.recent_spec_consult_snapshots(conn, "MSFT")) == 1
    assert len(db.recent_spec_consult_snapshots(conn)) == 2


def test_save_spec_consult_snapshot_handles_not_ok_result(conn):
    consult_id = db.save_spec_consult_snapshot(conn, {
        "ticker": "zzznotareal999", "mode": "full", "ok": False,
        "error": "price quote unavailable", "modules_run": [], "modules_skipped": [],
        "modules_failed": [], "manual_llm_api_calls": 0, "latency_ms": 50.0,
    })
    row = db.recent_spec_consult_snapshots(conn, "ZZZNOTAREAL999")[0]
    assert row["id"] == consult_id
    assert row["ok"] == 0
    assert row["error"] == "price quote unavailable"
    assert row["price"] is None


def test_save_spec_consult_snapshot_never_creates_agent_runs_row(conn):
    """Manual spec-consult must never look like an LLM agent ran."""
    before = conn.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0]
    db.save_spec_consult_snapshot(conn, _result())
    after = conn.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0]
    assert after == before


# --- replay snapshots ---------------------------------------------------------
def test_spec_consult_calls_due_for_replay_requires_ok_and_price(conn):
    db.save_spec_consult_snapshot(conn, _result(ticker="aapl"))
    db.save_spec_consult_snapshot(conn, {
        "ticker": "badticker", "mode": "full", "ok": False, "error": "x",
        "modules_run": [], "modules_skipped": [], "modules_failed": [],
        "manual_llm_api_calls": 0, "latency_ms": 10.0,
    })
    due = db.spec_consult_calls_due_for_replay(conn)
    assert len(due) == 1
    assert due[0]["ticker"] == "AAPL"


def test_save_and_fetch_spec_consult_replay_snapshot(conn):
    consult_id = db.save_spec_consult_snapshot(conn, _result(ticker="aapl"))
    db.save_spec_consult_replay_snapshot(
        conn, consult_id=consult_id, ticker="AAPL", offset_label="1h",
        price=235.0, price_change_pct=0.64, mfe_pct=0.64, mae_pct=-0.1,
        stop_hit=False, tp1_hit=False, tp2_hit=False, r_multiple=0.048)
    taken = db.spec_consult_replay_offsets_taken(conn, consult_id)
    assert taken == {"1h"}
    rows = db.replay_snapshots_for_consult(conn, consult_id)
    assert len(rows) == 1
    assert rows[0]["price"] == 235.0
    assert rows[0]["r_multiple"] == 0.048
    latest = db.latest_spec_consult_replay_snapshot(conn, consult_id)
    assert latest["offset_label"] == "1h"


def test_spec_consult_replay_snapshot_offset_is_unique_per_consult(conn):
    consult_id = db.save_spec_consult_snapshot(conn, _result(ticker="aapl"))
    db.save_spec_consult_replay_snapshot(conn, consult_id=consult_id, ticker="AAPL",
                                         offset_label="1h", price=235.0)
    # INSERT OR IGNORE — a second snapshot for the same (consult_id, offset)
    # is silently ignored, matching trade_replay_snapshots' exact convention.
    db.save_spec_consult_replay_snapshot(conn, consult_id=consult_id, ticker="AAPL",
                                         offset_label="1h", price=999.0)
    rows = db.replay_snapshots_for_consult(conn, consult_id)
    assert len(rows) == 1
    assert rows[0]["price"] == 235.0


def test_replay_snapshots_for_consult_ordered_1h_6h_24h_7d(conn):
    consult_id = db.save_spec_consult_snapshot(conn, _result(ticker="aapl"))
    for label in ("7d", "1h", "24h", "6h"):
        db.save_spec_consult_replay_snapshot(conn, consult_id=consult_id, ticker="AAPL",
                                             offset_label=label, price=100.0)
    rows = db.replay_snapshots_for_consult(conn, consult_id)
    assert [r["offset_label"] for r in rows] == ["1h", "6h", "24h", "7d"]
