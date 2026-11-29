import sqlite3
from contextlib import closing
from datetime import datetime

from services.ops_status import _nightly_ebd_due, _opportunity_review_gaps


def test_nightly_ebd_due_matches_weekday_cron_and_completion_grace():
    due = lambda stamp: _nightly_ebd_due({}, datetime.fromisoformat(stamp)).isoformat()
    assert due("2026-11-25T02:54:59+02:00") == "2026-11-23T19:10:00-05:00"
    assert due("2026-11-25T02:55:00+02:00") == "2026-11-24T19:10:00-05:00"
    assert due("2026-11-29T12:00:00+02:00") == "2026-11-27T19:10:00-05:00"
    assert _nightly_ebd_due({"nightly_full": {"enabled": False}},
                           datetime.fromisoformat("2026-11-25T03:00:00+02:00")) is None


def test_opportunity_reports_current_budget_block_but_not_recovered_or_other_runs():
    catalyst = "opportunity_catalyst_valuation"
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE agent_runs(id INTEGER PRIMARY KEY, run_id INT, mode TEXT, "
                     "ticker TEXT, agent_name TEXT, status TEXT)")
        conn.executemany("INSERT INTO agent_runs VALUES(?,?,?,?,?,?)", [
            (1, 90, "opportunity", "AVGO", catalyst, "timeout"),
            (2, 90, "opportunity", "AVGO", catalyst, "cached"),
            (3, 90, "opportunity", "ETN", catalyst, "budget_exceeded"),
            (4, 90, "opportunity", "ETN", "opportunity_timing", "ok"),
            (5, 89, "opportunity", "COHU", catalyst, "timeout"),
            (6, 90, "core", "TSM", "research_agent", "timeout"),
        ])
        assert _opportunity_review_gaps(conn, 90) == [
            {"ticker": "ETN", "agent_name": catalyst, "status": "budget_exceeded"},
        ]
        assert _opportunity_review_gaps(conn, None) == []
