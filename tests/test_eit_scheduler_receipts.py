from datetime import datetime, timezone

import json
import pytest

from app.config import Config
from services import (db, eit_reporting, emerging_inflection_trading as eit,
                      quality_reporting, scheduler)


def test_quality_health_schedule_uses_all_configured_windows():
    cfg = Config(load_env=False)
    window = eit_reporting._schedule_window(
        cfg, "quality_emerging_auditor",
        datetime(2026, 10, 13, 0, 55, tzinfo=timezone.utc),
    )
    assert window["last_expected_run"] == "2026-10-13T00:50:00+00:00"
    assert window["next_run"] == "2026-10-13T10:50:00+00:00"


def test_every_eit_wrapper_writes_zero_change_receipt(tmp_path, monkeypatch):
    cfg = Config(load_env=False)
    cfg.db_path = str(tmp_path / "eit-schedule.db")
    monkeypatch.setattr(eit, "run_intake", lambda *_args, **_kwargs: {
        "status": "OK", "candidates": [], "setups": []})
    monkeypatch.setattr(eit, "run_weekly_review", lambda *_args, **_kwargs: {
        "status": "OK", "candidates": [], "setups": []})
    monkeypatch.setattr(eit, "run_watch_review", lambda *_args, **_kwargs: {
        "status": "OK", "candidates": [], "setups": []})
    monkeypatch.setattr(eit, "_regular_session", lambda *_args: True)
    for kind in ("intake", "premarket", "postmarket", "armed", "weekly"):
        scheduler._safe_eit_job(cfg, kind, invocation_source="TEST")
    conn = db.connect(cfg.db_path)
    receipts = list(conn.execute(
        "SELECT job_name,status,candidates_read,state_changes,setups_created "
        "FROM scheduler_invocation_receipts ORDER BY id"
    ))
    assert len(receipts) == 5
    assert [row["job_name"] for row in receipts] == [
        f"eit_shadow_{kind}" for kind in
        ("intake", "premarket", "postmarket", "armed", "weekly")]
    assert all(row["status"] in {"OK", "NO_ARMED"} for row in receipts)
    assert all(row["candidates_read"] == row["state_changes"] ==
               row["setups_created"] == 0 for row in receipts)
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0
    conn.close()


def test_quality_budget_defer_is_observable_but_not_a_success(tmp_path, monkeypatch):
    cfg = Config(load_env=False)
    cfg.db_path = str(tmp_path / "quality-schedule.db")
    monkeypatch.setattr(quality_reporting, "run_mode_report",
                        lambda *_args, **_kwargs: {
                            "status": "deferred_by_budget", "reason": "daily cap", "calls": 0})
    result = scheduler._run_quality_report_job(
        cfg, "EMERGING", invocation_source="TEST")
    assert result["status"] == "deferred_by_budget"
    conn = db.connect(cfg.db_path)
    receipt = conn.execute(
        "SELECT status,data_quality FROM scheduler_invocation_receipts"
    ).fetchone()
    assert tuple(receipt) == ("deferred_by_budget", "BUDGET_BLOCKED")
    health = conn.execute(
        "SELECT last_started_at,last_success_at FROM scheduler_job_health "
        "WHERE job_name='quality_emerging_auditor'"
    ).fetchone()
    assert health["last_started_at"] and health["last_success_at"] is None
    conn.close()


@pytest.mark.parametrize("session,mismatch,expected_calls", [
    (True, False, 1), (False, False, 0), (True, True, 0)])
def test_session_monitor_rechecks_only_validated_watch_before_no_armed(
        tmp_path, monkeypatch, session, mismatch, expected_calls):
    cfg = Config(load_env=False)
    cfg.db_path = str(tmp_path / "eit-handoff.db")
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    at = datetime.now(timezone.utc).isoformat()
    for ticker, status in (("GOOD", "VALIDATED_WATCH"),
                           ("PENDING", "VALIDATION_PENDING"),
                           ("REJECTED", "INVALIDATED")):
        conn.execute(
            """INSERT INTO eit_candidates(ticker,ebd_candidate_id,ebd_version,
               ebd_thesis_fingerprint,source_as_of,intake_at,status,updated_at)
               VALUES(?,?,'2.2','fixture',?,?,?,?)""",
            (ticker, ticker, at, at, status, at),
        )
    conn.commit()
    conn.close()
    calls = []

    def intake(_cfg, _conn, *, tickers):
        calls.append(tickers)
        return {"status": "OK", "candidates": [{"ticker": t,
                "status": "VALIDATED_WATCH", "setup_reason": "NO_SUPPORTED_STRUCTURE"}
                for t in tickers], "automatic_trades": 0}

    monkeypatch.setattr(eit, "run_intake", intake)
    monkeypatch.setattr(eit, "_regular_session", lambda *_: session)
    monkeypatch.setattr(eit, "paper_policy_mismatch", lambda *_: mismatch)
    monkeypatch.setattr(eit, "refresh_eit_calendar", lambda *_a, **_k: {"status": "ok"})
    scheduler._safe_eit_job(cfg, "armed", invocation_source="TEST")
    assert len(calls) == expected_calls
    if calls:
        assert calls == [["GOOD"]]
    conn = db.connect(cfg.db_path)
    receipt = conn.execute("SELECT * FROM scheduler_invocation_receipts").fetchone()
    assert receipt["invocation_source"] == "TEST"
    assert receipt["candidates_read"] == expected_calls
    result = json.loads(receipt["result_json"])
    assert bool(result.get("session_watch_refresh")) == bool(expected_calls)
    assert conn.execute("SELECT COUNT(*) FROM eit_setups").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0
    assert conn.execute("SELECT status FROM eit_candidates WHERE ticker='PENDING'").fetchone()[0] == "VALIDATION_PENDING"
    conn.close()
