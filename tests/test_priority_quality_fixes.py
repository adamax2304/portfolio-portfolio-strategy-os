import sqlite3

from services import db, scheduler


def _emerging_candidate(score):
    return {
        "candidate_id": "CAND-1", "ticker": "TEST", "current_state": "VALIDATION",
        "decision": "WATCH", "business_discovery_score": 55,
        "survivability_score": 60, "expectations_gap_score": score,
        "freshness_score": 70, "evidence_quality_score": 65,
        "portfolio_fit_score": 50, "thesis_fingerprint": "thesis-1",
        "candidate_pack": {"deterministic": {"expectations_gap": {
            "status": "INSUFFICIENT_DATA", "score": None,
        }}},
        "analyst_review": {
            "expectations_gap_status": "INSUFFICIENT_DATA",
            "expectations_gap_score": None,
        },
    }


def test_emerging_unrated_expectations_round_trip_as_none():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.upsert_emerging_candidate(conn, _emerging_candidate(None))

    raw = conn.execute(
        "SELECT expectations_gap_score,expectations_gap_score_v2 FROM emerging_candidates"
    ).fetchone()
    item = db.emerging_candidate(conn, "TEST")

    assert raw["expectations_gap_score"] == 0.0  # immutable compatibility field
    assert raw["expectations_gap_score_v2"] is None
    assert item["expectations_gap_score"] is None
    assert item["legacy_expectations_gap_score"] == 0.0
    conn.close()


def test_sqlite_lock_retry_recovers_boundedly(monkeypatch):
    calls = []
    monkeypatch.setattr(scheduler.time, "sleep", lambda delay: None)

    def operation():
        calls.append(1)
        if len(calls) < 3:
            raise sqlite3.OperationalError("database is locked")
        return {"ok": True}

    assert scheduler._run_with_sqlite_lock_retry(
        operation, job_name="test_job", attempts=3,
    ) == {"ok": True}
    assert len(calls) == 3


def test_sqlite_lock_result_is_retried(monkeypatch):
    calls = []
    monkeypatch.setattr(scheduler.time, "sleep", lambda delay: None)

    def operation():
        calls.append(1)
        if len(calls) == 1:
            return {"ok": False, "error": "database is locked"}
        return {"ok": True, "tickers_scanned": 12}

    result = scheduler._run_with_sqlite_lock_retry(
        operation, job_name="swing_scan", attempts=2,
    )
    assert result["ok"] is True
    assert len(calls) == 2
