from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from services import db, quality_queue


NOW = datetime(2026, 10, 9, 12, 0, tzinfo=timezone.utc)


def _case(conn, index, *, created=None):
    case_id = f"emerging-{index}"
    db.save_quality_evaluation_case(conn, {
        "case_id": case_id, "created_at": (created or NOW).isoformat(),
        "mode": "EMERGING", "case_type": "DISCOVERY_PROCESS",
        "entity_type": "EMERGING_CANDIDATE", "entity_id": f"candidate-{index}",
        "ticker": f"T{index}", "classification": "WATCH", "severity": "LOW",
        "source_as_of": NOW.isoformat(), "source_fingerprint": f"quality-fp-{index}",
        "metrics": {"business_score": 60}, "evidence": {"source": "test"},
        "agent_trace": {},
    })
    return case_id


def _report(case_ids):
    return {
        "report_id": "report-" + "-".join(case_ids),
        "period_start": NOW.isoformat(), "period_end": NOW.isoformat(),
        "mode": "EMERGING", "status": "OK", "case_count": len(case_ids),
        "terminal_count": 0, "severity": "LOW", "summary": "Reviewed each case.",
        "findings": [], "positives": [], "data_gaps": [], "metrics": {},
        "fingerprint": "report-fp-" + "-".join(case_ids),
    }


def test_claim_is_atomic_across_connections_and_completion_is_idempotent(tmp_path):
    path = tmp_path / "quality.db"
    first = db.connect(path)
    db.init_db(first)
    second = db.connect(path)
    db.init_db(second)
    ids = [_case(first, index) for index in range(3)]
    batch, rows = quality_queue.claim(first, limit=2, now=NOW)
    other_batch, other_rows = quality_queue.claim(second, limit=2, now=NOW)
    assert {row["case_id"] for row in rows}.isdisjoint(
        {row["case_id"] for row in other_rows})
    assert len(rows) == 2 and len(other_rows) == 1
    reviews = [{"case_id": row["case_id"], "verdict": "NO_ISSUE",
                "summary": "Evidence checked."} for row in rows]
    report_id, created = quality_queue.complete(first, batch, _report(
        [row["case_id"] for row in rows]), reviews, now=NOW)
    assert created and report_id
    assert first.execute("SELECT COUNT(*) FROM quality_case_reviews").fetchone()[0] == 2
    assert first.execute("SELECT COUNT(*) FROM quality_mode_reports").fetchone()[0] == 1
    assert first.execute("SELECT COUNT(*) FROM quality_evaluation_cases "
                         "WHERE status='ANALYZED'").fetchone()[0] == 2
    assert quality_queue.claim(second, limit=2, now=NOW)[1] == []
    assert set(ids) == {row[0] for row in first.execute(
        "SELECT case_id FROM quality_evaluation_cases")}
    first.close()
    second.close()


def test_malformed_case_is_blocked_without_blocking_neighbor():
    conn = db.connect(":memory:")
    db.init_db(conn)
    _case(conn, 1)
    _case(conn, 2)
    conn.execute("UPDATE quality_evaluation_cases SET evidence_json='not-json' "
                 "WHERE case_id='emerging-1'")
    conn.commit()
    batch, rows = quality_queue.claim(conn, limit=2, now=NOW)
    assert batch and [row["case_id"] for row in rows] == ["emerging-2"]
    bad = conn.execute("SELECT status,last_error_class FROM quality_evaluation_cases "
                       "WHERE case_id='emerging-1'").fetchone()
    assert tuple(bad) == ("REVIEW_BLOCKED", "PERMANENT")
    assert conn.execute("SELECT COUNT(*) FROM quality_case_attempts").fetchone()[0] == 2
    conn.close()


def test_failed_case_retries_with_backoff_then_requires_manual_review():
    conn = db.connect(":memory:")
    db.init_db(conn)
    _case(conn, 1)
    for attempt in range(quality_queue.MAX_ATTEMPTS):
        point = NOW + timedelta(hours=attempt * 3)
        batch, rows = quality_queue.claim(conn, limit=4, now=point)
        assert len(rows) == 1
        quality_queue.release(conn, batch, error_class="MODEL_OUTPUT",
                              error="schema mismatch", now=point)
    row = conn.execute("SELECT status,attempt_count,last_error FROM "
                       "quality_evaluation_cases").fetchone()
    assert tuple(row) == ("REVIEW_BLOCKED", 4, "schema mismatch")
    assert quality_queue.claim(conn, limit=4, now=NOW + timedelta(days=2))[1] == []
    conn.close()


def test_incomplete_reviews_cannot_commit_report_or_close_cases():
    conn = db.connect(":memory:")
    db.init_db(conn)
    _case(conn, 1)
    _case(conn, 2)
    batch, rows = quality_queue.claim(conn, limit=2, now=NOW)
    try:
        quality_queue.complete(conn, batch, _report([r["case_id"] for r in rows]),
                               [{"case_id": "emerging-1", "verdict": "NO_ISSUE",
                                 "summary": "Only one checked."}], now=NOW)
    except ValueError:
        pass
    else:
        raise AssertionError("partial review must be rejected")
    assert conn.execute("SELECT COUNT(*) FROM quality_mode_reports").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM quality_case_reviews").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM quality_evaluation_cases "
                        "WHERE status='ANALYZED'").fetchone()[0] == 0
    conn.close()


def test_raw_and_actionable_counts_survive_restart_without_false_audits(tmp_path):
    path = tmp_path / "quality.db"
    conn = db.connect(path)
    db.init_db(conn)
    for index in range(6):
        _case(conn, index)
    conn.execute(
        """INSERT INTO quality_rationalization_runs
           (run_id,created_at,rule_version,source_count,source_hash,
            sample_population,sample_selected,summary_json)
           VALUES ('r1',?,'v1',5,'hash',2,1,'{}')""", (NOW.isoformat(),))
    for index, disposition, selected in (
            (0, "MUST_REVIEW", 0), (1, "SAMPLE_REVIEW", 1),
            (2, "SAMPLE_REVIEW", 0), (3, "ARCHIVED_LEGACY", 0),
            (4, "DUPLICATE_NO_LLM", 0)):
        conn.execute(
            """INSERT INTO quality_case_dispositions
               (case_id,run_id,disposition,reason,sample_selected,
                source_fingerprint,rationalization_version,rationalized_at)
               VALUES (?,'r1',?,'test',?,'hash','v1',?)""",
            (f"emerging-{index}", disposition, selected, NOW.isoformat()))
    conn.commit()
    conn.close()

    conn = db.connect(path)
    before = quality_queue.metrics(conn, now=NOW)
    assert before["raw_unresolved"] == 6
    assert before["actionable_review_pending"] == 3
    assert before["claimable_now"] == 3
    assert before["must_review_pending"] == 1
    assert before["sample_review_selected"] == 1
    assert before["sample_review_deferred"] == 1
    assert before["archived_legacy"] == 1
    batch, rows = quality_queue.claim(conn, limit=6, now=NOW)
    assert {row["case_id"] for row in rows} == {
        "emerging-0", "emerging-1", "emerging-5"}
    leased = quality_queue.metrics(conn, now=NOW)
    assert leased["in_progress"] == 3
    assert leased["claimable_now"] == 0
    assert leased["audited_attested"] == 0
    quality_queue.complete(
        conn, batch, _report([row["case_id"] for row in rows]),
        [{"case_id": row["case_id"], "verdict": "NO_ISSUE",
          "summary": "Checked."} for row in rows], now=NOW)
    after = quality_queue.metrics(conn, now=NOW)
    assert after["raw_unresolved"] == 3
    assert after["actionable_review_pending"] == 0
    assert after["audited_attested"] == 3
    assert conn.execute("SELECT COUNT(*) FROM quality_case_dispositions").fetchone()[0] == 5
    conn.close()


def test_health_degraded_reason_is_old_actionable_backlog_not_report_status():
    conn = db.connect(":memory:")
    db.init_db(conn)
    _case(conn, 1, created=NOW - timedelta(days=8))
    conn.execute(
        """INSERT INTO scheduler_job_health
           (job_name,last_success_at) VALUES ('quality_emerging_auditor',?)""",
        (NOW.isoformat(),))
    cfg = SimpleNamespace(quality_oversight_cfg={
        "enabled": True, "modes": {"emerging": {}},
        "schedules": {"emerging": {"enabled": True}}})
    health = quality_queue.health(cfg, conn, now=NOW)
    assert health["operational_status"] == "DEGRADED"
    assert health["operational_reason"] == "ACTIONABLE_CASE_OLDER_THAN_7_DAYS"
    conn.close()
