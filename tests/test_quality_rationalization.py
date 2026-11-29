from datetime import datetime, timezone
import json

from services import db, quality_queue, quality_rationalization as q


NOW = datetime(2026, 10, 9, 15, 0, tzinfo=timezone.utc)


def _case(conn, suffix, *, entity="one", ticker="ONE", decision="WATCH",
          version="2.0", source="2026-09-20T12:00:00+00:00",
          evidence_ids=None, kind="DISCOVERY_PROCESS", metrics=None):
    db.save_quality_evaluation_case(conn, {
        "case_id": f"qc-{suffix}", "created_at": source, "mode": "EMERGING",
        "case_type": kind, "entity_type": "EMERGING_CANDIDATE", "entity_id": entity,
        "ticker": ticker, "classification": decision, "severity": "LOW",
        "source_as_of": source, "source_fingerprint": f"fp-{suffix}",
        "metrics": metrics or {"business_discovery_score": 65},
        "evidence": {"idea_type": "COMMERCIALIZATION", "primary_theme_id": "THEME",
                     "evidence_ids": evidence_ids or [],
                     "candidate_pack": {"version": version}},
        "agent_trace": {},
    })
    return f"qc-{suffix}"


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def test_strict_duplicate_and_changed_evidence_are_distinct():
    conn = _conn()
    _case(conn, "base", evidence_ids=["ev_a"])
    _case(conn, "same", source="2026-09-20T13:00:00+00:00", evidence_ids=["ev_a"])
    _case(conn, "new", source="2026-09-20T14:00:00+00:00", evidence_ids=["ev_b"])
    result = q.census(conn, now=NOW)
    assert result["cases"]["qc-same"]["disposition"] == "DUPLICATE_NO_LLM"
    assert result["cases"]["qc-same"]["canonical_case_id"] == "qc-base"
    assert result["cases"]["qc-base"]["disposition"] == "MUST_REVIEW"
    assert result["cases"]["qc-new"]["disposition"] != "DUPLICATE_NO_LLM"
    conn.close()


def test_later_drop_only_supersedes_same_research_question_without_outcome():
    conn = _conn()
    _case(conn, "watch", evidence_ids=["ev_a"])
    _case(conn, "drop", decision="DROP", source="2026-10-06T12:00:00+00:00",
          version="2.2", evidence_ids=["ev_b"])
    _case(conn, "other", entity="other", ticker="OTHER", source="2026-09-20T12:00:00+00:00")
    result = q.census(conn, now=NOW)
    assert result["cases"]["qc-watch"]["disposition"] == "SUPERSEDED_NO_LLM"
    assert result["cases"]["qc-watch"]["superseded_by"] == "qc-drop"
    assert result["cases"]["qc-drop"]["disposition"] == "MUST_REVIEW"
    conn.close()


def test_legacy_preserved_and_outcome_must_review():
    conn = _conn()
    _case(conn, "legacy", version="1.1", evidence_ids=[])
    _case(conn, "new", source="2026-10-06T12:00:00+00:00",
          evidence_ids=["ev_new"])
    _case(conn, "outcome", entity="two", ticker="TWO", decision="EVALUATED",
          kind="ATTRIBUTION", metrics={"price_change_pct": 32.0})
    result = q.census(conn, now=NOW)
    assert result["cases"]["qc-legacy"]["disposition"] == "ARCHIVED_LEGACY"
    assert result["cases"]["qc-outcome"]["disposition"] == "MUST_REVIEW"
    assert conn.execute("SELECT status FROM quality_evaluation_cases WHERE case_id='qc-legacy'").fetchone()[0] == "PENDING"
    conn.close()


def test_apply_is_idempotent_and_only_actionable_cases_can_be_claimed():
    conn = _conn()
    _case(conn, "legacy", version="1.1")
    _case(conn, "new", source="2026-10-06T12:00:00+00:00", evidence_ids=["ev_new"])
    _case(conn, "must", entity="two", ticker="TWO", decision="DROP",
          source="2026-10-07T12:00:00+00:00", evidence_ids=["ev_drop"])
    before = q.census(conn, now=NOW)
    first = q.apply(conn, now=NOW, expected_source_hash=before["source_hash"])
    second = q.apply(conn, now=NOW, expected_source_hash=before["source_hash"])
    assert first["inserted"] == 3 and second["inserted"] == 0
    assert q.census(conn, now=NOW)["cases"]["qc-new"]["sample_selected"] == before["cases"]["qc-new"]["sample_selected"]
    assert conn.execute("SELECT COUNT(*) FROM quality_case_reviews").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM quality_evaluation_cases WHERE status='ANALYZED'").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM quality_evaluation_cases").fetchone()[0] == 3
    batch, rows = quality_queue.claim(conn, limit=3, now=NOW)
    assert batch and "qc-must" in {row["case_id"] for row in rows}
    assert "qc-legacy" not in {row["case_id"] for row in rows}
    conn.close()


def test_sample_selection_reproducible_and_no_fabricated_core_eit_changes():
    conn = _conn()
    for index in range(40):
        _case(conn, f"sample-{index}", entity=f"entity-{index}", ticker=f"T{index}",
              source=f"2026-09-2{index % 9}T12:00:00+00:00")
    before_core = conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0]
    before_eit = conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0]
    first = q.census(conn, now=NOW)
    second = q.census(conn, now=NOW)
    assert first["sample_selected"] == second["sample_selected"]
    assert {key for key, value in first["cases"].items() if value["sample_selected"]} == {
        key for key, value in second["cases"].items() if value["sample_selected"]}
    q.apply(conn, now=NOW)
    assert conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == before_core
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == before_eit
    assert conn.execute("SELECT COUNT(*) FROM quality_evaluation_cases WHERE status='ANALYZED'").fetchone()[0] == 0
    conn.close()


def test_later_full_run_drop_is_must_review_not_assumed_superseded():
    conn = _conn()
    _case(conn, "watch", entity="conflict", ticker="CONFLICT")
    conn.execute(
        """INSERT INTO emerging_discovery_runs
           (created_at,stage,as_of,status,stats_json,fingerprint)
           VALUES (?,'full',?,'ok',?,?)""",
        ("2026-10-06T12:00:00+00:00", "2026-10-06T12:00:00+00:00",
         json.dumps({"candidate_decisions": [
             {"ticker": "CONFLICT", "decision": "DROP"}]}), "run-conflict"),
    )
    result = q.census(conn, now=NOW)
    assert result["cases"]["qc-watch"]["disposition"] == "MUST_REVIEW"
    assert "full-run DROP" in result["cases"]["qc-watch"]["reason"]
    conn.close()


def test_manual_reopen_preserves_disposition_history():
    conn = _conn()
    _case(conn, "legacy", version="1.1")
    _case(conn, "new", source="2026-10-06T12:00:00+00:00", evidence_ids=["ev_new"])
    q.apply(conn, now=NOW)
    q.reopen(conn, "qc-legacy", "new independent evidence", now=NOW)
    disposition = conn.execute(
        "SELECT disposition FROM quality_case_dispositions WHERE case_id='qc-legacy'").fetchone()[0]
    history = list(conn.execute(
        "SELECT previous_disposition,new_disposition FROM quality_case_disposition_events "
        "WHERE case_id='qc-legacy' ORDER BY id"))
    assert disposition == "MUST_REVIEW"
    assert [tuple(row) for row in history] == [
        (None, "ARCHIVED_LEGACY"), ("ARCHIVED_LEGACY", "MUST_REVIEW")]
    assert conn.execute("SELECT status FROM quality_evaluation_cases "
                        "WHERE case_id='qc-legacy'").fetchone()[0] == "PENDING"
    conn.close()


def test_measured_outcome_precedes_ordinary_must_review():
    conn = _conn()
    _case(conn, "drop", decision="DROP")
    _case(conn, "outcome", entity="other", ticker="OTHER", decision="EVALUATED",
          kind="ATTRIBUTION", source="2026-09-29T12:00:00+00:00")
    q.apply(conn, now=NOW)
    _, rows = quality_queue.claim(conn, limit=1, now=NOW)
    assert [row["case_id"] for row in rows] == ["qc-outcome"]
    conn.close()


def test_malformed_nested_payload_isolated_from_other_cases():
    conn = _conn()
    _case(conn, "bad")
    _case(conn, "good", entity="other", ticker="OTHER")
    conn.execute("UPDATE quality_evaluation_cases SET evidence_json=? WHERE case_id='qc-bad'",
                 (json.dumps({"candidate_pack": "malformed"}),))
    result = q.census(conn, now=NOW)
    assert result["pending_total"] == 2
    assert result["cases"]["qc-bad"]["disposition"] == "REVIEW_BLOCKED"
    assert result["cases"]["qc-good"]["disposition"] == "SAMPLE_REVIEW"
    conn.close()


def test_active_claim_is_never_archived_mid_review():
    conn = _conn()
    _case(conn, "legacy", version="1.1")
    _case(conn, "new", source="2026-10-06T12:00:00+00:00", evidence_ids=["ev_new"])
    conn.execute("UPDATE quality_evaluation_cases SET claimed_by='batch', "
                 "lease_until='2026-10-09T15:10:00+00:00' WHERE case_id='qc-legacy'")
    result = q.census(conn, now=NOW)
    assert result["cases"]["qc-legacy"]["disposition"] == "MUST_REVIEW"
    conn.close()


def test_new_full_drop_promotes_frozen_sample_without_rewriting_source():
    conn = _conn()
    _case(conn, "watch", entity="conflict", ticker="CONFLICT")
    q.apply(conn, now=NOW)
    assert conn.execute("SELECT disposition FROM quality_case_dispositions "
                        "WHERE case_id='qc-watch'").fetchone()[0] == "SAMPLE_REVIEW"
    original = conn.execute("SELECT evidence_json,status FROM quality_evaluation_cases "
                            "WHERE case_id='qc-watch'").fetchone()
    conn.execute(
        """INSERT INTO emerging_discovery_runs
           (created_at,stage,as_of,status,stats_json,fingerprint)
           VALUES (?,'full',?,'ok',?,?)""",
        ("2026-10-06T12:00:00+00:00", "2026-10-06T12:00:00+00:00",
         json.dumps({"candidate_decisions": [
             {"ticker": "CONFLICT", "decision": "DROP"}]}), "new-full-drop"),
    )
    assert q.promote_new_priorities(conn, now=NOW) == 1
    assert conn.execute("SELECT disposition FROM quality_case_dispositions "
                        "WHERE case_id='qc-watch'").fetchone()[0] == "MUST_REVIEW"
    assert tuple(conn.execute("SELECT evidence_json,status FROM quality_evaluation_cases "
                              "WHERE case_id='qc-watch'").fetchone()) == tuple(original)
    conn.close()
