from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from services import db, eit_paper_pilot


NOW = datetime(2026, 10, 15, 13, 45, tzinfo=timezone.utc)


def _fixture(*, source="APScheduler", age_hours=12, mutation=None):
    conn = db.connect(":memory:")
    db.init_db(conn)
    policy = {"enabled": True, "shadow_only": True, "eit_capital_enabled": False,
              "intake": {"min_business_score": 58},
              "paper_pilot": {"version": "EIT-PAPER-PILOT-v1.0.3"}}
    cfg = SimpleNamespace(emerging_inflection_trading_cfg=policy)
    start = NOW - timedelta(hours=age_hours)
    finish = start + timedelta(seconds=20)
    result = {"run_id": 1, "status": "PAPER_POLICY_MISMATCH",
              "paper_pilot_active": False, "automatic_trades": 0,
              "capital_permission": "NONE", "policy_snapshot": policy,
              "candidates": [{"ticker": "TEST", "status": "VALIDATION_PENDING"}]}
    conn.execute(
        "INSERT INTO eit_runs(id,kind,started_at,completed_at,status,details_json) "
        "VALUES(1,'INTAKE',?,?,'OK',?)",
        ((start + timedelta(seconds=1)).isoformat(),
         (finish - timedelta(seconds=1)).isoformat(), json.dumps(result)),
    )
    if mutation:
        mutation(result, conn)
    conn.execute(
        """INSERT INTO scheduler_invocation_receipts(job_name,invocation_source,
           actual_at,completed_at,status,candidates_read,result_json)
           VALUES('eit_shadow_intake',?,?,?,'PAPER_POLICY_MISMATCH',1,?)""",
        (source, start.isoformat(), finish.isoformat(), json.dumps(result)),
    )
    conn.commit()
    return cfg, conn


def test_completed_blocked_paper_receipt_proves_research_not_trading_permission():
    cfg, conn = _fixture()
    before = conn.execute("SELECT details_json FROM eit_runs").fetchone()[0]
    result = eit_paper_pilot.recent_intake_readiness(cfg, conn, NOW)
    assert result == {"ready": True, "receipt_id": 1, "eit_run_id": 1,
                      "original_status": "PAPER_POLICY_MISMATCH",
                      "reason": "COMPLETED_RESEARCH_WITH_PAPER_PERMISSION_BLOCKED"}
    assert conn.execute("SELECT status FROM scheduler_invocation_receipts").fetchone()[0] == "PAPER_POLICY_MISMATCH"
    assert conn.execute("SELECT details_json FROM eit_runs").fetchone()[0] == before
    assert conn.execute("SELECT COUNT(*) FROM eit_shadow_positions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0
    conn.close()


@pytest.mark.parametrize("source,age", [("MANUAL", 12), ("APScheduler", 49),
                                      ("APScheduler", -1)])
def test_manual_stale_or_future_receipt_cannot_qualify(source, age):
    cfg, conn = _fixture(source=source, age_hours=age)
    assert not eit_paper_pilot.recent_intake_readiness(cfg, conn, NOW)["ready"]
    conn.close()


@pytest.mark.parametrize("defect", ["missing_link", "failed_link", "unrecorded_payload",
                                  "order", "permission", "policy", "candidate_count"])
def test_blocked_receipt_requires_successful_matching_safe_research(defect):
    def mutate(result, conn):
        if defect == "missing_link":
            result["run_id"] = 900
        elif defect == "failed_link":
            conn.execute("UPDATE eit_runs SET status='ERROR'")
        elif defect == "unrecorded_payload":
            result["candidates"][0]["status"] = "ARMED"
        elif defect == "order":
            result["automatic_trades"] = 1
        elif defect == "permission":
            result["capital_permission"] = "REAL"
        elif defect == "policy":
            result["policy_snapshot"] = {"enabled": True}
        elif defect == "candidate_count":
            result["candidates"] = []

    cfg, conn = _fixture(mutation=mutate)
    assert not eit_paper_pilot.recent_intake_readiness(cfg, conn, NOW)["ready"]
    conn.close()


def test_malformed_receipt_fails_closed_without_losing_other_checks():
    cfg, conn = _fixture()
    conn.execute("UPDATE scheduler_invocation_receipts SET result_json='not-json'")
    assert not eit_paper_pilot.recent_intake_readiness(cfg, conn, NOW)["ready"]
    conn.close()


def _misbound_fact():
    return {"evidence_id": "historical-pipr-macos", "ticker": "PIPR",
            "metric": "acquisition", "field_state": "AVAILABLE",
            "source_document": "https://en.wikipedia.org/wiki/MacOS",
            "source_span": "acquisition of NeXT", "source_tier": "TIER_2",
            "value": {"target": "NeXT"}, "source_timestamp": "2001-09-30T19:34:54Z",
            "metadata": {"entity_validation": {"status": "PASS",
                         "reason": "issuer_name_in_content",
                         "matched_terms": ["companies"], "source_tier": "TIER_3"}}}


def test_generic_legal_word_is_not_issuer_evidence_but_specific_name_is():
    from services import emerging_research_integrity as integrity

    row = _misbound_fact()
    assert not integrity.issuer_binding_usable(row)
    assert integrity.available([row], "acquisition") == []
    row["metadata"]["entity_validation"]["matched_terms"] = ["Piper Sandler", "companies"]
    assert integrity.issuer_binding_usable(row)


def test_known_misbound_fact_is_excluded_from_actual_agent_payload_not_history():
    from services.agents.emerging_common import research_payload

    cfg = SimpleNamespace(emerging_discovery_cfg={})
    row = _misbound_fact()
    pack = {"ticker": "PIPR", "as_of": NOW.isoformat(), "evidence_registry": [row]}
    before = json.dumps(pack, sort_keys=True)
    result = research_payload(cfg, pack)
    assert result["evidence_registry"] == []
    assert result["candidate_pack"]["evidence_summary"]["excluded_issuer_binding_ids"] == [row["evidence_id"]]
    assert "NeXT" not in json.dumps(result)
    assert json.dumps(pack, sort_keys=True) == before


def test_eit_validation_cannot_use_known_misbound_source():
    from services import emerging_inflection_trading as eit

    row = _misbound_fact()
    result = eit.validate_inflection({"candidate": {"candidate_pack": {"evidence_registry": [row]}}})
    assert row["source_document"] not in result["attempted_sources"]
    assert row["evidence_id"] not in result["evidence_ids"]
    assert result["status"] != "VALIDATED"


def test_old_assessment_citing_misbound_evidence_requires_reassessment():
    from services import emerging_inflection_trading as eit

    row = _misbound_fact()
    result = eit.validate_inflection({"candidate": {"evidence_ids": [row["evidence_id"]],
                                    "candidate_pack": {"evidence_registry": [row]}}})
    assert "cited issuer evidence binding failed" in result["missing_critical_evidence"]
    assert row["evidence_id"] not in result["evidence_ids"]
    assert result["status"] != "VALIDATED"


def test_registry_metadata_json_has_same_binding_guard():
    from services import emerging_research_integrity as integrity

    row = _misbound_fact()
    row["metadata_json"] = json.dumps(row.pop("metadata"))
    assert not integrity.issuer_binding_usable(row)
    row["metadata_json"] = "invalid-json"
    assert not integrity.issuer_binding_usable(row)


def test_simplified_upgrade_only_allows_exact_reviewed_binding_correction(monkeypatch):
    policy = {"paper_pilot": {"version": "EIT-PAPER-PILOT-v1.0.3"},
              "shadow_fill": {"version": "eit-next-observation-simplified-v1",
                              "adverse_slippage_bps": 0}}
    cfg = SimpleNamespace(root=Path(__file__).resolve().parents[1],
                          strategy={"emerging_inflection_trading": policy})
    current = eit_paper_pilot.policy_manifest(cfg)
    old = json.loads(json.dumps(current))
    old["file_hashes"].pop("services/scheduler.py")
    old["version"] = "EIT-PAPER-PILOT-v1.0.2"
    old["execution_model_hash"] = eit_paper_pilot._digest(
        {"version": "eit-next-observation-adverse-v1", "adverse_slippage_bps": 10})
    old["file_hashes"]["services/emerging_research_integrity.py"] = (
        "909317ba7c90ff7f2503f20f124b8da95eaed3ae32b0c0d32312124f725d7607")
    old["file_hashes"]["services/agents/emerging_common.py"] = (
        "4256a652d4e47adb9a36a56afb5303d687b6aec9683e95d362469788a2e57752")
    old["manifest_hash"] = eit_paper_pilot._digest(
        {key: value for key, value in old.items() if key != "manifest_hash"})
    monkeypatch.setattr(eit_paper_pilot, "SIMPLIFIED_PRIOR_MANIFEST_HASH", old["manifest_hash"])
    previous = {"version": old["version"], "manifest_hash": old["manifest_hash"], "manifest": old}
    assert eit_paper_pilot._compatible_prospective_upgrade(cfg, previous, current)[0]
    original_common = current["file_hashes"]["services/agents/emerging_common.py"]
    current["file_hashes"]["services/agents/emerging_common.py"] = "unreviewed-code"
    compatible, reason = eit_paper_pilot._compatible_prospective_upgrade(cfg, previous, current)
    assert not compatible and reason.startswith("UNREVIEWED_ISSUER_BINDING_CORRECTION:")
    current["file_hashes"]["services/agents/emerging_common.py"] = original_common
    current["file_hashes"]["services/scheduler.py"] = "unreviewed-scheduler"
    assert eit_paper_pilot._compatible_prospective_upgrade(cfg, previous, current) == (
        False, "UNREVIEWED_SCHEDULER_HANDOFF")
