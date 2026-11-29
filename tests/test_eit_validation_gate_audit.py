from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from services import db
from services import eit_validation_gate_audit as audit


NOW = datetime(2026, 10, 12, 15, 45, tzinfo=timezone.utc)


def _state(*, change="YES", fcf=-10_000_000, debt=40_000_000,
           financing_block=False, severe=None, expectations="INSUFFICIENT_DATA"):
    return {
        "state": "CURRENT",
        "candidate": {
            "decision": "WATCH", "issuer_id": "issuer", "evidence_ids": ["ev1"],
            "discovery_review": {"business_change": change, "grounding": {"status": "PASS"}},
            "analyst_review": {"thesis": "Documented operating change", "fallback": False},
            "candidate_pack": {"deterministic": {
                "hard_blockers": (["ANTI_SHITCO_OR_FINANCING_BLOCK"] if financing_block else []),
                "anti_shitco": {"flags": [{"flag": severe}] if severe else [],
                                "hard_stop_flags": ["GOING_CONCERN"]},
                "financing_and_dilution": {
                    "hard_block": financing_block,
                    "latest": {"cash": 30_000_000, "debt": debt, "free_cash_flow": fcf},
                },
                "deep_research_dossier": {
                    "business_model": "OPERATING_COMPANY",
                    "valuation_and_peers": {"status": expectations},
                },
            }},
        },
    }


def _control(*missing):
    return {"missing_critical_evidence": list(missing)}


def test_verified_insolvency_remains_a_hard_block():
    result = audit._risk_aware(
        _state(), _control(), {"observations": [{"kind": "hard_financial_event",
                        "status": "VERIFIED", "as_of": "2026-09-01", "source": "https://sec.gov/x"}]})
    assert result["financial_eligibility"] == "HARD_BLOCK"
    assert "TRUE_FINANCIAL_HARD_BLOCK" in result["risk_codes"]
    assert result["decision"] != "VALIDATION_QUALIFIED_SHADOW"


def test_text_flag_is_conservative_but_not_mislabeled_as_verified_insolvency():
    result = audit._risk_aware(_state(severe="GOING_CONCERN"), _control(), {})
    assert result["financial_eligibility"] == "HARD_BLOCK"
    assert "HARD_RISK_SIGNAL_REQUIRES_VERIFICATION" in result["risk_codes"]
    assert "TRUE_FINANCIAL_HARD_BLOCK" not in result["risk_codes"]


def test_negative_quarterly_fcf_and_credit_do_not_prove_insolvency():
    state = _state(financing_block=True)
    primary = {"observations": [{"kind": "committed_liquidity", "as_of": "2026-06-30",
                                "source": "https://sec.gov/x", "value_usd": 150_000_000}]}
    result = audit._risk_aware(state, _control("expectations unverified"), primary)
    assert result["financial_eligibility"] == "ELEVATED_UNRESOLVED"
    assert "FINANCIAL_MODEL_ERROR" in result["risk_codes"]
    assert "TRUE_FINANCIAL_HARD_BLOCK" not in result["risk_codes"]
    assert result["decision"] == "RESEARCH_INCOMPLETE_SHADOW"


def test_missing_debt_is_not_zero_and_post_period_event_needs_reconciliation():
    missing = audit._risk_aware(_state(debt=None), _control(), {})
    assert missing["financial_eligibility"] == "DATA_INCOMPLETE"
    post_event = audit._risk_aware(_state(fcf=20_000_000), _control(), {
        "observations": [{"kind": "post_period_capital_event", "as_of": "2026-08-18",
                          "source": "https://sec.gov/x"}]})
    assert post_event["financial_eligibility"] == "DATA_INCOMPLETE"


def test_acquisition_and_cash_distortion_are_not_organic_growth_or_adjusted_fcf():
    result = audit._risk_aware(_state(financing_block=True),
                               _control("organic_vs_acquired_growth unverified"), {
        "observations": [
            {"kind": "acquisition_distortion", "as_of": "2026-06-30", "source": "https://sec.gov/a"},
            {"kind": "working_capital_distortion", "as_of": "2026-06-30", "source": "https://sec.gov/b"},
        ]})
    assert "ACQUISITION_DISTORTION" in result["risk_codes"]
    assert "TEMPORARY_CASH_DISTORTION" in result["risk_codes"]
    assert "organic_vs_acquired_growth unverified" in result["remaining_critical"]
    assert result["decision"] != "VALIDATION_QUALIFIED_SHADOW"
    without_control_gap = audit._risk_aware(_state(fcf=10_000_000), _control(), {
        "observations": [{"kind": "acquisition_distortion", "as_of": "2026-06-30",
                          "source": "https://sec.gov/a"}]})
    assert "organic_vs_acquired_growth unverified" in without_control_gap["remaining_critical"]


def test_valuation_is_separate_from_solvency_and_s_is_negative_control():
    valued = audit._risk_aware(_state(expectations="EXPENSIVE", fcf=10_000_000),
                               _control(), {})
    assert "VALUATION_CONCERN" in valued["risk_codes"]
    assert valued["financial_eligibility"] == "NO_HARD_BLOCK_IDENTIFIED"
    sentinel = audit._risk_aware(_state(change="NO", fcf=-10_000_000), _control(), {})
    assert sentinel["business_thesis"] == "NOT_CONFIRMED"
    assert sentinel["decision"] == "BUSINESS_NOT_CONFIRMED"


def test_primary_classification_conflict_cannot_become_qualified():
    result = audit._risk_aware(_state(fcf=10_000_000), _control(), {
        "observations": [{"kind": "classification_conflict", "as_of": "2026-06-30",
                          "source": "https://sec.gov/x"}]})
    assert result["classification_status"] == "CONFLICT"
    assert result["decision"] != "VALIDATION_QUALIFIED_SHADOW"


def test_shadow_keeps_evidence_and_liquidity_intake_floors():
    control = _control()
    control["intake_reasons"] = ["EVIDENCE_QUALITY_SCORE_BELOW_FLOOR",
                                 "LIQUIDITY_UNVERIFIED_OR_LOW"]
    result = audit._risk_aware(_state(fcf=10_000_000), control, {})
    assert result["business_thesis"] == "CONFIRMED"
    assert result["financial_eligibility"] == "NO_HARD_BLOCK_IDENTIFIED"
    assert result["decision"] != "VALIDATION_QUALIFIED_SHADOW"
    assert result["intake_quality_reasons"] == control["intake_reasons"]


def test_frozen_snapshot_rejects_future_or_unattributed_evidence():
    with pytest.raises(ValueError, match="after cutoff"):
        audit._snapshot(_state(), {"retrieved_on": "2026-10-12",
            "comparison_not_before": "2026-10-12T14:00:00+00:00", "observations": [
            {"kind": "committed_liquidity", "as_of": "2026-10-13", "source": "https://sec.gov/x"}]},
            NOW.isoformat())
    with pytest.raises(ValueError, match="provenance"):
        audit._snapshot(_state(), {"retrieved_on": "2026-10-12",
            "comparison_not_before": "2026-10-12T14:00:00+00:00", "observations": [
            {"kind": "committed_liquidity", "as_of": "2026-10-11"}]}, NOW.isoformat())
    with pytest.raises(ValueError, match="retrieved after cutoff"):
        audit._snapshot(_state(), {"retrieved_on": "2026-10-13",
            "comparison_not_before": "2026-10-13T00:00:00+00:00", "observations": [
            {"kind": "committed_liquidity", "as_of": "2026-06-30", "source": "https://sec.gov/x"}]},
            NOW.isoformat())
    with pytest.raises(ValueError, match="retrieved after cutoff"):
        audit._snapshot(_state(), {"retrieved_on": "2026-10-12",
            "comparison_not_before": "2026-10-12T16:00:00+00:00", "observations": [
            {"kind": "committed_liquidity", "as_of": "2026-06-30", "source": "https://sec.gov/x"}]},
            NOW.isoformat())


def test_stratified_cohort_is_deterministic_and_ignores_future_prices():
    rows = []
    for i in range(4):
        for stratum in audit.STRATA:
            score, evidence, decision = {
                "financial_reject": (60, 75, "DROP"),
                "high_score": (70, 75, "WATCH"),
                "near_threshold": (60, 75, "WATCH"),
                "evidence_incomplete": (51, 40, "WATCH"),
                "negative_control": (20, 75, "WATCH"),
            }[stratum]
            ticker = f"{stratum}_{i}"
            rows.append({"ticker": ticker, "issuer_id": ticker, "updated_at": NOW.isoformat(),
                         "decision": decision, "business_discovery_score": score,
                         "evidence_quality_score": evidence,
                         "pack": {"deterministic": {"hard_blockers": [], "change_detector": {"score": score}},
                                  "research_completeness": {"score": 70}},
                         "future_return_pct": i * 100})
    first = audit.select_cohort(rows)
    for row in rows:
        row["future_return_pct"] = -999
    assert first == audit.select_cohort(rows)
    assert len(first) == 20
    assert len({ticker for ticker, _ in first}) == 20


def test_high_score_stratum_keeps_confirmed_change_in_sample():
    rows = []
    for ticker, confirmed, stamp in (
            ("RECENT", False, "2026-10-12T12:00:00+00:00"),
            ("CONFIRMED", True, "2026-10-01T12:00:00+00:00")):
        rows.append({"ticker": ticker, "issuer_id": ticker, "updated_at": stamp,
                     "decision": "WATCH", "business_discovery_score": 70,
                     "evidence_quality_score": 75,
                     "discovery_review": {"business_change": "YES" if confirmed else "UNCLEAR",
                                          "grounding": {"status": "PASS"}},
                     "pack": {"deterministic": {"hard_blockers": []},
                              "research_completeness": {"score": 70}}})
    assert audit.select_cohort(rows, per_stratum=1)[0] == ("CONFIRMED", "high_score")


def test_run_reads_production_only_and_freezes_immutable_shadow(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "_primary_sources", lambda: {})
    source_path = tmp_path / "production.db"
    sidecar_path = tmp_path / "shadow.db"
    conn = db.connect(source_path)
    db.init_db(conn)
    conn.execute("INSERT INTO holdings (ticker,quantity,avg_price,mode,updated_at) VALUES (?,?,?,?,?)",
                 ("CORE", 1, 10, "core", NOW.isoformat()))
    conn.commit()
    before = audit._safety_hash(conn)
    conn.close()
    cfg = SimpleNamespace(db_path=source_path, strategy={"emerging_inflection_trading": {}},
                          emerging_inflection_trading_cfg={})
    result = audit.run(cfg, now=NOW, sidecar_path=sidecar_path)
    assert result["cohort_count"] == 5
    assert result["snapshot_hash_ok"] is True
    assert result["cost"]["agent_calls"] == 0
    assert result["cost"]["incremental_paid_cost_usd"] == 0
    check = db.connect(source_path)
    assert audit._safety_hash(check) == before
    assert check.execute("SELECT count(*) FROM emerging_candidates").fetchone()[0] == 0
    assert check.execute("SELECT count(*) FROM eit_candidates").fetchone()[0] == 0
    check.close()
    shadow = sqlite3.connect(sidecar_path)
    with pytest.raises(sqlite3.IntegrityError, match="frozen case"):
        shadow.execute("UPDATE validation_cases SET ticker='X'")
    shadow.close()
