from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from services import eit_research_operational as research


NOW = datetime(2026, 10, 13, 0, 0, tzinfo=timezone.utc)


def _source(change: str = "YES", *, ticker: str = "TEST") -> dict:
    return {
        "ticker": ticker, "state": "CURRENT", "source_as_of": NOW.isoformat(),
        "screening": {"run_id": 1, "decision": "WATCH"},
        "candidate": {
            "ticker": ticker, "candidate_id": "ebd_1", "decision": "WATCH",
            "evidence_ids": ["ev_revenue", "ev_prior"],
            "thesis_fingerprint": "thesis_1",
            "discovery_review": {"business_change": change,
                                 "grounding": {"status": "PASS"},
                                 "deeper_research_required": False,
                                 "falsification_conditions": ["sales slow", "orders fall"]},
            "analyst_review": {"decision": "WATCH"},
            "candidate_pack": {
                "research_refresh": {"fingerprint": "research_1"},
                "evidence_registry": [
                    {"evidence_id": "ev_revenue", "field_state": "AVAILABLE",
                     "period": "2026-Q2"},
                    {"evidence_id": "ev_prior", "field_state": "AVAILABLE",
                     "period": "2025-Q2"},
                ],
                "deterministic": {"deep_research_dossier": {
                    "current_expectations": {"fields": {}},
                    "valuation_and_peers": {"values": {}},
                }, "financing_and_dilution": {"latest": {"cash": 50, "debt": 10}}},
            },
        },
    }


def test_observed_change_is_not_durable_or_investable_by_score_alone():
    result = research.assess(_source())
    assert result["business_inflection"] == "CONFIRMED_OBSERVED_CHANGE"
    assert result["financial_eligibility"] == "FINANCIAL_REVIEW_REQUIRED"
    assert result["expectations_assessment"] == "EXPECTATIONS_DATA_INSUFFICIENT"
    assert result["production_permission"] == "NONE"
    assert result["technical_readiness"] == "NOT_AUTHORIZED_BY_THIS_ASSESSMENT"


def test_durable_requires_verified_bridge_and_comparable_periods():
    source = _source()
    source["candidate"]["candidate_pack"]["deterministic"][
        "deep_research_dossier"]["organic_acquisition_bridge"] = {"status": "VERIFIED"}
    assert research.assess(source)["business_inflection"] == "DURABLE_INFLECTION_SUPPORTED"
    source["candidate"]["candidate_pack"]["evidence_registry"][1]["period"] = "2026-Q2"
    assert research.assess(source)["business_inflection"] == "CONFIRMED_OBSERVED_CHANGE"


def test_negative_control_and_financial_hard_signal_remain_separate():
    source = _source("NO", ticker="S")
    source["candidate"]["candidate_pack"]["deterministic"]["hard_blockers"] = [
        "GOING_CONCERN"]
    result = research.assess(source)
    assert result["business_inflection"] == "INFLECTION_NOT_CONFIRMED"
    assert result["financial_eligibility"] == "FINANCIAL_EVIDENCE_INCOMPLETE"
    assert result["existing_hard_blockers"] == ["GOING_CONCERN"]


def test_post_balance_financing_blocks_clean_capital_assessment():
    source = _source(ticker="DIOD")
    source["candidate"]["candidate_pack"]["evidence_registry"].append({
        "evidence_id": "ev_convert", "metric": "post_period_capital_event",
        "field_state": "AVAILABLE", "period": "2026-08-18",
        "value": {"event_type": "CONVERTIBLE_NOTES_ISSUED"},
    })
    result = research.assess(source)
    assert result["financial_eligibility"] == "FINANCIAL_EVIDENCE_INCOMPLETE"
    assert result["post_balance_capital_event_ids"] == ["ev_convert"]
    assert result["production_permission"] == "NONE"


def test_append_only_fingerprint_dedupes_unchanged_research(tmp_path):
    path = tmp_path / "research.db"
    source = _source()
    first = research.record_batch(path, [source], observed_at=NOW)
    second = research.record_batch(path, [source], observed_at=NOW)
    assert first["new_assessments"] == 1
    assert second["new_assessments"] == 0
    assert research.status(path)["records"] == 1
    source["candidate"]["candidate_pack"]["research_refresh"]["fingerprint"] = "research_2"
    assert research.record_batch(path, [source], observed_at=NOW)["new_assessments"] == 1
    conn = sqlite3.connect(path)
    with pytest.raises(sqlite3.IntegrityError, match="frozen research"):
        conn.execute("UPDATE operational_research_assessments SET ticker='OTHER'")
    conn.close()
