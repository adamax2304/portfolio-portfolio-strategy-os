from __future__ import annotations

import copy
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from services import eit_research_decision as research
from services import emerging_inflection_trading as eit
from services.prices import Quote


CUTOFF = datetime(2026, 10, 12, 15, 46, 29, tzinfo=timezone.utc)
SOURCE = "https://example.com/issuer-10q"


def _state(change="YES", ticker="TEST"):
    return {"state": "CURRENT", "candidate": {
        "ticker": ticker, "evidence_ids": ["ev1"],
        "discovery_review": {"business_change": change, "grounding": {"status": "PASS"}},
        "candidate_pack": {"quote": {"market_cap": 1000, "price": 10,
            "market_as_of": "2026-10-09", "metadata_as_of": "2026-10-11T12:00:00+00:00",
            "metadata_source": "frozen_provider"}, "deterministic": {
                "deep_research_dossier": {"business_model": "OPERATING_COMPANY",
                    "current_expectations": {"status": "INSUFFICIENT_DATA", "fields": {}},
                    "valuation_and_peers": {"values": {"enterprise_value": {
                        "value": 1200, "period": "2026-10-09", "balance_sheet_period": "2026-06-30",
                        "comparison_basis": "MARKET_CAP_PLUS_VERIFIED_NET_DEBT"}}}}}}}}


def _guidance():
    return {"kind": "MANAGEMENT_GUIDANCE", "metric": "revenue", "period": "FY2026",
            "low": 900, "high": 1100, "basis": "COMPANY_OUTLOOK_NOT_CONSENSUS",
            "published_at": "2026-08-01", "source": SOURCE}


def _mock_gates(monkeypatch, *, financial="NO_HARD_BLOCK_IDENTIFIED"):
    monkeypatch.setattr(research.gate_audit, "_control", lambda cfg, state: {
        "research_decision": "RESEARCH_INCOMPLETE", "intake_allowed": False})
    monkeypatch.setattr(research.gate_audit, "_risk_aware", lambda state, control, primary: {
        "financial_eligibility": financial, "risk_codes": []})
    monkeypatch.setattr(research.gate_audit, "_primary_sources", lambda: {})


def test_two_stage_business_conclusion_does_not_require_consensus(monkeypatch):
    _mock_gates(monkeypatch)
    state = _state()
    frozen = {"ebd": state}
    original = copy.deepcopy(state)
    control = research.assess(None, frozen, [], [], "CONTROL", CUTOFF)
    fallback = research.assess(None, frozen, [], [], "FALLBACK_SHADOW", CUTOFF)
    assert not control["research_complete"]
    assert fallback["research_complete"]
    assert fallback["business_inflection"] == "BUSINESS_INFLECTION_CONFIRMED"
    assert fallback["expectations_assessment"] == "EXPECTATIONS_DATA_INSUFFICIENT"
    assert not fallback["validation_qualified"]
    assert state == original


def test_guidance_improves_context_but_is_not_consensus_or_positive_gap(monkeypatch):
    _mock_gates(monkeypatch)
    result = research.assess(None, {"ebd": _state()}, [], [_guidance()],
                             "FALLBACK_SHADOW", CUTOFF)
    assert result["expectations_assessment"] == "EXPECTATIONS_UNRESOLVED"
    assert result["internal_scenarios"]["source_type"] == "INTERNAL_SCENARIO_NOT_CONSENSUS"
    assert not result["validation_qualified"]
    assert result["technical_permission"] == "NONE"


def test_post_balance_acquisition_prevents_old_ev_being_current(monkeypatch):
    _mock_gates(monkeypatch)
    event = {"kind": "POST_BALANCE_EVENT", "event_date": "2026-08-27",
             "published_at": "2026-08-27", "source": SOURCE}
    result = research.assess(None, {"ebd": _state()}, [], [_guidance(), event],
                             "FALLBACK_SHADOW", CUTOFF)
    assert result["financial_eligibility"] == "FINANCIAL_EVIDENCE_INCOMPLETE"
    assert result["valuation"]["enterprise_value"] is None
    assert result["expectations_assessment"] == "EXPECTATIONS_DATA_INSUFFICIENT"


def test_verified_financial_hard_event_retains_block(monkeypatch):
    _mock_gates(monkeypatch)
    event = {"kind": "hard_financial_event", "status": "VERIFIED",
             "published_at": "2026-08-01", "source": SOURCE}
    result = research.assess(None, {"ebd": _state()}, [], [event],
                             "FALLBACK_SHADOW", CUTOFF)
    assert result["financial_eligibility"] == "FINANCIALLY_BLOCKED"
    assert not result["validation_qualified"]


def test_negative_control_not_promoted_by_valuation(monkeypatch):
    _mock_gates(monkeypatch)
    result = research.assess(None, {"ebd": _state("NO", "S")}, [], [_guidance()],
                             "FALLBACK_SHADOW", CUTOFF)
    assert result["business_inflection"] == "BUSINESS_INFLECTION_NOT_CONFIRMED"
    assert result["research_complete"]
    assert not result["validation_qualified"]


def test_acquired_growth_can_reverse_frozen_business_classification():
    bridge = {"kind": "ACQUISITION_GROWTH_BRIDGE", "lanteris_contribution_usd": 308.3,
              "reported_revenue_increase_usd": 280.1}
    original, _ = research._business(_state("YES", "LUNR"), [])
    recovered, reasons = research._business(_state("YES", "LUNR"), [bridge])
    assert original == "BUSINESS_INFLECTION_CONFIRMED"
    assert recovered == "BUSINESS_EVIDENCE_INCOMPLETE"
    assert "acquired" in reasons[0]


def test_four_cells_separate_policy_from_recovered_contradiction(monkeypatch):
    _mock_gates(monkeypatch)
    state = _state("YES", "LUNR")
    bridge = {"kind": "ACQUISITION_GROWTH_BRIDGE", "lanteris_contribution_usd": 308.3,
              "reported_revenue_increase_usd": 280.1, "published_at": "2026-08-13",
              "source": SOURCE}
    result = {cell: research.assess(None, {"ebd": state}, [],
                                    [bridge] if evidence == "RECOVERED" else [],
                                    policy, CUTOFF)
              for cell, evidence, policy in research.CELLS}
    assert not result["A"]["research_complete"]
    assert result["B"]["research_complete"]
    assert not result["C"]["research_complete"]
    assert not result["D"]["research_complete"]
    assert all(not value["validation_qualified"] for value in result.values())


def test_future_source_rejected_at_frozen_cutoff(monkeypatch):
    monkeypatch.setattr(research.expectations, "_primary_sources", lambda: {
        "TEST": {"retrieved_not_before": "2026-10-12T20:30:00+00:00",
                 "observations": [{**_guidance(), "published_at": "2026-10-13"}]}})
    monkeypatch.setattr(research, "_sources", lambda: {})
    with pytest.raises(ValueError, match="future evidence"):
        research._published_evidence("TEST", {}, CUTOFF, datetime(
            2026, 10, 12, 21, tzinfo=timezone.utc))


def test_recovered_evidence_cannot_predate_retrieval(monkeypatch):
    monkeypatch.setattr(research.expectations, "_primary_sources", lambda: {})
    monkeypatch.setattr(research, "_sources", lambda: {"TEST": {
        "issuer_id": "CIK:TEST", "retrieved_not_before": "2026-10-12T21:00:00+00:00",
        "observations": [_guidance()]}})
    frozen = {"ebd": {"candidate": {"issuer_id": "CIK:TEST"}}}
    with pytest.raises(ValueError, match="not available"):
        research._published_evidence("TEST", frozen, CUTOFF, datetime(
            2026, 10, 12, 20, tzinfo=timezone.utc))


def test_recovered_issuer_must_match_frozen_identity(monkeypatch):
    monkeypatch.setattr(research.expectations, "_primary_sources", lambda: {})
    monkeypatch.setattr(research, "_sources", lambda: {"TEST": {
        "issuer_id": "CIK:OTHER", "retrieved_not_before": "2026-10-12T20:00:00+00:00",
        "observations": [_guidance()]}})
    with pytest.raises(ValueError, match="issuer identity mismatch"):
        research._published_evidence("TEST", {"ebd": {"candidate": {
            "issuer_id": "CIK:TEST"}}}, CUTOFF, datetime(
            2026, 10, 12, 21, tzinfo=timezone.utc))


def test_positive_gap_requires_verified_comparable_market_model():
    state = _state()
    weak = {"kind": "MARKET_IMPLIED_EXPECTATIONS", "conclusion": "POSITIVE",
            "source": SOURCE, "published_at": "2026-08-01"}
    conclusion, _, _ = research._expectations(state, {"observations": [
        _guidance(), weak]}, CUTOFF)
    assert conclusion == "EXPECTATIONS_UNRESOLVED"


def test_stale_or_unsourced_market_cap_is_not_current_valuation():
    state = _state()
    quote = state["candidate"]["candidate_pack"]["quote"]
    quote["market_as_of"] = "2026-09-30"
    quote["metadata_source"] = None
    conclusion, valuation, reasons = research._expectations(
        state, {"observations": [_guidance()]}, CUTOFF)
    assert conclusion == "EXPECTATIONS_DATA_INSUFFICIENT"
    assert valuation["market_cap"] is None
    assert valuation["enterprise_value"] is None
    assert valuation["capital_structure"] == "STALE_OR_UNSOURCED_MARKET_VALUE"
    assert any("freshness" in reason for reason in reasons)


def test_research_handoff_is_diagnostic_only(monkeypatch):
    _mock_gates(monkeypatch)
    monkeypatch.setattr(research, "_expectations", lambda state, primary, cutoff: (
        "POSITIVE_EXPECTATIONS_GAP_SUPPORTED", {}, []))
    result = research.assess(None, {"ebd": _state()}, [], [], "FALLBACK_SHADOW", CUTOFF)
    assert result["validation_qualified"]
    assert result["technical_permission"] == "DIAGNOSTIC_ONLY"
    assert result["production_permission"] == "NONE"
    assert result["real_capital_permission"] == "DISABLED"


def test_sidecar_decision_rows_are_immutable(tmp_path):
    path = tmp_path / "shadow.db"
    conn = research._open_sidecar(path)
    with conn:
        conn.execute("INSERT INTO research_decision_runs VALUES (?,?,?,?,?,?,?,?)",
                     ("run", "2026-10-12", research.VERSION, "source", "2026-10-12", "safe", "facts", "{}"))
        conn.execute("INSERT INTO research_decision_cells VALUES (?,?,?,?,?,?,?,?)",
                     ("run", "TEST", "A", "ORIGINAL", "CONTROL", "hash", "{}", "{}"))
    with pytest.raises(sqlite3.IntegrityError, match="frozen research decision"):
        conn.execute("UPDATE research_decision_cells SET decision_json='x' WHERE run_id='run'")
    conn.close()


def test_status_verifies_stored_snapshot_hash(tmp_path):
    path = tmp_path / "shadow.db"
    conn = research._open_sidecar(path)
    with conn:
        conn.execute("INSERT INTO research_decision_runs VALUES (?,?,?,?,?,?,?,?)",
                     ("run", "2026-10-12", research.VERSION, "source", "2026-10-12", "safe", "facts", "{}"))
        decision = {"research_complete": False, "business_inflection": "BUSINESS_EVIDENCE_INCOMPLETE",
                    "financial_eligibility": "FINANCIAL_EVIDENCE_INCOMPLETE",
                    "expectations_assessment": "EXPECTATIONS_UNRESOLVED", "validation_qualified": False}
        conn.execute("INSERT INTO research_decision_cells VALUES (?,?,?,?,?,?,?,?)",
                     ("run", "TEST", "A", "ORIGINAL", "CONTROL", research.gate_audit._hash({}),
                      "{}", research.gate_audit._json(decision)))
    conn.close()
    result = research.status(SimpleNamespace(db_path=tmp_path / "source.db"),
                             sidecar_path=path, run_id="run")
    assert result["snapshot_hash_ok"]
    assert result["source_safety_hash"] == "safe"


def test_diagnostic_handoff_uses_frozen_structure_without_execution():
    point = datetime(2026, 10, 9, 18, tzinfo=timezone.utc)
    dates = pd.bdate_range(end="2026-10-08", periods=100, tz="UTC")
    close = [80 + index * 0.15 for index in range(100)]
    high = [value + 4 for value in close]
    high[20], high[30] = 125, 110
    bars = pd.DataFrame({"open": close, "high": high,
                         "low": [value - 3 for value in close], "close": close,
                         "volume": [100000] * 100}, index=dates)
    policy = {"setup": {"four_hour_policy": "OPTIONAL", "min_history_bars": 60,
                        "minimum_gross_rr": 2.5, "expiry_days": 15,
                        "max_quote_age_minutes_rth": 30,
                        "max_quote_age_hours_offsession": 96}}
    cfg = SimpleNamespace(emerging_inflection_trading_cfg=policy)
    quote = Quote(ticker="FIXTURE", ok=True, price=96, source="frozen_test_feed",
                  price_adjustment="current_split_basis",
                  market_as_of=(point - timedelta(minutes=2)).isoformat(), atr=4)
    setup, reason = eit.construct_setup(cfg, ticker="FIXTURE", quote=quote, bars=bars,
                                         event={"calendar_fresh": True, "hard_block": False,
                                                "next_earnings": None}, now=point)
    assert reason == "STRUCTURE_FOUND"
    assert setup["stop_price"] < setup["entry_low"] <= setup["entry_high"]
    assert setup["gross_rr"] >= 2.5
    assert setup["source"] == "frozen_test_feed"
