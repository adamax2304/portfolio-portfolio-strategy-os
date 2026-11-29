from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from services import eit_expectations_audit as audit
from services import emerging_research_integrity as integrity


NOW = datetime(2026, 10, 12, 20, 45, tzinfo=timezone.utc)
SOURCE = "https://example.com/investor-release"


def _primary(*, period="FY2026", retrieved="2026-10-12T20:00:00+00:00"):
    return {"retrieved_not_before": retrieved, "observations": [
        {"kind": "MANAGEMENT_GUIDANCE", "metric": "revenue", "period": period,
         "low": 900, "high": 1100, "basis": "GAAP_REVENUE", "published_at": "2026-08-01",
         "source": SOURCE},
        {"kind": "MANAGEMENT_GUIDANCE", "metric": "adjusted_ebitda", "period": period,
         "low": 150, "high": 250, "basis": "NON_GAAP", "published_at": "2026-08-01",
         "source": SOURCE},
    ]}


def _state(*, ev=1200, ev_date="2026-10-09", market_cap=1000):
    return {"candidate": {"ticker": "TEST", "candidate_pack": {
        "quote": {"price": 10, "market_as_of": "2026-10-09", "market_cap": market_cap,
                  "metadata_as_of": "2026-10-11T12:00:00+00:00",
                  "metadata_source": "test_market_provider"},
        "deterministic": {"deep_research_dossier": {"valuation_and_peers": {
            "values": {"enterprise_value": {
                "value": ev, "period": ev_date, "balance_sheet_period": "2026-06-30",
                "comparison_basis": "MARKET_CAP_PLUS_VERIFIED_NET_DEBT"}}}}}}}}


def test_guidance_is_not_external_consensus_and_scenario_is_labeled():
    p = _primary()
    audit._validate_primary(p, NOW)
    val = audit._valuation_context(_state(), p, NOW)
    scenarios = audit._scenarios(p, val)
    assert val["market_cap_to_guidance_revenue"] == 1.0
    assert val["ev_to_guidance_adjusted_ebitda"] == 6.0
    assert val["balance_sheet_age_days"] == 104
    assert scenarios["source_type"] == "INTERNAL_SCENARIO_NOT_CONSENSUS"
    assert scenarios["cases"]["BASE"]["implied_equity_value"] == 1000
    assert scenarios["cases"]["BASE"]["net_debt_assumption"] == 200
    assert scenarios["cases"]["BASE"]["fcf"] is None


def test_quarterly_guidance_does_not_become_annual_market_cap_to_sales():
    p = _primary(period="Q3_2026")
    val = audit._valuation_context(_state(), p, NOW)
    assert val["market_cap_to_guidance_revenue"] is None
    assert audit._scenarios(p, val)["horizon"] == "Q3_2026"


def test_post_balance_acquisition_and_convertible_block_precise_ev():
    p = _primary()
    p["observations"].extend([
        {"kind": "POST_BALANCE_EVENT", "event": "CONVERTIBLE_NOTES_ISSUED",
         "event_date": "2026-08-18", "published_at": "2026-08-18", "source": SOURCE},
        {"kind": "POST_BALANCE_EVENT", "event": "ACQUISITION_CLOSED",
         "event_date": "2026-08-27", "published_at": "2026-08-27", "source": SOURCE},
    ])
    val = audit._valuation_context(_state(), p, NOW)
    assert val["capital_structure"] == "POST_EVENT_UNRECONCILED"
    assert val["enterprise_value"] is None
    assert val["net_debt"] is None
    assert audit._scenarios(p, val)["cases"]["BULL"]["implied_equity_value"] is None


def test_new_balance_sheet_can_supersede_older_capital_event():
    p = _primary()
    p["observations"].append({
        "kind": "POST_BALANCE_EVENT", "event": "ACQUISITION_CLOSED",
        "event_date": "2026-08-27", "published_at": "2026-08-27", "source": SOURCE})
    state = _state()
    val = state["candidate"]["candidate_pack"]["deterministic"][
        "deep_research_dossier"]["valuation_and_peers"]["values"]["enterprise_value"]
    val["balance_sheet_period"] = "2026-09-30"
    result = audit._valuation_context(state, p, NOW)
    assert result["post_balance_events"] == []
    assert result["enterprise_value"] == 1200


def test_stale_or_mismatched_valuation_cannot_claim_verified_ev():
    val = audit._valuation_context(_state(ev_date="2026-10-08"), _primary(), NOW)
    assert val["enterprise_value"] is None
    state = _state()
    state["candidate"]["candidate_pack"]["quote"]["metadata_as_of"] = (
        "2026-10-13T00:00:00+00:00")
    assert audit._valuation_context(state, _primary(), NOW)["market_cap"] is None


def test_no_earnings_or_cash_flow_multiple_invented_from_guidance():
    val = audit._valuation_context(_state(), _primary(), NOW)
    assert val["valuation_attractiveness"] == "UNDETERMINED_NO_VERIFIED_PEER_OR_HISTORY"
    assert audit._scenarios(_primary(), val)["cases"]["BASE"]["fcf"] is None


def test_future_source_or_event_is_rejected():
    with pytest.raises(ValueError, match="retrieved after"):
        audit._validate_primary(_primary(retrieved="2026-10-13T00:00:00+00:00"), NOW)
    p = _primary()
    p["observations"].append({"kind": "POST_BALANCE_EVENT",
                              "event_date": "2026-10-13", "published_at": "2026-10-12",
                              "source": SOURCE})
    with pytest.raises(ValueError, match="event after"):
        audit._validate_primary(p, NOW)
    with pytest.raises(ValueError, match="timezone"):
        audit._utc("2026-10-12T20:00:00")


def test_missing_consensus_is_distinct_from_available_market_valuation():
    row = {"source_kind": "CURRENT_ROW_AT_CUTOFF", "pack": {
        "quote": {"market_cap": 1000}, "deterministic": {"deep_research_dossier": {
            "current_expectations": {"status": "INSUFFICIENT_DATA", "fields": {
                "current_valuation": True, "consensus_estimates": False,
                "peer_multiples": False}}, "valuation_and_peers": {}}}}}
    coverage = audit._coverage(row)
    assert coverage["fields"]["current_valuation"]
    assert not coverage["fields"]["consensus_estimates"]
    assert coverage["categories"]["consensus_estimates"] == (
        "UNVERIFIED_IN_APPROVED_RECORD")
    assert coverage["categories"]["peer_multiples"] == (
        "POLICY_REQUIRES_UNNECESSARY_FIELD")


def test_control_and_fallback_share_base_state_but_do_not_claim_causal_policy_result(
        monkeypatch):
    monkeypatch.setattr(audit.gate_audit, "_control", lambda cfg, state: {
        "research_decision": "RESEARCH_INCOMPLETE", "missing_critical_evidence": []})
    monkeypatch.setattr(audit.gate_audit, "_primary_sources", lambda: {})
    monkeypatch.setattr(audit.gate_audit, "_risk_aware", lambda state, control, primary: {
        "business_thesis": "CONFIRMED", "financial_eligibility": "NO_HARD_BLOCK_IDENTIFIED",
        "remaining_critical": [], "risk_codes": []})
    control, shadow = audit._compare(SimpleNamespace(), _state(), _primary(), NOW)
    assert control["research_decision"] == "RESEARCH_INCOMPLETE"
    assert shadow["decision"] == "LIMITED_EXPECTATIONS_ASSESSMENT_ONLY"
    assert shadow["verified_external_consensus"] == "UNAVAILABLE_IN_APPROVED_RECORD"
    assert "NOT_A_PURE_POLICY_CAUSAL_TEST" in shadow["comparison_limitation"]
    assert shadow["production_permission"] == "NONE"
    assert shadow["real_capital_permission"] == "DISABLED"


def test_negative_control_cannot_be_promoted_by_better_valuation(monkeypatch):
    monkeypatch.setattr(audit.gate_audit, "_control", lambda cfg, state: {
        "research_decision": "REJECTED", "missing_critical_evidence": []})
    monkeypatch.setattr(audit.gate_audit, "_primary_sources", lambda: {})
    monkeypatch.setattr(audit.gate_audit, "_risk_aware", lambda state, control, primary: {
        "business_thesis": "NOT_CONFIRMED", "financial_eligibility": "NO_HARD_BLOCK_IDENTIFIED",
        "remaining_critical": [], "risk_codes": []})
    _, shadow = audit._compare(SimpleNamespace(), _state(), _primary(), NOW)
    assert shadow["decision"] == "INFLECTION_NOT_CONFIRMED"


def test_hard_financial_block_survives_fallback(monkeypatch):
    monkeypatch.setattr(audit.gate_audit, "_control", lambda cfg, state: {
        "research_decision": "RESEARCH_INCOMPLETE", "missing_critical_evidence": []})
    monkeypatch.setattr(audit.gate_audit, "_primary_sources", lambda: {})
    monkeypatch.setattr(audit.gate_audit, "_risk_aware", lambda state, control, primary: {
        "business_thesis": "CONFIRMED", "financial_eligibility": "HARD_BLOCK",
        "remaining_critical": [], "risk_codes": ["TRUE_FINANCIAL_HARD_BLOCK"]})
    _, shadow = audit._compare(SimpleNamespace(), _state(), _primary(), NOW)
    assert shadow["decision"] == "FINANCIAL_HARD_BLOCK_RETAINED"


def test_frozen_baseline_recovers_replaced_candidate_from_revision():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""CREATE TABLE emerging_candidates(
        ticker TEXT, issuer_id TEXT, updated_at TEXT, candidate_pack_json TEXT);
        CREATE TABLE emerging_decision_revisions(
        ticker TEXT, observed_at TEXT, previous_json TEXT);""")
    conn.execute("INSERT INTO emerging_candidates VALUES(?,?,?,?)",
                 ("OLD", "issuer-1", "2026-10-12T14:00:00+00:00", "{}"))
    conn.execute("INSERT INTO emerging_candidates VALUES(?,?,?,?)",
                 ("UPDATED", "issuer-2", "2026-10-12T17:00:00+00:00", "{}"))
    conn.execute("INSERT INTO emerging_decision_revisions VALUES(?,?,?)",
                 ("UPDATED", "2026-10-12T17:00:00+00:00",
                  json.dumps({"updated_at": "2026-10-12T14:00:00+00:00"})))
    rows = audit._baseline_rows(conn, audit._utc(audit.BASELINE_CUTOFF))
    assert [(row["ticker"], row["source_kind"]) for row in rows] == [
        ("OLD", "CURRENT_ROW_AT_CUTOFF"),
        ("UPDATED", "PRESERVED_PRE_UPDATE_REVISION")]


def test_shadow_audit_rows_are_immutable(tmp_path):
    conn = audit._open_shadow(tmp_path / "shadow.db")
    conn.execute("INSERT INTO expectations_audit_runs VALUES(?,?,?,?,?,?,?,?,?)",
                 ("run", NOW.isoformat(), NOW.isoformat(), NOW.isoformat(),
                  audit.VERSION, "safety", 1, "[]", "{}"))
    conn.commit()
    with pytest.raises(sqlite3.IntegrityError, match="frozen"):
        conn.execute("UPDATE expectations_audit_runs SET population_count=2 WHERE run_id='run'")
    conn.close()


def test_point_in_time_expectations_queries_do_not_read_later_revisions(monkeypatch):
    seen = []
    monkeypatch.setattr(integrity, "_market_returns", lambda *a, **kw: {
        "3m": 1, "6m": 2, "1y": 3})
    from services import db
    monkeypatch.setattr(db, "latest_opportunity_revision_state",
                        lambda *a, **kw: seen.append(kw["as_of"]) or {})
    monkeypatch.setattr(db, "opportunity_expectation_events",
                        lambda *a, **kw: seen.append(kw["as_of"]) or [])
    cutoff = datetime(2026, 9, 1, tzinfo=timezone.utc)
    integrity.expectations_packet(None, "TEST", [], {}, as_of=cutoff)
    assert seen == ["2026-09-01T00:00:00+00:00"] * 2


def test_primary_source_golden_guidance_and_capital_events():
    sources = audit._primary_sources()
    for ticker in audit.PRIORITY:
        audit._validate_primary(sources[ticker], NOW)
        assert audit._guidance(sources[ticker], "revenue")["source"].startswith("https://")
    assert audit._guidance(sources["BWXT"], "revenue")["low"] == 3_800_000_000
    assert audit._guidance(sources["BWXT"], "adjusted_ebitda")["high"] == 672_000_000
    assert audit._guidance(sources["DIOD"], "revenue")["period"] == "Q3_2026"
    assert audit._guidance(sources["KRMN"], "revenue")["low"] == 730_000_000
    assert audit._guidance(sources["CECO"], "adjusted_ebitda")["high"] == 225_000_000
    assert audit._guidance(sources["S"], "diluted_shares")["basis"].startswith(
        "WEIGHTED_AVERAGE")
    assert len([x for x in sources["DIOD"]["observations"]
                if x["kind"] == "POST_BALANCE_EVENT"]) == 2
    assert any(x.get("amount_usd") == 100_000_000
               for x in sources["KRMN"]["observations"])
