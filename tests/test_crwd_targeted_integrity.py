from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.config import Config
from services import (business_change, core_ai_cycle, opportunity_capital_safety,
                      opportunity_classification, opportunity_evidence,
                      opportunity_research, web_research_gateway, company_ir, db)
from services import expectation_change as expectation_change


NOW = datetime(2026, 8, 20, 12, 0, tzinfo=timezone.utc)


def _quote(**values):
    base = {
        "price": 100.0, "rsi": None, "weekly_rsi": None, "ma20": None,
        "ma50": None, "ma200": None, "drawdown_pct": None, "atr": None,
        "high_52w": None, "volume_ratio": None,
    }
    base.update(values)
    return SimpleNamespace(**base)


def _capital_bundle(event_context: dict) -> dict:
    return {
        "as_of": NOW.isoformat(),
        "universe": {"canonical_id": "CIK:1:NASDAQ:TEST", "issuer_id": "CIK:1",
                     "company_name": "Test Company", "security_type": "equity"},
        "price_response": {"price": 100.0, "source": "test",
                           "as_of": NOW.isoformat(), "source_checked_at": NOW.isoformat()},
        "business_change_summary": {"negative_reset": False, "triggers": [{
            "class": "REVENUE_INFLECTION", "direction": "POSITIVE",
        }]},
        "expectation_change_summary": {"subtype": "RERATING"},
        "valuation_context": {"valuation_status": "AVAILABLE", "profile": "PROFITABLE_GROWTH",
                              "metrics": {"forward_pe": 20.0, "free_cash_flow": 100.0}},
        "entry_timing": {"score": 72.0, "raw_score": 86.0, "confidence": "HIGH"},
        "portfolio_context": {"projected_exposure_available": True,
                              "sector_exposure_available": True,
                              "projected_caps_pass": True, "max_safe_amount_usd": 25.0},
        "global_risk": {"status": "NORMAL"}, "opportunity_quality": 80.0,
        "deterministic_floor": "SEND", "event_context": event_context,
        "evidence_registry": [
            {"evidence_id": "ev_revenue", "metric": "revenue", "scope": "company",
             "value": 1000.0, "field_state": "AVAILABLE", "source_type": "company_release",
             "source_document": "https://ir.example.com/results", "source_timestamp": NOW.isoformat(),
             "freshness_status": "FRESH", "confidence": "HIGH"},
            {"evidence_id": "ev_guidance", "metric": "guidance", "scope": "company",
             "value": {"status": "ISSUED"}, "field_state": "AVAILABLE",
             "source_type": "company_release", "source_document": "https://ir.example.com/results",
             "source_timestamp": NOW.isoformat(), "freshness_status": "FRESH", "confidence": "HIGH"},
        ],
    }


def test_subscription_business_metrics_are_grounded_before_business_scoring():
    text = (
        "Annual recurring revenue (ARR) was $4.44 billion and grew 22%. "
        "Net-new ARR was $559 million. Subscription revenue was $1.82 billion and increased 20%. "
        "Subscription gross margin was 78%. Free cash flow was $200 million. "
        "Cash and cash equivalents were $4.6 billion. "
        "Business Outlook: revenue between $1.95 billion to $1.97 billion."
    )
    rows = opportunity_evidence.extract_document_evidence(
        "TEST", {"source": "WEB_OFFICIAL", "source_tier": "official",
                 "url": "https://ir.example.com/results", "published_at": NOW.isoformat(),
                 "text": text}, now=NOW, include_missing_states=False,
    )["evidence"]
    available = {row["metric"]: row for row in rows if row["field_state"] == "AVAILABLE"}
    for metric in ("annual_recurring_revenue", "net_new_arr", "subscription_revenue",
                   "gross_margin", "free_cash_flow", "cash", "guidance"):
        assert metric in available
        assert available[metric]["source_span"]
    assert available["annual_recurring_revenue"]["value"] == pytest.approx(4_440_000_000)


def test_flattened_primary_earnings_table_keeps_total_revenue_and_guidance_units():
    text = (
        "Revenue: Total revenue was $1.39 billion, a 26% increase. "
        "Annual recurring revenue (ARR) grew 24% year-over-year to $5.51 billion. "
        "Financial Outlook. Guidance for the next quarter. "
        "Total revenue $1,436.0 - $1,442.0 million."
    )
    rows = opportunity_evidence.extract_document_evidence(
        "TEST", {"source": "SEC EDGAR", "source_tier": "official",
                 "url": "https://www.sec.gov/Archives/example", "published_at": NOW.isoformat(),
                 "text": text}, now=NOW, include_missing_states=False,
    )["evidence"]
    available = {(row["metric"], row["scope"]): row for row in rows
                 if row["field_state"] == "AVAILABLE"}
    assert available[("revenue", "company")]["value"] == pytest.approx(1_390_000_000)
    assert available[("revenue_growth", "company")]["value"] == 26.0
    assert available[("annual_recurring_revenue_growth", "company")]["value"] == 24.0
    assert available[("guidance", "company")]["value"]["revenue_low"] == pytest.approx(1_436_000_000)
    assert available[("guidance", "company")]["value"]["revenue_high"] == pytest.approx(1_442_000_000)


def test_low_confidence_timing_preserves_raw_but_caps_actionable_score_and_names_gaps():
    timing = expectation_change.current_entry_timing(_quote(rsi=40.0))
    assert timing["raw_score"] == 62.0
    assert timing["actionable_score"] == 55.0
    assert timing["confidence_penalty"] == 7.0
    assert timing["confidence"] == "LOW"
    assert timing["is_actionable"] is False
    assert timing["actionability_status"] == "BLOCKED_LOW_CONFIDENCE"
    assert {"ma20", "ma50", "ma200", "atr", "volume_ratio"}.issubset(
        set(timing["missing_inputs"])
    )


def test_primary_reporting_cluster_reconciles_missing_markers_with_peer_fact():
    """A release fact wins over a missing marker from a same-period filing."""
    base = {
        "ticker": "TEST", "document_date": "2026-08-01T12:00:00+00:00",
        "period_end": "2026-06-30",
        "source_tier": "TIER_1", "metrics": {"group_revenue_growth_yoy": 30.0},
        "data_quality": {"numeric_evidence": 1},
    }
    filing = {
        **base, "fingerprint": "filing", "data_quality": {
            "numeric_evidence": 1,
            "field_states": {
                "company_revenue_growth": "NOT_DISCLOSED",
                "orders_growth": "NOT_DISCLOSED",
                "guidance": "NOT_DISCLOSED",
            },
        },
    }
    release = {
        **base, "fingerprint": "release", "data_quality": {
            "numeric_evidence": 1,
            "field_states": {
                "revenue_growth": "AVAILABLE",
                "orders_growth": "AVAILABLE",
                "guidance": "AVAILABLE",
            },
        },
    }
    state = business_change.evaluate_discovery(
        ticker="TEST", snapshots=[filing, release, {
            **base, "fingerprint": "prior", "period_end": "2025-06-30",
            "document_date": "2025-08-01T12:00:00+00:00",
            "metrics": {"group_revenue_growth_yoy": 10.0},
        }], quote=_quote(), as_of=NOW,
    )
    assert state["primary_trigger"] == "REVENUE_INFLECTION"
    assert "company_revenue_growth:NOT_DISCLOSED" not in state["data_gaps"]
    assert "orders_growth:NOT_DISCLOSED" not in state["data_gaps"]
    assert "guidance:NOT_DISCLOSED" not in state["data_gaps"]


def test_low_confidence_timing_cannot_become_capital_actionable_from_a_high_raw_score():
    bundle = _capital_bundle({"event_policy": {}})
    bundle["entry_timing"] = {
        "score": 55.0, "raw_score": 89.0, "actionable_score": 55.0,
        "confidence": "LOW", "is_actionable": False,
        "actionability_status": "BLOCKED_LOW_CONFIDENCE",
    }
    result = opportunity_capital_safety.assess(
        Config(load_env=False), bundle, candidate={"subtype": "RERATING"}, proposed_amount=10.0,
    )
    assert result["timing_actionable"] is False
    assert result["timing_sufficient"] is False
    assert result["can_allocate_capital"] is False
    assert result["deterministic_max_amount_usd"] == 0.0


def test_timing_assessment_marks_price_dislocation_as_diagnostic_not_a_standalone_entry():
    timing = opportunity_research._timing_view({
        "raw_entry_timing": 89.0, "timing_confidence": "LOW",
        "timing_inputs": {"price": 90.0}, "timing_missing_inputs": ["ma20", "atr"],
    }, {})
    assessment = opportunity_research._timing_assessment(
        timing, quote=_quote(price=90.0, drawdown_pct=-18.0, return_20d_pct=-9.0),
        business_state={"decision": "RESEARCH_NOW", "triggers": [{"class": "REVENUE_INFLECTION"}]},
        expectation_state={"revision_confidence": "MEDIUM"},
        valuation={"metrics": {"forward_pe": 18.0}}, event_context={},
    )
    assert assessment["price_dislocation"]["can_create_actionable_entry_alone"] is False
    assert assessment["actionable"] is False
    assert assessment["blocker"] == "BLOCKED_LOW_CONFIDENCE"
    assert assessment["drawdown_cause"] == "UNVERIFIED"
    assert assessment["price_dislocation"]["speed_20d_return_pct"] == -9.0


def test_zero_cik_companyfacts_are_rejected_and_legacy_rows_are_retired():
    assert opportunity_evidence.companyfacts_evidence(
        "TEST", {"cik": "0", "filed_at": NOW.isoformat(), "revenue": 1_000_000}
    ) == []
    conn = db.connect(":memory:")
    db.init_db(conn)
    row = opportunity_evidence.make_evidence(
        ticker="TEST", metric="revenue", scope="company", value=1_000_000,
        unit="currency", source_type="sec_filing",
        source_document="https://data.sec.gov/api/xbrl/companyfacts/CIK0000000000.json",
        source_timestamp=NOW.isoformat(), source_span="placeholder", now=NOW,
    )
    db.save_opportunity_evidence(conn, row)
    assert db.invalidate_zero_cik_companyfacts(conn, "TEST") == 1
    assert conn.execute("SELECT status FROM opportunity_evidence_registry WHERE evidence_id=?",
                        (row["evidence_id"],)).fetchone()["status"] == "INVALIDATED_IDENTITY"


def test_cash_paid_for_an_acquisition_is_not_parsed_as_a_cash_balance():
    rows = opportunity_evidence.extract_document_evidence(
        "TEST", {
            "source": "SEC EDGAR", "source_tier": "official",
            "url": "https://www.sec.gov/Archives/example", "published_at": NOW.isoformat(),
            "text": (
                "The Company paid cash of $11,079 million to acquire businesses. "
                "Cash and cash equivalents were $483 million at quarter end."
            ),
        }, now=NOW, include_missing_states=False,
    )["evidence"]
    cash = [row["value"] for row in rows if row["metric"] == "cash"]
    assert cash == [483_000_000.0]


def test_dated_primary_balance_sheet_cash_overrides_an_undated_provider_snapshot():
    context = opportunity_research._valuation_with_shared_evidence(
        {"metrics": {"cash": 695_000_000.0, "debt": 21_326_000_128.0,
                     "net_debt": 20_631_000_128.0}},
        [{"metric": "cash", "scope": "company", "value": 483_000_000.0,
          "field_state": "AVAILABLE", "freshness_status": "RECENT",
          "source_type": "sec_filing", "source_document": "https://sec.example.com/q2",
          "source_timestamp": "2026-07-31T00:00:00+00:00"}],
    )
    assert context["metrics"]["cash"] == 483_000_000.0
    assert context["metrics"]["net_debt"] == 20_843_000_128.0
    assert context["metric_provenance"]["cash"]["source_document"] == "https://sec.example.com/q2"


def test_unknown_document_cannot_become_active_capital_evidence():
    rows = opportunity_evidence.extract_document_evidence(
        "TEST", {"source": "SEC EDGAR", "source_tier": "official",
                 "published_at": NOW.isoformat(), "text": "sales were up 20%"},
        now=NOW, include_missing_states=False,
    )["evidence"]
    assert rows
    assert {row["status"] for row in rows} == {"INVALIDATED_PROVENANCE"}


def test_accelerating_first_party_revenue_reaches_research_without_a_30_percent_growth_rate():
    current = {
        "ticker": "TEST", "period_end": "2026-06-30", "document_date": "2026-07-31",
        "document_type": "Q2", "source_tier": "TIER_1", "fingerprint": "current",
        "metrics": {"group_revenue_growth_yoy": 21.4, "group_revenue": 8_500_000_000},
        "data_quality": {"numeric_evidence": 2, "field_states": {}},
    }
    prior = {
        "ticker": "TEST", "period_end": "2025-06-30", "document_date": "2025-07-31",
        "document_type": "Q2", "source_tier": "TIER_1", "fingerprint": "prior",
        "metrics": {"group_revenue_growth_yoy": 10.7, "group_revenue": 7_000_000_000},
        "data_quality": {"numeric_evidence": 2, "field_states": {}},
    }
    state = business_change.evaluate_discovery(
        ticker="TEST", snapshots=[current, prior], expectation={},
        quote=SimpleNamespace(market_cap=20_000_000_000, avg_dollar_volume=10_000_000,
                              forward_pe=18, return_20d_pct=0),
        cfg={"research_priority_min": 58, "watch_priority_min": 35,
             "strong_trigger_score": 72, "strong_trigger_priority_floor": 72,
             "revenue_acceleration": {"minimum_current_growth_pct": 15,
                                      "minimum_acceleration_pp": 5}},
        as_of=NOW,
    )
    trigger = next(row for row in state["triggers"] if row["class"] == "REVENUE_INFLECTION")
    assert trigger["growth_acceleration_pp"] == pytest.approx(10.7)
    assert trigger["score"] >= 72
    assert state["discovery_priority"] >= 72
    assert state["decision"] == "RESEARCH_NOW"


def test_tier_three_aggregator_cannot_replace_a_primary_earnings_snapshot_for_business_scoring():
    secondary = {
        "ticker": "TEST", "period_end": None, "document_date": "2026-08-20",
        "document_type": "MATERIAL_PRESS_RELEASE", "source_tier": "TIER_3",
        "fingerprint": "secondary", "metrics": {"margin": {"previous_pct": 20, "current_pct": 45}},
        "data_quality": {"numeric_evidence": 1, "field_states": {}},
    }
    current = {
        "ticker": "TEST", "period_end": "2026-06-30", "document_date": "2026-07-31",
        "document_type": "Q2", "source_tier": "TIER_1", "fingerprint": "current",
        "metrics": {"group_revenue_growth_yoy": 21.4, "group_revenue": 8_500_000_000},
        "data_quality": {"numeric_evidence": 2, "field_states": {}},
    }
    prior = {
        "ticker": "TEST", "period_end": "2025-06-30", "document_date": "2025-07-31",
        "document_type": "Q2", "source_tier": "TIER_1", "fingerprint": "prior",
        "metrics": {"group_revenue_growth_yoy": 10.7, "group_revenue": 7_000_000_000},
        "data_quality": {"numeric_evidence": 2, "field_states": {}},
    }
    state = business_change.evaluate_discovery(
        ticker="TEST", snapshots=[secondary, current, prior], expectation={},
        quote=SimpleNamespace(market_cap=20_000_000_000, avg_dollar_volume=10_000_000,
                              forward_pe=18, return_20d_pct=0),
        cfg={"research_priority_min": 58, "watch_priority_min": 35,
             "strong_trigger_score": 72, "strong_trigger_priority_floor": 72,
             "revenue_acceleration": {"minimum_current_growth_pct": 15,
                                      "minimum_acceleration_pp": 5}}, as_of=NOW,
    )
    assert state["latest_snapshot"]["source_tier"] == "TIER_1"
    assert {row["class"] for row in state["triggers"]} == {"REVENUE_INFLECTION"}


def test_duplicate_source_fetch_prefers_a_real_publication_date_over_retrieval_fallback():
    canonical = business_change._dedupe_source_documents([
        {"url": "https://ir.example.com/q2", "published_at": "2026-08-20T10:00:00+00:00",
         "retrieved_at": "2026-08-20T10:00:00+00:00", "text": "fallback timestamp"},
        {"url": "https://ir.example.com/q2", "published_at": "2026-07-31T10:00:00+00:00",
         "retrieved_at": "2026-08-20T10:00:00+00:00", "text": "official publication date"},
    ])
    assert len(canonical) == 1
    assert canonical[0]["published_at"] == "2026-07-31T10:00:00+00:00"


def test_company_ir_business_document_preserves_retrieval_provenance_for_deduplication():
    document = company_ir.as_business_document({
        "ticker": "TEST", "publication_timestamp": "2026-07-31T10:00:00+00:00",
        "retrieved_at": "2026-08-20T10:00:00+00:00", "source_url": "https://ir.example.com/q2",
        "content_hash": "hash", "content_text": "Results", "official_source": "Official Company IR",
    })
    assert document["retrieved_at"] == "2026-08-20T10:00:00+00:00"
    assert document["content_hash"] == "hash"


def test_revalidated_evidence_reactivates_after_parser_supersession():
    conn = db.connect(":memory:")
    db.init_db(conn)
    fact = opportunity_evidence.make_evidence(
        ticker="TEST", metric="revenue_growth", scope="company", value=21.0,
        unit="percent", source_type="company_release", source_document="https://ir.example.com/q2",
        source_timestamp=NOW.isoformat(), source_span="sales were up 21%", now=NOW,
    )
    db.save_opportunity_evidence(conn, fact)
    conn.execute("UPDATE opportunity_evidence_registry SET status='SUPERSEDED_PARSER_VERSION' "
                 "WHERE evidence_id=?", (fact["evidence_id"],))
    conn.commit()
    db.save_opportunity_evidence(conn, fact)
    row = conn.execute("SELECT status FROM opportunity_evidence_registry WHERE evidence_id=?",
                       (fact["evidence_id"],)).fetchone()
    assert row["status"] == "ACTIVE"


def test_duplicate_document_timestamp_cannot_override_the_canonical_release_version():
    conn = db.connect(":memory:")
    db.init_db(conn)
    def document(document_id: str, published_at: str, retrieved_at: str) -> dict:
        return {
            "document_id": document_id, "ticker": "TEST", "issuer_id": "issuer-1",
            "document_type": "EARNINGS_RELEASE", "publication_timestamp": published_at,
            "official_source": "Official Company IR", "source_url": "https://ir.example.com/q2",
            "retrieved_at": retrieved_at, "content_hash": document_id, "content_text": "Q2 results",
        }
    db.save_opportunity_document(conn, document(
        "early", "2026-07-31T10:00:00+00:00", "2026-08-20T10:00:00+00:00",
    ))
    db.save_opportunity_document(conn, document(
        "fallback", "2026-08-20T10:00:00+00:00", "2026-08-20T10:00:00+00:00",
    ))
    early = opportunity_evidence.make_evidence(
        ticker="TEST", metric="revenue_growth", scope="company", value=21.0,
        unit="percent", source_type="company_release", source_document="https://ir.example.com/q2",
        source_timestamp="2026-07-31T10:00:00+00:00", source_span="sales were up 21%",
        extraction_method="deterministic_text", now=NOW,
    )
    fallback = opportunity_evidence.make_evidence(
        ticker="TEST", metric="revenue_growth", scope="company", value=21.0,
        unit="percent", source_type="company_release", source_document="https://ir.example.com/q2",
        source_timestamp="2026-08-20T10:00:00+00:00", source_span="sales were up 21%",
        extraction_method="deterministic_text", now=NOW,
    )
    db.save_opportunity_evidence(conn, early)
    db.save_opportunity_evidence(conn, fallback)
    db.reconcile_duplicate_opportunity_document_versions(conn, "TEST")
    states = {row["evidence_id"]: row["status"] for row in conn.execute(
        "SELECT evidence_id,status FROM opportunity_evidence_registry"
    )}
    assert states[early["evidence_id"]] == "ACTIVE"
    assert states[fallback["evidence_id"]] == "SUPERSEDED_DOCUMENT_VERSION"


def test_uncertain_publication_page_is_quarantined_from_current_evidence_and_snapshots():
    conn = db.connect(":memory:")
    db.init_db(conn)
    timestamp = "2026-08-20T10:00:00+00:00"
    document = {
        "document_id": "unproven", "ticker": "TEST", "issuer_id": "issuer-1",
        "document_type": "MATERIAL_PRESS_RELEASE", "publication_timestamp": timestamp,
        "official_source": "Official Company Web", "source_url": "https://ir.example.com/old-page",
        "retrieved_at": timestamp, "content_hash": "unproven", "content_text": "old page",
        "metadata": {"historical_provenance_uncertain": True},
    }
    db.save_opportunity_document(conn, document)
    fact = opportunity_evidence.make_evidence(
        ticker="TEST", metric="revenue_growth", scope="company", value=20.0,
        unit="percent", source_type="company_release", source_document=document["source_url"],
        source_timestamp=timestamp, source_span="sales were up 20%",
        extraction_method="deterministic_text", now=NOW,
    )
    db.save_opportunity_evidence(conn, fact)
    assert db.quarantine_uncertain_opportunity_document_evidence(conn, "TEST") == 1
    assert conn.execute("SELECT status FROM opportunity_evidence_registry WHERE evidence_id=?",
                        (fact["evidence_id"],)).fetchone()["status"] == "HISTORICAL_PROVENANCE_UNCERTAIN"


def test_incomplete_primary_business_package_gets_an_official_earnings_task_before_secondary_gaps():
    tasks = web_research_gateway.plan_research_tasks(
        "TEST", "issuer-1", "Test Corporation", {
            "universe": {"security_type": "equity"},
            "business_change_summary": {
                "latest_snapshot": {"source_tier": "TIER_1"},
                "data_gaps": ["guidance:NOT_DISCLOSED", "orders_growth:NOT_DISCLOSED"],
            },
            "valuation_context": {"company_metadata": {"website": "https://investor.example.com"}},
            "research_completeness": {"gap_audit": []},
        }, mode="OPPORTUNITY_AUTO", as_of=NOW,
    )
    assert tasks
    assert tasks[0].category == "business"
    assert "official quarterly earnings results" in tasks[0].question
    assert "site:investor.example.com" in tasks[0].question


def test_raised_percent_growth_guidance_is_extracted_from_an_official_release():
    rows = opportunity_evidence.extract_document_evidence(
        "TEST", {
            "source": "WEB_OFFICIAL", "source_tier": "official",
            "url": "https://ir.example.com/q2", "published_at": NOW.isoformat(),
            "text": ("Company raises organic growth guidance. Guidance for full year 2026: "
                     "organic growth of 11% to 13%."),
        }, now=NOW, include_missing_states=False,
    )["evidence"]
    guidance = next(row for row in rows if row["metric"] == "guidance")
    assert guidance["value"] == {
        "status": "RAISED", "period": "full_year", "metric": "organic_growth",
        "organic_growth_low_pct": 11.0, "organic_growth_high_pct": 13.0,
    }
    assert guidance["source_span"]


def test_primary_industrial_release_keeps_company_growth_and_segment_demand_scoped():
    rows = opportunity_evidence.extract_document_evidence(
        "TEST", {
            "source": "WEB_OFFICIAL", "source_tier": "official",
            "url": "https://ir.example.com/q2", "published_at": NOW.isoformat(),
            "text": (
                "Second quarter sales were up 21%, with organic sales growth of 14%. "
                "Guidance For the full year 2026, the company anticipates: Organic growth of 11-13%. "
                "Sales for the Electrical Americas segment were a record $4.0 billion. "
                "The twelve-month rolling average of orders was up 41%. "
                "Total backlog at the end of June was up 33%. "
                "Sales for the Electrical Global segment were a record $2.5 billion. "
                "The twelve-month rolling average of orders was up 33%. "
                "Total backlog at the end of June was up 103%."
            ),
        }, now=NOW, include_missing_states=False,
    )["evidence"]
    available = [row for row in rows if row["field_state"] == "AVAILABLE"]
    values = {(row["metric"], row["scope"], row.get("entity")): row["value"]
              for row in available}
    assert values[("revenue_growth", "company", None)] == 21.0
    assert values[("organic_revenue_growth", "company", None)] == 14.0
    assert values[("orders_growth", "segment", "Electrical Americas")] == 41.0
    assert values[("backlog_growth", "segment", "Electrical Americas")] == 33.0
    assert values[("orders_growth", "segment", "Electrical Global")] == 33.0
    assert values[("backlog_growth", "segment", "Electrical Global")] == 103.0
    assert ("orders_growth", "company", None) not in values
    metrics = opportunity_evidence.metrics_from_evidence(available)
    assert metrics["group_revenue_growth_yoy"] == 21.0
    assert len(metrics["demand_segments"]) == 4


def test_single_negative_segment_is_not_promoted_to_a_company_wide_fundamental_reset():
    assert expectation_change.business_reset_from_state({
        "decision": "RESEARCH_NOW",
        "discovery_stage": "BUSINESS_LEADS",
        "triggers": [{"class": "SEGMENT_COLLAPSE", "direction": "NEGATIVE", "score": 85}],
    }) is False
    assert expectation_change.business_reset_from_state({
        "decision": "RISK_REVIEW", "discovery_stage": "NEGATIVE_RESET",
    }) is True


def test_gateway_response_adapter_preserves_provider_publication_timestamp():
    page = web_research_gateway.NormalizedFetchedPage(
        url="https://ir.example.com/q2", final_url="https://ir.example.com/q2",
        domain="ir.example.com", title="Q2", published_at="2026-07-31T10:00:00+00:00",
        content="Test results", content_hash="hash", retrieved_at=NOW.isoformat(),
        fetch_status="AVAILABLE", content_type="text/html", provider="test",
    )
    assert web_research_gateway._ResponseAdapter(page).published_at == page.published_at


def test_earnings_calendar_is_explicit_and_overrides_actionable_timing_before_event():
    context = opportunity_research.event_context_from_calendar({
        "calendar_status": "AVAILABLE",
        "events": [{"event_type": "earnings", "days": 2, "trading_days": 2,
                    "event_date": "2026-08-22"}],
        "event_policy": {"event_block": True, "readiness_cap": 20.0,
                         "event_tradability": "BLOCKED_PRE_EVENT"},
    })
    timing = opportunity_research._timing_view({
        "raw_entry_timing": 89.0, "timing_confidence": "HIGH", "timing_inputs": {},
    }, context)
    assert context["status"] == "EVENT_PENDING"
    assert context["earnings_label"] == "ESTIMATED EARNINGS IN 2 DAYS (2 trading session(s))"
    assert context["earnings_status"] == "EARNINGS_DATE_ESTIMATED"
    assert timing["raw_score"] == 89.0
    assert timing["actionable_score"] == 0.0
    assert timing["decision"] == "POST_EARNINGS_REVIEW"


def test_checked_calendar_without_an_earnings_date_is_still_explicit():
    context = opportunity_research.event_context_from_calendar({
        "calendar_status": "AVAILABLE", "events": [], "event_policy": {},
    })
    assert context["status"] == "EVENT_CHECKED"
    assert context["earnings_label"] == "EARNINGS DATE SOURCE UNAVAILABLE"
    assert context["earnings_status"] == "EARNINGS_DATE_SOURCE_UNAVAILABLE"
    assert "earnings date" in context["reason"].lower()


def test_pre_earnings_event_gate_blocks_capital_even_when_other_inputs_pass():
    event = opportunity_research.event_context_from_calendar({
        "calendar_status": "AVAILABLE",
        "events": [{"event_type": "earnings", "days": 1, "trading_days": 1,
                    "event_date": "2026-08-21"}],
        "event_policy": {"event_block": True, "readiness_cap": 20.0,
                         "event_tradability": "BLOCKED_PRE_EVENT"},
    })
    result = opportunity_capital_safety.assess(
        Config(load_env=False), _capital_bundle(event), candidate={"subtype": "RERATING"},
        proposed_amount=10.0,
    )
    assert result["earnings_event_block"] is True
    assert result["earnings_label"].startswith("ESTIMATED EARNINGS IN 1 DAYS")
    assert result["can_allocate_capital"] is False
    assert result["deterministic_max_amount_usd"] == 0.0


@pytest.mark.parametrize(("description", "sector", "cluster", "sensitivity"), [
    ("Cloud-delivered endpoint cybersecurity and zero trust platform.",
     "cybersecurity", core_ai_cycle.AI_SECURITY, (0, 20)),
    ("Data center cooling and thermal management systems for digital infrastructure.",
     "energy_nuclear_grid_datacenters", core_ai_cycle.TIER_B, (70, 100)),
    ("Critical digital infrastructure technologies for data centers, including thermal management.",
     "energy_nuclear_grid_datacenters", core_ai_cycle.TIER_B, (70, 100)),
    ("Semiconductor wafer fabrication and integrated circuit manufacturing.",
     "ai_semiconductors", core_ai_cycle.TIER_A, (80, 100)),
    ("Power management and electrical equipment for grid modernization.",
     "energy_nuclear_grid_datacenters", core_ai_cycle.TIER_B, (20, 60)),
])
def test_ai_cycle_classification_follows_economics_not_a_ticker_or_provider_label(
        description, sector, cluster, sensitivity):
    result = opportunity_classification.classify(
        Config(load_env=False), "ARBITRARY", universe_row={"security_type": "equity"},
        metadata={"longBusinessSummary": description}, persist=False,
    )
    assert result["sector"] == sector
    assert result["cluster"] == cluster
    assert sensitivity[0] <= result["ai_capex_sensitivity"] <= sensitivity[1]


def test_approved_cybersecurity_universe_cannot_be_reclassified_by_workflow_marketing():
    cfg = Config(load_env=False)
    result = opportunity_classification.classify(
        cfg, "CRWD", universe_row={"security_type": "equity"},
        metadata={"longBusinessSummary": "Enterprise workflow automation for security teams."},
        persist=False,
    )
    assert result["sector"] == "cybersecurity"
    assert result["cluster"] == core_ai_cycle.AI_SECURITY
    assert result["method"] == "strategy_taxonomy_security_precedence"


def test_bounded_bundle_keeps_available_primary_fact_ahead_of_recent_missing_noise():
    conn = db.connect(":memory:")
    db.init_db(conn)
    for index in range(300):
        noisy = opportunity_evidence.make_evidence(
            ticker="TEST", metric=f"missing_metric_{index}", scope="unknown", value=None,
            field_state="NOT_DISCLOSED", source_type="trusted_media",
            source_document=f"https://news.example/{index}", source_timestamp=NOW.isoformat(),
            confidence="LOW", extraction_method="field_state", now=NOW,
        )
        db.save_opportunity_evidence(conn, noisy)
    primary = opportunity_evidence.make_evidence(
        ticker="TEST", metric="revenue", scope="company", value=1_390_000_000.0,
        unit="currency", source_type="sec_filing",
        source_document="https://www.sec.gov/Archives/example", source_timestamp="2026-06-03T00:00:00+00:00",
        source_span="Total revenue was $1.39 billion", now=NOW,
    )
    db.save_opportunity_evidence(conn, primary)
    rows = db.opportunity_evidence(conn, "TEST", limit=250)
    assert primary["evidence_id"] in {row["evidence_id"] for row in rows}
    assert rows[0]["field_state"] == "AVAILABLE"
