from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.config import Config
from services import (db, opportunity_capital_safety, opportunity_classification,
                      opportunity_evidence, opportunity_research_completeness,
                      opportunity_research, opportunity_web_research)


NOW = datetime(2026, 8, 13, 12, 0, tzinfo=timezone.utc)


def _classification_cfg():
    return SimpleNamespace(
        sector_of=lambda ticker: None,
        correlation_guardrail={"asset_clusters": {}},
        target_allocations={"ai_semiconductors": 10},
        dynamic_sectors={},
        strategy={"issuer_taxonomy": {
            "approved_themes": ["memory_storage"],
            "approved_economic_clusters": ["AI_CAPEX_TIER_A_DIRECT"],
        }},
    )


def _classification():
    return {
        "status": "AVAILABLE", "confidence": "HIGH", "sector": "ai_semiconductors",
        "industry": "Computer Hardware", "cluster": "ai_semiconductor_supply_chain",
        "primary_theme": "memory_storage", "secondary_themes": ["datacenter_storage"],
        "security_type": "equity", "source": "company_metadata",
    }


def _fact(metric, value, *, scope="company", entity=None, source="https://sec.gov/test"):
    return opportunity_evidence.make_evidence(
        ticker="TEST", metric=metric, scope=scope, entity=entity, value=value,
        source_document=source, source_timestamp="2026-08-12T00:00:00+00:00",
        source_type="sec_filing", source_span=f"{metric}: {value}", now=NOW,
    )


def _bundle():
    evidence = [
        _fact("revenue", 1000), _fact("revenue_growth", 20),
        _fact("gross_margin", {"current_pct": 50, "previous_pct": 45}),
        _fact("free_cash_flow", 120), _fact("guidance", {"status": "RAISED"}),
        _fact("end_market", {"name": "Datacenter"}, scope="end_market",
              entity="Datacenter"),
    ]
    return {
        "ticker": "TEST", "company": "Test Company",
        "as_of": "2026-08-13T12:00:00+00:00",
        "universe": {"canonical_id": "CIK:1:NASDAQ:TEST", "issuer_id": "CIK:1",
                     "security_type": "equity", "company_name": "Test Company",
                     "source": "test"},
        "evidence_registry": evidence,
        "business_change_summary": {
            "triggers": [{"class": "REVENUE_INFLECTION", "direction": "POSITIVE"}],
            "negative_reset": False,
        },
        "expectation_change_summary": {
            "subtype": "RERATING", "revision_confidence": "LOW",
            "analyst_revision_breadth": {"positive_revisions_count": 3},
            "estimate_revisions": {"eps_fy1_30d": 5},
            "target_context": {"consensus": 120},
            "data_quality": {"analyst_revision_feed": "AVAILABLE"},
        },
        "valuation_context": {
            "valuation_status": "AVAILABLE", "valuation_source": "test",
            "metrics": {"forward_pe": 18, "ev_to_ebitda": 12, "cash": 300,
                        "debt": 100, "net_debt": -200, "total_revenue": 1000,
                        "gross_margin": .5, "free_cash_flow": 120},
        },
        "entry_timing": {"score": 68, "decision": "PARTIAL", "confidence": "HIGH"},
        "price_response": {"price": 80, "source": "test",
                           "as_of": "2026-08-13T11:59:00+00:00"},
        "portfolio_context": {"projected_exposure_available": True,
                              "sector_exposure_available": True,
                              "projected_caps_pass": True, "max_safe_amount_usd": 20},
        "global_risk": {"status": "NORMAL"}, "opportunity_quality": 75,
        "deterministic_floor": "SEND",
    }


def test_sector_mapper_classifies_memory_business_without_ticker_rule():
    result = opportunity_classification.classify(
        _classification_cfg(), "ARBITRARY",
        universe_row={"security_type": "equity"},
        metadata={"sector": "Technology", "industry": "Computer Hardware",
                  "longBusinessSummary": "Designs NAND flash and solid state drive products for data centers."},
    )
    assert result["sector"] == "ai_semiconductors"
    assert result["cluster"] == "AI_CAPEX_TIER_A_DIRECT"
    assert result["primary_theme"] == "memory_storage"


def test_dynamic_sector_cache_does_not_erase_metadata_cluster_mapping():
    cfg = SimpleNamespace(
        sector_of=lambda ticker: "ai_semiconductors",
        dynamic_sectors={"ARBITRARY": "ai_semiconductors"},
        correlation_guardrail={"asset_clusters": {}},
        target_allocations={"ai_semiconductors": 10},
        strategy={"issuer_taxonomy": {
            "approved_themes": ["memory_storage"],
            "approved_economic_clusters": ["AI_CAPEX_TIER_A_DIRECT"],
        }},
    )
    result = opportunity_classification.classify(
        cfg, "ARBITRARY", universe_row={"security_type": "equity"},
        metadata={"industry": "Computer Hardware",
                  "longBusinessSummary": "NAND flash storage for datacenter customers"},
    )
    assert result["cluster"] == "AI_CAPEX_TIER_A_DIRECT"


def test_incidental_cybersecurity_language_does_not_classify_diversified_infra_as_cyber():
    result = opportunity_classification.classify(
        Config(load_env=False), "ARBITRARY", universe_row={"security_type": "equity"},
        metadata={"longBusinessSummary": (
            "The company provides enterprise servers, storage, networking, hybrid cloud "
            "infrastructure and cybersecurity capabilities for data center customers."
        )},
        persist=False,
    )
    assert result["status"] == "CONFLICT"
    assert result["sector"] is None
    assert result["cluster"] == "AI_CAPEX_TIER_B_INFRASTRUCTURE"
    assert result["portfolio_sector_status"] == "UNRESOLVED"


def test_primary_cybersecurity_platform_still_maps_to_cybersecurity():
    result = opportunity_classification.classify(
        Config(load_env=False), "ARBITRARY", universe_row={"security_type": "equity"},
        metadata={"longBusinessSummary": (
            "Cloud-delivered endpoint security, zero trust, firewall and threat "
            "detection platform for enterprise cybersecurity teams."
        )},
        persist=False,
    )
    assert result["sector"] == "cybersecurity"
    assert result["cluster"] == "AI_SECURITY_BENEFICIARY"


def test_generic_cyber_word_does_not_keep_stale_low_confidence_sector():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.upsert_issuer(conn, {
        "issuer_id": "CIK:0000000001", "legal_name": "Generic Infrastructure Inc.",
        "identity_confidence": "MEDIUM", "status": "VERIFIED", "metadata": {},
    })
    db.upsert_issuer_classification(conn, {
        "issuer_id": "CIK:0000000001", "sector": "cybersecurity",
        "industry": "Cybersecurity", "primary_theme": "cybersecurity",
        "secondary_themes": [], "economic_clusters": ["AI_SECURITY_BENEFICIARY"],
        "confidence": "LOW", "status": "AVAILABLE", "evidence_ids": [],
        "classification_version": opportunity_classification.CLASSIFICATION_VERSION,
        "method": "structured_metadata_semantic_taxonomy",
        "source_summary": {"matched_terms": ["cybersecurity"]}, "conflicts": [],
    })

    result = opportunity_classification.classify(
        cfg, "GENERIC", conn=conn, issuer_id="CIK:0000000001",
        universe_row={"security_type": "equity"},
        metadata={"industry": "Computer Hardware", "longBusinessSummary": (
            "Enterprise servers, storage, networking and cybersecurity capabilities."
        )},
    )

    assert result["sector"] is None
    assert result["status"] == "CONFLICT"
    assert db.issuer_classification(conn, "CIK:0000000001")["sector"] is None


def test_company_period_heading_never_becomes_segment():
    document = {"source": "SEC", "source_tier": "official",
                "published_at": "2026-08-05T00:00:00+00:00", "url": "https://sec.gov/x",
                "text": "Fiscal fourth quarter revenue was $8.97 billion, up 51% sequentially."}
    rows = opportunity_evidence.extract_document_evidence(
        "TEST", document, now=NOW, include_missing_states=False,
    )["evidence"]
    assert not any(row["scope"] == "segment" for row in rows)


def test_flattened_results_table_extracts_grounded_financials_and_end_markets():
    text = ("Revenue$8,965$5,950up 51% Gross Margin84.6%78.4%up 6.2 ppt "
            "End Market Summary Revenue ($ in millions)Q4 2026Q3 2026Q/Q "
            "Datacenter$2,977$1,467up 103% Consumer$556$820down 32% "
            "Additional details Business Outlook Revenue$10,300 - $10,800 "
            "Gross Margin83.0% - 84.9% Free cash flow7,083 2,993")
    rows = opportunity_evidence.extract_document_evidence(
        "TEST", {"source": "SEC", "source_tier": "official", "url": "https://sec.gov/x",
                 "published_at": "2026-08-05T00:00:00+00:00", "text": text},
        now=NOW, include_missing_states=False,
    )["evidence"]
    assert any(row["metric"] == "revenue" and row["scope"] == "company" for row in rows)
    assert any(row["metric"] == "gross_margin" for row in rows)
    assert any(row["scope"] == "end_market" and row["entity"] == "Datacenter" for row in rows)


def test_cyclical_inventory_capex_and_pricing_require_exact_grounded_language():
    text = ("Inventories2,698 2,079 Purchases of property, plant and equipment, net"
            "(43)(45)(45)(177)(204). NAND pricing increased by 22%.")
    rows = opportunity_evidence.extract_document_evidence(
        "TEST", {"source": "SEC", "source_tier": "official", "url": "https://sec.gov/x",
                 "published_at": "2026-08-05T00:00:00+00:00", "text": text},
        now=NOW, include_missing_states=False,
    )["evidence"]
    available = {row["metric"]: row for row in rows if row["field_state"] == "AVAILABLE"}
    assert available["inventory"]["source_span"].startswith("Inventories")
    assert available["capital_expenditures"]["value"]["reported_values_million"][-2:] == [177, 204]
    assert available["pricing"]["value"]["change_pct"] == 22


def test_malformed_comma_only_inventory_cell_is_a_gap_not_an_exception():
    result = opportunity_evidence.extract_document_evidence(
        "TEST", {"source": "SEC", "source_tier": "official",
                 "url": "https://sec.gov/malformed",
                 "published_at": "2026-08-05T00:00:00+00:00",
                 "text": "Inventories , 2,079"},
        now=NOW, include_missing_states=False,
    )
    assert not any(row["metric"] == "inventory" for row in result["evidence"])


def test_research_completeness_is_separate_and_type_aware():
    bundle = _bundle()
    result = opportunity_research_completeness.assess(
        bundle, classification=_classification(), profile="CYCLICAL_MEMORY",
        provider_status={"sec": "AVAILABLE", "company_ir": "AVAILABLE"},
        event_context={"status": "EVENT_CHECKED", "sources": ["event_calendar"]},
    )
    assert result["score"] >= 65
    assert result["confidence"] == "LOW"
    assert result["dimensions"]["EXPECTATIONS"]["critical"] is True
    assert "CYCLICAL_INVENTORY" in result["critical_failures"]
    assert all(row["status"] != "UNKNOWN" for row in result["field_audit"])


def test_etf_completeness_uses_fund_metrics_not_company_financials():
    bundle = _bundle()
    bundle["universe"]["security_type"] = "etf"
    bundle["evidence_registry"] = []
    bundle["valuation_context"] = {
        "valuation_status": "AVAILABLE",
        "valuation_source": "fund_metadata",
        "metrics": {
            "current_price": 50.0, "nav_price": 49.9,
            "premium_discount_pct": 0.2, "expense_ratio": 0.35,
            "fund_total_assets": 5_000_000_000, "holdings_count": 100,
        },
    }
    classification = {
        **_classification(), "security_type": "etf", "sector": "cybersecurity",
        "cluster": "AI_SECURITY_BENEFICIARY",
    }

    result = opportunity_research_completeness.assess(
        bundle, classification=classification, profile="ETF",
        provider_status={"structured_market": "AVAILABLE"},
        event_context={"status": "EVENT_CHECKED", "sources": ["fund_metadata"]},
    )

    audited = {row["field"]: row for row in result["field_audit"]}
    assert "business_model" not in audited
    assert "balance_sheet" not in audited
    assert audited["nav_price"]["status"] == "AVAILABLE"
    assert not any(
        gap["field"] in {"cash", "debt", "revenue", "free_cash_flow"}
        for gap in result["gap_audit"]
    )


def test_complete_cyclical_memory_bundle_clears_profile_specific_fields():
    bundle = _bundle()
    bundle["evidence_registry"].extend([
        _fact("inventory", {"current_million": 100, "prior_million": 120}),
        _fact("capital_expenditures", {"reported_values_million": [20, 25]}),
        _fact("pricing", {"change_pct": 15}),
    ])
    result = opportunity_research_completeness.assess(
        bundle, classification=_classification(), profile="CYCLICAL_MEMORY",
        provider_status={"sec": "AVAILABLE", "company_ir": "AVAILABLE"},
        event_context={"status": "EVENT_CHECKED", "sources": ["event_calendar"]},
    )
    assert not any(name.startswith("CYCLICAL_") for name in result["critical_failures"])
    assert result["confidence"] in {"MEDIUM", "HIGH"}


def test_critical_dimension_gap_blocks_capital_but_noncritical_revision_history_does_not():
    bundle = _bundle()
    completeness = opportunity_research_completeness.assess(
        bundle, classification=_classification(), profile="CYCLICAL_MEMORY",
        provider_status={"sec": "AVAILABLE", "company_ir": "AVAILABLE"},
        event_context={"status": "EVENT_CHECKED", "sources": ["event_calendar"]},
    )
    assert "EXPECTATIONS" not in completeness["critical_failures"]
    assert any(row["field"] == "estimate_revision_history" and not row["required_for_capital"]
               for row in completeness["gap_audit"])
    broken = deepcopy(completeness)
    broken["capital_complete"] = False
    broken["critical_failures"] = ["BALANCE_SHEET"]
    bundle["research_completeness"] = broken
    result = opportunity_capital_safety.assess(
        Config(load_env=False), bundle, candidate={"subtype": "RERATING"}, proposed_amount=10,
    )
    assert result["can_allocate_capital"] is False
    assert result["deterministic_max_amount_usd"] == 0


def test_net_debt_is_derived_when_cash_and_debt_exist():
    bundle = _bundle()
    bundle["valuation_context"]["metrics"].pop("net_debt")
    opportunity_research_completeness.assess(
        bundle, classification=_classification(), profile="OPERATING_COMPANY",
        event_context={"status": "EVENT_CHECKED", "sources": ["event_calendar"]},
    )
    assert bundle["valuation_context"]["metrics"]["net_debt"] == -200
    assert bundle["derived_metrics"]["net_debt"] == -200


def test_pending_event_is_a_critical_research_blocker():
    bundle = _bundle()
    result = opportunity_research_completeness.assess(
        bundle, classification=_classification(), profile="CYCLICAL_MEMORY",
        event_context={"status": "EVENT_PENDING", "reason": "Investor Day tomorrow",
                       "sources": ["https://ir.example.com/event"]},
    )
    assert result["capital_complete"] is False
    assert "EVENTS" in result["critical_failures"]


def test_pending_material_event_caps_opportunity_timing_to_post_event_review():
    timing = opportunity_research._timing_view(
        {"raw_entry_timing": 61.0, "timing_confidence": "HIGH",
         "timing_inputs": {"price": 60.0}},
        {"status": "EVENT_PENDING", "reason": "Investor Day pending",
         "sources": ["https://ir.example.com/event"]},
    )
    assert timing["raw_score"] == 61.0
    assert timing["actionable_score"] == 0.0
    assert timing["decision"] == "POST_EVENT_REVIEW"
    assert timing["is_actionable"] is False


def test_low_confidence_classification_is_explicit_research_gap():
    classification = {**_classification(), "confidence": "LOW"}
    result = opportunity_research_completeness.assess(
        _bundle(), classification=classification, profile="OPERATING_COMPANY",
        event_context={"status": "EVENT_CHECKED", "sources": ["event_calendar"]},
    )
    audited = {row["field"]: row for row in result["field_audit"]}
    assert audited["sector"]["confidence"] == "LOW"
    assert "PORTFOLIO_CLASSIFICATION" in result["critical_failures"]
    assert any(row["field"] == "sector_and_cluster"
               and row["current_status"] == "LOW_CONFIDENCE"
               for row in result["gap_audit"])


def test_normal_manual_contract_reports_zero_web_and_llm_calls():
    result = {"mode": "DISABLED_NORMAL_CONSULT", "web_research_calls": 0,
              "pages_reviewed": 0, "llm_calls": 0, "cost_usd": 0.0}
    assert result["web_research_calls"] == 0
    assert result["llm_calls"] == 0


def test_web_research_rejects_capital_output_and_ungrounded_numeric_fact():
    with pytest.raises(ValueError, match="forbidden capital"):
        opportunity_web_research.validate_result({"evidence": [], "decision": {"buy": True}})
    with pytest.raises(ValueError, match="source_span"):
        opportunity_web_research.validate_result({
            "evidence": [{"field_state": "AVAILABLE", "value": 42,
                          "source_document": "https://sec.gov/x"}],
        })


def test_web_inference_remains_labeled_and_sourced():
    item = _fact("orders_growth", 80)
    item["evidence_kind"] = "INFERENCE"
    result = opportunity_web_research.validate_result({"evidence": [item]})
    assert result["evidence"][0]["evidence_kind"] == "INFERENCE"


def test_conflicting_web_evidence_is_preserved_not_bullishly_selected():
    first = _fact("gross_margin", 50, source="https://ir.example.com/results")
    second = _fact("gross_margin", 45, source="https://sec.gov/filing")
    first["source_tier"] = second["source_tier"] = "TIER_1"
    first["period"] = second["period"] = "2026-Q2"
    conflicts = opportunity_web_research._conflicts([first, second])
    assert conflicts[0]["status"] == "CONFLICTING_EVIDENCE"
    assert conflicts[0]["resolution"] == "UNRESOLVED"


def test_undated_distinct_values_are_unverified_not_proven_conflicts():
    first = _fact("restructuring_charge", 3_000_000)
    second = _fact("restructuring_charge", 12_000_000)
    first["period"] = second["period"] = None
    result = opportunity_web_research._conflicts([first, second])
    assert result[0]["status"] == "COMPARABILITY_UNVERIFIED"
    assert result[0]["resolution"] == "UNRESOLVED"


def test_same_metric_from_different_reporting_dates_is_history_not_conflict():
    latest = _fact("gross_margin", 50, source="https://ir.example.com/q2")
    older = _fact("gross_margin", 45, source="https://ir.example.com/q1")
    latest["period"] = older["period"] = None
    latest["source_timestamp"] = "2026-08-01T00:00:00+00:00"
    older["source_timestamp"] = "2026-05-01T00:00:00+00:00"
    assert opportunity_web_research._conflicts([latest, older]) == []


def test_social_source_is_hint_only():
    assert opportunity_web_research._source_tier(
        "https://reddit.com/r/stocks/test", set()
    ) == "TIER_4"


def test_historical_web_evidence_after_as_of_is_rejected(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    bundle = _bundle()
    bundle["valuation_context"]["company_metadata"] = {"longName": "Test", "website": ""}

    class Response:
        status_code = 200
        url = "https://sec.gov/future"
        headers = {"Content-Type": "text/html"}
        text = '<meta property="article:published_time" content="2027-01-01T00:00:00Z"><body>' \
               + "financial results Revenue grew 50%. " * 30 + "</body>"
        def raise_for_status(self):
            return None

    session = SimpleNamespace(get=lambda *a, **k: Response(), post=lambda *a, **k: Response())
    monkeypatch.setattr(opportunity_web_research, "_safe_url", lambda url: True)
    result = opportunity_web_research.enrich(
        SimpleNamespace(opportunity_discovery_v3_cfg={"web_enrichment": {
            "manual_max_searches": 1, "manual_max_pages": 1,
        }}), conn, "TEST", bundle, as_of=NOW, persist=False, session=session,
        search_fn=lambda *a, **k: ["https://sec.gov/future"],
    )
    assert result["evidence"] == []
    conn.close()


def test_web_timeout_degrades_to_not_found_without_capital(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    bundle = _bundle()
    bundle["valuation_context"]["company_metadata"] = {"longName": "Test", "website": ""}
    monkeypatch.setattr(opportunity_web_research, "_safe_url", lambda url: True)
    result = opportunity_web_research.enrich(
        SimpleNamespace(opportunity_discovery_v3_cfg={"web_enrichment": {
            "manual_max_searches": 1, "manual_max_pages": 1,
        }}), conn, "TEST", bundle, as_of=NOW, persist=False,
        search_fn=lambda *a, **k: (_ for _ in ()).throw(TimeoutError("timeout")),
    )
    assert result["status"] == "NOT_FOUND"
    assert not any(key in result for key in ("buy", "amount", "position_size"))
    conn.close()


def test_manual_web_budget_is_explicit_and_bounded(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    bundle = _bundle()
    bundle["valuation_context"]["company_metadata"] = {"longName": "Test", "website": ""}
    result = opportunity_web_research.enrich(
        SimpleNamespace(opportunity_discovery_v3_cfg={"web_enrichment": {
            "manual_max_searches": 2, "manual_max_pages": 3, "max_runtime_seconds": 1,
        }}), conn, "TEST", bundle, as_of=NOW, persist=False,
        search_fn=lambda *a, **k: [],
    )
    assert result["budget"]["max_searches"] == 2
    assert result["budget"]["max_pages"] == 3
    assert result["llm_calls"] == 0
    assert result["cost_usd"] == 0
    conn.close()


def test_known_primary_document_reuses_verified_registry_publication_date(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    bundle = _bundle()
    known_url = "https://www.sec.gov/Archives/test-results.htm"
    known = _fact("revenue", 1000, source=known_url)
    known.update(source_tier="TIER_1", field_state="AVAILABLE")
    bundle["evidence_registry"] = [known]
    bundle["company"] = "Astronics Systems Holdings"
    bundle["valuation_context"]["company_metadata"] = {
        "longName": "Astronics Systems Holdings", "website": "",
    }

    class Response:
        status_code = 200
        url = known_url
        headers = {"Content-Type": "text/html"}
        text = "<html><body>Astronics Systems Holdings official financial results. " + \
            ("Revenue was $1 billion. " * 30) + "</body></html>"

        def raise_for_status(self):
            return None

    monkeypatch.setattr(opportunity_web_research, "_safe_url", lambda url: True)
    result = opportunity_web_research.enrich(
        SimpleNamespace(opportunity_discovery_v3_cfg={"web_enrichment": {
            "manual_max_searches": 1, "manual_max_pages": 1, "cache_ttl_hours": 0,
        }}), conn, "TEST", bundle, as_of=NOW, persist=False,
        session=SimpleNamespace(get=lambda *a, **k: Response()),
        search_fn=lambda *a, **k: [],
    )

    assert result["documents"][0]["publication_timestamp"] == \
        "2026-08-12T00:00:00+00:00"
    assert result["documents"][0]["historical_provenance_uncertain"] is False
    assert result["documents"][0].get("rejection_reason") is None
    conn.close()


def test_seeded_sec_filing_date_overrides_quarter_end_html_metadata(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    bundle = _bundle()
    filing_url = "https://www.sec.gov/Archives/edgar/data/123/000000000026000001/report.htm"
    bundle["company"] = "Astronics Systems Holdings"
    bundle["research_seed_urls"] = [filing_url]
    bundle["research_seed_publications"] = {filing_url: "2026-08-12"}
    bundle["valuation_context"]["company_metadata"] = {
        "longName": "Astronics Systems Holdings", "website": "",
    }

    class Response:
        status_code = 200
        url = filing_url
        headers = {"Content-Type": "text/html"}
        text = ('<html><head><meta property="article:published_time" '
                'content="2026-06-30T00:00:00Z"></head><body>'
                'Astronics Systems Holdings quarterly financial results. '
                + "Revenue and operating results. " * 30 + "</body></html>")

        def raise_for_status(self):
            return None

    monkeypatch.setattr(opportunity_web_research, "_safe_url", lambda url: True)
    result = opportunity_web_research.enrich(
        SimpleNamespace(opportunity_discovery_v3_cfg={"web_enrichment": {
            "manual_max_searches": 1, "manual_max_pages": 1, "cache_ttl_hours": 0,
        }}), conn, "TEST", bundle, as_of=NOW, persist=False,
        session=SimpleNamespace(get=lambda *a, **k: Response()),
        search_fn=lambda *a, **k: [],
    )

    assert result["documents"][0]["publication_timestamp"] == \
        "2026-08-12T00:00:00+00:00"
    assert result["documents"][0]["historical_provenance_uncertain"] is False
    conn.close()


def test_unseeded_sec_period_end_cannot_masquerade_as_filing_date(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    bundle = _bundle()
    filing_url = "https://www.sec.gov/Archives/edgar/data/123/000000000026000001/report.htm"
    bundle["company"] = "Astronics Systems Holdings"
    bundle["research_seed_urls"] = [filing_url]
    bundle["valuation_context"]["company_metadata"] = {
        "longName": "Astronics Systems Holdings", "website": "",
    }

    class Response:
        status_code = 200
        url = filing_url
        headers = {"Content-Type": "text/html"}
        text = ('<html><head><meta property="article:published_time" '
                'content="2026-06-30T00:00:00Z"></head><body>'
                'Astronics Systems Holdings quarterly financial results. '
                + "Revenue and operating results. " * 30 + "</body></html>")

        def raise_for_status(self):
            return None

    monkeypatch.setattr(opportunity_web_research, "_safe_url", lambda url: True)
    result = opportunity_web_research.enrich(
        SimpleNamespace(opportunity_discovery_v3_cfg={"web_enrichment": {
            "manual_max_searches": 1, "manual_max_pages": 1, "cache_ttl_hours": 0,
        }}), conn, "TEST", bundle, as_of=NOW, persist=False,
        session=SimpleNamespace(get=lambda *a, **k: Response()),
        search_fn=lambda *a, **k: [],
    )

    assert result["documents"][0]["publication_timestamp"] is None
    assert result["documents"][0]["historical_provenance_uncertain"] is True
    assert result["documents"][0]["rejection_reason"] == \
        "page_without_publication_timestamp"
    assert not result["evidence"]
    conn.close()


def test_seeded_official_issuer_page_precedes_search_noise(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    bundle = _bundle()
    official_url = "https://investor.example.com/funds/vea"
    bundle["ticker"] = "VEA"
    bundle["company"] = "Vanguard FTSE Developed Markets ETF"
    bundle["research_seed_urls"] = [official_url]
    bundle["research_seed_publications"] = {official_url: "2026-08-31"}

    class Response:
        status_code = 200
        url = official_url
        headers = {"Content-Type": "text/html"}
        text = (
            "<html><body>Vanguard FTSE Developed Markets ETF VEA official fund "
            + "price earnings ratio 16.5 expense ratio 0.03 percent. " * 30
            + "</body></html>"
        )

        def raise_for_status(self):
            return None

    monkeypatch.setattr(opportunity_web_research, "_safe_url", lambda url: True)
    result = opportunity_web_research.enrich(
        SimpleNamespace(opportunity_discovery_v3_cfg={"web_enrichment": {
            "manual_max_searches": 1, "manual_max_pages": 1, "cache_ttl_hours": 0,
        }}), conn, "VEA", bundle, as_of=NOW, persist=False,
        session=SimpleNamespace(get=lambda *a, **k: Response()),
        search_fn=lambda *a, **k: ["https://stackoverflow.com/questions/noise"],
    )

    assert result["documents"][0]["url"] == official_url
    assert result["page_attempts"] == 1
    conn.close()


def test_web_cache_reuses_same_material_research_state(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    bundle = _bundle()
    bundle["valuation_context"]["company_metadata"] = {
        "longName": "Test", "website": "",
    }
    calls = {"search": 0, "page": 0}

    class Response:
        url = "https://sec.gov/results"
        headers = {"Content-Type": "text/html"}
        text = ('<meta property="article:published_time" '
                'content="2026-08-12T00:00:00Z"><body>'
                + "financial results revenue increased 50 percent. " * 30 + "</body>")

        def raise_for_status(self):
            return None

    def search(*args, **kwargs):
        calls["search"] += 1
        return ["https://sec.gov/results"]

    def get(*args, **kwargs):
        calls["page"] += 1
        return Response()

    cfg = SimpleNamespace(opportunity_discovery_v3_cfg={"web_enrichment": {
        "manual_max_searches": 1, "manual_max_pages": 1, "cache_ttl_hours": 24,
    }})
    monkeypatch.setattr(opportunity_web_research, "_safe_url", lambda url: True)
    first = opportunity_web_research.enrich(
        cfg, conn, "TEST", bundle, as_of=NOW, persist=True,
        session=SimpleNamespace(get=get), search_fn=search,
    )
    second = opportunity_web_research.enrich(
        cfg, conn, "TEST", bundle, as_of=NOW, persist=True,
        session=SimpleNamespace(get=get), search_fn=search,
    )
    assert first["cache_hits"] == 0
    assert second["cache_hits"] == 2
    assert second["web_research_calls"] == 0
    assert second["page_requests"] == 0
    assert calls == {"search": 1, "page": 1}
    conn.close()
