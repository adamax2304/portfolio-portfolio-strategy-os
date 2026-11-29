from datetime import datetime, timezone
import json
from types import SimpleNamespace

from services import (agent_context, business_change, company_ir, db, macro_watch,
                      opportunity_evidence, opportunity_research,
                      opportunity_universe, sec_filings)


NOW = datetime(2026, 8, 12, 18, 0, tzinfo=timezone.utc)
NOK_OFFICIAL_EXCERPT = """
Nokia Corporation Report for Q2 and Half Year 2026 July 23, 2026.
Q2 net sales grew 9% year-on-year. Network Infrastructure net sales grew 12%.
Optical Networks net sales grew 20% and IP Networks net sales increased 16%.
Net sales to AI & Cloud customers grew 105%.
In Q2, our AI & Cloud order intake was EUR 2.8 billion, while sales more than doubled.
We secured long-term orders in both Optical Networks and IP Networks.
We expect around half of these orders to convert to revenue over the next twelve months.
Demand remains strong, while supply is the main constraint.
The integration of Infinera remains on track.
"""
AHCO_OFFICIAL_EXCERPT = """
AdaptHealth Corp. Announces Second Quarter 2026 Results August 4, 2026.
Net revenue was $740.3 million compared to $657.1 million, an increase of 12.7%.
Free cash flow was negative $48.4 million year-to-date 2026, compared to $73.3 million.
Net loss largely resulted from a $144.2 million pre-tax write down of goodwill.
We signed a definitive agreement to divest our Diabetes Health business.
The transition has impacted our margins and led us to lower our full-year outlook.
Adjusted EBITDA of $490 million to $520 million. Relative to our prior fiscal year
2026 Adjusted EBITDA guidance of $680 million to $730 million.
"""


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _document(ticker, text, url, published="2026-08-04T00:00:00+00:00"):
    return {
        "ticker": ticker, "source": "Official Company IR", "source_tier": "official",
        "published_at": published, "url": url, "text": text,
    }


def test_sec_headers_require_and_include_configured_contact():
    assert sec_filings.contact_is_configured("operator@example.org")
    assert not sec_filings.contact_is_configured("portfolio-os@example.com")
    header = sec_filings.headers("operator@example.org")["User-Agent"]
    assert "PortfolioStrategyOS/1.0" in header
    assert "operator@example.org" in header


def test_sec_provider_failure_is_explicit(monkeypatch):
    conn = _conn()
    cfg = SimpleNamespace(
        sec_contact_email="operator@example.org",
        is_sec_ready=lambda: True,
    )
    monkeypatch.setattr(
        sec_filings, "recent_company_filings",
        lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError("SEC timeout")),
    )
    result = company_ir.ingest_sec(cfg, conn, "TEST")
    assert result["status"] == "PROVIDER_UNAVAILABLE"
    health = conn.execute(
        "SELECT status FROM opportunity_provider_health WHERE provider='SEC'"
    ).fetchone()
    assert health["status"] == "PROVIDER_UNAVAILABLE"


def test_official_ir_document_identity_dedupes_same_content():
    conn = _conn()
    row = company_ir._identity(
        "TEST", "issuer-1", "https://ir.example.org/q2", "official results",
        NOW.isoformat(), "EARNINGS_RELEASE", "Official Company IR",
    )
    _, first = db.save_opportunity_document(conn, row)
    _, second = db.save_opportunity_document(conn, row)
    assert first is True
    assert second is False
    assert conn.execute("SELECT COUNT(*) n FROM opportunity_documents").fetchone()["n"] == 1


def test_official_ir_identity_removes_url_fragments():
    row = company_ir._identity(
        "TEST", "issuer-1", "https://ir.example.org/q2#results", "official results",
        NOW.isoformat(), "EARNINGS_RELEASE", "Official Company IR",
    )
    assert row["source_url"] == "https://ir.example.org/q2"


def test_official_ir_listing_pages_are_not_documents():
    assert company_ir._is_listing_page("https://example.org/investor-relations/")
    assert company_ir._is_listing_page("https://example.org/blogs/earnings")
    assert company_ir._is_listing_page("https://example.org/pages/investor-relations")
    assert not company_ir._is_listing_page("https://example.org/earnings/q2-2026-results")


def test_official_ir_success_with_unsupported_extras_is_available_with_gaps(monkeypatch):
    conn = _conn()
    db.upsert_global_discovery_security(conn, {
        "canonical_id": "issuer:test:NYSE:TEST", "ticker": "TEST",
        "company_name": "Test Corp", "exchange": "NYSE", "country": "US",
        "security_type": "equity", "issuer_id": "issuer:test", "source": "test",
        "last_verified": NOW.isoformat(), "eligibility_status": "ELIGIBLE", "metadata": {},
    })
    db.upsert_opportunity_issuer_source(conn, {
        "issuer_id": "issuer:test", "company_name": "Test Corp",
        "official_ir_domain": "ir.example.org", "official_ir_url": "https://ir.example.org/results",
        "status": "VERIFIED", "source_confidence": "HIGH", "last_verified": NOW.isoformat(),
    })

    class Response:
        status_code = 200

        def __init__(self, url):
            self.url = url
            self.headers = {"Content-Type": "application/pdf" if url.endswith(".pdf") else "text/html"}
            self.text = "<html><body>Test Corp earnings results August 4, 2026. " + "Revenue grew 8%. " * 40 + "</body></html>"

        def raise_for_status(self):
            return None

    monkeypatch.setattr(company_ir, "_get", lambda url, **kwargs: Response(url))
    monkeypatch.setattr(
        company_ir, "_candidate_links",
        lambda *args, **kwargs: ["https://ir.example.org/results.pdf"],
    )
    monkeypatch.setattr(
        company_ir, "_pdf_text",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("malformed PDF")),
    )
    result = company_ir.ingest_official_ir(
        SimpleNamespace(), conn, "TEST", as_of=NOW, persist=False,
    )
    assert result["documents"]
    assert result["status"] == "AVAILABLE_WITH_GAPS"


def test_official_ir_ingests_grounded_pdf_text(monkeypatch):
    conn = _conn()
    db.upsert_global_discovery_security(conn, {
        "canonical_id": "issuer:test:NYSE:TEST", "ticker": "TEST",
        "company_name": "Test Corp", "exchange": "NYSE", "country": "US",
        "security_type": "equity", "issuer_id": "issuer:test", "source": "test",
        "last_verified": NOW.isoformat(), "eligibility_status": "ELIGIBLE", "metadata": {},
    })
    db.upsert_opportunity_issuer_source(conn, {
        "issuer_id": "issuer:test", "company_name": "Test Corp",
        "official_ir_domain": "ir.example.org",
        "official_ir_url": "https://ir.example.org/results", "status": "VERIFIED",
        "source_confidence": "HIGH", "last_verified": NOW.isoformat(),
    })

    class Response:
        status_code = 200
        content = b"pdf"

        def __init__(self, url):
            self.url = url
            self.headers = {"Content-Type": "application/pdf" if url.endswith(".pdf")
                            else "text/html"}
            self.text = "<html><body>Test Corp results</body></html>"

        def raise_for_status(self):
            return None

    monkeypatch.setattr(company_ir, "_get", lambda url, **kwargs: Response(url))
    monkeypatch.setattr(
        company_ir, "_candidate_links",
        lambda *args, **kwargs: ["https://ir.example.org/results.pdf"],
    )
    monkeypatch.setattr(
        company_ir, "_pdf_text",
        lambda *args, **kwargs: "August 4, 2026 Test Corp investor presentation. "
        + "Revenue increased 30%. " * 30,
    )
    result = company_ir.ingest_official_ir(
        SimpleNamespace(), conn, "TEST", as_of=NOW, persist=False,
    )
    assert result["status"] == "AVAILABLE"
    assert result["documents"][0]["metadata"]["content_format"] == "PDF"
    assert result["documents"][0]["published_at"] == "2026-08-04T00:00:00+00:00"


def test_adr_security_uses_issuer_level_ir_source():
    conn = _conn()
    db.upsert_global_discovery_security(conn, {
        "canonical_id": "NASDAQ:NOK", "ticker": "NOK", "company_name": "Nokia ADR",
        "exchange": "NYSE", "country": "FI", "security_type": "adr",
        "issuer_id": "issuer-nokia", "source": "test", "last_verified": NOW.isoformat(),
        "eligibility_status": "ELIGIBLE", "metadata": {},
    })
    db.upsert_opportunity_issuer_source(conn, {
        "issuer_id": "issuer-nokia", "company_name": "Nokia Corporation",
        "official_ir_domain": "nokia.com", "official_ir_url": "https://www.nokia.com/investors",
        "status": "VERIFIED", "source_confidence": "HIGH", "last_verified": NOW.isoformat(),
    })
    issuer_id, source = company_ir._issuer_row(conn, "NOK")
    assert issuer_id == "issuer-nokia"
    assert source["official_ir_domain"] == "nokia.com"


def test_universe_upsert_can_promote_name_identity_to_cik():
    conn = _conn()
    base = {
        "ticker": "NOK", "company_name": "Nokia Oyj", "exchange": "NYSE",
        "country": "US_LISTED", "security_type": "equity", "cik": None,
        "market_cap": None, "avg_dollar_volume": None, "source": "NASDAQ_TRADER",
        "last_verified": "2026-08-11T00:00:00+00:00",
        "eligibility_status": "PENDING_MARKET_DATA", "eligibility_reason": "pending",
        "metadata": {},
    }
    db.upsert_global_discovery_security(conn, {
        **base, "canonical_id": "NAME:old:NYSE:NOK", "issuer_id": "NAME:old",
    })
    db.upsert_opportunity_issuer_source(conn, {
        "issuer_id": "NAME:old", "company_name": "Nokia Oyj",
        "official_ir_domain": "nokia.com", "official_ir_url": "https://www.nokia.com/investors",
        "status": "VERIFIED", "source_confidence": "HIGH",
        "last_verified": "2026-08-11T00:00:00+00:00",
    })
    db.upsert_global_discovery_security(conn, {
        **base, "canonical_id": "CIK:0000924613:NYSE:NOK", "issuer_id": "CIK:0000924613",
        "cik": "924613", "source": "NASDAQ_TRADER+SEC",
        "last_verified": "2026-08-12T00:00:00+00:00",
    })
    row = db.global_discovery_security(conn, "NOK")
    assert row["canonical_id"] == "CIK:0000924613:NYSE:NOK"
    assert row["issuer_id"] == "CIK:0000924613"
    assert db.opportunity_issuer_source(conn, "CIK:0000924613")["official_ir_domain"] == "nokia.com"
    assert conn.execute(
        "SELECT COUNT(*) FROM global_discovery_universe WHERE ticker='NOK' AND exchange='NYSE'"
    ).fetchone()[0] == 1


def test_agent_bundle_drops_raw_provider_payloads():
    bundle = {
        "ticker": "TEST", "business_change_summary": {"triggers": []},
        "expectation_change_summary": {
            "decision": "RESEARCH_NOW", "reasons": ["reason"] * 20,
            "data_quality": {
                "analyst_revision_feed": "AVAILABLE",
                "providers": {
                    "yahoo": {
                        "status": "AVAILABLE", "capability": "CONSENSUS_ONLY",
                        "raw_payload": "x" * 100_000,
                    }
                },
            },
        },
        "evidence_registry": [],
    }
    compact = opportunity_research.compact_bundle(bundle, review=True)
    yahoo = compact["expectation_change_summary"]["data_quality"]["providers"]["yahoo"]
    assert yahoo == {"status": "AVAILABLE", "capability": "CONSENSUS_ONLY"}
    assert len(compact["expectation_change_summary"]["reasons"]) == 5


def test_final_review_bundle_has_a_hard_size_bound():
    bundle = {
        "ticker": "TEST",
        "research_completeness": {
            "score": 80, "confidence": "MEDIUM",
            "dimensions": {str(i): "x" * 10_000 for i in range(20)},
            "critical_failures": ["missing estimate breadth"],
        },
        "web_research": {"documents": ["x" * 100_000]},
        "capital_safety": {
            "can_allocate_capital": False,
            "fallback_action": "RESEARCH_REQUIRED",
            "missing_requirements": ["fresh timing"],
            "trade_construction": {"raw": "x" * 100_000},
        },
        "valuation_context": {
            "valuation_status": "FAIR", "raw_provider": "x" * 100_000,
        },
        "business_change_summary": {"triggers": ["x" * 10_000] * 20},
        "expectation_change_summary": {"reasons": ["x" * 10_000] * 20},
        "evidence_registry": [],
    }
    compact = opportunity_research.compact_bundle(bundle, review=True)
    assert "web_research" not in compact
    assert "dimensions" not in compact["research_completeness"]
    assert "trade_construction" not in compact["capital_safety"]
    assert len(json.dumps(compact)) < 20_000


def test_opportunity_agent_transport_omits_large_signal_details():
    signal = SimpleNamespace(as_dict=lambda: {
        "ticker": "NOK", "mode": "opportunity", "action": "buy",
        "amount_usd": 10.0, "score": 70.0, "confidence": 65.0,
        "horizon": "3-12 months", "thesis": ["grounded"], "risks": ["risk"],
        "ai_review_details": {"raw": "x" * 100_000},
        "market_structure_detail": {"raw": "x" * 100_000},
    })
    compact = agent_context.compact_opportunity_signal(signal)
    assert compact["ticker"] == "NOK"
    assert compact["amount_usd"] == 10.0
    assert "ai_review_details" not in compact
    assert "market_structure_detail" not in compact


def test_compact_evidence_keeps_ids_and_bounds_source_spans():
    bundle = {
        "evidence_registry": [{
            "evidence_id": "ev-1", "metric": "orders_growth",
            "field_state": "AVAILABLE", "source_document": "d" * 1000,
            "source_span": "s" * 5000,
        }],
    }
    row = opportunity_research.compact_bundle(bundle)["evidence_registry"][0]
    assert row["evidence_id"] == "ev-1"
    assert len(row["source_document"]) == 300
    assert len(row["source_span"]) == 500


def test_company_scope_does_not_become_fake_segment_in_real_style_text():
    result = opportunity_evidence.extract_document_evidence(
        "TEST", _document(
            "TEST", "Company revenue increased 8%. Financial Results Q2 compared to Q2 "
            "reported net sales increased 8%. Optical Networks net sales grew 20%.",
            "https://ir.example.org/q2",
        ), now=NOW,
    )
    segments = [row["entity"] for row in result["evidence"]
                if row["field_state"] == "AVAILABLE" and row["scope"] == "segment"]
    assert segments == ["Optical Networks"]


def test_period_headline_does_not_become_fake_segment():
    result = opportunity_evidence.extract_document_evidence(
        "TEST", _document(
            "TEST", "Q2 fueled by growing AI & Cloud demand Q2 net sales grew 9%. "
            "Network Infrastructure net sales grew 12%.",
            "https://ir.example.org/q2",
        ), now=NOW,
    )
    segments = [row["entity"] for row in result["evidence"]
                if row["field_state"] == "AVAILABLE" and row["scope"] == "segment"]
    assert segments == ["Network Infrastructure"]


def test_table_period_and_not_meaningful_labels_are_not_business_entities():
    result = opportunity_evidence.extract_document_evidence(
        "TEST", _document(
            "TEST", "Y/Y 2026 2025 Y/Y Revenue $20,248 $7,355 up 175%. "
            "Not a meaningful figure Revenue ($ in millions) 2026 2025 Y/Y "
            "Datacenter $5,153 $960 up 437%.",
            "https://ir.example.org/results",
        ), now=NOW,
    )
    entities = {
        str(row.get("entity")) for row in result["evidence"]
        if row.get("field_state") == "AVAILABLE"
        and row.get("scope") in {"segment", "customer_group", "end_market"}
    }
    assert "Y/Y 2026 2025 Y/Y" not in entities
    assert "Not a meaningful figure" not in entities


def test_scope_label_migration_quarantines_legacy_active_fact_and_snapshot():
    conn = _conn()
    conn.execute(
        "DELETE FROM schema_migration_log WHERE name=?",
        ("opportunity_v33_quarantine_non_entity_scope_labels",),
    )
    item = opportunity_evidence.make_evidence(
        ticker="TEST", metric="revenue_growth", scope="segment", value=175,
        entity="Y/Y 2026 2025 Y/Y", unit="percent", period=None,
        source_type="company_release", source_document="https://ir.example/results",
        source_timestamp=NOW.isoformat(), source_span="Y/Y 2026 2025 Y/Y up 175%",
        now=NOW,
    )
    db.save_opportunity_evidence(conn, item)
    conn.execute(
        "INSERT INTO business_change_snapshots "
        "(ticker,period_end,document_date,document_type,source,source_tier,metrics_json,"
        "evidence_json,data_quality_json,fingerprint,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("TEST", None, NOW.isoformat(), "EARNINGS_RELEASE", "Company IR", "TIER_1",
         "{}", json.dumps([item]), "{}", "legacy-scope-snapshot", NOW.isoformat()),
    )
    conn.commit()

    db.init_db(conn)

    status = conn.execute(
        "SELECT status FROM opportunity_evidence_registry WHERE evidence_id=?",
        (item["evidence_id"],),
    ).fetchone()[0]
    assert status == "INVALIDATED_SCOPE_V2"
    assert conn.execute(
        "SELECT COUNT(*) FROM business_change_snapshots WHERE fingerprint='legacy-scope-snapshot'"
    ).fetchone()[0] == 0
    conn.close()


def test_company_growth_does_not_borrow_nearby_metric_percentage():
    result = opportunity_evidence.extract_document_evidence(
        "TEST", _document(
            "TEST", "Net sales of $3,274 million, 24% higher than last year. "
            "Operating profit up 44%. Revenue discussed above while Subscribers grew 19%.",
            "https://ir.example.org/q2",
        ), now=NOW,
    )
    company_growth = [row["value"] for row in result["evidence"]
                      if row["field_state"] == "AVAILABLE"
                      and row["metric"] == "revenue_growth"
                      and row["scope"] == "company"]
    assert 44.0 not in company_growth
    assert 19.0 not in company_growth


def test_segment_net_revenue_growth_is_not_company_growth():
    result = opportunity_evidence.extract_document_evidence(
        "TEST", _document(
            "TEST", "Data Center segment net revenue of $6.7 billion for the three months "
            "ended June 27, 2026 increased by 107%.",
            "https://ir.example.org/q2",
        ), now=NOW,
    )
    growth = [row for row in result["evidence"]
              if row["field_state"] == "AVAILABLE" and row["metric"] == "revenue_growth"]
    assert [(row["scope"], row["entity"], row["value"]) for row in growth] == [
        ("segment", "Data Center", 107.0)
    ]


def test_repeated_table_heading_is_normalized_to_segment_scope():
    result = opportunity_evidence.extract_document_evidence(
        "TEST", _document(
            "TEST", "Table of Contents Data Center Data Center net revenue of $6.7 billion "
            "for the three months ended June 27, 2026 increased by 107%.",
            "https://ir.example.org/q2",
        ), now=NOW,
    )
    growth = [row for row in result["evidence"]
              if row["field_state"] == "AVAILABLE" and row["metric"] == "revenue_growth"]
    assert [(row["scope"], row["entity"], row["value"]) for row in growth] == [
        ("segment", "Data Center", 107.0)
    ]


def test_document_reconciliation_supersedes_removed_parser_fact():
    conn = _conn()
    stale = opportunity_evidence.make_evidence(
        ticker="TEST", metric="revenue_growth", scope="company", value=44,
        unit="percent", period="Q2 2026", source_type="company_release",
        source_document="https://ir.example.org/q2", source_timestamp=NOW.isoformat(),
        source_span="Operating profit up 44%", confidence="HIGH",
        extraction_method="deterministic_text", now=NOW,
    )
    db.save_opportunity_evidence(conn, stale)
    changed = db.reconcile_document_evidence(
        conn, "TEST", "https://ir.example.org/q2", active_evidence_ids=[]
    )
    assert changed == 1
    assert db.opportunity_evidence(conn, "TEST") == []
    assert conn.execute(
        "SELECT status FROM opportunity_evidence_registry WHERE evidence_id=?",
        (stale["evidence_id"],),
    ).fetchone()["status"] == "SUPERSEDED_PARSER_VERSION"


def test_inactive_evidence_is_excluded_but_preserved_for_audit():
    conn = _conn()
    active = opportunity_evidence.make_evidence(
        ticker="TEST", metric="revenue_growth", scope="company", value=8,
        unit="percent", period="Q2 2026", source_type="company_release",
        source_document="https://ir.example.org/q2", source_timestamp=NOW.isoformat(),
        source_span="Company revenue grew 8%.", confidence="HIGH",
        extraction_method="deterministic_text", now=NOW,
    )
    inactive = {**active, "evidence_id": "ev_inactive", "fingerprint": "fp_inactive",
                "status": "INVALIDATED_SCOPE"}
    db.save_opportunity_evidence(conn, active)
    db.save_opportunity_evidence(conn, inactive)
    assert [row["evidence_id"] for row in db.opportunity_evidence(conn, "TEST")] == [
        active["evidence_id"]
    ]
    assert conn.execute(
        "SELECT COUNT(*) FROM opportunity_evidence_registry WHERE evidence_id='ev_inactive'"
    ).fetchone()[0] == 1


def test_listing_page_migration_quarantines_evidence_and_removes_document():
    conn = _conn()
    document = company_ir._identity(
        "TEST", "issuer", "https://ir.example.org/earnings", "listing page content",
        NOW.isoformat(), "MATERIAL_PRESS_RELEASE", "Official Company IR",
    )
    db.save_opportunity_document(conn, document)
    evidence = opportunity_evidence.make_evidence(
        ticker="TEST", metric="revenue_growth", scope="company", value=8,
        unit="percent", period="Q2 2026", source_type="company_release",
        source_document="https://ir.example.org/earnings", source_timestamp=NOW.isoformat(),
        source_span="Company revenue grew 8%.", confidence="HIGH",
        extraction_method="deterministic_text", now=NOW,
    )
    db.save_opportunity_evidence(conn, evidence)
    conn.execute(
        "DELETE FROM schema_migration_log WHERE name='opportunity_v32_quarantine_ir_listing_pages_v2'"
    )
    db._migrate_opportunity_listing_page_artifacts(conn)
    assert db.opportunity_documents(conn, "TEST") == []
    assert db.opportunity_evidence(conn, "TEST") == []
    assert conn.execute(
        "SELECT status FROM opportunity_evidence_registry WHERE evidence_id=?",
        (evidence["evidence_id"],),
    ).fetchone()["status"] == "INVALIDATED_LISTING_PAGE"


def test_nokia_real_document_style_positive_transformation_reaches_research():
    snapshot = business_change.normalize_document(
        "NOK", _document(
            "NOK", NOK_OFFICIAL_EXCERPT, "https://www.nokia.com/newsroom/q2-2026/",
            "2026-07-23T03:00:00+00:00",
        ), now=NOW,
    )
    state = business_change.evaluate_discovery(
        ticker="NOK", snapshots=[snapshot], expectation={
            "expectation_momentum": 0.95, "components": {"expectation_change": 20},
        },
        quote=SimpleNamespace(market_cap=25_000_000_000, avg_dollar_volume=40_000_000,
                              forward_pe=16, return_20d_pct=-8),
        as_of=NOW,
    )
    classes = {row["class"] for row in state["triggers"] if row["direction"] == "POSITIVE"}
    assert {"CUSTOMER_MIX_SHIFT", "ORDER_INFLECTION", "CAPACITY_CONSTRAINT",
            "M&A_TRANSFORMATION"}.issubset(classes)
    assert state["decision"] == "RESEARCH_NOW"
    assert state["discovery_stage"] == "BUSINESS_LEADS"


def test_ahco_real_document_style_negative_reset_cannot_be_repaired_by_oversold():
    snapshot = business_change.normalize_document(
        "AHCO", _document(
            "AHCO", AHCO_OFFICIAL_EXCERPT, "https://adapthealth.com/q2-2026",
        ), now=NOW,
    )
    state = business_change.evaluate_discovery(
        ticker="AHCO", snapshots=[snapshot], expectation={
            "components": {"expectation_change": 10}, "ownership_context": "insider_buy",
        },
        quote=SimpleNamespace(market_cap=500_000_000, avg_dollar_volume=10_000_000,
                              forward_pe=5, return_20d_pct=-55, rsi=18),
        as_of=NOW,
    )
    classes = {row["class"] for row in state["triggers"]}
    assert {"GUIDANCE_CUT", "FCF_DETERIORATION", "IMPAIRMENT",
            "BUSINESS_PERIMETER_CHANGE", "FUNDAMENTAL_RESET"}.issubset(classes)
    assert state["decision"] == "RISK_REVIEW"
    assert state["discovery_stage"] == "NEGATIVE_RESET"


def test_non_persisting_rescore_keeps_in_memory_document_evidence():
    conn = _conn()
    cfg = SimpleNamespace(opportunity_discovery_v3_cfg={
        "research_priority_min": 58, "watch_priority_min": 35,
        "strong_trigger_score": 72,
    })
    quote = SimpleNamespace(market_cap=20_000_000_000, avg_dollar_volume=10_000_000,
                            forward_pe=16, return_20d_pct=-5)
    initial = business_change.scan_universe(
        cfg, conn, ["NOK"], {"NOK": quote}, documents=[_document(
            "NOK", NOK_OFFICIAL_EXCERPT, "https://www.nokia.com/newsroom/q2-2026/",
            "2026-07-23T03:00:00+00:00",
        )], now=NOW, persist=False,
    )
    rescored = business_change.rescore_with_expectations(
        cfg, conn, initial, {"NOK": {
            "expectation_momentum": 0.95, "components": {"expectation_change": 20},
        }}, {"NOK": quote}, now=NOW, persist=False,
    )["NOK"]
    assert rescored["decision"] == "RESEARCH_NOW"
    assert any(row["class"] == "CUSTOMER_MIX_SHIFT" for row in rescored["triggers"])


def test_non_persisting_rescore_prefers_fresh_parser_snapshot_for_same_fingerprint():
    conn = _conn()
    cfg = SimpleNamespace(opportunity_discovery_v3_cfg={
        "research_priority_min": 58, "watch_priority_min": 35,
        "strong_trigger_score": 72,
    })
    quote = SimpleNamespace(market_cap=20_000_000_000, avg_dollar_volume=10_000_000,
                            forward_pe=16, return_20d_pct=-5)
    document = _document(
        "NOK", "Revenue increased 8%.", "https://example.com/results",
        "2026-08-01T00:00:00+00:00",
    )
    old = business_change.normalize_document("NOK", document, now=NOW)
    db.save_business_change_snapshot(conn, old)
    fresh = business_change.normalize_document("NOK", {
        **document,
        "text": "Revenue increased 8%. Inventories 100 120.",
    }, now=NOW)
    # Document identity intentionally stays the same across parser versions.
    fresh["fingerprint"] = old["fingerprint"]
    state = business_change.evaluate_discovery(
        ticker="NOK", snapshots=[fresh], expectation={}, quote=quote,
        cfg=cfg.opportunity_discovery_v3_cfg, as_of=NOW,
    )
    state["_source_snapshots"] = [fresh]
    rescored = business_change.rescore_with_expectations(
        cfg, conn, {"NOK": state}, {"NOK": {}}, {"NOK": quote},
        now=NOW, persist=False,
    )["NOK"]
    assert rescored["_source_snapshots"][0]["metrics"]["inventory"][
        "current_million"] == 100


def test_document_as_of_excludes_future_publication_and_late_retrieval():
    conn = _conn()
    old = company_ir._identity(
        "TEST", "issuer", "https://ir.example.org/old", "old", "2026-01-01T00:00:00+00:00",
        "EARNINGS_RELEASE", "Official Company IR",
    )
    old["retrieved_at"] = "2026-01-02T00:00:00+00:00"
    future = company_ir._identity(
        "TEST", "issuer", "https://ir.example.org/future", "future",
        "2026-08-12T00:00:00+00:00", "EARNINGS_RELEASE", "Official Company IR",
    )
    db.save_opportunity_document(conn, old)
    db.save_opportunity_document(conn, future)
    rows = db.opportunity_documents(conn, "TEST", as_of="2026-02-01T00:00:00+00:00")
    assert [row["source_url"] for row in rows] == ["https://ir.example.org/old"]


def test_telegram_news_is_hint_only_but_can_enter_changed_pool():
    conn = _conn()
    db.upsert_global_discovery_security(conn, {
        "canonical_id": "NASDAQ:TEST", "ticker": "TEST", "company_name": "Test Inc",
        "exchange": "NASDAQ", "country": "US", "security_type": "equity",
        "issuer_id": "issuer-test", "source": "test", "last_verified": NOW.isoformat(),
        "eligibility_status": "ELIGIBLE", "metadata": {},
    })
    db.save_macro_signal(conn, {
        "channel": "trusted-channel", "headline": "$TEST reports a material contract",
        "url": "https://t.me/trusted-channel/1", "categories": [], "severity": 0,
        "kill_switch_candidate": False, "published_at": NOW.isoformat(),
    })
    documents = macro_watch.opportunity_news_documents(conn, now=NOW)
    assert documents[0]["source_tier"] == "hint"
    result = opportunity_universe.ingest_changed_pool(conn, documents=documents, as_of=NOW)
    assert result["tickers"] == ["TEST"]
    row = conn.execute(
        "SELECT source,priority_hint FROM opportunity_changed_tickers WHERE ticker='TEST'"
    ).fetchone()
    assert row["source"] == "Telegram:trusted-channel"
    assert row["priority_hint"] == 40
    normalized = business_change.normalize_document("TEST", documents[0], now=NOW)
    assert normalized["source_tier"] == "HINT_ONLY"


def test_legacy_telegram_changed_rows_are_clamped_to_hint_priority():
    conn = _conn()
    db.save_changed_ticker(conn, {
        "ticker": "TEST", "trigger_type": "NEWS_TELEGRAM_CORPORATE_HINT",
        "trigger_timestamp": NOW.isoformat(), "source": "Telegram:trusted-channel",
        "priority_hint": 60, "metadata": {"source_tier": "hint"},
        "dedupe_key": "legacy-telegram-hint",
    })
    conn.execute(
        "DELETE FROM schema_migration_log "
        "WHERE name='opportunity_v32_clamp_telegram_hint_priority'"
    )
    db._migrate_opportunity_telegram_hint_priority(conn)
    row = conn.execute(
        "SELECT priority_hint FROM opportunity_changed_tickers WHERE dedupe_key=?",
        ("legacy-telegram-hint",),
    ).fetchone()
    assert row["priority_hint"] == 40
