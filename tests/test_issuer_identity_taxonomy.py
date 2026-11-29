from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from app.config import Config
from services import (db, issuer_identity, issuer_taxonomy_audit,
                      opportunity_classification, opportunity_evidence,
                      opportunity_research, opportunity_universe,
                      runtime_identity)


NOW = datetime(2026, 8, 17, 12, 0, tzinfo=timezone.utc)


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def test_verified_cross_listings_resolve_to_one_issuer_and_preferred_security():
    conn = _conn()
    cases = (
        ("WTKWY", "WKL.AS", "ISIN:NL0000395903", "WTKWY", 1.0),
        ("DASTY", "DSY.PA", "ISIN:FR0014003TT8", "DASTY", 1.0),
        ("CGEMY", "CAP.PA", "ISIN:FR0000125338", "CGEMY", 0.2),
        ("RELX", "REL.L", "CIK:0000929869", "RELX", 1.0),
        ("SAP", "SAP.DE", "CIK:0001000184", "SAP", 1.0),
    )
    for adr, local, issuer_id, preferred, ratio in cases:
        left = issuer_identity.resolve(conn, adr)
        right = issuer_identity.resolve(conn, local)
        assert left["issuer_id"] == right["issuer_id"] == issuer_id
        assert right["requested_symbol"] == local
        assert right["resolved_symbol"] == preferred
        assert left["identity_valid"] is True
        assert float(left["resolved_security"]["ordinary_shares_per_adr"]) == ratio


def test_cross_listing_dedupes_discovery_and_entity_resolution():
    conn = _conn()
    assert issuer_identity.dedupe_tickers(
        conn, ["WKL.AS", "WTKWY", "DSY.PA", "DASTY"]
    ) == ["WTKWY", "DASTY"]
    securities = [
        db.global_discovery_security(conn, "WKL.AS"),
        db.global_discovery_security(conn, "WTKWY"),
    ]
    mapped = opportunity_universe.resolve_entities(
        "Wolters Kluwer released results", [row for row in securities if row]
    )
    assert mapped["status"] == "MAPPED"
    assert mapped["issuer_id"] == "ISIN:NL0000395903"
    assert set(mapped["matched_listings"]) == {"WKL.AS", "WTKWY"}
    tri = issuer_identity.resolve(conn, "TRI.TO")
    assert tri["issuer_id"] == "CIK:0001075124"
    assert tri["resolved_symbol"] == "TRI"
    assert tri["requested_symbol"] == "TRI.TO"


def test_missing_adr_ratio_blocks_identity_and_cross_listing_per_share_reuse():
    conn = _conn()
    conn.execute(
        "UPDATE security_master SET ordinary_shares_per_adr=NULL WHERE ticker='DASTY'"
    )
    conn.commit()
    resolution = issuer_identity.resolve(conn, "DASTY")
    assert resolution["identity_valid"] is False
    normalization = issuer_identity.valuation_normalization(
        resolution, {"valuation_source": "issuer_ordinary_metrics"}
    )
    assert normalization["status"] == "BLOCKED_ADR_RATIO_UNVERIFIED"
    assert normalization["per_share_cross_listing_reuse_allowed"] is False


def test_relx_and_now_provider_sector_conflicts_use_official_economics():
    cfg = Config(load_env=False)
    conn = _conn()
    relx = opportunity_classification.classify(
        cfg, "RELX", conn=conn, force_refresh=True,
        universe_row=db.global_discovery_security(conn, "RELX"),
        metadata={"sector": "Healthcare", "industry": "Medical Information"},
    )
    now = opportunity_classification.classify(
        cfg, "NOW", conn=conn, force_refresh=True,
        universe_row=db.global_discovery_security(conn, "NOW"),
        metadata={"sector": "Financial Services", "industry": "Banks"},
    )
    assert relx["sector"] == "ai_productivity_tier_c"
    assert relx["primary_theme"] == "professional_information_analytics"
    assert relx["economic_clusters"] == ["AI_PRODUCTIVITY_TIER_C"]
    assert relx["conflicts"][0]["resolution"] == "OFFICIAL_BUSINESS_EVIDENCE_PREFERRED"
    assert now["sector"] == "ai_productivity_tier_c"
    assert now["primary_theme"] == "enterprise_workflow_software"
    assert now["economic_clusters"] == ["AI_PRODUCTIVITY_TIER_C"]


def test_foreign_tier_c_mappings_are_generic_and_share_canonical_taxonomy():
    cfg = Config(load_env=False)
    conn = _conn()
    expected = {
        "WTKWY": "professional_information_analytics",
        "DASTY": "engineering_simulation_virtual_twins",
        "CGEMY": "technology_consulting_services",
        "SAP": "enterprise_application_software",
    }
    for ticker, theme in expected.items():
        result = opportunity_classification.classify(
            cfg, ticker, conn=conn, force_refresh=True,
            universe_row=db.global_discovery_security(conn, ticker),
        )
        assert result["primary_theme"] == theme
        assert result["economic_clusters"] == ["AI_PRODUCTIVITY_TIER_C"]
        assert result["sector"] == "ai_productivity_tier_c"
        assert result["portfolio_sector_status"] == "AVAILABLE"


def test_us_tier_c_positive_controls_remain_stable():
    cfg = Config(load_env=False)
    conn = _conn()
    expected = {
        "TRI": ("ai_productivity_tier_c", "professional_information_analytics"),
        "TRV": ("ai_productivity_tier_c", "insurance_underwriting_claims"),
        "EBAY": ("ai_productivity_tier_c", "online_marketplace"),
        "EXPE": ("consumer_discretionary_travel", "online_travel_marketplace"),
    }
    for ticker, (sector, theme) in expected.items():
        result = opportunity_classification.classify(
            cfg, ticker, conn=conn, force_refresh=True,
            universe_row=db.global_discovery_security(conn, ticker),
        )
        assert result["sector"] == sector
        assert result["primary_theme"] == theme
        assert result["economic_clusters"] == (["NON_AI_OTHER"] if ticker == "EXPE"
                                                else ["AI_PRODUCTIVITY_TIER_C"])
        assert result["confidence"] == "HIGH"


def test_unresolved_classification_refreshes_from_cached_official_document():
    cfg = Config(load_env=False)
    conn = _conn()
    issuer_id = "CIK:NUCLEAR_TEST"
    db.upsert_issuer(conn, {
        "issuer_id": issuer_id, "legal_name": "Nuclear Test Inc.",
        "common_name": "Nuclear Test", "identity_confidence": "HIGH",
        "status": "VERIFIED", "source_tier": "TIER_1", "metadata": {},
    })
    db.upsert_issuer_classification(conn, {
        "issuer_id": issuer_id, "sector": None, "industry": None,
        "primary_theme": None, "secondary_themes": [], "economic_clusters": [],
        "confidence": "LOW", "status": "UNRESOLVED", "evidence_ids": [],
        "classification_version": opportunity_classification.CLASSIFICATION_VERSION,
        "method": "canonical_taxonomy", "source_summary": {}, "conflicts": [],
    }, reason="seed unresolved classification")
    db.save_opportunity_document(conn, {
        "document_id": "doc_nuclear_taxonomy", "issuer_id": issuer_id,
        "ticker": "NUCLEAR", "accession": "test", "document_type": "INTERIM_REPORT",
        "publication_timestamp": NOW.isoformat(), "period": "Q2 2026",
        "official_source": "SEC EDGAR", "source_url": "https://www.sec.gov/test-nuclear",
        "retrieved_at": NOW.isoformat(), "content_hash": "nuclear-taxonomy-v1",
        "content_text": (
            "The company develops advanced nuclear power plants and nuclear fuel recycling "
            "technology for commercial electricity customers."
        ), "provider_status": "AVAILABLE", "extraction_status": "PARTIAL", "metadata": {},
    })

    result = opportunity_classification.classify(
        cfg, "NUCLEAR", conn=conn, issuer_id=issuer_id,
        universe_row={"issuer_id": issuer_id, "security_type": "equity"},
    )

    assert result["status"] == "AVAILABLE"
    assert result["sector"] == "energy_nuclear_grid_datacenters"
    assert result["economic_clusters"] == ["NON_AI_OTHER"]
    assert result["confidence"] == "HIGH"


def test_companyfacts_evidence_is_tier_one_and_balance_sheet_grounded():
    rows = opportunity_evidence.companyfacts_evidence(
        "TEST", {
            "cik": "123", "filed_at": "2026-08-07", "period_end": "2026-06-30",
            "cash": 900.0, "debt": 30.0,
            "reconciliation_version": "SEC-FACTS-RECONCILIATION-v1",
            "debt_reconciliation": {"status": "VERIFIED"},
            "metric_sources": {"cash": {"tag": "CashAndCashEquivalentsAtCarryingValue"}},
        }, issuer_id="CIK:123", now=NOW,
    )
    by_metric = {row["metric"]: row for row in rows}

    assert by_metric["cash"]["source_tier"] == "TIER_1"
    assert by_metric["cash"]["source_type"] == "sec_filing"
    assert "CashAndCashEquivalentsAtCarryingValue" in by_metric["cash"]["source_span"]
    assert by_metric["debt"]["value"] == 30.0


def test_free_text_taxonomy_identifier_cannot_enter_portfolio_math():
    cfg = Config(load_env=False)
    fact = opportunity_evidence.make_evidence(
        ticker="TEST", metric="issuer_classification", scope="company",
        value={"sector": "invented_llm_sector", "industry": "Software",
               "primary_theme": "enterprise_workflow_software",
               "economic_clusters": ["AI_PRODUCTIVITY_TIER_C"]},
        source_document="https://example.com/official", source_timestamp=NOW.isoformat(),
        source_type="company_ir", source_span="official business description",
        now=NOW,
    )
    fact.update(source_tier="TIER_1", evidence_kind="FACT")
    result = opportunity_classification.classify(
        cfg, "TEST", universe_row={"security_type": "equity"}, evidence=[fact]
    )
    assert result["sector"] is None
    assert result["status"] == "REVIEW_REQUIRED"
    assert any(row["status"] == "INVALID_TAXONOMY_ID" for row in result["conflicts"])


def test_business_evidence_is_reused_across_listings_but_price_normalization_is_not():
    conn = _conn()
    row = opportunity_evidence.make_evidence(
        ticker="DSY.PA", issuer_id="ISIN:FR0014003TT8", metric="revenue_growth",
        scope="company", value=8.0, unit="percent",
        source_document="https://investor.3ds.com/results",
        source_timestamp=NOW.isoformat(), source_type="company_ir",
        source_span="Revenue increased 8%", now=NOW,
    )
    evidence_id, _ = db.save_opportunity_evidence(conn, row)
    shared = issuer_identity.issuer_evidence(conn, "ISIN:FR0014003TT8")
    assert evidence_id in {item["evidence_id"] for item in shared}
    resolution = issuer_identity.resolve(conn, "DASTY")
    normalization = issuer_identity.valuation_normalization(
        resolution, {"valuation_source": "issuer_total_metrics"}
    )
    assert normalization["issuer_total_metrics_reuse_allowed"] is True
    assert normalization["per_share_cross_listing_reuse_allowed"] is False


def test_portfolio_position_cap_aggregates_two_listings_of_same_issuer():
    cfg = Config(load_env=False)
    conn = _conn()
    db.upsert_issuer_classification(conn, {
        "issuer_id": "ISIN:FR0014003TT8", "sector": "financials_banks",
        "industry": "test", "primary_theme": "financials",
        "secondary_themes": [], "economic_clusters": ["AI_PRODUCTIVITY_TIER_C"],
        "confidence": "HIGH", "status": "AVAILABLE", "evidence_ids": [],
        "classification_version": opportunity_classification.CLASSIFICATION_VERSION,
        "method": "test", "source_summary": {}, "conflicts": [],
    })
    state = SimpleNamespace(
        total_portfolio_value=200.0, opportunity_value=30.0,
        positions=[
            SimpleNamespace(ticker="DASTY", market_value=10.0, priced=True,
                            sector="financials_banks", mode="opportunity"),
            SimpleNamespace(ticker="DSY.PA", market_value=20.0, priced=True,
                            sector="financials_banks", mode="opportunity"),
        ],
    )
    context = opportunity_research.build_portfolio_context(
        cfg, conn, "DASTY", state=state, proposed_amount=5.0,
        sector="financials_banks", issuer_id="ISIN:FR0014003TT8",
        economic_clusters=["AI_PRODUCTIVITY_TIER_C"],
    )
    assert context["existing_security_value"] == 10.0
    assert context["existing_issuer_value"] == 30.0
    assert context["current_ticker_pct"] == 15.0
    assert context["classification_version"] == opportunity_classification.CLASSIFICATION_VERSION


def test_classification_change_invalidates_active_capital_state_and_preserves_history():
    conn = _conn()
    expires = (NOW + timedelta(days=2)).isoformat()
    conn.execute(
        """INSERT INTO armed_watch
           (ticker,mode,setup_type,created_at,expires_at,status,conditions_json)
           VALUES ('RELX','opportunity','QUALITY_DIP',?,?,'WATCHING','{}')""",
        (NOW.isoformat(), expires),
    )
    conn.execute(
        """INSERT INTO trade_signals
           (created_at,ticker,mode,action,amount_usd,score,horizon,thesis,
            risks,status,fingerprint)
           VALUES (?,'RELX','opportunity','armed_watch',10,70,'months','x','x',
                   'pending','taxonomy-test')""",
        (NOW.isoformat(),),
    )
    conn.commit()
    db.upsert_issuer_classification(conn, {
        "issuer_id": "CIK:0000929869", "sector": None,
        "industry": "Professional Information & Analytics",
        "primary_theme": "professional_information_analytics",
        "secondary_themes": [], "economic_clusters": ["AI_PRODUCTIVITY_TIER_C"],
        "confidence": "HIGH", "status": "AVAILABLE", "evidence_ids": [],
        "classification_version": opportunity_classification.CLASSIFICATION_VERSION,
        "method": "official_business_semantic_taxonomy", "source_summary": {},
        "conflicts": [],
    })
    watch = conn.execute("SELECT * FROM armed_watch WHERE ticker='RELX'").fetchone()
    signal = conn.execute("SELECT * FROM trade_signals WHERE ticker='RELX'").fetchone()
    assert watch["status"] == "READY_FOR_RECALCULATION"
    assert signal["status"] == "expired"
    assert conn.execute(
        "SELECT COUNT(*) FROM issuer_classification_history WHERE issuer_id='CIK:0000929869'"
    ).fetchone()[0] == 1


def test_unresolved_portfolio_sector_can_research_but_cannot_receive_capital():
    cfg = Config(load_env=False)
    conn = _conn()
    result = opportunity_classification.classify(
        cfg, "UNMAPPED", conn=conn, force_refresh=True,
        universe_row={"ticker": "UNMAPPED", "security_type": "equity"},
    )
    state = SimpleNamespace(total_portfolio_value=1000.0, opportunity_value=0.0,
                            positions=[])
    context = opportunity_research.build_portfolio_context(
        cfg, conn, "UNMAPPED", state=state, proposed_amount=25.0,
        sector=result["sector"], issuer_id=result["issuer_id"],
        economic_clusters=result["economic_clusters"],
    )
    assert result["status"] == "UNRESOLVED"
    assert context["sector_exposure_available"] is False
    assert context["block_reason"] == "sector classification unavailable"


def test_taxonomy_audit_never_changes_core_targets_or_creates_trades():
    cfg = Config(load_env=False)
    conn = _conn()
    before = dict(cfg.target_allocations)
    output = issuer_taxonomy_audit.run(
        cfg, conn, provider=None, apply_high_confidence=False, universe_limit=100,
    )
    assert cfg.target_allocations == before
    assert output["core_targets_changed"] is False
    assert output["automatic_trades"] == 0


def test_high_confidence_holding_reclassification_is_applied_and_audited():
    cfg = Config(load_env=False)
    conn = _conn()
    conn.execute(
        """INSERT INTO holdings
           (ticker,sector,mode,quantity,avg_price,status,created_at,updated_at)
           VALUES ('RKLB','space_opportunity','opportunity',1,20,'confirmed_bought',?,?)""",
        (NOW.isoformat(), NOW.isoformat()),
    )
    conn.commit()
    output = issuer_taxonomy_audit.run(
        cfg, conn, provider=None, apply_high_confidence=True, universe_limit=100,
    )
    assert output["holding_corrections"][0]["new_sector"] == "defense_aerospace"
    assert conn.execute(
        "SELECT sector FROM holdings WHERE ticker='RKLB'"
    ).fetchone()[0] == "defense_aerospace"
    history = conn.execute(
        "SELECT * FROM portfolio_taxonomy_reclassifications WHERE ticker='RKLB'"
    ).fetchone()
    assert history["old_sector"] == "space_opportunity"
    assert history["classification_version"] == opportunity_classification.CLASSIFICATION_VERSION


def test_runtime_identity_tracks_issuer_code_and_registry(monkeypatch):
    assert "services/issuer_identity.py" in runtime_identity._SOURCE_FILES
    assert "services/issuer_taxonomy_audit.py" in runtime_identity._SOURCE_FILES

    original = runtime_identity._sha256_file
    baseline = runtime_identity.build_identity(Config(load_env=False), "scheduler")

    def changed_registry(path):
        if path.name == "issuer_identity_registry.yaml":
            return "f" * 64
        return original(path)

    monkeypatch.setattr(runtime_identity, "_sha256_file", changed_registry)
    changed = runtime_identity.build_identity(Config(load_env=False), "scheduler")
    assert changed["config_hash"] != baseline["config_hash"]
