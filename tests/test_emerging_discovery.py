from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config import Config
from services import (agent_grounding, agent_storage, db, emerging_discovery,
                      opportunity_classification, opportunity_evidence,
                      runtime_identity, web_research_gateway)
from services.agent_schemas import EmergingBusinessAnalystOutput
from services.agents.emerging_common import research_payload, run_cached


NOW = datetime(2026, 8, 25, 23, 59, tzinfo=timezone.utc)


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def test_materion_official_fcf_release_enters_new_pack_only_after_retrieval():
    conn = _conn()
    text = (
        "Reconciliation of Non-GAAP Measure - Operating Cash Flow to Free Cash Flow"
        "(Unaudited) Second Quarter Ended Six Months Ended(Millions)July 3, 2026 "
        "June 27, 2025 July 3, 2026 June 27, 2025 "
        "Net cash provided by (used in) operating activities$74.8 $49.9 $70.5 $65.4 "
        "Payments for purchase of property, plant and equipment (14.5) (12.7) "
        "Payments for mine development (1.6) (1.5) "
        "Free cash flow (FCF)$58.7 $35.7 $39.0 $30.2"
    )
    url = "https://investor.materion.com/news/q2-2026-results"
    db.save_opportunity_document(conn, {
        "document_id": "mtrn-official-test", "ticker": "MTRN",
        "document_type": "MATERIAL_PRESS_RELEASE",
        "publication_timestamp": "2026-08-05T00:00:00+00:00",
        "official_source": "Official Company Web", "source_url": url,
        "retrieved_at": "2026-10-13T13:00:00+00:00",
        "content_hash": "fixture", "content_text": text,
    })
    before = emerging_discovery._cached_quarterly_release_evidence(
        conn, "MTRN", as_of=datetime(2026, 10, 12, tzinfo=timezone.utc),
        structured_end="2026-07-03")
    assert before == []
    after = emerging_discovery._cached_quarterly_release_evidence(
        conn, "MTRN", as_of=datetime(2026, 10, 13, 14, tzinfo=timezone.utc),
        structured_end="2026-07-03")
    assert {row["metric"]: row["value"] for row in after} == {
        "operating_cash_flow": 74_800_000,
        "capital_expenditures": 16_100_000,
        "free_cash_flow": 58_700_000,
    }
    assert next(row for row in after if row["metric"] == "free_cash_flow")[
        "metadata"]["metric_basis"] == "COMPANY_DEFINED_NON_GAAP"
    assert opportunity_evidence.extract_materion_quarterly_fcf("MTRN", {
        "text": text.replace("$58.7", "$68.7"), "url": url,
        "published_at": "2026-08-05T00:00:00+00:00",
        "period_end": "2026-07-03",
    }) == []
    conn.close()


def test_sec_filing_date_correction_is_prospective_and_verified():
    root = Path(__file__).resolve().parents[1]
    before_verification = emerging_discovery._verified_filing_publication_overrides(
        root, as_of=datetime(2026, 10, 13, 17, 42, 49, tzinfo=timezone.utc))
    after_verification = emerging_discovery._verified_filing_publication_overrides(
        root, as_of=datetime(2026, 10, 13, 17, 42, 50, tzinfo=timezone.utc))
    pipr_url = ("https://www.sec.gov/Archives/edgar/data/1230245/"
                "000123024526000032/pipr-20260630.htm")
    bwxt_url = ("https://www.sec.gov/Archives/edgar/data/1486957/"
                "000148695726000042/bwxt_63026x10qdocument.htm")
    assert pipr_url not in before_verification
    assert bwxt_url in before_verification
    assert after_verification[pipr_url]["filed_at"] == "2026-08-05T23:59:59+00:00"
    assert after_verification[bwxt_url]["filed_at"] == "2026-08-03T00:00:00+00:00"


def _cfg():
    cfg = Config(load_env=False)
    cfg.strategy["emerging_discovery"]["web_enrichment_enabled"] = False
    cfg.strategy["emerging_discovery"]["send_telegram"] = False
    return cfg


def _seed_identity(conn, ticker="EMRG"):
    issuer_id = "CIK:0000000042"
    db.upsert_issuer(conn, {
        "issuer_id": issuer_id, "legal_name": "Emerging Test Systems Inc.",
        "common_name": "Emerging Test", "country": "US", "cik": "42",
        "identity_confidence": "HIGH", "status": "VERIFIED",
        "source_url": "https://www.sec.gov/", "source_tier": "TIER_1",
    })
    db.upsert_security(conn, {
        "security_id": f"SEC:{ticker}:NASDAQ", "ticker": ticker,
        "exchange": "NASDAQ", "country": "US", "currency": "USD",
        "security_type": "equity", "listing_type": "ORDINARY",
        "issuer_id": issuer_id, "primary_listing": True, "user_accessible": True,
        "data_quality_score": 90, "identity_confidence": "HIGH",
        "status": "VERIFIED", "source_url": "https://www.nasdaq.com/",
        "source_tier": "TIER_1",
    })
    db.upsert_global_discovery_security(conn, {
        "canonical_id": f"{issuer_id}:NASDAQ:{ticker}", "ticker": ticker,
        "company_name": "Emerging Test Systems Inc.", "exchange": "NASDAQ",
        "country": "US", "security_type": "equity", "issuer_id": issuer_id,
        "cik": "42", "market_cap": 2_000_000_000,
        "avg_dollar_volume": 8_000_000, "source": "TEST",
        "last_verified": NOW.isoformat(), "eligibility_status": "ELIGIBLE",
        "eligibility_reason": "test", "metadata": {},
    })
    conn.commit()
    return issuer_id


def _evidence(ticker, issuer_id, metric, value, period, *, source_span=None,
              unit="USD", metadata=None):
    row = opportunity_evidence.make_evidence(
        ticker=ticker, issuer_id=issuer_id, metric=metric, scope="company",
        value=value, period=period, unit=unit,
        source_document="https://www.sec.gov/Archives/test.htm",
        source_timestamp=f"{period}T12:00:00+00:00", source_type="sec_filing",
        source_section="10-Q", source_span=source_span or f"{metric}={value} for {period}",
        confidence="HIGH", extraction_method="test", now=NOW,
    )
    row.update(source_tier="TIER_1", evidence_kind="FACT",
               provenance_status="VERIFIED", metadata=metadata or {})
    return row


def _seed_evidence(conn, ticker="EMRG"):
    issuer_id = _seed_identity(conn, ticker)
    rows = [
        _evidence(ticker, issuer_id, "revenue", 100, "2025-06-30",
                  source_span="revenue=100; period 2025-04-01 to 2025-06-30"),
        _evidence(ticker, issuer_id, "revenue", 125, "2026-03-31",
                  source_span="revenue=125; period 2026-01-01 to 2026-03-31"),
        _evidence(ticker, issuer_id, "revenue", 180, "2026-06-30",
                  source_span="revenue=180; period 2026-04-01 to 2026-06-30"),
        _evidence(ticker, issuer_id, "annual_recurring_revenue", 210, "2026-06-30"),
        _evidence(ticker, issuer_id, "gross_margin", 71, "2026-06-30"),
        _evidence(ticker, issuer_id, "free_cash_flow", 24, "2026-06-30"),
        _evidence(ticker, issuer_id, "cash", 140, "2026-06-30"),
        _evidence(ticker, issuer_id, "debt", 20, "2026-06-30"),
        _evidence(ticker, issuer_id, "contract", {
            "headline_value": 800, "committed_value": 300,
        }, "2026-06-30", source_span="Committed minimum is 300; headline ceiling is 800"),
        _evidence(ticker, issuer_id, "commercialization_stage", "repeat order",
                  "2026-06-30", source_span="Customer placed a repeat order"),
    ]
    for row in rows:
        db.save_opportunity_evidence(conn, row)
    return issuer_id, rows


def test_candidate_pack_excludes_sec_financial_fact_dated_at_quarter_end():
    conn = _conn()
    issuer_id, _ = _seed_evidence(conn)
    suspect = opportunity_evidence.make_evidence(
        ticker="EMRG", issuer_id=issuer_id, metric="revenue", scope="company",
        value=999, unit="currency", period="2026-06-30",
        source_type="sec_filing",
        source_document=("https://www.sec.gov/Archives/edgar/data/42/"
                         "000004226000001/report10q.htm"),
        source_timestamp="2026-06-30T00:00:00+00:00",
        source_span="Three months ended June 30, 2026 revenue 999",
        now=NOW,
    )
    db.save_opportunity_evidence(conn, suspect)
    pack = emerging_discovery.build_candidate_pack(
        _cfg(), conn, "EMRG", as_of=NOW, persist_classification=False,
    )
    assert suspect["evidence_id"] not in {
        row["evidence_id"] for row in pack["evidence_registry"]
    }
    assert pack["source_date_exclusions"] == [{
        "evidence_id": suspect["evidence_id"],
        "source_document": suspect["source_document"],
        "source_timestamp": suspect["source_timestamp"],
        "period": suspect["period"],
        "reason": "SEC_PUBLICATION_DATE_UNVERIFIED",
    }]
    assert any(row["metric"] == "revenue" and row["value"] == 180
               for row in pack["evidence_registry"])
    conn.close()


def test_candidate_pack_preserves_but_excludes_unqualified_derived_valuation():
    conn = _conn()
    issuer_id, _ = _seed_evidence(conn)
    legacy = opportunity_evidence.make_evidence(
        ticker="EMRG", issuer_id=issuer_id, metric="ev_to_sales", scope="company",
        value=16.18, period="2026-06-30", source_document="derived:ev+quarter_revenue",
        source_timestamp="2026-08-20T00:00:00+00:00", source_type="derived",
        source_span="legacy quarterly denominator", now=NOW,
    )
    db.save_opportunity_evidence(conn, legacy)
    pack = emerging_discovery.build_candidate_pack(
        _cfg(), conn, "EMRG", as_of=NOW, persist_classification=False,
    )
    assert legacy["evidence_id"] not in {
        row["evidence_id"] for row in pack["evidence_registry"]
    }
    assert any(item["evidence_id"] == legacy["evidence_id"]
               and item["reason"] == "UNQUALIFIED_FINANCIAL_PERIOD"
               for item in pack["source_date_exclusions"])
    assert any(item["evidence_id"] == legacy["evidence_id"]
               for item in db.opportunity_evidence(conn, "EMRG"))
    conn.close()


def test_gateway_bundle_uses_annual_basis_and_blocks_stale_post_event_balance():
    evidence = [
        {"metric": "revenue", "value": 900, "period": "2026-06-30",
         "source_timestamp": "2026-08-01", "field_state": "AVAILABLE",
         "metadata": {"period_kind": "QUARTER"}},
        {"metric": "revenue", "value": 3200, "period": "2025-12-31",
         "source_timestamp": "2026-02-01", "field_state": "AVAILABLE",
         "evidence_id": "fy-revenue", "metadata": {"period_kind": "ANNUAL"}},
        {"metric": "free_cash_flow", "value": 25, "period": "2026-06-30",
         "source_timestamp": "2026-08-01", "field_state": "AVAILABLE",
         "metadata": {"period_kind": "QUARTER"}},
        {"metric": "cash", "value": 430, "period": "2026-06-30",
         "field_state": "AVAILABLE"},
        {"metric": "debt", "value": 40, "period": "2026-06-30",
         "field_state": "AVAILABLE"},
    ]
    pack = {"ticker": "TEST", "evidence_registry": evidence,
            "quote": {"market_cap": 10000, "enterprise_value": 9610},
            "universe": {}, "classification": {}, "research_completeness": {},
            "deterministic": {"deep_research_dossier": {
                "financing_snapshot": {"financial_period": "2026-06-30"}}}}
    context = emerging_discovery._gateway_bundle(pack)["valuation_context"]
    assert context["metrics"]["total_revenue"] == 3200
    assert context["metric_basis"]["total_revenue"]["evidence_id"] == "fy-revenue"
    assert "free_cash_flow" not in context["metrics"]
    evidence.append({"metric": "post_period_capital_event", "value": 375,
                     "period": "2026-08-18", "field_state": "AVAILABLE",
                     "metadata": {"reconciliation_status": "VERIFIED"}})
    event_context = emerging_discovery._gateway_bundle(pack)["valuation_context"]
    assert event_context["capital_event_unreconciled"] is True
    assert not {"cash", "debt", "enterprise_value", "free_cash_flow"} & set(
        event_context["metrics"])


class _Provider:
    def get_quotes(self, tickers, use_cache=True):
        return {ticker: SimpleNamespace(
            ticker=ticker, ok=True, price=20.0, return_20d_pct=2.0,
            market_as_of=NOW.isoformat(), rsi=52, ma20=19, ma50=18, ma200=16,
            drawdown_pct=-8, volume_ratio=1.1, avg_dollar_volume=8_000_000,
            industry="Software", business_description="Workflow software platform",
            as_dict=lambda ticker=ticker: {
                "ticker": ticker, "ok": True, "price": 20.0, "return_20d_pct": 2.0,
                "market_as_of": NOW.isoformat(), "rsi": 52, "ma20": 19,
                "ma50": 18, "ma200": 16, "drawdown_pct": -8,
                "volume_ratio": 1.1, "avg_dollar_volume": 8_000_000,
                "industry": "Software", "business_description": "Workflow software platform",
            },
        ) for ticker in tickers}


def test_change_detector_prefers_yoy_and_keeps_qoq_supplemental():
    conn = _conn()
    _, rows = _seed_evidence(conn)
    result = emerging_discovery.change_detector(rows)
    revenue = result["features"]["revenue"]
    assert revenue["primary"]["comparison_basis"] == "YOY"
    assert revenue["primary"]["growth_pct"] == 80.0
    assert revenue["supplemental_qoq"]["growth_pct"] == 44.0
    assert revenue["acceleration_pct_points"] is None
    assert result["status"] == "DETECTED"
    assert result["evidence_ids"]


def test_aerospace_keyword_does_not_select_defense_without_weighted_mix():
    row = _evidence(
        "ATRO", "CIK:1", "revenue", 260, "2026-06-30",
        source_span="The company serves aerospace and defense markets",
    )
    result = emerging_discovery._playbook(
        {"company_name": "Astronics Corporation"},
        {"sector": "defense_aerospace", "industry": "Aerospace and Defense"},
        [row],
    )
    assert result["name"] == "GENERAL_OPERATING_COMPANY"
    assert result["theme_confidence"] == "UNRESOLVED"


def test_aerospace_playbook_uses_weighted_primary_driver():
    commercial = _evidence("ATRO", "CIK:1", "revenue_share", 75,
                           "2025-12-31", unit="percent")
    commercial.update(scope="end_market", entity="Commercial Transport")
    military = _evidence("ATRO", "CIK:1", "revenue_share", 15,
                         "2025-12-31", unit="percent")
    military.update(scope="end_market", entity="Military Aircraft")
    result = emerging_discovery._playbook(
        {"company_name": "Astronics Corporation"},
        {"sector": "defense_aerospace", "industry": "Aerospace and Defense"},
        [commercial, military],
    )
    assert result["name"] == "COMMERCIAL_AEROSPACE"
    assert result["classification_basis"] == "WEIGHTED_REVENUE_MIX"
    assert result["primary_driver"]["driver"] == "Commercial Transport"


def test_bitcoin_miner_uses_digital_asset_playbook_not_geological_mining():
    row = _evidence(
        "RIOT", "CIK:1", "revenue", 376, "2026-06-30",
        source_span=(
            "Riot Platforms operates Bitcoin mining and digital infrastructure "
            "with expanding hash rate and data-center capacity."
        ),
    )

    result = emerging_discovery._playbook(
        {"company_name": "Riot Platforms, Inc."},
        {"sector": None, "industry": "Capital Markets"},
        [row],
    )

    assert result["name"] == "DIGITAL_ASSET_INFRASTRUCTURE"
    assert "resource" not in result["required_metrics"]
    assert "grade" not in result["required_metrics"]
    assert "permit" not in result["required_metrics"]
    assert "capacity" in result["required_metrics"]


def test_consumer_super_app_does_not_use_saas_security_playbook_for_cloud_mentions():
    row = _evidence(
        "GRAB", "CIK:1", "revenue", 819, "2026-06-30",
        source_span=(
            "Grab operates a super app for ride-hailing, food delivery, and "
            "financial services using cloud infrastructure."
        ),
    )

    result = emerging_discovery._playbook(
        {"company_name": "Grab Holdings Limited"},
        {"sector": "consumer_discretionary", "industry": "Digital Marketplace"},
        [row],
    )

    assert result["name"] == "DIGITAL_CONSUMER_PLATFORM"
    assert "gross_merchandise_value" in result["required_metrics"]
    assert "annual_recurring_revenue" not in result["required_metrics"]


def test_generic_software_word_without_software_classification_does_not_select_saas():
    row = _evidence(
        "GRAB", "CIK:1", "revenue", 819, "2026-06-30",
        source_span="The company operates software hosted on cloud infrastructure.",
    )

    result = emerging_discovery._playbook(
        {"company_name": "Grab Holdings Limited"},
        {"status": "UNRESOLVED", "confidence": "LOW", "sector": None,
         "industry": "Software - Application"},
        [row],
    )

    assert result["name"] == "GENERAL_OPERATING_COMPANY"
    assert "annual_recurring_revenue" not in result["required_metrics"]


@pytest.mark.parametrize(("ticker", "description", "industry", "theme", "sector", "playbook"), [
    ("FUTU", "Digitalized securities brokerage and wealth management product distribution platform.",
     "Digital Brokerage & Wealth Platform", "digital_brokerage", "financials_banks",
     "DIGITAL_BROKERAGE"),
    ("CECO", "Environmental technologies and engineering services for emissions control and industrial air quality.",
     "Environmental & Emissions-Control Equipment", "environmental_industrial", None,
     "ENVIRONMENTAL_INDUSTRIAL"),
    ("FUL", "Manufacturer of adhesives and sealants serving industrial and aerospace customers.",
     "Specialty Chemicals & Adhesives", "specialty_chemicals_adhesives", None,
     "SPECIALTY_CHEMICALS"),
    ("PIPR", "Investment banking and institutional brokerage firm providing capital markets advisory.",
     "Investment Banking & Capital Markets", "capital_markets", "financials_banks",
     "CAPITAL_MARKETS"),
    ("ACHR", "Developer of electric vertical takeoff and landing aircraft for urban air mobility.",
     "Advanced Air Mobility", "advanced_air_mobility", None,
     "ADVANCED_AIR_MOBILITY"),
    ("TE", "Provider of solar tracking systems and photovoltaic tracking technology.",
     "Solar Tracking & Energy Equipment", "solar_energy_equipment", None,
     "SOLAR_EQUIPMENT"),
], ids=["FUTU", "CECO", "FUL", "PIPR", "ACHR", "TE"])
def test_recent_emerging_cases_use_economic_playbooks(
        ticker, description, industry, theme, sector, playbook):
    cfg = _cfg()
    classification = opportunity_classification.classify(
        cfg, ticker, universe_row={"ticker": ticker, "security_type": "equity"},
        metadata={"longBusinessSummary": description}, persist=False,
    )
    assert classification["industry"] == industry
    assert classification["primary_theme"] == theme
    assert classification["sector"] == sector
    selected = emerging_discovery._playbook(
        {"company_name": ticker}, classification, [],
    )
    assert selected["name"] == playbook


def test_pipr_financial_model_does_not_require_industrial_free_cash_flow():
    classification = {
        "industry": "Investment Banking & Capital Markets",
        "primary_theme": "capital_markets", "sector": "financials_banks",
    }
    model = emerging_discovery.research_integrity.business_model(classification)
    result = emerging_discovery.research_integrity.cash_flow(
        [], business_model_name=model,
    )
    assert model == "FINANCIAL_INSTITUTION"
    assert result["status"] == "NOT_APPLICABLE"
    assert "regulatory_capital" in result["use_instead"]


def test_futu_primary_release_extracts_brokerage_operating_metrics():
    result = opportunity_evidence.extract_document_evidence("FUTU", {
        "source": "Company IR", "source_tier": "official",
        "published_at": NOW.isoformat(), "url": "https://example.test/futu-q2",
        "text": (
            "Total revenue was $520 million. Net income was $210 million. "
            "Total client assets reached $120 billion. Total funded accounts reached "
            "2.4 million. Net new assets were $8.5 billion. "
            "Total shareholders' equity was $4.2 billion."
        ),
    }, now=NOW)
    values = {row["metric"]: row["value"] for row in result["evidence"]
              if row.get("field_state") == "AVAILABLE"}
    assert values["client_assets"] == 120_000_000_000
    assert values["funded_accounts"] == 2_400_000
    assert values["net_new_assets"] == 8_500_000_000
    assert values["equity"] == 4_200_000_000


def test_achr_ancillary_revenue_does_not_imply_core_product_commercialization():
    rows = [_evidence(
        "ACHR", "CIK:ACHR", "revenue", 5_000_000, "2026-06-30",
        source_span=("Revenue from airport operations; the eVTOL aircraft remains a "
                     "pre-commercial product; period 2026-04-01 to 2026-06-30"),
    )]
    change = emerging_discovery.change_detector(rows)
    maturity = emerging_discovery.research_integrity.business_maturity(rows, change)
    commercial = emerging_discovery.commercialization(
        rows, maturity=maturity, playbook={"name": "ADVANCED_AIR_MOBILITY"},
    )
    assert maturity["label"] == "PRE_REVENUE_CORE_PRODUCT"
    assert commercial["label"] == "RESEARCH"


def test_achr_document_parser_marks_airport_revenue_as_ancillary():
    rows = opportunity_evidence.extract_document_evidence("ACHR", {
        "source": "Company IR", "source_tier": "official",
        "published_at": NOW.isoformat(), "url": "https://example.test/achr-q2",
        "text": ("Total revenue was $5 million, a 25% increase. Revenue came from "
                 "airport operations while the eVTOL aircraft remains pre-commercial."),
    }, now=NOW)["evidence"]
    revenue = next(row for row in rows if row.get("metric") == "revenue"
                   and row.get("field_state") == "AVAILABLE")
    assert revenue["metadata"]["revenue_attribution"] == "ANCILLARY"


def test_ceco_m_and_a_and_te_one_offs_reduce_validated_confidence():
    def pack(values):
        return {"deterministic": {
            "evidence_quality": {"score": 80, "causal_thesis_confidence": 60},
            "freshness": {"score": 100}, "business_maturity": {"label": "ESTABLISHED"},
            "change_detector": {"score": 85},
            "deep_research_dossier": {"growth": {"organic_vs_acquired": {"values": values}}},
        }}

    discovery = {"business_change": "YES"}
    analyst = {"business_discovery_score": 85}
    ceco = emerging_discovery._validated_discovery_score(
        pack({"acquisition_contribution": {"value": 12}, "organic_growth": None}),
        discovery, analyst,
    )
    te = emerging_discovery._validated_discovery_score(
        pack({"current_one_offs": {"value": 24_400_000}}), discovery, analyst,
    )
    ful = emerging_discovery._validated_discovery_score(
        pack({"acquisition_contribution": {"value": 1},
              "organic_growth": {"value": 4.4}}), discovery, analyst,
    )
    assert "M_AND_A_GROWTH_UNNORMALIZED" in {row["code"] for row in ceco["adjustments"]}
    assert "CURRENT_ONE_OFF_REQUIRES_NORMALIZATION" in {row["code"] for row in te["adjustments"]}
    assert not ful["adjustments"]
    assert ceco["confidence_adjusted_score"] < ful["confidence_adjusted_score"]


def test_notification_fingerprint_ignores_evidence_order_and_agent_prose():
    pack = {"ticker": "FUTU", "classification": {"primary_theme": "digital_brokerage"},
            "playbook": {"name": "DIGITAL_BROKERAGE"}, "deterministic": {
                "business_maturity": {"label": "ESTABLISHED"},
                "change_detector": {"features": {}}, "hard_blockers": [],
                "anti_shitco": {"flags": []}, "contradiction": {"status": "MIXED"},
            }}
    discovery = {"business_change": "YES", "change_type": "REVENUE_GROWTH"}
    analyst_a = {"business_discovery_score": 72, "evidence_ids": ["a", "b"],
                 "thesis": "first wording", "score_adjustments": []}
    analyst_b = {"business_discovery_score": 73, "evidence_ids": ["b", "a", "c"],
                 "thesis": "different wording", "score_adjustments": []}
    first = emerging_discovery._material_thesis_fingerprint(
        pack, discovery, {}, analyst_a, decision="WATCH",
        semantic_status="BUSINESS_CHANGE_UNCONFIRMED",
    )
    second = emerging_discovery._material_thesis_fingerprint(
        pack, discovery, {}, analyst_b, decision="WATCH",
        semantic_status="BUSINESS_CHANGE_UNCONFIRMED",
    )
    assert first == second


def test_scale_mismatch_separates_headline_from_committed_value():
    conn = _conn()
    _, rows = _seed_evidence(conn)
    result = emerging_discovery.scale_mismatch(rows, market_cap=2_000)
    contract = next(row for row in result["observations"] if row["metric"] == "contract")
    assert contract["headline_value"] == 800
    assert contract["committed_value"] == 300
    assert contract["headline_is_not_committed"] is False
    assert result["revenue_denominator_basis"].startswith("QUARTER_ANNUALIZED")
    assert contract["committed_to_revenue"] == pytest.approx(300 / (180 * 4), rel=0.01)


def test_forward_dilution_and_runway_block_severe_funding_gap():
    issuer = "CIK:1"
    rows = [
        _evidence("LOSS", issuer, "cash", 10, "2026-06-30"),
        _evidence("LOSS", issuer, "free_cash_flow", -40, "2026-06-30",
                  source_span="free cash flow=-40; period 2026-04-01 to 2026-06-30"),
        _evidence("LOSS", issuer, "share_count", 100, "2025-06-30"),
        _evidence("LOSS", issuer, "share_count", 145, "2026-06-30"),
    ]
    result = emerging_discovery.financing_and_dilution(rows)
    assert result["cash_runway_months"] == 0.8
    assert result["annualized_free_cash_flow"] == -160
    assert result["share_count_growth_pct"] == 45.0
    assert result["hard_block"] is True


def test_tam_government_and_insider_claims_are_not_overstated():
    issuer = "CIK:1"
    rows = [
        _evidence("CASE", issuer, "government_award", {
            "ceiling_value": 900, "funded_value": 75,
        }, "2026-06-30", source_span="Ceiling 900; currently funded 75"),
        _evidence("CASE", issuer, "tam", 10_000, "2026-06-30"),
        _evidence("CASE", issuer, "insider_transaction", {
            "transaction_type": "sale", "is_10b5_1": True,
        }, "2026-06-30", source_span="Sale under a Rule 10b5-1 plan"),
    ]
    government = emerging_discovery.government_validation(rows)
    tam = emerging_discovery.tam_accessibility(rows)
    ownership = emerging_discovery.ownership_validation(rows)
    assert government["status"] == "FUNDED"
    assert government["observations"][0]["funded_value"] == 75
    assert government["ceiling_is_not_revenue"] is True
    assert tam["status"] == "HEADLINE_ONLY"
    assert tam["headline_tam_is_not_accessible_tam"] is True
    assert ownership["planned_10b5_1_evidence_ids"]
    assert not ownership["open_market_insider_evidence_ids"]


def test_emerging_agent_schema_has_no_capital_or_execution_fields():
    payload = {
        "decision": "WATCH", "idea_type": "RERATING", "thesis": "x",
        "business_discovery_score": 70, "survivability_score": 70,
        "expectations_gap_score": 60, "freshness_score": 75,
        "evidence_quality_score": 80, "portfolio_fit_score": 50,
        "evidence_ids": [], "counterevidence_ids": [], "open_questions": [],
        "milestones": [], "falsification_conditions": [],
        "handoff_hypothesis": "research", "label": "MONITOR",
        "amount_usd": 25,
    }
    with pytest.raises(ValidationError):
        EmergingBusinessAnalystOutput.model_validate(payload)


def test_grounding_downgrades_unsupported_promotion():
    output = {
        "decision": "PROMOTE_TO_OPPORTUNITY", "evidence_ids": ["missing"],
        "counterevidence_ids": [], "evidence_quality_score": 90, "milestones": [],
    }
    result = agent_grounding.enforce(
        output, {"grounding_required": True, "evidence_registry": []},
        agent_name="emerging_business_analyst",
    )
    assert result["decision"] == "DEEP_RESEARCH"
    assert result["evidence_quality_score"] == 40


def test_agent_payload_is_bounded_without_losing_full_state_fingerprint():
    cfg = _cfg()
    cfg.strategy["emerging_discovery"]["agent_payload_max_chars"] = 18000
    pack = {
        "version": "1.0", "ticker": "EMRG", "issuer_id": "CIK:42",
        "identity": {"status": "VERIFIED", "identity_valid": True},
        "universe": {"market_cap": 2_000_000_000}, "classification": {},
        "quote": {}, "triggers": [{"type": "FILING", "metadata": "x" * 30000}],
        "deterministic": {"change_detector": {"evidence_ids": ["ev_119"]}},
        "playbook": {}, "research_completeness": {}, "missing_information": [],
        "evidence_registry": [{
            "evidence_id": f"ev_{index}", "metric": "revenue",
            "field_state": "AVAILABLE", "source_tier": "TIER_1",
            "confidence": "HIGH", "source_span": "evidence " + "x" * 3000,
            "value": index,
        } for index in range(120)],
    }
    payload = research_payload(cfg, pack)
    encoded = json.dumps(payload, ensure_ascii=False, default=str)
    summary = payload["candidate_pack"]["evidence_summary"]
    assert len(encoded) <= 18000
    assert "evidence_registry" not in payload["candidate_pack"]
    assert summary["full_count"] == 120
    assert summary["selected_count"] < 120
    assert summary["full_state_fingerprint"]
    assert any(row["evidence_id"] == "ev_119" for row in payload["evidence_registry"])


def test_agent_payload_prioritizes_dated_capital_events_without_lookahead():
    cfg = _cfg()
    cfg.strategy["emerging_discovery"]["agent_evidence_limit"] = 8
    pack = {
        "as_of": "2026-10-12T23:10:00+00:00", "ticker": "DIOD",
        "identity": {}, "universe": {}, "classification": {}, "quote": {},
        "triggers": [], "deterministic": {}, "playbook": {},
        "research_completeness": {}, "missing_information": [],
        "evidence_registry": [{
            "evidence_id": f"rev_{index}", "metric": "revenue",
            "value": 400 + index, "period": f"2026-{index % 9 + 1:02d}-01",
            "field_state": "AVAILABLE", "source_tier": "TIER_1",
            "source_timestamp": "2026-09-30T00:00:00+00:00",
        } for index in range(30)] + [
            {"evidence_id": "convert", "metric": "post_period_capital_event",
             "value": {"event_type": "CONVERTIBLE_NOTES_ISSUED",
                       "reported_amount_usd": 375_000_000},
             "field_state": "AVAILABLE", "source_tier": "TIER_1",
             "source_timestamp": "2026-08-18T20:05:19+00:00"},
            {"evidence_id": "future", "metric": "post_period_capital_event",
             "value": {"event_type": "ACQUISITION_COMPLETED"},
             "field_state": "AVAILABLE", "source_tier": "TIER_1",
             "source_timestamp": "2026-10-13T00:00:00+00:00"},
        ],
    }
    payload = research_payload(cfg, pack)
    ids = [row["evidence_id"] for row in payload["evidence_registry"]]
    assert ids[0] == "convert"
    assert "future" not in ids
    assert len(ids) <= 8


def test_agent_payload_preserves_segment_identity_and_financial_basis_metadata():
    cfg = _cfg()
    pack = {
        "as_of": "2026-10-13T18:00:00+00:00", "ticker": "BWXT",
        "identity": {}, "universe": {}, "classification": {}, "quote": {},
        "triggers": [], "deterministic": {}, "playbook": {},
        "research_completeness": {}, "missing_information": [],
        "evidence_registry": [{
            "evidence_id": "segment_backlog", "metric": "backlog_segment_mix",
            "scope": "segment", "entity": "Commercial Operations",
            "value": {"amount_usd": 1_600_000_000, "prior_amount_usd": 1_720_000_000},
            "unit": "currency", "period": "2026-06-30", "field_state": "AVAILABLE",
            "source_type": "sec_filing", "source_document": "https://www.sec.gov/filing",
            "source_section": "MD&A", "source_span": "Current and prior segment backlog",
            "source_timestamp": "2026-08-03T23:59:59+00:00",
            "source_tier": "TIER_1", "confidence": "HIGH",
            "metadata": {"period_kind": "instant", "raw_unit": "million",
                         "backlog_definition": "RPO", "funded_remainder_not_inferred": True,
                         "retrieved_at": "not-for-agent"},
        }],
    }
    row = research_payload(cfg, pack)["evidence_registry"][0]
    fingerprint = research_payload(cfg, pack)["candidate_pack"][
        "evidence_summary"]["full_state_fingerprint"]
    assert row["entity"] == "Commercial Operations"
    assert row["metadata"] == {
        "period_kind": "instant", "raw_unit": "million",
        "backlog_definition": "RPO", "funded_remainder_not_inferred": True,
    }
    changed = {**pack, "evidence_registry": [
        {**pack["evidence_registry"][0], "entity": "Government Operations"}
    ]}
    assert research_payload(cfg, changed)["candidate_pack"][
        "evidence_summary"]["full_state_fingerprint"] != fingerprint


def test_agent_payload_hard_bounds_large_deterministic_dossier():
    cfg = _cfg()
    cfg.strategy["emerging_discovery"]["agent_payload_max_chars"] = 18000
    observations = [{
        "period": f"2026-{month:02d}-30", "value": month,
        "source": "https://www.sec.gov/Archives/test.htm",
        "source_span": "x" * 600,
    } for month in range(1, 13)]
    pack = {
        "version": "2.0", "ticker": "ATRO", "issuer_id": "CIK:8063",
        "identity": {"status": "VERIFIED", "identity_valid": True},
        "universe": {}, "classification": {}, "quote": {}, "triggers": [],
        "playbook": {}, "research_completeness": {}, "missing_information": [],
        "evidence_registry": [],
        "deterministic": {
            "change_detector": {
                "score": 80, "status": "DETECTED", "features": {
                    "revenue": {"primary": {"growth_pct": 27, "comparison_basis": "YOY"},
                                "observations": observations * 8,
                                "growth_records": observations * 8},
                },
            },
            "expectations_gap": {"status": "INSUFFICIENT_DATA", "score": None},
            "deep_research_dossier": {
                "growth": {"revenue": {"observations": observations * 12}},
                "required_output_contract": {"status": "INCOMPLETE", "missing": ["valuation"]},
                "promotion_ready": False,
                "gap_audit": [{"field": "valuation", "reason": "missing"}],
            },
        },
    }
    payload = research_payload(cfg, pack)
    encoded = json.dumps(payload, ensure_ascii=False, default=str)
    assert len(encoded) <= 18000
    assert payload["candidate_pack"]["deterministic"]["change_detector"]["features"][
        "revenue"
    ]["primary"]["growth_pct"] == 27
    assert payload["candidate_pack"]["deterministic"]["deep_research_dossier"][
        "required_output_contract"
    ]["status"] == "INCOMPLETE"


def test_payload_trims_analytics_before_grounding_evidence():
    cfg = _cfg()
    cfg.strategy["emerging_discovery"]["agent_payload_max_chars"] = 22000
    pack = {
        "version": "2.0", "ticker": "EMRG", "issuer_id": "CIK:42",
        "identity": {"status": "VERIFIED", "identity_valid": True},
        "universe": {"market_cap": 2_000_000_000},
        "classification": {}, "quote": {}, "triggers": [], "playbook": {},
        "research_completeness": {}, "missing_information": [],
        "deterministic": {
            "change_detector": {"score": 82, "status": "DETECTED"},
            **{f"verbose_{index}": "x" * 1000 for index in range(80)},
        },
        "evidence_registry": [{
            "evidence_id": f"ev_{index}", "metric": "revenue",
            "field_state": "AVAILABLE", "source_tier": "TIER_1",
            "confidence": "HIGH", "source_span": "first-party fact " + "y" * 600,
            "value": index,
        } for index in range(20)],
    }

    payload = research_payload(cfg, pack)

    assert len(json.dumps(payload, ensure_ascii=False, default=str)) <= 22000
    assert payload["candidate_pack"]["evidence_summary"]["selected_count"] >= 8
    assert payload["evidence_registry"][0]["evidence_id"] == "ev_0"


def test_large_realistic_dossier_keeps_citable_evidence_for_business_agent():
    cfg = _cfg()
    cfg.strategy["emerging_discovery"]["agent_payload_max_chars"] = 22000
    pack = {
        "version": "2.2", "ticker": "TEST", "issuer_id": "CIK:42",
        "identity": {"status": "VERIFIED", "identity_valid": True},
        "universe": {"market_cap": 2_000_000_000},
        "classification": {},
        "quote": {"business_description": "business " * 500},
        "triggers": [], "playbook": {},
        "research_completeness": {
            "score": 76, "confidence": "MEDIUM",
            "gap_audit": [{"field": f"field_{i}", "reason": "x" * 200}
                          for i in range(20)],
        },
        "web_research": {"status": "found", "documents": "web text " * 600},
        "deterministic": {
            "change_detector": {"status": "DETECTED", "score": 70},
            "deep_research_dossier": {
                **{f"section_{i}": {"finding": "x" * 500} for i in range(40)},
                "required_output_contract": {"status": "INCOMPLETE",
                                             "missing": ["valuation"]},
            },
        },
        "evidence_registry": [{
            "evidence_id": f"ev_{i}", "metric": "revenue" if i < 4 else "cash",
            "field_state": "AVAILABLE", "source_tier": "TIER_1",
            "source_span": "first-party statement " + "y" * 600,
            "value": i,
        } for i in range(20)],
    }
    payload = research_payload(
        cfg, pack, business_change_review={"summary": "change " * 250},
        theme_graph_review={"thesis": "theme " * 350},
    )
    assert len(json.dumps(payload, ensure_ascii=False, default=str)) <= 22000
    assert len(payload["evidence_registry"]) >= 4
    assert all(row["field_state"] == "AVAILABLE"
               for row in payload["evidence_registry"])
    assert payload["candidate_pack"]["deterministic"]["deep_research_dossier"][
        "required_output_contract"
    ]["status"] == "INCOMPLETE"


def test_runtime_identity_tracks_emerging_integrity_v2():
    assert runtime_identity.EMERGING_DISCOVERY_VERSION == "2.2"
    assert "services/emerging_research_integrity.py" in runtime_identity._SOURCE_FILES
    assert "services/agents/emerging_common.py" in runtime_identity._SOURCE_FILES


def test_classified_research_theme_without_core_bucket_is_not_web_mapping_gap():
    result = emerging_discovery._research_completeness(
        {"status": "VERIFIED", "issuer_id": "CIK:0000000001"},
        {"score": 80},
        {"name": "ADVANCED_AIR_MOBILITY", "required_metrics": [],
         "missing_metrics": []},
        {"status": "AVAILABLE"},
        {"status": "AVAILABLE", "confidence": "MEDIUM", "sector": None,
         "industry": "Advanced Air Mobility", "primary_theme": "advanced_air_mobility"},
    )
    mapping = next(row for row in result["gap_audit"]
                   if row["field"] == "portfolio_sector_mapping")
    assert mapping["gap_class"] == "NOT_APPLICABLE"
    assert web_research_gateway.detect_material_gaps(
        {"research_completeness": result}
    ) == []


def test_fallback_run_is_research_only_and_never_creates_trade(monkeypatch):
    conn = _conn()
    _seed_evidence(conn)
    db.save_changed_ticker(conn, {
        "ticker": "EMRG", "trigger_type": "FILING_10-Q",
        "trigger_timestamp": NOW.isoformat(), "source": "SEC",
        "priority_hint": 90, "metadata": {}, "dedupe_key": "fallback-case",
    })
    cfg = _cfg()
    monkeypatch.setattr("services.agents.active", lambda cfg, name: False)
    before = {table: conn.execute(f"SELECT COUNT(*) n FROM {table}").fetchone()["n"]
              for table in ("trade_signals", "armed_watch", "transactions")}
    result = emerging_discovery.run(
        cfg, conn, provider=_Provider(), stage="full", send=False, as_of=NOW,
    )
    after = {table: conn.execute(f"SELECT COUNT(*) n FROM {table}").fetchone()["n"]
             for table in ("trade_signals", "armed_watch", "transactions")}
    assert result["automatic_trades"] == 0
    assert result["candidates"][0]["decision"] == "WATCH"
    assert result["candidates"][0]["decision"] != "PROMOTE_TO_OPPORTUNITY"
    assert result["outbound"] == []
    assert before == after


def test_explicit_ticker_run_does_not_pull_other_automatic_candidates(monkeypatch):
    conn = _conn()
    _seed_evidence(conn, "EMRG")
    _seed_evidence(conn, "OTHER")
    for ticker in ("EMRG", "OTHER"):
        db.save_changed_ticker(conn, {
            "ticker": ticker, "trigger_type": "FILING_10-Q",
            "trigger_timestamp": NOW.isoformat(), "source": "SEC",
            "priority_hint": 90, "metadata": {},
            "dedupe_key": f"explicit-{ticker}",
        })
    cfg = _cfg()
    monkeypatch.setattr("services.agents.active", lambda cfg, name: False)
    result = emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="full",
        send=False, as_of=NOW,
    )
    assert [row["ticker"] for row in result["candidates"]] == ["EMRG"]


def test_agent_timeout_marks_run_degraded_and_falls_back_safely(monkeypatch):
    conn = _conn()
    _seed_evidence(conn)
    cfg = _cfg()
    monkeypatch.setattr(
        "services.agents.active",
        lambda cfg, name: name == "emerging_discovery_analyst",
    )
    monkeypatch.setattr(
        "services.agents.emerging_discovery_analyst.review",
        lambda *args, **kwargs: {
            "status": "timeout", "calls": 1, "cost_usd": 0.0,
            "output": None, "error": "bounded timeout",
        },
    )
    result = emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="triage",
        send=False, as_of=NOW,
    )
    assert result["status"] == "degraded"
    assert result["stats"]["agent_statuses"] == {"timeout": 1}
    assert result["automatic_trades"] == 0
    assert result["candidates"][0]["decision"] != "PROMOTE_TO_OPPORTUNITY"


def test_verified_promotion_only_queues_existing_opportunity_pipeline(monkeypatch):
    conn = _conn()
    _, rows = _seed_evidence(conn)
    db.save_changed_ticker(conn, {
        "ticker": "EMRG", "trigger_type": "FILING_10-Q",
        "trigger_timestamp": NOW.isoformat(), "source": "SEC",
        "priority_hint": 95, "metadata": {}, "dedupe_key": "promotion-case",
    })
    ids = [row["evidence_id"] for row in rows]
    cfg = _cfg()
    real_dossier = emerging_discovery.research_integrity.build_dossier

    def complete_dossier(*args, **kwargs):
        result = real_dossier(*args, **kwargs)
        result.update(
            promotion_ready=True,
            gap_audit=[],
            current_expectations={"status": "AVAILABLE", "score": 72,
                                  "coverage_pct": 100, "missing": []},
            evidence_quality={"score": 86, "primary_source_quality": 95,
                              "data_consistency": 90, "causal_thesis_confidence": 75,
                              "expectations_evidence_quality": 100, "confidence": "HIGH"},
        )
        result["required_output_contract"] = {"status": "COMPLETE", "missing": []}
        return result

    monkeypatch.setattr(
        "services.emerging_discovery.research_integrity.build_dossier", complete_dossier,
    )
    monkeypatch.setattr("services.agents.active", lambda cfg, name: True)
    monkeypatch.setattr(
        "services.agents.emerging_discovery_analyst.review",
        lambda *args, **kwargs: {"calls": 1, "cost_usd": 0.0, "output": {
            "business_change": "YES", "change_type": "REVENUE_ACCELERATION",
            "materiality": 85, "novelty": 75, "durability": 80,
            "causal_confidence": 82, "expected_impact": "higher future revenue",
            "horizon": "6-18 months", "reasoning_summary": "grounded",
            "evidence_ids": ids[:4], "counterevidence_ids": [],
            "falsification_conditions": ["growth reverses"],
            "missing_information": [], "deeper_research_required": False,
        }},
    )
    monkeypatch.setattr(
        "services.agents.emerging_theme_mapper.review",
        lambda *args, **kwargs: {"calls": 1, "cost_usd": 0.0, "output": {
            "themes": [{
                "theme_id": "WORKFLOW_AUTOMATION", "name": "Workflow Automation",
                "thesis": "automation expands", "causal_chain": ["adoption", "revenue"],
                "structural_driver": "labor scarcity", "bottleneck": "deployment",
                "key_metrics": ["annual_recurring_revenue"], "bear_case": "commoditization",
                "invalidation_conditions": ["retention falls"], "maturity": "VALIDATING",
                "crowding": 30, "relevance": 90, "confidence": 85,
                "evidence_ids": ids[:4], "counterevidence_ids": [],
            }], "primary_theme_id": "WORKFLOW_AUTOMATION", "rescan_actions": [],
        }},
    )
    monkeypatch.setattr(
        "services.agents.emerging_business_analyst.review",
        lambda *args, **kwargs: {"calls": 1, "cost_usd": 0.0, "output": {
            "decision": "PROMOTE_TO_OPPORTUNITY", "idea_type": "RERATING",
            "thesis": "Verified revenue acceleration is not reflected in expectations.",
            "business_discovery_score": 84, "survivability_score": 85,
            "expectations_gap_score": 72, "freshness_score": 88,
            "evidence_quality_score": 86, "portfolio_fit_score": 60,
            "evidence_ids": ids[:6], "counterevidence_ids": [], "open_questions": [],
            "milestones": [{
                "milestone_id": "NEXT_REVENUE", "description": "next revenue report",
                "status": "PENDING", "probability": 70, "expected_by": "2026-11-30",
                "dependencies": [], "evidence_ids": ids[:1],
                }], "falsification_conditions": [
                    "growth reverses", "margins reverse", "FCF conversion fails",
                ],
                "operating_scenarios": [
                    {"name": name, "revenue_assumption": "grounded",
                     "margin_assumption": "grounded", "fcf_assumption": "grounded",
                     "evidence_ids": ids[:1]}
                    for name in ("BULL", "BASE", "BEAR")
                ],
                "catalyst_calendar": [{
                    "catalyst": "next earnings", "expected_date": "2026-11-30",
                    "metric_to_watch": "revenue", "bullish_confirmation": "growth persists",
                    "thesis_warning": "growth reverses", "evidence_ids": ids[:1],
                }],
            "handoff_hypothesis": "Test whether revenue acceleration survives full research.",
            "label": "RESEARCH_NOW",
        }},
    )
    before = conn.execute("SELECT COUNT(*) n FROM trade_signals").fetchone()["n"]
    result = emerging_discovery.run(
        cfg, conn, provider=_Provider(), stage="full", send=False, as_of=NOW,
    )
    after = conn.execute("SELECT COUNT(*) n FROM trade_signals").fetchone()["n"]
    candidate = result["candidates"][0]
    assert candidate["decision"] == "PROMOTE_TO_OPPORTUNITY"
    assert candidate["current_state"] == "DEEP_RESEARCH"
    assert before == after
    assert conn.execute(
        "SELECT COUNT(*) n FROM opportunity_changed_tickers "
        "WHERE trigger_type='EMERGING_DISCOVERY_PROMOTION'"
    ).fetchone()["n"] == 1
    trace = conn.execute(
        "SELECT payload_json FROM opportunity_pipeline_traces "
        "WHERE stage='EMERGING_DISCOVERY_HANDOFF'"
    ).fetchone()
    assert trace is not None
    assert '"proposed_amount": 0' in trace["payload_json"]
    handoff = json.loads(trace["payload_json"])
    assert handoff["scale_mismatch"]
    assert handoff["commercialization"]
    assert handoff["falsification_criteria"]
    assert db.emerging_lifecycle_context(conn, "EMRG")["milestones"]
    history = conn.execute(
        "SELECT new_state FROM emerging_state_history ORDER BY id"
    ).fetchall()
    assert [row["new_state"] for row in history][-1] == "DEEP_RESEARCH"


def test_as_of_pack_rejects_future_evidence():
    conn = _conn()
    issuer_id, _ = _seed_evidence(conn)
    future = _evidence("EMRG", issuer_id, "revenue", 999, "2027-06-30")
    db.save_opportunity_evidence(conn, future)
    pack = emerging_discovery.build_candidate_pack(
        _cfg(), conn, "EMRG", quote={}, as_of=NOW,
    )
    assert future["evidence_id"] not in {
        row["evidence_id"] for row in pack["evidence_registry"]
    }


def test_theme_graph_is_bidirectional_and_candidate_scores_remain_separate(monkeypatch):
    conn = _conn()
    _seed_evidence(conn)
    db.upsert_emerging_theme(conn, {
        "theme_id": "GRID_AUTOMATION", "name": "Grid Automation", "thesis": "x",
        "causal_chain": ["load", "grid"], "structural_driver": "electrification",
        "bottleneck": "interconnection", "key_metrics": ["backlog"], "bear_case": "delay",
        "invalidation_conditions": [], "maturity": "EMERGING", "crowding": 20,
        "confidence": 80, "evidence_ids": [], "counterevidence_ids": [],
    })
    db.upsert_emerging_theme_link(conn, {
        "theme_id": "GRID_AUTOMATION", "issuer_id": "CIK:0000000042",
        "ticker": "EMRG", "relevance": 75, "confidence": 80, "evidence_ids": [],
    })
    company = conn.execute(
        "SELECT ticker FROM emerging_theme_company_links WHERE theme_id='GRID_AUTOMATION'"
    ).fetchone()
    theme = conn.execute(
        "SELECT theme_id FROM emerging_theme_company_links WHERE ticker='EMRG'"
    ).fetchone()
    assert company["ticker"] == "EMRG"
    assert theme["theme_id"] == "GRID_AUTOMATION"
    assert "combined_score" not in emerging_discovery.build_candidate_pack(
        _cfg(), conn, "EMRG", quote={}, as_of=NOW,
    )["deterministic"]


def test_telegram_render_is_research_only_snapshot():
    candidate = {
        "decision": "DEEP_RESEARCH", "business_discovery_score": 80,
        "survivability_score": 70, "expectations_gap_score": 65,
        "freshness_score": 90, "evidence_quality_score": 85,
        "candidate_pack": {
            "ticker": "EMRG", "universe": {"market_cap": 2_000_000_000},
            "classification": {},
            "deterministic": {"commercialization": {"label": "SCALE_UP"},
                              "hard_blockers": []},
        },
        "analyst_review": {"thesis": "Verified change", "open_questions": [],
                           "milestones": []},
        "theme_review": {"themes": [{"name": "Automation"}]},
    }
    text = emerging_discovery._render(candidate)
    assert "Research only" in text
    assert "proposed amount $0.00" in text
    assert "BUY" not in text and "ARMED_WATCH" not in text


def test_strong_watch_is_visible_without_weakening_promotion_gate():
    cfg = _cfg()
    settings = cfg.emerging_discovery_cfg
    candidate = {
        "decision": "WATCH", "semantic_status": "BUSINESS_CHANGE_UNCONFIRMED",
        "business_discovery_score": 81, "survivability_score": 50,
        "expectations_gap_score": 0, "freshness_score": 75,
        "evidence_quality_score": 72,
        "candidate_pack": {
            "ticker": "EMRG", "universe": {"market_cap": 2_000_000_000},
            "quote": {"price": 42.25, "source": "alpaca_iex",
                      "market_as_of": "2026-10-01T19:59:00+00:00"},
            "classification": {},
            "deterministic": {
                "business_maturity": {"label": "SCALE_UP"},
                "deep_research_dossier": {}, "anti_shitco": {"flags": []},
                "hard_blockers": [], "evidence_quality": {},
                "expectations_gap": {}, "freshness": {
                    "status": "CURRENT", "quote_status": "CURRENT", "quote_age_hours": 1,
                },
            },
            "evidence_registry": [],
        },
        "analyst_review": {
            "thesis": "Promising change still requires confirmation",
            "open_questions": ["confirm durability"], "milestones": [],
            "evidence_ids": [], "business_discovery_score": 81,
            "survivability_score": 50, "expectations_gap_score": 0,
            "freshness_score": 75,
        },
        "theme_review": {"themes": []},
    }

    assert emerging_discovery._watch_outbound_eligible(candidate, settings) is True
    assert candidate["decision"] == "WATCH"
    text = emerging_discovery._render(candidate)
    assert "RESEARCH WATCH" in text
    assert "$42.25" in text
    assert "alpaca_iex" in text
    assert "no entry signal or capital commitment" in text
    assert "proposed amount $0.00" in text


def test_strict_replay_never_falls_back_to_current_universe_or_quote(monkeypatch):
    conn = _conn()
    _seed_evidence(conn)
    cfg = _cfg()
    monkeypatch.setattr("services.agents.active", lambda cfg, name: False)

    class HistoricalOnly:
        def get_quotes(self, *args, **kwargs):
            raise AssertionError("replay must not request a current quote")

        def get_ohlc_history(self, *args, **kwargs):
            return None

    result = emerging_discovery.replay(
        cfg, conn, "EMRG", as_of=NOW - timedelta(days=1), provider=HistoricalOnly(),
    )
    pack = result["candidates"][0]["candidate_pack"]
    assert "POINT_IN_TIME_UNIVERSE_UNAVAILABLE" in pack["deterministic"]["hard_blockers"]
    assert result["replay"]["current_universe_fallback"] is False
    assert result["replay"]["current_quote_fallback"] is False
    assert result["replay"]["historical_market_data_status"] == "HISTORICAL_BARS_UNAVAILABLE"


def test_nightly_prefilter_really_screens_eligible_universe():
    conn = _conn()
    _seed_evidence(conn)
    rows, stats = emerging_discovery._nightly_universe_prefilter(
        _cfg(), conn, as_of=NOW, limit=10,
    )
    assert stats["universe_members"] >= 1
    assert stats["deterministically_screened"] >= 1
    assert stats["prefilter_passed"] >= 1
    emrg = next(row for row in rows if row["ticker"] == "EMRG")
    assert emrg["triggers"][0]["type"] == "NIGHTLY_UNIVERSE_PREFILTER"


def test_full_scan_prioritizes_recent_evidence_backed_triage_watch(monkeypatch):
    conn = _conn()
    _seed_identity(conn)
    db.upsert_emerging_candidate(conn, {
        "candidate_id": "emd_emrg", "ticker": "EMRG", "current_state": "TRIAGED",
        "decision": "WATCH", "business_discovery_score": 82,
        "evidence_quality_score": 72, "thesis_fingerprint": "triage-evidence",
        "candidate_pack": {"quote": {"market_cap": 2_000_000_000}},
        "discovery_review": {}, "theme_review": {},
        "analyst_review": {"semantic_status": "TRIAGE_ONLY"},
        "created_at": NOW.isoformat(), "updated_at": NOW.isoformat(),
    })
    monkeypatch.setattr(emerging_discovery, "_nightly_universe_prefilter", lambda *_args, **_kwargs: (
        [{"ticker": "DECOY", "priority": 109, "triggers": []}],
        {"universe_members": 2, "deterministically_screened": 2,
         "prefilter_passed": 2, "shortlisted": 1},
    ))

    sources, _ = emerging_discovery._candidate_sources(
        _cfg(), conn, ticker=None, as_of=NOW, limit=1, full_universe=True,
    )

    assert sources[0]["ticker"] == "EMRG"
    assert any(trigger["type"] == "EMERGING_TRIAGE_BACKLOG"
               for trigger in sources[0]["triggers"])


def test_capacity_roster_freezes_only_evidence_retrieved_by_cutoff():
    conn = _conn()
    issuer_id, present = _seed_evidence(conn)
    future = opportunity_evidence.make_evidence(
        ticker="EMRG", issuer_id=issuer_id, metric="bookings", scope="company",
        value=999, period="2026-06-30", unit="USD",
        source_document="https://www.sec.gov/Archives/future.htm",
        source_timestamp="2026-06-30T12:00:00+00:00",
        source_type="sec_filing", source_section="10-Q",
        source_span="bookings=999", confidence="HIGH",
        extraction_method="test", now=NOW + timedelta(days=1),
    )
    db.save_opportunity_evidence(conn, future)
    _, diagnostics = emerging_discovery._candidate_sources(
        _cfg(), conn, ticker=None, as_of=NOW, limit=60, full_universe=True,
    )
    row = next(item for item in diagnostics["capacity_roster"]
               if item["ticker"] == "EMRG")
    assert future["evidence_id"] not in row["source_evidence_ids"]
    assert all(item["evidence_id"] in row["source_evidence_ids"] for item in present)
    assert row["source_evidence_count"] == len(present)


def test_nightly_prefilter_uses_known_candidate_cap_when_universe_cap_is_missing():
    conn = _conn()
    _seed_evidence(conn, "BIG")
    conn.execute(
        "UPDATE global_discovery_universe SET market_cap=NULL WHERE ticker='BIG'"
    )
    db.upsert_emerging_candidate(conn, {
        "candidate_id": "emd_big", "ticker": "BIG", "current_state": "TRIAGED",
        "decision": "WATCH", "thesis_fingerprint": "known-cap",
        "candidate_pack": {"quote": {"market_cap": 30_000_000_000}},
        "discovery_review": {}, "theme_review": {}, "analyst_review": {},
        "created_at": NOW.isoformat(), "updated_at": NOW.isoformat(),
    })

    rows, _ = emerging_discovery._nightly_universe_prefilter(
        _cfg(), conn, as_of=NOW, limit=10,
    )

    assert not any(row["ticker"] == "BIG" for row in rows)


def test_attribution_baseline_is_immutable_and_deduped_by_thesis():
    conn = _conn()
    db.upsert_emerging_candidate(conn, {
        "candidate_id": "emd_test", "ticker": "EMRG", "current_state": "WATCHLIST",
        "decision": "WATCH", "thesis_fingerprint": "thesis-a",
        "candidate_pack": {}, "discovery_review": {}, "theme_review": {},
        "analyst_review": {}, "created_at": NOW.isoformat(), "updated_at": NOW.isoformat(),
    })
    baseline = {"price": 20.0, "market_as_of": NOW.isoformat(),
                "decision": "WATCH", "state": "WATCHLIST", "thesis_status": "NEW"}
    first = db.schedule_emerging_attribution(
        conn, candidate_id="emd_test", ticker="EMRG", as_of=NOW.isoformat(),
        thesis_fingerprint="thesis-a", baseline=baseline,
    )
    second = db.schedule_emerging_attribution(
        conn, candidate_id="emd_test", ticker="EMRG",
        as_of=(NOW + timedelta(hours=1)).isoformat(),
        thesis_fingerprint="thesis-a", baseline={**baseline, "price": 99.0},
    )
    assert first == 4
    assert second == 0
    rows = conn.execute(
        "SELECT baseline_price,discovery_as_of FROM emerging_attribution ORDER BY horizon_days"
    ).fetchall()
    assert len(rows) == 4
    assert {row["baseline_price"] for row in rows} == {20.0}
    assert {row["discovery_as_of"] for row in rows} == {NOW.isoformat()}


def test_completed_research_reenters_triage_from_watchlist():
    conn = _conn()
    db.upsert_emerging_candidate(conn, {
        "candidate_id": "emd_recheck", "ticker": "EMRG",
        "current_state": "WATCHLIST", "decision": "WATCH",
        "thesis_fingerprint": "thesis-a", "candidate_pack": {},
        "discovery_review": {}, "theme_review": {}, "analyst_review": {},
        "created_at": NOW.isoformat(), "updated_at": NOW.isoformat(),
    })
    emerging_discovery._persist_state_path(
        conn, "emd_recheck", "EMRG", "WATCHLIST", "WATCHLIST",
        NOW.isoformat(), ["ev1"], semantic_complete=True,
    )
    states = [row["new_state"] for row in conn.execute(
        "SELECT new_state FROM emerging_state_history ORDER BY id"
    )]
    assert states == ["TRIAGED", "THEME_VALIDATED", "BUSINESS_VALIDATED", "WATCHLIST"]


def test_repeated_cooldown_does_not_reenter_dropped_state():
    conn = _conn()
    db.upsert_emerging_candidate(conn, {
        "candidate_id": "emd_cooldown", "ticker": "EMRG",
        "current_state": "COOLDOWN", "decision": "DROP",
        "thesis_fingerprint": "thesis-a", "candidate_pack": {},
        "discovery_review": {}, "theme_review": {}, "analyst_review": {},
        "created_at": NOW.isoformat(), "updated_at": NOW.isoformat(),
    })
    emerging_discovery._persist_state_path(
        conn, "emd_cooldown", "EMRG", "COOLDOWN", "COOLDOWN",
        NOW.isoformat(), ["ev1"], semantic_complete=False,
    )
    assert conn.execute(
        "SELECT COUNT(*) FROM emerging_state_history WHERE candidate_id='emd_cooldown'"
    ).fetchone()[0] == 0


def test_financial_correction_revision_preserves_both_decisions():
    conn = _conn()
    old = {"updated_at": "2026-10-10T00:00:00+00:00", "decision": "WATCH",
           "current_state": "WATCHLIST", "business_discovery_score": 60,
           "candidate_pack": {"deterministic": {"deep_research_dossier": {
               "financing_snapshot": {"financial_period": "2026-06-30",
                                      "latest": {"free_cash_flow": 10}}}}}}
    new = {**old, "updated_at": "2026-10-11T00:00:00+00:00",
           "candidate_pack": {"deterministic": {"deep_research_dossier": {
               "financing_snapshot": {"financial_period": "2026-06-30",
                                      "latest": {"free_cash_flow": -13}}}}}}
    before = emerging_discovery._decision_revision_snapshot(old)
    after = emerging_discovery._decision_revision_snapshot(new)
    db.save_emerging_decision_revision(
        conn, candidate_id="emd_revise", ticker="EMRG",
        observed_at="2026-10-11T00:00:00+00:00",
        revision_version="EBD-FINANCIAL-RECONCILIATION-v1",
        reason="FINANCIAL_RECONCILIATION", previous=before, current=after,
    )
    row = conn.execute("SELECT * FROM emerging_decision_revisions").fetchone()
    assert row["reason"] == "FINANCIAL_RECONCILIATION"
    assert json.loads(row["previous_json"])["financial_latest"]["free_cash_flow"] == 10
    assert json.loads(row["current_json"])["financial_latest"]["free_cash_flow"] == -13


def test_attribution_evaluation_uses_saved_price_not_mutable_candidate_pack():
    conn = _conn()
    db.upsert_emerging_candidate(conn, {
        "candidate_id": "emd_eval", "ticker": "EMRG", "current_state": "WATCHLIST",
        "decision": "WATCH", "thesis_fingerprint": "thesis-a", "thesis_status": "ACTIVE",
        "candidate_pack": {"quote": {"price": 99.0}, "deterministic": {}},
        "discovery_review": {}, "theme_review": {}, "analyst_review": {},
        "created_at": NOW.isoformat(), "updated_at": NOW.isoformat(),
    })
    db.schedule_emerging_attribution(
        conn, candidate_id="emd_eval", ticker="EMRG",
        as_of=(NOW - timedelta(days=31)).isoformat(), thesis_fingerprint="thesis-a",
        baseline={"price": 20.0, "market_as_of": (NOW - timedelta(days=31)).isoformat(),
                  "decision": "WATCH", "state": "WATCHLIST", "thesis_status": "ACTIVE"},
    )

    class CurrentProvider:
        def get_quotes(self, tickers, use_cache=True):
            return {ticker: {"price": 30.0} for ticker in tickers}

        def get_ohlc_history(self, *args, **kwargs):
            return None

    result = emerging_discovery.evaluate_attribution(
        conn, provider=CurrentProvider(), as_of=NOW,
    )
    assert len(result["evaluated"]) == 1
    assert result["evaluated"][0]["initial_price"] == 20.0
    assert result["evaluated"][0]["price_change_pct"] == 50.0


def test_milestone_history_only_appends_material_probability_changes():
    conn = _conn()
    item = {"candidate_id": "emd_history", "ticker": "EMRG",
            "current_state": "WATCHLIST", "decision": "WATCH",
            "thesis_fingerprint": "t", "candidate_pack": {},
            "discovery_review": {}, "theme_review": {}, "analyst_review": {},
            "created_at": NOW.isoformat(), "updated_at": NOW.isoformat()}
    db.upsert_emerging_candidate(conn, item)
    milestone = {"candidate_id": "emd_history", "milestone_id": "M1",
                 "status": "PENDING", "probability": 55, "expected_by": None,
                 "evidence_ids": ["ev1"], "observed_at": NOW.isoformat()}
    assert db.save_emerging_milestone_history(conn, milestone) is True
    assert db.save_emerging_milestone_history(conn, milestone) is False
    assert db.save_emerging_milestone_history(
        conn, {**milestone, "probability": 70,
               "observed_at": (NOW + timedelta(days=1)).isoformat()},
    ) is True
    assert conn.execute(
        "SELECT COUNT(*) n FROM emerging_milestone_history"
    ).fetchone()["n"] == 2


def test_drop_state_records_dropped_then_cooldown(monkeypatch):
    conn = _conn()
    issuer_id, _ = _seed_evidence(conn)
    db.save_opportunity_evidence(conn, _evidence(
        "EMRG", issuer_id, "going_concern_risk", "substantial doubt about going concern",
        "2026-06-30", source_span="Substantial doubt about our ability to continue as a going concern",
    ))
    cfg = _cfg()
    monkeypatch.setattr("services.agents.active", lambda cfg, name: False)
    result = emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="full", as_of=NOW,
    )
    assert result["candidates"][0]["decision"] == "DROP"
    assert result["candidates"][0]["current_state"] == "COOLDOWN"
    states = [row["new_state"] for row in conn.execute(
        "SELECT new_state FROM emerging_state_history ORDER BY id"
    ).fetchall()]
    assert states[-2:] == ["DROPPED", "COOLDOWN"]


def test_web_provider_failure_is_visible_in_run_status(monkeypatch):
    conn = _conn()
    _seed_evidence(conn)
    cfg = _cfg()
    cfg.strategy["emerging_discovery"]["web_enrichment_enabled"] = True
    monkeypatch.setattr("services.agents.active", lambda cfg, name: False)
    gateway = SimpleNamespace(enrich=lambda *args, **kwargs: {
        "status": "PROVIDER_UNAVAILABLE", "web_research_calls": 1,
        "evidence": [], "remaining_gaps": ["rpo"],
    })
    monkeypatch.setattr(
        "services.web_research_gateway.gateway", lambda cfg, conn: gateway,
    )
    result = emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="full", as_of=NOW,
    )
    assert result["status"] == "degraded"
    assert result["stats"]["web_statuses"] == {"provider_unavailable": 1}
    assert "WEB_RESEARCH_DEGRADED" in result["stats"]["degraded_reasons"]


def test_evidence_compaction_preserves_latest_metric_breadth():
    rows = [
        {
            "evidence_id": f"ev_revenue_{index}", "metric": "revenue",
            "value": index, "field_state": "AVAILABLE", "source_tier": "TIER_1",
            "source_type": "sec_filing", "source_timestamp": f"2025-01-{index % 28 + 1:02d}",
        }
        for index in range(130)
    ]
    rows.extend([
        {
            "evidence_id": "ev_cash_latest", "metric": "cash", "value": 500,
            "field_state": "AVAILABLE", "source_tier": "TIER_1",
            "source_type": "sec_filing", "source_timestamp": "2026-08-10",
        },
        {
            "evidence_id": "ev_capex_latest", "metric": "capital_expenditures",
            "value": 25, "field_state": "AVAILABLE", "source_tier": "TIER_1",
            "source_type": "sec_filing", "source_timestamp": "2026-08-10",
        },
    ])
    compact = emerging_discovery._compact_evidence(rows, limit=120)
    ids = {row["evidence_id"] for row in compact}
    assert "ev_cash_latest" in ids
    assert "ev_capex_latest" in ids
    assert len(compact) == 120


def test_playbook_tracks_primary_not_disclosed_without_awarding_coverage():
    evidence = [{
        "evidence_id": "ev_rpo_absent", "metric": "rpo", "value": None,
        "field_state": "NOT_DISCLOSED", "source_tier": "TIER_1",
        "source_type": "sec_filing",
    }]
    playbook = emerging_discovery._playbook(
        {"company_name": "Security Software"},
        {"status": "AVAILABLE", "confidence": "HIGH", "sector": "technology",
         "industry": "Cybersecurity Software", "primary_theme": "cybersecurity"},
        evidence,
    )
    assert playbook["name"] == "SAAS_SECURITY"
    assert "rpo" in playbook["not_disclosed_metrics"]
    assert "rpo" not in playbook["available_metrics"]
    assert "rpo" not in playbook["missing_metrics"]


def test_failed_discovery_agent_does_not_cascade_to_other_agents(monkeypatch):
    conn = _conn()
    _seed_evidence(conn)
    cfg = _cfg()
    monkeypatch.setattr("services.agents.active", lambda cfg, name: True)
    monkeypatch.setattr(
        "services.agents.emerging_discovery_analyst.review",
        lambda *args, **kwargs: {
            "calls": 1, "cost_usd": 0.0, "status": "timeout", "output": None,
        },
    )

    def unexpected_call(*args, **kwargs):
        raise AssertionError("downstream semantic agent must not run after discovery failure")

    monkeypatch.setattr("services.agents.emerging_theme_mapper.review", unexpected_call)
    monkeypatch.setattr("services.agents.emerging_business_analyst.review", unexpected_call)
    result = emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="full", as_of=NOW,
    )
    assert result["agent_calls"] == 1
    assert result["status"] == "degraded"
    assert result["candidates"][0]["decision"] == "WATCH"


def test_dry_run_does_not_persist_candidates_or_classification(monkeypatch):
    conn = _conn()
    _seed_evidence(conn)
    cfg = _cfg()
    monkeypatch.setattr("services.agents.active", lambda cfg, name: False)
    before = {
        "classifications": conn.execute(
            "SELECT COUNT(*) n FROM issuer_classifications"
        ).fetchone()["n"],
        "candidates": conn.execute(
            "SELECT COUNT(*) n FROM emerging_candidates"
        ).fetchone()["n"],
    }
    emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="full",
        dry_run=True, as_of=NOW,
    )
    after = {
        "classifications": conn.execute(
            "SELECT COUNT(*) n FROM issuer_classifications"
        ).fetchone()["n"],
        "candidates": conn.execute(
            "SELECT COUNT(*) n FROM emerging_candidates"
        ).fetchone()["n"],
    }
    assert after == before


def test_low_liquidity_is_explicit_soft_penalty_not_silent_rejection():
    conn = _conn()
    _seed_evidence(conn)
    pack = emerging_discovery.build_candidate_pack(
        _cfg(), conn, "EMRG", quote={"price": 20, "avg_dollar_volume": 10_000},
        as_of=NOW,
    )
    pack["universe"]["avg_dollar_volume"] = 10_000
    eligible, reason = emerging_discovery._eligible(
        pack, _cfg().emerging_discovery_cfg, explicit=False,
    )
    assert eligible is True
    assert "low-liquidity" in reason


def test_automatic_market_cap_is_required_but_manual_research_can_investigate_gap():
    conn = _conn()
    _seed_evidence(conn)
    pack = emerging_discovery.build_candidate_pack(
        _cfg(), conn, "EMRG", quote={"price": 20, "avg_dollar_volume": 8_000_000},
        as_of=NOW,
    )
    pack["universe"]["market_cap"] = None
    automatic, automatic_reason = emerging_discovery._eligible(
        pack, _cfg().emerging_discovery_cfg, explicit=False,
    )
    manual, manual_reason = emerging_discovery._eligible(
        pack, _cfg().emerging_discovery_cfg, explicit=True,
    )
    assert automatic is False and automatic_reason == "market-cap unverified"
    assert manual is True and manual_reason == "manual market-cap unverified"


def test_focused_quote_market_cap_closes_universe_gap_before_eligibility():
    conn = _conn()
    _seed_evidence(conn)
    conn.execute("UPDATE global_discovery_universe SET market_cap=NULL WHERE ticker='EMRG'")
    conn.commit()
    pack = emerging_discovery.build_candidate_pack(
        _cfg(), conn, "EMRG", quote={
            "price": 20, "market_cap": 25_000_000_000,
            "avg_dollar_volume": 8_000_000,
        }, as_of=NOW,
    )
    assert pack["universe"]["market_cap"] == 25_000_000_000
    eligible, reason = emerging_discovery._eligible(
        pack, _cfg().emerging_discovery_cfg, explicit=False,
    )
    assert eligible is False and reason == "market-cap band"


def test_taxonomy_ignores_incidental_filing_terms_for_static_issuer_mapping():
    conn = _conn()
    cfg = _cfg()
    issuer_id = _seed_identity(conn, "BHP")
    row = _evidence(
        "BHP", issuer_id, "revenue", 100, "2026-06-30",
        source_span="The agreement includes legal and regulatory conditions.",
    )
    classification = opportunity_classification.classify(
        cfg, "BHP", universe_row={
            "ticker": "BHP", "issuer_id": issuer_id, "security_type": "equity",
            "exchange": "NYSE",
        }, metadata={
            "industry": "Other Industrial Metals & Mining",
            "longBusinessSummary": "A diversified mining company producing copper and iron ore.",
        }, evidence=[row], conn=conn, issuer_id=issuer_id, persist=False,
    )
    assert classification["sector"] == "critical_minerals_copper_uranium"
    assert classification["primary_theme"] != "professional_information_analytics"


def test_taxonomy_does_not_treat_entire_official_filing_as_business_description():
    conn = _conn()
    cfg = _cfg()
    issuer_id = _seed_identity(conn, "BHP")
    conn.execute(
        """INSERT INTO opportunity_documents(
             document_id,issuer_id,ticker,document_type,publication_timestamp,
             official_source,source_url,retrieved_at,content_hash,content_text,
             provider_status,extraction_status,metadata_json
           ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("doc_incidental_terms", issuer_id, "BHP", "ANNUAL_REPORT", NOW.isoformat(),
         "SEC EDGAR", "https://www.sec.gov/Archives/test.htm", NOW.isoformat(),
         "hash_incidental_terms", "The agreement is subject to legal and regulatory review.",
         "AVAILABLE", "COMPLETE", "{}"),
    )
    classification = opportunity_classification.classify(
        cfg, "BHP", universe_row={
            "ticker": "BHP", "issuer_id": issuer_id, "security_type": "equity",
            "exchange": "NYSE",
        }, metadata={
            "industry": "Other Industrial Metals & Mining",
            "longBusinessSummary": "A diversified mining company producing copper and iron ore.",
        }, evidence=[], conn=conn, issuer_id=issuer_id, persist=False,
    )
    assert classification["sector"] == "critical_minerals_copper_uranium"
    assert classification["method"] == "strategy_taxonomy"


def test_theme_failure_cannot_promote_or_create_a_theme_graph_node(monkeypatch):
    conn = _conn()
    _, rows = _seed_evidence(conn)
    ids = [row["evidence_id"] for row in rows]
    cfg = _cfg()
    monkeypatch.setattr("services.agents.active", lambda cfg, name: True)
    monkeypatch.setattr(
        "services.agents.emerging_discovery_analyst.review",
        lambda *args, **kwargs: {"calls": 1, "cost_usd": 0.0, "status": "ok", "output": {
            "business_change": "YES", "change_type": "REVENUE_ACCELERATION",
            "materiality": 90, "novelty": 80, "durability": 80,
            "causal_confidence": 80, "expected_impact": "x", "horizon": "6-18 months",
            "reasoning_summary": "x", "evidence_ids": ids[:3], "counterevidence_ids": [],
            "falsification_conditions": [], "missing_information": [],
            "deeper_research_required": False,
        }},
    )
    monkeypatch.setattr(
        "services.agents.emerging_theme_mapper.review",
        lambda *args, **kwargs: {"calls": 1, "cost_usd": 0.0, "status": "timeout", "output": None},
    )

    def unexpected_analyst(*args, **kwargs):
        raise AssertionError("business analyst must not run without a grounded theme")

    monkeypatch.setattr("services.agents.emerging_business_analyst.review", unexpected_analyst)
    result = emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="full", send=False, as_of=NOW,
    )
    candidate = result["candidates"][0]
    assert candidate["decision"] == "WATCH"
    assert candidate["current_state"] == "TRIAGED"
    assert candidate["semantic_status"] == "THEME_UNRESOLVED"
    assert conn.execute("SELECT COUNT(*) n FROM emerging_themes").fetchone()["n"] == 0


def test_triage_is_labelled_as_planned_partial_semantics_not_theme_failure(monkeypatch):
    conn = _conn()
    _seed_evidence(conn)
    cfg = _cfg()
    monkeypatch.setattr("services.agents.active", lambda cfg, name: False)
    result = emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="triage", send=False, as_of=NOW,
    )
    candidate = result["candidates"][0]
    assert candidate["current_state"] == "TRIAGED"
    assert candidate["semantic_status"] == "TRIAGE_ONLY"


def test_triage_does_not_erase_completed_theme_without_new_evidence(monkeypatch):
    conn = _conn()
    _seed_evidence(conn)
    cfg = _cfg()
    monkeypatch.setattr("services.agents.active", lambda cfg, name: False)
    emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="triage",
        send=False, as_of=NOW,
    )
    previous = db.emerging_candidate(conn, "EMRG")
    previous["theme_review"] = {
        "primary_theme_id": "TEST_THEME", "fallback": False,
        "themes": [{"theme_id": "TEST_THEME", "evidence_ids": previous["evidence_ids"]}],
    }
    previous["analyst_review"]["semantic_status"] = "COMPLETE"
    previous["current_state"] = "WATCHLIST"
    db.upsert_emerging_candidate(conn, previous)

    result = emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="triage",
        send=False, as_of=NOW + timedelta(minutes=1),
    )

    assert result["candidates"][0]["theme_review"]["primary_theme_id"] == "TEST_THEME"
    assert db.emerging_candidate(conn, "EMRG")["current_state"] == "WATCHLIST"


def test_full_scan_does_not_spend_theme_budget_on_unclear_change(monkeypatch):
    conn = _conn()
    _seed_evidence(conn)
    cfg = _cfg()
    monkeypatch.setattr("services.agents.active", lambda cfg, name: True)
    monkeypatch.setattr(
        "services.agents.emerging_discovery_analyst.review",
        lambda *args, **kwargs: {"calls": 1, "cost_usd": 0.0, "status": "ok", "output": {
            "business_change": "UNCLEAR", "change_type": "UNVERIFIED",
            "materiality": 0, "novelty": 0, "durability": 0,
            "causal_confidence": 0, "expected_impact": "unverified",
            "horizon": "6-18 months", "reasoning_summary": "insufficient evidence",
            "evidence_ids": [], "counterevidence_ids": [],
            "falsification_conditions": [], "missing_information": [],
            "deeper_research_required": True,
        }},
    )

    def unexpected_theme(*args, **kwargs):
        raise AssertionError("theme review requires a confirmed business change")

    monkeypatch.setattr("services.agents.emerging_theme_mapper.review", unexpected_theme)
    result = emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="full",
        send=False, as_of=NOW,
    )

    assert result["candidates"][0]["decision"] == "WATCH"
    assert result["candidates"][0]["semantic_status"] == "BUSINESS_CHANGE_UNCONFIRMED"
    assert result["agent_calls"] == 1


def test_semantic_slots_are_not_consumed_by_out_of_band_candidates(monkeypatch):
    conn = _conn()
    _seed_evidence(conn, "EMRG")
    big_issuer = _seed_identity(conn, "BIG")
    db.upsert_global_discovery_security(conn, {
        "canonical_id": f"{big_issuer}:NASDAQ:BIG", "ticker": "BIG",
        "company_name": "Too Large Corp", "exchange": "NASDAQ", "country": "US",
        "security_type": "equity", "issuer_id": big_issuer, "cik": "42",
        "market_cap": 30_000_000_000, "avg_dollar_volume": 8_000_000, "source": "TEST",
        "last_verified": NOW.isoformat(), "eligibility_status": "ELIGIBLE",
        "eligibility_reason": "test", "metadata": {},
    })
    for ticker, priority in (("BIG", 100), ("EMRG", 90)):
        db.save_changed_ticker(conn, {
            "ticker": ticker, "trigger_type": "FILING_8-K", "trigger_timestamp": NOW.isoformat(),
            "source": "SEC", "priority_hint": priority, "metadata": {},
            "dedupe_key": f"semantic-slot-{ticker}",
        })
    conn.execute("UPDATE opportunity_changed_tickers SET created_at=?", (NOW.isoformat(),))
    conn.commit()
    cfg = _cfg()
    cfg.strategy["emerging_discovery"]["full_candidate_limit"] = 1
    cfg.strategy["emerging_discovery"]["full_source_oversample_factor"] = 2
    cfg.strategy["emerging_discovery"]["semantic_candidate_limit_full"] = 1
    seen = []
    monkeypatch.setattr("services.agents.active", lambda cfg, name: name == "emerging_discovery_analyst")
    monkeypatch.setattr(
        "services.agents.emerging_discovery_analyst.review",
        lambda *args, **kwargs: (seen.append(args[3]) or {"calls": 1, "cost_usd": 0.0,
            "status": "ok", "output": {"business_change": "NO", "change_type": "NONE",
            "materiality": 0, "novelty": 0, "durability": 0, "causal_confidence": 0,
            "expected_impact": "x", "horizon": "unknown", "reasoning_summary": "x",
            "evidence_ids": [], "counterevidence_ids": [], "falsification_conditions": [],
            "missing_information": [], "deeper_research_required": True}}),
    )
    result = emerging_discovery.run(cfg, conn, provider=_Provider(), stage="full", send=False, as_of=NOW)
    assert "BIG" not in seen
    assert seen == ["EMRG"]
    assert any(row["ticker"] == "BIG" and row["reason"] == "market-cap band"
               for row in result["candidates"])
    shadow = result["stats"]["limit_shadow"]
    assert shadow["variants"]["CONTROL"]["limits"]["source_slots"] == 2
    assert shadow["ranked_sources"][0]["ticker"] == "BIG"
    assert shadow["ranked_sources"][0]["codes"] == ["STRATEGY_REJECT"]
    assert result["agent_calls"] == 1


def test_agent_provider_circuit_skips_remaining_semantic_calls_after_recovery_failure(monkeypatch):
    conn = _conn()
    for ticker in ("EMRG", "EM2"):
        _seed_evidence(conn, ticker)
        db.save_changed_ticker(conn, {
            "ticker": ticker, "trigger_type": "FILING_8-K", "trigger_timestamp": NOW.isoformat(),
            "source": "SEC", "priority_hint": 99 if ticker == "EMRG" else 98,
            "metadata": {}, "dedupe_key": f"provider-circuit-{ticker}",
        })
    conn.execute("UPDATE opportunity_changed_tickers SET created_at=?", (NOW.isoformat(),))
    conn.commit()
    cfg = _cfg()
    cfg.strategy["emerging_discovery"].update({
        "full_candidate_limit": 2, "web_enrichment_enabled": False,
        "agent_circuit_breaker_failures": 1,
    })
    calls = []
    monkeypatch.setattr("services.agents.active", lambda cfg, name: name == "emerging_discovery_analyst")
    monkeypatch.setattr(
        "services.agents.emerging_discovery_analyst.review",
        lambda *args, **kwargs: (calls.append(args[3]) or {
            "calls": 2, "cost_usd": 0.0, "status": "timeout", "output": None,
        }),
    )
    result = emerging_discovery.run(
        cfg, conn, provider=_Provider(), stage="full", send=False, as_of=NOW,
    )
    assert calls == ["EMRG"]
    assert result["stats"]["agent_circuit_open"] is True
    assert result["stats"]["semantic_skipped_provider"] == 1
    assert {row["semantic_status"] for row in result["candidates"]} == {
        "AGENT_PROVIDER_DEGRADED"
    }


def test_recoverable_agent_failure_gets_one_bounded_second_attempt():
    conn = _conn()
    cfg = _cfg()
    attempts = []

    class Runner:
        def run(self, **kwargs):
            attempts.append(kwargs)
            if len(attempts) == 1:
                return SimpleNamespace(status="timeout", ok=False, data=None,
                                       cost_usd=0.01, error="timeout", agent_run_id=1)
            return SimpleNamespace(status="ok", ok=True, data={"grounded": True},
                                   cost_usd=0.02, error=None, agent_run_id=2)

    result = run_cached(
        cfg, conn, Runner(), agent_name="emerging_discovery_analyst",
        prompt_file="prompts/agents/emerging_discovery_analyst.md",
        schema_model=EmergingBusinessAnalystOutput, ticker="REC",
        payload={"candidate_pack": {"triggers": list(range(10)),
                 "missing_information": list(range(30))},
                 "evidence_registry": [{"evidence_id": str(i)} for i in range(20)]},
        task_type="emerging_business_change_analysis", max_tokens=100, ttl_hours=0,
    )
    assert result["status"] == "recovered"
    assert result["calls"] == 2
    assert len(attempts[1]["payload"]["evidence_registry"]) == 8


def test_semantic_cache_cannot_reuse_output_after_master_prompt_change():
    conn = _conn()
    old_input = {"_semantic_cache_key": "same-evidence", "agent_prompt_sha256": "old"}
    agent_storage.save_agent_run(
        conn, run_id=None, job_name="test", agent_name="emerging_discovery_analyst",
        model="test", status="ok", input_data=old_input,
        output_data={"business_change": "YES"}, schema_valid=True,
        fallback_used=False, ticker="EMRG", mode="emerging_discovery",
    )
    assert agent_storage.cached_agent_output(
        conn, "emerging_discovery_analyst", "EMRG", "emerging_discovery", 12,
        {"_semantic_cache_key": "same-evidence", "agent_prompt_sha256": "new"},
    ) is None
    assert agent_storage.cached_agent_output(
        conn, "emerging_discovery_analyst", "EMRG", "emerging_discovery", 12,
        old_input,
    )["business_change"] == "YES"


def test_recovery_retries_same_routed_task_without_model_switch():
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["emerging_discovery"]["agent_recovery_provider_retry_enabled"] = True
    attempts = []

    class Runner:
        def run(self, **kwargs):
            attempts.append(kwargs)
            if len(attempts) == 1:
                return SimpleNamespace(status="timeout", ok=False, data=None,
                                       cost_usd=0.0, error="timeout", agent_run_id=1)
            return SimpleNamespace(status="ok", ok=True, data={"grounded": True},
                                   cost_usd=0.0, error=None, agent_run_id=2)

    result = run_cached(
        cfg, conn, Runner(), agent_name="emerging_discovery_analyst",
        prompt_file="prompts/agents/emerging_discovery_analyst.md",
        schema_model=EmergingBusinessAnalystOutput, ticker="REC",
        payload={"candidate_pack": {}, "evidence_registry": []},
        task_type="emerging_business_change_analysis", max_tokens=100, ttl_hours=0,
    )
    assert result["status"] == "recovered"
    assert [attempt["task_type"] for attempt in attempts] == [
        "emerging_business_change_analysis", "emerging_business_change_analysis",
    ]
    assert attempts[1]["allow_provider_retry"] is True


def test_legacy_taxonomy_placeholder_is_retired_and_requeued_for_real_theme_review():
    conn = _conn()
    now = NOW.isoformat()
    db.upsert_emerging_theme(conn, {
        "theme_id": "LEGACY_CLASSIFICATION", "name": "legacy", "thesis": (
            "Canonical issuer classification; causal theme requires deeper validation."
        ), "causal_chain": [], "structural_driver": None, "bottleneck": None,
        "key_metrics": [], "bear_case": None, "invalidation_conditions": [],
        "maturity": "EMERGING", "crowding": 0, "confidence": 35,
        "evidence_ids": [], "counterevidence_ids": [], "status": "ACTIVE",
        "updated_at": now,
    })
    db.upsert_emerging_candidate(conn, {
        "candidate_id": "emd_legacy", "ticker": "EMRG", "current_state": "WATCHLIST",
        "decision": "WATCH", "primary_theme_id": "LEGACY_CLASSIFICATION",
        "candidate_pack": {}, "discovery_review": {}, "theme_review": {},
        "analyst_review": {}, "evidence_ids": [], "counterevidence_ids": [],
        "thesis_fingerprint": "legacy-theme-placeholder",
        "created_at": now, "updated_at": now,
    })
    result = emerging_discovery._reconcile_legacy_theme_fallbacks(conn, as_of=NOW)
    candidate = db.emerging_candidate(conn, "EMRG")
    assert result == {"themes_retired": 1, "candidates_requeued": 1}
    assert candidate["current_state"] == "TRIAGED"
    assert candidate["primary_theme_id"] is None
    assert candidate["analyst_review"]["semantic_status"] == "LEGACY_REVALIDATION_REQUIRED"
    assert conn.execute(
        "SELECT status FROM emerging_themes WHERE theme_id='LEGACY_CLASSIFICATION'"
    ).fetchone()["status"] == "RETIRED_UNVALIDATED"


def test_mixed_negative_fact_is_not_a_claim_contradiction():
    issuer = "CIK:1"
    rows = [
        _evidence("MIX", issuer, "revenue", 100, "2026-06-30"),
        _evidence("MIX", issuer, "revenue_growth", -4, "2026-06-30"),
    ]
    result = emerging_discovery.contradiction_detector(rows)
    assert result["status"] == "MIXED"
    assert result["capital_block"] is False


def test_unrelated_negative_metrics_do_not_contradict_management_claim():
    issuer = "CIK:1"
    rows = [
        _evidence("MIX", issuer, "management_claim", "on track", "2026-06-30"),
        _evidence("MIX", issuer, "revenue_growth", -4, "2026-06-30"),
        _evidence("MIX", issuer, "margin_growth", -3, "2026-06-30"),
    ]
    result = emerging_discovery.contradiction_detector(rows)
    assert result["status"] == "MIXED"
    assert result["capital_block"] is False


def test_direct_management_claim_conflicts_can_block():
    issuer = "CIK:1"
    rows = [
        _evidence("CON", issuer, "management_claim", "on track", "2026-06-30"),
        _evidence("CON", issuer, "guidance_miss", "target missed", "2026-07-01"),
        _evidence("CON", issuer, "milestone_status", "production delayed", "2026-07-02"),
    ]
    result = emerging_discovery.contradiction_detector(rows)
    assert result["status"] == "CONTRADICTORY"
    assert result["capital_block"] is True


def test_overdue_milestone_weakens_thesis_without_time_only_decay():
    previous = {
        "analyst_review": {"milestones": [{
            "milestone_id": "M1", "status": "PENDING", "expected_by": "2026-07-01",
        }]},
        "candidate_pack": {"deterministic": {
            "financing_and_dilution": {}, "management_credibility": {},
        }},
        "evidence_ids": [], "business_discovery_score": 70,
    }
    pack = {"deterministic": {
        "contradiction": {"capital_block": False},
        "financing_and_dilution": {}, "management_credibility": {},
    }}
    analyst = {"milestones": [{"milestone_id": "M1", "status": "PENDING"}],
               "evidence_ids": [], "business_discovery_score": 70}
    assert emerging_discovery._thesis_status(previous, pack, analyst, NOW) == "WEAKENED"
    assert pack["deterministic"]["thesis_decay"]["reasons"] == ["OVERDUE_MILESTONE:M1"]


def test_research_fingerprint_ignores_quote_but_tracks_primary_corrections(monkeypatch):
    conn = _conn()
    _seed_evidence(conn)
    cfg = _cfg()
    pack = emerging_discovery.build_candidate_pack(
        cfg, conn, "EMRG", quote=_Provider().get_quotes(["EMRG"])["EMRG"],
        as_of=NOW, persist_classification=False,
    )
    original = emerging_discovery._research_fingerprint(pack, cfg)
    changed_quote = json.loads(json.dumps(pack))
    changed_quote["as_of"] = (NOW + timedelta(hours=1)).isoformat()
    changed_quote["quote"]["price"] = 29.0
    assert emerging_discovery._research_fingerprint(changed_quote, cfg) == original

    corrected = json.loads(json.dumps(pack))
    next(row for row in corrected["evidence_registry"]
         if row["metric"] == "free_cash_flow")["value"] = -24
    assert emerging_discovery._research_fingerprint(corrected, cfg) != original

    acquisition = json.loads(json.dumps(pack))
    acquisition["evidence_registry"].append(_evidence(
        "EMRG", pack["issuer_id"], "acquisition", {"status": "CLOSED"},
        "2026-08-25"))
    assert emerging_discovery._research_fingerprint(acquisition, cfg) != original
    monkeypatch.setitem(emerging_discovery.PROMPT_VERSIONS,
                        "emerging_business_analyst", "correction-test")
    assert emerging_discovery._research_fingerprint(pack, cfg) != original


def test_research_refresh_gate_reuses_complete_and_bounds_incomplete_retries():
    fp = "dated-primary-facts"
    previous = {"candidate_pack": {"research_refresh": {
        "fingerprint": fp, "status": "COMPLETE", "last_attempt": NOW.isoformat(),
        "attempt_count": 1,
    }}}
    gate = emerging_discovery._research_refresh_gate
    assert gate(previous, fp, NOW + timedelta(days=1)) == "REUSE_COMPLETED"
    assert gate(previous, fp, NOW + timedelta(days=11)) == "PERIODIC_REVALIDATION"
    assert gate(previous, "new-filing", NOW + timedelta(hours=1)) == "MATERIAL_EVIDENCE_CHANGED"
    previous["candidate_pack"]["research_refresh"]["status"] = "INCOMPLETE"
    assert gate(previous, fp, NOW + timedelta(hours=1)) == "DEFER_RETRY_BACKOFF"
    assert gate(previous, fp, NOW + timedelta(hours=13)) == "RETRY_INCOMPLETE"
    previous["candidate_pack"]["research_refresh"]["attempt_count"] = 2
    assert gate(previous, fp, NOW + timedelta(days=1)) == "DEFER_UNCHANGED_INCOMPLETE"
    assert gate(previous, fp, NOW + timedelta(days=1), force=True) == "EXPLICIT_CORRECTION_OVERRIDE"
    previous["candidate_pack"]["research_refresh"]["override_count"] = 1
    assert gate(previous, fp, NOW + timedelta(days=1), force=True) == "DEFER_UNCHANGED_INCOMPLETE"


def test_full_research_defers_identical_incomplete_pack_without_new_decision(monkeypatch):
    conn = _conn()
    _seed_evidence(conn)
    cfg = _cfg()
    monkeypatch.setattr("services.agents.active", lambda cfg, name: False)
    first = emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="full",
        send=False, as_of=NOW,
    )
    assert first["candidates"][0]["candidate_pack"]["research_refresh"]["status"] == "INCOMPLETE"
    before = conn.execute("SELECT COUNT(*) FROM emerging_decision_revisions").fetchone()[0]
    second = emerging_discovery.run(
        cfg, conn, provider=_Provider(), ticker="EMRG", stage="full",
        send=False, as_of=NOW + timedelta(hours=1),
    )
    after = conn.execute("SELECT COUNT(*) FROM emerging_decision_revisions").fetchone()[0]
    assert second["candidates"][0]["research_gate_status"] == "DEFER_RETRY_BACKOFF"
    assert second["stats"]["research_refresh"]["deferred_incomplete"] == 1
    assert before == after
    assert conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == 0
