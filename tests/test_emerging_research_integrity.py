from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from services import db, emerging_discovery
from services import emerging_research_integrity as integrity
from services import opportunity_evidence


NOW = datetime(2026, 9, 18, tzinfo=timezone.utc)


def evidence(metric, value, period, *, unit="currency", span=None, scope="company",
             entity=None, source_timestamp="2026-08-12", metadata=None):
    row = opportunity_evidence.make_evidence(
        ticker="ATRO", issuer_id="CIK:0000008063", metric=metric, scope=scope,
        entity=entity, value=value, unit=unit, period=period,
        source_document="https://www.sec.gov/Archives/atro.htm",
        source_timestamp=source_timestamp, source_type="sec_filing",
        source_span=span or f"{metric}={value}; period={period}",
        confidence="HIGH", extraction_method="test", now=NOW,
        metadata=metadata,
    )
    row.update(source_tier="TIER_1", evidence_kind="FACT",
               provenance_status="VERIFIED")
    return row


def test_atro_growth_uses_yoy_and_never_treats_currency_as_growth():
    rows = [
        evidence("revenue", 204_678_000, "2025-06-28",
                 span="revenue; period 2025-03-30 to 2025-06-28"),
        evidence("revenue", 230_619_000, "2026-04-04",
                 span="revenue; period 2026-01-01 to 2026-04-04"),
        evidence("revenue", 259_957_000, "2026-07-04",
                 span="revenue; period 2026-04-05 to 2026-07-04"),
        evidence("revenue_growth", 27.0, "2026-07-04", unit="percent",
                 span="revenue 259957000 for 2026-07-04 versus 204678000 for 2025-06-28",
                 metadata={"comparison_basis": "YOY"}),
        evidence("revenue_growth", 12_700_000, "2026-07-04", unit="currency",
                 span="revenue recognized from beginning contract liabilities was $12.7 million"),
    ]
    result = integrity.growth_analysis(rows, "revenue")
    assert result["primary"]["comparison_basis"] == "YOY"
    assert round(result["primary"]["growth_pct"], 1) == 27.0
    assert round(result["supplemental_qoq"]["growth_pct"], 1) == 12.7
    assert any(row["growth_pct"] == 12_700_000 for row in result["rejected_growth_claims"])


def test_qoq_alone_does_not_become_primary_inflection():
    rows = [
        evidence("revenue", 100, "2026-03-31",
                 span="revenue; period 2026-01-01 to 2026-03-31"),
        evidence("revenue", 113, "2026-06-30",
                 span="revenue; period 2026-04-01 to 2026-06-30"),
    ]
    result = integrity.growth_analysis(rows, "revenue")
    assert result["primary"] is None
    assert result["supplemental_qoq"]["growth_pct"] == 13.0
    assert result["status"] == "UNVERIFIED"


def test_companyfacts_period_metadata_preserves_comparable_quarters():
    snapshots = [
        {"cik": "1583708", "filed_at": "2025-08-28",
         "period_start": "2025-05-01", "period_end": "2025-07-31",
         "period_kind": "quarter", "revenue": 100.0,
         "metric_sources": {"revenue": {"tag": "RevenueFromContractWithCustomerExcludingAssessedTax",
                                        "start": "2025-05-01", "end": "2025-07-31",
                                        "period_kind": "quarter"}}},
        {"cik": "1583708", "filed_at": "2026-08-28",
         "period_start": "2026-05-01", "period_end": "2026-07-31",
         "period_kind": "quarter", "revenue": 120.0,
         "metric_sources": {"revenue": {"tag": "RevenueFromContractWithCustomerExcludingAssessedTax",
                                        "start": "2026-05-01", "end": "2026-07-31",
                                        "period_kind": "quarter"}}},
    ]
    rows = [
        item for snapshot in snapshots
        for item in opportunity_evidence.companyfacts_evidence("S", snapshot, now=NOW)
    ]
    assert [row["metadata"]["period_start"] for row in rows] == [
        "2025-05-01", "2026-05-01"
    ]
    assert [row["duration_days"] for row in integrity.typed_series(rows, "revenue")] == [92, 92]
    growth = integrity.growth_analysis(rows, "revenue")
    assert growth["status"] == "AVAILABLE"
    assert growth["primary"]["growth_pct"] == 20.0


def test_period_label_without_start_cannot_fake_comparable_growth():
    rows = [
        evidence("revenue", 100, "2025-06-30", metadata={"period_kind": "QUARTER"}),
        evidence("revenue", 120, "2026-06-30", metadata={"period_kind": "QUARTER"}),
    ]
    assert integrity.growth_analysis(rows, "revenue")["status"] == "UNVERIFIED"


def test_acceleration_only_compares_same_basis():
    rows = [
        evidence("revenue_growth", 12.0, "2026-04-04", unit="percent",
                 metadata={"comparison_basis": "YOY", "current_value": 112,
                           "comparison_value": 100, "metric_unit": "currency",
                           "source_field": "Revenue"}),
        evidence("revenue_growth", 27.0, "2026-07-04", unit="percent",
                 metadata={"comparison_basis": "YOY", "current_value": 127,
                           "comparison_value": 100, "metric_unit": "currency",
                           "source_field": "Revenue"}),
        evidence("revenue_growth", 12.7, "2026-07-04", unit="percent",
                 metadata={"comparison_basis": "QOQ", "current_value": 127,
                           "comparison_value": 112.6885, "metric_unit": "currency",
                           "source_field": "Revenue"}),
    ]
    result = integrity.growth_analysis(rows, "revenue")
    assert result["primary"]["growth_pct"] == 27.0
    assert result["prior_same_basis"]["growth_pct"] == 12.0
    assert result["acceleration_pct_points"] == 15.0


def test_every_derived_growth_claim_retains_number_contract():
    rows = [
        evidence("revenue", 100, "2025-06-30",
                 span="revenue; period 2025-04-01 to 2025-06-30"),
        evidence("revenue", 125, "2026-06-30",
                 span="revenue; period 2026-04-01 to 2026-06-30"),
    ]
    primary = integrity.growth_analysis(rows, "revenue")["primary"]
    assert all(primary.get(field) is not None for field in (
        "metric", "current_value", "comparison_value", "comparison_basis",
        "period", "unit", "growth_unit", "source", "comparison_source",
        "source_field", "comparison_source_field",
    ))


def test_explicit_growth_without_comparison_values_is_unverified():
    row = evidence("orders_growth", 42, "2026-06-30", unit="percent",
                   metadata={"comparison_basis": "YOY"})
    result = integrity.growth_analysis([row], "orders_growth")
    assert result["primary"] is None
    assert result["status"] == "UNVERIFIED"
    assert result["rejected_growth_claims"][0]["growth_pct"] == 42


def test_operating_leverage_uses_matching_yoy_periods():
    rows = [
        evidence("revenue", 100, "2025-06-30",
                 span="revenue; period 2025-04-01 to 2025-06-30"),
        evidence("revenue", 125, "2026-06-30",
                 span="revenue; period 2026-04-01 to 2026-06-30"),
        evidence("gross_profit", 30, "2025-06-30",
                 span="gross profit; period 2025-04-01 to 2025-06-30"),
        evidence("gross_profit", 42, "2026-06-30",
                 span="gross profit; period 2026-04-01 to 2026-06-30"),
        evidence("operating_income", 10, "2025-06-30",
                 span="operating income; period 2025-04-01 to 2025-06-30"),
        evidence("operating_income", 18, "2026-06-30",
                 span="operating income; period 2026-04-01 to 2026-06-30"),
    ]
    result = integrity.operating_leverage(rows)
    gross = result["values"]["incremental_gross_margin"]
    operating = result["values"]["incremental_operating_margin"]
    assert gross["value"] == 48.0
    assert operating["value"] == 32.0
    assert gross["comparison_basis"] == "YOY"
    assert gross["period"] == "2026-06-30"
    assert gross["comparison_period"] == "2025-06-30"


def test_expectations_are_unrated_when_minimum_packet_is_missing():
    conn = db.connect(":memory:")
    db.init_db(conn)
    packet = integrity.expectations_packet(conn, "ATRO", [], {"return_20d_pct": 5})
    result = integrity.score_expectations_gap(packet, 85)
    assert result["status"] == "INSUFFICIENT_DATA"
    assert result["rating"] == "UNRATED"
    assert result["score"] is None


def test_evidence_quality_is_claim_specific():
    rows = [evidence("revenue", 260_000_000, "2026-07-04",
                     span="revenue; period 2026-04-05 to 2026-07-04")]
    quality = integrity.evidence_quality(
        rows,
        causal_chain={"links": [{"status": "UNVERIFIED"}] * 8},
        expectations={"coverage_pct": 0},
    )
    assert quality["primary_source_quality"] > quality["causal_thesis_confidence"]
    assert quality["expectations_evidence_quality"] == 0


def test_freshness_is_mechanical_and_price_move_is_separate():
    rows = [evidence("revenue", 260, "2026-07-04", source_timestamp="2026-08-12")]
    result = integrity.freshness(rows, {"return_20d_pct": 50}, now=NOW)
    assert result["age_days"] == 37.0
    assert result["status"] == "FRESH"
    assert result["market_reset_status"] == "WATCH_FOR_RESET"


def test_book_to_bill_requires_basis_and_reports_quarterly_and_ttm_separately():
    rows = [
        evidence("book_to_bill", 1.18, "2026-07-04", unit="ratio",
                 span="Q2 quarterly book-to-bill was 1.18",
                 metadata={"comparison_basis": "QUARTERLY"}),
        evidence("book_to_bill", 1.13, "2026-07-04", unit="ratio",
                 span="TTM book-to-bill was 1.13",
                 metadata={"comparison_basis": "TTM"}),
    ]
    result = integrity.demand_and_backlog(rows)
    assert result["book_to_bill_quarterly"]["value"] == 1.18
    assert result["book_to_bill_ttm"]["value"] == 1.13
    assert result["book_to_bill_unlabeled"] == []


def test_theme_driver_requires_weighted_mix():
    rows = [
        evidence("revenue_share", 75, "2025-12-31", unit="percent",
                 scope="end_market", entity="Commercial Transport"),
        evidence("revenue_share", 15, "2025-12-31", unit="percent",
                 scope="end_market", entity="Military Aircraft"),
    ]
    result = integrity.segment_mix(rows)
    assert result["primary_driver"]["driver"] == "Commercial Transport"
    assert result["secondary_driver"]["driver"] == "Military Aircraft"


def test_capital_structure_never_claims_no_red_flags_without_full_review():
    rows = [evidence("cash", 100, "2026-07-04"), evidence("debt", 200, "2026-07-04"),
            evidence("free_cash_flow", 10, "2026-07-04")]
    result = integrity.capital_structure(rows)
    assert result["liquidity_conclusion"] == "NO_IMMEDIATE_LIQUIDITY_STRESS_DETECTED"
    assert result["full_review_complete"] is False
    assert "NO_FINANCING_RED_FLAGS" not in str(result)


def test_incomplete_dossier_blocks_deep_research_state():
    pack = {
        "deterministic": {
            "anti_shitco": {"hard_block": False}, "freshness": {}, "hard_blockers": [],
            "expectations_gap": {"status": "INSUFFICIENT_DATA", "score": None},
            "evidence_quality": {"score": 90},
            "deep_research_dossier": {
                "promotion_ready": False,
                "required_output_contract": {"missing": ["valuation", "expectations_evidence"]},
            },
        }
    }
    analyst = {
        "decision": "DEEP_RESEARCH", "label": "RESEARCH_NOW",
        "business_discovery_score": 90, "survivability_score": 90,
        "evidence_quality_score": 90, "evidence_ids": ["ev1"],
        "falsification_conditions": ["a", "b", "c"],
        "operating_scenarios": [{"name": name} for name in ("BULL", "BASE", "BEAR")],
        "catalyst_calendar": [{"catalyst": "earnings"}], "open_questions": [],
    }
    result = emerging_discovery._clamp_decision(
        pack, {"business_change": "YES"}, {"themes": [], "fallback": False}, analyst, {}
    )
    assert result["decision"] == "WATCH"
    assert "valuation" in result["open_questions"]


def test_public_company_maturity_is_not_prototype():
    rows = [
        evidence("revenue", 200, "2025-06-30", span="period 2025-04-01 to 2025-06-30"),
        evidence("revenue", 220, "2025-09-30", span="period 2025-07-01 to 2025-09-30"),
        evidence("revenue", 230, "2026-03-31", span="period 2026-01-01 to 2026-03-31"),
        evidence("revenue", 260, "2026-06-30", span="period 2026-04-01 to 2026-06-30"),
    ]
    change = integrity.change_detector(rows)
    maturity = integrity.business_maturity(rows, change)
    assert maturity["label"] in {"SCALING", "ESTABLISHED", "TURNAROUND"}
    assert maturity["label"] != "PROTOTYPE"
