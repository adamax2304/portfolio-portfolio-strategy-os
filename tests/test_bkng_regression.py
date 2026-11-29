from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.config import Config
from services import (corporate_actions, expectation_change, opportunity_capital_safety,
                      opportunity_evidence, opportunity_research, rerating_diagnostics,
                      sec_filings)


NOW = datetime(2026, 10, 1, 15, 0, tzinfo=timezone.utc)


def test_earnings_release_filename_outranks_eight_k_wrapper(monkeypatch):
    filing = sec_filings.SecFiling(
        ticker="CASE", cik="1075531", company="Case Inc", form="8-K",
        accession="0001075531-26-000036", filed_at="2026-08-04",
        index_url="https://www.sec.gov/example-index.htm",
        primary_document="case-20260804.htm",
    )
    monkeypatch.setattr(sec_filings, "filing_directory_items", lambda *args, **kwargs: [
        {"name": "case-20260804.htm", "size": 60000},
        {"name": "q2-26caseearningsrelease.htm", "size": 37000},
    ])
    monkeypatch.setattr(sec_filings, "_get", lambda _session, url, *_args, **_kwargs:
                        SimpleNamespace(text="<html>Verified financial results</html>",
                                        headers={"Content-Type": "text/html"}))
    result = sec_filings.filing_text_document("tests@example.com", filing)
    assert result["url"].endswith("q2-26caseearningsrelease.htm")


def test_official_percentage_guidance_is_source_attributed():
    document = {
        "source": "SEC EDGAR", "source_tier": "official",
        "url": "https://www.sec.gov/Archives/edgar/data/1/results.htm",
        "published_at": "2026-08-04", "text": (
            "Management guidance for the third quarter and full year of 2026 "
            "is as follows: Q3 2026 FY 2026 Room Nights Growth 3% - 5% "
            "Gross Bookings Growth 4% - 6% Revenue Growth (1) 4% - 6% "
            "Adjusted EBITDA Growth 4% - 6%."
        ),
    }
    rows = opportunity_evidence.extract_document_evidence("CASE", document)["evidence"]
    guidance = next(row for row in rows if row.get("metric") == "guidance"
                    and row.get("field_state") == "AVAILABLE")
    assert guidance["value"]["period"] == "Q3_2026"
    assert guidance["value"]["growth_low_pct"] == 4
    assert guidance["value"]["growth_high_pct"] == 6
    assert "Revenue Growth" in guidance["source_span"]
    assert guidance["source_document"] == document["url"]


def test_single_value_quarterly_revenue_guidance_is_extracted():
    document = {
        "source": "SEC EDGAR", "source_tier": "official",
        "url": "https://www.sec.gov/Archives/edgar/data/1/ex991.htm",
        "published_at": "2026-09-02", "text": (
            "Fourth quarter fiscal year 2026 revenue guidance of approximately "
            "$34.8 billion. Fourth quarter fiscal year 2026 Non-GAAP operating "
            "income guidance of approximately 66 percent of projected revenue."
        ),
    }
    rows = opportunity_evidence.extract_document_evidence("AVGO", document)["evidence"]
    guidance = next(row for row in rows if row.get("metric") == "guidance"
                    and row.get("field_state") == "AVAILABLE")
    assert guidance["value"]["period"] == "FOURTH_QUARTER_FISCAL_YEAR_2026"
    assert guidance["value"]["revenue_value"] == 34_800_000_000
    assert guidance["value"]["non_gaap_operating_income_margin_pct"] == 66


def test_company_split_legal_date_is_distinct_from_market_adjustment_date():
    document = {
        "source": "SEC EDGAR", "source_tier": "official",
        "url": "https://www.sec.gov/Archives/edgar/data/1/results.htm",
        "published_at": "2026-08-04",
        "text": "On April 2, 2026, the Company effected the 25-for-1 stock split "
                "of its common stock. All share and per share information has "
                "been retroactively adjusted to reflect the stock split.",
    }
    rows = opportunity_evidence.extract_document_evidence("CASE", document)["evidence"]
    split = next(row for row in rows if row.get("metric") == "stock_split")
    assert split["value"] == {"legal_effective_date": "2026-04-02", "factor": 25.0}
    assert split["source_document"] == document["url"]


def test_reported_earnings_growth_requires_current_fiscal_quarter():
    document = {
        "source": "SEC EDGAR", "source_tier": "official",
        "url": "https://www.sec.gov/Archives/edgar/data/1/results.htm",
        "published_at": "2026-08-04",
        "text": "Q2 2026 (#) (Δ Y/Y) Room Nights 325M 5% "
                "Gross Bookings $51.0B 9% Revenue $7.4B 8% "
                "Adjusted EPS $2.54 15% Adjusted EBITDA $2.6B 9% "
                "Free Cash Flow $3.6B 16%",
    }
    evidence = opportunity_evidence.extract_document_evidence("CASE", document)["evidence"]
    growth = {row["metric"]: row for row in evidence if row["metric"] in {
        "adjusted_eps_growth", "adjusted_ebitda_growth", "free_cash_flow_growth",
    }}
    assert {key: row["value"] for key, row in growth.items()} == {
        "adjusted_eps_growth": 15.0,
        "adjusted_ebitda_growth": 9.0,
        "free_cash_flow_growth": 16.0,
    }
    assert all(row["metadata"]["fiscal_period"] == "Q2_2026" for row in growth.values())
    bundle = {"business_change_summary": {"revenue_growth_trend": {
        "latest_period": "2025-06-30", "latest_growth": 16,
        "previous_comparable_growth": 7, "state": "ACCELERATING",
    }}, "evidence_registry": evidence}
    assert not rerating_diagnostics.why_now(bundle)["positive_evidence"]


def test_split_normalizes_historical_eps_and_targets_not_revenue():
    events = [{"effective_date": "2026-04-06", "factor": 25}]
    prior = corporate_actions.normalize_per_share_snapshot({
        "captured_at": "2026-03-31", "fy1": {"eps": 250, "revenue": 30_000},
        "fy2": {"eps": 300}, "target_consensus": 5_000,
    }, events)
    assert prior["fy1"]["eps"] == 10
    assert prior["fy1"]["revenue"] == 30_000
    assert prior["fy2"]["eps"] == 12
    assert prior["target_consensus"] == 200
    assert corporate_actions.normalize_per_share_snapshot(prior, events) == prior
    revision = expectation_change.estimate_revision(
        {"fy1": {"eps": 10.5}}, {30: prior},
    )
    assert revision["periods"]["30"]["eps_pct"] == pytest.approx(5)
    assert expectation_change.estimate_revision(
        {"fy1": {"eps": 10}}, {30: {"fy1": {"eps": 250}}},
    )["periods"]["30"]["eps_pct"] is None


def test_recent_download_without_market_provenance_cannot_be_actionable():
    price = {"price": 160, "source": "alpaca_daily",
             "source_checked_at": NOW.isoformat(), "market_as_of": None,
             "market_session": "regular_daily",
             "price_adjustment": "split_and_dividend_adjusted"}
    check = opportunity_capital_safety.validate_price(
        Config(load_env=False), price, as_of=NOW,
    )
    assert not check["valid"]
    assert "market_as_of" in check["missing"]
    timing = opportunity_research._timing_view(
        {"raw_entry_timing": 85, "timing_confidence": "HIGH"},
        {"status": "EVENT_CHECKED", "event_policy": {}}, price_verified=check["valid"],
    )
    assert timing["decision"] == "TIMING_UNVERIFIED"
    assert timing["confidence"] == "LOW"
    assert timing["is_actionable"] is False


def test_daily_bar_date_alone_is_not_an_actionable_price_timestamp():
    price = {"price": 160, "source": "alpaca_daily", "feed": "iex",
             "source_checked_at": NOW.isoformat(), "market_as_of": "2026-10-01",
             "market_session": "regular_daily",
             "price_adjustment": "split_and_dividend_adjusted"}
    check = opportunity_capital_safety.validate_price(
        Config(load_env=False), price, as_of=NOW,
    )
    assert not check["valid"]
    assert "precise_price_timestamp" in check["missing"]


def test_material_drawdown_does_not_validate_multiple_compression_by_itself():
    bundle = {
        "price_response": {"drawdown_pct": -26.4},
        "business_change_summary": {"revenue_growth_trend": {
            "state": "DECELERATING", "latest_period": "2026-06-30",
            "latest_growth": 8.1, "previous_comparable_growth": 16.0,
            "observations": [],
        }},
        "expectation_change_summary": {"expectation_momentum": -0.03,
                                       "estimate_revisions": {}},
        "valuation_context": {"metrics": {"forward_pe": 13.0}},
        "evidence_registry": [],
    }
    bundle["forward_fundamentals"] = rerating_diagnostics.forward_context(bundle)
    bundle["rerating_diagnostics"] = rerating_diagnostics.assess(bundle)
    assert bundle["rerating_diagnostics"]["derating_cause"] == "UNDETERMINED"
    assert bundle["rerating_diagnostics"]["temporary_or_structural"] == "UNDETERMINED"
    assert rerating_diagnostics.validated_thesis(bundle) == "RERATING_HYPOTHESIS_UNVALIDATED"
    assert any("slowed" in line for line in rerating_diagnostics.why_now(bundle)["negative"])


def test_earnings_date_status_preserves_official_versus_estimated():
    for source, expected in (
        ("yfinance_calendar", "EARNINGS_DATE_ESTIMATED"),
        ("company_ir", "EARNINGS_DATE_OFFICIAL"),
    ):
        result = opportunity_research.event_context_from_calendar({
            "calendar_status": "AVAILABLE", "events": [{
                "event_type": "earnings", "event_date": "2026-10-28",
                "days": 27, "trading_days": 19, "source": source,
            }],
        })
        assert result["earnings_status"] == expected
    unannounced = opportunity_research.event_context_from_calendar({
        "calendar_status": "AVAILABLE", "events": [], "official_ir_checked": True,
    })
    assert unannounced["earnings_status"] == "EARNINGS_DATE_NOT_YET_ANNOUNCED"
