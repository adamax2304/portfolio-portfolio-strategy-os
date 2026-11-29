"""Primary-disclosure golden values, with compact SEC-style fact fixtures."""
from __future__ import annotations

from datetime import datetime, timezone

from services import emerging_research_integrity as integrity
from services import opportunity_evidence, sec_companyfacts


def fact(value, start, end, filed="2026-08-28", form="10-Q"):
    return {"val": value, "start": start, "end": end, "filed": filed,
            "form": form, "fy": 2026, "fp": "Q2", "accn": filed + "-001"}


def payload(revenue, revenue_start, end, items):
    facts = {"RevenueFromContractWithCustomerExcludingAssessedTax": {
        "units": {"USD": [fact(revenue, revenue_start, end)]}}}
    for tag, rows in items.items():
        facts[tag] = {"units": {"USD": rows}}
    return {"entityName": "Test Issuer", "facts": {"us-gaap": facts}}


def parse(ticker, item):
    return sec_companyfacts.parse_company_facts(
        ticker, "1234", item, accepted_forms=("10-Q", "10-K"))


def test_s_q2_fy27_fcf_includes_capitalized_software():
    # SentinelOne Q2 FY27 release, Aug 27 2026, selected cash flow table.
    item = payload(291_981_000, "2026-05-01", "2026-07-31", {
        "NetCashProvidedByUsedInOperatingActivities": [
            fact(38_493_000, "2026-02-01", "2026-04-30", "2026-05-28"),
            fact(31_948_000, "2026-02-01", "2026-07-31")],
        "PaymentsToAcquirePropertyPlantAndEquipment": [
            fact(424_000, "2026-02-01", "2026-04-30", "2026-05-28"),
            fact(494_000, "2026-02-01", "2026-07-31")],
        "PaymentsToDevelopSoftware": [
            fact(7_354_000, "2026-02-01", "2026-04-30", "2026-05-28"),
            fact(13_975_000, "2026-02-01", "2026-07-31")],
    })
    result = parse("S", item)
    assert result["operating_cash_flow"] == -6_545_000
    assert result["capex"] == 6_691_000
    assert result["free_cash_flow"] == -13_236_000
    assert result["payload"]["metric_sources"]["capex"]["transformation"] == \
        "SUM_ABSOLUTE_CAPITAL_SPENDING"
    assert len(result["payload"]["metric_sources"]["capex"]["input_facts"]) == 4


def test_diod_q2_fcf_and_debt_bridge_do_not_double_count_current_portion():
    # DIOD Q2 release/10-Q, Aug 2026: 68.5m OCF, 34.8m FCF, ~40m debt.
    item = payload(445_529_000, "2026-04-01", "2026-06-30", {
        "NetCashProvidedByUsedInOperatingActivities": [
            fact(64_313_000, "2026-01-01", "2026-03-31", "2026-05-07"),
            fact(132_788_000, "2026-01-01", "2026-06-30")],
        "PaymentsToAcquirePropertyPlantAndEquipment": [
            fact(31_874_000, "2026-01-01", "2026-03-31", "2026-05-07"),
            fact(65_503_000, "2026-01-01", "2026-06-30")],
        "LongTermDebt": [fact(21_909_000, None, "2026-06-30")],
        "LongTermDebtCurrent": [fact(1_611_000, None, "2026-06-30")],
        "LinesOfCreditCurrent": [fact(18_560_000, None, "2026-06-30")],
    })
    result = parse("DIOD", item)
    assert result["operating_cash_flow"] == 68_475_000
    assert result["capex"] == 33_629_000
    assert result["free_cash_flow"] == 34_846_000
    assert result["debt"] == 40_469_000
    assert result["payload"]["debt_reconciliation"]["status"] == "VERIFIED"
    assert result["payload"]["debt_reconciliation"]["basis"] == \
        "LONG_TERM_TOTAL_PLUS_SEPARATE_CREDIT"


def test_diod_company_guidance_is_forecast_not_actual_revenue():
    rows = opportunity_evidence.extract_document_evidence("DIOD", {
        "source": "SEC 8-K", "url": "https://www.sec.gov/Archives/edgar/data/29002/diod-ex99_1.htm",
        "published_at": "2026-08-05", "period_end": "2026-06-30",
        "text": ("For the third quarter of 2026, we expect revenue to increase to "
                 "approximately $510 million, plus or minus 3 percent."),
    })["evidence"]
    guidance = next(row for row in rows if row["metric"] == "guidance")
    assert guidance["value"]["revenue_value"] == 510_000_000
    assert guidance["metadata"]["forecast_not_actual"] is True
    assert not any(row["metric"] == "revenue" and row["field_state"] == "AVAILABLE"
                   for row in rows)


def test_diod_post_q2_financing_and_acquisition_invalidate_q2_enterprise_value():
    documents = [
        ("2026-08-18", "diod-20260812.htm",
         "On August 18, 2026, the Company completed its previously announced "
         "private offering of $375 million aggregate principal amount of 0.00% "
         "Convertible Senior Notes due 2031."),
        ("2026-08-27", "diod-ex99_1.htm",
         "Diodes announced the successful completion of its acquisition of "
         "ElevATE Semiconductor, Inc., in an all-cash transaction for $250 million."),
    ]
    events = []
    for published, filename, content in documents:
        root = "https://www.sec.gov/Archives/edgar/data/29002/000119312526355410/"
        events.extend(opportunity_evidence.extract_post_period_capital_events(
            "DIOD", {"source_url": root + filename,
                     "publication_timestamp": published,
                     "metadata": {"form": "8-K", "index_url": root + "index.htm"},
                     "content_text": content}, balance_sheet_end="2026-06-30",
        ))
    assert {row["value"]["event_type"]: row["value"]["reported_amount_usd"]
            for row in events} == {
                "CONVERTIBLE_NOTES_ISSUED": 375_000_000,
                "ACQUISITION_COMPLETED": 250_000_000,
            }
    assert opportunity_evidence.extract_post_period_capital_events(
        "DIOD", {"source_url": root + filename,
                 "publication_timestamp": "2026-06-30",
                 "metadata": {"form": "8-K", "index_url": root + "index.htm"},
                 "content_text": content}, balance_sheet_end="2026-06-30",
    ) == []
    rows = events + [
        {"metric": "revenue", "value": 445_529_000, "scope": "company",
         "unit": "currency", "period": "2026-09-30", "field_state": "AVAILABLE",
         "metadata": {"period_start": "2026-07-01", "period_end": "2026-09-30"}},
        *({"metric": metric, "value": value, "scope": "company", "unit": "currency",
           "period": "2026-06-30", "field_state": "AVAILABLE",
           "metadata": {"reconciliation_status": "VERIFIED"}}
          for metric, value in (("cash", 430_447_000), ("debt", 40_469_000))),
    ]
    result = integrity.valuation(rows, {"market_cap": 4_372_000_000,
                                        "enterprise_value": 3_982_000_000})
    assert result["values"]["enterprise_value"] is None
    assert result["capital_structure_current_status"] == \
        "POST_PERIOD_EVENT_UNRECONCILED"


def test_bwxt_stale_structured_facts_do_not_claim_to_contain_q2():
    old = payload(860_217_000, "2026-01-01", "2026-03-31", {})
    old["facts"]["us-gaap"]["RevenueFromContractWithCustomerExcludingAssessedTax"][
        "units"]["USD"][0]["filed"] = "2026-05-04"
    snapshot = parse("BWXT", old)
    assert snapshot["period_end"] == "2026-03-31"
    released = opportunity_evidence.extract_document_evidence("BWXT", {
        "source": "Official Company IR", "source_tier": "official",
        "url": "https://investors.bwxt.com/2Q2026-release",
        "published_at": "2026-08-03", "period_end": "2026-06-30",
        "period_start": "2026-04-01", "period_kind": "quarter",
        "metrics": {"group_revenue": 901_600_000,
                    "group_revenue_value_source_span": "Q2 2026 revenue $901.6 million"},
    }, now=datetime(2026, 10, 11, tzinfo=timezone.utc))
    assert any(row["metric"] == "revenue" and row["value"] == 901_600_000
               and row["period"] == "2026-06-30" for row in released["evidence"])


def test_pipr_10q_financial_institution_funding_is_not_industrial_net_debt():
    document = {
        "source_url": "https://www.sec.gov/Archives/edgar/data/1230245/000123024526000032/pipr-20260630.htm",
        "content_text": (
            "FORM 10-Q Quarterly period ended June 30, 2026 "
            "Consolidated Statements of Financial Condition (Amounts in thousands) "
            "Cash and cash equivalents $304,231 Short-term financing $15,000 "
            "Total assets $2,326,856 Total liabilities $759,432 "
            "Total shareholders' equity $1,567,424 Shares outstanding: 67,549,449 "
            "Pershing Clearing Arrangement All of our securities inventories. "
            "At June 30, 2026, we had $1.8 million of financing outstanding under this arrangement. "
            "Clearing Arrangement with Bank Financing Convertible securities. "
            "At June 30, 2026, we had $67.9 million of financing outstanding under this arrangement. "
        ),
    }
    rows = opportunity_evidence.extract_sec_filing_research_evidence(
        "PIPR", document, filed_at="2026-08-05T23:59:59+00:00",
        filing_index_url=("https://www.sec.gov/Archives/edgar/data/1230245/"
                          "000123024526000032/0001230245-26-000032-index.htm"),
        issuer_id="CIK:0001230245",
        now=datetime(2026, 10, 13, tzinfo=timezone.utc),
    )
    values = {row["metric"]: row["value"] for row in rows}
    assert values["cash"] == 304_231_000
    assert values["debt"] == 15_000_000
    assert values["equity"] == 1_567_424_000
    assert values["pershing_clearing_funding"] == 1_800_000
    assert values["cibc_convertible_funding"] == 67_900_000
    assert "broker_dealer_funding" not in values
    assert all(row["metadata"]["period_end"] == "2026-06-30" for row in rows)
    profile = integrity.financial_institution_profile(rows, {
        "primary_theme": "capital_markets"})
    capital = integrity.capital_structure(
        rows, business_model_name="FINANCIAL_INSTITUTION")
    assert profile["values"]["equity"]["value"] == 1_567_424_000
    assert capital["net_debt"] is None
    assert capital["net_debt_status"] == \
        "NOT_APPLICABLE_TO_BROKER_DEALER_FUNDING_MODEL"


def test_bwxt_10q_routes_backlog_quality_and_segment_mix():
    document = {
        "source_url": "https://www.sec.gov/Archives/edgar/data/1486957/000148695726000042/bwxt_63026x10qdocument.htm",
        "content_text": (
            "FORM 10-Q Quarterly period ended June 30, 2026 "
            "June 30,2026 December 31,2025 (In approximate millions) "
            "Government Operations$6,798 $5,541 Commercial Operations1,600 1,720 "
            "Total Backlog$8,398 $7,261 "
            "As of June 30, 2026, our ending backlog was $8,398.1 million, which included "
            "$2,256.4 million of unfunded backlog related to U.S. Government contracts. "
            "We expect to recognize approximately 55% of the revenue associated with our backlog "
            "by the end of 2027, with the remainder to be recognized thereafter. "
            "Backlog may not be indicative of future operating results and projects in our backlog "
            "may be cancelled, modified or otherwise altered by customers."
        ),
    }
    rows = opportunity_evidence.extract_sec_filing_research_evidence(
        "BWXT", document, filed_at="2026-08-03T23:59:59+00:00",
        filing_index_url=("https://www.sec.gov/Archives/edgar/data/1486957/"
                          "000148695726000042/0001486957-26-000042-index.htm"),
        issuer_id="CIK:0001486957",
        now=datetime(2026, 10, 13, tzinfo=timezone.utc),
    )
    values = {row["metric"]: row["value"] for row in rows}
    assert values["backlog_current"] == 8_398_100_000
    assert values["backlog_unfunded"] == 2_256_400_000
    assert values["backlog_delivery_schedule"] == {
        "revenue_pct": 55.0, "expected_by": "2027-12-31"}
    total_row = next(row for row in rows if row["metric"] == "backlog_current")
    assert total_row["metadata"]["funded_remainder_not_inferred"] is True
    mix = {row["entity"]: row["value"] for row in rows
           if row["metric"] == "backlog_segment_mix"}
    assert mix["Government Operations"]["amount_usd"] == 6_798_000_000
    assert mix["Government Operations"]["prior_amount_usd"] == 5_541_000_000
    assert mix["Commercial Operations"]["amount_usd"] == 1_600_000_000
    assert mix["Commercial Operations"]["prior_amount_usd"] == 1_720_000_000
    assert any(row["metric"] == "backlog_cancellation_rights" for row in rows)


def test_bwxt_dated_release_tables_reconcile_standalone_q2_and_balance_sheet():
    # SEC 8-K Exhibit 99.1, Aug 3 2026: the YTD CFO row is deliberately later.
    document = {
        "url": "https://www.sec.gov/Archives/edgar/data/1486957/000148695726000041/bwxt_63026xerexhibit991.htm",
        "published_at": "2026-08-03", "period_start": "2026-04-01",
        "period_end": "2026-06-30",
        "text": ("RECONCILIATION OF CONSOLIDATED FREE CASH FLOW(In millions)"
                 "Three Months Ended June 30, 2026"
                 "Net Cash Provided By Operating Activities$156.4 "
                 "Purchases of Property, Plant and Equipment(41.4)"
                 "Free Cash Flow$115.0 "
                 "CONDENSED CONSOLIDATED BALANCE SHEETSASSETSJune 30,2026"
                 "December 31,2025(Unaudited)(In thousands)"
                 "Cash and cash equivalents$608,203 $499,779 "
                 "LIABILITIES AND STOCKHOLDERS' EQUITY"
                 "Current Liabilities:Accounts payable212,881 "
                 "Long-Term Debt2,019,897 2,015,983 "
                 "NET CASH PROVIDED BY OPERATING ACTIVITIES249,003 209,693"),
    }
    rows = opportunity_evidence.extract_quarterly_financial_tables("BWXT", document)
    values = {row["metric"]: row["value"] for row in rows}
    assert values == {"operating_cash_flow": 156_400_000,
                      "capital_expenditures": 41_400_000,
                      "free_cash_flow": 115_000_000,
                      "cash": 608_203_000, "debt": 2_019_897_000}
    assert all(row["metadata"]["reconciliation_status"] == "VERIFIED" for row in rows)
    assert opportunity_evidence.extract_quarterly_financial_tables(
        "BWXT", {**document, "period_end": "2026-09-30"}) == []


def test_txg_patent_settlement_bridge_changes_growth_interpretation():
    released = opportunity_evidence.extract_document_evidence("TXG", {
        "source": "SEC 8-K", "source_tier": "official",
        "url": "https://www.sec.gov/Archives/edgar/data/1770787/000162828026054273/txg-20260806xexx991.htm",
        "published_at": "2026-08-06", "period_end": "2026-06-30",
        "text": ("Revenue was $151.0 million for the second quarter of 2026, as compared to "
                 "$172.9 million for the corresponding period of 2025. Excluding "
                 "$1.6 million and $27.3 million of non-recurring revenue related to "
                 "patent litigation settlements in the second quarter of 2026 and 2025, "
                 "respectively, revenue increased 3%."),
    }, now=datetime(2026, 10, 11, tzinfo=timezone.utc))
    bridge = next(row for row in released["evidence"]
                  if row["metric"] == "normalized_revenue_growth")
    assert bridge["metadata"]["normalized_current_usd"] == 149_400_000
    assert bridge["metadata"]["normalized_prior_usd"] == 145_600_000
    assert bridge["value"] == 2.61
    assert (151.0 / 172.9 - 1) * 100 < -12


def test_krmn_unresolved_debt_is_not_false_zero_or_current_only():
    item = payload(182_063_000, "2026-04-01", "2026-06-30", {
        "LongTermDebtCurrent": [fact(5_610_000, None, "2026-06-30")],
        "DebtInstrumentCarryingAmount": [fact(768_478_000, None, "2026-06-30")],
    })
    result = parse("KRMN", item)
    assert result["debt"] is None
    assert result["payload"]["debt_reconciliation"]["status"] == "UNRESOLVED"
    assert any(row["value"] == 768_478_000 for row in
               result["payload"]["debt_reconciliation"]["observed_unreconciled"])


def test_krmn_filed_debt_note_reconciles_gross_and_carrying_amount():
    document = {
        "source_url": "https://www.sec.gov/Archives/edgar/data/2040127/000204012726000024/krmn-20260630.htm",
        "publication_timestamp": "2026-08-11T00:00:00+00:00",
        "metadata": {
            "form": "10-Q",
            "index_url": "https://www.sec.gov/Archives/edgar/data/2040127/000204012726000024/0002040127-26-000024-index.htm",
        },
        "content_text": (
            "7. Debt The Company&#8217;s notes payable consisted of the following "
            "as of June 30, 2026 and December 31, 2025: "
            "June 30, 2026 (in thousands) "
            "Term note $ 763,962 $ 502,800 Other notes payable 4,516 3,967 "
            "Total notes payable 768,478 506,767 Issuance costs ( 11,541 ) "
            "Subtotal 756,937 Less: current portion of notes payable ( 5,610 ) "
            "Long-term notes payable 751,327 495,312"
        ),
    }
    rows = opportunity_evidence.extract_filed_notes_payable(
        "KRMN", document, period_end="2026-06-30",
    )
    assert len(rows) == 1
    assert rows[0]["value"] == 768_478_000
    assert rows[0]["metadata"]["input_facts_thousands"]["current"] == 5610
    assert rows[0]["metadata"]["leases_excluded"] is True
    assert opportunity_evidence.extract_filed_notes_payable(
        "KRMN", {**document, "publication_timestamp": "2026-06-30"},
        period_end="2026-06-30",
    ) == []
    bad = {**document, "content_text": document["content_text"].replace(
        "Long-term notes payable 751,327", "Long-term notes payable 751,328")}
    assert opportunity_evidence.extract_filed_notes_payable(
        "KRMN", bad, period_end="2026-06-30",
    ) == []


def test_financing_need_does_not_count_capex_twice_when_fcf_is_known():
    from services import emerging_discovery

    evidence = [
        {"metric": metric, "scope": "company", "value": value, "unit": "currency",
         "period": "2026-06-30", "field_state": "AVAILABLE",
         "metadata": {"period_start": "2026-04-01", "period_end": "2026-06-30",
                      "period_kind": "quarter"}}
        for metric, value in (
            ("revenue", 100_000_000), ("cash", 50_000_000),
            ("free_cash_flow", -10_000_000),
            ("capital_expenditures", 15_000_000),
        )
    ]
    result = emerging_discovery.financing_and_dilution(evidence)
    assert result["annualized_free_cash_flow"] == -40_000_000
    assert result["funding_gap_to_next_major_milestone"] == 0
    assert result["cash_runway_months"] == 15.0
    assert result["funding_gap_before_milestone"] is False


def test_ceco_reported_cash_generation_is_not_adjusted_fcf():
    item = payload(284_961_000, "2026-04-01", "2026-06-30", {
        "NetCashProvidedByUsedInOperatingActivities": [
            fact(-13_100_000, "2026-01-01", "2026-03-31", "2026-04-30"),
            fact(-32_426_000, "2026-01-01", "2026-06-30")],
        "PaymentsToAcquirePropertyPlantAndEquipment": [
            fact(2_589_000, "2026-01-01", "2026-03-31", "2026-04-30"),
            fact(7_486_000, "2026-01-01", "2026-06-30")],
        "LongTermDebt": [fact(727_706_000, None, "2026-06-30")],
    })
    result = parse("CECO", item)
    assert result["free_cash_flow"] == -24_223_000
    evidence = opportunity_evidence.extract_document_evidence("CECO", {
        "source": "Official Company IR", "source_tier": "official",
        "url": "https://investors.cecoenviro.com/news-releases/news-release-details/ceco-environmental-reports-second-quarter-2026-results",
        "published_at": "2026-08-05", "period_end": "2026-06-30",
        "text": "Adjusted free cash flow was $12.0 million.",
    })["evidence"]
    assert any(row["metric"] == "adjusted_free_cash_flow" for row in evidence)
    assert not any(row["metric"] == "free_cash_flow" and
                   row["field_state"] == "AVAILABLE" for row in evidence)


def test_amount_units_are_normalized_before_growth_comparison():
    rows = [{"metric": "revenue", "value": 100, "unit": "million",
             "period": "2025-06-30", "field_state": "AVAILABLE",
             "metadata": {"period_start": "2025-04-01", "period_end": "2025-06-30"}},
            {"metric": "revenue", "value": 110_000_000, "unit": "currency",
             "period": "2026-06-30", "field_state": "AVAILABLE",
             "metadata": {"period_start": "2026-04-01", "period_end": "2026-06-30"}}]
    series = integrity.typed_series(rows, "revenue")
    assert [row["value"] for row in series] == [100_000_000, 110_000_000]
    assert integrity.growth_analysis(rows, "revenue")["primary"]["growth_pct"] == 10


def test_missing_current_debt_component_and_period_conflict_stay_unresolved():
    item = payload(200_000_000, "2026-04-01", "2026-06-30", {
        "LongTermDebtNoncurrent": [fact(100_000_000, None, "2026-06-30")],
        "NetCashProvidedByUsedInOperatingActivities": [
            fact(30_000_000, "2026-01-01", "2026-06-30")],
        "PaymentsToAcquirePropertyPlantAndEquipment": [
            fact(10_000_000, "2026-01-01", "2026-06-30")],
    })
    result = parse("EXM", item)
    assert result["debt"] is None
    assert result["free_cash_flow"] is None
    assert result["payload"]["reconciliation_status"]["operating_cash_flow"] == \
        "PERIOD_MISMATCH"


def test_negative_capex_sign_is_normalized_without_changing_fcf_direction():
    item = payload(200_000_000, "2026-04-01", "2026-06-30", {
        "NetCashProvidedByUsedInOperatingActivities": [
            fact(8_000_000, "2026-04-01", "2026-06-30")],
        "PaymentsToAcquirePropertyPlantAndEquipment": [
            fact(-10_000_000, "2026-04-01", "2026-06-30")],
    })
    result = parse("EXM", item)
    assert result["capex"] == 10_000_000
    assert result["free_cash_flow"] == -2_000_000


def test_ebd_valuation_discards_quarterly_fcf_yield_and_stale_derived_ev():
    rows = [
        {"metric": "revenue", "value": 200_000_000, "unit": "currency",
         "scope": "company", "period": "2026-06-30", "field_state": "AVAILABLE",
         "metadata": {"period_start": "2026-04-01", "period_end": "2026-06-30"}},
        {"metric": "enterprise_value", "value": 101, "scope": "company",
         "field_state": "AVAILABLE", "source_document": "derived:market_cap+net_debt"},
        {"metric": "fcf_yield", "value": 0.8, "scope": "company",
         "field_state": "AVAILABLE", "source_document": "derived:free_cash_flow+market_cap"},
    ]
    result = integrity.valuation(rows, {"market_cap": 1_000_000_000})
    assert result["values"]["enterprise_value"] is None
    assert result["values"]["fcf_yield"] is None
    for metric, value in (("cash", 100_000_000), ("debt", 200_000_000)):
        rows.append({"metric": metric, "value": value, "scope": "company",
                     "unit": "currency", "period": "2026-06-30",
                     "field_state": "AVAILABLE", "evidence_id": metric,
                     "metadata": {"reconciliation_status": "VERIFIED"}})
    result = integrity.valuation(rows, {"market_cap": 1_000_000_000})
    assert result["values"]["enterprise_value"]["value"] == 1_100_000_000
    assert result["values"]["fcf_yield"] is None
