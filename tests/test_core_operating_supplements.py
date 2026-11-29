from datetime import datetime, timezone

import pytest

from services.core_financial_reconciliation import parse_operating_supplement, reconcile_gev_borrowings
from services.core_intelligence import financial_fact_check


def test_eqix_guidance_is_not_quarterly_affo_times_four():
    html = '''<html>EQUINIX 2026<table>
    <tr><th>Prior FY 2026 Guidance</th><th>Revised FY 2026 Guidance</th><th>Q3 2026 Guidance</th></tr>
    <tr><td>AFFO per Share (Diluted)</td><td>$42.31 - 43.11</td><td>$42.69 - 43.29</td></tr>
    <tr><td>Recurring Capital Expenditures</td><td>$280 - 300</td><td>$290 - 310</td><td>$70 - 90</td></tr>
    <tr><td>Non-recurring Capital Expenditures</td><td>$4,710 - 5,690</td></tr>
    <tr><td>Expected Cash Dividends</td><td>2039</td></tr></table></html>'''
    result = parse_operating_supplement("EQIX", html)
    facts = {r["metric"]: r for r in result["facts"]}
    assert facts["affo_per_share_guidance"]["value"] == pytest.approx(42.99)
    assert facts["recurring_capex_management_guidance"]["value"] == 300_000_000
    assert "NOT_TOTAL_GROWTH_CAPEX" in facts["recurring_capex_management_guidance"]["definition"]
    assert "non-GAAP" in result["cash_flow_warning"]


def test_kkr_parent_and_insurance_scopes_are_not_mixed():
    text = '''KKR 2026 ANI was $5.0 billion in the LTM ($5.55/adj. share)
    FRE was $4.2 billion in the LTM ($4.68/adj. share)
    Cash and Short-term Investments(3) $5,314 Outstanding Debt (at par)(1) 9,299
    Does not include Global Atlantic or other debt'''
    result = parse_operating_supplement("KKR", text)
    bridge = result["corporate_financing_bridge"]
    assert bridge["debt_at_par_usd"] == 9_299_000_000
    assert bridge["liquidity_usd"] == 5_314_000_000
    assert bridge["strict_consolidated_ev_available"] is False
    assert "debt_reconciliation" not in result
    rows = [{"evidence_id": "cash", "metric": "corporate_cash_and_short_term_investments", "field_state": "AVAILABLE", "source_tier": "TIER_1"},
            {"evidence_id": "debt", "metric": "corporate_debt_guaranteed", "field_state": "AVAILABLE", "source_tier": "TIER_1"}]
    output = {"ticker": "KKR", "financial_status": "VERIFIED", "financial_evidence_ids": ["cash", "debt"]}
    issues, _ = financial_fact_check(output, rows, {"primary_reconciliation": result})
    assert not issues
    issues, _ = financial_fact_check(output, rows[:1], {"primary_reconciliation": result})
    assert issues


def test_gev_carrying_borrowings_are_reconciled_without_double_counting_leases():
    document = '''<?xml version="1.0" encoding="UTF-8"?><html>GE Vernova 2026
    <table><tr><td>4.250% Senior Notes</td><td>650</td></tr>
    <tr><td>4.875% Senior Notes</td><td>950</td></tr>
    <tr><td>5.500% Senior Notes</td><td>1000</td></tr>
    <tr><td>Unamortized discount</td><td>(46)</td></tr>
    <tr><td>Finance leases</td><td>295</td></tr>
    <tr><td>Total</td><td>2849</td></tr></table>
    Finance lease liabilities were $295 million and $162 million as of June 30, 2026.
    There were no borrowings outstanding on these facilities.</html>'''
    result = reconcile_gev_borrowings(document, {"url": "PRIMARY", "period_end": "2026-06-30"})
    assert result["debt_reconciliation"]["total_debt"] == 2_554_000_000
    assert result["debt_reconciliation"]["undrawn_credit_is_not_cash"]
    assert "normalized recurring earnings still required" in result["earnings_normalization_warning"]["reason"]


def test_empty_ticker_specific_contract_does_not_invalidate_other_cards():
    from services import core_intelligence as ci
    base = {"primary_reconciliation": {"facts": []}}
    absent = ci.material_fingerprint(base)
    assert ci.material_fingerprint({"primary_reconciliation": {"facts": [], "valuation_source_contract": None}}) == absent
    assert ci.material_fingerprint({"primary_reconciliation": {"facts": [], "valuation_source_contract": "KKR-specific"}}) != absent


def test_q3_eqix_guidance_cells_do_not_merge_with_percentages():
    from services.core_financial_reconciliation import CURRENT_OPERATING_SUPPLEMENTS, merge_operating_supplement
    document = '''<html>EQUINIX third quarter 2026
    <table><tr><th>Prior FY 2026 Guidance</th><th>Revised FY 2026 Guidance</th></tr>
    <tr><td>AFFO per Share (Diluted)</td><td>$42.69 - 43.29</td><td>$43.71 - 44.11</td><td>11 - 12%</td></tr>
    <tr><td>Recurring Capital Expenditures</td><td>$280 - 300</td><td>$290 - 310</td><td>$70 - 90</td></tr></table>
    <table><tr><th>Three Months Ended September 30, 2026</th></tr>
    <tr><td>Diluted AFFO per share</td><td>11.64</td></tr>
    <tr><td>Recurring capital expenditures</td><td>(68)</td></tr></table></html>'''
    now = datetime(2026, 11, 26, tzinfo=timezone.utc)
    supplement = parse_operating_supplement("EQIX", document, now=now, spec=CURRENT_OPERATING_SUPPLEMENTS["EQIX"])
    facts = {row["metric"]: row for row in supplement["facts"]}
    assert facts["affo_per_share_guidance"]["guidance_range"] == {"low": 43.71, "high": 44.11}
    assert facts["affo_per_share_guidance"]["period_end"] == "2026-12-31"
    assert facts["affo_per_share_guidance"]["period_kind"] == "GUIDANCE"
    assert facts["quarter_affo_per_share"]["value"] == pytest.approx(11.64)
    assert facts["quarter_affo_per_share"]["period_kind"] == "QUARTER"
    assert facts["recurring_capex_quarter"]["value"] == 68_000_000
    old = {"ticker": "EQIX", "period_end": "2026-09-30", "facts": [{"metric": "cash", "value": 1}]}
    merged = merge_operating_supplement(old, supplement, now=now)
    assert len(old["facts"]) == 1
    assert len(merged["facts"]) > 1
    with pytest.raises(ValueError):
        merge_operating_supplement({**old, "period_end": "2026-06-30"}, supplement, now=now)
    with pytest.raises(ValueError):
        parse_operating_supplement("EQIX", document, now=datetime(2026, 10, 1, tzinfo=timezone.utc),
                                   spec=CURRENT_OPERATING_SUPPLEMENTS["EQIX"])


def test_adjusted_net_income_is_not_distributable_earnings():
    from services.core_intelligence import validate_model_facts
    row = {"evidence_id": "kkr-ani", "metric": "adjusted_net_income_per_share",
           "value": 5.92, "unit": "USD_PER_SHARE", "field_state": "AVAILABLE"}
    inputs = {"method": "DISTRIBUTABLE_EARNINGS", "metric_per_share": 5.92, "evidence_ids": ["kkr-ani"]}
    assert validate_model_facts(inputs, [row], ticker="KKR") == "valuation_numerator_not_traceable_to_metric_evidence"
    assert validate_model_facts({**inputs, "method": "ADJUSTED_NET_INCOME"}, [row], ticker="KKR") is None
    assert validate_model_facts({**inputs, "method": "ADJUSTED_NET_INCOME"},
                                [{**row, "metric": "distributable_earnings_per_share"}], ticker="KKR") is not None


def test_gev_q3_debt_note_does_not_reuse_june_lease_values():
    document = '''<html>GE Vernova 2026<table>
    <tr><td>4.250% Senior Notes</td><td>600</td></tr>
    <tr><td>4.875% Senior Notes</td><td>1000</td></tr>
    <tr><td>5.500% Senior Notes</td><td>1000</td></tr>
    <tr><td>Unamortized discount</td><td>(55)</td></tr>
    <tr><td>Total</td><td>2826</td></tr>
    <tr><td>Less: Current maturities of long-term borrowings and finance leases</td><td>31</td></tr>
    <tr><td>Total long-term borrowings</td><td>2795</td></tr></table>
    Finance lease liabilities were $271 million and $278 million as of September 30, 2026.
    There were no borrowings outstanding on these facilities.</html>'''
    prior = {"url": "PRIMARY", "period_end": "2026-09-30", "published_at": "2026-10-28", "facts": []}
    result = reconcile_gev_borrowings(document, prior)
    assert result["debt_reconciliation"]["total_debt"] == 2_555_000_000
    assert next(f["value"] for f in result["facts"] if f["metric"] == "finance_lease_obligations") == 271_000_000
    with pytest.raises(ValueError):
        reconcile_gev_borrowings(document.replace("2795", "2790"), prior)
    with pytest.raises(ValueError):
        reconcile_gev_borrowings(document.replace("September 30", "June 30"), prior)


def test_missing_audited_quarter_is_a_detectable_agent_contradiction_not_a_silently_removed_gap():
    from services.core_intelligence import cash_flow_gap_conflicts, reconcile_assessment_gaps
    record = {"company_facts": {"period_kind": "quarter", "operating_cash_flow": 20,
              "capex": 5, "free_cash_flow": 15, "metric_sources": {
                  "free_cash_flow": {"reconciliation_status": "DERIVED_VERIFIED"}}}}
    output = {"critical_evidence_gaps": ["Audited full-period operating cash flow statement", "Consolidated debt"]}
    assert cash_flow_gap_conflicts(output, record) == output["critical_evidence_gaps"][:1]
    assert len(output["critical_evidence_gaps"]) == 2
    assert cash_flow_gap_conflicts(output, {"company_facts": {}}) == []
    reconciled = reconcile_assessment_gaps(output, record)
    assert reconciled["critical_evidence_gaps"] == ["Consolidated debt"]
    assert reconciled["evidence_gap_reconciliation"]["original_agent_gaps"] == output["critical_evidence_gaps"]
    assert reconcile_assessment_gaps(output, {})["critical_evidence_gaps"] == output["critical_evidence_gaps"]


def test_future_audit_request_is_not_a_current_debt_gap_only_after_current_financing_passes():
    from services.core_intelligence import reconcile_assessment_gaps
    gap = "Audited comprehensive funded debt maturity schedule in FY2026 10-K"
    output = {"financial_status": "VERIFIED", "critical_evidence_gaps": [gap, "Normalized recurring EPS"]}
    record = {"company_facts": {"period_end": "2026-09-30"}, "primary_reconciliation": {
        "period_end": "2026-09-30", "debt_reconciliation": {
            "period_end": "2026-09-30", "status": "DERIVED_VERIFIED", "total_debt": 2555000000}}}
    assert reconcile_assessment_gaps(output, record)["critical_evidence_gaps"] == ["Normalized recurring EPS"]
    assert reconcile_assessment_gaps({**output, "financial_status": "UNRESOLVED"}, record)["critical_evidence_gaps"] == output["critical_evidence_gaps"]
    assert reconcile_assessment_gaps(output, {})["critical_evidence_gaps"] == output["critical_evidence_gaps"]


def test_mu_debt_schedule_reconciles_notes_separately_from_finance_leases():
    from services.core_financial_reconciliation import reconcile_mu_maturity_schedule
    primary = {"ticker": "MU", "url": "https://www.sec.gov/Archives/edgar/data/723125/filing.htm",
               "period_end": "2026-09-03", "published_at": "2026-10-09", "facts": [
                   {"metric": "debt_like_obligations", "value": 5_179_000_000, "period_end": "2026-09-03"}]}
    document = '''<html>As of September 3, 2026, maturities of notes payable and finance lease liabilities
    <table><tr><th>Notes Payable</th><th>Finance Leases</th></tr>
    <tr><td>Discounts and imputed interest</td></tr>
    <tr><td></td><td>2,792</td><td>2,387</td></tr></table></html>'''
    result = reconcile_mu_maturity_schedule(document, primary, now=datetime(2026, 11, 26, tzinfo=timezone.utc))
    assert result["debt_reconciliation"]["total_debt"] == 2_792_000_000
    assert result["debt_reconciliation"]["finance_leases"] == 2_387_000_000
    assert len(primary["facts"]) == 1
    with pytest.raises(ValueError):
        reconcile_mu_maturity_schedule(document.replace("2,387", "2,000"), primary,
                                       now=datetime(2026, 11, 26, tzinfo=timezone.utc))
    with pytest.raises(ValueError):
        reconcile_mu_maturity_schedule(document.replace("September 3", "June 3"), primary,
                                       now=datetime(2026, 11, 26, tzinfo=timezone.utc))


def test_bwxt_quarter_cash_flow_is_difference_of_matching_ytd_periods():
    from services.core_financial_reconciliation import BWXT_Q3_FILING, reconcile_bwxt_quarter_cash_flow
    from services.core_intelligence import apply_primary, canonical_evidence
    primary = {"ticker": "BWXT", "url": BWXT_Q3_FILING, "period_end": "2026-09-30",
               "published_at": "2026-11-02", "facts": []}
    template = '''<html><table><tr><th>{period} (In thousands)</th></tr>
    <tr><td>CASH FLOWS FROM OPERATING ACTIVITIES</td></tr>
    <tr><td>NET CASH PROVIDED BY OPERATING ACTIVITIES</td><td>{ocf}</td></tr>
    <tr><td>Purchases of property, plant and equipment</td><td>({capex})</td></tr></table></html>'''
    q3 = template.format(period="Nine Months Ended September 30, 2026", ocf="451,718", capex="136,200")
    h1 = template.format(period="Six Months Ended June 30, 2026", ocf="249,003", capex="83,937")
    now = datetime(2026, 11, 26, tzinfo=timezone.utc)
    reconciled = reconcile_bwxt_quarter_cash_flow(q3, h1, primary, now=now)
    facts = {row["metric"]: row for row in reconciled["facts"]}
    assert facts["quarter_operating_cash_flow"]["value"] == 202_715_000
    assert facts["quarter_capex"]["value"] == 52_263_000
    assert facts["quarter_free_cash_flow"]["value"] == 150_452_000
    assert len(facts["quarter_free_cash_flow"]["input_documents"]) == 2
    assert primary["facts"] == []
    record = {"company_facts": {"period_kind": "quarter", "period_start": "2026-07-01",
                                  "period_end": "2026-09-30", "filed_at": "2026-11-02"}}
    routed = apply_primary(record, reconciled)
    assert routed["company_facts"]["free_cash_flow"] == 150_452_000
    assert any(row["metric"] == "free_cash_flow" for row in canonical_evidence("BWXT", routed))
    mismatch = {"company_facts": {**record["company_facts"], "period_start": "2026-01-01"}}
    assert apply_primary(mismatch, reconciled)["company_facts"].get("free_cash_flow") is None
    with pytest.raises(ValueError):
        reconcile_bwxt_quarter_cash_flow(q3, h1.replace("Six Months", "Three Months"), primary, now=now)


def test_gev_quarter_fcf_includes_software_and_rounding_caution():
    from services.core_financial_reconciliation import GEV_Q3_FILING, reconcile_gev_quarter_cash_flow
    from services.core_intelligence import apply_primary
    primary = {"ticker": "GEV", "url": GEV_Q3_FILING, "period_end": "2026-09-30",
               "published_at": "2026-10-28", "facts": []}
    template = '''<html><table><tr><th>CONSOLIDATED STATEMENT OF CASH FLOWS {period}(In millions)20262025</th></tr>
    <tr><td>Cash from (used for) operating activities</td><td>{ocf}</td></tr>
    <tr><td>Additions to property, plant, and equipment and internal-use software</td><td>({capex})</td></tr></table></html>'''
    q3 = template.format(period="Nine months ended September 30", ocf="16,737", capex="1,430")
    h1 = template.format(period="Six months ended June 30", ocf="10,680", capex="783")
    now = datetime(2026, 11, 26, tzinfo=timezone.utc)
    reconciled = reconcile_gev_quarter_cash_flow(q3, h1, primary, now=now)
    record = {"company_facts": {"period_kind": "quarter", "period_start": "2026-07-01",
                                 "period_end": "2026-09-30"}}
    routed = apply_primary(record, reconciled)["company_facts"]
    assert routed["capex"] == 647_000_000
    assert routed["free_cash_flow"] == 5_410_000_000
    assert "SOFTWARE" in routed["metric_sources"]["capex"]["tag"]
    assert "rounded" in routed["metric_sources"]["free_cash_flow"]["rounding_caution"].lower()
    with pytest.raises(ValueError):
        reconcile_gev_quarter_cash_flow(q3, h1.replace("20262025", "20252026"), primary, now=now)
