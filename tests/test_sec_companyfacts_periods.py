from datetime import datetime, timezone
import json
import sqlite3

from services import sec_companyfacts


def _fact(value, start, end, filed="2026-09-15", form="10-Q", fy=2026, fp="Q3"):
    return {"val": value, "start": start, "end": end, "filed": filed,
            "form": form, "fy": fy, "fp": fp, "accn": f"{filed}-001"}


def _payload():
    return {"entityName": "Example Corp", "facts": {"us-gaap": {
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
            _fact(300, "2026-07-01", "2026-09-30"),
            _fact(250, "2026-04-01", "2026-06-30", filed="2026-08-01", fp="Q2"),
        ]}},
        "NetIncomeLoss": {"units": {"USD": [
            _fact(30, "2026-07-01", "2026-09-30"),
        ]}},
        "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [
            _fact(90, "2026-01-01", "2026-09-30"),
            _fact(45, "2026-01-01", "2026-06-30", filed="2026-08-01", fp="Q2"),
        ]}},
        "PaymentsToAcquirePropertyPlantAndEquipment": {"units": {"USD": [
            _fact(20, "2026-01-01", "2026-09-30"),
            _fact(10, "2011-04-01", "2011-06-30", filed="2011-07-20", fy=2011, fp="Q2"),
        ]}},
        "CashAndCashEquivalentsAtCarryingValue": {"units": {"USD": [
            _fact(500, None, "2026-09-30"),
        ]}},
    }}}


def test_latest_snapshot_uses_revenue_report_period_and_does_not_borrow_old_capex():
    parsed = sec_companyfacts.parse_company_facts(
        "EXM", "1234", _payload(), accepted_forms=("10-Q", "10-K")
    )
    assert parsed["period_start"] == "2026-07-01"
    assert parsed["period_end"] == "2026-09-30"
    assert parsed["period_kind"] == "quarter"
    assert parsed["revenue"] == 300
    assert parsed["net_income"] == 30
    assert parsed["operating_cash_flow"] == 45
    assert parsed["capex"] is None
    assert parsed["free_cash_flow"] is None
    assert parsed["payload"]["metric_sources"]["operating_cash_flow"]["period_kind"] == "quarter"
    assert parsed["payload"]["metric_sources"]["operating_cash_flow"][
        "aligned_with_revenue_period"
    ] is True
    assert parsed["payload"]["metric_sources"]["operating_cash_flow"][
        "transformation"
    ] == "CURRENT_YTD_MINUS_PRIOR_YTD"
    assert parsed["payload"]["reconciliation_status"]["capex"] == "PERIOD_MISMATCH"


def test_latest_balance_period_does_not_move_the_financial_reporting_period():
    payload = _payload()
    payload["facts"]["dei"] = {"EntityCommonStockSharesOutstanding": {"units": {
        "shares": [{"val": 100, "end": "2026-10-01", "filed": "2026-10-02",
                    "form": "10-Q", "fy": 2026, "fp": "Q3"}]
    }}}
    parsed = sec_companyfacts.parse_company_facts(
        "EXM", "1234", payload, accepted_forms=("10-Q", "10-K")
    )
    assert parsed["period_end"] == "2026-09-30"
    assert parsed["shares_outstanding"] == 100


def test_recent_annual_report_beats_stale_quarterly_fact():
    payload = {"entityName": "Example Corp", "facts": {"us-gaap": {
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
            _fact(100, "2020-01-01", "2020-03-31", filed="2020-05-01",
                  form="10-Q", fy=2020, fp="Q1"),
            _fact(900, "2025-01-01", "2025-12-31", filed="2026-02-15",
                  form="10-K", fy=2025, fp="FY"),
        ]}},
    }}}
    parsed = sec_companyfacts.parse_company_facts(
        "EXM", "1234", payload, accepted_forms=("10-Q", "10-K")
    )
    assert parsed["period_end"] == "2025-12-31"
    assert parsed["period_kind"] == "annual"
    assert parsed["revenue"] == 900


def test_current_convertible_and_short_term_debt_tags_are_recognized():
    payload = _payload()
    payload["facts"]["us-gaap"].update({
        "ShortTermBorrowings": {"units": {"USD": [
            _fact(15, None, "2026-09-30"),
        ]}},
        "ConvertibleDebtNoncurrent": {"units": {"USD": [
            _fact(449, None, "2026-09-30"),
        ]}},
    })
    parsed = sec_companyfacts.parse_company_facts(
        "EXM", "1234", payload, accepted_forms=("10-Q", "10-K")
    )
    assert parsed["debt"] == 464


def test_history_context_respects_source_and_storage_cutoff():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE company_facts_snapshots (
        id INTEGER PRIMARY KEY,ticker TEXT,created_at TEXT,filed_at TEXT,
        period_start TEXT,period_end TEXT,period_kind TEXT,cik TEXT,revenue REAL,
        payload_json TEXT)""")
    payload = json.dumps({"metric_sources": {"revenue": {
        "tag": "RevenueFromContractWithCustomerExcludingAssessedTax",
        "start": "2026-04-01", "end": "2026-06-30"}}})
    conn.executemany(
        """INSERT INTO company_facts_snapshots
           (ticker,created_at,filed_at,period_start,period_end,period_kind,
            cik,revenue,payload_json) VALUES (?,?,?,?,?,?,?,?,?)""",
        [("TEST", "2026-08-10", "2026-08-01", "2026-04-01", "2026-06-30",
          "quarter", "1", 100, payload),
         ("TEST", "2026-09-10", "2026-08-01", "2026-04-01", "2026-06-30",
          "quarter", "1", 101, payload),
         ("TEST", "2026-08-10", "2026-09-01", "2026-04-01", "2026-06-30",
          "quarter", "1", 102, payload)],
    )
    rows = sec_companyfacts.history_context_for(
        conn, "TEST", as_of="2026-08-15T00:00:00+00:00")
    assert len(rows) == 1
    assert rows[0]["revenue"] == 100
    assert rows[0]["metric_sources"]["revenue"]["start"] == "2026-04-01"
