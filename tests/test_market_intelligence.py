from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from app.config import Config
from services import (data_quality, db, event_calendar, intraday_data,
                      sec_companyfacts, sector_discovery)
from services.prices import Quote


NY = ZoneInfo("America/New_York")


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def test_earnings_calendar_is_a_deterministic_hard_gate():
    cfg = Config(load_env=False)
    conn = _conn()
    now = datetime(2026, 7, 14, 10, 0)
    db.set_setting(conn, "calendar_checked:NVDA", now.isoformat())
    db.set_setting(conn, "calendar_ok:NVDA", "1")
    db.save_calendar_event(conn, {
        "ticker": "NVDA", "event_type": "earnings", "event_date": "2026-07-15",
        "event_time": None, "source": "test", "confidence": "high", "payload": {},
        "fingerprint": "earnings-nvda-2026-07-15",
    })

    core = event_calendar.risk_for_ticker(cfg, conn, "NVDA", "core", now=now)
    speculative = event_calendar.risk_for_ticker(
        cfg, conn, "NVDA", "speculative", now=now
    )

    assert core["hard_block"] is True
    assert speculative["hard_block"] is True
    assert "earnings" in core["reason"]


def test_speculative_calendar_warns_but_does_not_block_when_unknown():
    cfg = Config(load_env=False)
    conn = _conn()
    risk = event_calendar.risk_for_ticker(
        cfg, conn, "NEWX", "speculative", now=datetime(2026, 7, 14, 10, 0)
    )
    legacy = {
        "hard_block": False,
        "reason": "event calendar unavailable or stale — no known event date",
        "events": [],
        "calendar_fresh": False,
        "calendar_status": "UNAVAILABLE",
    }
    assert risk["hard_block"] is False
    assert risk["calendar_status"] == legacy["calendar_status"]
    assert risk["event_policy"]["event_state"] == "DATA_DEGRADED"
    assert risk["event_policy"]["readiness_cap"] == 70


def test_calendar_refresh_due_normalizes_legacy_naive_timestamp():
    conn = _conn()
    now = datetime(2026, 8, 21, 10, 0, tzinfo=NY)
    db.set_setting(conn, "calendar_checked:SNOW", now.replace(tzinfo=None).isoformat())
    assert event_calendar._refresh_due(conn, "SNOW", now, 6) is False
    conn.close()


def test_higher_confidence_earnings_revision_supersedes_old_nearer_date():
    cfg = Config(load_env=False)
    conn = _conn()
    now = datetime(2026, 8, 21, 10, 0, tzinfo=NY)
    db.set_setting(conn, "calendar_checked:SNOW", now.replace(tzinfo=None).isoformat())
    db.set_setting(conn, "calendar_ok:SNOW", "1")
    db.save_calendar_event(conn, {
        "ticker": "SNOW", "event_type": "earnings", "event_date": "2026-08-26",
        "event_time": None, "source": "yfinance_calendar", "confidence": "medium",
        "payload": {}, "fingerprint": "snow-old-yahoo",
    })
    db.save_calendar_event(conn, {
        "ticker": "SNOW", "event_type": "earnings", "event_date": "2026-09-02",
        "event_time": "amc", "source": "finnhub_earnings_calendar", "confidence": "high",
        "payload": {}, "fingerprint": "snow-current-finnhub",
    })
    risk = event_calendar.risk_for_ticker(cfg, conn, "SNOW", "speculative", now=now)
    assert risk["hard_block"] is False
    assert risk["event_policy"]["event_date"] == "2026-09-02"
    assert any(item.get("superseded_by_higher_confidence_calendar_fact") for item in risk["events"])
    conn.close()


def test_unsupported_mexc_calendar_is_visible_warning_not_speculative_block():
    cfg = Config(load_env=False)
    conn = _conn()

    class Quote:
        calendar_supported = False
        calendar_ticker = None

    quote = Quote()
    event_calendar.apply_risks(cfg, conn, {}, [], {"MEXC:FOREIGNSTOCK_USDT": quote},
                               now=datetime(2026, 7, 14, 10, 0))

    assert quote.calendar_block_reason is None
    assert quote.calendar_risk["hard_block"] is False
    assert quote.calendar_risk["calendar_status"] == "UNAVAILABLE"


def test_calendar_prioritizes_speculative_tickers_and_uses_finnhub_fallback(monkeypatch):
    cfg = Config(load_env=False)
    cfg.finnhub_api_key = "test-key"
    cfg.strategy["event_calendar"]["finnhub_earnings_enabled"] = True
    cfg.strategy["event_calendar"]["max_tickers_per_refresh"] = 1
    conn = _conn()
    now = datetime(2026, 7, 14, 10, 0)
    calls = []

    def _yahoo_unavailable(ticker):
        calls.append(("yahoo", ticker))
        raise RuntimeError("temporary Yahoo outage")

    def _finnhub(cfg_arg, ticker, start, end):
        calls.append(("finnhub", ticker))
        return [event_calendar._event(
            ticker, "earnings", start + timedelta(days=10),
            source="finnhub_earnings_calendar", confidence="medium",
        )]

    monkeypatch.setattr(event_calendar, "fetch_yfinance_ticker", _yahoo_unavailable)
    monkeypatch.setattr(event_calendar, "fetch_finnhub_earnings", _finnhub)
    monkeypatch.setattr(event_calendar, "fetch_yfinance_splits", lambda *a, **k: [])

    result = event_calendar.refresh(
        cfg, conn, ["CORE", "SPEC"], priority_tickers=["SPEC"], force=True, now=now,
    )

    assert result["checked"] == 1
    assert calls == [("yahoo", "SPEC"), ("finnhub", "SPEC")]
    assert db.get_setting(conn, "calendar_ok:SPEC") == "1"
    assert db.get_setting(conn, "calendar_checked:CORE") is None
    assert event_calendar.risk_for_ticker(cfg, conn, "SPEC", "speculative", now=now)["hard_block"] is False
    conn.close()


def test_calendar_supplements_stale_yahoo_earnings_with_finnhub(monkeypatch):
    cfg = Config(load_env=False)
    cfg.finnhub_api_key = "test-key"
    cfg.strategy["event_calendar"]["finnhub_earnings_enabled"] = True
    start = datetime(2026, 7, 14).date()
    end = start + timedelta(days=21)
    monkeypatch.setattr(event_calendar, "fetch_yfinance_ticker", lambda ticker: [
        event_calendar._event(ticker, "earnings", start - timedelta(days=60),
                              source="yfinance_calendar", confidence="medium"),
    ])
    monkeypatch.setattr(event_calendar, "fetch_finnhub_earnings", lambda *a, **k: [
        event_calendar._event("SPEC", "earnings", start + timedelta(days=8),
                              source="finnhub_earnings_calendar", confidence="medium"),
    ])

    events = event_calendar._fetch_ticker_events(cfg, "SPEC", start, end)

    assert event_calendar._has_upcoming_earnings(events, start, end) is True
    assert {item["source"] for item in events} == {
        "yfinance_calendar", "finnhub_earnings_calendar",
    }


class _Query:
    def __init__(self, operation, operands):
        self.operation = operation
        self.operands = operands


class _FakeScreener:
    EquityQuery = _Query

    @staticmethod
    def screen(query, size, sortField, sortAsc):
        valid = {
            "symbol": "CYBR", "shortName": "Cyber Security Systems",
            "exchange": "NMS", "quoteType": "EQUITY", "regularMarketPrice": 42.0,
            "regularMarketChangePercent": -4.2, "regularMarketVolume": 1_200_000,
            "averageDailyVolume3Month": 600_000, "marketCap": 4_000_000_000,
        }
        invalid = dict(valid, symbol="ILLIQ", shortName="Generic Software",
                       regularMarketVolume=10_000)
        return {"quotes": [valid, invalid]}


def test_sector_discovery_only_registers_liquid_theme_matches():
    cfg = Config(load_env=False)
    cfg.strategy["sector_discovery"]["industry_profiles"] = {
        "cybersecurity": ["Software—Infrastructure"]
    }
    cfg.strategy["sector_discovery"]["name_keyword_filters"] = {
        "cybersecurity": ["cyber", "security"]
    }
    conn = _conn()

    result = sector_discovery.refresh(
        cfg, conn, force=True, now=datetime(2026, 7, 14, 10, 0),
        yf_module=_FakeScreener,
    )

    assert result["status"] == "ok"
    assert [item["ticker"] for item in result["candidates"]] == ["CYBR"]
    assert cfg.sector_of("CYBR") == "cybersecurity"
    assert [row["ticker"] for row in db.recent_discovered_tickers(
        conn, now=datetime(2026, 7, 14, 10, 0)
    )] == ["CYBR"]


def test_sector_discovery_uses_bounded_stale_universe_only_during_outage():
    cfg = Config(load_env=False)
    cfg.strategy["sector_discovery"]["retention_hours"] = 1
    cfg.strategy["sector_discovery"]["stale_retention_hours_on_error"] = 72
    conn = _conn()
    now = datetime(2026, 7, 14, 10, 0)
    db.save_discovered_ticker(conn, {
        "observed_at": (now - timedelta(hours=2)).isoformat(), "ticker": "CYBR",
        "sector": "cybersecurity", "source": "test", "price": 42.0,
        "change_pct": 4.0, "day_volume": 1_000_000, "avg_volume_3m": 500_000,
        "market_cap": 4_000_000_000, "discovery_score": 80.0, "eligible": True,
        "reason": "eligible", "payload": {}, "fingerprint": "stale-cybr",
    })
    db.upsert_source_health(conn, source="sector_discovery", status="error")

    assert [row["ticker"] for row in sector_discovery.load_recent(cfg, conn, now=now)] == ["CYBR"]

    db.upsert_source_health(conn, source="sector_discovery", status="empty")
    assert sector_discovery.load_recent(cfg, conn, now=now) == []
    conn.close()


class _FakeYFinance:
    @staticmethod
    def download(**kwargs):
        first = pd.date_range("2026-07-13 13:30", periods=4, freq="5min", tz="UTC")
        second = pd.date_range("2026-07-14 13:30", periods=4, freq="5min", tz="UTC")
        index = first.append(second)
        return pd.DataFrame({
            "Close": [9.8, 9.9, 10.0, 10.0, 10.1, 10.2, 10.4, 10.5],
            "High": [10.0, 10.0, 10.1, 10.1, 10.2, 10.3, 10.5, 10.6],
            "Volume": [100, 100, 100, 100, 200, 200, 250, 300],
        }, index=index)


def test_intraday_uses_yfinance_fallback_and_emits_timestamped_features():
    cfg = Config(load_env=False)
    cfg.alpaca_api_key = ""
    cfg.alpaca_api_secret = ""
    cfg.twelve_data_api_key = ""
    result = intraday_data.fetch_snapshots(
        cfg, ["TEST"], yf_module=_FakeYFinance,
        now=datetime(2026, 7, 14, 10, 0, tzinfo=NY),
    )
    assert result["status"] == "ok"
    assert result["provider"] == "yfinance"
    snapshot = result["snapshots"][0]
    assert snapshot["ticker"] == "TEST"
    assert snapshot["change_15m_pct"] is not None
    assert snapshot["relative_volume"] is None
    assert snapshot["relative_volume_status"] == "UNAVAILABLE"
    assert "comparable sessions" in snapshot["relative_volume_reason"]
    assert snapshot["as_of"].endswith("-04:00")


def test_speculative_freshness_guard_rejects_old_intraday_data():
    cfg = Config(load_env=False)
    now = datetime(2026, 7, 14, 10, 0, tzinfo=NY)
    quote = Quote(ticker="FAST", ok=True, price=10.0)
    quote.market_as_of = (now - timedelta(minutes=30)).isoformat()
    reason = data_quality.freshness_reason(cfg, quote, "speculative", now=now)
    assert reason == "quote stale (30m > 20m)"


def test_opportunity_fresh_intraday_snapshot_supersedes_stale_daily_cache():
    cfg = Config(load_env=False)
    now = datetime(2026, 7, 14, 15, 30, tzinfo=NY)
    quote = Quote(ticker="FRESH", ok=True, price=10.0)
    quote.source_checked_at = (now - timedelta(minutes=250)).isoformat()
    quote.market_as_of = (now - timedelta(days=1)).isoformat()
    assert "quote stale" in data_quality.freshness_reason(
        cfg, quote, "opportunity", now=now,
    )
    data_quality.apply_intraday_snapshot(quote, {
        "ticker": "FRESH", "price": 11.0,
        "as_of": (now - timedelta(minutes=5)).isoformat(),
        "source": "alpaca", "feed": "iex", "is_realtime": True,
    }, now=now)
    assert data_quality.freshness_reason(cfg, quote, "opportunity", now=now) is None


def _fact(tag, value, unit="USD"):
    return {tag: {"units": {unit: [{
        "val": value, "form": "10-Q", "filed": "2026-07-10",
        "start": "2026-04-01", "end": "2026-06-30", "fy": 2026,
        "fp": "Q2", "accn": "0001",
    }]}}}


def test_sec_companyfacts_builds_compact_cashflow_and_balance_context():
    payload = {"entityName": "Example Corp", "facts": {
        "us-gaap": {
            **_fact("RevenueFromContractWithCustomerExcludingAssessedTax", 500_000_000),
            **_fact("NetIncomeLoss", 50_000_000),
            **_fact("NetCashProvidedByUsedInOperatingActivities", 120_000_000),
            **_fact("PaymentsToAcquirePropertyPlantAndEquipment", 30_000_000),
            **_fact("CashAndCashEquivalentsAtCarryingValue", 200_000_000),
            **_fact("LongTermDebtNoncurrent", 80_000_000),
            **_fact("StockholdersEquity", 300_000_000),
            **_fact("GrossProfit", 200_000_000),
            **_fact("OperatingIncomeLoss", 75_000_000),
        },
        "dei": _fact("EntityCommonStockSharesOutstanding", 25_000_000, "shares"),
    }}
    parsed = sec_companyfacts.parse_company_facts(
        "TEST", "123", payload, accepted_forms=["10-Q", "10-K"]
    )
    assert parsed["revenue"] == 500_000_000
    assert parsed["free_cash_flow"] == 90_000_000
    assert parsed["cash"] == 200_000_000
    assert parsed["debt"] is None
    assert parsed["payload"]["debt_reconciliation"]["status"] == "UNRESOLVED"
    assert parsed["shares_outstanding"] == 25_000_000
    assert parsed["gross_margin"] == 40.0
    assert parsed["operating_margin"] == 15.0
    assert parsed["payload"]["additional_metrics"]["gross_margin"] == 40.0
    assert parsed["source"] == "SEC Company Facts"


def test_sec_companyfacts_supports_ifrs_20f_metrics():
    def ifrs_fact(tag, value, unit="USD"):
        return {tag: {"units": {unit: [{
            "val": value, "form": "20-F", "filed": "2026-03-10",
            "start": "2025-01-01", "end": "2025-12-31", "fy": 2025,
            "fp": "FY", "accn": f"ifrs-{tag}",
        }]}}}

    payload = {"entityName": "IFRS Example", "facts": {"ifrs-full": {
        **ifrs_fact("Revenue", 800_000_000),
        **ifrs_fact("ProfitLoss", 70_000_000),
        **ifrs_fact("CashFlowsFromUsedInOperatingActivities", 140_000_000),
        **ifrs_fact("PurchaseOfPropertyPlantAndEquipment", 40_000_000),
        **ifrs_fact("CashAndCashEquivalents", 210_000_000),
        **ifrs_fact("NoncurrentBorrowings", 95_000_000),
        **ifrs_fact("Equity", 330_000_000),
    }}}

    parsed = sec_companyfacts.parse_company_facts(
        "IFRS", "456", payload, accepted_forms=["20-F"]
    )

    assert parsed["revenue"] == 800_000_000
    assert parsed["free_cash_flow"] == 100_000_000
    assert parsed["debt"] is None
    assert parsed["payload"]["debt_reconciliation"]["status"] == "UNRESOLVED"
    assert parsed["period_kind"] == "annual"
    assert parsed["payload"]["metric_sources"]["revenue"]["namespace"] == "ifrs-full"


def test_sec_companyfacts_history_backfills_comparable_periods_without_mixing():
    def rows(tag, values):
        return {tag: {"units": {"USD": values}}}

    q1 = {"val": 100.0, "form": "10-Q", "filed": "2025-05-01",
          "start": "2025-01-01", "end": "2025-03-31", "fy": 2025,
          "fp": "Q1", "accn": "q1"}
    q2 = {"val": 130.0, "form": "10-Q", "filed": "2025-08-01",
          "start": "2025-04-01", "end": "2025-06-30", "fy": 2025,
          "fp": "Q2", "accn": "q2"}
    payload = {"facts": {"us-gaap": {
        **rows("Revenues", [q1, q2]),
        **rows("NetIncomeLoss", [{**q1, "val": 10.0}, {**q2, "val": 18.0}]),
        **rows("NetCashProvidedByUsedInOperatingActivities", [{**q2, "val": 25.0}]),
        **rows("PaymentsToAcquirePropertyPlantAndEquipment", [{**q2, "val": 5.0}]),
    }}}

    history = sec_companyfacts.parse_company_facts_history(
        "TEST", "123", payload, accepted_forms=["10-Q"]
    )

    assert [row["period_end"] for row in history] == ["2025-06-30", "2025-03-31"]
    assert history[0]["free_cash_flow"] == 20.0
    assert history[1]["free_cash_flow"] is None
    assert history[0]["payload"]["historical_backfill"] is True


def test_sec_companyfacts_prefers_three_month_flow_over_year_to_date_q3():
    rows = [
        {"val": 900_000_000, "form": "10-Q", "filed": "2026-11-05",
         "start": "2026-01-01", "end": "2026-09-30", "fy": 2026,
         "fp": "Q3", "accn": "ytd"},
        {"val": 340_000_000, "form": "10-Q", "filed": "2026-11-05",
         "start": "2026-07-01", "end": "2026-09-30", "fy": 2026,
         "fp": "Q3", "accn": "quarter"},
    ]
    payload = {"facts": {"us-gaap": {
        "Revenues": {"units": {"USD": rows}},
    }}}

    parsed = sec_companyfacts.parse_company_facts(
        "TEST", "123", payload, accepted_forms=["10-Q", "10-K"]
    )

    assert parsed["revenue"] == 340_000_000
    assert parsed["period_start"] == "2026-07-01"
    assert parsed["period_kind"] == "quarter"


def test_sec_companyfacts_does_not_borrow_older_flows_for_latest_revenue_period():
    q1 = {"val": 120_000_000, "form": "10-Q", "filed": "2026-01-30",
          "start": "2025-09-28", "end": "2025-12-27", "fy": 2026,
          "fp": "Q1", "accn": "q1"}
    q2 = {"val": 200_000_000, "form": "10-Q", "filed": "2026-05-01",
          "start": "2025-12-28", "end": "2026-03-28", "fy": 2026,
          "fp": "Q2", "accn": "q2"}
    payload = {"facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [q2]}},
        "NetIncomeLoss": {"units": {"USD": [q2]}},
        "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [q1]}},
        "PaymentsToAcquirePropertyPlantAndEquipment": {"units": {"USD": [q1]}},
    }}}

    parsed = sec_companyfacts.parse_company_facts(
        "TEST", "123", payload, accepted_forms=["10-Q", "10-K"]
    )

    assert parsed["period_start"] == "2025-12-28"
    assert parsed["period_end"] == "2026-03-28"
    assert parsed["period_kind"] == "quarter"
    assert parsed["fiscal_period"] == "Q2"
    assert parsed["operating_cash_flow"] is None
    assert parsed["capex"] is None
    assert parsed["free_cash_flow"] is None


def test_legacy_sec_snapshot_without_period_metadata_is_due_for_refresh():
    conn = _conn()
    try:
        conn.execute(
            """INSERT INTO company_facts_snapshots
               (created_at, ticker, cik, filed_at, period_end, fiscal_period, fingerprint)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            ("2026-07-27T10:00:00", "TEST", "0000000123", "2026-07-20", "2026-06-30", "Q2", "legacy"),
        )
        conn.commit()

        assert sec_companyfacts._due(
            conn, "TEST", 24, datetime(2026, 7, 27, 11, 0)
        ) is True
    finally:
        conn.close()
