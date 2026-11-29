"""IG-QS source access must improve coverage without relaxing capital gates."""
import json
from datetime import datetime, timezone
from types import SimpleNamespace

from app.config import Config as ApplicationConfig
from services import core_ig_qs, core_ig_qs_research, db

NOW = datetime(2026, 9, 30, 21, 0, tzinfo=timezone.utc)


def Config(*args, **kwargs):
    """Keep the historical CONTROL research contract explicitly frozen."""
    result = ApplicationConfig(*args, **kwargs)
    result.strategy["core_ig_qs"]["intelligence"]["enabled"] = False
    return result


def _broad_fund_record(pe=20.6, holdings_date="2026-08-31"):
    return {
        "fund_official_profile": {
            "source_url": core_ig_qs_research.FUND_ISSUERS["VTV"],
            "valuation_as_of": "2026-08-31", "valuation_metrics": {
                "price_earnings_ratio": pe,
            }, "expense_ratio_pct": 0.03,
            "strategy_source_span": "Tracks the US value index.",
            "evidence_ids": ["issuer-pe-evidence"],
        },
        "fund_holdings": {
            "source_url": core_ig_qs_research.VANGUARD_HOLDINGS["VTV"],
            "as_of": holdings_date, "scope": "FULL_HOLDINGS",
            "holding_count": 320,
        },
    }


def test_broad_fund_issuer_data_supports_only_bounded_dca():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    row = core_ig_qs_research.assess_broad_fund_from_issuer(
        cfg, conn, "VTV", _broad_fund_record(), now=NOW,
    )
    assert row["valuation_state"] == "FAIR"
    assert row["capital_readiness"] == "WATCH"
    assert row["forward_return"]["base_5y_pct"] is None
    assert row["validated_evidence_ids"] == ["issuer-pe-evidence"]
    assert core_ig_qs_research.next_daily_equities(
        cfg, conn, {"VTV": {"broad_fund_assessment": row}},
        today="2026-09-30",
    ) == []
    conn.close()


def test_broad_fund_issuer_data_fails_closed_when_stale_or_expensive():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    stale = core_ig_qs_research.assess_broad_fund_from_issuer(
        cfg, conn, "VTV", _broad_fund_record(holdings_date="2026-06-01"), now=NOW,
    )
    assert stale["status"] == "INSUFFICIENT_ISSUER_EVIDENCE"
    assert core_ig_qs.latest_assessments(conn, max_age_days=7, now=NOW) == {}
    expensive = core_ig_qs_research.assess_broad_fund_from_issuer(
        cfg, conn, "VTV", _broad_fund_record(pe=30), now=NOW,
    )
    assert expensive["valuation_state"] == "EXPENSIVE"
    conn.close()


def test_approved_monthly_budget_is_not_a_research_data_gap():
    cfg = Config(load_env=False)
    assert core_ig_qs_research._investment_research_gaps(cfg, [
        "broker_cash_balance_unknown", "valuation",
    ]) == ["valuation"]


def test_failed_core_assessment_returns_to_same_day_queue():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    row = ("2026-10-06T12:00:00", "core_ig_qs_assessment", "VEA")
    conn.execute(
        "INSERT INTO agent_runs(created_at,agent_name,ticker,status,schema_valid) "
        "VALUES (?,?,?,'budget_exceeded',0)", row,
    )
    assert core_ig_qs_research.next_daily_equities(
        cfg, conn, {"VEA": {}}, limit=3, today="2026-10-06",
    ) == ["VEA"]
    conn.execute(
        "INSERT INTO agent_runs(created_at,agent_name,ticker,status,schema_valid) "
        "VALUES (?,?,?,'ok',1)",
        ("2026-10-06T12:30:00", "core_ig_qs_assessment", "VEA"),
    )
    assert core_ig_qs_research.next_daily_equities(
        cfg, conn, {"VEA": {}}, limit=3, today="2026-10-06",
    ) == []
    conn.close()


def test_mixed_period_company_facts_remain_partial():
    facts = {"filed_at": "2026-08-01", "period_kind": "mixed",
             "revenue": 100, "operating_cash_flow": 20}
    assert core_ig_qs_research._fact_status(facts, NOW, 120) == "PARTIAL"
    assert core_ig_qs_research._fact_status(None, NOW, 120) == "MISSING"
    facts["period_kind"] = "quarter"
    assert core_ig_qs_research._fact_status(facts, NOW, 120) == "CURRENT"


def test_core_sec_growth_uses_latest_comparable_quarter_not_old_acceleration():
    rows = [
        {"period_end": "2026-06-30", "filed_at": "2026-08-01",
         "period_kind": "quarter", "fiscal_period": "Q2", "revenue": 108,
         "net_income": 12},
        {"period_end": "2025-06-30", "filed_at": "2025-08-01",
         "period_kind": "quarter", "fiscal_period": "Q2", "revenue": 100,
         "net_income": 10},
        {"period_end": "2024-06-30", "filed_at": "2024-08-01",
         "period_kind": "quarter", "fiscal_period": "Q2", "revenue": 86.2,
         "net_income": 9},
        {"period_end": "2026-07-25", "filed_at": "2026-08-01",
         "period_kind": "mixed", "fiscal_period": "mixed", "revenue": 500},
    ]
    result = core_ig_qs_research._recent_yoy_quarters(rows, now=NOW)
    assert result[0]["period_end"] == "2026-06-30"
    assert result[0]["revenue_growth_yoy_pct"] == 8.0
    assert result[1]["revenue_growth_yoy_pct"] == 16.01


def test_tsm_monthly_revenue_only_uses_reported_past_months():
    page = """<html><body><h2>2026 Monthly Revenue</h2><table>
    <tr><td>Aug.</td><td>514,806</td><td>53.3%</td></tr>
    <tr><td>Sept.</td><td>511,857</td><td>54.6%</td></tr>
    <tr><td>Oct.</td><td></td><td></td></tr>
    </table></body></html>"""
    rows = core_ig_qs_research.parse_tsm_monthly_revenue(
        page, year=2026, now=datetime(2026, 10, 8, tzinfo=timezone.utc),
    )
    assert rows[0]["period"] == "2026-09"
    assert rows[0]["revenue_growth_yoy_pct"] == 54.6
    assert len(rows) == 2


def test_tsm_quarterly_results_rejects_future_call_without_release():
    url = "https://investor.tsmc.com/english/quarterly-results/2026/q2"
    table = """<table>
    <tr><td>Net Revenue (US$ billion)</td><td>40.20</td><td>39.0-40.2</td><td>44.6-45.8</td></tr>
    <tr><td>Gross Margin</td><td>67.7%</td><td>65.5%-67.5%</td><td>65.0%-67.0%</td></tr>
    <tr><td>Operating Margin</td><td>60.3%</td><td>56.5%-58.5%</td><td>56.0%-58.0%</td></tr>
    </table>"""
    page = ("<html><head><title>2026 Q2 Quarterly Results</title></head><body>"
            '<a href="/english/release.pdf">Earnings Release</a>' + table
            + "</body></html>")
    row = core_ig_qs_research.parse_tsm_quarterly_results(
        page, year=2026, quarter=2, url=url,
    )
    assert row["quarter"] == "2026Q2"
    assert row["period_end"] == "2026-06-30"
    assert row["next_quarter_revenue_guidance_usd_b"] == [44.6, 45.8]
    assert row["earnings_release_url"] == "https://investor.tsmc.com/english/release.pdf"
    future = page.replace('<a href="/english/release.pdf">Earnings Release</a>', "")
    import pytest
    with pytest.raises(ValueError, match="not yet published"):
        core_ig_qs_research.parse_tsm_quarterly_results(
            future, year=2026, quarter=2, url=url,
        )


def test_full_month_source_date_is_not_lost():
    assert core_ig_qs_research._as_of_date('February 2, 2026') == '2026-02-02'


def test_ssga_fund_metrics_use_dated_fund_table_not_index_table():
    from types import SimpleNamespace
    page = b'''<html><head><title>XLV Health Care fund</title></head><body>
    XLV investment strategy holds healthcare equities and diversification is limited to the sector.
    <section data-fundcomponent="true"><h2>Fund Characteristics <span class="date">as of Oct 13 2026</span></h2>
    <table><tr><th>Price/Earnings Ratio FY1 <span>long tooltip 99</span></th><td>20.47</td></tr>
    <tr><th>Est. 3-5 Year EPS Growth</th><td>12.31%</td></tr></table></section>
    <section><h2>Index</h2><table><tr><th>Price/Earnings Ratio FY1</th><td>99</td></tr></table></section>
    Expense Ratio 0.08%</body></html>'''
    session = SimpleNamespace(get=lambda *a, **k: SimpleNamespace(content=page, raise_for_status=lambda: None))
    profile = core_ig_qs_research.fetch_fund_profile('XLV', now=datetime(2026,10,15,tzinfo=timezone.utc), session=session)
    assert profile['valuation_as_of'] == '2026-10-13'
    assert profile['valuation_metrics']['price_earnings_ratio'] == 20.47


def test_fund_types_do_not_require_inapplicable_static_equity_holdings(monkeypatch):
    cfg = Config(load_env=False)
    monkeypatch.setattr(
        core_ig_qs_research, "fetch_fund_profile",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline fixture")),
    )
    result = core_ig_qs_research.collect(cfg, None, ["RSST", "IVV"],
                                         include_news=False, include_fund_holdings=False,
                                         now=NOW)
    assert result["coverage"]["issuer_references"] == 2
    assert result["coverage"]["company_facts_total"] == 0
    rsst = result["records"]["RSST"]
    ivv = result["records"]["IVV"]
    assert rsst["sources"][0]["status"] == "POINTER_NOT_VALIDATED_HOLDINGS"
    assert rsst["fund_profile"]["holdings_type"] == "ACTIVE_FUTURES_OVERLAY"
    assert rsst["source_anchor"]["status"] == "READY"
    assert rsst["source_anchor"]["basis"] == "ISSUER_MANDATE_ACTIVE_FUTURES_OVERLAY"
    assert "dated_issuer_holdings" not in rsst["open_gaps"]
    assert "latest_official_strategy_exposure_and_expense" in rsst["open_gaps"]
    assert "dated_issuer_holdings" in ivv["open_gaps"]
    assert ivv["source_anchor"]["status"] == "PARTIAL"
    assert result["coverage"]["primary_source_anchor_ready"] == 1
    assert result["coverage"]["primary_source_anchor_partial"] == 1


def test_official_fund_profile_extracts_expense_and_strategy():
    class Response:
        content = b"""<html><body><h1>RSST</h1><h2>Investment Case</h2>
        <p>Every $1.00 invested aims to provide U.S. stocks plus managed futures.</p>
        <div>Expense Ratio 0.99%</div></body></html>"""

        def raise_for_status(self):
            return None

    session = SimpleNamespace(get=lambda *a, **kw: Response())
    profile = core_ig_qs_research.fetch_fund_profile(
        "RSST", now=NOW, session=session,
    )
    assert profile["expense_ratio_pct"] == 0.99
    assert "managed futures" in profile["strategy_source_span"]


def test_vanguard_profile_uses_official_embedded_product_data():
    payload = {
        "overview": {"expenseRatio": "0.03%", "expenseRatioAsOfDate": "04/28/2026"},
        "dashboard": {"ticker": "VEA", "fundFullName": "Vanguard FTSE Developed Markets ETF"},
        "content": {"strategy": "<p>Tracks developed markets outside the United States.</p>"},
        "portfolioComposition": {"characteristics": {"equityCharacteristic": {
            "asOfDate": "08/31/2026",
            "fund": {"priceEarningsRatio": "16.5x", "priceBookRatio": "2.2x",
                     "earningsGrowthRate": "13.0", "returnOnEquity": "12.7"},
        }}},
    }

    class Response:
        content = (
            '<html><head><title>VEA-Vanguard FTSE Developed Markets ETF</title></head>'
            "<body><div data-vgn-funds-profile='"
            + json.dumps(payload)
            + "'></div></body></html>"
        ).encode()

        def raise_for_status(self):
            return None

    profile = core_ig_qs_research.fetch_fund_profile(
        "VEA", now=NOW, session=SimpleNamespace(get=lambda *a, **kw: Response()),
    )
    assert profile["expense_ratio_pct"] == 0.03
    assert profile["expense_as_of"] == "2026-04-28"
    assert "developed markets" in profile["strategy_source_span"]
    assert profile["valuation_as_of"] == "2026-08-31"
    assert profile["valuation_metrics"]["price_earnings_ratio"] == 16.5


def test_ishares_profile_extracts_only_dated_current_valuation():
    class Response:
        content = (b"<html><head><title>IVV iShares Core S&amp;P 500 ETF</title></head>"
                   b"<body><p>P/E Ratio 29.73 as of Sep 30, 2026</p>"
                   b"<p>P/B Ratio 5.78 as of Sep 30, 2026</p></body></html>")

        def raise_for_status(self):
            return None

    session = SimpleNamespace(get=lambda *a, **kw: Response())
    profile = core_ig_qs_research.fetch_fund_profile(
        "IVV", now=NOW, session=session,
    )
    assert profile["valuation_as_of"] == "2026-09-30"
    assert profile["valuation_metrics"] == {
        "price_earnings_ratio": 29.73,
        "price_book_ratio": 5.78,
    }
    assert profile["valuation_source_spans"]["price_earnings_ratio"].startswith("P/E Ratio")


def test_official_fund_characteristics_are_persisted_as_product_evidence():
    conn = db.connect(":memory:")
    db.init_db(conn)
    profile = {
        "ticker": "VEA",
        "source_url": "https://investor.vanguard.com/investment-products/etfs/profile/vea",
        "source_as_of": "2026-10-06",
        "strategy_source_span": "Tracks developed markets outside the United States.",
        "expense_ratio_pct": 0.03,
        "expense_as_of": "2026-04-28",
        "expense_source_span": "Expense Ratio 0.03% as of 2026-04-28",
        "valuation_as_of": "2026-08-31",
        "valuation_metrics": {
            "price_earnings_ratio": 16.5,
            "price_book_ratio": 2.2,
            "earnings_growth_rate_pct": 13.0,
            "return_on_equity_pct": 12.7,
        },
    }

    core_ig_qs_research._persist_fund_profile_evidence(conn, profile, now=NOW)

    rows = conn.execute(
        "SELECT metric,scope,source_tier FROM opportunity_evidence_registry "
        "WHERE ticker='VEA' AND status='ACTIVE'"
    ).fetchall()
    metrics = {row["metric"]: (row["scope"], row["source_tier"]) for row in rows}
    assert metrics["price_earnings_ratio"] == ("product", "TIER_1")
    assert metrics["price_book_ratio"] == ("product", "TIER_1")
    assert metrics["earnings_growth_rate_pct"] == ("product", "TIER_1")
    assert metrics["return_on_equity_pct"] == ("product", "TIER_1")
    conn.close()


def test_fractional_core_scores_are_normalized_to_percentages():
    output = core_ig_qs_research._normalize_assessment_scores({
        "diversification_score": 0.8, "implementation_score": 0.5,
    })
    assert output["diversification_score"] == 80
    assert output["implementation_score"] == 50
    assert output["_score_contract"]["implementation_score"]["scale"] == "FRACTION_NORMALIZED"


def test_fund_assessment_uses_holdings_review_instead_of_company_change(monkeypatch):
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    monkeypatch.setattr(
        db, "opportunity_evidence",
        lambda *args, **kwargs: [{"evidence_id": "ev_fund_fact"}],
    )

    class Runner:
        def run(self, **kwargs):
            return SimpleNamespace(
                ok=True, status="ok", agent_run_id=1,
                data={
                    "ticker": "VTV", "assessment_kind": "FUND",
                    "thesis_status": "THESIS_INTACT", "valuation_state": "FAIR",
                    "revisions": "NOT_APPLICABLE",
                    "forward_return": {
                        "base_5y_pct": 8.0, "bear_5y_pct": 1.0,
                        "bull_5y_pct": 12.0,
                        "assumptions": ["Dated fund valuation scenario"],
                        "source_as_of": NOW.date().isoformat(),
                    },
                    "diversification_score": 90.0, "implementation_score": 90.0,
                    "fundamental_change_verified": False,
                    "holdings_fee_reviewed": True, "wrapper_exposure_reviewed": False,
                    "fundamental_change": None, "key_risk": "Value can lag growth.",
                    "invalidation": "Mandate or fee changes materially.",
                    "why_not_wait": "Valuation and diversification support staging.",
                    "confidence": 80.0, "capital_readiness": "READY", "data_gaps": [],
                    "claims": [{
                        "claim": "Official fund characteristics were reviewed.",
                        "evidence_ids": ["ev_fund_fact"], "claim_type": "FACT",
                        "confidence": 90.0,
                    }],
                    "research_requests": [],
                },
            )

    result = core_ig_qs_research.assess_for_accumulation(
        cfg, conn, "VTV", {}, {"price": 200.0}, runner=Runner(),
    )
    assert result["capital_readiness"] == "READY"
    assert result["status"] == "READY"
    conn.close()


def test_company_forward_pe_is_attributed_and_available_to_assessment():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    for index in range(110):
        item = {
            "evidence_id": f"ev_primary_{index}", "fingerprint": f"fp_{index}",
            "ticker": "AVGO", "metric": "revenue", "scope": "company",
            "value": index, "unit": "currency", "period": f"2025-{index:03d}",
            "field_state": "AVAILABLE", "source_type": "sec_filing",
            "source_document": "https://www.sec.gov/filing",
            "source_span": f"Revenue {index}", "source_timestamp": "2026-09-10",
            "retrieved_at": "2026-09-10T00:00:00+00:00",
            "freshness_status": "RECENT", "confidence": "HIGH",
            "extraction_method": "structured", "source_tier": "TIER_1",
        }
        db.save_opportunity_evidence(conn, item)

    class Runner:
        def run(self, **kwargs):
            row = next(
                item for item in kwargs["payload"]["evidence_registry"]
                if item["metric"] == "forward_pe"
            )
            assert row["source_document"] == "provider:yfinance_quote_summary"
            assert row["source_tier"] == "TIER_2"
            return SimpleNamespace(ok=True, status="ok", agent_run_id=1, data={
                "ticker": "AVGO", "assessment_kind": "OPERATING_COMPANY",
                "thesis_status": "THESIS_INTACT", "valuation_state": "FAIR",
                "revisions": "STABLE",
                "forward_return": {
                    "base_5y_pct": 8.0, "bear_5y_pct": 0.0,
                    "bull_5y_pct": 14.0, "assumptions": ["Forward P/E scenario"],
                    "source_as_of": "2026-10-07",
                },
                "diversification_score": 75.0, "implementation_score": 75.0,
                "fundamental_change_verified": True,
                "holdings_fee_reviewed": False, "wrapper_exposure_reviewed": False,
                "fundamental_change": "Latest results remain consistent with the thesis.",
                "key_risk": "Multiple compression.",
                "invalidation": "Guidance and cash flow weaken materially.",
                "why_not_wait": "The current multiple supports staged accumulation.",
                "confidence": 75.0, "capital_readiness": "READY", "data_gaps": [],
                "claims": [{
                    "claim": "Forward valuation was reviewed.",
                    "evidence_ids": [row["evidence_id"]], "claim_type": "FACT",
                    "confidence": 70.0,
                }],
                "research_requests": [],
            })

    result = core_ig_qs_research.assess_for_accumulation(
        cfg, conn, "AVGO", {}, {
            "price": 375.0, "forward_pe": 19.34,
            "metadata_source": "yfinance_quote_summary",
            "metadata_as_of": "2026-10-07T16:00:00+00:00",
        }, runner=Runner(),
    )
    assert result["capital_readiness"] == "READY"
    valuation = conn.execute(
        "SELECT value_json,source_tier FROM opportunity_evidence_registry "
        "WHERE ticker='AVGO' AND metric='forward_pe'"
    ).fetchone()
    assert json.loads(valuation["value_json"]) == 19.34
    assert valuation["source_tier"] == "TIER_2"
    conn.close()


def test_assessment_context_keeps_guidance_and_valuation_amid_duplicate_facts():
    rows = []
    for metric in ("cash", "debt", "gross_margin", "revenue"):
        for index in range(8):
            rows.append({
                "evidence_id": f"ev_{metric}_{index}", "metric": metric,
                "scope": "company", "field_state": "AVAILABLE",
                "value": index, "source_type": "sec_filing",
                "source_document": "https://www.sec.gov/filing",
                "source_timestamp": f"2026-0{index + 1}-01",
                "freshness_status": "RECENT", "confidence": "HIGH",
                "source_tier": "TIER_1", "evidence_kind": "FACT",
            })
    rows.extend([
        {
            "evidence_id": "ev_guidance", "metric": "guidance",
            "scope": "company", "field_state": "AVAILABLE",
            "value": {"revenue_value": 34_800_000_000},
            "source_type": "company_release", "source_document": "https://ir.example/results",
            "source_timestamp": "2026-09-02", "freshness_status": "RECENT",
            "confidence": "HIGH", "source_tier": "TIER_1", "evidence_kind": "FACT",
        },
        {
            "evidence_id": "ev_forward_pe", "metric": "forward_pe",
            "scope": "company", "field_state": "AVAILABLE", "value": 19.3,
            "source_type": "market_metadata", "source_document": "provider:yfinance_quote_summary",
            "source_timestamp": "2026-10-07", "freshness_status": "FRESH",
            "confidence": "MEDIUM", "source_tier": "TIER_2", "evidence_kind": "FACT",
        },
    ])

    compact = core_ig_qs_research._assessment_evidence(rows)
    assert len(compact) <= 16
    assert {row["metric"] for row in compact} >= {"guidance", "forward_pe"}
    assert sum(row["metric"] == "cash" for row in compact) <= 2


def test_fund_research_bundle_seeds_the_official_issuer_page():
    conn = db.connect(":memory:")
    db.init_db(conn)
    bundle = core_ig_qs_research._research_bundle(
        conn, "VEA", {"fund_official_profile": {"source_as_of": "2026-10-06"}},
    )
    assert bundle["research_seed_urls"] == [core_ig_qs_research.FUND_ISSUERS["VEA"]]
    assert bundle["research_seed_publications"] == {
        core_ig_qs_research.FUND_ISSUERS["VEA"]: "2026-10-06",
    }
    conn.close()


def test_current_filing_is_a_ready_primary_anchor_when_xbrl_lags():
    item = {
        "kind": "EQUITY", "company_facts_status": "STALE",
        "company_facts": {"filed_at": "2026-04-01"},
        "official_filing_seeds": [{
            "url": "https://www.sec.gov/Archives/example", "filed_at": "2026-09-30",
        }],
    }
    assert core_ig_qs_research._source_anchor(item) == {
        "status": "READY", "basis": "CURRENT_SEC_OFFICIAL_FILING",
    }


def test_sec_refresh_and_news_provenance_do_not_approve_capital(monkeypatch):
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    facts = {}

    def context(_conn, tickers):
        return {ticker: facts[ticker] for ticker in tickers if ticker in facts}

    def fetch(_cfg, ticker):
        return {"ticker": ticker, "filed_at": "2026-08-01",
                "period_kind": "quarter", "revenue": 100,
                "operating_cash_flow": 20, "_history": [{
                    "ticker": ticker, "period_end": "2026-03-31",
                    "period_kind": "quarter", "revenue": 80,
                }]}

    saved = []
    def save(_conn, item):
        saved.append(item)
        facts[item["ticker"]] = item

    monkeypatch.setattr(core_ig_qs_research.sec_companyfacts, "context_for", context)
    monkeypatch.setattr(core_ig_qs_research.sec_companyfacts, "fetch_ticker", fetch)
    monkeypatch.setattr(core_ig_qs_research.db, "save_company_facts_snapshot", save)
    monkeypatch.setattr(core_ig_qs_research.db, "latest_company_facts", lambda *_: None)
    monkeypatch.setattr(core_ig_qs_research.news, "collect_alpaca_news",
                        lambda *a, **kw: ([SimpleNamespace(
                            ticker="GEV", headline="Orders update", url="https://example.org/story",
                            source="Publisher", published_at="2026-09-30T19:00:00Z",
                        )], {"status": "ok"}))
    result = core_ig_qs_research.collect(
        cfg, conn, ["GEV"], refresh_sec=True, now=NOW,
    )
    assert result["coverage"]["company_facts_available"] == 1
    assert result["coverage"]["mapped_news_tickers"] == 1
    assert result["records"]["GEV"]["news"][0]["status"] == "HEADLINE_ONLY_NOT_VERIFIED"
    assert "grounded_valuation_and_forward_return" in result["records"]["GEV"]["open_gaps"]
    assert [item.get("period_end") for item in saved] == ["2026-03-31", None]
    conn.close()


def test_official_ishares_csv_is_dated_and_reconciled():
    sample = (
        "iShares Core S&P 500 ETF\n"
        'Fund Holdings as of,"Sep 29, 2026"\n'
        "Ticker,Name,Sector,Asset Class,Weight (%)\n"
        "A,Alpha,Information Technology,Equity,60\n"
        "B,Beta,Health Care,Equity,40\n"
    )
    parsed = core_ig_qs_research.parse_ishares_holdings("IVV", sample, now=NOW)
    assert parsed["holding_count"] == 2
    assert parsed["sector_weights_pct"]["Health Care"] == 40
    assert parsed["top_10_pct"] == 100


def test_current_ishares_schema_uses_market_weight_not_derivative_notional():
    sample = (
        "iShares Core S&P 500 ETF\n"
        'Fund Holdings as of,"Sep 29, 2026"\n'
        "Ticker,Name,Sector,Asset Class,Market Weight,Notional Weight\n"
        "A,Alpha,Information Technology,Equity,99,97\n"
        "F,Futures,Cash and/or Derivatives,Futures,1,10\n"
    )
    parsed = core_ig_qs_research.parse_ishares_holdings("IVV", sample, now=NOW)
    assert parsed["weight_sum_pct"] == 100
    assert parsed["sector_weights_pct"]["Information Technology"] == 99


def test_official_csv_rejects_wrong_fund_and_stale_date():
    import pytest

    sample = (
        "iShares Core S&P 500 ETF\n"
        'Fund Holdings as of,"Sep 01, 2026"\n'
        "Ticker,Name,Sector,Asset Class,Weight (%)\n"
        "A,Alpha,Information Technology,Equity,100\n"
    )
    with pytest.raises(ValueError, match="unexpected"):
        core_ig_qs_research.parse_ishares_holdings("SGOV", sample, now=NOW)
    with pytest.raises(ValueError, match="stale"):
        core_ig_qs_research.parse_ishares_holdings("IVV", sample, now=NOW)


def test_official_vanguard_holdings_json_is_dated_and_reconciled():
    payload = {"holdingDetails": {
        "asOfDate": "08/31/2026",
        "equityHoldings": [
            {"ticker": "AAA", "securityLongDescription": "Alpha", "marketValuePercentage": "60.00%"},
            {"ticker": "BBB", "securityLongDescription": "Beta", "marketValuePercentage": "37.32%"},
        ],
        "shortTermReservesHoldings": [
            {"ticker": "USD", "securityLongDescription": "Cash", "marketValuePercentage": "0.00%"},
        ],
        "derivativeHoldings": [],
    }}
    parsed = core_ig_qs_research.parse_vanguard_holdings("VEA", payload, now=NOW)
    assert parsed["scope"] == "FULL_HOLDINGS"
    assert parsed["holding_count"] == 3
    assert parsed["weight_sum_pct"] == 97.32
    assert parsed["top_10"][0]["ticker"] == "AAA"


def test_first_trust_and_state_street_holdings_are_dated_and_scoped():
    first_trust = """<html><body>Holdings of the Fund as of 9/30/2026
      <table><tr><th>Security Name</th><th>Identifier</th><th>CUSIP</th>
      <th>Classification</th><th>Shares / Quantity</th><th>Market Value</th><th>Weighting</th></tr>
      <tr><td>Alpha Corp</td><td>AAA</td><td>1</td><td>Technology</td><td>10</td><td>60</td><td>60.00%</td></tr>
      <tr><td>Beta Corp</td><td>BBB</td><td>2</td><td>Technology</td><td>10</td><td>40</td><td>40.00%</td></tr>
      </table></body></html>"""
    full = core_ig_qs_research.parse_first_trust_holdings("CIBR", first_trust, now=NOW)
    assert full["scope"] == "FULL_HOLDINGS"
    assert full["weight_sum_pct"] == 100

    rows = "".join(
        f"<tr><td>Company {i}</td><td>1</td><td>{20-i}%</td></tr>" for i in range(1, 11)
    )
    ssga = f"""<html><body><h2>Fund Top Holdings as of Sep 30 2026</h2>
      <table><tr><th>Name</th><th>Shares Held</th><th>Weight</th></tr>{rows}</table>
      </body></html>"""
    top = core_ig_qs_research.parse_ssga_top_holdings("XLV", ssga, now=NOW)
    assert top["scope"] == "ISSUER_TOP_HOLDINGS_ONLY"
    assert len(top["top_holdings"]) == 10


def test_shadow_cash_scenario_and_research_cannot_make_unverified_buy(monkeypatch):
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    quote = SimpleNamespace(ok=True, price=100, market_as_of="2026-09-30",
                            drawdown_pct=0, source="alpaca", feed="iex")
    provider = SimpleNamespace(get_quotes=lambda *a, **kw: {
        ticker: quote for ticker in cfg.strategy["core_ig_qs"]["targets"]
    })
    monkeypatch.setattr(core_ig_qs_research, "collect", lambda *a, **kw: {
        "records": {ticker: {"sources": [{"type": "SEC_COMPANY_FACTS"}]}
                    for ticker in cfg.strategy["core_ig_qs"]["targets"]},
        "coverage": {"company_facts_available": 12}, "source_errors": {},
    })
    result = core_ig_qs.run_shadow(cfg, conn, provider, persist=False,
                                   research=True, available_usd=200)
    assert result["budget_basis"] == "APPROVED_MONTHLY_CONTRIBUTION_NOT_BROKER_FILL"
    assert result["available_usd"] == 200
    assert all(row["shadow_candidate"] is None for row in result["decisions"])
    assert all(row["action"] == "WATCH" for row in result["decisions"])
    conn.close()


def test_agent_research_uses_bounded_gateway_without_capital_approval(monkeypatch):
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    calls = []
    planner_payloads = []

    class Runner:
        def run(self, **kwargs):
            assert kwargs["schema_model"].__name__ == "CoreIGQSResearchPlanOutput"
            assert kwargs["max_tokens"] >= 1400
            planner_payloads.append(kwargs["payload"])
            return SimpleNamespace(ok=True, status="ok", data={
                "ticker": "GEV", "unresolved_gaps": ["valuation"],
                "research_requests": [{
                    "question": "What was GEV's latest official guidance?",
                    "reason": "Needed to assess the thesis", "category": "financials",
                    "missing_fields": ["guidance"], "priority": "HIGH",
                }],
            })

    class Gateway:
        def resolve_agent_requests(self, ticker, bundle, **kwargs):
            calls.append((ticker, bundle, kwargs))
            return {"status": "ENRICHED", "pages_reviewed": 1,
                    "evidence": [{"evidence_id": "verified-1"}],
                    "documents": [{"url": "https://www.sec.gov/example",
                                   "published_at": "2026-07-20", "status": "VERIFIED"}]}

    filing_seeds = [{"url": "https://www.sec.gov/Archives/edgar/data/1/latest.htm",
                     "filed_at": "2026-08-03"}]
    monkeypatch.setattr(core_ig_qs_research, "_official_filing_seeds",
                        lambda *a: (filing_seeds, None))
    core_ig_qs.record_observed_values(
        cfg, conn, {"GEV": 25.55}, observed_at=NOW.isoformat(),
        source="user screenshot",
    )
    core_ig_qs.reconcile_position(
        cfg, conn, "GEV", 0.02587846, 966.05, "user screenshot quantity/cost",
    )
    result = core_ig_qs_research.agent_research(
        cfg, conn, "GEV", {"kind": "EQUITY", "open_gaps": ["valuation"]},
        runner=Runner(), gateway_service=Gateway(),
    )
    assert calls[0][0] == "GEV"
    assert calls[0][2]["mode"] == "CORE_MANUAL_DEEP"
    assert len(calls[0][2]["requests_"]) == 1
    context = planner_payloads[0]["portfolio_context"]
    assert context["strategic_target_pct"] == 6
    assert context["reported_position"]["shares"] == 0.02587846
    assert context["reported_position"]["average_cost_usd"] == 966.05
    assert context["cash_balance_known"] is False
    assert context["full_portfolio_weights_available"] is False
    assert planner_payloads[0]["official_filing_documents"] == filing_seeds
    assert calls[0][1]["research_seed_urls"] == [filing_seeds[0]["url"]]
    assert result["evidence_ids"] == ["verified-1"]
    assert result["capital_status"] == "WATCH_ONLY"
    conn.close()


def test_agent_research_wrong_ticker_does_not_call_gateway(monkeypatch):
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)

    class Runner:
        def run(self, **kwargs):
            return SimpleNamespace(ok=True, status="ok", data={
                "ticker": "AVGO", "research_requests": [{"question": "Anything?"}],
            })

    class Gateway:
        def resolve_agent_requests(self, *args, **kwargs):
            raise AssertionError("wrong ticker reached the gateway")

    monkeypatch.setattr(core_ig_qs_research, "_official_filing_seeds",
                        lambda *a: ([], None))
    result = core_ig_qs_research.agent_research(
        cfg, conn, "GEV", {"kind": "EQUITY", "open_gaps": []},
        runner=Runner(), gateway_service=Gateway(),
    )
    assert result["status"] == "AGENT_TICKER_MISMATCH"
    assert result["capital_status"] == "WATCH_ONLY"
    conn.close()


def test_agent_empty_plan_uses_one_gateway_round(monkeypatch):
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    calls = []

    class Runner:
        def run(self, **kwargs):
            return SimpleNamespace(ok=True, status="ok", data={
                "ticker": "GEV", "research_requests": [],
                "unresolved_gaps": ["grounded_valuation_and_forward_return"],
            })

    class Gateway:
        def enrich(self, ticker, bundle, **kwargs):
            calls.append((ticker, kwargs))
            return {"status": "INSUFFICIENT", "pages_reviewed": 1,
                    "evidence": [], "documents": []}

    monkeypatch.setattr(core_ig_qs_research.web_research_gateway, "gateway",
                        lambda *a: Gateway())
    monkeypatch.setattr(core_ig_qs_research, "_official_filing_seeds",
                        lambda *a: ([], None))
    result = core_ig_qs_research.agent_research(
        cfg, conn, "GEV", {"kind": "EQUITY", "open_gaps": ["valuation"]},
        runner=Runner(),
    )
    assert len(calls) == 1
    assert result["status"] == "PLANNER_EMPTY_FALLBACK_INSUFFICIENT"
    assert result["capital_status"] == "WATCH_ONLY"
    conn.close()


def test_agent_truncated_plan_falls_back_to_bounded_gateway(monkeypatch):
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    calls = []

    class Runner:
        def run(self, **kwargs):
            return SimpleNamespace(ok=False, status="truncated", data=None)

    class Gateway:
        def enrich(self, ticker, bundle, **kwargs):
            calls.append((ticker, bundle, kwargs))
            return {"status": "ENRICHED", "pages_reviewed": 2,
                    "evidence": [{"evidence_id": "sec-current-1"}],
                    "documents": []}

    monkeypatch.setattr(core_ig_qs_research.web_research_gateway, "gateway",
                        lambda *a: Gateway())
    seeds = [{"url": "https://www.sec.gov/Archives/edgar/data/1/q2.htm",
              "filed_at": "2026-08-03"}]
    monkeypatch.setattr(core_ig_qs_research, "_official_filing_seeds",
                        lambda *a: (seeds, None))
    result = core_ig_qs_research.agent_research(
        cfg, conn, "BWXT", {"kind": "EQUITY", "open_gaps": ["latest_quarter"]},
        runner=Runner(),
    )

    assert len(calls) == 1
    assert calls[0][1]["research_seed_urls"] == [seeds[0]["url"]]
    assert result["status"] == "PLANNER_TRUNCATED_FALLBACK_ENRICHED"
    assert result["agent_status"] == "truncated"
    assert result["evidence_ids"] == ["sec-current-1"]
    assert result["capital_status"] == "WATCH_ONLY"
    conn.close()


def test_research_plan_accepts_all_material_filing_fields():
    from services.agent_schemas import CoreIGQSResearchPlanOutput

    result = CoreIGQSResearchPlanOutput.model_validate({
        "ticker": "BWXT",
        "research_requests": [{
            "question": "Extract latest quarter",
            "reason": "The company facts endpoint is behind the latest filing.",
            "category": "financials",
            "missing_fields": ["revenue", "net_income", "operating_cash_flow",
                               "capex", "debt", "cash"],
            "priority": "HIGH",
        }],
        "unresolved_gaps": [],
    })
    assert len(result.research_requests[0].missing_fields) == 6


def test_official_filing_seeds_use_dated_sec_documents(monkeypatch):
    filing = core_ig_qs_research.sec_filings.SecFiling
    rows = [
        filing("GEV", "0001996810", "GE Vernova", "10-Q",
               "0001996810-26-000030", "2026-07-20", "https://www.sec.gov/index",
               "report.htm"),
        filing("GEV", "0001996810", "GE Vernova", "8-K",
               "0001996810-26-000040", "2026-09-20", "https://www.sec.gov/index",
               "press.htm"),
        filing("GEV", "0001996810", "GE Vernova", "8-K",
               "0001996810-26-000050", "2026-10-01", "https://www.sec.gov/index",
               "future.htm"),
    ]
    monkeypatch.setattr(core_ig_qs_research.sec_filings, "recent_company_filings",
                        lambda *a, **kw: rows)
    monkeypatch.setattr(core_ig_qs_research.web_research_gateway,
                        "safe_public_url", lambda *_: True)
    seeds, error = core_ig_qs_research._official_filing_seeds(
        SimpleNamespace(sec_contact_email="team@example.org"), "GEV", now=NOW,
    )
    assert error is None
    assert len(seeds) == 2
    assert all(item["url"].startswith("https://www.sec.gov/Archives/")
               for item in seeds)
    assert {item["filed_at"] for item in seeds} == {"2026-07-20", "2026-09-20"}


def test_official_filing_seed_prefers_earnings_exhibit_over_8k_wrapper(monkeypatch):
    filing = core_ig_qs_research.sec_filings.SecFiling
    rows = [
        filing("AVGO", "0001730168", "Broadcom", "10-Q", "q", "2026-09-10",
               "https://www.sec.gov/index", "avgo-20260802.htm"),
        filing("AVGO", "0001730168", "Broadcom", "8-K", "k", "2026-09-02",
               "https://www.sec.gov/index", "avgo-20260902.htm"),
    ]
    monkeypatch.setattr(core_ig_qs_research.sec_filings, "recent_company_filings",
                        lambda *a, **kw: rows)
    monkeypatch.setattr(core_ig_qs_research.sec_filings, "filing_directory_items",
                        lambda *a, **kw: [
                            {"name": "avgo-20260902.htm", "size": 2000},
                            {"name": "exhibit991-earnings.htm", "size": 10000},
                        ])
    monkeypatch.setattr(core_ig_qs_research.web_research_gateway,
                        "safe_public_url", lambda *_: True)
    seeds, error = core_ig_qs_research._official_filing_seeds(
        SimpleNamespace(sec_contact_email="team@example.org"), "AVGO", now=NOW,
    )
    assert error is None
    assert any(item["url"].endswith("/exhibit991-earnings.htm") for item in seeds)


def test_official_filing_seeds_include_foreign_issuer_6k_results_and_sales(monkeypatch):
    filing = core_ig_qs_research.sec_filings.SecFiling
    rows = [
        filing("TSM", "0001046179", "TSMC", "6-K", "a", "2026-09-24",
               "https://www.sec.gov/index", "tsm-monthend6kx20260924.htm"),
        filing("TSM", "0001046179", "TSMC", "6-K", "b", "2026-09-10",
               "https://www.sec.gov/index", "tsm-revenue20260910.htm"),
        filing("TSM", "0001046179", "TSMC", "6-K", "c", "2026-07-16",
               "https://www.sec.gov/index", "tsm-20260716x6k.htm"),
    ]
    monkeypatch.setattr(core_ig_qs_research.sec_filings, "recent_company_filings",
                        lambda *a, **kw: rows)
    monkeypatch.setattr(core_ig_qs_research.web_research_gateway,
                        "safe_public_url", lambda *_: True)
    seeds, error = core_ig_qs_research._official_filing_seeds(
        SimpleNamespace(sec_contact_email="team@example.org"), "TSM", now=NOW,
    )
    assert error is None
    assert [item["filed_at"] for item in seeds] == ["2026-09-10", "2026-07-16"]


def test_daily_research_rotates_and_does_not_repeat_same_day():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    records = {ticker: {"open_gaps": ["valuation"]} for ticker in ("GEV", "AVGO")}
    assert core_ig_qs_research.next_daily_equity(
        cfg, conn, records, today="2026-09-30",
    ) == "AVGO"
    conn.execute(
        "INSERT INTO agent_runs (created_at,agent_name,job_name,ticker,model,status) "
        "VALUES (?,?,?,?,?,?)",
        ("2026-09-30T16:45:00", "core_ig_qs_research_planner",
         "core_ig_qs_shadow", "AVGO", "test-model", "ok"),
    )
    conn.commit()
    assert core_ig_qs_research.next_daily_equity(
        cfg, conn, records, today="2026-09-30",
    ) is None
    assert core_ig_qs_research.next_daily_equity(
        cfg, conn, records, today="2026-10-01",
    ) == "GEV"
    conn.close()


def test_daily_research_includes_new_core_funds():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    try:
        db.init_db(conn)
        records = {"CIBR": {"open_gaps": ["dated_issuer_holdings"]}}
        assert core_ig_qs_research.next_daily_equity(
            cfg, conn, records, today="2026-10-01",
        ) == "CIBR"
    finally:
        conn.close()


def test_daily_research_bootstraps_missing_assessment_before_refreshing_old_one():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    try:
        db.init_db(conn)
        core_ig_qs.ensure_schema(conn)
        core_ig_qs.save_assessment(conn, "RSST", {
            "capital_readiness": "WATCH", "thesis_status": "THESIS_INTACT",
        }, assessed_at="2026-09-29T16:00:00+00:00")
        records = {
            "RSST": {"open_gaps": ["valuation"]},
            "BWXT": {"open_gaps": ["guidance"]},
        }
        selected = core_ig_qs_research.next_daily_equities(
            cfg, conn, records, limit=1, today="2026-09-30",
        )
        assert selected == ["BWXT"]
    finally:
        conn.close()


def test_scheduler_records_one_shadow_agent_round_without_telegram(
        monkeypatch, tmp_path):
    import json
    from services import agent_runner, scheduler

    cfg = Config(load_env=False)
    cfg.db_path = str(tmp_path / "ig-qs-schedule.db")
    monkeypatch.setattr(cfg, "is_telegram_ready", lambda: False)
    monkeypatch.setattr(scheduler, "PriceProvider", lambda *a, **kw: object())
    monkeypatch.setattr(core_ig_qs, "run_shadow", lambda *a, **kw: {
        "decisions": [{"shadow_candidate": None}], "state": "SHADOW",
        "journal_qa_count": 21,
        "price_coverage": {"AVGO": {"available": True}},
        "research": {"records": {"AVGO": {"open_gaps": ["valuation"]}},
                     "coverage": {"company_facts_available": 1},
                     "source_errors": {}},
    })
    monkeypatch.setattr(core_ig_qs_research, "next_daily_equity",
                        lambda *a, **kw: "AVGO")
    monkeypatch.setattr(core_ig_qs_research, "agent_research",
                        lambda *a, **kw: {"status": "FOUND",
                                            "evidence_ids": ["ev1"],
                                            "capital_status": "WATCH_ONLY"})
    monkeypatch.setattr(agent_runner, "AgentRunner", lambda *a, **kw: object())

    scheduler._safe_core_ig_qs_shadow_job(cfg)

    conn = db.connect(cfg.db_path)
    row = conn.execute(
        "SELECT agent_calls,telegram_sends,metadata_json FROM scheduler_job_health "
        "WHERE job_name='core_ig_qs_shadow'",
    ).fetchone()
    metadata = json.loads(row["metadata_json"])
    assert row["agent_calls"] == 1
    assert row["telegram_sends"] == 0
    assert metadata["agent_research_status"] == "FOUND"
    assert metadata["agent_evidence_count"] == 1
    conn.close()


def test_cash_only_monthly_core_plan_is_not_sent_to_telegram(monkeypatch, tmp_path):
    from services import digest, scheduler

    cfg = Config(load_env=False)
    cfg.db_path = str(tmp_path / "monthly-core.db")
    cfg.telegram_token = "test-token"
    cfg.allowed_chat_id = 123
    monkeypatch.setattr(scheduler, "PriceProvider", lambda *a, **kw: object())
    monkeypatch.setattr(core_ig_qs_research, "next_daily_equity",
                        lambda *a, **kw: None)
    monkeypatch.setattr(core_ig_qs, "run_shadow", lambda *a, **kw: {
        "decisions": [{"ticker": "SGOV", "action": "WATCH", "price": 100.5,
                       "price_as_of": datetime.now(timezone.utc).isoformat(),
                       "data_gaps": [], "shadow_candidate": None,
                       "proposed_tranche_usd": 0}],
        "state": "ACTIVE_RESEARCH", "journal_qa_count": 22,
        "price_coverage": {"SGOV": {"available": True}},
        "research": {"records": {"SGOV": {"fund_holdings": {
            "as_of": "2026-09-30", "source_url": "https://www.ishares.com/holdings.csv",
        }}}, "coverage": {}, "source_errors": {}},
    })
    sent = []
    monkeypatch.setattr(digest, "send_to_telegram",
                        lambda token, chat, message: sent.append(message) or True)

    scheduler._safe_core_ig_qs_shadow_job(cfg)
    scheduler._safe_core_ig_qs_shadow_job(cfg)

    assert sent == []
    conn = db.connect(cfg.db_path)
    try:
        row = conn.execute(
            "SELECT telegram_sends FROM scheduler_job_health "
            "WHERE job_name='core_ig_qs_shadow'",
        ).fetchone()
        assert row["telegram_sends"] == 0
    finally:
        conn.close()


def test_core_daily_review_sends_only_for_a_qualified_manual_add(monkeypatch, tmp_path):
    from services import digest, scheduler

    cfg = Config(load_env=False)
    cfg.db_path = str(tmp_path / "monthly-core-add.db")
    cfg.telegram_token = "test-token"
    cfg.allowed_chat_id = 123
    monkeypatch.setattr(scheduler, "PriceProvider", lambda *a, **kw: object())
    monkeypatch.setattr(core_ig_qs_research, "next_daily_equity",
                        lambda *a, **kw: None)
    monkeypatch.setattr(core_ig_qs, "run_shadow", lambda *a, **kw: {
        "decisions": [{"ticker": "VEA", "action": "SMALL ADD", "price": 70.0,
                       "price_as_of": datetime.now(timezone.utc).isoformat(),
                       "data_gaps": [], "blocking_data_gaps": [],
                       "shadow_candidate": None, "proposed_tranche_usd": 40,
                       "opportunity_score": 80}],
        "state": "ACTIVE_RESEARCH", "journal_qa_count": 22,
        "price_coverage": {"VEA": {"available": True}},
        "research": {"records": {}, "coverage": {}, "source_errors": {}},
    })
    sent = []
    monkeypatch.setattr(digest, "send_to_telegram",
                        lambda token, chat, message: sent.append(message) or True)

    scheduler._safe_core_ig_qs_shadow_job(cfg)
    scheduler._safe_core_ig_qs_shadow_job(cfg)

    assert len(sent) == 1
    assert "VEA" in sent[0]
    assert "manual only" in sent[0]


def test_core_scheduled_failure_warns_once_in_telegram(monkeypatch):
    from services import digest, scheduler

    cfg = Config(load_env=False)
    cfg.telegram_token = "test-token"
    cfg.allowed_chat_id = 123
    conn = db.connect(":memory:")
    db.init_db(conn)
    messages = []
    monkeypatch.setattr(digest, "send_to_telegram",
                        lambda token, chat, message: messages.append(message) or True)
    scheduler._notify_core_failure_once(cfg, conn, "shadow")
    scheduler._notify_core_failure_once(cfg, conn, "shadow")
    assert len(messages) == 1
    assert "No new CORE buy has been validated" in messages[0]
    conn.close()
