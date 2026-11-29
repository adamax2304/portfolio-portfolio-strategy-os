from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.config import Config
from services import business_change as bc, db


NOW = datetime(2026, 8, 12, 14, 0, tzinfo=timezone.utc)


def _snapshot(ticker="CASE", **metrics):
    return bc.normalize_document(ticker, {
        "source": "Company IR", "source_tier": "official", "form": "6-K",
        "published_at": NOW.isoformat(), "period_end": "2026-06-30",
        "metrics": metrics,
    }, now=NOW)


def _quote(**overrides):
    values = {
        "ok": True, "return_20d_pct": -12.0, "forward_pe": 17.0,
        "market_cap": 5_000_000_000, "avg_dollar_volume": 10_000_000,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _cfg():
    return Config(load_env=False).opportunity_discovery_v3_cfg


def _revenue_snapshot(ticker, period, growth, *, filed="2026-08-04"):
    return bc.normalize_document(ticker, {
        "source": "SEC Company Facts", "source_tier": "official", "form": "10-Q",
        "published_at": filed, "period_end": period,
        "metrics": {"group_revenue": 7_000_000_000,
                    "group_revenue_growth_yoy": growth},
    }, now=datetime(2026, 10, 1, tzinfo=timezone.utc))


def test_bkng_comparative_filing_cannot_promote_historical_revenue_inflection():
    latest = _revenue_snapshot("BKNG", "2026-06-30", 8.1)
    prior = _revenue_snapshot("BKNG", "2025-06-30", 16.0)
    older = _revenue_snapshot("BKNG", "2024-06-30", 7.3)

    historical = bc.detect_triggers(prior, [older], _cfg())
    state = bc.evaluate_discovery(
        ticker="BKNG", snapshots=[latest, prior, older], quote=_quote(),
        cfg=_cfg(), as_of=datetime(2026, 10, 1, tzinfo=timezone.utc),
    )

    assert any(row["class"] == "REVENUE_INFLECTION" for row in historical["triggers"])
    assert "REVENUE_INFLECTION" not in {row["class"] for row in state["triggers"]}
    assert state["latest_reported_period"] == "2026-06-30"
    assert state["revenue_growth_trend"]["state"] == "DECELERATING"
    assert [row["fiscal_period"] for row in state["revenue_growth_trend"]["observations"]] == [
        "2026-06-30", "2025-06-30", "2024-06-30",
    ]


def test_undated_release_noise_cannot_hide_latest_reported_quarter():
    latest = _revenue_snapshot("CASE", "2026-06-30", 8.1)
    prior = _revenue_snapshot("CASE", "2025-06-30", 16.0)
    older = _revenue_snapshot("CASE", "2024-06-30", 7.3)
    noise = [bc.normalize_document("CASE", {
        "source": "Company IR", "source_tier": "official", "form": "8-K",
        "published_at": f"2026-09-{day:02d}",
        "metrics": {"strategic_investment": {"status": "announced"}},
    }, now=datetime(2026, 10, 1, tzinfo=timezone.utc)) for day in range(1, 11)]
    state = bc.evaluate_discovery(
        ticker="CASE", snapshots=[*noise, latest, prior, older],
        quote=_quote(), cfg=_cfg(),
        as_of=datetime(2026, 10, 1, tzinfo=timezone.utc),
    )
    assert state["latest_reported_period"] == "2026-06-30"
    assert state["revenue_growth_trend"]["state"] == "DECELERATING"
    assert "REVENUE_INFLECTION" not in {row["class"] for row in state["triggers"]}


def test_current_revenue_inflection_retains_period_and_source_metadata():
    rows = [
        _revenue_snapshot("GROW", "2026-06-30", 25.0),
        _revenue_snapshot("GROW", "2025-06-30", 16.0),
        _revenue_snapshot("GROW", "2024-06-30", 7.3),
    ]
    state = bc.evaluate_discovery(
        ticker="GROW", snapshots=rows, quote=_quote(), cfg=_cfg(),
        as_of=datetime(2026, 10, 1, tzinfo=timezone.utc),
    )

    trigger = next(row for row in state["triggers"] if row["class"] == "REVENUE_INFLECTION")
    assert trigger["fiscal_period"] == "2026-06-30"
    assert trigger["filing_date"] == "2026-08-04"
    assert trigger["growth_history"][0]["growth_value"] == 25.0


def test_nokia_business_leads_consensus_golden_case_reaches_research_now():
    snapshot = _snapshot(
        "NOK", group_revenue=22_000, group_revenue_growth_yoy=8,
        segments=[
            {"segment_name": "AI and Cloud", "segment_growth_yoy": 105,
             "segment_revenue": 1_800},
            {"segment_name": "Optical", "segment_growth_yoy": 32,
             "segment_revenue": 3_000},
            {"segment_name": "IP Networks", "segment_growth_yoy": 24,
             "segment_revenue": 2_400},
        ],
        orders={"growth_yoy": 80, "value": 4_000, "prior": 2_220,
                "revenue_ratio": .18},
        customer_mix={"emerging_growth_pct": 92},
        legacy_end_markets=["telecom operators"],
        emerging_end_markets=["AI", "cloud", "hyperscaler"],
        incremental_growth_driver="AI/cloud customers",
        transformation={"name": "Infinera", "revenue_share_pct": 22},
    )
    state = bc.evaluate_discovery(
        ticker="NOK", snapshots=[snapshot],
        expectation={"components": {"expectation_change": 12},
                     "expectation_momentum": .95},
        quote=_quote(), cfg=_cfg(),
    )
    classes = {row["class"] for row in state["triggers"]}
    assert {"SEGMENT_INFLECTION", "ORDER_INFLECTION", "CUSTOMER_MIX_SHIFT",
            "END_MARKET_SHIFT", "M&A_TRANSFORMATION"} <= classes
    assert state["discovery_stage"] == bc.STAGE_BUSINESS_LEADS
    assert state["decision"] == bc.RESEARCH_NOW
    assert state["discovery_priority"] >= 58


def test_newer_empty_headline_does_not_hide_numerical_business_inflection():
    filing = _snapshot(
        "NOK", group_revenue=1_000, group_revenue_growth_yoy=5,
        segments=[{"segment_name": "AI Cloud", "segment_growth_yoy": 90,
                   "segment_revenue": 120}],
    )
    headline = bc.normalize_document("NOK", {
        "source": "trusted media", "source_tier": "trusted",
        "published_at": "2026-08-12T15:00:00+00:00",
        "headline": "Nokia shares move in active trading",
    }, now=NOW)

    state = bc.evaluate_discovery(
        ticker="NOK", snapshots=[headline, filing], quote=_quote(), cfg=_cfg()
    )

    assert "SEGMENT_INFLECTION" in {row["class"] for row in state["triggers"]}
    assert state["decision"] == bc.RESEARCH_NOW


def test_older_contraction_is_history_not_simultaneous_negative_reset():
    latest = _snapshot(
        "CYCLE", group_revenue_growth_yoy=22,
        segments=[{"segment_name": "Data Center", "segment_growth_yoy": 80}],
    )
    older = bc.normalize_document("CYCLE", {
        "source": "Company IR", "source_tier": "official", "form": "10-Q",
        "published_at": "2026-05-01T12:00:00+00:00", "period_end": "2026-03-31",
        "metrics": {
            "group_revenue_growth_yoy": -38,
            "segments": [{"segment_name": "Consumer", "segment_growth_yoy": -32}],
        },
    }, now=NOW)

    state = bc.evaluate_discovery(
        ticker="CYCLE", snapshots=[latest, older], quote=_quote(), cfg=_cfg()
    )

    assert state["decision"] == bc.RESEARCH_NOW
    assert state["discovery_stage"] != bc.STAGE_NEGATIVE_RESET
    assert "REVENUE_DECLINE" not in {row["class"] for row in state["triggers"]}


def test_ahco_negative_reset_is_risk_review_not_early_discovery():
    snapshot = _snapshot(
        "AHCO", group_revenue_growth_yoy=-8,
        segments=[{"segment_name": "Core", "segment_growth_yoy": -28}],
        guidance={"status": "CUT", "old_midpoint": 100, "new_midpoint": 72},
        margin={"previous_pct": 14, "current_pct": 8},
        event_type="fundamental_reset",
    )
    state = bc.evaluate_discovery(
        ticker="AHCO", snapshots=[snapshot], quote=_quote(return_20d_pct=-45), cfg=_cfg()
    )
    assert state["decision"] == bc.RISK_REVIEW
    assert state["discovery_stage"] == bc.STAGE_NEGATIVE_RESET
    assert state["company_quality_floor"] == "BLOCK"


def test_tiny_segment_growth_receives_materiality_penalty():
    snapshot = _snapshot(
        group_revenue=1_000_000, group_revenue_growth_yoy=5,
        segments=[{"segment_name": "Tiny AI", "segment_growth_yoy": 100,
                   "segment_revenue": 5_000}],
    )
    trigger = bc.detect_triggers(snapshot, [], _cfg())["triggers"][0]
    assert trigger["class"] == "SEGMENT_INFLECTION"
    assert trigger["materiality_pct"] == pytest.approx(.5)
    assert trigger["score"] < 55


def test_backlog_near_zero_base_is_penalized():
    snapshot = _snapshot(
        group_revenue=1_000_000, group_revenue_growth_yoy=8,
        backlog={"growth_yoy": 150, "current": 12_500, "prior": 5_000},
    )
    trigger = next(row for row in bc.detect_triggers(snapshot, [], _cfg())["triggers"]
                   if row["class"] == "BACKLOG_INFLECTION")
    assert trigger["base_effect_penalty"] is True
    assert trigger["score"] < 65


def test_capacity_language_without_economic_support_is_only_possible():
    snapshot = bc.normalize_document("CASE", {
        "source": "Company IR", "source_tier": "official",
        "published_at": NOW.isoformat(),
        "text": "Demand is strong and we remain capacity constrained.",
    }, now=NOW)
    result = bc.detect_triggers(snapshot, [], _cfg())
    assert "CAPACITY_CONSTRAINT" not in {row["class"] for row in result["triggers"]}
    assert "capacity_economic_confirmation" in result["data_gaps"]


def test_capacity_with_orders_is_confirmed():
    snapshot = _snapshot(
        orders={"growth_yoy": 75},
        supporting_language=["capacity constrained", "expanding capacity"],
    )
    trigger = next(row for row in bc.detect_triggers(snapshot, [], _cfg())["triggers"]
                   if row["class"] == "CAPACITY_CONSTRAINT")
    assert trigger["status"] == "CONFIRMED"


def test_earnings_revenue_language_without_fiscal_period_is_not_current_inflection():
    positive = bc.normalize_document("UP", {
        "source": "SEC EDGAR", "source_tier": "official", "form": "8-K",
        "published_at": NOW.isoformat(),
        "excerpt": "Consolidated revenue was $167.3 million, up 47.4% year over year.",
    }, now=NOW)
    negative = bc.normalize_document("DOWN", {
        "source": "SEC EDGAR", "source_tier": "official", "form": "6-K",
        "published_at": NOW.isoformat(),
        "excerpt": "Total revenues for the quarter were $11.8 million, down 33.4% year over year.",
    }, now=NOW)

    up = bc.detect_triggers(positive, [], _cfg())
    down = bc.detect_triggers(negative, [], _cfg())
    assert "REVENUE_INFLECTION" not in {row["class"] for row in up["triggers"]}
    assert "REVENUE_DECLINE" not in {row["class"] for row in down["triggers"]}
    assert "revenue_growth:fiscal_period_unavailable" in up["data_gaps"]


def test_orders_lead_revenue_and_reiterated_guidance_marks_revision_lag():
    snapshot = _snapshot(
        group_revenue_growth_yoy=15, orders={"growth_yoy": 80},
        guidance={"status": "REITERATED"},
    )
    triggers = bc.detect_triggers(snapshot, [], _cfg())["triggers"]
    order = next(row for row in triggers if row["class"] == "ORDER_INFLECTION")
    guidance = next(row for row in triggers if row["class"] == "GUIDANCE_CHANGE")
    assert order["leading_revenue"] is True
    assert guidance["tag"] == "FUNDAMENTALS_LEADING_GUIDANCE"


def test_margin_and_fcf_derivatives_are_directional():
    previous = _snapshot(margin={"current_pct": 10}, fcf={"value": -5})
    current = _snapshot(margin={"current_pct": 14}, fcf={"value": 12})
    classes = {row["class"] for row in
               bc.detect_triggers(current, [previous], _cfg())["triggers"]}
    assert {"MARGIN_INFLECTION", "FCF_INFLECTION"} <= classes


def test_analyst_breadth_values_independent_firms_over_one_large_target():
    rows = [
        {"institution": "A", "price_target_change_pct": 10, "action": "upgrade"},
        {"institution": "B", "price_target_change_pct": 12, "action": "upgrade"},
        {"institution": "C", "price_target_change_pct": 9, "action": "upgrade"},
        {"institution": "D", "price_target_change_pct": -4, "action": "downgrade"},
    ]
    result = bc.analyst_revision_breadth(rows)
    assert result["unique_firms"] == 4
    assert result["net_revision_breadth"] == 2
    assert result["median_revision_pct"] == pytest.approx(9.5)


def test_revision_acceleration_uses_all_windows():
    revisions = {"periods": {
        "7": {"eps_pct": 6}, "30": {"eps_pct": 5},
        "60": {"eps_pct": 3}, "90": {"eps_pct": 2},
    }}
    result = bc.revision_acceleration(revisions)
    assert result["accelerating"] is True
    assert result["acceleration"] == 4


def test_consensus_dispersion_is_context_not_direction():
    result = bc.consensus_dispersion(
        {"fy1": {"eps": 2, "eps_low": 1, "eps_high": 3}},
        {"mean": 10, "low": 5, "high": 16},
    )
    assert result["eps_dispersion_pct"] == 100
    assert result["target_dispersion_pct"] == 110


def test_analyst_target_after_stock_already_rallied_does_not_create_research():
    state = bc.evaluate_discovery(
        ticker="LATE", snapshots=[],
        expectation={"components": {"expectation_change": 80},
                     "expectation_momentum": 20},
        quote=_quote(return_20d_pct=150), cfg=_cfg(),
    )
    assert state["decision"] == bc.IGNORE
    assert state["discovery_priority"] < 35


def test_social_hint_is_not_persisted_as_business_confirmation():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    states = bc.scan_universe(
        cfg, conn, ["HINT"], {"HINT": _quote()}, documents=[{
            "ticker": "HINT", "source": "social", "source_tier": "social",
            "published_at": NOW.isoformat(),
            "metrics": {"segments": [{"segment_name": "AI", "segment_growth_yoy": 200}],
                        "group_revenue_growth_yoy": 5},
        }], now=NOW,
    )
    assert states["HINT"]["decision"] == bc.IGNORE
    assert conn.execute("SELECT COUNT(*) FROM business_change_snapshots").fetchone()[0] == 0


def test_global_sec_discovery_is_bounded_and_opportunity_only(monkeypatch):
    cfg = Config(load_env=False)
    cfg.strategy["opportunity_discovery_v3"]["global_sec_discovery"]["candidate_limit"] = 2
    filings = [SimpleNamespace(
        ticker=ticker, form="10-Q", filed_at=NOW.isoformat(),
        index_url=f"https://sec.test/{ticker}", company=f"{ticker} Corp",
        accession=f"acc-{ticker}",
    ) for ticker in ("ONE", "TWO", "THREE")]
    from services import sec_filings
    monkeypatch.setattr(
        sec_filings, "filing_excerpt",
        lambda *args, **kwargs: "Company revenue grew 8%. Cloud segment revenue grew 70%.",
    )

    result = bc.collect_recent_sec_documents(cfg, filings=filings)

    assert result["tickers"] == ["ONE", "TWO"]
    assert all(row["source_tier"] == "official" for row in result["documents"])
    assert all("mode" not in row for row in result["documents"])


def test_global_sec_discovery_paginates_past_ownership_filing_front_page(monkeypatch):
    cfg = Config(load_env=False)
    sec_cfg = cfg.strategy["opportunity_discovery_v3"]["global_sec_discovery"]
    sec_cfg.update({
        "feed_count": 250, "page_size": 100, "max_pages": 3,
        "candidate_limit": 100,
    })
    calls = []
    from services import sec_filings

    def fake_latest(*args, count=100, start=0, **kwargs):
        calls.append((start, count))
        if start == 0:
            return []
        ticker = "DEEP" if start == 100 else "OLDER"
        return [SimpleNamespace(
            ticker=ticker, form="8-K", filed_at=NOW.isoformat(),
            index_url=f"https://sec.test/{ticker}", company=f"{ticker} Corp",
            accession=f"acc-{ticker}",
        )]

    monkeypatch.setattr(sec_filings, "latest_filings", fake_latest)
    monkeypatch.setattr(sec_filings, "filing_excerpt", lambda *a, **k: "Revenue grew 20%.")

    result = bc.collect_recent_sec_documents(cfg)

    assert calls == [(0, 100), (100, 100), (200, 50)]
    assert result["pages_scanned"] == 3
    assert result["tickers"] == ["DEEP", "OLDER"]
    assert result["feed_matches"] == 2
    assert result["pending"] == 0


@pytest.mark.parametrize("case_id,metrics,expected", [
    ("MTSI_MARGIN", {"margin": {"previous_pct": 18, "current_pct": 24}}, "MARGIN_INFLECTION"),
    ("FLNC_BACKLOG", {"backlog": {"growth_yoy": 70}}, "BACKLOG_INFLECTION"),
    ("CRWV_ORDERS", {"orders": {"growth_yoy": 85}}, "ORDER_INFLECTION"),
    ("LITE_SEGMENT", {"group_revenue_growth_yoy": 8, "segments": [{"segment_name": "Cloud", "segment_growth_yoy": 65}]}, "SEGMENT_INFLECTION"),
    ("HIMS_FCF", {"fcf": {"value": 20}}, "FCF_INFLECTION"),
    ("SMCI_CAPACITY", {"orders": {"growth_yoy": 70}, "supporting_language": ["capacity constrained"]}, "CAPACITY_CONSTRAINT"),
    ("LEGN_GUIDANCE", {"guidance": {"status": "RAISED"}}, "GUIDANCE_CHANGE"),
    ("MU_CONTRACT", {"contract": {"value_usd": 500_000_000}}, "CONTRACT"),
    ("NBIS_MA", {"transformation": {"revenue_share_pct": 35}}, "M&A_TRANSFORMATION"),
    ("NRGV_MIX", {"customer_mix": {"emerging_growth_pct": 60}, "group_revenue_growth_yoy": 8}, "CUSTOMER_MIX_SHIFT"),
    ("RKLB_INVEST", {"strategic_investment": {"investor": "strategic customer"}}, "STRATEGIC_INVESTMENT"),
    ("ETN_ENDMARKET", {"legacy_end_markets": ["industrial"], "emerging_end_markets": ["AI", "data center"], "incremental_growth_driver": "data center"}, "END_MARKET_SHIFT"),
    ("VRT_BACKLOG", {"backlog": {"growth_yoy": 45}}, "BACKLOG_INFLECTION"),
    ("AMKR_SEGMENT", {"group_revenue_growth_yoy": 5, "segments": [{"segment_name": "Advanced Packaging", "segment_growth_yoy": 48}]}, "SEGMENT_INFLECTION"),
    ("GEV_BOOK", {"book_to_bill": 1.4, "book_to_bill_scope": "company",
                  "book_to_bill_source_span": "Company-wide book-to-bill was 1.4"},
     "ORDER_INFLECTION"),
    ("FCX_GUIDANCE", {"guidance": {"status": "CUT"}}, "GUIDANCE_CUT"),
    ("AHCO_RESET", {"event_type": "fundamental_reset"}, "FUNDAMENTAL_RESET"),
    ("NVO_MARGIN", {"margin": {"previous_pct": 35, "current_pct": 30}}, "MARGIN_COLLAPSE"),
])
def test_multi_archetype_golden_dataset(case_id, metrics, expected):
    history = []
    if expected == "FCF_INFLECTION":
        history = [_snapshot(case_id, fcf={"value": -10})]
    result = bc.detect_triggers(_snapshot(case_id, **metrics), history, _cfg())
    assert expected in {row["class"] for row in result["triggers"]}


def test_scan_persists_snapshot_state_and_builds_internal_board():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    states = bc.scan_universe(
        cfg, conn, ["NOK"], {"NOK": _quote()}, documents=[{
            "ticker": "NOK", "source": "Company IR", "source_tier": "official",
            "published_at": NOW.isoformat(), "metrics": {
                "group_revenue": 1000, "group_revenue_growth_yoy": 5,
                "segments": [{"segment_name": "AI Cloud", "segment_growth_yoy": 90,
                              "segment_revenue": 100}],
            },
        }], now=NOW,
    )
    board = bc.discovery_board(states)
    assert conn.execute("SELECT COUNT(*) FROM business_change_snapshots").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM business_change_state").fetchone()[0] == 1
    assert board["NEW_BUSINESS_INFLECTIONS"][0]["ticker"] == "NOK"
