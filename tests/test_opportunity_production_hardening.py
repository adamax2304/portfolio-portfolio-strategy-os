from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from app.config import Config
from services import (
    agent_storage,
    agent_grounding,
    business_change,
    db,
    expectation_change,
    global_market_risk,
    opportunity_evidence,
    opportunity_replay,
    opportunity_research,
    opportunity_universe,
    sec_filings,
)
from services.agents import review_candidates
from services.agents.signal_review_agent import apply_decisions
from services.prices import Quote
from services.trade_signals import TradeSignal
from services.trade_signals import render_telegram


NOW = datetime(2026, 8, 12, 14, 0, tzinfo=timezone.utc)


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _evidence(**overrides):
    values = {
        "ticker": "NOK",
        "metric": "orders_growth",
        "scope": "company",
        "value": 80.0,
        "unit": "percent",
        "source_document": "https://example.test/nok-q2",
        "source_timestamp": "2026-07-24T06:00:00+00:00",
        "source_span": "Order intake increased by 80% year over year.",
        "now": NOW,
    }
    values.update(overrides)
    return opportunity_evidence.make_evidence(**values)


def test_company_revenue_cannot_become_fake_company_segment():
    result = opportunity_evidence.extract_document_evidence(
        "NOK",
        {
            "source": "Company IR",
            "source_tier": "official",
            "published_at": NOW.isoformat(),
            "url": "https://example.test/release",
            "text": (
                "Company revenue increased 8%. "
                "AI and Cloud segment revenue increased 105%."
            ),
        },
        now=NOW,
    )
    available = [row for row in result["evidence"] if row["field_state"] == "AVAILABLE"]
    assert any(row["scope"] == "company" and row["metric"] == "revenue_growth"
               for row in available)
    segments = [row for row in available if row["scope"] == "segment"]
    assert segments and segments[0]["entity"] == "AI and Cloud"
    assert all(str(row.get("entity") or "").casefold() != "company" for row in segments)


def test_unattributed_book_to_bill_is_not_promoted_to_company_metric():
    document = {
        "source": "SEC", "published_at": NOW.isoformat(),
        "url": "https://example.test/filing",
        "text": "Electrical Americas Book-to-bill 1.3 1.1. Electrical Global Book-to-bill 1.1 1.0.",
    }
    rows = opportunity_evidence.extract_document_evidence("ETN", document, now=NOW)["evidence"]
    ratios = [row for row in rows if row["metric"] == "book_to_bill"
              and row["field_state"] == "AVAILABLE"]
    assert ratios and all(row["scope"] == "unknown" for row in ratios)
    assert "book_to_bill" not in opportunity_evidence.metrics_from_evidence(rows)

    attributed = opportunity_evidence.extract_document_evidence("TEST", {
        **document,
        "metrics": {
            "book_to_bill": 1.2,
            "book_to_bill_scope": "company",
            "book_to_bill_source_span": "Company-wide book-to-bill was 1.2",
            "book_to_bill_basis": "TTM",
        },
    }, now=NOW)["evidence"]
    assert opportunity_evidence.metrics_from_evidence(attributed)["book_to_bill"] == 1.2

    misstated = opportunity_evidence.extract_document_evidence("TEST", {
        **document,
        "metrics": {
            "book_to_bill": 1.3,
            "book_to_bill_scope": "company",
            "book_to_bill_source_span": "Company-wide book-to-bill was 1.2",
        },
    }, now=NOW)["evidence"]
    assert "book_to_bill" not in opportunity_evidence.metrics_from_evidence(misstated)

    legacy = [{"evidence_id": "legacy", "metric": "book_to_bill", "field_state": "AVAILABLE",
               "scope": "company", "value": 1.3, "source_span": "Book-to-bill 1.3"}]
    assert "book_to_bill" not in opportunity_evidence.metrics_from_evidence(legacy)


def test_absent_backlog_is_not_zero_and_provider_failure_is_explicit():
    not_disclosed = opportunity_evidence.extract_document_evidence(
        "NOK",
        {"source": "Company IR", "source_tier": "official",
         "published_at": NOW.isoformat(), "text": "Company revenue increased 8%."},
        now=NOW,
    )
    backlog = next(row for row in not_disclosed["evidence"]
                   if row["metric"] == "backlog_growth")
    assert backlog["field_state"] == "NOT_DISCLOSED"
    assert backlog["value"] is None

    unavailable = opportunity_evidence.extract_document_evidence(
        "NOK",
        {"source": "SEC", "published_at": NOW.isoformat(),
         "provider_status": "PROVIDER_UNAVAILABLE"},
        now=NOW,
    )
    backlog = next(row for row in unavailable["evidence"]
                   if row["metric"] == "backlog_growth")
    assert backlog["field_state"] == "PROVIDER_UNAVAILABLE"
    assert backlog["value"] is None


def test_trusted_media_does_not_emit_or_persist_a_full_gap_vector():
    result = opportunity_evidence.extract_document_evidence(
        "NOK",
        {
            "source": "Trusted Wire",
            "source_tier": "trusted",
            "published_at": NOW.isoformat(),
            "event_type": "corporate_news",
            "headline": "Nokia comments on industry demand",
        },
        now=NOW,
    )
    assert not [row for row in result["evidence"]
                if row["field_state"] == "NOT_DISCLOSED"]
    snapshot = business_change.normalize_document(
        "NOK",
        {
            "source": "Trusted Wire",
            "source_tier": "trusted",
            "published_at": NOW.isoformat(),
            "event_type": "corporate_news",
            "headline": "Nokia comments on industry demand",
        },
        now=NOW,
    )
    assert business_change.is_research_document(snapshot) is False


def test_primary_document_keeps_explicit_missing_states():
    snapshot = business_change.normalize_document(
        "NOK",
        {
            "source": "Company IR",
            "source_tier": "official",
            "published_at": NOW.isoformat(),
            "text": "Company revenue increased 8%.",
        },
        now=NOW,
    )
    assert business_change.is_research_document(snapshot) is True
    states = snapshot["data_quality"]["field_states"]
    assert states["backlog_growth"] == "NOT_DISCLOSED"


def test_missing_business_evidence_reduces_confidence_and_surfaces_gaps():
    state = business_change.evaluate_discovery(
        ticker="NOK", snapshots=[], expectation={},
        quote=SimpleNamespace(market_cap=1_000_000_000, avg_dollar_volume=2_000_000,
                              forward_pe=20, return_20d_pct=0),
        as_of=NOW,
    )
    assert state["discovery_confidence"] <= 80
    assert "business_evidence:NOT_DISCLOSED" in state["data_gaps"]


def test_company_facts_evidence_has_verifiable_sec_provenance():
    documents = business_change.company_fact_documents([{
        "ticker": "LMT", "cik": "936468", "filed_at": "2026-07-23",
        "period_start": "2026-04-01", "period_end": "2026-06-30",
        "period_kind": "quarter", "fiscal_period": "Q2",
        "revenue": 20_063_000_000, "free_cash_flow": 114_000_000,
        "source": "SEC Company Facts",
        "payload_json": '{"form":"10-Q","metric_sources":{"revenue":'
                        '{"namespace":"us-gaap","tag":'
                        '"RevenueFromContractWithCustomerExcludingAssessedTax"}}}',
    }])
    available = [row for row in documents[0]["evidence"]
                 if row["field_state"] == "AVAILABLE"]
    revenue = next(row for row in available if row["metric"] == "revenue")
    fcf = next(row for row in available if row["metric"] == "free_cash_flow")
    assert revenue["source_document"].endswith("CIK0000936468.json")
    assert "us-gaap:RevenueFromContract" in revenue["source_span"]
    assert "operating_cash_flow=" in fcf["source_span"]
    assert "absolute capex=" in fcf["source_span"]


def test_media_gap_cleanup_preserves_primary_evidence():
    conn = _conn()
    conn.execute("DELETE FROM schema_migration_log WHERE name=?", (
        "opportunity_v31_remove_media_gap_noise",
    ))
    media_gap = opportunity_evidence.make_evidence(
        ticker="NOK", metric="backlog_growth", scope="unknown", value=None,
        field_state="NOT_DISCLOSED", source_type="trusted_media",
        source_document="wire", source_timestamp=NOW.isoformat(),
        confidence="LOW", extraction_method="field_state", now=NOW,
    )
    primary_gap = opportunity_evidence.make_evidence(
        ticker="NOK", metric="backlog_growth", scope="unknown", value=None,
        field_state="NOT_DISCLOSED", source_type="company_release",
        source_document="ir", source_timestamp=NOW.isoformat(),
        confidence="LOW", extraction_method="field_state", now=NOW,
    )
    db.save_opportunity_evidence(conn, media_gap)
    db.save_opportunity_evidence(conn, primary_gap)
    db._migrate_opportunity_media_gap_noise(conn)
    rows = db.opportunity_evidence(conn, "NOK")
    assert {row["source_type"] for row in rows} == {"company_release"}


def test_numeric_evidence_without_source_span_is_rejected():
    with pytest.raises(ValueError, match="numeric evidence requires source_span"):
        opportunity_evidence.make_evidence(
            ticker="NOK", metric="orders_growth", scope="company", value=80.0,
            source_document="doc", source_timestamp=NOW.isoformat(), now=NOW,
        )


def test_as_of_queries_exclude_future_evidence_universe_and_estimates():
    conn = _conn()
    future = NOW + timedelta(days=30)
    db.upsert_global_discovery_security(conn, {
        "canonical_id": "CIK:1:NYSE:NOK", "ticker": "NOK", "company_name": "Nokia",
        "exchange": "NYSE", "country": "US_LISTED", "security_type": "equity",
        "issuer_id": "CIK:1", "cik": "1", "source": "test",
        "last_verified": future.isoformat(), "eligibility_status": "ELIGIBLE",
        "eligibility_reason": "test", "metadata": {},
    })
    row = _evidence(source_timestamp=future.isoformat(), now=future)
    row["created_at"] = future.isoformat()
    db.save_opportunity_evidence(conn, row)
    db.save_opportunity_estimate_snapshot(conn, {
        "ticker": "NOK", "snapshot_date": future.date().isoformat(),
        "fy1_eps_mean": 1.0, "source": "test", "payload": {},
        "fingerprint": "future-estimate",
    })
    conn.commit()

    stamp = NOW.isoformat(timespec="seconds")
    assert db.global_discovery_security(conn, "NOK", as_of=stamp) is None
    assert db.opportunity_evidence(conn, "NOK", as_of=stamp) == []
    assert db.opportunity_estimate_history(conn, "NOK", as_of=stamp) == []


def test_as_of_evidence_uses_retrieval_provenance_not_database_write_time():
    conn = _conn()
    row = _evidence(
        source_timestamp=(NOW - timedelta(days=1)).isoformat(), now=NOW,
    )
    # Simulate a deterministic replay/import which persists the already
    # retrieved fact after the replay point.  Its availability is still
    # proved by retrieved_at, while created_at is merely storage metadata.
    row["created_at"] = (NOW + timedelta(days=1)).isoformat()
    db.save_opportunity_evidence(conn, row)

    assert [item["evidence_id"] for item in db.opportunity_evidence(
        conn, "NOK", as_of=NOW.isoformat(timespec="seconds"),
    )] == [row["evidence_id"]]


def test_universe_history_preserves_prior_point_in_time_eligibility():
    conn = _conn()
    base = {
        "canonical_id": "CIK:1:NYSE:NOK", "ticker": "NOK", "company_name": "Nokia",
        "exchange": "NYSE", "country": "US_LISTED", "security_type": "equity",
        "issuer_id": "CIK:1", "cik": "1", "source": "test",
        "eligibility_reason": "test", "metadata": {},
    }
    db.upsert_global_discovery_security(conn, {
        **base, "last_verified": "2026-01-01T00:00:00+00:00",
        "eligibility_status": "ELIGIBLE",
    })
    db.upsert_global_discovery_security(conn, {
        **base, "last_verified": "2026-08-12T00:00:00+00:00",
        "eligibility_status": "EXCLUDED", "eligibility_reason": "delisted",
    })
    conn.commit()
    historical = db.global_discovery_security(
        conn, "NOK", as_of="2026-02-01T00:00:00+00:00"
    )
    assert historical["eligibility_status"] == "ELIGIBLE"
    assert db.global_discovery_security(conn, "NOK")["eligibility_status"] == "EXCLUDED"


def test_historical_quote_drops_future_bars_before_indicators():
    frame = pd.DataFrame(
        {
            "open": [10.0] * 31,
            "high": [11.0] * 30 + [1001.0],
            "low": [9.0] * 31,
            "close": [10.0] * 30 + [1000.0],
            "volume": [1000.0] * 31,
        },
        index=pd.date_range("2025-12-01", periods=31, tz="UTC"),
    )

    class Provider:
        def get_ohlc_history(self, ticker, use_cache=True):
            return frame

    quote = opportunity_replay.historical_quote(
        Provider(), "NOK", as_of=datetime(2025, 12, 30, tzinfo=timezone.utc)
    )
    assert quote.price == 10.0
    assert quote.market_as_of.startswith("2025-12-30")


@pytest.mark.parametrize("age,expected", [(8, "LOW"), (31, "MEDIUM"), (91, "HIGH")])
def test_revision_confidence_requires_real_history(age, expected):
    history = [{"snapshot_date": (NOW - timedelta(days=age)).date().isoformat()}]
    result = expectation_change.revision_history_confidence(history, now=NOW)
    assert result["revision_confidence"] == expected
    assert age <= result["revision_history_days"] < age + 1


def test_grounding_rejects_unsupported_fact_but_allows_supported_inference():
    unavailable = _evidence(field_state="NOT_DISCLOSED", value=None, source_span=None)
    result = agent_grounding.validate_claims(
        [{"claim": "Backlog is growing", "claim_type": "FACT",
          "evidence_ids": [unavailable["evidence_id"]]}],
        {unavailable["evidence_id"]: unavailable},
    )
    assert result["accepted"] == []
    assert result["rejected"]

    orders = _evidence()
    result = agent_grounding.validate_claims(
        [{"claim": "Revenue may accelerate", "claim_type": "INFERENCE",
          "evidence_ids": [orders["evidence_id"]]}],
        {orders["evidence_id"]: orders},
    )
    assert len(result["accepted"]) == 1


def test_opportunity_reviewer_cannot_increase_deterministic_amount():
    signal = TradeSignal(
        ticker="NOK", mode="opportunity", amount_usd=25, score=85,
        confidence=80, horizon="3-12 months", thesis=["change"], risks=[],
    )
    signal.ai_review_details["deterministic_max_amount_usd"] = 25.0
    kept, outcomes = apply_decisions([signal], [{
        "ticker": "NOK", "mode": "opportunity", "decision": "send",
        "reason": "increase it", "adjusted_amount_usd": 50,
        "adjusted_confidence": 90, "red_flags": [],
    }])
    assert kept[0].action == "research_required"
    assert kept[0].amount_usd <= 25
    assert outcomes[("NOK", "opportunity")]["verdict"] == "watch"


def test_incomplete_opportunity_agent_chain_is_watch_with_zero_amount():
    cfg = Config(load_env=False)
    cfg.strategy["agent_system"]["enabled"] = False
    signal = TradeSignal(
        ticker="NOK", mode="opportunity", amount_usd=25, score=85,
        confidence=80, horizon="3-12 months", thesis=["change"], risks=[],
        ai_review_details={
            "opportunity_v2": {"opportunity_quality": 70},
            "capital_safety": {"confidence_adjusted_quality_score": 60},
        },
    )
    conn = _conn()
    kept, result = review_candidates(
        cfg, conn, run_id=None, job_name="test", report={}, candidates=[signal],
        news_reviews=[], quotes={"NOK": Quote(ticker="NOK", ok=True, price=8.0)},
    )
    assert kept[0].action == "research_required"
    assert kept[0].amount_usd == 0.0
    assert "Incomplete Opportunity review chain" in kept[0].ai_reason
    assert result["status"] == "fallback_rules"


def test_missing_global_risk_is_conservative_for_opportunity():
    cfg = Config(load_env=False)
    conn = _conn()
    policy = global_market_risk.latest_policy(conn, cfg)
    assert policy["status"] == "GLOBAL_RISK_UNKNOWN"
    assert policy["policy"]["opportunity_size_multiplier"] < 1.0
    assert policy["policy"]["automatic_trades"] == 0


def test_missing_global_risk_blocks_speculative_revalidation():
    cfg = Config(load_env=False)
    conn = _conn()
    policy = global_market_risk.latest_policy(conn, cfg)
    assert policy["status"] == "GLOBAL_RISK_UNKNOWN"
    assert policy["policy"]["speculative_size_multiplier"] == 0.0
    allowed, reason = global_market_risk.armed_watch_activation_allowed(
        conn, "speculative", "pullback continuation"
    )
    assert allowed is False
    assert "blocked" in reason
    assert policy["policy"]["automatic_trades"] == 0


def test_unknown_sector_never_receives_projected_capital():
    cfg = Config(load_env=False)
    conn = _conn()
    state = SimpleNamespace(
        total_portfolio_value=1000.0, opportunity_value=0.0, positions=[]
    )
    context = opportunity_research.build_portfolio_context(
        cfg, conn, "OUTSIDE", state=state, proposed_amount=25.0, sector=None
    )
    assert context["status"] == "PARTIAL"
    assert context["sector_exposure_available"] is False
    assert context["block_reason"] == "sector classification unavailable"


def test_valuation_profile_uses_business_class_not_ticker_exception():
    empty = {"metrics": {}, "normalization": {"status": "NOT_REQUIRED"}}
    assert opportunity_research.valuation_profile(
        "ANYGRID", "energy_nuclear_grid_datacenters", None, empty
    ) == "CYCLICAL"
    assert opportunity_research.valuation_profile(
        "ANYMINER", "critical_minerals_strategic_materials", None, empty
    ) == "COMMODITY_MINER"


def test_shared_bundle_is_deterministic_and_manual_safe():
    cfg = Config(load_env=False)
    conn = _conn()
    quote = Quote(ticker="NOK", ok=True, price=8.0, source="test")
    generic = opportunity_evidence.make_evidence(
        ticker="NOK", metric="event_type", scope="company", value="other",
        source_type="trusted_media", source_document="wire",
        source_timestamp=NOW.isoformat(), source_span="classified as other", now=NOW,
    )
    business = {
        "discovery_priority": 82, "discovery_confidence": "HIGH",
        "discovery_stage": "BUSINESS_LEADS", "decision": "RESEARCH_NOW",
        "triggers": [{"class": "ORDER_INFLECTION", "score": 80}],
        "latest_snapshot": {"evidence": [generic, _evidence()]},
    }
    expectation = {
        "opportunity_quality": 84, "current_entry_timing": 67,
        "timing_decision": "PARTIAL", "timing_confidence": "HIGH",
        "revision_confidence": "LOW",
    }
    valuation = {"valuation_status": "FAIR", "metrics": {},
                 "normalization": {"status": "NOT_REQUIRED"}}
    state = SimpleNamespace(
        total_portfolio_value=1000.0, opportunity_value=0.0, positions=[]
    )
    risk = {"status": "NORMAL", "regime": "NORMAL",
            "policy": {"opportunity_multiplier": 1.0, "automatic_trades": 0}}
    kwargs = dict(
        quote=quote, business_state=business, expectation_state=expectation,
        valuation=valuation, state=state, as_of=NOW, proposed_amount=20,
        universe_row={"ticker": "NOK", "company_name": "Nokia",
                      "eligibility_status": "ELIGIBLE"},
        global_risk_snapshot=risk,
    )
    first = opportunity_research.assemble_bundle(cfg, conn, "NOK", **kwargs)
    second = opportunity_research.assemble_bundle(cfg, conn, "NOK", **kwargs)
    assert first["bundle_fingerprint"] == second["bundle_fingerprint"]
    assert first["external_llm_api_calls"] == 0
    assert first["manual_confirmation_required"] is True
    assert first["automatic_trades"] == 0
    assert first["evidence_registry"][0]["metric"] == "orders_growth"


def test_sec_placeholder_contact_is_never_considered_configured():
    assert not sec_filings.contact_is_configured("you@example.com")
    assert not sec_filings.contact_is_configured("portfolio-os@example.com")
    assert sec_filings.contact_is_configured("ops@real-domain.test")


def test_global_universe_does_not_call_sec_with_placeholder(monkeypatch, tmp_path):
    cfg = Config(load_env=False)
    cfg.sec_contact_email = "you@example.com"
    conn = _conn()
    nasdaq = (
        "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares\n"
        "NOK|Nokia Corporation ADR|Q|N|N|100|N|N\n"
        "TESTW|Test Warrants|Q|N|N|100|N|N\n"
        "SPY|SPDR S&P 500 ETF|Q|N|N|100|Y|N\n"
        "File Creation Time: 0812202612|||||||\n"
    )
    other = (
        "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\n"
        "GEV|GE Vernova Inc.|N|GEV|N|100|N|GEV\n"
        "File Creation Time: 0812202612|||||||\n"
    )

    class Response:
        status_code = 200
        def __init__(self, text):
            self.text = text
        def raise_for_status(self):
            return None

    class Session:
        calls = []
        @classmethod
        def get(cls, url, **kwargs):
            cls.calls.append(url)
            if "nasdaqlisted" in url:
                return Response(nasdaq)
            if "otherlisted" in url:
                return Response(other)
            raise AssertionError("SEC must not be called with placeholder contact")

    monkeypatch.setattr(opportunity_universe, "_CACHE", tmp_path)
    result = opportunity_universe.refresh(cfg, conn, session=Session, now=NOW, force=True)
    rows = db.global_discovery_securities(conn, eligible_only=False)
    assert result["status"] == "ok"
    assert result["providers"]["sec"] == "NOT_CONFIGURED"
    eligible = {row["ticker"] for row in rows if row["eligibility_status"] != "EXCLUDED"}
    assert {"GEV", "NOK"} <= eligible
    assert {"SPY", "TESTW"}.isdisjoint(eligible)
    assert all("sec.gov" not in url for url in Session.calls)


def test_mapped_corporate_news_enters_changed_pool_without_becoming_a_trade():
    conn = _conn()
    db.upsert_global_discovery_security(conn, {
        "canonical_id": "CIK:1:NYSE:NEWC", "ticker": "NEWC", "company_name": "Newco",
        "exchange": "NYSE", "country": "US_LISTED", "security_type": "equity",
        "issuer_id": "CIK:1", "cik": "1", "source": "test",
        "last_verified": NOW.isoformat(), "eligibility_status": "ELIGIBLE",
        "eligibility_reason": "test", "metadata": {},
    })
    conn.commit()
    result = opportunity_universe.ingest_changed_pool(conn, documents=[{
        "ticker": "NEWC", "source": "Company IR", "event_type": "contract",
        "published_at": NOW.isoformat(), "headline": "Newco wins a contract",
        "url": "https://example.test/newco-contract",
    }], as_of=NOW)
    row = conn.execute(
        "SELECT * FROM opportunity_changed_tickers WHERE ticker='NEWC'"
    ).fetchone()
    assert result["inserted"] == 1
    assert row["trigger_type"] == "NEWS_CONTRACT"
    assert conn.execute("SELECT COUNT(*) FROM trade_signals").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0


def test_legacy_opportunity_timestamp_migration_is_idempotent():
    conn = _conn()
    conn.execute("DELETE FROM schema_migration_log WHERE name='opportunity_v31_timestamps_utc'")
    conn.execute(
        """INSERT INTO opportunity_changed_tickers
           (created_at,ticker,trigger_type,trigger_timestamp,source,priority_hint,
            status,metadata_json,dedupe_key)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        ("2026-08-12T14:00:00", "LEG", "NEWS_TEST",
         "2026-08-12T11:00:00+00:00", "test", 60, "NEW", "{}", "legacy-time"),
    )
    conn.commit()
    db.init_db(conn)
    first = conn.execute(
        "SELECT created_at FROM opportunity_changed_tickers WHERE ticker='LEG'"
    ).fetchone()[0]
    db.init_db(conn)
    second = conn.execute(
        "SELECT created_at FROM opportunity_changed_tickers WHERE ticker='LEG'"
    ).fetchone()[0]
    assert first.endswith("+00:00")
    assert second == first


def test_cached_agent_use_is_observable_but_not_an_api_call_source():
    conn = _conn()
    agent_storage.save_cached_agent_use(
        conn, run_id=None, job_name="test", agent_name="opportunity_timing",
        ticker="NOK", mode="opportunity", input_data={"state": "same"},
        output_data={"ticker": "NOK", "recommended_signal_state": "watch"},
        decision_before="armed_watch", decision_after="armed_watch",
        amount_before=0.0, amount_after=0.0,
    )
    row = dict(conn.execute("SELECT * FROM agent_runs ORDER BY id DESC LIMIT 1").fetchone())
    assert row["status"] == "cached"
    assert row["cache_hit"] == 1
    assert row["input_tokens"] == row["output_tokens"] == 0
    assert row["cost_usd"] == 0.0
    assert agent_storage.cached_agent_output(
        conn, "opportunity_timing", "NOK", "opportunity", 12, {"state": "same"}
    ) is None


def test_opportunity_telegram_provenance_is_compact_and_honest():
    signal = TradeSignal(
        ticker="NOK", mode="opportunity", action="armed_watch",
        amount_usd=0.0, score=82.0, confidence=78.0,
        horizon="6-18 months", thesis=[], risks=[],
        global_risk_regime="GLOBAL_RISK_UNKNOWN", global_risk_multiplier=0.25,
        ai_review_details={
            "valuation_context": {"status": "FAIR", "source": "YAHOO_FALLBACK"},
            "opportunity_v2": {
                "subtype": "RERATING", "discovery_priority": 82.0,
                "discovery_stage": "BUSINESS_LEADS", "opportunity_quality": 78.0,
                "current_entry_timing": 67.0, "timing_confidence": "MEDIUM",
                "business_change": {
                    "discovery_confidence": "MEDIUM",
                    "triggers": [{"class": "ORDER_INFLECTION", "direction": "POSITIVE",
                                  "evidence": "Order intake accelerated"}],
                    "latest_snapshot": {"evidence": [{"evidence_id": "ev_orders"}]},
                },
                "expectation_change": {
                    "components": {"expectation_change": 45,
                                   "fundamental_inflection": 80},
                    "divergence_type": "POSITIVE_EXPECTATION_FLAT_PRICE",
                    "data_quality": {"analyst_revision_feed": "YAHOO_FALLBACK"},
                    "analyst_actions": [{
                        "institution": "JPMorgan", "previous_price_target": 14,
                        "new_price_target": 21, "commentary": None,
                    }],
                },
            },
        },
    )
    rendered = render_telegram(signal)
    assert "JPMorgan: 14" in rendered and "21" in rendered
    assert "Reason from analyst: NOT AVAILABLE" in rendered
    assert "system inference from company evidence" in rendered
    assert "Discovery Priority: 82/100" in rendered
    assert "Opportunity Quality: 78/100" in rendered
    assert "Current Timing: 67/100" in rendered
    assert "Manual confirmation required. No trade was placed." in rendered
    assert len(rendered) < 1800
