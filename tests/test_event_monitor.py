import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from app.config import Config
from services import db, event_monitor
from services.trade_signals import TradeSignal


ET = ZoneInfo("America/New_York")
MONDAY = datetime(2026, 7, 13, 10, 0, tzinfo=ET)


def _cfg() -> Config:
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy["event_monitor"]["rollout_stage"] = "observe_only"
    return cfg


def _news(ticker="IONQ", headline="IONQ wins major NASA contract",
          url="https://example.test/1", source="Reuters"):
    return {
        "ticker": ticker, "headline": headline, "url": url, "source": source,
        "published_at": MONDAY.isoformat(), "relevance": 3.5, "sentiment": "positive",
    }


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def test_sec_watch_records_provider_failure_and_recovers(monkeypatch):
    from services import official_catalysts
    from services.sec_filings import SECResourceUnavailable

    def unavailable(*args, **kwargs):
        raise SECResourceUnavailable("fixture failure")

    with _conn() as conn:
        cfg = _cfg()
        monkeypatch.setattr(official_catalysts, "collect_sec", unavailable)
        result = event_monitor.run_sec_watch(cfg, conn, now=MONDAY)
        assert result["status"] == "DATA_BLOCKED"
        health = conn.execute("SELECT status,error FROM source_health "
                              "WHERE source='event_sec_watch'").fetchone()
        assert tuple(health) == ("error", "SECResourceUnavailable")
        monkeypatch.setattr(official_catalysts, "collect_sec", lambda *a, **kw: [])
        assert event_monitor.run_sec_watch(cfg, conn, now=MONDAY)["status"] == "ok"
        assert conn.execute("SELECT status FROM source_health "
                            "WHERE source='event_sec_watch'").fetchone()[0] == "ok"


def test_sec_watch_feeds_fresh_filing_to_research_without_eligible_buy():
    with _conn() as conn:
        db.upsert_global_discovery_security(conn, {
            "canonical_id": "NASDAQ:IONQ", "ticker": "IONQ",
            "exchange": "NASDAQ", "country": "US", "security_type": "equity",
            "company_name": "IonQ Inc", "issuer_id": "issuer-ionq",
            "source": "fixture", "last_verified": MONDAY.isoformat(),
            "eligibility_status": "ELIGIBLE", "metadata": {},
        })
        filing = {"ticker": "IONQ", "source": "SEC EDGAR", "event_kind": "sec",
                  "event_type": "dilution", "form": "8-K", "eligible": False,
                  "sentiment": "negative", "published_at": MONDAY.isoformat(),
                  "accession": "fixture-current"}
        items = [filing,
                 dict(filing, accession="fixture-stale",
                      published_at=(MONDAY - timedelta(days=3)).isoformat()),
                 dict(filing, accession="fixture-future",
                      published_at=(MONDAY + timedelta(days=1)).isoformat())]
        result = event_monitor.run_sec_watch(_cfg(), conn, now=MONDAY, items=items)
        assert result["research_filings"] == {"observed": 1, "inserted": 1}
        assert result["dispatched"] == []
        replay = event_monitor.run_sec_watch(_cfg(), conn, now=MONDAY, items=items)
        assert replay["research_filings"]["inserted"] == 0
        assert conn.execute("SELECT trigger_type FROM opportunity_changed_tickers"
                            ).fetchone()[0] == "FILING_8-K"


def test_observe_only_records_would_trigger_without_calling_agents(monkeypatch):
    conn = _conn()
    monkeypatch.setattr("services.routine.event_trigger",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM path called")))
    result = event_monitor.run_news_watch(_cfg(), conn, now=MONDAY, items=[_news()])
    assert result["dispatched"][0]["status"] == "would_trigger"
    assert db.recent_event_trigger_runs(conn)[0]["llm_requested"] == 0
    assert db.recent_market_events(conn)[0]["modes_json"] == '["speculative"]'
    conn.close()


def test_rklb_event_policy_never_routes_a_new_signal_to_core():
    conn = _conn()
    assert event_monitor.modes_for_ticker(_cfg(), conn, "RKLB") == [
        "opportunity", "speculative"
    ]
    conn.close()


def test_news_dedupe_and_ticker_cooldown(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    monkeypatch.setattr("services.routine.event_trigger",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM path called")))
    first = event_monitor.run_news_watch(cfg, conn, now=MONDAY, items=[_news()])
    duplicate = event_monitor.run_news_watch(cfg, conn, now=MONDAY, items=[_news()])
    second = event_monitor.run_news_watch(
        cfg, conn, now=MONDAY,
        items=[_news(headline="IONQ raises guidance after contract", url="https://example.test/2")],
    )
    assert first["events_stored"] == 1
    assert duplicate["events_stored"] == 0 and duplicate["dispatched"] == []
    assert second["dispatched"][0]["status"] == "cooldown"
    conn.close()


def test_low_value_news_is_stored_but_suppressed():
    conn = _conn()
    item = _news(headline="Analyst discusses quantum shares")
    result = event_monitor.run_news_watch(_cfg(), conn, now=MONDAY, items=[item])
    assert result["dispatched"] == []
    assert db.recent_market_events(conn)[0]["gate_status"] == "suppressed"
    conn.close()


def test_negative_news_never_wakes_buy_pipeline():
    conn = _conn()
    item = _news(headline="IONQ announces dilutive public offering")
    item["sentiment"] = "negative"
    result = event_monitor.run_news_watch(_cfg(), conn, now=MONDAY, items=[item])
    assert result["dispatched"] == []
    assert db.recent_market_events(conn)[0]["gate_status"] == "suppressed"
    conn.close()


def test_opinion_material_event_requires_trusted_corroboration():
    conn = _conn()
    item = _news(
        headline="IONQ announces major acquisition",
        source="Motley Fool",
    )
    result = event_monitor.run_news_watch(_cfg(), conn, now=MONDAY, items=[item])
    assert result["dispatched"] == []
    event = db.recent_market_events(conn)[0]
    assert event["gate_status"] == "suppressed"
    assert "source trust gate not met" in event["trigger_reason"]
    conn.close()


def test_opinion_material_event_accepts_trusted_corroboration():
    conn = _conn()
    items = [
        _news(headline="IONQ announces major acquisition", url="https://opinion.test/1",
              source="Motley Fool"),
        _news(headline="IONQ agrees to acquisition", url="https://reuters.test/1",
              source="Reuters"),
    ]
    result = event_monitor.run_news_watch(_cfg(), conn, now=MONDAY, items=items)
    assert len(result["dispatched"]) == 1
    opinion = next(row for row in db.recent_market_events(conn)
                   if row["source"] == "Motley Fool")
    assert opinion["gate_status"] == "eligible"
    assert "corroborated_by=Reuters" in opinion["trigger_reason"]
    conn.close()


def test_negative_official_event_is_audited_but_buy_wakeup_is_suppressed():
    conn = _conn()
    item = {
        "event_kind": "sec", "ticker": "IONQ", "event_type": "insider_sell",
        "headline": "Director sold shares", "source": "SEC EDGAR",
        "published_at": MONDAY.isoformat(), "eligible": True, "sentiment": "negative",
        "accession": "abc",
    }
    result = event_monitor.run_sec_watch(_cfg(), conn, now=MONDAY, items=[item])
    assert result["dispatched"] == []
    event = db.recent_market_events(conn)[0]
    assert event["gate_status"] == "suppressed"
    assert "buy wake-up suppressed" in event["trigger_reason"]
    conn.close()


def test_same_ticker_headlines_are_debounced_into_one_wakeup():
    conn = _conn()
    items = [
        _news(headline="IONQ wins major NASA contract", url="https://example.test/a"),
        _news(headline="IONQ raises guidance after contract", url="https://example.test/b"),
    ]
    result = event_monitor.run_news_watch(_cfg(), conn, now=MONDAY, items=items)
    assert len(result["dispatched"]) == 1
    assert result["debounced"] == 1
    statuses = {row["status"] for row in db.recent_event_trigger_runs(conn)}
    assert {"would_trigger", "debounced"} <= statuses
    conn.close()


def test_market_monitor_detects_spec_momentum_with_relative_volume():
    conn = _conn()
    result = event_monitor.run_market_watch(
        _cfg(), conn, now=MONDAY,
        snapshots=[{"ticker": "IONQ", "price": 12.0, "previous_close": 11.5,
                    "change_pct": 3.0, "relative_volume": 2.0}],
    )
    assert result["dispatched"][0]["status"] == "would_trigger"
    event = db.recent_market_events(conn)[0]
    assert event["event_type"] == "speculative_momentum"
    conn.close()


def test_market_monitor_keeps_fresh_momentum_when_rvol_is_unavailable():
    conn = _conn()
    result = event_monitor.run_market_watch(
        _cfg(), conn, now=MONDAY,
        snapshots=[{
            "ticker": "IONQ", "price": 12.0, "previous_close": 11.5,
            "change_pct": 3.0, "relative_volume": None,
            "relative_volume_status": "UNAVAILABLE",
        }],
    )
    assert result["dispatched"][0]["status"] == "would_trigger"
    event = db.recent_market_events(conn)[0]
    assert event["event_type"] == "speculative_momentum"
    assert json.loads(event["payload_json"])["volume_confirmation"] == "UNAVAILABLE"
    assert "volume confirmation UNAVAILABLE" in event["trigger_reason"]
    conn.close()


def test_market_monitor_can_detect_fast_15m_move_before_session_threshold():
    conn = _conn()
    result = event_monitor.run_market_watch(
        _cfg(), conn, now=MONDAY,
        snapshots=[{"ticker": "IONQ", "price": 12.0, "previous_close": 11.9,
                    "change_pct": 0.8, "change_15m_pct": 1.8,
                    "relative_volume": 2.0}],
    )
    assert result["dispatched"][0]["status"] == "would_trigger"
    conn.close()


def test_main_watchlist_ticker_can_be_scoped_as_tactical_speculative():
    conn = _conn()
    result = event_monitor.run_market_watch(
        _cfg(), conn, now=MONDAY,
        snapshots=[{"ticker": "SMH", "price": 250.0, "previous_close": 240.0,
                    "change_pct": 3.0, "relative_volume": 2.0}],
    )
    event = db.recent_market_events(conn)[0]
    assert event["event_type"] == "speculative_momentum"
    assert event["modes_json"] == '["speculative"]'
    assert result["dispatched"][0]["status"] == "would_trigger"
    conn.close()


def test_news_poll_universe_keeps_spec_names_and_rotates_other_tickers():
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["event_monitor"]["news"]["poll_batch_size"] = 4
    cfg.strategy["event_monitor"]["news"]["sticky_spec_tickers"] = 3
    first = event_monitor.news_poll_universe(cfg, conn)
    second = event_monitor.news_poll_universe(cfg, conn)
    assert {"IONQ", "RGTI", "QBTS"} <= set(first)
    assert first[:3] == second[:3]
    assert first[3] != second[3]
    conn.close()


def test_event_priority_universe_includes_non_lead_strategy_assets():
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["event_monitor"]["priority_universe_limit"] = 120
    universe = set(event_monitor.priority_universe(cfg, conn))
    assert {"LLY", "AMD", "JPM", "IVV"} <= universe
    conn.close()


def test_market_poll_universe_keeps_spec_names_and_rotates_other_tickers():
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["event_monitor"]["market"]["poll_batch_size"] = 4
    cfg.strategy["event_monitor"]["market"]["sticky_spec_tickers"] = 3

    first = event_monitor.market_poll_universe(cfg, conn)
    second = event_monitor.market_poll_universe(cfg, conn)

    assert {"IONQ", "RGTI", "QBTS"} <= set(first)
    assert first[:3] == second[:3]
    assert first[3] != second[3]
    conn.close()


def test_llm_dry_run_calls_scoped_pipeline_without_persisting_signal(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["event_monitor"]["rollout_stage"] = "llm_dry_run"
    cfg.openrouter_api_key = "test"
    calls = []
    signal = TradeSignal(ticker="IONQ", mode="speculative", amount_usd=50, score=90,
                         confidence=85, horizon="1-6 hours", thesis=["x"], risks=["y"])

    def fake_trigger(*args, **kwargs):
        calls.append(kwargs)
        return {"run_id": 1, "candidates": [signal], "sent": [],
                "ai_status": {"status": "applied"}}

    monkeypatch.setattr("services.routine.event_trigger", fake_trigger)
    result = event_monitor.run_news_watch(cfg, conn, now=MONDAY, items=[_news()])
    assert result["dispatched"][0]["status"] == "llm_dry_run"
    assert calls[0]["persist_signals"] is False and calls[0]["send"] is False
    assert db.recent_trade_signals(conn) == []
    conn.close()


def test_market_watch_does_nothing_outside_session_window():
    conn = _conn()
    early = datetime(2026, 7, 13, 8, 0, tzinfo=ET)
    result = event_monitor.run_market_watch(_cfg(), conn, now=early, snapshots=[])
    assert result["status"] == "outside_window"
    conn.close()


def test_live_event_is_deferred_when_llm_quota_is_exhausted(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["event_monitor"]["rollout_stage"] = "live"
    cfg.strategy["event_monitor"]["max_llm_runs_per_day"] = 1
    cfg.strategy["event_monitor"]["reserved_critical_llm_runs_per_day"] = 0
    cfg.openrouter_api_key = "test"

    prior_event = event_monitor._news_event(cfg, conn, _news(ticker="OLD"), [])
    prior_event_id, _ = db.save_market_event(conn, prior_event)
    prior = db.start_event_trigger_run(
        conn, event_id=prior_event_id, ticker="OLD", modes_json='["speculative"]',
        rollout_stage="live", llm_requested=True,
    )
    db.finish_event_trigger_run(conn, prior, status="no_candidate")
    calls = []

    def fake_trigger(*args, **kwargs):
        calls.append(kwargs)
        return {"run_id": 1, "candidates": [], "sent": [], "ai_status": {}}

    monkeypatch.setattr("services.routine.event_trigger", fake_trigger)
    result = event_monitor.run_news_watch(cfg, conn, provider=object(), now=MONDAY,
                                           items=[_news(ticker="RKLB")])

    assert result["dispatched"][0]["status"] == "deferred"
    assert result["dispatched"][0]["fallback_reason"] == "llm_daily_limit"
    assert calls == []
    latest = db.recent_event_trigger_runs(conn)[0]
    assert latest["llm_requested"] == 0
    assert latest["status"] == "deferred"
    conn.close()


def test_live_event_uses_agents_when_daily_count_quota_is_disabled(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["event_monitor"]["rollout_stage"] = "live"
    cfg.strategy["event_monitor"]["max_llm_runs_per_day"] = 0
    cfg.strategy["event_monitor"]["reserved_critical_llm_runs_per_day"] = 0
    cfg.openrouter_api_key = "test"

    prior_event = event_monitor._news_event(cfg, conn, _news(ticker="OLD"), [])
    prior_event_id, _ = db.save_market_event(conn, prior_event)
    prior = db.start_event_trigger_run(
        conn, event_id=prior_event_id, ticker="OLD", modes_json='["speculative"]',
        rollout_stage="live", llm_requested=True,
    )
    db.finish_event_trigger_run(conn, prior, status="no_candidate")
    calls = []

    def fake_trigger(*args, **kwargs):
        calls.append(kwargs)
        return {"run_id": 1, "candidates": [], "sent": [], "ai_status": {}}

    monkeypatch.setattr("services.routine.event_trigger", fake_trigger)
    result = event_monitor.run_news_watch(cfg, conn, provider=object(), now=MONDAY,
                                           items=[_news(ticker="RKLB")])

    assert result["dispatched"][0]["status"] == "no_candidate"
    assert len(calls) == 1
    latest = db.recent_event_trigger_runs(conn)[0]
    assert latest["llm_requested"] == 1
    assert latest["status"] == "no_candidate"
    conn.close()


def test_stale_running_event_is_requeued_for_a_fresh_review():
    conn = _conn()
    event = event_monitor._news_event(_cfg(), conn, _news(ticker="RKLB"), [])
    event_id, _ = db.save_market_event(conn, event)
    trigger_id = db.start_event_trigger_run(
        conn, event_id=event_id, ticker="RKLB", modes_json=event["modes_json"],
        rollout_stage="live", status="running", llm_requested=True,
    )

    recovered = db.recover_stale_event_trigger_runs(
        conn, (datetime.now().replace(microsecond=0) + timedelta(seconds=1)).isoformat()
    )

    assert recovered == 1
    row = next(row for row in db.recent_event_trigger_runs(conn) if row["id"] == trigger_id)
    assert row["status"] == "deferred"
    assert "stale_trigger_requeued" in row["result_json"]
    queued = db.deferred_market_events(conn, "2000-01-01T00:00:00", limit=10)
    assert [row["ticker"] for row in queued] == ["RKLB"]
    conn.close()


def test_live_event_defers_cleanly_while_full_research_lease_is_busy(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["event_monitor"]["rollout_stage"] = "live"
    cfg.openrouter_api_key = "test"

    monkeypatch.setattr(
        "services.routine.event_trigger",
        lambda *args, **kwargs: {
            "run_id": 9, "candidates": [], "sent": [], "ai_status": {}, "deferred": True,
            "source_results": {"execution_lease": {"reason": "full research refresh already running"}},
        },
    )
    result = event_monitor.run_news_watch(cfg, conn, provider=object(), now=MONDAY,
                                           items=[_news(ticker="RKLB")])
    assert result["dispatched"][0]["status"] == "deferred"
    row = db.recent_event_trigger_runs(conn)[0]
    assert row["status"] == "deferred"
    assert row["llm_requested"] == 0
    assert "deferred_execution_lease" in row["result_json"]
    conn.close()


def test_busy_refresh_queues_once_then_reviews_on_a_later_tick(monkeypatch):
    from services import routine

    with _conn() as conn:
        cfg = _cfg()
        cfg.strategy["event_monitor"]["rollout_stage"] = "live"
        cfg.openrouter_api_key = "test"
        owner = db.start_routine_run(conn, "pre_market")
        assert db.acquire_routine_execution_lease(conn, owner, "pre_market")["acquired"]
        calls = []
        monkeypatch.setattr(routine, "event_trigger", lambda *a, **k: calls.append(k) or {})
        item = _news(ticker="RKLB")
        for items in ([item], [], [item]):
            receipt = event_monitor.run_news_watch(cfg, conn, now=MONDAY, items=items)
            assert receipt["dispatched"] == []
        rows = db.recent_event_trigger_runs(conn)
        assert [(r["status"], r["llm_requested"]) for r in rows] == [("deferred", 0)]
        assert not calls

        db.release_routine_execution_lease(conn, owner)
        receipt = event_monitor.run_news_watch(cfg, conn, now=MONDAY, items=[])
        assert receipt["dispatched"][0]["status"] == "no_candidate"
        assert len(calls) == 1


def test_overflow_event_is_deferred_then_reviewed_on_next_tick():
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["event_monitor"]["max_tickers_per_run"] = 1
    first = event_monitor.run_news_watch(
        cfg, conn, now=MONDAY,
        items=[_news(ticker="IONQ"), _news(ticker="RGTI", url="https://example.test/2")],
    )
    assert len(first["dispatched"]) == 1
    assert any(row["status"] == "deferred" for row in db.recent_event_trigger_runs(conn))

    second = event_monitor.run_news_watch(cfg, conn, now=MONDAY, items=[])
    assert len(second["dispatched"]) == 1
    assert second["dispatched"][0]["ticker"] == "RGTI"
    conn.close()


def test_recent_legacy_run_limit_is_recovered_by_the_queue():
    conn = _conn()
    cfg = _cfg()
    event = event_monitor._news_event(cfg, conn, _news(ticker="RGTI"), [])
    event_id, _ = db.save_market_event(conn, event)
    legacy = db.start_event_trigger_run(
        conn, event_id=event_id, ticker="RGTI", modes_json=event["modes_json"],
        rollout_stage="observe_only", status="run_limit",
    )
    db.finish_event_trigger_run(conn, legacy, status="run_limit")

    result = event_monitor.run_news_watch(cfg, conn, now=MONDAY, items=[])
    assert result["dispatched"][0]["ticker"] == "RGTI"
    assert db.recent_event_trigger_runs(conn)[0]["status"] == "would_trigger"
    conn.close()


def test_market_event_prefers_mexc_contract_over_same_underlying_and_modes():
    conn = _conn()
    cfg = _cfg()
    underlying = {
        "event_kind": "market", "ticker": "ARM", "modes": ["speculative"],
        "modes_json": '["speculative"]', "event_type": "speculative_momentum",
        "severity": "high", "headline": "ARM momentum", "url": None,
        "source": "twelve_data", "occurred_at": MONDAY.isoformat(),
        "payload": {"ticker": "ARM"}, "payload_json": '{"ticker":"ARM"}',
        "fingerprint": "underlying-arm", "gate_status": "eligible", "trigger_reason": "test",
    }
    contract = {
        **underlying,
        "ticker": "MEXC:ARMSTOCK_USDT",
        "headline": "MEXC ARM momentum",
        "payload": {"ticker": "MEXC:ARMSTOCK_USDT", "analysis_ticker": "ARM"},
        "payload_json": '{"ticker":"MEXC:ARMSTOCK_USDT","analysis_ticker":"ARM"}',
        "fingerprint": "contract-arm",
    }

    result = event_monitor._persist_and_dispatch(cfg, conn, [underlying, contract], provider=None)
    assert result["dispatched"] == [{"status": "would_trigger", "ticker": "MEXC:ARMSTOCK_USDT",
                                      "modes": ["speculative"]}]
    rows = db.recent_event_trigger_runs(conn)
    assert {row["status"] for row in rows} == {"would_trigger", "debounced"}
    conn.close()
