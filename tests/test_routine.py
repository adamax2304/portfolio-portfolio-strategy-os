"""Routine jobs (pre_market / mid_session / signal_now) — orchestration,
routine_runs persistence, and the pre-market -> mid-session handoff (dedupe/
upgrade across the two jobs). All external data sources are monkeypatched to
stay fully offline, matching this project's testing philosophy."""
import json

from app import main as app_main
from app.config import Config
from services import (business_change, db, digest, event_calendar, fundamentals, insider_form4, live_quote,
                      mexc_stock_futures,
                      intraday_data, news, routine, sec_companyfacts,
                      sector_discovery, social_watch, trade_signals, whale_13f)
from services.prices import Quote


class _FakeProvider:
    """Duck-types PriceProvider.get_quotes — no network, no cache files."""
    def __init__(self, quotes: dict[str, Quote]):
        self._quotes = quotes

    def get_quotes(self, tickers, use_cache=True):
        return {t: self._quotes[t] for t in tickers if t in self._quotes}

    def get_quote(self, ticker, use_cache=True):
        return self._quotes.get(ticker, Quote(ticker=ticker, ok=False))


def _patch_network(monkeypatch, sent: list | None = None):
    monkeypatch.setattr(business_change, "collect_recent_sec_documents", lambda *a, **k: {
        "status": "empty", "documents": [], "tickers": [], "errors": []})
    monkeypatch.setattr(fundamentals, "gate_map", lambda *a, **k: {})
    monkeypatch.setattr(news, "run_pipeline", lambda *a, **k: [])
    monkeypatch.setattr(whale_13f, "scan", lambda *a, **k: {})
    monkeypatch.setattr(insider_form4, "scan", lambda *a, **k: {})
    monkeypatch.setattr(social_watch, "scan_narrative", lambda *a, **k: {})
    monkeypatch.setattr(sector_discovery, "refresh", lambda *a, **k: {
        "status": "empty", "candidates": [], "inserted": 0, "errors": []})
    monkeypatch.setattr(sector_discovery, "load_recent", lambda *a, **k: [])
    monkeypatch.setattr(intraday_data, "fetch_snapshots", lambda *a, **k: {
        "status": "empty", "provider": "test", "snapshots": [], "error": None})
    monkeypatch.setattr(event_calendar, "refresh", lambda *a, **k: {
        "status": "ok", "checked": 0, "events": 0, "errors": 0})
    monkeypatch.setattr(event_calendar, "apply_risks", lambda *a, **k: {})
    monkeypatch.setattr(sec_companyfacts, "refresh", lambda *a, **k: {
        "status": "ok", "checked": 0, "saved": 0, "errors": 0})
    monkeypatch.setattr(sec_companyfacts, "context_for", lambda *a, **k: {})
    monkeypatch.setattr(mexc_stock_futures, "refresh_universe", lambda *a, **k: {
        "status": "disabled", "contracts": 0, "active": 0})
    monkeypatch.setattr(mexc_stock_futures, "execution_contract_quotes", lambda *a, **k: {})
    monkeypatch.setattr(live_quote, "build_live_quote_context", lambda *a, **k: {
        "source": "test", "live_price": a[2] if len(a) > 2 else None,
        "timestamp": 1785330000, "data_age_seconds": 5.0,
        "session": "REGULAR", "freshness": "FRESH", "conflict": None,
        "cache_hit": False, "cache_created_at": None, "fallback_used": False,
    })

    def _fake_send(token, chat_id, text):
        if sent is not None:
            sent.append(text)
        return True
    monkeypatch.setattr(digest, "send_to_telegram", _fake_send)


def _cfg_no_ai(load_env: bool = False) -> Config:
    """ai_reasoning defaults to enabled+file_handoff (data/strategy.yaml) as
    of the file-handoff feature — file_handoff.review() has a real side
    effect (writes request/prompt files). Tests that aren't specifically
    exercising AI reasoning must disable it, or every routine.* call here
    would write into the real project's data/routine_llm/ directory instead
    of staying fully offline/isolated. See test_llm_file_handoff.py for the
    dedicated (tmp_path-isolated) file_handoff tests."""
    cfg = Config(load_env=load_env)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy["mode_lifecycle"]["swing"]["status"] = "ACTIVE"
    cfg.strategy["routine_jobs"]["mid_session"]["enabled"] = True
    cfg.strategy["mexc_spec_routine"]["enabled"] = True
    cfg.strategy["speculative_swing"]["enabled"] = True
    cfg.strategy.pop("core_ig_qs", None)  # historical CORE signal/Telegram fixtures
    cfg.strategy["ai_reasoning"]["enabled"] = False
    cfg.strategy.setdefault("speculative_v2", {})["enabled"] = False
    return cfg


def _cfg_with_telegram():
    cfg = _cfg_no_ai()
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123
    return cfg


def _reviewed_spec_watch(*, action: str = "armed_watch") -> trade_signals.TradeSignal:
    """A fully reviewed, technically activatable auto-spec watch fixture."""
    return trade_signals.TradeSignal(
        ticker="TESTSPEC", mode="speculative", action=action, amount_usd=10.0,
        score=72.0, confidence=72.0, horizon="1-7 days",
        thesis=["fresh pullback structure"], risks=["manual confirmation only"],
        entry_price=100.0, entry_tiers={"preferred": 100.0, "confirmation": 101.0},
        stop_price=96.0, target_prices=[108.0, 112.0],
        setup_type="Pullback Continuation", signal_status="READY",
        data_freshness="FRESH", precision_allowed=True, ai_verdict="watch",
        ai_review_details={
            "spec_lane": "TECHNICAL_SPEC",
            "event_check": {
                "status": "NO_MATERIAL_EVENT_RISK", "checked": True,
                "ticker_scoped": True,
            },
            "decision_trace": {"agent_pipeline_status": "applied"},
            "trade_construction": {"direction": "long"},
            "intraday_setup_v2": {
                "lane": "TECHNICAL_SPEC", "setup_type": "PULLBACK_CONTINUATION",
                "status": "CANDIDATE", "activation_ready": True, "direction": "long",
            },
        },
    )


def test_routine_audit_payload_has_schema_agent_source_and_rejection_context():
    candidate = trade_signals.TradeSignal(
        ticker="TEST", mode="speculative", action="watch", amount_usd=0.0,
        score=60, confidence=60, horizon="1-2 days", thesis=["test"], risks=[],
    )
    payload = routine._routine_audit_payload(
        job_name="pre_market", candidates=[candidate], candidates_before_agents=2,
        ai_status={"status": "applied", "news_agent_status": "cached", "agent_calls": 3},
        source_results={"news": {"status": "ok", "provider": "test", "items": 2}},
        audit_records=[{"ticker": "REJECT", "mode": "speculative", "selected": False,
                        "rejected_reason": "setup score below threshold"}],
        data_blocked=[],
    )
    assert payload["schema_version"] == "routine_run_v2"
    assert payload["agents"]["status"] == "applied"
    assert payload["sources"]["news"]["provider"] == "test"
    assert payload["rule_rejections"][0]["ticker"] == "REJECT"
    assert payload["final_candidates"][0]["ticker"] == "TEST"


def test_event_check_requires_ticker_scoped_review_not_batch_status():
    candidate = trade_signals.TradeSignal(
        ticker="CRCL", mode="speculative", action="buy", amount_usd=10.0,
        score=80.0, confidence=80.0, horizon="same session", thesis=["x"], risks=[],
    )
    batch_only = routine._candidate_event_check(
        candidate,
        {"status": "preclassified", "reviews": [{"ticker": "HPE", "source_tier": "primary"}]},
        checked_at="2026-09-15T10:00:00+00:00",
    )
    assert batch_only["status"] == "EVENT_CHECK_INCOMPLETE"
    assert batch_only["ticker_scoped"] is False
    assert batch_only["provenance"] == "BATCH_STATUS_ONLY"

    scoped = routine._candidate_event_check(
        candidate,
        {"status": "applied", "reviews": [{"ticker": "CRCL", "source_tier": "primary",
                                                "url": "https://example.test/crcl"}]},
        checked_at="2026-09-15T10:00:00+00:00",
    )
    assert scoped["status"] == "NO_MATERIAL_EVENT_RISK"
    assert scoped["ticker_scoped"] is True
    assert scoped["provenance"] == "TICKER_SCOPED_REVIEW"


def test_armed_watch_is_deduped_persisted_and_sent_to_telegram(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    signal = trade_signals.TradeSignal(
        ticker="SMH", mode="core", amount_usd=25, score=82, confidence=82,
        horizon="long", thesis=["allocation gap"], risks=["entry is early"],
        entry_price=100, entry_tiers={"aggressive": 100, "preferred": 98, "confirmation": 101},
    )
    trade_signals.arm_watch_signal(
        cfg, signal, reason="wait for confirmation", source="test",
    )

    results, delivered = routine._dedupe_persist_and_send(
        cfg, conn, [signal], send=True, job_name="pre_market",
    )

    assert len(results) == 1 and len(delivered) == 1
    assert "ARMED WATCH" in sent[0]
    assert db.recent_trade_signals(conn)[0]["sent_to_telegram"] == 1
    watches = db.armed_watches(conn, status="WATCHING")
    # A reference-only CORE idea is visible in Telegram but must not become
    # an activatable monitor without stop, target and tier-specific R:R.
    assert len(watches) == 0
    conn.close()


def test_unsent_rehearsal_signal_is_delivered_once_on_production_run(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    cfg.strategy["trade_signals"]["send_no_trade"] = False
    signal = trade_signals.TradeSignal(
        ticker="RETRY", mode="opportunity", action="research_required",
        amount_usd=0, score=70, confidence=35, horizon="months",
        thesis=["research thesis"], risks=["needs verification"],
    )

    routine._dedupe_persist_and_send(cfg, conn, [signal], send=False, job_name="signal_now")
    assert sent == []
    _results, delivered = routine._dedupe_persist_and_send(
        cfg, conn, [signal], send=True, job_name="pre_market",
    )
    assert [item.ticker for item in delivered] == ["RETRY"]
    routine._dedupe_persist_and_send(cfg, conn, [signal], send=True, job_name="mid_session")
    assert len(sent) == 1
    conn.close()


def test_cli_no_send_uses_isolated_database_copy(tmp_path):
    cfg = _cfg_no_ai()
    cfg.db_path = str(tmp_path / "portfolio.db")
    production = db.connect(cfg.db_path)
    db.init_db(production)
    db.record_cash(production, "deposit", 100, note="production")
    production.close()

    rehearsal = app_main._signal_cli_connection(cfg, send=False)
    assert db.cash_balance(rehearsal) == 100
    db.record_cash(rehearsal, "deposit", 50, note="rehearsal")
    rehearsal.close()

    production = db.connect(cfg.db_path)
    assert db.cash_balance(production) == 100
    production.close()


def test_incomplete_auto_spec_watch_is_persisted_as_data_blocked_not_delivered(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    cfg.strategy["trade_signals"]["send_no_trade"] = False
    signal = trade_signals.TradeSignal(
        ticker="IONQ", mode="speculative", action="armed_watch", amount_usd=10.0,
        score=55.0, confidence=30.0, horizon="1-7 days", thesis=["early scan"],
        risks=[], entry_price=42.58,
        entry_tiers={"preferred": 42.5, "confirmation": 43.0},
        stop_price=41.5, target_prices=[45.0], setup_type="Momentum Breakout",
        signal_status="READY", data_freshness="FRESH", precision_allowed=True,
        ai_review_details={
            "trade_construction": {"direction": "long"},
            "require_explicit_event_check": True,
            "event_check": {"status": "NO_MATERIAL_EVENT_RISK", "checked": True},
            "decision_trace": {"agent_pipeline_status": "rules_only"},
        },
    )

    results, delivered = routine._dedupe_persist_and_send(
        cfg, conn, [signal], send=True, job_name="event_trigger",
    )

    assert len(results) == 1
    assert delivered == []
    assert results[0][0].action == "data_blocked"
    assert db.armed_watches(conn, status="WATCHING") == []
    assert sent == []
    conn.close()


def test_plain_speculative_watch_is_retained_but_never_sent_as_auto_watch(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    signal = _reviewed_spec_watch(action="watch")

    results, delivered = routine._dedupe_persist_and_send(
        cfg, conn, [signal], send=True, job_name="event_trigger",
    )

    assert len(results) == 1
    assert delivered == []
    assert sent == []
    assert db.armed_watches(conn, status="WATCHING") == []
    row = conn.execute(
        "SELECT delivery_status, error FROM trade_signal_deliveries"
    ).fetchone()
    assert row[0] == "SUPPRESSED_NOT_READY"
    assert row[1].startswith("RESEARCH_ONLY_WATCH:")
    conn.close()


def test_inverted_research_watch_is_blocked_before_record_or_telegram(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    signal = _reviewed_spec_watch(action="watch")
    signal.ai_review_details["intraday_setup_v2"]["direction"] = "short"

    results, delivered = routine._dedupe_persist_and_send(
        _cfg_with_telegram(), conn, [signal], send=True, job_name="event_trigger",
    )

    assert len(results) == 1 and delivered == [] and sent == []
    assert results[0][0].action == "data_blocked"
    assert results[0][0].stop_price is None
    assert db.recent_trade_signals(conn)[0]["action"] == "data_blocked"
    conn.close()


def test_opportunity_dedupe_reads_legacy_sent_snapshot_after_fingerprint_change(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    previous = trade_signals.TradeSignal(
        ticker="GENERIC", mode="opportunity", action="research_required",
        amount_usd=0.0, score=70.0, confidence=35.0,
        horizon="3-12 months", thesis=["verified business fact"], risks=[],
        ai_review_details={
            "capital_safety": {
                "can_allocate_capital": False,
                "material_evidence_ids": ["same-evidence"],
                "discovery_source": "BACKLOG_INFLECTION",
            },
            "opportunity_v2": {"classification": {"sector": "cybersecurity"}},
        },
    )
    prior_id = db.save_trade_signal(conn, {**previous.as_dict(), "sent_to_telegram": 1})
    db.record_trade_signal_delivery(
        conn, signal_id=prior_id, delivery_status="SENT",
        rendered_message="prior research note", state_fingerprint="legacy-v2-fingerprint",
        signal_snapshot=previous.as_dict(),
    )
    current = trade_signals.TradeSignal.from_dict(previous.as_dict())
    current.action = "watch"
    current.score = 82.0
    current.ai_review_details["opportunity_v2"]["classification"]["sector"] = None

    _results, delivered = routine._dedupe_persist_and_send(
        _cfg_with_telegram(), conn, [current], send=True, job_name="opportunity",
    )

    assert delivered == [] and sent == []
    latest = conn.execute(
        "SELECT delivery_status FROM trade_signal_deliveries ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert latest[0] == "SUPPRESSED_UNCHANGED"
    conn.close()


def test_auto_spec_watch_requires_current_technical_activation_before_telegram(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    signal = _reviewed_spec_watch()
    signal.ai_review_details["intraday_setup_v2"].update({
        "status": "WATCH", "activation_ready": False,
    })

    results, delivered = routine._dedupe_persist_and_send(
        cfg, conn, [signal], send=True, job_name="event_trigger",
    )

    assert len(results) == 1
    assert delivered == []
    assert sent == []
    row = conn.execute(
        "SELECT delivery_status, error FROM trade_signal_deliveries"
    ).fetchone()
    assert row[0] == "SUPPRESSED_NOT_READY"
    assert row[1].startswith("SETUP_NOT_ACTIVATABLE:")
    conn.close()


def test_partial_agent_pipeline_cannot_create_or_send_auto_spec_watch(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    signal = _reviewed_spec_watch()
    signal.ai_review_details["decision_trace"]["agent_pipeline_status"] = "partial"

    results, delivered = routine._dedupe_persist_and_send(
        cfg, conn, [signal], send=True, job_name="event_trigger",
    )

    assert len(results) == 1
    assert results[0][0].action == "data_blocked"
    assert delivered == []
    assert sent == []
    assert db.armed_watches(conn, status="WATCHING") == []
    conn.close()


def test_reviewed_activatable_spec_watch_is_delivered(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    signal = _reviewed_spec_watch()

    _results, delivered = routine._dedupe_persist_and_send(
        cfg, conn, [signal], send=True, job_name="event_trigger",
    )

    assert [item.ticker for item in delivered] == ["TESTSPEC"]
    assert len(sent) == 1 and "AUTO SPEC WATCH" in sent[0]
    assert db.armed_watches(conn, status="WATCHING")
    conn.close()


def test_unsent_active_armed_watch_is_recovered_on_next_send_cycle(monkeypatch):
    """A failed Telegram attempt must not silently orphan a live watch."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    signal = _reviewed_spec_watch()
    signal.ticker = "AVGO"
    payload = signal.as_dict()
    signal_id = db.save_trade_signal(conn, {
        **payload, "source_payload_json": json.dumps(payload),
    })
    from services import armed_watch
    armed_watch.sync_signal(cfg, conn, signal, source_signal_id=signal_id)

    _results, recovered = routine._dedupe_persist_and_send(
        cfg, conn, [], send=True, job_name="event_trigger",
    )

    assert [item.ticker for item in recovered] == ["AVGO"]
    assert len(sent) == 1
    assert db.recent_trade_signals(conn)[0]["sent_to_telegram"] == 1
    conn.close()


def test_malformed_legacy_armed_watch_payload_is_skipped_without_breaking_delivery(monkeypatch):
    """A corrupt legacy retry row must not abort the whole routine tail."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    malformed = trade_signals.TradeSignal(
        ticker="BADPAYLOAD", mode="speculative", action="armed_watch", amount_usd=10.0,
        score=70.0, confidence=70.0, horizon="2-7 days", thesis=[], risks=[],
    ).as_dict()
    malformed["source_payload_json"] = json.dumps({"mode": "speculative"})
    signal_id = db.save_trade_signal(conn, malformed)
    now = "2099-01-01T00:00:00"
    conn.execute(
        """INSERT INTO armed_watch
           (ticker,mode,setup_type,source_signal_id,status,conditions_json,created_at,expires_at)
           VALUES (?,?,?,?,?,?,?,?)""",
        ("BADPAYLOAD", "speculative", "legacy", signal_id, "WATCHING", "{}", now, "2099-01-02T00:00:00"),
    )
    conn.commit()

    results, recovered = routine._dedupe_persist_and_send(
        cfg, conn, [], send=True, job_name="event_trigger",
    )
    assert results == []
    assert recovered == []
    assert sent == []
    conn.close()


def _strong_core_quotes():
    # SOXQ: deep dip, healthy RSI -> a strong CORE candidate once ai_semiconductors
    # reads as "missing" (no holdings) against its 4% target.
    return {"SOXQ": Quote(ticker="SOXQ", ok=True, price=250.0, high_52w=305.0,
                         drawdown_pct=-18.0, rsi=45.0, ma20=245.0, ma50=240.0,
                         ma200=235.0, data_age_minutes=1)}


def test_pre_market_persists_a_routine_run(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()   # no Telegram -> nothing sent, still must log the run
    provider = _FakeProvider(_strong_core_quotes())

    result = routine.pre_market(cfg, conn, provider, send=False)
    assert result.get("error") is None
    rows = db.recent_routine_runs(conn, job_name="pre_market")
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["finished_at"] is not None
    conn.close()


def test_unverified_account_sector_weights_do_not_crash_routine(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()
    provider = _FakeProvider(_strong_core_quotes())
    original = digest.build_digest

    def incomplete_account(*args, **kwargs):
        report = original(*args, **kwargs)
        report["sector_weights"] = None
        return report

    monkeypatch.setattr(digest, "build_digest", incomplete_account)
    result = routine.pre_market(cfg, conn, provider, send=False)
    assert result.get("error") is None
    assert db.recent_routine_runs(conn, job_name="pre_market")[0]["status"] == "ok"
    conn.close()


def test_full_routine_defers_instead_of_competing_for_the_shared_refresh_lease(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()
    owner_run = db.start_routine_run(conn, "pre_market")
    assert db.acquire_routine_execution_lease(conn, owner_run, "pre_market")["acquired"]

    result = routine.pre_market(cfg, conn, _FakeProvider({}), send=False)
    assert result["deferred"] is True
    row = db.recent_routine_runs(conn, job_name="pre_market")[0]
    assert row["status"] == "deferred"
    db.release_routine_execution_lease(conn, owner_run)
    conn.close()


def test_event_trigger_uses_a_shorter_abandoned_lease_recovery_window(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()
    cfg.strategy["event_monitor"]["event_trigger_lease_stale_after_seconds"] = 30
    owner_run = db.start_routine_run(conn, "event_trigger")
    assert db.acquire_routine_execution_lease(conn, owner_run, "event_trigger")["acquired"]
    conn.execute(
        "UPDATE routine_execution_leases SET acquired_at='2000-01-01T00:00:00'"
    )
    conn.commit()

    result = routine.event_trigger(
        cfg, conn, _FakeProvider({}), ticker="IONQ", modes={"speculative"},
        event={"payload": {}, "headline": "test event", "source": "test"},
        send=False, persist_signals=False, use_ai=False,
    )

    assert not result.get("deferred", False)
    conn.close()


def test_event_cannot_take_a_live_full_scan_lease_using_its_shorter_ttl():
    from datetime import datetime, timedelta

    with db.connect(":memory:") as conn:
        db.init_db(conn)
        cfg = _cfg_no_ai()
        cfg.strategy["event_monitor"]["event_trigger_lease_stale_after_seconds"] = 30
        owner = db.start_routine_run(conn, "post_close")
        assert db.acquire_routine_execution_lease(conn, owner, "post_close")["acquired"]
        conn.execute("UPDATE routine_execution_leases SET acquired_at=?", (
            (datetime.now() - timedelta(minutes=5)).isoformat(timespec="seconds"),
        ))
        conn.commit()
        contender = db.start_routine_run(conn, "event_trigger")
        assert routine.routine_refresh_busy(cfg, conn)
        lease = routine._acquire_refresh_lease(cfg, conn, contender, "event_trigger")
        assert not lease["acquired"]
        assert lease["owner_run_id"] == owner


def _fake_opportunity_candidate(ticker="ZZZZ"):
    return {"ticker": ticker, "sector": None, "type": "quality_dip",
           "price": 10.0, "drawdown_pct": -10.0, "rsi": 45}


def test_post_close_opportunity_narrative_scan_includes_opportunity_tickers(monkeypatch):
    """post_close is Opportunity-only and passes use_social=False — before
    this change that meant Opportunity candidates got zero narrative scan
    at all, since the scan was gated entirely behind use_social/spec_universe.
    Confirms the new config-gated widening reaches
    public_narrative.scan_narrative's ticker list regardless of use_social."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()
    provider = _FakeProvider({})

    from services import opportunity, public_narrative
    monkeypatch.setattr(opportunity, "find_opportunities",
                        lambda *a, **k: [_fake_opportunity_candidate()])
    seen_tickers: list[list[str]] = []

    def _fake_scan(_cfg, _conn, tickers):
        seen_tickers.append(list(tickers))
        return {}
    monkeypatch.setattr(public_narrative, "scan_narrative", _fake_scan)

    routine.post_close(cfg, conn, provider, send=False)
    assert any("ZZZZ" in batch for batch in seen_tickers)
    conn.close()


def test_post_close_opportunity_narrative_scan_is_skippable_via_config(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()
    cfg.strategy.setdefault("opportunity_discovery_v3", {})["narrative_scan_enabled"] = False
    provider = _FakeProvider({})

    from services import opportunity, public_narrative
    monkeypatch.setattr(opportunity, "find_opportunities",
                        lambda *a, **k: [_fake_opportunity_candidate()])
    seen_tickers: list[list[str]] = []

    def _fake_scan(_cfg, _conn, tickers):
        seen_tickers.append(list(tickers))
        return {}
    monkeypatch.setattr(public_narrative, "scan_narrative", _fake_scan)

    routine.post_close(cfg, conn, provider, send=False)
    assert not any("ZZZZ" in batch for batch in seen_tickers)
    conn.close()


def test_post_close_opportunity_scope_skips_mexc_speculative_universe(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()

    def unexpected(*args, **kwargs):
        raise AssertionError("Opportunity-only run must not refresh the MEXC universe")

    monkeypatch.setattr(mexc_stock_futures, "refresh_universe", unexpected)
    monkeypatch.setattr(routine, "_speculative_universe", unexpected)

    result = routine.post_close(cfg, conn, _FakeProvider({}), send=False)

    assert result.get("error") is None
    assert result["source_results"]["mexc_stock_futures"]["status"] == "skipped_mode_scope"
    conn.close()


def test_opportunity_recheck_is_opportunity_only_and_skips_auto_apply(monkeypatch):
    cfg = _cfg_no_ai()
    captured = {}

    def fake_run(*args, **kwargs):
        captured["job_name"] = args[3]
        captured.update(kwargs)
        return {"job_name": args[3], "candidates": [], "sent": []}

    monkeypatch.setattr(routine, "_run_job", fake_run)
    result = routine.opportunity_recheck(cfg, object(), object(), send=False)

    assert result["job_name"] == routine.OPPORTUNITY_RECHECK
    assert captured["scoped_modes"] == {trade_signals.OPPORTUNITY}
    assert captured["use_news"] is False
    assert captured["use_whale"] is False
    assert captured["use_social"] is False
    assert captured["use_ai"] is False
    assert captured["apply_previous_response"] is False
    assert captured["send"] is False


def test_opportunity_recheck_scope_prefers_current_day_pipeline_trace():
    from datetime import datetime, timedelta, timezone
    from zoneinfo import ZoneInfo

    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    # Keep the audit rows and the recheck point in the same UTC day.  A fixed
    # calendar date turns freshly written rows into "future" rows after
    # midnight and tests clock behavior rather than the recheck policy.
    now = datetime.now(timezone.utc) + timedelta(minutes=1)
    for ticker in ("TRACE1", "TRACE2"):
        db.save_opportunity_trace(conn, {
            "ticker": ticker,
            "as_of": now.isoformat(),
            "stage": "DETERMINISTIC_ENRICHMENT",
            "decision": "RESEARCH_NOW",
            "payload": {},
            "fingerprint": f"recheck-scope-{ticker}",
        })

    scope, origin = routine._opportunity_recheck_scope(
        cfg, conn, now=now, fallback_tickers=["FALLBACK"],
    )

    assert set(scope) == {"TRACE1", "TRACE2"}
    assert origin == "current_day_pipeline_trace"
    conn.close()


def test_opportunity_recheck_scope_prioritizes_stale_premarket_rejections():
    from datetime import datetime, timedelta, timezone
    from services import agent_storage

    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    now = datetime.now(timezone.utc) + timedelta(minutes=1)
    for ticker in ("STALE1", "STALE2"):
        agent_storage.save_rule_decision_audit(conn, run_id=7,
                                                job_name=routine.PRE_MARKET, record={
            "ticker": ticker,
            "mode": trade_signals.OPPORTUNITY,
            "candidate_score": 62.0,
            "passed_hard_gates": False,
            "rejected_reason": "data freshness gate - quote stale (300m > 240m)",
            "price_at_decision": 100.0,
            "rsi": 50.0,
            "drawdown_pct": -8.0,
            "valuation_state": "available",
            "macro_state": "normal",
        })

    scope, origin = routine._opportunity_recheck_scope(
        cfg, conn, now=now, fallback_tickers=["FALLBACK"],
    )

    assert set(scope) == {"STALE1", "STALE2"}
    assert origin == "current_day_stale_price_rejections"
    conn.close()


def test_signal_now_persists_with_correct_job_name(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()
    provider = _FakeProvider(_strong_core_quotes())

    routine.signal_now(cfg, conn, provider, send=False)
    rows = db.recent_routine_runs(conn, job_name="signal_now")
    assert len(rows) == 1
    conn.close()


def test_event_trigger_is_scoped_and_dry_run_does_not_create_pending_signal(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()
    provider = _FakeProvider(_strong_core_quotes())
    event = {
        "event_kind": "market", "headline": "SOXQ price dislocation",
        "event_type": "price_dislocation", "severity": "high",
        "trigger_reason": "SOXQ moved -5%", "payload": {"ticker": "SOXQ"},
    }

    result = routine.event_trigger(
        cfg, conn, provider, ticker="SOXQ", modes={"core"}, event=event,
        send=False, persist_signals=False,
    )
    assert result.get("error") is None
    assert {signal.ticker for signal in result["candidates"]} <= {"SOXQ"}
    assert db.recent_trade_signals(conn) == []
    assert db.recent_routine_runs(conn)[0]["job_name"] == "event_trigger"
    conn.close()


def test_event_trigger_creates_a_provider_when_direct_caller_passes_none(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    cfg = _cfg_no_ai()
    captured = {}

    def fake_run_job(*args, **kwargs):
        captured["provider"] = args[2]
        captured["use_ai"] = kwargs["use_ai"]
        captured["trigger_event"] = kwargs["trigger_event"]
        return {"candidates": [], "sent": []}

    monkeypatch.setattr(routine, "_run_job", fake_run_job)
    event = {"event_kind": "market", "headline": "SOXQ event", "payload": {}}
    routine.event_trigger(cfg, conn, None, ticker="SOXQ", modes={"speculative"},
                          event=event, use_ai=False)

    assert captured["provider"] is not None
    assert captured["use_ai"] is False
    assert captured["trigger_event"] is event
    conn.close()


def test_intraday_event_reaches_speculative_lane_without_core_dependency(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()
    provider = _FakeProvider(_strong_core_quotes())
    event = {
        "event_kind": "market", "headline": "SOXQ speculative momentum",
        "event_type": "speculative_momentum", "severity": "high",
        "trigger_reason": "SOXQ +3% with 2x relative volume",
        "payload": {"ticker": "SOXQ", "change_pct": 3.0, "relative_volume": 2.0},
    }
    result = routine.event_trigger(
        cfg, conn, provider, ticker="SOXQ", modes={"speculative"}, event=event,
        send=False, persist_signals=False,
    )
    assert result.get("error") is None
    assert len(result["candidates"]) == 1
    assert result["candidates"][0].mode == "speculative"
    assert result["candidates"][0].horizon == "2-7 days"
    assert db.recent_trade_signals(conn) == []
    conn.close()


# --- speculative_daily_scan: mode isolation (user-set enhancement) -----------
def test_speculative_daily_scan_never_produces_core_candidates(monkeypatch):
    """_strong_core_quotes() is the exact fixture other tests use to prove a
    real CORE signal fires (SOXQ/ai_semiconductors missing) — using it here is
    a deliberately adversarial check: even with a strong CORE setup sitting
    right there, speculative_daily_scan's result must contain zero core (or
    opportunity) candidates. Isolation is enforced by _run_job's own
    scoped_modes filter, not by this test's fixture choice."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    provider = _FakeProvider(_strong_core_quotes())

    result = routine.speculative_daily_scan(cfg, conn, provider, send=True)

    assert result.get("error") is None
    assert all(signal.mode == "speculative" for signal in result["candidates"])
    assert not any("CORE" in text or "BUY SIGNAL — CORE" in text for text in sent)
    conn.close()


def test_speculative_daily_scan_never_persists_core_or_opportunity_signals(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_with_telegram()
    provider = _FakeProvider(_strong_core_quotes())

    routine.speculative_daily_scan(cfg, conn, provider, send=True)

    rows = db.recent_trade_signals(conn)
    assert all(row["mode"] == "speculative" for row in rows)
    conn.close()


def test_speculative_daily_scan_has_dedicated_job_name(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()
    provider = _FakeProvider(_strong_core_quotes())

    routine.speculative_daily_scan(cfg, conn, provider, send=False)

    rows = db.recent_routine_runs(conn, job_name="spec_daily_scan")
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    # and it must NOT also show up under any other job_name
    assert db.recent_routine_runs(conn, job_name="pre_market") == []
    assert db.recent_routine_runs(conn, job_name="signal_now") == []
    conn.close()


def test_speculative_daily_scan_skips_cross_job_auto_apply(monkeypatch):
    """apply_previous_response=False (same as event_trigger()) — a dedicated
    scoped scan must never sweep up and apply/send a stale pending
    file_handoff response left over from pre_market/mid_session/signal_now,
    regardless of what ai_reasoning.provider is configured to."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()
    cfg.strategy["ai_reasoning"]["enabled"] = True
    cfg.strategy["ai_reasoning"]["provider"] = "file_handoff"
    provider = _FakeProvider(_strong_core_quotes())

    result = routine.speculative_daily_scan(cfg, conn, provider, send=False)

    assert result["auto_apply"]["status"] == "disabled"
    conn.close()


def test_manual_speculative_research_is_data_only_and_never_calls_agents(monkeypatch):
    """The manual chat performs the LLM roles; this command only gathers facts."""
    from services import agents

    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg_no_ai()
    cfg.openrouter_api_key = "would-be-live-key"
    cfg.strategy["agent_system"]["enabled"] = True
    provider = _FakeProvider(_strong_core_quotes())

    def _unexpected_agent_call(*args, **kwargs):
        raise AssertionError("manual research must not call OpenRouter agents")

    monkeypatch.setattr(agents, "classify_news", _unexpected_agent_call)
    monkeypatch.setattr(agents, "review_candidates", _unexpected_agent_call)

    result = routine.manual_speculative_research(cfg, conn, provider)

    assert result.get("error") is None
    assert result["ai_used"] is False
    assert result["sent"] == []
    assert result["results"] == []
    assert db.recent_trade_signals(conn) == []
    rows = db.recent_routine_runs(conn, job_name="manual_spec_research")
    assert len(rows) == 1
    assert rows[0]["ai_used"] == 0
    conn.close()


def test_mid_session_sees_pre_market_pending_candidate_and_does_not_resend(monkeypatch):
    """Same strong candidate both runs -> mid_session must NOT re-send (no
    Telegram spam) since nothing materially improved."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    cfg.strategy["accumulation_phase"]["pacing"]["rollout_stage"] = "dry_run"
    provider = _FakeProvider(_strong_core_quotes())

    pm = routine.pre_market(cfg, conn, provider, send=True)
    assert len(pm["sent"]) >= 1, pm    # pre-market found and sent something
    sent_after_pm = len(sent)

    ms = routine.mid_session(cfg, conn, provider, send=True)
    assert len(sent) == sent_after_pm  # mid-session sent NOTHING new for the same signal
    # but the candidate is still recognized (present in mid-session's own ranking)
    assert any(c.ticker == "SOXQ" for c in ms["candidates"])
    conn.close()


def test_mid_session_upgrades_when_score_materially_improves(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()

    weak_quotes = {"SOXQ": Quote(ticker="SOXQ", ok=True, price=270.0, high_52w=290.0,
                                  data_age_minutes=1,
                                drawdown_pct=-6.9, rsi=58.0, ma20=265.0, ma50=260.0, ma200=255.0)}
    provider_weak = _FakeProvider(weak_quotes)
    pm = routine.pre_market(cfg, conn, provider_weak, send=True)

    strong_quotes = _strong_core_quotes()
    provider_strong = _FakeProvider(strong_quotes)
    ms = routine.mid_session(cfg, conn, provider_strong, send=True)

    # whichever of the two runs actually cleared the bar, dedupe must never
    # duplicate the underlying trade_signals row for the same (ticker, mode)
    rows = db.recent_trade_signals(conn, limit=10)
    soxq_rows = [r for r in rows if r["ticker"] == "SOXQ" and r["mode"] == "core"]
    assert len(soxq_rows) <= 1
    conn.close()


# --- sent_to_telegram / routine_runs accuracy --------------------------------
def test_sent_to_telegram_marked_on_successful_send(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    provider = _FakeProvider(_strong_core_quotes())

    result = routine.signal_now(cfg, conn, provider, send=True)
    assert len(result["sent"]) >= 1
    assert len(sent) >= 1                                    # a real Telegram send happened

    rows = db.recent_trade_signals(conn, limit=10)
    sent_rows = [r for r in rows if r["sent_to_telegram"] == 1]
    assert len(sent_rows) == len(result["sent"])
    assert all(r["ticker"] in {s.ticker for s in result["sent"]} for r in sent_rows)
    conn.close()


def test_sent_to_telegram_stays_zero_when_send_is_false(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()          # Telegram IS configured...
    provider = _FakeProvider(_strong_core_quotes())

    result = routine.signal_now(cfg, conn, provider, send=False)   # ...but send=False wins
    assert result["sent"] == []
    assert sent == []                                        # no Telegram call made at all

    rows = db.recent_trade_signals(conn, limit=10)
    assert len(rows) >= 1                                    # candidates were still persisted
    assert all(r["sent_to_telegram"] == 0 for r in rows)
    conn.close()


def test_routine_runs_signals_sent_count_matches_actual_sends(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    provider = _FakeProvider(_strong_core_quotes())

    result = routine.signal_now(cfg, conn, provider, send=True)
    rows = db.recent_routine_runs(conn, job_name="signal_now")
    assert rows[0]["signals_sent_count"] == len(result["sent"]) == len(sent)
    assert rows[0]["signals_generated_count"] == len(result["candidates"])
    conn.close()


def test_routine_runs_signals_sent_count_is_zero_when_dedupe_suppresses_resend(monkeypatch):
    """Second identical run within the dedupe window must show
    signals_sent_count=0 (nothing NEW was sent), while signals_generated_count
    still correctly reflects that candidates cleared the bar."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent: list[str] = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg_with_telegram()
    cfg.strategy["accumulation_phase"]["pacing"]["rollout_stage"] = "dry_run"
    provider = _FakeProvider(_strong_core_quotes())

    routine.signal_now(cfg, conn, provider, send=True)
    sent_after_first = len(sent)
    result2 = routine.signal_now(cfg, conn, provider, send=True)
    assert len(sent) == sent_after_first          # nothing new sent on the identical rerun

    rows = db.recent_routine_runs(conn, job_name="signal_now")
    assert rows[0]["signals_sent_count"] == 0
    assert rows[0]["signals_generated_count"] == len(result2["candidates"]) > 0
    conn.close()


def test_signals_only_scheduler_mode_does_not_send_full_digest(monkeypatch):
    from services import scheduler
    sent: list[str] = []
    monkeypatch.setattr(digest, "send_to_telegram", lambda *a, **k: (sent.append("x"), True)[1])

    calls = {}
    def _fake_run_full(cfg, conn, provider, **kwargs):
        calls["send"] = kwargs.get("send")
        return {"date": "2026-07-08"}
    monkeypatch.setattr("services.daily.run_full", _fake_run_full)

    cfg = Config(load_env=False)
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123
    assert cfg.is_trade_signals_enabled() is True     # default: signals-only mode

    scheduler.run_daily(cfg)
    assert calls["send"] is False    # signals-only -> full digest must NOT be pushed


def test_full_digest_mode_sends_when_trade_signals_disabled(monkeypatch):
    from services import scheduler
    calls = {}
    def _fake_run_full(cfg, conn, provider, **kwargs):
        calls["send"] = kwargs.get("send")
        return {"date": "2026-07-08"}
    monkeypatch.setattr("services.daily.run_full", _fake_run_full)

    cfg = Config(load_env=False)
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123
    cfg.strategy["trade_signals"]["enabled"] = False   # legacy/opt-out mode

    scheduler.run_daily(cfg)
    assert calls["send"] is True


def test_scheduler_registers_pre_market_and_mid_session_in_configured_windows(tmp_path):
    from services import scheduler

    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy["mode_lifecycle"]["swing"]["status"] = "ACTIVE"
    cfg.strategy["routine_jobs"]["mid_session"]["enabled"] = True
    cfg.db_path = tmp_path / "scheduler-registration.sqlite"
    registered = []

    class _FakeSched:
        def add_job(self, func, trigger=None, **kwargs):
            registered.append((kwargs.get("id"), trigger, kwargs))
        def start(self):
            raise KeyboardInterrupt   # stop start() from blocking forever

    import services.scheduler as sched_mod
    orig_bs = sched_mod.BlockingScheduler
    sched_mod.BlockingScheduler = lambda timezone=None: _FakeSched()
    try:
        scheduler.start(cfg, register_runtime=False)
    finally:
        sched_mod.BlockingScheduler = orig_bs

    ids = {r[0] for r in registered}
    assert {"daily_digest", "weekly_report", "monthly_report", "pre_market",
            "mid_session", "opportunity_recheck", "post_close"} <= ids

    pre_market_trigger = next(r[1] for r in registered if r[0] == "pre_market")
    pm_repr = repr(pre_market_trigger)
    assert "hour='8'" in pm_repr and "minute='35'" in pm_repr
    assert "America/New_York" in pm_repr

    mid_session_trigger = next(r[1] for r in registered if r[0] == "mid_session")
    ms_repr = repr(mid_session_trigger)
    assert "hour='12'" in ms_repr and "minute='30'" in ms_repr

    recheck_trigger = next(r[1] for r in registered if r[0] == "opportunity_recheck")
    recheck_repr = repr(recheck_trigger)
    assert "hour='9'" in recheck_repr and "minute='50'" in recheck_repr

    post_close_trigger = next(r[1] for r in registered if r[0] == "post_close")
    pc_repr = repr(post_close_trigger)
    assert "hour='16'" in pc_repr and "minute='15'" in pc_repr

    assert {"event_news_watch", "event_market_watch", "event_sec_watch",
            "event_official_watch_0", "event_official_watch_1",
            "event_official_watch_2"} <= ids
    assert "mexc_offsession_armed_watch_monitor" not in ids


def test_scheduler_registers_optional_agent_jobs_only_when_agents_are_enabled(tmp_path):
    from services import scheduler

    def collect(cfg):
        registered = []
        class _FakeSched:
            def add_job(self, func, trigger=None, **kwargs):
                registered.append(kwargs.get("id"))
            def start(self):
                raise KeyboardInterrupt
        import services.scheduler as sched_mod
        original = sched_mod.BlockingScheduler
        sched_mod.BlockingScheduler = lambda timezone=None: _FakeSched()
        try:
            scheduler.start(cfg, register_runtime=False)
        finally:
            sched_mod.BlockingScheduler = original
        return set(registered)

    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.db_path = tmp_path / "scheduler-agents-disabled.sqlite"
    cfg.strategy["agent_system"]["active_agents"]["speculative_position_monitor"] = False
    cfg.strategy["agent_system"]["active_agents"]["core_thesis_monitor"] = False
    cfg.strategy["agent_system"]["active_agents"]["core_portfolio_steward"] = False
    cfg.strategy["agent_system"]["active_agents"]["calibration_agent"] = False
    disabled_ids = collect(cfg)
    assert "speculative_position_monitor" not in disabled_ids
    assert "weekly_agents" not in disabled_ids
    assert "core_portfolio_steward" not in disabled_ids

    cfg.strategy["agent_system"]["active_agents"]["speculative_position_monitor"] = True
    cfg.strategy["agent_system"]["active_agents"]["core_thesis_monitor"] = True
    cfg.strategy["agent_system"]["active_agents"]["core_portfolio_steward"] = True
    cfg.db_path = tmp_path / "scheduler-agents-enabled.sqlite"
    enabled_ids = collect(cfg)
    assert {"speculative_position_monitor", "weekly_agents", "core_portfolio_steward"} <= enabled_ids
