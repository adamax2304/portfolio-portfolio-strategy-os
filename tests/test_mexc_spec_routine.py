"""services/mexc_spec_routine.py — the two full-MEXC-universe premarket/
opening jobs. Mode isolation, full-universe usage (not the rotating
candidate_symbols batch), the select_final_signals/generate_signals/
review_candidates/_dedupe_persist_and_send bypass, the >=3-candidate
speculative_catalyst_validator batching, Armed Watch / qualified-queue
routing, Telegram message kinds, off-session-monitor non-interference, and
the long-only / zero-automatic-trades invariants."""
import math
import json
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from app import main as app_main
from app.config import Config
from services import (
    agents, armed_watch, db, digest, intraday_data, mexc_spec_routine,
    mexc_stock_futures, news, trade_signals,
)
from services.prices import Quote


class _FakeProvider:
    def __init__(self, quotes=None):
        self._quotes = quotes or {}

    def get_quotes(self, tickers, use_cache=True):
        return {t: self._quotes[t] for t in tickers if t in self._quotes}

    def get_quote(self, ticker, use_cache=True):
        return self._quotes.get(ticker, Quote(ticker=ticker, ok=False))


def _cfg():
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy["mexc_spec_routine"]["enabled"] = True
    cfg.strategy["mexc_spec_routine"]["premarket"]["enabled"] = True
    cfg.strategy["mexc_spec_routine"]["opening"]["enabled"] = True
    cfg.strategy["agent_system"]["active_agents"]["speculative_catalyst_validator"] = True
    cfg.strategy["ai_reasoning"]["enabled"] = False
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123
    return cfg


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    # apply_signal_policy() downgrades a "buy" action when there's no real
    # Global Risk snapshot (unknown risk = be cautious) — seed a normal
    # regime so a fully-confirmed candidate isn't silently downgraded to a
    # watch by this unrelated safety mechanism. Matches test_armed_watch.py.
    db.save_global_market_risk_snapshot(conn, {
        "regime": "NORMAL", "global_score": 10,
        "policy": {"speculative_size_multiplier": 1.0,
                  "new_speculative_entries": "ALLOWED",
                  "breakout_entries": "ALLOWED"},
    })
    return conn


def _seed_universe(conn, pairs):
    """pairs: list of (underlying_ticker, symbol_prefix)."""
    db.upsert_mexc_stock_futures(conn, [
        {"symbol": f"{prefix}STOCK_USDT", "ticker": f"MEXC:{prefix}STOCK_USDT",
         "underlying_ticker": underlying, "quote_coin": "USDT", "active": 1,
         "contract_size": 0.01, "max_leverage": 20}
        for underlying, prefix in pairs
    ])


def _patch_common(monkeypatch, sent=None):
    monkeypatch.setattr(mexc_stock_futures, "refresh_universe",
                        lambda *a, **k: {"status": "disabled", "contracts": 0, "active": 0})
    monkeypatch.setattr(news, "run_pipeline", lambda *a, **k: [])
    monkeypatch.setattr(intraday_data, "fetch_snapshots", lambda *a, **k: {
        "status": "empty", "provider": "test", "snapshots": [], "error": None,
    })
    monkeypatch.setattr(intraday_data, "fetch_extended_hours_quotes", lambda *a, **k: {})
    # Legacy routine tests exercise routing/agent behavior, not live MEXC
    # off-session discovery. Dedicated tests below cover that bridge.
    monkeypatch.setattr(
        mexc_spec_routine, "_apply_mexc_offsession_discovery",
        lambda _cfg, candidates, **_kwargs: (list(candidates), {
            "attempted": 0, "watch_candidates": 0, "data_blocked": [], "setups": {},
        }),
    )

    def _fake_send(token, chat_id, text):
        if sent is not None:
            sent.append(text)
        return True
    monkeypatch.setattr(digest, "send_to_telegram", _fake_send)


def _signal(ticker, **overrides):
    value = dict(
        ticker=ticker, mode="speculative", action="armed_watch", amount_usd=10.0,
        score=70.0, confidence=70.0, horizon="2-7 days", thesis=["breakout setup"],
        risks=["wait for confirmation"], entry_price=100.0,
        entry_tiers={"preferred": 100.0, "confirmation": 103.0},
        stop_price=95.0, target_prices=[112.0, 120.0],
        setup_type="Momentum Breakout", signal_status="READY",
        data_freshness="FRESH", precision_allowed=True,
        sector="ai_semiconductors", analysis_ticker=ticker.replace("MEXC:", "").replace("STOCK_USDT", ""),
        ai_review_details={
            "decision_trace": {"agent_pipeline_status": "applied"},
            "require_explicit_event_check": True,
            "event_check": {"status": "NO_MATERIAL_EVENT_RISK", "checked": True},
            "trade_construction": {"direction": "long"},
        },
    )
    value.update(overrides)
    return trade_signals.TradeSignal(**value)


def _stub_agent_funnel(monkeypatch, *, validate_calls: list | None = None,
                       news_calls: list | None = None,
                       research_calls: list | None = None,
                       review_calls: list | None = None):
    """Keep every candidate as-is through the funnel (no LLM network, no
    behavior change) while recording call shape for the batching test."""
    from services import agents

    monkeypatch.setattr(agents, "classify_news", lambda *a, **k: (
        news_calls.append(k.get("news_items")) if news_calls is not None else None,
        {"reviews": [], "calls": 0},
    )[-1])

    from services.agents import research_agent, speculative_catalyst_validator, signal_review_agent

    def fake_research(cfg, conn, runner, candidates, report, news_reviews, quotes, **kwargs):
        if research_calls is not None:
            research_calls.append({"candidates": list(candidates), **kwargs})
        return {
            "briefs": {
                (signal.ticker.upper(), signal.mode): {"ticker": signal.ticker}
                for signal in candidates
            },
            "calls": 0, "cost_usd": 0.0,
        }
    monkeypatch.setattr(research_agent, "research", fake_research)

    def fake_validate(cfg, runner, candidates, report, news_reviews, briefs, **kwargs):
        if validate_calls is not None:
            validate_calls.append(list(candidates))
        return list(candidates), {"outcomes": {}, "calls": 1, "cost_usd": 0.0}
    monkeypatch.setattr(speculative_catalyst_validator, "validate", fake_validate)

    def fake_review(cfg, runner, candidates, report, news_reviews, briefs,
                    spec_debate=None, **kwargs):
        if review_calls is not None:
            review_calls.append(list(candidates))
        return list(candidates), {"applied": True, "outcomes": {}, "calls": 1, "cost_usd": 0.0,
                                  "status": "applied"}
    monkeypatch.setattr(signal_review_agent, "review", fake_review)


# --- full-universe usage, not the rotating batch ----------------------------
def test_run_premarket_uses_full_universe_not_rotating_batch(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU"), ("CRWV", "CRWV")])

    captured = {}
    def fake_build(cfg, state, conn, quotes, spec_universe, **kwargs):
        captured["spec_universe"] = list(spec_universe)
        captured["max_candidates"] = kwargs.get("max_candidates")
        captured["unbounded_candidates"] = kwargs.get("unbounded_candidates")
        captured["require_configured_score_floor"] = kwargs.get(
            "require_configured_score_floor"
        )
        return []
    monkeypatch.setattr(trade_signals, "build_speculative_signals", fake_build)
    _stub_agent_funnel(monkeypatch)

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)

    assert result["ok"] is True
    assert set(captured["spec_universe"]) == {"MEXC:MUSTOCK_USDT", "MEXC:CRWVSTOCK_USDT"}
    assert result["tickers_scanned"] == 2
    assert captured["unbounded_candidates"] is False
    assert captured["require_configured_score_floor"] is False
    assert captured["max_candidates"] == 72
    # full_universe_symbols, never the rotating candidate_symbols batch
    assert set(captured["spec_universe"]) == set(mexc_stock_futures.full_universe_symbols(cfg, conn))
    conn.close()


def test_run_opening_also_scans_full_universe(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])

    captured = {}
    def fake_build(cfg, state, conn, quotes, spec_universe, **kwargs):
        captured["spec_universe"] = list(spec_universe)
        return []
    class Provider(_FakeProvider):
        def get_quotes(self, tickers, use_cache=True, **kwargs):
            captured["use_cache"] = use_cache
            return super().get_quotes(tickers, use_cache=use_cache)
    monkeypatch.setattr(trade_signals, "build_speculative_signals", fake_build)
    _stub_agent_funnel(monkeypatch)

    result = mexc_spec_routine.run_opening(
        cfg, conn, Provider(), send=False,
        now=datetime(2026, 8, 24, 10, 5, tzinfo=ZoneInfo("America/New_York")),
    )
    assert result["ok"] is True
    assert captured["spec_universe"] == ["MEXC:MUSTOCK_USDT"]
    assert captured["use_cache"] is True
    conn.close()


def test_opening_before_regular_session_routes_to_premarket(monkeypatch):
    captured = {}

    def fake_run(cfg, conn, provider, **kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(mexc_spec_routine, "_run", fake_run)
    result = mexc_spec_routine.run_opening(
        _cfg(), object(), _FakeProvider(), send=False,
        now=datetime(2026, 8, 24, 8, 58, tzinfo=ZoneInfo("America/New_York")),
    )

    assert result["ok"] is True
    assert captured["job_name"] == mexc_spec_routine.PREMARKET
    assert captured["requested_job_name"] == mexc_spec_routine.OPENING
    assert captured["session_route"] == "OPENING_TO_PREMARKET:PREMARKET"


def test_mexc_offsession_discovery_cannot_build_a_watch_from_contract_levels(monkeypatch):
    cfg = _cfg()
    signal = _signal("MEXC:MUSTOCK_USDT", action="watch", confidence=55.0)
    signal.ai_review_details["intraday_setup_v2"] = {
        "status": "DATA_BLOCKED", "setup_type": "NONE",
        "offsession_discovery_required": True,
    }
    monkeypatch.setattr(
        mexc_stock_futures, "fetch_offsession_market_quality",
        lambda *a, **k: {"status": "PASS", "activation_allowed": True,
                         "last": 101.0, "fair": 101.0, "bid": 100.99, "ask": 101.01},
    )
    monkeypatch.setattr(
        mexc_stock_futures, "build_offsession_breakout_setup",
        lambda *a, **k: {
            "status": "WAIT", "ready": False, "price": 101.0,
            "breakout_level": 102.0, "support_level": 99.0, "support_1h": 98.5,
            "last_closed_at": "2026-08-24T12:45:00+00:00", "bar_age_minutes": 4.0,
            "reasons": ["two closed MEXC 15m candles have not held above the fresh breakout level"],
        },
    )

    output, diagnostics = mexc_spec_routine._apply_mexc_offsession_discovery(
        cfg, [signal], now=datetime(2026, 8, 24, 8, 58, tzinfo=ZoneInfo("America/New_York")),
    )

    assert output == []
    assert diagnostics["status"] == "external_underlying_required"
    assert diagnostics["watch_candidates"] == 0
    assert signal.action == "watch"


def test_construction_deadline_is_reported_as_deferral_not_agent_failure():
    payload = mexc_spec_routine._audit_payload({
        "construction_deferred": ["MEXC:MUSTOCK_USDT"],
        "construction_audit": [{
            "ticker": "MEXC:MUSTOCK_USDT", "deferred": True,
            "rejected_reason": "deferred: construction deadline",
        }],
    })

    assert payload["construction_deferred"] == ["MEXC:MUSTOCK_USDT"]
    assert payload["rejection_reason_counts"] == {
        "deep construction deferred for agent time": 1,
    }


def test_construction_queue_is_durable_and_clears_after_review():
    conn = _conn()
    _seed_universe(conn, [("MU", "MU")])
    contract = "MEXC:MUSTOCK_USDT"
    mapping = {contract: "MU"}

    counts = mexc_spec_routine._persist_construction_queue(
        conn, [{
            "ticker": contract, "score": 61.0, "selected": False,
            "deferred": True,
            "rejected_reason": "deferred: scheduled deep-analysis queue",
        }], run_id=None, job_name=mexc_spec_routine.PREMARKET,
        underlying_by_contract=mapping,
    )
    assert counts == {"deferred": 1, "reviewed": 0}
    assert mexc_spec_routine._construction_retry_contracts(conn) == [contract]

    counts = mexc_spec_routine._persist_construction_queue(
        conn, [{"ticker": contract, "score": 61.0, "selected": True}],
        run_id=None, job_name=mexc_spec_routine.OPENING,
        underlying_by_contract=mapping,
    )
    assert counts == {"deferred": 0, "reviewed": 1}
    assert mexc_spec_routine._construction_retry_contracts(conn) == []
    row = db.recent_speculative_shadow_candidates(conn, limit=1)[0]
    assert row["reason_code"] == "CONSTRUCTION_REVIEWED"
    conn.close()


def test_quote_coverage_failure_gets_bounded_uncached_retry(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])
    captured = {}

    class Provider(_FakeProvider):
        def __init__(self):
            super().__init__()
            self.cache_flags = []

        def get_quotes(self, tickers, use_cache=True, **kwargs):
            self.cache_flags.append(use_cache)
            if use_cache:
                quote = Quote(ticker="MU", ok=False)
                quote.data_coverage_status = "DEFERRED_PROVIDER_RETRY"
                return {"MU": quote}
            timestamp = datetime.now(timezone.utc).isoformat()
            return {"MU": Quote(
                ticker="MU", ok=True, price=100.0, source="retry",
                market_as_of=timestamp, as_of=timestamp,
            )}

    provider = Provider()

    def fake_build(cfg, state, conn, quotes, universe, **kwargs):
        captured["ok"] = quotes["MEXC:MUSTOCK_USDT"].ok
        captured["source"] = quotes["MEXC:MUSTOCK_USDT"].source
        return []

    monkeypatch.setattr(trade_signals, "build_speculative_signals", fake_build)
    _stub_agent_funnel(monkeypatch)
    result = mexc_spec_routine.run_premarket(cfg, conn, provider, send=False)

    assert result["quote_retry_requested"] == 1
    assert result["quote_retry_recovered"] == 1
    assert provider.cache_flags[:2] == [True, False]
    assert captured == {"ok": True, "source": "retry"}
    conn.close()


def test_offsession_rejects_mexc_candidate_when_external_intraday_has_no_setup():
    cfg = _cfg()
    conn = _conn()
    signal = _signal("MEXC:MUSTOCK_USDT")
    signal.ai_review_details["intraday_setup_v2"] = {
        "status": "OK", "setup_type": "NONE", "lane": "TECHNICAL",
        "reasons": ["external market has no confirmed 5m setup"],
    }
    audit = [{"ticker": signal.ticker, "mode": "speculative", "selected": True}]

    output = trade_signals._finalize_spec_v2_signals(
        cfg, conn, audit, [signal], allow_mexc_offsession_candidates=True,
    )

    assert output == []
    assert audit[0]["selected"] is False
    assert "no setup-specific intraday confirmation" in audit[0]["rejected_reason"]
    conn.close()


def test_opening_does_not_recheck_stale_underlying_from_mexc_bars(monkeypatch):
    cfg = _cfg()
    conn = _conn()
    signal = _signal("MEXC:MUSTOCK_USDT")
    signal.ai_review_details["intraday_setup_v2"] = {
        "status": "DATA_BLOCKED", "setup_type": "NONE",
        "reasons": ["external underlying quote is stale"],
    }
    audit = [{"ticker": signal.ticker, "mode": "speculative", "selected": True}]

    output = trade_signals._finalize_spec_v2_signals(
        cfg, conn, audit, [signal], allow_mexc_offsession_candidates=True,
    )

    assert output == []
    assert audit[0]["selected"] is False
    assert "DATA_BLOCKED" in audit[0]["rejected_reason"]
    conn.close()


def test_mexc_offsession_discovery_fails_closed_on_execution_quality(monkeypatch):
    cfg = _cfg()
    signal = _signal("MEXC:MUSTOCK_USDT", confidence=55.0)
    monkeypatch.setattr(
        mexc_stock_futures, "fetch_offsession_market_quality",
        lambda *a, **k: {"status": "BLOCKED", "activation_allowed": False,
                         "reasons": ["spread 2.0% exceeds limit"]},
    )
    monkeypatch.setattr(mexc_stock_futures, "build_offsession_breakout_setup", lambda *a, **k: {})

    output, diagnostics = mexc_spec_routine._apply_mexc_offsession_discovery(
        cfg, [signal], now=datetime(2026, 8, 24, 8, 58, tzinfo=ZoneInfo("America/New_York")),
    )

    assert output == []
    assert signal.confidence == 55.0
    assert diagnostics["status"] == "external_underlying_required"
    assert diagnostics["attempted"] == 0


def test_empty_universe_is_reported_not_crashed(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    # no contracts seeded at all
    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)
    assert result["ok"] is True
    assert result["tickers_scanned"] == 0
    assert "empty MEXC universe" in (result["error"] or "")
    conn.close()


# --- never calls the trimming/CORE-Opportunity orchestrators ----------------
def test_never_calls_select_final_signals_or_generate_signals(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])
    _stub_agent_funnel(monkeypatch)

    def boom(*a, **k):
        raise AssertionError("must not be called")
    monkeypatch.setattr(trade_signals, "select_final_signals", boom)
    monkeypatch.setattr(trade_signals, "generate_signals", boom)
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: [])

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)
    assert result["ok"] is True
    conn.close()


def test_never_calls_review_candidates_or_dedupe_persist_and_send(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])

    from services import agents, routine
    def boom(*a, **k):
        raise AssertionError("must not be called")
    monkeypatch.setattr(agents, "review_candidates", boom)
    monkeypatch.setattr(routine, "_dedupe_persist_and_send", boom)
    monkeypatch.setattr(trade_signals, "build_speculative_signals",
                        lambda *a, **k: [_signal("MEXC:MUSTOCK_USDT")])
    _stub_agent_funnel(monkeypatch)

    mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)
    assert db.recent_trade_signals(conn) == []  # never writes trade_signals either
    conn.close()


# --- speculative_catalyst_validator batching --------------------------------
def test_speculative_catalyst_validator_called_in_batches_of_at_most_3(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [(f"T{chr(65+i)}", f"T{chr(65+i)}") for i in range(7)])

    seven = [_signal(f"MEXC:T{chr(65+i)}STOCK_USDT", sector=None) for i in range(7)]
    for signal in seven:
        signal.ai_review_details["spec_lane"] = "EVENT_SPEC"
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: seven)
    validate_calls: list = []
    _stub_agent_funnel(monkeypatch, validate_calls=validate_calls)

    mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)

    assert len(validate_calls) == math.ceil(7 / 2)
    assert all(len(batch) <= 3 for batch in validate_calls)
    assert sum(len(batch) for batch in validate_calls) == 7
    conn.close()


def test_technical_momentum_bypasses_catalyst_but_event_spec_does_not(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    technical = _signal("MEXC:MUSTOCK_USDT")
    technical.ai_review_details["spec_lane"] = "TECHNICAL_SPEC"
    event = _signal("MEXC:CRWVSTOCK_USDT")
    event.ai_review_details["spec_lane"] = "EVENT_SPEC"
    catalyst_calls = []

    from services.agents import research_agent, signal_review_agent, speculative_catalyst_validator
    monkeypatch.setattr(mexc_spec_routine.agents, "active", lambda *a, **k: True)
    monkeypatch.setattr(research_agent, "research", lambda *a, **k: {
        "briefs": {
            (technical.ticker, technical.mode): {"ticker": technical.ticker},
            (event.ticker, event.mode): {"ticker": event.ticker},
        }, "calls": 0,
    })
    monkeypatch.setattr(
        speculative_catalyst_validator, "validate",
        lambda cfg, runner, candidates, *a, **k: (
            catalyst_calls.extend(signal.ticker for signal in candidates) or candidates,
            {"calls": 1, "outcomes": {
                (signal.ticker, signal.mode): {"verdict": "watch"}
                for signal in candidates
            }},
        ),
    )
    monkeypatch.setattr(signal_review_agent, "review", lambda cfg, runner, candidates, *a, **k: (
        candidates, {"applied": True, "calls": 1, "outcomes": {
            (signal.ticker, signal.mode): {"verdict": "watch", "reason": "reviewed"}
            for signal in candidates
        }},
    ))

    kept, result = mexc_spec_routine._run_agent_funnel(
        cfg, conn, run_id=None, job_name="test", candidates=[technical, event],
        news_reviews=[], news_gate={"complete": True, "classification_status": "no_items"},
        quotes={}, report={},
    )
    assert {signal.ticker for signal in kept} == {technical.ticker, event.ticker}
    assert catalyst_calls == [event.ticker]
    assert technical.ai_review_details["event_check"]["status"] == "NO_MATERIAL_EVENT_RISK"
    assert event.ai_review_details["event_check"]["status"] == "MATERIAL_EVENT_PRESENT"
    assert result["pipeline_status"] == "applied"
    conn.close()


def test_signal_review_batch_failure_retries_each_ticker(monkeypatch):
    from services.agents import signal_review_agent

    signals = [_signal("MEXC:MUSTOCK_USDT"), _signal("MEXC:CRWVSTOCK_USDT")]
    shapes = []

    def fake_review(cfg, runner, candidates, *args, **kwargs):
        shapes.append(len(candidates))
        if len(candidates) > 1:
            return candidates, {"applied": False, "calls": 1, "status": "schema_error"}
        signal = candidates[0]
        return candidates, {
            "applied": True, "calls": 1, "status": "ok",
            "outcomes": {(signal.ticker, signal.mode): {
                "verdict": "watch", "reason": "recovered",
            }},
        }

    monkeypatch.setattr(signal_review_agent, "review", fake_review)
    kept, result = signal_review_agent.review_with_recovery(
        _cfg(), SimpleNamespace(), signals, {}, [], {},
    )
    assert kept == signals
    assert shapes == [2, 1, 1]
    assert result["applied"] is True
    assert result["status"] == "recovered_individually"


def test_signal_review_single_failure_gets_one_bounded_retry(monkeypatch):
    from services.agents import signal_review_agent

    signal = _signal("MEXC:MUSTOCK_USDT")
    calls = []

    def fake_review(cfg, runner, candidates, *args, **kwargs):
        calls.append([item.ticker for item in candidates])
        if len(calls) == 1:
            return candidates, {
                "applied": False, "calls": 1, "cost_usd": 0.0,
                "status": "timeout", "outcomes": {},
            }
        return candidates, {
            "applied": True, "calls": 1, "cost_usd": 0.0, "status": "ok",
            "outcomes": {(signal.ticker, signal.mode): {
                "verdict": "watch", "reason": "recovered",
            }},
        }

    monkeypatch.setattr(signal_review_agent, "review", fake_review)
    kept, result = signal_review_agent.review_with_recovery(
        _cfg(), SimpleNamespace(), [signal], {}, [], {}, max_recovery_calls=1,
    )

    assert kept == [signal]
    assert calls == [[signal.ticker], [signal.ticker]]
    assert result["applied"] is True
    assert result["status"] == "recovered_individually"


def test_signal_review_deadline_prevents_new_agent_call(monkeypatch):
    from services.agents import signal_review_agent

    monkeypatch.setattr(
        signal_review_agent, "review",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("deadline must stop call")),
    )
    signals = [_signal("MEXC:MUSTOCK_USDT")]
    kept, result = signal_review_agent.review_with_recovery(
        _cfg(), SimpleNamespace(), signals, {}, [], {}, deadline_at=0.0,
    )
    assert kept == signals
    assert result["applied"] is False
    assert result["calls"] == 0
    assert result["status"] == "deadline_exceeded"
    assert result["unresolved_tickers"] == ["MEXC:MUSTOCK_USDT"]


def test_opening_reuses_daily_discovery_cache_and_marks_stale_underlying(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])
    old = Quote(
        ticker="MU", ok=True, price=100.0, source="test",
        market_as_of="2026-08-20T08:30:00-04:00",
        as_of="2026-08-20T08:30:00-04:00",
    )

    class Provider(_FakeProvider):
        def __init__(self):
            super().__init__({"MU": old})
            self.cache_flags = []

        def get_quotes(self, tickers, use_cache=True):
            self.cache_flags.append(use_cache)
            return super().get_quotes(tickers, use_cache=use_cache)

    provider = Provider()
    captured = {}

    def fake_build(cfg, state, conn, quotes, universe, **kwargs):
        captured["reason"] = getattr(quotes["MEXC:MUSTOCK_USDT"], "freshness_block_reason")
        captured["native_recheck"] = kwargs.get("allow_mexc_offsession_candidates")
        return []

    monkeypatch.setattr(trade_signals, "build_speculative_signals", fake_build)
    _stub_agent_funnel(monkeypatch)
    mexc_spec_routine.run_opening(
        cfg, conn, provider, send=False,
        now=datetime(2026, 8, 20, 10, 5, tzinfo=ZoneInfo("America/New_York")),
    )
    assert provider.cache_flags[0] is True
    assert "quote stale" in captured["reason"]
    assert captured["native_recheck"] is False
    conn.close()


def test_opening_refreshes_from_external_underlying_intraday(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])
    daily = Quote(
        ticker="MU", ok=True, price=100.0, source="daily",
        market_as_of="2026-08-19T16:00:00-04:00",
        as_of="2026-08-19T16:00:00-04:00",
    )
    monkeypatch.setattr(intraday_data, "fetch_snapshots", lambda *args, **kwargs: {
        "status": "ok", "provider": "alpaca_iex", "error": None,
        "snapshots": [{"ticker": "MU", "price": 101.5,
                       "as_of": "2026-08-20T10:04:00-04:00", "source": "alpaca_iex"}],
    })
    captured = {}

    def fake_build(cfg, state, conn, quotes, universe, **kwargs):
        quote = quotes["MEXC:MUSTOCK_USDT"]
        captured.update({
            "price": quote.price,
            "reason": getattr(quote, "freshness_block_reason"),
            "age": quote.data_age_minutes,
        })
        return []

    monkeypatch.setattr(trade_signals, "build_speculative_signals", fake_build)
    _stub_agent_funnel(monkeypatch)
    result = mexc_spec_routine.run_opening(
        cfg, conn, _FakeProvider({"MU": daily}), send=False,
        now=datetime(2026, 8, 20, 10, 5, tzinfo=ZoneInfo("America/New_York")),
    )
    assert captured["price"] == 101.5
    assert captured["reason"] is None
    assert result["intraday_snapshots"] == 1
    assert result["intraday_provider"] == "alpaca_iex"
    conn.close()


def test_routine_persists_per_ticker_zero_signal_audit(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])

    def fake_build(*args, **kwargs):
        kwargs["audit"].append({
            "ticker": "MEXC:MUSTOCK_USDT", "passed": False,
            "rejected_reason": "no supported intraday structure",
        })
        return []

    monkeypatch.setattr(trade_signals, "build_speculative_signals", fake_build)
    _stub_agent_funnel(monkeypatch)
    mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)
    row = db.recent_routine_runs(conn, job_name="mexc_spec_premarket", limit=1)[0]
    payload = json.loads(row["payload_json"])
    assert payload["construction_audit"][0]["ticker"] == "MEXC:MUSTOCK_USDT"
    assert payload["rejection_reason_counts"]["no supported intraday structure"] == 1
    conn.close()


def test_news_classification_respects_exhausted_routine_deadline(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])
    called = []
    monkeypatch.setattr(agents, "classify_news", lambda *args, **kwargs: called.append(True))
    rows = mexc_stock_futures.full_universe_rows(cfg, conn)

    reviews, calls, items, gate = mexc_spec_routine._classify_universe_news(
        cfg, conn, None, "test", rows, ["MEXC:MUSTOCK_USDT"], deadline_seconds=0,
    )
    assert reviews == [] and calls == 0 and items == 0
    assert gate["deadline_exceeded"] is True
    assert called == []
    conn.close()


def test_every_candidate_reaches_research_and_final_review_without_total_quota(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [(f"T{chr(65+i)}", f"T{chr(65+i)}") for i in range(7)])
    seven = [_signal(f"MEXC:T{chr(65+i)}STOCK_USDT", sector=None) for i in range(7)]
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: seven)
    research_calls: list = []
    review_calls: list = []
    _stub_agent_funnel(
        monkeypatch, research_calls=research_calls, review_calls=review_calls,
    )

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)

    assert result["ok"] is True
    assert len(research_calls) == math.ceil(7 / 2)
    assert all(call["process_all"] is True for call in research_calls)
    assert sum(len(call["candidates"]) for call in research_calls) == 7
    assert sum(len(batch) for batch in review_calls) == 7
    assert len(review_calls) == math.ceil(7 / 2)
    conn.close()


def test_budget_exhaustion_preserves_completed_momentum_reviews(monkeypatch):
    cfg = _cfg()
    signals = [_signal(f"MEXC:T{i}STOCK_USDT", sector=None) for i in range(5)]
    batches: list[list[str]] = []

    def fake_batch(*args, candidates, **kwargs):
        batches.append([signal.ticker for signal in candidates])
        if len(batches) == 1:
            return list(candidates), {"calls": 2, "pipeline_status": "applied"}
        return [], {
            "calls": 1, "resource_exhausted": True,
            "deferred_review": [{"ticker": signal.ticker, "stage": "research_agent"}
                                for signal in candidates],
        }

    monkeypatch.setattr(mexc_spec_routine, "_run_agent_funnel_batch", fake_batch)
    kept, outcome = mexc_spec_routine._run_agent_funnel(
        cfg, None, run_id=None, job_name="mexc_spec_opening",
        candidates=signals, news_reviews=[], quotes={}, report={},
    )

    assert [signal.ticker for signal in kept] == [signal.ticker for signal in signals[:2]]
    assert len(batches) == 2
    assert outcome["calls"] == 3
    assert {row["ticker"] for row in outcome["deferred_review"]} == {
        signal.ticker for signal in signals[2:]
    }
    assert outcome["pipeline_status"] == "partial"


def test_partial_final_review_keeps_only_ticker_with_applied_verdict(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    first = _signal("MEXC:MUSTOCK_USDT")
    second = _signal("MEXC:CRWVSTOCK_USDT")
    from services.agents import research_agent, signal_review_agent

    monkeypatch.setattr(mexc_spec_routine.agents, "active", lambda *a, **k: True)
    monkeypatch.setattr(research_agent, "research", lambda *a, **k: {
        "briefs": {
            (signal.ticker.upper(), signal.mode): {"ticker": signal.ticker}
            for signal in (first, second)
        }, "calls": 1,
    })
    monkeypatch.setattr(signal_review_agent, "review_with_recovery", lambda *a, **k: (
        [first, second], {
            "applied": False, "calls": 2, "status": "partial_recovery",
            "outcomes": {(first.ticker.upper(), first.mode): {"verdict": "watch"}},
            "unresolved_tickers": [second.ticker.upper()],
        },
    ))

    kept, result = mexc_spec_routine._run_agent_funnel(
        cfg, conn, run_id=None, job_name="mexc_spec_opening",
        candidates=[first, second], news_reviews=[],
        news_gate={"complete": True, "classification_status": "no_items"},
        quotes={}, report={},
    )

    assert [signal.ticker for signal in kept] == [first.ticker]
    assert first.ai_review_details["decision_trace"]["agent_pipeline_status"] == "applied"
    assert first.ai_review_details["agent_activation_gate"]["final_review_applied"] is True
    assert {row["ticker"] for row in result["deferred_review"]} == {second.ticker}
    conn.close()


def test_agent_filtered_candidates_are_reported_as_rejected(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [(f"T{chr(65+i)}", f"T{chr(65+i)}") for i in range(3)])
    signals = [_signal(f"MEXC:T{chr(65+i)}STOCK_USDT", sector=None) for i in range(3)]
    signals[0].ai_review_details["spec_lane"] = "EVENT_SPEC"
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: signals)

    from services.agents import research_agent, speculative_catalyst_validator, signal_review_agent

    monkeypatch.setattr(
        research_agent, "research",
        lambda *a, **k: {
            "briefs": {
                (signal.ticker.upper(), signal.mode): {"ticker": signal.ticker}
                for signal in signals
            },
            "calls": 0, "cost_usd": 0.0,
        },
    )

    def fake_validate(cfg, runner, candidates, report, news_reviews, briefs, **kwargs):
        rejected = candidates[0]
        return candidates[1:], {
            "outcomes": {(rejected.ticker.upper(), rejected.mode): {
                "verdict": "reject", "reason": "catalyst not verified",
            }},
            "calls": 1, "cost_usd": 0.0,
        }

    def fake_review(cfg, runner, candidates, report, news_reviews, briefs,
                    spec_debate=None, **kwargs):
        rejected = [signal for signal in candidates if signal.ticker == "MEXC:TBSTOCK_USDT"]
        return [signal for signal in candidates if signal not in rejected], {
            "applied": True,
            "outcomes": {(signal.ticker.upper(), signal.mode): {
                "verdict": "reject", "reason": "final evidence conflict",
            } for signal in rejected},
            "calls": 1, "cost_usd": 0.0, "status": "applied",
        }

    monkeypatch.setattr(speculative_catalyst_validator, "validate", fake_validate)
    monkeypatch.setattr(signal_review_agent, "review", fake_review)

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)

    assert [(row["ticker"], row["stage"], row["reason"]) for row in result["rejected"]] == [
        ("MEXC:TASTOCK_USDT", "speculative_catalyst_validator", "catalyst not verified"),
        ("MEXC:TBSTOCK_USDT", "signal_review_agent", "final evidence conflict"),
    ]
    conn.close()


def test_universe_news_uses_underlying_then_aliases_review_to_contract(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])
    rows = mexc_stock_futures.full_universe_rows(cfg, conn)
    captured = {}

    class Item:
        def as_dict(self):
            return {
                "ticker": "MU", "headline": "Micron announces material update",
                "source": "Micron IR", "source_tier": "official",
                "published_at": "2026-08-18T10:00:00+00:00",
            }

    def fake_news(news_cfg, tickers, *args, **kwargs):
        captured["tickers"] = list(tickers)
        return [Item()]

    def fake_classify(*args, **kwargs):
        captured["process_all"] = kwargs.get("process_all")
        return {"calls": 1, "reviews": [{
            "ticker": "MU", "event_type": "contract", "event_strength": "high",
            "sentiment": "positive", "catalyst_quality": "strong",
            "source": "Micron IR", "source_tier": "official",
            "published_at": "2026-08-18T10:00:00+00:00",
        }]}

    monkeypatch.setattr(news, "run_pipeline", fake_news)
    monkeypatch.setattr(agents, "classify_news", fake_classify)
    reviews, calls, count, gate = mexc_spec_routine._classify_universe_news(
        cfg, conn, None, "test", rows, ["MEXC:MUSTOCK_USDT"],
    )

    assert captured["tickers"] == ["MU"]
    assert captured["process_all"] is True
    assert calls == 1 and count == 1
    assert gate["complete"] is True
    alias = next(row for row in reviews if row["ticker"] == "MEXC:MUSTOCK_USDT")
    assert alias["analysis_ticker"] == "MU"
    features = mexc_spec_routine._event_features_from_news(reviews)
    assert features["MEXC:MUSTOCK_USDT"]["scout_verified_catalyst"] is True
    conn.close()


def test_universe_news_retries_unreviewed_headline_once(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])
    rows = mexc_stock_futures.full_universe_rows(cfg, conn)

    class Item:
        def as_dict(self):
            return {
                "ticker": "MU", "headline": "Micron confirms update",
                "source": "Micron IR", "source_tier": "official",
                "published_at": "2026-08-18T10:00:00+00:00",
            }

    calls = []
    monkeypatch.setattr(news, "run_pipeline", lambda *a, **k: [Item()])

    def fake_classify(*args, **kwargs):
        calls.append(kwargs["job_name"])
        if len(calls) == 1:
            return {"status": "timed_out", "calls": 1, "reviews": [],
                    "timeout_failures": 1}
        return {"status": "applied", "calls": 1, "reviews": [{
            "ticker": "MU", "event_type": "contract", "event_strength": "high",
            "sentiment": "positive", "catalyst_quality": "strong",
        }]}

    monkeypatch.setattr(agents, "classify_news", fake_classify)
    reviews, count, _, gate = mexc_spec_routine._classify_universe_news(
        cfg, conn, None, "test", rows, ["MEXC:MUSTOCK_USDT"],
    )

    assert count == 2
    assert calls == ["test", "test:news_recovery"]
    assert gate["complete"] is True
    assert gate["classification_status"] == "recovered"
    assert gate["recovery_attempts"][0]["reviews"] == 1
    assert any(row["ticker"] == "MEXC:MUSTOCK_USDT" for row in reviews)
    conn.close()


def test_news_classification_timeout_is_not_reported_as_provider_outage(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["mexc_spec_routine"]["news_classifier_recovery_rounds"] = 0
    _seed_universe(conn, [("MU", "MU")])
    rows = mexc_stock_futures.full_universe_rows(cfg, conn)

    class Item:
        def as_dict(self):
            return {"ticker": "MU", "headline": "Micron confirms update",
                    "url": "https://example.com/mu", "source_tier": "official"}

    monkeypatch.setattr(news, "run_pipeline", lambda *a, **k: [Item()])
    monkeypatch.setattr(agents, "classify_news", lambda *a, **k: {
        "status": "timed_out", "calls": 1, "reviews": [],
        "deadline_exceeded": True, "timeout_failures": 1,
    })
    _, _, _, gate = mexc_spec_routine._classify_universe_news(
        cfg, conn, None, "test", rows, ["MEXC:MUSTOCK_USDT"],
    )
    assert gate["status"] == "CLASSIFICATION_INCOMPLETE"
    assert gate["fetch_failed"] is False
    assert gate["unresolved_tickers"] == ["MU"]
    conn.close()


def test_broad_news_triages_noise_but_candidate_news_stays_exhaustive(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])
    rows = mexc_stock_futures.full_universe_rows(cfg, conn)

    class Item:
        def __init__(self, headline):
            self.headline = headline

        def as_dict(self):
            return {
                "ticker": "MU", "headline": self.headline,
                "url": f"https://example.com/{self.headline.replace(' ', '-')}",
                "source_tier": "secondary", "freshness_status": "fresh",
            }

    monkeypatch.setattr(news, "run_pipeline", lambda *a, **k: [
        Item("Micron wins $2 billion contract"),
        Item("Three things to know about Micron"),
    ])
    batches = []

    def classify(*args, **kwargs):
        batches.append(kwargs["news_items"])
        return {"status": "applied", "calls": 1, "reviews": [
            {"ticker": row["ticker"], "url": row["url"], "event_type": "noise"}
            for row in kwargs["news_items"]
        ]}

    monkeypatch.setattr(agents, "classify_news", classify)
    _, _, _, broad = mexc_spec_routine._classify_universe_news(
        cfg, conn, None, "broad", rows, ["MEXC:MUSTOCK_USDT"], material_only=True
    )
    _, _, _, candidate = mexc_spec_routine._classify_universe_news(
        cfg, conn, None, "candidate", rows, ["MEXC:MUSTOCK_USDT"]
    )
    assert len(batches[0]) == 1
    assert len(batches[1]) == 2
    assert broad["triaged_noise"] == 1
    assert candidate["triaged_noise"] == 0
    conn.close()


def test_broad_news_budget_scales_with_rotating_universe(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    rows = [
        {"underlying_ticker": f"T{index:03d}",
         "ticker": f"MEXC:T{index:03d}STOCK_USDT"}
        for index in range(40)
    ]
    requested = []

    def fetch(news_cfg, tickers, *args, **kwargs):
        requested.append((news_cfg["top_n"], len(tickers)))
        return []

    monkeypatch.setattr(news, "run_pipeline", fetch)
    monkeypatch.setattr(agents, "classify_news", lambda *a, **k: {
        "status": "no_items", "calls": 0, "reviews": [],
    })
    mexc_spec_routine._classify_universe_news(
        cfg, conn, None, "broad", rows,
        [str(row["ticker"]) for row in rows], material_only=True,
    )
    assert requested == [(40, 40)]
    conn.close()


def test_research_queue_prioritizes_the_actual_construction_pass(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    _seed_universe(conn, [("AAPL", "AAPL"), ("MU", "MU")])
    _patch_common(monkeypatch)
    db.save_speculative_shadow_candidate(conn, {
        "job_name": "mexc_spec_premarket", "ticker": "MEXC:MUSTOCK_USDT",
        "underlying_ticker": "MU", "reason_code": "RESEARCH_PENDING",
        "reason": "agent retry", "fingerprint": "retry:MU",
    })
    seen = []

    def construct(cfg, state, conn, quotes, universe, **kwargs):
        seen.extend(universe)
        return []

    monkeypatch.setattr(trade_signals, "build_speculative_signals", construct)
    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)
    assert result["ok"] is True
    assert seen[0] == "MEXC:MUSTOCK_USDT"
    assert result["retry_queue_prioritized"] == ["MU"]
    conn.close()


def test_candidate_news_recheck_has_time_after_broad_news_window(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["mexc_spec_routine"]["news_total_stage_deadline_seconds"] = 0.01
    cfg.strategy["mexc_spec_routine"]["broad_news_stage_deadline_seconds"] = 0.01
    cfg.strategy["mexc_spec_routine"]["candidate_news_stage_deadline_seconds"] = 60
    cfg.strategy["mexc_spec_routine"]["max_scan_seconds"] = 630
    _seed_universe(conn, [("MU", "MU")])
    _patch_common(monkeypatch)
    calls = []

    def classify(cfg, conn, run_id, job_name, rows, tickers, **kwargs):
        calls.append((job_name, kwargs["deadline_seconds"]))
        return [], 0, 0, {"status": "CHECKED", "complete": True}

    monkeypatch.setattr(mexc_spec_routine, "_classify_universe_news", classify)
    construction_budgets = []

    def build(*args, **kwargs):
        construction_budgets.append(
            kwargs["construction_deadline_at"] - time.perf_counter()
        )
        return [_signal("MEXC:MUSTOCK_USDT", action="watch")]

    monkeypatch.setattr(trade_signals, "build_speculative_signals", build)
    monkeypatch.setattr(mexc_spec_routine, "_run_agent_funnel", lambda *a, **k: (
        [], {"calls": 0, "filtered": [], "deferred_review": [
            {"ticker": "MEXC:MUSTOCK_USDT", "reason": "research pending"}
        ]},
    ))
    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)
    assert result["ok"] is True
    assert len(calls) == 2
    assert calls[1][0].endswith(":candidate_news")
    assert calls[1][1] > 5
    assert 0 < construction_budgets[0] < 380
    conn.close()


def test_mexc_research_agent_can_resolve_bounded_web_request_on_underlying(monkeypatch):
    from services import web_research_gateway
    from services.agents import research_agent

    conn = _conn()
    cfg = _cfg()
    signal = _signal("MEXC:MUSTOCK_USDT")
    quote = Quote(ticker=signal.ticker, ok=True, price=100.0)
    quote.underlying_ticker = "MU"
    runner_calls = []

    class Runner:
        run_id = None
        job_name = "mexc_spec_premarket"

        def run(self, **kwargs):
            runner_calls.append(kwargs["payload"])
            request = ([{
                "question": "Find the latest official event confirmation",
                "reason": "the catalyst must be verified",
                "category": "events", "missing_fields": ["material_event_state"],
                "priority": "HIGH",
            }] if len(runner_calls) == 1 else [])
            return SimpleNamespace(
                ok=True, status="ok", cost_usd=0.0,
                agent_run_id=len(runner_calls),
                data={
                    "ticker": signal.ticker, "mode": "speculative",
                    "summary": "grounded review", "bull_case": [], "bear_case": [],
                    "catalysts": [], "risks": [], "what_changed": "event checked",
                    "decision_support": "neutral", "confidence": 60,
                    "claims": [], "research_requests": request,
                },
            )

    class Gateway:
        def resolve_agent_requests(self, ticker, bundle, **kwargs):
            assert ticker == "MU"
            assert kwargs["mode"] == "MEXC_SPEC"
            return {
                "status": "FOUND", "web_research_calls": 1,
                "pages_reviewed": 1, "remaining_gaps": [],
                "evidence": [{
                    "evidence_id": "web-mu-1", "field_state": "AVAILABLE",
                    "metric": "material_event_state", "claim_type": "FACT",
                    "source_document": "https://investors.example.com/mu",
                }],
            }

    monkeypatch.setattr(web_research_gateway, "gateway", lambda *a, **k: Gateway())
    result = research_agent.research(
        cfg, conn, Runner(), [signal], {"portfolio": {}}, [],
        {signal.ticker: quote}, process_all=True,
    )

    assert result["calls"] == 2
    assert result["web_research_calls"] == 1
    assert result["web_pages_reviewed"] == 1
    assert result["web_evidence_added"] == 1
    assert runner_calls[1]["web_research"]["analysis_ticker"] == "MU"
    assert runner_calls[1]["evidence_registry"][0]["evidence_id"] == "web-mu-1"
    conn.close()


def test_mexc_research_agent_retries_a_transient_timeout_once():
    from services.agents import research_agent

    conn = _conn()
    signal = _signal("MEXC:MUSTOCK_USDT")
    quote = Quote(ticker=signal.ticker, ok=True, price=100.0)

    class Runner:
        run_id = None
        job_name = "mexc_spec_premarket"
        calls = 0

        def run(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    ok=False, status="timeout", cost_usd=0.0,
                    agent_run_id=1, data=None,
                )
            return SimpleNamespace(
                ok=True, status="ok", cost_usd=0.0, agent_run_id=2,
                data={
                    "ticker": signal.ticker, "mode": "speculative",
                    "summary": "recovered grounded research", "bull_case": [],
                    "bear_case": [], "catalysts": [], "risks": [],
                    "what_changed": "fresh event check", "decision_support": "neutral",
                    "confidence": 60, "claims": [], "research_requests": [],
                },
            )

    runner = Runner()
    result = research_agent.research(
        _cfg(), conn, runner, [signal], {"portfolio": {}}, [],
        {signal.ticker: quote}, process_all=True,
        request_timeout_seconds=1.0, max_timeout_retries=1,
    )

    assert runner.calls == 2
    assert result["calls"] == 2
    assert (signal.ticker, signal.mode) in result["briefs"]
    conn.close()


def test_event_projection_preserves_polarity_and_prefers_material_risk():
    rows = mexc_spec_routine._event_features_from_news([
        {
            "ticker": "MEXC:BASTOCK_USDT", "event_type": "regulatory_policy",
            "event_strength": "medium", "sentiment": "negative",
            "catalyst_quality": "weak", "source_tier": "tier_2",
        },
        {
            "ticker": "MEXC:BASTOCK_USDT", "event_type": "guidance_cut",
            "event_strength": "medium", "sentiment": "negative",
            "catalyst_quality": "strong", "source_tier": "tier_1",
        },
    ])
    event = rows["MEXC:BASTOCK_USDT"]
    assert event["event_type"] == "guidance_cut"
    assert event["event_risk"] == "BLOCKED"
    assert event["sentiment"] == "negative"
    assert event["scout_verified_catalyst"] is False


# --- routing: buy -> MEXC SPEC ENTRY READY ----------------------------------
def test_buy_action_creates_triggered_watch_and_sends_entry_ready(monkeypatch):
    conn = _conn()
    sent: list[str] = []
    _patch_common(monkeypatch, sent)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])

    sig = _signal("MEXC:MUSTOCK_USDT", action="buy")
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: [sig])
    _stub_agent_funnel(monkeypatch)

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=True)

    assert len(result["ready"]) == 1
    watch_id = result["ready"][0]["watch_id"]
    row = db.armed_watch_by_id(conn, watch_id)
    assert row["status"] == "TRIGGERED"
    assert len(sent) == 1
    assert "MEXC SPEC ENTRY READY" in sent[0]
    assert f"mexc_spec_premarket_ready:{watch_id}" == db.recent_portfolio_alerts(
        conn, category="MEXC_SPEC_ENTRY_READY")[0]["fingerprint"]
    conn.close()


def test_opening_ready_alert_uses_distinct_fingerprint_from_premarket(monkeypatch):
    conn = _conn()
    sent: list[str] = []
    _patch_common(monkeypatch, sent)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])

    sig = _signal("MEXC:MUSTOCK_USDT", action="buy")
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: [sig])
    _stub_agent_funnel(monkeypatch)

    mexc_spec_routine.run_opening(
        cfg, conn, _FakeProvider(), send=True,
        now=datetime(2026, 8, 24, 10, 5, tzinfo=ZoneInfo("America/New_York")),
    )

    fp = db.recent_portfolio_alerts(conn, category="MEXC_SPEC_ENTRY_READY")[0]["fingerprint"]
    assert fp.startswith("mexc_spec_opening_ready:")
    assert fp != "mexc_offsession_watch:1"  # never the off-session monitor's own scheme
    conn.close()


# --- routing: armed_watch -> AUTO MEXC SPEC WATCH ---------------------------
def test_armed_watch_action_creates_watching_row_and_sends_auto_watch(monkeypatch):
    conn = _conn()
    sent: list[str] = []
    _patch_common(monkeypatch, sent)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])

    sig = _signal("MEXC:MUSTOCK_USDT", action="armed_watch")
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: [sig])
    _stub_agent_funnel(monkeypatch)

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=True)

    assert len(result["watched"]) == 1
    watch_id = result["watched"][0]["watch_id"]
    row = db.armed_watch_by_id(conn, watch_id)
    assert row["status"] == "WATCHING"
    assert len(sent) == 1 and "AUTO MEXC SPEC WATCH" in sent[0]
    conn.close()


def test_incomplete_agent_contract_cannot_create_mexc_auto_watch(monkeypatch):
    conn = _conn()
    sent: list[str] = []
    _patch_common(monkeypatch, sent)
    cfg = _cfg()
    sig = _signal("MEXC:MUSTOCK_USDT", action="armed_watch")
    sig.ai_review_details["decision_trace"]["agent_pipeline_status"] = "partial"
    result = {"watched": [], "ready": [], "queued": [], "data_blocked": [],
              "rejected": [], "telegram_sends": 0}

    mexc_spec_routine._route_candidate(
        cfg, conn, sig, job_name="test",
        now_et=datetime(2026, 8, 24, 10, 5, tzinfo=ZoneInfo("America/New_York")),
        now_iso="2026-08-24T10:05:00-04:00", rt_cfg=cfg.mexc_spec_routine_cfg,
        send=True, result=result,
    )

    assert result["watched"] == []
    assert len(result["data_blocked"]) == 1
    assert db.armed_watches(conn, status="WATCHING") == []
    assert sent == []
    conn.close()


def test_new_watch_alert_does_not_resend_on_repeat_upsert(monkeypatch):
    """Re-scanning the same still-valid setup refreshes the row but must not
    re-notify — "без лишнего шума"."""
    conn = _conn()
    sent: list[str] = []
    _patch_common(monkeypatch, sent)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])

    sig = _signal("MEXC:MUSTOCK_USDT", action="armed_watch")
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: [sig])
    _stub_agent_funnel(monkeypatch)

    mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=True)
    mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=True)

    assert len(sent) == 1  # only the first run notified
    assert len(db.armed_watches(conn, status="WATCHING")) == 1  # refreshed, not duplicated
    conn.close()


# --- routing: sector-correlation reduce -> QUALIFIED_QUEUED -----------------
def test_sector_correlation_reduce_routes_to_qualified_queue_not_watch(monkeypatch):
    conn = _conn()
    sent: list[str] = []
    _patch_common(monkeypatch, sent)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])

    sig = _signal(
        "MEXC:MUSTOCK_USDT", action="armed_watch",
        risk_officer_verdict="reduce",
        risk_officer_reason="already 2 open in ai_semiconductors (AVGO, NVDA)",
    )
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: [sig])
    _stub_agent_funnel(monkeypatch)

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=True)

    assert len(result["queued"]) == 1 and result["queued"][0]["kind"] == "sector_correlation"
    assert len(result["watched"]) == 0
    assert db.armed_watches(conn, status="WATCHING") == []
    assert len(sent) == 0  # queue is silent, no Telegram noise
    queued = db.mexc_spec_qualified_queue(conn, status="QUEUED")
    assert len(queued) == 1 and queued[0]["ticker"] == "MEXC:MUSTOCK_USDT"
    conn.close()


def test_regime_reduce_is_not_treated_as_capacity_queue(monkeypatch):
    """A regime-wide reduce (Bear/High-vol) is not one setup losing to
    another — must not be queued, only a plain reduced watch/no-op."""
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])

    sig = _signal(
        "MEXC:MUSTOCK_USDT", action="armed_watch",
        risk_officer_verdict="reduce",
        risk_officer_reason="market regime is Bear (elevated risk)",
    )
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: [sig])
    _stub_agent_funnel(monkeypatch)

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)
    assert len(result["queued"]) == 0
    assert len(result["watched"]) == 1  # falls through to the normal armed_watch path
    conn.close()


# --- sleeve-capacity-exhausted candidates mined from the audit trail -------
def test_sleeve_capacity_exhausted_candidate_is_queued_from_audit(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])

    def fake_build(cfg, state, conn, quotes, spec_universe, *, audit=None, **kwargs):
        if audit is not None:
            audit.append({
                "ticker": "MEXC:MUSTOCK_USDT", "mode": "speculative", "candidate_score": None,
                "passed_hard_gates": False,
                "rejected_reason": "max_open_spec_trades: already 5 open (limit 5)",
                "features": {"rsi": 61.0},
            })
        return []
    monkeypatch.setattr(trade_signals, "build_speculative_signals", fake_build)
    _stub_agent_funnel(monkeypatch)

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)

    assert len(result["queued"]) == 1 and result["queued"][0]["kind"] == "capacity"
    queued = db.mexc_spec_qualified_queue(conn, status="QUEUED")
    assert len(queued) == 1
    conn.close()


# --- automatic short boundary ------------------------------------------------
def test_short_direction_candidate_is_retained_as_internal_research_not_a_live_watch(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])

    sig = _signal(
        "MEXC:MUSTOCK_USDT", action="armed_watch", entry_price=100.0,
        entry_tiers={"preferred": 100.0, "confirmation": 97.0},
        stop_price=105.0, target_prices=[88.0, 80.0],
    )
    sig.direction = "short"
    sig.ai_review_details["trade_construction"]["direction"] = "short"
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: [sig])
    _stub_agent_funnel(monkeypatch)

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)
    assert len(result["ready"]) == 0
    assert len(result["research_pending"]) == 1
    pending = result["research_pending"][0]
    assert pending["ticker"] == "MEXC:MUSTOCK_USDT"
    assert pending["entry"] is not None
    assert pending["stop"] is not None
    assert db.armed_watches(conn, status="WATCHING") == []
    shadow = db.recent_speculative_shadow_candidates(conn, limit=1)[0]
    assert shadow["reason_code"] == "RESEARCH_PENDING"
    audit = json.loads(db.recent_routine_runs(conn, job_name="mexc_spec_premarket")[0]["payload_json"])
    assert audit["research_pending"][0]["ticker"] == sig.ticker
    conn.close()


def test_auto_warm_candidate_never_arms_or_sends_telegram(monkeypatch):
    conn = _conn()
    sent: list[str] = []
    _patch_common(monkeypatch, sent)
    cfg = _cfg()
    sig = _signal("MEXC:MUSTOCK_USDT", action="watch")
    sig.ai_review_details.update({
        "watch_stage": "WARM",
        "decision_trace": {"agent_pipeline_status": "pending_warm_watch"},
        "event_check": {"status": "PENDING_RESEARCH", "checked": False},
    })
    result = {
        "watched": [], "ready": [], "queued": [], "research_pending": [],
        "data_blocked": [], "rejected": [], "telegram_sends": 0,
    }

    mexc_spec_routine._route_candidate(
        cfg, conn, sig, job_name="test",
        now_et=datetime(2026, 8, 24, 10, 5, tzinfo=ZoneInfo("America/New_York")),
        now_iso="2026-08-24T10:05:00-04:00", rt_cfg=cfg.mexc_spec_routine_cfg,
        send=True, result=result,
    )

    assert result["research_pending"]
    assert result["telegram_sends"] == 0
    assert db.armed_watches(conn, status="WATCHING") == []
    assert sent == []
    conn.close()


def test_agent_timeout_fallback_sends_only_labelled_research_digest(monkeypatch):
    conn = _conn()
    sent: list[str] = []
    _patch_common(monkeypatch, sent)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])
    sig = _signal("MEXC:MUSTOCK_USDT", action="armed_watch")
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: [sig])
    monkeypatch.setattr(
        mexc_spec_routine,
        "_run_agent_funnel",
        lambda *a, **k: ([], {
            "calls": 1,
            "filtered": [],
            "deferred_review": [{
                "ticker": "MEXC:MUSTOCK_USDT",
                "reason": "research agent timed out",
            }],
            "web_research_calls": 0,
            "web_pages_reviewed": 0,
            "web_evidence_added": 0,
        }),
    )

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=True)

    assert len(result["research_pending"]) == 1
    assert result["watched"] == []
    assert result["telegram_sends"] == 1
    assert db.armed_watches(conn, status="WATCHING") == []
    assert db.recent_speculative_shadow_candidates(conn, limit=1)[0]["reason_code"] == "RESEARCH_PENDING"
    assert len(sent) == 1
    assert "MOMENTUM RESEARCH WATCH" in sent[0]
    assert "not an entry signal" in sent[0]
    assert "Agent review is incomplete" in sent[0]
    conn.close()


# --- off-session monitor non-interference -----------------------------------
def test_watch_creation_goes_through_the_same_sync_signal_gating_as_everyone_else(monkeypatch):
    """armed_watch.sync_signal() (not this job) decides
    conditions.validation.mexc_offsession_enabled, purely from the existing
    mexc_stock_futures.offsession_spec.enabled config + MEXC ticker prefix —
    this job neither forces it on nor off. That's intentional, not a
    collision: a premarket watch benefits from off-session monitoring in
    the gap before the 10:05 ET opening job re-validates it. What actually
    matters is that this job's own code in services/armed_watch.py
    (run_mexc_offsession_monitor) is never touched — verified separately in
    tests/test_automated_pipeline_untouched.py — and that the two jobs'
    OWN "MEXC SPEC ENTRY READY" sends use a fingerprint the off-session
    monitor's own f"mexc_offsession_watch:{id}" scheme can never collide
    with (see test_opening_ready_alert_uses_distinct_fingerprint_from_premarket)."""
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])

    sig = _signal("MEXC:MUSTOCK_USDT", action="armed_watch")
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: [sig])
    _stub_agent_funnel(monkeypatch)

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)
    watch_id = result["watched"][0]["watch_id"]
    row = db.armed_watch_by_id(conn, watch_id)
    from services.armed_watch import _is_mexc_offsession_watch
    expected = bool(cfg.mexc_stock_futures_cfg.get("offsession_spec", {}).get("enabled", False))
    assert _is_mexc_offsession_watch(row) is expected
    conn.close()


# --- zero automatic trades ----------------------------------------------------
def test_zero_automatic_trades_across_all_outcomes(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU"), ("CRWV", "CRWV")])

    signals = [
        _signal("MEXC:MUSTOCK_USDT", action="buy"),
        _signal("MEXC:CRWVSTOCK_USDT", action="armed_watch",
               risk_officer_verdict="reduce", risk_officer_reason="already 2 open in ai_semiconductors"),
    ]
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: signals)
    _stub_agent_funnel(monkeypatch)

    mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=True)

    assert conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"] == 0
    conn.close()


def test_failed_telegram_send_is_not_counted_as_sent(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    monkeypatch.setattr(digest, "send_to_telegram", lambda *a, **k: False)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])
    monkeypatch.setattr(
        trade_signals, "build_speculative_signals",
        lambda *a, **k: [_signal("MEXC:MUSTOCK_USDT", action="armed_watch")],
    )
    _stub_agent_funnel(monkeypatch)

    result = mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=True)

    assert result["telegram_sends"] == 0
    alert = db.recent_portfolio_alerts(conn, category="AUTO_MEXC_SPEC_WATCH")[0]
    assert alert["sent_to_telegram"] == 0
    run = db.recent_routine_runs(conn, job_name="mexc_spec_premarket")[0]
    assert run["signals_sent_count"] == 0
    conn.close()


def test_cli_dry_run_uses_memory_copy_and_leaves_production_db_unchanged(
        monkeypatch, tmp_path, capsys):
    cfg = _cfg()
    cfg.db_path = str(tmp_path / "portfolio.db")
    prod = db.connect(cfg.db_path)
    db.init_db(prod)
    db.record_cash(prod, "deposit", 100, note="production")
    prod.close()

    def fake_run(cfg, conn, provider, send=True):
        assert send is False
        assert db.cash_balance(conn) == 100
        db.record_cash(conn, "deposit", 50, note="dry-run-only")
        return {
            "ok": True, "error": None, "tickers_scanned": 1,
            "candidates_built": 0, "agent_calls": 0,
            "ready": [], "watched": [], "queued": [],
            "data_blocked": [], "rejected": [],
        }

    monkeypatch.setattr(mexc_spec_routine, "run_premarket", fake_run)
    app_main._run_mexc_spec_cli(cfg, send=True, kind="premarket", dry_run=True)

    prod = db.connect(cfg.db_path)
    assert db.cash_balance(prod) == 100
    prod.close()
    assert "dry_run=True" in capsys.readouterr().out


def test_cli_no_send_also_uses_memory_copy(monkeypatch, tmp_path, capsys):
    cfg = _cfg()
    cfg.db_path = str(tmp_path / "portfolio.db")
    production = db.connect(cfg.db_path)
    db.init_db(production)
    db.record_cash(production, "deposit", 100, note="production")
    production.close()

    def fake_run(cfg, conn, provider, send=True):
        assert send is False
        db.record_cash(conn, "deposit", 50, note="no-send-only")
        return {
            "ok": True, "error": None, "tickers_scanned": 0,
            "candidates_built": 0, "agent_calls": 0,
            "ready": [], "watched": [], "queued": [],
            "data_blocked": [], "rejected": [],
        }

    monkeypatch.setattr(mexc_spec_routine, "run_premarket", fake_run)
    app_main._run_mexc_spec_cli(cfg, send=False, kind="premarket")
    production = db.connect(cfg.db_path)
    assert db.cash_balance(production) == 100
    production.close()
    assert "dry_run=True" in capsys.readouterr().out


# --- routine_runs / scheduler_job_health bookkeeping ------------------------
def test_run_registers_dedicated_job_name_in_routine_runs(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: [])
    _stub_agent_funnel(monkeypatch)

    mexc_spec_routine.run_premarket(cfg, conn, _FakeProvider(), send=False)

    rows = db.recent_routine_runs(conn, job_name="mexc_spec_premarket")
    assert len(rows) == 1 and rows[0]["status"] == "ok"
    assert db.recent_routine_runs(conn, job_name="pre_market") == []
    assert db.recent_routine_runs(conn, job_name="spec_daily_scan") == []
    conn.close()


def test_run_writes_scheduler_job_health(monkeypatch):
    conn = _conn()
    _patch_common(monkeypatch)
    cfg = _cfg()
    _seed_universe(conn, [("MU", "MU")])
    monkeypatch.setattr(trade_signals, "build_speculative_signals", lambda *a, **k: [])
    _stub_agent_funnel(monkeypatch)

    mexc_spec_routine.run_opening(
        cfg, conn, _FakeProvider(), send=False,
        now=datetime(2026, 8, 24, 10, 5, tzinfo=ZoneInfo("America/New_York")),
    )

    row = conn.execute(
        "SELECT * FROM scheduler_job_health WHERE job_name='mexc_spec_opening'"
    ).fetchone()
    assert row is not None and row["last_success_at"] is not None
    conn.close()
