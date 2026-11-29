import json

from app.config import Config
from services import db
from services.agent_runner import AgentRunResult
from services.agents.research_agent import _quote_payload, research
from services.prices import Quote
from services.trade_signals import TradeSignal


def _signal(mode="core"):
    return TradeSignal(ticker="RKLB", mode=mode, amount_usd=40, score=85,
                       confidence=85, horizon="3-5 years", thesis=["x"], risks=["y"])


class _Runner:
    run_id = 1
    def __init__(self):
        self.calls = 0
        self.last_kwargs = None
    def run(self, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        data = {"ticker": "RKLB", "mode": kwargs.get("mode") or "core", "summary": "brief",
                "bull_case": ["a"], "bear_case": ["b"], "catalysts": ["c"],
                "risks": ["r"], "what_changed": "news", "decision_support": "neutral",
                "confidence": 60}
        return AgentRunResult(True, "ok", data, 9, "deepseek/test", 0.002)


# --- _quote_payload: intraday freshness fields (Speculative Trader Mode work) --
def test_quote_payload_includes_intraday_freshness_when_present():
    """data_quality.apply_intraday_snapshot (called from services/routine.py
    when intraday_data.fetch_snapshots() finds a live bar) sets these fields
    directly on the Quote object — _quote_payload just needs to surface them,
    no new fetch logic."""
    quote = Quote(ticker="IONQ", ok=True, price=8.5, is_realtime=True,
                  data_age_minutes=2.5, feed="iex", volume_ratio=3.1)
    payload = _quote_payload(quote)
    assert payload["is_realtime"] is True
    assert payload["data_age_minutes"] == 2.5
    assert payload["feed"] == "iex"
    assert payload["volume_ratio"] == 3.1


def test_quote_payload_omits_none_intraday_fields_when_absent():
    """No intraday snapshot was merged in (e.g. yfinance-only daily quote) —
    data_age_minutes/volume_ratio default to None and must not pollute the
    payload (matches _quote_payload's existing None-filtering for every
    other field, e.g. forward_pe/beta). is_realtime/feed default to a real
    falsy value (False/""), not None, so — consistent with the pre-existing
    `source` field's same "" default — they ARE included, just falsy."""
    quote = Quote(ticker="SMH", ok=True, price=250.0)
    payload = _quote_payload(quote)
    assert "data_age_minutes" not in payload
    assert "volume_ratio" not in payload
    assert payload["is_realtime"] is False
    assert payload["feed"] == ""


def test_research_persists_and_reuses_cached_brief():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _Runner()
    first = research(cfg, conn, runner, [_signal()], {"portfolio": {}}, [], {})
    second = research(cfg, conn, runner, [_signal()], {"portfolio": {}}, [], {})
    assert first["briefs"][("RKLB", "core")]["summary"] == "brief"
    assert second["briefs"][("RKLB", "core")]["cached"] is True
    assert runner.calls == 1
    assert conn.execute("SELECT COUNT(*) FROM research_briefs").fetchone()[0] == 1
    conn.close()


def test_swing_research_reuses_issuer_evidence_until_material_context_changes():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _Runner()
    signal = _signal(mode="speculative")
    signal.ai_review_details["spec_style"] = "SWING"
    first = research(cfg, conn, runner, [signal], {"portfolio": {}}, [], {})
    second = research(cfg, conn, runner, [signal], {"portfolio": {}}, [], {})
    assert first["briefs"][("RKLB", "speculative")]["summary"] == "brief"
    assert second["briefs"][("RKLB", "speculative")]["cached"] is True
    assert runner.calls == 1
    conn.close()


def test_technical_swing_uses_compact_routine_context_triage():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _Runner()
    signal = _signal(mode="speculative")
    signal.ai_review_details.update({"spec_style": "SWING", "spec_lane": "TECHNICAL_SWING"})
    research(cfg, conn, runner, [signal], {"portfolio": {}}, [], {})
    assert runner.last_kwargs["task_type"] == "speculative_context_triage"
    conn.close()


def test_research_discards_ticker_or_mode_mismatch():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    class _Bad(_Runner):
        def run(self, **kwargs):
            out = super().run(**kwargs)
            out.data["ticker"] = "GHOST"
            return out
    result = research(cfg, conn, _Bad(), [_signal()], {"portfolio": {}}, [], {})
    assert result["briefs"] == {}
    assert conn.execute("SELECT COUNT(*) FROM research_briefs").fetchone()[0] == 0
    conn.close()


def test_research_cache_is_invalidated_by_new_smart_money_evidence():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _Runner()
    research(cfg, conn, runner, [_signal()], {"portfolio": {}}, [], {})
    db.save_smart_money_event(conn, {
        "ticker": "RKLB", "source": "sec_13f", "actor": "Fund",
        "event_type": "13f_change", "direction": "reduced", "shares": 10,
        "delta_shares": -90, "delta_pct": -90, "value_usd": 100,
        "filed_at": "2026-07-14", "accession": "a", "detail": "reduced",
        "fingerprint": "research-cache-change",
    })
    conn.execute(
        "UPDATE smart_money_events SET created_at='2099-01-01T00:00:00' "
        "WHERE fingerprint='research-cache-change'"
    )
    conn.commit()
    research(cfg, conn, runner, [_signal()], {"portfolio": {}}, [], {})
    assert runner.calls == 2
    payload = runner.last_kwargs["payload"]
    assert payload["recent_smart_money_events"][0]["direction"] == "reduced"
    conn.close()


def test_opportunity_research_does_not_receive_core_allocation_targets():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _Runner()
    report = {
        "portfolio": {},
        "sector_weights": [{"sector": "spacex_space_frontier", "delta": -4}],
    }
    research(cfg, conn, runner, [_signal("opportunity")], report, [], {})
    payload = runner.last_kwargs["payload"]
    assert payload["sector_weights"] == []
    assert "core_target_sector_gap" in payload["mode_contract"]["forbidden_primary_evidence"]
    conn.close()


def test_research_payload_is_bounded_before_the_agent_call():
    cfg = Config(load_env=False)
    cfg.strategy["agent_system"]["research_agent"] = {"max_payload_chars": 3_500}
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _Runner()
    report = {
        "portfolio": {},
        "_candidate_features": {"core:RKLB": {"raw": "x" * 40_000}},
        "_source_results": {"provider": {"raw": "y" * 40_000}},
        "_sec_companyfacts": {"RKLB": {"raw": "z" * 40_000}},
        "_business_change": {"RKLB": {"raw": "q" * 40_000}},
    }

    research(cfg, conn, runner, [_signal()], report, [], {})

    payload = runner.last_kwargs["payload"]
    assert len(json.dumps(payload, default=str)) <= 3_500
    assert payload["candidate"]["ticker"] == "RKLB"
    assert payload["mode_contract"]["budget_lane"] == "core"
    assert "... [truncated]" in json.dumps(payload)
    conn.close()


def test_transport_timeout_gets_one_bounded_recovery_attempt():
    class _TimeoutThenSuccess(_Runner):
        def __init__(self):
            super().__init__()
            self.payload_sizes = []

        def run(self, **kwargs):
            self.calls += 1
            self.last_kwargs = kwargs
            self.payload_sizes.append(len(json.dumps(kwargs["payload"], default=str)))
            if self.calls == 1:
                return AgentRunResult(
                    False, "timeout", None, 1, "deepseek/test", 0.0,
                    error="timed out",
                )
            data = _brief("RKLB", "core")
            return AgentRunResult(True, "ok", data, 2, "deepseek/test", 0.001)

    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _TimeoutThenSuccess()

    result = research(
        cfg, conn, runner, [_signal()], {"portfolio": {}}, [], {},
        request_timeout_seconds=5.0, max_timeout_retries=1,
    )

    assert runner.calls == 2
    assert result["timeout_retries"] == 1
    assert result["unresolved_tickers"] == []
    assert result["briefs"][("RKLB", "core")]["summary"] == "brief"
    assert runner.last_kwargs["max_tokens"] == 3200
    assert runner.last_kwargs["payload"]["recovery_mode"]["reason"] == "transport_timeout"
    conn.close()


# --- gap-fill web research: brief.research_requests -> web_research_gateway ---
class _FakeGateway:
    """Records the single call made and returns a fixed, non-network
    enrichment result — real HTTP is never reached in these tests."""
    last_call: dict | None = None

    def resolve_agent_requests(self, ticker, bundle, *, mode, requests_, requester):
        type(self).last_call = {
            "ticker": ticker, "mode": mode, "bundle": bundle,
            "requests_": requests_, "requester": requester,
        }
        return {
            "status": "FOUND", "web_research_calls": 1, "pages_reviewed": 2,
            "remaining_gaps": [],
            "evidence": [{"evidence_id": "ev1", "field_state": "AVAILABLE"}],
        }


def _two_stage_runner(first_data: dict, second_data: dict):
    """A runner that returns `first_data` on its first call (with
    research_requests attached) and `second_data` on every subsequent call
    (the rerun after web evidence is merged in) — models a brief that asks
    for research once and doesn't ask again once it has the answer."""
    class _Runner2:
        run_id = 1
        def __init__(self):
            self.calls = 0
            self.last_kwargs = None
        def run(self, **kwargs):
            self.calls += 1
            self.last_kwargs = kwargs
            data = first_data if self.calls == 1 else second_data
            return AgentRunResult(True, "ok", dict(data), 9, "deepseek/test", 0.002)
    return _Runner2()


def _brief(ticker="RKLB", mode="core", *, research_requests=None) -> dict:
    data = {"ticker": ticker, "mode": mode, "summary": "brief",
            "bull_case": ["a"], "bear_case": ["b"], "catalysts": ["c"],
            "risks": ["r"], "what_changed": "news", "decision_support": "neutral",
            "confidence": 60}
    if research_requests is not None:
        data["research_requests"] = research_requests
    return data


def test_core_research_requests_trigger_web_gap_fill(monkeypatch):
    """The core-mode branch added to close the last mode gap in the
    gap-filling mechanism: when the LLM's own brief flags
    research_requests for a CORE holding, the system must actually run
    web_research_gateway.resolve_agent_requests(mode="CORE_AUTO", ...) and
    merge the result back in — mirroring the pre-existing opportunity/
    speculative branches, just without MEXC ticker mapping. Before this
    change, a core-mode brief's research_requests were silently dropped."""
    from services import web_research_gateway
    monkeypatch.setattr(web_research_gateway, "gateway", lambda cfg, conn: _FakeGateway())
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _two_stage_runner(
        _brief("RKLB", "core", research_requests=[
            {"reason": "stale guidance", "missing_fields": ["latest_guidance"]},
        ]),
        _brief("RKLB", "core"),
    )

    report = {"portfolio": {}}
    result = research(cfg, conn, runner, [_signal("core")], report, [], {})

    assert _FakeGateway.last_call["mode"] == "CORE_AUTO"
    assert _FakeGateway.last_call["ticker"] == "RKLB"
    assert _FakeGateway.last_call["requester"] == "research_agent"
    assert result["web_research_calls"] == 1
    assert result["web_pages_reviewed"] == 2
    assert result["web_evidence_added"] == 1
    assert result["briefs"][("RKLB", "core")]["summary"] == "brief"
    assert _FakeGateway.last_call["bundle"]["deterministic_floor"]
    assert runner.calls == 2
    assert report["_core_web_research"]["RKLB"]["status"] == "FOUND"
    assert report["_core_web_research"]["RKLB"]["evidence_ids"] == ["ev1"]
    conn.close()


def test_mexc_speculative_research_requests_trigger_web_gap_fill(monkeypatch):
    """Mirrors the CORE test above for the pre-existing (but previously
    untested) speculative/MEXC branch: mode="MEXC_SPEC", gated by
    mexc_stock_futures.is_mexc_stock_future, and the gateway must be called
    with the underlying analysis ticker (RKLB), not the raw MEXC contract
    string."""
    from services import web_research_gateway
    from services.trade_signals import TradeSignal
    monkeypatch.setattr(web_research_gateway, "gateway", lambda cfg, conn: _FakeGateway())
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    mexc_ticker = "MEXC:RKLBSTOCK_USDT"
    signal = TradeSignal(ticker=mexc_ticker, mode="speculative", amount_usd=40,
                         score=85, confidence=85, horizon="", thesis=["x"], risks=["y"])
    runner = _two_stage_runner(
        _brief(mexc_ticker, "speculative", research_requests=[
            {"reason": "no confirmed catalyst source", "missing_fields": ["catalyst_source"]},
        ]),
        _brief(mexc_ticker, "speculative"),
    )

    result = research(cfg, conn, runner, [signal], {"portfolio": {}}, [], {})

    assert _FakeGateway.last_call["mode"] == "MEXC_SPEC"
    assert _FakeGateway.last_call["ticker"] == "RKLB"
    assert result["web_research_calls"] == 1
    assert result["web_pages_reviewed"] == 2
    assert result["web_evidence_added"] == 1
    assert result["briefs"][(mexc_ticker.upper(), "speculative")]["summary"] == "brief"
    conn.close()


def test_research_requests_without_a_mexc_prefix_never_calls_the_gateway(monkeypatch):
    """A plain (non-MEXC) speculative-mode brief's research_requests must
    NOT reach the gateway — the mexc_stock_futures.is_mexc_stock_future
    gate exists because a non-MEXC speculative ticker has no established
    analysis-ticker mapping. In production every speculative candidate is
    MEXC-sourced (build_speculative_signals is only ever called with a MEXC
    universe), so this is a defensive/negative-path guarantee, not a real
    production case."""
    from services import web_research_gateway

    def _explode(cfg, conn):
        raise AssertionError("gateway() must not be constructed for a non-MEXC speculative ticker")
    monkeypatch.setattr(web_research_gateway, "gateway", _explode)
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _two_stage_runner(
        _brief("RKLB", "speculative", research_requests=[
            {"reason": "x", "missing_fields": ["y"]},
        ]),
        _brief("RKLB", "speculative"),
    )
    result = research(cfg, conn, runner, [_signal("speculative")], {"portfolio": {}}, [], {})
    assert result["web_research_calls"] == 0
    assert runner.calls == 1
    conn.close()


def test_empty_research_requests_never_calls_the_gateway(monkeypatch):
    """An empty research_requests list (the LLM decided nothing material
    was missing) must never trigger the gateway, for any mode — a falsy
    list must behave the same as a missing key."""
    from services import web_research_gateway

    def _explode(cfg, conn):
        raise AssertionError("gateway() must not be constructed when research_requests is empty")
    monkeypatch.setattr(web_research_gateway, "gateway", _explode)
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _two_stage_runner(
        _brief("RKLB", "core", research_requests=[]),
        _brief("RKLB", "core"),
    )
    result = research(cfg, conn, runner, [_signal("core")], {"portfolio": {}}, [], {})
    assert result["web_research_calls"] == 0
    assert runner.calls == 1
    conn.close()
