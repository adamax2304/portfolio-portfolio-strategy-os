from app.config import Config
from services import (
    agents, ai_reasoning, business_change, db, digest, event_calendar, fundamentals, insider_form4,
    intraday_data, mexc_stock_futures, news, routine, sec_companyfacts, sector_discovery, social_watch,
    trade_signals, whale_13f,
)
from services.prices import Quote


class _Provider:
    def __init__(self):
        self.quote = Quote(ticker="SOXQ", ok=True, price=250.0, high_52w=290.0,
                           data_age_minutes=1,
                           drawdown_pct=-13.1, rsi=45.0, ma20=245.0,
                           ma50=240.0, ma200=235.0)
    def get_quotes(self, tickers, use_cache=True):
        return {ticker: self.quote for ticker in tickers if ticker == "SOXQ"}
    def get_quote(self, ticker, use_cache=True):
        return self.quote if ticker == "SOXQ" else Quote(ticker=ticker, ok=False)


class _News:
    def as_dict(self):
        return {"ticker": "SOXQ", "headline": "SOXQ sector update", "source": "wire",
                "url": "https://example.test", "published_at": "2026-07-13T10:00:00"}


def test_disabled_discovery_retains_an_empty_web_bundle(monkeypatch, caplog):
    _patch_sources(monkeypatch)
    cfg = _cfg()
    cfg.strategy["opportunity_discovery_v3"]["enabled"] = False
    monkeypatch.setattr(agents, "classify_news", lambda *a, **k: {
        "status": "disabled", "reviews": k["news_items"], "calls": 0})
    monkeypatch.setattr(agents, "run_discovery_scout", lambda *a, **k: {
        "status": "disabled", "selected": [], "all": [], "calls": 0})
    monkeypatch.setattr(agents, "review_candidates", lambda *a, **k: (
        k["candidates"], {"provider": "fixture", "status": "rules_only", "agent_calls": 0}))
    conn = db.connect(":memory:")
    db.init_db(conn)
    try:
        result = routine.signal_now(cfg, conn, _Provider(), send=False)
        assert result.get("error") is None
        assert "UnboundLocalError" not in caplog.text
        assert "opportunity research bundle assembly failed" not in caplog.text
    finally:
        conn.close()


def _patch_sources(monkeypatch):
    monkeypatch.setattr(business_change, "collect_recent_sec_documents", lambda *a, **k: {
        "status": "empty", "documents": [], "tickers": [], "errors": []})
    monkeypatch.setattr(fundamentals, "gate_map", lambda *a, **k: {})
    monkeypatch.setattr(news, "run_pipeline", lambda *a, **k: [_News()])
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
    monkeypatch.setattr(digest, "send_to_telegram", lambda *a, **k: True)
    monkeypatch.setattr(agents, "run_discovery_scout", lambda *a, **k: {
        "status": "no_items", "selected": [], "all": [], "calls": 0,
        "cost_usd": 0.0, "input_count": 0,
    })


def _cfg():
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy.pop("core_ig_qs", None)  # historical three-lane integration fixture
    cfg.openrouter_api_key = "test"
    cfg.strategy["ai_reasoning"]["enabled"] = True
    return cfg


def test_routine_orders_news_agents_before_candidate_review_and_skips_legacy(monkeypatch):
    _patch_sources(monkeypatch)
    order = []
    def classify(*args, **kwargs):
        order.append("news")
        return {"status": "applied", "reviews": kwargs["news_items"], "calls": 1,
                "cost_usd": 0.001}
    def scout(*args, **kwargs):
        order.append("scout")
        return {"status": "applied", "selected": [], "all": [], "calls": 1,
                "cost_usd": 0.001, "input_count": 1}
    def review(*args, **kwargs):
        order.append("review")
        return kwargs["candidates"], {"provider": "openrouter", "status": "applied",
                                       "request_id": None, "prompt_path": None,
                                       "response_path": None, "agent_calls": 1,
                                       "agent_cost_usd": 0.001}
    monkeypatch.setattr(agents, "classify_news", classify)
    monkeypatch.setattr(agents, "run_discovery_scout", scout)
    monkeypatch.setattr(agents, "review_candidates", review)
    monkeypatch.setattr(ai_reasoning, "review",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("legacy review called")))
    conn = db.connect(":memory:")
    db.init_db(conn)
    result = routine.signal_now(_cfg(), conn, _Provider(), send=False)
    assert result.get("error") is None
    assert order == ["news", "scout", "review"]
    assert result["ai_status"]["provider"] == "openrouter"
    conn.close()


def test_routine_keeps_legacy_path_when_openrouter_key_is_missing(monkeypatch):
    _patch_sources(monkeypatch)
    cfg = _cfg()
    cfg.openrouter_api_key = ""
    called = []
    def legacy(cfg, conn, candidates, snapshot, job_name):
        called.append(True)
        return candidates, {"provider": "file_handoff", "status": "fallback_rules",
                            "request_id": None, "prompt_path": None, "response_path": None}
    monkeypatch.setattr(ai_reasoning, "review", legacy)
    monkeypatch.setattr(agents, "review_candidates",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("agents called")))
    conn = db.connect(":memory:")
    db.init_db(conn)
    result = routine.signal_now(cfg, conn, _Provider(), send=False)
    assert result.get("error") is None and called == [True]
    assert result["ai_status"]["provider"] == "file_handoff"
    conn.close()


def test_openrouter_agents_do_not_depend_on_legacy_ai_enabled(monkeypatch):
    _patch_sources(monkeypatch)
    cfg = _cfg()
    cfg.strategy["ai_reasoning"]["enabled"] = False
    called = []
    monkeypatch.setattr(agents, "classify_news", lambda *a, **k: {
        "status": "applied", "reviews": k["news_items"], "calls": 1, "cost_usd": 0.0,
    })
    def review(*args, **kwargs):
        called.append(True)
        return kwargs["candidates"], {
            "provider": "openrouter", "status": "applied", "request_id": None,
            "prompt_path": None, "response_path": None, "agent_calls": 1,
            "agent_cost_usd": 0.0,
        }
    monkeypatch.setattr(agents, "review_candidates", review)
    conn = db.connect(":memory:")
    db.init_db(conn)
    result = routine.signal_now(cfg, conn, _Provider(), send=False)
    assert result.get("error") is None and called == [True]
    assert result["ai_status"]["provider"] == "openrouter"
    conn.close()


def test_scout_shortlist_is_forwarded_to_speculative_rules(monkeypatch):
    _patch_sources(monkeypatch)
    cfg = _cfg()
    captured = {}
    classified = {
        "ticker": "SOXQ", "headline": "SOXQ receives a material AI contract",
        "source": "Reuters", "source_tier": "trusted",
        "published_at": "2026-08-07T10:00:00Z", "event_type": "contract",
        "event_strength": "high", "sentiment": "positive",
        "catalyst_quality": "strong", "already_priced_in": "unlikely",
        "affected_modes": ["opportunity", "speculative"], "red_flags": [],
    }
    monkeypatch.setattr(agents, "classify_news", lambda *a, **k: {
        "status": "applied", "reviews": [classified], "calls": 1, "cost_usd": 0.0,
    })
    monkeypatch.setattr(agents, "run_discovery_scout", lambda *a, **k: {
        "status": "applied", "calls": 1, "cost_usd": 0.0, "input_count": 1,
        "all": [], "selected": [{
            **classified, "decision": "RESEARCH_NOW",
            "recommended_mode": "speculative", "priority_score": 82,
            "confidence": 76, "time_horizon": "1-2 days",
            "catalyst_assessment": "material", "thesis": "research it",
            "key_risks": [], "requires_opening_confirmation": True,
            "verified_catalyst": True,
        }],
    })

    def capture_generate(*args, **kwargs):
        captured["spec_universe"] = list(args[6])
        captured["features"] = kwargs["event_features_by_ticker"]
        return []

    monkeypatch.setattr(trade_signals, "generate_signals", capture_generate)
    conn = db.connect(":memory:")
    db.init_db(conn)
    result = routine.signal_now(cfg, conn, _Provider(), send=False)
    assert result.get("error") is None
    assert "SOXQ" in captured["spec_universe"]
    assert captured["features"]["SOXQ"]["discovery_scout"] is True
    assert captured["features"]["SOXQ"]["scout_verified_catalyst"] is True
    conn.close()
