from types import SimpleNamespace

from app.config import Config
from services import db
from services.agent_runner import AgentRunResult
from services.agents.news_event_classifier import classify


class _Runner:
    run_id = 1
    def run(self, **kwargs):
        source = kwargs["payload"]["items"][0]
        valid = {
            "ticker": source["ticker"], "headline": source["headline"],
            "event_type": "contract", "event_strength": "high", "sentiment": "positive",
            "catalyst_quality": "strong", "already_priced_in": "possible",
            "affected_modes": ["core", "opportunity"], "summary": "material contract",
            "red_flags": [],
        }
        invented = {**valid, "ticker": "GHOST", "headline": "invented"}
        return AgentRunResult(True, "ok", {"items": [valid, invented]}, 7,
                              "deepseek/test", 0.001)


def test_classifier_persists_only_items_from_input():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    items = [{"ticker": "RKLB", "headline": "RKLB wins contract", "source": "wire",
              "url": "https://example.test", "published_at": "2026-07-13T10:00:00"}]
    result = classify(cfg, conn, _Runner(), items)
    assert result["status"] == "applied"
    rows = conn.execute("SELECT ticker, headline FROM news_event_reviews").fetchall()
    assert [(r["ticker"], r["headline"]) for r in rows] == [("RKLB", "RKLB wins contract")]
    conn.close()


def test_classifier_zero_daily_limit_keeps_bounded_per_run_calls_enabled():
    cfg = Config(load_env=False)
    cfg.strategy["agent_system"]["daily_agent_limits"]["news_event_classifier"] = 0
    conn = db.connect(":memory:")
    db.init_db(conn)
    result = classify(
        cfg, conn, _Runner(),
        [{"ticker": "RKLB", "headline": "RKLB wins contract"}],
    )
    assert result["status"] == "applied"
    assert result["calls"] == 1
    conn.close()


def test_classifier_uses_cache_without_agent_call():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    item = {"ticker": "RKLB", "headline": "RKLB wins contract",
            "source": "Reuters", "source_tier": "trusted"}
    review = {"ticker": "RKLB", "headline": item["headline"], "event_type": "contract",
              "event_strength": "high", "sentiment": "positive", "catalyst_quality": "strong",
              "already_priced_in": "possible", "affected_modes": ["core"],
              "summary": "x", "red_flags": []}
    from services import agent_storage
    agent_storage.save_news_review(conn, item, review, 1)
    class _NoCall:
        def run(self, **kwargs):
            raise AssertionError("cache should prevent call")
    result = classify(cfg, conn, _NoCall(), [item])
    assert result["calls"] == 0 and len(result["reviews"]) == 1
    conn.close()


def test_recent_news_reviews_preserves_structured_red_flags():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    from services import agent_storage
    source = {
        "ticker": "RTX", "headline": "Pentagon pushes missile deals",
        "source": "CNBC", "source_tier": "trusted",
        "published_at": "2026-08-19T07:05:39Z",
    }
    review = {
        "ticker": "RTX", "headline": source["headline"], "event_type": "contract",
        "event_strength": "medium", "sentiment": "positive",
        "catalyst_quality": "medium", "already_priced_in": "possible",
        "affected_modes": ["speculative"], "summary": "sector contract context",
        "red_flags": ["headline does not explicitly name RTX"],
    }
    agent_storage.save_news_review(conn, source, review, 1)
    row = agent_storage.recent_news_reviews(conn, ticker="RTX", limit=1)[0]
    assert row["affected_modes"] == ["speculative"]
    assert row["red_flags"] == ["headline does not explicitly name RTX"]
    conn.close()


def test_bounded_classifier_uses_one_attempt_and_reports_unresolved():
    class _Unavailable:
        def __init__(self):
            self.kwargs = None

        def run(self, **kwargs):
            self.kwargs = kwargs
            return AgentRunResult(
                False, "api_error", None, 8, "deepseek/test", 0.0,
            )

    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _Unavailable()
    item = {"ticker": "MU", "headline": "Fresh material headline"}
    result = classify(cfg, conn, runner, [item], process_all=True, bounded=True)
    assert result["complete"] is False
    assert result["unresolved_tickers"] == ["MU"]
    assert runner.kwargs["max_repair_attempts"] == 0
    assert runner.kwargs["allow_provider_retry"] is False
    assert runner.kwargs["request_timeout_seconds"] == 30
    assert runner.kwargs["task_type"] == "news_event_classification"
    conn.close()


def test_bounded_classifier_opens_timeout_circuit_after_configured_failures():
    class _Timeout:
        def __init__(self):
            self.calls = 0

        def run(self, **kwargs):
            self.calls += 1
            return AgentRunResult(False, "timeout", None, 8, "deepseek/test", 0.0)

    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    runner = _Timeout()
    items = [{"ticker": f"T{index}", "headline": f"Material event {index}"} for index in range(24)]
    result = classify(
        cfg, conn, runner, items, process_all=True, bounded=True,
        max_timeout_failures=2,
    )
    assert runner.calls == 2
    assert result["circuit_open"] is True
    assert result["complete"] is False
    conn.close()


def test_classifier_clamps_strong_claim_from_opinion_source():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    item = {
        "ticker": "RKLB", "headline": "RKLB announces acquisition",
        "source": "Motley Fool", "source_tier": "opinion",
    }
    result = classify(cfg, conn, _Runner(), [item])
    review = result["reviews"][0]
    assert review["event_strength"] == "medium"
    assert review["catalyst_quality"] == "weak"
    assert any("requires trusted or official corroboration" in flag
               for flag in review["red_flags"])
    conn.close()


def test_classifier_normalizes_an_acquisition_mislabeled_as_macro():
    class _MnaRunner:
        def run(self, **kwargs):
            source = kwargs["payload"]["items"][0]
            return AgentRunResult(True, "ok", {"items": [{
                "ticker": source["ticker"], "headline": source["headline"],
                "event_type": "macro", "event_strength": "high", "sentiment": "positive",
                "catalyst_quality": "strong", "already_priced_in": "possible",
                "affected_modes": ["opportunity"], "summary": "deal announced",
                "red_flags": [],
            }]}, 7, "deepseek/test", 0.001)

    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    item = {"ticker": "ITGR", "headline": "KKR agrees to acquire Integer in all-cash deal",
            "source": "Reuters", "source_tier": "trusted"}
    review = classify(cfg, conn, _MnaRunner(), [item])["reviews"][0]
    assert review["event_type"] == "acquisition"
    assert "taxonomy normalized" in " ".join(review["red_flags"])
    conn.close()


def test_classifier_forces_confirmed_ticker_mismatch_to_noise():
    class _MismatchRunner:
        def run(self, **kwargs):
            source = kwargs["payload"]["items"][0]
            return AgentRunResult(True, "ok", {"items": [{
                "ticker": source["ticker"], "headline": source["headline"],
                "event_type": "acquisition", "event_strength": "high", "sentiment": "positive",
                "catalyst_quality": "strong", "already_priced_in": "unknown",
                "affected_modes": ["core"], "summary": "unrelated deal",
                "red_flags": ["ticker mismatch - headline discusses another issuer"],
            }]}, 7, "deepseek/test", 0.001)

    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    item = {"ticker": "JPM", "headline": "Another company acquires a target",
            "source": "Yahoo", "source_tier": "secondary"}
    review = classify(cfg, conn, _MismatchRunner(), [item])["reviews"][0]
    assert review["event_type"] == "noise"
    assert review["event_strength"] == "low"
    assert review["catalyst_quality"] == "weak"
    assert review["affected_modes"] == []
    conn.close()


def test_classifier_does_not_mistake_generic_stocks_to_buy_for_an_acquisition():
    class _GenericRunner:
        def run(self, **kwargs):
            source = kwargs["payload"]["items"][0]
            return AgentRunResult(True, "ok", {"items": [{
                "ticker": source["ticker"], "headline": source["headline"],
                "event_type": "macro", "event_strength": "low", "sentiment": "positive",
                "catalyst_quality": "weak", "already_priced_in": "unknown",
                "affected_modes": ["core"], "summary": "generic article",
                "red_flags": ["generic sector piece, no concrete event"],
            }]}, 7, "deepseek/test", 0.001)

    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    item = {"ticker": "PANW", "headline": "Top Cybersecurity Stocks to Buy Now",
            "source": "Yahoo", "source_tier": "opinion"}
    review = classify(cfg, conn, _GenericRunner(), [item])["reviews"][0]
    assert review["event_type"] == "noise"
    assert review["affected_modes"] == []
    conn.close()
