from types import SimpleNamespace

from app.config import Config
from services import core_ig_qs, db
from services import runtime_identity
from services.agent_runner import AgentRunResult
from services.agents.core_allocation_review import review as allocation_review
from services.agents.core_thesis_monitor import run as thesis_run
from services.prices import Quote
from services.trade_signals import TradeSignal


class _Runner:
    run_id = 1
    job_name = "test"
    def run(self, **kwargs):
        self.last_payload = kwargs["payload"]
        if kwargs["agent_name"] == "core_allocation_review":
            data = {"portfolio_effect": "worsens_concentration", "affected_clusters": ["ai"],
                    "concentration_risk": "high", "reason": "cluster is full", "confidence": 80}
        else:
            data = {"ticker": kwargs["payload"]["holding"]["ticker"],
                    "thesis_status": "weakening", "evidence_for": [],
                    "evidence_against": ["guidance"], "recommended_action": "review",
                    "confidence": 70, "reason": "manual review"}
        return AgentRunResult(True, "ok", data, 1, "deepseek/test", 0.001)


def _signal():
    return TradeSignal(ticker="SMH", mode="core", amount_usd=40, score=85,
                       confidence=80, horizon="3-5 years", thesis=["x"], risks=["y"])


def test_core_allocation_is_context_only_and_cannot_increase_risk():
    sig = _signal()
    runner = _Runner()
    result = allocation_review(
        Config(load_env=False), runner, [sig], {},
        briefs={("SMH", "core"): {
            "ticker": "SMH", "mode": "core", "summary": "grounded after web",
            "confidence": 75, "claims": [],
        }},
    )
    assert sig.amount_usd == 40
    assert result["outcomes"][("SMH", "core")]["concentration_risk"] == "high"
    assert "core_allocation" in sig.ai_review_details
    assert runner.last_payload["research_brief"]["summary"] == "grounded after web"


def test_core_thesis_monitor_is_advisory_only():
    cfg = Config(load_env=False)
    cfg.strategy.pop("core_ig_qs", None)  # exercise the retained legacy monitor contract
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "LMT", 200, 1, sector="defense_aerospace", mode="core")
    db.set_thesis(conn, "LMT", "Long-term defense backlog")
    provider = SimpleNamespace(get_quotes=lambda *a, **k: {
        "LMT": Quote(ticker="LMT", ok=True, price=220, rsi=50, data_age_minutes=1)
    })
    result = thesis_run(cfg, conn, _Runner(), provider)
    assert result["reviews"][0]["recommended_action"] == "review"
    assert db.get_holding(conn, "LMT")["quantity"] == 1
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 1
    conn.close()


def test_core_thesis_monitor_uses_approved_sector_thesis_as_baseline():
    cfg = Config(load_env=False)
    cfg.strategy.pop("core_ig_qs", None)
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "LMT", 200, 1, sector="defense_aerospace", mode="core")
    provider = SimpleNamespace(get_quotes=lambda *a, **k: {
        "LMT": Quote(ticker="LMT", ok=True, price=220, rsi=50, data_age_minutes=1)
    })
    runner = _Runner()

    thesis_run(cfg, conn, runner, provider)

    baseline = runner.last_payload["baseline_strategy_thesis"]
    assert baseline["source"] == "approved_core_strategy"
    assert baseline["sector"] == "defense_aerospace"
    assert "national-security" in baseline["thesis"]
    assert baseline["position_specific"] is False
    conn.close()


def test_runtime_identity_tracks_core_agent_code_and_prompts():
    assert "services/agents/core_thesis_monitor.py" in runtime_identity._SOURCE_FILES
    assert "services/agents/core_allocation_review.py" in runtime_identity._SOURCE_FILES
    assert "services/core_portfolio_steward.py" in runtime_identity._SOURCE_FILES
    assert "prompts/agents/core_thesis_monitor.md" in runtime_identity._SOURCE_FILES
    assert "prompts/agents/core_portfolio_steward.md" in runtime_identity._SOURCE_FILES
    assert "services/event_calendar.py" in runtime_identity._SOURCE_FILES
    assert runtime_identity.SPECULATIVE_SWING_VERSION == "1.5"


def test_core_thesis_monitor_uses_one_indirect_research_round(monkeypatch):
    cfg = Config(load_env=False)
    cfg.strategy.pop("core_ig_qs", None)
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "LMT", 200, 1, sector="defense_aerospace", mode="core")
    db.set_thesis(conn, "LMT", "Long-term defense backlog")
    provider = SimpleNamespace(get_quotes=lambda *a, **k: {
        "LMT": Quote(ticker="LMT", ok=True, price=220, rsi=50, data_age_minutes=1)
    })

    class Runner:
        run_id = 1
        job_name = "test"
        calls = 0
        payloads = []

        def run(self, **kwargs):
            self.calls += 1
            self.payloads.append(kwargs["payload"])
            data = {
                "ticker": "LMT", "thesis_status": "alive", "evidence_for": ["backlog"],
                "evidence_against": [], "recommended_action": "hold", "confidence": 75,
                "reason": "grounded review",
                "research_requests": ([{
                    "question": "Find latest official backlog",
                    "reason": "material thesis input", "category": "business",
                    "missing_fields": ["backlog"], "priority": "HIGH",
                }] if self.calls == 1 else []),
            }
            return AgentRunResult(True, "ok", data, self.calls, "deepseek/test", 0.001)

    class Service:
        calls = 0

        def resolve_agent_requests(self, *args, **kwargs):
            self.calls += 1
            return {"status": "FOUND", "evidence": [{
                "evidence_id": "ev-backlog", "fingerprint": "fp-backlog",
                "field_state": "AVAILABLE", "metric": "backlog",
                "source_document": "https://sec.gov/example",
            }]}

    service = Service()
    from services import web_research_gateway
    monkeypatch.setattr(web_research_gateway, "gateway", lambda *a, **k: service)
    runner = Runner()

    result = thesis_run(cfg, conn, runner, provider)

    assert runner.calls == 2
    assert service.calls == 1
    assert any(row.get("evidence_id") == "ev-backlog"
               for row in runner.payloads[1]["evidence_registry"])
    assert result["reviews"][0]["recommended_action"] == "hold"
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 1
    conn.close()


def test_core_thesis_monitor_bounds_and_deduplicates_agent_evidence(monkeypatch):
    cfg = Config(load_env=False)
    cfg.strategy.pop("core_ig_qs", None)
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "LMT", 200, 1, sector="defense_aerospace", mode="core")
    provider = SimpleNamespace(get_quotes=lambda *a, **k: {
        "LMT": Quote(ticker="LMT", ok=True, price=220, rsi=50, data_age_minutes=1)
    })
    source_rows = [{
        "evidence_id": f"ev-{index}", "metric": f"metric-{index % 24}",
        "period": "2026-Q2", "value": "x" * 1200,
        "field_state": "AVAILABLE", "source_type": "company_ir",
        "source_document": f"https://issuer.example/{index}",
        "source_tier": "TIER_1", "freshness_status": "FRESH",
        "source_timestamp": f"2026-08-{(index % 28) + 1:02d}T00:00:00+00:00",
    } for index in range(80)]
    monkeypatch.setattr(db, "opportunity_evidence", lambda *args, **kwargs: source_rows)

    class Runner:
        run_id = 1
        job_name = "test"
        calls = 0
        payloads = []

        def run(self, **kwargs):
            self.calls += 1
            self.payloads.append(kwargs["payload"])
            return AgentRunResult(True, "ok", {
                "ticker": "LMT", "thesis_status": "alive", "evidence_for": [],
                "evidence_against": [], "recommended_action": "hold", "confidence": 75,
                "reason": "grounded review",
                "research_requests": ([{
                    "question": "Find official backlog", "reason": "material input",
                    "category": "business", "priority": "HIGH",
                }] if self.calls == 1 else []),
            }, self.calls, "deepseek/test", 0.001)

    class Service:
        def resolve_agent_requests(self, *args, **kwargs):
            return {"status": "FOUND", "evidence": [{
                "evidence_id": "ev-new", "fingerprint": "fp-new", "metric": "backlog",
                "value": "official backlog", "field_state": "AVAILABLE",
                "source_document": "https://sec.gov/example", "source_tier": "TIER_1",
            }]}

    from services import web_research_gateway
    monkeypatch.setattr(web_research_gateway, "gateway", lambda *args, **kwargs: Service())
    runner = Runner()
    thesis_run(cfg, conn, runner, provider)

    assert len(runner.payloads[0]["evidence_registry"]) <= 16
    assert len(runner.payloads[1]["evidence_registry"]) <= 16
    assert any(row.get("evidence_id") == "ev-new"
               for row in runner.payloads[1]["evidence_registry"])
    assert all(len(str(row.get("value") or "")) <= 600
               for payload in runner.payloads for row in payload["evidence_registry"])
    conn.close()


def test_ig_qs_thesis_monitor_never_falls_back_to_legacy_core_holdings():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "AMKR", 50, 1, sector="ai_semiconductors", mode="core")
    core_ig_qs.reconcile_position(
        cfg, conn, "AVGO", 0.1, 350,
        "verified current-strategy screenshot position",
    )
    provider = SimpleNamespace(get_quotes=lambda tickers, **kwargs: {
        ticker: Quote(ticker=ticker, ok=True, price=360, rsi=50, data_age_minutes=1)
        for ticker in tickers
    })
    result = thesis_run(cfg, conn, _Runner(), provider)

    assert [row["ticker"] for row in result["reviews"]] == ["AVGO"]
    assert db.get_holding(conn, "AMKR")["quantity"] == 1
    assert conn.execute("SELECT COUNT(*) FROM core_ig_qs_ledger WHERE ticker='AVGO'").fetchone()[0] == 1
    conn.close()
