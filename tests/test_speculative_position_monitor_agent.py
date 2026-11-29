import json
from types import SimpleNamespace

from app.config import Config
from services import db
from services.agents.speculative_position_monitor import render_alert, run
from services.prices import Quote


class _Client:
    def __init__(self, output):
        self.output = output
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)
    def create(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            id="r1", model=kwargs["model"],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40, cost=0.001),
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.output)))],
        )


class _Provider:
    def get_quotes(self, tickers, use_cache=True):
        return {"IONQ": Quote(ticker="IONQ", ok=True, price=18, rsi=42,
                              ma20=19, ma50=20, volume_ratio=0.8)}


class _RecordingProvider(_Provider):
    def __init__(self):
        self.requested = []

    def get_quotes(self, tickers, use_cache=True):
        self.requested = list(tickers)
        return super().get_quotes(tickers, use_cache=use_cache)


def _review():
    return {"ticker": "IONQ", "position_status": "review", "catalyst_status": "fading",
            "momentum_status": "weakening", "days_held": 999,
            "recommended_action": "review", "reason": "catalyst needs review",
            "red_flags": ["momentum faded"], "confidence": 75}


def test_position_review_notification_has_clear_sections_and_manual_status():
    message = render_alert(_review())

    assert "🧭 SPECULATIVE POSITION · IONQ" in message
    assert "Agent view: review" in message
    assert "Reason: catalyst needs review" in message
    assert "Risks: momentum faded" in message
    assert "all position decisions remain manual" in message


def test_spec_monitor_persists_review_without_trading():
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test"
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "IONQ", 20, 2, sector="quantum_speculative", mode="speculative")
    before = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    result = run(cfg, conn, _Provider(), client=_Client(_review()))
    assert result["alerts"][0]["recommended_action"] == "review"
    assert conn.execute("SELECT COUNT(*) FROM speculative_position_reviews").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == before
    assert db.get_holding(conn, "IONQ")["quantity"] == 2
    conn.close()


def test_spec_monitor_skips_llm_when_no_open_positions():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    client = _Client(_review())
    result = run(cfg, conn, _Provider(), client=client)
    assert result["status"] == "no_positions" and client.calls == 0
    conn.close()


def test_spec_monitor_can_limit_manual_hold_review_to_one_ticker():
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test"
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "IONQ", 20, 2, sector="quantum_speculative", mode="speculative")
    db.record_buy(conn, "QBTS", 10, 2, sector="quantum_speculative", mode="speculative")
    provider = _RecordingProvider()

    result = run(cfg, conn, provider, client=_Client(_review()), tickers=["IONQ"])

    assert provider.requested == ["IONQ"]
    assert [review["ticker"] for review in result["reviews"]] == ["IONQ"]
    conn.close()
