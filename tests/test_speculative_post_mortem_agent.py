import json
from types import SimpleNamespace

from app.config import Config
from services import db
from services.agents.speculative_post_mortem import run


class _Client:
    def __init__(self, ticker="IONQ"):
        self.ticker = ticker
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)
    def create(self, **kwargs):
        self.calls += 1
        output = {"ticker": self.ticker, "outcome_summary": "Recorded trade reviewed",
                  "entry_quality": "good", "catalyst_assessment": "real",
                  "exit_quality": "unknown", "lessons": ["keep explicit exit rules"],
                  "filter_improvement_suggestions": [], "confidence": 65}
        return SimpleNamespace(
            id="r1", model=kwargs["model"],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=30, cost=0.001),
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(output)))],
        )


def test_post_mortem_requires_recorded_data():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    client = _Client()
    result = run(cfg, conn, "IONQ", client=client)
    assert result["status"] == "no_data" and client.calls == 0
    conn.close()


def test_post_mortem_is_read_only_and_rejects_invented_ticker():
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test"
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "IONQ", 20, 1, sector="quantum_speculative", mode="speculative")
    db.record_sell(conn, "IONQ", 22, 1)
    tx_before = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    result = run(cfg, conn, "IONQ", client=_Client("GHOST"))
    assert result["status"] == "ticker_mismatch"
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == tx_before
    conn.close()
