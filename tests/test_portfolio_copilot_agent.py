import json
from types import SimpleNamespace

from app.config import Config
from services import agents, db
from services.agents.portfolio_copilot import answer


class _Client:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)
    def create(self, **kwargs):
        self.calls += 1
        output = {"answer": "No signals passed the stored filters.", "confidence": 70,
                  "used_sources": ["routine_runs", "trade_signals"],
                  "suggested_commands": ["/signals"]}
        return SimpleNamespace(
            id="r1", model=kwargs["model"],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=30, cost=0.001),
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(output)))],
        )


def test_copilot_reads_compact_context_without_writes():
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test"
    conn = db.connect(":memory:")
    db.init_db(conn)
    client = _Client()
    result = answer(cfg, conn, "why no signals today?", client=client)
    assert result["status"] == "ok" and "No signals" in result["answer"]
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
    assert client.calls == 1
    conn.close()


def test_copilot_is_enabled_by_default():
    """Flipped on (Speculative Trader Mode work) — /ask is fully wired
    (telegram_bot.py::cmd_ask) and was only ever gated by this flag."""
    cfg = Config(load_env=False)
    assert agents.active(cfg, "portfolio_copilot") is True
