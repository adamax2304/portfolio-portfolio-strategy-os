import json
from types import SimpleNamespace

from app.config import Config
from services import db
from services.agents.calibration_agent import run


class _Client:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)
    def create(self, **kwargs):
        self.calls += 1
        output = {"status": "ok", "period_start": "2026-06-13",
                  "period_end": "2026-07-13", "summary": "No change recommended.",
                  "rejected_winners": [], "false_positives": [],
                  "threshold_suggestions": [], "recommendations": [],
                  "do_not_auto_apply": True}
        return SimpleNamespace(
            id="r1", model=kwargs["model"],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=30, cost=0.001),
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(output)))],
        )


def test_calibration_skips_llm_for_small_sample():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    client = _Client()
    result = run(cfg, conn, client=client)
    assert result["status"] == "insufficient_sample_size"
    assert result["do_not_auto_apply"] is True and client.calls == 0
    conn.close()


def test_calibration_persists_report_but_never_changes_config():
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test"
    before = dict(cfg.trade_signals_cfg)
    conn = db.connect(":memory:")
    db.init_db(conn)
    for i in range(30):
        signal_id = db.save_trade_signal(conn, {
            "ticker": f"T{i}", "mode": "core", "action": "buy",
            "amount_usd": 10, "score": 80, "confidence": 80,
            "horizon": "test", "thesis": "x", "risks": "y",
            "sent_to_telegram": 1, "fingerprint": f"calibration-{i}",
        })
        db.mark_trade_signal_sent(conn, signal_id)
        db.set_trade_signal_outcome(
            conn, signal_id, "result_win" if i < 20 else "result_loss"
        )
    result = run(cfg, conn, client=_Client())
    assert result["status"] == "ok" and result["do_not_auto_apply"] is True
    assert conn.execute("SELECT COUNT(*) FROM agent_calibration_reports").fetchone()[0] == 1
    assert cfg.trade_signals_cfg == before
    conn.close()
