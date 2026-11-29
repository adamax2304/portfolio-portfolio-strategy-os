from datetime import datetime
from zoneinfo import ZoneInfo

from app.config import Config
from services import db, event_monitor, intraday_data, intraday_setup, routine


ET = ZoneInfo("America/New_York")
NOW = datetime(2026, 8, 12, 10, 0, tzinfo=ET)


def test_market_watcher_builds_non_material_technical_wakeup(monkeypatch):
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    conn = db.connect(":memory:")
    db.init_db(conn)
    monkeypatch.setattr(event_monitor, "modes_for_ticker", lambda *a: ["speculative"])
    monkeypatch.setattr(intraday_data, "shared_5m_frames", lambda *a, **k: {
        "PLTR": object(), "SPY": object(),
    })
    monkeypatch.setattr(intraday_setup, "analyze", lambda *a, **k: {
        "activation_ready": True, "setup_type": "PULLBACK_CONTINUATION",
        "last_timestamp": NOW.isoformat(), "rvol_tod": {"value": 2.1, "status": "AVAILABLE"},
        "reasons": ["higher low", "VWAP held"],
    })
    events = event_monitor._technical_setup_events(
        cfg, conn, [{"ticker": "PLTR", "price": 180.0}], NOW,
    )
    assert len(events) == 1
    assert events[0]["event_kind"] == "technical"
    assert events[0]["payload"]["material_event"] is False
    assert events[0]["payload"]["technical_setup_v2"]["setup_type"] == "PULLBACK_CONTINUATION"


def test_technical_wakeup_survives_without_llm_key(monkeypatch):
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy["event_monitor"]["rollout_stage"] = "live"
    cfg.openrouter_api_key = ""
    conn = db.connect(":memory:")
    db.init_db(conn)
    called = {}
    monkeypatch.setattr(db, "latest_event_trigger_for_ticker", lambda *a, **k: None)
    monkeypatch.setattr(db, "event_llm_runs_since", lambda *a, **k: 0)
    monkeypatch.setattr(db, "start_event_trigger_run", lambda *a, **k: 1)
    monkeypatch.setattr(db, "finish_event_trigger_run", lambda *a, **k: None)

    def trigger(*args, **kwargs):
        called.update(kwargs)
        return {"candidates": [], "sent": [], "run_id": 1, "ai_status": {}}

    monkeypatch.setattr(routine, "event_trigger", trigger)
    event = {
        "event_kind": "technical", "ticker": "PLTR", "modes": ["speculative"],
        "modes_json": '["speculative"]', "event_type": "technical_setup",
        "severity": "medium", "payload": {},
    }
    result = event_monitor._dispatch(cfg, conn, 1, event, provider=object())
    assert result["status"] == "no_candidate"
    assert called["use_ai"] is False
