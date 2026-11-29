from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from services import db, scheduler


def _cfg(tmp_path):
    return SimpleNamespace(
        db_path=tmp_path / "portfolio.db",
        portfolio_guardian_cfg={"enabled": True},
        agent_system_cfg={"scheduled_jobs": {"core_portfolio_steward": {"enabled": True}}},
        telegram_token="test-token", allowed_chat_id=123,
        is_telegram_ready=lambda: True,
    )


def _mark_success(cfg, job_name):
    conn = db.connect(cfg.db_path)
    try:
        db.upsert_scheduler_job_health(conn, job_name, {
            "last_success_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
    finally:
        conn.close()


def _force_post_close(monkeypatch):
    real_datetime = datetime

    class PostCloseDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            value = real_datetime.now(tz)
            if tz == scheduler._MARKET_TZ:
                return value.replace(hour=17, minute=0, second=0, microsecond=0)
            return value

    monkeypatch.setattr(scheduler, "datetime", PostCloseDateTime)


def test_close_catchup_waits_for_postclose_then_runs_once(tmp_path, monkeypatch):
    _force_post_close(monkeypatch)
    cfg = _cfg(tmp_path)
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    run_id = db.start_routine_run(conn, "post_close")
    db.acquire_routine_execution_lease(conn, run_id, "post_close")
    calls = []

    def guardian(_cfg, *, weekly):
        calls.append("guardian")
        _mark_success(cfg, "portfolio_guardian_daily")

    def steward(_cfg):
        calls.append("steward")
        _mark_success(cfg, "core_portfolio_steward")

    monkeypatch.setattr(scheduler, "_run_portfolio_guardian_job", guardian)
    monkeypatch.setattr(scheduler, "_run_core_portfolio_steward_job", steward)
    monkeypatch.setattr("services.agents.active", lambda *args: True)

    scheduler._run_portfolio_close_catchup(cfg)
    assert calls == []
    db.release_routine_execution_lease(conn, run_id)
    db.finish_routine_run(conn, run_id, status="ok")
    conn.close()

    scheduler._run_portfolio_close_catchup(cfg)
    scheduler._run_portfolio_close_catchup(cfg)
    assert calls == ["guardian", "steward"]


def test_failed_guardian_cannot_unlock_steward(tmp_path, monkeypatch):
    _force_post_close(monkeypatch)
    cfg = _cfg(tmp_path)
    calls = []

    def guardian(_cfg, *, weekly):
        calls.append("guardian")
        raise RuntimeError("price data unavailable")

    monkeypatch.setattr(scheduler, "_run_portfolio_guardian_job", guardian)
    monkeypatch.setattr(scheduler, "_run_core_portfolio_steward_job",
                        lambda _cfg: calls.append("steward"))
    scheduler._run_portfolio_close_catchup(cfg)
    assert calls == ["guardian"]


def test_fallback_steward_is_recorded_as_failure(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cfg.alpha_vantage_key = ""
    cfg.cache_ttl_hours = 1
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    conn.close()
    _mark_success(cfg, "portfolio_guardian_daily")
    monkeypatch.setattr(scheduler, "PriceProvider", lambda *args, **kwargs: object())
    monkeypatch.setattr("services.core_portfolio_steward.run", lambda *args, **kwargs: {
        "status": "fallback_rules", "error": "model reached its output-token limit",
        "actions": [], "calls": 1, "sent": 0,
    })

    with pytest.raises(RuntimeError, match="output-token limit"):
        scheduler._run_core_portfolio_steward_job(cfg)
    conn = db.connect(cfg.db_path)
    row = conn.execute(
        "SELECT last_success_at,last_failure_at,last_error FROM scheduler_job_health "
        "WHERE job_name='core_portfolio_steward'"
    ).fetchone()
    assert row["last_success_at"] is None
    assert row["last_failure_at"]
    assert "output-token limit" in row["last_error"]
    conn.close()


def test_operational_outage_notice_deduplicates_by_market_day(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    sent = []
    monkeypatch.setattr("services.digest.send_to_telegram",
                        lambda _token, _chat, message: sent.append(message) or True)
    scheduler._notify_operational_outage(cfg, conn, "equity_intraday", "data down")
    scheduler._notify_operational_outage(cfg, conn, "equity_intraday", "data down")
    scheduler._notify_operational_outage(cfg, conn, "mexc_contracts", "contract down")
    assert sent == ["data down", "contract down"]
    conn.close()
