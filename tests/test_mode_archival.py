from datetime import datetime, timedelta, timezone

from app.config import Config
from services import (
    agents, daily, db, event_monitor, mexc_spec_routine, mode_lifecycle, quality_reporting,
    routine, scheduler, speculative_risk, speculative_swing, trade_signals,
)


class _FailProvider:
    def get_quote(self, *args, **kwargs):
        raise AssertionError("archived mode requested a quote")

    def get_quotes(self, *args, **kwargs):
        raise AssertionError("archived mode requested quotes")


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def test_production_modes_are_archived_and_direct_entry_points_are_zero_cost():
    cfg = Config(load_env=False)
    conn = _conn()
    provider = _FailProvider()

    assert mode_lifecycle.archived_modes(cfg) == {"MOMENTUM", "SWING"}
    results = [
        mexc_spec_routine.run_premarket(cfg, conn, provider, send=True),
        mexc_spec_routine.run_opening(cfg, conn, provider, send=True),
        speculative_swing.run_scan(cfg, conn, provider, send=True),
        speculative_swing.run_monitor(cfg, conn, send=True),
        routine.speculative_daily_scan(cfg, conn, provider, send=True),
        routine.manual_speculative_research(cfg, conn, provider),
        speculative_risk.run_monitor(cfg, conn, provider, send=True),
    ]
    assert all(result["status"] == "archived" for result in results)
    assert all(result["agent_calls"] == 0 for result in results)
    assert all(result["telegram_sends"] == 0 for result in results)
    for agent_name in (
        "speculative_catalyst_validator", "speculative_position_monitor",
        "speculative_post_mortem", "momentum_quality_auditor",
        "swing_quality_auditor",
    ):
        cfg.strategy["agent_system"]["active_agents"][agent_name] = True
        assert agents.active(cfg, agent_name) is False


def test_archive_cleanup_closes_live_state_but_preserves_crypto_watch():
    conn = _conn()
    now = datetime.now(timezone.utc)
    expires = (now + timedelta(days=7)).isoformat(timespec="seconds")
    for ticker in ("MEXC:MUSTOCK_USDT", "CRYPTO:BTCUSDT"):
        db.upsert_armed_watch(conn, {
            "ticker": ticker, "mode": "speculative", "setup_type": "test",
            "created_at": now.isoformat(timespec="seconds"), "expires_at": expires,
            "status": "WATCHING", "conditions": {},
        })
    signal_id = db.save_trade_signal(conn, {
        "ticker": "MU", "mode": "speculative", "action": "armed_watch",
        "amount_usd": 0.0, "source_payload_json": "{}",
    })
    db.upsert_mexc_spec_qualified_queue(conn, {
        "ticker": "MEXC:MUSTOCK_USDT", "mode": "speculative",
        "setup_type": "OPENING_RANGE_BREAKOUT", "source_job": "test",
        "created_at": now.isoformat(timespec="seconds"),
        "updated_at": now.isoformat(timespec="seconds"), "expires_at": expires,
        "reason": "test",
    })
    conn.execute(
        """INSERT INTO llm_budget_reservations
           (created_at,expires_at,job_name,agent_name,model,model_role,
            estimated_cost_usd,status)
           VALUES (?,?,?,?,?,?,?,'active')""",
        (now.isoformat(timespec="seconds"), expires, "event_trigger",
         "speculative_catalyst_validator", "test", "primary", 0.1),
    )
    event_id, _ = db.save_market_event(conn, {
        "event_kind": "market", "ticker": "MU",
        "modes_json": '["speculative"]', "event_type": "technical_setup",
        "severity": "medium", "fingerprint": "archive-test-event",
        "gate_status": "eligible",
    })
    db.start_event_trigger_run(
        conn, event_id=event_id, ticker="MU", modes_json='["speculative"]',
        rollout_stage="live", status="deferred", llm_requested=True,
    )

    result = db.archive_speculative_runtime_state(conn)

    equity = conn.execute(
        "SELECT status FROM armed_watch WHERE ticker='MEXC:MUSTOCK_USDT'"
    ).fetchone()
    crypto = conn.execute(
        "SELECT status FROM armed_watch WHERE ticker='CRYPTO:BTCUSDT'"
    ).fetchone()
    signal = conn.execute("SELECT status FROM trade_signals WHERE id=?", (signal_id,)).fetchone()
    queue = conn.execute("SELECT status FROM mexc_spec_qualified_queue").fetchone()
    reservation = conn.execute(
        "SELECT status FROM llm_budget_reservations"
    ).fetchone()
    trigger = conn.execute(
        "SELECT status FROM event_trigger_runs"
    ).fetchone()
    assert result["armed_watches_cancelled"] == 1
    assert equity["status"] == "CANCELLED"
    assert crypto["status"] == "WATCHING"
    assert signal["status"] == "expired"
    assert queue["status"] == "CANCELLED"
    assert reservation["status"] == "released"
    assert trigger["status"] == "ARCHIVED"
    assert result["budget_reservations_released"] == 1
    assert result["deferred_events_archived"] == 1


def test_scheduler_registers_no_archived_mode_jobs(monkeypatch, tmp_path):
    class _Scheduler:
        instance = None

        def __init__(self, **kwargs):
            self.jobs = []
            _Scheduler.instance = self

        def add_job(self, *args, **kwargs):
            self.jobs.append(kwargs.get("id"))

        def start(self):
            return None

    cfg = Config(load_env=False)
    cfg.strategy["trade_signals"]["enabled"] = True
    cfg.db_path = str(tmp_path / "archived-scheduler.sqlite")
    monkeypatch.setattr(scheduler, "BlockingScheduler", _Scheduler)
    scheduler.start(cfg, register_runtime=False)
    jobs = set(_Scheduler.instance.jobs)

    assert {
        "mid_session", "mexc_spec_premarket", "mexc_spec_opening",
        "mexc_spec_swing_scan", "mexc_spec_swing_premarket",
        "mexc_spec_swing_monitor", "speculative_position_monitor",
        "quality_momentum_auditor", "quality_swing_auditor",
        "spec_consult_replay_monitor", "speculative_risk_monitor",
    }.isdisjoint(jobs)
    assert {"pre_market", "opportunity_recheck", "post_close",
            "emerging_discovery_nightly", "core_ig_qs_shadow"}.issubset(jobs)


def test_shared_entry_points_remove_speculative_lane(monkeypatch):
    cfg = Config(load_env=False)
    captured = []

    def fake_run(*args, **kwargs):
        captured.append(kwargs.get("scoped_modes"))
        return {"job_name": args[3], "candidates": [], "sent": []}

    monkeypatch.setattr(routine, "_run_job", fake_run)
    routine.pre_market(cfg, object(), object(), send=False)
    routine.signal_now(cfg, object(), object(), send=False)
    assert captured == [
        {trade_signals.OPPORTUNITY}, {trade_signals.OPPORTUNITY},
    ]
    assert event_monitor.modes_for_ticker(cfg, _conn(), "UNLISTED") == ["core", "opportunity"]
    assert daily._speculative_universe(cfg, _conn()) == []


def test_deferred_archived_event_cannot_wake_agents(monkeypatch):
    cfg = Config(load_env=False)
    conn = _conn()
    event = {
        "event_kind": "market", "ticker": "MU", "modes": ["speculative"],
        "modes_json": '["speculative"]', "event_type": "technical_setup",
        "severity": "medium", "payload": {}, "payload_json": "{}",
        "fingerprint": "archived-dispatch-test", "gate_status": "eligible",
    }
    event_id, _ = db.save_market_event(conn, event)
    monkeypatch.setattr(
        routine, "event_trigger",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("archived event woke an agent")
        ),
    )

    result = event_monitor._dispatch(cfg, conn, event_id, event, _FailProvider())

    assert result["status"] == "archived"
    trigger = db.recent_event_trigger_runs(conn)[0]
    assert trigger["status"] == "ARCHIVED"
    assert trigger["llm_requested"] == 0


def test_archived_quality_auditors_never_call_model():
    cfg = Config(load_env=False)
    conn = _conn()
    for mode in ("momentum", "swing"):
        result = quality_reporting.run_mode_report(
            cfg, conn, mode, client=object(), force=True, send=True,
        )
        assert result["status"] == "archived"
        assert result["calls"] == 0
        assert result["cost_usd"] == 0.0
