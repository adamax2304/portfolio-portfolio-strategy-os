"""Regression coverage for the post-audit Opportunity delivery contract.

These are deliberately generic: no ticker is granted a special route.  They
exercise the boundaries that turned historical Telegram alerts into an
incomplete audit trail: cross-issuer web pages, capital without a complete
plan, confidence-scale ambiguity, repeat delivery, and checkpoint replay.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.config import Config
from services import agent_storage, db, trade_replay, trade_signals


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def test_opportunity_capital_delivery_requires_current_complete_trade_construction():
    conn = _conn()
    cfg = Config(load_env=False)
    signal = trade_signals.TradeSignal(
        ticker="GENERIC", mode="opportunity", action="armed_watch",
        amount_usd=25.0, score=84.0, confidence=84.0, horizon="3-12 months",
        thesis=["verified thesis"], risks=[],
        ai_review_details={"capital_safety": {
            "can_allocate_capital": True,
            "deterministic_max_amount_usd": 25.0,
            "trade_construction_sufficient": True,
        }},
    )

    trade_signals.enforce_opportunity_delivery_contract(cfg, conn, signal)

    safety = signal.ai_review_details["capital_safety"]
    assert signal.amount_usd == 0.0
    assert signal.action == "research_required"
    assert signal.precision_allowed is False
    assert safety["can_allocate_capital"] is False
    assert safety["trade_construction_sufficient"] is False
    assert "protective stop" in ", ".join(safety["missing_requirements"])
    conn.close()


def test_material_fingerprint_dedupes_same_state_and_changes_on_new_evidence():
    signal = trade_signals.TradeSignal(
        ticker="GENERIC", mode="opportunity", amount_usd=0.0, score=70.0,
        confidence=35.0, horizon="3-12 months", thesis=[], risks=[],
        ai_review_details={
            "capital_safety": {
                "can_allocate_capital": False, "missing_requirements": ["valuation"],
                "material_evidence_ids": ["evidence-old"], "overall_opportunity_confidence": "LOW",
            },
            "opportunity_v2": {
                "classification": {"sector": "cybersecurity", "cluster": "non_ai_other"},
                "event_context": {"status": "NO_NEAR_EVENT"},
            },
        },
    )
    first = trade_signals.notification_state_fingerprint(signal)
    assert first == trade_signals.notification_state_fingerprint(signal)
    signal.action = "watch"
    signal.ai_review_details["opportunity_v2"]["classification"]["sector"] = None
    signal.ai_review_details["capital_safety"]["missing_requirements"] = ["valuation", "event check"]
    assert trade_signals.notification_state_fingerprint(signal) == first
    signal.ai_review_details["capital_safety"]["material_evidence_ids"] = ["evidence-new"]
    assert trade_signals.notification_state_fingerprint(signal) != first


def test_delivery_ledger_preserves_render_and_suppresses_identical_recent_state():
    conn = _conn()
    signal = trade_signals.TradeSignal(
        ticker="GENERIC", mode="opportunity", amount_usd=0.0, score=70.0,
        confidence=35.0, horizon="3-12 months", thesis=[], risks=[],
    )
    signal_id = db.save_trade_signal(conn, signal.as_dict())
    db.record_trade_signal_delivery(
        conn, signal_id=signal_id, delivery_status="SENT", rendered_message="exact rendered alert",
        state_fingerprint="same-state", signal_snapshot=signal.as_dict(),
    )
    assert db.has_recent_material_delivery(
        conn, ticker="GENERIC", mode="opportunity", state_fingerprint="same-state",
        since_utc=(datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
    )
    row = conn.execute("SELECT rendered_message,signal_snapshot_json FROM trade_signal_deliveries").fetchone()
    assert row["rendered_message"] == "exact rendered alert"
    assert "GENERIC" in row["signal_snapshot_json"]
    conn.close()


def test_agent_fractional_confidence_is_normalized_and_raw_scale_is_retained():
    conn = _conn()
    output = agent_storage.normalize_output_confidences({
        "confidence": 0.68,
        "decisions": [{"adjusted_confidence": 0.42}],
    })
    assert output["confidence"] == 68.0
    assert output["decisions"][0]["adjusted_confidence"] == 42.0
    assert output["_confidence_contract"]["confidence"]["scale"] == "FRACTION_NORMALIZED"
    agent_storage.save_agent_run(
        conn, run_id=1, job_name="test", agent_name="research_agent", model="test",
        status="ok", input_data={}, output_data=output, schema_valid=True, fallback_used=False,
    )
    row = conn.execute("SELECT confidence,confidence_raw,confidence_scale FROM agent_runs").fetchone()
    assert (row["confidence"], row["confidence_raw"], row["confidence_scale"]) == (68.0, 0.68, "FRACTION_NORMALIZED")
    conn.close()


class _QuoteProvider:
    def get_quotes(self, tickers, use_cache=True):
        return {ticker.upper(): {"price": 12.0} for ticker in tickers}


def test_replay_checkpoint_never_claims_intrabar_stop_or_target_hit():
    conn = _conn()
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    signal = trade_signals.TradeSignal(
        ticker="GENERIC", mode="speculative", amount_usd=10.0, score=80.0,
        confidence=80.0, horizon="1-6h", thesis=["x"], risks=[],
        entry_price=10.0, stop_price=9.0, target_prices=[11.0],
    )
    signal_id = db.save_trade_signal(conn, {**signal.as_dict(), "sent_to_telegram": 1})
    reference = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(timespec="seconds")
    conn.execute("UPDATE trade_signals SET created_at=?,created_at_utc=? WHERE id=?",
                 (reference, reference, signal_id))
    conn.commit()

    result = trade_replay.run_replay_check(cfg, conn, _QuoteProvider())
    assert result["snapshots"]
    row = db.replay_snapshots_for_signal(conn, signal_id)[0]
    assert row["status"] == "checkpoint_quote_only"
    assert row["measurement_quality"] == "CHECKPOINT_QUOTE_ONLY"
    assert row["stop_hit"] == row["tp1_hit"] == row["tp2_hit"] == 0
    conn.close()


def test_pre_contract_triggered_watch_is_recalculation_only_not_capital_ready():
    conn = _conn()
    signal = trade_signals.TradeSignal(
        ticker="GENERIC", mode="opportunity", action="armed_watch", amount_usd=10.0,
        score=80.0, confidence=80.0, horizon="3-12 months", thesis=["x"], risks=[],
    )
    signal_id = db.save_trade_signal(conn, signal.as_dict())
    conn.execute(
        """INSERT INTO armed_watch
           (ticker,mode,setup_type,source_signal_id,status,conditions_json,created_at,expires_at)
           VALUES (?,?,?,?,?,?,?,?)""",
        ("GENERIC", "opportunity", "legacy", signal_id, "TRIGGERED", "{}",
         "2026-01-01T00:00:00+00:00", "2027-01-01T00:00:00+00:00"),
    )
    conn.execute("DELETE FROM schema_migration_log WHERE name=?", ("armed_watch_activation_contract_v3",))
    conn.commit()
    db._migrate_legacy_armed_watch_activation_contract(conn)
    row = conn.execute("SELECT status,conditions_json FROM armed_watch").fetchone()
    assert row["status"] == "READY_FOR_RECALCULATION"
    assert "recalculation_required" in row["conditions_json"]
    conn.close()


def test_full_routine_execution_lease_is_single_owner_and_releases_cleanly():
    conn = _conn()
    first_run = db.start_routine_run(conn, "pre_market")
    first = db.acquire_routine_execution_lease(conn, first_run, "pre_market")
    assert first["acquired"] is True

    second_run = db.start_routine_run(conn, "event_trigger")
    second = db.acquire_routine_execution_lease(conn, second_run, "event_trigger")
    assert second["acquired"] is False
    assert second["owner_job_name"] == "pre_market"

    db.release_routine_execution_lease(conn, first_run)
    retry = db.acquire_routine_execution_lease(conn, second_run, "event_trigger")
    assert retry["acquired"] is True
    db.release_routine_execution_lease(conn, second_run)
    assert conn.execute("SELECT COUNT(*) FROM routine_execution_leases").fetchone()[0] == 0
    conn.close()


def test_interrupted_routine_lease_is_released_after_reconciliation():
    conn = _conn()
    run_id = db.start_routine_run(conn, "pre_market")
    assert db.acquire_routine_execution_lease(conn, run_id, "pre_market")["acquired"]
    db.finish_routine_run(conn, run_id, status="error", error="interrupted")
    assert db.reconcile_routine_execution_leases(conn) == 1
    assert conn.execute("SELECT COUNT(*) FROM routine_execution_leases").fetchone()[0] == 0
    conn.close()


def test_signal_backed_watch_without_current_contract_is_recalculation_only():
    from services import armed_watch

    conn = _conn()
    signal = trade_signals.TradeSignal(
        ticker="GENERIC", mode="speculative", action="armed_watch", amount_usd=10.0,
        score=80.0, confidence=80.0, horizon="2-7 days", thesis=["x"], risks=[],
    )
    legacy = signal.as_dict()
    legacy["source_payload_json"] = "{}"
    signal_id = db.save_trade_signal(conn, legacy)
    conn.execute(
        """INSERT INTO armed_watch
           (ticker,mode,setup_type,source_signal_id,status,conditions_json,created_at,expires_at)
           VALUES (?,?,?,?,?,?,?,?)""",
        ("GENERIC", "speculative", "legacy", signal_id, "WATCHING", "{}",
         "2026-01-01T00:00:00+00:00", "2027-01-01T00:00:00+00:00"),
    )
    conn.commit()
    assert armed_watch.revalidate_activation_contract(conn) == 1
    row = conn.execute("SELECT status,conditions_json FROM armed_watch").fetchone()
    assert row["status"] == "READY_FOR_RECALCULATION"
    assert "recalculation_contract" in row["conditions_json"]
    conn.close()


def test_legacy_pending_signal_cannot_be_backfilled_into_a_live_watch():
    from services import armed_watch

    conn = _conn()
    cfg = Config(load_env=False)
    signal = trade_signals.TradeSignal(
        ticker="GENERIC", mode="speculative", action="armed_watch", amount_usd=10.0,
        score=80.0, confidence=80.0, horizon="2-7 days", thesis=["x"], risks=[],
        entry_price=10.0, stop_price=9.0, target_prices=[11.0],
    )
    legacy = signal.as_dict()
    legacy["source_payload_json"] = "{}"
    signal_id = db.save_trade_signal(conn, legacy)
    assert armed_watch.backfill_pending_signals(cfg, conn) == 0
    assert db.armed_watches(conn, status="WATCHING") == []
    assert conn.execute("SELECT status FROM trade_signals WHERE id=?", (signal_id,)).fetchone()[0] == "expired"
    conn.close()


def test_precontract_pending_capital_signal_is_closed_but_history_is_preserved():
    conn = _conn()
    signal = trade_signals.TradeSignal(
        ticker="GENERIC", mode="opportunity", action="armed_watch", amount_usd=10.0,
        score=80.0, confidence=80.0, horizon="3-12 months", thesis=["x"], risks=[],
    )
    legacy = signal.as_dict()
    legacy["source_payload_json"] = "{}"
    signal_id = db.save_trade_signal(conn, legacy)
    assert db.expire_precontract_pending_capital_signals(conn) == 1
    row = conn.execute("SELECT status,source_payload_json FROM trade_signals WHERE id=?", (signal_id,)).fetchone()
    assert row["status"] == "expired"
    assert row["source_payload_json"] == "{}"
    conn.close()
