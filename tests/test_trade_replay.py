"""Trade Replay Engine (v3.0): fixed-offset price checkpoints
for delivered signals. Pure-function tests for due_offsets/compute_snapshot,
plus end-to-end through the real run_replay_check() against a real (backdated)
trade_signals row and a fake price provider — no network."""
from datetime import datetime, timedelta, timezone

from app.config import Config
from services import db, trade_replay
from services.trade_signals import TradeSignal


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _cfg():
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy["mode_lifecycle"]["swing"]["status"] = "ACTIVE"
    return cfg


def test_file_database_schema_version_creates_model_outcome_ledger(tmp_path):
    path = tmp_path / "portfolio.sqlite"
    conn = db.connect(path)
    db.init_db(conn)

    table = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        ("trade_signal_model_outcomes",),
    ).fetchone()
    version = conn.execute("PRAGMA user_version").fetchone()[0]

    assert table["name"] == "trade_signal_model_outcomes"
    assert version == db.SCHEMA_VERSION
    conn.close()


# --- due_offsets ----------------------------------------------------------
def test_due_offsets_nothing_due_immediately_after_creation():
    now = datetime(2026, 1, 1, 12, 0, 0)
    created = now.isoformat(timespec="seconds")
    assert trade_replay.due_offsets(created, set(), now=now) == []


def test_due_offsets_only_1h_due_after_90_minutes():
    now = datetime(2026, 1, 1, 12, 0, 0)
    created = (now - timedelta(minutes=90)).isoformat(timespec="seconds")
    assert trade_replay.due_offsets(created, set(), now=now) == ["15m", "1h"]


def test_due_offsets_all_three_due_after_8_days():
    now = datetime(2026, 1, 9, 12, 0, 0)
    created = (now - timedelta(days=8)).isoformat(timespec="seconds")
    assert trade_replay.due_offsets(created, set(), now=now) == ["15m", "1h", "4h", "24h", "2d", "5d", "7d"]


def test_due_offsets_excludes_already_taken():
    now = datetime(2026, 1, 9, 12, 0, 0)
    created = (now - timedelta(days=8)).isoformat(timespec="seconds")
    assert trade_replay.due_offsets(created, {"15m", "1h", "4h", "24h", "2d", "5d"}, now=now) == ["7d"]


def test_due_offsets_invalid_timestamp_returns_empty_not_a_crash():
    assert trade_replay.due_offsets("not-a-date", set()) == []


def test_eod_is_not_due_for_a_signal_created_after_that_session_closed():
    created = datetime(2026, 8, 6, 18, 0, tzinfo=trade_replay.NY_TZ)
    now = datetime(2026, 8, 6, 20, 0, tzinfo=trade_replay.NY_TZ)
    assert trade_replay._eod_due(created.isoformat(), set(), now) is False


def test_eod_is_due_after_close_for_a_signal_created_before_close():
    created = datetime(2026, 8, 6, 15, 0, tzinfo=trade_replay.NY_TZ)
    now = datetime(2026, 8, 6, 16, 10, tzinfo=trade_replay.NY_TZ)
    assert trade_replay._eod_due(created.isoformat(), set(), now) is True


# --- compute_snapshot -------------------------------------------------------
def test_compute_snapshot_first_checkpoint_sets_mfe_mae_to_change_pct():
    result = trade_replay.compute_snapshot(
        entry_price=10.0, stop_price=9.0, target_prices=[11.0, 12.0],
        current_price=10.5, prior_mfe_pct=None, prior_mae_pct=None)
    assert result["price_change_pct"] == 5.0
    assert result["mfe_pct"] == 5.0
    assert result["mae_pct"] == 5.0
    assert result["stop_hit"] is False
    assert result["tp1_hit"] is False


def test_compute_snapshot_updates_mfe_when_new_high():
    result = trade_replay.compute_snapshot(
        entry_price=10.0, stop_price=9.0, target_prices=[11.0],
        current_price=10.8, prior_mfe_pct=5.0, prior_mae_pct=-2.0)
    assert result["mfe_pct"] == 8.0    # new high beats prior 5.0
    assert result["mae_pct"] == -2.0   # prior low still worse than this checkpoint


def test_compute_snapshot_updates_mae_when_new_low():
    result = trade_replay.compute_snapshot(
        entry_price=10.0, stop_price=9.0, target_prices=[11.0],
        current_price=9.5, prior_mfe_pct=5.0, prior_mae_pct=-2.0)
    assert result["mfe_pct"] == 5.0    # prior high still better
    assert result["mae_pct"] == -5.0   # new low beats (worse than) prior -2.0


def test_compute_snapshot_stop_hit_at_or_below_stop_price():
    result = trade_replay.compute_snapshot(
        entry_price=10.0, stop_price=9.0, target_prices=[11.0],
        current_price=9.0, prior_mfe_pct=None, prior_mae_pct=None)
    assert result["stop_hit"] is True


def test_compute_snapshot_tp2_hit_implies_price_above_both_targets():
    result = trade_replay.compute_snapshot(
        entry_price=10.0, stop_price=9.0, target_prices=[11.0, 12.0],
        current_price=12.5, prior_mfe_pct=None, prior_mae_pct=None)
    assert result["tp1_hit"] is True
    assert result["tp2_hit"] is True


def test_compute_snapshot_no_stop_or_targets_never_crashes():
    result = trade_replay.compute_snapshot(
        entry_price=10.0, stop_price=None, target_prices=[],
        current_price=11.0, prior_mfe_pct=None, prior_mae_pct=None)
    assert result["stop_hit"] is False
    assert result["tp1_hit"] is False
    assert result["tp2_hit"] is False


def test_compute_snapshot_short_uses_directional_return_and_levels():
    result = trade_replay.compute_snapshot(
        entry_price=100.0, stop_price=105.0, target_prices=[94.0, 90.0],
        current_price=93.0, prior_mfe_pct=None, prior_mae_pct=None,
        direction="short",
    )
    assert result["price_change_pct"] == 7.0
    assert result["stop_hit"] is False
    assert result["tp1_hit"] is True
    assert result["tp2_hit"] is False


def test_compute_snapshot_short_stop_does_not_also_mark_target():
    result = trade_replay.compute_snapshot(
        entry_price=100.0, stop_price=105.0, target_prices=[94.0, 90.0],
        current_price=106.0, prior_mfe_pct=None, prior_mae_pct=None,
        direction="short",
    )
    assert result["price_change_pct"] == -6.0
    assert result["stop_hit"] is True
    assert result["tp1_hit"] is False


# --- run_replay_check() end-to-end -----------------------------------------
class _FakeProvider:
    def __init__(self, prices: dict[str, float]):
        self.prices = prices

    def get_quotes(self, tickers, use_cache=True):
        return {t.upper(): {"price": self.prices[t.upper()]}
               for t in tickers if t.upper() in self.prices}


def _delivered_signal(conn, *, ticker="ARWR", mode="speculative", entry_price=10.0,
                      stop_price=9.0, target_prices=(11.0, 12.0), hours_ago=2.0) -> int:
    sig = TradeSignal(
        ticker=ticker, mode=mode, amount_usd=10.0, score=80.0, confidence=80.0,
        horizon="1-6h", thesis=["x"], risks=["y"], entry_price=entry_price,
        stop_price=stop_price, target_prices=list(target_prices),
    )
    sig_id = db.save_trade_signal(conn, {**sig.as_dict(), "sent_to_telegram": 1})
    backdated = (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat(timespec="seconds")
    conn.execute("UPDATE trade_signals SET created_at=?, created_at_utc=? WHERE id=?", (backdated, backdated, sig_id))
    conn.commit()
    return sig_id


def test_run_replay_check_writes_all_due_intraday_snapshots_for_a_delivered_signal():
    conn = _conn()
    cfg = _cfg()
    sig_id = _delivered_signal(conn, hours_ago=2.0)
    provider = _FakeProvider({"ARWR": 10.5})
    result = trade_replay.run_replay_check(cfg, conn, provider)
    assert result["status"] == "ok"
    offsets = [snap["offset"] for snap in result["snapshots"]]
    assert offsets[:2] == ["15m", "1h"]
    snap = next(row for row in result["snapshots"] if row["offset"] == "1h")
    assert snap["offset"] == "1h"
    assert snap["price"] == 10.5
    assert snap["price_change_pct"] == 5.0
    rows = db.replay_snapshots_for_signal(conn, sig_id)
    assert [row["offset_label"] for row in rows][:2] == ["15m", "1h"]
    conn.close()


def test_run_replay_check_skips_signal_never_delivered():
    conn = _conn()
    cfg = _cfg()
    sig = TradeSignal(ticker="ARWR", mode="speculative", amount_usd=10.0, score=80.0,
                      confidence=80.0, horizon="1-6h", thesis=["x"], risks=["y"],
                      entry_price=10.0, stop_price=9.0, target_prices=[11.0])
    sig_id = db.save_trade_signal(conn, sig.as_dict())   # sent_to_telegram defaults to 0
    backdated = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(timespec="seconds")
    conn.execute("UPDATE trade_signals SET created_at=?, created_at_utc=? WHERE id=?", (backdated, backdated, sig_id))
    conn.commit()
    result = trade_replay.run_replay_check(cfg, conn, _FakeProvider({"ARWR": 10.5}))
    assert result["status"] == "no_candidates"
    assert db.replay_snapshots_for_signal(conn, sig_id) == []
    conn.close()


def test_run_replay_check_is_idempotent_across_repeated_runs():
    """Same offset must never be double-recorded, even if the job fires
    twice before the next offset comes due (misfire/overlap safety)."""
    conn = _conn()
    cfg = _cfg()
    sig_id = _delivered_signal(conn, hours_ago=2.0)
    provider = _FakeProvider({"ARWR": 10.5})
    first = trade_replay.run_replay_check(cfg, conn, provider)
    second = trade_replay.run_replay_check(cfg, conn, provider)
    assert second["status"] == "none_due"   # 1h already taken, 24h/7d not due yet
    assert len(db.replay_snapshots_for_signal(conn, sig_id)) == len(first["snapshots"])
    conn.close()


def test_run_replay_check_records_no_price_status_when_quote_missing():
    conn = _conn()
    cfg = _cfg()
    sig_id = _delivered_signal(conn, hours_ago=2.0)
    result = trade_replay.run_replay_check(cfg, conn, _FakeProvider({}))   # no ARWR quote
    assert result["status"] == "ok"
    rows = db.replay_snapshots_for_signal(conn, sig_id)
    assert [row["offset_label"] for row in rows][:2] == ["15m", "1h"]
    assert {row["status"] for row in rows} == {"no_price"}
    conn.close()


def test_run_replay_check_mfe_mae_carry_forward_across_offsets():
    """24h checkpoint's mfe/mae must build on the 1h checkpoint's, not
    reset — proves the running-best/worst logic threads through the DB
    across two separate job runs, not just within one compute_snapshot()
    call. entry=10.0: 1h spikes to 11.0 (+10%), 24h pulls back to 9.5 (-5%)
    — the 24h row's mfe must still show +10% (from the 1h high), and its
    mae must show -5% (its own new low)."""
    conn = _conn()
    cfg = _cfg()
    created = datetime(2026, 1, 1, 12, 0, 0)
    sig_id = _delivered_signal(conn, hours_ago=0.0)
    created_iso = created.replace(tzinfo=timezone.utc).isoformat(timespec="seconds")
    conn.execute("UPDATE trade_signals SET created_at=?, created_at_utc=? WHERE id=?",
                (created_iso, created_iso, sig_id))
    conn.commit()

    first = trade_replay.run_replay_check(
        cfg, conn, _FakeProvider({"ARWR": 11.0}), now=created + timedelta(hours=1, minutes=1))
    assert [s["offset"] for s in first["snapshots"]] == ["15m", "1h"]
    assert first["snapshots"][-1]["mfe_pct"] == 10.0

    second = trade_replay.run_replay_check(
        cfg, conn, _FakeProvider({"ARWR": 9.5}), now=created + timedelta(hours=24, minutes=1))
    assert [s["offset"] for s in second["snapshots"]] == ["4h", "eod", "24h"]
    snap = second["snapshots"][-1]
    assert snap["price_change_pct"] == -5.0
    assert snap["mfe_pct"] == 10.0    # still the 1h high, not reset
    assert snap["mae_pct"] == -5.0    # this checkpoint's own new low
    conn.close()


def test_observed_target_creates_model_outcome_without_overwriting_manual_feedback():
    conn = _conn()
    cfg = _cfg()
    sig_id = _delivered_signal(conn, hours_ago=2.0)
    db.set_trade_signal_outcome(conn, sig_id, "ignored", "manual skip", "bad_timing")

    trade_replay.run_replay_check(cfg, conn, _FakeProvider({"ARWR": 11.5}))

    model = db.trade_signal_model_outcome(conn, sig_id)
    manual = conn.execute(
        "SELECT outcome, note FROM trade_signal_outcomes WHERE signal_id=?", (sig_id,)
    ).fetchone()
    assert model["outcome"] == "result_win"
    assert model["measurement_quality"] == "OBSERVED_LEVEL_AT_CHECKPOINT"
    assert dict(manual) == {"outcome": "ignored", "note": "manual skip"}
    conn.close()


def test_momentum_lifecycle_expires_at_seven_day_checkpoint_without_level_breach():
    conn = _conn()
    cfg = _cfg()
    sig_id = _delivered_signal(conn, hours_ago=8 * 24)

    trade_replay.run_replay_check(cfg, conn, _FakeProvider({"ARWR": 10.2}))

    outcome = db.trade_signal_model_outcome(conn, sig_id)
    assert outcome["outcome"] == "expired"
    assert outcome["measurement_quality"] == "HORIZON_EXPIRED_CHECKPOINT_ONLY"
    conn.close()


def test_swing_lifecycle_does_not_expire_at_seven_days():
    conn = _conn()
    cfg = _cfg()
    sig_id = _delivered_signal(conn, hours_ago=8 * 24)
    conn.execute(
        "UPDATE trade_signals SET horizon=?, source_payload_json=? WHERE id=?",
        ("3-20 trading days", '{"ai_review":{"validation":{"spec_style":"SWING"}}}', sig_id),
    )
    conn.commit()

    trade_replay.run_replay_check(cfg, conn, _FakeProvider({"ARWR": 10.2}))

    assert db.trade_signal_model_outcome(conn, sig_id) is None
    conn.close()
