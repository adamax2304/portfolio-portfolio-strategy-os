"""Manual-consult Replay Engine (Batch 23) — 1h/6h/24h/7d checkpoints for
spec_consult_log rows. Mirrors tests/test_trade_replay.py's shape; the only
new math here is the R-multiple, everything else reuses
trade_replay.due_offsets()/compute_snapshot() directly."""
from datetime import datetime, timedelta

from app.config import Config
from services import db, spec_consult_replay


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _cfg():
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy["mode_lifecycle"]["swing"]["status"] = "ACTIVE"
    return cfg


def _consult_row(conn, *, ticker="AAPL", price=10.0, stop_price=9.0,
                 target_prices=(11.0, 12.0), hours_ago=2.0) -> int:
    consult_id = db.save_spec_consult_snapshot(conn, {
        "ticker": ticker, "mode": "full", "ok": True, "price": price,
        "stop_price": stop_price, "target_prices": list(target_prices),
        "deterministic_decision": "APPROVE", "modules_run": [], "modules_skipped": [],
        "modules_failed": [], "manual_llm_api_calls": 0, "latency_ms": 100.0,
    })
    backdated = (datetime.now() - timedelta(hours=hours_ago)).isoformat(timespec="seconds")
    conn.execute("UPDATE spec_consult_log SET created_at=? WHERE id=?", (backdated, consult_id))
    conn.commit()
    return consult_id


class _FakeProvider:
    def __init__(self, prices: dict[str, float]):
        self.prices = prices

    def get_quotes(self, tickers, use_cache=True):
        return {t.upper(): {"price": self.prices[t.upper()]}
               for t in tickers if t.upper() in self.prices}


# --- R-multiple --------------------------------------------------------------
def test_r_multiple_none_without_a_stop():
    assert spec_consult_replay._r_multiple(10.0, None, 11.0) is None


def test_r_multiple_none_when_stop_not_below_entry():
    assert spec_consult_replay._r_multiple(10.0, 10.0, 11.0) is None


def test_r_multiple_one_full_r_when_price_moves_by_the_risk_amount():
    # risk = 10 - 9 = 1.0; price at 11.0 -> (11-10)/1.0 = +1.0R
    assert spec_consult_replay._r_multiple(10.0, 9.0, 11.0) == 1.0


def test_r_multiple_negative_when_price_below_entry():
    assert spec_consult_replay._r_multiple(10.0, 9.0, 9.5) == -0.5


# --- run_spec_consult_replay_check() end-to-end -------------------------------
def test_run_replay_check_writes_a_1h_snapshot_for_a_due_consult():
    conn = _conn()
    cfg = _cfg()
    consult_id = _consult_row(conn, hours_ago=2.0)
    provider = _FakeProvider({"AAPL": 10.5})
    result = spec_consult_replay.run_spec_consult_replay_check(cfg, conn, provider)
    assert result["status"] == "ok"
    assert len(result["snapshots"]) == 1
    snap = result["snapshots"][0]
    assert snap["offset"] == "1h"
    assert snap["price"] == 10.5
    assert snap["price_change_pct"] == 5.0
    assert snap["r_multiple"] == 0.5   # risk 1.0 (10.0-9.0), moved +0.5 (10.0->10.5)
    rows = db.replay_snapshots_for_consult(conn, consult_id)
    assert len(rows) == 1
    assert rows[0]["offset_label"] == "1h"
    conn.close()


def test_run_replay_check_6h_offset_distinct_from_trade_replays_1h_24h_7d_set():
    conn = _conn()
    cfg = _cfg()
    _consult_row(conn, hours_ago=6.5)
    provider = _FakeProvider({"AAPL": 10.2})
    result = spec_consult_replay.run_spec_consult_replay_check(cfg, conn, provider)
    offsets = {s["offset"] for s in result["snapshots"]}
    assert offsets == {"1h", "6h"}   # both due at 6.5h


def test_run_replay_check_no_candidates_when_call_failed(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    db.save_spec_consult_snapshot(conn, {
        "ticker": "ZZZ", "mode": "full", "ok": False, "error": "unavailable",
        "modules_run": [], "modules_skipped": [], "modules_failed": [],
        "manual_llm_api_calls": 0, "latency_ms": 10.0,
    })
    result = spec_consult_replay.run_spec_consult_replay_check(cfg, conn, _FakeProvider({}))
    assert result["status"] == "no_candidates"
    conn.close()


def test_run_replay_check_is_idempotent_across_repeated_runs():
    conn = _conn()
    cfg = _cfg()
    consult_id = _consult_row(conn, hours_ago=2.0)
    provider = _FakeProvider({"AAPL": 10.5})
    spec_consult_replay.run_spec_consult_replay_check(cfg, conn, provider)
    result2 = spec_consult_replay.run_spec_consult_replay_check(cfg, conn, provider)
    assert result2["status"] == "none_due"
    assert len(db.replay_snapshots_for_consult(conn, consult_id)) == 1
    conn.close()


def test_run_replay_check_records_no_price_status_when_quote_missing():
    conn = _conn()
    cfg = _cfg()
    consult_id = _consult_row(conn, hours_ago=2.0)
    result = spec_consult_replay.run_spec_consult_replay_check(cfg, conn, _FakeProvider({}))
    assert result["status"] == "ok"
    rows = db.replay_snapshots_for_consult(conn, consult_id)
    assert rows[0]["status"] == "no_price"


def test_render_summary_no_snapshots_yet():
    conn = _conn()
    consult_id = _consult_row(conn, hours_ago=0.1)
    text = spec_consult_replay.render_summary(consult_id, "AAPL", conn)
    assert "No replay snapshots yet" in text


def test_render_summary_includes_r_multiple():
    conn = _conn()
    cfg = _cfg()
    consult_id = _consult_row(conn, hours_ago=2.0)
    spec_consult_replay.run_spec_consult_replay_check(cfg, conn, _FakeProvider({"AAPL": 10.5}))
    text = spec_consult_replay.render_summary(consult_id, "AAPL", conn)
    assert "R=" in text
