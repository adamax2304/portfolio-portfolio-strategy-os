"""CLI validation (app/main.py): positive-number guards, not-found handling,
and the cleanup-alerts maintenance command. Uses `monkeypatch.setenv` to point
PORTFOLIO_DB_PATH at an isolated tmp_path DB — Config() still reads the real
.env for secrets (matching real CLI behavior), but python-dotenv's default
override=False means our pre-set PORTFOLIO_DB_PATH always wins, so these
tests never touch the real portfolio.db."""
from app import main as cli
from services import db


def _isolated_db(tmp_path, monkeypatch) -> str:
    db_path = str(tmp_path / "t.db")
    conn = db.connect(db_path)
    db.init_db(conn)
    conn.close()
    monkeypatch.setenv("PORTFOLIO_DB_PATH", db_path)
    return db_path


def test_cli_cash_rejects_zero_and_negative_amount(tmp_path, monkeypatch, capsys):
    db_path = _isolated_db(tmp_path, monkeypatch)

    rc = cli.main(["cash", "deposit", "0"])
    assert rc == 1
    assert "must be > 0" in capsys.readouterr().out

    rc = cli.main(["cash", "withdraw", "-50"])
    assert rc == 1
    assert "must be > 0" in capsys.readouterr().out

    conn = db.connect(db_path)
    assert db.cash_balance(conn) == 0.0
    conn.close()


def test_cli_cash_does_not_mutate_retired_ledger_for_active_ig_qs(tmp_path, monkeypatch, capsys):
    db_path = _isolated_db(tmp_path, monkeypatch)

    rc = cli.main(["cash", "deposit", "100", "--note", "paycheck"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "UNKNOWN" in out
    assert "disabled" in out

    conn = db.connect(db_path)
    assert db.cash_balance(conn) == 0.0
    conn.close()


def test_cli_outcome_not_found(tmp_path, monkeypatch, capsys):
    _isolated_db(tmp_path, monkeypatch)
    rc = cli.main(["outcome", "999999", "followed"])
    assert rc == 0                          # CLI exit code stays 0 — not a usage error
    assert "not found" in capsys.readouterr().out


def test_cli_outcome_updates_existing_alert(tmp_path, monkeypatch, capsys):
    db_path = _isolated_db(tmp_path, monkeypatch)
    conn = db.connect(db_path)
    alert_id = db.add_alert(conn, mode="CORE", ticker="XLV", sector="healthcare_medtech_pharma",
                            alert_type="starter_buy", message="x")
    conn.close()

    cli.main(["outcome", str(alert_id), "result_win"])
    out = capsys.readouterr().out
    assert f"Alert #{alert_id} -> result_win" in out

    conn = db.connect(db_path)
    row = db.recent_alerts(conn, limit=1)[0]
    conn.close()
    assert row["outcome"] == "result_win"


def test_cli_cleanup_alerts_is_idempotent(tmp_path, monkeypatch, capsys):
    db_path = _isolated_db(tmp_path, monkeypatch)
    conn = db.connect(db_path)
    for i in range(3):
        conn.execute(
            "INSERT INTO alerts (mode, ticker, sector, alert_type, message, outcome, created_at) "
            "VALUES ('CORE','SMH','ai_semiconductors','starter_buy', ?, 'pending', ?)",
            (f"run {i}", f"2026-07-08T{10+i:02d}:00:00"),
        )
    conn.commit()
    conn.close()

    cli.main(["cleanup-alerts"])
    assert "Resolved 2 duplicate" in capsys.readouterr().out

    cli.main(["cleanup-alerts"])
    out2 = capsys.readouterr().out
    assert "Resolved 0 duplicate" in out2
    assert "Nothing to clean up" in out2


def test_cli_signal_now_prints_candidates(tmp_path, monkeypatch, capsys):
    _isolated_db(tmp_path, monkeypatch)
    from services import routine, trade_signals as ts_mod

    sig = ts_mod.TradeSignal(ticker="SMH", mode="core", amount_usd=40, score=78,
                             confidence=78, horizon="3-5y", thesis=["x"], risks=["y"])

    def _fake(cfg, conn, provider, send=True):
        return {"run_id": 1, "job_name": "signal_now", "candidates": [sig], "sent": [sig],
               "ai_used": False, "results": []}
    monkeypatch.setattr(routine, "signal_now", _fake)

    rc = cli.main(["signal-now"])
    out = capsys.readouterr().out
    assert rc is None or rc == 0
    assert "SMH" in out and "core" in out and "1 sent" in out


def test_cli_routine_pre_market_dispatches_correctly(tmp_path, monkeypatch, capsys):
    _isolated_db(tmp_path, monkeypatch)
    from services import routine

    calls = []

    def _fake_pm(cfg, conn, provider, send=True):
        calls.append(("pre_market", send))
        return {"run_id": 1, "job_name": "pre_market", "candidates": [], "sent": [],
               "ai_used": False, "results": []}
    monkeypatch.setattr(routine, "pre_market", _fake_pm)

    cli.main(["routine", "pre-market", "--no-send"])
    assert calls == [("pre_market", False)]
    assert "pre_market" in capsys.readouterr().out


def test_cli_routine_status_shows_runs(tmp_path, monkeypatch, capsys):
    db_path = _isolated_db(tmp_path, monkeypatch)
    conn = db.connect(db_path)
    run_id = db.start_routine_run(conn, "mid_session")
    db.finish_routine_run(conn, run_id, status="ok", candidates_count=1,
                          signals_generated_count=1, signals_sent_count=0, ai_used=False)
    conn.close()

    cli.main(["routine-status"])
    out = capsys.readouterr().out
    assert "mid_session" in out and "ok" in out
