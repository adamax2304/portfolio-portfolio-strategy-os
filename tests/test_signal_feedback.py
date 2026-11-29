from app.config import Config
from services import db, signal_feedback


def _setup():
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    cfg.strategy["signal_calibration"]["min_decided_per_mode"] = 3
    return cfg, conn


def _signal(conn, ticker, mode="speculative", score=55):
    signal_id = db.save_trade_signal(conn, {
        "ticker": ticker, "mode": mode, "action": "buy", "amount_usd": 10,
        "score": score, "confidence": score, "horizon": "test", "thesis": "x",
        "risks": "y", "tradingview_url": "https://example.test",
        "source_payload_json": None, "sent_to_telegram": 1,
        "fingerprint": f"{ticker}|{mode}|buy",
    })
    db.mark_trade_signal_sent(conn, signal_id)
    return signal_id


def test_signal_outcome_upsert_is_durable_and_validated():
    _, conn = _setup()
    signal_id = _signal(conn, "IONQ")
    assert db.set_trade_signal_outcome(conn, signal_id, "result_loss", "stopped")
    assert db.set_trade_signal_outcome(conn, signal_id, "result_win", "recovered")
    row = conn.execute(
        "SELECT outcome, note FROM trade_signal_outcomes WHERE signal_id=?", (signal_id,)
    ).fetchone()
    assert dict(row) == {"outcome": "result_win", "note": "recovered"}


def test_low_wr_proposes_tighter_spec_threshold_but_never_applies_it():
    cfg, conn = _setup()
    cfg.strategy["signal_calibration"]["min_decided_per_mode"] = 30
    for index in range(30):
        ticker = f"TEST{index:02d}"
        outcome = "result_win" if index < 10 else "result_loss"
        db.set_trade_signal_outcome(conn, _signal(conn, ticker), outcome)
    before = cfg.trade_signals_cfg["min_score_speculative"]
    report = signal_feedback.build_threshold_review(cfg, conn)
    assert report["stats"]["speculative"]["win_rate_pct"] == 33.3
    assert report["suggestions"][0]["current_value"] == before
    assert report["suggestions"][0]["suggested_value"] == before + 5
    assert report["auto_applied"] is False
    assert cfg.trade_signals_cfg["min_score_speculative"] == before


def test_small_sample_collects_without_tightening():
    cfg, conn = _setup()
    for index in range(29):
        db.set_trade_signal_outcome(
            conn, _signal(conn, f"SMALL{index:02d}"), "result_loss"
        )
    report = signal_feedback.build_threshold_review(cfg, conn)
    assert report["suggestions"] == []
    assert report["stats"]["speculative"]["decided"] == 29
    assert report["stats"]["speculative"]["sample_required"] == 30


def test_delivered_feedback_excludes_unsent_candidates_and_keeps_ungraded_visible():
    _, conn = _setup()
    delivered = _signal(conn, "IONQ")
    unsent = db.save_trade_signal(conn, {
        "ticker": "RGTI", "mode": "speculative", "action": "buy", "amount_usd": 10,
        "score": 70, "confidence": 70, "horizon": "test", "thesis": "x", "risks": "y",
        "tradingview_url": "https://example.test", "fingerprint": "unsent",
    })
    rows = db.delivered_trade_signal_feedback_since(conn, "2000-01-01T00:00:00")
    assert [row["id"] for row in rows] == [delivered]
    assert rows[0]["outcome"] is None
    assert unsent != delivered


# --- Human Feedback Loop (v3.0) — structured skip reasons --------------------
def test_set_trade_signal_outcome_accepts_valid_reason_code():
    _, conn = _setup()
    signal_id = _signal(conn, "IONQ")
    assert db.set_trade_signal_outcome(conn, signal_id, "ignored", "too extended after the move",
                                       "too_extended")
    row = conn.execute(
        "SELECT outcome, note, reason_code FROM trade_signal_outcomes WHERE signal_id=?",
        (signal_id,)).fetchone()
    assert row["outcome"] == "ignored"
    assert row["reason_code"] == "too_extended"
    assert row["note"] == "too extended after the move"


def test_set_trade_signal_outcome_rejects_unknown_reason_code():
    _, conn = _setup()
    signal_id = _signal(conn, "IONQ")
    try:
        db.set_trade_signal_outcome(conn, signal_id, "ignored", None, "not_a_real_reason")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_set_trade_signal_outcome_reason_code_optional():
    """The whole feature is a nudge, never a requirement — matches this
    project's advisory-only philosophy everywhere else."""
    _, conn = _setup()
    signal_id = _signal(conn, "IONQ")
    assert db.set_trade_signal_outcome(conn, signal_id, "ignored", "just didn't like it")
    row = conn.execute(
        "SELECT reason_code FROM trade_signal_outcomes WHERE signal_id=?", (signal_id,)).fetchone()
    assert row["reason_code"] is None


def test_common_skip_reasons_empty_with_no_data():
    _, conn = _setup()
    assert db.common_skip_reasons(conn) == []


def test_common_skip_reasons_counts_by_reason_code():
    _, conn = _setup()
    for ticker, reason in [("IONQ", "too_extended"), ("RGTI", "too_extended"),
                           ("QBTS", "bad_timing")]:
        db.set_trade_signal_outcome(conn, _signal(conn, ticker), "ignored", None, reason)
    rows = db.common_skip_reasons(conn)
    counts = {r["reason_code"]: r["count"] for r in rows}
    assert counts["too_extended"] == 2
    assert counts["bad_timing"] == 1


def test_common_skip_reasons_ignores_outcomes_other_than_ignored():
    """A result_loss with a (meaningless there) reason_code must not
    pollute the skip-reason aggregation — only real 'ignored' skips count."""
    _, conn = _setup()
    signal_id = _signal(conn, "IONQ")
    conn.execute(
        "INSERT INTO trade_signal_outcomes (signal_id, outcome, reason_code, recorded_at) "
        "VALUES (?,?,?,datetime('now'))", (signal_id, "result_loss", "too_extended"))
    assert db.common_skip_reasons(conn) == []
