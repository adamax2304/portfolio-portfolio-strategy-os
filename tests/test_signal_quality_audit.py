from datetime import datetime, timedelta, timezone
import json

import pandas as pd
import pytest

from app.config import Config
from services import db, signal_quality_audit, trade_signals


UTC = timezone.utc


def _bars(rows):
    index = pd.DatetimeIndex([row.pop("timestamp") for row in rows])
    return pd.DataFrame(rows, index=index)


def test_ohlc_audit_records_unambiguous_stop_touch():
    reference = datetime(2026, 9, 10, 14, 0, tzinfo=UTC)
    bars = _bars([
        {"timestamp": reference + timedelta(minutes=15), "high": 101.0, "low": 94.8, "close": 95.2},
    ])
    result = signal_quality_audit.evaluate_ohlc_path(
        entry_price=100.0, stop_price=95.0, target_prices=[105.0], direction="long",
        bars=bars, reference_at=reference,
    )
    assert result["classification"] == "STOP_HIT"
    assert result["metrics"]["mfe_pct"] == 1.0
    assert result["metrics"]["mae_pct"] == -5.2


def test_ohlc_audit_refuses_to_invent_order_inside_one_bar():
    reference = datetime(2026, 9, 10, 14, 0, tzinfo=UTC)
    bars = _bars([
        {"timestamp": reference + timedelta(minutes=15), "high": 106.0, "low": 94.0, "close": 100.0},
    ])
    result = signal_quality_audit.evaluate_ohlc_path(
        entry_price=100.0, stop_price=95.0, target_prices=[105.0], direction="long",
        bars=bars, reference_at=reference,
    )
    assert result["classification"] == "AMBIGUOUS_SAME_BAR"
    assert result["measurement_quality"] == "AMBIGUOUS_OHLC_BAR"


def test_opportunity_markout_is_descriptive_and_never_a_trade_outcome():
    reference = datetime(2026, 9, 1, 14, 0, tzinfo=UTC)
    bars = _bars([
        {"timestamp": reference + timedelta(days=1), "high": 104.0, "low": 98.0, "close": 102.0},
        {"timestamp": reference + timedelta(days=6), "high": 108.0, "low": 100.0, "close": 106.0},
    ])

    result = signal_quality_audit.evaluate_opportunity_markout(
        reference_price=100.0, bars=bars, reference_at=reference,
    )

    assert result["classification"] == "OPPORTUNITY_MARKOUT_5D"
    assert result["measurement_quality"] == "HISTORICAL_DAILY_OHLC_NOT_A_TRADE"
    assert result["metrics"]["last_markout_pct"] == 6.0
    assert result["metrics"]["max_drawdown_pct"] == -2.0


def test_quality_audit_persists_historical_result_without_manual_outcome(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    reference = datetime(2026, 9, 10, 14, 0, tzinfo=UTC)
    sig = trade_signals.TradeSignal(
        ticker="TEST", mode="speculative", action="buy", amount_usd=10.0,
        score=80.0, confidence=80.0, horizon="1-7 days", thesis=["x"], risks=[],
        entry_price=100.0, stop_price=95.0, target_prices=[105.0, 108.0],
    )
    signal_id = db.save_trade_signal(conn, {**sig.as_dict(), "sent_to_telegram": 1})
    conn.execute("UPDATE trade_signals SET created_at_utc=? WHERE id=?", (reference.isoformat(), signal_id))
    conn.commit()
    monkeypatch.setattr(signal_quality_audit, "_download_history", lambda *args, **kwargs: _bars([
        {"timestamp": reference + timedelta(minutes=15), "high": 101.0, "low": 94.5, "close": 95.0},
    ]))

    report = signal_quality_audit.run(conn, days=14, now=reference + timedelta(days=2))

    assert report["by_classification"] == {"STOP_HIT": 1}
    saved = conn.execute("SELECT classification FROM signal_quality_audits WHERE signal_id=?", (signal_id,)).fetchone()
    model = db.trade_signal_model_outcome(conn, signal_id)
    manual = conn.execute("SELECT * FROM trade_signal_outcomes WHERE signal_id=?", (signal_id,)).fetchone()
    assert saved["classification"] == "STOP_HIT"
    assert model["outcome"] == "result_loss"
    assert manual is None
    conn.close()


def test_opportunity_audit_persists_markout_without_creating_manual_outcome(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    reference = datetime(2026, 9, 10, 14, 0, tzinfo=UTC)
    signal = trade_signals.TradeSignal(
        ticker="OPP", mode="opportunity", action="research_now", amount_usd=0.0,
        score=55.0, confidence=65.0, horizon="1-24 months", thesis=["x"], risks=[],
        entry_price=100.0,
    )
    signal_id = db.save_trade_signal(conn, {**signal.as_dict(), "sent_to_telegram": 1})
    conn.execute("UPDATE trade_signals SET created_at_utc=? WHERE id=?", (reference.isoformat(), signal_id))
    conn.commit()
    monkeypatch.setattr(signal_quality_audit, "_download_history", lambda *args, **kwargs: _bars([
        {"timestamp": reference + timedelta(days=6), "high": 105.0, "low": 99.0, "close": 103.0},
    ]))

    report = signal_quality_audit.run(conn, days=14, now=reference + timedelta(days=7))

    assert report["opportunity_candidates_checked"] == 1
    record = report["opportunity_records"][0]
    assert record["classification"] == "OPPORTUNITY_MARKOUT_EARLY"
    saved = conn.execute("SELECT mode, classification FROM signal_quality_audits WHERE signal_id=?", (signal_id,)).fetchone()
    assert saved["mode"] == "OPPORTUNITY"
    assert saved["classification"] == "OPPORTUNITY_MARKOUT_EARLY"
    assert conn.execute("SELECT * FROM trade_signal_outcomes WHERE signal_id=?", (signal_id,)).fetchone() is None
    conn.close()


def test_triggered_watch_audit_uses_underlying_proxy_without_creating_a_trade(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    reference = datetime(2026, 9, 10, 14, 0, tzinfo=UTC)
    conditions = {
        "origin": "manual_swing_research",
        "activation_plan": {
            "entry": 100.0, "stop": 95.0, "targets": [105.0],
            "direction": "long", "source": "reclaim_structure",
        },
    }
    cursor = conn.execute(
        """INSERT INTO armed_watch
           (ticker, mode, setup_type, created_at, expires_at, status,
            conditions_json, triggered_at)
           VALUES (?, 'speculative', 'swing', ?, ?, 'TRIGGERED', ?, ?)""",
        (
            "TESTSTOCK_USDT", reference.isoformat(),
            (reference + timedelta(days=10)).isoformat(), json.dumps(conditions),
            reference.isoformat(),
        ),
    )
    conn.commit()
    monkeypatch.setattr(signal_quality_audit, "_download_history", lambda *args, **kwargs: _bars([
        {"timestamp": reference + timedelta(minutes=15), "high": 101.0, "low": 94.5, "close": 95.0},
    ]))

    report = signal_quality_audit.run(conn, days=14, now=reference + timedelta(days=2))

    assert report["triggered_watches_checked"] == 1
    record = report["watch_records"][0]
    assert record["watch_id"] == cursor.lastrowid
    assert record["classification"] == "STOP_HIT"
    assert record["measurement_quality"] == "UNDERLYING_PROXY_HISTORICAL_15M_OHLC"
    saved = conn.execute(
        "SELECT classification FROM armed_watch_quality_audits WHERE watch_id=?",
        (cursor.lastrowid,),
    ).fetchone()
    assert saved["classification"] == "STOP_HIT"
    assert conn.execute("SELECT COUNT(*) AS n FROM trade_signal_outcomes").fetchone()["n"] == 0
    conn.close()


def test_audit_window_normalizes_offset_timestamps_instead_of_lexical_comparison():
    conn = db.connect(":memory:")
    db.init_db(conn)
    signal = trade_signals.TradeSignal(
        ticker="OFFSET", mode="speculative", action="buy", amount_usd=10.0,
        score=80.0, confidence=80.0, horizon="1-7 days", thesis=["x"], risks=[],
        entry_price=100.0, stop_price=95.0, target_prices=[105.0],
    )
    signal_id = db.save_trade_signal(conn, {**signal.as_dict(), "sent_to_telegram": 1})
    # 15:54 EDT is 19:54 UTC: it belongs in a window beginning at 19:06 UTC.
    conn.execute(
        "UPDATE trade_signals SET created_at_utc=? WHERE id=?",
        ("2026-09-01T15:54:55-04:00", signal_id),
    )
    conn.commit()

    rows = signal_quality_audit._direct_rows(
        conn, datetime(2026, 9, 1, 19, 6, tzinfo=UTC),
    )

    assert [row["id"] for row in rows] == [signal_id]
    conn.close()


def test_armed_watch_trigger_requires_offset_and_persists_canonical_utc():
    conn = db.connect(":memory:")
    db.init_db(conn)
    watch_id, _ = db.upsert_armed_watch(conn, {
        "ticker": "TEST", "mode": "speculative", "setup_type": "test",
        "created_at": "2026-09-10T09:00:00-04:00",
        "expires_at": "2026-09-20T09:00:00-04:00", "conditions": {},
        "targets": [105.0],
    })
    plan = {"entry": 100.0, "stop": 95.0, "targets": [105.0], "direction": "long"}
    with pytest.raises(ValueError, match="UTC offset"):
        db.trigger_armed_watch_with_plan(
            conn, watch_id, checked_at="2026-09-10T14:00:00", reason="test",
            plan=plan, conditions={},
        )

    db.trigger_armed_watch_with_plan(
        conn, watch_id, checked_at="2026-09-10T14:00:00-04:00", reason="test",
        plan=plan, conditions={},
    )
    row = db.armed_watch_by_id(conn, watch_id)
    assert row["triggered_at"] == "2026-09-10T18:00:00+00:00"
    conn.close()


def test_legacy_trigger_without_timezone_is_not_given_a_fake_historical_outcome(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    reference = datetime(2026, 9, 10, 14, 0, tzinfo=UTC)
    cursor = conn.execute(
        """INSERT INTO armed_watch
           (ticker, mode, setup_type, created_at, expires_at, status,
            conditions_json, triggered_at)
           VALUES (?, 'speculative', 'swing', ?, ?, 'TRIGGERED', ?, ?)""",
        (
            "TESTSTOCK_USDT", reference.isoformat(),
            (reference + timedelta(days=10)).isoformat(),
            json.dumps({"activation_plan": {"entry": 100.0, "stop": 95.0, "targets": [105.0]}}),
            "2026-09-10T14:00:00",
        ),
    )
    conn.commit()
    monkeypatch.setattr(
        signal_quality_audit, "_download_history",
        lambda *args, **kwargs: pytest.fail("ambiguous timestamp must not fetch history"),
    )

    report = signal_quality_audit.run(conn, days=14, now=reference + timedelta(days=2))

    record = report["watch_records"][0]
    assert record["watch_id"] == cursor.lastrowid
    assert record["classification"] == "TRIGGER_TIMESTAMP_UNCERTAIN"
    assert record["measurement_quality"] == "UNVERIFIABLE_HISTORICAL_TIMESTAMP"
    conn.close()


def test_path_metrics_stop_at_terminal_bar_and_do_not_look_ahead():
    reference = datetime(2026, 9, 10, 14, 0, tzinfo=UTC)
    bars = _bars([
        {"timestamp": reference + timedelta(minutes=15), "high": 101.0, "low": 94.8, "close": 95.0},
        {"timestamp": reference + timedelta(minutes=30), "high": 130.0, "low": 94.0, "close": 125.0},
    ])

    result = signal_quality_audit.evaluate_ohlc_path(
        entry_price=100.0, stop_price=95.0, target_prices=[120.0], direction="long",
        bars=bars, reference_at=reference,
    )

    assert result["classification"] == "STOP_HIT"
    assert result["metrics"]["bars_checked"] == 1
    assert result["metrics"]["mfe_pct"] == 1.0


def test_same_session_signal_expires_before_next_day_stop():
    reference = datetime(2026, 9, 10, 14, 0, tzinfo=UTC)
    expiry = datetime(2026, 9, 10, 20, 0, tzinfo=UTC)
    bars = _bars([
        {"timestamp": reference + timedelta(hours=1), "high": 102.0, "low": 99.0, "close": 101.0},
        {"timestamp": reference + timedelta(days=1), "high": 101.0, "low": 94.0, "close": 95.0},
    ])

    result = signal_quality_audit.evaluate_ohlc_path(
        entry_price=100.0, stop_price=95.0, target_prices=[105.0], direction="long",
        bars=bars, reference_at=reference, expires_at=expiry,
        observation_end=reference + timedelta(days=2),
        expiry_classification="SESSION_EXPIRED",
    )

    assert result["classification"] == "SESSION_EXPIRED"
    assert result["metrics"]["bars_checked"] == 1


def test_mexc_underlying_plan_normalizes_all_execution_levels():
    plan, evidence = signal_quality_audit._underlying_plan({
        "entry": 200.0,
        "entries": [("preferred", 200.0), ("confirmation", 204.0)],
        "stop": 190.0,
        "targets": [220.0, 230.0],
        "execution_scale": 2.0,
        "analysis_ticker": "TEST",
    }, "MEXC:TESTSTOCK_USDT")

    assert evidence["status"] == "NORMALIZED"
    assert plan["entry"] == 100.0
    assert plan["entries"] == [("preferred", 100.0), ("confirmation", 102.0)]
    assert plan["stop"] == 95.0
    assert plan["targets"] == [110.0, 115.0]
