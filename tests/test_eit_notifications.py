from datetime import datetime, timezone

from services import db, eit_notifications


NOW = datetime(2026, 10, 9, 12, 0, tzinfo=timezone.utc)


class _Telegram:
    telegram_token = "test-token"
    allowed_chat_id = 123

    @staticmethod
    def is_telegram_ready():
        return True


def test_notification_cutover_transition_and_idempotent_delivery(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    conn.execute(
        "INSERT INTO eit_state_history(ticker,previous_state,new_state,reason,at) "
        "VALUES ('OLD','RESEARCH_QUEUE','VALIDATED_WATCH','old',?)", (NOW.isoformat(),)
    )
    conn.commit()
    eit_notifications.initialize_cursor(conn)
    assert eit_notifications.collect(conn) == 0
    conn.execute(
        "INSERT INTO eit_state_history(ticker,previous_state,new_state,reason,at) "
        "VALUES ('TEST','VALIDATED_WATCH','ARMED','daily base confirmed',?)",
        (NOW.isoformat(),)
    )
    conn.commit()
    assert eit_notifications.collect(conn) == 1
    assert eit_notifications.collect(conn) == 0
    sent = []
    monkeypatch.setattr(eit_notifications.digest, "send_to_telegram",
                        lambda token, chat, message: sent.append(message) or True)
    assert eit_notifications.deliver(_Telegram(), conn) == 1
    assert eit_notifications.deliver(_Telegram(), conn) == 0
    assert len(sent) == 1
    assert "EIT SHADOW" in sent[0] and "REAL CAPITAL: DISABLED" in sent[0]
    assert "OLD" not in sent[0]


def test_failed_delivery_remains_pending(monkeypatch):
    conn = db.connect(":memory:")
    db.init_db(conn)
    eit_notifications.initialize_cursor(conn)
    eit_notifications.queue_system_failure(conn, "eit_shadow_intake", "service down", NOW)
    eit_notifications.queue_system_failure(conn, "eit_shadow_intake", "service down", NOW)
    assert conn.execute("SELECT COUNT(*) FROM eit_notification_events").fetchone()[0] == 1
    monkeypatch.setattr(eit_notifications.digest, "send_to_telegram",
                        lambda *_: False)
    assert eit_notifications.deliver(_Telegram(), conn) == 0
    assert conn.execute("SELECT status FROM eit_notification_events").fetchone()[0] == "PENDING"


def test_open_position_thesis_failure_and_expiry_have_distinct_messages():
    conn = db.connect(":memory:")
    db.init_db(conn)
    eit_notifications.initialize_cursor(conn)
    conn.execute(
        "INSERT INTO eit_state_history(ticker,previous_state,new_state,reason,at) "
        "VALUES ('TEST','OPEN','EXIT_PENDING','EBD thesis rejected',?)",
        (NOW.isoformat(),)
    )
    conn.execute(
        "INSERT INTO eit_state_history(ticker,previous_state,new_state,reason,at) "
        "VALUES ('OTHER','ARMED','EXPIRED','prospective setup expired',?)",
        (NOW.isoformat(),)
    )
    conn.commit()
    assert eit_notifications.collect(conn) == 2
    assert [row[0] for row in conn.execute(
        "SELECT event_type FROM eit_notification_events ORDER BY id"
    )] == ["THESIS INVALIDATION", "PRE-ENTRY CANCEL"]
