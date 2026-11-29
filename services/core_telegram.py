"""CORE inline controls on the existing Telegram bot/outbox, never order routing."""
import json
import secrets
from datetime import datetime, timedelta, timezone

import requests

from services import core_budget, digest


def ensure_schema(conn):
    core_budget.ensure_schema(conn)
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='core_telegram_corrections'").fetchone():
        return
    if conn.in_transaction:
        raise RuntimeError("Inline-control schema requires a clean connection")
    conn.executescript("""
      CREATE TABLE IF NOT EXISTS core_telegram_messages(
        recommendation_id TEXT PRIMARY KEY,chat_id INTEGER NOT NULL,message_id INTEGER NOT NULL,created_at TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS core_telegram_callback_tests(
        nonce TEXT PRIMARY KEY,chat_id INTEGER NOT NULL,message_id INTEGER NOT NULL,expires_at TEXT NOT NULL,
        received_at TEXT,user_id INTEGER);
      CREATE TABLE IF NOT EXISTS core_telegram_corrections(
        chat_id INTEGER NOT NULL,user_id INTEGER NOT NULL,prompt_id INTEGER NOT NULL,
        purchase_id TEXT NOT NULL,expires_at TEXT NOT NULL,status TEXT NOT NULL,
        PRIMARY KEY(chat_id,user_id,prompt_id));
    """)


def buttons(recommendation_id, *, confirmed=False):
    if confirmed:
        return {"inline_keyboard": [[{"text": "✏️ ИЗМЕНИТЬ ЦЕНУ / КОЛИЧЕСТВО",
            "callback_data": "core:correct:" + recommendation_id}]]}
    return {"inline_keyboard": [[{"text": "✅ КУПИЛ", "callback_data": "core:buy:" + recommendation_id},
                                  {"text": "❌ CANCEL", "callback_data": "core:cancel:" + recommendation_id}]]}


class AmbiguousDelivery(RuntimeError):
    """Provider may have delivered; an automatic retry could duplicate a message."""


def send(cfg, conn, text, recommendation_id=None):
    """Keep Bot API transport; save binding before any callback can mutate accounting."""
    ensure_schema(conn)
    if recommendation_id:
        from services import core_strategy_context
        if core_strategy_context.blocked(conn):
            return False
    data = {"chat_id": cfg.allowed_chat_id, "text": digest.format_for_telegram(text),
            "parse_mode": "HTML", "disable_web_page_preview": True}
    if recommendation_id:
        data["reply_markup"] = buttons(recommendation_id)
    try:
        response = requests.post(f"https://api.telegram.org/bot{cfg.telegram_token}/sendMessage", json=data, timeout=20)
        output = response.json()
        if not response.ok or not output.get("ok"):
            return False
        if recommendation_id:
            from services.core_intelligence import write
            message = output["result"]
            write(conn, lambda c: c.execute("INSERT INTO core_telegram_messages VALUES(?,?,?,?) ON CONFLICT(recommendation_id) "
                "DO UPDATE SET chat_id=excluded.chat_id,message_id=excluded.message_id,created_at=excluded.created_at",
                (recommendation_id, cfg.allowed_chat_id, message["message_id"], core_budget.stamp())))
        return True
    except (requests.RequestException, ValueError, KeyError) as exc:
        raise AmbiguousDelivery(type(exc).__name__) from None
    except Exception as exc:
        # Delivery may precede a failed message-binding transaction.
        raise AmbiguousDelivery(type(exc).__name__) from None


def validate_binding(conn, recommendation_id, chat_id, message_id):
    row = conn.execute("SELECT * FROM core_telegram_messages WHERE recommendation_id=?", (recommendation_id,)).fetchone()
    if not row or row["chat_id"] != chat_id or row["message_id"] != message_id:
        raise ValueError("Unrecognized recommendation message")
    rec = conn.execute("SELECT * FROM core_budget_recommendations WHERE id=?", (recommendation_id,)).fetchone()
    if not rec:
        raise ValueError("Unknown recommendation")
    return dict(rec)


def confirmation_text(conn, purchase_id):
    purchase = core_budget.latest_purchase(conn, purchase_id)
    info = json.loads(purchase["source_json"])
    state = core_budget.status(conn, month=purchase["month"])
    return (f"✅ ПОКУПКА ЗАПИСАНА\n{purchase['ticker']} — ${purchase['amount_cents'] / 100:.2f}\n"
        f"Остаток {purchase['month']}: ${state['confirmed_remaining_usd']:.2f}\n"
        f"Количество: {'примерно ' if info.get('provisional') else ''}{purchase['quantity']:.8f}\n"
        f"Цена: ${purchase['price']:.4f} — " + ("оценка по рекомендации; можно исправить" if info.get('provisional') else "сообщена пользователем") +
        "\nПокупка подтверждена пользователем, не брокером. Система не размещала ордер.")


def flush_invalidations(cfg, conn, *, now=None):
    """Durable UI revocation is independent of ordinary opportunity cooldowns."""
    from services.core_intelligence import write, age_days
    core_budget.ensure_schema(conn)
    sent = 0
    for row in conn.execute("SELECT * FROM core_telegram_invalidations WHERE status IN ('PENDING','RETRY') AND attempts<3 ORDER BY created_at LIMIT 10").fetchall():
        age = age_days(row['last_attempt_at'], now)
        if age is not None and age * 1440 < 5 * 2 ** row['attempts']:
            continue
        claimed = write(conn, lambda c: c.execute("UPDATE core_telegram_invalidations SET status='SENDING',attempts=attempts+1,last_attempt_at=? WHERE recommendation_id=? AND status IN ('PENDING','RETRY')",
            (core_budget.stamp(now), row['recommendation_id'])).rowcount)
        if not claimed:
            continue
        binding = conn.execute('SELECT * FROM core_telegram_messages WHERE recommendation_id=?', (row['recommendation_id'],)).fetchone()
        rec = conn.execute('SELECT ticker,status FROM core_budget_recommendations WHERE id=?', (row['recommendation_id'],)).fetchone()
        text = (f"CORE | РЕКОМЕНДАЦИЯ ЗАКРЫТА\n{rec['ticker'] if rec else 'CORE'}: {rec['status'] if rec else 'INVALID'}\n"
                f"Причина: {row['reason'][:240]}\nКнопка покупки отключена. Резерв освобожден. Это не продажа.\n"
                "Если вы уже купили вручную, используйте /core_bought для явной сверки.")
        method = 'editMessageText' if binding else 'sendMessage'
        data = {'chat_id': binding['chat_id'] if binding else cfg.allowed_chat_id, 'text': text}
        if binding:
            data.update(message_id=binding['message_id'], reply_markup={'inline_keyboard': []})
        error, state = None, 'RETRY'
        try:
            response = requests.post(f'https://api.telegram.org/bot{cfg.telegram_token}/{method}', json=data, timeout=20)
            payload = response.json()
            ok = bool(response.ok and payload.get('ok')) or (binding and 'message is not modified' in str(payload.get('description', '')).lower())
            state, error = ('SENT', None) if ok else ('RETRY', 'TELEGRAM_REJECTED')
        except (requests.RequestException, ValueError):
            # Editing a known message is idempotent; an unbound send is ambiguous.
            state, error = ('RETRY' if binding else 'SENDING'), 'TRANSPORT_UNCERTAIN'
        write(conn, lambda c: c.execute('UPDATE core_telegram_invalidations SET status=?,error=? WHERE recommendation_id=?',
                                       (state, error, row['recommendation_id'])))
        sent += int(state == 'SENT')
    return {'sent': sent}


def send_callback_test(cfg, conn):
    """Actual transport test awaits a real authorized tap; never touches the budget."""
    ensure_schema(conn)
    nonce = secrets.token_hex(8)
    text = "TEST | CORE: проверка кнопки. Нажмите ниже. Это НЕ покупка; бюджет и позиции не меняются."
    data = {"chat_id": cfg.allowed_chat_id, "text": text, "reply_markup": {
        "inline_keyboard": [[{"text": "ПРОВЕРИТЬ TEST", "callback_data": "core:test:" + nonce}]]}}
    response = requests.post(f"https://api.telegram.org/bot{cfg.telegram_token}/sendMessage", json=data, timeout=20)
    output = response.json()
    if not response.ok or not output.get("ok"):
        raise ValueError("TEST transport unavailable")
    from services.core_intelligence import write
    write(conn, lambda c: c.execute("INSERT INTO core_telegram_callback_tests VALUES(?,?,?,?,NULL,NULL)",
        (nonce, cfg.allowed_chat_id, output["result"]["message_id"],
         core_budget.stamp(datetime.now(timezone.utc) + timedelta(hours=24)))))
    return {"nonce": nonce, "transport_delivered": True, "callback_received": False,
            "at": core_budget.stamp(), "accounting_side_effects": 0}
