"""Idempotent, shadow-only EIT transition notifications."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from services import db, digest


STATE_EVENTS = {
    "VALIDATED_WATCH": "NEW VALIDATED WATCH",
    "ARMED": "NEW ARMED",
    "ENTRY_READY": "ENTRY_READY",
    "CANCELLED": "PRE-ENTRY CANCEL",
    "EXPIRED": "PRE-ENTRY CANCEL",
    "INVALIDATED": "THESIS INVALIDATION",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def initialize_cursor(conn: Any) -> None:
    """Start prospectively; never replay legacy state as new alerts."""
    if db.get_setting(conn, "eit_notification_history_cursor") is None:
        maximum = conn.execute("SELECT COALESCE(MAX(id),0) FROM eit_state_history").fetchone()[0]
        db.set_setting(conn, "eit_notification_history_cursor", str(maximum))
    if db.get_setting(conn, "eit_notification_cutover_at") is None:
        db.set_setting(conn, "eit_notification_cutover_at", _now())


def collect(conn: Any) -> int:
    initialize_cursor(conn)
    cursor = int(db.get_setting(conn, "eit_notification_history_cursor") or 0)
    rows = list(conn.execute(
        "SELECT * FROM eit_state_history WHERE id>? ORDER BY id", (cursor,)
    ))
    created = 0
    for row in rows:
        event_type = STATE_EVENTS.get(row["new_state"])
        if (row["new_state"] == "EXIT_PENDING" and
                any(term in str(row["reason"]).lower() for term in
                    ("thesis", "ebd rejected", "business no longer"))):
            event_type = "THESIS INVALIDATION"
        if event_type and not (event_type == "PRE-ENTRY CANCEL" and
                               row["previous_state"] in {"OPEN", "PARTIAL"}):
            payload = {"reason": row["reason"], "at": row["at"],
                       "setup_id": row["setup_id"], "state": row["new_state"]}
            created += _enqueue(conn, f"state:{row['id']}", event_type,
                                row["ticker"], payload)
        cursor = row["id"]
    db.set_setting(conn, "eit_notification_history_cursor", str(cursor))
    cutover = db.get_setting(conn, "eit_notification_cutover_at") or _now()
    for row in conn.execute(
        """SELECT p.setup_id,p.status,p.signal_at,p.expected_entry,
                  p.filled_at,p.closed_at,p.close_reason,s.status setup_status,
                  p.simulated_fill,p.closed_r_a,p.closed_r_b,
                  s.stop_price,s.tp1,s.tp2,c.ticker
           FROM eit_shadow_positions p JOIN eit_setups s ON s.id=p.setup_id
           JOIN eit_candidates c ON c.id=s.candidate_id
           WHERE (p.signal_at>=? OR p.filled_at>=? OR p.closed_at>=?)""",
        (cutover, cutover, cutover)
    ):
        base = {"setup_id": row["setup_id"], "stop": row["stop_price"],
                "tp1": row["tp1"], "tp2": row["tp2"],
                "simulated_fill": row["simulated_fill"],
                "final_r_a": row["closed_r_a"], "final_r_b": row["closed_r_b"]}
        if row["signal_at"] and row["setup_status"] == "ARMED":
            created += _enqueue(conn, f"shadow_signal:{row['setup_id']}",
                                "SHADOW ENTRY_READY", row["ticker"],
                                {**base, "at": row["signal_at"],
                                 "expected_entry": row["expected_entry"],
                                 "reason": "Underlying trigger; real execution mapping not verified"})
        if row["filled_at"]:
            created += _enqueue(conn, f"shadow_entry:{row['setup_id']}",
                                "SHADOW ENTRY", row["ticker"],
                                {**base, "at": row["filled_at"]})
        if row["closed_at"]:
            trial = conn.execute(
                "SELECT outcome_type FROM eit_policy_trials WHERE setup_id=? AND policy='A'",
                (row["setup_id"],),
            ).fetchone()
            reason = str(trial["outcome_type"] if trial else row["close_reason"] or "")
            event = "SHADOW STOP" if reason == "PRICE_INVALIDATION" else "SHADOW EXIT"
            created += _enqueue(conn, f"shadow_exit:{row['setup_id']}",
                                event, row["ticker"],
                                {**base, "at": row["closed_at"], "reason": reason})
        partial = conn.execute(
            """SELECT remaining_fraction FROM eit_policy_trials
               WHERE setup_id=? AND policy='B'""", (row["setup_id"],)
        ).fetchone()
        if partial and float(partial[0]) < 1:
            created += _enqueue(conn, f"shadow_partial:{row['setup_id']}",
                                "SHADOW PARTIAL", row["ticker"],
                                {**base, "policy": "B", "remaining_fraction": partial[0]})
    conn.commit()
    return created


def _enqueue(conn: Any, key: str, kind: str, ticker: str | None,
             payload: dict[str, Any]) -> int:
    result = conn.execute(
        """INSERT OR IGNORE INTO eit_notification_events
           (source_key,event_type,ticker,created_at,payload_json)
           VALUES (?,?,?,?,?)""",
        (key, kind, ticker, _now(), json.dumps(payload, sort_keys=True)),
    )
    return int(result.rowcount)


def queue_system_failure(conn: Any, job_name: str, error: str,
                         at: datetime | None = None) -> None:
    day = (at or datetime.now(timezone.utc)).date().isoformat()
    _enqueue(conn, f"system_failure:{job_name}:{day}",
             "MATERIAL QUALITY/SYSTEM FAILURE", None,
             {"reason": error[:500], "job": job_name})
    conn.commit()


def render(row: Any) -> str:
    payload = json.loads(row["payload_json"] or "{}")
    kind = row["event_type"]
    symbol = f" · {row['ticker']}" if row["ticker"] else ""
    title = f"🔎 EIT SHADOW · {kind}{symbol}"
    pieces = [title]
    if payload.get("reason"):
        pieces.append(f"Why: {payload['reason']}")
    if payload.get("setup_id"):
        pieces.append(f"Setup #{payload['setup_id']}")
    if payload.get("stop"):
        pieces.append(f"Structural stop: ${float(payload['stop']):.2f}")
    if payload.get("simulated_fill"):
        pieces.append(f"Simulated fill: ${float(payload['simulated_fill']):.2f}")
    elif payload.get("expected_entry"):
        pieces.append(f"Expected shadow entry: ${float(payload['expected_entry']):.2f}")
    if payload.get("final_r_a") is not None and kind in {"SHADOW EXIT", "SHADOW STOP"}:
        pieces.append(f"Policy A/B: {float(payload['final_r_a']):+.2f}R / "
                      f"{float(payload['final_r_b']):+.2f}R")
    if kind == "SHADOW PARTIAL":
        pieces.append("Policy B only: 25% virtual partial near +2R.")
    pieces.append("REAL POSITION: NONE · REAL CAPITAL: DISABLED")
    return "\n".join(pieces)


def deliver(cfg: Any, conn: Any) -> int:
    if not cfg.is_telegram_ready():
        return 0
    sent = 0
    for row in conn.execute(
        "SELECT * FROM eit_notification_events WHERE status='PENDING' ORDER BY id LIMIT 20"
    ).fetchall():
        try:
            ok = digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id,
                                         render(row))
            conn.execute(
                """UPDATE eit_notification_events SET status=?,sent_at=?,last_error=?
                   WHERE id=? AND status='PENDING'""",
                ("SENT" if ok else "PENDING", _now() if ok else None,
                 None if ok else "DELIVERY_FAILED", row["id"]),
            )
            conn.commit()
            sent += int(ok)
        except Exception as exc:
            conn.execute("UPDATE eit_notification_events SET last_error=? WHERE id=?",
                         (str(exc)[:500], row["id"]))
            conn.commit()
    return sent
