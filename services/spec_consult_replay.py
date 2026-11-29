"""Manual-consult Replay Engine (Batch 23) — fixed-offset price checkpoints
for spec_consult_log rows, mirroring services/trade_replay.py's exact
purpose/shape for the manual-research path (spec-consult creates no
trade_signals row, so trade_replay.py itself never sees these calls — see
the acceptance audit's Finding #2: manual consult had no learning-loop
connection at all before this batch).

Reuses trade_replay.due_offsets()/compute_snapshot() directly (both are
pure functions over plain values, not signal objects) rather than a second
copy of the same due-check/MFE-MAE math — only the offsets tuple (1h/6h/
24h/7d instead of 1h/24h/7d) and the R-multiple addition are new here.

Pure measurement dataset, exactly like trade_replay.py: nothing here
adjusts any weight in the scoring/decision pipeline automatically.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from services import db, trade_replay

OFFSETS: tuple[tuple[str, timedelta], ...] = (
    ("1h", timedelta(hours=1)), ("6h", timedelta(hours=6)),
    ("24h", timedelta(hours=24)), ("7d", timedelta(days=7)),
)


def _value(quote: Any, field: str):
    if quote is None:
        return None
    return quote.get(field) if isinstance(quote, dict) else getattr(quote, field, None)


def _target_prices(row: Any) -> list[float]:
    import json
    raw = row["target_prices_json"] if "target_prices_json" in row.keys() else None
    if not raw:
        return []
    try:
        return [float(x) for x in json.loads(raw)]
    except (TypeError, ValueError):
        return []


def _r_multiple(entry_price: float, stop_price: float | None, current_price: float) -> float | None:
    """Result expressed in R (multiples of the initial risk-per-share) —
    the one thing trade_replay.compute_snapshot doesn't already compute.
    None when there's no stop to size risk against."""
    if not stop_price:
        return None
    risk_per_share = entry_price - stop_price
    if risk_per_share <= 0:
        return None
    return round((current_price - entry_price) / risk_per_share, 2)


def run_spec_consult_replay_check(cfg, conn, provider, *, now: datetime | None = None) -> dict[str, Any]:
    """Find due-for-replay spec_consult_log rows, fetch a current quote,
    and persist a snapshot. Fails open per-ticker: one bad quote never
    blocks the rest of the batch (same pattern as trade_replay.run_replay_check)."""
    from services import mode_lifecycle
    if (mode_lifecycle.is_archived(cfg, "momentum")
            and mode_lifecycle.is_archived(cfg, "swing")):
        return mode_lifecycle.archived_result(
            "momentum", job_name="spec_consult_replay",
        )
    now = now or datetime.now()
    candidates = db.spec_consult_calls_due_for_replay(conn, now=now)
    if not candidates:
        return {"status": "no_candidates", "checked": 0, "snapshots": []}

    to_fetch: dict[tuple[int, str], str] = {}
    by_consult: dict[int, Any] = {}
    for row in candidates:
        by_consult[row["id"]] = row
        taken = db.spec_consult_replay_offsets_taken(conn, row["id"])
        for label in trade_replay.due_offsets(row["created_at"], taken, now=now, offsets=OFFSETS):
            to_fetch[(row["id"], label)] = row["ticker"]

    if not to_fetch:
        return {"status": "none_due", "checked": len(candidates), "snapshots": []}

    tickers = sorted({ticker for ticker in to_fetch.values()})
    try:
        quotes = provider.get_quotes(tickers, use_cache=True)
    except Exception:
        quotes = {}

    snapshots = []
    for (consult_id, label), ticker in sorted(to_fetch.items()):
        row = by_consult[consult_id]
        quote = quotes.get(ticker.upper())
        price = _value(quote, "price")
        if not price or float(price) <= 0:
            db.save_spec_consult_replay_snapshot(conn, consult_id=consult_id, ticker=ticker,
                                                 offset_label=label, status="no_price")
            continue
        entry_price = row["price"]
        if not entry_price:
            db.save_spec_consult_replay_snapshot(conn, consult_id=consult_id, ticker=ticker,
                                                 offset_label=label, status="no_entry_price")
            continue
        prior = db.latest_spec_consult_replay_snapshot(conn, consult_id)
        computed = trade_replay.compute_snapshot(
            float(entry_price), row["stop_price"], _target_prices(row), float(price),
            prior["mfe_pct"] if prior else None, prior["mae_pct"] if prior else None,
        )
        r_multiple = _r_multiple(float(entry_price), row["stop_price"], float(price))
        db.save_spec_consult_replay_snapshot(conn, consult_id=consult_id, ticker=ticker,
                                             offset_label=label, r_multiple=r_multiple, **computed)
        snapshots.append({"consult_id": consult_id, "ticker": ticker, "offset": label,
                          "r_multiple": r_multiple, **computed})
    return {"status": "ok", "checked": len(candidates), "snapshots": snapshots}


def render_summary(consult_id: int, ticker: str, conn) -> str:
    rows = db.replay_snapshots_for_consult(conn, consult_id)
    if not rows:
        return f"No replay snapshots yet for {ticker} (consult #{consult_id})."
    lines = [f"Manual consult replay — {ticker} (consult #{consult_id}):"]
    for row in rows:
        if row["status"] != "ok":
            lines.append(f"  {row['offset_label']:>3s}: {row['status']}")
            continue
        flags = []
        if row["stop_hit"]:
            flags.append("STOP HIT")
        if row["tp2_hit"]:
            flags.append("TP2 HIT")
        elif row["tp1_hit"]:
            flags.append("TP1 HIT")
        flag_text = f" [{', '.join(flags)}]" if flags else ""
        r_text = f", R={row['r_multiple']:+.2f}" if row["r_multiple"] is not None else ""
        lines.append(
            f"  {row['offset_label']:>3s}: {row['price']:.4f} ({row['price_change_pct']:+.2f}%) "
            f"MFE {row['mfe_pct']:+.2f}% / MAE {row['mae_pct']:+.2f}%{r_text}{flag_text}"
        )
    return "\n".join(lines)
