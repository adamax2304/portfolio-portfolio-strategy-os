"""Trade Replay Engine: fixed-offset quote checkpoints for completed entry plans.
trade signals, independent of whether the user acted on them — the closest
thing this project has to "would this idea have worked out." Never trades,
never alerts by default; pure background data collection for later
calibration (see services/agents/calibration_agent.py for the closest
existing analog, which reviews decision_audit rather than live signals).

mfe_pct/mae_pct are the best/worst price seen across the checkpoints actually
TAKEN, not true intrabar excursion.  A checkpoint can describe where price
was when observed; it cannot claim a stop/target was hit between observations.
"""
from __future__ import annotations

import json
from datetime import datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from services import db

OFFSETS: tuple[tuple[str, timedelta], ...] = (
    ("15m", timedelta(minutes=15)), ("1h", timedelta(hours=1)),
    ("4h", timedelta(hours=4)), ("24h", timedelta(hours=24)),
    ("2d", timedelta(days=2)), ("5d", timedelta(days=5)), ("7d", timedelta(days=7)),
    ("14d", timedelta(days=14)), ("20d", timedelta(days=20)),
)
UTC = timezone.utc
NY_TZ = ZoneInfo("America/New_York")


def _as_utc(value: str | datetime | None) -> datetime | None:
    try:
        point = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    # Legacy tests and old rows did not retain a timezone. The live replay
    # path only uses created_at_utc; treating a bare value as UTC keeps this
    # pure helper backwards compatible without trusting it for production
    # calibration.
    if point.tzinfo is None:
        return point.replace(tzinfo=UTC)
    return point.astimezone(UTC)


def due_offsets(signal_created_at: str, already_taken: set[str],
                *, now: datetime | None = None,
                offsets: tuple[tuple[str, timedelta], ...] = OFFSETS) -> list[str]:
    """Offset labels whose time has elapsed and that haven't been
    snapshotted yet, oldest-offset-first. `offsets` (Batch 23) defaults to
    this module's own 1h/24h/7d set — every existing caller is unaffected;
    services/spec_consult_replay.py passes its own 1h/6h/24h/7d tuple to
    reuse this exact due-check logic instead of a second copy of it."""
    now_utc = _as_utc(now or datetime.now(UTC))
    created = _as_utc(signal_created_at)
    if now_utc is None or created is None:
        return []
    return [label for label, delta in offsets
            if label not in already_taken and now_utc - created >= delta]


def _eod_due(created_at: str, already_taken: set[str], now: datetime) -> bool:
    if "eod" in already_taken:
        return False
    created = _as_utc(created_at)
    point = _as_utc(now)
    if created is None or point is None or point <= created:
        return False
    created_et = created.astimezone(NY_TZ)
    now_et = point.astimezone(NY_TZ)
    close_et = datetime.combine(created_et.date(), time(16, 5), tzinfo=NY_TZ)
    # A signal created after the close cannot receive a same-day EOD
    # checkpoint. It becomes eligible only after a later session closes.
    if created_et > close_et:
        return now_et.date() > created_et.date() and now_et.time() >= time(16, 5)
    return point >= close_et.astimezone(UTC)


def _analysis_ticker(row: Any) -> tuple[str, str]:
    """Use the same external underlying used to build an MEXC signal.

    MEXC is execution-only for these contracts. Measuring a stock idea by an
    unavailable venue ticker would quietly create false `no_price` outcomes;
    the snapshot is labelled as an underlying proxy instead.
    """
    ticker = str(row["ticker"]).upper()
    payload: dict[str, Any] = {}
    try:
        payload = json.loads(row["source_payload_json"] or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        pass
    data = payload.get("data") or {}
    analysis = str(data.get("analysis_ticker") or "").upper()
    if analysis:
        return analysis, "underlying_proxy"
    return ticker, "signal_ticker"


def _value(quote: Any, field: str):
    if quote is None:
        return None
    return quote.get(field) if isinstance(quote, dict) else getattr(quote, field, None)


def compute_snapshot(entry_price: float, stop_price: float | None,
                     target_prices: list[float], current_price: float,
                     prior_mfe_pct: float | None, prior_mae_pct: float | None,
                     direction: str = "long") -> dict[str, Any]:
    """Pure function — no I/O — so the math is unit-testable without a DB or
    network. prior_mfe_pct/prior_mae_pct are None on a signal's first
    snapshot (nothing to compare against yet)."""
    short = str(direction).lower() == "short"
    raw_change = (current_price - entry_price) / entry_price * 100.0
    change_pct = round(-raw_change if short else raw_change, 2)
    mfe_pct = change_pct if prior_mfe_pct is None else max(prior_mfe_pct, change_pct)
    mae_pct = change_pct if prior_mae_pct is None else min(prior_mae_pct, change_pct)
    return {
        "price": round(current_price, 4),
        "price_change_pct": change_pct,
        "mfe_pct": round(mfe_pct, 2),
        "mae_pct": round(mae_pct, 2),
        "stop_hit": bool(stop_price is not None and (
            current_price >= float(stop_price) if short
            else current_price <= float(stop_price)
        )),
        "tp1_hit": bool(len(target_prices) >= 1 and (
            current_price <= float(target_prices[0]) if short
            else current_price >= float(target_prices[0])
        )),
        "tp2_hit": bool(len(target_prices) >= 2 and (
            current_price <= float(target_prices[1]) if short
            else current_price >= float(target_prices[1])
        )),
    }


def _target_prices(row: Any) -> list[float]:
    raw = row["target_prices_json"] if "target_prices_json" in row.keys() else None
    if not raw:
        return []
    try:
        return [float(x) for x in json.loads(raw)]
    except (TypeError, ValueError):
        return []


def _direction(row: Any) -> str:
    payload: dict[str, Any] = {}
    try:
        payload = json.loads(row["source_payload_json"] or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        pass
    setup = (payload.get("ai_review") or {}).get("intraday_setup_v2") or {}
    direction = str(payload.get("direction") or setup.get("direction") or "").lower()
    if direction in {"long", "short"}:
        return direction
    entry = row["entry_price"]
    stop = row["stop_price"]
    targets = _target_prices(row)
    if entry and ((stop and float(stop) > float(entry))
                  or (targets and float(targets[0]) < float(entry))):
        return "short"
    return "long"


def _source_payload(row: Any) -> dict[str, Any]:
    try:
        value = json.loads(row["source_payload_json"] or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _is_swing(row: Any) -> bool:
    payload = _source_payload(row)
    review = payload.get("ai_review") or {}
    validation = review.get("validation") or {}
    setup = review.get("swing_setup_v1") or validation.get("swing_setup_v1") or {}
    style = str(validation.get("spec_style") or setup.get("style") or "").upper()
    horizon = str(row["horizon"] if "horizon" in row.keys() else "").lower()
    return style == "SWING" or "20 trading" in horizon or "swing" in horizon


def _expiry_offset(row: Any) -> str:
    return "20d" if _is_swing(row) else "7d"


def _record_observed_outcome(conn, row: Any, *, label: str, price: float,
                             observed_at_utc: str,
                             checkpoint_levels: dict[str, bool]) -> str | None:
    """Close a shadow lifecycle only when a checkpoint proves the state.

    This deliberately does not infer intrabar order.  If a malformed plan or
    discontinuous quote places price beyond both stop and target, the result
    remains unresolved instead of being made to look like a win or loss.
    """
    signal_id = int(row["id"])
    if db.trade_signal_model_outcome(conn, signal_id) is not None:
        return None
    stop = bool(checkpoint_levels.get("stop_breached_at_checkpoint"))
    target = bool(checkpoint_levels.get("tp1_reached_at_checkpoint"))
    outcome: str | None = None
    reason: str | None = None
    quality = "OBSERVED_LEVEL_AT_CHECKPOINT"
    if stop and target:
        outcome = "unresolved"
        reason = "checkpoint was beyond both stop and target; event order is unknowable"
        quality = "AMBIGUOUS_CHECKPOINT"
    elif target:
        outcome = "result_win"
        reason = "TP1 was reached at an observed quote checkpoint"
    elif stop:
        outcome = "result_loss"
        reason = "structural stop was breached at an observed quote checkpoint"
    elif label == _expiry_offset(row):
        outcome = "expired"
        reason = "configured holding horizon ended without an observed TP1 or stop breach"
        quality = "HORIZON_EXPIRED_CHECKPOINT_ONLY"
    if outcome is None:
        return None
    db.set_trade_signal_model_outcome(
        conn, signal_id=signal_id, outcome=outcome, reason=reason,
        observed_at_utc=observed_at_utc, observed_price=price,
        measurement_quality=quality,
        payload={"offset_label": label, "checkpoint_levels": checkpoint_levels},
    )
    return outcome


def _reference_time(row: Any) -> tuple[str | None, str]:
    """Return the actual time the plan became reviewable, never a stale watch date."""
    armed = row["armed_watch_triggered_at"] if "armed_watch_triggered_at" in row.keys() else None
    if armed:
        return str(armed), "ARMED_WATCH_TRIGGERED"
    delivered = row["delivery_sent_at_utc"] if "delivery_sent_at_utc" in row.keys() else None
    if delivered:
        return str(delivered), "DELIVERED_ENTRY_PLAN"
    created = row["created_at_utc"] if "created_at_utc" in row.keys() else None
    return (str(created) if created else None), "CREATED_AT_FALLBACK"


def run_replay_check(cfg, conn, provider, *, now: datetime | None = None) -> dict[str, Any]:
    """Find delivered signals with a due, not-yet-taken offset, fetch a
    current quote, and persist a snapshot. Fails open per-ticker: one bad
    quote never blocks the rest of the batch, matching speculative_risk.py's
    established monitor pattern."""
    now = _as_utc(now or datetime.now(UTC)) or datetime.now(UTC)
    from services import mode_lifecycle
    excluded_modes = (
        {"speculative"}
        if (mode_lifecycle.is_archived(cfg, "momentum")
            and mode_lifecycle.is_archived(cfg, "swing")) else set()
    )
    candidates = db.trade_signals_due_for_replay(
        conn, now=now, exclude_modes=excluded_modes,
    )
    if not candidates:
        return {"status": "no_candidates", "checked": 0, "snapshots": []}

    to_fetch: dict[tuple[int, str], tuple[str, str]] = {}
    by_signal: dict[int, Any] = {}
    for row in candidates:
        by_signal[row["id"]] = row
        taken = db.replay_offsets_taken(conn, row["id"])
        created_at_utc, entry_state = _reference_time(row)
        # Do not calibrate a legacy proposal whose timestamp has no reliable
        # timezone. New rows all carry created_at_utc.
        if not created_at_utc:
            continue
        replay_ticker, price_source = _analysis_ticker(row)
        labels = due_offsets(created_at_utc, taken, now=now)
        if _eod_due(created_at_utc, taken, now):
            labels.append("eod")
        for label in labels:
            to_fetch[(row["id"], label)] = (replay_ticker, price_source)

    if not to_fetch:
        return {"status": "none_due", "checked": len(candidates), "snapshots": []}

    tickers = sorted({ticker for ticker, _ in to_fetch.values()})
    try:
        quotes = provider.get_quotes(tickers, use_cache=True)
    except Exception:
        quotes = {}

    snapshots = []
    order = {label: index for index, (label, _) in enumerate(OFFSETS)}
    order["eod"] = order.get("24h", len(order)) - 0.5
    for (signal_id, label), (replay_ticker, price_source) in sorted(
        to_fetch.items(), key=lambda item: (item[0][0], order.get(item[0][1], 999))
    ):
        row = by_signal[signal_id]
        ticker = str(row["ticker"]).upper()
        quote = quotes.get(replay_ticker.upper())
        price = _value(quote, "price")
        if not price or float(price) <= 0:
            db.save_trade_replay_snapshot(conn, signal_id=signal_id, ticker=ticker,
                                           mode=row["mode"], offset_label=label,
                                           status="no_price", observed_at_utc=now.isoformat(),
                                           price_source=price_source,
                                           reference_at_utc=created_at_utc,
                                           entry_state=entry_state,
                                           measurement_quality="NO_QUOTE")
            continue
        entry_price = row["entry_price"]
        if not entry_price:
            db.save_trade_replay_snapshot(conn, signal_id=signal_id, ticker=ticker,
                                           mode=row["mode"], offset_label=label,
                                           status="no_entry_price", observed_at_utc=now.isoformat(),
                                           price_source=price_source,
                                           reference_at_utc=created_at_utc,
                                           entry_state=entry_state,
                                           measurement_quality="NO_ENTRY")
            continue
        prior = db.latest_replay_snapshot(conn, signal_id)
        computed = compute_snapshot(
            float(entry_price), row["stop_price"], _target_prices(row), float(price),
            prior["mfe_pct"] if prior else None, prior["mae_pct"] if prior else None,
            direction=_direction(row),
        )
        # Quote checkpoints cannot prove an intraperiod stop or target touch.
        # Keep any current-level relation as explanatory metadata only.
        checkpoint_levels = {
            "stop_breached_at_checkpoint": computed.pop("stop_hit"),
            "tp1_reached_at_checkpoint": computed.pop("tp1_hit"),
            "tp2_reached_at_checkpoint": computed.pop("tp2_hit"),
        }
        db.save_trade_replay_snapshot(conn, signal_id=signal_id, ticker=ticker,
                                       mode=row["mode"], offset_label=label,
                                       observed_at_utc=now.isoformat(), price_source=price_source,
                                       status="checkpoint_quote_only",
                                       reference_at_utc=created_at_utc,
                                       entry_state=entry_state,
                                       measurement_quality="CHECKPOINT_QUOTE_ONLY",
                                       **computed)
        observed_outcome = _record_observed_outcome(
            conn, row, label=label, price=float(price),
            observed_at_utc=now.isoformat(), checkpoint_levels=checkpoint_levels,
        )
        snapshots.append({"signal_id": signal_id, "ticker": ticker,
                           "analysis_ticker": replay_ticker, "price_source": price_source,
                          "offset": label, "reference_at_utc": created_at_utc,
                          "entry_state": entry_state,
                          "measurement_quality": "CHECKPOINT_QUOTE_ONLY",
                          "checkpoint_levels": checkpoint_levels,
                          "model_outcome": observed_outcome, **computed})
    return {"status": "ok", "checked": len(candidates), "snapshots": snapshots}


def render_summary(signal_id: int, ticker: str, conn) -> str:
    rows = db.replay_snapshots_for_signal(conn, signal_id)
    if not rows:
        return f"No replay snapshots yet for {ticker} (signal #{signal_id})."
    lines = [f"Trade replay — {ticker} (signal #{signal_id}):"]
    for row in rows:
        if row["status"] not in {"ok", "checkpoint_quote_only"}:
            lines.append(f"  {row['offset_label']:>3s}: {row['status']}")
            continue
        quality = row["measurement_quality"] if "measurement_quality" in row.keys() else None
        flag_text = " [checkpoint quote only; no intrabar stop/target claim]" \
            if quality == "CHECKPOINT_QUOTE_ONLY" else ""
        source = (f" [{row['price_source']}]" if "price_source" in row.keys()
                  and row["price_source"] else "")
        lines.append(
            f"  {row['offset_label']:>3s}: {row['price']:.4f} ({row['price_change_pct']:+.2f}%) "
            f"MFE {row['mfe_pct']:+.2f}% / MAE {row['mae_pct']:+.2f}%{flag_text}{source}"
        )
    outcome = db.trade_signal_model_outcome(conn, signal_id)
    if outcome:
        lines.append(
            f"  lifecycle: {outcome['outcome']} ({outcome['measurement_quality']}; "
            f"{outcome['reason']})"
        )
    return "\n".join(lines)
