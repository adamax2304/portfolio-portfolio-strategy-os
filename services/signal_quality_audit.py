"""Point-in-time quality audit for delivered Momentum, Swing, and Opportunity ideas.

The normal replay monitor intentionally uses sparse quote checkpoints and
cannot claim an intrabar stop/target touch.  This bounded manual/CLI audit
uses historical OHLC only after a signal is old enough to inspect it, stores
the result separately, and never changes a manual outcome or places a trade.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from services import db, mexc_stock_futures, trade_replay


AUDIT_VERSION = "signal_quality_v2"
UTC = timezone.utc
NY = ZoneInfo("America/New_York")


def _payload(row: Any) -> dict[str, Any]:
    try:
        payload = json.loads(row["source_payload_json"] or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _conditions(row: Any) -> dict[str, Any]:
    try:
        value = json.loads(row["conditions_json"] or "{}")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _targets(row: Any) -> list[float]:
    try:
        return [float(value) for value in json.loads(row["target_prices_json"] or "[]")]
    except (TypeError, ValueError, json.JSONDecodeError):
        return []


def _as_utc(value: Any) -> datetime | None:
    try:
        point = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if point.tzinfo is None:
        return point.replace(tzinfo=UTC)
    return point.astimezone(UTC)


def _has_explicit_offset(value: Any) -> bool:
    """Historical activation time without an offset cannot anchor an OHLC replay."""
    try:
        point = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return False
    return point.tzinfo is not None and point.utcoffset() is not None


def _lane(row: Any) -> str:
    payload = _payload(row)
    review = payload.get("ai_review") or {}
    validation = review.get("validation") or {}
    swing = review.get("swing_setup_v1") or validation.get("swing_setup_v1") or {}
    style = str(validation.get("spec_style") or swing.get("style") or "").upper()
    horizon = str(row["horizon"] or "").lower()
    if style == "SWING" or "20 trading" in horizon or "swing" in horizon:
        return "SWING"
    return "MOMENTUM"


def _signal_expiry(row: Any, reference: datetime) -> tuple[datetime | None, str]:
    """Translate the displayed horizon into an auditable terminal instant."""
    horizon = str(row["horizon"] or "").lower()
    if "same session" not in horizon and "intraday" not in horizon:
        return None, "HORIZON_EXPIRED"
    local = reference.astimezone(NY)
    session_day = local.date()
    if local.hour >= 16:
        session_day += timedelta(days=1)
        while session_day.weekday() >= 5:
            session_day += timedelta(days=1)
    close_local = datetime.combine(
        session_day, datetime.strptime("16:00", "%H:%M").time(), tzinfo=NY
    )
    return close_local.astimezone(UTC), "SESSION_EXPIRED"


def _normalise_history(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    data = frame.copy()
    data.columns = [str(column).lower() for column in data.columns]
    if not isinstance(data.index, pd.DatetimeIndex):
        return pd.DataFrame()
    required = {"high", "low", "close"}
    if not required.issubset(data.columns):
        return pd.DataFrame()
    data = data.dropna(subset=list(required)).sort_index()
    if data.index.tz is None:
        data.index = data.index.tz_localize(UTC)
    else:
        data.index = data.index.tz_convert(UTC)
    return data


def _download_history(ticker: str, start: datetime, end: datetime,
                      interval: str) -> pd.DataFrame:
    """Small seam for tests; production uses the installed yfinance client."""
    import yfinance as yf

    return yf.Ticker(ticker).history(
        start=start.astimezone(UTC).date().isoformat(),
        end=(end.astimezone(UTC) + timedelta(days=1)).date().isoformat(),
        interval=interval,
        auto_adjust=False,
        prepost=False,
    )


def evaluate_ohlc_path(*, entry_price: float, stop_price: float,
                       target_prices: list[float], direction: str,
                       bars: pd.DataFrame, reference_at: datetime,
                       horizon_days: int = 7,
                       expires_at: datetime | None = None,
                       observation_end: datetime | None = None,
                       expiry_classification: str = "HORIZON_EXPIRED",
                       protect_profit_r: float = 0.8) -> dict[str, Any]:
    """Evaluate a direct plan from completed OHLC bars without bar-order fiction.

    A bar that touches both the stop and TP1 is intentionally ``AMBIGUOUS``:
    the high/low alone cannot establish which occurred first.  Other terminal
    touches are point-in-time facts, not a claim about slippage or fills.
    """
    raw_data = _normalise_history(bars)
    if raw_data.empty:
        return {
            "classification": "NO_HISTORICAL_BARS",
            "measurement_quality": "NO_OHLC",
            "metrics": {},
        }
    point = reference_at.astimezone(UTC)
    observed_through = raw_data.index[-1].to_pydatetime().astimezone(UTC)
    if observation_end is not None:
        observed_through = max(observed_through, observation_end.astimezone(UTC))
    expiry = expires_at.astimezone(UTC) if expires_at is not None else None
    data = raw_data[raw_data.index > point]
    if expiry is not None:
        data = data[data.index <= expiry]
    if data.empty:
        return {
            "classification": "NO_COMPLETED_BARS_AFTER_SIGNAL",
            "measurement_quality": "NO_OHLC",
            "metrics": {},
        }
    short = str(direction).lower() == "short"
    tp1 = float(target_prices[0]) if target_prices else None
    terminal: dict[str, Any] | None = None
    terminal_at = None
    for timestamp, bar in data.iterrows():
        high, low = float(bar["high"]), float(bar["low"])
        stop_hit = high >= stop_price if short else low <= stop_price
        tp1_hit = low <= tp1 if short and tp1 is not None else high >= tp1 if tp1 is not None else False
        if not stop_hit and not tp1_hit:
            continue
        if stop_hit and tp1_hit:
            terminal = {
                "classification": "AMBIGUOUS_SAME_BAR",
                "measurement_quality": "AMBIGUOUS_OHLC_BAR",
                "timestamp": timestamp.isoformat(),
                "price": None,
            }
        elif stop_hit:
            terminal = {
                "classification": "STOP_HIT",
                "measurement_quality": "HISTORICAL_15M_OHLC",
                "timestamp": timestamp.isoformat(),
                "price": stop_price,
            }
        else:
            terminal = {
                "classification": "TP1_HIT",
                "measurement_quality": "HISTORICAL_15M_OHLC",
                "timestamp": timestamp.isoformat(),
                "price": tp1,
            }
        terminal_at = timestamp
        break
    if terminal is None:
        last_at = data.index[-1].to_pydatetime().astimezone(UTC)
        if expiry is not None and observed_through >= expiry:
            terminal = {
                "classification": expiry_classification,
                "measurement_quality": "HISTORICAL_15M_OHLC",
                "timestamp": data.index[-1].isoformat(),
                "price": float(data["close"].iloc[-1]),
            }
        elif last_at >= point + timedelta(days=horizon_days):
            terminal = {
                "classification": "HORIZON_EXPIRED",
                "measurement_quality": "HISTORICAL_15M_OHLC",
                "timestamp": data.index[-1].isoformat(),
                "price": float(data["close"].iloc[-1]),
            }
        else:
            terminal = {
                "classification": "OPEN_MARKOUT",
                "measurement_quality": "HISTORICAL_15M_OHLC",
                "timestamp": data.index[-1].isoformat(),
                "price": float(data["close"].iloc[-1]),
            }
    evaluated = data.loc[:terminal_at] if terminal_at is not None else data
    max_high = float(evaluated["high"].max())
    min_low = float(evaluated["low"].min())
    mfe_price = min_low if short else max_high
    mae_price = max_high if short else min_low
    mfe_pct = ((entry_price - mfe_price) / entry_price * 100.0 if short
               else (mfe_price - entry_price) / entry_price * 100.0)
    mae_pct = ((entry_price - mae_price) / entry_price * 100.0 if short
               else (mae_price - entry_price) / entry_price * 100.0)
    initial_risk = (stop_price - entry_price) if short else (entry_price - stop_price)
    favorable_r = ((entry_price - mfe_price) / initial_risk if short else
                   (mfe_price - entry_price) / initial_risk) if initial_risk > 0 else None
    adverse_r = ((entry_price - mae_price) / initial_risk if short else
                 (mae_price - entry_price) / initial_risk) if initial_risk > 0 else None
    protect_price = (
        entry_price - initial_risk * protect_profit_r if short else
        entry_price + initial_risk * protect_profit_r
    ) if initial_risk > 0 else None
    protect_hits = evaluated[
        evaluated["low"] <= protect_price
    ] if short and protect_price is not None else evaluated[
        evaluated["high"] >= protect_price
    ] if protect_price is not None else pd.DataFrame()
    protect_index = protect_hits.index[0] if not protect_hits.empty else None
    protect_ambiguous = bool(
        protect_index is not None
        and terminal_at is not None
        and protect_index == terminal_at
        and terminal.get("classification") in {"STOP_HIT", "AMBIGUOUS_SAME_BAR"}
    )
    protect_at = (
        protect_index.isoformat()
        if protect_index is not None and not protect_ambiguous else None
    )
    terminal["metrics"] = {
        "entry_price": round(entry_price, 4),
        "stop_price": round(stop_price, 4),
        "tp1_price": round(tp1, 4) if tp1 is not None else None,
        "direction": "short" if short else "long",
        "bars_checked": int(len(evaluated)),
        "first_bar_at": evaluated.index[0].isoformat(),
        "last_bar_at": evaluated.index[-1].isoformat(),
        "max_high": round(max_high, 4),
        "min_low": round(min_low, 4),
        "mfe_pct": round(mfe_pct, 2),
        "mae_pct": round(mae_pct, 2),
        "last_close": round(float(evaluated["close"].iloc[-1]), 4),
        "mfe_r": round(favorable_r, 2) if favorable_r is not None else None,
        "mae_r": round(adverse_r, 2) if adverse_r is not None else None,
        "protect_profit_r": round(float(protect_profit_r), 2),
        "protect_profit_triggered": protect_at is not None,
        "protect_profit_triggered_at": protect_at,
        "protect_profit_same_bar_ambiguous": protect_ambiguous,
        "managed_stop_price": round(entry_price, 4) if protect_at is not None else None,
        "expires_at": expiry.isoformat() if expiry is not None else None,
    }
    return terminal


def evaluate_opportunity_markout(*, reference_price: float,
                                 bars: pd.DataFrame,
                                 reference_at: datetime) -> dict[str, Any]:
    """Describe post-research price behaviour without implying a trade or fill."""
    data = _normalise_history(bars)
    point = reference_at.astimezone(UTC)
    data = data[data.index > point]
    if data.empty:
        return {
            "classification": "OPPORTUNITY_MARKOUT_UNAVAILABLE",
            "measurement_quality": "NO_DAILY_OHLC", "metrics": {},
        }
    first_at = data.index[0].to_pydatetime().astimezone(UTC)
    last_at = data.index[-1].to_pydatetime().astimezone(UTC)
    elapsed_days = max((last_at - first_at).total_seconds() / 86_400.0, 0.0)
    if elapsed_days >= 20:
        coverage = "20D"
    elif elapsed_days >= 10:
        coverage = "10D"
    elif elapsed_days >= 5:
        coverage = "5D"
    else:
        coverage = "EARLY"
    last_close = float(data["close"].iloc[-1])
    max_high = float(data["high"].max())
    min_low = float(data["low"].min())
    return {
        "classification": f"OPPORTUNITY_MARKOUT_{coverage}",
        "measurement_quality": "HISTORICAL_DAILY_OHLC_NOT_A_TRADE",
        "timestamp": data.index[-1].isoformat(),
        "price": last_close,
        "metrics": {
            "reference_price": round(reference_price, 4),
            "bars_checked": int(len(data)),
            "first_bar_at": data.index[0].isoformat(),
            "last_bar_at": data.index[-1].isoformat(),
            "days_observed": round(elapsed_days, 2),
            "max_high": round(max_high, 4),
            "min_low": round(min_low, 4),
            "max_markout_pct": round((max_high / reference_price - 1.0) * 100.0, 2),
            "max_drawdown_pct": round((min_low / reference_price - 1.0) * 100.0, 2),
            "last_markout_pct": round((last_close / reference_price - 1.0) * 100.0, 2),
        },
    }


def _outcome_for_classification(classification: str) -> str | None:
    return {
        "STOP_HIT": "result_loss",
        "TP1_HIT": "result_win",
        "AMBIGUOUS_SAME_BAR": "unresolved",
        "HORIZON_EXPIRED": "expired",
        "SESSION_EXPIRED": "expired",
    }.get(classification)


def _signal_evidence(row: Any) -> dict[str, Any]:
    payload = _payload(row)
    review = payload.get("ai_review") or {}
    return {
        "setup_type": row["setup_type"],
        "rule_score": row["score"],
        "direction": trade_replay._direction(row),
        "market_event": review.get("market_event") or {},
        "event_check": (review.get("decision_trace") or {}).get("event_check")
        or review.get("event_check") or {},
        "trade_construction": review.get("trade_construction") or {},
        "final_review": payload.get("final_review") or {},
    }


def _rows_since(rows: list[Any], *, timestamp_field: str,
                since: datetime) -> list[Any]:
    """Filter mixed legacy timestamp formats by the instant, never lexically.

    Older MEXC/manual rows legitimately carry an explicit local offset while
    scheduler rows use UTC.  SQLite string comparison would therefore move a
    valid same-day item outside a report window.
    """
    return [
        row for row in rows
        if (stamp := _as_utc(row[timestamp_field])) is not None and stamp >= since
    ]


def _direct_rows(conn, since: datetime) -> list[Any]:
    rows = conn.execute(
        """SELECT * FROM trade_signals
           WHERE mode='speculative' AND sent_to_telegram=1
             AND action IN ('buy','send','partial')
             AND entry_price IS NOT NULL AND stop_price IS NOT NULL
             AND target_prices_json IS NOT NULL
           ORDER BY id ASC""",
    ).fetchall()
    return _rows_since(rows, timestamp_field="created_at_utc", since=since)


def _opportunity_rows(conn, since: datetime) -> list[Any]:
    rows = conn.execute(
        """SELECT * FROM trade_signals
           WHERE mode='opportunity' AND sent_to_telegram=1
             AND entry_price IS NOT NULL
           ORDER BY id ASC""",
    ).fetchall()
    return _rows_since(rows, timestamp_field="created_at_utc", since=since)


def _opportunity_evidence(row: Any) -> dict[str, Any]:
    payload = _payload(row)
    review = payload.get("ai_review") or {}
    opportunity = review.get("opportunity_v2") or {}
    expectation = opportunity.get("expectation_change") or {}
    business = expectation.get("business_change") or {}
    safety = review.get("capital_safety") or {}
    completeness = opportunity.get("research_completeness") or {}
    return {
        "action": row["action"],
        "zero_capital": True,
        "opportunity_quality": opportunity.get("opportunity_quality") or row["score"],
        "timing": opportunity.get("current_entry_timing"),
        "timing_confidence": opportunity.get("timing_confidence"),
        "research_completeness": completeness.get("score"),
        "research_confidence": completeness.get("confidence"),
        "discovery_priority": business.get("discovery_priority"),
        "discovery_confidence": business.get("discovery_confidence"),
        "primary_trigger": business.get("primary_trigger"),
        "capital_confidence": safety.get("overall_opportunity_confidence"),
        "capital_missing_requirements": list(safety.get("missing_requirements") or []),
        "fresh_news_catalyst": (review.get("source_quality") or {}).get("fresh_news_catalyst"),
    }


def _audit_opportunity(conn, row: Any, *, point: datetime, persist: bool) -> dict[str, Any]:
    reference = _as_utc(row["created_at_utc"])
    ticker = str(row["ticker"]).upper()
    if reference is None or float(row["entry_price"] or 0.0) <= 0:
        result = {
            "classification": "OPPORTUNITY_MARKOUT_UNAVAILABLE",
            "measurement_quality": "INVALID_REFERENCE_PRICE", "metrics": {},
        }
    else:
        try:
            bars = _download_history(
                ticker, reference - timedelta(days=1), min(point, reference + timedelta(days=22)), "1d",
            )
            result = evaluate_opportunity_markout(
                reference_price=float(row["entry_price"]), bars=bars, reference_at=reference,
            )
        except Exception as exc:
            result = {
                "classification": "OPPORTUNITY_MARKOUT_UNAVAILABLE",
                "measurement_quality": "HISTORY_FETCH_FAILED",
                "metrics": {"error": str(exc)},
            }
    record = {
        "signal_id": int(row["id"]), "ticker": ticker, "created_at_utc": row["created_at_utc"],
        "classification": result["classification"],
        "measurement_quality": result["measurement_quality"],
        "terminal_at": result.get("timestamp"), "terminal_price": result.get("price"),
        "metrics": result.get("metrics") or {}, "evidence": _opportunity_evidence(row),
    }
    if persist:
        db.save_signal_quality_audit(
            conn, signal_id=record["signal_id"], audit_version=AUDIT_VERSION,
            mode="OPPORTUNITY", classification=record["classification"],
            measurement_quality=record["measurement_quality"], metrics=record["metrics"],
            evidence=record["evidence"],
        )
    return record


def _coverage_summary(conn, since: datetime) -> dict[str, Any]:
    signal_rows = _rows_since(
        conn.execute(
            "SELECT mode, action, created_at_utc FROM trade_signals ORDER BY id ASC"
        ).fetchall(),
        timestamp_field="created_at_utc", since=since,
    )
    signal_counts: dict[tuple[str, str], int] = {}
    for row in signal_rows:
        key = (str(row["mode"]), str(row["action"]))
        signal_counts[key] = signal_counts.get(key, 0) + 1
    watch_rows = _rows_since(
        conn.execute(
            "SELECT status, created_at FROM armed_watch WHERE mode='speculative' ORDER BY id ASC"
        ).fetchall(),
        timestamp_field="created_at", since=since,
    )
    watch_counts: dict[str, int] = {}
    for row in watch_rows:
        status = str(row["status"])
        watch_counts[status] = watch_counts.get(status, 0) + 1
    return {
        "signals_by_mode_action": [
            {"mode": mode, "action": action, "n": count}
            for (mode, action), count in sorted(signal_counts.items())
        ],
        "speculative_watches_by_status": [
            {"status": status, "n": count}
            for status, count in sorted(watch_counts.items())
        ],
    }


def _triggered_watch_rows(conn, since: datetime) -> list[Any]:
    rows = conn.execute(
        """SELECT * FROM armed_watch
           WHERE mode='speculative' AND status='TRIGGERED'
             AND triggered_at IS NOT NULL
           ORDER BY id ASC""",
    ).fetchall()
    return _rows_since(rows, timestamp_field="triggered_at", since=since)


def _hypothetical_watch_rows(conn, since: datetime) -> list[Any]:
    rows = conn.execute(
        """SELECT * FROM armed_watch
           WHERE mode='speculative' AND triggered_at IS NULL
             AND status IN ('WATCHING','EVENT_BLOCKED','LEVELS_STALE',
                            'READY_FOR_RECALCULATION','EXPIRED','ACTIVE')
           ORDER BY id ASC""",
    ).fetchall()
    return _rows_since(rows, timestamp_field="created_at", since=since)


def _candidate_watch_plan(row: Any) -> dict[str, Any] | None:
    conditions = _conditions(row)
    validation = conditions.get("validation") or {}
    trade = conditions.get("trade") or {}
    technical = conditions.get("technical_setup_v2") or {}
    try:
        stop = float(row["stop_level"])
        targets = [float(value) for value in json.loads(row["targets_json"] or "[]")]
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    entries: list[tuple[str, float]] = []
    for name, field in (("preferred", "preferred_entry"),
                        ("confirmation", "confirmation_entry")):
        try:
            value = float(row[field])
        except (TypeError, ValueError):
            continue
        if value > 0:
            entries.append((name, value))
    if stop <= 0 or not targets or not entries:
        return None
    return {
        "entry": entries[0][1], "entries": entries, "stop": stop,
        "targets": targets,
        "direction": str(
            trade.get("direction") or technical.get("direction") or "long"
        ).lower(),
        "origin": str(conditions.get("origin") or "unknown"),
        "watch_stage": str(validation.get("watch_stage") or "REVIEWED").upper(),
        "confirmation_only": str(
            ((validation.get("entry_confirmation_policy") or {}).get("mode")) or ""
        ).upper() == "CONFIRMATION_ONLY",
        "analysis_ticker": str(validation.get("analysis_ticker") or "").upper() or None,
        "execution_scale": validation.get("execution_scale"),
    }


def _first_entry_touch(plan: dict[str, Any], bars: pd.DataFrame,
                       reference: datetime, expiry: datetime | None) -> dict[str, Any] | None:
    data = _normalise_history(bars)
    data = data[data.index > reference.astimezone(UTC)]
    if expiry is not None:
        data = data[data.index <= expiry.astimezone(UTC)]
    entries = list(plan.get("entries") or [])
    if plan.get("confirmation_only"):
        entries = [row for row in entries if row[0] == "confirmation"]
    short = str(plan.get("direction") or "long").lower() == "short"
    for timestamp, bar in data.iterrows():
        high, low = float(bar["high"]), float(bar["low"])
        touched = [
            (name, price) for name, price in entries
            if low <= float(price) <= high
        ]
        if not touched:
            continue
        # When both levels trade inside one OHLC bar, order is unknowable.
        # Prefer no result over silently granting the better entry.
        if len(touched) > 1:
            return {
                "ambiguous": True, "timestamp": timestamp.to_pydatetime(),
                "entries": touched,
            }
        name, price = touched[0]
        return {
            "ambiguous": False, "timestamp": timestamp.to_pydatetime(),
            "entry_kind": name, "entry": float(price), "short": short,
        }
    return None


def _audit_hypothetical_watch(conn, row: Any, *, point: datetime,
                              persist: bool) -> dict[str, Any]:
    ticker = str(row["ticker"]).upper()
    plan = _candidate_watch_plan(row)
    reference = _as_utc(row["created_at"])
    expiry = _as_utc(row["expires_at"])
    base = {
        "watch_id": int(row["id"]), "ticker": ticker,
        "created_at": row["created_at"], "status": row["status"],
    }
    if plan is None or reference is None:
        return {
            **base, "classification": "HYPOTHETICAL_PLAN_UNAVAILABLE",
            "measurement_quality": "NO_VALIDATED_PLAN", "metrics": {},
            "evidence": {"watch_status": row["status"]},
        }
    replay_plan, normalization = _underlying_plan(plan, ticker)
    if normalization.get("status") == "UNAVAILABLE":
        return {
            **base, "classification": "HYPOTHETICAL_NORMALIZATION_UNAVAILABLE",
            "measurement_quality": "UNVERIFIABLE_EXECUTION_SCALE", "metrics": {},
            "evidence": {"normalization": normalization},
        }
    analysis_ticker = str(
        replay_plan.get("analysis_ticker")
        or mexc_stock_futures.underlying_from_ticker(ticker)
    ).upper()
    try:
        bars = _download_history(
            analysis_ticker, reference - timedelta(hours=1),
            min(point, (expiry or reference + timedelta(days=22)) + timedelta(days=1)),
            "15m",
        )
        if not _proxy_scale_is_plausible(replay_plan, bars, normalization):
            return {
                **base, "analysis_ticker": analysis_ticker,
                "classification": "HYPOTHETICAL_NORMALIZATION_UNAVAILABLE",
                "measurement_quality": "UNVERIFIABLE_EXECUTION_SCALE",
                "metrics": {}, "evidence": {"normalization": normalization},
            }
        touch = _first_entry_touch(replay_plan, bars, reference, expiry)
        if touch is None:
            classification = (
                "HYPOTHETICAL_NOT_ACTIVATED"
                if expiry is not None and point >= expiry else "HYPOTHETICAL_PENDING"
            )
            result = {
                "classification": classification,
                "measurement_quality": "HYPOTHETICAL_LEVEL_TOUCH_15M_OHLC",
                "metrics": {},
            }
        elif touch.get("ambiguous"):
            result = {
                "classification": "HYPOTHETICAL_ENTRY_AMBIGUOUS_SAME_BAR",
                "measurement_quality": "AMBIGUOUS_OHLC_BAR",
                "timestamp": touch["timestamp"].isoformat(),
                "metrics": {"entries": touch["entries"]},
            }
        else:
            path = evaluate_ohlc_path(
                entry_price=float(touch["entry"]), stop_price=float(replay_plan["stop"]),
                target_prices=list(replay_plan["targets"]),
                direction=str(replay_plan["direction"]), bars=bars,
                reference_at=touch["timestamp"], horizon_days=20,
                expires_at=expiry, observation_end=point,
            )
            result = {
                **path,
                "classification": "HYPOTHETICAL_" + str(path["classification"]),
                "measurement_quality": (
                    "HYPOTHETICAL_UNDERLYING_PROXY_" + str(path["measurement_quality"])
                ),
            }
            result.setdefault("metrics", {}).update({
                "activation_at": touch["timestamp"].isoformat(),
                "entry_kind": touch["entry_kind"],
            })
    except Exception as exc:
        result = {
            "classification": "HYPOTHETICAL_HISTORY_UNAVAILABLE",
            "measurement_quality": "HISTORY_FETCH_FAILED",
            "metrics": {"error": str(exc)},
        }
    record = {
        **base, "analysis_ticker": analysis_ticker,
        "classification": result["classification"],
        "measurement_quality": result["measurement_quality"],
        "terminal_at": result.get("timestamp"), "terminal_price": result.get("price"),
        "metrics": result.get("metrics") or {},
        "evidence": {
            "hypothetical_only": True,
            "watch_stage": plan.get("watch_stage"),
            "origin": plan.get("origin"),
            "normalization": normalization,
            "note": "level-touch replay is not a claim that live confirmation or a fill occurred",
        },
    }
    if persist:
        db.save_armed_watch_quality_audit(
            conn, watch_id=record["watch_id"], audit_version=AUDIT_VERSION,
            classification=record["classification"],
            measurement_quality=record["measurement_quality"],
            metrics=record["metrics"], evidence=record["evidence"],
        )
    return record


def _watch_plan(row: Any) -> dict[str, Any] | None:
    conditions = _conditions(row)
    plan = conditions.get("activation_plan") or {}
    try:
        entry = float(plan["entry"])
        stop = float(plan["stop"])
        targets = [float(value) for value in plan.get("targets") or []]
    except (KeyError, TypeError, ValueError):
        return None
    if entry <= 0 or stop <= 0 or not targets:
        return None
    trade = conditions.get("trade") or {}
    validation = conditions.get("validation") or {}
    return {
        "entry": entry, "stop": stop, "targets": targets,
        "direction": str(plan.get("direction") or trade.get("direction") or "long").lower(),
        "source": str(plan.get("source") or "stored_structure"),
        "origin": str(conditions.get("origin") or "unknown"),
        "watch_stage": str(validation.get("watch_stage") or "REVIEWED").upper(),
        "analysis_ticker": str(validation.get("analysis_ticker") or "").upper() or None,
        "execution_scale": (
            validation.get("execution_scale")
            or ((validation.get("data_integrity_audit") or {}).get("execution_scale"))
        ),
        "plan": plan,
    }


def _underlying_plan(plan: dict[str, Any], ticker: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert MEXC execution levels back to the listed security for replay."""
    if not mexc_stock_futures.is_mexc_stock_future(ticker):
        return dict(plan), {"status": "NOT_REQUIRED", "scale": 1.0}
    raw_scale = plan.get("execution_scale")
    try:
        scale = float(raw_scale if raw_scale is not None else 1.0)
    except (TypeError, ValueError):
        scale = 0.0
    if not 0 < scale < 10_000:
        return dict(plan), {
            "status": "UNAVAILABLE", "scale": None,
            "reason": "stored MEXC execution scale is invalid",
        }
    normalized = dict(plan)
    normalized["entry"] = float(plan["entry"]) / scale
    if plan.get("entries"):
        normalized["entries"] = [
            (name, float(value) / scale) for name, value in plan["entries"]
        ]
    normalized["stop"] = float(plan["stop"]) / scale
    normalized["targets"] = [float(value) / scale for value in plan["targets"]]
    return normalized, {
        "status": (
            "ASSUMED_PARITY" if raw_scale is None else
            "NORMALIZED" if abs(scale - 1.0) > 0.01 else "PARITY_PROXY"
        ),
        "scale": round(scale, 10),
        "analysis_ticker": plan.get("analysis_ticker")
        or mexc_stock_futures.underlying_from_ticker(ticker),
    }


def _proxy_scale_is_plausible(plan: dict[str, Any], bars: pd.DataFrame,
                              normalization: dict[str, Any]) -> bool:
    """Reject an old assumed-parity replay when price scales clearly differ."""
    if normalization.get("status") != "ASSUMED_PARITY":
        return True
    data = _normalise_history(bars)
    if data.empty:
        return True
    proxy = float(data["close"].iloc[0])
    entry = float(plan.get("entry") or 0.0)
    if proxy <= 0 or entry <= 0:
        return False
    ratio = entry / proxy
    normalization["observed_entry_to_proxy_ratio"] = round(ratio, 4)
    return 0.5 <= ratio <= 2.0


def _audit_triggered_watch(conn, row: Any, *, point: datetime, persist: bool) -> dict[str, Any]:
    plan = _watch_plan(row)
    ticker = str(row["ticker"]).upper()
    reference = _as_utc(row["triggered_at"])
    if not _has_explicit_offset(row["triggered_at"]):
        result = {
            "watch_id": int(row["id"]), "ticker": ticker,
            "classification": "TRIGGER_TIMESTAMP_UNCERTAIN",
            "measurement_quality": "UNVERIFIABLE_HISTORICAL_TIMESTAMP", "metrics": {},
            "evidence": {
                "status": row["status"], "triggered_at": row["triggered_at"],
                "reason": "legacy trigger timestamp has no UTC offset",
            },
        }
    elif plan is None or reference is None:
        result = {
            "watch_id": int(row["id"]), "ticker": ticker,
            "classification": "WATCH_PLAN_UNAVAILABLE",
            "measurement_quality": "NO_VALIDATED_PLAN", "metrics": {},
            "evidence": {"status": row["status"]},
        }
    else:
        replay_plan, normalization = _underlying_plan(plan, ticker)
        analysis_ticker = str(
            replay_plan.get("analysis_ticker")
            or mexc_stock_futures.underlying_from_ticker(ticker)
        ).upper()
        if normalization.get("status") == "UNAVAILABLE":
            result = {
                "watch_id": int(row["id"]), "ticker": ticker,
                "analysis_ticker": analysis_ticker,
                "classification": "NORMALIZATION_UNAVAILABLE",
                "measurement_quality": "UNVERIFIABLE_EXECUTION_SCALE",
                "metrics": {}, "evidence": normalization,
            }
            if persist:
                db.save_armed_watch_quality_audit(
                    conn, watch_id=result["watch_id"], audit_version=AUDIT_VERSION,
                    classification=result["classification"],
                    measurement_quality=result["measurement_quality"],
                    metrics=result["metrics"], evidence=result["evidence"],
                )
            return result
        try:
            bars = _download_history(
                analysis_ticker, reference - timedelta(hours=1),
                min(point, reference + timedelta(days=22)), "15m",
            )
            if not _proxy_scale_is_plausible(replay_plan, bars, normalization):
                path = {
                    "classification": "NORMALIZATION_UNAVAILABLE",
                    "measurement_quality": "UNVERIFIABLE_EXECUTION_SCALE",
                    "metrics": {},
                }
            else:
                path = evaluate_ohlc_path(
                    entry_price=replay_plan["entry"], stop_price=replay_plan["stop"],
                    target_prices=replay_plan["targets"], direction=replay_plan["direction"],
                    bars=bars, reference_at=reference, horizon_days=20,
                    observation_end=point,
                )
        except Exception as exc:
            path = {
                "classification": "HISTORY_UNAVAILABLE",
                "measurement_quality": "HISTORY_FETCH_FAILED",
                "metrics": {"error": str(exc)},
            }
        result = {
            "watch_id": int(row["id"]), "ticker": ticker,
            "analysis_ticker": analysis_ticker,
            "classification": path["classification"],
            "measurement_quality": (
                "UNDERLYING_PROXY_" + str(path["measurement_quality"])
            ),
            "terminal_at": path.get("timestamp"), "terminal_price": path.get("price"),
            "metrics": path.get("metrics") or {},
            "evidence": {
                "watch_status": row["status"], "triggered_at": row["triggered_at"],
                "origin": plan["origin"], "activation_plan_source": plan["source"],
                "direction": plan["direction"], "execution_note": (
                    "underlying equity OHLC proxy; MEXC contract fills, funding, and basis are not inferred"
                ),
                "normalization": normalization,
            },
        }
    if persist:
        db.save_armed_watch_quality_audit(
            conn, watch_id=result["watch_id"], audit_version=AUDIT_VERSION,
            classification=result["classification"],
            measurement_quality=result["measurement_quality"],
            metrics=result["metrics"], evidence=result["evidence"],
        )
    return result


def run(conn, *, days: int = 14, persist: bool = True,
        now: datetime | None = None,
        include_speculative: bool = True) -> dict[str, Any]:
    """Audit all direct speculative entries in a bounded recent window."""
    point = (now or datetime.now(UTC)).astimezone(UTC)
    since = point - timedelta(days=max(int(days), 1))
    since_iso = since.isoformat(timespec="seconds")
    records: list[dict[str, Any]] = []
    for row in (_direct_rows(conn, since) if include_speculative else []):
        reference = _as_utc(row["created_at_utc"])
        if reference is None:
            continue
        ticker, price_source = trade_replay._analysis_ticker(row)
        horizon_days = 20 if _lane(row) == "SWING" else 7
        expires_at, expiry_classification = _signal_expiry(row, reference)
        try:
            bars = _download_history(
                ticker, reference - timedelta(hours=1),
                min(point, reference + timedelta(days=horizon_days + 2)), "15m",
            )
            result = evaluate_ohlc_path(
                entry_price=float(row["entry_price"]), stop_price=float(row["stop_price"]),
                target_prices=_targets(row), direction=trade_replay._direction(row),
                bars=bars, reference_at=reference, horizon_days=horizon_days,
                expires_at=expires_at, observation_end=point,
                expiry_classification=expiry_classification,
            )
        except Exception as exc:
            result = {
                "classification": "HISTORY_UNAVAILABLE",
                "measurement_quality": "HISTORY_FETCH_FAILED",
                "metrics": {"error": str(exc)},
            }
        evidence = _signal_evidence(row)
        record = {
            "signal_id": int(row["id"]), "ticker": row["ticker"],
            "analysis_ticker": ticker, "price_source": price_source,
            "mode": _lane(row), "created_at_utc": row["created_at_utc"],
            "classification": result["classification"],
            "measurement_quality": result["measurement_quality"],
            "terminal_at": result.get("timestamp"), "terminal_price": result.get("price"),
            "metrics": result.get("metrics") or {}, "evidence": evidence,
        }
        records.append(record)
        if persist:
            db.save_signal_quality_audit(
                conn, signal_id=record["signal_id"], audit_version=AUDIT_VERSION,
                mode=record["mode"], classification=record["classification"],
                measurement_quality=record["measurement_quality"],
                metrics=record["metrics"], evidence=record["evidence"],
            )
            outcome = _outcome_for_classification(record["classification"])
            if outcome:
                db.set_trade_signal_model_outcome(
                    conn, signal_id=record["signal_id"], outcome=outcome,
                    reason="historical OHLC quality audit; no order or fill is implied",
                    observed_at_utc=str(record.get("terminal_at") or point.isoformat()),
                    observed_price=record.get("terminal_price"),
                    measurement_quality=record["measurement_quality"],
                    source="signal_quality_audit",
                    payload={"audit_version": AUDIT_VERSION, "metrics": record["metrics"]},
                )
    watch_records = [
        _audit_triggered_watch(conn, row, point=point, persist=persist)
        for row in (_triggered_watch_rows(conn, since) if include_speculative else [])
    ]
    hypothetical_watch_records = [
        _audit_hypothetical_watch(conn, row, point=point, persist=persist)
        for row in (_hypothetical_watch_rows(conn, since) if include_speculative else [])
    ]
    opportunity_records = [
        _audit_opportunity(conn, row, point=point, persist=persist)
        for row in _opportunity_rows(conn, since)
    ]
    by_classification: dict[str, int] = {}
    for record in records:
        by_classification[record["classification"]] = (
            by_classification.get(record["classification"], 0) + 1
        )
    hypothetical_by_classification: dict[str, int] = {}
    for record in hypothetical_watch_records:
        key = str(record["classification"])
        hypothetical_by_classification[key] = hypothetical_by_classification.get(key, 0) + 1
    return {
        "audit_version": AUDIT_VERSION,
        "as_of": point.isoformat(timespec="seconds"),
        "since": since_iso,
        "direct_entries_checked": len(records),
        "by_classification": by_classification,
        "records": records,
        "triggered_watches_checked": len(watch_records),
        "watch_records": watch_records,
        "hypothetical_watches_checked": len(hypothetical_watch_records),
        "hypothetical_watch_records": hypothetical_watch_records,
        "hypothetical_by_classification": hypothetical_by_classification,
        "opportunity_candidates_checked": len(opportunity_records),
        "opportunity_records": opportunity_records,
        "coverage": _coverage_summary(conn, since),
        "automatic_trades": 0,
    }


def render(report: dict[str, Any]) -> str:
    lines = [
        f"Signal quality audit {report['audit_version']} ({report['since']} to {report['as_of']})",
        f"Direct entries checked: {report['direct_entries_checked']}",
        "Historical OHLC classification: " + (
            ", ".join(f"{key}={value}" for key, value in report["by_classification"].items())
            or "none"
        ),
    ]
    for item in report["records"]:
        metrics = item["metrics"]
        lines.append(
            f"#{item['signal_id']} {item['ticker']} {item['mode']}: {item['classification']} "
            f"| MFE {metrics.get('mfe_pct', 'n/a')}% / MAE {metrics.get('mae_pct', 'n/a')}%"
        )
    for item in report["watch_records"]:
        metrics = item["metrics"]
        lines.append(
            f"Watch #{item['watch_id']} {item['ticker']} SWING: {item['classification']} "
            f"| MFE {metrics.get('mfe_pct', 'n/a')}% / MAE {metrics.get('mae_pct', 'n/a')}%"
        )
    lines.append(
        f"Untriggered watches replayed hypothetically: "
        f"{report.get('hypothetical_watches_checked', 0)}"
    )
    hypothetical_counts = report.get("hypothetical_by_classification") or {}
    if hypothetical_counts:
        lines.append("Hypothetical watch outcomes: " + ", ".join(
            f"{key}={value}" for key, value in sorted(hypothetical_counts.items())
        ))
    lines.append(f"Opportunity research markouts checked: {report['opportunity_candidates_checked']}")
    for item in report["opportunity_records"]:
        metrics = item["metrics"]
        lines.append(
            f"#{item['signal_id']} {item['ticker']} OPPORTUNITY: {item['classification']} "
            f"| last {metrics.get('last_markout_pct', 'n/a')}% "
            f"/ max {metrics.get('max_markout_pct', 'n/a')}%"
        )
    coverage = report["coverage"]
    lines.append("All proposal states: " + ", ".join(
        f"{row['mode']}:{row['action']}={row['n']}"
        for row in coverage["signals_by_mode_action"]
    ))
    lines.append("Speculative Watch states: " + ", ".join(
        f"{row['status']}={row['n']}"
        for row in coverage["speculative_watches_by_status"]
    ))
    lines.append("Automatic trades: 0 | Historical path is a model audit, not a fill record.")
    return "\n".join(lines)
