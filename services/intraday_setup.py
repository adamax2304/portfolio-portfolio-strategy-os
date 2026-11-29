"""Shared deterministic intraday mechanics for automatic and manual spec.

The module is intentionally network-free.  Callers fetch one canonical 5m
frame, then both auto selection, spec-consult, and Armed Watch use these pure
calculations.  News is accepted only as event/risk context.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any

import pandas as pd

SETUPS = {
    "MOMENTUM_BREAKOUT", "PULLBACK_CONTINUATION", "VWAP_RECLAIM",
    "MEAN_REVERSION", "OPENING_RANGE_BREAKOUT", "LEVEL_REVERSAL",
}

TECHNICAL_SPEC = "TECHNICAL_SPEC"
EVENT_SPEC = "EVENT_SPEC"


def _number(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _normalise_frame(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or getattr(frame, "empty", True):
        return pd.DataFrame()
    data = frame.copy()
    data.columns = [str(column).lower() for column in data.columns]
    if not isinstance(data.index, pd.DatetimeIndex):
        for column in ("timestamp", "datetime", "date"):
            if column in data.columns:
                parsed = pd.to_datetime(data.pop(column), utc=True, errors="coerce")
                data.index = parsed
                data = data[~data.index.isna()]
                break
    if "close" not in data.columns:
        return pd.DataFrame()
    for column in ("open", "high", "low", "volume"):
        if column not in data.columns:
            data[column] = data["close"] if column != "volume" else 0.0
    data = data[["open", "high", "low", "close", "volume"]].apply(
        pd.to_numeric, errors="coerce"
    ).dropna(subset=["close"])
    if not isinstance(data.index, pd.DatetimeIndex):
        return pd.DataFrame()
    data = data.sort_index()
    if data.index.tz is None:
        data.index = data.index.tz_localize("America/New_York")
    else:
        data.index = data.index.tz_convert("America/New_York")
    return data.between_time("09:30", "16:00", inclusive="left")


def _sessions(frame: pd.DataFrame) -> list[pd.DataFrame]:
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return []
    return [part for _, part in frame.groupby(frame.index.date) if not part.empty]


def time_of_day_rvol(frame: pd.DataFrame | None, *, min_sessions: int = 3) -> dict[str, Any]:
    data = _normalise_frame(frame)
    sessions = _sessions(data)
    if len(sessions) < min_sessions + 1:
        return {
            "value": None, "status": "UNAVAILABLE", "source": "intraday_5m",
            "timestamp": data.index[-1].isoformat() if not data.empty else None,
            "age": None, "freshness": "UNAVAILABLE", "fallback": False,
            "confidence": "LOW", "comparison_sessions": max(len(sessions) - 1, 0),
            "reason": f"need {min_sessions} comparable prior sessions",
        }
    current = sessions[-1]
    prior = sessions[:-1]
    ordinal = len(current) - 1
    current_cumulative = float(current["volume"].fillna(0).sum())
    comparisons = []
    for session in prior:
        if len(session) <= ordinal:
            continue
        comparisons.append(float(session["volume"].iloc[:ordinal + 1].fillna(0).sum()))
    comparisons = [value for value in comparisons if value > 0]
    if len(comparisons) < min_sessions:
        return {
            "value": None, "status": "UNAVAILABLE", "source": "intraday_5m",
            "timestamp": current.index[-1].isoformat(), "age": None,
            "freshness": "UNAVAILABLE", "fallback": False, "confidence": "LOW",
            "comparison_sessions": len(comparisons),
            "reason": "insufficient same-minute historical volume",
        }
    value = current_cumulative / (sum(comparisons) / len(comparisons))
    return {
        "value": round(value, 3), "status": "AVAILABLE", "source": "intraday_5m",
        "timestamp": current.index[-1].isoformat(), "age": 0,
        "freshness": "FRESH", "fallback": False,
        "confidence": "HIGH" if len(comparisons) >= 10 else "MEDIUM",
        "comparison_sessions": len(comparisons),
        "current_cumulative_volume": current_cumulative,
        "historical_same_minute_average": round(sum(comparisons) / len(comparisons), 2),
        "minute_of_session": ordinal * 5,
    }


def session_vwap(frame: pd.DataFrame | None) -> dict[str, Any]:
    data = _normalise_frame(frame)
    sessions = _sessions(data)
    if not sessions:
        return _metric_unavailable("session VWAP requires regular-session bars")
    current = sessions[-1]
    volume = current["volume"].fillna(0)
    total = float(volume.sum())
    if total <= 0:
        return _metric_unavailable("session volume is unavailable")
    typical = (current["high"] + current["low"] + current["close"]) / 3.0
    value = float((typical * volume).sum() / total)
    return _metric(value, current.index[-1], "intraday_5m")


def anchored_vwap(frame: pd.DataFrame | None, *, anchor: Any = None) -> dict[str, Any]:
    data = _normalise_frame(frame)
    if data.empty:
        return _metric_unavailable("AVWAP requires intraday bars")
    if anchor is None:
        sessions = _sessions(data)
        current = sessions[-1]
        previous_close = float(sessions[-2]["close"].iloc[-1]) if len(sessions) > 1 else None
        gap_pct = ((float(current["open"].iloc[0]) / previous_close - 1.0) * 100.0
                   if previous_close else 0.0)
        anchored = current if abs(gap_pct) >= 2.0 else data.iloc[max(0, len(data) - 78):]
        anchor_kind = "major_gap" if abs(gap_pct) >= 2.0 else "recent_session"
    else:
        try:
            stamp = pd.Timestamp(anchor)
            if stamp.tzinfo is None:
                stamp = stamp.tz_localize("America/New_York")
            else:
                stamp = stamp.tz_convert("America/New_York")
            anchored = data[data.index >= stamp]
        except Exception:
            return _metric_unavailable("invalid AVWAP anchor")
        anchor_kind = "explicit_event"
    if anchored.empty or float(anchored["volume"].fillna(0).sum()) <= 0:
        return _metric_unavailable("no volume after AVWAP anchor")
    typical = (anchored["high"] + anchored["low"] + anchored["close"]) / 3.0
    volume = anchored["volume"].fillna(0)
    value = float((typical * volume).sum() / float(volume.sum()))
    result = _metric(value, anchored.index[-1], "intraday_5m")
    result.update({"anchor": anchored.index[0].isoformat(), "anchor_kind": anchor_kind})
    return result


def opening_ranges(frame: pd.DataFrame | None) -> dict[str, Any]:
    data = _normalise_frame(frame)
    sessions = _sessions(data)
    if not sessions:
        return {name: _range_unavailable() for name in ("OR5", "OR15", "OR30")}
    current = sessions[-1]
    output = {}
    for name, bars in (("OR5", 1), ("OR15", 3), ("OR30", 6)):
        sample = current.iloc[:bars]
        if len(sample) < bars:
            output[name] = _range_unavailable()
            continue
        high = float(sample["high"].max())
        low = float(sample["low"].min())
        output[name] = {
            "high": round(high, 6), "low": round(low, 6),
            "range_pct": round((high / low - 1.0) * 100.0, 3) if low else None,
            "volume": float(sample["volume"].fillna(0).sum()),
            "status": "AVAILABLE", "source": "intraday_5m",
            "timestamp": sample.index[-1].isoformat(), "freshness": "FRESH",
            "fallback": False, "confidence": "HIGH",
        }
    return output


def strong_level_map(frame: pd.DataFrame | None, *, atr: float | None = None,
                     opening: dict[str, Any] | None = None,
                     vwap: dict[str, Any] | None = None,
                     avwap: dict[str, Any] | None = None,
                     cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Build explainable, point-in-time levels from already available bars.

    Dynamic VWAPs are confluence only.  A tradable reversal still needs an
    independently established session/hour/day level; this prevents a moving
    average from becoming a supposedly "strong" level by itself.
    """
    settings = cfg or {}
    data = _normalise_frame(frame)
    sessions = _sessions(data)
    if len(sessions) < 2:
        return []
    completed = sessions[:-1]
    candidates: list[dict[str, Any]] = []

    def add(price: Any, role: str, source: str, timeframe: str, strength: float,
            timestamp: Any, *, primary: bool = True) -> None:
        value = _number(price)
        if value is None or value <= 0:
            return
        candidates.append({
            "price": value, "role": role, "source": source,
            "timeframe": timeframe, "base_strength": strength,
            "timestamp": timestamp.isoformat() if hasattr(timestamp, "isoformat") else str(timestamp),
            "primary": primary,
        })

    previous = completed[-1]
    add(previous["low"].min(), "support", "PREVIOUS_DAY_LOW", "1D", 74,
        previous.index[-1])
    add(previous["high"].max(), "resistance", "PREVIOUS_DAY_HIGH", "1D", 74,
        previous.index[-1])

    daily_rows = []
    for session in completed:
        daily_rows.append({
            "timestamp": session.index[-1], "high": float(session["high"].max()),
            "low": float(session["low"].min()), "close": float(session["close"].iloc[-1]),
        })
    daily = pd.DataFrame(daily_rows)
    if len(daily) >= 3:
        for index in range(1, len(daily) - 1):
            row = daily.iloc[index]
            age = len(daily) - 1 - index
            strength = max(70.0, 84.0 - max(age - 2, 0) * 1.5)
            if row["low"] <= daily.iloc[index - 1]["low"] and row["low"] <= daily.iloc[index + 1]["low"]:
                add(row["low"], "support", "DAILY_SWING_LOW", "1D", strength,
                    row["timestamp"])
            if row["high"] >= daily.iloc[index - 1]["high"] and row["high"] >= daily.iloc[index + 1]["high"]:
                add(row["high"], "resistance", "DAILY_SWING_HIGH", "1D", strength,
                    row["timestamp"])
    if len(daily) >= 5:
        recent = daily.tail(5)
        add(recent["low"].min(), "support", "PRIOR_WEEK_LOW", "1D", 76,
            recent.iloc[-1]["timestamp"])
        add(recent["high"].max(), "resistance", "PRIOR_WEEK_HIGH", "1D", 76,
            recent.iloc[-1]["timestamp"])

    hourly_parts: list[pd.DataFrame] = []
    for session in completed[-10:]:
        bars = session.resample("60min", origin="start_day").agg({
            "open": "first", "high": "max", "low": "min",
            "close": "last", "volume": "sum",
        }).dropna(subset=["close"])
        hourly_parts.append(bars)
    hourly = pd.concat(hourly_parts).sort_index() if hourly_parts else pd.DataFrame()
    if len(hourly) >= 5:
        sample = hourly.tail(int(settings.get("level_hourly_lookback_bars", 40)))
        for index in range(1, len(sample) - 1):
            row = sample.iloc[index]
            if row["low"] <= sample.iloc[index - 1]["low"] and row["low"] <= sample.iloc[index + 1]["low"]:
                add(row["low"], "support", "HOURLY_SWING_LOW", "1H", 66,
                    sample.index[index])
            if row["high"] >= sample.iloc[index - 1]["high"] and row["high"] >= sample.iloc[index + 1]["high"]:
                add(row["high"], "resistance", "HOURLY_SWING_HIGH", "1H", 66,
                    sample.index[index])

    opening = opening or {}
    or15 = opening.get("OR15") or {}
    add(or15.get("low"), "support", "OPENING_RANGE_LOW", "15m", 58,
        or15.get("timestamp"))
    add(or15.get("high"), "resistance", "OPENING_RANGE_HIGH", "15m", 58,
        or15.get("timestamp"))
    add((vwap or {}).get("value"), "both", "SESSION_VWAP", "5m", 48,
        (vwap or {}).get("timestamp"), primary=False)
    add((avwap or {}).get("value"), "both", "ANCHORED_VWAP", "5m", 56,
        (avwap or {}).get("timestamp"), primary=False)

    if not candidates:
        return []
    reference_atr = _number(atr) or _intraday_atr(data) or 0.0
    merge_pct = float(settings.get("level_merge_pct", 0.25)) / 100.0
    merge_atr = float(settings.get("level_merge_atr", 0.20))
    groups: list[list[dict[str, Any]]] = []
    for candidate in sorted(candidates, key=lambda item: item["price"]):
        tolerance = max(candidate["price"] * merge_pct, reference_atr * merge_atr)
        if groups:
            center = sum(item["price"] for item in groups[-1]) / len(groups[-1])
            existing_roles = {item["role"] for item in groups[-1]}
            directional_roles = existing_roles - {"both"}
            role_compatible = bool(
                candidate["role"] == "both"
                or not directional_roles
                or directional_roles == {candidate["role"]}
            )
            if role_compatible and abs(candidate["price"] - center) <= tolerance:
                groups[-1].append(candidate)
                continue
        groups.append([candidate])

    levels: list[dict[str, Any]] = []
    for group in groups:
        primaries = [item for item in group if item["primary"]]
        if not primaries:
            continue
        primary = max(primaries, key=lambda item: item["base_strength"])
        weights = [max(item["base_strength"], 1.0) for item in group]
        price = sum(item["price"] * weight for item, weight in zip(group, weights)) / sum(weights)
        roles = {item["role"] for item in group}
        role = primary["role"] if len(roles - {"both"}) <= 1 else "both"
        sources = list(dict.fromkeys(item["source"] for item in sorted(
            group, key=lambda item: item["base_strength"], reverse=True
        )))
        timeframe_count = len({item["timeframe"] for item in group})
        strength = min(
            100.0,
            float(primary["base_strength"])
            + min(16.0, max(len(sources) - 1, 0) * 4.0)
            + max(timeframe_count - 1, 0) * 2.0,
        )
        level_id = (
            f"{role}:{primary['source']}:{primary['timestamp']}:"
            f"{float(primary['price']):.6f}"
        )
        levels.append({
            "level_id": level_id, "price": round(price, 6), "role": role,
            "primary_price": round(float(primary["price"]), 6),
            "zone_low": round(min(item["price"] for item in group), 6),
            "zone_high": round(max(item["price"] for item in group), 6),
            "strength": round(strength, 1), "primary_source": primary["source"],
            "primary_timeframe": primary["timeframe"], "timestamp": primary["timestamp"],
            "sources": sources, "timeframes": sorted({item["timeframe"] for item in group}),
            "confluence_count": len(sources),
        })
    return sorted(levels, key=lambda item: (-item["strength"], item["price"]))


def intraday_relative_strength(stock: pd.DataFrame | None,
                               market: pd.DataFrame | None,
                               sector: pd.DataFrame | None = None) -> dict[str, Any]:
    stock_frame = _normalise_frame(stock)
    if stock_frame.empty:
        return {"market_pct": None, "sector_pct": None, "status": "UNAVAILABLE"}
    stock_return = _session_return(stock_frame)
    market_return = _session_return(_normalise_frame(market))
    sector_return = _session_return(_normalise_frame(sector))
    return {
        "market_pct": round(stock_return - market_return, 3)
        if stock_return is not None and market_return is not None else None,
        "sector_pct": round(stock_return - sector_return, 3)
        if stock_return is not None and sector_return is not None else None,
        "stock_return_pct": stock_return,
        "market_return_pct": market_return,
        "sector_return_pct": sector_return,
        "status": "AVAILABLE" if market_return is not None else "PARTIAL",
        "source": "aligned_regular_session_5m", "timestamp": stock_frame.index[-1].isoformat(),
        "freshness": "FRESH", "fallback": False,
        "confidence": "HIGH" if sector_return is not None else "MEDIUM",
    }


def _session_return(frame: pd.DataFrame) -> float | None:
    sessions = _sessions(frame)
    if not sessions:
        return None
    current = sessions[-1]
    opening = float(current["open"].iloc[0])
    return round((float(current["close"].iloc[-1]) / opening - 1.0) * 100.0, 4) if opening else None


def analyze(frame: pd.DataFrame | None, *, market_frame: pd.DataFrame | None = None,
            sector_frame: pd.DataFrame | None = None, daily_atr: float | None = None,
            event: dict[str, Any] | None = None, direction: str = "long",
            trend_context: dict[str, Any] | None = None,
            precomputed_levels: list[dict[str, Any]] | None = None,
            cfg: dict[str, Any] | None = None,
            now: datetime | None = None) -> dict[str, Any]:
    settings = cfg or {}
    data = _normalise_frame(frame)
    if data.empty or len(_sessions(data)) < 1:
        return _blocked_bundle("intraday 5m bars unavailable")
    current = _sessions(data)[-1]
    if len(current) < 3:
        return _blocked_bundle("at least three current-session bars are required")
    current_now = now or datetime.now(timezone.utc)
    if current_now.tzinfo is None:
        current_now = current_now.replace(tzinfo=timezone.utc)
    last_timestamp = current.index[-1]
    last_utc = last_timestamp.tz_convert("UTC")
    age_seconds = max(0.0, (current_now.astimezone(timezone.utc) - last_utc).total_seconds())
    max_age_seconds = float(settings.get("max_candle_age_minutes", 20)) * 60.0
    if age_seconds > max_age_seconds:
        return _blocked_bundle(
            f"intraday candles are stale ({age_seconds:.0f}s > {max_age_seconds:.0f}s)",
            last_timestamp=last_timestamp.isoformat(), age_seconds=age_seconds,
        )
    rvol = time_of_day_rvol(data, min_sessions=int(settings.get("rvol_min_sessions", 3)))
    vwap = session_vwap(data)
    avwap = anchored_vwap(data, anchor=(event or {}).get("timestamp"))
    opening = opening_ranges(data)
    relative = intraday_relative_strength(data, market_frame, sector_frame)
    close = float(current["close"].iloc[-1])
    previous_close = float(current["close"].iloc[-2])
    recent = current.iloc[-min(len(current), 12):]
    # A breakout level must remain fixed long enough to prove that price can
    # hold beyond it. Building resistance from every bar except the latest
    # made the level move upward on every five-minute candle, so a two-close
    # confirmation was mathematically impossible for local breakouts.
    confirmation_bars = max(int(settings.get("breakout_confirmation_bars", 2)), 2)
    reference = recent.iloc[:-confirmation_bars]
    if reference.empty:
        reference = recent.iloc[:-1]
    resistance = float(reference["high"].max()) if not reference.empty else None
    support = float(reference["low"].min()) if not reference.empty else None
    atr = _number(daily_atr) or _intraday_atr(data)
    atr_extension = ((close - float(vwap["value"])) / atr
                     if atr and vwap.get("value") is not None else None)
    levels = list(precomputed_levels) if precomputed_levels is not None else strong_level_map(
        data, atr=atr, opening=opening, vwap=vwap, avwap=avwap, cfg=settings,
    )
    setup_type, setup_reasons, setup_evidence = _detect_setup(
        current, close=close, previous_close=previous_close, resistance=resistance,
        support=support, rvol=rvol, vwap=vwap, avwap=avwap, opening=opening,
        relative=relative, atr_extension=atr_extension, direction=direction,
        trend_context=trend_context, settings=settings, levels=levels, atr=atr,
    )
    material_event = bool((event or {}).get("material"))
    event_risk = str((event or {}).get("risk") or "NONE").upper()
    lane = EVENT_SPEC if material_event else TECHNICAL_SPEC
    if material_event and event_risk in {"CATASTROPHIC", "UNMODELED", "BLOCKED"}:
        return _blocked_bundle("material event risk cannot be modeled", lane=EVENT_SPEC)
    trade = construct_trade(
        setup_type, current, close=close, support=support, resistance=resistance,
        vwap=_number(vwap.get("value")), avwap=_number(avwap.get("value")),
        atr=atr, direction=direction, settings=settings,
        structural_invalidation=_number(setup_evidence.get("structural_invalidation")),
        confirmation_level=_number(setup_evidence.get("confirmation_level")),
        setup_confirmed=bool(setup_evidence.get("valid", True)),
    )
    components = _score_components(
        setup_type, current, rvol, relative, trade, vwap, atr_extension,
        direction, settings, setup_evidence,
    )
    penalties = _penalties(
        close, resistance, support, vwap, atr_extension, rvol, event, settings,
        setup_type=setup_type, setup_evidence=setup_evidence,
    )
    score = max(0.0, min(100.0, sum(components.values()) - sum(penalties.values())))
    rvol_required = not bool(settings.get("rvol_informational_only", False))
    min_rvol = float(settings.get("min_rvol", 1.25))
    rvol_value = _number(rvol.get("value"))
    volume_confirmed = (
        rvol.get("status") == "AVAILABLE" and rvol_value is not None and rvol_value >= min_rvol
    )
    volume_gate_passed = not rvol_required or volume_confirmed
    activation_ready = bool(
        setup_type in SETUPS and bool(setup_evidence.get("valid", True)) and trade.get("valid")
        and volume_gate_passed
        and score >= float(settings.get("candidate_score_min", 58))
    )
    activation_blockers = list(setup_evidence.get("blockers") or [])
    if rvol_required and not volume_confirmed:
        activation_blockers.append(
            "TOD RVOL is below the configured confirmation floor"
            if rvol_value is not None else "TOD RVOL is unavailable"
        )
    if not trade.get("valid") and trade.get("reason"):
        activation_blockers.append(str(trade["reason"]))
    if score < float(settings.get("candidate_score_min", 58)):
        activation_blockers.append("setup score is below the candidate floor")
    return {
        "status": "CANDIDATE" if activation_ready else "WATCH",
        "lane": lane,
        "setup_type": setup_type,
        "horizon": "INTRADAY" if setup_type in {
            "OPENING_RANGE_BREAKOUT", "VWAP_RECLAIM", "MEAN_REVERSION"
        } else "SHORT_SWING",
        "direction": direction.lower(),
        "score": round(score, 1),
        "components": {key: round(value, 1) for key, value in components.items()},
        "penalties": {key: round(value, 1) for key, value in penalties.items() if value},
        "reasons": setup_reasons,
        "directional_evidence": setup_evidence,
        "breakout_freshness": setup_evidence.get("breakout_freshness"),
        "rvol_tod": rvol, "vwap": vwap, "avwap": avwap,
        "opening_ranges": opening, "relative_strength": relative,
        "strong_levels": levels,
        "atr": atr, "atr_extension": round(atr_extension, 3) if atr_extension is not None else None,
        "structure": _structure(current), "trade": trade,
        "event": event or {"material": False, "risk": "NONE"},
        "activation_ready": activation_ready,
        "activation_blockers": activation_blockers,
        "last_timestamp": current.index[-1].isoformat(),
        "data_quality": {
            "quote": "FRESH", "candles": "FRESH",
            "volume": rvol.get("status"),
            "volume_policy": "INFORMATIONAL" if not rvol_required else "REQUIRED",
            "volume_confirmed": volume_confirmed,
            "volume_gate_passed": volume_gate_passed,
            "market_rs": relative.get("status"),
            "candle_age_seconds": round(age_seconds, 1),
            "source": data.attrs.get("source") or "intraday_5m",
            "fallback": data.attrs.get("feed") == "fallback",
        },
    }


_REVERSAL_STATE_RANK = {
    "NONE": 0, "TESTED": 1, "REJECTED": 2, "RECLAIMED": 3, "CONFIRMED": 4,
}


def _detect_level_reversal(current: pd.DataFrame, *, levels: list[dict[str, Any]],
                           direction: str, atr: float | None,
                           trend_context: dict[str, Any] | None,
                           settings: dict[str, Any],
                           rvol_value: float | None = None) -> dict[str, Any]:
    """Classify a reversal as a state transition, never as a level touch.

    The level must pre-exist the test.  ``CONFIRMED`` requires a reclaim,
    post-test higher-low/lower-high structure, and a close through the
    rejection sequence's trigger.  Earlier states remain monitorable but are
    never activation-ready.
    """
    long = direction.lower() != "short"
    role = "support" if long else "resistance"
    lookback = max(int(settings.get("level_reversal_lookback_bars", 10)), 5)
    sample = current.tail(lookback)
    if len(sample) < 5:
        return {
            "kind": "level_reversal", "state": "NONE", "state_rank": 0,
            "watchable": False, "valid": False,
            "reasons": ["insufficient bars for a level-reversal sequence"],
            "blockers": ["insufficient reversal history"],
        }
    reference_atr = _number(atr) or _intraday_atr(current) or 0.0
    touch_atr = float(settings.get("level_reversal_touch_atr", 0.12))
    touch_pct = float(settings.get("level_reversal_touch_pct", 0.18)) / 100.0
    confirmation_bars = max(int(settings.get("level_reversal_confirmation_bars", 2)), 2)
    max_age = max(int(settings.get("level_reversal_max_age_bars", 7)), confirmation_bars + 1)
    min_strength = float(settings.get("level_reversal_min_strength", 70))
    countertrend_min = float(settings.get("level_reversal_countertrend_min_strength", 82))
    timeframe = _timeframe_directions(trend_context)
    one_hour = timeframe.get("1h")
    fifteen_min = timeframe.get("15m")
    aligned = one_hour == ("up" if long else "down")
    countertrend = one_hour == ("down" if long else "up")
    directional_15m = fifteen_min == ("up" if long else "down")
    alignment = "ALIGNED" if aligned else "COUNTERTREND" if countertrend else "NEUTRAL"
    required_strength = countertrend_min if countertrend else min_strength
    candidates: list[dict[str, Any]] = []

    for level in levels:
        if level.get("role") not in {role, "both"}:
            continue
        strength = float(level.get("strength") or 0.0)
        if strength < min_strength:
            continue
        price = _number(level.get("price"))
        primary_price = _number(level.get("primary_price"))
        if price is None:
            continue
        if primary_price is None:
            primary_price = price
        tolerance = max(price * touch_pct, reference_atr * touch_atr)
        touches = []
        for index, row in enumerate(sample.itertuples()):
            low = float(row.low)
            high = float(row.high)
            if low <= price + tolerance and high >= price - tolerance:
                touches.append(index)
        # At least one completed bar must follow the test; otherwise the
        # current wick is merely an observation, not a reversal sequence.
        touches = [index for index in touches if index < len(sample) - 1]
        if not touches:
            continue
        # Anchor the sequence to the rejection extreme, not to a later bar
        # hovering near the same level.  Otherwise the stop would migrate
        # into normal noise while the original sweep remained the real thesis
        # invalidation.
        test_index = (
            min(touches, key=lambda index: (float(sample.iloc[index]["low"]), -index))
            if long else
            max(touches, key=lambda index: (float(sample.iloc[index]["high"]), index))
        )
        bars_after = len(sample) - 1 - test_index
        if bars_after > max_age:
            continue
        test = sample.iloc[test_index]
        test_low = float(test["low"])
        test_high = float(test["high"])
        test_close = float(test["close"])
        candle_range = max(test_high - test_low, 1e-12)
        close_location = (test_close - test_low) / candle_range
        post = sample.iloc[test_index + 1:]
        closes = [float(value) for value in sample["close"]]
        current_close = closes[-1]
        if long:
            rejected = bool(test_close > price and close_location >= 0.55)
            reclaimed = len(closes) >= confirmation_bars and all(
                value > price for value in closes[-confirmation_bars:]
            )
            trigger_window = sample.iloc[test_index:-1]
            trigger = float(trigger_window["high"].max()) if not trigger_window.empty else test_high
            structure_confirmed = bool(
                not post.empty and float(post["low"].min()) > test_low
            )
            confirmed = bool(
                reclaimed and structure_confirmed and current_close > trigger
            )
            invalidation = min(test_low, float(post["low"].min()) if not post.empty else test_low)
            sweep = test_low < primary_price - max(tolerance * 0.25, reference_atr * 0.02)
        else:
            rejected = bool(test_close < price and close_location <= 0.45)
            reclaimed = len(closes) >= confirmation_bars and all(
                value < price for value in closes[-confirmation_bars:]
            )
            trigger_window = sample.iloc[test_index:-1]
            trigger = float(trigger_window["low"].min()) if not trigger_window.empty else test_low
            structure_confirmed = bool(
                not post.empty and float(post["high"].max()) < test_high
            )
            confirmed = bool(
                reclaimed and structure_confirmed and current_close < trigger
            )
            invalidation = max(test_high, float(post["high"].max()) if not post.empty else test_high)
            sweep = test_high > primary_price + max(tolerance * 0.25, reference_atr * 0.02)
        completed_15m_count = len(current) // 3 * 3
        hold_15m = False
        hold_15m_close = None
        if completed_15m_count >= 6:
            completed = current.iloc[:completed_15m_count]
            bars_15m = completed.resample("15min", origin="start_day", offset="30min").agg({
                "open": "first", "high": "max", "low": "min",
                "close": "last", "volume": "sum",
            }).dropna(subset=["close"])
            if not bars_15m.empty:
                hold_15m_close = float(bars_15m["close"].iloc[-1])
                hold_15m = hold_15m_close > price if long else hold_15m_close < price
        prior_volume = sample["volume"].iloc[max(0, test_index - 5):test_index + 1]
        confirmation_volume = sample["volume"].iloc[-confirmation_bars:]
        prior_median = float(prior_volume.median()) if not prior_volume.empty else 0.0
        local_volume_ratio = (
            float(confirmation_volume.mean()) / prior_median
            if prior_median > 0 and not confirmation_volume.empty else None
        )
        min_reversal_rvol = float(settings.get("level_reversal_min_rvol", 1.5))
        min_local_volume = float(settings.get("level_reversal_min_local_volume_ratio", 1.15))
        participation_confirmed = bool(
            settings.get("rvol_informational_only", False)
            or (rvol_value is not None and rvol_value >= min_reversal_rvol)
            or (local_volume_ratio is not None and local_volume_ratio >= min_local_volume)
        )
        require_15m_hold = bool(settings.get("level_reversal_require_15m_hold", True))
        if confirmed:
            state = "CONFIRMED"
        elif reclaimed:
            state = "RECLAIMED"
        elif rejected or any(
                value > price if long else value < price
                for value in closes[test_index + 1:]):
            state = "REJECTED"
        else:
            state = "TESTED"
        state_rank = _REVERSAL_STATE_RANK[state]
        rejection_proven = bool(sweep or rejected)
        watchable = bool(
            rejection_proven and state_rank >= _REVERSAL_STATE_RANK["REJECTED"]
        )
        valid = bool(
            confirmed and rejection_proven and strength >= required_strength
            and (hold_15m or not require_15m_hold)
            and participation_confirmed
            and (
                directional_15m
                or not settings.get(
                    "level_reversal_require_15m_directional_confirmation", True
                )
            )
            and (
                sweep
                or not settings.get("level_reversal_require_sweep_for_entry", True)
            )
        )
        blockers: list[str] = []
        if state != "CONFIRMED":
            blockers.append(f"level reversal is {state.lower()}, not confirmed")
        if strength < required_strength:
            blockers.append(
                f"level strength {strength:.0f} is below the {required_strength:.0f} "
                f"{alignment.lower()} floor"
            )
        if not rejection_proven:
            blockers.append("level was nearby but no sweep or rejection candle was proven")
        if require_15m_hold and not hold_15m:
            blockers.append("completed 15m bar has not held beyond the reclaimed level")
        if not participation_confirmed:
            blockers.append(
                "reversal participation is below both TOD RVOL and local-volume floors"
            )
        if (settings.get("level_reversal_require_15m_directional_confirmation", True)
                and not directional_15m):
            blockers.append("15m trend has not confirmed the reversal direction")
        if settings.get("level_reversal_require_sweep_for_entry", True) and not sweep:
            blockers.append("no failed breakout/breakdown liquidity sweep was proven")
        reasons = [
            f"{level.get('primary_source')} {role} at {price:.4f}",
            f"level strength {strength:.0f}/100 with {int(level.get('confluence_count') or 1)} source(s)",
            f"reversal state {state.lower()}",
        ]
        if sweep:
            reasons.append("liquidity sweep through the level")
        if reclaimed:
            reasons.append(f"{confirmation_bars} closes reclaimed the level")
        if structure_confirmed:
            reasons.append("post-test structure held beyond the rejection extreme")
        if confirmed:
            reasons.append("reversal trigger closed through")
        if directional_15m:
            reasons.append("15m trend confirms direction")
        candidates.append({
            "kind": "level_reversal", "version": 1,
            "subtype": (
                "FAILED_BREAKDOWN_REVERSAL" if long and sweep else
                "FAILED_BREAKOUT_REVERSAL" if (not long and sweep) else
                "TREND_ALIGNED_LEVEL_RECLAIM" if aligned else
                "LEVEL_REJECTION_RECLAIM"
            ),
            "state": state, "state_rank": state_rank,
            "watchable": watchable, "valid": valid,
            "direction_alignment": alignment, "countertrend": countertrend,
            "directional_15m_confirmed": directional_15m,
            "trend_context": timeframe,
            "level": level, "level_id": level.get("level_id"),
            "level_price": round(price, 6), "level_strength": round(strength, 1),
            "required_level_strength": round(required_strength, 1),
            "test_timestamp": sample.index[test_index].isoformat(),
            "test_age_bars": bars_after,
            "sweep": sweep, "rejection_proven": rejection_proven,
            "confirmation_bars": confirmation_bars,
            "completed_15m_hold": hold_15m,
            "completed_15m_close": round(hold_15m_close, 6) if hold_15m_close is not None else None,
            "local_volume_ratio": round(local_volume_ratio, 3) if local_volume_ratio is not None else None,
            "participation_confirmed": participation_confirmed,
            "confirmation_level": round(trigger, 6),
            "structural_invalidation": round(invalidation, 6),
            "structure_confirmed": structure_confirmed,
            "reasons": reasons, "blockers": blockers,
        })
    if not candidates:
        return {
            "kind": "level_reversal", "state": "NONE", "state_rank": 0,
            "watchable": False, "valid": False,
            "reasons": ["no strong pre-existing level produced a reversal sequence"],
            "blockers": ["no qualified level reversal"],
        }
    return max(candidates, key=lambda item: (
        bool(item["valid"]), int(item["state_rank"]),
        float(item["level_strength"]), -int(item["test_age_bars"]),
    ))


def _detect_setup(current: pd.DataFrame, *, close: float, previous_close: float,
                  resistance: float | None, support: float | None,
                  rvol: dict[str, Any], vwap: dict[str, Any], avwap: dict[str, Any],
                  opening: dict[str, Any], relative: dict[str, Any],
                  atr_extension: float | None, direction: str,
                  trend_context: dict[str, Any] | None,
                  settings: dict[str, Any], levels: list[dict[str, Any]] | None = None,
                  atr: float | None = None) -> tuple[str, list[str], dict[str, Any]]:
    long = direction.lower() != "short"
    rvol_value = _number(rvol.get("value"))
    rvol_informational = bool(settings.get("rvol_informational_only", False))
    volume_ok = (
        rvol_informational
        or (rvol_value is not None and rvol_value >= float(settings.get("min_rvol", 1.25)))
    )
    volume_reason = "RVOL informational" if rvol_informational else "TOD RVOL confirmed"
    market_rs = _number(relative.get("market_pct"))
    rs_ok = market_rs is not None and (market_rs > 0 if long else market_rs < 0)
    vwap_value = _number(vwap.get("value"))
    above_vwap = vwap_value is not None and (close >= vwap_value if long else close <= vwap_value)
    max_extension = float(settings.get("max_atr_extension", 2.5))
    extension_ok = atr_extension is None or abs(atr_extension) <= max_extension
    reversal = _detect_level_reversal(
        current, levels=levels or [], direction=direction, atr=atr,
        trend_context=trend_context, settings=settings, rvol_value=rvol_value,
    )
    if reversal.get("watchable"):
        reversal["relative_strength_confirmed"] = rs_ok
        reversal["vwap_confirmed"] = above_vwap
        if settings.get("level_reversal_require_directional_rs", True) and not rs_ok:
            reversal["valid"] = False
            reversal.setdefault("blockers", []).append(
                "relative strength has not confirmed the reversal direction"
            )
        if settings.get("level_reversal_require_vwap_confirmation", True) and not above_vwap:
            reversal["valid"] = False
            reversal.setdefault("blockers", []).append(
                "price has not confirmed the reversal on the directional side of VWAP"
            )
        reasons = list(reversal.get("reasons") or [])
        if rs_ok:
            reasons.append("relative strength confirms direction")
        if above_vwap:
            reasons.append("VWAP confirms direction")
        reasons.append(volume_reason)
        return "LEVEL_REVERSAL", reasons, reversal
    or15 = opening.get("OR15") or {}
    or_level = _number(or15.get("high" if long else "low"))
    stale_breakout: dict[str, Any] | None = None
    orb = (or_level is not None and (close > or_level if long else close < or_level)
           and volume_ok and above_vwap and rs_ok and extension_ok)
    if orb:
        freshness = _breakout_freshness(current, or_level, direction, settings)
        if freshness["valid"]:
            return "OPENING_RANGE_BREAKOUT", [
                "OR15 break", f"{freshness['confirmed_bars']} closes beyond OR15",
                volume_reason, "VWAP and RS aligned",
            ], {
                "kind": "opening_range_breakout", "structural_invalidation": support if long else resistance,
                "breakout_freshness": freshness, "valid": True,
            }
        stale_breakout = {
            "kind": "opening_range_breakout", "structural_invalidation": support if long else resistance,
            "breakout_freshness": freshness, "valid": False,
            "blockers": [freshness["reason"]],
        }
    breakout_level = resistance if long else support
    breakout = (breakout_level is not None
                and (close > breakout_level if long else close < breakout_level)
                and volume_ok and rs_ok and extension_ok)
    if breakout:
        freshness = _breakout_freshness(current, breakout_level, direction, settings)
        if freshness["valid"]:
            return "MOMENTUM_BREAKOUT", [
                "clean local break", f"{freshness['confirmed_bars']} closes beyond local level",
                volume_reason, "relative strength aligned",
            ], {
                "kind": "momentum_breakout", "structural_invalidation": support if long else resistance,
                "breakout_freshness": freshness, "valid": True,
            }
        stale_breakout = {
            "kind": "momentum_breakout", "structural_invalidation": support if long else resistance,
            "breakout_freshness": freshness, "valid": False,
            "blockers": [freshness["reason"]],
        }
    crossed_vwap = False
    if vwap_value is not None:
        crossed_vwap = ((previous_close <= vwap_value < close) if long
                        else (previous_close >= vwap_value > close))
    if crossed_vwap and volume_ok and rs_ok:
        return "VWAP_RECLAIM", [
            "VWAP reclaimed",
            ("volume informational; relative strength confirmed" if rvol_informational
             else "volume and relative strength confirmed"),
        ], {
            "kind": "vwap_cross", "structural_invalidation": support if long else resistance,
        }
    pullback = _directional_pullback(
        current, close=close, previous_close=previous_close, vwap=vwap_value,
        avwap=_number(avwap.get("value")), direction=direction,
        trend_context=trend_context, settings=settings,
    )
    if pullback["valid"]:
        if stale_breakout:
            pullback["prior_breakout_freshness"] = stale_breakout["breakout_freshness"]
        return "PULLBACK_CONTINUATION", list(pullback["reasons"]), pullback
    extreme = atr_extension is not None and abs(atr_extension) >= float(settings.get("mean_reversion_atr", 2.0))
    reclaim = (close > previous_close if long else close < previous_close)
    if (settings.get("allow_statistical_mean_reversion", False)
            and extreme and reclaim):
        return "MEAN_REVERSION", ["statistical extension", "reclaim from exhaustion"], {
            "kind": "mean_reversion", "structural_invalidation": support if long else resistance,
        }
    if stale_breakout:
        return "NONE", ["breakout is stale or lacks close confirmation"], stale_breakout
    return "NONE", list(pullback.get("reasons") or ["no setup-specific confirmation"]), pullback


def _breakout_freshness(current: pd.DataFrame, level: float, direction: str,
                        settings: dict[str, Any]) -> dict[str, Any]:
    """Prove a breakout is current, not an old move being rediscovered.

    The level is intentionally supplied by the caller and remains fixed for
    the confirmation check. A live setup needs consecutive completed closes
    beyond that level and may only remain directly actionable for a bounded
    number of bars. A later retest and new break starts a new sequence.
    """
    long = direction.lower() != "short"
    closes = [float(value) for value in current["close"]]
    beyond = [value > level if long else value < level for value in closes]
    if not beyond or not beyond[-1]:
        return {
            "valid": False, "confirmed_bars": 0, "age_bars": None,
            "reason": "price is no longer beyond the breakout level",
        }
    run_start = len(beyond) - 1
    while run_start > 0 and beyond[run_start - 1]:
        run_start -= 1
    confirmed_bars = len(beyond) - run_start
    required = max(int(settings.get("breakout_confirmation_bars", 2)), 2)
    max_age = max(int(settings.get("max_breakout_age_bars", 4)), required)
    valid = required <= confirmed_bars <= max_age
    if confirmed_bars < required:
        reason = f"requires {required} completed closes beyond the breakout level"
    elif confirmed_bars > max_age:
        reason = f"breakout is {confirmed_bars} bars old (maximum direct-entry age {max_age})"
    else:
        reason = "fresh confirmed breakout"
    return {
        "valid": valid,
        "level": round(float(level), 6),
        "confirmed_bars": confirmed_bars,
        "required_confirmations": required,
        "age_bars": confirmed_bars,
        "max_age_bars": max_age,
        "first_break_timestamp": current.index[run_start].isoformat(),
        "reason": reason,
    }


def _directional_pullback(current: pd.DataFrame, *, close: float, previous_close: float,
                          vwap: float | None, avwap: float | None, direction: str,
                          trend_context: dict[str, Any] | None,
                          settings: dict[str, Any]) -> dict[str, Any]:
    """Require a real impulse, retracement, and directional VWAP behaviour.

    A close merely *near* VWAP is neutral.  For a short, the preceding rebound
    must fail below VWAP; for a long, price must hold/reclaim VWAP after a
    retracement.  The returned pivot is also the only accepted invalidation
    basis for a pullback-continuation stop.
    """
    long = direction.lower() != "short"
    lookback = max(int(settings.get("pullback_lookback_bars", 12)), 6)
    sample = current.tail(lookback)
    if len(sample) < 6:
        return {"valid": False, "reasons": ["insufficient bars for directional pullback"], "blockers": ["insufficient pullback history"]}
    timeframe = _timeframe_directions(trend_context)
    if (not long and timeframe["bullish_transition"]):
        return {
            "valid": False,
            "reasons": ["higher-timeframe bullish transition requires a fresh bearish structure break"],
            "blockers": ["higher-timeframe bullish transition"],
            "trend_context": timeframe,
        }
    if long and timeframe["bearish_transition"]:
        return {
            "valid": False,
            "reasons": ["higher-timeframe bearish transition requires a fresh bullish structure reclaim"],
            "blockers": ["higher-timeframe bearish transition"],
            "trend_context": timeframe,
        }

    highs = [float(value) for value in sample["high"]]
    lows = [float(value) for value in sample["low"]]
    tolerance = float(settings.get("pullback_tolerance_pct", 1.0)) / 100.0
    min_impulse = float(settings.get("min_impulse_pct", 1.0))
    confirmation_bars = max(int(settings.get("pullback_confirmation_bars", 4)), 2)
    evidence: dict[str, Any] = {"kind": "pullback_continuation", "trend_context": timeframe}

    if long:
        pivot = max(range(len(highs) - 2), key=lambda index: highs[index])
        origin = min(lows[:pivot + 1])
        impulse = (highs[pivot] / origin - 1.0) * 100.0 if origin > 0 else 0.0
        pullback_low = min(lows[pivot + 1:]) if pivot + 1 < len(lows) else None
        near_vwap = vwap is not None and abs(close / vwap - 1.0) <= tolerance
        held_vwap = vwap is not None and close >= vwap and close > previous_close
        held_avwap = avwap is None or close >= avwap
        controlled = pullback_low is not None and pullback_low > origin and held_vwap and held_avwap
        valid = impulse >= min_impulse and controlled and (near_vwap or close >= highs[-2])
        evidence.update({
            "impulse_pct": round(impulse, 3), "pivot_price": round(highs[pivot], 6),
            "origin_price": round(origin, 6), "pullback_low": round(pullback_low, 6) if pullback_low else None,
            "vwap_behaviour": "hold_or_reclaim" if held_vwap else "not_held",
            "structural_invalidation": pullback_low,
            "valid": valid,
            "reasons": (["bullish impulse", "higher pullback low", "VWAP hold/reclaim"] if valid
                        else ["long pullback lacks a held VWAP reclaim or higher low"]),
            "blockers": [] if valid else ["long directional pullback is incomplete"],
        })
        return evidence

    pivot = min(range(len(lows) - 2), key=lambda index: lows[index])
    origin = max(highs[:pivot + 1])
    impulse = (origin / lows[pivot] - 1.0) * 100.0 if lows[pivot] > 0 else 0.0
    rebound = highs[pivot + 1:] if pivot + 1 < len(highs) else []
    rebound_high = max(rebound) if rebound else None
    recent_rebound = highs[max(pivot + 1, len(highs) - confirmation_bars):]
    failed_reclaim = bool(
        vwap is not None and rebound_high is not None and rebound_high < origin
        and any(value >= vwap * (1.0 - tolerance) for value in recent_rebound)
        and close < vwap and close < previous_close
    )
    held_below_avwap = avwap is None or close <= avwap
    valid = impulse >= min_impulse and failed_reclaim and held_below_avwap and rebound_high is not None and rebound_high > close
    evidence.update({
        "impulse_pct": round(impulse, 3), "pivot_price": round(lows[pivot], 6),
        "origin_price": round(origin, 6), "rebound_high": round(rebound_high, 6) if rebound_high else None,
        "vwap_behaviour": "failed_reclaim" if failed_reclaim else "no_confirmed_rejection",
        "structural_invalidation": rebound_high,
        "valid": valid,
        "reasons": (["bearish impulse", "lower rebound high", "failed VWAP reclaim"] if valid
                    else ["short pullback requires a lower high and failed VWAP reclaim"]),
        "blockers": [] if valid else ["short directional pullback is incomplete"],
    })
    return evidence


def _timeframe_directions(context: dict[str, Any] | None) -> dict[str, Any]:
    context = context or {}
    def direction(name: str) -> str:
        value = context.get(name)
        if isinstance(value, dict):
            value = value.get("direction")
        return str(value or "UNAVAILABLE").lower()
    one_hour, fifteen_min = direction("1h"), direction("15m")
    return {
        "1h": one_hour, "15m": fifteen_min,
        "bullish_transition": one_hour == "up" and fifteen_min in {"up", "mixed"},
        "bearish_transition": one_hour == "down" and fifteen_min in {"down", "mixed"},
    }


def construct_trade(setup_type: str, current: pd.DataFrame, *, close: float,
                    support: float | None, resistance: float | None,
                    vwap: float | None, avwap: float | None, atr: float | None,
                    direction: str, settings: dict[str, Any],
                    structural_invalidation: float | None = None,
                    confirmation_level: float | None = None,
                    setup_confirmed: bool = True) -> dict[str, Any]:
    if setup_type not in SETUPS:
        return {"valid": False, "reason": "no confirmed setup-specific structure", "tiers": []}
    long = direction.lower() != "short"
    if setup_type in {"PULLBACK_CONTINUATION", "LEVEL_REVERSAL"}:
        if structural_invalidation is None or (
                structural_invalidation >= close if long else structural_invalidation <= close):
            return {
                "valid": False,
                "reason": f"{setup_type.lower()} requires a directional structural invalidation pivot",
                "tiers": [],
            }
        structure_candidates = [structural_invalidation]
        stop_basis = (
            "level-test rejection extreme" if setup_type == "LEVEL_REVERSAL"
            else "directional pullback pivot"
        )
    else:
        structure_candidates = [value for value in (support, vwap, avwap) if value is not None and value < close]
        if not long:
            structure_candidates = [
                value for value in (resistance, vwap, avwap) if value is not None and value > close
            ]
        stop_basis = "nearest structural level"
    if not structure_candidates:
        return {"valid": False, "reason": "structural invalidation unavailable", "tiers": []}
    stop = (max(structure_candidates) if long else min(structure_candidates))
    buffer = float(settings.get("stop_buffer_atr", 0.15)) * (atr or abs(close - stop))
    stop = stop - buffer if long else stop + buffer
    plan_entry = close
    if setup_type == "LEVEL_REVERSAL" and not setup_confirmed:
        if confirmation_level is None or (
                confirmation_level <= close if long else confirmation_level >= close):
            return {
                "valid": False,
                "reason": "pending level reversal requires a fresh directional confirmation trigger",
                "tiers": [],
            }
        plan_entry = confirmation_level
    # A technically correct pivot can still sit inside ordinary noise.  The
    # execution contract is multi-session for most Momentum setups, so widen
    # the invalidation beyond both the configured percentage floor and a
    # bounded ATR fraction before deriving R targets.  This does not invent a
    # closer stop to improve R:R; it only makes the existing thesis safer.
    configured_floor = max(float(settings.get("min_stop_pct", 0.0)), 0.0)
    atr_floor = max(float(settings.get("min_stop_atr", 0.0)), 0.0) * float(atr or 0.0)
    minimum_risk = max(plan_entry * configured_floor / 100.0, atr_floor)
    existing_risk = plan_entry - stop if long else stop - plan_entry
    if minimum_risk > 0 and existing_risk < minimum_risk:
        stop = plan_entry - minimum_risk if long else plan_entry + minimum_risk
        stop_basis += " plus volatility/noise floor"
    risk = plan_entry - stop if long else stop - plan_entry
    if risk <= 0:
        return {"valid": False, "reason": "invalid stop geometry", "tiers": []}
    target1 = plan_entry + risk * float(settings.get("tp1_r", 1.8)) * (1 if long else -1)
    target2 = plan_entry + risk * float(settings.get("tp2_r", 2.8)) * (1 if long else -1)
    if setup_type == "LEVEL_REVERSAL":
        raw_tiers = [
            (("preferred" if setup_confirmed else "confirmation"), plan_entry)
        ]
    else:
        confirmation = resistance if long else support
        raw_tiers = [("preferred", close)]
        if confirmation is not None and (
                confirmation > close if long else confirmation < close):
            raw_tiers.append(("confirmation", confirmation))
    tiers = []
    min_rr = float(settings.get("min_rr", 1.3))
    for name, entry in raw_tiers:
        tier_risk = entry - stop if long else stop - entry
        reward = target1 - entry if long else entry - target1
        rr = reward / tier_risk if tier_risk > 0 else None
        if rr is None or rr < min_rr:
            continue
        tiers.append({
            "name": name, "entry": round(entry, 6), "stop": round(stop, 6),
            "tp1": round(target1, 6), "tp2": round(target2, 6),
            "rr": round(rr, 2), "status": "PASS",
        })
    return {
        "valid": bool(tiers), "structural": True, "stop_basis": stop_basis,
        "structural_invalidation": round(float(structure_candidates[0]), 6),
        "reference_entry": round(plan_entry, 6),
        "stop": round(stop, 6), "tp1": round(target1, 6), "tp2": round(target2, 6),
        "stop_distance_pct": round(risk / plan_entry * 100.0, 4),
        "stop_atr_multiple": round(risk / atr, 4) if atr else None,
        "tiers": tiers, "reason": None if tiers else "all entry tiers failed minimum R:R",
    }


def evaluate_activation(bundle: dict[str, Any], frame: pd.DataFrame | None, *,
                        market_frame: pd.DataFrame | None = None,
                        sector_frame: pd.DataFrame | None = None,
                        event: dict[str, Any] | None = None,
                        trend_context: dict[str, Any] | None = None,
                        cfg: dict[str, Any] | None = None,
                        now: datetime | None = None) -> dict[str, Any]:
    """Fresh setup-specific activation.  A level touch by itself never passes."""
    stored_direction = str(bundle.get("direction") or "long").lower()
    bilateral = analyze_bilateral(
        frame, market_frame=market_frame, sector_frame=sector_frame,
        daily_atr=bundle.get("atr"), event=event or bundle.get("event"),
        trend_context=trend_context, cfg=cfg, now=now,
    )
    fresh = (bilateral.get("directions") or {}).get(stored_direction) or _blocked_bundle(
        "stored direction is unavailable"
    )
    volume_disagreement = _same_session_volume_disagreement(bundle, fresh)
    if volume_disagreement:
        return {
            "activated": False,
            "reason": "intraday volume feeds disagree; confirmation requires comparable data",
            "fresh_bundle": fresh,
            "directional_comparison": bilateral,
            "recalculation_required": False,
            "recalculation_reason": None,
            "data_quality_degraded": True,
            "volume_disagreement": volume_disagreement,
            "checks": {"volume_feed_comparable": False},
        }
    expected = str(bundle.get("setup_type") or "NONE")
    stored_evidence = bundle.get("directional_evidence") or {}
    fresh_evidence = fresh.get("directional_evidence") or {}
    stored_level_id = stored_evidence.get("level_id")
    fresh_level_id = fresh_evidence.get("level_id")
    same_level = bool(
        not stored_level_id or expected != "LEVEL_REVERSAL"
        or stored_level_id == fresh_level_id
    )
    same_setup = fresh.get("setup_type") == expected and same_level
    valid_trade = bool((fresh.get("trade") or {}).get("valid"))
    fresh_rvol = _number((fresh.get("rvol_tod") or {}).get("value"))
    volume_confirmed = (
        (fresh.get("rvol_tod") or {}).get("status") == "AVAILABLE"
        and fresh_rvol is not None
        and fresh_rvol >= float((cfg or {}).get("min_rvol", 1.25))
    )
    volume_gate_passed = bool((cfg or {}).get("rvol_informational_only", False)) or volume_confirmed
    activated = bool(same_setup and valid_trade and volume_gate_passed and fresh.get("activation_ready"))
    alternative = bilateral.get("selected") or {}
    transition = (fresh.get("directional_evidence") or {}).get("trend_context") or {}
    opposite_transition = (
        stored_direction == "short" and bool(transition.get("bullish_transition"))
    ) or (
        stored_direction == "long" and bool(transition.get("bearish_transition"))
    )
    recalculation_required = bool(
        fresh.get("status") != "DATA_BLOCKED" and not same_setup and (
            opposite_transition
            or (expected == "LEVEL_REVERSAL" and not same_level)
            or (alternative.get("direction") not in {None, stored_direction}
                and alternative.get("setup_type") not in {None, "NONE"})
            or fresh.get("setup_type") in {None, "NONE"}
        )
    )
    return {
        "activated": activated,
        "reason": (
            f"{expected} confirmation rebuilt from fresh bars"
            if activated else "price level was reached without all setup-specific confirmations"
        ),
        "fresh_bundle": fresh,
        "directional_comparison": bilateral,
        "recalculation_required": recalculation_required,
        "recalculation_reason": (
            "stored directional thesis was invalidated by a fresh structure transition"
            if recalculation_required else None
        ),
        "checks": {
            "same_setup": same_setup, "valid_structural_trade": valid_trade,
            "same_level": same_level,
            "volume_confirmed": volume_confirmed,
            "volume_gate_passed": volume_gate_passed,
            "fresh_candidate": bool(fresh.get("activation_ready")),
            "opposite_structure_transition": opposite_transition,
        },
    }


def _same_session_volume_disagreement(stored: dict[str, Any],
                                      fresh: dict[str, Any]) -> dict[str, Any] | None:
    """A later same-session cumulative volume cannot collapse on a new feed."""
    old_source = str((stored.get("data_quality") or {}).get("source") or "")
    new_source = str((fresh.get("data_quality") or {}).get("source") or "")
    if not old_source or not new_source or old_source == new_source:
        return None
    old_rvol = stored.get("rvol_tod") or {}
    new_rvol = fresh.get("rvol_tod") or {}
    old_volume = _number(old_rvol.get("current_cumulative_volume"))
    new_volume = _number(new_rvol.get("current_cumulative_volume"))
    if not old_volume or new_volume is None or new_volume >= old_volume * 0.5:
        return None
    try:
        old_time = pd.Timestamp(old_rvol["timestamp"])
        new_time = pd.Timestamp(new_rvol["timestamp"])
        if old_time.tzinfo is None or new_time.tzinfo is None:
            return None
        old_et = old_time.tz_convert("America/New_York")
        new_et = new_time.tz_convert("America/New_York")
    except (KeyError, TypeError, ValueError):
        return None
    if old_et.date() != new_et.date() or new_et < old_et:
        return None
    return {
        "stored_source": old_source,
        "fresh_source": new_source,
        "stored_cumulative_volume": old_volume,
        "fresh_cumulative_volume": new_volume,
        "stored_timestamp": old_et.isoformat(),
        "fresh_timestamp": new_et.isoformat(),
        "fresh_to_stored_ratio": round(new_volume / old_volume, 4),
    }


def analyze_bilateral(frame: pd.DataFrame | None, *, market_frame: pd.DataFrame | None = None,
                      sector_frame: pd.DataFrame | None = None, daily_atr: float | None = None,
                      event: dict[str, Any] | None = None,
                      trend_context: dict[str, Any] | None = None,
                      precomputed_levels: list[dict[str, Any]] | None = None,
                      cfg: dict[str, Any] | None = None,
                      now: datetime | None = None) -> dict[str, Any]:
    """Rescore both directions from one fresh frame; never persist a directional anchor."""
    directions = {
        direction: analyze(
            frame, market_frame=market_frame, sector_frame=sector_frame,
            daily_atr=daily_atr, event=event, direction=direction,
            trend_context=trend_context, precomputed_levels=precomputed_levels,
            cfg=cfg, now=now,
        )
        for direction in ("long", "short")
    }
    selected = max(
        directions.values(),
        key=lambda item: (
            bool(item.get("activation_ready")),
            item.get("setup_type") not in {None, "NONE"},
            float(item.get("score") or 0.0),
        ),
    )
    return {
        "directions": directions,
        "selected": selected,
        "selection_reason": "fresh bilateral technical rescore",
    }


def _score_components(setup_type: str, current: pd.DataFrame,
                      rvol: dict[str, Any], relative: dict[str, Any],
                      trade: dict[str, Any], vwap: dict[str, Any],
                      atr_extension: float | None,
                      direction: str,
                      settings: dict[str, Any],
                      setup_evidence: dict[str, Any] | None = None) -> dict[str, float]:
    evidence = setup_evidence or {}
    if setup_type == "LEVEL_REVERSAL":
        structure = {
            "TESTED": 6.0, "REJECTED": 13.0,
            "RECLAIMED": 19.0, "CONFIRMED": 25.0,
        }.get(str(evidence.get("state") or "NONE"), 0.0)
        level_quality = min(15.0, max(0.0, float(evidence.get("level_strength") or 0.0) * 0.15))
    else:
        structure = 25.0 if setup_type in SETUPS else 0.0
        level_quality = 0.0
    rvol_value = _number(rvol.get("value"))
    volume = min(20.0, max(0.0, ((rvol_value or 0.0) - 0.8) * 20.0))
    if settings.get("rvol_informational_only") and rvol_value is None:
        # Missing closed-market RVOL is neutral for this one lane. Observed
        # high RVOL can still improve ranking, while absent data cannot veto.
        volume = 10.0
    rs_values = [value for value in (
        _number(relative.get("market_pct")), _number(relative.get("sector_pct"))
    ) if value is not None]
    direction_sign = -1.0 if direction.lower() == "short" else 1.0
    rs = min(15.0, max(
        0.0, sum(max(value * direction_sign, 0.0) for value in rs_values) * 3.0
    ))
    entry = 15.0 if setup_type in SETUPS and vwap.get("status") == "AVAILABLE" and (
        atr_extension is None or abs(atr_extension) <= 2.0
    ) else 5.0
    rr_rows = trade.get("tiers") or []
    reward_risk = min(15.0, max((_number(row.get("rr")) or 0.0) for row in rr_rows) * 5.0) if rr_rows else 0.0
    freshness = evidence.get("breakout_freshness") or {}
    breakout_freshness = (
        5.0 if setup_type in {"OPENING_RANGE_BREAKOUT", "MOMENTUM_BREAKOUT"}
        and freshness.get("valid") else 0.0
    )
    execution = 10.0  # quote/spread/basis penalties are applied downstream.
    return {
        "structure": structure, "level_quality": level_quality,
        "volume_tod_rvol": volume,
        "relative_strength": rs, "entry_quality": entry,
        "reward_risk": reward_risk, "breakout_freshness": breakout_freshness,
        "execution": execution,
    }


def _penalties(close: float, resistance: float | None, support: float | None,
               vwap: dict[str, Any], atr_extension: float | None,
               rvol: dict[str, Any], event: dict[str, Any] | None,
               settings: dict[str, Any], *, setup_type: str | None = None,
               setup_evidence: dict[str, Any] | None = None) -> dict[str, float]:
    penalties = {
        "chase": 0.0, "volume_unknown": 0.0, "low_rvol": 0.0,
        "event_risk": 0.0, "countertrend_reversal": 0.0,
        "reversal_confirmation_pending": 0.0,
    }
    if atr_extension is not None and abs(atr_extension) > float(settings.get("max_atr_extension", 2.5)):
        penalties["chase"] = min(35.0, (abs(atr_extension) - 2.0) * 12.0)
    if (rvol.get("status") != "AVAILABLE"
            and not settings.get("rvol_informational_only")):
        penalties["volume_unknown"] = 20.0
    elif (not settings.get("rvol_informational_only")
          and _number(rvol.get("value")) is not None
          and _number(rvol.get("value")) < float(settings.get("min_rvol", 1.25))):
        penalties["low_rvol"] = float(settings.get("low_rvol_penalty", 12.0))
    if str((event or {}).get("risk") or "NONE").upper() in {"HIGH", "UNKNOWN"}:
        penalties["event_risk"] = 20.0
    evidence = setup_evidence or {}
    if setup_type == "LEVEL_REVERSAL":
        if evidence.get("countertrend"):
            penalties["countertrend_reversal"] = float(
                settings.get("level_reversal_countertrend_penalty", 10.0)
            )
        state = str(evidence.get("state") or "NONE")
        if state == "REJECTED":
            penalties["reversal_confirmation_pending"] = float(
                settings.get("level_reversal_rejected_penalty", 10.0)
            )
        elif state == "RECLAIMED":
            penalties["reversal_confirmation_pending"] = float(
                settings.get("level_reversal_reclaimed_penalty", 5.0)
            )
    return penalties


def _structure(current: pd.DataFrame) -> dict[str, Any]:
    highs = current["high"].tail(4).tolist()
    lows = current["low"].tail(4).tolist()
    return {
        "higher_low": len(lows) >= 2 and lows[-1] >= lows[-2],
        "lower_high": len(highs) >= 2 and highs[-1] <= highs[-2],
        "last_high": round(float(highs[-1]), 6) if highs else None,
        "last_low": round(float(lows[-1]), 6) if lows else None,
    }


def _intraday_atr(frame: pd.DataFrame) -> float | None:
    previous_close = frame["close"].shift(1)
    tr = pd.concat([
        frame["high"] - frame["low"],
        (frame["high"] - previous_close).abs(),
        (frame["low"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    value = tr.tail(14).mean()
    return float(value) if pd.notna(value) and value > 0 else None


def _metric(value: float, timestamp: Any, source: str) -> dict[str, Any]:
    return {
        "value": round(value, 6), "status": "AVAILABLE", "source": source,
        "timestamp": timestamp.isoformat() if hasattr(timestamp, "isoformat") else str(timestamp),
        "age": 0, "freshness": "FRESH", "fallback": False, "confidence": "HIGH",
    }


def _metric_unavailable(reason: str) -> dict[str, Any]:
    return {
        "value": None, "status": "UNAVAILABLE", "source": None,
        "timestamp": None, "age": None, "freshness": "UNAVAILABLE",
        "fallback": False, "confidence": "LOW", "reason": reason,
    }


def _range_unavailable() -> dict[str, Any]:
    return {
        "high": None, "low": None, "range_pct": None, "volume": None,
        "status": "UNAVAILABLE", "source": None, "timestamp": None,
        "freshness": "UNAVAILABLE", "fallback": False, "confidence": "LOW",
    }


def _blocked_bundle(reason: str, *, lane: str = TECHNICAL_SPEC,
                    last_timestamp: str | None = None,
                    age_seconds: float | None = None) -> dict[str, Any]:
    return {
        "status": "DATA_BLOCKED", "lane": lane, "setup_type": "NONE",
        "horizon": None, "direction": None, "score": 0.0,
        "components": {}, "penalties": {"data_quality": 100.0},
        "reasons": [reason], "trade": {"valid": False, "tiers": []},
        "activation_ready": False,
        "last_timestamp": last_timestamp,
        "data_quality": {
            "candles": "STALE" if age_seconds is not None else "UNAVAILABLE",
            "candle_age_seconds": round(age_seconds, 1) if age_seconds is not None else None,
        },
    }
