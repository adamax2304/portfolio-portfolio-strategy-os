"""Deterministic data-integrity and trade-construction checks.

This module contains no discovery logic, LLM calls, or trading side effects.
It turns missing/stale inputs into explicit statuses and provides the shared
calculations used by speculative signals, ARMED WATCH, diagnostics, and tests.
"""
from __future__ import annotations

from typing import Any


AVAILABLE = "AVAILABLE"
UNAVAILABLE = "UNAVAILABLE"
PASS = "PASS"
BLOCKED = "BLOCKED"


def number(value: Any, *, allow_zero: bool = False) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result > 0 or (allow_zero and result == 0):
        return result
    return None


def effective_stop_floor(*, entry_price: Any, atr: Any,
                         configured_min_pct: float,
                         min_atr_multiple: float = 0.0) -> dict[str, Any]:
    """Return the wider of the configured and volatility-derived stop floors.

    A fixed percentage alone is too permissive for unusually volatile names,
    while ATR alone can become unrealistically small on a quiet intraday
    sample.  Capital-adjacent callers use the same normalized contract so a
    plan cannot pass construction and then fail under a different live rule.
    """
    entry = number(entry_price)
    atr_value = number(atr)
    configured = max(float(configured_min_pct), 0.0)
    atr_pct = (
        atr_value / entry * 100.0 * max(float(min_atr_multiple), 0.0)
        if entry is not None and atr_value is not None else None
    )
    effective = max(configured, atr_pct or 0.0)
    return {
        "configured_min_pct": round(configured, 4),
        "atr": round(atr_value, 6) if atr_value is not None else None,
        "min_atr_multiple": round(max(float(min_atr_multiple), 0.0), 4),
        "atr_floor_pct": round(atr_pct, 4) if atr_pct is not None else None,
        "effective_min_pct": round(effective, 4),
        "source": (
            "CONFIGURED_AND_ATR" if atr_pct is not None and atr_pct > configured
            else "CONFIGURED"
        ),
    }


def target_travel_contract(*, entry_price: Any, target_price: Any, atr: Any,
                           direction: str, max_atr_multiple: float) -> dict[str, Any]:
    """Measure whether TP1 is plausible for the stated tactical horizon."""
    entry = number(entry_price)
    target = number(target_price)
    atr_value = number(atr)
    if entry is None or target is None or atr_value is None:
        return {
            "status": UNAVAILABLE,
            "reason": "entry, TP1, or reference ATR is unavailable",
            "target_atr_multiple": None,
            "max_atr_multiple": round(max(float(max_atr_multiple), 0.0), 4),
        }
    short = str(direction).lower() == "short"
    distance = (entry - target) if short else (target - entry)
    if distance <= 0:
        return {
            "status": BLOCKED,
            "reason": "TP1 is on the wrong side of entry",
            "target_atr_multiple": None,
            "max_atr_multiple": round(max(float(max_atr_multiple), 0.0), 4),
        }
    multiple = distance / atr_value
    maximum = max(float(max_atr_multiple), 0.0)
    return {
        "status": PASS if multiple <= maximum else BLOCKED,
        "reason": (
            "TP1 travel is compatible with the stated horizon"
            if multiple <= maximum else
            f"TP1 requires {multiple:.2f} ATR, above the {maximum:.2f} ATR horizon allowance"
        ),
        "target_atr_multiple": round(multiple, 4),
        "max_atr_multiple": round(maximum, 4),
        "max_target_distance": round(atr_value * maximum, 6),
    }


def live_preflight(live: dict[str, Any]) -> dict[str, Any]:
    freshness = str(live.get("freshness") or "STALE").upper()
    conflict = live.get("conflict")
    reasons: list[str] = []
    if freshness != "FRESH":
        reasons.append(f"underlying quote is {freshness}")
    if conflict is not None:
        reasons.append("underlying data sources conflict")
    allowed = not reasons
    return {
        "signal_status": "READY" if allowed else "DATA_BLOCKED",
        "precision_allowed": allowed,
        "activation_allowed": allowed,
        "underlying_freshness": freshness,
        "reasons": reasons,
    }


def relative_volume(value: Any, *, status: str | None = None,
                    reason: str | None = None,
                    inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Keep a genuine zero distinct from missing or invalid RVOL."""
    normalized_status = str(status or "").upper()
    parsed = number(value, allow_zero=True)
    if normalized_status == UNAVAILABLE or parsed is None:
        return {
            "relative_volume": None,
            "relative_volume_status": UNAVAILABLE,
            "relative_volume_reason": reason or "relative volume inputs are unavailable",
            "inputs": dict(inputs or {}),
        }
    return {
        "relative_volume": round(parsed, 3),
        "relative_volume_status": AVAILABLE,
        "relative_volume_reason": None,
        "inputs": dict(inputs or {}),
    }


def reward_risk_by_tier(entry_tiers: dict[str, Any], stop_price: Any,
                        target_prices: list[Any], *, min_rr: float,
                        direction: str = "long") -> dict[str, dict[str, Any]]:
    stop = number(stop_price)
    targets = [number(item) for item in target_prices or []]
    tp1 = targets[0] if targets else None
    tp2 = targets[1] if len(targets) > 1 else None
    result: dict[str, dict[str, Any]] = {}
    for name in ("aggressive", "preferred", "confirmation"):
        entry = number((entry_tiers or {}).get(name))
        row: dict[str, Any] = {
            "entry": entry, "stop": stop, "risk_per_share": None,
            "tp1": tp1, "reward_to_tp1": None, "rr_tp1": None,
            "tp2": tp2, "rr_tp2": None, "status": "UNAVAILABLE",
        }
        if entry is None or stop is None or tp1 is None:
            result[name] = row
            continue
        is_short = str(direction).lower() == "short"
        risk = (stop - entry) if is_short else (entry - stop)
        reward1 = (entry - tp1) if is_short else (tp1 - entry)
        reward2 = ((entry - tp2) if is_short else (tp2 - entry)) if tp2 is not None else None
        row.update({
            "risk_per_share": round(risk, 4),
            "reward_to_tp1": round(reward1, 4),
            "rr_tp1": round(reward1 / risk, 2) if risk > 0 else None,
            "rr_tp2": round(reward2 / risk, 2) if risk > 0 and reward2 is not None else None,
        })
        row["status"] = (
            PASS if risk > 0 and reward1 > 0 and row["rr_tp1"] >= float(min_rr)
            else "REJECTED_RR"
        )
        result[name] = row
    return result


def passing_tiers(rows: dict[str, dict[str, Any]]) -> dict[str, float]:
    return {
        name: float(row["entry"])
        for name, row in (rows or {}).items()
        if row.get("status") == PASS and row.get("entry") is not None
    }


def target_quality(construction: dict[str, Any]) -> tuple[str, str]:
    tp_basis = str(construction.get("tp1_basis") or "").lower()
    source = str(construction.get("source") or "").lower()
    if "fallback" in tp_basis or "fallback" in source:
        return "FALLBACK", "LOW"
    if construction.get("atr_14") is not None and "runner" in tp_basis:
        return "ATR", "MEDIUM"
    if construction.get("tp1_price") is not None:
        return "STRUCTURAL", "HIGH"
    return "UNAVAILABLE", "LOW"


def setup_regime(setup_type: str | None, regime: str | None,
                 volume: dict[str, Any]) -> dict[str, Any]:
    setup = str(setup_type or "").lower()
    market = str(regime or "unknown").lower().replace("_", " ").replace("-", " ")
    is_breakout = "breakout" in setup or "momentum" in setup
    status = "COMPATIBLE"
    penalty = 0.0
    reason = "setup is compatible with the current regime"
    if is_breakout and "range" in market:
        rv_status = volume.get("relative_volume_status")
        rv = number(volume.get("relative_volume"), allow_zero=True)
        if rv_status != AVAILABLE:
            status, penalty = "REDUCED", 25.0
            reason = "range breakout lacks usable volume confirmation"
        elif rv is None or rv < 1.5:
            status, penalty = "REDUCED", 20.0
            reason = "range breakout has weak volume confirmation"
        else:
            status, penalty = "REDUCED", 10.0
            reason = "range breakout is allowed only with exceptional volume confirmation"
    elif is_breakout and ("transition" in market or "mixed" in market):
        status, penalty = "REDUCED", 10.0
        reason = "breakout during regime transition has reduced reliability"
    return {
        "setup_regime_compatibility": status,
        "compatibility_penalty": penalty,
        "compatibility_reason": reason,
    }


def chase_assessment(*, price: Any, breakout_event: dict[str, Any] | None,
                     atr: Any, ema20: Any = None, ema50: Any = None,
                     volume: dict[str, Any] | None = None,
                     intraday_conflict: bool = False) -> dict[str, Any]:
    current = number(price)
    event = breakout_event or {}
    level = number(event.get("level"))
    atr_value = number(atr)
    extension_pct = None
    extension_atr = None
    if current is not None and level is not None:
        extension_pct = (current / level - 1.0) * 100.0
        if atr_value is not None:
            extension_atr = (current - level) / atr_value
    distances = {}
    for name, value in (("ema20", ema20), ("ema50", ema50)):
        baseline = number(value)
        distances[name] = (
            round((current / baseline - 1.0) * 100.0, 2)
            if current is not None and baseline is not None else None
        )
    rv = volume or {}
    rv_status = rv.get("relative_volume_status")
    rv_value = number(rv.get("relative_volume"), allow_zero=True)
    risk = "low"
    reasons: list[str] = []
    if extension_atr is not None and extension_atr > 2.0:
        risk = "high"
        reasons.append("price is more than 2 ATR above the breakout level")
    elif extension_atr is not None and extension_atr > 1.0:
        risk = "medium"
        reasons.append("price is more than 1 ATR above the breakout level")
    if extension_pct is not None and extension_pct >= 8.0:
        risk = "high"
        reasons.append("breakout extension is at least 8%")
    if extension_pct is not None and extension_pct >= 4.0 and rv_status != AVAILABLE:
        risk = "high"
        reasons.append("strong extension has no valid volume confirmation")
    if extension_pct is not None and extension_pct > 0 and rv_value is not None and rv_value < 1.0:
        risk = "high"
        reasons.append("breakout extension is unsupported by relative volume")
    if event.get("event") == "retest" and risk == "medium":
        risk = "low"
        reasons.append("a retest reduces extension risk")
    if intraday_conflict and risk != "high":
        risk = "medium"
        reasons.append("intraday timeframes conflict")
    return {
        "chase_risk": risk,
        "breakout_extension_pct": round(extension_pct, 2) if extension_pct is not None else None,
        "breakout_extension_atr": round(extension_atr, 2) if extension_atr is not None else None,
        "distance_from_ema_pct": distances,
        "breakout_level": level,
        "breakout_event": event.get("event"),
        "volume_status": rv_status,
        "reasons": reasons or ["no material extension was detected"],
    }


def apply_score_caps(entry_quality: float | None, risk_score: float | None, *,
                     preflight: dict[str, Any],
                     volume: dict[str, Any],
                     rr_rows: dict[str, dict[str, Any]],
                     execution: dict[str, Any] | None = None,
                     momentum_breakout: bool = False) -> dict[str, Any]:
    entry = float(entry_quality or 0.0)
    risk = float(risk_score or 0.0)
    caps: list[dict[str, Any]] = []

    def cap(value: float, limit: float, reason: str) -> float:
        if value > limit:
            caps.append({"cap": limit, "reason": reason})
        return min(value, limit)

    if not preflight.get("precision_allowed", False):
        entry = cap(entry, 30.0, "live data is stale or conflicting")
    if momentum_breakout and volume.get("relative_volume_status") != AVAILABLE:
        entry = cap(entry, 70.0, "momentum breakout volume confirmation is unavailable")
    available_rr = [row for row in (rr_rows or {}).values() if row.get("rr_tp1") is not None]
    passing_rr = [row for row in (rr_rows or {}).values() if row.get("status") == PASS]
    if not available_rr:
        entry = cap(entry, 50.0, "reward/risk is unavailable")
    elif not passing_rr:
        entry = cap(entry, 35.0, "all entry tiers fail minimum reward/risk")
    if execution is not None and execution.get("status") != PASS:
        entry = cap(entry, 40.0, "execution quality is unavailable or blocked")
        risk = min(risk, 50.0)
    if volume.get("relative_volume_status") != AVAILABLE:
        risk = min(risk, 70.0)
    return {"entry_quality_score": round(entry, 1), "risk_score": round(risk, 1), "caps": caps}
