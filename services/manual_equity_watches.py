"""Durable, manually researched equity Armed Watches.

These plans are entered deliberately from a reviewed research note. The
monitor only validates their fresh intraday entry condition; it never creates
an order or calls an LLM.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
import hashlib
import json
from typing import Any

from services import db
from services.data_quality import NY_TZ
from services import mexc_stock_futures


def config(cfg) -> dict[str, Any]:
    value = getattr(cfg, "manual_equity_armed_watch_cfg", None)
    if isinstance(value, dict):
        return value
    strategy = getattr(cfg, "strategy", {}) or {}
    value = strategy.get("manual_equity_armed_watch", {})
    return value if isinstance(value, dict) else {}


def _number(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number") from exc
    if number <= 0:
        raise ValueError(f"{field} must be positive")
    return number


def _optional_number(value: Any, field: str) -> float | None:
    if value is None:
        return None
    return _number(value, field)


def _plan_fingerprint(*, ticker: str, direction: str, setup_type: str,
                      low: float, high: float, stop: float,
                      targets: list[float], kind: str,
                      reclaim_level: float | None,
                      breakdown_level: float | None,
                      require_above_vwap: bool,
                      require_below_vwap: bool,
                      minimum_rr: float,
                      post_event_reviewed: bool,
                      post_event_date: Any,
                      mexc_offsession_enabled: bool) -> str:
    """Stable identity for one manually reviewed entry thesis.

    Scheduler seeds run repeatedly.  A terminal watch must not become a fresh
    alert again unless a reviewer materially changes its levels or structure.
    """
    payload = {
        "ticker": ticker.upper(), "direction": direction,
        "setup_type": setup_type, "entry": {
            "kind": kind, "low": low, "high": high,
            "reclaim_level": reclaim_level, "breakdown_level": breakdown_level,
            "require_above_vwap": require_above_vwap,
            "require_below_vwap": require_below_vwap,
        },
        "stop": stop, "targets": targets, "minimum_rr": minimum_rr,
        "post_event_reviewed": post_event_reviewed,
        "post_event_date": str(post_event_date) if post_event_reviewed else None,
        "mexc_offsession_enabled": mexc_offsession_enabled,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]


def _plan_item(ticker: str, plan: dict[str, Any], created_at: datetime) -> dict[str, Any]:
    direction = str(plan.get("direction") or "").lower()
    if direction not in {"long", "short"}:
        raise ValueError(f"{ticker}: direction must be long or short")
    entry = plan.get("entry") or {}
    low = _number(entry.get("zone_low"), f"{ticker}.entry.zone_low")
    high = _number(entry.get("zone_high"), f"{ticker}.entry.zone_high")
    if high < low:
        raise ValueError(f"{ticker}: entry zone_high must be at least zone_low")
    stop = _number(plan.get("stop_level"), f"{ticker}.stop_level")
    targets = [_number(value, f"{ticker}.targets") for value in plan.get("targets", [])]
    if not targets:
        raise ValueError(f"{ticker}: at least one target is required")
    valid = (stop < low and all(target > high for target in targets)) if direction == "long" else (
        stop > high and all(target < low for target in targets)
    )
    if not valid:
        raise ValueError(f"{ticker}: stop/targets are inconsistent with {direction} entry")
    midpoint = (low + high) / 2.0
    reward = abs(targets[0] - midpoint)
    risk = abs(stop - midpoint)
    minimum_rr = float(plan.get("minimum_rr", 1.2))
    if risk <= 0 or reward / risk < minimum_rr:
        raise ValueError(f"{ticker}: first target R:R is below {minimum_rr:.2f}")

    # Manual plans are intentionally small and configurable, but their entry
    # confirmation must still be explicit.  Preserve only the fields the
    # monitor understands so a typo cannot silently weaken an activation gate.
    kind = str(entry.get("kind") or (
        "pullback_reclaim" if direction == "long" else "rejection"
    )).lower()
    allowed_kinds = {"pullback_reclaim", "support_hold", "rejection", "breakdown_retest"}
    if kind not in allowed_kinds:
        raise ValueError(f"{ticker}: unsupported entry kind {kind!r}")
    reclaim_level = _optional_number(entry.get("reclaim_level"), f"{ticker}.entry.reclaim_level")
    breakdown_level = _optional_number(
        entry.get("breakdown_level"), f"{ticker}.entry.breakdown_level"
    )
    if reclaim_level is not None and not low <= reclaim_level <= high:
        raise ValueError(f"{ticker}: reclaim_level must be inside the entry zone")
    if breakdown_level is not None and not low <= breakdown_level <= high:
        raise ValueError(f"{ticker}: breakdown_level must be inside the entry zone")
    if kind == "pullback_reclaim" and direction != "long":
        raise ValueError(f"{ticker}: pullback_reclaim is a long-only entry kind")
    if kind == "breakdown_retest" and direction != "short":
        raise ValueError(f"{ticker}: breakdown_retest is a short-only entry kind")

    post_event_reviewed = bool(plan.get("post_event_reviewed", False))
    post_event_date = plan.get("post_event_event_date")
    if post_event_reviewed:
        if not post_event_date:
            raise ValueError(f"{ticker}: post_event_event_date is required for a post-event plan")
        try:
            date.fromisoformat(str(post_event_date))
        except ValueError as exc:
            raise ValueError(f"{ticker}: post_event_event_date must be YYYY-MM-DD") from exc

    expiry_hours = max(int(plan.get("expiry_hours", 48)), 1)
    setup_type = str(plan.get("setup_type") or "manual conditional entry")
    mexc_offsession_enabled = bool(
        plan.get("mexc_offsession_enabled", False)
        and direction == "long"
        and mexc_stock_futures.is_mexc_stock_future(ticker)
    )
    manual_plan_fingerprint = _plan_fingerprint(
        ticker=ticker, direction=direction, setup_type=setup_type,
        low=low, high=high, stop=stop, targets=targets, kind=kind,
        reclaim_level=reclaim_level, breakdown_level=breakdown_level,
        require_above_vwap=bool(entry.get("require_above_vwap", False)),
        require_below_vwap=bool(entry.get("require_below_vwap", False)),
        minimum_rr=minimum_rr, post_event_reviewed=post_event_reviewed,
        post_event_date=post_event_date,
        mexc_offsession_enabled=mexc_offsession_enabled,
    )
    return {
        "ticker": ticker.upper(),
        "mode": "speculative",
        "setup_type": setup_type,
        "created_at": created_at.isoformat(timespec="seconds"),
        "expires_at": (created_at + timedelta(hours=expiry_hours)).isoformat(timespec="seconds"),
        "conditions": {
            "origin": "MANUAL_SPEC",
            "pullback": {
                "price": low,
                "ceiling": high,
                "confirmation": str(entry.get("confirmation") or "support_hold").lower(),
                "kind": kind,
                "reclaim_level": reclaim_level,
                "breakdown_level": breakdown_level,
                "require_above_vwap": bool(entry.get("require_above_vwap", False)),
                "require_below_vwap": bool(entry.get("require_below_vwap", False)),
            },
            "trade": {
                "direction": direction,
                "entry_zone_low": low,
                "entry_zone_high": high,
                "requires_broker_short_confirmation": direction == "short",
                "research_source": "manual_chat_research",
            },
            "data": {"require_no_conflict": True, "require_fresh": True},
            "validation": {
                "data_integrity_version": 25,
                "spec_origin": "MANUAL_SPEC",
                "manual_directional_plan": True,
                "require_session_context": True,
                "require_fresh_structure": True,
                "minimum_rr": minimum_rr,
                "planned_rr_to_tp1": round(reward / risk, 2),
                # This explicit audit flag does not waive fresh regular-session
                # structure or VWAP confirmation at activation.
                "post_event_reviewed": post_event_reviewed,
                "post_event_event_date": str(post_event_date) if post_event_reviewed else None,
                # Explicit opt-in: a manual MEXC plan can use the separate
                # contract-native two-closed-15m breakout confirmation while
                # the US underlying is closed.  It remains manual-review only.
                "mexc_offsession_enabled": mexc_offsession_enabled,
                "manual_plan_fingerprint": manual_plan_fingerprint,
            },
        },
        "preferred_entry": midpoint,
        "confirmation_entry": None,
        "stop_level": stop,
        "targets": targets,
        "source_signal_id": None,
    }


def seed_armed_watches(cfg, conn, *, created_at: datetime | None = None) -> list[dict[str, Any]]:
    """Persist configured manual equity plans, refreshing instead of duplicating."""
    settings = config(cfg)
    if not settings.get("enabled", False):
        return []
    created_at = created_at or datetime.now(NY_TZ)
    created: list[dict[str, Any]] = []
    for raw_ticker, raw_plan in (settings.get("plans", {}) or {}).items():
        if not isinstance(raw_plan, dict) or not raw_plan.get("enabled", False):
            continue
        ticker = str(raw_ticker).upper().strip()
        item = _plan_item(ticker, raw_plan, created_at)
        watch_id, is_new = db.upsert_armed_watch(conn, item)
        created.append({"watch_id": watch_id, "ticker": ticker,
                        "direction": item["conditions"]["trade"]["direction"],
                        "created": is_new})
    return created
