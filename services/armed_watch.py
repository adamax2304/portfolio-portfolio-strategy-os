"""Deterministic lifecycle for conditional entry ideas.

Normal equity watches are checked only during the US regular session.  An
explicitly eligible MEXC speculative watch has a separate off-session monitor
using fresh MEXC 15-minute/one-hour structure.  Either monitor can only create
a manual-review alert; neither can create a transaction, call an LLM, or place
an order.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import pandas as pd
import requests

from services import (db, digest, event_calendar, global_market_risk, intraday_data,
                      intraday_setup, intraday_timeframes, live_quote, mexc_stock_futures, sector_context,
                      speculative_data_quality)
from services.data_quality import NY_TZ

log = logging.getLogger("armed_watch")

WATCHING = "WATCHING"
EVENT_BLOCKED = "EVENT_BLOCKED"
LEVELS_STALE = "LEVELS_STALE"
READY_FOR_RECALCULATION = "READY_FOR_RECALCULATION"
ACTIVE = "ACTIVE"
TRIGGERED = "TRIGGERED"
EXPIRED = "EXPIRED"
CANCELLED = "CANCELLED"


def _read(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    try:
        return value[key]
    except (KeyError, IndexError, TypeError):
        return getattr(value, key, default)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if number > 0 else None
    except (TypeError, ValueError):
        return None


def _cfg(cfg) -> dict[str, Any]:
    value = getattr(cfg, "armed_watch_cfg", None)
    if isinstance(value, dict):
        return value
    strategy = getattr(cfg, "strategy", {}) or {}
    value = strategy.get("armed_watch", {})
    return value if isinstance(value, dict) else {}


def _expiry(cfg, mode: str, created_at: datetime, *, spec_style: str | None = None) -> datetime:
    settings = _cfg(cfg)
    default_days = {"core": 30, "opportunity": 14, "speculative": 7}
    configured = settings.get("expiry_days_by_mode", {}) or {}
    days = max(int(configured.get(mode, default_days.get(mode, 7))), 1)
    if mode == "speculative" and str(spec_style or "").upper() == "SWING":
        swing_cfg = getattr(cfg, "speculative_swing_cfg", {}) or {}
        days = max(int(swing_cfg.get("watch_expiry_days", 14)), 1)
    return created_at + timedelta(days=days)


def _entry_levels(signal: Any) -> tuple[float | None, float | None]:
    tiers = _read(signal, "entry_tiers", {}) or {}
    rr_rows = _read(signal, "reward_risk_by_tier", {}) or {}
    if rr_rows:
        tiers = {
            name: value for name, value in tiers.items()
            if (rr_rows.get(name) or {}).get("status") == speculative_data_quality.PASS
        }
    # A speculative watch uses the lower aggressive tier as its pullback
    # limit. Core/opportunity uses the explicitly labelled preferred level;
    # otherwise an NVO-style "preferred 46.13" plan could be silently stored
    # as an immediate 47.07 entry.
    action = str(_read(signal, "action", "")).lower()
    mode = str(_read(signal, "mode", "")).lower()
    review_details = _read(signal, "ai_review_details", {}) or {}
    confirmation_policy = review_details.get("entry_confirmation_policy") or {}
    confirmation_only = str(confirmation_policy.get("mode") or "").upper() == "CONFIRMATION_ONLY"
    pullback = (
        _number(tiers.get("aggressive"))
        if action == "armed_watch" and mode == "speculative" and not confirmation_only else None
    )
    preferred = (
        None if confirmation_only else
        pullback or _number(tiers.get("preferred")) or _number(_read(signal, "entry_price"))
    )
    confirmation = _number(tiers.get("confirmation"))
    if confirmation is None:
        breakout = _read(signal, "breakout_event") or {}
        trigger = _number(breakout.get("level") or breakout.get("price"))
        direction = _signal_direction(signal, review_details)
        if trigger is not None and (
                preferred is None or direction == "long" and trigger > preferred
                or direction == "short" and trigger < preferred):
            confirmation = trigger
    return preferred, confirmation


def _signal_direction(signal: Any, review_details: dict[str, Any]) -> str | None:
    """Return the immutable directional thesis attached to a speculative plan.

    TradeSignal predates short-capable Technical Spec and therefore does not
    declare ``direction`` as a dataclass field.  Newer producers place it in
    either the signal payload or the structured setup packet.  Falling back to
    LONG would turn an incomplete short plan into a seemingly valid long plan,
    so this deliberately returns ``None`` when neither source is explicit.
    """
    technical = review_details.get("intraday_setup_v2") or {}
    swing = review_details.get("swing_setup_v1") or {}
    construction = review_details.get("trade_construction") or {}
    direction = str(
        _read(signal, "direction")
        or technical.get("direction")
        or swing.get("direction")
        or construction.get("direction")
        or ""
    ).lower()
    return direction if direction in {"long", "short"} else None


def _swing_trigger_retrace_limit(cfg: Any | None, validation: dict[str, Any]) -> float:
    """Return the bounded distance at which a Swing trigger is stale."""
    stored = _number(validation.get("max_trigger_retrace_pct"))
    if stored is not None:
        return stored
    swing_cfg = getattr(cfg, "speculative_swing_cfg", {}) or {} if cfg is not None else {}
    value = _number(swing_cfg.get("max_trigger_retrace_pct"))
    if value is None:
        value = _number(swing_cfg.get("max_trigger_extension_pct"))
    return value if value is not None else 3.0


def live_structure_status(row: Any, price: float | None, *, cfg: Any | None = None) -> dict[str, Any]:
    """Validate stored levels against a current executable price.

    This precedes entry confirmation. A breached stop or a distant confirmation
    trigger needs a fresh technical construction, not a dormant WARM watch.
    """
    if price is None or price <= 0:
        return {
            "valid": False,
            "status": READY_FOR_RECALCULATION,
            "reason_code": "CURRENT_PRICE_UNAVAILABLE",
            "reason": "current executable price is unavailable for structural validation",
        }
    conditions = _conditions(row)
    validation = conditions.get("validation") or {}
    direction = _watch_direction(conditions)
    stop = _number(row["stop_level"])
    confirmation = _number(row["confirmation_entry"])
    if stop is None:
        return {
            "valid": False,
            "status": READY_FOR_RECALCULATION,
            "reason_code": "STRUCTURAL_STOP_UNAVAILABLE",
            "reason": "stored structural stop is unavailable",
        }
    if (direction == "long" and price <= stop) or (direction == "short" and price >= stop):
        comparison = "at/below" if direction == "long" else "at/above"
        return {
            "valid": False,
            "hard_invalidation": True,
            "status": LEVELS_STALE,
            "reason_code": "STRUCTURAL_STOP_BREACHED",
            "reason": (
                f"current {direction} price {price:.6f} is {comparison} "
                f"structural stop {stop:.6f}"
            ),
            "price": round(price, 6), "stop": round(stop, 6),
        }
    if str(validation.get("spec_style") or "").upper() == "SWING" and confirmation is not None:
        retrace_pct = (
            (confirmation / price - 1.0) * 100.0
            if direction == "long" else (price / confirmation - 1.0) * 100.0
        )
        limit = _swing_trigger_retrace_limit(cfg, validation)
        if retrace_pct > limit:
            side = "below" if direction == "long" else "above"
            return {
                "valid": False,
                "status": LEVELS_STALE,
                "reason_code": "CONFIRMATION_TRIGGER_TOO_DISTANT",
                "reason": (
                    f"current price is {retrace_pct:.2f}% {side} the stored "
                    f"{direction} confirmation trigger (limit {limit:.2f}%)"
                ),
                "price": round(price, 6),
                "confirmation_entry": round(confirmation, 6),
                "trigger_retrace_pct": round(retrace_pct, 2),
                "max_trigger_retrace_pct": round(limit, 2),
            }
    return {"valid": True, "direction": direction, "price": round(price, 6), "stop": round(stop, 6)}


def activation_contract_status(cfg: Any, signal: Any) -> dict[str, Any]:
    """Validate the minimum deterministic contract for an activatable plan.

    A WATCH may be broad in research storage, but an ``armed_watch`` is a
    capital-adjacent monitor: it needs a real setup, explicit direction and
    coherent entry/stop/target geometry before it can be persisted or shown as
    an automatic user alert.  This is intentionally independent from the
    later live activation checks, which re-evaluate structure at trigger time.
    """
    mode = str(_read(signal, "mode", "")).lower()
    if mode == "spec":
        mode = "speculative"
    if mode != "speculative":
        return {
            "valid": True, "persistable": True, "activation_ready": True,
            "reason": None, "reason_code": None,
        }

    review_details = _read(signal, "ai_review_details", {}) or {}
    confirmation_policy = review_details.get("entry_confirmation_policy") or {}
    confirmation_only = str(confirmation_policy.get("mode") or "").upper() == "CONFIRMATION_ONLY"
    warm_watch = str(review_details.get("watch_stage") or "").upper() == "WARM"
    event_context = _read(signal, "event_context", {}) or review_details.get("event_context") or {}
    if bool(event_context.get("event_block", False)) and not warm_watch:
        return {
            "valid": False, "reason_code": "EVENT_BLOCKED",
            "reason": "activation contract is blocked by a current material event",
        }
    if not bool(_read(signal, "activation_allowed", True)) and not warm_watch:
        return {
            "valid": False, "reason_code": "ACTIVATION_NOT_ALLOWED",
            "reason": "candidate requires recalculation before any activation watch",
        }
    if str(_read(signal, "signal_status", "READY")).upper() != "READY":
        return {
            "valid": False, "reason_code": "SIGNAL_NOT_READY",
            "reason": "candidate data-integrity status is not READY",
        }
    if not bool(_read(signal, "precision_allowed", True)):
        return {
            "valid": False, "reason_code": "PRECISION_NOT_ALLOWED",
            "reason": "candidate lacks precise enough data for an activation watch",
        }
    if str(_read(signal, "data_freshness", "FRESH")).upper() != "FRESH":
        return {
            "valid": False, "reason_code": "DATA_NOT_FRESH",
            "reason": "candidate market data is not fresh enough for an activation watch",
        }
    if _read(signal, "data_conflict") is not None:
        return {
            "valid": False, "reason_code": "DATA_CONFLICT",
            "reason": "candidate has unresolved conflicting market data",
        }
    rr_rows = _read(signal, "reward_risk_by_tier", {}) or {}
    if rr_rows and not any(
        row.get("status") == speculative_data_quality.PASS
        for row in rr_rows.values()
    ):
        return {
            "valid": False, "reason_code": "REWARD_RISK_UNAVAILABLE",
            "reason": "no entry tier has a validated reward-to-risk profile",
        }
    if str(_read(signal, "setup_regime_compatibility", "COMPATIBLE")).upper() == "BLOCKED":
        return {
            "valid": False, "reason_code": "SETUP_REGIME_BLOCKED",
            "reason": "current market regime blocks this setup",
        }
    execution = _read(signal, "execution_quality")
    if execution is not None and not bool(execution.get("activation_allowed", False)) and not warm_watch:
        return {
            "valid": False, "reason_code": "EXECUTION_QUALITY_BLOCKED",
            "reason": "execution-quality checks block activation",
        }
    manual_plan = bool(review_details.get("manual_directional_plan"))
    setup_type = str(_read(signal, "setup_type", "") or "").strip()
    normalized_setup = setup_type.casefold().replace("_", " ").strip()
    if not setup_type or normalized_setup in {"none", "n/a", "na", "unknown", "unavailable"}:
        return {
            "valid": False, "reason_code": "MISSING_STRUCTURAL_SETUP",
            "reason": "activation contract lacks a classified structural setup",
        }

    direction = _signal_direction(signal, review_details)
    preferred, confirmation = _entry_levels(signal)
    raw_tiers = _read(signal, "entry_tiers", {}) or {}
    has_explicit_pullback_tier = bool(
        _number(raw_tiers.get("aggressive"))
        or _number(raw_tiers.get("preferred"))
    )
    stop = _number(_read(signal, "stop_price"))
    targets = [value for value in (
        _number(item) for item in (_read(signal, "target_prices", []) or [])
    ) if value is not None]
    if (preferred is None and confirmation is None) or stop is None or not targets:
        return {
            "valid": False, "reason_code": "INCOMPLETE_TRADE_PLAN",
            "reason": "activation contract requires entry, structural stop and target",
        }

    entries = [value for value in (preferred, confirmation) if value is not None]
    direction_source = "structured"
    if direction is None:
        # Older long-only producers did not serialize a direction field. A
        # direction may be inferred only when the levels themselves are
        # unambiguous; that is safer than a silent default and preserves valid
        # historical long plans while still rejecting contradictory geometry.
        if stop < min(entries) and any(target > max(entries) for target in targets):
            direction, direction_source = "long", "derived_geometry"
        elif stop > max(entries) and any(target < min(entries) for target in targets):
            direction, direction_source = "short", "derived_geometry"
        elif manual_plan:
            direction, direction_source = "long", "manual_default"
        else:
            return {
                "valid": False, "reason_code": "MISSING_DIRECTION",
                "reason": "activation contract lacks an explicit or unambiguous trade direction",
            }
    if direction == "long":
        if any(stop >= entry for entry in entries) or not any(target > max(entries) for target in targets):
            return {
                "valid": False, "reason_code": "INVALID_LONG_GEOMETRY",
                "reason": "long plan must place stop below entry and target above entry",
            }
        if (has_explicit_pullback_tier and preferred is not None
                and confirmation is not None and confirmation <= preferred):
            return {
                "valid": False, "reason_code": "INVALID_LONG_CONFIRMATION",
                "reason": "long confirmation must be above the preferred pullback entry",
            }
    else:
        if any(stop <= entry for entry in entries) or not any(target < min(entries) for target in targets):
            return {
                "valid": False, "reason_code": "INVALID_SHORT_GEOMETRY",
                "reason": "short plan must place stop above entry and target below entry",
            }
        if (has_explicit_pullback_tier and preferred is not None
                and confirmation is not None and confirmation >= preferred):
            return {
                "valid": False, "reason_code": "INVALID_SHORT_CONFIRMATION",
                "reason": "short confirmation must be below the preferred pullback entry",
            }

    # WARM bypasses only agent/event completion. It can never bypass stale
    # price/level geometry at construction time.
    is_swing = str(review_details.get("spec_style") or "").upper() == "SWING"
    swing_setup = review_details.get("swing_setup_v1") or {}
    reference_price = _number(swing_setup.get("price")) or _number(_read(signal, "entry_price"))
    if is_swing and reference_price is not None:
        pseudo_row = {
            "stop_level": stop,
            "confirmation_entry": confirmation,
            "conditions_json": json.dumps({
                "trade": {"direction": direction},
                "validation": {
                    "spec_style": "SWING",
                    "max_trigger_retrace_pct": (
                        (getattr(cfg, "speculative_swing_cfg", {}) or {}).get(
                            "max_trigger_retrace_pct"
                        )
                    ),
                },
            }),
        }
        structure = live_structure_status(pseudo_row, reference_price, cfg=cfg)
        if not structure.get("valid"):
            return {
                "valid": False,
                "reason_code": structure.get("reason_code"),
                "reason": structure.get("reason"),
            }

    settings = _cfg(cfg)
    origin = str(review_details.get("spec_origin") or "AUTO_SPEC").upper()
    is_automatic = not manual_plan and not origin.startswith("MANUAL")
    validation = {
        "event_check": review_details.get("event_check") or {},
        "agent_pipeline_status": str(
            (review_details.get("decision_trace") or {}).get("agent_pipeline_status") or ""
        ).lower(),
        "spec_lane": str(review_details.get("spec_lane") or "").upper(),
    }
    if (is_automatic and not warm_watch
            and bool(settings.get("require_complete_agent_pipeline_for_auto_spec_watch", False))):
        if validation["agent_pipeline_status"] != "applied":
            return {
                "valid": False, "reason_code": "AGENT_PIPELINE_INCOMPLETE",
                "reason": "automatic watch requires a completed per-signal agent pipeline",
            }
    if (is_automatic and not warm_watch
            and bool(settings.get("require_current_event_check_for_auto_spec_watch", False))):
        is_swing = str(review_details.get("spec_style") or "").upper() == "SWING"
        if is_swing:
            swing_context = review_details.get("swing_context") or {}
            signal_type = str(swing_context.get("signal_type") or "").upper()
            event_gate = str(swing_context.get("event_gate") or "").upper()
            allowed = (
                {"MATERIAL_EVENT_PRESENT"}
                if signal_type == "CATALYST_SWING"
                else {"NO_MATERIAL_EVENT_RISK"}
            )
            if (str(swing_context.get("gate_status") or "").upper() != "PASS"
                    or event_gate not in allowed):
                return {
                    "valid": False, "reason_code": "EVENT_RESEARCH_INCOMPLETE",
                    "reason": "automatic Swing watch requires its current event/context gate",
                }
        else:
            event_status = str(validation["event_check"].get("status") or "").upper()
            allowed = (
                {"MATERIAL_EVENT_PRESENT"}
                if validation["spec_lane"] == intraday_setup.EVENT_SPEC
                else {"NO_MATERIAL_EVENT_RISK", "PASS"}
            )
            if event_status not in allowed:
                return {
                    "valid": False, "reason_code": "EVENT_RESEARCH_INCOMPLETE",
                    "reason": "automatic watch requires a current confirmed event/news check",
                }

    activation_blockers = []
    if warm_watch:
        activation_blockers.append("RESEARCH_REVIEW_PENDING")
        if bool(event_context.get("event_block", False)):
            activation_blockers.append("EVENT_BLOCKED")
        if not bool(_read(signal, "activation_allowed", True)):
            activation_blockers.append("LEVEL_RECALCULATION_REQUIRED")
    return {
        # ``valid`` is retained for the persistence contract. WARM research
        # observations are structurally coherent enough to store, but are
        # explicitly not capital-adjacent until a reviewed scan replaces them.
        "valid": True, "persistable": True,
        "activation_ready": not warm_watch,
        "status": "WARM_RESEARCH_ONLY" if warm_watch else "ACTIVATION_CONTRACT_READY",
        "activation_blockers": activation_blockers,
        "reason": None, "reason_code": None,
        "direction": direction, "preferred_entry": preferred,
        "confirmation_entry": confirmation, "stop": stop, "targets": targets,
        "direction_source": direction_source,
    }


def sync_signal(cfg, conn, signal: Any, *, source_signal_id: int | None = None,
                created_at: datetime | None = None) -> tuple[int, bool] | None:
    """Persist one ARMED WATCH emitted by the existing signal pipeline."""
    action = str(_read(signal, "action", "")).lower()
    if action not in {"armed_watch", "watch", "conditional_opportunity", "pending_entry"}:
        return None
    mode = str(_read(signal, "mode", "speculative")).lower()
    if mode == "spec":
        mode = "speculative"
    review_details = _read(signal, "ai_review_details", {}) or {}
    confirmation_policy = review_details.get("entry_confirmation_policy") or {}
    confirmation_only = str(confirmation_policy.get("mode") or "").upper() == "CONFIRMATION_ONLY"
    warm_watch = str(review_details.get("watch_stage") or "").upper() == "WARM"
    spec_origin = str(review_details.get("spec_origin") or (
        "AUTO_SPEC" if mode == "speculative" else mode.upper()
    )).upper()
    spec_style = str(review_details.get("spec_style") or "MOMENTUM").upper()
    is_swing = mode == "speculative" and spec_style == "SWING"
    is_manual_directional_plan = bool(review_details.get("manual_directional_plan"))
    # Momentum discovery can remain broad, but a persisted automatic plan
    # must carry the concrete, fresh event-safety result that was available
    # when its levels were built.  This is intentionally separate from the
    # calendar block above: no event is a checked conclusion, not a default.
    is_auto_momentum = (
        mode == "speculative" and not is_swing and not is_manual_directional_plan
    )
    swing_cfg = getattr(cfg, "speculative_swing_cfg", {}) or {}
    capital_safety = review_details.get("capital_safety") or {}
    if mode == "opportunity" and (
            action != "armed_watch"
            or not capital_safety.get("can_allocate_capital")
            or float(_read(signal, "amount_usd", 0.0) or 0.0) <= 0):
        return None
    rr_rows = _read(signal, "reward_risk_by_tier", {}) or {}
    compatibility = str(_read(signal, "setup_regime_compatibility", "COMPATIBLE")).upper()
    execution = _read(signal, "execution_quality")
    setup_type = str(_read(signal, "setup_type", "") or "")
    volume = _read(signal, "volume_confirmation", {}) or {}
    event = _read(signal, "event_context", {}) or {}
    if (bool(event.get("event_block", False)) or not bool(
            _read(signal, "activation_allowed", True)
    )) and not warm_watch:
        # A reference zone can remain in the signal audit, but it must not
        # become an activatable monitor while an earnings/event rebuild is due.
        return None
    if mode == "speculative":
        contract = activation_contract_status(cfg, signal)
        if not contract.get("valid"):
            log.info(
                "not persisting speculative armed watch %s: %s",
                _read(signal, "ticker", "unknown"), contract.get("reason_code"),
            )
            return None
        if str(_read(signal, "signal_status", "READY")).upper() != "READY":
            return None
        if not bool(_read(signal, "precision_allowed", True)) and not warm_watch:
            return None
        if str(_read(signal, "data_freshness", "FRESH")).upper() != "FRESH":
            return None
        if _read(signal, "data_conflict") is not None:
            return None
        if rr_rows and not any(
            row.get("status") == speculative_data_quality.PASS
            for row in rr_rows.values()
        ):
            return None
        if compatibility == "BLOCKED":
            return None
        if (execution is not None and not bool(execution.get("activation_allowed", False))
                and not warm_watch):
            return None
    elif action == "watch":
        # Plain CORE/OPPORTUNITY watch ideas are not activatable; only
        # explicit conditional/armed actions enter this lifecycle.
        if not (_read(signal, "ai_review_details", {}) or {}).get("armed_watch"):
            return None
    created_at = created_at or datetime.now()
    preferred, confirmation = _entry_levels(signal)
    settings = _cfg(cfg)
    spec_cfg = getattr(cfg, "speculative_cfg", {}) or {}
    mexc_cfg = getattr(cfg, "mexc_stock_futures_cfg", {}) or {}
    mexc_offsession = (mexc_cfg.get("offsession_spec", {}) or {})
    is_mexc = mexc_stock_futures.is_mexc_stock_future(str(_read(signal, "ticker", "")))
    decision_trace = review_details.get("decision_trace") or {}
    construction = review_details.get("trade_construction") or {}
    conditions = {
        "origin": spec_origin,
        "technical_setup_v2": (
            (_read(signal, "ai_review_details", {}) or {}).get("intraday_setup_v2")
        ),
        "trade": ({
            "direction": str(
                (review_details.get("swing_setup_v1") or {}).get("direction") or "long"
            ).lower(),
            "style": spec_style,
        } if is_swing else None),
        "pullback": {
            "price": preferred,
            "confirmation": "support_hold",
            "support_tolerance_pct": float(settings.get("support_tolerance_pct", 1.0)),
        } if preferred else None,
        "breakout": {
            "price": confirmation,
            "confirmation": "price_structure",
            "min_volume_ratio": float(
                confirmation_policy.get("min_activation_rvol")
                or settings.get("breakout_min_volume_ratio", 1.25)
            ),
        } if confirmation else None,
        "data": {"require_no_conflict": True, "require_fresh": True},
        "validation": {
            "data_integrity_version": 28 if is_swing else 26,
            "spec_origin": spec_origin,
            "watch_stage": "WARM" if warm_watch else "REVIEWED",
            "spec_style": spec_style if mode == "speculative" else None,
            "swing_setup_fingerprint": review_details.get("swing_setup_fingerprint"),
            "swing_signal_type": review_details.get("swing_signal_type"),
            "swing_score": _number(_read(signal, "score")) if is_swing else None,
            "swing_score_components": (
                (review_details.get("swing_setup_v1") or {}).get("components")
                if is_swing else None
            ),
            "swing_reference_price": (
                (review_details.get("swing_setup_v1") or {}).get("price")
                if is_swing else None
            ),
            "trigger_extension_pct": (
                (review_details.get("swing_setup_v1") or {}).get("trigger_extension_pct")
                if is_swing else None
            ),
            "trigger_retrace_pct": (
                (review_details.get("swing_setup_v1") or {}).get("trigger_retrace_pct")
                if is_swing else None
            ),
            "max_trigger_retrace_pct": (
                float(swing_cfg.get(
                    "max_trigger_retrace_pct",
                    swing_cfg.get("max_trigger_extension_pct", 3.0),
                )) if is_swing else None
            ),
            "swing_context": review_details.get("swing_context") if is_swing else None,
            "event_context": event,
            "levels_status": _read(signal, "levels_status", "CURRENT"),
            "current_entry_readiness": _read(signal, "entry_quality_score"),
            "risk_control_quality": _read(signal, "risk_control_quality_score"),
            "analysis_ticker": _read(signal, "analysis_ticker"),
            "execution_venue": _read(signal, "execution_venue"),
            "execution_scale": (
                (_read(signal, "data_integrity_audit", {}) or {}).get("execution_scale")
                or (review_details.get("swing_setup_v1") or {}).get("execution_scale")
            ),
            "external_underlying_levels_verified": bool(
                is_mexc
                and _read(signal, "analysis_ticker")
                and not (
                    (_read(signal, "data_integrity_audit", {}) or {}).get("execution_scale")
                    or (review_details.get("swing_setup_v1") or {}).get("execution_scale")
                )
                and str(_read(signal, "data_source", "") or "").lower()
                not in {"mexc", "mexc_usdt", "mexc_native_pending"}
            ),
            "reward_risk_by_tier": rr_rows,
            "enforce_tier_rr": bool(rr_rows),
            "minimum_rr": float(
                swing_cfg.get("min_live_rr_to_tp1", 1.6) if is_swing else
                spec_cfg.get("trade_construction", {}).get("min_rr_to_tp1", 1.2)
            ),
            "setup_regime_compatibility": compatibility,
            "market_regime": _read(signal, "market_regime"),
            "volume_confirmation": volume,
            "entry_confirmation_policy": confirmation_policy or None,
            "require_volume_expansion_at_activation": bool(
                confirmation_only and confirmation_policy.get("require_volume_expansion", True)
            ),
            "execution_quality": execution,
            "planned_position_usd": float(_read(signal, "amount_usd", 0.0) or 0.0),
            "activation_contract": contract if mode == "speculative" else None,
            "require_agent_review_for_entry_ready": bool(
                mode == "speculative"
                and settings.get("require_agent_review_for_entry_ready", False)
            ),
            "agent_pipeline_status": str(
                decision_trace.get("agent_pipeline_status") or ""
            ).lower(),
            "agent_verdict": str(_read(signal, "ai_verdict", "") or "").lower(),
            "agent_reason": _read(signal, "ai_reason"),
            "require_explicit_event_check": bool(
                review_details.get("require_explicit_event_check", False)
                or is_auto_momentum
            ),
            "event_check": review_details.get("event_check"),
            "event_safety_contract": "momentum_event_v1" if is_auto_momentum else None,
            "human_review_required": bool(review_details.get("human_review_required", False)),
            "catalyst_quality": str(review_details.get("catalyst_quality") or "").lower(),
            "chase_risk": str(review_details.get("chase_risk") or "").lower(),
            # ``delivery`` is the persisted final action.  The construction
            # layer may recommend BUY while the safety path deliberately
            # downgrades it to an ARMED WATCH; preserve that provenance in a
            # separate field instead of rendering contradictory semantics.
            "delivery": action,
            "requested_delivery": str(construction.get("delivery") or action).lower(),
            "delivery_reason": construction.get("delivery_reason"),
            "spec_lane": str(review_details.get("spec_lane") or "").upper(),
            "opportunity_capital_safety": (
                capital_safety if mode == "opportunity" else None
            ),
            "opportunity_bundle_fingerprint": (
                review_details.get("opportunity_research_bundle_fingerprint")
                if mode == "opportunity" else None
            ),
            "contract_size": (
                execution.get("contract_size")
                if isinstance(execution, dict) else None
            ),
            # Volume remains visible as advisory context, but a missing free
            # feed cannot prevent a fresh price-structure activation.
            "require_session_rvol": bool(
                not is_swing and
                ((_read(signal, "ai_review_details", {}) or {}).get("spec_lane")
                 == intraday_setup.TECHNICAL_SPEC)
            ),
            "require_session_context": (
                not is_swing and (
                    confirmation_only or
                    "momentum" in setup_type.lower() or "breakout" in setup_type.lower()
                )
            ),
            "require_fresh_structure": (
                not is_swing and (
                    "momentum" in setup_type.lower() or "breakout" in setup_type.lower()
                )
            ),
            "require_15m_breakout_hold": (
                not is_swing and (
                    "momentum" in setup_type.lower() or "breakout" in setup_type.lower()
                )
            ),
            "max_breakout_extension_pct": float(
                settings.get("max_breakout_extension_pct", 4.0)
            ),
            "max_activation_stop_pct": float(
                swing_cfg.get("max_stop_pct", 10.0) if is_swing else
                settings.get("max_activation_stop_pct", 8.0)
            ),
            "min_activation_stop_pct": float(
                swing_cfg.get("min_stop_pct", 2.5) if is_swing else
                settings.get("min_activation_stop_pct", 0.0)
            ),
            # This is a separate confirmation lane.  It never turns an
            # arbitrary MEXC contract into a watch; it only re-checks an
            # already valid speculative ARMED WATCH after the US session.
            "mexc_offsession_enabled": False,
        },
    }
    conditions = {key: value for key, value in conditions.items() if value is not None}
    item = {
        "ticker": str(_read(signal, "ticker", "")).upper(),
        "mode": mode,
        "setup_type": str(_read(signal, "setup_type") or "conditional_entry"),
        "created_at": created_at.isoformat(timespec="seconds"),
        "expires_at": _expiry(
            cfg, mode, created_at, spec_style=spec_style
        ).isoformat(timespec="seconds"),
        "conditions": conditions,
        "preferred_entry": preferred,
        "confirmation_entry": confirmation,
        "stop_level": _number(_read(signal, "stop_price")),
        "targets": list(_read(signal, "target_prices", []) or []),
        "source_signal_id": source_signal_id,
    }
    if not item["ticker"] or (preferred is None and confirmation is None):
        return None
    if mode == "speculative" and (
        item["stop_level"] is None or not item["targets"]
    ):
        return None
    if mode in {"core", "opportunity"} and (
        item["stop_level"] is None or not item["targets"] or not rr_rows
    ):
        # Non-speculative accumulation can still be researched and rendered as
        # a reference WATCH, but it cannot be an auto-activating tactical
        # watch without a complete construction.
        return None
    return db.upsert_armed_watch(conn, item)


def backfill_pending_signals(cfg, conn) -> int:
    """One-time/lazy bridge for ARMED WATCH rows created before this engine."""
    rows = conn.execute(
        """SELECT * FROM trade_signals s
           WHERE s.action='armed_watch' AND s.status='pending'
             AND NOT EXISTS (
               SELECT 1 FROM armed_watch w WHERE w.source_signal_id=s.id
             )
           ORDER BY s.id ASC"""
    ).fetchall()
    created = 0
    for row in rows:
        trace: dict[str, Any] = {}
        try:
            trace = json.loads(row["source_payload_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
        # Historic pending rows can be retained for audit, but they cannot be
        # backfilled into a fresh activatable monitor without the immutable
        # current decision/activation contract.
        if str(trace.get("decision_contract_version") or "") != "trade_signal_v2":
            db.set_trade_signal_status(conn, int(row["id"]), "expired")
            log.warning("expired legacy armed-watch signal id=%s during backfill", row["id"])
            continue
        signal = {
            "ticker": row["ticker"], "mode": row["mode"], "action": row["action"],
            "setup_type": row["setup_type"], "entry_price": row["entry_price"],
            "stop_price": row["stop_price"],
            "target_prices": json.loads(row["target_prices_json"] or "[]"),
            "entry_tiers": trace.get("entry_tiers") or {},
            "signal_status": (trace.get("data_integrity") or {}).get(
                "signal_status", "UNVERIFIED"
            ),
            "precision_allowed": (trace.get("data_integrity") or {}).get(
                "precision_allowed", False
            ),
            "data_freshness": (trace.get("data") or {}).get("freshness"),
            "data_conflict": (trace.get("data") or {}).get("conflict"),
            "analysis_ticker": (trace.get("data") or {}).get("analysis_ticker"),
            "execution_venue": (trace.get("data") or {}).get("execution_venue"),
            "reward_risk_by_tier": (trace.get("data_integrity") or {}).get(
                "reward_risk_by_tier"
            ) or {},
            "volume_confirmation": (trace.get("data_integrity") or {}).get(
                "volume_confirmation"
            ) or {},
            "setup_regime_compatibility": (trace.get("data_integrity") or {}).get(
                "setup_regime_compatibility"
            ),
            "execution_quality": (trace.get("data_integrity") or {}).get(
                "execution_quality"
            ),
            "ai_review_details": trace.get("ai_review") or {},
        }
        try:
            created_at = datetime.fromisoformat(row["created_at"])
        except (TypeError, ValueError):
            created_at = datetime.now()
        result = sync_signal(
            cfg, conn, signal, source_signal_id=int(row["id"]), created_at=created_at
        )
        if result and result[1]:
            created += 1
    return created


def _source_signal_has_current_contract(conn, row: Any) -> bool:
    """Return whether a signal-backed watch has the immutable v2 contract.

    Manual/seeded watches deliberately have no ``source_signal_id`` and keep
    their dedicated manual-plan validation route.  Automated signal watches
    must always be traceable to the current contract before activation.
    """
    source_signal_id = _read(row, "source_signal_id")
    if not source_signal_id:
        return True
    source = conn.execute(
        "SELECT source_payload_json FROM trade_signals WHERE id=?",
        (int(source_signal_id),),
    ).fetchone()
    if source is None:
        return False
    try:
        payload = json.loads(source["source_payload_json"] or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    return str(payload.get("decision_contract_version") or "") == "trade_signal_v2"


def revalidate_activation_contract(conn, *, checked_at: str | None = None) -> int:
    """Quarantine every signal-backed watch missing the current contract.

    This runs on each monitor/startup rather than only as a one-time migration:
    a process loaded before deployment could otherwise create a stale watch
    *after* the migration had already completed.
    """
    changed = db.expire_precontract_pending_capital_signals(conn)
    at = checked_at or datetime.now().isoformat(timespec="seconds")
    # Historical TRIGGERED rows are evidence of what was sent at the time and
    # are deliberately left untouched.  Only a pending/active watch can ever
    # become a new capital-bearing alert.
    for row in db.armed_watches(conn, status=[WATCHING, ACTIVE], limit=1000):
        conditions = _conditions(row)
        validation = conditions.get("validation") or {}
        # Warm watches deliberately store a candidate before the expensive
        # research/event review is complete. They are non-activatable and must
        # remain observable rather than being mistaken for a legacy unsafe
        # watch and silently removed from the queue.
        if str(validation.get("watch_stage") or "").upper() == "WARM":
            continue
        # Direct MEXC/manual monitors have no trade_signals row by design;
        # their conditions carry the immutable activation contract instead.
        # Only a watch that actually references a source signal can fail this
        # particular provenance check.
        if row["source_signal_id"] is not None and not _source_signal_has_current_contract(conn, row):
            conditions["recalculation_required"] = True
            conditions["recalculation_contract"] = "armed_watch_activation_v3"
            db.update_armed_watch_conditions(
                conn, int(row["id"]), conditions=conditions,
                status=READY_FOR_RECALCULATION,
                reason="source signal lacks current decision/activation contract",
                checked_at=at,
            )
            changed += 1
            continue
        if (str(row["mode"]).lower() != "speculative"
                or str(row["ticker"]).upper().startswith("CRYPTO:")):
            continue
        is_manual = bool(validation.get("manual_directional_plan"))
        is_momentum = str(validation.get("spec_style") or "MOMENTUM").upper() != "SWING"
        if is_momentum and not is_manual:
            event_check = validation.get("event_check") or {}
            event_status = str(event_check.get("status") or "").upper()
            event_contract = str(validation.get("event_safety_contract") or "")
            agent_status = str(validation.get("agent_pipeline_status") or "").lower()
            lane = str(validation.get("spec_lane") or "").upper()
            allowed_event_status = (
                {"MATERIAL_EVENT_PRESENT"} if lane == intraday_setup.EVENT_SPEC
                else {"NO_MATERIAL_EVENT_RISK", "PASS"}
            )
            has_current_event_contract = (
                event_contract == "momentum_event_v1"
                and bool(validation.get("require_explicit_event_check"))
                and event_status in allowed_event_status
                and bool(validation.get("require_agent_review_for_entry_ready"))
                and agent_status == "applied"
            )
            if not has_current_event_contract:
                conditions["recalculation_required"] = True
                conditions["recalculation_contract"] = "momentum_event_v1"
                conditions["legacy_momentum_event_safety"] = {
                    "checked_at": at,
                    "event_status": event_status or "MISSING",
                    "agent_pipeline_status": agent_status or "MISSING",
                }
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions,
                    status=READY_FOR_RECALCULATION,
                    reason="Momentum watch lacks the current event/agent activation contract",
                    checked_at=at,
                )
                changed += 1
                continue
        if (validation.get("manual_directional_plan")
                or int(validation.get("data_integrity_version") or 0) >= 26):
            continue
        conditions["recalculation_required"] = True
        db.update_armed_watch_conditions(
            conn, int(row["id"]), conditions=conditions,
            status=READY_FOR_RECALCULATION,
            reason="watch predates the current activation-safety contract",
            checked_at=at,
        )
        changed += 1
    return changed


def _quote_is_current_session(quote: Any, now_et: datetime) -> bool:
    market_as_of = str(_read(quote, "market_as_of", "") or "")
    return market_as_of[:10] == now_et.date().isoformat()


def _support_holds(frame: Any, preferred: float, tolerance_pct: float) -> bool:
    if frame is None or getattr(frame, "empty", True):
        return False
    try:
        last = frame.iloc[-1]
        low = float(last["low"])
        close = float(last["close"])
        open_price = float(last["open"])
    except (KeyError, TypeError, ValueError):
        return False
    floor = preferred * (1.0 - tolerance_pct / 100.0)
    ceiling = preferred * (1.0 + tolerance_pct / 100.0)
    return low <= ceiling and close >= floor and close >= open_price


def _conditions(row: Any) -> dict[str, Any]:
    try:
        return json.loads(row["conditions_json"] or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def _is_manual_spec_watch(conditions: dict[str, Any]) -> bool:
    validation = conditions.get("validation") or {}
    return bool(
        validation.get("manual_directional_plan")
        or validation.get("spec_origin") == "MANUAL_SPEC"
        or conditions.get("origin") == "MANUAL_SPEC"
    )


def _watch_origin_label(conditions: dict[str, Any]) -> str:
    validation = conditions.get("validation") or {}
    origin = str(validation.get("spec_origin") or conditions.get("origin") or "AUTO_SPEC").upper()
    if origin == "MANUAL_SWING":
        return "MANUAL SWING"
    if origin == "AUTO_SWING":
        return "AUTO SWING"
    return "MANUAL SPEC" if _is_manual_spec_watch(conditions) else "AUTO SPEC"


def _is_swing_watch(row: Any) -> bool:
    validation = (_conditions(row).get("validation") or {})
    return str(validation.get("spec_style") or "").upper() == "SWING"


def _is_mexc_offsession_watch(row: Any) -> bool:
    conditions = _conditions(row)
    validation = conditions.get("validation") or {}
    return bool(
        mexc_stock_futures.is_mexc_stock_future(str(_read(row, "ticker", "")))
        and str(_read(row, "mode", "")).lower() == "speculative"
        and validation.get("mexc_offsession_enabled")
    )


def _watch_direction(conditions: dict[str, Any]) -> str:
    trade = conditions.get("trade") or {}
    technical = conditions.get("technical_setup_v2") or {}
    direction = str(
        trade.get("direction")
        or technical.get("direction")
        or "long"
    ).lower()
    return direction if direction in {"long", "short"} else "long"


def _agent_activation_block(validation: dict[str, Any]) -> str | None:
    """Keep research/watch high-recall while requiring reviewed capital state."""
    if str(validation.get("execution_venue") or "").lower() == "mexc":
        if not validation.get("external_underlying_levels_verified") or validation.get("execution_scale"):
            return "MEXC watch requires fresh unscaled external-underlying levels"
    if str(validation.get("spec_style") or "").upper() == "SWING":
        context = validation.get("swing_context") or {}
        if int(context.get("version") or 0) < 2:
            return "Swing context packet is missing or stale-versioned"
        if str(context.get("gate_status") or "").upper() != "PASS":
            return f"Swing context gate is {context.get('gate_status') or 'UNAVAILABLE'}"
        signal_type = str(context.get("signal_type") or "").upper()
        if signal_type not in {"CATALYST_SWING", "TECHNICAL_SWING"}:
            return "Swing signal type is unresolved"
        if (signal_type == "TECHNICAL_SWING"
                and str(context.get("event_gate") or "").upper()
                != "NO_MATERIAL_EVENT_RISK"):
            return "Technical Swing lacks explicit no-material-event confirmation"
    is_auto_momentum = (
        str(validation.get("spec_style") or "MOMENTUM").upper() != "SWING"
        and not validation.get("manual_directional_plan")
    )
    if is_auto_momentum and str(validation.get("event_safety_contract") or "") != "momentum_event_v1":
        return "Momentum watch lacks the current event-safety contract"
    if validation.get("require_explicit_event_check"):
        event_check = validation.get("event_check") or {}
        event_status = str(event_check.get("status") or "").upper()
        lane = str(validation.get("spec_lane") or "").upper()
        allowed = (
            {"MATERIAL_EVENT_PRESENT"} if lane == intraday_setup.EVENT_SPEC else
            {"NO_MATERIAL_EVENT_RISK", "PASS"}
        )
        if event_status not in allowed:
            return f"fresh event check is {event_status or 'UNAVAILABLE'}"
    if not validation.get("require_agent_review_for_entry_ready"):
        return None
    status = str(validation.get("agent_pipeline_status") or "").lower()
    if status != "applied":
        return f"agent review is not current/complete ({status or 'missing'})"
    if validation.get("human_review_required"):
        return "final reviewer requires additional human research"
    if str(validation.get("chase_risk") or "").lower() == "high":
        return "agent review still marks chase risk HIGH"
    lane = str(validation.get("spec_lane") or "").upper()
    catalyst = str(validation.get("catalyst_quality") or "").lower()
    if lane == intraday_setup.EVENT_SPEC and catalyst in {"", "weak", "unknown"}:
        return "event catalyst is not sufficiently validated"
    verdict = str(validation.get("agent_verdict") or "").lower()
    if verdict in {"reject", "veto", "neutral"}:
        return f"agent verdict remains {verdict.upper()}"
    return None


def _row_targets(row: Any) -> list[float]:
    try:
        return [float(value) for value in json.loads(row["targets_json"] or "[]")]
    except (TypeError, ValueError, json.JSONDecodeError):
        return []


def _activation_plan(row: Any, price: float, *, cfg: Any | None = None,
                     fresh_trade: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build and validate the exact plan shown at activation time.

    A condition crossing is not sufficient. The entry is the current verified
    price; stop, targets and reward/risk must still form a coherent directional
    trade. A freshly rebuilt technical trade supersedes stale stored levels.
    """
    conditions = _conditions(row)
    validation = conditions.get("validation") or {}
    direction = _watch_direction(conditions)
    source = "stored_structure"
    stop = _number(row["stop_level"])
    targets = _row_targets(row)
    if fresh_trade and fresh_trade.get("valid"):
        fresh_stop = _number(fresh_trade.get("stop"))
        fresh_targets = [
            value for value in (
                _number(fresh_trade.get("tp1")), _number(fresh_trade.get("tp2"))
            ) if value is not None
        ]
        if fresh_stop is not None and fresh_targets:
            stop, targets = fresh_stop, fresh_targets
            source = str(fresh_trade.get("source") or "fresh_intraday_structure")
    if stop is None or not targets:
        return {"valid": False, "reason": "fresh capital plan is incomplete"}
    if direction == "short":
        risk = stop - price
        rewards = [price - target for target in targets]
        geometry_ok = stop > price and all(target < price for target in targets)
    else:
        risk = price - stop
        rewards = [target - price for target in targets]
        geometry_ok = stop < price and all(target > price for target in targets)
    if not geometry_ok or risk <= 0 or any(reward <= 0 for reward in rewards):
        return {
            "valid": False,
            "reason": f"invalid {direction} stop/target geometry at current price",
        }
    progression_ok = all(
        targets[index] < targets[index + 1]
        for index in range(len(targets) - 1)
    ) if direction == "long" else all(
        targets[index] > targets[index + 1]
        for index in range(len(targets) - 1)
    )
    if not progression_ok:
        return {"valid": False, "reason": f"invalid {direction} target progression"}
    rr_tp1 = rewards[0] / risk
    settings = _cfg(cfg) if cfg is not None else {}
    minimum_rr = max(
        float(validation.get("minimum_rr") or 1.2),
        float(settings.get("min_live_rr_to_tp1", 0.0)),
    )
    if rr_tp1 < minimum_rr:
        return {
            "valid": False,
            "reason": f"live reward/risk {rr_tp1:.2f}:1 is below {minimum_rr:.2f}:1",
        }
    stop_pct = risk / price * 100.0
    min_stop_pct = float(
        validation.get("min_activation_stop_pct")
        or settings.get("min_activation_stop_pct", 0.0)
    )
    if stop_pct < min_stop_pct:
        return {
            "valid": False,
            "reason": f"live stop distance {stop_pct:.2f}% is below {min_stop_pct:.2f}% noise floor",
        }
    max_stop_pct = float(
        validation.get("max_activation_stop_pct")
        or settings.get("max_activation_stop_pct", 8.0)
    )
    if stop_pct > max_stop_pct:
        return {
            "valid": False,
            "reason": f"live stop distance {stop_pct:.2f}% exceeds {max_stop_pct:.2f}%",
        }
    return {
        "valid": True,
        "direction": direction,
        "entry": round(price, 6),
        "stop": round(stop, 6),
        "targets": [round(value, 6) for value in targets],
        "rr_tp1": round(rr_tp1, 2),
        "stop_distance_pct": round(stop_pct, 2),
        "source": source,
    }


def _manual_directional_activation(conditions: dict[str, Any], price: float,
                                   session_setup: dict[str, Any] | None) -> str | None:
    """Confirm a manual long/short plan only from current 5/15-minute bars."""
    trade = conditions.get("trade") or {}
    direction = str(trade.get("direction") or "").lower()
    if direction not in {"long", "short"} or not session_setup or not session_setup.get("ready"):
        return None
    lower = _number(trade.get("entry_zone_low"))
    upper = _number(trade.get("entry_zone_high"))
    if lower is None or upper is None or upper < lower or not lower <= price <= upper:
        return None
    last_bar = session_setup.get("last_bar") or {}
    open_price = _number(last_bar.get("open"))
    high = _number(last_bar.get("high"))
    low = _number(last_bar.get("low"))
    close = _number(last_bar.get("close"))
    if None in {open_price, high, low, close}:
        return None
    pullback = conditions.get("pullback") or {}
    kind = str(pullback.get("kind") or "").lower()
    vwap = _number(session_setup.get("vwap"))
    direction_15m = str(session_setup.get("direction_15m") or "").lower()
    direction_1h = str(session_setup.get("direction_1h") or "").lower()
    allowed_1h = ({"up", "flat", "unavailable"} if direction == "long"
                  else {"down", "flat", "unavailable"})
    if direction == "long":
        if direction_15m not in {"up", "flat"} or direction_1h not in allowed_1h:
            return None
        reclaim_level = _number(pullback.get("reclaim_level"))
        if reclaim_level is not None and close < reclaim_level:
            return None
        if pullback.get("require_above_vwap", False) and (vwap is None or close <= vwap):
            return None
        if low <= upper and close >= lower and close >= open_price:
            if kind == "pullback_reclaim":
                return "Fresh pullback held the zone and reclaimed the configured entry level"
            return "Fresh pullback entered the zone and reclaimed support"
        return None
    if direction_15m != "down" or direction_1h not in allowed_1h:
        return None
    breakdown_level = _number(pullback.get("breakdown_level"))
    if kind == "breakdown_retest":
        if breakdown_level is None or high < breakdown_level or close >= breakdown_level:
            return None
    if pullback.get("require_below_vwap", False) and (vwap is None or close >= vwap):
        return None
    if high >= lower and close <= upper and close <= open_price:
        if kind == "breakdown_retest":
            return "Fresh breakdown was retested and rejected below the configured level"
        return "Fresh bounce entered the zone and was rejected"
    return None


def _manual_session_context_needed(conditions: dict[str, Any], price: float, *,
                                   buffer_pct: float) -> bool:
    """Return whether a manual plan is close enough to justify a fresh 5m fetch.

    Manual directional plans cannot activate outside their entry zone.  Checking
    full intraday structure for a plan several percent away from that zone spends
    a scarce live-data credit without changing its decision.  Keep a small buffer
    so a plan approaching the zone still receives a current structure check.
    """
    validation = conditions.get("validation") or {}
    trade = conditions.get("trade") or {}
    if not validation.get("manual_directional_plan"):
        return True
    lower = _number(trade.get("entry_zone_low"))
    upper = _number(trade.get("entry_zone_high"))
    if lower is None or upper is None or upper < lower:
        return True
    buffer = max(float(buffer_pct), 0.0) / 100.0
    return lower * (1.0 - buffer) <= price <= upper * (1.0 + buffer)


def _opening_range_setup_from_frame(frame: Any, now_et: datetime, *,
                                    minutes: int, max_age_minutes: int) -> dict[str, Any] | None:
    """Build one current-session OR/VWAP snapshot from 5-minute OHLCV bars.

    This is deliberately separate from the generic armed-watch conditions:
    post-earnings continuations must not activate just because a stale daily
    quote crossed a static level.  A source failure returns ``None`` and the
    watch remains armed instead of guessing an entry.
    """
    if frame is None or getattr(frame, "empty", True):
        return None
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(frame.columns):
        return None
    data = frame.copy()
    index = pd.DatetimeIndex(data.index)
    if index.tz is None:
        index = index.tz_localize(NY_TZ, ambiguous="NaT", nonexistent="shift_forward")
    else:
        index = index.tz_convert(NY_TZ)
    data.index = index
    data = data[~data.index.isna()].sort_index()
    current = data[(data.index.date == now_et.date())
                   & (data.index.time >= datetime.strptime("09:30", "%H:%M").time())
                   & (data.index.time < datetime.strptime("16:00", "%H:%M").time())]
    bars_needed = max(int(minutes / 5), 1)
    if len(current) < bars_needed:
        return {"ready": False, "reason": "opening range is not complete"}
    last_at = current.index[-1]
    age_minutes = (now_et - last_at).total_seconds() / 60.0
    if age_minutes < -1 or age_minutes > max(int(max_age_minutes), 1):
        return {"ready": False, "reason": "intraday bars are stale"}
    opening = current.iloc[:bars_needed]
    opening_high = float(opening["High"].max())
    opening_low = float(opening["Low"].min())
    price = float(current.iloc[-1]["Close"])
    volume = pd.to_numeric(current["Volume"], errors="coerce")
    if volume.isna().any() or bool((volume < 0).any()):
        return {"ready": False, "reason": "intraday volume is unavailable"}
    typical = (current["High"] + current["Low"] + current["Close"]) / 3.0
    total_volume = float(volume.sum())
    vwap = float((typical * volume).sum() / total_volume) if total_volume > 0 else None

    # Session-aware RVOL: compare cumulative volume at the same elapsed point
    # with several preceding regular sessions.
    prior_dates = sorted({stamp.date() for stamp in data.index if stamp.date() < now_et.date()})
    relative_volume = None
    comparable: list[float] = []
    current_end = current.index[-1].time()
    for prior_day in prior_dates[-10:]:
        previous = data[
            (data.index.date == prior_day)
            & (data.index.time >= datetime.strptime("09:30", "%H:%M").time())
            & (data.index.time <= current_end)
        ]
        previous_volume = pd.to_numeric(previous["Volume"], errors="coerce")
        if (previous_volume.empty or previous_volume.isna().any()
                or bool((previous_volume < 0).any())):
            continue
        total = float(previous_volume.sum())
        if total > 0:
            comparable.append(total)
    minimum_sessions = 3
    if len(comparable) >= minimum_sessions:
        expected = sum(comparable) / len(comparable)
        relative_volume = total_volume / expected if expected > 0 else None
    last_three = current.tail(3)
    last_twelve = current.tail(12)

    def direction(window: pd.DataFrame, minimum: int) -> str:
        if len(window) < minimum:
            return "UNAVAILABLE"
        first_open = float(window.iloc[0]["Open"])
        last_close = float(window.iloc[-1]["Close"])
        if last_close > first_open:
            return "up"
        if last_close < first_open:
            return "down"
        return "flat"

    return {
        "ready": True,
        "price": price,
        "vwap": vwap,
        "above_vwap": bool(vwap is not None and price > vwap),
        "relative_volume": relative_volume,
        "relative_volume_status": (
            "AVAILABLE" if relative_volume is not None else "UNAVAILABLE"
        ),
        "relative_volume_reason": (
            None if relative_volume is not None
            else f"only {len(comparable)} comparable sessions; {minimum_sessions} required"
        ),
        "relative_volume_inputs": {
            "current_cumulative_volume": total_volume,
            "comparison_cumulative_volumes": comparable,
            "comparison_session_count": len(comparable),
            "minimum_comparison_sessions": minimum_sessions,
            "same_time_of_session": str(current_end),
        },
        "opening_high": opening_high,
        "opening_low": opening_low,
        "last_three_closes": [float(value) for value in last_three["Close"].tolist()],
        "direction_15m": direction(last_three, 3),
        "direction_1h": direction(last_twelve, 12),
        "last_bar": {
            "open": float(current.iloc[-1]["Open"]),
            "high": float(current.iloc[-1]["High"]),
            "low": float(current.iloc[-1]["Low"]),
            "close": float(current.iloc[-1]["Close"]),
        },
        "as_of": last_at.isoformat(),
    }


def _opening_range_setup(cfg, ticker: str, now_et: datetime, settings: dict[str, Any]) -> dict[str, Any] | None:
    from services.intraday_data import fetch_twelve_data_frame

    frame = fetch_twelve_data_frame(
        cfg, ticker, interval="5min",
        outputsize=max(int(settings.get("opening_range_outputsize", 500)), 100),
    )
    return _opening_range_setup_from_frame(
        frame, now_et,
        minutes=int(settings.get("minutes", 15)),
        max_age_minutes=int(settings.get("max_data_age_minutes", 12)),
    )


def _activation_decision(row: Any, quote: Any, live: dict[str, Any], frame: Any,
                         session_setup: dict[str, Any] | None = None,
                         execution_quality: dict[str, Any] | None = None,
                         cfg: Any | None = None) -> dict[str, Any] | None:
    conditions = _conditions(row)
    opening_range = conditions.get("opening_range") or {}
    validation = conditions.get("validation") or {}
    if (str(row["mode"]).lower() == "speculative"
            and int(validation.get("data_integrity_version") or 0) < 26
            and not validation.get("manual_directional_plan")):
        return None
    requires_session = (bool(opening_range) or bool(validation.get("require_session_rvol"))
                        or bool(validation.get("require_session_context")))
    if requires_session and not (session_setup and session_setup.get("ready")):
        return None
    price = (_number((session_setup or {}).get("price"))
             or _number(live.get("live_price"))
             or _number(_read(quote, "price")))
    # A current Twelve Data 5-minute series is authoritative for a session
    # setup. A stale Finnhub snapshot must not veto it merely by disagreeing
    # with a newer regular-session print.
    if price is None or (live.get("conflict") is not None and not requires_session):
        return None
    freshness = str(live.get("freshness") or "STALE").upper()
    now_et = datetime.now(NY_TZ)
    fresh = bool(session_setup and session_setup.get("ready")) or (
        freshness == "FRESH" or _quote_is_current_session(quote, now_et)
    )
    if not fresh:
        return None
    if execution_quality is not None and not execution_quality.get("activation_allowed", False):
        return None
    technical_setup = conditions.get("technical_setup_v2") or {}
    if technical_setup and cfg is not None:
        analysis_ticker = str(
            validation.get("analysis_ticker") or row["ticker"]
        ).upper()
        sector = cfg.sector_of(analysis_ticker)
        sector_etf = sector_context.sector_etf_for(sector)
        tickers = [analysis_ticker, "SPY"] + ([sector_etf] if sector_etf else [])
        frames = intraday_data.shared_5m_frames(cfg, tickers)
        # The stored direction cannot be trusted merely because its 5-minute
        # trigger still looks plausible.  Fresh 1H/15m context makes a
        # meaningful reversal invalidate and rescore the watch bilaterally.
        trend_context = intraday_timeframes.analyze_intraday(
            analysis_ticker, cfg=cfg, now=now_et,
        )
        activation = intraday_setup.evaluate_activation(
            technical_setup, frames.get(analysis_ticker),
            market_frame=frames.get("SPY"),
            sector_frame=frames.get(sector_etf) if sector_etf else None,
            trend_context=trend_context,
            cfg=cfg.speculative_v2_cfg,
        )
        if activation.get("data_quality_degraded"):
            return {
                "data_degraded": True,
                "reason": str(activation.get("reason") or "intraday feed disagreement"),
                "volume_disagreement": activation.get("volume_disagreement"),
            }
        if activation.get("recalculation_required"):
            return {
                "recalculate": True,
                "reason": str(activation.get("recalculation_reason") or
                              "stored technical structure no longer exists"),
                "activation": activation,
            }
        if not activation["activated"]:
            return None
        # A stale technical thesis must be revalidated even when an agent
        # review would later prevent execution.  Otherwise a rules-only watch
        # can remain directional indefinitely without ever seeing a structure
        # flip.
        if _agent_activation_block(validation):
            return None
        plan = _activation_plan(
            row, price, cfg=cfg,
            fresh_trade=(activation.get("fresh_bundle") or {}).get("trade"),
        )
        return ({"reason": activation["reason"], "plan": plan}
                if plan.get("valid") else None)

    if _agent_activation_block(validation):
        return None

    if (str(row["mode"]).lower() == "speculative"
            and validation.get("require_session_rvol")
            and not validation.get("manual_directional_plan")):
        rvol = _number((session_setup or {}).get("relative_volume"))
        min_rvol = float(
            (_cfg(cfg).get("min_entry_ready_rvol_tod", 0.5) if cfg is not None else 0.5)
        )
        if rvol is not None and rvol < min_rvol:
            return None

    relative_volume = (
        _number((session_setup or {}).get("relative_volume"))
        if requires_session else None
    )
    if validation.get("require_volume_expansion_at_activation"):
        rvol_status = str(
            (session_setup or {}).get("relative_volume_status") or "UNAVAILABLE"
        ).upper()
        minimum_rvol = float(
            ((conditions.get("breakout") or {}).get("min_volume_ratio"))
            or ((validation.get("entry_confirmation_policy") or {}).get(
                "min_activation_rvol"
            ))
            or 1.0
        )
        if (rvol_status != "AVAILABLE" or relative_volume is None
                or relative_volume < minimum_rvol):
            return None
    if opening_range:
        if opening_range.get("require_above_vwap", False) and not session_setup.get("above_vwap"):
            return None
        opening_high = _number(session_setup.get("opening_high"))
        if opening_high is None or price <= opening_high:
            return None
        max_extension = float(opening_range.get("max_extension_from_or_pct", 2.0))
        if (price / opening_high - 1.0) * 100.0 > max_extension:
            return None

    if validation.get("manual_directional_plan"):
        reason = _manual_directional_activation(conditions, price, session_setup)
        if not reason:
            return None
        plan = _activation_plan(row, price, cfg=cfg)
        return {"reason": reason, "plan": plan} if plan.get("valid") else None

    pullback = conditions.get("pullback") or {}
    preferred = _number(pullback.get("price"))
    if preferred is not None and price <= preferred:
        tolerance = float(pullback.get("support_tolerance_pct", 1.0))
        fresh_structure = True
        if validation.get("require_fresh_structure"):
            fresh_structure = (
                (session_setup or {}).get("direction_15m") in {"up", "flat"}
                and (session_setup or {}).get("direction_1h") in {"up", "flat"}
            )
        stop = _number(row["stop_level"])
        invalidated = stop is not None and price <= stop
        if (not invalidated and fresh_structure
                and _support_holds(frame, preferred, tolerance)):
            plan = _activation_plan(row, price, cfg=cfg)
            if plan.get("valid"):
                return {"reason": "Pullback reached preferred entry and support held",
                        "plan": plan}

    breakout = conditions.get("breakout") or {}
    confirmation = _number(breakout.get("price"))
    volume_ratio = (
        _number((session_setup or {}).get("relative_volume"))
        if requires_session else _number(_read(quote, "volume_ratio"))
    )
    min_volume = float(breakout.get("min_volume_ratio", 1.25))
    if confirmation is not None and price > confirmation:
        if requires_session:
            if validation.get("require_fresh_structure"):
                if ((session_setup or {}).get("direction_15m") != "up"
                        or (session_setup or {}).get("direction_1h") not in {"up", "flat"}):
                    return None
            if validation.get("require_15m_breakout_hold"):
                closes = [
                    _number(value)
                    for value in ((session_setup or {}).get("last_three_closes") or [])
                ]
                if len(closes) < 3 or any(
                    value is None or value <= confirmation for value in closes
                ):
                    return None
            max_extension = float(
                validation.get("max_breakout_extension_pct", 4.0)
            )
            if (price / confirmation - 1.0) * 100.0 > max_extension:
                return None
            if opening_range:
                reason = "Opening-range breakout confirmed with fresh price/VWAP structure"
            else:
                reason = "Breakout confirmed with fresh 15m/1H price structure"
            plan = _activation_plan(row, price, cfg=cfg)
            if plan.get("valid"):
                return {"reason": reason, "plan": plan}
            return None
        if not requires_session:
            plan = _activation_plan(row, price, cfg=cfg)
            if plan.get("valid"):
                return {"reason": "Breakout confirmed with fresh price structure",
                        "plan": plan}
    return None


def _activation(row: Any, quote: Any, live: dict[str, Any], frame: Any,
                session_setup: dict[str, Any] | None = None,
                execution_quality: dict[str, Any] | None = None,
                cfg: Any | None = None) -> str | None:
    """Backward-compatible reason-only facade used by existing diagnostics."""
    decision = _activation_decision(
        row, quote, live, frame, session_setup=session_setup,
        execution_quality=execution_quality, cfg=cfg,
    )
    return str(decision["reason"]) if decision else None


def render_activation(row: Any, price: float | None, reason: str, *,
                      execution_quality: dict[str, Any] | None = None,
                      plan: dict[str, Any] | None = None) -> str:
    plan = plan or {}
    price = _number(plan.get("entry")) or price
    price_text = f"{price:.2f}" if price is not None else "unavailable"
    preferred = _number(row["preferred_entry"])
    confirmation = _number(row["confirmation_entry"])
    stop = _number(plan.get("stop")) or _number(row["stop_level"])
    targets = list(plan.get("targets") or _row_targets(row))
    conditions = _conditions(row)
    trade = conditions.get("trade") or {}
    direction = _watch_direction(conditions)
    is_mexc = mexc_stock_futures.is_mexc_stock_future(str(row["ticker"]))
    origin_label = "MEXC SPEC" if is_mexc else _watch_origin_label(conditions)
    zone_low = _number(trade.get("entry_zone_low"))
    zone_high = _number(trade.get("entry_zone_high"))
    levels = []
    if zone_low is not None and zone_high is not None:
        levels.append(f"Entry zone: {zone_low:.2f}-{zone_high:.2f}")
    if preferred is not None:
        levels.append(f"Preferred pullback: {preferred:.2f}")
    if confirmation is not None:
        levels.append(f"Breakout level: {confirmation:.2f}")
    if stop is not None:
        levels.append(f"Invalidation stop: {stop:.2f}")
    if targets:
        levels.append("Targets: " + ", ".join(f"{value:.2f}" for value in targets))
    if plan.get("rr_tp1") is not None:
        levels.append(f"Live R:R to TP1: {float(plan['rr_tp1']):.2f}:1")
    if plan.get("source"):
        levels.append(f"Plan source: {str(plan['source']).replace('_', ' ')}")
    level_text = "\n".join(levels) if levels else "Levels: set during manual review"
    action = f"Manual {direction.upper()} entry decision"
    short_note = (
        "\nBroker short availability: CONFIRM BEFORE ENTRY"
        if direction == "short" and trade.get("requires_broker_short_confirmation") else ""
    )
    external_underlying_note = ""
    if (execution_quality or {}).get("price_source") == "external_underlying":
        analysis_ticker = str(
            (conditions.get("validation") or {}).get("analysis_ticker")
            or str(row["ticker"]).replace("MEXC:", "").replace("STOCK_USDT", "")
        ).upper()
        external_underlying_note = (
            f"\nPrice source: external underlying ({analysis_ticker})"
            "\nMEXC preflight: confirm the displayed contract price before ordering"
        )
    return (
        f"🔥 {origin_label} ENTRY READY\n\n"
        f"Ticker: {row['ticker']}\n"
        f"Mode: {origin_label.replace(' ', '_')}\n"
        f"Direction: {direction.upper()}\n"
        f"Condition: {reason}\n"
        f"Price: {price_text}\n"
        f"Setup: {row['setup_type']}\n\n"
        f"{level_text}\n\n"
        "Entry plan: READY FOR MANUAL DECISION\n"
        f"Action: {action}{short_note}{external_underlying_note}\n"
        "Automatic trade: NO"
    )


def _mexc_offsession_trade(setup: dict[str, Any], cfg: Any, *, direction: str) -> dict[str, Any]:
    """Construct a fresh directional structural plan from confirmed MEXC bars."""
    return mexc_stock_futures.build_offsession_trade_plan(cfg, setup, direction=direction)


def render_mexc_offsession_activation(row: Any, setup: dict[str, Any],
                                      quality: dict[str, Any], reason: str,
                                      *, plan: dict[str, Any] | None = None) -> str:
    """Render the distinct, contract-native MEXC off-session review alert."""
    conditions = _conditions(row)
    direction = _watch_direction(conditions)
    origin = _watch_origin_label(conditions)
    plan = plan or {}
    price = (_number(plan.get("entry")) or _number(setup.get("price"))
             or _number(quality.get("last")))
    trigger = _number(setup.get("trigger_level")) or _number(
        setup.get("breakout_level") if direction == "long" else setup.get("breakdown_level")
    )
    structural_level = _number(
        setup.get("support_level") if direction == "long" else setup.get("resistance_level")
    )
    stop = _number(plan.get("stop")) or _number(row["stop_level"])
    targets = list(plan.get("targets") or _row_targets(row))
    lines = [
        "🔥 MEXC SPEC ENTRY READY",
        "",
        f"Ticker: {row['ticker']}",
        "Mode: MEXC_OFFSESSION_SPEC",
        f"Origin: {origin}",
        f"Direction: {direction.upper()}",
        f"Condition: {reason}",
        f"MEXC price: {price:.2f}" if price is not None else "MEXC price: unavailable",
        f"Setup: {row['setup_type']}",
        "",
    ]
    if trigger is not None:
        trigger_label = "breakout" if direction == "long" else "breakdown"
        lines.append(f"Fresh 15m {trigger_label} level: {trigger:.2f}")
    closes = [value for value in (setup.get("confirmation_closes") or []) if _number(value) is not None]
    if closes:
        lines.append("Two closed MEXC 15m closes: " + ", ".join(f"{float(value):.2f}" for value in closes))
    if structural_level is not None:
        level_label = "support" if direction == "long" else "resistance"
        lines.append(f"Fresh 15m {level_label}: {structural_level:.2f}")
    support_1h = _number(setup.get("support_1h"))
    resistance_1h = _number(setup.get("resistance_1h"))
    if support_1h is not None and resistance_1h is not None:
        lines.append(f"Fresh 1h range: {support_1h:.2f}-{resistance_1h:.2f}")
    lines.append(f"Fresh 1h trend: {str(setup.get('trend_1h') or 'unavailable').upper()}")
    if stop is not None:
        lines.append(f"Invalidation stop: {stop:.2f}")
    if targets:
        lines.append("Targets: " + ", ".join(f"{value:.2f}" for value in targets))
    if plan.get("rr_tp1") is not None:
        lines.append(f"Live R:R to TP1: {float(plan['rr_tp1']):.2f}:1")
    if plan.get("source"):
        lines.append(f"Plan source: {str(plan['source']).replace('_', ' ')}")
    lines.extend([
        "",
        "MEXC execution check: PASS",
        f"Bid/ask spread: {float(quality['spread_pct']):.3f}%" if quality.get("spread_pct") is not None else "Bid/ask spread: unavailable",
        (f"Fair-price/last divergence: {float(quality['fair_last_divergence_pct']):.3f}%"
         if quality.get("fair_last_divergence_pct") is not None
         else "Fair-price/last divergence: unavailable"),
        "24h volume/turnover: informational only; not an entry gate",
        "",
        "Entry plan: READY FOR MANUAL DECISION",
        f"Action: Manual {direction.upper()} entry decision on MEXC",
        "Automatic trade: NO",
    ])
    return "\n".join(lines)


def reconcile_event_lifecycle(cfg, conn, *, now: datetime | None = None) -> dict[str, int]:
    """Suspend pre-event watches and require a fresh post-event construction.

    This is a state transition only: it never calls an LLM, sends an order, or
    re-arms pre-event levels once the binary event has passed.
    """
    now = now or datetime.now(NY_TZ)
    now_et = now.astimezone(NY_TZ) if now.tzinfo else now.replace(tzinfo=NY_TZ)
    now_iso = now_et.astimezone(timezone.utc).isoformat(timespec="seconds")
    changed = {EVENT_BLOCKED: 0, READY_FOR_RECALCULATION: 0}
    rows = db.armed_watches(
        conn, status=[WATCHING, EVENT_BLOCKED, LEVELS_STALE, READY_FOR_RECALCULATION, ACTIVE],
        limit=500,
    )
    for row in rows:
        ticker = str(row["ticker"]).upper()
        if ticker.startswith("CRYPTO:"):
            continue
        canonical = (
            mexc_stock_futures.underlying_from_ticker(ticker)
            if mexc_stock_futures.is_mexc_stock_future(ticker) else ticker
        )
        try:
            risk = event_calendar.risk_for_ticker(
                cfg, conn, canonical, str(row["mode"]).lower(), now=now_et
            )
        except Exception:
            log.exception("event lifecycle check failed for %s", ticker)
            continue
        policy = dict(risk.get("event_policy") or {})
        desired = str(policy.get("event_state") or "CLEAR").upper()
        conditions = _conditions(row)
        validation = conditions.get("validation") or {}
        reviewed_event_date = str(validation.get("post_event_event_date") or "")
        reviewed_post_event_plan = bool(
            validation.get("manual_directional_plan")
            and validation.get("post_event_reviewed")
            and reviewed_event_date
            and reviewed_event_date == str(policy.get("event_date") or "")
        )
        conditions["event_context"] = policy
        conditions["levels_status"] = policy.get("levels_status", "CURRENT")
        conditions["event_reference"] = {
            "checked_at": now_iso,
            "calendar_status": risk.get("calendar_status"),
            "calendar_reason": risk.get("reason"),
        }
        if desired == READY_FOR_RECALCULATION and reviewed_post_event_plan:
            # These levels were explicitly rebuilt after this exact event.
            # The activation path still demands fresh regular-session 5/15m
            # structure and VWAP, so this does not revive a pre-event plan.
            conditions["event_context"] = {
                **policy,
                "event_state": "POST_EVENT_AWAITING_REGULAR_CONFIRMATION",
                "event_block": False,
                "event_tradability": "AWAITING_REGULAR_CONFIRMATION",
                "activation_allowed": True,
                "precise_entry_allowed": False,
            }
            conditions["levels_status"] = "POST_EVENT_PENDING_REGULAR_CONFIRMATION"
            if str(row["status"]).upper() != WATCHING:
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions, status=WATCHING,
                    reason="post-event manual plan awaits fresh regular-session confirmation",
                    checked_at=now_iso,
                )
            else:
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions, checked_at=now_iso,
                )
        elif desired == EVENT_BLOCKED:
            if str(row["status"]).upper() != EVENT_BLOCKED:
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions, status=EVENT_BLOCKED,
                    reason="event block active; pre-event levels are reference only",
                    checked_at=now_iso,
                )
                changed[EVENT_BLOCKED] += 1
        elif desired == READY_FOR_RECALCULATION:
            if str(row["status"]).upper() != READY_FOR_RECALCULATION:
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions, status=READY_FOR_RECALCULATION,
                    reason="event completed; rebuild the trade plan from fresh post-event structure",
                    checked_at=now_iso,
                )
                changed[READY_FOR_RECALCULATION] += 1
        elif str(row["status"]).upper() == EVENT_BLOCKED:
            # A corrected/rolled event date cannot revive an old plan.
            db.update_armed_watch_conditions(
                conn, int(row["id"]), conditions=conditions, status=READY_FOR_RECALCULATION,
                reason="event block cleared; fresh levels are still required",
                checked_at=now_iso,
            )
            changed[READY_FOR_RECALCULATION] += 1
    return changed


def _levels_stale(row: Any, price: float | None, now_et: datetime,
                  settings: dict[str, Any]) -> str | None:
    """Reject a monitor whose original market structure has moved away."""
    conditions = _conditions(row)
    if (conditions.get("validation") or {}).get("manual_directional_plan"):
        return None
    freshness = settings.get("level_freshness", {}) or {}
    mode = str(row["mode"]).lower()
    max_age = float((freshness.get("max_age_hours_by_mode", {}) or {}).get(
        mode, {"core": 120, "opportunity": 48, "speculative": 8}.get(mode, 24)
    ))
    try:
        created = datetime.fromisoformat(str(row["created_at"]))
        if created.tzinfo is None:
            created = created.replace(tzinfo=NY_TZ)
        if now_et - created.astimezone(NY_TZ) > timedelta(hours=max_age):
            return f"levels older than {max_age:g}h require recalculation"
    except (TypeError, ValueError):
        return "watch creation timestamp is invalid; recalculate levels"
    if price is None:
        return None
    preferred = _number(row["preferred_entry"])
    confirmation = _number(row["confirmation_entry"])
    max_distance = float(freshness.get("max_distance_from_entry_pct", 5.0))
    if confirmation and price > confirmation * (1.0 + max_distance / 100.0):
        return f"price moved {((price / confirmation) - 1) * 100:.1f}% beyond confirmation"
    if preferred and price < preferred * (1.0 - max_distance / 100.0):
        return f"price moved {((price / preferred) - 1) * 100:.1f}% below preferred level"
    return None


def run_monitor(cfg, conn, provider, *, send: bool = True,
                now: datetime | None = None,
                context_builder: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
    """Check active watches once. Safe to schedule every 5-15 minutes."""
    settings = _cfg(cfg)
    if not settings.get("enabled", True):
        return {"status": "disabled", "checked": 0, "triggered": [], "expired": 0,
                "llm_api_calls": 0, "automatic_trades": 0}
    db.init_db(conn)
    from services import mode_lifecycle
    archived_state = None
    if (mode_lifecycle.is_archived(cfg, "momentum")
            and mode_lifecycle.is_archived(cfg, "swing")):
        archived_state = db.archive_speculative_runtime_state(conn)
    revalidated = revalidate_activation_contract(conn)
    backfilled = backfill_pending_signals(cfg, conn)
    superseded = db.cancel_inactive_source_armed_watches(conn)
    now = now or datetime.now(NY_TZ)
    now_et = now.astimezone(NY_TZ) if now.tzinfo else now.replace(tzinfo=NY_TZ)
    now_iso = now_et.astimezone(timezone.utc).isoformat(timespec="seconds")
    expired = db.expire_armed_watches(
        conn, now_iso, exclude_ticker_prefix="CRYPTO:"
    )
    lifecycle = reconcile_event_lifecycle(cfg, conn, now=now_et)
    if live_quote.market_session(now_et) != "REGULAR":
        return {"status": "outside_market", "checked": 0, "triggered": [],
                "expired": expired, "backfilled": backfilled, "superseded": superseded,
                "revalidated": revalidated,
                "archived_modes_cleanup": archived_state,
                "event_lifecycle": lifecycle,
                "llm_api_calls": 0, "automatic_trades": 0}

    context_builder = context_builder or live_quote.build_live_quote_context
    limit = max(int(settings.get("max_watches_per_cycle", 50)), 1)
    watches = [
        row for row in db.armed_watches(
            conn, status=WATCHING, limit=limit + 100
        )
        if (not str(row["ticker"]).upper().startswith("CRYPTO:")
            and not (str(row["mode"]).lower() == "speculative"
                     and mode_lifecycle.is_archived(cfg, "momentum"))
            and not _is_swing_watch(row))
    ][:limit]
    triggered: list[dict[str, Any]] = []
    unavailable: list[str] = []
    restricted: list[dict[str, Any]] = []
    for row in watches:
        ticker = str(row["ticker"]).upper()
        try:
            conditions = _conditions(row)
            policy_allowed, policy_reason = global_market_risk.armed_watch_activation_allowed(
                conn, str(row["mode"]), str(row["setup_type"])
            )
            if not policy_allowed:
                db.update_armed_watch_check(
                    conn, int(row["id"]), last_price=None, checked_at=now_iso
                )
                restricted.append({
                    "watch_id": int(row["id"]), "ticker": ticker,
                    "reason": policy_reason,
                })
                continue
            validation = conditions.get("validation") or {}
            if (mexc_stock_futures.is_mexc_stock_future(ticker)
                    and _agent_activation_block(validation)
                    == "MEXC watch requires fresh unscaled external-underlying levels"):
                conditions["recalculation_required"] = True
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions,
                    status=READY_FOR_RECALCULATION,
                    reason="MEXC watch requires fresh unscaled external-underlying levels",
                    checked_at=now_iso,
                )
                continue
            if str(validation.get("watch_stage") or "").upper() == "WARM":
                # WARM watches are discovery observations, not live plans.
                # A future reviewed scan must replace their contract before
                # any price/structure activation work is attempted.
                db.update_armed_watch_check(
                    conn, int(row["id"]), last_price=None, checked_at=now_iso
                )
                continue
            if (str(row["mode"]).lower() == "speculative"
                    and int(validation.get("data_integrity_version") or 0) < 26
                    and not validation.get("manual_directional_plan")):
                conditions["recalculation_required"] = True
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions,
                    status=READY_FOR_RECALCULATION,
                    reason="watch predates the current activation-safety contract",
                    checked_at=now_iso,
                )
                continue
            if str(row["mode"]).lower() == "opportunity":
                safety = validation.get("opportunity_capital_safety") or {}
                if (not safety.get("can_allocate_capital")
                        or float(validation.get("planned_position_usd") or 0.0) <= 0):
                    conditions["recalculation_required"] = True
                    db.update_armed_watch_conditions(
                        conn, int(row["id"]), conditions=conditions,
                        status=READY_FOR_RECALCULATION,
                        reason="Opportunity capital evidence must be revalidated",
                        checked_at=now_iso,
                    )
                    continue
            analysis_ticker = str(
                validation.get("analysis_ticker")
                or (mexc_stock_futures.underlying_from_ticker(ticker)
                    if mexc_stock_futures.is_mexc_stock_future(ticker) else ticker)
            ).upper()
            quote = provider.get_quote(analysis_ticker, use_cache=False)
            if not _read(quote, "ok", False) or _number(_read(quote, "price")) is None:
                unavailable.append(ticker)
                db.update_armed_watch_check(
                    conn, int(row["id"]), last_price=None, checked_at=now_iso
                )
                continue
            try:
                live = context_builder(
                    cfg, analysis_ticker, _read(quote, "price"), now=now_et,
                    cache_dir=getattr(provider, "cache_dir", None),
                )
            except TypeError:
                live = context_builder(cfg, analysis_ticker, _read(quote, "price"), now=now_et)
            quote_price = (_number(live.get("live_price"))
                           or _number(_read(quote, "price")))
            if (quote_price is not None
                    and not _manual_session_context_needed(
                        conditions, quote_price,
                        buffer_pct=float(settings.get(
                            "manual_session_context_buffer_pct", 1.5
                        )),
            )):
                # A plan outside its actionable neighbourhood cannot trigger.
                # Preserve its latest observed price without consuming a 5m
                # Twelve Data request needed by nearby plans.
                db.update_armed_watch_check(
                    conn, int(row["id"]), last_price=quote_price, checked_at=now_iso
                )
                continue
            frame = provider.get_ohlc_history(analysis_ticker, use_cache=True)
            opening_range = conditions.get("opening_range") or {}
            session_setup = None
            if (opening_range or validation.get("require_session_rvol")
                    or validation.get("require_session_context")):
                session_settings = {
                    **settings,
                    **opening_range,
                    "minutes": int(opening_range.get("minutes", 15)),
                    "max_data_age_minutes": int(
                        opening_range.get("max_data_age_minutes", 12)
                    ),
                }
                session_setup = _opening_range_setup(
                    cfg, analysis_ticker, now_et, session_settings
                )
            execution_quality = None
            if mexc_stock_futures.is_mexc_stock_future(ticker):
                contract = mexc_stock_futures.active_contract_for_ticker(conn, ticker) or {}
                if not contract:
                    execution_quality = {
                        "status": "UNAVAILABLE", "activation_allowed": False,
                        "reasons": ["MEXC contract is no longer active"],
                    }
                else:
                    execution_quality = mexc_stock_futures.fetch_execution_quality(
                        cfg, ticker, live.get("live_price"),
                        position_usd=float(validation.get("planned_position_usd") or 0.0),
                        contract_size=(
                            contract.get("contract_size")
                            or validation.get("contract_size")
                        ),
                        now=now_et,
                    )
            price = (_number((session_setup or {}).get("price"))
                     or _number(live.get("live_price"))
                     or _number(_read(quote, "price")))
            if str(row["mode"]).lower() == "speculative":
                structure = live_structure_status(row, price, cfg=cfg)
                if not structure.get("valid"):
                    conditions.setdefault("lifecycle", {}).update({
                        "last_structure_check": {
                            **structure, "checked_at": now_iso,
                            "source": "regular_session_live_price",
                        },
                    })
                    status = str(structure.get("status") or READY_FOR_RECALCULATION)
                    reason = str(structure.get("reason") or "stored levels require recalculation")
                    db.update_armed_watch_conditions(
                        conn, int(row["id"]), conditions=conditions,
                        status=status, reason=reason, checked_at=now_iso,
                    )
                    db.update_armed_watch_check(
                        conn, int(row["id"]), last_price=price,
                        checked_at=now_iso, status=status, trigger_reason=reason,
                    )
                    continue
            decision = _activation_decision(
                row, quote, live, frame, session_setup=session_setup,
                execution_quality=execution_quality, cfg=cfg,
            )
            if decision and decision.get("data_degraded"):
                conditions["technical_revalidation"] = {
                    "checked_at": now_iso,
                    "status": "DATA_DEGRADED",
                    "reason": decision["reason"],
                    "volume_disagreement": decision.get("volume_disagreement"),
                }
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions, checked_at=now_iso,
                )
                db.update_armed_watch_check(
                    conn, int(row["id"]), last_price=price, checked_at=now_iso,
                )
                continue
            if decision and decision.get("recalculate"):
                conditions["recalculation_required"] = True
                conditions["technical_revalidation"] = {
                    "checked_at": now_iso,
                    "reason": decision["reason"],
                    "directional_comparison": (
                        (decision.get("activation") or {}).get("directional_comparison")
                    ),
                }
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions,
                    status=READY_FOR_RECALCULATION, reason=decision["reason"],
                    checked_at=now_iso,
                )
                continue
            if not decision:
                stale_reason = _levels_stale(row, price, now_et, settings)
                if stale_reason:
                    conditions["levels_status"] = "STALE"
                    conditions["recalculation_required"] = True
                    db.update_armed_watch_conditions(
                        conn, int(row["id"]), conditions=conditions,
                        status=LEVELS_STALE, reason=stale_reason, checked_at=now_iso,
                    )
                    continue
                db.update_armed_watch_check(
                    conn, int(row["id"]), last_price=price, checked_at=now_iso
                )
                continue
            reason = str(decision["reason"])
            plan = dict(decision["plan"])
            conditions["activation_plan"] = {
                **plan, "validated_at": now_iso,
                "agent_gate": "PASS",
            }
            db.trigger_armed_watch_with_plan(
                conn, int(row["id"]), checked_at=now_iso, reason=reason,
                plan=plan, conditions=conditions,
            )
            text = render_activation(
                row, price, reason, execution_quality=execution_quality, plan=plan,
            )
            origin_label = (
                "MEXC SPEC" if mexc_stock_futures.is_mexc_stock_future(ticker)
                else _watch_origin_label(conditions)
            )
            alert_id, is_new = db.add_portfolio_alert(conn, {
                "created_at": now_iso,
                "category": origin_label.replace(" ", "_") + "_ENTRY_READY",
                "ticker": ticker,
                "sector": None,
                "severity": "HIGH",
                "title": f"{origin_label} ENTRY READY",
                "message": text,
                "action": "Manual entry decision",
                "fingerprint": f"armed_watch:{row['id']}",
                "source_id": int(row["id"]),
            })
            sent = False
            if is_new and send and cfg.is_telegram_ready():
                sent = digest.send_to_telegram(
                    cfg.telegram_token, cfg.allowed_chat_id, text
                )
                if sent:
                    db.mark_portfolio_alert_sent(conn, alert_id)
            triggered.append({
                "watch_id": int(row["id"]), "alert_id": alert_id,
                "ticker": ticker, "reason": reason, "price": plan["entry"],
                "plan": plan, "sent": sent,
            })
        except Exception as exc:
            log.exception("armed watch check failed for %s", ticker)
            unavailable.append(f"{ticker}: {exc}")
    return {
        "status": "ok", "checked": len(watches), "triggered": triggered,
        "expired": expired, "backfilled": backfilled, "superseded": superseded,
        "revalidated": revalidated,
        "archived_modes_cleanup": archived_state,
        "event_lifecycle": lifecycle,
        "unavailable": unavailable,
        "policy_restricted": restricted,
        "llm_api_calls": 0, "automatic_trades": 0,
        "manual_review_required": True,
    }


def run_mexc_offsession_monitor(cfg, conn, *, send: bool = True,
                                 now: datetime | None = None,
                                 http_session=requests) -> dict[str, Any]:
    """Retired: MEXC candles cannot confirm an underlying-equity trade plan.

    This path is intentionally narrow: it neither discovers contracts nor
    changes normal equity analysis.  It recalculates a fresh MEXC breakout
    level and waits for two *closed* 15-minute candles above it.  Public quote
    freshness, spread, and fair-price divergence remain gates; volume,
    turnover, open interest, and book depth are only informational.
    """
    return {
        "status": "external_underlying_required", "checked": 0,
        "triggered": [], "expired": 0, "llm_api_calls": 0,
        "automatic_trades": 0,
    }
    settings = _cfg(cfg)
    mexc_cfg = getattr(cfg, "mexc_stock_futures_cfg", {}) or {}
    offsession_cfg = mexc_cfg.get("offsession_spec", {}) or {}
    if not settings.get("enabled", True) or not offsession_cfg.get("enabled", False):
        return {
            "status": "disabled", "checked": 0, "triggered": [], "expired": 0,
            "llm_api_calls": 0, "automatic_trades": 0,
        }
    db.init_db(conn)
    revalidated = revalidate_activation_contract(conn)
    point = now or datetime.now(NY_TZ)
    now_et = point.astimezone(NY_TZ) if point.tzinfo else point.replace(tzinfo=NY_TZ)
    now_iso = now_et.astimezone(timezone.utc).isoformat(timespec="seconds")
    expired = db.expire_armed_watches(conn, now_iso, ticker_prefix="MEXC:")
    # Do not let this narrow 24/7 monitor mutate the lifecycle of unrelated
    # US-equity watches.  The normal regular-session monitor owns the full
    # event-calendar reconciliation.  MEXC watches still honour the event
    # block captured when their underlying plan was created.
    lifecycle = {"scope": "MEXC_ONLY", "reconciled": False}
    if live_quote.market_session(now_et) == "REGULAR":
        return {
            "status": "regular_session", "checked": 0, "triggered": [],
            "expired": expired, "event_lifecycle": lifecycle,
            "revalidated": revalidated,
            "llm_api_calls": 0, "automatic_trades": 0,
        }
    configured_limit = int(offsession_cfg.get("max_watches_per_cycle", 20))
    # Zero deliberately means "all current MEXC watches". This prevents a
    # monitoring quota from silently starving otherwise valid, independently
    # discovered plans; it remains bounded by the persisted active-watch set.
    limit = None if configured_limit <= 0 else max(configured_limit, 1)
    query_limit = 10_000 if limit is None else limit + 100
    watches = [
        row for row in db.armed_watches(conn, status=WATCHING, limit=query_limit)
        if _is_mexc_offsession_watch(row)
    ]
    if limit is not None:
        watches = watches[:limit]
    triggered: list[dict[str, Any]] = []
    unavailable: list[str] = []
    restricted: list[dict[str, Any]] = []
    waiting: list[dict[str, Any]] = []
    for row in watches:
        ticker = str(row["ticker"]).upper()
        try:
            conditions = _conditions(row)
            direction = _watch_direction(conditions)
            validation = conditions.get("validation") or {}
            if (int(validation.get("data_integrity_version") or 0) < 26
                    and not validation.get("manual_directional_plan")):
                waiting.append({
                    "watch_id": int(row["id"]), "ticker": ticker,
                    "reason": "watch predates the current activation-safety contract",
                })
                conditions["recalculation_required"] = True
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions,
                    status=READY_FOR_RECALCULATION,
                    reason="watch predates the current activation-safety contract",
                    checked_at=now_iso,
                )
                continue
            agent_block = _agent_activation_block(validation)
            if agent_block:
                waiting.append({"watch_id": int(row["id"]), "ticker": ticker,
                                "reason": agent_block})
                db.update_armed_watch_check(
                    conn, int(row["id"]), last_price=None, checked_at=now_iso
                )
                continue
            event_context = (
                conditions.get("event_context")
                or (conditions.get("validation") or {}).get("event_context")
                or {}
            )
            if bool(event_context.get("event_block", False)):
                waiting.append({
                    "watch_id": int(row["id"]), "ticker": ticker,
                    "reason": "event block remains active; MEXC off-session entry is deferred",
                })
                db.update_armed_watch_check(conn, int(row["id"]), last_price=None, checked_at=now_iso)
                continue
            policy_allowed, policy_reason = global_market_risk.armed_watch_activation_allowed(
                conn, str(row["mode"]), str(row["setup_type"])
            )
            if not policy_allowed:
                restricted.append({"watch_id": int(row["id"]), "ticker": ticker,
                                   "reason": policy_reason})
                db.update_armed_watch_check(conn, int(row["id"]), last_price=None, checked_at=now_iso)
                continue
            contract = mexc_stock_futures.active_contract_for_ticker(conn, ticker)
            if not contract:
                unavailable.append(f"{ticker}: MEXC contract is not active in the local universe")
                db.update_armed_watch_check(conn, int(row["id"]), last_price=None, checked_at=now_iso)
                continue
            quality = mexc_stock_futures.fetch_offsession_market_quality(
                cfg, ticker, now=now_et, session=http_session
            )
            if not quality.get("activation_allowed", False):
                quality_reason = quality.get("activation_reasons") or quality.get("reasons") or [
                    quality.get("status", "UNAVAILABLE")
                ]
                unavailable.append(f"{ticker}: " + "; ".join(quality_reason))
                db.update_armed_watch_check(
                    conn, int(row["id"]), last_price=_number(quality.get("last")), checked_at=now_iso
                )
                continue
            setup = mexc_stock_futures.build_offsession_breakout_setup(
                cfg, ticker, now=now_et, direction=direction, session=http_session
            )
            price = _number(setup.get("price")) or _number(quality.get("last"))
            live_price = _number(quality.get("last"))
            trigger_level = _number(setup.get("trigger_level")) or _number(
                setup.get("breakout_level") if direction == "long" else setup.get("breakdown_level")
            )
            quote_lost_trigger = (
                live_price <= trigger_level if direction == "long" else live_price >= trigger_level
            ) if live_price is not None and trigger_level is not None else False
            if setup.get("ready", False) and quote_lost_trigger:
                setup = {
                    **setup,
                    "status": "WAIT",
                    "ready": False,
                    "reasons": [
                        f"live MEXC quote no longer holds through the fresh {direction} trigger"
                    ],
                }
            conditions["mexc_offsession"] = {
                "checked_at": now_iso,
                "market_quality": {
                    key: quality.get(key) for key in (
                        "status", "last", "fair", "bid", "ask", "spread_pct",
                        "fair_last_divergence_pct", "age_seconds", "reasons", "warnings",
                    )
                },
                "setup": {
                    key: setup.get(key) for key in (
                        "status", "breakout_level", "support_level", "confirmation_closes",
                        "confirmation_bars", "trend_1h", "extension_pct", "last_closed_at",
                        "bar_age_minutes", "support_1h", "resistance_1h", "reasons",
                    )
                },
            }
            if not setup.get("ready", False):
                waiting.append({"watch_id": int(row["id"]), "ticker": ticker,
                                "reason": "; ".join(setup.get("reasons") or ["fresh MEXC setup not ready"]),
                                "price": price})
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions, checked_at=now_iso
                )
                db.update_armed_watch_check(conn, int(row["id"]), last_price=price, checked_at=now_iso)
                continue
            fresh_trade = _mexc_offsession_trade(setup, cfg, direction=direction)
            plan = (_activation_plan(row, float(price), cfg=cfg, fresh_trade=fresh_trade)
                    if price is not None else
                    {"valid": False, "reason": "MEXC price unavailable"})
            if not plan.get("valid"):
                blocked_reason = str(
                    plan.get("reason") or "fresh MEXC plan failed validation"
                )
                conditions["activation_plan"] = {
                    "valid": False, "reason": blocked_reason,
                    "validated_at": now_iso,
                }
                waiting.append({"watch_id": int(row["id"]), "ticker": ticker,
                                "reason": blocked_reason, "price": price})
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions, checked_at=now_iso
                )
                continue
            relation = "above" if direction == "long" else "below"
            reason = (
                f"Two closed MEXC 15m candles held {relation} a fresh MEXC "
                f"{direction} trigger"
            )
            conditions["activation_plan"] = {
                **plan, "validated_at": now_iso, "agent_gate": "PASS",
            }
            db.trigger_armed_watch_with_plan(
                conn, int(row["id"]), checked_at=now_iso, reason=reason,
                plan=plan, conditions=conditions,
            )
            text = render_mexc_offsession_activation(
                row, setup, quality, reason, plan=plan
            )
            alert_id, is_new = db.add_portfolio_alert(conn, {
                "created_at": now_iso,
                "category": "MEXC_SPEC_ENTRY_READY",
                "ticker": ticker,
                "sector": None,
                "severity": "HIGH",
                "title": "MEXC SPEC ENTRY READY",
                "message": text,
                "action": "Manual MEXC entry decision",
                "fingerprint": f"mexc_offsession_watch:{row['id']}",
                "source_id": int(row["id"]),
            })
            sent = False
            if is_new and send and cfg.is_telegram_ready():
                sent = digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, text)
                if sent:
                    db.mark_portfolio_alert_sent(conn, alert_id)
            triggered.append({
                "watch_id": int(row["id"]), "alert_id": alert_id, "ticker": ticker,
                "reason": reason, "price": plan["entry"], "plan": plan,
                "sent": sent,
            })
        except Exception as exc:
            log.exception("MEXC off-session armed watch check failed for %s", ticker)
            unavailable.append(f"{ticker}: {exc}")
    return {
        "status": "ok", "checked": len(watches), "triggered": triggered,
        "expired": expired, "event_lifecycle": lifecycle, "unavailable": unavailable,
        "revalidated": revalidated,
        "policy_restricted": restricted, "waiting": waiting,
        "llm_api_calls": 0, "automatic_trades": 0, "manual_review_required": True,
    }


def run_crypto_monitor(cfg, conn, *, send: bool = True,
                       now: datetime | None = None) -> dict[str, Any]:
    """Check configured crypto watches around the clock.

    This path is deliberately separate from ``run_monitor``: US-equity watches
    must remain regular-session only, whereas crypto keeps trading overnight.
    It consumes public market data only and can create a Telegram review alert,
    never a transaction or an LLM call.
    """
    from services import crypto_market

    settings = crypto_market.config(cfg)
    if not settings.get("enabled", False):
        return {"status": "disabled", "checked": 0, "triggered": [], "expired": 0,
                "llm_api_calls": 0, "automatic_trades": 0}
    db.init_db(conn)
    db.cancel_inactive_source_armed_watches(conn)
    now = now or datetime.now(timezone.utc)
    now_utc = now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)
    now_iso = now_utc.isoformat(timespec="seconds")
    expired = db.expire_armed_watches(
        conn, now_iso, ticker_prefix="CRYPTO:"
    )
    watches = [
        row for row in db.armed_watches(conn, status=WATCHING, limit=100)
        if crypto_market.is_crypto_ticker(cfg, str(row["ticker"]))
    ]
    triggered: list[dict[str, Any]] = []
    unavailable: list[str] = []
    restricted: list[dict[str, Any]] = []
    for row in watches:
        ticker = str(row["ticker"]).upper()
        try:
            policy_allowed, policy_reason = global_market_risk.armed_watch_activation_allowed(
                conn, str(row["mode"]), str(row["setup_type"])
            )
            if not policy_allowed:
                db.update_armed_watch_check(
                    conn, int(row["id"]), last_price=None, checked_at=now_iso
                )
                restricted.append({"watch_id": int(row["id"]), "ticker": ticker,
                                   "reason": policy_reason})
                continue
            result = crypto_market.check_watch(cfg, row, now=now_utc)
            if not result.get("ok", False):
                unavailable.append(f"{ticker}: {result.get('error') or 'market data unavailable'}")
                db.update_armed_watch_check(
                    conn, int(row["id"]), last_price=None, checked_at=now_iso
                )
                continue
            price = float(result["price"])
            reason = result.get("reason")
            if not reason:
                db.update_armed_watch_check(
                    conn, int(row["id"]), last_price=price, checked_at=now_iso
                )
                continue
            db.update_armed_watch_check(
                conn, int(row["id"]), last_price=price, checked_at=now_iso,
                status=TRIGGERED, trigger_reason=reason,
            )
            text = crypto_market.render_activation(row, result)
            alert_id, is_new = db.add_portfolio_alert(conn, {
                "created_at": now_iso,
                "category": "CRYPTO_ARMED_WATCH",
                "ticker": ticker,
                "sector": "crypto",
                "severity": "HIGH",
                "title": "CRYPTO ARMED WATCH ACTIVATED",
                "message": text,
                "action": "Manual crypto trade review",
                "fingerprint": f"crypto_armed_watch:{row['id']}",
                "source_id": int(row["id"]),
            })
            sent = False
            if is_new and send and cfg.is_telegram_ready():
                sent = digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, text)
                if sent:
                    db.mark_portfolio_alert_sent(conn, alert_id)
            triggered.append({
                "watch_id": int(row["id"]), "alert_id": alert_id, "ticker": ticker,
                "reason": reason, "price": price, "sent": sent,
            })
        except Exception as exc:
            log.exception("crypto armed watch check failed for %s", ticker)
            unavailable.append(f"{ticker}: {exc}")
    return {
        "status": "ok", "checked": len(watches), "triggered": triggered,
        "expired": expired, "unavailable": unavailable,
        "policy_restricted": restricted, "llm_api_calls": 0,
        "automatic_trades": 0, "manual_review_required": True,
    }
