"""Autonomous multi-day speculative swing research for MEXC equity contracts.

The scanner uses the listed equity for business/news/daily structure and MEXC
only as the execution venue.  It can create durable watches and manual-review
alerts, but never orders or transactions.  Momentum remains owned by
``intraday_setup.py`` and the existing MEXC premarket/opening routines.
"""
from __future__ import annotations

import logging
import math
import time
import hashlib
import json
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from services import (
    agents, armed_watch, company_ir, db, digest, event_calendar, expectation_change, global_market_risk, mexc_spec_routine,
    macro_watch, mexc_stock_futures, news, public_narrative, speculative, speculative_data_quality,
    intraday_timeframes, live_quote,
    speculative_risk, trade_signals, research_watch_alerts,
)
from services.agent_runner import AgentRunner


log = logging.getLogger("speculative_swing")

AUTO_SCAN = "mexc_spec_swing_scan"
PREMARKET_REFRESH = "mexc_spec_swing_premarket"
MONITOR = "mexc_spec_swing_monitor"
SWING_SPEC = "SWING_SPEC"
STYLE = "SWING"
SWING_CONTEXT_VERSION = 4
CATALYST_SWING = "CATALYST_SWING"
TECHNICAL_SWING = "TECHNICAL_SWING"
NO_MATERIAL_EVENT_RISK = "NO_MATERIAL_EVENT_RISK"
CONTEXT_PASS = "PASS"
CONTEXT_RESEARCH_REQUIRED = "RESEARCH_REQUIRED"
CONTEXT_BLOCKED = "BLOCKED"
CONTEXT_POST_EARNINGS_REVIEW = "POST_EARNINGS_REVIEW"

_ET = ZoneInfo("America/New_York")
_NEGATIVE_EVENTS = {
    "bankruptcy", "recall", "dilution", "secondary_offering",
    "clinical_trial_setback", "fundamental_reset", "guidance_cut",
    "fraud", "delisting", "default", "impairment",
}
_MATERIAL_HEADLINE_PHRASES = (
    "price target", "raises target", "raised target", "cuts target", "cut target",
    "rating upgrade", "rating downgrade", "upgraded", "downgraded",
    "wins contract", "won contract", "contract award", "awarded contract",
    "multiyear deal", "multi-year deal", "strategic deal", "purchase order",
    "earnings", "guidance", "acquisition", "merger", "takeover", "tender offer",
    "secondary offering", "public offering", "bankruptcy", "default", "recall",
    "fda approval", "clinical trial", "regulatory approval", "investigation",
)


def _number(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _read(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _settings(cfg: Any) -> dict[str, Any]:
    value = getattr(cfg, "speculative_swing_cfg", None)
    if value is None:
        value = getattr(cfg, "strategy", {}).get("speculative_swing", {})
    return value if isinstance(value, dict) else {}


def _normalise_history(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or getattr(frame, "empty", True):
        return pd.DataFrame()
    data = frame.copy()
    data.columns = [str(column).lower() for column in data.columns]
    required = {"open", "high", "low", "close"}
    if not required.issubset(data.columns):
        return pd.DataFrame()
    if "volume" not in data.columns:
        data["volume"] = 0.0
    data = data[["open", "high", "low", "close", "volume"]].apply(
        pd.to_numeric, errors="coerce"
    ).dropna(subset=["open", "high", "low", "close"])
    return data.sort_index()


def _daily_move_estimate_pct(data: pd.DataFrame, *, atr: float, reference_price: float,
                             lookback: int = 20) -> dict[str, float | None]:
    """Estimate how many trading days a structural target should normally need."""
    if reference_price <= 0 or atr <= 0 or data.empty:
        return {
            "atr_pct": None, "median_true_range_pct": None,
            "median_abs_return_pct": None, "expected_daily_move_pct": None,
        }
    tail = data.tail(max(int(lookback), 5)).copy()
    previous_close = tail["close"].shift(1)
    true_range = pd.concat([
        tail["high"] - tail["low"],
        (tail["high"] - previous_close).abs(),
        (tail["low"] - previous_close).abs(),
    ], axis=1).max(axis=1).dropna()
    tr_pct = (true_range / tail["close"].replace(0, pd.NA) * 100.0).dropna()
    abs_ret_pct = (tail["close"].pct_change().abs() * 100.0).dropna()
    atr_pct = atr / reference_price * 100.0
    median_tr_pct = float(tr_pct.median()) if not tr_pct.empty else None
    median_abs_ret_pct = float(abs_ret_pct.median()) if not abs_ret_pct.empty else None
    candidates = [
        value for value in (atr_pct, median_tr_pct, median_abs_ret_pct)
        if value is not None and math.isfinite(float(value)) and float(value) > 0
    ]
    expected = max(candidates) if candidates else None
    return {
        "atr_pct": round(atr_pct, 4),
        "median_true_range_pct": round(median_tr_pct, 4) if median_tr_pct is not None else None,
        "median_abs_return_pct": (
            round(median_abs_ret_pct, 4) if median_abs_ret_pct is not None else None
        ),
        "expected_daily_move_pct": round(expected, 4) if expected is not None else None,
    }


def _event_state(event: dict[str, Any] | None) -> dict[str, Any]:
    event = event or {}
    event_type = str(event.get("event_type") or "").lower()
    strength = str(event.get("event_strength") or "").lower()
    risk = str(event.get("event_risk") or "NONE").upper()
    source_tier = str(event.get("source_tier") or "").lower()
    sentiment = str(event.get("sentiment") or "unknown").lower()
    catalyst_quality = str(event.get("catalyst_quality") or "unknown").lower()
    already_priced_in = event.get("already_priced_in")
    priced_in = str(already_priced_in or "unknown").lower()
    red_flags = [str(value).lower() for value in (event.get("red_flags") or [])]
    indirect = any(
        phrase in flag for flag in red_flags for phrase in (
            "ticker mismatch", "not directly about", "does not explicitly name",
            "generic sector", "sector relevance", "inferred",
        )
    )
    verified_flag = event.get("scout_verified_catalyst")
    blocked = bool(
        risk in {"BLOCKED", "CATASTROPHIC"}
        or (event_type in _NEGATIVE_EVENTS and strength in {"medium", "high"})
    )
    material = bool(
        event_type
        and event_type not in {"noise", "unknown", "technical_setup"}
        and strength in {"medium", "high"}
    )
    positive = bool(
        event_type
        and event_type not in _NEGATIVE_EVENTS
        and strength in {"medium", "high"}
        and sentiment == "positive"
        and catalyst_quality in {"medium", "strong"}
        and already_priced_in is not True
        and priced_in not in {"likely", "yes", "true"}
        and not indirect
        and verified_flag is not False
        and not blocked
        and source_tier in {"official", "trusted", "tier_1", "tier_2"}
    )
    return {
        "type": event_type or None,
        "strength": strength or None,
        "sentiment": sentiment,
        "catalyst_quality": catalyst_quality,
        "already_priced_in": already_priced_in,
        "positive": positive,
        "material": material,
        "blocked": blocked,
        "published_at": event.get("published_at"),
        "source": event.get("source"),
        "source_tier": event.get("source_tier"),
        "red_flags": event.get("red_flags") or [],
        "issuer_direct": not indirect,
    }


def _headline_materiality(item: Any, news_cfg: dict[str, Any]) -> dict[str, Any]:
    """Decide whether a headline needs semantic event review.

    This removes obvious routine/noise headlines from the LLM queue, but never
    upgrades an item into a catalyst. Unclassified material items remain an
    explicit research gap.
    """
    headline = " ".join(str(_read(item, "headline") or "").casefold().split())
    tier = str(_read(item, "source_tier") or "secondary").lower()
    freshness = str(_read(item, "freshness_status") or "fresh").lower()
    relevance = _number(_read(item, "relevance")) or 0.0
    impact = news.impact_weight(headline, news_cfg.get("impact_keywords", {}))
    phrase = next((value for value in _MATERIAL_HEADLINE_PHRASES if value in headline), None)
    economic_deal = bool(
        ("$" in headline or " billion" in headline or " million" in headline)
        and any(word in headline for word in (" deal", " order", " award", " contract"))
    )
    material = bool(
        freshness not in {"stale", "future"}
        and (
            impact >= 3.0
            or phrase is not None
            or economic_deal
            or (tier in {"official", "trusted", "tier_1", "tier_2"} and relevance >= 2.5)
        )
    )
    reason = (
        f"material phrase: {phrase}" if phrase else
        "material quantified corporate event" if economic_deal else
        f"high deterministic impact ({impact:.1f})" if impact >= 3.0 else
        f"high trusted-source relevance ({relevance:.2f})" if material else
        "routine/no-material-event headline"
    )
    return {
        "material": material, "reason": reason, "impact": impact,
        "relevance": relevance, "source_tier": tier,
    }


def _triage_swing_news(items: list[dict[str, Any]],
                       news_cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    material: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = {}
    for item in items:
        ticker = str(item.get("ticker") or "").upper()
        if not ticker:
            continue
        verdict = _headline_materiality(item, news_cfg)
        bucket = counts.setdefault(ticker, {"material": 0, "noise": 0})
        key = "material" if verdict["material"] else "noise"
        bucket[key] += 1
        if verdict["material"]:
            material.append({**item, "swing_materiality": verdict})
    return material, counts


def _material_primary_hint(item: Any, news_cfg: dict[str, Any]) -> bool:
    """Allow a material source or Telegram hint to seed verification research.

    Telegram remains a discovery hint. It only adds the named ticker to the
    targeted provider pass below; neither this function nor the event gate can
    treat the Telegram text itself as confirmed capital evidence.
    """
    tier = str(_read(item, "source_tier") or "").lower()
    freshness = str(_read(item, "freshness_status") or "").lower()
    headline = str(_read(item, "headline") or "")
    material = news.impact_weight(headline, news_cfg.get("impact_keywords", {})) >= 3.0
    return bool(
        freshness == "fresh"
        and material
        and (
            tier in {"official", "trusted"}
            or str(_read(item, "ingest_provider") or "").lower() == "telegram_mtproto"
        )
    )


def _fresh_cached_event_reviews(conn: Any, underlyings: set[str], *,
                                now: datetime, max_age_days: float) -> list[dict[str, Any]]:
    from services import agent_storage

    current = now.astimezone(timezone.utc)
    output: list[dict[str, Any]] = []
    for review in agent_storage.recent_news_reviews(conn, limit=2000):
        if str(review.get("ticker") or "").upper() not in underlyings:
            continue
        published = news.published_at_datetime(str(review.get("published_at") or ""))
        if published is None:
            continue
        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        age_days = (current - published.astimezone(timezone.utc)).total_seconds() / 86400.0
        if 0 <= age_days <= max(max_age_days, 0.0):
            output.append(review)
    return output


def _parse_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _news_provider_state(underlying: str, *provider_maps: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return event-source coverage for one issuer, never the whole scan.

    A healthy request for another ticker cannot establish that this issuer has
    no material event. Finnhub explicitly records the company tickers it
    checked, which is the minimum auditable proof required before an empty
    recent-news result can become ``NO_MATERIAL_EVENT_RISK``.
    """
    ticker = str(underlying or "").upper()
    providers: list[dict[str, Any]] = []
    absence_providers: list[str] = []
    any_degraded = False
    for provider_map in provider_maps:
        for name, raw in (provider_map or {}).items():
            row = dict(raw or {})
            status = str(row.get("status") or "UNKNOWN").upper()
            checked = {
                str(value).upper() for value in row.get("company_tickers_checked") or []
            }
            with_items = {
                str(value).upper() for value in row.get("tickers_with_items") or []
            }
            explicitly_checked = ticker in checked
            has_items = ticker in with_items
            conclusive_empty_check = explicitly_checked and status in {"OK", "EMPTY"}
            if conclusive_empty_check:
                absence_providers.append(str(name))
            if status in {"DEGRADED", "ERROR", "UNKNOWN"}:
                any_degraded = True
            providers.append({
                "name": str(name), "status": status,
                "explicitly_checked": explicitly_checked,
                "has_items": has_items,
            })
    if absence_providers:
        status = "AVAILABLE"
    elif providers:
        status = "DATA_DEGRADED" if any_degraded else "COVERAGE_UNPROVEN"
    else:
        status = "PROVIDER_UNAVAILABLE"
    return {
        "status": status,
        "absence_can_be_proven": bool(absence_providers),
        "absence_providers": absence_providers,
        "providers": providers,
    }


def _official_document_news(documents: list[dict[str, Any]], *, now: datetime,
                            max_age_days: int) -> list[news.NewsItem]:
    """Expose recent SEC/IR documents to the same event classifier as news."""
    output: list[news.NewsItem] = []
    for document in documents:
        published = news.published_at_datetime(document.get("published_at"))
        if published is None:
            continue
        age_minutes = max(
            (now.astimezone(timezone.utc) - published).total_seconds() / 60.0, 0.0
        )
        if age_minutes > max(max_age_days, 1) * 1440:
            continue
        text = " ".join(str(document.get("text") or "").split())
        descriptor = str(document.get("form") or document.get("document_type") or
                         "official company update")
        headline = f"{document.get('ticker')} {descriptor}: {text[:420]}".strip()
        output.append(news.NewsItem(
            ticker=str(document.get("ticker") or "").upper(),
            headline=headline, url=str(document.get("url") or ""),
            source=str(document.get("source") or "Official issuer source"),
            published_at=published.isoformat(), source_tier="official",
            ingest_provider="official_ir_sec", freshness_status="fresh",
            age_minutes=round(age_minutes, 2),
        ))
    return output


def _official_event_targets(preliminary: dict[str, dict[str, Any]],
                            prepared: dict[str, dict[str, Any]], *,
                            limit: int, priority_slots: int,
                            now: datetime, job_name: str) -> list[str]:
    """Allocate bounded issuer checks without starving lower-ranked WARM ideas.

    The highest-score portion remains checked on every scan. The rest of the
    bounded budget rotates deterministically by scan phase and trading date,
    so a static top eight cannot monopolise official absence-of-event proof.
    """
    ranked: list[str] = []
    seen: set[str] = set()
    for ticker in sorted(
            preliminary, key=lambda symbol: float(preliminary[symbol].get("score") or 0.0),
            reverse=True):
        underlying = str((prepared.get(ticker) or {}).get("underlying") or "").upper()
        if underlying and underlying not in seen:
            ranked.append(underlying)
            seen.add(underlying)
    maximum = max(int(limit), 1)
    if len(ranked) <= maximum:
        return ranked
    priority_count = min(max(int(priority_slots), 0), maximum, len(ranked))
    selected = ranked[:priority_count]
    remaining = ranked[priority_count:]
    rotating_slots = maximum - len(selected)
    if rotating_slots <= 0 or not remaining:
        return selected
    phase = {
        PREMARKET_REFRESH: 0,
        AUTO_SCAN: 1,
    }.get(job_name, max(now.hour, 0) % 3 + 2)
    round_index = now.date().toordinal() * 3 + phase
    start = (round_index * rotating_slots) % len(remaining)
    selected.extend(
        remaining[(start + offset) % len(remaining)]
        for offset in range(min(rotating_slots, len(remaining)))
    )
    return selected


def _revision_row_at(conn: Any, ticker: str, *, as_of: datetime) -> tuple[dict[str, Any], str | None]:
    row = conn.execute(
        """SELECT state_json, updated_at FROM opportunity_revision_state
           WHERE ticker=? AND updated_at<=? ORDER BY updated_at DESC LIMIT 1""",
        (ticker.upper(), as_of.astimezone(timezone.utc).isoformat(timespec="seconds")),
    ).fetchone()
    if row is None:
        return {}, None
    try:
        state = json.loads(row["state_json"] or "{}")
    except (TypeError, json.JSONDecodeError):
        state = {}
    return state, str(row["updated_at"] or "") or None


def _load_revision_contexts(cfg: Any, conn: Any, underlyings: list[str],
                            quotes: dict[str, Any], news_reviews: list[dict[str, Any]], *,
                            now: datetime, persist: bool) -> dict[str, dict[str, Any]]:
    """Reuse fresh issuer state, then refresh every remaining Swing candidate in chunks."""
    current = now.astimezone(timezone.utc)
    max_age_hours = float(_settings(cfg).get("analyst_context_max_age_hours", 24.0))
    states: dict[str, dict[str, Any]] = {}
    refresh: list[str] = []
    for ticker in dict.fromkeys(str(value).upper() for value in underlyings):
        state, updated_at = _revision_row_at(conn, ticker, as_of=current)
        updated = _parse_timestamp(updated_at or state.get("updated_at"))
        age_hours = (
            (current - updated).total_seconds() / 3600.0 if updated is not None else None
        )
        if state and age_hours is not None and 0 <= age_hours <= max_age_hours:
            state = dict(state)
            state["_context_source"] = "PERSISTED_FRESH"
            state["_context_updated_at"] = updated_at or state.get("updated_at")
            states[ticker] = state
        else:
            refresh.append(ticker)

    if refresh:
        opportunity_cfg = getattr(cfg, "opportunity_v2_cfg", {}) or {}
        discovery_cfg = getattr(cfg, "opportunity_discovery_v3_cfg", {}) or {}
        chunk_size = max(
            int(opportunity_cfg.get("provider_tickers_per_run", 8)),
            int(discovery_cfg.get("enrichment_limit", 20)), 1,
        )
        live_now = datetime.now(timezone.utc)
        use_live = abs((live_now - current).total_seconds()) <= 6 * 3600
        for start in range(0, len(refresh), chunk_size):
            chunk = refresh[start:start + chunk_size]
            try:
                refreshed = expectation_change.scan_universe(
                    cfg, conn, chunk, quotes,
                    news_reviews=news_reviews, business_by_ticker={}, now=current,
                    persist=persist, use_live_providers=use_live,
                )
            except Exception:
                log.exception("Swing analyst/estimate context refresh failed for %s", chunk)
                refreshed = {}
            for ticker in chunk:
                state = dict(refreshed.get(ticker) or states.get(ticker) or {})
                if state:
                    state["_context_source"] = "LIVE_REFRESH" if use_live else "HISTORICAL_REPLAY"
                    state["_context_updated_at"] = state.get("updated_at") or current.isoformat()
                    states[ticker] = state
                else:
                    states[ticker] = {
                        "ticker": ticker,
                        "data_quality": {
                            "analyst_revision_feed": "UNAVAILABLE",
                            "estimate_revision_feed": "UNAVAILABLE",
                            "target_revision_feed": "UNAVAILABLE",
                            "providers": {},
                        },
                        "analyst_actions": [],
                        "estimate_revisions": {},
                        "_context_source": "PROVIDER_UNAVAILABLE",
                        "_context_updated_at": current.isoformat(),
                    }
    return states


def _compact_revision_context(state: dict[str, Any] | None, *,
                              catalyst_max_age_days: float = 7.0) -> dict[str, Any]:
    state = dict(state or {})
    quality = dict(state.get("data_quality") or {})
    actions = [
        dict(action) for action in (state.get("analyst_actions") or [])
        if str(action.get("analyst_freshness") or "FRESH").upper() == "FRESH"
    ]
    recent_actions = [
        action for action in actions
        if _number(action.get("age_days")) is not None
        and float(_number(action.get("age_days"))) <= 30.0
    ]
    analyst_feed = str(quality.get("analyst_revision_feed") or "UNAVAILABLE").upper()
    estimate_feed = str(quality.get("estimate_revision_feed") or "UNAVAILABLE").upper()
    target_feed = str(quality.get("target_revision_feed") or "UNAVAILABLE").upper()
    if analyst_feed == "AVAILABLE":
        coverage = "AVAILABLE" if actions else "NO_ANALYST_COVERAGE"
    elif analyst_feed in {"DEGRADED", "DATA_DEGRADED"}:
        coverage = "DATA_DEGRADED"
    else:
        coverage = "PROVIDER_UNAVAILABLE"
    material_negative = any(
        str(action.get("action") or "").lower() in {"down", "downgrade"}
        or (_number(action.get("price_target_change_pct")) or 0.0) <= -15.0
        for action in recent_actions
    )
    material_positive = any(
        str(action.get("action") or "").lower() in {"up", "upgrade"}
        or (_number(action.get("price_target_change_pct")) or 0.0) >= 15.0
        for action in recent_actions
    )
    fresh_catalyst_actions = [
        action for action in recent_actions
        if _number(action.get("age_days")) is not None
        and float(_number(action.get("age_days"))) <= catalyst_max_age_days
    ]
    fresh_material_positive = any(
        str(action.get("action") or "").lower() in {"up", "upgrade"}
        or (_number(action.get("price_target_change_pct")) or 0.0) >= 15.0
        for action in fresh_catalyst_actions
    )
    commentary_missing = any(
        not (action.get("reason") or action.get("commentary") or action.get("summary"))
        for action in recent_actions
        if str(action.get("action") or "").lower() in {"up", "upgrade", "down", "downgrade"}
        or abs(_number(action.get("price_target_change_pct")) or 0.0) >= 15.0
    )
    compact_actions = [{
        key: action.get(key) for key in (
            "institution", "previous_rating", "new_rating", "previous_price_target",
            "new_price_target", "price_target_change_pct", "action", "action_date",
            "source", "institution_tier", "reason", "commentary",
        ) if action.get(key) not in {None, ""}
    } for action in recent_actions[:6]]
    return {
        "status": coverage,
        "analyst_feed_status": analyst_feed,
        "estimate_feed_status": estimate_feed,
        "target_feed_status": target_feed,
        "actions": compact_actions,
        "recent_action_count": len(recent_actions),
        "material_positive": material_positive,
        "fresh_material_positive": fresh_material_positive,
        "catalyst_max_age_days": catalyst_max_age_days,
        "material_negative": material_negative,
        "commentary_missing": commentary_missing,
        "estimate_revisions": state.get("estimate_revisions") or {},
        "target_revision_30d": state.get("target_revision_30d"),
        "revision_confidence": state.get("revision_confidence"),
        "revision_history_days": state.get("revision_history_days"),
        "fundamental_reset": bool(state.get("fundamental_reset")),
        "source": state.get("_context_source") or "PERSISTED",
        "updated_at": state.get("_context_updated_at") or state.get("updated_at"),
        "fingerprint": state.get("fingerprint"),
    }


def _calendar_context(calendar_risk: dict[str, Any] | None, *,
                      pre_earnings_review_trading_days: int,
                      expected_horizon_days: float | None = None,
                      pre_earnings_buffer_trading_days: int = 2) -> dict[str, Any]:
    """Translate shared calendar facts into a Swing-specific entry policy.

    The event calendar owns dates and hard blocks.  Swing adds a wider
    no-new-position review window because a 3-20 day thesis can otherwise
    drift into an unreviewed earnings binary event after the watch was built.
    """
    if calendar_risk is None:
        return {
            "status": "NOT_CHECKED", "gate_status": None,
            "event_gate": None, "earnings_label": None,
            "event_policy": {}, "next_earnings": None,
        }
    risk = dict(calendar_risk)
    policy = dict(risk.get("event_policy") or {})
    events = list(risk.get("events") or [])
    earnings = next((item for item in events if str(item.get("event_type")) == "earnings"), None)
    days = _number((earnings or {}).get("trading_days"))
    if days is None:
        days = _number(policy.get("event_trading_days"))
    event_date = (earnings or {}).get("event_date") or policy.get("event_date")
    label = (
        f"EARNINGS IN {int(days)} TRADING DAYS ({event_date})"
        if days is not None and days >= 0 and event_date else None
    )
    status = str(risk.get("calendar_status") or "UNAVAILABLE").upper()
    if status != "AVAILABLE":
        policy.update({
            "event_state": "DATA_DEGRADED", "event_block": True,
            "activation_allowed": False, "precise_entry_allowed": False,
            "levels_status": "EVENT_CALENDAR_UNAVAILABLE",
        })
        return {
            "status": status, "gate_status": CONTEXT_RESEARCH_REQUIRED,
            "event_gate": "EVENT_CALENDAR_UNAVAILABLE", "earnings_label": label,
            "event_policy": policy, "next_earnings": earnings,
            "reason": risk.get("reason") or "event calendar unavailable or stale",
        }
    if bool(risk.get("hard_block")):
        return {
            "status": status, "gate_status": CONTEXT_BLOCKED,
            "event_gate": "EARNINGS_BLOCKED" if label else "SCHEDULED_EVENT_BLOCKED",
            "earnings_label": label, "event_policy": policy,
            "next_earnings": earnings, "reason": risk.get("reason"),
        }
    maximum_window = max(int(pre_earnings_review_trading_days), 0)
    if expected_horizon_days is None:
        review_window = maximum_window
    else:
        review_window = min(
            maximum_window,
            max(int(float(expected_horizon_days) + max(int(pre_earnings_buffer_trading_days), 0)), 0),
        )
    policy["swing_review_window_trading_days"] = review_window
    if days is not None and 0 <= days <= review_window:
        policy.update({
            "event_state": CONTEXT_POST_EARNINGS_REVIEW,
            "event_block": True,
            "event_tradability": "POST_EARNINGS_REVIEW",
            "activation_allowed": False,
            "precise_entry_allowed": False,
            "levels_status": "PRE_EARNINGS_REVIEW",
            "recalculation_required": True,
        })
        return {
            "status": status, "gate_status": CONTEXT_POST_EARNINGS_REVIEW,
            "event_gate": "EARNINGS_IN_REVIEW_WINDOW", "earnings_label": label,
            "event_policy": policy, "next_earnings": earnings,
            "reason": "new Swing entries wait for the scheduled earnings review",
        }
    return {
        "status": status, "gate_status": None, "event_gate": None,
        "earnings_label": label, "event_policy": policy,
        "next_earnings": earnings, "reason": risk.get("reason"),
    }


def _build_context_packet(*, ticker: str, underlying: str, event: dict[str, Any] | None,
                          narrative: dict[str, Any] | None,
                          news_classification: dict[str, Any],
                          news_provider: dict[str, Any],
                          revision_state: dict[str, Any] | None,
                          raw_headlines: list[dict[str, Any]], now: datetime,
                          analyst_catalyst_max_age_days: float = 7.0,
                          calendar_risk: dict[str, Any] | None = None,
                          pre_earnings_review_trading_days: int = 20,
                          expected_horizon_days: float | None = None,
                          pre_earnings_buffer_trading_days: int = 2) -> dict[str, Any]:
    event_read = _event_state(event)
    revisions = _compact_revision_context(
        revision_state, catalyst_max_age_days=analyst_catalyst_max_age_days,
    )
    narrative = dict(narrative or {})
    classification_blocked = bool(news_classification.get("blocked"))
    absence_proven = bool(news_provider.get("absence_can_be_proven"))
    if event_read.get("blocked") or revisions.get("fundamental_reset") \
            or revisions.get("material_negative"):
        news_state = "MATERIAL_NEGATIVE_EVENT"
    elif event_read.get("positive"):
        news_state = "CONFIRMED_POSITIVE_CATALYST"
    elif revisions.get("fresh_material_positive"):
        news_state = "CONFIRMED_POSITIVE_CATALYST"
    elif event_read.get("material"):
        news_state = "MATERIAL_EVENT_UNRESOLVED"
    elif classification_blocked:
        news_state = "EVENT_CLASSIFICATION_UNRESOLVED"
    elif not absence_proven:
        news_state = "NEWS_PROVIDER_UNAVAILABLE"
    else:
        news_state = NO_MATERIAL_EVENT_RISK

    critical_gaps: list[dict[str, Any]] = []
    research_requests: list[dict[str, Any]] = []
    if news_state in {
        "EVENT_CLASSIFICATION_UNRESOLVED", "MATERIAL_EVENT_UNRESOLVED",
        "NEWS_PROVIDER_UNAVAILABLE",
    }:
        critical_gaps.append({
            "field": "event_context", "gap_class": (
                "PROVIDER_UNAVAILABLE" if news_state == "NEWS_PROVIDER_UNAVAILABLE"
                else "EXTRACTION_MISS"
            ), "critical": True,
        })
        research_requests.append({
            "question": (
                f"Verify from current official or trusted sources whether a material corporate "
                f"event explains the recent move in {underlying}."
            ),
            "reason": "Swing event safety is unresolved",
            "missing_fields": ["recent_event_context", "cause_of_move"],
            "category": "event_confirmation", "priority": "HIGH",
        })
    if revisions.get("commentary_missing"):
        research_requests.append({
            "question": (
                f"Find attributable public commentary for the most recent material analyst "
                f"rating or price-target change on {underlying}."
            ),
            "reason": "Structured analyst action exists but its rationale is not public locally",
            "missing_fields": ["analyst_action_commentary"],
            "category": "analyst_context", "priority": "MEDIUM",
        })
    if event_read.get("blocked") or revisions.get("fundamental_reset") \
            or revisions.get("material_negative"):
        gate_status = CONTEXT_BLOCKED
    elif news_state not in {"CONFIRMED_POSITIVE_CATALYST", NO_MATERIAL_EVENT_RISK}:
        gate_status = CONTEXT_RESEARCH_REQUIRED
    else:
        gate_status = CONTEXT_PASS
    signal_type = (
        CATALYST_SWING if news_state == "CONFIRMED_POSITIVE_CATALYST" else
        TECHNICAL_SWING if news_state == NO_MATERIAL_EVENT_RISK else None
    )
    if signal_type == CATALYST_SWING and event_read.get("positive"):
        cause = {
            "status": "CONFIRMED", "kind": event_read.get("type"),
            "source": event_read.get("source"), "published_at": event_read.get("published_at"),
        }
    elif signal_type == CATALYST_SWING:
        cause = {
            "status": "CONFIRMED", "kind": "analyst_revision",
            "source": "structured_analyst_feed",
            "actions": revisions.get("actions") or [],
        }
    elif narrative.get("accelerating"):
        cause = {
            "status": "NARRATIVE_HINT_ONLY", "kind": "public_narrative",
            "direction": narrative.get("direction"),
        }
    elif signal_type == TECHNICAL_SWING:
        cause = {"status": "NO_EVENT_FOUND", "kind": "technical_continuation"}
    else:
        cause = {"status": "UNRESOLVED", "kind": None}
    calendar = _calendar_context(
        calendar_risk,
        pre_earnings_review_trading_days=pre_earnings_review_trading_days,
        expected_horizon_days=expected_horizon_days,
        pre_earnings_buffer_trading_days=pre_earnings_buffer_trading_days,
    )
    calendar_gate = calendar.get("gate_status")
    if calendar_gate and gate_status != CONTEXT_BLOCKED:
        gate_status = str(calendar_gate)
    event_gate = str(calendar.get("event_gate") or news_state)
    if calendar_gate == CONTEXT_RESEARCH_REQUIRED:
        critical_gaps.append({
            "field": "earnings_calendar", "gap_class": "PROVIDER_UNAVAILABLE", "critical": True,
        })
        research_requests.append({
            "question": f"Verify the next scheduled earnings date for {underlying} from official IR or SEC sources.",
            "reason": "Swing entry requires a current binary-event calendar",
            "missing_fields": ["next_earnings_date"],
            "category": "event_confirmation", "priority": "HIGH",
        })
    packet = {
        "version": SWING_CONTEXT_VERSION,
        "as_of": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "ticker": ticker, "underlying": underlying,
        "signal_type": signal_type,
        "gate_status": gate_status,
        "event_gate": event_gate,
        "event": event_read,
        "news_provider": news_provider,
        "news_classification": news_classification,
        "raw_headlines": raw_headlines[:8],
        "analyst_context": revisions,
        "cause_of_move": cause,
        "narrative": narrative,
        "calendar": calendar,
        "earnings_label": calendar.get("earnings_label"),
        "critical_gaps": critical_gaps,
        "research_required": bool(research_requests),
        "research_requests": research_requests[:2],
    }
    fingerprint_payload = {
        key: packet.get(key) for key in (
            "signal_type", "gate_status", "event_gate", "event", "analyst_context", "calendar",
            "cause_of_move", "critical_gaps",
        )
    }
    packet["fingerprint"] = hashlib.sha256(
        json.dumps(fingerprint_payload, ensure_ascii=True, sort_keys=True, default=str).encode()
    ).hexdigest()
    return packet


def _context_gate_reason(signal: Any, settings: dict[str, Any]) -> str | None:
    details = getattr(signal, "ai_review_details", {}) or {}
    packet = details.get("swing_context") or {}
    signal_type = str(packet.get("signal_type") or "")
    if int(packet.get("version") or 0) < SWING_CONTEXT_VERSION:
        return "Swing context packet is missing or stale-versioned"
    if str(packet.get("gate_status") or "") != CONTEXT_PASS:
        return f"Swing context gate is {packet.get('gate_status') or 'UNAVAILABLE'}"
    if signal_type not in {CATALYST_SWING, TECHNICAL_SWING}:
        return "Swing signal type is unresolved"
    if signal_type == TECHNICAL_SWING:
        if str(packet.get("event_gate") or "") != NO_MATERIAL_EVENT_RISK:
            return "Technical Swing lacks explicit no-material-event confirmation"
        minimum = float(settings.get("technical_min_watch_score", 78.0))
        if float(getattr(signal, "score", 0.0) or 0.0) < minimum:
            return f"Technical Swing quality is below {minimum:.1f}"
        minimum_entry = float(settings.get("technical_min_entry_quality", 60.0))
        if float(getattr(signal, "entry_quality_score", 0.0) or 0.0) < minimum_entry:
            return f"Technical Swing entry quality is below {minimum_entry:.1f}"
    else:
        minimum = float(settings.get("catalyst_min_watch_score", 72.0))
        if float(getattr(signal, "score", 0.0) or 0.0) < minimum:
            return f"Catalyst Swing quality is below {minimum:.1f}"
    return None


def evaluate_setup(quote: Any, history: pd.DataFrame | None, *,
                   event: dict[str, Any] | None, benchmark_return_pct: float | None,
                   market_regime: str | None, settings: dict[str, Any]) -> dict[str, Any]:
    """Return a deterministic daily swing plan or an explicit rejection."""
    data = _normalise_history(history)
    minimum_bars = max(int(settings.get("min_history_bars", 80)), 40)
    if len(data) < minimum_bars:
        return {"eligible": False, "reason": "insufficient daily OHLC history"}

    price = _number(_read(quote, "price")) or float(data["close"].iloc[-1])
    atr = _number(_read(quote, "atr"))
    if price is None or price <= 0 or atr is None or atr <= 0:
        return {"eligible": False, "reason": "price or daily ATR unavailable"}
    ma20 = _number(_read(quote, "ma20")) or float(data["close"].tail(20).mean())
    ma50 = _number(_read(quote, "ma50")) or float(data["close"].tail(50).mean())
    ma200 = _number(_read(quote, "ma200"))
    if ma200 is None and len(data) >= 200:
        ma200 = float(data["close"].tail(200).mean())
    rsi = _number(_read(quote, "rsi"))
    return20 = _number(_read(quote, "return_20d_pct"))
    if ma20 is None or ma50 is None or ma200 is None or rsi is None:
        return {"eligible": False, "reason": "capital-relevant trend inputs unavailable"}

    event_read = _event_state(event)
    if event_read["blocked"]:
        return {
            "eligible": False,
            "reason": f"material negative event blocks swing research ({event_read['type']})",
            "event": event_read,
        }

    closes = data["close"]
    previous_close = float(closes.iloc[-2])
    prior_high_20 = float(data["high"].iloc[-21:-1].max())
    prior_high_10 = float(data["high"].iloc[-11:-1].max())
    prior_high_5 = float(data["high"].iloc[-6:-1].max())
    prior_low_20 = float(data["low"].iloc[-21:-1].min())
    prior_low_10 = float(data["low"].iloc[-11:-1].min())
    prior_low_5 = float(data["low"].iloc[-6:-1].min())
    recent_low_10 = float(data["low"].tail(10).min())
    recent_high_10 = float(data["high"].tail(10).max())
    ma20_slope = float(closes.tail(20).mean() / closes.iloc[-25:-5].mean() - 1.0)
    uptrend = bool(price > ma50 > ma200 and ma20 >= ma50 * 0.98)
    downtrend = bool(price < ma50 < ma200 and ma20 <= ma50 * 1.02)
    distance_ma20 = (price / ma20 - 1.0) * 100.0
    distance_ma50 = (price / ma50 - 1.0) * 100.0
    breakout_extension = (price / prior_high_20 - 1.0) * 100.0
    rs_excess = (
        return20 - benchmark_return_pct
        if return20 is not None and benchmark_return_pct is not None else None
    )

    setup_type = None
    direction = "long"
    trigger = None
    reasons: list[str] = []
    if (uptrend and -1.5 <= distance_ma20 <= 4.0 and 38 <= rsi <= 64
            and price >= ma50 * 0.99):
        setup_type = "SWING_TREND_PULLBACK"
        trigger = max(previous_close, prior_high_5, ma20)
        reasons = ["daily uptrend intact", "controlled pullback into 20/50-day structure"]
    if (uptrend and -2.5 <= breakout_extension <= 2.5 and 48 <= rsi <= 74):
        candidate_trigger = prior_high_20
        if setup_type is None or abs(breakout_extension) < abs(distance_ma20):
            setup_type = "SWING_MULTI_WEEK_BREAKOUT"
            trigger = candidate_trigger
            reasons = ["price is testing a multi-week high", "daily trend remains aligned"]
    if (event_read["positive"] and price > ma20 and price > ma50 and rsi < 75):
        setup_type = "SWING_POST_EVENT_CONTINUATION"
        trigger = max(prior_high_5, previous_close)
        reasons = ["confirmed material event", "price holds above daily trend structure"]
    crossed_ma20 = previous_close <= ma20 < price
    reversal_ok = bool(
        crossed_ma20 and ma20_slope > 0 and 42 <= rsi <= 64
        and (price > ma50 or event_read["positive"])
    )
    if setup_type is None and reversal_ok:
        setup_type = "SWING_STRUCTURAL_REVERSAL"
        trigger = max(prior_high_10, ma50)
        reasons = ["20-day trend reclaimed", "daily slope and confirmation structure improved"]
    # A Swing scan is bilateral. Bearish daily structures become *conditional*
    # short watches only; the later MEXC monitor still requires two closed 1h
    # confirmations, current news/event review and manual confirmation.
    if setup_type is None and not bool(settings.get("long_only", True)):
        bearish_reversal = bool(
            previous_close >= ma20 > price and ma20_slope < 0 and 36 <= rsi <= 58
            and (price < ma50 or event_read["blocked"])
        )
        breakdown_extension = (prior_low_20 / price - 1.0) * 100.0
        if downtrend and -1.0 <= distance_ma20 <= 4.0 and 36 <= rsi <= 62:
            setup_type = "SWING_DOWNTREND_RALLY"
            trigger = min(previous_close, prior_low_5, ma20)
            reasons = ["daily downtrend intact", "controlled rally into 20/50-day resistance"]
        if downtrend and -2.5 <= breakdown_extension <= 2.5 and 28 <= rsi <= 58:
            candidate_trigger = prior_low_20
            if setup_type is None or abs(breakdown_extension) < abs(distance_ma20):
                setup_type = "SWING_MULTI_WEEK_BREAKDOWN"
                trigger = candidate_trigger
                reasons = ["price is testing a multi-week low", "daily trend remains bearish"]
        if setup_type is None and bearish_reversal:
            setup_type = "SWING_BEARISH_STRUCTURAL_REVERSAL"
            trigger = min(prior_low_10, ma50)
            reasons = ["20-day trend lost", "daily slope and confirmation structure deteriorated"]
        if setup_type is not None:
            direction = "short"
    if setup_type is None or trigger is None or trigger <= 0:
        return {"eligible": False, "reason": "no supported daily swing structure"}

    support_candidates = [
        value for value in (ma20, ma50, recent_low_10)
        if value is not None and value < trigger
    ]
    resistance_candidates = [
        value for value in (ma20, ma50, recent_high_10)
        if value is not None and value > trigger
    ]
    anchors = support_candidates if direction == "long" else resistance_candidates
    if not anchors:
        return {"eligible": False, "reason": "structural swing invalidation unavailable"}
    anchor = max(anchors) if direction == "long" else min(anchors)
    raw_stop = (
        anchor - atr * float(settings.get("stop_buffer_atr", 0.25))
        if direction == "long" else
        anchor + atr * float(settings.get("stop_buffer_atr", 0.25))
    )
    min_stop_pct = float(settings.get("min_stop_pct", 2.5))
    min_stop_atr = float(settings.get("min_stop_atr", 0.5))
    max_stop_pct = float(settings.get("max_stop_pct", 10.0))
    minimum_stop_distance = max(
        trigger * min_stop_pct / 100.0,
        atr * max(min_stop_atr, 0.0),
    )
    stop = (
        min(raw_stop, trigger - minimum_stop_distance)
        if direction == "long" else
        max(raw_stop, trigger + minimum_stop_distance)
    )
    risk_pct = abs(trigger - stop) / trigger * 100.0
    if risk_pct > max_stop_pct:
        return {"eligible": False, "reason": f"structural stop {risk_pct:.2f}% exceeds swing limit"}
    risk = (trigger - stop) if direction == "long" else (stop - trigger)
    if risk <= 0:
        return {"eligible": False, "reason": "invalid swing stop geometry"}
    if (direction == "long" and price <= stop) or (direction == "short" and price >= stop):
        return {
            "eligible": False,
            "reason": "current price is at/below the structural invalidation",
        }
    tp1_r = float(settings.get("tp1_r", 2.0))
    tp2_r = float(settings.get("tp2_r", 3.5))
    target1 = trigger + risk * tp1_r if direction == "long" else trigger - risk * tp1_r
    target2 = trigger + risk * tp2_r if direction == "long" else trigger - risk * tp2_r
    target_distance_pct = (
        (target1 / trigger - 1.0) * 100.0
        if direction == "long" else (trigger / target1 - 1.0) * 100.0
    )
    move_estimate = _daily_move_estimate_pct(
        data, atr=atr, reference_price=trigger,
        lookback=int(settings.get("horizon_volatility_lookback_days", 20)),
    )
    daily_move_pct = move_estimate.get("expected_daily_move_pct")
    if daily_move_pct is None or daily_move_pct <= 0:
        return {"eligible": False, "reason": "swing horizon volatility unavailable"}
    expected_days_to_tp1 = target_distance_pct / daily_move_pct
    min_days = float(settings.get("min_expected_days_to_tp1", 2.0))
    max_days = float(settings.get("max_expected_days_to_tp1", 25.0))
    if expected_days_to_tp1 < min_days:
        return {
            "eligible": False,
            "reason": (
                f"expected TP1 horizon {expected_days_to_tp1:.1f}d below "
                f"swing floor {min_days:.1f}d (momentum-like)"
            ),
            "expected_days_to_tp1": round(expected_days_to_tp1, 1),
            "target_distance_pct": round(target_distance_pct, 2),
            "daily_move_estimate": move_estimate,
        }
    if expected_days_to_tp1 > max_days:
        return {
            "eligible": False,
            "reason": (
                f"expected TP1 horizon {expected_days_to_tp1:.1f}d exceeds "
                f"swing ceiling {max_days:.1f}d (position-like)"
            ),
            "expected_days_to_tp1": round(expected_days_to_tp1, 1),
            "target_distance_pct": round(target_distance_pct, 2),
            "daily_move_estimate": move_estimate,
        }

    volume_ratio = _number(_read(quote, "volume_ratio"))
    participation = (
        4.0 if volume_ratio is not None and volume_ratio >= 1.5 else
        2.0 if volume_ratio is not None and volume_ratio >= 1.0 else 0.0
    )
    catalyst_points = (
        12.0 if event_read["positive"]
        and event_read.get("strength") == "high"
        and event_read.get("catalyst_quality") == "strong" else
        8.0 if event_read["positive"] else 0.0
    )
    regime = str(market_regime or "UNKNOWN").upper()
    regime_points = (
        8.0 if regime in {"BULL", "NORMAL"} else
        4.0 if regime in {"RANGE", "ELEVATED"} else 0.0
    )
    components = {
        "trend": 22.0 if (uptrend or downtrend) else 14.0 if (reversal_ok or direction == "short") else 0.0,
        "structure": 20.0 if "BREAKOUT" in setup_type else 18.0,
        "entry": max(0.0, 13.0 - max(abs(distance_ma20) - 1.0, 0.0) * 2.0),
        "relative_strength": (
            max(0.0, min(10.0, 5.0 + (rs_excess if direction == "long" else -rs_excess) * 1.25))
            if rs_excess is not None else 0.0
        ),
        "catalyst": catalyst_points,
        # Construction already passed stop geometry and horizon checks. Make
        # that pass visible in the score instead of reporting an alarming 0.
        "risk_reward": 8.0,
        "participation": participation,
        "regime": regime_points,
    }
    if regime in {"BEAR", "HIGH-VOL", "HIGH_VOL", "CORRECTION_RISK", "CRISIS_WATCH"}:
        components["regime"] = 0.0
    elif regime in {"CRISIS", "GLOBAL_RISK_UNKNOWN"}:
        components["regime"] = -10.0
    score = max(0.0, min(100.0, sum(components.values())))
    if not event_read["positive"]:
        score = min(score, float(settings.get("technical_only_score_cap", 82.0)))
    confidence = score if event_read["positive"] else min(
        score, float(settings.get("technical_only_confidence_cap", 72.0))
    )
    minimum_score = float(settings.get("min_watch_score", 68.0))
    if score < minimum_score:
        return {
            "eligible": False,
            "reason": f"swing quality {score:.1f} below {minimum_score:.1f}",
            "score": round(score, 1), "components": components,
        }

    max_extension = float(settings.get("max_trigger_extension_pct", 3.0))
    max_retrace = float(settings.get("max_trigger_retrace_pct", max_extension))
    trigger_extension = (
        (price / trigger - 1.0) * 100.0
        if direction == "long" else (trigger / price - 1.0) * 100.0
    )
    trigger_retrace = max(-trigger_extension, 0.0)
    if trigger_retrace > max_retrace:
        side = "below" if direction == "long" else "above"
        return {
            "eligible": False,
            "reason_code": "CONFIRMATION_TRIGGER_TOO_DISTANT",
            "reason": (
                f"current price is {trigger_retrace:.2f}% {side} the confirmation "
                f"trigger; daily Swing structure requires recalculation"
            ),
            "trigger_extension_pct": round(trigger_extension, 2),
            "trigger_retrace_pct": round(trigger_retrace, 2),
        }
    chase = "high" if trigger_extension > max_extension else (
        "medium" if trigger_extension > max_extension * 0.6 else "low"
    )
    return {
        "eligible": True,
        "style": STYLE,
        "setup_type": setup_type,
        "direction": direction,
        "horizon": str(settings.get("horizon", "3-20 trading days")),
        "score": round(score, 1),
        "confidence": round(confidence, 1),
        "components": {key: round(value, 1) for key, value in components.items()},
        "reasons": reasons,
        "price": round(price, 6),
        "preferred_entry": round(
            min(price, trigger) if direction == "long" else max(price, trigger), 6
        ),
        "confirmation_entry": round(trigger, 6),
        "stop": round(stop, 6),
        "stop_noise_floor": {
            "configured_min_pct": round(min_stop_pct, 3),
            "min_atr_multiple": round(min_stop_atr, 3),
            "minimum_distance": round(minimum_stop_distance, 6),
            "effective_min_pct": round(minimum_stop_distance / trigger * 100.0, 3),
        },
        "targets": [round(target1, 6), round(target2, 6)],
        "risk_pct": round(risk_pct, 2),
        "rr_tp1": round(tp1_r, 2),
        "risk_reward_gate": "PASS",
        "expected_days_to_tp1": round(expected_days_to_tp1, 1),
        "trigger_extension_pct": round(trigger_extension, 2),
        "trigger_retrace_pct": round(trigger_retrace, 2),
        "chase_risk": chase,
        "event": event_read,
        "market_regime": market_regime,
        "relative_strength_excess_pct": round(rs_excess, 2) if rs_excess is not None else None,
        "volume_ratio": volume_ratio,
        "volume_policy": "INFORMATIONAL_ONLY",
        "data": {
            "daily_bars": len(data), "atr": round(atr, 6), "rsi": round(rsi, 2),
            "ma20": round(ma20, 6), "ma50": round(ma50, 6),
            "ma200": round(ma200, 6), "prior_high_20": round(prior_high_20, 6),
            "recent_low_10": round(recent_low_10, 6),
            "target_distance_pct": round(target_distance_pct, 2),
            "daily_move_estimate": move_estimate,
        },
    }


def _attach_mexc_execution(setup: dict[str, Any], *, quality: dict[str, Any]) -> dict[str, Any]:
    """Keep analytical levels on the underlying; attach venue checks only."""
    if not quality.get("activation_allowed", False):
        return {
            "eligible": False,
            "reason": "; ".join(quality.get("reasons") or ["MEXC quote unavailable"]),
        }
    result = deepcopy(setup)
    result["analysis_levels"] = {
        "price": setup.get("price"),
        "preferred_entry": setup.get("preferred_entry"),
        "confirmation_entry": setup.get("confirmation_entry"),
        "stop": setup.get("stop"),
        "targets": list(setup.get("targets") or []),
    }
    result["execution_scale"] = None
    result["execution_quality"] = quality
    result["execution_price_source"] = "EXTERNAL_UNDERLYING"
    return result


def _portfolio_cost_state(conn: Any) -> tuple[float, int, float]:
    rows = [dict(row) for row in db.get_holdings(conn, include_zero=False)]
    core_value = 0.0
    spec_value = 0.0
    spec_count = 0
    for row in rows:
        value = float(row.get("quantity") or 0.0) * float(row.get("avg_price") or 0.0)
        if str(row.get("mode") or "core").lower() == "speculative":
            spec_value += value
            spec_count += 1
        else:
            core_value += value
    return core_value, spec_count, spec_value


def _canonical_classification(cfg: Any, conn: Any, ticker: str) -> dict[str, Any]:
    """Use cached issuer truth first; never invent taxonomy during a scan."""
    identity = db.global_discovery_security(conn, ticker) or {}
    issuer_id = identity.get("issuer_id")
    canonical = db.issuer_classification(conn, str(issuer_id)) if issuer_id else None
    confidence = str((canonical or {}).get("confidence") or "UNRESOLVED").upper()
    sector = (
        (canonical or {}).get("sector")
        if confidence in {"HIGH", "MEDIUM"} else None
    ) or cfg.sector_of(ticker)
    return {
        "issuer_id": issuer_id,
        "sector": sector,
        "industry": (canonical or {}).get("industry"),
        "primary_theme": (canonical or {}).get("primary_theme"),
        "economic_clusters": list((canonical or {}).get("economic_clusters") or []),
        "confidence": confidence,
        "classification_version": (canonical or {}).get("classification_version"),
    }


def _planned_amount(cfg: Any, conn: Any) -> float:
    spec_cfg = getattr(cfg, "speculative_cfg", {}) or {}
    maximum = float(spec_cfg.get("max_single_trade_usd", 50.0) or 50.0)
    total_cap = float(spec_cfg.get("max_total_capital_usd", maximum) or maximum)
    _, _, spec_value = _portfolio_cost_state(conn)
    amount = min(maximum, max(total_cap - spec_value, 0.0))
    monthly = (getattr(cfg, "trade_budgets_cfg", {}) or {}).get("speculative_monthly_usd")
    if monthly is not None:
        point = datetime.now()
        month_start = point.replace(day=1, hour=0, minute=0, second=0, microsecond=0).isoformat()
        remaining = max(float(monthly) - db.buy_total_since(conn, "speculative", month_start), 0.0)
        amount = min(amount, remaining)
    minimum = float((getattr(cfg, "trade_signals_cfg", {}) or {}).get("min_trade_usd", 10.0))
    return round(amount, 2) if amount >= minimum else 0.0


def _apply_swing_global_confidence(signal: Any, policy: dict[str, Any],
                                   settings: dict[str, Any]) -> None:
    regime = str(policy.get("market_regime") or "UNKNOWN").upper()
    penalties = {
        "ELEVATED": float(settings.get("elevated_confidence_penalty", 4.0)),
        "OVERHEATED": float(settings.get("overheated_confidence_penalty", 8.0)),
        "CORRECTION_RISK": float(settings.get("correction_confidence_penalty", 14.0)),
        "CRISIS_WATCH": float(settings.get("correction_confidence_penalty", 14.0)),
        "CRISIS": 100.0,
    }
    penalty = penalties.get(regime, 0.0)
    if penalty > 0:
        signal.confidence = max(float(signal.confidence or 0.0) - penalty, 0.0)
    signal.ai_review_details.setdefault("decision_trace", {})["global_confidence_penalty"] = penalty


def _daily_return_correlation(left: pd.DataFrame | None, right: pd.DataFrame | None,
                              *, lookback: int) -> float | None:
    left_frame = _normalise_history(left)
    right_frame = _normalise_history(right)
    if left_frame.empty or right_frame.empty:
        return None
    joined = pd.concat([
        left_frame["close"].pct_change().rename("left"),
        right_frame["close"].pct_change().rename("right"),
    ], axis=1, join="inner").dropna().tail(max(int(lookback), 20))
    if len(joined) < min(max(int(lookback) // 2, 20), 40):
        return None
    value = float(joined["left"].corr(joined["right"]))
    return value if math.isfinite(value) else None


def _outbound_reason_code(reason: str | None) -> str:
    """Stable machine-readable cause for a suppressed Swing candidate."""
    value = str(reason or "").lower()
    if "earnings" in value or "post_earnings_review" in value or "scheduled event" in value:
        return "PRE_EARNINGS_REVIEW"
    if "event calendar" in value:
        return "EVENT_CALENDAR_UNAVAILABLE"
    if "agent review incomplete" in value or "deferred internal" in value:
        return "AGENT_PIPELINE_INCOMPLETE"
    if "headline classification" in value:
        return "NEWS_CLASSIFICATION_UNRESOLVED"
    if "human research" in value:
        return "HUMAN_REVIEW_REQUIRED"
    if "agent verdict" in value:
        return "AGENT_VERDICT"
    if "confidence" in value:
        return "REVIEW_CONFIDENCE_BELOW_FLOOR"
    if "too extended" in value:
        return "CHASE_RISK"
    if "correlated technical duplicate" in value:
        return "CORRELATED_DUPLICATE"
    if "technical swing quality" in value:
        return "TECHNICAL_SCORE_BELOW_OUTBOUND_FLOOR"
    if "catalyst swing quality" in value:
        return "CATALYST_SCORE_BELOW_OUTBOUND_FLOOR"
    if "entry quality" in value:
        return "ENTRY_QUALITY_BELOW_OUTBOUND_FLOOR"
    if "context gate" in value:
        return "CONTEXT_GATE"
    if "automatic short" in value:
        return "AUTOMATIC_SHORT_DISABLED"
    if "estimate revisions conflict" in value:
        return "ESTIMATE_REVISION_CONFLICT"
    if "mexc execution" in value or "spread" in value or "fair-price" in value:
        return "MEXC_EXECUTION_NOT_READY"
    return "OUTBOUND_GATE"


def _directional_context_conflict(signal: Any, settings: dict[str, Any]) -> str | None:
    """Keep a technical watch internal when objective context opposes its side.

    A single target change or a weak estimate snapshot is not a veto. Multi-
    window FY1 EPS deterioration is enough to require new evidence before a
    long technical swing becomes user-facing.
    """
    details = getattr(signal, "ai_review_details", {}) or {}
    setup = details.get("swing_setup_v1") or {}
    direction = str(setup.get("direction") or "long").lower()
    origin = str(details.get("spec_origin") or "AUTO_SWING").upper()
    if direction == "short" and origin.startswith("AUTO") and not bool(
            settings.get("auto_short_delivery_enabled", False)):
        return "automatic short delivery is disabled; retain only for manual directional review"
    if direction != "long":
        return None
    periods = ((details.get("swing_context") or {}).get("analyst_context") or {}).get(
        "estimate_revisions", {}
    ).get("periods") or {}
    windows = [str(value) for value in settings.get(
        "long_revision_conflict_windows", ["30", "60", "90"]
    )]
    threshold = float(settings.get("long_revision_conflict_eps_pct", -1.0))
    required = max(int(settings.get("long_revision_conflict_min_windows", 2)), 1)
    negative = [
        window for window in windows
        if _number((periods.get(window) or {}).get("eps_pct")) is not None
        and float((periods.get(window) or {}).get("eps_pct")) <= threshold
    ]
    if len(negative) >= required:
        return (
            "long estimate revisions conflict with the technical thesis "
            f"({', '.join(negative)}d FY1 EPS <= {threshold:.1f}%)"
        )
    return None


def _outbound_selection(candidates: list[Any], prepared: dict[str, dict[str, Any]],
                        settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Select notifications by quality, never by a fixed idea-count quota."""
    minimum_confidence = float(settings.get("min_outbound_confidence", 65.0))
    status: dict[str, dict[str, Any]] = {}
    eligible: list[Any] = []
    for signal in candidates:
        ticker = str(signal.ticker).upper()
        details = signal.ai_review_details or {}
        trace = details.get("decision_trace") or {}
        reason = _context_gate_reason(signal, settings)
        directional_conflict = _directional_context_conflict(signal, settings)
        if reason:
            reason = f"{reason}; retained for research/recalculation"
        elif str(trace.get("agent_pipeline_status") or "").lower() != "applied":
            reason = "agent review incomplete; retained for deferred internal review"
        elif bool((details.get("swing_setup_v1") or {}).get(
            "news_classification", {}
        ).get("blocked")):
            reason = "fresh headline classification incomplete; retained for deferred review"
        elif bool(details.get("human_review_required")):
            reason = "final reviewer requires additional human research"
        elif str(signal.ai_verdict or "").lower() in {"reject", "veto", "neutral"}:
            reason = f"agent verdict is {str(signal.ai_verdict).upper()}"
        elif float(signal.confidence or 0.0) < minimum_confidence:
            reason = (
                f"reviewed confidence {float(signal.confidence or 0.0):.1f} "
                f"below outbound floor {minimum_confidence:.1f}"
            )
        elif str(signal.chase_risk or "").lower() == "high":
            reason = "current Swing setup is too extended for a useful watch alert"
        elif directional_conflict:
            reason = directional_conflict
        else:
            execution = getattr(signal, "execution_quality", {}) or {}
            if execution and not bool(execution.get(
                    "delivery_allowed", execution.get("activation_allowed", False))):
                detail = "; ".join(execution.get("activation_reasons") or execution.get("reasons") or [])
                reason = f"MEXC execution is not ready for a user-facing Swing watch{': ' + detail if detail else ''}"
        if reason:
            status[ticker] = {
                "eligible": False, "reason": reason,
                "reason_code": _outbound_reason_code(reason),
            }
        else:
            eligible.append(signal)

    def rank(signal: Any) -> tuple[float, float, float]:
        setup = (signal.ai_review_details or {}).get("swing_setup_v1") or {}
        context_bonus = 2.0 if (setup.get("event") or {}).get("positive") else (
            1.0 if setup.get("narrative") else 0.0
        )
        review_confidence = _number(
            (signal.ai_review_details or {}).get("review_confidence")
        ) or 0.0
        return context_bonus, review_confidence, float(signal.score or 0.0)

    selected: list[Any] = []
    threshold = float(settings.get("outbound_correlation_threshold", 0.88))
    lookback = int(settings.get("outbound_correlation_lookback_days", 60))
    for signal in sorted(eligible, key=rank, reverse=True):
        ticker = str(signal.ticker).upper()
        setup = (signal.ai_review_details or {}).get("swing_setup_v1") or {}
        has_distinct_context = bool((setup.get("event") or {}).get("positive") or setup.get("narrative"))
        duplicate_of = None
        correlation = None
        if not has_distinct_context:
            for stronger in selected:
                stronger_setup = (stronger.ai_review_details or {}).get("swing_setup_v1") or {}
                if (stronger_setup.get("event") or {}).get("positive") or stronger_setup.get("narrative"):
                    continue
                value = _daily_return_correlation(
                    (prepared.get(ticker) or {}).get("history"),
                    (prepared.get(str(stronger.ticker).upper()) or {}).get("history"),
                    lookback=lookback,
                )
                if value is not None and value >= threshold:
                    duplicate_of, correlation = str(stronger.ticker).upper(), value
                    break
        if duplicate_of:
            status[ticker] = {
                "eligible": False,
                "reason": (
                    f"correlated technical duplicate of {duplicate_of} "
                    f"({correlation:.2f}); retained internally"
                ),
                "reason_code": "CORRELATED_DUPLICATE",
            }
        else:
            selected.append(signal)
            status[ticker] = {"eligible": True, "reason": None, "reason_code": "PASS"}
    return status


def _retain_auto_research_pending(conn: Any, signal: Any, *, run_id: int | None,
                                  job_name: str, result: dict[str, Any]) -> None:
    """Record an unresolved automatic Swing idea alongside its WARM watch."""
    details = signal.ai_review_details or {}
    trace = details.get("decision_trace") or {}
    context = details.get("swing_context") or {}
    ticker = str(signal.ticker).upper()
    setup_type = str(signal.setup_type or "swing")
    db.save_speculative_shadow_candidate(conn, {
        "run_id": run_id,
        "job_name": job_name,
        "ticker": ticker,
        "underlying_ticker": signal.analysis_ticker,
        "setup_type": setup_type,
        "score": signal.score,
        "confidence": signal.confidence,
        "reason_code": "RESEARCH_PENDING",
        "reason": "automatic Swing event/agent review incomplete; retained internally",
        "details": {
            "agent_pipeline_status": trace.get("agent_pipeline_status"),
            "event_check": details.get("event_check"),
            "context_gate": context.get("gate_status"),
            "event_gate": context.get("event_gate"),
            "critical_gaps": context.get("critical_gaps") or [],
            "calendar": context.get("calendar") or {},
            "news_provider": context.get("news_provider") or {},
            "cause_of_move": context.get("cause_of_move") or {},
            "warm_watch_reasons": trace.get("warm_watch_reasons") or [],
            "entry": signal.entry_price,
            "stop": signal.stop_price,
            "targets": signal.target_prices,
        },
        "fingerprint": f"swing_research_pending:{job_name}:{ticker}:{setup_type}",
    })
    result["research_pending"].append({
        "ticker": ticker,
        "setup": setup_type,
        "score": signal.score,
        "reason": "automatic event/agent review incomplete",
    })


def _mark_auto_research_reviewed(conn: Any, signals: list[Any]) -> int:
    """Close durable Swing retry rows only after every required agent stage applied."""
    underlyings = {
        str(signal.analysis_ticker or "").upper()
        for signal in signals
        if str(((signal.ai_review_details or {}).get("decision_trace") or {}).get(
            "agent_pipeline_status"
        ) or "").lower() == "applied"
        and str(signal.analysis_ticker or "").strip()
    }
    if not underlyings:
        return 0
    updated = 0
    with conn:
        for ticker in underlyings:
            cursor = conn.execute(
                """UPDATE speculative_shadow_candidates
                      SET reason_code='RESEARCH_REVIEWED',
                          reason='Swing agent pipeline completed', last_seen_at=?
                    WHERE underlying_ticker=? AND reason_code='RESEARCH_PENDING'
                      AND fingerprint LIKE 'swing_research_pending:%'""",
                (datetime.now().isoformat(timespec="seconds"), ticker),
            )
            updated += int(cursor.rowcount or 0)
    return updated


def _warm_context_reasons(signal: Any, fallback: list[str]) -> list[str]:
    """Explain why a safe Swing observation is not a reviewed trade plan."""
    details = signal.ai_review_details or {}
    context = details.get("swing_context") or {}
    calendar = context.get("calendar") or {}
    reasons = list(fallback)
    gate = str(context.get("gate_status") or "").upper()
    event_gate = str(context.get("event_gate") or "").upper()
    if gate == CONTEXT_RESEARCH_REQUIRED:
        reasons.append(
            "event/news verification is incomplete; this observation cannot activate"
        )
    if event_gate and event_gate not in {NO_MATERIAL_EVENT_RISK, "NONE"}:
        reasons.append(f"event gate: {event_gate}")
    for gap in context.get("critical_gaps") or []:
        field = str((gap or {}).get("field") or "research context").replace("_", " ")
        gap_class = str((gap or {}).get("gap_class") or "UNRESOLVED").replace("_", " ")
        reasons.append(f"missing {field}: {gap_class.lower()}")
    if calendar.get("reason"):
        reasons.append(str(calendar["reason"]))
    if not reasons:
        reasons.append("reviewed event/agent context is pending")
    return list(dict.fromkeys(str(reason) for reason in reasons if str(reason).strip()))[:4]


def _needs_warm_watch(signal: Any, *, reviewed_keys: set[tuple[str, str]]) -> bool:
    """Return whether an otherwise coherent candidate still needs re-review.

    A candidate can have reached the final-review stage yet still need a WARM
    state when its event proof is unresolved or the final agent timed out.
    ``REVIEWED`` is reserved for a complete current context and a completed
    final review; all other eligible states are discovery-only observations.
    """
    details = signal.ai_review_details or {}
    context = details.get("swing_context") or {}
    trace = details.get("decision_trace") or {}
    key = (str(signal.ticker).upper(), str(signal.mode).lower())
    gate = str(context.get("gate_status") or "").upper()
    if gate in {CONTEXT_BLOCKED, CONTEXT_POST_EARNINGS_REVIEW}:
        return False
    if key not in reviewed_keys:
        return True
    return (
        gate == CONTEXT_RESEARCH_REQUIRED
        or str(trace.get("agent_pipeline_status") or "").lower() != "applied"
    )


def _warm_watch_selection(candidates: list[Any], *, reviewed: list[Any],
                          funnel: dict[str, Any], settings: dict[str, Any],
                          run_id: int | None, job_name: str) -> list[Any]:
    """Keep a high-recall, explicitly non-activatable Swing observation.

    A missing agent answer, unresolved event context, or scheduled earnings
    must not make a valid 3-20 day technical structure disappear. This stage
    never upgrades a candidate: its activation contract remains blocked until
    a later reviewed scan replaces it with a reviewed watch.
    """
    reviewed_keys = {
        (str(signal.ticker).upper(), str(signal.mode).lower()) for signal in reviewed
    }
    explicit_rejects = {
        (str(row.get("ticker") or "").upper(), "speculative")
        for row in (funnel.get("filtered") or [])
        if str(row.get("verdict") or "").lower() in {"reject", "veto"}
    }
    reasons_by_ticker: dict[str, list[str]] = {}
    for row in list(funnel.get("deferred_review") or []) + list(funnel.get("filtered") or []):
        ticker = str(row.get("ticker") or "").upper()
        reason = str(row.get("reason") or "").strip()
        if ticker and reason:
            reasons_by_ticker.setdefault(ticker, []).append(reason)
    minimum = float(settings.get("warm_watch_score", settings.get("min_watch_score", 64.0)))
    output: list[Any] = []
    for signal in candidates:
        key = (str(signal.ticker).upper(), str(signal.mode).lower())
        if key in explicit_rejects or not _needs_warm_watch(
                signal, reviewed_keys=reviewed_keys):
            continue
        if float(signal.score or 0.0) < minimum:
            continue
        if str(signal.action or "").lower() == "data_blocked":
            continue
        details = signal.ai_review_details or {}
        raw_score = float(signal.score or 0.0)
        raw_confidence = float(signal.confidence or 0.0)
        actionable_cap = float(settings.get(
            "warm_watch_actionable_confidence_cap", 45.0
        ))
        signal.confidence = min(raw_confidence, actionable_cap)
        details["watch_stage"] = "WARM"
        details["score_semantics"] = {
            "raw_discovery_score": round(raw_score, 1),
            "raw_confidence": round(raw_confidence, 1),
            "actionable_score": 0.0,
            "actionable_confidence": round(float(signal.confidence or 0.0), 1),
            "state": "RESEARCH_PENDING",
        }
        details["require_explicit_event_check"] = True
        details["event_check"] = {
            "status": "PENDING_RESEARCH", "checked": False,
            "reason": "Swing context has not completed the reviewed-entry contract",
        }
        details.setdefault("decision_trace", {}).update({
            "run_id": run_id, "job_name": job_name,
            "final_action": "warm_watch",
            "agent_pipeline_status": "pending_warm_watch",
            "warm_watch_reasons": _warm_context_reasons(
                signal, reasons_by_ticker.get(str(signal.ticker).upper(), [])
            ),
        })
        details.setdefault("trade_construction", {}).update({
            "delivery": "warm_watch", "direct_entry_valid": False,
            "delivery_reason": "daily Swing thesis retained pending reviewed context",
        })
        signal.ai_review_details = details
        signal.action = "watch"
        # ``armed_watch`` deliberately accepts a WARM contract, but its
        # monitor never evaluates price activation until a reviewed scan
        # replaces the state. Keep the signal itself truthful as well.
        signal.activation_allowed = False
        output.append(signal)
    return output


def _build_signal(cfg: Any, conn: Any, *, ticker: str, underlying: str,
                  quote: Any, setup: dict[str, Any], sector: str | None,
                  origin: str) -> trade_signals.TradeSignal:
    amount = _planned_amount(cfg, conn)
    trigger = float(setup["confirmation_entry"])
    stop = float(setup["stop"])
    targets = [float(value) for value in setup["targets"]]
    entry_tiers = {
        "preferred": float(setup["preferred_entry"]),
        "confirmation": trigger,
    }
    direction = str(setup.get("direction") or "long").lower()
    rr_rows = speculative_data_quality.reward_risk_by_tier(
        entry_tiers, stop, targets,
        min_rr=float(_settings(cfg).get("min_live_rr_to_tp1", 1.6)),
        direction=direction,
    )
    event = setup.get("event") or {}
    narrative = setup.get("narrative") or {}
    context = setup.get("context_packet") or {}
    calendar = context.get("calendar") or {}
    event_policy = dict(calendar.get("event_policy") or {})
    signal_type = str(context.get("signal_type") or "UNRESOLVED_SWING")
    current = max(float(setup["price"]), 1e-12)
    setup_fingerprint = (
        f"{setup['setup_type']}:"
        f"{float(setup['confirmation_entry']) / current:.5f}:"
        f"{float(setup['stop']) / current:.5f}:"
        f"{float(targets[0]) / current:.5f}:"
        f"{context.get('fingerprint') or 'no-context'}"
    )
    signal = trade_signals.TradeSignal(
        ticker=ticker, mode="speculative", amount_usd=amount,
        score=float(setup["score"]), confidence=float(setup.get("confidence", setup["score"])),
        horizon=str(setup["horizon"]), action="armed_watch", sector=sector,
        thesis=list(setup.get("reasons") or []) + [
            "Daily structure defines the thesis; fresh 1h underlying-equity confirmation is still required",
            f"Swing type: {signal_type}",
        ] + (["Positive public-media narrative acceleration is a research hint"] if narrative else []),
        risks=[
            f"Structural invalidation: {stop:.2f} ({float(setup['risk_pct']):.1f}% risk)",
            "A new material event or hostile Global Risk regime blocks activation",
            "MEXC spread/fair-price checks are repeated at entry time",
        ],
        entry_price=float(setup["price"]), stop_price=stop,
        target_prices=targets, setup_type=str(setup["setup_type"]),
        entry_tiers=entry_tiers,
        risk_pct=float(setup["risk_pct"]),
        relative_strength_excess_pct=setup.get("relative_strength_excess_pct"),
        chase_risk=str(setup.get("chase_risk") or "unknown"),
        reward_risk={
            "ratio_tp1": (rr_rows.get("confirmation") or {}).get("rr_tp1"),
            "risk_pct": float(setup["risk_pct"]),
        },
        reward_risk_by_tier=rr_rows,
        target_source="DAILY_STRUCTURE", target_confidence="HIGH",
        setup_regime_compatibility="COMPATIBLE", compatibility_penalty=0.0,
        volume_confirmation={
            "relative_volume": setup.get("volume_ratio"),
            "relative_volume_status": (
                "AVAILABLE" if setup.get("volume_ratio") is not None else "UNAVAILABLE"
            ),
            "policy": "INFORMATIONAL_ONLY",
        },
        execution_quality=setup.get("execution_quality"),
        market_regime=setup.get("market_regime"),
        data_source=str(_read(quote, "source") or "listed_underlying"),
        data_freshness="FRESH", signal_status="READY",
        precision_allowed=bool(event_policy.get("precise_entry_allowed", True)),
        event_context={
            "status": calendar.get("status") or "NOT_CHECKED",
            "event_gate": context.get("event_gate"),
            "earnings_label": context.get("earnings_label"),
            "event_block": bool(event_policy.get("event_block", False)),
            "activation_allowed": bool(event_policy.get("activation_allowed", True)),
            "event_policy": event_policy,
            "reason": calendar.get("reason"),
        },
        activation_allowed=bool(event_policy.get("activation_allowed", True)),
        execution_venue="mexc", analysis_ticker=underlying,
        idea_quality_score=float(setup["score"]),
        entry_quality_score=max(0.0, 100.0 - abs(float(setup["trigger_extension_pct"])) * 10.0),
        total_score=float(setup["score"]),
        ai_review_details={
            "spec_origin": origin,
            "spec_style": STYLE,
            "spec_lane": SWING_SPEC,
            "quote_reference": {
                "price": _number(_read(quote, "price")) or _number(setup.get("price")),
                "market_as_of": _read(quote, "market_as_of") or _read(quote, "as_of"),
                "source": _read(quote, "source"),
                "quote_type": "DAILY_CLOSE",
                "market_session": _read(quote, "market_session"),
                "data_age_minutes": _read(quote, "data_age_minutes"),
            },
            "swing_setup_v1": setup,
            "swing_setup_fingerprint": setup_fingerprint,
            "swing_signal_type": signal_type,
            "swing_context": context,
            "calendar_event_policy": event_policy,
            "chase_risk": str(setup.get("chase_risk") or "unknown"),
            "catalyst_quality": str(event.get("catalyst_quality") or "unknown"),
            "market_event": event,
            "narrative_context": narrative,
            "issuer_classification": setup.get("issuer_classification") or {},
            "trade_construction": {
                "delivery": "armed_watch",
                "delivery_reason": "daily swing thesis found; waiting for closed 1h entry confirmation",
                "source": "daily_structure",
                "direct_entry_valid": False,
            },
        },
        data_integrity_audit={
            "swing_engine": "1.5", "swing_context_version": SWING_CONTEXT_VERSION,
            "analysis_ticker": underlying,
            "execution_ticker": ticker, "volume_policy": "INFORMATIONAL_ONLY",
            "execution_scale": setup.get("execution_scale"),
            "analysis_levels": setup.get("analysis_levels"),
            "automatic_trades": 0,
        },
    )
    # TradeSignal keeps legacy compatibility without a constructor direction
    # field. Persisting the explicit attribute and Swing context ensures that
    # the shared Armed Watch contract never silently defaults a short to long.
    signal.direction = direction
    return signal


def _swing_research_requirements(signal: Any) -> dict[str, bool]:
    setup = ((getattr(signal, "ai_review_details", {}) or {}).get("swing_setup_v1") or {})
    event = setup.get("event") or {}
    narrative = setup.get("narrative") or {}
    context = ((getattr(signal, "ai_review_details", {}) or {}).get("swing_context") or {})
    signal_type = str(context.get("signal_type") or "")
    event_backed = signal_type == CATALYST_SWING
    narrative_backed = bool(
        narrative.get("accelerating") and narrative.get("direction") == "positive"
    )
    return {
        "event": event_backed,
        "narrative": narrative_backed,
        # Research/web is gap-driven, not a fixed candidate quota. Confirmed
        # catalyst swings get a research pass; clean technical continuations
        # avoid broad browsing unless a material context question remains.
        "research": bool(event_backed or context.get("research_required")),
        "final_review": True,
    }


def _agent_funnel(cfg: Any, conn: Any, *, run_id: int | None, job_name: str,
                  candidates: list[Any], news_reviews: list[dict[str, Any]],
                  quotes: dict[str, Any], report: dict[str, Any],
                  deadline_at: float | None = None) -> tuple[list[Any], dict[str, Any]]:
    """Run style-appropriate bounded review; no agent can create a candidate.

    Pure technical Swing never receives an invented catalyst. It must instead
    carry an explicit no-material-event state. Catalyst Swing receives both
    Research and Catalyst review, while unresolved context invokes bounded web
    enrichment and remains non-outbound unless deterministic context resolves.
    Every path requires the final grounded reviewer before notification.
    """
    if not candidates:
        return [], {"calls": 0, "filtered": [], "web_research_calls": 0}
    scheduled_event_deferred: list[Any] = []
    active_candidates: list[Any] = []
    for signal in candidates:
        context = (signal.ai_review_details or {}).get("swing_context") or {}
        calendar = context.get("calendar") or {}
        gate = str(context.get("gate_status") or "")
        if (gate in {CONTEXT_POST_EARNINGS_REVIEW, CONTEXT_BLOCKED}
                and str(calendar.get("status") or "").upper() == "AVAILABLE"):
            reason = str(calendar.get("reason") or "scheduled event requires recalculation")
            signal.action = "armed_watch"
            signal.ai_verdict = "watch"
            signal.ai_reason = reason
            signal.activation_allowed = False
            signal.ai_review_details.setdefault("decision_trace", {}).update({
                "run_id": run_id, "job_name": job_name,
                "final_action": "armed_watch",
                "agent_pipeline_status": "calendar_deferred",
                "required_stages": [],
                "calendar_gate": gate,
                "calendar_reason": reason,
            })
            scheduled_event_deferred.append(signal)
        else:
            active_candidates.append(signal)
    if not active_candidates:
        return scheduled_event_deferred, {
            "calls": 0, "filtered": [], "web_research_calls": 0,
            "web_pages_reviewed": 0, "web_evidence_added": 0,
            "pipeline_status": "calendar_deferred", "deadline_exceeded": False,
            "timeout_failures": 0, "circuit_open": False,
            "deferred_review": [{
                "ticker": signal.ticker,
                "reason": signal.ai_reason or "scheduled event requires recalculation",
            } for signal in scheduled_event_deferred],
            "elapsed_ms": 0,
        }
    runner = AgentRunner(cfg, conn, run_id=run_id, job_name=job_name)
    agent_started = time.perf_counter()
    deadline_seconds = max(float(_settings(cfg).get("agent_deadline_seconds", 420)), 30.0)
    agent_deadline_at = min(
        agent_started + deadline_seconds,
        deadline_at if deadline_at is not None else float("inf"),
    )
    deadline_hit = False
    timeout_failures = 0
    consecutive_timeout_failures = 0
    circuit_open = False
    calls = 0
    filtered: list[dict[str, Any]] = []
    deferred_review_rows: list[dict[str, Any]] = []
    briefs: dict[tuple[str, str], dict[str, Any]] = {}
    research_result: dict[str, Any] = {}
    fallback_web_calls = 0
    fallback_web_pages = 0
    fallback_web_evidence = 0
    requirements = {
        (signal.ticker.upper(), signal.mode): _swing_research_requirements(signal)
        for signal in active_candidates
    }
    settings = _settings(cfg)
    batch_size = max(int(settings.get("agent_batch_size", 2)), 1)
    final_reserve = min(
        max(float(settings.get("final_review_reserve_seconds", 90)), 30.0),
        deadline_seconds / 2,
    )
    research_deadline = agent_deadline_at - final_reserve
    current = list(active_candidates)
    spec_debate: dict[tuple[str, str], dict[str, Any]] = {}
    final_active = agents.active(cfg, "signal_review_agent")
    final_applied_keys: set[tuple[str, str]] = set()
    final_outcomes: dict[tuple[str, str], dict[str, Any]] = {}

    def review_group(group: list[Any]) -> list[Any]:
        """Final-review a group with bounded per-ticker truncation recovery."""
        nonlocal calls, deadline_hit, timeout_failures, consecutive_timeout_failures, circuit_open
        if not group or not final_active:
            return list(group)
        from services.agents.signal_review_agent import review_with_recovery
        reviewed: list[Any] = []
        rejected: set[tuple[str, str]] = set()
        for start in range(0, len(group), batch_size):
            if circuit_open or time.perf_counter() >= agent_deadline_at:
                deadline_hit = True
                break
            chunk = group[start:start + batch_size]
            kept, result = review_with_recovery(
                cfg, runner, chunk, report, news_reviews, briefs,
                spec_debate={
                    key: value for key, value in spec_debate.items()
                    if key[0] in {item.ticker.upper() for item in chunk}
                },
                request_timeout_seconds=float(settings.get(
                    "agent_request_timeout_seconds", 35
                )),
                deadline_at=agent_deadline_at,
                max_recovery_calls=int(settings.get("max_final_review_recovery_calls", 1)),
            )
            calls += int(result.get("calls") or 0)
            statuses = [
                str(result.get("status") or ""),
                str(result.get("initial_status") or ""),
                *(str(value) for value in result.get("retry_statuses") or []),
            ]
            if any(value.lower() in {"timeout", "timed_out"} for value in statuses):
                timeout_failures += 1
                consecutive_timeout_failures += 1
                if consecutive_timeout_failures >= max(int(settings.get("agent_max_timeout_failures", 2)), 1):
                    circuit_open = True
                    deadline_hit = True
            elif result.get("applied"):
                consecutive_timeout_failures = 0
            outcomes = result.get("outcomes") or {}
            final_outcomes.update(outcomes)
            if result.get("applied"):
                final_applied_keys.update(
                    (item.ticker.upper(), item.mode) for item in kept
                )
            kept_keys = {(item.ticker.upper(), item.mode) for item in kept}
            for item in chunk:
                key = (item.ticker.upper(), item.mode)
                if key not in kept_keys:
                    outcome = outcomes.get(key, {})
                    verdict = str(outcome.get("verdict") or "").lower()
                    if verdict in {"reject", "veto"}:
                        rejected.add(key)
                        filtered.append({
                            "ticker": item.ticker, "stage": "signal_review_agent",
                            "verdict": verdict,
                            "reason": outcome.get("reason") or "final reviewer rejected swing",
                        })
                    else:
                        status = next((value for value in statuses if value), "")
                        deferred_review_rows.append({
                            "ticker": item.ticker, "stage": "signal_review_agent",
                            "reason_code": (
                                "AGENT_TIMEOUT" if status.lower() in {"timeout", "timed_out"}
                                else "AGENT_REVIEW_INCOMPLETE"
                            ),
                            "reason": outcome.get("reason") or (
                                "final agent timed out before producing a review"
                                if status.lower() in {"timeout", "timed_out"}
                                else "final agent did not return a completed review"
                            ),
                        })
            reviewed.extend(kept)
        return [
            item for item in reviewed
            if (item.ticker.upper(), item.mode) not in rejected
        ]

    # Clean TECHNICAL_SWING candidates already completed news, analyst,
    # narrative and event-risk checks deterministically. Review them first so
    # expensive gap research on unrelated event candidates cannot starve the
    # whole scan and manufacture a false zero-signal day.
    clean_technical = [
        signal for signal in current
        if not requirements[(signal.ticker.upper(), signal.mode)]["research"]
    ]
    reviewed_clean = review_group(clean_technical)
    clean_keys = {(signal.ticker.upper(), signal.mode) for signal in clean_technical}
    reviewed_clean_keys = {(signal.ticker.upper(), signal.mode) for signal in reviewed_clean}
    current = [
        signal for signal in current
        if (signal.ticker.upper(), signal.mode) not in clean_keys
        or (signal.ticker.upper(), signal.mode) in reviewed_clean_keys
    ]
    research_active = agents.active(cfg, "research_agent")
    research_candidates = [
        signal for signal in current
        if requirements[(signal.ticker.upper(), signal.mode)]["research"]
    ]
    if research_candidates and research_active and not circuit_open and time.perf_counter() < research_deadline:
        from services.agents.research_agent import research
        research_result = research(
            cfg, conn, runner, research_candidates, report, news_reviews, quotes,
            process_all=True,
            deadline_at=research_deadline,
            request_timeout_seconds=float(settings.get(
                "research_request_timeout_seconds", 30
            )),
            max_timeout_retries=int(settings.get(
                "research_timeout_recovery_calls", 1
            )),
        )
        briefs = research_result.get("briefs") or {}
        calls += int(research_result.get("calls") or 0)
        deadline_hit = bool(deadline_hit or research_result.get("deadline_exceeded"))
        if research_result.get("deadline_exceeded"):
            circuit_open = True
        web_rows = report.get("_mexc_web_research", {}) or {}
        for signal in research_candidates:
            web = web_rows.get(signal.ticker.upper())
            if not web:
                continue
            context = signal.ai_review_details.setdefault("swing_context", {})
            context["web_research"] = dict(web)
            context["web_research"]["attempted"] = True

    # If the Research Agent is unavailable or its daily budget is exhausted,
    # the deterministic gap planner still gets one bounded gateway attempt.
    # This does not resolve the context gate by itself and cannot create a
    # signal; it only prevents an agent quota from silently disabling research.
    unresolved_web = report.setdefault("_mexc_web_research", {})
    for signal in research_candidates:
        key = (signal.ticker.upper(), signal.mode)
        context = signal.ai_review_details.get("swing_context") or {}
        requests_ = list(context.get("research_requests") or [])[:2]
        if not requests_ or key[0] in unresolved_web:
            continue
        if circuit_open or time.perf_counter() >= research_deadline:
            deadline_hit = True
            break
        from services import web_research_gateway
        analysis_ticker = str(signal.analysis_ticker or signal.ticker).upper()
        identity = db.global_discovery_security(conn, analysis_ticker) or {}
        evidence = db.opportunity_evidence(conn, analysis_ticker, limit=80)
        bundle = {
            "ticker": analysis_ticker,
            "company": identity.get("company_name") or analysis_ticker,
            "universe": identity,
            "evidence_registry": evidence,
            "valuation_context": {"company_metadata": {
                "longName": identity.get("company_name") or analysis_ticker,
            }},
            "research_completeness": {
                "score": 0,
                "gap_audit": list(context.get("critical_gaps") or []),
            },
            "deterministic_floor": "WATCH",
        }
        try:
            enrichment = web_research_gateway.gateway(cfg, conn).resolve_agent_requests(
                analysis_ticker, bundle, mode="MEXC_SPEC", requests_=requests_,
                as_of=_parse_timestamp(context.get("as_of")), requester="swing_gap_planner",
            )
        except Exception as exc:
            log.exception("bounded Swing web fallback failed for %s", analysis_ticker)
            enrichment = {
                "status": "WEB_RESEARCH_FAILED", "reason": str(exc),
                "evidence": [], "web_research_calls": 0, "pages_reviewed": 0,
            }
        row = {
            "analysis_ticker": analysis_ticker,
            "status": enrichment.get("status"),
            "questions": enrichment.get("questions") or [
                request.get("question") for request in requests_
            ],
            "resolved_fields": enrichment.get("resolved_fields") or [],
            "remaining_gaps": enrichment.get("remaining_gaps") or [
                field for request in requests_ for field in request.get("missing_fields") or []
            ],
            "evidence_ids": [
                item.get("evidence_id") for item in enrichment.get("evidence") or []
                if item.get("evidence_id")
            ],
            "attempted": True,
            "fallback_reason": (
                "research_agent_unavailable_or_incomplete" if key not in briefs
                else "deterministic_required_question"
            ),
        }
        unresolved_web[key[0]] = row
        signal.ai_review_details.setdefault("swing_context", {})["web_research"] = row
        fallback_web_calls += int(enrichment.get("web_research_calls") or 0)
        fallback_web_pages += int(enrichment.get("pages_reviewed") or 0)
        fallback_web_evidence += len(enrichment.get("evidence") or [])

    catalyst_batch_size = min(batch_size, 3)
    catalyst_active = agents.active(cfg, "speculative_catalyst_validator")
    event_candidates = [
        signal for signal in current
        if requirements[(signal.ticker.upper(), signal.mode)]["event"]
    ]
    rejected_keys: set[tuple[str, str]] = set()
    if event_candidates and catalyst_active:
        from services.agents.speculative_catalyst_validator import validate
        for start in range(0, len(event_candidates), catalyst_batch_size):
            if circuit_open or time.perf_counter() >= agent_deadline_at:
                deadline_hit = True
                break
            chunk = event_candidates[start:start + catalyst_batch_size]
            kept, result = validate(
                cfg, runner, chunk, report, news_reviews, briefs,
                request_timeout_seconds=float(settings.get(
                    "agent_request_timeout_seconds", 35
                )),
                deadline_at=agent_deadline_at,
            )
            calls += int(result.get("calls") or 0)
            spec_debate.update(result.get("outcomes") or {})
            unresolved = {
                str(ticker).upper()
                for ticker in result.get("unresolved_tickers") or []
            }
            kept_keys = {(item.ticker.upper(), item.mode) for item in kept}
            for item in chunk:
                key = (item.ticker.upper(), item.mode)
                if key not in kept_keys:
                    if item.ticker.upper() in unresolved:
                        continue
                    rejected_keys.add(key)
                    outcome = (result.get("outcomes") or {}).get(key, {})
                    filtered.append({
                        "ticker": item.ticker, "stage": "speculative_catalyst_validator",
                        "verdict": outcome.get("verdict"),
                        "reason": outcome.get("reason") or "catalyst validation rejected swing",
                    })
            rejected_keys.update(
                (item.ticker.upper(), item.mode) for item in chunk
                if item.ticker.upper() in unresolved
            )
            deferred_review_rows.extend({
                "ticker": ticker, "stage": "speculative_catalyst_validator",
                "reason_code": "AGENT_REVIEW_INCOMPLETE",
                "reason": "catalyst validation did not complete before deadline",
            } for ticker in unresolved)
        current = [
            signal for signal in current
            if (signal.ticker.upper(), signal.mode) not in rejected_keys
        ]

    remaining_final = [
        signal for signal in current
        if (signal.ticker.upper(), signal.mode) not in final_applied_keys
    ]
    if remaining_final and final_active and not circuit_open:
        reviewed_remaining = review_group(remaining_final)
        remaining_keys = {
            (signal.ticker.upper(), signal.mode) for signal in remaining_final
        }
        reviewed_keys = {
            (signal.ticker.upper(), signal.mode) for signal in reviewed_remaining
        }
        current = [
            signal for signal in current
            if (signal.ticker.upper(), signal.mode) not in remaining_keys
            or (signal.ticker.upper(), signal.mode) in reviewed_keys
        ]

    all_complete = True
    for signal in current:
        key = (signal.ticker.upper(), signal.mode)
        needed = requirements[key]
        final = final_outcomes.get(key) or {}
        candidate_complete = bool(
            (not needed["research"] or (research_active and key in briefs))
            and (not needed["event"] or (catalyst_active and key in spec_debate))
            and final_active and key in final_applied_keys
        )
        candidate_status = "applied" if candidate_complete else "partial"
        all_complete = bool(all_complete and candidate_complete)
        signal.action = "armed_watch"
        signal.ai_verdict = str(final.get("verdict") or signal.ai_verdict or "watch")
        signal.ai_reason = final.get("reason") or signal.ai_reason
        signal.ai_review_details.setdefault("decision_trace", {}).update({
            "run_id": run_id, "job_name": job_name,
            "final_action": "armed_watch", "agent_pipeline_status": candidate_status,
            "required_stages": [
                name for name, required in (
                    ("research_agent", needed["research"]),
                    ("speculative_catalyst_validator", needed["event"]),
                    ("signal_review_agent", True),
                ) if required
            ],
            "event_backed": needed["event"],
            "narrative_backed": needed["narrative"],
            "swing_signal_type": (
                (signal.ai_review_details.get("swing_context") or {}).get("signal_type")
            ),
            "context_gate": (
                (signal.ai_review_details.get("swing_context") or {}).get("gate_status")
            ),
        })
    if time.perf_counter() >= agent_deadline_at:
        deadline_hit = True
    pipeline_status = "applied" if current and all_complete else (
        "partial" if current else "empty"
    )
    returned = [*scheduled_event_deferred, *current]
    return returned, {
        "calls": calls, "filtered": filtered,
        "web_research_calls": (
            int(research_result.get("web_research_calls") or 0) + fallback_web_calls
        ),
        "web_pages_reviewed": (
            int(research_result.get("web_pages_reviewed") or 0) + fallback_web_pages
        ),
        "web_evidence_added": (
            int(research_result.get("web_evidence_added") or 0) + fallback_web_evidence
        ),
        "pipeline_status": (
            "calendar_deferred" if scheduled_event_deferred and not current else pipeline_status
        ),
        "deadline_exceeded": deadline_hit,
        "timeout_failures": timeout_failures,
        "consecutive_timeout_failures": consecutive_timeout_failures,
        "circuit_open": circuit_open,
        "deferred_review": [
            *[{
                "ticker": signal.ticker,
                "reason": signal.ai_reason or "scheduled event requires recalculation",
            } for signal in scheduled_event_deferred],
            *[{
                "ticker": signal.ticker,
                "reason": "required agent stages did not complete before the bounded deadline",
            }
              for signal in current
              if (signal.ticker.upper(), signal.mode) not in final_applied_keys
              or (
                  requirements[(signal.ticker.upper(), signal.mode)]["research"]
                  and (signal.ticker.upper(), signal.mode) not in briefs
              )],
            *deferred_review_rows,
        ],
        "elapsed_ms": round((time.perf_counter() - agent_started) * 1000),
    }


def render_watch(signal: Any, watch_id: int, *, origin: str) -> str:
    setup = (signal.ai_review_details or {}).get("swing_setup_v1") or {}
    event = setup.get("event") or {}
    narrative = setup.get("narrative") or {}
    context = (signal.ai_review_details or {}).get("swing_context") or {}
    signal_type = str(context.get("signal_type") or "UNRESOLVED_SWING")
    type_label = "CATALYST SWING" if signal_type == CATALYST_SWING else "TECHNICAL SWING"
    analyst = context.get("analyst_context") or {}
    web = context.get("web_research") or {}
    targets = list(signal.target_prices or [])
    preferred_rr = (signal.reward_risk_by_tier or {}).get("preferred") or {}
    preferred_text = (
        f"{float(setup.get('preferred_entry')):.2f}"
        if preferred_rr.get("status") == speculative_data_quality.PASS
        else "UNAVAILABLE (invalid live stop/target geometry)"
    )
    lines = [
        (f"🌊 MANUAL {type_label} WATCH" if origin == "MANUAL_SWING"
         else f"🌊 AUTO {type_label} WATCH"),
        str(signal.ticker),
        f"Underlying: {signal.analysis_ticker or signal.ticker}",
        f"Setup: {str(signal.setup_type or '').replace('_', ' ')}",
        f"Horizon: {signal.horizon}",
        f"Swing quality: {float(signal.score):.0f}/100",
        f"Reviewed confidence: {float(signal.confidence):.0f}/100",
        "Status: waiting for two closed 1h confirmations",
        "",
        "DAILY PLAN",
        f"Preferred zone: {preferred_text}",
        f"1h confirmation above: {float(setup.get('confirmation_entry')):.2f}",
        f"Structural stop: {float(signal.stop_price):.2f}",
        "Targets: " + ", ".join(f"{float(value):.2f}" for value in targets),
        f"Risk width: {float(setup.get('risk_pct')):.1f}%",
        f"Chase risk: {str(setup.get('chase_risk') or 'UNKNOWN').upper()}",
        "Volume/liquidity: informational only",
        "",
        "CONTEXT",
        f"Signal type: {signal_type}",
        f"Event gate: {context.get('event_gate') or 'UNAVAILABLE'}",
        f"Earnings: {context.get('earnings_label') or 'no scheduled earnings inside review horizon'}",
        f"Calendar: {(context.get('calendar') or {}).get('status') or 'UNAVAILABLE'}",
        f"Cause: {(context.get('cause_of_move') or {}).get('status') or 'UNAVAILABLE'}",
        f"Analyst/revisions: {analyst.get('status') or 'UNAVAILABLE'}",
        f"Web research: {web.get('status') or ('NOT NEEDED' if not context.get('research_required') else 'UNRESOLVED')}",
        f"Market regime: {signal.global_risk_regime or signal.market_regime or 'UNKNOWN'}",
        f"Event: {event.get('type') or 'none confirmed'}",
        f"Narrative: {'positive acceleration (hint only)' if narrative else 'none detected'}",
        f"Agent review: {((signal.ai_review_details or {}).get('decision_trace') or {}).get('agent_pipeline_status') or 'missing'}",
        f"Review reason: {signal.ai_reason or 'not supplied'}",
        "",
        "DECISION: SWING WATCH",
        f"Watch ID: {watch_id}",
        f"Conditional maximum after activation: up to ${float(signal.amount_usd or 0):.2f}",
        "Speculative sleeve capacity is rechecked at activation; this is not committed capital.",
        "No entry now. Manual confirmation required after SWING ENTRY READY.",
        "Automatic trade: NO",
    ]
    return "\n".join(lines)


def render_warm_watch(signal: Any, watch_id: int, *, origin: str) -> str:
    """Render a research-pending Swing observation without entry semantics."""
    details = signal.ai_review_details or {}
    trace = details.get("decision_trace") or {}
    setup = details.get("swing_setup_v1") or {}
    context = details.get("swing_context") or {}
    blockers = trace.get("warm_watch_reasons") or [
        "event and agent review are still pending",
    ]
    def price(value: Any) -> str:
        try:
            return f"{float(value):.2f}" if value is not None else "UNAVAILABLE"
        except (TypeError, ValueError):
            return "UNAVAILABLE"
    lines = [
        f"🔎 {origin} SPECULATIVE SWING WARM WATCH — {signal.ticker}",
        f"Setup: {signal.setup_type} · {str(setup.get('direction') or 'long').upper()}",
        f"Score: {float(signal.score or 0.0):.0f}/100 · Horizon: {signal.horizon}",
        f"Reference trigger: {price(signal.entry_tiers.get('confirmation') if signal.entry_tiers else signal.entry_price)}",
        f"Structural stop: {price(signal.stop_price)} · TP1: {price((signal.target_prices or [None])[0])}",
        "",
        "Not entry-ready. Pending:",
        *[f"• {reason}" for reason in blockers[:3]],
    ]
    earnings = context.get("earnings_label")
    if earnings:
        lines.append(f"• {earnings}")
    lines.extend([
        "",
        f"Watch ID: {watch_id}",
        "No entry and no capital commitment. A later reviewed scan must replace this with a validated Swing Watch.",
        "Manual confirmation remains required.",
    ])
    return "\n".join(lines)


def render_entry(row: Any, confirmation: dict[str, Any], plan: dict[str, Any]) -> str:
    conditions = armed_watch._conditions(row)
    validation = conditions.get("validation") or {}
    origin = str(validation.get("spec_origin") or "AUTO_SWING")
    context = validation.get("swing_context") or {}
    signal_type = str(context.get("signal_type") or "UNRESOLVED_SWING")
    type_label = "CATALYST SWING" if signal_type == CATALYST_SWING else "TECHNICAL SWING"
    headline = (
        f"🌊 MANUAL {type_label} ENTRY READY" if origin == "MANUAL_SWING"
        else f"🌊 AUTO {type_label} ENTRY READY"
    )
    targets = list(plan.get("targets") or [])
    return "\n".join([
        headline,
        str(row["ticker"]),
        f"Underlying: {validation.get('analysis_ticker') or row['ticker']}",
        f"Setup: {row['setup_type']}",
        f"Type: {signal_type}",
        f"Context gate: {context.get('gate_status') or 'UNAVAILABLE'}",
        "Confirmation: two closed underlying 1h candles through the swing trigger",
        f"Entry: {float(plan['entry']):.2f}",
        f"Stop: {float(plan['stop']):.2f}",
        "Targets: " + ", ".join(f"{float(value):.2f}" for value in targets),
        f"Live R:R to TP1: {float(plan['rr_tp1']):.2f}:1",
        f"1h trend: {str(confirmation.get('trend_1h') or 'UNKNOWN').upper()}",
        f"Trigger extension: {float(confirmation.get('extension_pct') or 0):.2f}%",
        "MEXC: execution venue only; verify contract price manually",
        "Volume/liquidity: informational only",
        "",
        "DECISION: SWING ENTRY READY",
        f"Planned amount: ${float(validation.get('planned_position_usd') or 0):.2f}",
        "Manual confirmation required. No trade was placed.",
    ])


def _recent_trigger_duplicate(conn: Any, signal: Any, *, now: datetime,
                              cooldown_days: int) -> bool:
    row = conn.execute(
        """SELECT * FROM armed_watch
           WHERE ticker=? AND mode='speculative' AND setup_type=? AND status='TRIGGERED'
           ORDER BY id DESC LIMIT 1""",
        (str(signal.ticker).upper(), str(signal.setup_type)),
    ).fetchone()
    if row is None:
        return False
    conditions = armed_watch._conditions(row)
    validation = conditions.get("validation") or {}
    old_fingerprint = str(validation.get("swing_setup_fingerprint") or "")
    new_fingerprint = str(
        (signal.ai_review_details or {}).get("swing_setup_fingerprint") or ""
    )
    if not old_fingerprint or old_fingerprint != new_fingerprint:
        return False
    try:
        triggered_at = datetime.fromisoformat(str(row["triggered_at"] or row["created_at"]))
        if triggered_at.tzinfo is None:
            triggered_at = triggered_at.replace(tzinfo=now.tzinfo)
        return now - triggered_at.astimezone(now.tzinfo) < timedelta(days=max(cooldown_days, 1))
    except (TypeError, ValueError):
        return True


def _existing_swing_watch_stage(conn: Any, signal: Any) -> str | None:
    """Read the stage which the next Swing upsert will replace, if any."""
    row = conn.execute(
        """SELECT conditions_json FROM armed_watch
           WHERE ticker=? AND mode='speculative' AND setup_type=?
             AND status IN ('WATCHING', 'EVENT_BLOCKED', 'LEVELS_STALE',
                            'READY_FOR_RECALCULATION', 'ACTIVE')
           ORDER BY id DESC LIMIT 1""",
        (str(signal.ticker).upper(), str(signal.setup_type)),
    ).fetchone()
    if row is None:
        return None
    try:
        conditions = json.loads(row["conditions_json"] or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    return str((conditions.get("validation") or {}).get("watch_stage") or "").upper() or None


def _scheduled_scan_already_running(conn: Any, *, now: datetime,
                                    stale_hours: float) -> dict[str, Any] | None:
    rows = conn.execute(
        """SELECT id, job_name, started_at FROM routine_runs
           WHERE status='running' AND job_name IN (?, ?)
           ORDER BY id DESC""",
        (AUTO_SCAN, PREMARKET_REFRESH),
    ).fetchall()
    current = now.astimezone(timezone.utc)
    for row in rows:
        try:
            started = datetime.fromisoformat(str(row["started_at"]))
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            # Legacy routine timestamps are host-local naive values. Taking
            # the absolute distance prevents the host UTC offset from making
            # a genuinely active row look as though it starts in the future.
            age = abs((current - started.astimezone(timezone.utc)).total_seconds()) / 3600.0
        except (TypeError, ValueError):
            age = 0.0
        if age <= max(stale_hours, 1.0):
            return {"run_id": int(row["id"]), "job_name": row["job_name"], "age_hours": age}
    return None


def run_scan(cfg: Any, conn: Any, provider: Any, *, send: bool = True,
             now: datetime | None = None, job_name: str = AUTO_SCAN,
             requested_underlyings: list[str] | None = None,
             origin: str = "AUTO_SWING", persist: bool = True,
             use_agents: bool = True) -> dict[str, Any]:
    from services import mode_lifecycle
    if mode_lifecycle.is_archived(cfg, "swing"):
        return mode_lifecycle.archived_result("swing", job_name=job_name)
    started = datetime.now(timezone.utc)
    scan_started = time.perf_counter()
    point = now or datetime.now(_ET)
    if point.tzinfo is None:
        point = point.replace(tzinfo=_ET)
    settings = _settings(cfg)
    scan_budget_seconds = float(settings.get(
        "manual_max_scan_seconds" if origin == "MANUAL_SWING" else "max_scan_seconds", 360
    ))
    scan_deadline_at = scan_started + max(scan_budget_seconds, 30.0)
    result: dict[str, Any] = {
        "job_name": job_name, "ok": True, "error": None,
        "tickers_scanned": 0, "candidates_built": 0, "agent_calls": 0,
        "web_research_calls": 0, "news_items": 0, "news_reviews": 0,
        "material_news_items": 0, "noise_news_items": 0,
        "narrative_candidates": 0, "event_backed_candidates": 0,
        "catalyst_swing_candidates": 0, "technical_swing_candidates": 0,
        "context_passed": 0, "context_research_required": 0, "context_blocked": 0,
        "context_post_earnings_review": 0,
        "analyst_context": {
            "available": 0, "no_coverage": 0,
            "data_degraded": 0, "provider_unavailable": 0,
        },
        "watched": [], "warm_watched": [], "research_pending": [], "rejected": [],
        "deferred_review": [], "outbound_suppressed": [], "outbound_eligible": 0,
        "agent_deadline_exceeded": False,
        "scan_deadline_exceeded": False,
        "daily_structure_deadline_exceeded": False,
        "daily_structure_deferred": 0,
        "agent_timeout_failures": 0,
        "agent_circuit_open": False,
        "agent_scheduled_deferred": 0, "research_queue_closed": 0,
        "calendar": {"status": "NOT_CHECKED", "checked": 0},
        "official_event_selection": {},
        "shadow_candidates": [],
        "telegram_sends": 0, "stage_durations_ms": {}, "automatic_trades": 0,
        "diagnostic_without_agents": not use_agents,
        "contracts_active": 0, "identity_blocked": 0,
    }
    run_id = None
    try:
        db.init_db(conn)
        # Swing WARM observations are intentionally durable and cannot
        # activate. They are promoted or invalidated by later Swing scans,
        # rather than being silently removed at the start of every run.
        result["retired_unreviewed_auto_watches"] = []
        if not settings.get("enabled", True):
            result["ok"] = False
            result["error"] = "speculative swing is disabled"
            return result
        if persist and not use_agents:
            raise ValueError("agent-free Swing scans are diagnostic dry-runs only")
        if persist and origin == "AUTO_SWING":
            active_scan = _scheduled_scan_already_running(
                conn, now=point,
                stale_hours=float(settings.get("scan_lock_stale_hours", 18.0)),
            )
            if active_scan:
                result["skipped"] = "another scheduled Swing scan is still running"
                result["active_scan"] = active_scan
                return result
        run_id = db.start_routine_run(conn, job_name)
        stage = time.perf_counter()
        mexc_stock_futures.refresh_universe(cfg, conn)
        active_contracts = db.active_mexc_stock_futures(conn)
        result["contracts_active"] = len({
            str(row.get("underlying_ticker") or "").upper() for row in active_contracts
        })
        rows = mexc_stock_futures.full_universe_rows(cfg, conn)
        result["identity_blocked"] = max(result["contracts_active"] - len(rows), 0)
        requested = {value.upper() for value in (requested_underlyings or [])}
        if requested:
            rows = [
                row for row in rows
                if str(row["underlying_ticker"]).upper() in requested
                or str(row["ticker"]).upper() in requested
            ]
        result["tickers_scanned"] = len(rows)
        result["stage_durations_ms"]["universe"] = round((time.perf_counter() - stage) * 1000)
        if not rows:
            result["error"] = "no matching active MEXC equity contracts"
            return result

        stage = time.perf_counter()
        underlyings = sorted({str(row["underlying_ticker"]).upper() for row in rows})
        retry_tickers = [
            ticker for ticker in research_watch_alerts.retry_underlyings(conn)
            if ticker in underlyings
        ]
        result["retry_queue_prioritized"] = retry_tickers
        quote_order = research_watch_alerts.prioritized_scan_order(
            underlyings, retry_tickers,
            rotation_seed=point.date().toordinal() * 137,
        )
        retry_rank = {ticker: rank for rank, ticker in enumerate(quote_order)}
        rows.sort(key=lambda row: retry_rank[str(row["underlying_ticker"]).upper()])
        quotes = provider.get_quotes(
            ["SPY", *quote_order], use_cache=True,
            deadline_seconds=float(settings.get("quote_stage_deadline_seconds", 90)),
        )
        benchmark_return = _number(_read(quotes.get("SPY"), "return_20d_pct"))
        result["stage_durations_ms"]["quotes"] = round((time.perf_counter() - stage) * 1000)

        stage = time.perf_counter()
        report = digest.build_digest(cfg, conn, provider, use_cache=True, use_valuation=False)
        market_regime = (report.get("market_regime") or {}).get("regime")
        primary_cfg = deepcopy(cfg.news_cfg)
        primary_providers = primary_cfg.setdefault("providers", {})
        primary_providers.setdefault("finnhub", {})["enabled"] = False
        primary_providers["yfinance_fallback"] = False
        # RSS is primary evidence, but a single stalled publisher must not
        # consume the whole premarket/manual Swing budget. Every configured
        # source is still attempted with a shorter bounded socket timeout.
        primary_providers.setdefault("primary_rss", {})["request_timeout_seconds"] = min(
            float(primary_providers.get("primary_rss", {}).get("request_timeout_seconds", 12)),
            float(settings.get("primary_news_request_timeout_seconds", 4)),
        )
        primary_cfg["top_n"] = max(len(underlyings) * 8, 1000)
        provider_status: dict[str, dict[str, Any]] = {}
        # News is a prerequisite for Swing context, but it must not consume the
        # entire bounded scan before the ticker-specific research/review stages
        # have a chance to run.  Both source passes share one budget and leave a
        # deterministic reserve for the agent funnel.
        news_budget_seconds = min(
            float(settings.get("news_total_stage_deadline_seconds", 75)),
            max(
                scan_deadline_at - time.perf_counter()
                - float(settings.get("news_agent_reserve_seconds", 120)),
                0.1,
            ),
        )
        news_deadline_at = time.perf_counter() + max(news_budget_seconds, 0.1)
        primary_news_budget = min(
            float(settings.get("primary_news_stage_deadline_seconds", 30)),
            max(news_deadline_at - time.perf_counter(), 0.1),
        )
        try:
            primary_news = news.run_pipeline(
                primary_cfg, underlyings, set(), set(),
                sector_of=cfg.sector_of, finnhub_api_key="",
                alpaca_cfg=cfg,
                provider_status=provider_status,
                deadline_seconds=primary_news_budget,
            )
            news.persist_provider_health(conn, provider_status)
        except Exception:
            log.exception("[%s] primary swing news fetch failed; event state is degraded", job_name)
            primary_news = []
        # Telegram is a fast discovery surface only. An explicit ticker hint
        # causes a targeted provider verification below; it can never become
        # a confirmed event or an entry by itself.
        try:
            telegram_hints = macro_watch.opportunity_news_documents(
                conn, now=point,
                lookback_minutes=int(cfg.macro_watch_cfg.get(
                    "opportunity_lookback_minutes", 180
                )),
            )
        except Exception:
            log.exception("[%s] Telegram speculative hint lookup failed", job_name)
            telegram_hints = []
        underlying_set = set(underlyings)
        telegram_items = [
            news.NewsItem(
                ticker=str(item.get("ticker") or "").upper(),
                headline=str(item.get("headline") or ""),
                url=str(item.get("url") or ""),
                source=str(item.get("source") or "Telegram"),
                published_at=str(item.get("published_at") or ""),
                source_tier="hint", ingest_provider="telegram_mtproto",
                freshness_status=str(item.get("freshness_status") or "fresh"),
                age_minutes=_number(item.get("age_minutes")),
            )
            for item in telegram_hints
            if str(item.get("ticker") or "").upper() in underlying_set
            and str(item.get("headline") or "").strip()
        ]
        if telegram_items:
            primary_news = news.dedupe([*primary_news, *telegram_items])
        result["telegram_hint_items"] = len(telegram_items)
        result["stage_durations_ms"]["primary_news_fetch"] = round(
            (time.perf_counter() - stage) * 1000
        )

        stage = time.perf_counter()
        prepared: dict[str, dict[str, Any]] = {}
        preliminary: dict[str, dict[str, Any]] = {}
        structure_budget_seconds = min(
            float(settings.get("daily_structure_stage_deadline_seconds", 60)),
            max(
                scan_deadline_at - time.perf_counter()
                - float(settings.get("post_structure_reserve_seconds", 150)),
                0.1,
            ),
        )
        structure_deadline_at = time.perf_counter() + max(structure_budget_seconds, 0.1)
        for index, row in enumerate(rows):
            if time.perf_counter() >= structure_deadline_at:
                result["daily_structure_deadline_exceeded"] = True
                result["daily_structure_deferred"] = len(rows) - index
                break
            ticker = str(row["ticker"]).upper()
            underlying = str(row["underlying_ticker"]).upper()
            quote = quotes.get(underlying)
            if quote is None or not bool(_read(quote, "ok", False)):
                result["rejected"].append({"ticker": ticker, "reason": "underlying quote unavailable"})
                continue
            quote_age = _number(_read(quote, "data_age_minutes"))
            max_quote_age = float(settings.get("max_daily_quote_age_minutes", 5760.0))
            if quote_age is None:
                result["rejected"].append({
                    "ticker": ticker,
                    "reason": "underlying quote timestamp unavailable",
                })
                continue
            if quote_age > max_quote_age:
                result["rejected"].append({
                    "ticker": ticker,
                    "reason": (
                        f"underlying daily quote is stale ({quote_age:.0f}m > "
                        f"{max_quote_age:.0f}m)"
                    ),
                })
                continue
            history = provider.get_ohlc_history(underlying, use_cache=True)
            if time.perf_counter() >= structure_deadline_at:
                result["daily_structure_deadline_exceeded"] = True
                result["daily_structure_deferred"] = len(rows) - index - 1
                break
            setup = evaluate_setup(
                quote, history, event=None,
                benchmark_return_pct=benchmark_return, market_regime=market_regime,
                settings=settings,
            )
            prepared[ticker] = {
                "row": row, "underlying": underlying, "quote": quote, "history": history,
            }
            if setup.get("eligible"):
                preliminary[ticker] = setup
        hint_underlyings = {
            str(_read(item, "ticker") or "").upper()
            for item in primary_news if _material_primary_hint(item, cfg.news_cfg)
        }
        material_event_lookback = max(int(settings.get("material_event_lookback_days", 21)), 1)
        cached_reviews = _fresh_cached_event_reviews(
            conn, set(underlyings), now=point,
            max_age_days=max(
                float(cfg.news_cfg.get("max_age_days", 5)), float(material_event_lookback),
            ),
        )
        cached_hint_underlyings = {
            str(review.get("ticker") or "").upper()
            for review in cached_reviews
            if str(review.get("event_strength") or "").lower() in {"medium", "high"}
            and str(review.get("event_type") or "").lower()
            not in {"", "noise", "unknown", "technical_setup"}
        }
        relevant_underlyings = {
            str(prepared[ticker]["underlying"]).upper() for ticker in preliminary
        } | hint_underlyings | cached_hint_underlyings
        result["stage_durations_ms"]["daily_structure"] = round(
            (time.perf_counter() - stage) * 1000
        )

        # An empty secondary feed cannot prove the absence of a corporate
        # event. Check the strongest preliminary setups against SEC/issuer IR
        # before allowing a technical-only Swing classification.
        official_status: dict[str, dict[str, Any]] = {}
        official_news: list[news.NewsItem] = []
        official_limit = max(int(settings.get("official_event_checks_per_scan", 8)), 1)
        official_targets = _official_event_targets(
            preliminary, prepared, limit=official_limit,
            priority_slots=int(settings.get("official_event_priority_slots", 4)),
            now=point, job_name=job_name,
        )
        result["official_event_selection"] = {
            "limit": official_limit,
            "priority_slots": min(
                max(int(settings.get("official_event_priority_slots", 4)), 0), official_limit,
            ),
            "targets": official_targets,
        }
        if official_targets and time.perf_counter() < news_deadline_at:
            try:
                official_result = company_ir.refresh_triggered(
                    cfg, conn, official_targets, as_of=point,
                    persist=persist, include_sec=True,
                )
                official_news = _official_document_news(
                    list(official_result.get("documents") or []), now=point,
                    max_age_days=material_event_lookback,
                )
                checked: list[str] = []
                degraded = False
                results_by_ticker = official_result.get("results") or {}
                for symbol in official_targets:
                    state = results_by_ticker.get(str(symbol).upper()) or {}
                    statuses = {str(state.get(name) or "UNKNOWN").upper()
                                for name in ("sec", "ir")}
                    if statuses & {"AVAILABLE", "AVAILABLE_WITH_GAPS", "NO_DOCUMENTS",
                                   "NO_RECENT_DOCUMENTS"}:
                        checked.append(str(symbol).upper())
                    if statuses <= {"PROVIDER_UNAVAILABLE", "UNKNOWN"}:
                        degraded = True
                official_status["official_ir_sec"] = {
                    "status": "DEGRADED" if degraded else "OK",
                    "company_tickers_checked": checked,
                    "tickers_with_items": sorted({item.ticker for item in official_news}),
                    "documents": len(official_news),
                }
            except Exception as exc:
                log.exception("[%s] official Swing event check failed", job_name)
                official_status["official_ir_sec"] = {
                    "status": "DEGRADED", "company_tickers_checked": [],
                    "tickers_with_items": [], "error": str(exc),
                }

        stage = time.perf_counter()
        targeted_news = []
        targeted_status: dict[str, dict[str, Any]] = {}
        if relevant_underlyings:
            targeted_cfg = deepcopy(cfg.news_cfg)
            targeted_providers = targeted_cfg.setdefault("providers", {})
            targeted_providers.setdefault("primary_rss", {})["enabled"] = False
            targeted_providers.setdefault("finnhub", {})["request_timeout_seconds"] = min(
                float(targeted_providers.get("finnhub", {}).get("request_timeout_seconds", 12)),
                float(settings.get("targeted_news_request_timeout_seconds", 6)),
            )
            # A Swing plan can remain live for up to 20 trading days. A
            # material company event inside that horizon must remain visible;
            # the default two-day headline window is not sufficient evidence
            # of its absence.
            targeted_providers.setdefault("finnhub", {})["lookback_days"] = max(
                int(targeted_providers.get("finnhub", {}).get("lookback_days", 2)),
                material_event_lookback,
            )
            targeted_cfg["max_age_days"] = max(
                float(targeted_cfg.get("max_age_days", 5)), float(material_event_lookback),
            )
            targeted_cfg["top_n"] = max(len(relevant_underlyings) * 8, 35)
            targeted_news_budget = min(
                float(settings.get("targeted_news_stage_deadline_seconds", 45)),
                max(news_deadline_at - time.perf_counter(), 0.1),
            )
            try:
                targeted_news = news.run_pipeline(
                    targeted_cfg, sorted(relevant_underlyings), set(), set(),
                    sector_of=cfg.sector_of, finnhub_api_key=cfg.finnhub_api_key,
                    alpaca_cfg=cfg,
                    provider_status=targeted_status,
                    deadline_seconds=targeted_news_budget,
                )
                news.persist_provider_health(conn, targeted_status)
            except Exception:
                log.exception("[%s] targeted swing news fetch failed", job_name)
        raw_news = news.dedupe([*primary_news, *targeted_news, *official_news])
        result["news_items"] = len(raw_news)
        all_news_payload = [
            item.as_dict() for item in raw_news
            if str(item.ticker).upper() in relevant_underlyings
        ]
        news_payload, news_triage = _triage_swing_news(all_news_payload, cfg.news_cfg)
        result["material_news_items"] = len(news_payload)
        result["noise_news_items"] = max(len(all_news_payload) - len(news_payload), 0)
        classified = (
            agents.classify_news(
                cfg, conn, run_id=run_id, job_name=job_name,
                news_items=news_payload, process_all=True, bounded=True,
                request_timeout_seconds=float(settings.get("news_agent_request_timeout_seconds", 30)),
                deadline_seconds=min(
                    float(settings.get("news_stage_deadline_seconds", 90)),
                    max(scan_deadline_at - time.perf_counter(), 0.1),
                ),
                max_timeout_failures=int(settings.get("news_agent_max_timeout_failures", 2)),
            )
            if use_agents else {"status": "diagnostic", "reviews": [], "calls": 0}
        )
        news_calls = int(classified.get("calls") or 0)
        result["agent_calls"] += news_calls
        news_reviews = mexc_stock_futures.alias_underlying_news(
            cfg, conn, [str(row["ticker"]).upper() for row in rows],
            list(cached_reviews) + list(classified.get("reviews") or []),
        )
        result["news_reviews"] = len(news_reviews)
        events = mexc_spec_routine._event_features_from_news(
            news_reviews, strict_confirmation=True,
        )
        unresolved_news_tickers = {
            str(ticker).upper() for ticker in classified.get("unresolved_tickers") or []
        }
        narrative_underlyings = public_narrative.active_mention_tickers(
            conn, relevant_underlyings, cfg.public_narrative_cfg, now=point,
        )
        narratives = public_narrative.scan_narrative(
            cfg, conn, narrative_underlyings, now=point, persist=persist,
        ) if narrative_underlyings else {}
        result["narrative_candidates"] = len(narratives)
        raw_news_by_underlying: dict[str, list[dict[str, Any]]] = {}
        for item in raw_news:
            underlying_key = str(_read(item, "ticker") or "").upper()
            if not underlying_key:
                continue
            raw_news_by_underlying.setdefault(underlying_key, []).append({
                key: _read(item, key) for key in (
                    "headline", "source", "source_tier", "published_at", "url",
                    "freshness_status", "relevance",
                ) if _read(item, key) not in {None, ""}
            })
        classified_underlyings = {
            str(review.get("ticker") or "").upper()
            for review in (list(cached_reviews) + list(classified.get("reviews") or []))
        }
        result["stage_durations_ms"]["targeted_news_and_classify"] = round(
            (time.perf_counter() - stage) * 1000
        )

        stage = time.perf_counter()
        preliminary_underlyings = [
            str(prepared[ticker]["underlying"]).upper() for ticker in preliminary
        ]
        calendar_risks: dict[str, dict[str, Any]] = {}
        refresh_calendar = bool(settings.get("calendar_refresh_on_scan", True)) and (
            persist or bool(requested_underlyings)
        )
        if preliminary_underlyings and refresh_calendar:
            try:
                result["calendar"] = event_calendar.refresh(
                    cfg, conn, preliminary_underlyings,
                    priority_tickers=preliminary_underlyings, now=point,
                )
                for underlying in preliminary_underlyings:
                    calendar_risks[underlying] = event_calendar.risk_for_ticker(
                        cfg, conn, underlying, "speculative", now=point,
                    )
            except Exception as exc:
                log.exception("[%s] swing event-calendar refresh failed", job_name)
                result["calendar"] = {
                    "status": "UNAVAILABLE", "checked": 0, "error": str(exc),
                }
                calendar_risks = {
                    underlying: {
                        "calendar_status": "UNAVAILABLE", "calendar_fresh": False,
                        "hard_block": False, "reason": "event calendar refresh failed",
                        "events": [], "event_policy": {},
                    } for underlying in preliminary_underlyings
                }
        revision_states = _load_revision_contexts(
            cfg, conn, preliminary_underlyings, quotes,
            list(cached_reviews) + list(classified.get("reviews") or []),
            now=point, persist=persist,
        ) if preliminary_underlyings else {}
        result["stage_durations_ms"]["analyst_and_estimate_context"] = round(
            (time.perf_counter() - stage) * 1000
        )

        stage = time.perf_counter()
        candidates = []
        for ticker, context in prepared.items():
            underlying = str(context["underlying"])
            setup = preliminary.get(ticker)
            event = events.get(ticker)
            if event is not None:
                setup = evaluate_setup(
                    context["quote"], context["history"], event=event,
                    benchmark_return_pct=benchmark_return, market_regime=market_regime,
                    settings=settings,
                )
            if not setup or not setup.get("eligible"):
                reason = (setup or {}).get("reason") or "no supported daily swing structure"
                result["rejected"].append({"ticker": ticker, "reason": reason})
                continue
            setup["narrative"] = narratives.get(underlying) or {}
            raw_headlines = raw_news_by_underlying.get(underlying.upper()) or []
            triage_counts = news_triage.get(underlying.upper()) or {"material": 0, "noise": 0}
            headline_classification_missing = bool(
                triage_counts["material"]
                and underlying.upper() not in classified_underlyings
                and str(classified.get("status") or "").lower() not in {"no_items", "cached"}
            )
            setup["news_classification"] = {
                "status": str(classified.get("status") or "unknown"),
                "complete": (
                    underlying.upper() not in unresolved_news_tickers
                    and not headline_classification_missing
                ),
                "blocked": (
                    underlying.upper() in unresolved_news_tickers
                    or headline_classification_missing
                ),
                "raw_headline_count": len(raw_headlines),
                "material_headline_count": triage_counts["material"],
                "noise_headline_count": triage_counts["noise"],
            }
            context_packet = _build_context_packet(
                ticker=ticker, underlying=underlying, event=event,
                narrative=setup["narrative"],
                news_classification=setup["news_classification"],
                news_provider=_news_provider_state(
                    underlying, official_status, provider_status, targeted_status,
                ),
                revision_state=revision_states.get(underlying.upper()),
                raw_headlines=raw_headlines, now=point,
                analyst_catalyst_max_age_days=float(
                    settings.get("analyst_catalyst_max_age_days", 7.0)
                ),
                calendar_risk=calendar_risks.get(underlying),
                pre_earnings_review_trading_days=int(
                    settings.get("pre_earnings_review_trading_days", 20)
                ),
                expected_horizon_days=_number(setup.get("expected_days_to_tp1")),
                pre_earnings_buffer_trading_days=int(
                    settings.get("pre_earnings_buffer_trading_days", 2)
                ),
            )
            context_packet["expected_days_to_tp1"] = _number(
                setup.get("expected_days_to_tp1")
            )
            setup["context_packet"] = context_packet
            setup["signal_type"] = context_packet.get("signal_type")
            analyst_status = str(
                (context_packet.get("analyst_context") or {}).get("status")
                or "PROVIDER_UNAVAILABLE"
            ).lower()
            analyst_key = {
                "available": "available", "no_analyst_coverage": "no_coverage",
                "data_degraded": "data_degraded",
            }.get(analyst_status, "provider_unavailable")
            result["analyst_context"][analyst_key] += 1
            if context_packet.get("gate_status") == CONTEXT_PASS:
                result["context_passed"] += 1
            elif context_packet.get("gate_status") == CONTEXT_RESEARCH_REQUIRED:
                result["context_research_required"] += 1
            elif context_packet.get("gate_status") == CONTEXT_BLOCKED:
                result["context_blocked"] += 1
            elif context_packet.get("gate_status") == CONTEXT_POST_EARNINGS_REVIEW:
                result["context_post_earnings_review"] += 1
            classification = _canonical_classification(cfg, conn, underlying)
            setup["issuer_classification"] = classification
            execution_quality = mexc_stock_futures.fetch_execution_quality(
                cfg, ticker, underlying_price=float(setup["price"]), now=point
            )
            setup = _attach_mexc_execution(setup, quality=execution_quality)
            if not setup.get("eligible"):
                result["rejected"].append({
                    "ticker": ticker,
                    "reason": f"MEXC execution normalization failed: {setup.get('reason')}",
                })
                continue
            candidates.append(_build_signal(
                cfg, conn, ticker=ticker, underlying=underlying,
                quote=context["quote"], setup=setup,
                sector=classification.get("sector"), origin=origin,
            ))
        result["candidates_built"] = len(candidates)
        result["event_backed_candidates"] = sum(
            _swing_research_requirements(signal)["event"]
            for signal in candidates
        )
        result["catalyst_swing_candidates"] = sum(
            str((signal.ai_review_details.get("swing_context") or {}).get("signal_type"))
            == CATALYST_SWING for signal in candidates
        )
        result["technical_swing_candidates"] = sum(
            str((signal.ai_review_details.get("swing_context") or {}).get("signal_type"))
            == TECHNICAL_SWING for signal in candidates
        )
        result["stage_durations_ms"]["candidate_build"] = round(
            (time.perf_counter() - stage) * 1000
        )

        policy = global_market_risk.latest_policy(conn, cfg)
        for signal in candidates:
            global_market_risk.apply_signal_policy(signal, policy)
            _apply_swing_global_confidence(signal, policy, settings)

        candidate_pool = list(candidates)
        retry_rank = {
            ticker: index for index, ticker in enumerate(result.get("retry_queue_prioritized") or [])
        }
        ordered_for_agents = sorted(
            candidates,
            key=lambda signal: (
                str(signal.analysis_ticker or "").upper() not in retry_rank,
                retry_rank.get(str(signal.analysis_ticker or "").upper(), 10_000),
                -float(signal.score or 0.0),
            ),
        )
        agent_limit = max(int(settings.get("agent_candidate_limit", 8) or 8), 1)
        agent_candidates = ordered_for_agents[:agent_limit]
        scheduled_deferred = ordered_for_agents[agent_limit:]
        result["agent_scheduled_deferred"] = len(scheduled_deferred)
        stage = time.perf_counter()
        candidates, funnel = (
            _agent_funnel(
                cfg, conn, run_id=run_id, job_name=job_name, candidates=agent_candidates,
                news_reviews=news_reviews, quotes=quotes, report=report,
                deadline_at=scan_deadline_at,
            )
            if use_agents else (
                candidates,
                {"calls": 0, "filtered": [], "web_research_calls": 0,
                 "pipeline_status": "diagnostic_without_agents"},
            )
        )
        result["agent_calls"] += int(funnel.get("calls") or 0)
        result["web_research_calls"] = int(funnel.get("web_research_calls") or 0)
        result["agent_deadline_exceeded"] = bool(funnel.get("deadline_exceeded"))
        result["scan_deadline_exceeded"] = bool(time.perf_counter() >= scan_deadline_at)
        result["agent_timeout_failures"] = int(funnel.get("timeout_failures") or 0)
        result["agent_circuit_open"] = bool(funnel.get("circuit_open"))
        result["rejected"].extend(funnel.get("filtered") or [])
        result["deferred_review"].extend(funnel.get("deferred_review") or [])
        result["deferred_review"].extend({
            "ticker": signal.ticker, "stage": "scheduled_agent_queue",
            "reason": "scheduled for rotating Swing deep review",
        } for signal in scheduled_deferred)
        if persist:
            result["research_queue_closed"] = _mark_auto_research_reviewed(
                conn, candidates,
            )
        result["stage_durations_ms"]["agents"] = round((time.perf_counter() - stage) * 1000)

        outbound = _outbound_selection(candidates, prepared, settings)
        result["outbound_eligible"] = sum(
            bool(row.get("eligible")) for row in outbound.values()
        )
        warm_candidates = _warm_watch_selection(
            candidate_pool, reviewed=candidates, funnel=funnel, settings=settings,
            run_id=run_id, job_name=job_name,
        )
        for signal in candidates:
            outbound_row = outbound.get(str(signal.ticker).upper()) or {
                "eligible": False, "reason": "outbound review status unavailable",
            }
            if outbound_row.get("eligible"):
                continue
            reason = str(outbound_row.get("reason") or "outbound quality gate failed")
            reason_code = str(outbound_row.get("reason_code") or _outbound_reason_code(reason))
            setup = (signal.ai_review_details or {}).get("swing_setup_v1") or {}
            shadow = {
                "ticker": signal.ticker,
                "underlying": signal.analysis_ticker,
                "setup": signal.setup_type,
                "score": float(signal.score or 0.0),
                "confidence": float(signal.confidence or 0.0),
                "reason_code": reason_code,
                "reason": reason,
            }
            result["shadow_candidates"].append(shadow)
            if persist:
                fingerprint = hashlib.sha256(json.dumps({
                    "ticker": signal.ticker, "setup": signal.setup_type,
                    "setup_fingerprint": (signal.ai_review_details or {}).get("swing_setup_fingerprint"),
                    "reason_code": reason_code,
                }, sort_keys=True, default=str).encode()).hexdigest()
                db.save_speculative_shadow_candidate(conn, {
                    "run_id": run_id, "job_name": job_name,
                    "ticker": signal.ticker, "underlying_ticker": signal.analysis_ticker,
                    "setup_type": signal.setup_type, "score": signal.score,
                    "confidence": signal.confidence, "reason_code": reason_code,
                    "reason": reason,
                    "details": {
                        "context_gate": (signal.ai_review_details or {}).get("swing_context", {}).get("gate_status"),
                        "event_gate": (signal.ai_review_details or {}).get("swing_context", {}).get("event_gate"),
                        "critical_gaps": (signal.ai_review_details or {}).get("swing_context", {}).get("critical_gaps") or [],
                        "calendar": (signal.ai_review_details or {}).get("swing_context", {}).get("calendar") or {},
                        "news_provider": (signal.ai_review_details or {}).get("swing_context", {}).get("news_provider") or {},
                        "cause_of_move": (signal.ai_review_details or {}).get("swing_context", {}).get("cause_of_move") or {},
                        "review_reason": signal.ai_reason,
                        "review_confidence": (signal.ai_review_details or {}).get("review_confidence"),
                        "expected_days_to_tp1": setup.get("expected_days_to_tp1"),
                    },
                    "fingerprint": fingerprint,
                })
            target = (
                result["deferred_review"]
                if "deferred" in reason or "human research" in reason
                else result["outbound_suppressed"]
            )
            target.append({
                "ticker": signal.ticker, "watch_id": None, "reason": reason,
            })

        if persist:
            # High-recall discovery is retained in both the audit trail and a
            # non-activatable WARM Armed Watch. A WARM row cannot trigger;
            # only a later reviewed scan may replace its contract.
            for signal in warm_candidates:
                _retain_auto_research_pending(
                    conn, signal, run_id=run_id, job_name=job_name, result=result,
                )
            live_signals: list[Any] = []
            seen_live: set[tuple[str, str, str]] = set()
            for signal in [*candidates, *warm_candidates]:
                key = (
                    str(signal.ticker).upper(), str(signal.mode).lower(),
                    str(signal.setup_type or ""),
                )
                if key not in seen_live:
                    seen_live.add(key)
                    live_signals.append(signal)
            stage = time.perf_counter()
            for signal in live_signals:
                warm_watch = str((signal.ai_review_details or {}).get(
                    "watch_stage"
                ) or "").upper() == "WARM"
                outbound_row = outbound.get(str(signal.ticker).upper()) or {
                    "eligible": False, "reason": "outbound review status unavailable",
                }
                if not warm_watch and not outbound_row.get("eligible"):
                    # Internal research candidates are observable in this run,
                    # but only fully reviewed outbound ideas become live watches.
                    continue
                if _recent_trigger_duplicate(
                    conn, signal, now=point,
                    cooldown_days=int(settings.get("rearm_cooldown_days", 5)),
                ):
                    result["rejected"].append({
                        "ticker": signal.ticker,
                        "reason": "identical Swing setup already triggered inside rearm cooldown",
                    })
                    continue
                previous_stage = _existing_swing_watch_stage(conn, signal)
                outcome = armed_watch.sync_signal(cfg, conn, signal, created_at=point)
                if outcome is None:
                    result["rejected"].append({
                        "ticker": signal.ticker, "reason": "swing watch failed persistence safety contract",
                    })
                    continue
                watch_id, is_new = outcome
                promoted = bool(previous_stage == "WARM" and not warm_watch)
                result["watched"].append({
                    "ticker": signal.ticker, "watch_id": watch_id, "new": is_new,
                    "score": signal.score, "setup": signal.setup_type,
                    "promoted": promoted,
                    "outbound_eligible": bool(
                        (outbound.get(str(signal.ticker).upper()) or {}).get("eligible")
                    ),
                })
                if warm_watch:
                    result["warm_watched"].append({
                        "ticker": signal.ticker, "watch_id": watch_id, "new": is_new,
                        "score": signal.score, "setup": signal.setup_type,
                    })
                elif outbound_row.get("eligible"):
                    text = render_watch(signal, watch_id, origin=origin)
                    setup_fingerprint = str(
                        (signal.ai_review_details or {}).get("swing_setup_fingerprint") or "current"
                    )
                    alert_id, alert_new = db.add_portfolio_alert(conn, {
                        "created_at": point.isoformat(timespec="seconds"),
                        "category": (
                            f"MANUAL_{str((signal.ai_review_details.get('swing_context') or {}).get('signal_type') or 'SWING')}_WATCH"
                            if origin == "MANUAL_SWING" else
                            f"AUTO_{str((signal.ai_review_details.get('swing_context') or {}).get('signal_type') or 'SWING')}_WATCH"
                        ),
                        "ticker": signal.ticker, "sector": signal.sector,
                        "severity": "MEDIUM", "title": "SPECULATIVE SWING WATCH",
                        "message": text, "action": "Wait for swing entry confirmation",
                        "fingerprint": (
                            f"swing_watch_reviewed:{watch_id}:{setup_fingerprint}"
                        ),
                        "source_id": watch_id,
                    })
                    if alert_new and send and cfg.is_telegram_ready():
                        if digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, text):
                            db.mark_portfolio_alert_sent(conn, alert_id)
                            result["telegram_sends"] += 1
            result["stage_durations_ms"]["routing"] = round((time.perf_counter() - stage) * 1000)
            if bool(settings.get("warm_watch_send_telegram", False)):
                result["telegram_sends"] += research_watch_alerts.send_digest(
                    cfg, conn, warm_candidates, lane="SWING", job_name=job_name,
                    send=send, limit=int(settings.get("warm_watch_digest_limit", 3)),
                )
        else:
            result["candidates"] = [
                {
                    "ticker": signal.ticker, "underlying": signal.analysis_ticker,
                    "score": signal.score, "confidence": signal.confidence,
                    "setup": signal.setup_type,
                    "signal_type": (signal.ai_review_details.get("swing_context") or {}).get(
                        "signal_type"
                    ),
                    "context_gate": (signal.ai_review_details.get("swing_context") or {}).get(
                        "gate_status"
                    ),
                    "event_gate": (signal.ai_review_details.get("swing_context") or {}).get(
                        "event_gate"
                    ),
                    "analyst_status": ((signal.ai_review_details.get("swing_context") or {}).get(
                        "analyst_context"
                    ) or {}).get("status"),
                    "entry": signal.entry_tiers.get("confirmation"),
                    "stop": signal.stop_price, "targets": signal.target_prices,
                    "agent_status": ((signal.ai_review_details.get("decision_trace") or {}).get("agent_pipeline_status")),
                    "event_backed": _swing_research_requirements(signal)["event"],
                    "narrative_backed": bool(
                        ((signal.ai_review_details or {}).get("swing_setup_v1") or {}).get("narrative")
                    ),
                    "outbound": outbound.get(str(signal.ticker).upper()),
                    "outbound_reason_code": (outbound.get(str(signal.ticker).upper()) or {}).get(
                        "reason_code"
                    ),
                }
                for signal in candidates
            ]
    except Exception as exc:
        log.exception("[%s] swing scan failed", job_name)
        result["ok"] = False
        result["error"] = str(exc)
    finally:
        if run_id is not None:
            db.finish_routine_run(
                conn, run_id, status="ok" if result["ok"] else "error",
                error=result.get("error"), candidates_count=result["tickers_scanned"],
                signals_generated_count=result["candidates_built"],
                signals_sent_count=result["telegram_sends"], ai_used=bool(result["agent_calls"]),
                payload_json=json.dumps(
                    _scan_audit_payload(result), ensure_ascii=False, default=str
                ),
            )
        _record_health(conn, job_name, started, result)
    return result


def _scan_audit_payload(result: dict[str, Any]) -> dict[str, Any]:
    """Durable per-ticker explanation for Swing scans, including zero days."""
    rows = [
        *(result.get("rejected") or []),
        *(result.get("deferred_review") or []),
        *(result.get("outbound_suppressed") or []),
        *(result.get("quarantined") or []),
    ]
    reasons = Counter(
        mexc_spec_routine._reason_bucket(row.get("reason")) for row in rows
    )
    return {
        key: result.get(key) for key in (
            "job_name", "tickers_scanned", "candidates_built",
            "context_passed", "context_research_required", "context_blocked",
            "context_post_earnings_review",
            "event_backed_candidates", "catalyst_swing_candidates",
            "technical_swing_candidates", "outbound_eligible",
            "agent_calls", "web_research_calls", "agent_deadline_exceeded",
            "scan_deadline_exceeded", "daily_structure_deadline_exceeded",
            "daily_structure_deferred", "agent_timeout_failures", "agent_circuit_open",
            "agent_scheduled_deferred", "research_queue_closed",
            "official_event_selection", "stage_durations_ms",
        )
    } | {
        "watched": result.get("watched") or [],
        "warm_watched": result.get("warm_watched") or [],
        "research_pending": result.get("research_pending") or [],
        "rejected": result.get("rejected") or [],
        "deferred_review": result.get("deferred_review") or [],
        "outbound_suppressed": result.get("outbound_suppressed") or [],
        "quarantined": result.get("quarantined") or [],
        "shadow_candidates": result.get("shadow_candidates") or [],
        "rejection_reason_counts": dict(reasons.most_common()),
    }


def _is_swing_row(row: Any) -> bool:
    conditions = armed_watch._conditions(row)
    validation = conditions.get("validation") or {}
    return str(validation.get("spec_style") or "").upper() == STYLE


def _current_news_block(conn: Any, underlying: str) -> str | None:
    from services import agent_storage
    for review in agent_storage.recent_news_reviews(conn, underlying, limit=20):
        event_type = str(review.get("event_type") or "").lower()
        strength = str(review.get("event_strength") or "").lower()
        sentiment = str(review.get("sentiment") or "").lower()
        if event_type in _NEGATIVE_EVENTS and strength in {"medium", "high"}:
            return f"new material negative event: {event_type}"
        if sentiment == "negative" and strength == "high":
            return f"new high-strength negative news: {event_type or 'unknown event'}"
    return None


def _refresh_entry_news(cfg: Any, conn: Any, *, underlying: str, ticker: str,
                        now: datetime) -> dict[str, Any]:
    """Run one bounded event-safety refresh only after technical confirmation."""
    provider_status: dict[str, dict[str, Any]] = {}
    try:
        items = news.run_pipeline(
            cfg.news_cfg, [underlying], set(), {underlying},
            sector_of=cfg.sector_of, now=now.astimezone(_ET),
            finnhub_api_key=cfg.finnhub_api_key,
            alpaca_cfg=cfg,
            provider_status=provider_status,
        )
        news.persist_provider_health(conn, provider_status)
    except Exception as exc:
        log.exception("fresh swing event check failed for %s", underlying)
        return {
            "status": "PROVIDER_UNAVAILABLE", "blocked": True,
            "reason": f"fresh event check unavailable: {exc}",
            "calls": 0, "items": 0,
        }
    coverage = _news_provider_state(underlying, provider_status)
    if not items and not coverage.get("absence_can_be_proven"):
        return {
            "status": "PROVIDER_UNAVAILABLE", "blocked": True,
            "reason": "fresh event check lacks ticker-specific source coverage",
            "calls": 0, "items": len(items),
        }
    payload = [item.as_dict() for item in items]
    classified = agents.classify_news(
        cfg, conn, run_id=None, job_name=f"{MONITOR}_event_check",
        news_items=payload, process_all=True, bounded=True,
        request_timeout_seconds=float(_settings(cfg).get("news_agent_request_timeout_seconds", 30)),
        deadline_seconds=float(_settings(cfg).get("news_stage_deadline_seconds", 60)),
        max_timeout_failures=int(_settings(cfg).get("news_agent_max_timeout_failures", 2)),
    )
    source_reviews = list(classified.get("reviews") or [])
    if payload and (
        str(classified.get("status") or "").lower() not in {"applied", "cached"}
        or len(source_reviews) < len(payload)
    ):
        return {
            "status": "CLASSIFICATION_UNAVAILABLE", "blocked": True,
            "reason": "fresh headline exists but event classification is incomplete",
            "calls": int(classified.get("calls") or 0), "items": len(payload),
        }
    reviews = mexc_stock_futures.alias_underlying_news(
        cfg, conn, [ticker], source_reviews
    )
    event = mexc_spec_routine._event_features_from_news(reviews).get(ticker)
    event_read = _event_state(event)
    if event_read.get("blocked"):
        return {
            "status": "EVENT_BLOCKED", "blocked": True,
            "reason": f"fresh material negative event: {event_read.get('type')}",
            "calls": int(classified.get("calls") or 0), "items": len(payload),
            "event": event_read,
        }
    return {
        "status": "PASS", "blocked": False, "reason": None,
        "calls": int(classified.get("calls") or 0), "items": len(payload),
        "event": event_read if event_read.get("type") else None,
    }


def _capacity_block(cfg: Any, conn: Any, amount: float) -> str | None:
    if amount <= 0:
        return "planned speculative amount is zero"
    book, count, spec_value = _portfolio_cost_state(conn)
    violations = speculative.check_add(
        book, count, spec_value, amount, high_conviction=False,
        spec_cfg=getattr(cfg, "speculative_cfg", {}) or {},
    )
    return "; ".join(violations) if violations else None


def _stored_context_block(conn: Any, validation: dict[str, Any], *,
                          checked_at: str, settings: dict[str, Any]) -> str | None:
    context = validation.get("swing_context") or {}
    if int(context.get("version") or 0) < SWING_CONTEXT_VERSION:
        return "Swing context packet requires recalculation"
    if str(context.get("gate_status") or "").upper() != CONTEXT_PASS:
        return f"Swing context gate is {context.get('gate_status') or 'UNAVAILABLE'}"
    checked = _parse_timestamp(checked_at) or datetime.now(timezone.utc)
    context_at = _parse_timestamp(context.get("as_of"))
    max_age = float(settings.get("max_context_age_hours", 48.0))
    if context_at is None:
        return "Swing context timestamp is unavailable"
    age_hours = (checked - context_at).total_seconds() / 3600.0
    if age_hours < -0.1 or age_hours > max_age:
        return f"Swing context is stale ({max(age_hours, 0.0):.1f}h)"
    underlying = str(validation.get("analysis_ticker") or "").upper()
    stored_revision = (context.get("analyst_context") or {}).get("fingerprint")
    latest_revision = db.latest_opportunity_revision_state(conn, underlying) if underlying else None
    if latest_revision and latest_revision.get("fundamental_reset"):
        return "latest expectation state reports a fundamental reset"
    latest_fingerprint = (latest_revision or {}).get("fingerprint")
    if stored_revision and latest_fingerprint and stored_revision != latest_fingerprint:
        return "analyst/estimate context changed after the watch was reviewed"
    # These are delivery constraints rather than score penalties. A retained
    # plan must be rebuilt when the policy says it could not be sent today.
    direction = str((validation.get("swing_setup_v1") or {}).get("direction") or "long").lower()
    origin = str(validation.get("spec_origin") or "AUTO_SWING").upper()
    if direction == "short" and origin.startswith("AUTO") and not bool(
            settings.get("auto_short_delivery_enabled", False)):
        return "automatic short delivery is disabled"
    execution = validation.get("execution_quality") or {}
    if execution and not bool(execution.get(
            "delivery_allowed", execution.get("activation_allowed", False))):
        return "MEXC execution quality requires recalculation"
    periods = (context.get("analyst_context") or {}).get("estimate_revisions", {}).get("periods") or {}
    windows = [str(value) for value in settings.get(
        "long_revision_conflict_windows", ["30", "60", "90"]
    )]
    threshold = float(settings.get("long_revision_conflict_eps_pct", -1.0))
    required = max(int(settings.get("long_revision_conflict_min_windows", 2)), 1)
    negative = [
        window for window in windows
        if _number((periods.get(window) or {}).get("eps_pct")) is not None
        and float((periods.get(window) or {}).get("eps_pct")) <= threshold
    ]
    if direction == "long" and len(negative) >= required:
        return "long estimate revisions conflict with the technical thesis"
    return None


def _quarantine_unready_watches(conn: Any, rows: list[Any], *, checked_at: str,
                                settings: dict[str, Any]
                                ) -> tuple[list[Any], list[dict[str, Any]]]:
    """Require a fresh scan before an incomplete Swing watch can activate."""
    ready: list[Any] = []
    quarantined: list[dict[str, Any]] = []
    for row in rows:
        conditions = armed_watch._conditions(row)
        validation = conditions.get("validation") or {}
        if (mexc_stock_futures.is_mexc_stock_future(str(row["ticker"]))
                and (not validation.get("external_underlying_levels_verified")
                     or validation.get("execution_scale"))):
            reason = "MEXC watch requires fresh unscaled external-underlying levels"
            db.update_armed_watch_conditions(
                conn, int(row["id"]), conditions=conditions,
                status="READY_FOR_RECALCULATION", reason=reason, checked_at=checked_at,
            )
            quarantined.append({"ticker": str(row["ticker"]).upper(),
                                "watch_id": int(row["id"]), "reason": reason})
            continue
        if str(validation.get("watch_stage") or "").upper() == "WARM":
            # WARM is never activatable, but the monitor must still re-price
            # its stored stop/trigger before the later WARM branch exits.
            ready.append(row)
            continue
        reason = (
            armed_watch._agent_activation_block(validation)
            or _stored_context_block(
                conn, validation, checked_at=checked_at, settings=settings,
            )
        )
        if not reason:
            ready.append(row)
            continue
        lifecycle = conditions.setdefault("lifecycle", {})
        lifecycle.update({
            "state": "READY_FOR_RECALCULATION",
            "reason": reason,
            "updated_at": checked_at,
        })
        db.update_armed_watch_conditions(
            conn, int(row["id"]), conditions=conditions,
            status="READY_FOR_RECALCULATION",
            reason=f"Swing watch requires fresh reviewed analysis: {reason}",
            checked_at=checked_at,
        )
        quarantined.append({
            "ticker": str(row["ticker"]).upper(),
            "watch_id": int(row["id"]),
            "reason": reason,
        })
    return ready, quarantined


def _fresh_underlying_quote(cfg: Any, underlying: str, point: datetime) -> dict[str, Any]:
    alpaca = live_quote.fetch_alpaca_quote(cfg, underlying)
    finnhub = live_quote.fetch_finnhub_quote(cfg, underlying)
    fresh = []
    for source, quote in (("alpaca", alpaca), ("finnhub", finnhub)):
        timestamp = _number(quote.get("timestamp"))
        price = _number(quote.get("price"))
        if (quote.get("status") == "ok" and timestamp is not None and price is not None
                and price > 0 and 0 <= point.timestamp() - timestamp <= 90):
            fresh.append((source, price))
    if not fresh:
        return {"ready": False, "reason": "fresh external underlying quote unavailable"}
    if len(fresh) == 2 and abs(fresh[0][1] / fresh[1][1] - 1) > 0.01:
        return {"ready": False, "reason": "Alpaca and Finnhub underlying quotes conflict"}
    return {"ready": True, "source": fresh[0][0], "price": fresh[0][1]}


def _external_swing_confirmation(cfg: Any, underlying: str, *, trigger: float | None,
                                 direction: str, point: datetime,
                                 settings: dict[str, Any]) -> dict[str, Any]:
    """Confirm the underlying setup, never a MEXC contract-derived level."""
    if live_quote.market_session(point) != "REGULAR":
        return {"ready": False, "reasons": ["underlying regular session is closed"]}
    if trigger is None or trigger <= 0 or direction not in {"long", "short"}:
        return {"ready": False, "reasons": ["stored underlying trigger is invalid"]}
    frame = intraday_timeframes.fetch_intraday_frame(underlying, "1h", cfg=cfg)
    if frame is None or frame.empty:
        return {"ready": False, "reasons": ["external underlying 1h bars unavailable"]}
    bars = frame.copy()
    if bars.index.tz is None:
        return {"ready": False, "reasons": ["external 1h bar timestamps lack timezone"]}
    bars.index = bars.index.tz_convert(_ET)
    bars = bars.between_time("09:30", "15:59")
    bars = bars[(bars.index + pd.Timedelta(hours=1)) <= point.astimezone(_ET)]
    required = max(int(settings.get("confirmation_bars_1h", 2)), 2)
    if len(bars) < required + 2:
        return {"ready": False, "reasons": ["insufficient closed underlying 1h bars"]}
    last_closed = bars.index[-1] + pd.Timedelta(hours=1)
    age = (point.astimezone(_ET) - last_closed).total_seconds() / 60
    if age < 0 or age > float(settings.get("max_1h_bar_age_minutes", 90)):
        return {"ready": False, "reasons": ["underlying 1h confirmation is stale"]}
    closes = bars["close"].tail(required).astype(float).tolist()
    held = all(value > trigger for value in closes) if direction == "long" else all(value < trigger for value in closes)
    if not held:
        return {"ready": False, "reasons": ["underlying 1h closes did not hold the trigger"]}
    trend_sample = bars.tail(min(len(bars), 4))
    trend_delta = float(trend_sample["close"].iloc[-1]) - float(trend_sample["close"].iloc[0])
    trend = "up" if trend_delta > 0 else "down" if trend_delta < 0 else "flat"
    if (direction == "long" and trend == "down") or (direction == "short" and trend == "up"):
        return {"ready": False, "reasons": ["underlying 1h trend opposes the trade"]}
    quote = _fresh_underlying_quote(cfg, underlying, point)
    if not quote["ready"]:
        return {"ready": False, "reasons": [quote["reason"]]}
    source, price = quote["source"], quote["price"]
    extension = ((price / trigger - 1) if direction == "long" else (trigger / price - 1)) * 100
    if (direction == "long" and price <= trigger) or (direction == "short" and price >= trigger):
        return {"ready": False, "reasons": ["live underlying quote lost the trigger"]}
    if extension > float(settings.get("max_trigger_extension_pct", 3)):
        return {"ready": False, "reasons": ["live underlying quote is overextended"]}
    return {
        "ready": True, "price": price, "source": source,
        "confirmation_closes": closes, "trend_1h": trend,
        "extension_pct": round(extension, 4), "last_closed_at": last_closed.isoformat(),
    }


def run_monitor(cfg: Any, conn: Any, *, send: bool = True,
                now: datetime | None = None) -> dict[str, Any]:
    """Revalidate swing watches on closed underlying-equity 1h bars."""
    from services import mode_lifecycle
    if mode_lifecycle.is_archived(cfg, "swing"):
        return mode_lifecycle.archived_result("swing", job_name=MONITOR)
    started = datetime.now(timezone.utc)
    point = now or datetime.now(timezone.utc)
    if point.tzinfo is None:
        point = point.replace(tzinfo=timezone.utc)
    point = point.astimezone(timezone.utc)
    now_iso = point.isoformat(timespec="seconds")
    settings = _settings(cfg)
    result = {
        "status": "ok", "checked": 0, "triggered": [], "waiting": [],
        "blocked": [], "sent": 0, "agent_calls": 0, "news_items": 0,
        "quarantined": [],
        "automatic_trades": 0,
    }
    db.init_db(conn)
    rows = [row for row in db.armed_watches(
        conn, status=["WATCHING", "ACTIVE"], limit=500
    ) if _is_swing_row(row)]
    rows, result["quarantined"] = _quarantine_unready_watches(
        conn, rows, checked_at=now_iso, settings=settings,
    )
    if live_quote.market_session(point) != "REGULAR":
        for row in rows:
            result["waiting"].append({"ticker": str(row["ticker"]).upper(),
                                      "reason": "underlying regular session is closed"})
        _record_health(conn, MONITOR, started, result)
        return result
    for row in rows:
        result["checked"] += 1
        ticker = str(row["ticker"]).upper()
        conditions = armed_watch._conditions(row)
        validation = conditions.get("validation") or {}
        underlying = str(validation.get("analysis_ticker") or "").upper()
        try:
            swing_context = validation.get("swing_context") or {}
            if str(validation.get("watch_stage") or "").upper() == "WARM":
                quote = _fresh_underlying_quote(cfg, underlying, point)
                if quote["ready"]:
                    live_price = quote["price"]
                    structure = armed_watch.live_structure_status(row, live_price, cfg=cfg)
                    conditions.setdefault("lifecycle", {})["last_structure_check"] = {
                        **structure, "checked_at": now_iso, "source": quote["source"],
                    }
                    if not structure.get("valid"):
                        status = str(structure.get("status") or "READY_FOR_RECALCULATION")
                        reason = str(structure.get("reason") or "stored Swing levels require recalculation")
                        db.update_armed_watch_conditions(
                            conn, int(row["id"]), conditions=conditions,
                            status=status, reason=reason, checked_at=now_iso,
                        )
                        db.update_armed_watch_check(
                            conn, int(row["id"]), last_price=live_price, checked_at=now_iso,
                            status=status, trigger_reason=reason,
                        )
                        result["quarantined"].append({"ticker": ticker, "watch_id": int(row["id"]),
                                                      "reason": reason})
                        continue
                result["waiting"].append({
                    "ticker": ticker,
                    "reason": "WARM WATCH awaits a completed event/agent review",
                })
                continue
            # A report moving closer must not silently revive an old daily
            # plan. New-contract watches re-check the shared calendar here.
            if swing_context.get("calendar") is not None:
                calendar_risk = event_calendar.risk_for_ticker(
                    cfg, conn, underlying, "speculative", now=point,
                )
                calendar = _calendar_context(
                    calendar_risk,
                    pre_earnings_review_trading_days=int(
                        settings.get("pre_earnings_review_trading_days", 20)
                    ),
                    expected_horizon_days=_number(
                        ((validation.get("swing_context") or {}).get("expected_days_to_tp1"))
                        or ((conditions.get("validation") or {}).get("expected_days_to_tp1"))
                    ),
                    pre_earnings_buffer_trading_days=int(
                        settings.get("pre_earnings_buffer_trading_days", 2)
                    ),
                )
                if calendar.get("gate_status"):
                    event_policy = dict(calendar.get("event_policy") or {})
                    conditions["event_context"] = {
                        **dict(conditions.get("event_context") or {}),
                        **event_policy,
                        "earnings_label": calendar.get("earnings_label"),
                        "calendar_status": calendar.get("status"),
                        "reason": calendar.get("reason"),
                    }
                    db.update_armed_watch_conditions(
                        conn, int(row["id"]), conditions=conditions,
                        status="READY_FOR_RECALCULATION",
                        reason=str(calendar.get("reason") or "calendar event review required"),
                    )
                    result["blocked"].append({
                        "ticker": ticker,
                        "reason": str(calendar.get("reason") or "calendar event review required"),
                    })
                    continue
            global_ok, global_reason = global_market_risk.armed_watch_activation_allowed(
                conn, "speculative", str(row["setup_type"])
            )
            if not global_ok:
                result["blocked"].append({"ticker": ticker, "reason": global_reason})
                db.update_armed_watch_check(conn, int(row["id"]), last_price=None, checked_at=now_iso)
                continue
            news_reason = _current_news_block(conn, underlying)
            if news_reason:
                result["blocked"].append({"ticker": ticker, "reason": news_reason})
                db.update_armed_watch_check(conn, int(row["id"]), last_price=None, checked_at=now_iso)
                continue
            capacity_reason = _capacity_block(
                cfg, conn, float(validation.get("planned_position_usd") or 0.0)
            )
            if capacity_reason:
                result["blocked"].append({"ticker": ticker, "reason": capacity_reason})
                db.update_armed_watch_check(conn, int(row["id"]), last_price=None, checked_at=now_iso)
                continue
            trigger = _number(row["confirmation_entry"]) or _number(row["preferred_entry"])
            direction = str((conditions.get("trade") or {}).get("direction") or "long").lower()
            confirmation = _external_swing_confirmation(
                cfg, underlying, trigger=trigger, direction=direction,
                point=point, settings=settings,
            )
            if not confirmation.get("ready"):
                reason = "; ".join(confirmation.get("reasons") or ["1h swing confirmation pending"])
                result["waiting"].append({"ticker": ticker, "reason": reason})
                db.update_armed_watch_check(
                    conn, int(row["id"]), last_price=_number(confirmation.get("price")), checked_at=now_iso
                )
                continue
            price = _number(confirmation.get("price"))
            structure = armed_watch.live_structure_status(row, price, cfg=cfg)
            conditions.setdefault("lifecycle", {})["last_structure_check"] = {
                **structure, "checked_at": now_iso,
                "source": confirmation.get("source"),
            }
            if not structure.get("valid"):
                reason = str(structure.get("reason") or "stored Swing levels require recalculation")
                db.update_armed_watch_conditions(
                    conn, int(row["id"]), conditions=conditions,
                    status="READY_FOR_RECALCULATION", reason=reason, checked_at=now_iso,
                )
                result["quarantined"].append({"ticker": ticker, "watch_id": int(row["id"]),
                                              "reason": reason})
                continue
            quality = mexc_stock_futures.fetch_execution_quality(
                cfg, ticker, underlying_price=price, now=point,
            )
            if not quality.get("activation_allowed"):
                result["waiting"].append({"ticker": ticker,
                                          "reason": "; ".join(quality.get("reasons") or [])})
                continue
            if settings.get("require_fresh_event_check", True):
                fresh_event = _refresh_entry_news(
                    cfg, conn, underlying=underlying, ticker=ticker, now=point
                )
                result["agent_calls"] += int(fresh_event.get("calls") or 0)
                result["news_items"] += int(fresh_event.get("items") or 0)
                if fresh_event.get("blocked"):
                    reason = str(fresh_event.get("reason") or "fresh event check blocked entry")
                    result["blocked"].append({"ticker": ticker, "reason": reason})
                    db.update_armed_watch_check(
                        conn, int(row["id"]),
                        last_price=_number(confirmation.get("price")), checked_at=now_iso,
                    )
                    continue
            plan = armed_watch._activation_plan(row, price, cfg=cfg) if price is not None else {
                "valid": False, "reason": "confirmed underlying swing price unavailable",
            }
            if not plan.get("valid"):
                result["waiting"].append({"ticker": ticker, "reason": plan.get("reason")})
                db.update_armed_watch_check(conn, int(row["id"]), last_price=price, checked_at=now_iso)
                continue
            conditions["activation_plan"] = {
                **plan, "validated_at": now_iso, "agent_gate": "PASS",
                "global_risk_gate": global_reason,
            }
            reason = "Two closed underlying 1h candles confirmed the daily swing trigger"
            db.trigger_armed_watch_with_plan(
                conn, int(row["id"]), checked_at=now_iso, reason=reason,
                plan=plan, conditions=conditions,
            )
            text = render_entry(row, confirmation, plan)
            alert_id, is_new = db.add_portfolio_alert(conn, {
                "created_at": now_iso,
                "category": f"SPEC_{str((validation.get('swing_context') or {}).get('signal_type') or 'SWING')}_ENTRY_READY",
                "ticker": ticker, "sector": None, "severity": "HIGH",
                "title": "SPECULATIVE SWING ENTRY READY", "message": text,
                "action": "Manual swing entry decision",
                "fingerprint": f"swing_entry_ready:{row['id']}", "source_id": int(row["id"]),
            })
            sent = False
            if is_new and send and cfg.is_telegram_ready():
                sent = digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, text)
                if sent:
                    db.mark_portfolio_alert_sent(conn, alert_id)
                    result["sent"] += 1
            result["triggered"].append({
                "ticker": ticker, "watch_id": int(row["id"]), "plan": plan, "sent": sent,
            })
        except Exception as exc:
            log.exception("swing watch check failed for %s", ticker)
            result["blocked"].append({"ticker": ticker, "reason": str(exc)})
    _record_health(conn, MONITOR, started, result)
    return result


def _record_health(conn: Any, job_name: str, started: datetime,
                   result: dict[str, Any]) -> None:
    try:
        finished = datetime.now(timezone.utc)
        db.upsert_scheduler_job_health(conn, job_name, {
            "last_started_at": started.isoformat(timespec="seconds"),
            "last_success_at": finished.isoformat(timespec="seconds") if result.get("ok", True) else None,
            "last_failure_at": None if result.get("ok", True) else finished.isoformat(timespec="seconds"),
            "last_error": result.get("error"),
            "tickers_scanned": int(result.get("tickers_scanned") or result.get("checked") or 0),
            "candidates_found": int(result.get("candidates_built") or 0),
            "agent_calls": int(result.get("agent_calls") or 0),
            "telegram_sends": int(result.get("telegram_sends") or result.get("sent") or 0),
            "duration_ms": int((finished - started).total_seconds() * 1000),
            "metadata": {
                "watched": len(result.get("watched") or []),
                "triggered": len(result.get("triggered") or []),
                "blocked": len(result.get("blocked") or []),
                "quarantined": len(result.get("quarantined") or []),
                "deferred_review": len(result.get("deferred_review") or []),
                "outbound_suppressed": len(result.get("outbound_suppressed") or []),
                "automatic_trades": 0,
                "stage_durations_ms": result.get("stage_durations_ms") or {},
                "agent_deadline_exceeded": bool(result.get("agent_deadline_exceeded")),
                "rejection_reason_counts": _scan_audit_payload(result).get(
                    "rejection_reason_counts", {}
                ),
            },
        })
    except Exception:
        log.exception("[%s] swing scheduler health write failed", job_name)
