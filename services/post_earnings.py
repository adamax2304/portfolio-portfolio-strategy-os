"""Deterministic safety layer for post-earnings dislocations.

An earnings gap is a price observation, not proof that the market overreacted.
This module keeps that distinction explicit and rebuilds the relevant technical
levels from the *post-event* price regime.  It is deliberately rule based: a
missing earnings interpretation produces an honest watch, never a cheapness
bonus.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Callable

import pandas as pd

from services import technicals


_RESET_MARKERS: dict[str, tuple[str, ...]] = {
    "guidance_cut": (
        "guidance cut", "cuts guidance", "cut guidance", "slashes guidance", "slashed guidance",
        "lowered guidance", "lowers guidance", "reduced guidance", "reduces guidance",
        "withdraws guidance", "withdrawn guidance", "outlook cut", "lowered outlook",
        "reduced outlook",
    ),
    "revenue_reset": (
        "revenue guidance cut", "revenue outlook cut", "revenue forecast cut",
        "revenue estimate reset", "revenue reset",
    ),
    "ebitda_fcf_reset": (
        "ebitda guidance cut", "adjusted ebitda cut", "fcf guidance cut",
        "free cash flow guidance cut", "free-cash-flow guidance cut",
    ),
    "business_perimeter_change": (
        "divestiture", "disposition", "business sale", "sale of its",
        "discontinued operation", "restructuring", "reorganization",
        "business perimeter", "strategic alternatives",
    ),
    "impairment": ("impairment", "goodwill charge", "write-down", "writedown"),
    "margin_deterioration": (
        "margin deterioration", "margin pressure", "margin compression",
        "unexpected margin", "gross margin decline",
    ),
    "leverage_deterioration": (
        "leverage deterioration", "increased leverage", "covenant breach",
        "debt covenant", "liquidity shortfall",
    ),
    "accounting_or_model_change": (
        "accounting restatement", "material weakness", "revenue recognition",
        "business model change", "accounting irregularit",
    ),
}

_REASSURING_MARKERS = (
    "guidance maintained", "maintained guidance", "reaffirmed guidance",
    "guidance raised", "raises guidance", "raised guidance", "outlook maintained",
    "outlook raised", "ebitda guidance maintained", "free cash flow guidance maintained",
)


def _number(value: Any) -> float | None:
    try:
        result = float(value)
        return result if result == result else None
    except (TypeError, ValueError):
        return None


def _as_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date()
    except (TypeError, ValueError):
        try:
            return date.fromisoformat(str(value)[:10])
        except (TypeError, ValueError):
            return None


def _trading_days_between(start: date, end: date) -> int:
    if start == end:
        return 0
    direction = 1 if end > start else -1
    current = start
    sessions = 0
    while current != end:
        current = date.fromordinal(current.toordinal() + direction)
        if current.weekday() < 5:
            sessions += direction
    return sessions


def _review_text(review: dict[str, Any]) -> str:
    return " ".join(str(review.get(key) or "") for key in (
        "headline", "summary", "red_flags",
    )).lower()


def _trusted_review(review: dict[str, Any]) -> bool:
    tier = str(review.get("source_tier") or "").lower()
    return tier in {"official", "trusted"}


def _fundamental_read(reviews: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify only source-backed post-event fundamentals.

    A generic calendar row saying that earnings happened is not enough to
    establish either a reset or an overreaction.  This is intentionally
    conservative because the alternative is to call a falling knife cheap.
    """
    reset_indicators: list[str] = []
    evidence: list[str] = []
    reassuring = False
    reviewed = False
    for review in reviews:
        if not _trusted_review(review):
            continue
        text = _review_text(review)
        if not text.strip():
            continue
        reviewed = True
        for name, phrases in _RESET_MARKERS.items():
            if any(phrase in text for phrase in phrases):
                if name not in reset_indicators:
                    reset_indicators.append(name)
                headline = str(review.get("headline") or "material earnings evidence")
                if headline not in evidence:
                    evidence.append(headline)
        if any(phrase in text for phrase in _REASSURING_MARKERS):
            reassuring = True
            headline = str(review.get("headline") or "guidance was reaffirmed")
            if headline not in evidence:
                evidence.append(headline)
    if reset_indicators:
        return {
            "classification": "FUNDAMENTAL_RESET",
            "fundamentals_status": "RESET_DETECTED",
            "normalization_required": True,
            "allow_overreaction_bonus": False,
            "analyst_target_status": "STALE_PRE_RESET",
            "reset_indicators": reset_indicators,
            "evidence": evidence[:4],
        }
    if reviewed and reassuring:
        return {
            "classification": "PRICE_OVERREACTION_CONFIRMED",
            "fundamentals_status": "REASSURING_EARNINGS_EVIDENCE",
            "normalization_required": False,
            "allow_overreaction_bonus": True,
            "analyst_target_status": "POST_EVENT_REVIEW_REQUIRED",
            "reset_indicators": [],
            "evidence": evidence[:4],
        }
    return {
        "classification": "FUNDAMENTALS_UNVERIFIED",
        "fundamentals_status": "EARNINGS_RESULT_NOT_NORMALIZED",
        "normalization_required": True,
        "allow_overreaction_bonus": False,
        "analyst_target_status": "POST_EVENT_REVIEW_REQUIRED",
        "reset_indicators": [],
        "evidence": evidence[:4],
    }


def _event_index(ohlc: pd.DataFrame, event_date: date) -> int | None:
    if ohlc is None or ohlc.empty or not isinstance(ohlc.index, pd.DatetimeIndex):
        return None
    for index, timestamp in enumerate(ohlc.index):
        if timestamp.date() >= event_date:
            return index
    return None


def _first_higher_low(frame: pd.DataFrame) -> float | None:
    if len(frame) < 5:
        return None
    lows = frame["low"].astype(float).to_list()
    pivots = [
        lows[index] for index in range(1, len(lows) - 1)
        if lows[index] <= lows[index - 1] and lows[index] <= lows[index + 1]
    ]
    for previous, current in zip(pivots, pivots[1:]):
        if current > previous:
            return round(current, 4)
    return None


def _anchored_vwap(frame: pd.DataFrame) -> float | None:
    if "volume" not in frame or frame["volume"].isna().all():
        return None
    volume = frame["volume"].astype(float).clip(lower=0.0)
    total = float(volume.sum())
    if total <= 0:
        return None
    typical = (frame["high"].astype(float) + frame["low"].astype(float)
               + frame["close"].astype(float)) / 3.0
    return round(float((typical * volume).sum() / total), 4)


def validate_entry_tiers(entry_tiers: dict[str, Any] | None, *, atr: Any,
                         settings: dict[str, Any]) -> dict[str, Any]:
    """Reject a formally numeric but economically useless tier ladder."""
    tiers = entry_tiers or {}
    preferred = _number(tiers.get("preferred"))
    confirmation = _number(tiers.get("confirmation"))
    if preferred is None or confirmation is None or confirmation <= preferred:
        return {"valid": False, "status": "LEVEL_INVALID", "reasons": [
            "preferred/confirmation levels are missing or not ordered",
        ]}
    distance_pct = (confirmation / preferred - 1.0) * 100.0
    atr_value = _number(atr)
    distance_atr = ((confirmation - preferred) / atr_value
                    if atr_value and atr_value > 0 else None)
    max_pct = float(settings.get("max_preferred_confirmation_distance_pct", 15.0))
    max_atr = float(settings.get("max_preferred_confirmation_distance_atr", 4.0))
    reasons: list[str] = []
    if distance_pct > max_pct:
        reasons.append(
            f"confirmation is {distance_pct:.1f}% above preferred (max {max_pct:.1f}%)"
        )
    if distance_atr is not None and distance_atr > max_atr:
        reasons.append(
            f"confirmation is {distance_atr:.1f} ATR above preferred (max {max_atr:.1f})"
        )
    return {
        "valid": not reasons,
        "status": "CURRENT" if not reasons else "REGIME_BREAK_LEVEL_INVALID",
        "distance_pct": round(distance_pct, 2),
        "distance_atr": round(distance_atr, 2) if distance_atr is not None else None,
        "reasons": reasons,
    }


def post_gap_technical(ohlc: pd.DataFrame | None, event_date: date | None,
                       price: Any, settings: dict[str, Any]) -> dict[str, Any]:
    """Build levels from post-event bars only when a material gap reset exists."""
    current = _number(price)
    empty = {
        "technical_mode": "NORMAL",
        "levels_status": "CURRENT",
        "entry_tiers": None,
        "sanity": {"valid": True, "status": "CURRENT", "reasons": []},
        "post_gap_bars": 0,
    }
    if current is None or event_date is None or ohlc is None or len(ohlc) < 2:
        return empty
    event_index = _event_index(ohlc, event_date)
    if event_index is None or event_index == 0:
        return empty
    previous_close = _number(ohlc["close"].iloc[event_index - 1])
    event_close = _number(ohlc["close"].iloc[event_index])
    if previous_close is None or event_close is None:
        return empty
    gap_pct = (event_close / previous_close - 1.0) * 100.0
    material_gap = float(settings.get("material_gap_pct", 12.0))
    if gap_pct > -material_gap:
        return empty

    post = ohlc.iloc[event_index:].copy()
    post_bars = len(post)
    result: dict[str, Any] = {
        "technical_mode": "POST_GAP",
        "event_date": event_date.isoformat(),
        "gap_pct": round(gap_pct, 2),
        "gap_day_low": round(float(post["low"].iloc[0]), 4),
        "gap_day_high": round(float(post["high"].iloc[0]), 4),
        "post_gap_bars": post_bars,
        "anchored_vwap": _anchored_vwap(post),
        "first_higher_low": _first_higher_low(post),
        "entry_tiers": None,
        "levels_status": "POST_GAP_BASE_PENDING",
        "sanity": {"valid": False, "status": "POST_GAP_BASE_PENDING", "reasons": []},
    }
    minimum_bars = max(int(settings.get("minimum_post_gap_bars", 4)), 2)
    if post_bars < minimum_bars:
        result["sanity"]["reasons"].append(
            f"only {post_bars} post-gap bars; {minimum_bars} required to establish a base"
        )
        return result

    anchor = result["anchored_vwap"]
    higher_low = result["first_higher_low"]
    if anchor is None or higher_low is None:
        if anchor is None:
            result["sanity"]["reasons"].append("post-gap anchored VWAP is unavailable")
        if higher_low is None:
            result["sanity"]["reasons"].append("no confirmed post-gap higher low")
        return result
    if current < anchor:
        result["sanity"]["reasons"].append("price remains below post-gap anchored VWAP")
        return result

    post_after_gap = post.iloc[1:] if len(post) > 1 else post
    resistance_candidates = [
        float(value) for value in post_after_gap["high"].astype(float).to_list()
        if float(value) > current
    ]
    if not resistance_candidates:
        result["sanity"]["reasons"].append("no local post-gap resistance is available")
        return result
    resistance = min(resistance_candidates)
    preferred = max(float(higher_low), float(anchor))
    if preferred > current:
        # Reclaim happened, but the price has not yet returned to the desired
        # reference zone; do not turn a catch-up entry into a pullback plan.
        result["sanity"]["reasons"].append("post-gap support has not been retested")
        return result
    buffer = float(settings.get("confirmation_buffer_pct", 1.0))
    tiers = {
        "aggressive": round(float(higher_low), 4),
        "preferred": round(preferred, 4),
        "confirmation": round(resistance * (1.0 + buffer / 100.0), 4),
    }
    atr = technicals.atr(post["high"], post["low"], post["close"])
    sanity = validate_entry_tiers(tiers, atr=atr, settings=settings)
    result.update({"entry_tiers": tiers if sanity["valid"] else None, "sanity": sanity})
    result["levels_status"] = "POST_GAP_CURRENT" if sanity["valid"] else sanity["status"]
    return result


def assess_candidate(cfg, candidate: dict[str, Any], reviews: list[dict[str, Any]],
                     *, ohlc: pd.DataFrame | None, now: datetime | None = None) -> dict[str, Any] | None:
    """Return a post-earnings assessment for a candidate or ``None``."""
    risk = candidate.get("calendar_risk") or {}
    policy = risk.get("event_policy") or {}
    if str(policy.get("event_type") or "").lower() != "earnings":
        return None
    event_date = _as_date(policy.get("event_date"))
    if event_date is None:
        return None
    point = (now or datetime.now()).date()
    sessions = _trading_days_between(event_date, point)
    settings = (getattr(cfg, "event_calendar_cfg", {}) or {}).get(
        "post_earnings_safety", {}
    ) or {}
    maximum_sessions = max(int(settings.get("assessment_window_trading_days", 10)), 1)
    if sessions < 0 or sessions > maximum_sessions:
        return None
    technical = post_gap_technical(ohlc, event_date, candidate.get("price"), settings)
    # A material negative gap is the only situation where the label
    # "overreaction" is relevant. The label must still clear the fundamental
    # evidence gate below.
    if technical.get("technical_mode") != "POST_GAP":
        return None
    fundamental = _fundamental_read(reviews)
    classification = fundamental["classification"]
    if classification == "PRICE_OVERREACTION_CONFIRMED" and not technical["sanity"]["valid"]:
        classification = "PRICE_OVERREACTION_WAIT_FOR_BASE"
    return {
        **fundamental,
        "classification": classification,
        "event_date": event_date.isoformat(),
        "event_age_trading_days": sessions,
        "technical": technical,
        "technical_mode": technical["technical_mode"],
        "levels_status": technical["levels_status"],
        "entry_tiers": technical.get("entry_tiers"),
        "tier_sanity": technical.get("sanity"),
        "watch_reason": (
            "wait for normalized fundamentals and a post-gap base"
            if classification == "FUNDAMENTAL_RESET" else
            "wait for source-backed post-event fundamentals and a post-gap base"
            if classification == "FUNDAMENTALS_UNVERIFIED" else
            "post-event fundamentals are reassuring, but the post-gap base is incomplete"
            if classification == "PRICE_OVERREACTION_WAIT_FOR_BASE" else None
        ),
    }


def enrich_opportunities(cfg, opportunities: list[dict[str, Any]],
                         quotes: dict[str, Any], news_reviews: list[dict[str, Any]], *,
                         now: datetime | None = None,
                         history_loader: Callable[[str], pd.DataFrame | None] | None = None) -> dict[str, int]:
    """Attach post-earnings safety context and remove unearned dip bonuses."""
    by_ticker: dict[str, list[dict[str, Any]]] = {}
    for review in news_reviews or []:
        by_ticker.setdefault(str(review.get("ticker") or "").upper(), []).append(review)
    inspected = 0
    reset = 0
    for candidate in opportunities:
        ticker = str(candidate.get("ticker") or "").upper()
        if not ticker:
            continue
        history = history_loader(ticker) if history_loader else None
        assessment = assess_candidate(
            cfg, candidate, by_ticker.get(ticker, []), ohlc=history, now=now,
        )
        if assessment is None:
            continue
        inspected += 1
        candidate["post_earnings_assessment"] = assessment
        classification = assessment["classification"]
        candidate["post_earnings_overreaction_eligible"] = bool(
            assessment.get("allow_overreaction_bonus")
            and classification == "PRICE_OVERREACTION_CONFIRMED"
        )
        if not candidate["post_earnings_overreaction_eligible"]:
            # The original scorer is intentionally broad and has no earnings
            # interpretation. Remove its provisional bonus before trade
            # construction; the candidate can remain a research/watch item.
            if candidate.get("type") == "post_earnings_overreaction":
                candidate["type"] = "quality_dip"
                candidate["score"] = max(0.0, float(candidate.get("score") or 0.0) - float(
                    cfg.scoring.get("opportunity_score", {}).get("weights", {}).get(
                        "post_earnings_overreaction", 0
                    )
                ))
            candidate["post_earnings_watch_only"] = True
        if classification == "FUNDAMENTAL_RESET":
            reset += 1
    return {"inspected": inspected, "fundamental_resets": reset}
