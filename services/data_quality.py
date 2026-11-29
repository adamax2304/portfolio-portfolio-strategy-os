"""Source freshness checks and mode-specific deterministic hard gates."""
from __future__ import annotations

from datetime import date, datetime, time, timezone
from typing import Any
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")


def parse_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime.combine(value, time(16, 0), tzinfo=NY_TZ)
    else:
        text = str(value)
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:
                parsed = datetime.combine(date.fromisoformat(text[:10]), time(16, 0),
                                          tzinfo=NY_TZ)
            except ValueError:
                return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=NY_TZ)
    return parsed


def age_minutes(value: Any, *, now: datetime | None = None) -> float | None:
    parsed = parse_timestamp(value)
    if parsed is None:
        return None
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=NY_TZ)
    return max((now.astimezone(timezone.utc) - parsed.astimezone(timezone.utc)).total_seconds()
               / 60.0, 0.0)


def market_open(now: datetime | None = None) -> bool:
    now = now or datetime.now(NY_TZ)
    et = now.astimezone(NY_TZ) if now.tzinfo else now.replace(tzinfo=NY_TZ)
    if et.weekday() >= 5:
        return False
    return time(9, 30) <= et.time().replace(tzinfo=None) <= time(16, 0)


def snapshot_status(snapshot: dict[str, Any], *, max_age_minutes: float,
                    now: datetime | None = None) -> dict[str, Any]:
    age = age_minutes(snapshot.get("as_of"), now=now)
    status = "fresh" if age is not None and age <= max_age_minutes else (
        "missing_timestamp" if age is None else "stale"
    )
    return {"status": status, "age_minutes": round(age, 2) if age is not None else None,
            "max_age_minutes": max_age_minutes, "source": snapshot.get("source"),
            "feed": snapshot.get("feed")}


def apply_intraday_snapshot(quote: Any, snapshot: dict[str, Any], *,
                            now: datetime | None = None) -> None:
    values = {
        "price": snapshot.get("price"), "volume_ratio": snapshot.get("relative_volume"),
        "volume": snapshot.get("session_volume"), "as_of": snapshot.get("as_of"),
        "market_as_of": snapshot.get("as_of"), "source": snapshot.get("source"),
        "feed": snapshot.get("feed"), "is_realtime": snapshot.get("is_realtime", False),
        "market_session": snapshot.get("market_session") or "regular_intraday",
        "price_adjustment": snapshot.get("price_adjustment") or "unadjusted_current",
        "data_age_minutes": age_minutes(snapshot.get("as_of"), now=now),
    }
    for key, value in values.items():
        if value is None:
            continue
        if isinstance(quote, dict):
            quote[key] = value
        else:
            setattr(quote, key, value)


def freshness_reason(cfg, quote: Any, mode: str, *, now: datetime | None = None) -> str | None:
    settings = cfg.freshness_guard_cfg
    if not settings.get("enabled", True):
        return None
    get = quote.get if isinstance(quote, dict) else lambda key, default=None: getattr(
        quote, key, default
    )
    fail_closed = mode in set(settings.get("fail_closed_modes", ["speculative"]))
    if quote is None or not get("ok", False):
        return "price quote unavailable" if fail_closed else None
    if mode == "speculative":
        maximum = float(settings.get("max_checked_age_minutes", {}).get(mode, 20))
        if not market_open(now):
            maximum = float(settings.get(
                "speculative_premarket_max_market_age_minutes", 1080
            ))
        observed = get("market_as_of") or get("as_of")
    else:
        maximum = float(settings.get("max_checked_age_minutes", {}).get(mode, 720))
        # The daily indicator cache may be hours old while a fresh intraday
        # snapshot has already replaced this quote's price. Use the newer
        # observation; a prior-session daily bar cannot refresh a stale quote.
        checked_age = age_minutes(get("source_checked_at"), now=now)
        market_age = age_minutes(get("market_as_of"), now=now)
        ages = [value for value in (checked_age, market_age) if value is not None]
        age = min(ages) if ages else age_minutes(get("as_of"), now=now)
        if age is None:
            return "quote timestamp missing" if fail_closed else None
        if age > maximum:
            return f"quote stale ({age:.0f}m > {maximum:.0f}m)"
        return None
    age = age_minutes(observed, now=now)
    if age is None:
        return "quote timestamp missing" if fail_closed else None
    if age > maximum:
        return f"quote stale ({age:.0f}m > {maximum:.0f}m)"
    return None


def apply_candidate_freshness(cfg, report: dict[str, Any], opportunities: list[dict[str, Any]],
                              quotes: dict[str, Any], *, now: datetime | None = None) -> None:
    for candidate in report.get("buy_candidates", []):
        reason = freshness_reason(cfg, quotes.get(candidate["ticker"]), "core", now=now)
        candidate["freshness_block_reason"] = reason
    for candidate in opportunities:
        reason = freshness_reason(
            cfg, quotes.get(candidate["ticker"]), "opportunity", now=now
        )
        candidate["freshness_block_reason"] = reason
    for ticker, quote in quotes.items():
        reason = freshness_reason(cfg, quote, "speculative", now=now)
        if isinstance(quote, dict):
            quote["freshness_block_reason"] = reason
        else:
            setattr(quote, "freshness_block_reason", reason)
