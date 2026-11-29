"""Upcoming earnings and corporate actions with deterministic risk gates."""
from __future__ import annotations

import hashlib
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from typing import Any, Iterable

import requests

from services import db

log = logging.getLogger("event_calendar")


def _finnhub_earnings_enabled(cfg) -> bool:
    """Return whether the account is entitled to the Finnhub calendar API."""
    settings = getattr(cfg, "event_calendar_cfg", {}) or {}
    return bool(settings.get("finnhub_earnings_enabled", True))


def _safe_provider_error(exc: Exception) -> str:
    """Render provider failures without ever persisting query-string secrets."""
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code is not None:
        return f"HTTP {status_code}: provider request failed"
    text = str(exc)
    return re.sub(
        r"(?i)(token|api[_-]?key|secret|access[_-]?key)=([^&\s]+)",
        r"\1=[REDACTED]",
        text,
    )

_ALPACA_TYPE_MAP = {
    "forward_splits": "forward_split",
    "reverse_splits": "reverse_split",
    "unit_splits": "unit_split",
    "cash_dividends": "cash_dividend",
    "stock_dividends": "stock_dividend",
    "spin_offs": "spin_off",
    "cash_mergers": "cash_merger",
    "stock_mergers": "stock_merger",
    "stock_and_cash_mergers": "stock_and_cash_merger",
    "redemptions": "redemption",
    "name_changes": "name_change",
    "rights_distributions": "rights_distribution",
    "reorganizations": "reorganization",
}


def _fingerprint(*parts: Any) -> str:
    raw = "|".join(str(part or "").strip().lower() for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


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


def trading_days_until(start: date, end: date) -> int:
    """Return US-session-like weekday distance without treating weekends as sessions.

    The calendar sources expose a date, not a guaranteed exchange-session
    timestamp.  A weekday count is therefore the honest deterministic
    approximation used by the event gate.  It deliberately rounds *towards*
    safety: an event on the next session is one trading day away.
    """
    if end == start:
        return 0
    step = 1 if end > start else -1
    cursor = start
    sessions = 0
    while cursor != end:
        cursor += timedelta(days=step)
        if cursor.weekday() < 5:
            sessions += step
    return sessions


def _event_policy(settings: dict[str, Any], *, mode: str, event_type: str | None,
                  event_date: date | None, now_date: date) -> dict[str, Any]:
    """Translate a calendar fact into entry/readiness policy.

    A scheduled earnings date is a binary-risk fact, not a directional
    catalyst.  Keeping this policy here lets CORE, OPPORTUNITY, SPECULATIVE
    and Armed Watch use exactly the same answer.
    """
    policy_cfg = settings.get("entry_readiness_policy", {}) or {}
    if not event_type or not event_date:
        return {
            "event_state": "CLEAR",
            "event_block": False,
            "event_type": None,
            "event_date": None,
            "event_trading_days": None,
            "event_risk": "LOW",
            "catalyst_quality": "NONE",
            "catalyst_direction": "UNKNOWN",
            "event_tradability": "CLEAR",
            "readiness_cap": 100.0,
            "activation_allowed": True,
            "precise_entry_allowed": True,
            "levels_status": "CURRENT",
            "recalculation_required": False,
        }

    days = trading_days_until(now_date, event_date)
    caps = policy_cfg.get("readiness_caps_by_trading_days", {}) or {}
    cap = 100.0
    for window, value in sorted(caps.items(), key=lambda item: int(item[0])):
        if 0 <= days <= int(window):
            cap = min(cap, float(value))
            break
    pre_event_sessions = int(
        (settings.get("block_days_before_earnings", {}) or {}).get(mode, 0)
    )
    post_rebuild_sessions = int(policy_cfg.get("post_event_rebuild_trading_days", 1))
    is_earnings = event_type == "earnings"
    pre_event = is_earnings and 0 <= days <= pre_event_sessions
    post_event = is_earnings and -post_rebuild_sessions <= days < 0
    if pre_event:
        return {
            "event_state": "EVENT_BLOCKED",
            "event_block": True,
            "event_type": event_type,
            "event_date": event_date.isoformat(),
            "event_trading_days": days,
            "event_risk": "HIGH",
            "catalyst_quality": "HIGH_IMPACT",
            "catalyst_direction": "BINARY_UNKNOWN",
            "event_tradability": "BLOCKED_PRE_EVENT",
            "readiness_cap": cap,
            "activation_allowed": False,
            "precise_entry_allowed": False,
            "levels_status": "PRE_EVENT",
            "recalculation_required": True,
        }
    if post_event:
        return {
            "event_state": "READY_FOR_RECALCULATION",
            "event_block": True,
            "event_type": event_type,
            "event_date": event_date.isoformat(),
            "event_trading_days": days,
            "event_risk": "HIGH",
            "catalyst_quality": "HIGH_IMPACT",
            "catalyst_direction": "UNKNOWN_POST_EVENT",
            "event_tradability": "REBUILD_REQUIRED",
            "readiness_cap": min(cap, 20.0),
            "activation_allowed": False,
            "precise_entry_allowed": False,
            "levels_status": "STALE",
            "recalculation_required": True,
        }
    return {
        "event_state": "CLEAR",
        "event_block": False,
        "event_type": event_type,
        "event_date": event_date.isoformat(),
        "event_trading_days": days,
        "event_risk": "MEDIUM" if is_earnings and days <= 5 else "LOW",
        "catalyst_quality": "HIGH_IMPACT" if is_earnings else "MEDIUM",
        "catalyst_direction": "UNKNOWN" if is_earnings else "UNKNOWN",
        "event_tradability": "POST_EVENT_REQUIRED" if is_earnings and days <= 5 else "CLEAR",
        "readiness_cap": cap,
        "activation_allowed": True,
        "precise_entry_allowed": True,
        "levels_status": "CURRENT",
        "recalculation_required": False,
    }


def _event(ticker: str, event_type: str, event_date: date, *, source: str,
           confidence: str, event_time: Any = None, payload: dict[str, Any] | None = None
           ) -> dict[str, Any]:
    time_value = event_time.isoformat() if hasattr(event_time, "isoformat") else (
        str(event_time) if event_time else None
    )
    return {
        "ticker": ticker.upper(), "event_type": event_type,
        "event_date": event_date.isoformat(), "event_time": time_value,
        "source": source, "confidence": confidence, "payload": payload or {},
        "fingerprint": _fingerprint(ticker, event_type, event_date, source),
    }


def fetch_yfinance_ticker(ticker: str, *, yf_module=None) -> list[dict[str, Any]]:
    if yf_module is None:
        import yfinance as yf_module
    calendar = yf_module.Ticker(ticker).calendar or {}
    out: list[dict[str, Any]] = []
    earnings = calendar.get("Earnings Date") or []
    if not isinstance(earnings, (list, tuple, set)):
        earnings = [earnings]
    for raw in earnings:
        event_date = _as_date(raw)
        if event_date:
            out.append(_event(
                ticker, "earnings", event_date, source="yfinance_calendar",
                confidence="medium", event_time=raw, payload={
                    "earnings_high": calendar.get("Earnings High"),
                    "earnings_low": calendar.get("Earnings Low"),
                    "earnings_average": calendar.get("Earnings Average"),
                    "revenue_average": calendar.get("Revenue Average"),
                },
            ))
    for key, event_type in (("Ex-Dividend Date", "ex_dividend"),
                            ("Dividend Date", "dividend_payment")):
        event_date = _as_date(calendar.get(key))
        if event_date:
            out.append(_event(
                ticker, event_type, event_date, source="yfinance_calendar",
                confidence="medium", event_time=calendar.get(key), payload={},
            ))
    return out


def fetch_finnhub_earnings(cfg, ticker: str, start: date, end: date, *,
                           session=requests) -> list[dict[str, Any]]:
    """Fetch one ticker's upcoming earnings from Finnhub as a calendar backup.

    This path is only used when yfinance fails or returns no upcoming earnings.
    It keeps speculative event gating fail-closed during transient Yahoo outages
    without adding a second request for every healthy ticker.
    """
    api_key = str(getattr(cfg, "finnhub_api_key", "") or "").strip()
    if not api_key:
        return []
    response = session.get(
        "https://finnhub.io/api/v1/calendar/earnings",
        params={
            "from": start.isoformat(), "to": end.isoformat(),
            "symbol": ticker.upper(), "token": api_key,
        },
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Finnhub earnings calendar returned a non-object response")
    rows = payload.get("earningsCalendar", [])
    if not isinstance(rows, list):
        raise ValueError("Finnhub earnings calendar response has invalid earningsCalendar")

    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol") or "").upper()
        if symbol != ticker.upper():
            continue
        event_date = _as_date(row.get("date"))
        if event_date:
            out.append(_event(
                ticker, "earnings", event_date, source="finnhub_earnings_calendar",
                confidence="medium", event_time=row.get("hour"), payload=dict(row),
            ))
    return out


def fetch_finnhub_earnings_bulk(cfg, tickers: Iterable[str], start: date, end: date,
                                *, session=requests) -> list[dict[str, Any]]:
    """Fetch the whole due-earnings set in one provider call.

    Per-ticker calendar requests are still used as a focused fallback. The
    bulk path is what makes complete MEXC/strategy coverage affordable.
    """
    api_key = str(getattr(cfg, "finnhub_api_key", "") or "").strip()
    universe = {str(ticker).upper() for ticker in tickers if ticker}
    if not api_key or not universe:
        return []
    response = session.get(
        "https://finnhub.io/api/v1/calendar/earnings",
        params={"from": start.isoformat(), "to": end.isoformat(), "token": api_key},
        timeout=25,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("earningsCalendar"), list):
        raise ValueError("Finnhub bulk earnings calendar returned an invalid response")
    out: list[dict[str, Any]] = []
    for row in payload["earningsCalendar"]:
        if not isinstance(row, dict):
            continue
        ticker = str(row.get("symbol") or "").upper()
        event_date = _as_date(row.get("date"))
        if ticker not in universe or event_date is None:
            continue
        out.append(_event(
            ticker, "earnings", event_date, source="finnhub_earnings_calendar",
            confidence="high", event_time=row.get("hour"), payload=dict(row),
        ))
    return out


def refresh_bulk_earnings(cfg, conn, tickers: Iterable[str], *,
                          now: datetime | None = None,
                          session=requests) -> dict[str, Any]:
    """Refresh earnings coverage for a large universe without per-name fan-out."""
    point = now or datetime.now()
    universe = list(dict.fromkeys(str(ticker).upper() for ticker in tickers if ticker))
    if not universe:
        return {"status": "empty", "checked": 0, "events": 0, "inserted": 0}
    if not _finnhub_earnings_enabled(cfg):
        return {
            "status": "disabled_entitlement", "checked": 0, "events": 0,
            "inserted": 0, "provider": "finnhub",
        }
    settings = cfg.event_calendar_cfg
    lookback = max(int(settings.get("overnight_lookback_days", 1)), 1)
    lookahead = max(int(settings.get("lookahead_days", 21)), 1)
    start = point.date() - timedelta(days=lookback)
    end = point.date() + timedelta(days=lookahead)
    try:
        events = fetch_finnhub_earnings_bulk(
            cfg, universe, start, end, session=session
        )
    except Exception as exc:
        safe_error = _safe_provider_error(exc)
        db.upsert_source_health(
            conn, source="event_calendar_bulk", status="error",
            data_as_of=point.isoformat(timespec="seconds"), error=safe_error[:500],
            metadata={"checked": len(universe), "events": 0},
        )
        return {
            "status": "error", "checked": len(universe), "events": 0,
            "inserted": 0, "error": safe_error,
        }
    inserted = 0
    for item in events:
        inserted += int(db.save_calendar_event(conn, item)[1])
    checked_at = point.isoformat(timespec="seconds")
    for ticker in universe:
        db.set_setting(conn, f"calendar_checked:{ticker}", checked_at)
        db.set_setting(conn, f"calendar_ok:{ticker}", "1")
    db.upsert_source_health(
        conn, source="event_calendar_bulk", status="ok",
        data_as_of=checked_at, age_minutes=0,
        metadata={
            "checked": len(universe), "events": len(events),
            "inserted": inserted, "provider_calls": 1,
        },
    )
    return {
        "status": "ok", "checked": len(universe), "events": len(events),
        "inserted": inserted,
    }


def _has_upcoming_earnings(events: Iterable[dict[str, Any]], start: date, end: date) -> bool:
    for item in events:
        if item.get("event_type") != "earnings":
            continue
        event_date = _as_date(item.get("event_date"))
        if event_date and start <= event_date <= end:
            return True
    return False


def _fetch_ticker_events(cfg, ticker: str, start: date, end: date) -> list[dict[str, Any]]:
    """Use yfinance first, then verify missing/failing earnings dates with Finnhub."""
    yahoo_error: Exception | None = None
    try:
        events = fetch_yfinance_ticker(ticker)
    except Exception as exc:
        events = []
        yahoo_error = exc

    needs_finnhub = yahoo_error is not None or not _has_upcoming_earnings(events, start, end)
    if (needs_finnhub and _finnhub_earnings_enabled(cfg)
            and getattr(cfg, "finnhub_api_key", "")):
        try:
            finnhub_events = fetch_finnhub_earnings(cfg, ticker, start, end)
            by_fingerprint = {item["fingerprint"]: item for item in events}
            by_fingerprint.update({item["fingerprint"]: item for item in finnhub_events})
            return list(by_fingerprint.values())
        except Exception as exc:
            safe_error = _safe_provider_error(exc)
            if yahoo_error is not None:
                raise RuntimeError(
                    "yfinance calendar failed: "
                    f"{_safe_provider_error(yahoo_error)}; "
                    f"Finnhub calendar failed: {safe_error}"
                ) from exc
            log.info("Finnhub calendar fallback unavailable for %s: %s", ticker, safe_error)

    if yahoo_error is not None:
        raise yahoo_error
    return events


def fetch_yfinance_splits(tickers: set[str], start: date, end: date, *,
                          yf_module=None, max_pages: int = 5) -> list[dict[str, Any]]:
    if not tickers:
        return []
    if yf_module is None:
        import yfinance as yf_module
    calendar = yf_module.Calendars(start=start, end=end)
    out: list[dict[str, Any]] = []
    for page in range(max_pages):
        frame = calendar.get_splits_calendar(limit=100, offset=page * 100, force=page > 0)
        if frame is None or frame.empty:
            break
        for symbol, row in frame.iterrows():
            ticker = str(symbol).upper()
            if ticker not in tickers:
                continue
            raw_date = row.get("Payable On")
            event_date = _as_date(raw_date)
            if not event_date:
                continue
            old = row.get("Old Share Worth")
            new = row.get("Share Worth")
            try:
                event_type = "reverse_split" if float(new) < float(old) else "forward_split"
            except (TypeError, ValueError):
                event_type = "unit_split"
            out.append(_event(
                ticker, event_type, event_date, source="yfinance_splits",
                confidence="medium", event_time=raw_date,
                payload={"old_share_worth": old, "share_worth": new},
            ))
        if len(frame) < 100:
            break
    return out


def fetch_alpaca_actions(cfg, tickers: Iterable[str], start: date, end: date,
                         *, session=requests) -> list[dict[str, Any]]:
    symbols = sorted({str(ticker).upper() for ticker in tickers})
    if not symbols or not cfg.alpaca_api_key or not cfg.alpaca_api_secret:
        return []
    headers = {
        "APCA-API-KEY-ID": cfg.alpaca_api_key,
        "APCA-API-SECRET-KEY": cfg.alpaca_api_secret,
    }
    params: dict[str, Any] = {
        "symbols": ",".join(symbols), "start": start.isoformat(),
        "end": end.isoformat(), "region": "us", "limit": 1000, "sort": "asc",
    }
    out: list[dict[str, Any]] = []
    for _ in range(5):
        response = session.get(
            "https://data.alpaca.markets/v1/corporate-actions",
            headers=headers, params=params, timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        groups = payload.get("corporate_actions", payload)
        if isinstance(groups, dict):
            for group_name, rows in groups.items():
                if not isinstance(rows, list):
                    continue
                event_type = _ALPACA_TYPE_MAP.get(str(group_name), str(group_name).rstrip("s"))
                for row in rows:
                    ticker = str(row.get("symbol") or row.get("initiating_symbol") or "").upper()
                    if ticker not in symbols:
                        continue
                    raw_date = (row.get("process_date") or row.get("ex_date")
                                or row.get("payable_date") or row.get("declaration_date"))
                    event_date = _as_date(raw_date)
                    if event_date:
                        out.append(_event(
                            ticker, event_type, event_date, source="alpaca_corporate_actions",
                            confidence="high", event_time=raw_date, payload=dict(row),
                        ))
        token = payload.get("next_page_token") if isinstance(payload, dict) else None
        if not token:
            break
        params["page_token"] = token
    return out


def _refresh_due(conn, ticker: str, now: datetime, ttl_hours: float) -> bool:
    value = db.get_setting(conn, f"calendar_checked:{ticker}")
    if not value:
        return True
    try:
        checked_at = datetime.fromisoformat(value)
        # Older scheduler jobs wrote local naive timestamps while newer paths
        # persist aware UTC/ET values. Calendar freshness is the same clock
        # comparison either way; normalize before subtracting so a legacy row
        # cannot turn a known earnings date into an unavailable event state.
        if now.tzinfo is not None and checked_at.tzinfo is None:
            checked_at = checked_at.replace(tzinfo=now.tzinfo)
        elif now.tzinfo is None and checked_at.tzinfo is not None:
            checked_at = checked_at.replace(tzinfo=None)
        return now - checked_at >= timedelta(hours=ttl_hours)
    except (TypeError, ValueError):
        return True


def refresh(cfg, conn, tickers: Iterable[str], *, priority_tickers: Iterable[str] = (),
            force: bool = False, now: datetime | None = None,
            lookahead_days: int | None = None) -> dict[str, Any]:
    settings = cfg.event_calendar_cfg
    if not settings.get("enabled", True):
        return {"status": "disabled", "checked": 0, "events": 0, "errors": 0}
    now = now or datetime.now()
    ttl = float(settings.get("refresh_hours", 6))
    maximum = max(int(settings.get("max_tickers_per_refresh", 35)), 1)
    priority = [str(t).upper() for t in priority_tickers if t]
    candidates = list(dict.fromkeys(priority + [str(t).upper() for t in tickers if t]))
    due = [ticker for ticker in candidates if force or _refresh_due(conn, ticker, now, ttl)][:maximum]
    if not due:
        return {"status": "cached", "checked": 0, "events": 0, "errors": 0}
    end = now.date() + timedelta(days=int(
        lookahead_days if lookahead_days is not None else settings.get("lookahead_days", 21)))
    events: list[dict[str, Any]] = []
    errors = 0
    alpaca_status = "not_configured"
    if cfg.alpaca_api_key and cfg.alpaca_api_secret:
        try:
            events.extend(fetch_alpaca_actions(cfg, due, now.date(), end))
            alpaca_status = "ok"
        except Exception as exc:
            errors += 1
            alpaca_status = "error"
            db.upsert_source_health(conn, source="alpaca_corporate_actions", status="error",
                                    error=str(exc)[:500])
            log.info("Alpaca corporate actions unavailable: %s", exc)
    ticker_results: dict[str, tuple[bool, list[dict[str, Any]]]] = {}
    workers = min(max(int(settings.get("fetch_workers", 6)), 1), len(due))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_fetch_ticker_events, cfg, ticker, now.date(), end): ticker
            for ticker in due
        }
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                ticker_results[ticker] = (True, future.result())
            except Exception as exc:
                ticker_results[ticker] = (False, [])
                errors += 1
                log.info("calendar fetch failed for %s: %s", ticker, exc)
    for ticker in due:
        ok, ticker_events = ticker_results.get(ticker, (False, []))
        events.extend(ticker_events)
        db.set_setting(conn, f"calendar_checked:{ticker}", now.isoformat(timespec="seconds"))
        db.set_setting(conn, f"calendar_ok:{ticker}", "1" if ok else "0")
        db.set_setting(conn, f"calendar_actions_ok:{ticker}",
                       "1" if alpaca_status == "ok" else "0")
    try:
        events.extend(fetch_yfinance_splits(set(due), now.date(), end))
    except Exception as exc:
        errors += 1
        log.info("split calendar unavailable: %s", exc)
    inserted = 0
    for item in events:
        inserted += int(db.save_calendar_event(conn, item)[1])
    db.upsert_source_health(
        conn, source="event_calendar", status="ok" if errors < len(due) else "degraded",
        data_as_of=now.isoformat(timespec="seconds"), age_minutes=0,
        metadata={"checked": len(due), "events": len(events), "inserted": inserted,
                  "errors": errors, "alpaca": alpaca_status},
    )
    return {"status": "ok" if errors == 0 else "degraded", "checked": len(due),
            "events": len(events), "inserted": inserted, "errors": errors,
            "alpaca": alpaca_status}


def risk_for_ticker(cfg, conn, ticker: str, mode: str, *, now: datetime | None = None,
                    opportunity_type: str | None = None,
                    lookahead_days: int | None = None) -> dict[str, Any]:
    settings = cfg.event_calendar_cfg
    now = now or datetime.now()
    lookahead = int(lookahead_days if lookahead_days is not None else
                    settings.get("lookahead_days", 21))
    rows = db.upcoming_calendar_events(
        conn, ticker, (now.date() - timedelta(days=7)).isoformat(),
        (now.date() + timedelta(days=lookahead)).isoformat(),
    )
    checked = db.get_setting(conn, f"calendar_checked:{ticker}")
    ok = db.get_setting(conn, f"calendar_ok:{ticker}") == "1"
    refresh_hours = float(settings.get("refresh_hours", 6)) * 2
    fresh_check = False
    if checked:
        try:
            checked_at = datetime.fromisoformat(checked)
            # Scheduler paths use aware New York time while historic DB rows
            # were stored without an offset. Treat a legacy naive row as the
            # same local clock rather than crashing the event gate.
            if now.tzinfo is not None and checked_at.tzinfo is None:
                checked_at = checked_at.replace(tzinfo=now.tzinfo)
            elif now.tzinfo is None and checked_at.tzinfo is not None:
                checked_at = checked_at.replace(tzinfo=None)
            fresh_check = now - checked_at <= timedelta(hours=refresh_hours)
        except ValueError:
            pass

    def result(*, hard_block: bool, reason: str | None, events: list[dict[str, Any]],
               status: str, event_type: str | None = None,
               event_date: date | None = None) -> dict[str, Any]:
        value = {
            "hard_block": hard_block,
            "reason": reason,
            "events": events,
            "calendar_fresh": fresh_check,
            "calendar_status": status,
            "calendar_checked_at": checked,
        }
        value["event_policy"] = _event_policy(
            settings, mode=mode, event_type=event_type, event_date=event_date,
            now_date=now.date(),
        )
        return value
    if mode == "speculative" and (not ok or not fresh_check):
        if settings.get("fail_closed_on_unknown_speculative", False):
            value = result(hard_block=True, reason="event calendar unavailable or stale",
                           events=[], status="UNAVAILABLE")
            value["event_policy"].update({
                "event_state": "DATA_DEGRADED",
                "activation_allowed": False,
                "precise_entry_allowed": False,
            })
            return value
        value = result(hard_block=False, reason="event calendar unavailable or stale",
                       events=[], status="UNAVAILABLE")
        value["event_policy"].update({
            "event_state": "DATA_DEGRADED",
            "readiness_cap": min(float(value["event_policy"]["readiness_cap"]), 70.0),
        })
        return value
        # Unknown is not evidence of an imminent event. Surface the gap, but
        # reserve the hard gate for an actual calendar event we can verify.
        return {
            "hard_block": False,
            "reason": "event calendar unavailable or stale — no known event date",
            "events": [],
            "calendar_fresh": False,
            "calendar_status": "UNAVAILABLE",
        }

    # Calendar providers can revise an earnings date. Keep the immutable raw
    # rows for provenance, but never let an older/lower-confidence forecast
    # win merely because it is closer on the calendar.
    confidence_rank = {"high": 3, "medium": 2, "low": 1}
    earnings_rows = [
        row for row in rows
        if str(row["event_type"]) == "earnings"
        and date.fromisoformat(row["event_date"]) >= now.date()
    ]
    latest_by_source: dict[str, Any] = {}
    for row in earnings_rows:
        source = str(row["source"] or "unknown")
        previous = latest_by_source.get(source)
        if previous is None or str(row["last_seen_at"] or row["created_at"] or "") > str(
            previous["last_seen_at"] or previous["created_at"] or ""
        ):
            latest_by_source[source] = row
    earnings_rows = list(latest_by_source.values())
    active_earnings_date: date | None = None
    if earnings_rows:
        top_rank = max(confidence_rank.get(str(row["confidence"] or "").lower(), 0)
                       for row in earnings_rows)
        top_rows = [row for row in earnings_rows if confidence_rank.get(
            str(row["confidence"] or "").lower(), 0
        ) == top_rank]
        top_dates = {str(row["event_date"]) for row in top_rows}
        if len(top_dates) > 1:
            value = result(
                hard_block=True,
                reason="conflicting equally reliable upcoming earnings dates",
                events=[{
                    "event_type": "earnings", "event_date": row["event_date"],
                    "source": row["source"], "confidence": row["confidence"],
                    "conflicting": True,
                } for row in top_rows],
                status="CONFLICTING",
            )
            value["event_policy"].update({
                "event_state": "DATA_DEGRADED", "event_block": True,
                "activation_allowed": False, "precise_entry_allowed": False,
            })
            return value
        # Within the strongest source tier, a later observation is the current
        # provider view. ``last_seen_at`` is ISO-formatted and comparable here.
        selected = max(top_rows, key=lambda row: str(row["last_seen_at"] or row["created_at"] or ""))
        active_earnings_date = date.fromisoformat(selected["event_date"])

    earnings_days = int(settings.get("block_days_before_earnings", {}).get(mode, 0))
    reorg_days = int(settings.get("block_days_around_reorganization", 5))
    hard_types = set(settings.get("hard_block_event_types", []))
    visible: list[dict[str, Any]] = []
    nearest_earnings: date | None = None
    for row in rows:
        event_date = date.fromisoformat(row["event_date"])
        delta = (event_date - now.date()).days
        trading_delta = trading_days_until(now.date(), event_date)
        item = {"event_type": row["event_type"], "event_date": row["event_date"],
                "source": row["source"], "confidence": row["confidence"], "days": delta,
                "trading_days": trading_delta,
                "retrieved_at": row["last_seen_at"] or row["created_at"]}
        visible.append(item)
        if row["event_type"] == "earnings":
            if active_earnings_date is not None and event_date != active_earnings_date:
                item["superseded_by_higher_confidence_calendar_fact"] = True
                continue
            if nearest_earnings is None or abs(trading_delta) < abs(
                trading_days_until(now.date(), nearest_earnings)
            ):
                nearest_earnings = event_date
            if opportunity_type == "post_earnings_overreaction" and delta <= 0:
                continue
            if 0 <= trading_delta <= earnings_days:
                return result(
                    hard_block=True,
                    reason=f"earnings in {trading_delta} trading day(s) on {row['event_date']}",
                    events=visible, status="AVAILABLE", event_type="earnings",
                    event_date=event_date,
                )
        elif row["event_type"] in hard_types and abs(delta) <= reorg_days:
            return result(
                hard_block=True,
                reason=f"{row['event_type']} within {reorg_days} days ({row['event_date']})",
                events=visible, status="AVAILABLE", event_type=row["event_type"],
                event_date=event_date,
            )
    return result(hard_block=False, reason=None, events=visible, status="AVAILABLE",
                  event_type="earnings" if nearest_earnings else None,
                  event_date=nearest_earnings)


def _post_earnings_fast_lane(cfg, conn, event: dict[str, Any] | None, *,
                              ticker: str, mode: str, now: datetime,
                              risk: dict[str, Any]) -> dict[str, Any] | None:
    """Return a narrowly-scoped post-earnings calendar override, if proven.

    The ordinary calendar gate remains the default. This is available only to
    an opening-watch event that was built from a real earnings-calendar row
    and confirmed again on fresh opening structure. It never relaxes quote,
    risk, structure, R:R, size, or agent gates.
    """
    settings = cfg.event_calendar_cfg.get("post_earnings_fast_lane", {}) or {}
    payload = dict((event or {}).get("payload") or {})
    if not settings.get("enabled", False):
        return None
    if mode not in {str(item).lower() for item in settings.get(
        "allowed_modes", ["opportunity", "speculative"]
    )}:
        return None
    if (event or {}).get("event_kind") != "opening" or (event or {}).get(
        "event_type"
    ) not in {"post_earnings_continuation", "post_earnings_reclaim"}:
        return None
    if (event or {}).get("severity") != "critical" or not payload.get(
        "post_earnings_fast_lane"
    ):
        return None
    confirmation = dict(payload.get("opening_confirmation") or {})
    if not all(bool(confirmation.get(key)) for key in (
        "fresh", "above_vwap", "positive_5m", "no_chase"
    )):
        return None
    event_id = payload.get("calendar_event_id")
    if not event_id:
        return None
    row = conn.execute(
        "SELECT ticker, event_type, event_date FROM corporate_calendar_events WHERE id=?",
        (event_id,),
    ).fetchone()
    if row is None or str(row["ticker"]).upper() != str(ticker).upper():
        return None
    if row["event_type"] != "earnings":
        return None
    event_date = _as_date(row["event_date"])
    if event_date is None:
        return None
    max_after = int(settings.get("max_trading_days_after_earnings", 1))
    sessions = trading_days_until(event_date, now.date())
    if sessions < 0 or sessions > max_after:
        return None
    policy = dict(risk.get("event_policy") or {})
    policy.update({
        "event_state": "POST_EARNINGS_FAST_LANE",
        "event_block": False,
        "event_type": "earnings",
        "event_date": event_date.isoformat(),
        "event_trading_days": -sessions,
        "event_risk": "HIGH",
        "catalyst_quality": "HIGH_IMPACT",
        "catalyst_direction": "PRICE_CONFIRMED_POST_EVENT",
        "event_tradability": "CONFIRMED_OPENING_REVIEW",
        "readiness_cap": min(
            100.0, float(settings.get("max_current_entry_readiness", 70.0))
        ),
        "activation_allowed": True,
        "precise_entry_allowed": True,
        "levels_status": "CURRENT",
        "recalculation_required": False,
    })
    return {
        "hard_block": False,
        "reason": None,
        "events": risk.get("events", []),
        "calendar_fresh": risk.get("calendar_fresh", False),
        "calendar_status": risk.get("calendar_status", "AVAILABLE"),
        "event_policy": policy,
        "post_earnings_fast_lane": {
            "calendar_event_id": int(event_id),
            "event_type": (event or {}).get("event_type"),
            "readiness_cap": policy["readiness_cap"],
            "opening_confirmation": confirmation,
        },
    }


def apply_risks(cfg, conn, report: dict[str, Any], opportunities: list[dict[str, Any]],
                quotes: dict[str, Any], *, now: datetime | None = None,
                fast_lane_event: dict[str, Any] | None = None) -> dict[str, Any]:
    """Attach pure gate decisions to existing candidate objects and quotes."""
    now = now or datetime.now()
    summary: dict[str, Any] = {}
    for candidate in report.get("buy_candidates", []):
        risk = risk_for_ticker(cfg, conn, candidate["ticker"], "core", now=now)
        risk = (_post_earnings_fast_lane(
            cfg, conn, fast_lane_event, ticker=candidate["ticker"], mode="core",
            now=now, risk=risk
        ) or risk)
        candidate["calendar_risk"] = risk
        candidate["calendar_block_reason"] = risk["reason"] if risk["hard_block"] else None
        summary[f"core:{candidate['ticker']}"] = risk
    for candidate in opportunities:
        risk = risk_for_ticker(
            cfg, conn, candidate["ticker"], "opportunity", now=now,
            opportunity_type=candidate.get("type"),
        )
        risk = (_post_earnings_fast_lane(
            cfg, conn, fast_lane_event, ticker=candidate["ticker"],
            mode="opportunity", now=now, risk=risk
        ) or risk)
        candidate["calendar_risk"] = risk
        candidate["calendar_block_reason"] = risk["reason"] if risk["hard_block"] else None
        summary[f"opportunity:{candidate['ticker']}"] = risk
    for ticker, quote in quotes.items():
        # A MEXC contract is not an SEC ticker.  Its adapter supplies the
        # underlying equity so the same earnings/corporate-action hard gate is
        # still enforced instead of failing closed on an unrecognised symbol.
        calendar_supported = (quote.get("calendar_supported") if isinstance(quote, dict)
                              else getattr(quote, "calendar_supported", None))
        calendar_ticker = (quote.get("calendar_ticker") if isinstance(quote, dict)
                           else getattr(quote, "calendar_ticker", None))
        if calendar_supported is False:
            # A missing provider mapping is a visible data limitation, not
            # proof of event risk. Known mapped events still block above.
            risk = {
                "hard_block": False,
                "reason": "corporate calendar is unavailable for this MEXC underlying",
                "events": [],
                "calendar_fresh": False,
                "calendar_status": "UNAVAILABLE",
            }
        else:
            calendar_ticker = calendar_ticker or ticker
            risk = risk_for_ticker(cfg, conn, str(calendar_ticker), "speculative", now=now)
            risk = (_post_earnings_fast_lane(
                cfg, conn, fast_lane_event, ticker=str(calendar_ticker),
                mode="speculative", now=now, risk=risk
            ) or risk)
        try:
            setattr(quote, "calendar_risk", risk)
            setattr(quote, "calendar_block_reason", risk["reason"] if risk["hard_block"] else None)
            setattr(quote, "calendar_ticker", str(calendar_ticker).upper() if calendar_ticker else None)
        except Exception:
            if isinstance(quote, dict):
                quote["calendar_risk"] = risk
                quote["calendar_block_reason"] = risk["reason"] if risk["hard_block"] else None
                quote["calendar_ticker"] = str(calendar_ticker).upper() if calendar_ticker else None
        summary[f"speculative:{ticker}"] = risk
    return summary
