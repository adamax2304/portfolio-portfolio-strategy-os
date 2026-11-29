"""Calendar-driven after-hours, premarket, and opening-range event handling."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from zoneinfo import ZoneInfo

from services import db

log = logging.getLogger("overnight_events")
ET = ZoneInfo("America/New_York")
ACTIVE_STATUSES = {
    "scheduled", "news_detected", "afterhours", "premarket",
    "opening", "armed_watch", "wait", "data_blocked",
}


def _now_et(now: datetime | None = None) -> datetime:
    point = now or datetime.now(ET)
    if point.tzinfo is None:
        return point.replace(tzinfo=ET)
    return point.astimezone(ET)


def _settings(cfg) -> dict[str, Any]:
    return dict(cfg.event_monitor_cfg.get("overnight") or {})


def _setting_time(settings: dict[str, Any], key: str, default: time) -> time:
    raw = str(settings.get(key, default.strftime("%H:%M"))).strip()
    try:
        return datetime.strptime(raw, "%H:%M").time()
    except ValueError:
        return default


def _fingerprint(*parts: Any) -> str:
    raw = "|".join(str(part or "").strip().lower() for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _send(cfg, text: str, sender: Callable[..., bool] | None = None) -> bool:
    if not cfg.is_telegram_ready():
        return False
    if sender is None:
        from services import digest
        sender = digest.send_to_telegram
    try:
        return bool(sender(cfg.telegram_token, cfg.allowed_chat_id, text))
    except Exception:
        log.exception("overnight Telegram send failed")
        return False


def full_universe(cfg, conn) -> list[str]:
    """All eligible underlying equities; MEXC contributes identity only."""
    from services import mexc_stock_futures, strategic_universe

    ordered: list[str] = []

    def add(values: Iterable[str]) -> None:
        for raw in values:
            ticker = str(raw or "").upper().strip()
            if ticker and ticker not in ordered and not ticker.startswith("MEXC:"):
                ordered.append(ticker)

    from services import core_ig_qs
    add(row["ticker"] for row in core_ig_qs.active_portfolio_holdings(cfg, conn))
    add(row["ticker"] for row in db.get_watch_items(conn))
    if core_ig_qs.enabled(cfg):
        add(core_ig_qs.validate(cfg))
        for mode in ("opportunity", "speculative"):
            add(strategic_universe.tickers(cfg, mode))
    else:
        for mode in ("core", "opportunity", "speculative"):
            add(strategic_universe.tickers(cfg, mode))
    add(
        str(row.get("underlying_ticker") or "").upper()
        for row in db.active_mexc_stock_futures(conn)
    )
    limit = max(int(_settings(cfg).get("calendar_universe_limit", 500)), 1)
    return ordered[:limit]


def refresh_calendar(cfg, conn, *, now: datetime | None = None,
                     force: bool = False) -> dict[str, Any]:
    from services import event_calendar

    point = _now_et(now)
    key = "overnight_bulk_calendar_checked"
    checked = db.get_setting(conn, key)
    refresh_hours = max(float(_settings(cfg).get("bulk_calendar_refresh_hours", 12)), 1)
    if not force and checked:
        try:
            if point.replace(tzinfo=None) - datetime.fromisoformat(checked) < timedelta(
                hours=refresh_hours
            ):
                return {"status": "cached", "checked": 0, "events": 0, "inserted": 0}
        except ValueError:
            pass
    result = event_calendar.refresh_bulk_earnings(
        cfg, conn, full_universe(cfg, conn), now=point.replace(tzinfo=None)
    )
    if result.get("status") == "ok":
        db.set_setting(conn, key, point.replace(tzinfo=None).isoformat(timespec="seconds"))
    return result


def queue_calendar_events(cfg, conn, *, now: datetime | None = None) -> dict[str, Any]:
    """Promote yesterday/today/tomorrow earnings into a durable priority queue."""
    from services import mexc_stock_futures, strategic_universe

    point = _now_et(now)
    lookback = max(int(_settings(cfg).get("queue_lookback_days", 1)), 1)
    lookahead = max(int(_settings(cfg).get("queue_lookahead_days", 1)), 1)
    start = (point.date() - timedelta(days=lookback)).isoformat()
    end = (point.date() + timedelta(days=lookahead)).isoformat()
    raw_rows = conn.execute(
        """SELECT * FROM corporate_calendar_events
           WHERE event_type='earnings' AND event_date BETWEEN ? AND ?
           ORDER BY event_date, ticker""",
        (start, end),
    ).fetchall()
    grouped: dict[tuple[str, str], Any] = {}

    def source_rank(row: Any) -> tuple[int, int]:
        event_time = str(row["event_time"] or "").lower()
        timed = int(any(token in event_time for token in (
            "bmo", "amc", "before", "after", "pre-market", "post-market"
        )))
        confidence = {"high": 2, "medium": 1}.get(str(row["confidence"]), 0)
        return timed, confidence

    for row in raw_rows:
        key = (str(row["ticker"]).upper(), str(row["event_date"]))
        current = grouped.get(key)
        if current is None or source_rank(row) > source_rank(current):
            grouped[key] = row
    rows = list(grouped.values())
    from services import core_ig_qs
    holdings = {
        str(row["ticker"]).upper()
        for row in core_ig_qs.active_portfolio_holdings(cfg, conn)
    }
    strategic = set(core_ig_qs.validate(cfg) if core_ig_qs.enabled(cfg)
                    else strategic_universe.tickers(cfg, "core"))
    strategic.update(strategic_universe.tickers(cfg, "opportunity"))
    inserted = 0
    for row in rows:
        ticker = str(row["ticker"]).upper()
        execution = mexc_stock_futures.execution_ticker_for_underlying(
            cfg, conn, ticker
        )
        priority = 70.0
        priority += 15.0 if ticker in holdings else 0.0
        priority += 10.0 if execution else 0.0
        priority += 5.0 if ticker in strategic else 0.0
        _, is_new = db.upsert_overnight_event(conn, {
            "ticker": ticker,
            "execution_ticker": execution,
            "event_type": "earnings",
            "event_date": row["event_date"],
            "event_time": row["event_time"],
            "source": row["source"],
            "source_event_id": row["id"],
            "status": "scheduled",
            "priority_score": priority,
            "payload": {
                "calendar_confidence": row["confidence"],
                "calendar_payload": json.loads(row["payload_json"] or "{}"),
            },
        })
        inserted += int(is_new)
    return {"status": "ok", "eligible": len(rows), "inserted": inserted}


def _queue_rows(cfg, conn, *, now: datetime | None = None,
                limit: int | None = None) -> list[Any]:
    point = _now_et(now)
    return list(db.overnight_events(
        conn,
        start_date=(point.date() - timedelta(days=1)).isoformat(),
        end_date=(point.date() + timedelta(days=1)).isoformat(),
        statuses=ACTIVE_STATUSES,
        limit=limit or max(int(_settings(cfg).get("active_queue_limit", 40)), 1),
    ))


def _calendar_phase(row: Any) -> str:
    value = str(row["event_time"] or "").lower()
    if any(token in value for token in ("bmo", "before", "pre-market", "pre market")):
        return "before_market"
    if any(token in value for token in ("amc", "after", "post-market", "post market")):
        return "after_market"
    return "unknown"


def _row_is_due(row: Any, point: datetime) -> bool:
    """Whether this earnings event belongs to the *current* overnight/opening window.

    A calendar row must not become a permanent ``due`` item after its date.
    In particular, a Tuesday after-close report can be reviewed Tuesday
    evening and Wednesday morning/opening only; Wednesday's regular-session
    move is not a new after-hours earnings gap.
    """
    event_date = date.fromisoformat(str(row["event_date"]))
    phase = _calendar_phase(row)
    current = point.time().replace(tzinfo=None)

    if phase == "before_market":
        return (
            point.date() == event_date
            and time(4, 0) <= current <= time(10, 30)
        )

    # ``unknown`` is deliberately treated like an after-close event. It may
    # be reviewed after the calendar date and at the following opening, but
    # only a fresh post-close quote can generate an alert (see run_watch()).
    return (
        point.date() == event_date and current >= time(16, 0)
    ) or (
        point.date() == event_date + timedelta(days=1)
        and time(4, 0) <= current <= time(10, 30)
    )


def active_rows(cfg, conn, *, now: datetime | None = None,
                limit: int | None = None) -> list[Any]:
    point = _now_et(now)
    requested = limit or max(int(_settings(cfg).get("active_queue_limit", 40)), 1)
    filtered = [
        row for row in _queue_rows(cfg, conn, now=point, limit=max(requested * 3, requested))
        if _row_is_due(row, point)
    ]
    return filtered[:requested]


def opening_priority_tickers(cfg, conn, *, now: datetime | None = None) -> list[str]:
    limit = max(int(_settings(cfg).get("opening_priority_limit", 12)), 1)
    return [str(row["ticker"]).upper() for row in active_rows(
        cfg, conn, now=now, limit=limit
    )]


def _rotating_rows(conn, rows: list[Any], *, limit: int,
                   cursor_key: str, sticky_count: int = 4) -> list[Any]:
    if len(rows) <= limit:
        return rows
    sticky_count = min(max(int(sticky_count), 0), limit)
    sticky = rows[:sticky_count]
    rotating = rows[sticky_count:]
    try:
        cursor = int(db.get_setting(conn, cursor_key, "0") or 0)
    except (TypeError, ValueError):
        cursor = 0
    cursor %= max(len(rotating), 1)
    slots = limit - len(sticky)
    selected = [
        rotating[(cursor + index) % len(rotating)]
        for index in range(min(slots, len(rotating)))
    ]
    db.set_setting(
        conn, cursor_key,
        str((cursor + len(selected)) % max(len(rotating), 1)),
    )
    return sticky + selected


def _targeted_news(cfg, conn, rows: list[Any], *, now: datetime) -> dict[str, list[dict[str, Any]]]:
    from services import news

    limit = max(int(_settings(cfg).get("news_tickers_per_run", 12)), 1)
    selected_rows = _rotating_rows(
        conn, rows, limit=limit, cursor_key="overnight_news_cursor",
        sticky_count=int(_settings(cfg).get("news_sticky_tickers", 4)),
    )
    tickers = [str(row["ticker"]).upper() for row in selected_rows]
    if not tickers:
        return {}
    provider_status: dict[str, dict[str, Any]] = {}
    items = news.run_pipeline(
        cfg.news_cfg, tickers, set(), set(tickers), sector_of=cfg.sector_of,
        now=now.replace(tzinfo=None), finnhub_api_key=cfg.finnhub_api_key,
        alpaca_cfg=cfg,
        provider_status=provider_status,
    )
    news.persist_provider_health(conn, provider_status)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        payload = item.as_dict()
        db.save_news_item(conn, payload)
        grouped.setdefault(item.ticker.upper(), []).append(payload)
    return grouped


def _quote(cfg, ticker: str, *, now: datetime) -> dict[str, Any]:
    from services import live_quote

    result = live_quote.fetch_finnhub_quote(
        cfg, ticker, cache_dir=Path(cfg.root) / "cache",
        include_cache_metadata=True,
    )
    timestamp = result.get("timestamp")
    age = None
    as_of = None
    if timestamp:
        quote_dt = datetime.fromtimestamp(int(timestamp), tz=timezone.utc)
        age = max((now.astimezone(timezone.utc) - quote_dt).total_seconds(), 0.0)
        as_of = quote_dt.astimezone(ET).isoformat(timespec="seconds")
    price = result.get("price")
    previous_close = result.get("prev_close")
    gap = None
    if price is not None and previous_close not in (None, 0):
        gap = (float(price) / float(previous_close) - 1.0) * 100.0
    observed_session = "UNAVAILABLE"
    if as_of:
        observed = datetime.fromisoformat(as_of)
        observed_time = observed.time().replace(tzinfo=None)
        if time(4, 0) <= observed_time < time(9, 30):
            observed_session = "PRE_MARKET"
        elif time(9, 30) <= observed_time < time(16, 0):
            observed_session = "REGULAR"
        elif time(16, 0) <= observed_time <= time(20, 30):
            observed_session = "AFTER_HOURS"
        else:
            observed_session = "CLOSED"

    return {
        "status": result.get("status"), "price": price,
        "previous_close": previous_close, "gap_pct": round(gap, 3) if gap is not None else None,
        "as_of": as_of, "age_seconds": age,
        "freshness": live_quote.classify_freshness(age, cfg),
        # The quote timestamp, rather than scan wall-clock time, decides its
        # session. Otherwise a 15:45 regular-session price can be mislabeled
        # as an after-hours earnings gap at 16:00.
        "session": observed_session,
        "requested_session": live_quote.market_session(now),
        "source": "finnhub", "cache_hit": bool(result.get("cache_hit", False)),
    }


def _best_news(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not items:
        return None
    return max(items, key=lambda item: float(item.get("relevance") or 0.0))


def _news_matches_ticker(item: dict[str, Any] | None, ticker: str) -> bool:
    """Only show a headline when the text independently names its ticker.

    Vendor company-news feeds occasionally return a related-company story.
    Calendar alerts are informational, so a false association is worse than
    omitting a headline. Price/action gates never rely on this helper.
    """
    if not item:
        return False
    import re

    symbol = str(ticker or "").upper().strip()
    headline = str(item.get("headline") or "").upper()
    return bool(symbol and re.search(rf"(?<![A-Z0-9]){re.escape(symbol)}(?![A-Z0-9])", headline))


def _quote_is_fresh_for_session(quote: dict[str, Any], point: datetime,
                                expected_session: str) -> bool:
    """Require a fresh quote produced in the actual pre/after-market session."""
    if str(quote.get("freshness") or "").upper() != "FRESH":
        return False
    if str(quote.get("session") or "").upper() != expected_session:
        return False
    raw = quote.get("as_of")
    if not raw:
        return False
    try:
        observed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return False
    if observed.tzinfo is None:
        observed = observed.replace(tzinfo=ET)
    observed = observed.astimezone(ET)
    if observed.date() != point.date():
        return False
    observed_time = observed.time().replace(tzinfo=None)
    if expected_session == "AFTER_HOURS":
        # Do not turn the 16:00 cash close into an after-hours gap. Waiting
        # two minutes still catches genuine post-report movement promptly.
        return observed_time >= time(16, 2)
    return observed_time >= time(4, 0)


def _gap_digest_text(candidates: list[tuple[Any, dict[str, Any]]], *,
                     session: str, limit: int) -> str:
    ordered = sorted(candidates, key=lambda item: abs(float(item[1]["gap_pct"])), reverse=True)
    shown = ordered[:max(limit, 1)]
    lines = [
        f"🌙 EARNINGS GAP WATCH — {session.replace('_', ' ')}",
        f"Verified moves vs prior close: {len(candidates)}",
    ]
    for row, quote in shown:
        execution = row["execution_ticker"] or "broker / underlying"
        lines.append(
            f"• {row['ticker']} {float(quote['gap_pct']):+.1f}% | {execution}"
        )
    remaining = len(candidates) - len(shown)
    if remaining:
        lines.append(f"• +{remaining} more recorded in the event queue")
    lines.extend([
        "",
        "Informational only — no entry is approved.",
        "Only an opening-range/Armed Watch confirmation can produce a trade signal.",
    ])
    return "\n".join(lines)


def _afterhours_text(row: Any, quote: dict[str, Any],
                     news_item: dict[str, Any] | None) -> str:
    gap = quote.get("gap_pct")
    gap_text = f"{gap:+.1f}%" if gap is not None else "UNAVAILABLE"
    execution = row["execution_ticker"] or "broker / underlying"
    headline = (
        str(news_item.get("headline")) if news_item else
        f"Scheduled {row['event_type']} event"
    )
    return (
        "🌙 MAJOR OVERNIGHT EVENT\n"
        f"Ticker: {row['ticker']} | Execution: {execution}\n"
        f"Event: {row['event_type'].upper()} | Gap: {gap_text}\n"
        f"News: {headline}\n"
        "State: PREMARKET REVIEW QUEUED\n"
        "No entry is approved yet. Opening-range confirmation is required."
    )


def run_watch(cfg, conn, *, now: datetime | None = None, send: bool = True,
              items_by_ticker: dict[str, list[dict[str, Any]]] | None = None,
              quote_fetcher: Callable[..., dict[str, Any]] | None = None,
              sender: Callable[..., bool] | None = None,
              force_calendar: bool = False) -> dict[str, Any]:
    """Collect post-report news/quotes and keep the opening queue warm."""
    point = _now_et(now)
    settings = _settings(cfg)
    if not settings.get("enabled", True):
        return {"status": "disabled", "queued": 0, "alerts_sent": 0}
    current = point.time().replace(tzinfo=None)
    # Start after the cash close. 15:45–16:00 is still the regular session;
    # treating it as after-hours was the direct cause of false "gaps".
    afterhours_start = _setting_time(settings, "afterhours_start", time(16, 5))
    afterhours = afterhours_start <= current <= time(20, 30)
    premarket = time(4, 0) <= current <= time(9, 25)
    if not (afterhours or premarket):
        return {"status": "outside_window", "queued": 0, "alerts_sent": 0}
    expected_session = "AFTER_HOURS" if afterhours else "PRE_MARKET"
    calendar = refresh_calendar(cfg, conn, now=point, force=force_calendar)
    queued = queue_calendar_events(cfg, conn, now=point)
    all_rows = _queue_rows(cfg, conn, now=point)
    rows = _rotating_rows(
        conn, all_rows,
        limit=max(int(settings.get("quote_tickers_per_run", 20)), 1),
        cursor_key="overnight_quote_cursor",
        sticky_count=int(settings.get("news_sticky_tickers", 4)),
    )
    news_by_ticker = (
        items_by_ticker if items_by_ticker is not None
        else _targeted_news(cfg, conn, rows, now=point)
    )
    quote_fn = quote_fetcher or (lambda ticker, now: _quote(cfg, ticker, now=now))
    alerts = 0
    alert_events = 0
    updates = 0
    gap_threshold = float(settings.get("major_gap_alert_pct", 4.0))
    alert_candidates: list[tuple[Any, dict[str, Any]]] = []
    for row in rows:
        ticker = str(row["ticker"]).upper()
        raw_news_item = _best_news(news_by_ticker.get(ticker, []))
        news_item = raw_news_item if _news_matches_ticker(raw_news_item, ticker) else None
        quote = quote_fn(ticker, now=point)
        gap = quote.get("gap_pct")
        # A scheduled calendar item is not a verified catalyst by itself.
        # It may enrich stored research, but neither a loosely related
        # headline nor a calendar date can generate a Telegram alert.
        material_news = bool(
            news_item
            and float(news_item.get("relevance") or 0.0)
            >= float(settings.get("minimum_news_relevance", 1.5))
        )
        due = _row_is_due(row, point)
        status = (
            "news_detected" if material_news else
            "afterhours" if due and quote.get("session") == "AFTER_HOURS" else
            "premarket" if due and quote.get("session") == "PRE_MARKET" else
            "scheduled"
        )
        action_state = (
            "PREMARKET_REVIEW_QUEUED" if due else "AWAITING_SCHEDULED_EVENT"
        )
        priority = float(row["priority_score"] or 0)
        if gap is not None:
            priority += min(abs(float(gap)), 20.0)
        db.update_overnight_event(
            conn, row["id"], status=status, priority_score=priority,
            headline=news_item.get("headline") if news_item else row["headline"],
            sentiment=news_item.get("sentiment") if news_item else row["sentiment"],
            gap_pct=gap, last_price=quote.get("price"),
            previous_close=quote.get("previous_close"),
            quote_as_of=quote.get("as_of"), quote_freshness=quote.get("freshness"),
            action_state=action_state,
        )
        bucket = round(float(gap or 0) / 2) * 2
        _, is_new = db.save_overnight_update(conn, {
            "queue_id": row["id"], "phase": quote.get("session") or "OVERNIGHT",
            "status": status, "price": quote.get("price"),
            "previous_close": quote.get("previous_close"), "gap_pct": gap,
            "as_of": quote.get("as_of"), "data_freshness": quote.get("freshness"),
            "action_state": action_state,
            "payload": {"quote": quote, "news": news_item},
            "fingerprint": _fingerprint(row["id"], status, bucket, news_item and news_item.get("url")),
        })
        updates += int(is_new)
        should_alert = (
            due
            and gap is not None
            and abs(float(gap)) >= gap_threshold
            and _quote_is_fresh_for_session(quote, point, expected_session)
        )
        flag = (
            "afterhours_alert_sent"
            if expected_session == "AFTER_HOURS"
            else "premarket_alert_sent"
        )
        if should_alert and not bool(row[flag]):
            alert_candidates.append((row, quote))

    # A volatile earnings evening can contain dozens of calendar names. Send
    # one bounded summary instead of a message per ticker. Every candidate is
    # still persisted, and the opening engine remains responsible for actual
    # Armed Watch / trade-signal decisions.
    session_key = expected_session.lower()
    digest_key = f"overnight_gap_digest:{point.date().isoformat()}:{session_key}"
    sent_count = int(db.get_setting(conn, digest_key, "0") or 0)
    max_digests = max(int(settings.get("max_gap_digests_per_session", 1)), 0)
    if send and alert_candidates and sent_count < max_digests:
        if _send(
            cfg,
            _gap_digest_text(
                alert_candidates,
                session=expected_session,
                limit=int(settings.get("max_gap_digest_items", 5)),
            ),
            sender,
        ):
            for row, _quote_data in alert_candidates:
                flag = (
                    "afterhours_alert_sent"
                    if expected_session == "AFTER_HOURS"
                    else "premarket_alert_sent"
                )
                db.update_overnight_event(conn, row["id"], **{flag: 1})
            db.set_setting(conn, digest_key, str(sent_count + 1))
            alerts = 1
            alert_events = len(alert_candidates)
    return {
        "status": "ok", "calendar": calendar, "queue": queued,
        "queued": len(rows), "updates": updates, "alerts_sent": alerts,
        "alert_events": alert_events,
    }


def _premarket_report_text(rows: list[Any]) -> str:
    lines = ["🌅 OVERNIGHT EARNINGS QUEUE", f"Events under review: {len(rows)}"]
    for row in rows[:10]:
        gap = row["gap_pct"]
        gap_text = f"{float(gap):+.1f}%" if gap is not None else "gap unavailable"
        headline = str(row["headline"] or "scheduled earnings")
        if len(headline) > 92:
            headline = headline[:89] + "..."
        lines.append(f"• {row['ticker']} {gap_text} — {headline}")
    lines.extend([
        "",
        "Opening policy: no first-candle chase and no falling-knife entry.",
        "Fresh 5m/15m confirmation is required before BUY or ARMED WATCH.",
    ])
    return "\n".join(lines)


def run_premarket_report(cfg, conn, *, now: datetime | None = None,
                         send: bool = True,
                         sender: Callable[..., bool] | None = None) -> dict[str, Any]:
    point = _now_et(now)
    rows = active_rows(cfg, conn, now=point)
    minimum_gap = float(_settings(cfg).get("premarket_report_min_gap_pct", 2.0))
    selected = [
        row for row in rows
        if (
            str(row["quote_freshness"] or "").upper() == "FRESH"
            and row["gap_pct"] is not None
            and abs(float(row["gap_pct"])) >= minimum_gap
            and not bool(row["premarket_alert_sent"])
        )
    ]
    sent = False
    if send and selected:
        sent = _send(cfg, _premarket_report_text(selected), sender)
        if sent:
            for row in selected:
                db.update_overnight_event(conn, row["id"], premarket_alert_sent=1)
    return {"status": "ok", "events": len(selected), "telegram_sent": sent}


def _opening_action(snapshot: dict[str, Any], settings: dict[str, Any],
                    now: datetime) -> str:
    gap = float(snapshot.get("change_pct") or 0.0)
    as_of_raw = snapshot.get("as_of")
    bars_ready = now.time() >= time(9, 35)
    if as_of_raw:
        try:
            as_of = datetime.fromisoformat(str(as_of_raw).replace("Z", "+00:00"))
            if as_of.tzinfo:
                as_of = as_of.astimezone(ET)
            bars_ready = bars_ready and as_of.time() >= time(9, 35)
        except ValueError:
            pass
    if not bars_ready:
        return "WAIT_OPENING_RANGE"
    above_vwap = (
        snapshot.get("distance_from_vwap_pct") is not None
        and float(snapshot["distance_from_vwap_pct"]) >=
        float(settings.get("minimum_vwap_reclaim_pct", -0.2))
    )
    change_5m = snapshot.get("change_5m_pct")
    positive_bar = change_5m is not None and float(change_5m) >= 0
    no_chase = abs(gap) >= float(settings.get("no_chase_gap_pct", 8.0))
    if gap > 0:
        # A large post-earnings gap is useful information, but the first
        # opening impulse is not an entry. It may become eligible on a later
        # cycle only after the extension itself has compressed below the
        # configured threshold.
        if no_chase:
            return "NO_CHASE"
        if above_vwap and positive_bar:
            return "ARMED_WATCH_CONTINUATION"
        return "WAIT_CONFIRMATION"
    if above_vwap and positive_bar:
        return "ARMED_WATCH_RECLAIM"
    return "WAIT_STABILIZATION"


def _opening_volume_confirmation(snapshot: dict[str, Any], settings: dict[str, Any]) -> str:
    """Describe volume quality without making it an opening-entry gate."""
    rvol = snapshot.get("relative_volume")
    if (str(snapshot.get("relative_volume_status") or "").upper() != "AVAILABLE"
            or rvol is None):
        return "UNAVAILABLE"
    return ("CONFIRMED" if float(rvol) >= float(
        settings.get("opening_min_relative_volume", 1.2)
    ) else "WEAK")


def _opening_text(row: Any, snapshot: dict[str, Any], action: str) -> str:
    gap = float(snapshot.get("change_pct") or 0.0)
    rvol = snapshot.get("relative_volume")
    rvol_text = f"{float(rvol):.2f}x" if rvol is not None else "UNAVAILABLE"
    return (
        "🔔 EARNINGS GAP — OPENING REVIEW\n"
        f"Ticker: {row['ticker']} | Gap: {gap:+.1f}%\n"
        f"RVOL: {rvol_text} ({snapshot.get('opening_volume_confirmation', 'UNAVAILABLE')}) | VWAP distance: "
        f"{snapshot.get('distance_from_vwap_pct', 'UNAVAILABLE')}\n"
        f"State: {action}\n"
        "No automatic order was placed. Fresh opening structure is required."
    )


def _opening_event(cfg, conn, row: Any, snapshot: dict[str, Any],
                   action: str, now: datetime) -> dict[str, Any]:
    from services import event_monitor

    ticker = str(row["ticker"]).upper()
    modes = event_monitor.modes_for_ticker(cfg, conn, ticker)
    event_type = (
        "post_earnings_continuation"
        if action == "ARMED_WATCH_CONTINUATION"
        else "post_earnings_reclaim"
    )
    payload = dict(snapshot)
    payload.update({
        "calendar_event_id": row["source_event_id"],
        "queue_id": row["id"],
        "review_priority": "critical",
        "action_state": action,
        "execution_ticker": row["execution_ticker"],
        # The calendar gate may be relaxed only inside this same event-trigger
        # run, after a fresh opening structure has been checked again.
        "post_earnings_fast_lane": True,
        "opening_confirmation": {
            "fresh": True,
            "above_vwap": snapshot.get("distance_from_vwap_pct") is not None
            and float(snapshot["distance_from_vwap_pct"]) >= float(
                _settings(cfg).get("minimum_vwap_reclaim_pct", -0.2)
            ),
            "positive_5m": snapshot.get("change_5m_pct") is not None
            and float(snapshot["change_5m_pct"]) >= 0,
            "no_chase": abs(float(snapshot.get("change_pct") or 0.0))
            < float(_settings(cfg).get("no_chase_gap_pct", 8.0)),
        },
    })
    return {
        "event_kind": "opening",
        "ticker": ticker,
        "modes": modes,
        "modes_json": json.dumps(modes),
        "event_type": event_type,
        "severity": "critical",
        "headline": f"{ticker} {event_type.replace('_', ' ')}",
        "url": None,
        "source": snapshot.get("source") or "external_intraday",
        "occurred_at": snapshot.get("as_of") or now.isoformat(timespec="seconds"),
        "payload": payload,
        "payload_json": json.dumps(payload, ensure_ascii=False, default=str),
        "fingerprint": _fingerprint(
            "opening", ticker, row["event_date"], event_type
        ),
        "gate_status": "eligible",
        "trigger_reason": (
            f"calendar-priority earnings gap passed opening confirmation: {action}"
        ),
    }


def run_opening_watch(cfg, conn, provider=None, *, now: datetime | None = None,
                      send: bool = True,
                      snapshots: list[dict[str, Any]] | None = None,
                      sender: Callable[..., bool] | None = None) -> dict[str, Any]:
    """Recheck earnings gaps with fresh 5m/15m data before the trade pipeline."""
    point = _now_et(now)
    settings = _settings(cfg)
    if not settings.get("enabled", True):
        return {"status": "disabled", "events_seen": 0, "dispatched": []}
    current = point.time().replace(tzinfo=None)
    if not time(9, 30) <= current <= time(10, 30):
        return {"status": "outside_window", "events_seen": 0, "dispatched": []}
    opening_limit = max(int(settings.get("opening_priority_limit", 12)), 1)
    rows = active_rows(cfg, conn, now=point, limit=opening_limit)
    by_ticker = {str(row["ticker"]).upper(): row for row in rows}
    targets = list(by_ticker)
    if snapshots is None:
        from services import intraday_data
        fetched = intraday_data.fetch_snapshots(cfg, targets, now=point)
        snapshots = fetched.get("snapshots", [])
    alerts = 0
    events: list[dict[str, Any]] = []
    updates = 0
    stale_snapshots = 0
    gap_threshold = float(settings.get("major_gap_alert_pct", 4.0))
    maximum_age = float(cfg.intraday_data_cfg.get("max_snapshot_age_minutes", 15))
    from services import data_quality
    for snapshot in snapshots:
        ticker = str(snapshot.get("ticker") or "").upper()
        row = by_ticker.get(ticker)
        if row is None or snapshot.get("change_pct") is None:
            continue
        quality = data_quality.snapshot_status(
            snapshot, max_age_minutes=maximum_age, now=point
        )
        is_fresh = quality["status"] == "fresh"
        if is_fresh:
            action = _opening_action(snapshot, settings, point)
        else:
            stale_snapshots += 1
            action = (
                "DATA_BLOCKED_STALE"
                if quality["status"] == "stale"
                else "DATA_BLOCKED_MISSING_TIMESTAMP"
            )
        gap = float(snapshot["change_pct"])
        evaluated_snapshot = dict(snapshot)
        evaluated_snapshot["opening_volume_confirmation"] = _opening_volume_confirmation(
            snapshot, settings
        )
        priority = float(row["priority_score"] or 0) + min(abs(gap), 20)
        status = (
            "armed_watch" if action.startswith("ARMED_WATCH")
            else "data_blocked" if action.startswith("DATA_BLOCKED")
            else "wait"
        )
        db.update_overnight_event(
            conn, row["id"], status=status, priority_score=priority,
            gap_pct=gap, last_price=evaluated_snapshot.get("price"),
            previous_close=evaluated_snapshot.get("previous_close"),
            quote_as_of=evaluated_snapshot.get("as_of"),
            quote_freshness=str(quality["status"]).upper(),
            action_state=action,
        )
        _, is_new = db.save_overnight_update(conn, {
            "queue_id": row["id"], "phase": "OPENING", "status": status,
            "price": evaluated_snapshot.get("price"),
            "previous_close": evaluated_snapshot.get("previous_close"), "gap_pct": gap,
            "as_of": evaluated_snapshot.get("as_of"),
            "data_freshness": str(quality["status"]).upper(),
            "action_state": action,
            "payload": {**evaluated_snapshot, "freshness": quality},
            "fingerprint": _fingerprint(
                row["id"], "opening", action, int(abs(gap) // 2)
            ),
        })
        updates += int(is_new)
        # A gap or a WAIT/NO_CHASE state is research context, not an alert.
        # The opening engine still persists and dispatches verified Armed
        # Watches into the signal pipeline; generic per-name Telegram noise
        # remains disabled unless explicitly requested.
        should_send = (
            send
            and bool(settings.get("send_opening_review_alerts", False))
            and is_fresh
            and abs(gap) >= gap_threshold
            and action.startswith("ARMED_WATCH")
            and not bool(row["opening_alert_sent"])
        )
        if should_send and is_new and _send(
            cfg, _opening_text(row, evaluated_snapshot, action), sender
        ):
            db.update_overnight_event(conn, row["id"], opening_alert_sent=1)
            alerts += 1
        if is_fresh and action.startswith("ARMED_WATCH"):
            events.append(_opening_event(cfg, conn, row, evaluated_snapshot, action, point))
    dispatched: list[dict[str, Any]] = []
    if events:
        from services import event_monitor
        dispatch_limit = max(int(settings.get("opening_dispatch_limit", 2)), 1)
        stage = str(cfg.event_monitor_cfg.get("rollout_stage", "observe_only"))
        if provider is None and stage != "observe_only":
            for event in events:
                db.save_market_event(conn, event)
            dispatched = [
                {"ticker": event["ticker"], "status": "provider_unavailable"}
                for event in events[:dispatch_limit]
            ]
        else:
            result = event_monitor._persist_and_dispatch(
                cfg, conn, events, provider,
                max_tickers_override=dispatch_limit,
            )
            dispatched = result["dispatched"]
    return {
        "status": "ok", "events_seen": len(snapshots), "updates": updates,
        "stale_snapshots": stale_snapshots,
        "alerts_sent": alerts, "eligible_events": len(events),
        "dispatched": dispatched,
    }
