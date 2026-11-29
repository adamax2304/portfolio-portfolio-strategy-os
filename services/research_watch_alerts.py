"""Bounded, non-actionable visibility for research candidates and their retry queue."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

from services import db, digest


_LANE_LABELS = {
    "SWING": ("SWING RESEARCH WATCH", "Setups for the next several days or weeks"),
    "MOMENTUM": ("MOMENTUM RESEARCH WATCH", "Short-term momentum candidates"),
    "OPPORTUNITY": ("OPPORTUNITY RESEARCH WATCH", "Candidates awaiting research"),
    "EMERGING": ("EMERGING BUSINESS RESEARCH WATCH", "Early-stage business candidates"),
}

_SETUP_LABELS = {
    "SWING_TREND_PULLBACK": "Trend pullback",
    "SWING_MULTI_WEEK_BREAKOUT": "Multi-week breakout",
    "SWING_POST_EVENT_CONTINUATION": "Post-event continuation",
    "SWING_STRUCTURAL_REVERSAL": "Structural reversal",
    "SWING_DOWNTREND_RALLY": "Downtrend rally",
    "SWING_MULTI_WEEK_BREAKDOWN": "Multi-week breakdown",
    "SWING_BEARISH_STRUCTURAL_REVERSAL": "Bearish structural reversal",
    "ORB": "Opening-range breakout",
    "MEXC Off-session Breakout": "Off-session breakout",
}

_PENDING_LABELS = {
    "required agent stages did not complete before the bounded deadline":
        "Required agent review did not finish before the time limit",
    "automatic event/agent review incomplete; retained internally":
        "Event and agent review are incomplete",
    "research agent timed out": "Research agent timed out",
    "agent review pending": "Agent review is still pending",
    "event/agent review pending": "Event and agent review are still pending",
}


def _pending_reason(signal: Any) -> str:
    details = getattr(signal, "ai_review_details", {}) or {}
    reasons = (details.get("decision_trace") or {}).get("warm_watch_reasons") or []
    raw = str(reasons[0] if reasons else "event/agent review pending").strip()
    if raw.upper().startswith("NEWS_RESEARCH_UNRESOLVED"):
        return "News has not yet been confirmed by independent sources"
    return _PENDING_LABELS.get(
        raw.lower(), " ".join(raw.replace("_", " ").split())[:150]
    )


def _direction(signal: Any) -> str | None:
    details = getattr(signal, "ai_review_details", {}) or {}
    for key in ("swing_setup_v1", "intraday_setup_v2", "trade_construction"):
        value = str((details.get(key) or {}).get("direction") or "").lower()
        if value in {"long", "short"}:
            return value.upper()
    value = str(getattr(signal, "direction", "") or "").lower()
    if value in {"long", "short"}:
        return value.upper()
    return None


def _quote_reference(signal: Any) -> dict[str, Any]:
    details = getattr(signal, "ai_review_details", {}) or {}
    setup = details.get("swing_setup_v1") or {}
    return dict(
        details.get("quote_reference")
        or setup.get("quote_reference")
        or {}
    )


def _timestamp_label(value: Any) -> str | None:
    if value in (None, ""):
        return None
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(float(value), tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            )
        text = str(value).strip()
        if len(text) == 10:
            datetime.strptime(text, "%Y-%m-%d")
            return text
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.strftime("%Y-%m-%d %H:%M")
        return parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except (OverflowError, OSError, TypeError, ValueError):
        return str(value).strip()[:40]


def _currency(ticker: str) -> str:
    suffix = ticker.rpartition(".")[2]
    return {
        "T": "JPY", "TO": "CAD", "V": "CAD", "L": "GBP",
        "HK": "HKD", "AX": "AUD", "PA": "EUR", "DE": "EUR",
        "AS": "EUR", "MI": "EUR", "SW": "CHF",
    }.get(suffix, "USD")


def _quote_line(signal: Any, ticker: str) -> str:
    quote = _quote_reference(signal)
    price = quote.get("price")
    timestamp = _timestamp_label(
        quote.get("market_as_of") or quote.get("timestamp")
    )
    source = str(quote.get("source") or "").strip()
    if price is None or not timestamp or not source:
        return "Reference quote: UNAVAILABLE (verified price, timestamp, or source missing)"
    try:
        value = Decimal(str(price)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if value <= 0:
            raise ValueError("non-positive quote")
    except (InvalidOperation, TypeError, ValueError):
        return "Reference quote: UNAVAILABLE (verified price, timestamp, or source missing)"

    source_label = {
        "alpaca_daily": "Alpaca",
        "alpaca_latest_trade": "Alpaca latest trade",
        "alpaca": "Alpaca",
        "yfinance": "Yahoo Finance",
        "finnhub": "Finnhub",
        "stooq": "Stooq",
        "alpha_vantage": "Alpha Vantage",
    }.get(source.lower(), source)
    status = str(quote.get("freshness") or "").strip().upper()
    quote_type = str(quote.get("quote_type") or "").strip().upper()
    if quote_type == "DAILY_CLOSE":
        source_label = f"{source_label}, daily close"
        status = "DAILY REFERENCE"
    status_text = f" | {status}" if status else ""
    return (
        f"Reference quote: {_currency(ticker)} {value:,.2f} | {timestamp} | "
        f"{source_label}{status_text}"
    )


def render_digest(candidates: list[Any], *, lane: str) -> str:
    """Make research status legible without presenting it as an entry signal."""
    title, subtitle = _LANE_LABELS.get(
        lane.upper(), (f"{lane.upper()} RESEARCH WATCH", "Candidates awaiting research")
    )
    lines = [f"{title} | {len(candidates)} preliminary candidates", subtitle]
    for index, signal in enumerate(candidates, 1):
        ticker = str(getattr(signal, "analysis_ticker", None) or signal.ticker).upper()
        setup = str(getattr(signal, "setup_type", None) or "").strip()
        setup_label = _SETUP_LABELS.get(setup, setup.replace("_", " ").capitalize() or "Setup not specified")
        direction = _direction(signal)
        score = getattr(signal, "score", None)
        score_label = f"{float(score):.0f}/100" if score is not None else "not scored"
        lines.extend([
            "",
            f"{index}. {ticker}" + (f" | {direction}" if direction else ""),
            f"Setup: {setup_label} | Research priority: {score_label}",
            _quote_line(signal, ticker),
            f"Pending: {_pending_reason(signal)}",
        ])
    lines.extend([
        "",
        "Research queue only, not an entry signal. No order was placed and no "
        "capital was reserved.",
        "Agent review is incomplete. Verify the live quote, news, and levels "
        "before making any decision; the reference quote is not an entry price.",
    ])
    return "\n".join(lines)


def retry_underlyings(conn: Any, *, limit: int = 30, max_age_hours: int = 48) -> list[str]:
    """Prioritize unresolved candidates on the next scan without bypassing gates."""
    cutoff = (datetime.now() - timedelta(hours=max_age_hours)).isoformat(
        timespec="seconds"
    )
    rows = conn.execute(
        """SELECT underlying_ticker FROM speculative_shadow_candidates
           WHERE last_seen_at >= ? AND underlying_ticker IS NOT NULL
           AND reason_code IN (
               'RESEARCH_PENDING', 'AGENT_PIPELINE_INCOMPLETE',
               'LOW_REVIEW_CONFIDENCE', 'CONSTRUCTION_DEFERRED'
           )
           ORDER BY created_at DESC, id DESC LIMIT ?""",
        (cutoff, max(limit * 4, limit)),
    ).fetchall()
    return list(dict.fromkeys(str(row["underlying_ticker"]).upper() for row in rows))[:limit]


def prioritized_scan_order(universe: list[str], priority: list[str], *,
                           rotation_seed: int) -> list[str]:
    """Review retry candidates first and rotate the time-bounded universe tail."""
    available = {str(ticker).upper() for ticker in universe}
    leading = [ticker for ticker in dict.fromkeys(priority) if ticker in available]
    tail = sorted(available - set(leading))
    if tail:
        offset = rotation_seed % len(tail)
        tail = tail[offset:] + tail[:offset]
    return leading + tail


def send_digest(cfg: Any, conn: Any, candidates: list[Any], *, lane: str,
                job_name: str, send: bool, limit: int = 3) -> int:
    """Send one daily research-only digest; never create a live trading watch."""
    if not send or not cfg.is_telegram_ready() or limit <= 0:
        return 0
    ranked = sorted(candidates, key=lambda item: float(getattr(item, "score", 0) or 0),
                    reverse=True)
    selected = []
    seen = set()
    for signal in ranked:
        ticker = str(getattr(signal, "analysis_ticker", None) or signal.ticker).upper()
        if ticker not in seen:
            selected.append(signal)
            seen.add(ticker)
        if len(selected) >= limit:
            break
    if not selected:
        return 0
    message = render_digest(selected, lane=lane)
    day = datetime.now().date().isoformat()
    alert_id, _ = db.add_portfolio_alert(conn, {
        "category": f"{lane}_RESEARCH_WATCH", "ticker": None, "sector": None,
        "severity": "LOW", "title": f"{lane} RESEARCH WATCH",
        "message": message, "action": "research_pending",
        "fingerprint": f"research_watch:v2:{job_name}:{day}", "source_id": None,
    })
    row = conn.execute(
        "SELECT sent_to_telegram FROM portfolio_alerts WHERE id=?", (alert_id,)
    ).fetchone()
    if row and row["sent_to_telegram"]:
        return 0
    if not digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, message):
        return 0
    db.mark_portfolio_alert_sent(conn, alert_id)
    return 1
