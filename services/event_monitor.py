"""Hybrid event monitor for scoped, budget-gated agent wake-ups.

Scheduled portfolio-wide routines remain the source of regular decisions. This
module only detects novel high-value news or material market state changes,
persists them, and passes one ticker at a time into the existing rule/agent
pipeline. The default ``observe_only`` stage never calls an LLM or Telegram.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import logging
import re
from datetime import datetime, time, timedelta
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from services import db, news as news_service

log = logging.getLogger("event_monitor")

NY_TZ = ZoneInfo("America/New_York")
VALID_STAGES = {"observe_only", "llm_dry_run", "live"}

_EVENT_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("dilution", ("offering", "secondary offering", "dilution", "dilutive", "convertible notes")),
    ("guidance", ("guidance", "outlook", "forecast raised", "forecast cut")),
    ("earnings", ("earnings", "quarterly results", "revenue", "eps")),
    ("contract", ("contract", "award", "selected by", "purchase order")),
    ("regulation", ("fda", "antitrust", "regulator", "regulatory", "approval", "ban", "sanction")),
    ("lawsuit", ("lawsuit", "litigation", "probe", "investigation", "subpoena")),
    ("downgrade", ("downgrade", "rating cut", "price target cut")),
    ("acquisition", ("acquisition", "acquire", "merger", "takeover")),
    ("bankruptcy", ("bankruptcy", "chapter 11", "insolvency")),
    ("recall", ("recall", "safety warning")),
    ("insider", ("insider buy", "insider purchase", "form 4")),
    ("filing", ("8-k", "10-q", "10-k", "sec filing")),
)

_NEGATIVE_BUY_EVENTS = {
    "dilution", "lawsuit", "bankruptcy", "recall", "insider_sell",
    "clinical_trial_setback", "institutional_reduction", "management_change",
    "investigation",
}

_SOURCE_TIER_RANK = {"social": 0, "opinion": 1, "secondary": 2,
                     "trusted": 3, "official": 4}


def _now_et(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(NY_TZ)
    if now.tzinfo is None:
        return now.replace(tzinfo=NY_TZ)
    return now.astimezone(NY_TZ)


def _parse_time(value: str, default: str) -> time:
    try:
        hour, minute = (int(part) for part in value.split(":", 1))
        return time(hour, minute)
    except Exception:
        hour, minute = (int(part) for part in default.split(":", 1))
        return time(hour, minute)


def within_window(now: datetime, start: str, end: str) -> bool:
    current = _now_et(now).time().replace(tzinfo=None)
    return _parse_time(start, "00:00") <= current <= _parse_time(end, "23:59")


def is_trading_day(now: datetime) -> bool:
    """Use XNYS when installed; weekday fallback keeps the service resilient."""
    et = _now_et(now)
    if et.weekday() >= 5:
        return False
    try:
        import exchange_calendars as xcals
        import pandas as pd
        return bool(xcals.get_calendar("XNYS").is_session(pd.Timestamp(et.date())))
    except Exception:
        return True


def _fingerprint(*parts: Any) -> str:
    normalized = "|".join(re.sub(r"\s+", " ", str(p or "").strip().lower()) for p in parts)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _speculative_tickers(cfg, conn) -> set[str]:
    from services import mode_lifecycle
    if mode_lifecycle.is_archived(cfg, "momentum"):
        return set()
    from services.daily import _speculative_universe
    return {ticker.upper() for ticker in _speculative_universe(cfg, conn)}


def priority_universe(cfg, conn) -> list[str]:
    """Small event universe: live positions, pending ideas, spec lane and sector leads."""
    limit = max(int(cfg.event_monitor_cfg.get("priority_universe_limit", 25)), 1)
    ordered: list[str] = []

    def add(values: Iterable[str]) -> None:
        for value in values:
            ticker = str(value).upper()
            if ticker and ticker not in ordered:
                ordered.append(ticker)

    from services import core_ig_qs
    if core_ig_qs.enabled(cfg):
        # Approved but not-yet-owned instruments need the same source coverage.
        add(core_ig_qs.validate(cfg))
    # Keep an explicitly active specialist lane's reserved slots; archived lanes stay empty.
    from services import mexc_stock_futures, tokenized_assets
    add(t for t in sorted(_speculative_tickers(cfg, conn))
        if not tokenized_assets.is_configured_asset(cfg, t)
        and not mexc_stock_futures.is_mexc_stock_future(t)
        and t not in cfg.speculative_market_signal_tickers())
    try:
        from services import overnight_events
        add(overnight_events.opening_priority_tickers(cfg, conn))
    except Exception:
        log.exception("overnight priority universe unavailable")
    add(row["ticker"] for row in core_ig_qs.active_portfolio_holdings(cfg, conn))
    add(row["ticker"] for row in db.recent_trade_signals(conn, limit=20)
        if row["status"] == "pending")
    # Tokenized commodities have their own 24/7 risk monitor.  Do not send
    # them through equity-company news or NYSE intraday APIs, which would make
    # a failed lookup look like a market signal.
    from services import mexc_stock_futures, strategic_universe, tokenized_assets
    speculative_tickers = sorted(_speculative_tickers(cfg, conn))
    add(ticker for ticker in speculative_tickers
        if not tokenized_assets.is_configured_asset(cfg, ticker)
        and not mexc_stock_futures.is_mexc_stock_future(ticker))
    # External providers receive the underlying equity, never a MEXC contract
    # symbol. Market events are mapped back to an active execution contract
    # later, after the external snapshot has been collected.
    add(mexc_stock_futures.underlying_tickers_for(
        conn, [ticker for ticker in speculative_tickers
               if mexc_stock_futures.is_mexc_stock_future(ticker)]
    ))
    add(cfg.event_monitor_cfg.get("market", {}).get("discovery_tickers", []))
    try:
        from services import sector_discovery
        add(row["ticker"] for row in sector_discovery.load_recent(cfg, conn))
    except Exception:
        log.exception("dynamic discovery universe unavailable")
    add(cfg.sector_lead_ticker(sector) for sector in cfg.target_allocations
        if cfg.sector_lead_ticker(sector))
    # A monitoring-only policy removes an asset from new-capital research, not
    # from risk surveillance.  Legacy benchmarks and held instruments must
    # still surface material filings, news and market events.
    add(strategic_universe.monitoring_tickers(cfg))
    add(strategic_universe.tickers(cfg, "opportunity"))
    add(row["ticker"] for row in db.get_watch_items(conn))
    return ordered[:limit]


def _rotating_poll_universe(cfg, conn, settings: dict[str, Any], cursor_key: str,
                            *, exclude_tickers: set[str] | None = None) -> list[str]:
    """Keep dedicated speculative names hot while rotating the wider universe."""
    batch_size = max(int(settings.get("poll_batch_size", 6)), 1)
    sticky_limit = max(int(settings.get("sticky_spec_tickers", 3)), 0)
    excluded = {str(ticker).upper() for ticker in (exclude_tickers or set())}
    universe = [ticker for ticker in priority_universe(cfg, conn) if ticker not in excluded]
    sticky = [ticker for ticker in universe if ticker in _speculative_tickers(cfg, conn)][
        :min(sticky_limit, batch_size)
    ]
    rotating = [ticker for ticker in universe if ticker not in sticky]
    slots = max(batch_size - len(sticky), 0)
    if not rotating or slots == 0:
        return sticky[:batch_size]
    try:
        cursor = int(db.get_setting(conn, cursor_key, "0") or 0)
    except (TypeError, ValueError):
        cursor = 0
    cursor %= len(rotating)
    selected = [rotating[(cursor + offset) % len(rotating)]
                for offset in range(min(slots, len(rotating)))]
    db.set_setting(conn, cursor_key, str((cursor + len(selected)) % len(rotating)))
    return sticky + selected


def news_poll_universe(cfg, conn) -> list[str]:
    """Small company-news batch plus rotating context.

    Market references such as WTI are intentionally excluded here: their
    catalyst feed is the dedicated macro Telegram watch, not a meaningless
    company-news lookup against a synthetic futures symbol.
    """
    return _rotating_poll_universe(
        cfg, conn, cfg.event_monitor_cfg.get("news", {}), "event_news_cursor",
        exclude_tickers=set(cfg.speculative_market_signal_tickers())
    )


def hot_news_universe(cfg, conn, *, now: datetime | None = None) -> list[str]:
    """Small fast lane for positions, live plans, scheduled earnings and alerts.

    The broad company-news universe is intentionally rotated to protect API
    quota.  This lane gives the assets that can change a decision today a
    dedicated cadence, with explicit ticker mentions from trusted macro
    headlines promoted only to a verification fetch, never straight to BUY.
    """
    hot_cfg = cfg.event_monitor_cfg.get("hot_news", {})
    limit = max(int(hot_cfg.get("max_tickers", 10)), 1)
    ordered: list[str] = []

    def add(values: Iterable[str]) -> None:
        for value in values:
            ticker = str(value or "").upper().strip()
            if ticker and ticker not in ordered:
                ordered.append(ticker)

    if hot_cfg.get("include_opening_queue", True):
        try:
            from services import overnight_events
            add(overnight_events.opening_priority_tickers(cfg, conn, now=now))
        except Exception:
            log.exception("hot-news opening queue unavailable")
    if hot_cfg.get("include_holdings", True):
        from services import core_ig_qs
        add(row["ticker"] for row in core_ig_qs.active_portfolio_holdings(cfg, conn))
    if hot_cfg.get("include_armed_watches", True):
        add(row["ticker"] for row in db.armed_watches(conn, status="WATCHING", limit=limit))
    if hot_cfg.get("include_pending_signals", True):
        add(row["ticker"] for row in db.recent_trade_signals(conn, limit=20)
            if row["status"] == "pending")
    if hot_cfg.get("include_speculative", True):
        spec_limit = max(int(hot_cfg.get("speculative_tickers", 3)), 0)
        add(sorted(_speculative_tickers(cfg, conn))[:spec_limit])

    lookback = max(float(hot_cfg.get("macro_ticker_lookback_minutes", 120)), 1.0)
    current = _now_et(now)
    try:
        from services import macro_watch, news as news_service
        # `created_at` is a legacy local-machine timestamp.  Use the source's
        # published timestamp instead so a cross-timezone scheduler cannot keep
        # an old breaking headline in the hot universe for hours too long.
        for row in db.recent_macro_signals(conn, limit=200):
            quality = news_service.freshness(
                row["published_at"], now=current, max_age_minutes=lookback
            )
            if quality["status"] == "fresh":
                add(macro_watch.extract_explicit_tickers(str(row["headline"] or "")))
    except Exception:
        log.exception("hot-news macro ticker extraction unavailable")
    return ordered[:limit]


def market_poll_universe(cfg, conn, *, now=None) -> list[str]:
    """Small 5-minute quote batch: dedicated speculative names plus rotation."""
    from services import mexc_stock_futures, overnight_events

    priority = overnight_events.opening_priority_tickers(cfg, conn, now=now)
    rotated = _rotating_poll_universe(
        cfg, conn, cfg.event_monitor_cfg.get("market", {}), "event_market_cursor"
    )
    external: list[str] = []
    for ticker in [*priority, *rotated]:
        mapped = ticker
        if mexc_stock_futures.is_mexc_stock_future(ticker):
            underlyings = mexc_stock_futures.underlying_tickers_for(conn, [ticker])
            mapped = underlyings[0] if underlyings else ""
        if mapped and mapped not in external:
            external.append(mapped)
    batch = max(int(cfg.event_monitor_cfg.get("market", {}).get("poll_batch_size", 12)), 1)
    opening_limit = max(int(
        cfg.event_monitor_cfg.get("overnight", {}).get("opening_priority_limit", batch)
    ), 1)
    return external[:max(batch, min(opening_limit, len(priority)))]


def modes_for_ticker(cfg, conn, ticker: str) -> list[str]:
    from services import mode_lifecycle
    ticker = ticker.upper()
    holding = db.get_holding(conn, ticker)
    if holding is not None and float(holding["quantity"] or 0) > 0:
        return sorted(mode_lifecycle.filter_runtime_modes(cfg, [str(holding["mode"])]))
    policy = cfg.strategy.get("mode_policy", {}).get("ticker_modes", {})
    forced_modes = policy.get(ticker) or policy.get(ticker.upper())
    if forced_modes:
        return sorted(mode_lifecycle.filter_runtime_modes(
            cfg,
            [str(mode) for mode in forced_modes
             if str(mode) in {"core", "opportunity", "speculative"}],
        ))
    if ticker in _speculative_tickers(cfg, conn):
        return ["speculative"]
    modes = ["core", "opportunity"]
    if (not mode_lifecycle.is_archived(cfg, "momentum")
            and cfg.speculative_cfg.get("allow_event_tickers_from_main_watchlist", False)):
        modes.append("speculative")
    return modes


def classify_event_type(headline: str) -> str:
    text = headline.lower()
    for event_type, patterns in _EVENT_PATTERNS:
        if any(pattern in text for pattern in patterns):
            return event_type
    return "other"


def _event_freshness(cfg, published_at: Any, *, kind: str,
                     now: datetime | None = None) -> dict[str, Any]:
    """Apply one explicit freshness contract before an event can wake agents."""
    settings = cfg.event_monitor_cfg.get("freshness", {})
    if kind == "primary":
        key, default = "primary_max_age_minutes", 1440.0
    else:
        reference_now = _now_et(now)
        # A post-close earnings release must still be eligible for a verified
        # pre-market review next morning. During the liquid session we keep a
        # short window; outside it, permit one bounded overnight context.
        regular = within_window(reference_now, "09:30", "16:00")
        key = "news_regular_max_age_minutes" if regular else "news_off_hours_max_age_minutes"
        default = 180.0 if regular else 1080.0
    # Production collectors always pass their scan timestamp.  Keeping an
    # explicit-item/test call deterministic avoids comparing a historical
    # fixture to the wall clock merely because no scan time was supplied.
    reference = now
    if reference is None:
        reference = news_service.published_at_datetime(published_at) or _now_et()
    return news_service.freshness(
        published_at, now=_now_et(reference),
        max_age_minutes=max(float(settings.get(key, default)), 1.0),
    )


def _corroborating_sources(cfg, conn, item: dict[str, Any], event_type: str,
                           peer_items: list[dict[str, Any]]) -> list[str]:
    """Return independent trusted/official publishers supporting the same event type."""
    news_cfg = cfg.event_monitor_cfg.get("news", {})
    allowed_tiers = {str(value) for value in news_cfg.get(
        "corroboration_tiers", ["official", "trusted"]
    )}
    ticker = str(item.get("ticker") or "").upper()
    current_source = " ".join(str(item.get("source") or "").casefold().split())
    sources: set[str] = set()

    def consider(source: Any, headline: Any) -> None:
        label = str(source or "").strip()
        normalized = " ".join(label.casefold().split())
        if not label or normalized == current_source:
            return
        if classify_event_type(str(headline or "")) != event_type:
            return
        if news_service.source_tier(label, cfg.news_cfg) in allowed_tiers:
            sources.add(label)

    for peer in peer_items:
        if str(peer.get("ticker") or "").upper() == ticker:
            consider(peer.get("source"), peer.get("headline"))

    lookback = max(float(news_cfg.get("corroboration_lookback_hours", 72)), 1.0)
    cutoff = (datetime.now() - timedelta(hours=lookback)).isoformat(timespec="seconds")
    for row in conn.execute(
        """SELECT source, headline FROM news_items
           WHERE ticker=? AND created_at>=? ORDER BY id DESC LIMIT 100""",
        (ticker, cutoff),
    ).fetchall():
        consider(row["source"], row["headline"])
    for row in conn.execute(
        """SELECT source, headline FROM market_events
           WHERE ticker=? AND event_kind!='news' AND event_type=? AND created_at>=?
           ORDER BY id DESC LIMIT 20""",
        (ticker, event_type, cutoff),
    ).fetchall():
        label = str(row["source"] or "official source").strip()
        if " ".join(label.casefold().split()) != current_source:
            sources.add(label)
    return sorted(sources)


def _news_event(cfg, conn, item: dict[str, Any],
                peer_items: list[dict[str, Any]] | None = None,
                now: datetime | None = None) -> dict[str, Any]:
    ticker = str(item.get("ticker", "")).upper()
    headline = str(item.get("headline", "")).strip()
    event_type = classify_event_type(headline)
    news_cfg = cfg.event_monitor_cfg.get("news", {})
    high_types = {str(value) for value in news_cfg.get("high_priority_event_types", [])}
    relevance = float(item.get("relevance") or 0.0)
    sentiment = str(item.get("sentiment") or "unknown").lower()
    tier = str(item.get("source_tier") or news_service.source_tier(
        str(item.get("source") or ""), cfg.news_cfg
    ))
    minimum_tier = str(news_cfg.get("minimum_trigger_tier", "trusted"))
    direct_trust = (_SOURCE_TIER_RANK.get(tier, -1)
                    >= _SOURCE_TIER_RANK.get(minimum_tier, 3))
    corroborators = _corroborating_sources(
        cfg, conn, item, event_type, peer_items or []
    ) if not direct_trust else []
    source_gate = direct_trust or bool(corroborators)
    data_freshness = _event_freshness(cfg, item.get("published_at"), kind="news", now=now)
    freshness_gate = data_freshness["status"] == "fresh"
    eligible = (event_type in high_types
                and relevance >= float(news_cfg.get("min_relevance", 2.0))
                and event_type not in _NEGATIVE_BUY_EVENTS
                and sentiment != "negative"
                and source_gate
                and freshness_gate)
    modes = modes_for_ticker(cfg, conn, ticker)
    payload = dict(item)
    payload["source_tier"] = tier
    payload["corroborating_sources"] = corroborators
    payload["freshness"] = data_freshness
    if eligible:
        reason = (f"novel {event_type} event, relevance={relevance:.2f}, "
                  f"source_tier={tier}")
        if corroborators:
            reason += f", corroborated_by={','.join(corroborators)}"
    elif not freshness_gate:
        reason = ("historical context only: news timestamp is "
                  f"{data_freshness['status']} (age_minutes={data_freshness['age_minutes']})")
    elif not source_gate and event_type in high_types:
        reason = (f"source trust gate not met ({event_type}, tier={tier}, "
                  "no trusted corroboration)")
    else:
        reason = f"event gate not met ({event_type}, relevance={relevance:.2f}, tier={tier})"
    return {
        "event_kind": "news",
        "ticker": ticker,
        "modes": modes,
        "modes_json": json.dumps(modes),
        "event_type": event_type,
        "severity": "high" if eligible else "medium",
        "headline": headline,
        "url": item.get("url"),
        "source": item.get("source"),
        "occurred_at": item.get("published_at"),
        "payload": payload,
        "payload_json": json.dumps(payload, ensure_ascii=False, default=str),
        "fingerprint": _fingerprint("news", ticker, item.get("url") or headline),
        "gate_status": ("eligible" if eligible else
                        "historical_context" if not freshness_gate else "suppressed"),
        "trigger_reason": reason,
    }


def _source_event(cfg, conn, item: dict[str, Any], *, now: datetime | None = None) -> dict[str, Any]:
    """Normalize an already classified first-party catalyst into the event inbox."""
    ticker = str(item.get("ticker", "")).upper()
    event_type = str(item.get("event_type") or "official_update")
    sentiment = str(item.get("sentiment") or "unknown").lower()
    data_freshness = _event_freshness(cfg, item.get("published_at"), kind="primary", now=now)
    freshness_gate = data_freshness["status"] == "fresh"
    eligible = (bool(item.get("eligible"))
                and event_type not in _NEGATIVE_BUY_EVENTS
                and sentiment != "negative"
                and freshness_gate)
    modes = modes_for_ticker(cfg, conn, ticker)
    identity = (item.get("accession") or item.get("award_id") or item.get("nct_id")
                or item.get("url") or item.get("headline"))
    payload = dict(item)
    payload["freshness"] = data_freshness
    smart_money = payload.pop("smart_money_event", None)
    if smart_money:
        db.save_smart_money_event(conn, smart_money)
    return {
        "event_kind": str(item.get("event_kind") or "official"),
        "ticker": ticker, "modes": modes, "modes_json": json.dumps(modes),
        "event_type": event_type, "severity": "high" if eligible else "medium",
        "headline": str(item.get("headline") or event_type), "url": item.get("url"),
        "source": item.get("source"), "occurred_at": item.get("published_at"),
        "payload": payload,
        "payload_json": json.dumps(payload, ensure_ascii=False, default=str),
        "fingerprint": _fingerprint(item.get("event_kind"), ticker, event_type, identity),
        "gate_status": ("eligible" if eligible else
                        "historical_context" if not freshness_gate else "suppressed"),
        "trigger_reason": (f"first-party {event_type} catalyst" if eligible else
                           ("historical context only: primary timestamp is "
                            f"{data_freshness['status']} (age_minutes={data_freshness['age_minutes']})"
                            if not freshness_gate else
                           (f"negative {event_type} retained; buy wake-up suppressed"
                            if event_type in _NEGATIVE_BUY_EVENTS or sentiment == "negative"
                            else f"non-material {event_type} update"))),
    }


def _market_event(cfg, conn, snapshot: dict[str, Any], now: datetime) -> dict[str, Any] | None:
    ticker = str(snapshot.get("ticker", "")).upper()
    change = snapshot.get("change_pct")
    if not ticker or change is None:
        return None
    change = float(change)
    raw_rel_volume = snapshot.get("relative_volume")
    rel_volume = float(raw_rel_volume) if raw_rel_volume is not None else None
    raw_change_15m = snapshot.get("change_15m_pct")
    change_15m = float(raw_change_15m) if raw_change_15m is not None else None
    modes = modes_for_ticker(cfg, conn, ticker)
    market_cfg = cfg.event_monitor_cfg.get("market", {})
    event_type = None
    active_modes: list[str] = []
    reason = ""

    if "speculative" in modes:
        up = float(market_cfg.get("speculative_up_trigger_pct", 2.5))
        down = float(market_cfg.get("speculative_down_trigger_pct", -4.0))
        advisory_rel_volume = float(market_cfg.get("speculative_min_relative_volume", 1.5))
        intraday_15m = float(market_cfg.get("speculative_15m_trigger_pct", 1.5))
        momentum_move = change >= up or (
            change_15m is not None and change_15m >= intraday_15m
        )
        volume_available = (
            str(snapshot.get("relative_volume_status") or "AVAILABLE").upper() == "AVAILABLE"
            and rel_volume is not None
        )
        # RVOL is confirmation, not a discovery gate. A missing or delayed
        # volume feed must not hide a fresh price move. Downstream construction
        # still enforces freshness, structure, event and R:R rules.
        if volume_available and rel_volume >= advisory_rel_volume:
            volume_confirmation = "CONFIRMED"
        elif volume_available:
            volume_confirmation = "WEAK"
        else:
            volume_confirmation = "UNAVAILABLE"
        if momentum_move:
            event_type = "speculative_momentum"
            active_modes = ["speculative"]
            intraday_text = f"{change_15m:+.2f}%" if change_15m is not None else "UNAVAILABLE"
            volume_text = (
                f"{rel_volume:.2f}x ({volume_confirmation.lower()})"
                if rel_volume is not None else "UNAVAILABLE"
            )
            reason = (f"spec move session {change:+.2f}% / 15m {intraday_text} "
                      f"with volume confirmation {volume_text}")
        elif modes == ["speculative"] and change <= down:
            event_type = "speculative_dislocation"
            active_modes = ["speculative"]
            reason = f"spec drawdown {change:+.2f}% requires catalyst/risk review"
    if event_type is None and any(mode in {"core", "opportunity"} for mode in modes):
        core_drop = float(market_cfg.get("core_drop_trigger_pct", -4.0))
        opp_drop = float(market_cfg.get("opportunity_drop_trigger_pct", -5.0))
        if change <= core_drop:
            event_type = "price_dislocation"
            active_modes = [mode for mode in modes if mode in {"core", "opportunity"}]
            reason = f"price moved {change:+.2f}% from previous close"
            if change <= opp_drop and "opportunity" not in active_modes:
                active_modes.append("opportunity")

    if event_type is None or not active_modes:
        return None
    bucket = int(abs(change) // 2)
    headline = f"{ticker} {event_type.replace('_', ' ')}: {change:+.2f}%"
    payload = dict(snapshot)
    payload.update({
        "event_type": event_type,
        "affected_modes": active_modes,
        "volume_confirmation": (volume_confirmation
                                if event_type == "speculative_momentum" else None),
    })
    return {
        "event_kind": "market",
        "ticker": ticker,
        "modes": active_modes,
        "modes_json": json.dumps(active_modes),
        "event_type": event_type,
        "severity": "high",
        "headline": headline,
        "url": None,
        "source": snapshot.get("source") or "intraday_market_data",
        "occurred_at": snapshot.get("as_of") or _now_et(now).isoformat(timespec="seconds"),
        "payload": payload,
        "payload_json": json.dumps(payload, ensure_ascii=False, default=str),
        "fingerprint": _fingerprint("market", ticker, event_type, _now_et(now).date(), bucket),
        "gate_status": "eligible",
        "trigger_reason": reason,
    }


def _technical_setup_events(cfg, conn, snapshots: list[dict[str, Any]],
                            now: datetime) -> list[dict[str, Any]]:
    """Create cheap technical wake-ups from the market watcher's cached bars."""
    from services import mode_lifecycle
    if mode_lifecycle.is_archived(cfg, "momentum"):
        return []
    if not getattr(cfg, "speculative_v2_cfg", {}).get("enabled", True):
        return []
    from services import intraday_data, intraday_setup, sector_context

    tickers = list(dict.fromkeys([
        str(snapshot.get("ticker") or "").upper() for snapshot in snapshots
        if snapshot.get("ticker") and not str(snapshot.get("ticker")).upper().startswith("MEXC:")
        and str(snapshot.get("ticker") or "").upper() != "SPY"
        and "speculative" in modes_for_ticker(
            cfg, conn, str(snapshot.get("ticker") or "").upper()
        )
    ]))
    if not tickers:
        return []
    sector_etfs = {
        ticker: sector_context.sector_etf_for(cfg.sector_of(ticker))
        for ticker in tickers
    }
    frame_tickers = list(dict.fromkeys([
        *tickers, "SPY", *(etf for etf in sector_etfs.values() if etf),
    ]))
    frames = intraday_data.shared_5m_frames(cfg, frame_tickers)
    market_frame = frames.get("SPY")
    events: list[dict[str, Any]] = []
    for ticker in tickers:
        setup = intraday_setup.analyze(
            frames.get(ticker), market_frame=market_frame,
            sector_frame=frames.get(sector_etfs.get(ticker)),
            cfg=cfg.speculative_v2_cfg, now=now,
        )
        if not setup.get("activation_ready"):
            continue
        bucket = _now_et(now).replace(
            minute=(_now_et(now).minute // 15) * 15, second=0, microsecond=0
        )
        payload = {
            "ticker": ticker, "event_type": "technical_setup",
            "material_event": False, "affected_modes": ["speculative"],
            "technical_setup_v2": setup,
            "as_of": setup.get("last_timestamp"),
            "relative_volume": (setup.get("rvol_tod") or {}).get("value"),
            "relative_volume_status": (setup.get("rvol_tod") or {}).get("status"),
        }
        events.append({
            "event_kind": "technical", "ticker": ticker,
            "modes": ["speculative"], "modes_json": json.dumps(["speculative"]),
            "event_type": "technical_setup", "severity": "medium",
            "headline": f"{ticker} {setup.get('setup_type')} technical setup",
            "url": None, "source": "intraday_setup_v2",
            "occurred_at": setup.get("last_timestamp") or bucket.isoformat(),
            "payload": payload,
            "payload_json": json.dumps(payload, ensure_ascii=False, default=str),
            "fingerprint": _fingerprint(
                "technical", ticker, setup.get("setup_type"), bucket.isoformat()
            ),
            "gate_status": "eligible",
            "trigger_reason": "; ".join(setup.get("reasons") or []),
        })
    return events


def fetch_intraday_snapshots(tickers: list[str], cfg=None) -> list[dict[str, Any]]:
    """One batched yfinance request; no LLM and no per-ticker HTTP loop."""
    if cfg is not None:
        from services import intraday_data
        return intraday_data.fetch_snapshots(cfg, tickers).get("snapshots", [])
    if not tickers:
        return []
    import pandas as pd
    import yfinance as yf

    frame = yf.download(
        tickers=tickers, period="5d", interval="5m", auto_adjust=True,
        prepost=False, progress=False, threads=True, group_by="ticker",
    )
    if frame is None or frame.empty:
        return []
    out: list[dict[str, Any]] = []
    for ticker in tickers:
        try:
            if isinstance(frame.columns, pd.MultiIndex):
                levels0 = {str(value).upper() for value in frame.columns.get_level_values(0)}
                data = frame[ticker] if ticker in levels0 else frame.xs(ticker, axis=1, level=1)
            else:
                if len(tickers) != 1:
                    continue
                data = frame
            closes = data["Close"].dropna()
            if closes.empty:
                continue
            index = closes.index
            if getattr(index, "tz", None) is not None:
                index = index.tz_convert(NY_TZ)
            dates = list(dict.fromkeys(ts.date() for ts in index))
            if len(dates) < 2:
                continue
            current_date, previous_date = dates[-1], dates[-2]
            current_mask = [ts.date() == current_date for ts in index]
            previous_mask = [ts.date() == previous_date for ts in index]
            current_close = float(closes.iloc[-1])
            previous_close = float(closes[previous_mask].iloc[-1])
            change_pct = (current_close / previous_close - 1.0) * 100.0

            current_closes = closes[current_mask]
            change_5m = ((current_close / float(current_closes.iloc[-2]) - 1.0) * 100.0
                         if len(current_closes) >= 2 else 0.0)
            change_15m = ((current_close / float(current_closes.iloc[-4]) - 1.0) * 100.0
                          if len(current_closes) >= 4 else change_5m)
            previous_high = None
            if "High" in data:
                highs = data["High"].reindex(closes.index)
                previous_highs = highs[previous_mask].dropna()
                if not previous_highs.empty:
                    previous_high = float(previous_highs.max())

            relative_volume = None
            relative_volume_status = "UNAVAILABLE"
            relative_volume_reason = "fresh intraday volume missing"
            current_dollar_volume = None
            vwap = None
            if "Volume" in data:
                volumes = pd.to_numeric(data["Volume"].reindex(closes.index), errors="coerce")
                current_values = volumes[current_mask]
                previous_values = volumes[previous_mask]
                valid = (
                    not current_values.empty and not previous_values.empty
                    and not current_values.isna().any() and not previous_values.isna().any()
                )
                current_volume = float(current_values.sum()) if valid else None
                previous_volume = float(previous_values.sum()) if valid else None
                elapsed = max(sum(current_mask), 1)
                previous_bars = max(sum(previous_mask), 1)
                expected = (
                    previous_volume * min(elapsed / previous_bars, 1.0)
                    if previous_volume is not None else None
                )
                if expected is not None and expected > 0 and current_volume is not None:
                    relative_volume = current_volume / expected
                    relative_volume_status = "AVAILABLE"
                    relative_volume_reason = None
                session_volumes = volumes[current_mask]
                session_closes = closes[current_mask]
                if valid:
                    current_dollar_volume = float((session_closes * session_volumes).sum())
                if current_volume is not None and current_volume > 0:
                    vwap = current_dollar_volume / current_volume
            out.append({
                "ticker": ticker, "price": current_close,
                "previous_close": previous_close, "change_pct": round(change_pct, 3),
                "change_5m_pct": round(change_5m, 3),
                "change_15m_pct": round(change_15m, 3),
                "relative_volume": round(relative_volume, 3) if relative_volume is not None else None,
                "relative_volume_status": relative_volume_status,
                "relative_volume_reason": relative_volume_reason,
                "session_dollar_volume": (
                    round(current_dollar_volume, 2) if current_dollar_volume is not None else None
                ),
                "vwap": round(vwap, 4) if vwap is not None else None,
                "distance_from_vwap_pct": (
                    round((current_close / vwap - 1.0) * 100.0, 3) if vwap else None
                ),
                "previous_day_high": previous_high,
                "above_previous_day_high": bool(previous_high and current_close > previous_high),
                "as_of": str(index[-1]),
            })
        except Exception:
            log.exception("intraday snapshot parse failed for %s", ticker)
    return out


def _dispatch(cfg, conn, event_id: int, event: dict[str, Any], provider) -> dict[str, Any]:
    from services import mode_lifecycle

    monitor_cfg = cfg.event_monitor_cfg
    stage = str(monitor_cfg.get("rollout_stage", "observe_only"))
    if stage not in VALID_STAGES:
        stage = "observe_only"
    active_modes = sorted(mode_lifecycle.filter_runtime_modes(
        cfg, event.get("modes") or []
    ))
    if not active_modes:
        trigger_id = db.start_event_trigger_run(
            conn, event_id=event_id, ticker=event["ticker"],
            modes_json=json.dumps(event.get("modes") or []),
            rollout_stage=stage, status="ARCHIVED", llm_requested=False,
        )
        db.finish_event_trigger_run(
            conn, trigger_id, status="ARCHIVED",
            result_json=json.dumps({
                "analysis_mode": "archived_mode",
                "telegram_sent": False,
                "agent_calls": 0,
            }),
        )
        return {"status": "archived", "ticker": event["ticker"], "modes": []}
    event = dict(event)
    event["modes"] = active_modes
    event["modes_json"] = json.dumps(active_modes)
    payload = event.get("payload") or {}
    priority_class = (
        "critical" if str(payload.get("review_priority") or "").lower() == "critical"
        or str(event.get("severity") or "").lower() == "critical"
        else "general"
    )
    cooldown = max(float(monitor_cfg.get("ticker_cooldown_minutes", 90)), 0.0)
    cutoff = (datetime.now() - timedelta(minutes=cooldown)).isoformat(timespec="seconds")
    # A routine company-news review must not suppress the protected opening
    # review after earnings. Critical events dedupe against critical events;
    # general events still dedupe against every recent completed review.
    cooldown_class = "critical" if priority_class == "critical" else None
    if db.latest_event_trigger_for_ticker(
        conn, event["ticker"], cutoff, cooldown_class
    ) is not None:
        trigger_id = db.start_event_trigger_run(
            conn, event_id=event_id, ticker=event["ticker"], modes_json=event["modes_json"],
            rollout_stage=stage, status="cooldown", llm_requested=False,
            priority_class=priority_class,
        )
        db.finish_event_trigger_run(conn, trigger_id, status="cooldown")
        return {"status": "cooldown", "ticker": event["ticker"]}

    if stage == "observe_only":
        trigger_id = db.start_event_trigger_run(
            conn, event_id=event_id, ticker=event["ticker"], modes_json=event["modes_json"],
            rollout_stage=stage, status="would_trigger", llm_requested=False,
            priority_class=priority_class,
        )
        db.finish_event_trigger_run(conn, trigger_id, status="would_trigger")
        return {"status": "would_trigger", "ticker": event["ticker"], "modes": event["modes"]}

    day_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    configured_limit = int(monitor_cfg.get("max_llm_runs_per_day", 5))
    # A non-positive value deliberately disables the *count* quota. Runtime,
    # per-tick batching, dedupe, provider circuit breakers and the central
    # dollar budget remain active, so an active news day cannot silently stop
    # all ordinary event research merely because it produced many valid
    # wake-ups earlier in the session.
    total_limit = configured_limit if configured_limit > 0 else None
    reserved = min(
        max(int(monitor_cfg.get("reserved_critical_llm_runs_per_day", 2)), 0),
        total_limit,
    ) if total_limit is not None else 0
    total_used = db.event_llm_runs_since(conn, day_start)
    general_used = db.event_llm_runs_since(conn, day_start, "general")
    technical_wakeup = str(event.get("event_kind") or "") == "technical"
    quota_exhausted = bool(total_limit is not None and (
        total_used >= total_limit or (
            priority_class != "critical" and general_used >= total_limit - reserved
        )
    ))
    # A fresh event is retained for retry when the review capacity is absent.
    # It is deliberately *not* routed through a rules-only Telegram BUY path:
    # price movement discovers an idea, while the agent chain validates the
    # catalyst and entry. The deferred inbox retries it within its bounded
    # freshness window on a later watcher tick.
    fallback_reason = None
    technical_use_ai = bool(
        technical_wakeup and cfg.is_openrouter_ready() and not quota_exhausted
    )
    if technical_wakeup:
        fallback_reason = None
    elif quota_exhausted:
        fallback_reason = "llm_daily_limit"
    elif not cfg.is_openrouter_ready():
        fallback_reason = "agent_unavailable"

    trigger_id = db.start_event_trigger_run(
        conn, event_id=event_id, ticker=event["ticker"], modes_json=event["modes_json"],
        rollout_stage=stage,
        llm_requested=(technical_use_ai if technical_wakeup else fallback_reason is None),
        priority_class=priority_class,
    )
    if fallback_reason:
        deferred_for_capacity = fallback_reason == "llm_daily_limit"
        status = "deferred" if deferred_for_capacity else "agent_unavailable"
        db.finish_event_trigger_run(
            conn, trigger_id, status=status,
            result_json=json.dumps({
                "analysis_mode": "deferred_agent_review",
                "fallback_reason": fallback_reason,
                "telegram_sent": False,
            }, ensure_ascii=False),
        )
        return {
            "status": status, "ticker": event["ticker"],
            "fallback_reason": fallback_reason,
        }
    try:
        from services import routine
        result = routine.event_trigger(
            cfg, conn, provider, ticker=event["ticker"], modes=set(event["modes"]),
            event=event, send=(stage == "live" and cfg.is_telegram_ready()),
            persist_signals=(stage == "live"),
            use_ai=(technical_use_ai if technical_wakeup else True),
        )
        candidates = result.get("candidates") or []
        sent = result.get("sent") or []
        status = (
            "deferred" if result.get("deferred") else
            ("sent" if sent else ("no_candidate" if not candidates else
             ("llm_dry_run" if stage == "llm_dry_run" else "evaluated")))
        )
        payload = {
            "routine_run_id": result.get("run_id"),
            "candidates": [item.as_dict() for item in candidates],
            "sent": [item.ticker for item in sent],
            "ai_status": result.get("ai_status"),
            "analysis_mode": (
                "deferred_execution_lease" if result.get("deferred") else "rules_plus_agents"
            ),
            "fallback_reason": (
                (result.get("source_results") or {}).get("execution_lease", {}).get("reason")
                if result.get("deferred") else None
            ),
        }
        if result.get("deferred"):
            # A lost race for the routine lease did not request a model.
            conn.execute("UPDATE event_trigger_runs SET llm_requested=0 WHERE id=?",
                         (trigger_id,))
        db.finish_event_trigger_run(
            conn, trigger_id, status=status, signals_count=len(candidates),
            sent_count=len(sent), result_json=json.dumps(payload, ensure_ascii=False, default=str),
        )
        return {"status": status, "ticker": event["ticker"], "result": result,
                "fallback_reason": fallback_reason}
    except Exception as exc:
        log.exception("event trigger failed for %s", event["ticker"])
        db.finish_event_trigger_run(conn, trigger_id, status="error", error=str(exc))
        return {"status": "error", "ticker": event["ticker"], "error": str(exc)}


def _event_priority(event: dict[str, Any]) -> tuple[float, float]:
    payload = event.get("payload") or {}
    critical = (
        str(payload.get("review_priority") or "").lower() == "critical"
        or str(event.get("severity") or "").lower() == "critical"
    )
    event_rank = {
        "post_earnings_continuation": 9,
        "post_earnings_reclaim": 9,
        "earnings": 8,
        "guidance": 8,
        "dilution": 7,
        "regulation": 7,
        "acquisition": 7,
        "speculative_momentum": 5,
        "technical_setup": 5,
    }.get(str(event.get("event_type") or ""), 1)
    movement = abs(float(payload.get("change_pct") or 0.0))
    return (1000.0 if critical else float(event_rank * 10), movement)


def _event_from_row(row) -> dict[str, Any]:
    """Restore a deferred inbox row into the dispatcher contract."""
    try:
        modes = json.loads(row["modes_json"] or "[]")
    except (TypeError, ValueError):
        modes = []
    try:
        payload = json.loads(row["payload_json"] or "{}")
    except (TypeError, ValueError):
        payload = {}
    return {
        "event_kind": row["event_kind"], "ticker": row["ticker"], "modes": modes,
        "modes_json": row["modes_json"], "event_type": row["event_type"],
        "severity": row["severity"], "headline": row["headline"], "url": row["url"],
        "source": row["source"], "occurred_at": row["occurred_at"], "payload": payload,
        "payload_json": row["payload_json"], "fingerprint": row["fingerprint"],
        "gate_status": row["gate_status"], "trigger_reason": row["trigger_reason"],
    }


def _event_dispatch_key(event: dict[str, Any]) -> tuple[str, str, str, tuple[str, ...]]:
    """One market move may be represented by an equity and its MEXC contract.

    They are different tickers for execution, but not different ideas. Keep
    separate lanes distinct while collapsing the same underlying + mode set.
    """
    ticker = str(event.get("ticker") or "").upper()
    payload = event.get("payload") or {}
    kind = str(event.get("event_kind") or "")
    modes = tuple(sorted(str(mode) for mode in (event.get("modes") or [])))
    # Company-news bursts have always been debounced per ticker. Different
    # classifier labels for the same announcement must not create multiple
    # wake-ups during one scheduler pass.
    if kind != "market":
        return (kind, "", ticker, modes)
    underlying = str(payload.get("analysis_ticker") or "").upper()
    if not underlying and ticker.startswith("MEXC:"):
        from services import mexc_stock_futures
        underlying = mexc_stock_futures.underlying_from_ticker(ticker)
    return (
        kind,
        str(event.get("event_type") or ""),
        underlying or ticker,
        modes,
    )


def _prefer_event_for_dispatch(candidate: dict[str, Any], current: dict[str, Any]) -> bool:
    """Prefer the executable MEXC representation for an equal spec idea."""
    candidate_mexc = str(candidate.get("ticker") or "").upper().startswith("MEXC:")
    current_mexc = str(current.get("ticker") or "").upper().startswith("MEXC:")
    if candidate_mexc != current_mexc:
        return candidate_mexc
    return _event_priority(candidate) > _event_priority(current)


def _persist_and_dispatch(cfg, conn, events: list[dict[str, Any]], provider,
                          *, max_tickers_override: int | None = None) -> dict[str, Any]:
    stored = 0
    dispatched: list[dict[str, Any]] = []
    max_tickers = max(
        int(max_tickers_override if max_tickers_override is not None
            else cfg.event_monitor_cfg.get("max_tickers_per_run", 1)),
        1,
    )
    eligible_by_key: dict[tuple[str, str, str, tuple[str, ...]], tuple[int, dict[str, Any]]] = {}
    debounced: list[tuple[int, dict[str, Any]]] = []
    deferred_ids: set[int] = set()
    stale_after = max(
        float(cfg.event_monitor_cfg.get("event_trigger_stale_after_seconds", 180)), 30.0
    )
    recovered_stale = db.recover_stale_event_trigger_runs(
        conn, (datetime.now() - timedelta(seconds=stale_after)).isoformat(timespec="seconds")
    )

    def consider(event_id: int, event: dict[str, Any]) -> None:
        key = _event_dispatch_key(event)
        current = eligible_by_key.get(key)
        if current is None:
            eligible_by_key[key] = (event_id, event)
        elif _prefer_event_for_dispatch(event, current[1]):
            debounced.append(current)
            eligible_by_key[key] = (event_id, event)
        else:
            debounced.append((event_id, event))

    for event in events:
        event_id, is_new = db.save_market_event(conn, event)
        stored += int(is_new)
        if is_new and event["gate_status"] == "eligible":
            consider(event_id, event)

    # A burst can exceed the small live-review budget. Rehydrate only recent
    # deferred events, then let the same priority logic work them off on later
    # ticks. Their eventual review always fetches fresh data again.
    max_age = max(float(cfg.event_monitor_cfg.get("deferred_event_max_age_minutes", 45)), 1.0)
    deferred_limit = max(int(cfg.event_monitor_cfg.get("deferred_events_per_run", 10)), 1)
    cutoff = (datetime.now() - timedelta(minutes=max_age)).isoformat(timespec="seconds")
    for row in db.deferred_market_events(conn, cutoff, deferred_limit):
        event_id = int(row["id"])
        deferred_ids.add(event_id)
        event = _event_from_row(row)
        consider(event_id, event)
    stage = str(cfg.event_monitor_cfg.get("rollout_stage", "observe_only"))
    for event_id, event in debounced:
        trigger_id = db.start_event_trigger_run(
            conn, event_id=event_id, ticker=event["ticker"], modes_json=event["modes_json"],
            rollout_stage=stage, status="debounced", llm_requested=False,
            priority_class=("critical" if _event_priority(event)[0] >= 1000 else "general"),
        )
        db.finish_event_trigger_run(conn, trigger_id, status="debounced")
    selected = sorted(
        eligible_by_key.values(),
        key=lambda item: _event_priority(item[1]),
        reverse=True,
    )
    if stage in {"live", "llm_dry_run"} and selected:
        from services import routine
        dispatch_limit = 0 if routine.routine_refresh_busy(cfg, conn) else max_tickers
    else:
        dispatch_limit = max_tickers
    for event_id, event in selected[:dispatch_limit]:
        dispatched.append(_dispatch(cfg, conn, event_id, event, provider))
    for event_id, event in selected[dispatch_limit:]:
        if event_id in deferred_ids:
            continue
        trigger_id = db.start_event_trigger_run(
            conn, event_id=event_id, ticker=event["ticker"], modes_json=event["modes_json"],
            rollout_stage=stage, status="deferred", llm_requested=False,
            priority_class=("critical" if _event_priority(event)[0] >= 1000 else "general"),
        )
        db.finish_event_trigger_run(conn, trigger_id, status="deferred")
    return {
        "events_seen": len(events), "events_stored": stored,
        "debounced": len(debounced), "dispatched": dispatched,
        "recovered_stale": recovered_stale,
    }


def run_news_watch(cfg, conn, provider=None, *, now: datetime | None = None,
                   items: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    monitor_cfg = cfg.event_monitor_cfg
    news_cfg = monitor_cfg.get("news", {})
    et = _now_et(now)
    if not monitor_cfg.get("enabled", False) or not news_cfg.get("enabled", True):
        return {"status": "disabled", "events_seen": 0, "dispatched": []}
    if not is_trading_day(et) or not within_window(
            et, str(news_cfg.get("active_start", "07:00")),
            str(news_cfg.get("active_end", "18:00"))):
        return {"status": "outside_window", "events_seen": 0, "dispatched": []}
    if items is None:
        from services import mexc_stock_futures, mode_lifecycle, news
        # Refresh contract availability before deciding which external
        # underlyings belong in the speculative discovery universe.
        if not mode_lifecycle.is_archived(cfg, "momentum"):
            mexc_stock_futures.refresh_universe(cfg, conn)
        universe = news_poll_universe(cfg, conn)
        from services import core_ig_qs
        holdings = {row["ticker"] for row in core_ig_qs.active_portfolio_holdings(cfg, conn)}
        news_provider_status: dict[str, dict[str, Any]] = {}
        items = [item.as_dict() for item in news.run_pipeline(
            cfg.news_cfg, universe, holdings, set(universe), sector_of=cfg.sector_of,
            now=et, finnhub_api_key=cfg.finnhub_api_key,
            alpaca_cfg=cfg,
            provider_status=news_provider_status,
        )]
        news.persist_provider_health(conn, news_provider_status)
        from services import core_data_freshness
        core_data_freshness.record_news_check(cfg, conn, universe, news_provider_status, now=et)
    events = [_news_event(cfg, conn, item, items, now=et) for item in items if item.get("ticker")]
    result = _persist_and_dispatch(cfg, conn, events, provider)
    return {"status": "ok", **result}


def run_hot_news_watch(cfg, conn, provider=None, *, now: datetime | None = None,
                       items: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Fast, bounded news pass for assets that could change a decision today."""
    monitor_cfg = cfg.event_monitor_cfg
    hot_cfg = monitor_cfg.get("hot_news", {})
    et = _now_et(now)
    if not monitor_cfg.get("enabled", False) or not hot_cfg.get("enabled", True):
        return {"status": "disabled", "events_seen": 0, "dispatched": []}
    if not is_trading_day(et) or not within_window(
            et, str(hot_cfg.get("active_start", "06:00")),
            str(hot_cfg.get("active_end", "18:00"))):
        return {"status": "outside_window", "events_seen": 0, "dispatched": []}

    universe = hot_news_universe(cfg, conn, now=et)
    if items is None:
        from services import macro_watch, news
        try:
            macro_watch.refresh_channel_health(cfg, conn, now=et)
        except Exception:
            log.exception("macro channel health refresh failed")
        settings = deepcopy(cfg.news_cfg)
        settings["top_n"] = max(int(hot_cfg.get("top_n", len(universe) or 1)), 1)
        providers = settings.setdefault("providers", {})
        finnhub = providers.setdefault("finnhub", {})
        finnhub["max_calls_per_run"] = max(int(
            hot_cfg.get("finnhub_max_calls_per_run", len(universe) + 2)
        ), 1)
        providers["yfinance_max_fallback_tickers_per_run"] = max(int(
            hot_cfg.get("yfinance_max_fallback_tickers_per_run", min(len(universe), 6))
        ), 0)
        from services import core_ig_qs
        holdings = {row["ticker"] for row in core_ig_qs.active_portfolio_holdings(cfg, conn)}
        provider_status: dict[str, dict[str, Any]] = {}
        items = [item.as_dict() for item in news.run_pipeline(
            settings, universe, holdings, set(universe), sector_of=cfg.sector_of,
            now=et, finnhub_api_key=cfg.finnhub_api_key,
            alpaca_cfg=cfg,
            provider_status=provider_status,
        )]
        news.persist_provider_health(conn, provider_status)
        from services import core_data_freshness
        core_data_freshness.record_news_check(cfg, conn, universe, provider_status, now=et)
    events = [_news_event(cfg, conn, item, items, now=et) for item in items if item.get("ticker")]
    result = _persist_and_dispatch(cfg, conn, events, provider)
    return {"status": "ok", "hot_tickers": universe, **result}


def run_market_watch(cfg, conn, provider=None, *, now: datetime | None = None,
                     snapshots: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    monitor_cfg = cfg.event_monitor_cfg
    market_cfg = monitor_cfg.get("market", {})
    et = _now_et(now)
    if not monitor_cfg.get("enabled", False) or not market_cfg.get("enabled", True):
        return {"status": "disabled", "events_seen": 0, "dispatched": []}
    if not is_trading_day(et) or not within_window(
            et, str(market_cfg.get("active_start", "09:35")),
            str(market_cfg.get("active_end", "15:45"))):
        return {"status": "outside_window", "events_seen": 0, "dispatched": []}
    snapshots_supplied = snapshots is not None
    stale_snapshots = 0
    if snapshots is None:
        from services import data_quality, intraday_data, mexc_stock_futures, mode_lifecycle
        # This is a metadata-only MEXC request. The following snapshots still
        # come exclusively from the configured external intraday provider.
        momentum_active = not mode_lifecycle.is_archived(cfg, "momentum")
        if momentum_active:
            mexc_stock_futures.refresh_universe(cfg, conn)
        poll_tickers = market_poll_universe(cfg, conn, now=et)
        fetched = intraday_data.fetch_snapshots(
            cfg, [*poll_tickers, "SPY"], now=et
        )
        maximum_age = float(cfg.intraday_data_cfg.get("max_snapshot_age_minutes", 15))
        fresh: list[dict[str, Any]] = []
        ages: list[float] = []
        for snapshot in fetched.get("snapshots", []):
            quality = data_quality.snapshot_status(
                snapshot, max_age_minutes=maximum_age, now=et
            )
            snapshot["freshness"] = quality
            if quality["age_minutes"] is not None:
                ages.append(float(quality["age_minutes"]))
            if quality["status"] == "fresh":
                fresh.append(snapshot)
            else:
                stale_snapshots += 1
        snapshots = fresh
        # Map eligible contracts to the freshly collected *external* underlying
        # snapshot. MEXC ticker/kline/order-book data is intentionally absent.
        if momentum_active:
            snapshots.extend(mexc_stock_futures.contract_snapshots_from_underlyings(
                cfg, conn, fresh
            ))
        provider_name = fetched.get("provider") or "unavailable"
        raw_snapshots = list(fetched.get("snapshots") or [])
        upstream_status = str(fetched.get("status") or "empty")
        if fresh:
            health_status = "degraded" if stale_snapshots or fetched.get("error") else "ok"
        elif stale_snapshots:
            health_status = "stale"
        elif upstream_status == "ok":
            health_status = "empty"
        else:
            health_status = upstream_status
        db.upsert_source_health(
            conn, source=f"intraday_{provider_name}",
            status=health_status,
            data_as_of=max((item.get("as_of") or "" for item in raw_snapshots), default=None),
            age_minutes=min(ages) if ages else None, error=fetched.get("error"),
            metadata={"fresh": len(fresh), "stale": stale_snapshots,
                      "total": len(raw_snapshots),
                      "feed": next((item.get("feed") for item in raw_snapshots if item.get("feed")), None),
                      "credits_used": fetched.get("credits_used", 0),
                      "skipped_primary_tickers": len(fetched.get("skipped_primary_tickers", []))},
        )
    events = [event for snapshot in snapshots
              if str(snapshot.get("ticker") or "").upper() != "SPY"
              if (event := _market_event(cfg, conn, snapshot, et)) is not None]
    if not snapshots_supplied:
        events.extend(_technical_setup_events(cfg, conn, snapshots, et))
    if market_cfg.get("options_proxy_enabled", True) and not snapshots_supplied:
        from services import options_activity
        maximum = max(int(market_cfg.get("max_options_snapshots_per_run", 1)), 0)
        for event in events[:maximum]:
            if str(event["ticker"]).upper().startswith("MEXC:"):
                continue
            try:
                snapshot = options_activity.fetch_snapshot(
                    event["ticker"],
                    max_days_to_expiry=int(market_cfg.get("options_max_days_to_expiry", 45)),
                )
                if snapshot:
                    bucket = _now_et(et).replace(minute=0, second=0, microsecond=0)
                    snapshot["fingerprint"] = _fingerprint(
                        "options", event["ticker"], snapshot.get("expiration"), bucket
                    )
                    db.save_options_activity_snapshot(conn, snapshot)
                    event["payload"]["options_activity_proxy"] = snapshot
                    event["payload_json"] = json.dumps(
                        event["payload"], ensure_ascii=False, default=str
                    )
            except Exception:
                log.info("options activity proxy unavailable for %s", event["ticker"])
    result = _persist_and_dispatch(cfg, conn, events, provider)
    return {"status": "ok", "stale_snapshots": stale_snapshots, **result}


def run_sec_watch(cfg, conn, provider=None, *, now: datetime | None = None,
                  items: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    monitor_cfg = cfg.event_monitor_cfg
    sec_cfg = monitor_cfg.get("sec", {})
    et = _now_et(now)
    if not monitor_cfg.get("enabled", False) or not sec_cfg.get("enabled", True):
        return {"status": "disabled", "events_seen": 0, "dispatched": []}
    if not within_window(et, str(sec_cfg.get("active_start", "06:00")),
                         str(sec_cfg.get("active_end", "20:00"))):
        return {"status": "outside_window", "events_seen": 0, "dispatched": []}
    if items is None:
        from services import official_catalysts
        universe = list(priority_universe(cfg, conn))
        for entry in cfg.watchlist.values():
            if isinstance(entry, dict):
                universe.extend(str(t).upper() for t in (entry.get("stocks") or []))
        universe = list(dict.fromkeys(universe))
        try:
            items = official_catalysts.collect_sec(cfg, universe)
        except Exception as exc:
            db.upsert_source_health(
                conn, source="event_sec_watch", status="error",
                error=type(exc).__name__,
                metadata={"universe_size": len(universe)},
            )
            log.warning("SEC event scan failed: %s", exc)
            return {"status": "DATA_BLOCKED", "reason": type(exc).__name__,
                    "events_seen": 0, "events_stored": 0, "dispatched": []}
        db.upsert_source_health(
            conn, source="event_sec_watch", status="ok",
            metadata={"universe_size": len(universe), "filing_events": len(items)},
        )
    events = [_source_event(cfg, conn, item, now=et) for item in items if item.get("ticker")]
    result = _persist_and_dispatch(cfg, conn, events, provider)
    discovery_cfg = cfg.opportunity_discovery_v3_cfg
    filings = [
        event["payload"] for event in events
        if event["payload"].get("accession")
        and str(event["payload"].get("form") or "").upper()
        in {"8-K", "6-K", "10-Q", "10-K", "20-F", "40-F"}
        and event["payload"]["freshness"]["status"] == "fresh"
        and news_service.published_at_datetime(event["occurred_at"]) <= et
    ]
    result["research_filings"] = {"observed": len(filings), "inserted": 0}
    if discovery_cfg.get("enabled", True) and filings:
        # A fresh filing is a research input even when it cannot wake a buy review.
        from services import opportunity_universe
        try:
            intake = opportunity_universe.ingest_changed_pool(
                conn, documents=filings, as_of=et, cfg=cfg, include_market_events=False,
                lookback_hours=float(discovery_cfg.get("changed_ticker_lookback_hours", 36)),
                limit=int(discovery_cfg.get("changed_ticker_limit", 200)),
            )
            result["research_filings"]["inserted"] = intake["inserted"]
            log.info("SEC discovery intake: observed=%d inserted=%d",
                     len(filings), intake["inserted"])
        except Exception as exc:
            result["research_filings"]["error"] = type(exc).__name__
            log.exception("SEC filing intake for discovery failed")
    return {"status": "ok", **result}


def run_official_watch(cfg, conn, provider=None, *, now: datetime | None = None,
                       items: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    monitor_cfg = cfg.event_monitor_cfg
    official_cfg = monitor_cfg.get("official", {})
    if not monitor_cfg.get("enabled", False) or not official_cfg.get("enabled", True):
        return {"status": "disabled", "events_seen": 0, "dispatched": []}
    if items is None:
        from services import official_catalysts
        et_date = _now_et(now).date()
        items = official_catalysts.collect_official(cfg, now=et_date)
        refresh_key = "official_13f_refresh_date"
        if db.get_setting(conn, refresh_key) != et_date.isoformat():
            try:
                items.extend(official_catalysts.collect_13f_changes(
                    cfg, priority_universe(cfg, conn)
                ))
                db.set_setting(conn, refresh_key, et_date.isoformat())
            except Exception:
                log.exception("13F daily refresh failed")
    events = [_source_event(cfg, conn, item, now=_now_et(now)) for item in items if item.get("ticker")]
    result = _persist_and_dispatch(cfg, conn, events, provider)
    return {"status": "ok", **result}
