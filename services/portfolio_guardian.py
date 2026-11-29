"""LLM-free portfolio health monitoring and weekly manual-review bundles.

The Guardian observes holdings, prices, allocation, recent persisted news,
SEC snapshots, and structured thesis keywords. It only creates alerts and
review suggestions; there is no order execution path in this module.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from typing import Any

from services import (core_capital_safety, core_portfolio_manager, core_strategy,
                      db, digest, global_market_risk, portfolio, risk_manager)
from services.data_quality import NY_TZ

log = logging.getLogger("portfolio_guardian")


def _cfg(cfg) -> dict[str, Any]:
    value = getattr(cfg, "portfolio_guardian_cfg", None)
    if isinstance(value, dict):
        return value
    strategy = getattr(cfg, "strategy", {}) or {}
    value = strategy.get("portfolio_guardian", {})
    return value if isinstance(value, dict) else {}


def _pct_change(current: float, previous: float | None) -> float | None:
    if previous is None or previous <= 0:
        return None
    return round((current / previous - 1.0) * 100.0, 2)


def _json(value: str | None, default: Any) -> Any:
    try:
        return json.loads(value or "")
    except (TypeError, ValueError, json.JSONDecodeError):
        return default


def _recent_news(conn, ticker: str, now: datetime, days: int = 7) -> list[dict[str, Any]]:
    since = (now - timedelta(days=days)).isoformat(timespec="seconds")
    rows = conn.execute(
        """SELECT headline, sentiment, relevance, source, published_at
           FROM news_items
           WHERE ticker=? AND COALESCE(created_at, published_at)>=?
           ORDER BY COALESCE(relevance,0) DESC, id DESC LIMIT 20""",
        (ticker.upper(), since),
    ).fetchall()
    return [dict(row) for row in rows]


def _next_earnings(conn, ticker: str, today: date) -> str | None:
    row = conn.execute(
        """SELECT event_date FROM corporate_calendar_events
           WHERE ticker=? AND event_type='earnings' AND event_date>=?
           ORDER BY event_date ASC LIMIT 1""",
        (ticker.upper(), today.isoformat()),
    ).fetchone()
    return str(row["event_date"]) if row else None


def _earnings_context(conn, ticker: str, today: date) -> str:
    rows = conn.execute(
        """SELECT event_date, source, confidence, last_seen_at
           FROM corporate_calendar_events
           WHERE ticker=? AND event_type='earnings' AND event_date>=?
           ORDER BY event_date ASC LIMIT 50""",
        (ticker.upper(), today.isoformat()),
    ).fetchall()
    row = None
    for event in rows:
        try:
            age = (today - date.fromisoformat(str(event["last_seen_at"])[:10])).days
        except ValueError:
            continue
        if 0 <= age <= 7:
            row = event
            break
    if row is None:
        return "unavailable or stale; verify with issuer"
    return (f"{row['event_date']} (source: {row['source'] or 'unknown'}; "
            f"confidence: {row['confidence'] or 'unknown'}; "
            f"last seen: {row['last_seen_at'] or 'unknown'}; not confirmed)")


def thesis_status(conn, ticker: str, *, now: datetime | None = None, cfg=None) -> dict[str, Any]:
    """Rule-based thesis keyword status; UNKNOWN is preferable to guessing."""
    now = now or datetime.now()
    assessment = core_capital_safety.resolve_thesis_status(
        conn, cfg, ticker, now=now,
    ) if cfg is not None else None
    if assessment is not None:
        return {
            "status": assessment["status"], "reason": assessment["reason"],
            "thesis": None,
            "matched": [event.get("headline") for event in assessment.get("material_events", [])],
            "source": assessment.get("source"), "freshness": assessment.get("freshness"),
        }
    row = db.get_investment_thesis(conn, ticker)
    if row is None:
        legacy = db.get_theses(conn, ticker)
        if not legacy:
            return {"status": "UNKNOWN", "reason": "no structured investment thesis",
                    "thesis": None, "matched": []}
        return {"status": "UNKNOWN",
                "reason": "legacy thesis exists but has no invalidation keywords",
                "thesis": legacy[0]["thesis"], "matched": []}
    invalidations = [str(item).strip().lower() for item in
                     _json(row["invalidation_conditions_json"], []) if str(item).strip()]
    monitoring = [str(item).strip().lower() for item in
                  _json(row["monitoring_keywords_json"], []) if str(item).strip()]
    if not invalidations and not monitoring:
        return {"status": "UNKNOWN",
                "reason": "thesis has no invalidation conditions or monitoring keywords",
                "thesis": row["investment_thesis"], "matched": []}
    news = _recent_news(conn, ticker, now)
    matched: list[str] = []
    for item in news:
        headline = str(item.get("headline") or "").lower()
        negative = str(item.get("sentiment") or "").lower() == "negative"
        for condition in invalidations:
            if condition in headline:
                matched.append(condition)
        for keyword in monitoring:
            if negative and keyword in headline:
                matched.append(keyword)
    matched = list(dict.fromkeys(matched))
    if matched:
        return {"status": "RISK", "reason": "news matched thesis-risk keywords",
                "thesis": row["investment_thesis"], "matched": matched}
    return {"status": "ALIVE", "reason": "no deterministic invalidation flag found",
            "thesis": row["investment_thesis"], "matched": []}


def _fundamental_quality(conn, ticker: str) -> dict[str, Any]:
    rows = conn.execute(
        """SELECT revenue, net_income, free_cash_flow, period_kind, filed_at
           FROM company_facts_snapshots WHERE ticker=?
           ORDER BY COALESCE(filed_at, created_at) DESC, id DESC LIMIT 2""",
        (ticker.upper(),),
    ).fetchall()
    if len(rows) < 2:
        return {"status": "UNKNOWN", "reason": "fewer than two SEC snapshots"}
    latest, previous = rows[0], rows[1]
    if latest["period_kind"] in {None, "mixed", "unknown"}:
        return {"status": "UNKNOWN", "reason": "latest SEC periods are not comparable"}
    deteriorations: list[str] = []
    for field, threshold in (("revenue", -15.0), ("net_income", -35.0),
                             ("free_cash_flow", -35.0)):
        new, old = latest[field], previous[field]
        if new is None or old is None or float(old) == 0:
            continue
        change = (float(new) / abs(float(old)) - 1.0) * 100.0
        if float(old) > 0 and change < threshold:
            deteriorations.append(f"{field} {change:.1f}%")
        elif float(old) < 0 and float(new) < float(old):
            deteriorations.append(f"{field} deteriorated")
    if deteriorations:
        return {"status": "DETERIORATING", "reason": "; ".join(deteriorations)}
    comparable = any(latest[field] is not None and previous[field] is not None
                     for field in ("revenue", "net_income", "free_cash_flow"))
    return {
        "status": "STABLE" if comparable else "UNKNOWN",
        "reason": "no material deterioration in comparable SEC metrics"
        if comparable else "no comparable SEC metrics",
    }


def _negative_material_news(news: list[dict[str, Any]], min_relevance: float) -> str | None:
    for item in news:
        if (str(item.get("sentiment") or "").lower() == "negative"
                and float(item.get("relevance") or 0.0) >= min_relevance):
            return str(item.get("headline") or "")
    return None


def _alert(category: str, *, ticker: str | None, sector: str | None,
           severity: str, title: str, message: str, action: str,
           fingerprint: str) -> dict[str, Any]:
    return {
        "category": category, "ticker": ticker, "sector": sector,
        "severity": severity, "title": title, "message": message,
        "action": action, "fingerprint": fingerprint,
    }


def _position_alerts(cfg, conn, state: portfolio.PortfolioState,
                     quotes: dict[str, Any], now: datetime) -> list[dict[str, Any]]:
    settings = _cfg(cfg)
    position_dd = abs(float(settings.get("position_drawdown_alert_pct", 15.0)))
    alerts: list[dict[str, Any]] = []
    for position in state.positions:
        if not position.priced:
            continue
        ticker = position.ticker
        thesis = thesis_status(conn, ticker, now=now, cfg=cfg)
        from services import core_ig_qs
        funds = set(core_ig_qs.ETF_LOOKTHROUGH) | {"GLD"}
        funds.update(((getattr(cfg, "strategy", {}) or {}).get("issuer_taxonomy") or {})
                     .get("fund_classifications", {}))
        earnings = ("not applicable to fund" if ticker.upper() in funds
                    else _earnings_context(conn, ticker, now.date()))
        pnl_pct = float(position.unrealized_pnl_pct or 0.0)

        if pnl_pct <= -position_dd:
            quote = quotes.get(ticker)
            source = getattr(quote, "source", "") or "unknown"
            observed = getattr(quote, "market_as_of", "") or "unavailable"
            message = (
                "💼 PORTFOLIO ALERT\n\n"
                f"Ticker: {ticker}\n"
                f"Recorded average cost: {position.avg_price:.2f} (verify with broker)\n"
                f"Reference price: {position.price:.2f} (source: {source}; as of: {observed})\n"
                f"Change versus recorded cost: {pnl_pct:.1f}%\n"
                f"Sector: {position.sector or 'UNKNOWN'}\n"
                "Cause: unverified; a related headline alone does not establish causation\n"
                f"Next earnings: {earnings}\n"
                f"Thesis: {thesis['status']}\n"
                "Action: Review position"
            )
            alerts.append(_alert(
                "PORTFOLIO_ALERT", ticker=ticker, sector=position.sector,
                severity="HIGH" if pnl_pct <= -25 else "MEDIUM",
                title="Large position drawdown", message=message,
                action="Review position",
                fingerprint=f"position_drawdown:{ticker}:{int(abs(pnl_pct)//5)*5}",
            ))

        if thesis["status"] in {"DAMAGED", "BROKEN"}:
            message = (
                "⚠️ THESIS RISK\n\n"
                f"Ticker: {ticker}\n"
                f"Thesis: {thesis.get('thesis') or 'UNKNOWN'}\n"
                f"Matched: {', '.join(thesis['matched'])}\n"
                "Action: Review thesis; no automatic sell"
            )
            alerts.append(_alert(
                "THESIS_RISK", ticker=ticker, sector=position.sector,
                severity="HIGH", title="Thesis invalidation keyword detected",
                message=message, action="Review thesis; no automatic sell",
                fingerprint=f"thesis_risk:{ticker}:{'|'.join(thesis['matched'])}",
            ))
    return alerts


def _suballocation_allows_add(cfg, state: portfolio.PortfolioState, position) -> bool:
    """Keep any full internal sector sleeve from masquerading as its next add."""
    sector = str(getattr(position, "sector", "") or "")
    ticker = str(getattr(position, "ticker", "") or "").upper()
    return core_strategy.suballocation_allows_add(cfg, sector, ticker, state.positions)


def _core_manager_position_alerts(
    cfg, conn, state: portfolio.PortfolioState, quotes: dict[str, Any],
    now: datetime, global_policy: dict[str, Any],
) -> list[dict[str, Any]]:
    """Meaningful CORE actions only; ordinary HOLD remains silent."""
    sector_map = state.sector_map()
    queue_by_sector = {
        str(row["sector"] or ""): row for row in db.get_core_accumulation_queue(conn)
    }
    global_multiplier = float(
        (global_policy.get("policy") or {}).get("core_dca_multiplier", 1.0)
    )
    alerts: list[dict[str, Any]] = []
    for position in state.positions:
        if position.mode != "core" or not position.priced:
            continue
        ticker = position.ticker
        quote = quotes.get(ticker)
        etf_tickers = (
            set(cfg.etf_tickers()) if callable(getattr(cfg, "etf_tickers", None)) else set()
        )
        thesis = core_capital_safety.resolve_thesis_status(
            conn, cfg, ticker, sector=position.sector,
            asset_kind="etf" if ticker in etf_tickers else "stock",
            role=core_strategy.asset_role(cfg, ticker, position.sector), now=now,
        )
        quality = _fundamental_quality(conn, ticker)
        earnings = _next_earnings(conn, ticker, now.date())
        event_days = None
        if earnings:
            try:
                event_days = max((date.fromisoformat(earnings[:10]) - now.date()).days, 0)
            except ValueError:
                pass
        timing, _ = core_portfolio_manager.timing_score({
            "price": getattr(quote, "price", None) if quote else None,
            "rsi": getattr(quote, "rsi", None) if quote else None,
            "ma20": getattr(quote, "ma20", None) if quote else None,
            "ma50": getattr(quote, "ma50", None) if quote else None,
            "ma200": getattr(quote, "ma200", None) if quote else None,
            "drawdown_pct": getattr(quote, "drawdown_pct", None) if quote else None,
            "return_20d_pct": getattr(quote, "return_20d_pct", None) if quote else None,
            "event_days": event_days,
            "price_ok": bool(quote and getattr(quote, "ok", False)),
        }, cfg, global_policy)
        sw = sector_map.get(position.sector or "")
        queue_row = queue_by_sector.get(position.sector or "")
        action = core_portfolio_manager.position_action(
            sector_status=sw.status if sw else "unknown",
            thesis_status=thesis["status"], fundamental_status=quality["status"],
            event_days=event_days, timing=timing,
            rsi=getattr(quote, "rsi", None) if quote else None,
            queue_status=str(queue_row["status"]) if queue_row else None,
            global_multiplier=global_multiplier,
        )
        if (action in {"ADD_REVIEW", "ADD_FROM_QUEUE"}
                and not _suballocation_allows_add(cfg, state, position)):
            action = "HOLD"
        if action not in {
                "ADD_REVIEW", "ADD_FROM_QUEUE", "PAUSE_DCA",
                "THESIS_REVIEW", "REBALANCE_REVIEW"}:
            continue
        message = "\n".join([
            "💼 CORE POSITION REVIEW", f"Ticker: {ticker}",
            f"Action: {action.replace('_', ' ')}", f"Timing: {timing:.0f}/100",
            f"Sector: {sw.status if sw else 'UNKNOWN'}", f"Thesis: {thesis['status']}",
            f"Event: {event_days if event_days is not None else 'none known'} days",
            "No automatic trade was placed.",
        ])
        alerts.append(_alert(
            action, ticker=ticker, sector=position.sector,
            severity="HIGH" if action == "THESIS_REVIEW" else "MEDIUM",
            title=action.replace("_", " ").title(), message=message,
            action=action.replace("_", " "),
            fingerprint=f"core_position:{ticker}:{action}:{int(timing//5)*5}",
        ))
    return alerts


def _allocation_alerts(cfg, state: portfolio.PortfolioState) -> list[dict[str, Any]]:
    settings = _cfg(cfg)
    drift = float(settings.get("allocation_drift_alert_pct", 5.0))
    alerts: list[dict[str, Any]] = []
    for weight in state.sector_weights:
        if weight.target_pct <= 0 or weight.actual_pct <= weight.target_pct + drift:
            continue
        message = (
            "⚖️ REBALANCE REVIEW\n\n"
            f"Sector: {weight.sector}\n"
            f"Target: {weight.target_pct:.1f}%\n"
            f"Current: {weight.actual_pct:.1f}%\n"
            "Suggested: Slow future DCA; do not force sell"
        )
        alerts.append(_alert(
            "REBALANCE_REVIEW", ticker=None, sector=weight.sector,
            severity="MEDIUM", title=f"{weight.sector} overweight",
            message=message, action="Slow future DCA; do not force sell",
            fingerprint=f"allocation:{weight.sector}:{round(weight.actual_pct)}",
        ))

    guardrail = risk_manager.correlation_guardrail(
        state.sector_weights, cfg.strategy.get("correlation_guardrail", {})
    )
    if guardrail.exceeded:
        message = (
            "⚠️ CORRELATION RISK\n\n"
            f"Cluster exposure: {guardrail.combined_weight:.1f}%\n"
            f"Limit: {guardrail.max_combined:.1f}%\n"
            f"Risk: HIGH\n"
            f"Suggested: {guardrail.suggestion}\n"
            "Automatic rebalance: NO"
        )
        alerts.append(_alert(
            "CORRELATION_RISK", ticker=None, sector="ai_capex_cluster",
            severity="HIGH", title="Correlation cluster limit exceeded",
            message=message, action="Review concentration; do not force sell",
            fingerprint=f"correlation:{round(guardrail.combined_weight)}",
        ))
    return alerts


def _as_utc_timestamp(value: str | None) -> datetime | None:
    """Normalize persisted timestamps before comparing cash flows.

    Older snapshots are naive New York timestamps while broker imports may
    carry an explicit offset.  SQLite compares those ISO strings
    lexicographically, which can incorrectly exclude a same-day deposit and
    turn new cash into apparent performance.
    """
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=NY_TZ)
    return parsed.astimezone(timezone.utc)


def _net_contributions_since(conn, since: str | None, until: str) -> float:
    """External cash flows after a saved portfolio snapshot.

    Portfolio snapshots hold market value, so a manual buy or a cash deposit
    must be backed out before showing a performance percentage.  Cash-funded
    buys cancel correctly: their positive transaction flow is matched by the
    cash-ledger withdrawal recorded in ``db.record_buy``.
    """
    if not since:
        return 0.0
    start, end = _as_utc_timestamp(since), _as_utc_timestamp(until)
    if start is None or end is None:
        return 0.0

    def in_window(value: str | None) -> bool:
        timestamp = _as_utc_timestamp(value)
        return timestamp is not None and start < timestamp <= end

    transaction_total = 0.0
    for row in conn.execute(
        "SELECT action, amount, executed_at, created_at FROM transactions"
    ).fetchall():
        if not in_window(row["executed_at"] or row["created_at"]):
            continue
        amount = float(row["amount"] or 0.0)
        transaction_total += amount if row["action"] == "buy" else -amount if row["action"] == "sell" else 0.0

    cash_total = 0.0
    for row in conn.execute(
        "SELECT action, amount, executed_at, created_at FROM cash_ledger"
    ).fetchall():
        if not in_window(row["executed_at"] or row["created_at"]):
            continue
        amount = float(row["amount"] or 0.0)
        cash_total += amount if row["action"] == "deposit" else -amount if row["action"] == "withdraw" else 0.0
    return transaction_total + cash_total


def _snapshot(cfg, conn, provider, now: datetime) -> tuple[dict[str, Any], portfolio.PortfolioState,
                                                            dict[str, Any]]:
    from services import core_ig_qs, core_strategy_context
    if core_ig_qs.enabled(cfg) and core_strategy_context.current(conn) is not None:
        return _current_core_snapshot(cfg, conn, provider, now)
    ig_qs_active = core_ig_qs.enabled(cfg)
    holdings = (core_ig_qs.active_portfolio_holdings(cfg, conn) if ig_qs_active
                else [dict(row) for row in db.get_holdings(conn)])
    holding_tickers = {str(row["ticker"]).upper() for row in holdings if row["ticker"]}
    # Queue entries often represent an underweight sector that is not owned
    # yet.  They still need a fresh quote in the post-close batch; otherwise a
    # valid deferred tranche can remain WAITING forever because review_queue()
    # has no market data with which to promote it to READY.
    queue_tickers: set[str] = set()
    for row in ([] if core_ig_qs.enabled(cfg) else db.get_core_accumulation_queue(conn)):
        if str(row["status"] or "WAITING").upper() not in {"WAITING", "READY"}:
            continue
        policy = core_strategy.sector_policy(cfg, str(row["sector"] or ""))
        if row["ticker"]:
            queue_tickers.add(str(row["ticker"]).upper())
        for key in ("core_default", "default_alternatives", "conviction_upgrades",
                    "strategic_satellites"):
            queue_tickers.update(str(value).upper() for value in (policy.get(key) or []))
    tickers = sorted(holding_tickers | queue_tickers)
    quotes = provider.get_quotes(tickers, use_cache=False) if tickers else {}
    cash = 0.0 if ig_qs_active else db.cash_balance(conn)
    state = portfolio.build_state(
        holdings, quotes, cfg.target_allocations,
        band=float(cfg.strategy.get("thresholds", {}).get("sector_weight_band_pct", 1.0)),
        cash_balance=cash,
    )
    value = round(state.total_portfolio_value, 2)
    today = now.date().isoformat()
    previous = None
    month_row = None
    peak = None
    if not ig_qs_active:
        previous = conn.execute(
            """SELECT portfolio_value, created_at FROM portfolio_snapshots
               WHERE date<? ORDER BY date DESC LIMIT 1""", (today,)
        ).fetchone()
        month_start = now.date().replace(day=1).isoformat()
        month_row = conn.execute(
            """SELECT portfolio_value, created_at FROM portfolio_snapshots
               WHERE date>=? AND date<? ORDER BY date ASC LIMIT 1""",
            (month_start, today),
        ).fetchone()
        peak = conn.execute(
            "SELECT MAX(portfolio_value) AS peak FROM portfolio_snapshots"
        ).fetchone()
    previous_value = float(previous["portfolio_value"]) if previous else None
    month_value = float(month_row["portfolio_value"]) if month_row else previous_value
    now_iso = now.replace(tzinfo=None).isoformat(timespec="seconds")
    daily_contributions = (_net_contributions_since(
        conn, previous["created_at"] if previous else None, now_iso
    ) if not ig_qs_active else 0.0)
    monthly_contributions = (_net_contributions_since(
        conn,
        month_row["created_at"] if month_row else (previous["created_at"] if previous else None),
        now_iso,
    ) if not ig_qs_active else 0.0)
    historical_peak = float(peak["peak"] or 0.0) if peak else 0.0
    peak_value = max(historical_peak, value)
    positions = [asdict(item) for item in state.positions]
    sector_weights = [asdict(item) for item in state.sector_weights]
    snapshot = {
        "created_at": now_iso,
        "date": today,
        "portfolio_value": None if ig_qs_active else value,
        "known_positions_value": value if ig_qs_active else None,
        "value_basis": "ACTIVE_IG_QS_POSITIONS_CASH_UNKNOWN" if ig_qs_active else "LEGACY_LEDGER",
        "cash": None if ig_qs_active else round(cash, 2),
        "cash_balance_known": not ig_qs_active,
        "positions": positions, "sector_weights": sector_weights,
        "daily_change": (_pct_change(value - daily_contributions, previous_value)
                         if not ig_qs_active else None),
        "monthly_change": (_pct_change(value - monthly_contributions, month_value)
                           if not ig_qs_active else None),
        "drawdown": (_pct_change(value, peak_value) if not ig_qs_active else None),
    }
    return snapshot, state, quotes


def _current_core_snapshot(cfg, conn, provider, now):
    from services import core_ig_qs, core_strategy_context
    cfg = core_ig_qs.current_config(cfg, conn)
    context = core_strategy_context.current(conn)
    quotes = provider.get_quotes(context.get("observed_tickers_from_user_photos") or [], use_cache=False)
    view = core_strategy_context.position_observation(cfg, conn, quotes, now=now)
    ready = view["reconciliation"]["ready"]
    all_priced = ready and all(p["priced"] or p["quantity"] == 0 for p in view["positions"])
    value = view["known_positions_value"]
    positions = [portfolio.Position(**{k: p.get(k) for k in portfolio.Position.__dataclass_fields__})
                 for p in view["positions"]]
    state = portfolio.PortfolioState(positions, [], value, 0, 0, 0, 0,
                                    core_nav=value + view["cash"] if all_priced else 0,
                                    total_portfolio_value=value)
    snapshot = {"created_at": now.isoformat(timespec="seconds"), "date": now.date().isoformat(),
        "data_status": "user_reconciled_positions" if all_priced else "value_observation_estimates_only",
        "portfolio_value": value + view["cash"] if all_priced else None,
        "known_positions_value": value, "value_basis": "USER_RECONCILED_ACCOUNT" if all_priced else "USER_SCREENSHOT_VALUES_NOT_LIVE_NAV",
        "cash": view["cash"], "cash_balance_known": ready, "positions": view["positions"], "sector_weights": [],
        "daily_change": None, "monthly_change": None, "drawdown": None,
        "reconciliation": {k: v for k, v in view["reconciliation"].items() if k not in {"positions"}},
        "planning_budget_is_not_cash": True, "estimated_quantities_grant_permission": False}
    return snapshot, state, quotes


def run_daily(cfg, conn, provider, *, send: bool = True,
              now: datetime | None = None) -> dict[str, Any]:
    from services import core_ig_qs
    cfg = core_ig_qs.current_config(cfg, conn)
    settings = _cfg(cfg)
    if not settings.get("enabled", True):
        return {"status": "disabled", "alerts": [], "sent": 0,
                "llm_api_calls": 0, "automatic_trades": 0}
    live_scheduled_run = now is None
    db.init_db(conn)
    db.backfill_investment_theses(conn)
    now = now or datetime.now(NY_TZ)
    try:
        snapshot, state, quotes = _snapshot(cfg, conn, provider, now)
        snapshot_id = (None if core_ig_qs.enabled(cfg)
                       else db.save_portfolio_snapshot(conn, snapshot))
    except Exception as exc:
        log.exception("portfolio snapshot failed")
        return {"status": "data_unavailable", "error": str(exc), "alerts": [],
                "sent": 0, "llm_api_calls": 0, "automatic_trades": 0}

    global_policy = global_market_risk.latest_policy(conn, cfg)
    candidates = _position_alerts(cfg, conn, state, quotes, now)
    if not core_ig_qs.enabled(cfg):
        candidates += (_core_manager_position_alerts(cfg, conn, state, quotes, now, global_policy)
                       + _allocation_alerts(cfg, state))
    thesis_by_ticker = {
        position.ticker: thesis_status(conn, position.ticker, now=now, cfg=cfg)["status"]
        for position in state.positions if position.mode == "core"
    }
    try:
        queue_events = [] if core_ig_qs.enabled(cfg) else core_portfolio_manager.review_queue(
            cfg, conn, state, quotes, global_policy,
            thesis_by_ticker=thesis_by_ticker, now=now,
        )
        for event in queue_events:
            candidates.append(_alert(
                event["kind"], ticker=event.get("ticker"), sector=event.get("sector"),
                severity="MEDIUM", title=event["kind"].replace("_", " ").title(),
                message=event["message"], action="Manual review",
                fingerprint=event.get("fingerprint") or
                f"{event['kind']}:{event.get('ticker')}:{now.date().isoformat()}",
            ))
    except Exception:
        log.exception("CORE Portfolio Manager queue review failed open")
        queue_events = []
    if snapshot.get("drawdown") is not None:
        portfolio_dd = abs(float(settings.get("portfolio_drawdown_alert_pct", 10.0)))
        if float(snapshot["drawdown"]) <= -portfolio_dd:
            candidates.append(_alert(
                "PORTFOLIO_ALERT", ticker=None, sector=None, severity="HIGH",
                title="Portfolio drawdown threshold reached",
                message=(
                    "💼 PORTFOLIO ALERT\n\n"
                    f"Portfolio drawdown: {snapshot['drawdown']:.1f}%\n"
                    "Action: Review risk; no automatic sell"
                ),
                action="Review portfolio risk",
                fingerprint=f"portfolio_drawdown:{int(abs(float(snapshot['drawdown']))//5)*5}",
            ))

    # Evidence enrichment is rare and review-only: at most two position-level
    # warnings per run. It cannot change the alert action or execute a sale.
    researched: set[str] = set()
    for candidate in candidates:
        ticker = str(candidate.get("ticker") or "").upper()
        if (not live_scheduled_run or not ticker or ticker in researched or len(researched) >= 2
                or candidate.get("category") not in {
                    "PORTFOLIO_ALERT", "THESIS_RISK", "ADD_REVIEW",
                    "ADD_FROM_QUEUE", "PAUSE_DCA", "THESIS_REVIEW",
                    "REBALANCE_REVIEW", "RISK_REVIEW",
                }):
            continue
        researched.add(ticker)
        try:
            from services import web_research_gateway
            evidence = db.opportunity_evidence(conn, ticker, limit=80)
            identity = db.global_discovery_security(conn, ticker) or {}
            bundle = {
                "ticker": ticker, "company": identity.get("company_name") or ticker,
                "universe": identity, "valuation_context": {"company_metadata": {}},
                "evidence_registry": evidence,
                "research_completeness": {"gap_audit": []},
                "deterministic_floor": "RISK_REVIEW",
            }
            result = web_research_gateway.gateway(cfg, conn).resolve_agent_requests(
                ticker, bundle, mode="PORTFOLIO_GUARDIAN", requests_=[{
                    "question": (
                        f"Find the latest official company evidence and material event context "
                        f"that may explain the current thesis or drawdown warning for {ticker}"
                    ),
                    "reason": "Portfolio Guardian generated a material manual-review warning",
                    "category": "drawdown_context",
                    "missing_fields": ["latest_company_evidence", "material_event_state"],
                    "priority": "HIGH",
                }], requester="portfolio_guardian",
            )
            candidate["web_research"] = {
                "status": result.get("status"),
                "evidence_ids": [
                    row.get("evidence_id") for row in result.get("evidence") or []
                ],
                "action_mutated": False,
            }
            candidate["message"] += (
                f"\nWeb evidence review: {result.get('status') or 'UNKNOWN'}"
                "; context only, not a verified cause."
            )
        except Exception as exc:
            candidate["web_research"] = {
                "status": "DATA_DEGRADED", "error": type(exc).__name__,
                "action_mutated": False,
            }

    stored: list[dict[str, Any]] = []
    sent_count = 0
    for candidate in candidates:
        if candidate["fingerprint"].startswith("position_drawdown:"):
            # A fresh, worse five-point drawdown bucket gets its own fingerprint.
            # Avoid repeating an unchanged warning daily; preserve prior records.
            local_now = now.astimezone().replace(tzinfo=None) if now.tzinfo else now
            cutoff = (local_now - timedelta(days=3)).isoformat(timespec="seconds")
            previous = conn.execute(
                """SELECT id FROM portfolio_alerts WHERE fingerprint=?
                   AND sent_to_telegram=1 AND sent_at>=? ORDER BY id DESC LIMIT 1""",
                (candidate["fingerprint"], cutoff),
            ).fetchone()
            if previous:
                stored.append({**candidate, "id": previous["id"], "is_new": False,
                               "sent": False, "suppressed": "unchanged_recent_warning"})
                continue
        candidate["source_id"] = snapshot_id
        alert_id, is_new = db.add_portfolio_alert(conn, candidate)
        sent = False
        existing = conn.execute(
            "SELECT sent_to_telegram FROM portfolio_alerts WHERE id=?", (alert_id,),
        ).fetchone()
        if (send and cfg.is_telegram_ready()
                and (is_new or (existing is not None and not existing["sent_to_telegram"]))):
            sent = digest.send_to_telegram(
                cfg.telegram_token, cfg.allowed_chat_id, candidate["message"]
            )
            if sent:
                db.mark_portfolio_alert_sent(conn, alert_id)
                sent_count += 1
                if candidate["category"] == "QUEUE_PENDING_REVIEW":
                    conn.execute(
                        """UPDATE portfolio_alerts SET status='SUPERSEDED'
                           WHERE category='QUEUE_READY' AND sector=? AND ticker=?
                             AND sent_to_telegram=0 AND status='OPEN'""",
                        (candidate.get("sector"), candidate.get("ticker")),
                    )
                    conn.commit()
        stored.append({**candidate, "id": alert_id, "is_new": is_new, "sent": sent})
    return {
        "status": "ok", "snapshot_id": snapshot_id, "snapshot": snapshot,
        "alerts": stored, "sent": sent_count, "llm_api_calls": 0,
        "global_market_risk": global_policy,
        "core_queue_events": queue_events,
        "automatic_trades": 0, "manual_review_required": True,
    }


def _manual_review_watches(conn, *, active_core_tickers: set[str] | None = None) -> list[dict[str, Any]]:
    """Compact active-watch state for a manual portfolio decision."""
    watches: list[dict[str, Any]] = []
    for row in db.armed_watches(conn, status="WATCHING"):
        if (str(row["mode"] or "").lower() == "core"
                and active_core_tickers is not None
                and str(row["ticker"]).upper() not in active_core_tickers):
            continue
        watches.append({
            "id": int(row["id"]),
            "ticker": row["ticker"],
            "mode": row["mode"],
            "setup_type": row["setup_type"],
            "preferred_entry": row["preferred_entry"],
            "confirmation_entry": row["confirmation_entry"],
            "stop_level": row["stop_level"],
            "targets": _json(row["targets_json"], []),
            "expires_at": row["expires_at"],
            "last_checked": row["last_checked"],
            "last_price": row["last_price"],
            "conditions": _json(row["conditions_json"], {}),
        })
    return watches


def _manual_review_pending_signals(conn, limit: int = 20, *,
                                   suppress_legacy_core: bool = False) -> list[dict[str, Any]]:
    mode_filter = "AND lower(COALESCE(mode,'')) <> 'core'" if suppress_legacy_core else ""
    rows = conn.execute(
        """SELECT id, created_at, ticker, mode, sector, action, amount_usd,
                  score, confidence, horizon, thesis, risks, entry_price,
                  stop_price, target_prices_json, setup_type
           FROM trade_signals
           WHERE status='pending' """ + mode_filter + """
           ORDER BY id DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    return [{
        "id": int(row["id"]),
        "created_at": row["created_at"],
        "ticker": row["ticker"],
        "mode": row["mode"],
        "sector": row["sector"],
        "action": row["action"],
        "amount_usd": row["amount_usd"],
        "score": row["score"],
        "confidence": row["confidence"],
        "horizon": row["horizon"],
        "thesis": row["thesis"],
        "risks": row["risks"],
        "entry_price": row["entry_price"],
        "stop_price": row["stop_price"],
        "target_prices": _json(row["target_prices_json"], []),
        "setup_type": row["setup_type"],
    } for row in rows]


def _manual_review_alerts(conn, since: str, *,
                          archived_core_tickers: set[str] | None = None,
                          suppress_legacy_core_actions: bool = False) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT id, category, ticker, sector, severity, title, action,
                  created_at, sent_to_telegram
           FROM portfolio_alerts
           WHERE status='OPEN' AND created_at>=?
           ORDER BY id DESC LIMIT 30""",
        (f"{since}T00:00:00",),
    ).fetchall()
    legacy_categories = {
        "ADD_REVIEW", "ADD_FROM_QUEUE", "QUEUE_READY", "QUEUE_PENDING_REVIEW",
        "REBALANCE_REVIEW", "PAUSE_DCA", "CORE_ACCUMULATION_REVIEW",
    }
    output = []
    for raw in rows:
        row = dict(raw)
        ticker = str(row.get("ticker") or "").upper()
        if suppress_legacy_core_actions and row.get("category") in legacy_categories:
            continue
        if archived_core_tickers and ticker in archived_core_tickers:
            continue
        output.append(row)
    return output


def build_manual_review_bundle(cfg, conn, provider, *,
                               now: datetime | None = None) -> dict[str, Any]:
    """Fresh, read-only context for a manual human/Claude portfolio review.

    It obtains current quotes, but intentionally does not persist a snapshot,
    create an alert, send Telegram, call an LLM, or modify transactions.
    """
    now = now or datetime.now(NY_TZ)
    from services import core_ig_qs
    cfg = core_ig_qs.current_config(cfg, conn)
    ig_qs_active = core_ig_qs.enabled(cfg)
    try:
        snapshot, _state, quotes = _snapshot(cfg, conn, provider, now)
    except Exception as exc:
        log.warning("manual portfolio review could not fetch fresh quotes: %s", exc)
        return {
            "status": "data_unavailable",
            "error": str(exc),
            "manual_review_required": True,
            "automatic_trades": 0,
            "llm_api_calls": 0,
            "llm_cost_usd": 0.0,
        }

    since = (now.date() - timedelta(days=7)).isoformat()
    positions = list(snapshot["positions"])
    ranked_positions = sorted(
        [position for position in positions if position.get("unrealized_pnl_pct") is not None],
        key=lambda item: float(item["unrealized_pnl_pct"]),
        reverse=True,
    )
    baseline = conn.execute(
        """SELECT portfolio_value, created_at FROM portfolio_snapshots
           WHERE date>=? AND date<? ORDER BY date ASC LIMIT 1""",
        (since, snapshot["date"]),
    ).fetchone()
    weekly_change = (
        _pct_change(
            float(snapshot["portfolio_value"]) - _net_contributions_since(
                conn, baseline["created_at"], snapshot["created_at"],
            ),
            float(baseline["portfolio_value"]),
        )
        if baseline and not ig_qs_active else None
    )
    thesis_reviews = []
    from services import core_intelligence
    ig_qs_cards = core_intelligence.latest_cards(conn) if ig_qs_active else {}
    ig_qs_assessments = core_ig_qs.latest_assessments(
        conn, max_age_days=float(core_ig_qs.settings(cfg)["max_research_age_days"])
    ) if ig_qs_active else {}
    for position in positions:
        status = thesis_status(conn, str(position["ticker"]), now=now, cfg=cfg)
        if ig_qs_active:
            sleeve = core_ig_qs.EXPOSURE_PROXIES.get(position["ticker"], position["ticker"])
            card = ig_qs_cards.get(sleeve)
            assessment = ig_qs_assessments.get(sleeve) or {}
            state = card["thesis"]["state"] if card else assessment.get("thesis_status", "UNKNOWN")
            status = {"status": state, "reason": (
                "; ".join(card["critical_gaps"]) if card and card["critical_gaps"]
                else assessment.get("fundamental_change") or "current IG-QS assessment"),
                "matched": [], "source": "IG_QS_INVESTMENT_CARD" if card else "IG_QS_ASSESSMENT"}
        emerging_context = db.emerging_lifecycle_context(
            conn, str(position["ticker"])
        )
        thesis_reviews.append({
            "ticker": position["ticker"],
            "mode": position.get("mode"),
            "sector": position.get("sector"),
            "status": status["status"],
            "reason": status["reason"],
            "matched": status["matched"],
            "emerging_discovery": emerging_context or None,
        })
    active_core_tickers = {str(row["ticker"]).upper() for row in positions} if ig_qs_active else None
    archived_core_tickers = None
    if ig_qs_active:
        archived_core_tickers = {
            str(row["ticker"]).upper() for row in db.get_holdings(
                conn, mode="core", include_zero=False,
            )
        } - (active_core_tickers or set())
    alerts = _manual_review_alerts(
        conn, since, archived_core_tickers=archived_core_tickers,
        suppress_legacy_core_actions=ig_qs_active,
    )
    historical_alerts = []
    if snapshot.get("reconciliation") is not None:
        historical_alerts = [{**a, "not_current_account_evidence": True} for a in alerts
                             if a.get("ticker") in active_core_tickers and a.get("category") == "PORTFOLIO_ALERT"]
        alerts = [a for a in alerts if not (a.get("ticker") in active_core_tickers and a.get("category") == "PORTFOLIO_ALERT")]
    global_policy = global_market_risk.latest_policy(conn, cfg)
    reserve_policy = (global_policy.get("policy") or {}).get("minimum_cash_reserve_pct")
    cash_reserve = ({
        "status": "UNKNOWN", "capital_permitted": False,
        "tracked_cash_usd": None, "core_nav_usd": None,
        "reason": "active IG-QS account cash is not reconciled",
    } if ig_qs_active and not snapshot.get("cash_balance_known") else core_capital_safety.cash_reserve_status(
        cash_balance_usd=snapshot["cash"],
        core_nav_usd=float(getattr(_state, "core_nav", 0.0) or 0.0),
        minimum_cash_reserve_pct=(None if reserve_policy is None else float(reserve_policy)),
        ledger_configured=bool(db.cash_ledger_recent(conn, limit=1)),
    ))
    bundle = {
        "data_status": snapshot.get("data_status") or ("live_positions_cash_unknown" if ig_qs_active else "live"),
        "generated_at": now.replace(tzinfo=None).isoformat(timespec="seconds"),
        "data_as_of": snapshot["created_at"],
        "period_start": since,
        "period_end": snapshot["date"],
        "portfolio_value": snapshot["portfolio_value"],
        "known_positions_value": snapshot.get("known_positions_value"),
        "cash": snapshot["cash"],
        "cash_balance_known": snapshot.get("cash_balance_known", True),
        "cash_reserve": cash_reserve,
        "daily_change": snapshot["daily_change"],
        "weekly_change": weekly_change,
        "monthly_change": snapshot["monthly_change"],
        "drawdown": snapshot["drawdown"],
        "positions": positions,
        "biggest_winners": ranked_positions[:3],
        "biggest_losers": list(reversed(ranked_positions[-3:])),
        "sector_weights": None if ig_qs_active else snapshot["sector_weights"],
        "sector_weights_model": "UNAVAILABLE_CASH_UNKNOWN" if ig_qs_active else "ACTIVE",
        "active_core_strategy": core_ig_qs.STRATEGY_ID if ig_qs_active else "LEGACY_V3_3",
        "core_ig_qs": ({
            "state": core_ig_qs.settings(cfg)["state"],
            "targets": core_ig_qs.settings(cfg)["targets"],
            "data_status": snapshot.get("data_status") or "SHADOW_PARTIAL",
            "active_position_tickers": sorted(active_core_tickers or set()),
            "cash_balance_known": snapshot.get("cash_balance_known", False),
        } if ig_qs_active else None),
        "thesis_reviews": thesis_reviews,
        "account_reconciliation": snapshot.get("reconciliation"),
        "estimated_quantities_grant_permission": snapshot.get("estimated_quantities_grant_permission", False),
        "active_armed_watches": _manual_review_watches(
            conn, active_core_tickers=active_core_tickers,
        ),
        "pending_signals": _manual_review_pending_signals(
            conn, suppress_legacy_core=ig_qs_active,
        ),
        "alerts": alerts,
        "historical_account_alerts": historical_alerts,
        "global_market_risk": global_policy,
        "potential_actions": list(dict.fromkeys(str(row["action"]) for row in alerts)),
        "data_coverage": {
            "quote_timestamps": {ticker: getattr(quote, "market_as_of", None) for ticker, quote in quotes.items()},
            "quoted_tickers": sorted(quotes),
            "unpriced_positions": [p["ticker"] for p in positions if not p.get("priced")],
            "active_core_tickers": sorted(active_core_tickers or set()) if ig_qs_active else None,
            "excluded_legacy_core_ticker_count": len(archived_core_tickers or set()) if ig_qs_active else 0,
        },
        "manual_review_required": True,
        "automatic_trades": 0,
        "llm_api_calls": 0,
        "llm_cost_usd": 0.0,
    }
    return {
        "status": "ok",
        "bundle": bundle,
        "manual_review_required": True,
        "automatic_trades": 0,
        "llm_api_calls": 0,
        "llm_cost_usd": 0.0,
    }


def build_weekly_review_bundle(conn, *, cfg=None, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now()
    since = (now.date() - timedelta(days=7)).isoformat()
    from services import core_ig_qs
    if cfg is not None and core_ig_qs.enabled(cfg):
        observation = core_ig_qs.observed_summary(conn, core_ig_qs.validate(cfg))
        archived = {
            str(row["ticker"]).upper() for row in db.get_holdings(
                conn, mode="core", include_zero=False,
            )
        } - {str(row["ticker"]).upper() for row in core_ig_qs.active_core_holdings(cfg, conn)}
        alerts = _manual_review_alerts(
            conn, since, archived_core_tickers=archived,
            suppress_legacy_core_actions=True,
        )
        return {
            "period_start": since, "period_end": now.date().isoformat(),
            "performance_pct": None, "portfolio_value": None,
            "known_position_value": observation["observed_target_holdings_usd"],
            "cash_balance_known": False,
            "data_status": observation["status"],
            "positions": observation["positions"],
            "biggest_winners": [], "biggest_losers": [],
            "sector_weights": None, "active_core_strategy": core_ig_qs.STRATEGY_ID,
            "alerts": alerts,
            "potential_actions": list(dict.fromkeys(str(row["action"]) for row in alerts)),
            "manual_claude_review_required": True, "llm_api_calls": 0,
        }
    snapshots = conn.execute(
        """SELECT * FROM portfolio_snapshots WHERE date>=?
           ORDER BY date ASC""", (since,)
    ).fetchall()
    latest = snapshots[-1] if snapshots else db.latest_portfolio_snapshot(conn)
    earliest = snapshots[0] if snapshots else latest
    positions = _json(latest["positions"], []) if latest else []
    winners = sorted(
        [p for p in positions if p.get("unrealized_pnl_pct") is not None],
        key=lambda item: float(item["unrealized_pnl_pct"]), reverse=True,
    )
    alerts = conn.execute(
        """SELECT category, ticker, sector, severity, title, action, created_at
           FROM portfolio_alerts WHERE created_at>=?
           ORDER BY id DESC""",
        (f"{since}T00:00:00",),
    ).fetchall()
    performance = None
    if latest and earliest:
        performance = _pct_change(
            float(latest["portfolio_value"]), float(earliest["portfolio_value"])
        )
    bundle = {
        "period_start": since,
        "period_end": now.date().isoformat(),
        "performance_pct": performance,
        "portfolio_value": float(latest["portfolio_value"]) if latest else None,
        "biggest_winners": winners[:3],
        "biggest_losers": list(reversed(winners[-3:])),
        "sector_weights": _json(latest["sector_weights"], []) if latest else [],
        "alerts": [dict(row) for row in alerts],
        "potential_actions": list(dict.fromkeys(str(row["action"]) for row in alerts)),
        "manual_claude_review_required": True,
        "llm_api_calls": 0,
    }
    return bundle


def run_weekly_review(cfg, conn, *, now: datetime | None = None) -> dict[str, Any]:
    db.init_db(conn)
    bundle = build_weekly_review_bundle(conn, cfg=cfg, now=now)
    from services import core_ig_qs
    if core_ig_qs.enabled(cfg):
        bundle["sector_weights_model"] = "UNAVAILABLE_CASH_UNKNOWN"
    bundle_id = db.save_portfolio_review_bundle(
        conn, period_start=bundle["period_start"], period_end=bundle["period_end"],
        payload_json=json.dumps(bundle, ensure_ascii=False, default=str),
    )
    return {"status": "ok", "bundle_id": bundle_id, "bundle": bundle,
            "llm_api_calls": 0, "automatic_trades": 0}


def render_health(conn, cfg=None) -> str:
    from services import core_ig_qs
    if cfg is not None and core_ig_qs.enabled(cfg):
        observation = core_ig_qs.observed_summary(conn, core_ig_qs.validate(cfg))
        latest = max((str(row.get("observed_at") or "")
                      for row in observation["positions"]), default="unknown")
        return "\n".join([
            "CORE PORTFOLIO HEALTH | IG-QS v1.4",
            f"Known screenshot position subtotal: ${observation['observed_target_holdings_usd']:,.2f}",
            f"Observed positions: {len(observation['positions'])} · latest source timestamp: {latest}",
            "Broker cash: UNKNOWN · current total NAV/performance: unavailable",
            "Legacy CORE holdings are excluded from the active view; history is retained.",
            "Automatic trades: 0 · manual confirmation required",
        ])
    snapshot = db.latest_portfolio_snapshot(conn)
    if snapshot is None:
        return "Portfolio health is not available yet. Run portfolio-guardian."
    alerts = db.recent_portfolio_alerts(conn, limit=10)
    active = [row for row in alerts if row["status"] == "OPEN"]
    lines = [
        "💼 PORTFOLIO HEALTH",
        "",
        f"Snapshot: {snapshot['date']}",
        f"Portfolio: ${float(snapshot['portfolio_value']):,.2f}",
        f"Cash: ${float(snapshot['cash']):,.2f}",
        f"Daily: {snapshot['daily_change']:+.2f}%"
        if snapshot["daily_change"] is not None else "Daily: n/a",
        f"Monthly: {snapshot['monthly_change']:+.2f}%"
        if snapshot["monthly_change"] is not None else "Monthly: n/a",
        f"Drawdown: {snapshot['drawdown']:+.2f}%"
        if snapshot["drawdown"] is not None else "Drawdown: n/a",
        f"Open review alerts: {len(active)}",
        "Automatic trades: 0",
    ]
    return "\n".join(lines)


def render_thesis(conn, ticker: str) -> str:
    ticker = ticker.upper()
    row = db.get_investment_thesis(conn, ticker)
    status = thesis_status(conn, ticker)
    if row is None:
        return f"{ticker}: no structured investment thesis."
    return (
        f"🧠 THESIS — {ticker}\n\n"
        f"Status: {status['status']}\n"
        f"Thesis: {row['investment_thesis']}\n"
        f"Bull case: {', '.join(_json(row['bull_case_json'], [])) or 'not set'}\n"
        "Invalidation: "
        f"{', '.join(_json(row['invalidation_conditions_json'], [])) or 'not set'}\n"
        f"Monitoring: {', '.join(_json(row['monitoring_keywords_json'], [])) or 'not set'}"
    )
