"""Persistent, manual-only risk plans for every speculative holding.

The rule is intentionally deterministic: agents may describe a position, but
they cannot remove, widen, or silence a stop.  This module never submits an
order; it writes an audit trail and can send a Telegram *manual review* alert.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from services import db, mexc_stock_futures, speculative, tokenized_assets


def _number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def profile_for(cfg, ticker: str, sector: str | None, beta: float | None = None,
                *, style: str | None = None) -> dict[str, float | int]:
    overrides = tokenized_assets.risk_overrides(cfg, ticker)
    is_volatile = speculative.is_volatile(beta, sector, cfg.speculative_cfg)
    configured_stop = _number(
        cfg.speculative_cfg.get("stop_loss", {}).get("volatile" if is_volatile else "normal"), -10.0
    )
    tp_cfg = cfg.speculative_cfg.get("take_profit", {})
    construction = cfg.speculative_cfg.get("trade_construction", {})
    # A trade opened manually without a matching recent signal still needs a
    # bounded tactical plan. Tokenized-asset overrides remain authoritative.
    stop_default = -min(abs(configured_stop), _number(construction.get("fallback_stop_pct"), 7.0))
    tp1_default = min(_number(tp_cfg.get("tp1"), 20.0),
                      _number(construction.get("fallback_tp1_pct"), 10.0))
    tp2_default = min(_number(tp_cfg.get("tp2"), 40.0),
                      _number(construction.get("fallback_tp2_pct"), 16.0))
    monitor = cfg.speculative_risk_monitor_cfg
    style_days = cfg.speculative_cfg.get("max_holding_days_by_style", {}) or {}
    max_holding_days = _number(
        style_days.get(str(style or "").upper()),
        _number(cfg.speculative_cfg.get("max_holding_days"), 7),
    )
    return {
        "stop_loss_pct": _number(overrides.get("stop_loss_pct"), stop_default),
        "tp1_pct": _number(overrides.get("tp1_pct"), tp1_default),
        "tp2_pct": _number(overrides.get("tp2_pct"), tp2_default),
        "trailing_stop_pct": _number(overrides.get("trailing_stop_pct"),
                                      _number(monitor.get("trailing_stop_pct"), -5.0)),
        "max_holding_hours": int(_number(
            overrides.get("max_holding_hours"), max_holding_days * 24
        )),
    }


def levels(entry_price: float, profile: dict[str, float | int]) -> dict[str, float]:
    if entry_price <= 0:
        raise ValueError("entry_price must be > 0")
    stop_pct = float(profile["stop_loss_pct"])
    if stop_pct >= 0:
        raise ValueError("speculative stop_loss_pct must be negative")
    tp1_pct, tp2_pct = float(profile["tp1_pct"]), float(profile["tp2_pct"])
    if tp1_pct <= 0 or tp2_pct <= tp1_pct:
        raise ValueError("take-profit levels must be positive and TP2 must exceed TP1")
    return {
        "initial_stop_price": round(entry_price * (1 + stop_pct / 100.0), 8),
        "tp1_price": round(entry_price * (1 + tp1_pct / 100.0), 8),
        "tp2_price": round(entry_price * (1 + tp2_pct / 100.0), 8),
    }


def exit_plan_summary(profile: dict[str, float | int], plan_levels: dict[str, float]) -> str:
    """Exit Management (v2.0): pure formatting of the Runner mechanic
    evaluate_plan() already enforces (TP1_HIT activates a trailing stop and
    lets the position ride toward TP2 rather than closing it) — surfaced at
    signal time instead of only discoverable later via a monitor alert."""
    trail_pct = abs(float(profile["trailing_stop_pct"]))
    hold_days = float(profile["max_holding_hours"]) / 24.0
    return (
        f"Exit plan: TP1 {plan_levels['tp1_price']:g} (+{float(profile['tp1_pct']):.0f}%) "
        f"-> trail stop {trail_pct:.0f}% -> TP2 {plan_levels['tp2_price']:g} "
        f"(+{float(profile['tp2_pct']):.0f}%) -> Runner beyond TP2, trailing stop {trail_pct:.0f}% "
        f"continues; time-stop {hold_days:.0f}d"
    )


def risk_officer_review(open_specs: list[Any], candidate_sector: str | None,
                        proposed_value: float, cfg,
                        market_regime: str | None = None,
                        intraday_conflict: bool = False) -> dict[str, Any]:
    """Risk Officer (v3.0) — does not find trades, only restricts them.
    Checks correlation/sector concentration within the OPEN speculative
    sleeve specifically: services/risk_manager.py's correlation_guardrail
    is CORE-book-only, and speculative.check_add() already covers
    max_open_spec_trades/budget caps (not duplicated here). Earnings-
    calendar risk is a separate, pre-existing hard gate upstream of
    _make_speculative_signal (calendar_block_reason) — also not
    duplicated. Market regime (Bear/High-vol = elevated risk) IS checked
    here, using the same regime string threaded through as Total Score's
    market-compatibility axis — one source of truth, not a second lookup.

    Advisory only, matching speculative.check_add()'s own convention
    ("never hard-blocks"): worst case is a large size cut plus a flagged
    reason, never an outright drop — final call always stays with the
    user. Multiple triggered factors stack toward the severe cut, not
    just correlation alone. `intraday_conflict` (Batch 17) is one more
    such factor — set when the majority of AVAILABLE 1h/4h/15m/5m bars
    move against the daily trend (services/trade_signals.py::
    _market_data_layer), i.e. recent order flow disagrees with the
    bigger picture the rest of this signal was built on. Returns
    {"verdict": "approve"|"reduce", "size_multiplier", "reason",
    "correlated_tickers"}."""
    cfg_section = cfg.strategy.get("risk_officer", {}) if cfg is not None else {}
    max_same_sector_positions = int(cfg_section.get("max_same_sector_open_positions", 2))
    max_same_sector_pct = float(cfg_section.get("max_same_sector_pct", 50.0))
    reduce_multiplier = float(cfg_section.get("reduce_size_multiplier", 0.5))
    severe_multiplier = float(cfg_section.get("severe_reduce_size_multiplier", 0.25))
    unfavorable_regimes = set(cfg_section.get("unfavorable_regimes", ["Bear", "High-vol"]))

    same_sector = [p for p in open_specs if candidate_sector and p.sector == candidate_sector]
    correlated_tickers = sorted({p.ticker.upper() for p in same_sector})
    over_count = bool(candidate_sector) and len(same_sector) >= max_same_sector_positions
    # Concentration is about accumulation across positions — with no
    # existing same-sector position, ANY first trade is trivially "100% of
    # the sector" and would always trigger this; single-trade sizing is
    # already governed by speculative.check_add()'s max_single_trade_*, not
    # this check. Only evaluate the pct cap once there's something to be
    # concentrated WITH.
    same_sector_pct = 0.0
    if candidate_sector and same_sector:
        same_sector_value = sum(float(p.market_value or 0.0) for p in same_sector)
        spec_value = sum(float(p.market_value or 0.0) for p in open_specs)
        projected_total = spec_value + proposed_value
        same_sector_pct = (
            (same_sector_value + proposed_value) / projected_total * 100.0
            if projected_total > 0 else 0.0
        )
    over_pct = bool(same_sector) and same_sector_pct > max_same_sector_pct
    regime_unfavorable = market_regime in unfavorable_regimes

    if not over_count and not over_pct and not regime_unfavorable and not intraday_conflict:
        return {"verdict": "approve", "size_multiplier": 1.0, "reason": None,
               "correlated_tickers": correlated_tickers}

    reasons = []
    if over_count:
        reasons.append(f"already {len(same_sector)} open in {candidate_sector} "
                       f"({', '.join(correlated_tickers)})")
    if over_pct:
        reasons.append(f"{candidate_sector} would be {same_sector_pct:.0f}% of the "
                       f"speculative sleeve (limit {max_same_sector_pct:.0f}%)")
    if regime_unfavorable:
        reasons.append(f"market regime is {market_regime} (elevated risk)")
    if intraday_conflict:
        reasons.append("recent intraday price action conflicts with the daily trend")
    triggered = sum([over_count, over_pct, regime_unfavorable, intraday_conflict])
    multiplier = severe_multiplier if triggered >= 2 else reduce_multiplier
    return {"verdict": "reduce", "size_multiplier": multiplier, "reason": "; ".join(reasons),
           "correlated_tickers": correlated_tickers}


def _opened_at(conn, ticker: str) -> str:
    row = conn.execute(
        """SELECT MIN(executed_at) AS opened_at FROM transactions
           WHERE ticker=? AND mode='speculative' AND action='buy'""", (ticker.upper(),)
    ).fetchone()
    return str(row["opened_at"] or datetime.now().isoformat(timespec="seconds"))


def _recent_triggered_style(conn, ticker: str) -> str | None:
    row = conn.execute(
        """SELECT conditions_json FROM armed_watch
           WHERE ticker=? AND mode='speculative' AND status='TRIGGERED'
           ORDER BY COALESCE(triggered_at, created_at) DESC, id DESC LIMIT 1""",
        (ticker.upper(),),
    ).fetchone()
    if row is None:
        return None
    try:
        conditions = json.loads(row["conditions_json"] or "{}")
        style = str((conditions.get("validation") or {}).get("spec_style") or "").upper()
        return style or None
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


def _recent_signal_levels(cfg, conn, ticker: str, entry_price: float) -> dict[str, float] | None:
    """Reuse a fresh, validated signal plan when the user records that trade.

    `/bought` used to rebuild every speculative position from the legacy
    percentage defaults, silently replacing a structure-first Telegram plan
    with a broader generic one. Only a recent plan whose stop/targets still
    make sense for the recorded fill is eligible; otherwise the existing
    deterministic fallback remains in force.
    """
    row = db.latest_trade_signal_for_ticker(conn, ticker, mode="speculative")
    if row is None:
        return None
    try:
        created_at = datetime.fromisoformat(str(row["created_at"]))
        max_age = float(cfg.speculative_cfg.get("trade_construction", {}).get(
            "risk_plan_signal_max_age_hours", 48))
        if datetime.now() - created_at > timedelta(hours=max_age):
            return None
        payload = json.loads(row["source_payload_json"] or "{}")
        details = payload.get("ai_review") or {}
        construction = details.get("trade_construction") or {}
        if not construction.get("direct_entry_valid", False):
            return None
        signal_entry = float(payload.get("entry_price") or row["entry_price"] or 0.0)
        if signal_entry <= 0 or abs(entry_price - signal_entry) / signal_entry > 0.12:
            return None
        stop = float(construction["stop_price"])
        tp1 = float(construction["tp1_price"])
        tp2 = float(construction["tp2_price"])
        if not (0 < stop < entry_price < tp1 < tp2):
            return None
        return {"initial_stop_price": stop, "tp1_price": tp1, "tp2_price": tp2}
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def sync_after_buy(cfg, conn, ticker: str) -> dict[str, Any] | None:
    """Create/recalculate the mandatory plan after a user records a spec buy."""
    holding = db.get_holding(conn, ticker)
    if holding is None or holding["mode"] != "speculative" or float(holding["quantity"] or 0) <= 0:
        return None
    profile = profile_for(
        cfg, ticker, holding["sector"], style=_recent_triggered_style(conn, ticker)
    )
    entry_price = float(holding["avg_price"])
    plan_levels = _recent_signal_levels(cfg, conn, ticker, entry_price) or levels(entry_price, profile)
    existing = db.get_speculative_risk_plan(conn, ticker)
    opened_at = existing["opened_at"] if existing and existing["opened_at"] else _opened_at(conn, ticker)
    max_hold_until = (datetime.fromisoformat(opened_at) + timedelta(hours=int(profile["max_holding_hours"]))).isoformat(timespec="seconds")
    asset_type = (
        "tokenized_commodity" if tokenized_assets.is_configured_asset(cfg, ticker)
        else "mexc_stock_future" if mexc_stock_futures.is_mexc_stock_future(ticker)
        else "market_reference" if cfg.speculative_market_instrument(ticker)
        else "security"
    )
    payload = {
        "ticker": ticker.upper(), "asset_type": asset_type,
        "entry_price": entry_price, "initial_stop_price": plan_levels["initial_stop_price"],
        "active_stop_price": plan_levels["initial_stop_price"], "tp1_price": plan_levels["tp1_price"],
        "tp2_price": plan_levels["tp2_price"], "trailing_stop_pct": float(profile["trailing_stop_pct"]),
        "max_holding_until": max_hold_until, "opened_at": opened_at, "highest_price": entry_price,
    }
    db.upsert_speculative_risk_plan(conn, payload, reset_progress=existing is None)
    return db.get_speculative_risk_plan(conn, ticker)


def ensure_open_plans(cfg, conn) -> int:
    created = 0
    for holding in db.get_holdings(conn, mode="speculative", include_zero=False):
        if db.get_speculative_risk_plan(conn, holding["ticker"]) is None:
            if sync_after_buy(cfg, conn, holding["ticker"]) is not None:
                created += 1
    return created


def _value(quote: Any, field: str):
    return quote.get(field) if isinstance(quote, dict) else getattr(quote, field, None)


def _fresh_quote(cfg, ticker: str, quote: Any, *, now: datetime | None = None) -> tuple[float | None, str | None]:
    price = _value(quote, "price")
    if price is None or float(price) <= 0:
        return None, "no current price"
    if tokenized_assets.is_configured_asset(cfg, ticker):
        max_age = _number((tokenized_assets.asset_config(cfg, ticker) or {}).get("market_data", {}).get(
            "max_price_age_minutes", 5), 5.0)
        age = _value(quote, "data_age_minutes")
        if not bool(_value(quote, "is_realtime")) or age is None or float(age) > max_age:
            return None, "tokenized price is stale"
        return float(price), None
    if mexc_stock_futures.is_mexc_stock_future(ticker):
        if (bool(cfg.speculative_risk_monitor_cfg.get("require_realtime_equities", True))
                and not bool(_value(quote, "is_realtime"))):
            return None, "no fresh realtime external underlying quote"
        return float(price), None
    instrument = cfg.speculative_market_instrument(ticker)
    if instrument:
        # A futures/reference quote cannot be obtained from the equities feed.
        # It is still good enough for a *manual* stop-review alert when the
        # separately fetched intraday bar is recent.  No order is ever sent.
        raw_as_of = _value(quote, "as_of") or _value(quote, "market_as_of")
        try:
            observed_at = datetime.fromisoformat(str(raw_as_of).replace("Z", "+00:00"))
            reference_now = now or datetime.now(observed_at.tzinfo)
            if observed_at.tzinfo is not None and reference_now.tzinfo is None:
                reference_now = datetime.now(observed_at.tzinfo)
            age_minutes = abs((reference_now - observed_at).total_seconds()) / 60.0
            max_age = _number(instrument.get("monitor_max_quote_age_minutes", 30), 30.0)
        except (TypeError, ValueError):
            return None, "no fresh intraday market-reference quote"
        if age_minutes > max_age:
            return None, "market-reference quote is stale"
        return float(price), None
    if bool(cfg.speculative_risk_monitor_cfg.get("require_realtime_equities", True)) and not bool(_value(quote, "is_realtime")):
        return None, "no fresh realtime equity quote"
    return float(price), None


def evaluate_plan(cfg, plan: dict[str, Any], quote: Any, *, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now()
    ticker = str(plan["ticker"]).upper()
    price, stale_reason = _fresh_quote(cfg, ticker, quote, now=now)
    if price is None:
        return {"ticker": ticker, "event_type": None, "price": None, "reason": stale_reason}
    highest = max(float(plan["highest_price"] or plan["entry_price"]), price)
    active_stop = float(plan["active_stop_price"] or plan["initial_stop_price"])
    tp1_reached = bool(plan["tp1_reached"])
    update = {"highest_price": highest}
    event_type = None
    initial_risk = float(plan["entry_price"]) - float(plan["initial_stop_price"])
    favorable_r = (
        (price - float(plan["entry_price"])) / initial_risk
        if initial_risk > 0 else 0.0
    )
    if price <= active_stop:
        event_type = "STOP_HIT"
    elif now >= datetime.fromisoformat(plan["max_holding_until"]):
        event_type = "TIME_STOP"
    elif price >= float(plan["tp2_price"]):
        event_type = "TP2_HIT"
    elif price >= float(plan["tp1_price"]) and not tp1_reached:
        event_type = "TP1_HIT"
        trailing = highest * (1 + float(plan["trailing_stop_pct"]) / 100.0)
        update["tp1_reached"] = 1
        update["active_stop_price"] = max(active_stop, trailing, float(plan["entry_price"]))
    elif (not tp1_reached
          and favorable_r >= float(
              cfg.speculative_risk_monitor_cfg.get("breakeven_trigger_r", 0.8)
          )
          and active_stop < float(plan["entry_price"])):
        # Manual execution remains mandatory. Tightening the saved risk
        # contract to breakeven ensures a once-profitable trade cannot keep
        # advertising the original full-loss stop after a meaningful move.
        event_type = "PROTECT_PROFIT_REVIEW"
        update["active_stop_price"] = float(plan["entry_price"])
    elif tp1_reached:
        trailing = highest * (1 + float(plan["trailing_stop_pct"]) / 100.0)
        update["active_stop_price"] = max(active_stop, trailing)
    return {"ticker": ticker, "event_type": event_type, "price": price,
            "reason": None, "update": update,
            "r_multiple": round(favorable_r, 2),
            "active_stop_price": update.get("active_stop_price", active_stop)}


def _should_alert(cfg, plan: dict[str, Any], event_type: str, now: datetime) -> bool:
    if plan["last_alert_event"] != event_type:
        return True
    prior = plan["last_alert_at"]
    if not prior:
        return True
    try:
        elapsed = now - datetime.fromisoformat(prior)
    except ValueError:
        return True
    return elapsed >= timedelta(minutes=int(cfg.speculative_risk_monitor_cfg.get("alert_cooldown_minutes", 360)))


def run_monitor(cfg, conn, provider, *, send: bool = False, now: datetime | None = None) -> dict[str, Any]:
    """Evaluate saved plans and return manual-review alerts; never trades."""
    from services import mode_lifecycle
    if (mode_lifecycle.is_archived(cfg, "momentum")
            and mode_lifecycle.is_archived(cfg, "swing")):
        return mode_lifecycle.archived_result(
            "momentum", job_name="speculative_risk_monitor",
        )
    from services import intraday_data

    now = now or datetime.now()
    backfilled = ensure_open_plans(cfg, conn)
    plans = [dict(row) for row in db.open_speculative_risk_plans(conn)]
    if not plans:
        return {"status": "no_positions", "backfilled": backfilled, "alerts": [], "stale": []}
    tickers = [plan["ticker"] for plan in plans]
    mexc_tickers = [ticker for ticker in tickers if mexc_stock_futures.is_mexc_stock_future(ticker)]
    regular_tickers = [ticker for ticker in tickers if ticker not in mexc_tickers]
    mexc_underlyings: list[str] = []
    if mexc_tickers:
        # MEXC is consulted only to validate the execution contract. Prices
        # and stop decisions below come from the external underlying feed.
        mexc_stock_futures.refresh_universe(cfg, conn)
        mexc_underlyings = mexc_stock_futures.underlying_tickers_for(conn, mexc_tickers)
    quotes = provider.get_quotes(list(dict.fromkeys(regular_tickers + mexc_underlyings)), use_cache=True)
    market_references = [ticker for ticker in tickers if cfg.speculative_market_instrument(ticker)]
    equities = [ticker for ticker in regular_tickers + mexc_underlyings
                if not tokenized_assets.is_configured_asset(cfg, ticker)
                and ticker not in market_references]
    if equities:
        try:
            snapshots = intraday_data.fetch_snapshots(cfg, equities, now=now).get("snapshots", [])
            for item in snapshots:
                quotes[str(item["ticker"]).upper()] = item
            for item in mexc_stock_futures.contract_snapshots_from_underlyings(cfg, conn, snapshots):
                quotes[str(item["ticker"]).upper()] = item
        except Exception:
            pass
    if market_references:
        try:
            # Keep synthetic futures/reference symbols away from the equities
            # endpoint. Yahoo's 5-minute bars are used only for manual-review
            # stop alerts and are age-bounded in _fresh_quote above.
            snapshots = intraday_data.fetch_yfinance(cfg, market_references)
            for item in snapshots:
                quotes[str(item["ticker"]).upper()] = item
        except Exception:
            pass

    alerts, stale = [], []
    for plan in plans:
        outcome = evaluate_plan(cfg, plan, quotes.get(plan["ticker"]), now=now)
        if outcome.get("reason"):
            stale.append({"ticker": plan["ticker"], "reason": outcome["reason"]})
            continue
        db.update_speculative_risk_plan(conn, plan["ticker"], outcome.get("update") or {})
        event_type = outcome.get("event_type")
        if not event_type or not _should_alert(cfg, plan, event_type, now):
            continue
        message = render_alert(plan, outcome)
        sent = False
        if send and cfg.is_telegram_ready():
            from services.digest import send_to_telegram
            sent = bool(send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, message))
        db.add_speculative_risk_event(conn, plan["ticker"], event_type, outcome["price"], message, sent)
        db.update_speculative_risk_plan(conn, plan["ticker"], {
            "last_alert_event": event_type, "last_alert_at": now.isoformat(timespec="seconds")
        })
        alerts.append({"ticker": plan["ticker"], "event_type": event_type,
                       "price": outcome["price"], "sent": sent, "message": message})
    return {"status": "ok", "backfilled": backfilled, "alerts": alerts, "stale": stale}


def render_alert(plan: dict[str, Any], outcome: dict[str, Any]) -> str:
    action = {
        "STOP_HIT": "MANUAL EXIT REVIEW",
        "TIME_STOP": "MANUAL EXIT REVIEW",
        "TP1_HIT": "MANUAL PARTIAL-PROFIT REVIEW",
        "TP2_HIT": "MANUAL TAKE-PROFIT REVIEW",
        "PROTECT_PROFIT_REVIEW": "MOVE MANUAL STOP TO BREAKEVEN / REVIEW PARTIAL",
    }.get(outcome["event_type"], "MANUAL REVIEW")
    return (
        f"SPEC RISK ALERT — {outcome['event_type']}\n"
        f"Ticker: {plan['ticker']}\nAction: {action}\n"
        f"Current price: ${outcome['price']:.4f}\n"
        f"Open profit: {float(outcome.get('r_multiple') or 0.0):.2f}R\n"
        f"Active stop: ${outcome.get('active_stop_price', plan['active_stop_price']):.4f}\n"
        f"TP1 / TP2: ${plan['tp1_price']:.4f} / ${plan['tp2_price']:.4f}\n"
        "No order was placed. Manual confirmation required."
    )
