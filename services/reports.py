"""Weekly / monthly reports (ТЗ §20).

Pure aggregation over tables Phase 0-2 already fill (daily_reports, alerts,
price_snapshots) — NO new data sources, no network. The report reads the last
computed daily digest instead of recomputing.

Weekly (Fri): performance, best/worst holdings, top-5 next buys, speculative
radar, what to avoid.
Monthly: sector target vs actual, ai_capex_cluster vs guardrail (§4/§8), alerts
win-rate for the month by mode (§16), portfolio vs benchmark (VOO/ACWI).

The scalar helpers (win_rate, best_worst, return_pct, benchmark_return) are pure
and unit-tested; the assemblers just read the DB.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import date, datetime, timedelta
from typing import Any

from services import db


# --- pure helpers -----------------------------------------------------------
def win_rate(outcomes: list[str]) -> dict[str, Any]:
    c = Counter(outcomes)
    wins, losses = c.get("result_win", 0), c.get("result_loss", 0)
    decided = wins + losses
    return {
        "total": len(outcomes), "wins": wins, "losses": losses,
        "win_rate_pct": round(wins / decided * 100.0, 1) if decided else None,
        "followed": c.get("followed", 0), "ignored": c.get("ignored", 0),
        "pending": c.get("pending", 0),
    }


def best_worst(positions: list[dict], n: int = 3) -> tuple[list[dict], list[dict]]:
    priced = [p for p in positions if p.get("unrealized_pnl_pct") is not None]
    ranked = sorted(priced, key=lambda p: p["unrealized_pnl_pct"], reverse=True)
    return ranked[:n], list(reversed(ranked[-n:])) if len(ranked) >= 1 else []


def return_pct(first: float | None, last: float | None) -> float | None:
    if not first or last is None:
        return None
    return round((last - first) / first * 100.0, 2)


def benchmark_return(conn, ticker: str, since_iso: str) -> float | None:
    snaps = db.price_snapshots_for(conn, ticker, since_iso)
    if len(snaps) < 2:
        return None
    return return_pct(snaps[0]["price"], snaps[-1]["price"])


def contribution_adjusted_return_pct(
    book_first: float | None, book_last: float | None, net_contributions: float
) -> float | None:
    """Simple return with cash flows backed out — isolates market-driven
    change from new money added/withdrawn during the window (core DCA buys,
    core sells, cash_gold_reserve deposits/withdrawals). Raw book-value delta
    conflates the two: every DCA contribution inflates it and makes it look
    like "performance" when it's really just new money. NOT a full time-
    weighted (Modified Dietz) return — flows aren't weighted by when in the
    period they landed — but honest about what it is, unlike the raw delta."""
    if not book_first or book_first <= 0:
        return None
    return round((book_last - book_first - net_contributions) / book_first * 100.0, 2)


# --- DB assembly ------------------------------------------------------------
def _parsed_reports(conn, limit: int = 60) -> list[tuple[date, dict]]:
    out: list[tuple[date, dict]] = []
    for r in db.daily_reports_recent(conn, limit):
        try:
            out.append((date.fromisoformat(r["report_date"]), json.loads(r["payload_json"])))
        except Exception:
            continue
    out.sort(key=lambda x: x[0])
    return out


def _anchor(parsed: list[tuple[date, dict]], now: datetime | None) -> date:
    if parsed:
        return parsed[-1][0]
    return (now or datetime.now()).date()


def _has_usable_portfolio_value(report: dict) -> bool:
    """A zero-valued snapshot with open positions means pricing failed, not $0.

    Daily jobs can still save their news/candidate output on a market holiday or
    provider outage. Those reports must not turn a real portfolio into a
    fictitious -100% performance result.
    """
    portfolio = report.get("portfolio") or {}
    try:
        return float(portfolio.get("long_term_book_value")) > 0
    except (TypeError, ValueError):
        return False


def _latest_usable_portfolio_report(
    parsed: list[tuple[date, dict]],
) -> tuple[date, dict]:
    for report_date, report in reversed(parsed):
        if _has_usable_portfolio_value(report):
            return report_date, report
    return parsed[-1]


def weekly_report(conn, cfg, now: datetime | None = None) -> dict[str, Any]:
    parsed = _parsed_reports(conn)
    if not parsed:
        return {"kind": "weekly", "empty": True}
    anchor, latest = parsed[-1]
    portfolio_as_of, portfolio_report = _latest_usable_portfolio_report(parsed)
    p = portfolio_report.get("portfolio", {})
    best, worst = best_worst(p.get("positions", []))
    window_days = int(cfg.reports_cfg.get("weekly_window_days", 7))
    cutoff = (anchor - timedelta(days=window_days)).isoformat()
    delivered = db.delivered_trade_signal_feedback_since(conn, cutoff)
    active_pending = sum(
        1 for signal in delivered
        if signal["outcome"] is None and signal["status"] == "pending"
    )
    expired_ungraded = sum(
        1 for signal in delivered
        if signal["outcome"] is None and signal["status"] == "expired"
    )
    return {
        "kind": "weekly", "empty": False, "date": anchor.isoformat(),
        "portfolio_as_of": portfolio_as_of.isoformat(),
        "book_value": p.get("long_term_book_value"),
        "pnl": p.get("total_pnl_core"), "pnl_pct": p.get("total_pnl_pct_core"),
        "best": best, "worst": worst,
        "next_buys": (latest.get("buy_candidates") or [])[:5],
        "speculative": latest.get("speculative", {}),
        "avoid_do_not_buy": latest.get("do_not_buy") or [],
        "avoid_overheated": latest.get("overheated") or [],
        "pending_trade_signals": active_pending,
        "expired_ungraded_trade_signals": expired_ungraded,
    }


def monthly_report(conn, cfg, now: datetime | None = None) -> dict[str, Any]:
    parsed = _parsed_reports(conn)
    if not parsed:
        return {"kind": "monthly", "empty": True}
    anchor, latest = parsed[-1]
    window_days = int(cfg.reports_cfg.get("monthly_window_days", 30))
    cutoff = (anchor - timedelta(days=window_days)).isoformat()

    window = [(d, r) for d, r in parsed if d >= (anchor - timedelta(days=window_days))]
    priced_window = [(d, r) for d, r in window if _has_usable_portfolio_value(r)]
    portfolio_window = priced_window or window
    book_first = (portfolio_window[0][1].get("portfolio", {}).get("long_term_book_value")
                  if portfolio_window else None)
    book_last = (portfolio_window[-1][1].get("portfolio", {}).get("long_term_book_value")
                 if portfolio_window else None)
    book_delta_pct = return_pct(book_first, book_last)

    # NOTE on the cash model (see db.record_buy docstring): a buy recorded
    # with source="cash" already withdraws from cash_ledger at write time, so
    # long_term_* totals (the stock side) and cash_net_since (the reserve
    # side) don't double-count the same dollars here — a $500 cash-funded buy
    # contributes +$500 (buy) and -$500 (withdrawal) = net $0 of NEW money,
    # correctly distinct from a $500 broker-funded buy, which contributes the
    # full +$500 (money that entered the system from outside both pools).
    contribution_since = (
        (portfolio_window[0][0] + timedelta(days=1)).isoformat()
        if portfolio_window else cutoff
    )
    net_contributions = (db.long_term_buy_total_since(conn, contribution_since)
                         - db.long_term_sell_total_since(conn, contribution_since)
                         + db.cash_net_since(conn, contribution_since))
    contribution_adjusted_pct = contribution_adjusted_return_pct(book_first, book_last, net_contributions)

    delivered = db.delivered_trade_signal_feedback_since(conn, cutoff)
    by_mode: dict[str, list[str]] = {}
    for signal in delivered:
        mode = str(signal["mode"] or "?").upper()
        by_mode.setdefault(mode, []).append(signal["outcome"] or "pending")
    win_rate_overall = win_rate([signal["outcome"] or "pending" for signal in delivered])
    win_rate_by_mode = {m: win_rate(o) for m, o in by_mode.items()}

    benchmarks = {t: benchmark_return(conn, t, cutoff)
                  for t in cfg.reports_cfg.get("benchmark", ["VOO"])}

    portfolio_as_of, portfolio_report = _latest_usable_portfolio_report(parsed)
    guardrail = portfolio_report.get("correlation_guardrail", {})
    return {
        "kind": "monthly", "empty": False, "date": anchor.isoformat(),
        "portfolio_as_of": portfolio_as_of.isoformat(),
        "window_days": window_days,
        "sector_weights": portfolio_report.get("sector_weights", []),
        "correlation_guardrail": guardrail,
        # NOTE: book_delta_pct is the raw long_term_book_value change — it
        # includes DCA contributions and is NOT market performance.
        # contribution_adjusted_return_pct backs contributions out but is
        # STILL NOT a true market return — it's a simple approximation, not
        # time-weighted/Modified Dietz (a flow isn't weighted by when in the
        # window it landed). Use it as a rough signal, not a precise one.
        "book_delta_pct": book_delta_pct,
        "contribution_since": contribution_since,
        "net_contributions": round(net_contributions, 2),
        "contribution_adjusted_return_pct": contribution_adjusted_pct,
        "benchmarks": benchmarks,
        "vs_benchmark": {t: (None if contribution_adjusted_pct is None or b is None
                             else round(contribution_adjusted_pct - b, 2))
                         for t, b in benchmarks.items()},
        "delivered_signal_count": len(delivered),
        "win_rate_overall": win_rate_overall,
        "win_rate_by_mode": win_rate_by_mode,
    }


# --- rendering --------------------------------------------------------------
def render_weekly(r: dict[str, Any]) -> str:
    if r.get("empty"):
        return "📅 Weekly report — no daily data yet. Run `analyze` first."
    lines = [f"📅 Weekly report — {r['date']}", "",
             f"Book ${_n(r['book_value'])}  PnL ${_n(r['pnl'])} ({_p(r['pnl_pct'])})"]
    if r.get("portfolio_as_of") and r["portfolio_as_of"] != r["date"]:
        lines.append(f"Pricing as of {r['portfolio_as_of']} (latest daily quote refresh unavailable).")
    if r["best"]:
        lines += ["", "🏆 Best:"]
        for b in r["best"]:
            lines.append(f"   • {b['ticker']} {b['unrealized_pnl_pct']:+.1f}%")
    if r["worst"]:
        lines += ["", "🩸 Worst:"]
        for w in r["worst"]:
            lines.append(f"   • {w['ticker']} {w['unrealized_pnl_pct']:+.1f}%")
    lines += ["", "🎯 Top next buys:"]
    for c in r["next_buys"]:
        lines.append(f"   • {c['ticker']} [{c['sector']}] score {c['score']:.0f}")
    sl = r.get("speculative", {}).get("sleeve", {})
    if sl:
        lines += ["", f"🎲 Spec radar: {sl.get('open_trades', 0)}/"
                      f"{sl.get('max_open_spec_trades', 5)} trades, "
                      f"{sl.get('weight_pct_of_book', 0):.1f}% of book"
                      + ("  ⚠️ over cap" if sl.get("exceeded") else "")]
    avoid = r.get("avoid_do_not_buy", []) + r.get("avoid_overheated", [])
    if avoid:
        lines += ["", "⛔ Avoid: " + ", ".join(a["ticker"] for a in avoid[:8])]
    if r.get("pending_trade_signals"):
        lines += ["", f"📋 {r['pending_trade_signals']} active delivered signal(s) awaiting a decision — "
                      "use /signal_outcome ID followed|ignored|result_win|result_loss."]
    if r.get("expired_ungraded_trade_signals"):
        lines += [f"⌛ {r['expired_ungraded_trade_signals']} expired delivered signal(s) have no "
                      "manual outcome yet; they are excluded from win-rate."]
    return "\n".join(lines)


def render_monthly(r: dict[str, Any]) -> str:
    if r.get("empty"):
        return "🗓️ Monthly report — no daily data yet. Run `analyze` first."
    lines = [f"🗓️ Monthly review — {r['date']} (last {r['window_days']}d)", ""]
    if r.get("portfolio_as_of") and r["portfolio_as_of"] != r["date"]:
        lines.append(f"Pricing as of {r['portfolio_as_of']} (latest daily quote refresh unavailable).")
    g = r["correlation_guardrail"]
    if g:
        flag = "⚠️ OVER" if g.get("exceeded") else "ok"
        lines.append(f"🔗 AI-capex cluster: {g.get('combined_weight', 0):.1f}% / "
                     f"{g.get('max_combined', 58):.0f}% {flag}")
    cr = r["contribution_adjusted_return_pct"]
    lines += ["", f"📈 Return estimate, contributions backed out: {_p(cr)}",
             "   (simple approximation, NOT time-weighted/Modified Dietz — "
             "flows aren't weighted by when in the window they landed)"]
    if r.get("net_contributions"):
        lines.append(f"   raw book change {_p(r['book_delta_pct'])}; "
                     f"${r['net_contributions']:,.2f} net contributions backed out")
    for t, b in r["benchmarks"].items():
        vs = r["vs_benchmark"].get(t)
        lines.append(f"   vs {t}: {_p(b)}" + (f"  (Δ {_p(vs)})" if vs is not None else ""))
    wr = r["win_rate_overall"]
    lines += ["", f"🎯 Delivered-signal win-rate ({r['delivered_signal_count']} sent): "
                  + (f"{wr['win_rate_pct']}% ({wr['wins']}W/{wr['losses']}L)"
                     if wr["win_rate_pct"] is not None else "no decided outcomes yet")]
    for m, w in r["win_rate_by_mode"].items():
        if w["win_rate_pct"] is not None:
            lines.append(f"   • {m}: {w['win_rate_pct']}% ({w['wins']}W/{w['losses']}L)")
    lines += ["", "📊 Sector target vs actual:"]
    for sw in sorted(r["sector_weights"], key=lambda s: s.get("delta", 0)):
        if sw.get("target_pct", 0) == 0 and sw.get("actual_pct", 0) == 0:
            continue
        lines.append(f"   • {sw['sector']}: {sw['actual_pct']:.1f}% vs "
                     f"{sw['target_pct']:.1f}% (Δ {sw['delta']:+.1f}, {sw['status']})")
    return "\n".join(lines)


def _n(v):
    return "—" if v is None else f"{v:,.0f}"


def _p(v):
    return "—" if v is None else f"{v:+.1f}%"
