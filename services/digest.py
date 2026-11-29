"""Rule-based daily digest (ТЗ §7.1, §19, §23 MVP) — no news, no LLM.

Pulls holdings + prices, computes PnL and sector weights, runs the correlation
guardrail and position limits, scores underweight sectors for starter buys, and
flags overheated holdings. Produces:
  - a structured dict (persisted to daily_reports + reports/daily/<date>.json)
  - a plain-text Telegram brief (reports/daily/<date>.md)

The LLM layer (Sonnet 5) sits ON TOP of this in Phase 1 — only once the
rule-based version is stable (ТЗ §1).
"""
from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from typing import Any

import requests

from app.config import Config, REPORTS_DIR
from services import (core_ai_cycle, core_ig_qs, core_pacing, core_strategy, db, portfolio, risk_manager, scoring,
                      speculative, strategic_universe)
from services.prices import PriceProvider, Quote
from services.telegram_format import format_for_telegram

log = logging.getLogger("digest")


def _fmt_money(v: float | None) -> str:
    return "—" if v is None else f"${v:,.0f}"


def _fmt_pct(v: float | None) -> str:
    return "—" if v is None else f"{v:+.1f}%"


def collect_tickers(cfg: Config, holdings: list[dict]) -> list[str]:
    """Holdings plus the full configured CORE universe for a cheap price scan."""
    tickers = [str(h["ticker"]).upper() for h in holdings]
    if core_ig_qs.enabled(cfg):
        tickers.extend(core_ig_qs.validate(cfg))
    else:
        settings = cfg.strategy.get("strategic_universe", {})
        if settings.get("enabled", True) and settings.get("scan_all_watchlist_assets", True):
            tickers.extend(strategic_universe.tickers(cfg, "core"))
            tickers.extend(strategic_universe.monitoring_tickers(cfg))
        else:
            for sector in cfg.target_allocations:
                lead = cfg.sector_lead_ticker(sector)
                if lead:
                    tickers.append(lead)
    return list(dict.fromkeys(tickers))


def build_digest(cfg: Config, conn, provider: PriceProvider,
                 use_cache: bool = True, use_valuation: bool = False) -> dict[str, Any]:
    ig_qs_active = core_ig_qs.enabled(cfg)
    holdings = core_ig_qs.active_portfolio_holdings(cfg, conn)
    tickers = collect_tickers(cfg, holdings)
    quotes: dict[str, Quote] = provider.get_quotes(tickers, use_cache=use_cache)

    # persist snapshots (best-effort)
    for q in quotes.values():
        if q.ok:
            try:
                db.save_price_snapshot(conn, q.as_dict())
            except Exception:
                log.exception("snapshot save failed for %s", q.ticker)

    band = float(cfg.technical_thresholds.get("sector_band", 1.0))
    # IG-QS's screenshot ledger has no verified broker-cash balance. Do not
    # import cash from the retired v3 ledger into its current portfolio view.
    cash_balance = 0.0 if ig_qs_active else db.cash_balance(conn)
    state = portfolio.build_state(holdings, quotes,
                                  {} if ig_qs_active else cfg.target_allocations, band=band,
                                  cash_balance=cash_balance)
    strategy_migration = core_ai_cycle.persist_migration(cfg, conn)
    ai_cycle_overlay = core_ai_cycle.portfolio_overlay(cfg, state, conn)

    guardrail = risk_manager.correlation_guardrail(
        state.sector_weights, cfg.correlation_guardrail
    )
    violations = risk_manager.position_limit_violations(
        state, cfg.risk_rules, cfg.target_allocations, etf_tickers=cfg.etf_tickers()
    )
    spec_status = risk_manager.speculative_sleeve_status(state, cfg.strategy)
    macro_active = risk_manager.macro_kill_switch_active(conn, cfg.strategy)
    sell_trim = ([] if ig_qs_active else risk_manager.sell_trim_signals(
        state, cfg.sell_trim_rules, guardrail, quotes, cfg.technical_thresholds
    ))

    # §7.1 valuation overlay — real forward-P/E gate for the buy-candidate leads
    core_review_pool = [] if core_ig_qs.enabled(cfg) else _core_review_pool(cfg, state, quotes)
    gate_by_ticker = (_valuation_gates(cfg, state, quotes, core_review_pool)
                      if use_valuation else {})
    if core_ig_qs.enabled(cfg):
        buy_candidates, do_not_buy, pacing_candidates = [], [], []
    else:
        buy_candidates, do_not_buy = _score_buy_candidates(
            cfg, state, quotes, gate_by_ticker, core_review_pool
        )
        pacing_candidates, _ = _score_buy_candidates(
            cfg, state, quotes, gate_by_ticker, core_review_pool,
            include_below_report_threshold=True,
        )
    for candidate in [*buy_candidates, *pacing_candidates]:
        priority = core_ai_cycle.new_capital_priority(
            cfg, candidate.get("sector"), ai_cycle_overlay,
            actual_pct=float(candidate.get("actual_pct") or 0.0),
            target_pct=float(candidate.get("target_pct") or 0.0),
        )
        candidate["ai_cycle_overlay"] = ai_cycle_overlay
        candidate["ai_cycle_new_capital_priority"] = priority
    overheated = _overheated_holdings(cfg, state, quotes)

    # Phase-3 speculative radar (stop/TP signals + sleeve check)
    spec_positions = speculative.evaluate_positions(state, cfg.speculative_cfg, quotes)
    spec_sleeve = speculative.sleeve_summary(state, cfg.speculative_cfg)

    # Real DCA budget context (user-set, informational — not a hard limit)
    monthly_budget = float(cfg.budgeting_cfg.get("monthly_core_budget_usd", 0) or 0)
    month_start = date.today().replace(day=1).isoformat()
    spent_this_month = (None if core_ig_qs.enabled(cfg)
                        else db.core_buy_total_since(conn, month_start))
    budget_info = {
        "monthly_core_budget_usd": monthly_budget,
        "spent_this_month": round(spent_this_month, 2) if spent_this_month is not None else None,
        "remaining": (round(max(monthly_budget - spent_this_month, 0.0), 2)
                      if monthly_budget and spent_this_month is not None else None),
    }
    pacing_info: dict[str, Any] = {
        "enabled": core_pacing.active(cfg) and not core_ig_qs.enabled(cfg),
        "rollout_stage": core_pacing.rollout_stage(cfg),
        "sectors": [],
    }
    if pacing_info["enabled"]:
        pacing_info["sectors"] = core_pacing.get_cycle_tranches(
            cfg, conn, pacing_candidates,
            remaining_core_budget=float(budget_info.get("remaining") or 0.0),
            persist=True,
            current_sector_values={
                row.sector: row.market_value for row in state.sector_weights
            },
        )

    macro_watch_info = _macro_watch_summary(cfg, conn)

    from services import market_regime
    try:
        regime_info = market_regime.detect(cfg, provider)
    except Exception:
        log.exception("market_regime detection failed — advisory only, continuing")
        regime_info = {"status": "error", "regime": None, "vix_level": None,
                       "trend": None, "preferred_strategy": None,
                       "vix_price": None, "error": "unhandled exception"}

    from services import relative_strength
    try:
        relative_strength_info = relative_strength.compute(cfg, provider)
    except Exception:
        log.exception("relative_strength benchmark fetch failed — advisory only, continuing")
        relative_strength_info = {"status": "error",
                                  "benchmark_ticker": relative_strength.BENCHMARK_TICKER,
                                  "return_20d_pct": None, "error": "unhandled exception"}

    report = {
        "date": date.today().isoformat(),
        "mode": "CORE",
        "generated_by": "rule_based_mvp",
        "market_regime": regime_info,
        "relative_strength_benchmark": relative_strength_info,
        "portfolio": {
            "long_term_book_value": state.long_term_book_value,
            "cash_balance": None if ig_qs_active else round(cash_balance, 2),
            "cash_balance_known": not ig_qs_active,
            "value_basis": "KNOWN_ACTIVE_POSITIONS_CASH_UNKNOWN" if ig_qs_active else "LEGACY_PORTFOLIO_LEDGER",
            "speculative_value": state.speculative_value,
            "total_cost_core": state.total_cost_core,
            "total_pnl_core": state.total_pnl_core,
            "total_pnl_pct_core": state.total_pnl_pct_core,
            "positions": [
                {
                    "ticker": p.ticker, "sector": p.sector, "mode": p.mode,
                    "quantity": p.quantity, "avg_price": p.avg_price, "price": p.price,
                    "market_value": p.market_value,
                    "unrealized_pnl": p.unrealized_pnl,
                    "unrealized_pnl_pct": p.unrealized_pnl_pct,
                }
                for p in state.positions
            ],
            "unpriced": state.unpriced,
        },
        "sector_weights": None if ig_qs_active else [vars(sw) for sw in state.sector_weights],
        "core_strategy_migration": strategy_migration,
        "active_core_strategy": core_ig_qs.STRATEGY_ID if core_ig_qs.enabled(cfg) else "LEGACY_V3_3",
        "core_ig_qs_observation": (core_ig_qs.observed_summary(conn, core_ig_qs.validate(cfg))
                                    if core_ig_qs.enabled(cfg) else None),
        "legacy_core_targets_deprecated": core_ig_qs.enabled(cfg),
        "ai_cycle_overlay": ai_cycle_overlay,
        "correlation_guardrail": vars(guardrail),
        "limit_violations": [vars(v) for v in violations],
        "speculative_sleeve": spec_status,
        "macro_kill_switch_active": macro_active,
        "buy_candidates": buy_candidates,
        "core_pacing_candidates": pacing_candidates,
        "do_not_buy": do_not_buy,
        "overheated": overheated,
        "sell_trim": [s.as_dict() for s in sell_trim],
        "speculative": {"positions": spec_positions, "sleeve": spec_sleeve},
        "budget": budget_info,
        "core_pacing": pacing_info,
        "macro_watch": macro_watch_info,
        "strategic_universe": {
            "core_price_scanned": sum(
                1 for ticker in strategic_universe.tickers(cfg, "core")
                if ticker in quotes and quotes[ticker].ok
            ),
            "core_deep_reviewed": len(core_review_pool),
            "opportunity_configured": len(strategic_universe.tickers(cfg, "opportunity")),
        },
    }
    return report


def _macro_watch_summary(cfg: Config, conn) -> dict[str, Any]:
    """Recent kill-switch-CANDIDATE headlines from the Telegram macro watch
    (services/macro_watch.py) — a suggestion for review, never an auto-trigger."""
    mw = cfg.macro_watch_cfg
    if not mw.get("enabled"):
        return {"enabled": False, "candidate_count": 0, "top": []}
    lookback = int(mw.get("digest_lookback_days", 7))
    since = (date.today() - timedelta(days=lookback)).isoformat()
    try:
        rows = db.macro_signals_since(conn, since, candidates_only=True)
    except Exception:
        log.exception("macro_signals_since failed — skipping macro watch section")
        return {"enabled": True, "candidate_count": 0, "top": []}
    top = [
        {"channel": r["channel"], "headline": r["headline"], "severity": r["severity"],
         "categories": r["categories"]}
        for r in rows[:3]
    ]
    return {"enabled": True, "candidate_count": len(rows), "lookback_days": lookback, "top": top}


def _core_review_pool(cfg, state, quotes) -> list[dict[str, Any]]:
    """Rank all CORE assets cheaply, then retain a bounded cross-sector set."""
    settings = cfg.strategy.get("strategic_universe", {})
    per_sector = max(int(settings.get("core_preselect_per_sector", 2)), 1)
    total_limit = max(int(settings.get("core_deep_review_limit", 16)), 1)
    rows = strategic_universe.asset_rows(cfg, "core")
    if not settings.get("enabled", True) or not settings.get("scan_all_watchlist_assets", True):
        rows = [
            {"ticker": cfg.sector_lead_ticker(sector), "sector": sector,
             "asset_kind": "etf"}
            for sector in cfg.target_allocations
            if cfg.sector_lead_ticker(sector)
        ]
    smap = state.sector_map()
    by_sector: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        sw = smap.get(row["sector"])
        q = quotes.get(row["ticker"])
        if sw is None or sw.status not in ("underweight", "missing") or q is None or not q.ok:
            continue
        if not core_strategy.suballocation_allows_add(
                cfg, row["sector"], row["ticker"], state.positions):
            continue
        score, _, _ = scoring.score_core_candidate(
            sw.status, q, cfg.scoring, cfg.technical_thresholds, valuation_gate="neutral"
        )
        by_sector.setdefault(row["sector"], []).append({
            **row,
            "pre_score": score,
            "core_suballocation_gap_score": core_strategy.suballocation_gap_score(
                cfg, row["sector"], row["ticker"], state.positions
            ),
            "core_policy_role": core_strategy.asset_role(
                cfg, row["ticker"], row["sector"], row.get("asset_kind")
            ),
        })
    guaranteed: list[dict[str, Any]] = []
    extras: list[dict[str, Any]] = []
    for sector_rows in by_sector.values():
        sector_rows.sort(key=lambda row: (
            -float(row.get("core_suballocation_gap_score") or 0.0),
            -float(row["pre_score"]),
            row["core_policy_role"] != core_strategy.CORE_DEFAULT,
            row["asset_kind"] != "etf",
            row["ticker"],
        ))
        defaults = [row for row in sector_rows if row["core_policy_role"] in {
            core_strategy.CORE_DEFAULT, core_strategy.DEFAULT_ALTERNATIVE,
        }]
        lead = defaults[0] if defaults else sector_rows[0]
        guaranteed.append(lead)
        extras.extend([row for row in sector_rows if row is not lead][:max(per_sector - 1, 0)])
    status_rank = {"missing": 2, "underweight": 1}
    rank_key = lambda row: (
        -status_rank.get(smap[row["sector"]].status, 0),
        -float(row["pre_score"]), smap[row["sector"]].delta, row["ticker"],
    )
    guaranteed.sort(key=rank_key)
    extras.sort(key=rank_key)
    return guaranteed + extras[:max(total_limit - len(guaranteed), 0)]


def _valuation_gates(cfg, state, quotes,
                     candidate_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Fetch valuation gates for the underweight/missing sector leads (bounded)."""
    from services import fundamentals
    tol = float(cfg.valuation_cfg.get("tolerance", 1.1))
    ttl = float(cfg.valuation_cfg.get("cache_ttl_hours", 24))
    rows = candidate_rows if candidate_rows is not None else _core_review_pool(cfg, state, quotes)
    leads = list(dict.fromkeys(
        row["ticker"] for row in rows
        if row.get("ticker") in quotes and quotes[row["ticker"]].ok
    ))
    try:
        return fundamentals.gate_map(leads, tol, ttl, etf_tickers=cfg.etf_tickers())
    except Exception:
        log.exception("valuation gate fetch failed — gates neutral")
        return {}


def _score_buy_candidates(cfg, state, quotes, gate_by_ticker,
                          candidate_rows: list[dict[str, Any]] | None = None,
                          *, include_below_report_threshold: bool = False):
    """Score the lead ETF of each underweight/missing sector (§18 core_score),
    with the §7.1 valuation gate as a modifier. Returns (buy_candidates, do_not_buy)."""
    out: list[dict[str, Any]] = []
    dnb: list[dict[str, Any]] = []
    smap = state.sector_map()
    core_market_by_sector: dict[str, float] = {}
    core_market_by_ticker: dict[str, float] = {}
    conviction_market_by_sector: dict[str, float] = {}
    cluster_market_values: dict[str, float] = {
        str(name): 0.0 for name in cfg.correlation_guardrail.get("asset_clusters", {})
    }
    for position in state.positions:
        if position.mode == "core" and position.priced:
            sector = position.sector or "unassigned"
            value = float(position.market_value or 0.0)
            core_market_by_sector[sector] = (
                core_market_by_sector.get(sector, 0.0)
                + value
            )
            core_market_by_ticker[position.ticker.upper()] = (
                core_market_by_ticker.get(position.ticker.upper(), 0.0)
                + value
            )
            role = core_strategy.asset_role(cfg, position.ticker, sector)
            if role == core_strategy.CONVICTION_UPGRADE:
                conviction_market_by_sector[sector] = (
                    conviction_market_by_sector.get(sector, 0.0) + value
                )
            for name, cluster in cfg.correlation_guardrail.get("asset_clusters", {}).items():
                members = {str(ticker).upper() for ticker in cluster.get("members", [])}
                if position.ticker.upper() in members:
                    cluster_market_values[str(name)] += value
    rows = candidate_rows if candidate_rows is not None else _core_review_pool(cfg, state, quotes)
    for row in rows:
        sector = row["sector"]
        sw = smap.get(sector)
        if sw is None or sw.status not in ("underweight", "missing"):
            continue
        lead = row["ticker"]
        q = quotes.get(lead)
        if q is None or not q.ok:
            continue
        gate = gate_by_ticker.get(lead)
        vstate = gate.state if gate is not None else "neutral"
        total, feats, include = scoring.score_core_candidate(
            sw.status, q, cfg.scoring, cfg.technical_thresholds, valuation_gate=vstate,
        )
        # §7.1: failed valuation => watch_only / do_not_buy even on a strong dip
        if vstate == "failed":
            dnb.append({
                "ticker": lead, "sector": sector,
                "reason": f"valuation_gate failed: forward P/E {gate.forward_pe} > "
                          f"own avg {gate.baseline_pe} × {gate.tolerance} "
                          f"({gate.method}) — valuation extended",
            })
            continue
        if not include and not include_below_report_threshold:
            continue
        sector_benchmark_ticker = cfg.sector_lead_ticker(sector)
        sector_quote = quotes.get(sector_benchmark_ticker) if sector_benchmark_ticker else None
        out.append({
            "ticker": lead,
            "sector": sector,
            "asset_kind": row.get("asset_kind"),
            "core_policy_role": row.get("core_policy_role") or core_strategy.asset_role(
                cfg, lead, sector, row.get("asset_kind")
            ),
            "core_strategic_tier": core_strategy.strategic_tier(cfg, sector),
            "core_suballocation_gap_score": row.get("core_suballocation_gap_score"),
            "score": total,
            "target_pct": sw.target_pct,
            "actual_pct": sw.actual_pct,
            "delta": sw.delta,
            "price": q.price,
            "drawdown_pct": q.drawdown_pct,
            "rsi": q.rsi,
            "ma20": getattr(q, "ma20", None),
            "ma50": getattr(q, "ma50", None),
            "ma200": getattr(q, "ma200", None),
            "weekly_rsi": getattr(q, "weekly_rsi", None),
            "atr": getattr(q, "atr", None),
            "volume_ratio": getattr(q, "volume_ratio", None),
            "valuation": vstate,
            "forward_pe": gate.forward_pe if gate else None,
            "return_20d_pct": q.return_20d_pct,
            "sector_benchmark_ticker": sector_benchmark_ticker,
            "sector_return_20d_pct": (
                sector_quote.return_20d_pct
                if sector_quote is not None and sector_quote.ok else None
            ),
            "core_sector_market_value": core_market_by_sector.get(sector, 0.0),
            "core_ticker_market_value": core_market_by_ticker.get(lead.upper(), 0.0),
            "core_book_market_value": state.core_nav,
            "core_conviction_sector_market_value": conviction_market_by_sector.get(sector, 0.0),
            "core_asset_cluster_market_values": dict(cluster_market_values),
            "price_ok": bool(q.ok),
            "data_age_minutes": getattr(q, "data_age_minutes", None),
            "data_freshness": (
                "FRESH" if q.ok
                and getattr(q, "data_age_minutes", None) is not None
                and float(getattr(q, "data_age_minutes")) <= float(
                    core_strategy.settings(cfg).get("portfolio_manager", {}).get(
                        "max_core_daily_bar_age_hours", 96
                    )
                ) * 60
                else "UNAVAILABLE" if q.ok and getattr(q, "data_age_minutes", None) is None
                else "STALE"
            ),
            "action": "starter_buy" if sw.status == "missing" else "add_to_underweight",
            "reason": _candidate_reason(sw, q)
                      + (f"; valuation_gate passed (fwd P/E {gate.forward_pe})"
                         if vstate == "passed" and gate else ""),
        })
    deduped: dict[str, dict[str, Any]] = {}
    for item in sorted(out, key=lambda value: (-value["score"], value["delta"])):
        deduped.setdefault(item["ticker"], item)
    return list(deduped.values()), dnb


def _candidate_reason(sw, q: Quote) -> str:
    bits = [f"{sw.sector} {sw.status} ({sw.actual_pct:.1f}% vs {sw.target_pct:.1f}% target)"]
    if q.drawdown_pct is not None:
        bits.append(f"{q.drawdown_pct:.1f}% off 52w high")
    if q.rsi is not None:
        bits.append(f"RSI {q.rsi:.0f}")
    return "; ".join(bits)


def _overheated_holdings(cfg, state, quotes) -> list[dict[str, Any]]:
    rsi_ob = float(cfg.technical_thresholds.get("rsi_overbought", 70))
    near_high = float(cfg.technical_thresholds.get("near_high_pct", -5))
    out = []
    for p in state.positions:
        q = quotes.get(p.ticker)
        if q is None or not q.ok:
            continue
        hot = (q.rsi is not None and q.rsi >= rsi_ob) or \
              (q.drawdown_pct is not None and q.drawdown_pct >= near_high)
        if hot:
            out.append({
                "ticker": p.ticker, "sector": p.sector,
                "rsi": q.rsi, "drawdown_pct": q.drawdown_pct,
                "note": "near 52w high / overbought — no add, consider trim if overweight",
            })
    return out


# --- rendering + persistence ------------------------------------------------
def render_telegram(report: dict[str, Any]) -> str:
    p = report["portfolio"]
    ig_qs_active = report.get("active_core_strategy") == core_ig_qs.STRATEGY_ID
    lines = [f"📊 Daily digest — {report['date']} [{report['mode']}] (rule-based)", ""]
    if ig_qs_active:
        observation = report.get("core_ig_qs_observation") or {}
        lines.append(
            f"CORE screenshot subtotal: "
            f"${float(observation.get('observed_target_holdings_usd') or 0):,.2f} "
            f"({len(observation.get('positions') or [])} observed)."
        )
        if observation.get("existing_proxy_exposure_usd"):
            lines.append("Includes GLD gold exposure: "
                         f"${observation['existing_proxy_exposure_usd']:,.2f}; "
                         "GLD remains GLD, not GLDM.")
    else:
        lines.append(
            f"Book: {_fmt_money(p['long_term_book_value'])}   "
            f"PnL: {_fmt_money(p['total_pnl_core'])} ({_fmt_pct(p['total_pnl_pct_core'])})"
        )
    if p.get("cash_balance") and not ig_qs_active:
        lines.append(f"💵 Cash/gold reserve: {_fmt_money(p['cash_balance'])} (in book value above)")
    if report.get("active_core_strategy") == core_ig_qs.STRATEGY_ID:
        lines += [
            "",
            "IG-QS v1.4: research active; current CORE manual capital reviews run separately.",
            "Broker positions are dated observations; available broker cash is unverified.",
            "Legacy sector targets and accumulation queues cannot issue new CORE advice.",
            f"Monthly contribution plan: ${float((report.get('budget') or {}).get('monthly_core_budget_usd') or 0):.2f}; "
            "actual deposits and purchases are unconfirmed.",
        ]
        spec = report.get("speculative", {})
        if spec.get("positions"):
            lines += ["", speculative.render_spec(spec["positions"], spec["sleeve"])]
        if p.get("unpriced"):
            lines += ["", f"No price this run: {', '.join(p['unpriced'])}"]
        lines += ["", "Manual confirmation required — the system never trades for you."]
        return "\n".join(lines)
    ss = report["speculative_sleeve"]
    if p["speculative_value"]:
        if ss.get("budget_model") == "independent_capital_pool":
            warn = "  ⚠️ over independent cap" if ss["exceeded"] else ""
            lines.append(f"Spec pool: {_fmt_money(p['speculative_value'])} / "
                         f"{_fmt_money(ss['max_total_capital_usd'])}{warn}")
        else:
            warn = f"  ⚠️ over {ss['max_total_weight']:.0f}% cap" if ss["exceeded"] else ""
            lines.append(f"Spec sleeve: {_fmt_money(p['speculative_value'])} "
                         f"({ss['weight_pct_of_book']:.1f}% of book){warn}")

    b = report.get("budget", {})
    if b.get("monthly_core_budget_usd"):
        lines.append(f"💰 Monthly budget: ${b['monthly_core_budget_usd']:.0f} — "
                     f"spent ${b['spent_this_month']:.2f}, remaining ${b['remaining']:.2f}")

    pacing = report.get("core_pacing", {})
    if pacing.get("enabled"):
        stage = str(pacing.get("rollout_stage") or "dry_run").upper()
        lines += ["", f"CORE accumulation pacing [{stage}]:"]
        for row in pacing.get("sectors", []):
            accelerated = (
                f", accelerated x{row['drawdown_multiplier']:g}"
                if row.get("accelerated") else ""
            )
            status = (
                f", blocked: {row['blocked_reason']}"
                if row.get("blocked_reason") else ""
            )
            lines.append(
                f"   • {row['sector']}: {row['target_progress_pct']:.0f}% of final target, "
                f"{row['months_behind']} mo behind, tranche ${row['cycle_tranche_usd']:.2f}"
                f"{accelerated}; drawdown {row['drawdown_tier']}, "
                f"persistence {row['persistence_days']}d, scope {row['scope']}{status}"
            )

    g = report["correlation_guardrail"]
    flag = "⚠️ OVER" if g["exceeded"] else "ok"
    lines += ["", f"🔗 AI-capex cluster: {g['combined_weight']:.1f}% / {g['max_combined']:.0f}% {flag}"]
    if g["exceeded"]:
        lines.append(f"   → {g['suggestion']}")
    if report["macro_kill_switch_active"]:
        lines.append("🛑 macro_kill_switch ACTIVE — freeze new ai_capex_cluster buys")

    cycle = report.get("ai_cycle_overlay") or {}
    if cycle:
        lines += [
            "",
            "AI Cycle Overlay (CORE denominator only):",
            (f"   Tier A Direct {float(cycle.get('tier_a_direct_pct') or 0):.1f}% · "
             f"Tier B {float(cycle.get('tier_b_gross_pct') or 0):.1f}% · "
             f"Effective AI Capex {float(cycle.get('effective_ai_capex_pct') or 0):.1f}%"),
            (f"   Tier C Productivity {float(cycle.get('tier_c_productivity_pct') or 0):.1f}% · "
             f"Non-AI {float(cycle.get('non_ai_pct') or 0):.1f}% · {cycle.get('status')}"),
        ]

    mw = report.get("macro_watch", {})
    if mw.get("enabled") and mw.get("candidate_count"):
        lines.append(f"🌍 Macro watch: {mw['candidate_count']} headline(s) in the last "
                     f"{mw.get('lookback_days', 7)}d hit kill-switch categories"
                     + ("" if report["macro_kill_switch_active"] else " — consider /macro review"))
        for t in mw.get("top", [])[:2]:
            lines.append(f"   • [{t['channel']}] {t['headline'][:100]}")

    buys = report["buy_candidates"]
    lines += ["", "🟢 Underweight / buy candidates:"]
    if buys:
        for c in buys[:6]:
            val = ""
            if c.get("valuation") == "passed":
                val = " ✅val"
            lines.append(f"   • {c['ticker']} [{c['sector']}] score {c['score']:.0f}{val} "
                         f"— {c['action']}: {c['reason']}")
        remaining = b.get("remaining")
        if remaining:
            lines.append(f"   → remaining budget this month: ${remaining:.2f} — "
                         f"consider directing it to the top pick(s) above")
    else:
        lines.append("   (none pass score threshold today)")

    dnb = report.get("do_not_buy", [])
    if dnb:
        lines += ["", "⛔ Do-not-buy (valuation extended, §7.1):"]
        for d in dnb[:6]:
            lines.append(f"   • {d['ticker']} [{d.get('sector','')}] — {d['reason']}")

    hot = report["overheated"]
    if hot:
        lines += ["", "🔴 Extended / do-not-add:"]
        for h in hot[:6]:
            rsi = f"RSI {h['rsi']:.0f}" if h["rsi"] is not None else ""
            dd = f"{h['drawdown_pct']:.1f}% off high" if h["drawdown_pct"] is not None else ""
            lines.append(f"   • {h['ticker']} {rsi} {dd}".rstrip())

    trims = report.get("sell_trim", [])
    if trims:
        lines += ["", "✂️ Sell / trim (suggestions only):"]
        for s in trims:
            lines.append(f"   • {s['action']}: {s['reason']}")

    viol = report["limit_violations"]
    if viol:
        lines += ["", "🚧 Risk limits:"]
        for v in viol:
            lines.append(f"   • {v['detail']}")

    spec = report.get("speculative", {})
    spec_positions = spec.get("positions", [])
    if spec_positions:
        lines += ["", speculative.render_spec(spec_positions, spec["sleeve"])]

    if p["unpriced"]:
        lines += ["", f"ℹ️ No price this run (skipped): {', '.join(p['unpriced'])}"]

    lines += ["", "Manual confirmation required — the system never trades for you."]
    return "\n".join(lines)


def persist(conn, report: dict[str, Any]) -> None:
    d = report["date"]
    ig_qs_active = report.get("active_core_strategy") == core_ig_qs.STRATEGY_ID
    db.save_daily_report(conn, d, json.dumps(report, ensure_ascii=False))
    (REPORTS_DIR / f"{d}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / f"{d}.md").write_text(render_telegram(report), encoding="utf-8")

    # alerts for the actionable items (outcome='pending' — feedback loop, §16)
    for c in ([] if ig_qs_active else report["buy_candidates"]):
        db.add_alert(conn, mode="CORE", ticker=c["ticker"], sector=c["sector"],
                     alert_type=c["action"], message=c["reason"], score=c["score"])
    g = report["correlation_guardrail"]
    if g["exceeded"] and not ig_qs_active:
        db.add_alert(conn, mode="CORE", ticker=None, sector="ai_capex_cluster",
                     alert_type="correlation_guardrail",
                     message=f"cluster {g['combined_weight']:.1f}% > {g['max_combined']:.0f}%",
                     score=g["over_by"])
    ss = report["speculative_sleeve"]
    if ss["exceeded"]:
        if ss.get("budget_model") == "independent_capital_pool":
            message = (f"spec pool ${ss['value']:.2f} > "
                       f"${ss['max_total_capital_usd']:.2f} independent cap")
            score = ss["value"] - ss["max_total_capital_usd"]
        else:
            message = (f"spec sleeve {ss['weight_pct_of_book']:.1f}% > "
                       f"{ss['max_total_weight']:.0f}% of book")
            score = ss["weight_pct_of_book"] - ss["max_total_weight"]
        db.add_alert(conn, mode="SPECULATIVE", ticker=None, sector="speculative_sleeve",
                     alert_type="spec_sleeve_over_cap",
                     message=message, score=score)
    for v in ([] if ig_qs_active else report["limit_violations"]):
        db.add_alert(conn, mode="CORE", ticker=v.get("ticker"), sector=None,
                     alert_type=v["rule"], message=v["detail"])


def send_to_telegram(token: str, chat_id: int, text: str) -> bool:
    """Outbound send via raw Bot API (no async needed for the scheduler path)."""
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": format_for_telegram(text),
                  "parse_mode": "HTML", "disable_web_page_preview": True},
            timeout=20,
        )
        ok = r.ok and r.json().get("ok", False)
        if not ok:
            log.error("telegram send failed: %s", r.text[:300])
        return ok
    except Exception as exc:
        log.error("telegram send exception: %s", exc)
        return False
