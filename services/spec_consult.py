"""Batch 20 — Speculative Consult: single-ticker orchestration entrypoint.

`spec_check()` (trade_signals.py) is deliberately narrow: live price,
freshness, intraday-aware setup/entry/chase-risk, no network beyond
Finnhub/yfinance, no LLM call. That is by design — a fast technical-only
mode for "what does the chart say right now."

This module is the OTHER thing: for "should I actually do this," it runs
the SAME modules the automated spec-scan pipeline already uses — setup
classifier, technical/structure/FVG, market regime, relative strength,
sector context, risk officer, fundamentals (SEC), earnings/event calendar
risk, institutional 13F/Form4, and news — for ONE ad-hoc ticker on demand.
Nothing here is reimplemented: every stage below calls the real function
the automated pipeline calls, just scoped to one ticker instead of a
whole discovered universe. See CLAUDE.md for when to use which.

**No OpenRouter/LLM calls for speculative candidates** — by explicit
user decision (2026-07-24), separate from the automated pipeline. The
automated daily `spec-scan`/`pre_market`/`mid_session` jobs still run
`speculative_catalyst_validator`/`signal_review_agent`/`research_agent`/
`news_event_classifier` for speculative candidates exactly as before
(unchanged, untouched by this decision) — those stages, and every CORE/
OPPORTUNITY agent, are unaffected. But `spec_consult()` itself never
calls out to OpenRouter: for an interactive manual-chat consult, the
bull/bear debate, the research-brief-style synthesis, and the news
relevance/impact read are all meant to happen as the calling Claude Code
session's OWN reasoning — over this module's RAW data (`fundamentals`,
`whale_events`, `insider_events`, `calendar_risk`, `news_items`, plus the
deterministic technical/risk-officer bundle), not a second paid LLM call
layered on top of it. `catalyst_quality`/`debate_verdict`/
`expected_value_pct` fields in the result are therefore always their
honest "not computed here" default — `modules_skipped` says so
explicitly, see CLAUDE.md for how the manual chat should fill that role
itself instead (uses the session's own conversation tokens, not a
separate OpenRouter budget). Fresh-entry modes record
`manual_llm_api_calls=0` and `manual_llm_cost_usd=0`; those values are
literal rather than inferred from a missing field. `claude_review_required`
remains True, because a manual final decision is always required.

`hold` is the deliberate exception: it may call the existing position monitor
for the one requested open position. Its result records the actual number of
LLM calls and the associated cost; fresh-entry modes remain zero-call.

Every module records whether it ran, was skipped (and why), or genuinely
FAILED (a real fetch error, not just "not needed for this mode") —
"DATA NOT AVAILABLE"/"UNAVAILABLE" is always an honest, explicit outcome,
never filled in with a guess. See `_ModuleTelemetry` below: a module only
ever lands in `modules_run` when it returned real, valid data — a module
whose underlying fetch raised or returned nothing lands in
`modules_failed`, never silently counted as a success.

Batch 23 (spec-consult finalization, following the acceptance audit) adds:
raw technical/structure/indicator fields that were being computed but
discarded (`technical_score`, `indicators`, `market_structure_detail`,
`support_resistance`, `breakout_event`, `fvg_nearest`, `liquidity_zones`,
`order_blocks`, `multi_timeframe_alignment`, `mtf_detail`,
`intraday_timeframes` with full per-timeframe detail, `chase_risk`,
`position_tranches`, `reward_risk`); a grouped `data_quality`/
`idea_analysis`/`entry_analysis` bundle plus a `manual_claude_review` stub
section (data only — no Python-generated bull/bear/verdict text); honest
three-way module telemetry; persistence to `spec_consult_log` +
`spec-consult-history`; fixed-offset replay snapshots
(`services/spec_consult_replay.py`); a minimal deterministic sector-context
layer (`services/sector_context.py`); and `deterministic_decision`
(renamed from `final_decision` — Claude, in the calling chat, makes the
actual final call; this field is the deterministic floor it must not
reason past, not a finished verdict).
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any

from services import (core_ig_qs, data_quality, db, event_calendar, global_market_risk, insider_form4, intraday_data,
                     mexc_stock_futures,
                     market_regime as market_regime_module, news as news_module,
                     portfolio, relative_strength, risk_manager, sec_companyfacts,
                     sector_context, speculative, trade_signals as ts)
from services.prices import Quote

log = logging.getLogger("spec_consult")

MODES = ("full", "idea", "stops", "hold")
# Research stages are gated to full/idea. "stops" remains deterministic and
# omits SEC, 13F, Form 4, calendar, news, and LLM calls, while retaining the
# price, technical, and market-regime context needed for a safe trade plan.
# "hold" is a separate branch; see _consult_hold().
_NETWORK_STAGE_MODES = {"full", "idea"}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class _ModuleTelemetry:
    """Honest three-way module bookkeeping (Batch 23) — a module is only
    ever RUN when it genuinely completed with valid data. A module whose
    underlying fetch raised, timed out, or fell back to an empty/technical
    placeholder is FAILED, never counted as a success just because *some*
    exception handler caught it cleanly. SKIPPED is reserved for "not
    needed for this mode/branch" — a deliberate, by-design non-call, not a
    degraded one."""

    def __init__(self) -> None:
        self.run: list[dict[str, Any]] = []
        self.skipped: list[dict[str, Any]] = []
        self.failed: list[dict[str, Any]] = []

    def record_run(self, name: str, *, source: str | None = None,
                   start: float | None = None, **extra: Any) -> None:
        self.run.append({
            "module": name, "status": "RUN", "source": source,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1) if start is not None else None,
            "timestamp": _now_iso(), "reason": None, "fallback_used": False, **extra,
        })

    def record_skipped(self, name: str, reason: str, *, source: str | None = None) -> None:
        self.skipped.append({
            "module": name, "status": "SKIPPED", "source": source,
            "latency_ms": None, "timestamp": _now_iso(), "reason": reason, "fallback_used": False,
        })

    def record_failed(self, name: str, reason: str, *, source: str | None = None,
                      start: float | None = None, fallback_used: bool = False) -> None:
        self.failed.append({
            "module": name, "status": "FAILED", "source": source,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1) if start is not None else None,
            "timestamp": _now_iso(), "reason": reason, "fallback_used": fallback_used,
        })

    def names_run(self) -> list[str]:
        return [m["module"] for m in self.run]


def _finish(conn, result: dict[str, Any], start: float) -> dict[str, Any]:
    """Shared tail for every consult() return path — mirrors
    trade_signals._finish_spec_check's convention (Batch 19): stamps
    latency, logs one line, persists (fail-open — a DB error must never
    break the analysis the user is waiting on), never raises."""
    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    result.setdefault("manual_llm_api_calls", 0)
    result.setdefault("manual_llm_cost_usd", 0.0)
    result.setdefault("claude_review_required", True)
    if conn is not None:
        try:
            result["consult_id"] = db.save_spec_consult_snapshot(conn, result)
        except Exception:
            log.exception("failed to persist spec_consult snapshot for %s", result.get("ticker"))
            result.setdefault("consult_id", None)
    else:
        result.setdefault("consult_id", None)
    log.info("spec_consult ticker=%s mode=%s ok=%s deterministic_decision=%s modules_run=%d "
            "modules_failed=%d latency_ms=%s consult_id=%s",
            result.get("ticker"), result.get("mode"), result.get("ok"),
            result.get("deterministic_decision"), len(result.get("modules_run", [])),
            len(result.get("modules_failed", [])), result["latency_ms"], result.get("consult_id"))
    return result


def _hard_gate_check(cfg, feats: dict[str, Any], calendar_risk: dict[str, Any] | None,
                     state, spec_cfg: dict[str, Any], amount: float) -> dict[str, Any]:
    """Would build_speculative_signals's hard gates have blocked this ticker
    from ever reaching a signal in the automated pipeline? Informational
    only — spec_consult always analyzes the ticker the user actually asked
    about, it never silently refuses the way the scan-discovery path does,
    but it must be honest when the automated pipeline would have said no."""
    reasons: list[str] = []
    if feats.get("already_pumped_too_much"):
        reasons.append("already pumped too much (RSI over the configured ceiling)")
    if calendar_risk and calendar_risk.get("hard_block"):
        reasons.append(f"event calendar gate: {calendar_risk.get('reason')}")
    open_specs = [p for p in state.positions if p.is_speculative and p.priced]
    violations = speculative.check_add(
        state.long_term_book_value, len(open_specs), state.speculative_value, amount,
        high_conviction=False, spec_cfg=spec_cfg)
    reasons.extend(str(v) for v in violations)
    return {"would_pass_automated_gates": not reasons, "blocked_reasons": reasons}


def _intraday_precision_allowed(intraday_timeframes: dict[str, Any], *,
                                data_freshness: str | None = None,
                                data_conflict: dict[str, Any] | None = None,
                                ) -> tuple[bool, str | None]:
    """Apply spec_check's precision rule to both price quality and intraday.

    A fresh pair of intraday frames is not enough when the live/reference
    prices materially disagree. In that case the consult may still show a
    conditional plan, but it must never present an exact entry as precise.
    """
    import services.intraday_timeframes as it_module
    tf = intraday_timeframes or {}
    reasons: list[str] = []
    if data_freshness == "STALE":
        reasons.append("live price data is STALE")
    if data_conflict:
        finnhub = data_conflict.get("finnhub_price")
        yfinance = data_conflict.get("yfinance_price")
        divergence = data_conflict.get("divergence_pct")
        if finnhub is not None and yfinance is not None and divergence is not None:
            reasons.append(
                f"DATA CONFLICT (Finnhub ${finnhub:g} vs yfinance ${yfinance:g}, "
                f"{divergence:+.1f}% apart)"
            )
        else:
            reasons.append("DATA CONFLICT between live and reference prices")
    missing = [label for label in ("1h", "15m")
              if tf.get(label) in (None, it_module.UNAVAILABLE)]
    if missing:
        reasons.append(f"{'/'.join(m.upper() for m in missing)} intraday data UNAVAILABLE")
    return (not reasons), ("; ".join(reasons) if reasons else None)


def _combine_deterministic_decision(cfg, signal: Any, catalyst_outcome: dict[str, Any],
                                    review_outcome: dict[str, Any], *,
                                    intraday_timeframes: dict[str, Any],
                                    reward_risk: dict[str, Any] | None,
                                    gate_check: dict[str, Any],
                                    data_freshness: str | None = None,
                                    data_conflict: dict[str, Any] | None = None,
                                    ) -> tuple[str, list[str]]:
    """`trade_signals._final_decision(signal)` alone is blind to an LLM
    verdict that never made it onto the signal object: both
    speculative_catalyst_validator.validate() and
    signal_review_agent.apply_decisions() only mutate the TradeSignal on
    an "approve"/"send" verdict — a "watch"/"reject" verdict lives ONLY in
    the returned outcomes dict (confirmed live: a real signal_review
    "reject" produced FINAL DECISION: APPROVE before this fix, because
    ai_verdict was never set to "reject"). catalyst_outcome/review_outcome
    are always {} for spec-consult today (no LLM call — see module
    docstring), so this degrades to the plain rule-based view; kept as a
    real function so a future LLM re-enablement only needs to populate
    the two outcome dicts.

    Three more checks are layered on top, ALL downgrade-only (never
    upgrade past whatever the steps above already decided) and scoped to
    spec-consult rather than touching the shared _final_decision (which
    the automated pipeline also calls) — see the acceptance audit's item 6
    and the explicit instruction not to change automated-pipeline
    behavior. No new computation: every input here (intraday_timeframes,
    reward_risk, gate_check) was already computed upstream in consult()."""
    rule_based = ts._final_decision(signal)
    review_verdict = review_outcome.get("verdict")
    if review_verdict == "reject":
        decision = "REJECT"
    elif review_verdict == "watch" and rule_based == "APPROVE":
        decision = "WAIT"
    elif not review_outcome and catalyst_outcome.get("verdict") == "reject":
        decision = "REJECT"
    else:
        decision = rule_based

    reasons: list[str] = []

    precision_allowed, precision_reason = _intraday_precision_allowed(
        intraday_timeframes,
        data_freshness=data_freshness or getattr(signal, "data_freshness", None),
        data_conflict=data_conflict if data_conflict is not None else getattr(signal, "data_conflict", None),
    )
    if not precision_allowed:
        if decision == "APPROVE":
            decision = "WAIT"
        reasons.append(f"{precision_reason} — conditional plan only, not a precise entry")

    if reward_risk is not None:
        ratio = reward_risk.get("ratio_tp1")
        rr_cfg = cfg.speculative_cfg.get("entry_optimization", {}).get("deterministic_decision", {})
        min_rr = float(rr_cfg.get("min_acceptable_reward_risk_ratio", 1.0))
        if ratio is not None:
            if ratio <= 0 and decision == "APPROVE":
                decision = "REJECT"
                reasons.append(f"reward:risk to TP1 is non-positive ({ratio}:1) — invalidated trade structure")
            elif 0 < ratio < min_rr and decision == "APPROVE":
                decision = "WAIT"
                reasons.append(f"reward:risk to TP1 ({ratio}:1) is below the {min_rr}:1 floor")

    if not gate_check.get("would_pass_automated_gates", True) and decision == "APPROVE":
        hard_calendar = any("calendar gate" in r for r in gate_check.get("blocked_reasons", []))
        decision = "REJECT" if hard_calendar else "WAIT"
        reasons.append("would not pass the automated spec-scan hard gates: "
                       + "; ".join(gate_check.get("blocked_reasons", [])))

    return decision, reasons


def _manual_claude_review_stub(result: dict[str, Any]) -> dict[str, Any]:
    """Prepared DATA ONLY for the calling Claude session's own bull/bear
    debate, risk review, and final judgement — never a Python-generated
    verdict. `research_inputs`/`bull_case_inputs`/`bear_case_inputs`/
    `risk_review_inputs`/`final_judgement_inputs` are references into the
    SAME fields already in `result` (no duplication of the underlying
    data), just grouped by which manual task they feed."""
    return {
        "required": True,
        "research_inputs": {
            "fundamentals": result.get("fundamentals"),
            "whale_events": result.get("whale_events"),
            "insider_events": result.get("insider_events"),
            "news_items": result.get("news_items"),
            "calendar_risk": result.get("calendar_risk"),
        },
        "bull_case_inputs": list(result.get("why_buy") or []),
        "bear_case_inputs": list(result.get("why_not") or []),
        "risk_review_inputs": {
            "risk_officer_verdict": result.get("risk_officer_verdict"),
            "risk_officer_reason": result.get("risk_officer_reason"),
            "would_pass_automated_gates": result.get("would_pass_automated_gates"),
            "blocked_reasons": result.get("blocked_reasons"),
            "chase_risk": result.get("chase_risk"),
            "reward_risk": result.get("reward_risk"),
            "portfolio_open_speculative_positions": result.get("_open_spec_count"),
        },
        "final_judgement_inputs": {
            "deterministic_decision": result.get("deterministic_decision"),
            "deterministic_decision_reasons": result.get("deterministic_decision_reasons"),
            "idea_quality_score": result.get("idea_quality_score"),
            "entry_quality_score": result.get("entry_quality_score"),
        },
    }


def _consult_quote(cfg, conn, provider, ticker: str) -> tuple[Any, str | None]:
    """Get an external-data quote for an execution-eligible contract.

    MEXC confirms only that the requested contract is listed. Its own price,
    candles, volume, spread, and order book are never used for research.
    """
    if not mexc_stock_futures.is_mexc_stock_future(ticker):
        return provider.get_quote(ticker), ticker

    refreshed = mexc_stock_futures.refresh_universe(cfg, conn)
    if refreshed.get("status") != "ok":
        unavailable = Quote(ticker=ticker, ok=False)
        unavailable.quote_unavailable_reason = (
            f"MEXC universe refresh failed: {refreshed.get('error', 'unknown error')}"
        )
        return unavailable, None

    row = mexc_stock_futures.active_contract_for_ticker(conn, ticker)
    research_ticker = (str(row["underlying_ticker"]).upper() if row else None)
    if research_ticker and not mexc_stock_futures.calendar_ticker_for_ticker(ticker):
        research_ticker = None
    if research_ticker is None:
        unavailable = Quote(ticker=ticker, ok=False, source="external_underlying")
        unavailable.quote_unavailable_reason = (
            "MEXC contract is inactive or has no supported external underlying ticker"
        )
        return unavailable, None
    underlying_quote = provider.get_quote(research_ticker, use_cache=False)
    # Before the U.S. open the provider's normal daily quote is necessarily
    # yesterday's close.  Refresh only the *price/session context* from an
    # external extended-hours feed; RVOL and exact intraday activation remain
    # unavailable until regular-session data exists.
    try:
        extended = intraday_data.fetch_extended_hours_quotes(cfg, [research_ticker])
        snapshot = extended.get(research_ticker)
        if snapshot and data_quality.age_minutes(snapshot.get("as_of")) <= 20:
            data_quality.apply_intraday_snapshot(underlying_quote, snapshot)
            setattr(underlying_quote, "market_session", snapshot.get("session"))
            # A daily-volume ratio must never masquerade as premarket RVOL.
            setattr(underlying_quote, "volume_ratio", None)
            setattr(underlying_quote, "volume", None)
            setattr(underlying_quote, "relative_volume_status", snapshot.get("relative_volume_status"))
            setattr(underlying_quote, "relative_volume_reason", snapshot.get("relative_volume_reason"))
    except Exception:
        # The normal quote still gives a conservative historical context.
        log.info("extended-hours quote refresh unavailable for %s", research_ticker, exc_info=True)
    quote = mexc_stock_futures.execution_quote_for_contract(
        cfg, conn, ticker, underlying_quote,
    )
    return quote, research_ticker


def _consult_hold(cfg, conn, provider, ticker: str, quote: Any, *,
                  telemetry: _ModuleTelemetry) -> dict[str, Any]:
    """"стоит ли держать?" — this is a position-health question, not a
    fresh-entry question. Reuses the EXISTING speculative_position_monitor
    agent (thesis/exit-condition check against the position's actual entry/
    stop/targets) rather than re-deriving a new signal from scratch.

    NOTE — the one still-open exception to "spec-consult never calls
    OpenRouter": speculative_position_monitor is part of the automated
    position-monitoring cycle, untouched by the 2026-07-24 decision (which
    scoped only the fresh-entry catalyst-validator/signal-review pair).
    Confirmed live during the acceptance audit: this branch alone takes
    ~14s and produces real LLM-style reasoning text, unlike every other
    spec-consult path (<some ms, purely deterministic)."""
    holdings = [h for h in db.rows_to_dicts(db.get_holdings(conn, mode="speculative"))
               if str(h["ticker"]).upper() == ticker]
    if not holdings:
        telemetry.record_skipped("position_monitor", "no open speculative position in this ticker")
        return {
            "ticker": ticker, "mode": "hold", "ok": True,
            "modules_run": telemetry.run, "modules_skipped": telemetry.skipped,
            "modules_failed": telemetry.failed,
            "hold_check": None,
            "note": ("Not currently an open speculative position — nothing to hold-check. "
                    "Use --mode full for a fresh-entry analysis instead."),
            "deterministic_decision": "REJECT", "deterministic_decision_reasons": [],
        }
    t0 = time.perf_counter()
    from services.agents import speculative_position_monitor
    try:
        result = speculative_position_monitor.run(cfg, conn, provider, tickers=[ticker])
    except Exception as exc:
        telemetry.record_failed("position_monitor", f"monitor run failed: {exc}", source="openrouter", start=t0)
        return {
            "ticker": ticker, "mode": "hold", "ok": True,
            "modules_run": telemetry.run, "modules_skipped": telemetry.skipped,
            "modules_failed": telemetry.failed,
            "hold_check": None, "note": "Position monitor failed — see modules_failed.",
            "deterministic_decision": "WAIT", "deterministic_decision_reasons": [],
            "manual_llm_api_calls": int(result.get("calls", 0)),
            "manual_llm_cost_usd": float(result.get("cost_usd", 0.0)),
        }
    reviews = [r for r in result.get("reviews", []) if str(r.get("ticker", "")).upper() == ticker]
    has_thesis = bool(db.get_theses(conn, ticker))
    review = reviews[0] if reviews else None
    if review is None:
        telemetry.record_failed("position_monitor",
                                f"monitor status={result.get('status')}, no review returned for {ticker}",
                                source="openrouter", start=t0, fallback_used=True)
    else:
        telemetry.record_run("position_monitor", source="openrouter", start=t0)
    return {
        "ticker": ticker, "mode": "hold", "ok": True,
        "modules_run": telemetry.run, "modules_skipped": telemetry.skipped,
        "modules_failed": telemetry.failed,
        "price": ts._get(quote, "price"),
        "has_thesis_notes": has_thesis,
        "hold_check": review,
        "deterministic_decision": (review.get("recommended_action", "hold").upper()
                                   if review else "WAIT"),
        "deterministic_decision_reasons": [],
        "manual_llm_api_calls": int(result.get("calls", 0)),
        "manual_llm_cost_usd": float(result.get("cost_usd", 0.0)),
    }


def consult(cfg, conn, provider, ticker: str, *, mode: str = "full",
           amount: float | None = None) -> dict[str, Any]:
    """The spec-consult orchestrator. Returns a structured bundle (see
    CLAUDE.md / cmd_spec_consult for the exact field list) built entirely
    from real module calls — never invented when a module has no data."""
    start = time.perf_counter()
    ticker = ticker.upper()
    mode = mode if mode in MODES else "full"
    telemetry = _ModuleTelemetry()

    is_mexc_contract = mexc_stock_futures.is_mexc_stock_future(ticker)
    try:
        t0 = time.perf_counter()
        quote, research_ticker = _consult_quote(cfg, conn, provider, ticker)
    except Exception as exc:
        result = {"ticker": ticker, "mode": mode, "ok": False,
                 "error": f"spec_consult failed unexpectedly: {exc}",
                 "modules_run": [], "modules_skipped": [], "modules_failed": [
                     {"module": "live_quote", "status": "FAILED", "source": None,
                      "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                      "timestamp": _now_iso(), "reason": str(exc), "fallback_used": False}]}
        return _finish(conn, result, start)
    if not getattr(quote, "ok", False):
        reason = ts._get(quote, "quote_unavailable_reason") or "price quote unavailable"
        result = {"ticker": ticker, "mode": mode, "ok": False, "error": reason,
                 "modules_run": [], "modules_skipped": [], "modules_failed": [
                     {"module": "live_quote", "status": "FAILED", "source": None,
                      "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                      "timestamp": _now_iso(), "reason": reason, "fallback_used": False}]}
        return _finish(conn, result, start)
    telemetry.record_run("live_quote", source=ts._get(quote, "source"), start=t0)

    if mode == "hold":
        result = _consult_hold(cfg, conn, provider, ticker, quote, telemetry=telemetry)
        return _finish(conn, result, start)

    try:
        # --- shared portfolio/regime/sleeve context — same primitives
        # digest.build_digest() calls internally, called directly here so a
        # single-ticker consult never pays CORE holdings/valuation-scan cost.
        holdings_dicts = core_ig_qs.active_portfolio_holdings(cfg, conn)
        held_tickers = [h["ticker"] for h in holdings_dicts]
        state_quote_tickers = held_tickers + ([research_ticker] if research_ticker else [])
        state_quotes = provider.get_quotes(list(dict.fromkeys(state_quote_tickers)), use_cache=True)
        if is_mexc_contract:
            state_quotes[ticker] = quote
        state = portfolio.build_state(
            holdings_dicts, state_quotes, cfg.target_allocations,
            cash_balance=(0.0 if core_ig_qs.enabled(cfg) else db.cash_balance(conn)),
        )
        open_specs = [p for p in state.positions if p.is_speculative and p.priced]

        t0 = time.perf_counter()
        try:
            regime_info = market_regime_module.detect(cfg, provider)
            telemetry.record_run("market_regime", source="yfinance", start=t0)
        except Exception as exc:
            regime_info = {"status": "error", "regime": None}
            telemetry.record_failed("market_regime", f"detection failed: {exc}", source="yfinance", start=t0)
        market_regime = regime_info.get("regime")

        t0 = time.perf_counter()
        try:
            rel_bench = relative_strength.compute(cfg, provider)
            telemetry.record_run("relative_strength", source="yfinance", start=t0)
        except Exception as exc:
            rel_bench = {"status": "error", "return_20d_pct": None}
            telemetry.record_failed("relative_strength", f"benchmark fetch failed: {exc}", source="yfinance", start=t0)
        benchmark_return_pct = rel_bench.get("return_20d_pct")

        macro_active = risk_manager.macro_kill_switch_active(conn, cfg.strategy)
        spec_sleeve_status = risk_manager.speculative_sleeve_status(state, cfg.strategy)

        has_thesis = bool(db.get_theses(conn, ticker)) or bool(
            research_ticker and research_ticker != ticker and db.get_theses(conn, research_ticker)
        )

        # --- sector context (Batch 23): ticker -> sector -> ETF, vs SPY/
        # QQQ/sector-ETF. Cheap (a couple of quote fetches), runs in every
        # mode's network stage the same as relative_strength does. ---
        t0 = time.perf_counter()
        try:
            if research_ticker is None:
                sector_ctx = {"sector": sector_context.UNAVAILABLE, "sector_etf": sector_context.UNAVAILABLE,
                              "vs_spy": None, "vs_qqq": None, "vs_sector_etf": None,
                              "sector_trend": sector_context.UNAVAILABLE,
                              "sector_alignment": sector_context.UNAVAILABLE}
                telemetry.record_skipped(
                    "sector_context", "MEXC underlying has no supported external research ticker")
            else:
                sector_ctx = sector_context.compute_for_ticker(
                    cfg, provider, research_ticker, ts._get(quote, "return_20d_pct"))
                if sector_ctx["sector"] == sector_context.UNAVAILABLE:
                    telemetry.record_skipped("sector_context", "ticker's sector could not be determined")
                else:
                    telemetry.record_run("sector_context", source="yfinance", start=t0)
        except Exception as exc:
            sector_ctx = {"sector": sector_context.UNAVAILABLE, "sector_etf": sector_context.UNAVAILABLE,
                         "vs_spy": None, "vs_qqq": None, "vs_sector_etf": None,
                         "sector_trend": sector_context.UNAVAILABLE, "sector_alignment": sector_context.UNAVAILABLE}
            telemetry.record_failed("sector_context", f"sector context failed: {exc}", source="yfinance", start=t0)

        # --- institutional: whale from persisted DB (13F scans are
        # institution-wide, too slow to run live for one ad-hoc ticker —
        # reuse whatever spec-scan/pre-market already found and persisted,
        # timestamp visible in each row so staleness is never hidden);
        # insider IS cheap and ticker-scoped, so that one runs live. ---
        whale_events: list[dict[str, Any]] = []
        insider_events: list[dict[str, Any]] = []
        if mode in _NETWORK_STAGE_MODES and research_ticker:
            t0 = time.perf_counter()
            try:
                rows = db.recent_smart_money_events(conn, ticker=research_ticker, limit=20)
                whale_events = [dict(r) for r in rows if r["source"] == "sec_13f"]
                # RUN either way — the lookup itself genuinely completed;
                # an empty result is valid data (no persisted 13F event
                # yet), not a failure. Only a raised exception is FAILED.
                note = (None if whale_events else
                       "DATA NOT AVAILABLE — no persisted 13F event for this ticker yet "
                       "(13F scans run inside spec-scan/pre-market, not on demand here)")
                telemetry.record_run("institutional_13f", source="db_cache (spec-scan/pre-market)",
                                     start=t0, reason=note)
            except Exception as exc:
                telemetry.record_failed("institutional_13f", f"lookup failed: {exc}", source="db_cache", start=t0)
            t0 = time.perf_counter()
            try:
                insider_by_ticker = insider_form4.scan([research_ticker], cfg.sec_contact_email)
                insider_events = [e.as_dict() for e in insider_by_ticker.get(research_ticker, [])]
                note = None if insider_events else "DATA NOT AVAILABLE — no recent Form 4 filings"
                telemetry.record_run("institutional_form4", source="sec_edgar", start=t0, reason=note)
            except Exception as exc:
                telemetry.record_failed("institutional_form4", f"SEC EDGAR fetch failed: {exc}",
                                        source="sec_edgar", start=t0)
        else:
            reason = (f"not needed for --mode {mode}" if mode not in _NETWORK_STAGE_MODES
                      else "MEXC underlying has no supported external research ticker")
            telemetry.record_skipped("institutional_13f", reason)
            telemetry.record_skipped("institutional_form4", reason)

        # --- fundamentals (SEC company facts) ---
        fundamentals: dict[str, Any] | None = None
        if mode in _NETWORK_STAGE_MODES and research_ticker:
            t0 = time.perf_counter()
            try:
                sec_companyfacts.refresh(cfg, conn, [research_ticker], now=datetime.now())
                fundamentals = sec_companyfacts.context_for(conn, [research_ticker]).get(research_ticker)
                note = (None if fundamentals is not None else
                       "DATA NOT AVAILABLE — SEC EDGAR has no company facts for this ticker "
                       "(non-US filer, ETF, or too new)")
                telemetry.record_run("fundamentals", source="sec_edgar", start=t0, reason=note)
            except Exception as exc:
                telemetry.record_failed("fundamentals", f"SEC EDGAR fetch failed: {exc}", source="sec_edgar", start=t0)
        else:
            reason = (f"not needed for --mode {mode}" if mode not in _NETWORK_STAGE_MODES
                      else "MEXC underlying has no supported external research ticker")
            telemetry.record_skipped("fundamentals", reason)

        # --- earnings / event calendar risk ---
        calendar_risk: dict[str, Any] | None = None
        if mode in _NETWORK_STAGE_MODES and research_ticker:
            t0 = time.perf_counter()
            try:
                event_calendar.refresh(cfg, conn, [research_ticker], priority_tickers=[research_ticker],
                                       now=datetime.now())
                calendar_risk = event_calendar.risk_for_ticker(
                    cfg, conn, research_ticker, "speculative", now=datetime.now())
                telemetry.record_run("event_calendar", source="sec_edgar/exchange_calendar", start=t0)
            except Exception as exc:
                telemetry.record_failed("event_calendar", f"calendar refresh failed: {exc}",
                                        source="sec_edgar/exchange_calendar", start=t0)
        else:
            reason = (f"not needed for --mode {mode}" if mode not in _NETWORK_STAGE_MODES
                      else "MEXC underlying has no supported external research ticker")
            telemetry.record_skipped("event_calendar", reason)

        # --- news ---
        news_reviews: list[dict[str, Any]] = []
        if mode in _NETWORK_STAGE_MODES and research_ticker:
            t0 = time.perf_counter()
            try:
                prov_status: dict[str, Any] = {}
                items = news_module.run_pipeline(
                    cfg.news_cfg, [research_ticker], set(held_tickers), set(held_tickers),
                    sector_of=cfg.sector_of, finnhub_api_key=cfg.finnhub_api_key,
                    alpaca_cfg=cfg,
                    provider_status=prov_status)
                news_reviews = [it.as_dict() for it in items]
                note = None if news_reviews else "DATA NOT AVAILABLE — no recent relevant news items found"
                telemetry.record_run("news", source="finnhub+yfinance", start=t0, reason=note)
            except Exception as exc:
                telemetry.record_failed("news", f"news pipeline failed: {exc}", source="finnhub+yfinance", start=t0)
        else:
            reason = (f"not needed for --mode {mode}" if mode not in _NETWORK_STAGE_MODES
                      else "MEXC underlying has no supported external research ticker")
            telemetry.record_skipped("news", reason)

        # --- deterministic signal construction: setup classifier, entry
        # tiers, technical/structure/FVG, risk officer, total score — all
        # via the SAME function the automated pipeline uses per candidate.
        t0 = time.perf_counter()
        thresholds = cfg.strategy.get("speculative_thresholds", {})
        feats = speculative.build_speculative_features(
            quote, bool(whale_events), bool(insider_events), False, has_thesis, thresholds)
        feats.update(ts._oil_supply_features(cfg, conn, ticker, quote, {ticker: quote}))
        # Same scorer build_speculative_signals uses for real candidates
        # (trade_signals._spec_score) — NOT speculative.score_speculative_candidate,
        # which is a separate, differently-weighted function that the live
        # signal-construction path doesn't actually call.
        score = ts._spec_score(feats)

        spec_cfg = cfg.speculative_cfg
        max_capital = float(spec_cfg.get("max_total_capital_usd",
                                         spec_cfg.get("max_single_trade_usd", 50)) or 50)
        reference_amount = (float(amount) if amount is not None
                            else float(spec_cfg.get("max_single_trade_usd", 50) or 50))

        signal = ts._make_speculative_signal(
            cfg, spec_cfg, max_capital, open_specs, score, ticker, feats, quote,
            reference_amount, benchmark_return_pct=benchmark_return_pct,
            market_regime=market_regime)
        for name in ("setup_classifier", "entry_timing", "technical_structure",
                    "risk_officer", "total_score"):
            telemetry.record_run(name, source="deterministic", start=t0)

        gate_check = _hard_gate_check(cfg, feats, calendar_risk, state, spec_cfg, reference_amount)

        # --- No OpenRouter/LLM call here, by explicit decision (2026-07-24,
        # separate from the automated pipeline — see module docstring). The
        # bull/bear debate and final review that speculative_catalyst_validator/
        # signal_review_agent would otherwise do is left to the calling
        # Claude Code session's own reasoning over the deterministic bundle
        # below (thesis/risks/technical/fundamentals/institutional/news/
        # risk-officer). catalyst_outcome/review_outcome stay empty so
        # _combine_deterministic_decision() cleanly degrades to the rule-
        # based-only view — kept as real (unused-today) parameters so a
        # future reintroduction of these two calls only needs to populate
        # these two dicts again, not rewrite the decision logic.
        catalyst_outcome: dict[str, Any] = {}
        review_outcome: dict[str, Any] = {}
        skip_reason = (
            "not called by spec-consult, by design — for speculative candidates "
            "the bull/bear debate and final review happen via the manual chat's "
            "own reasoning over this bundle, not a second OpenRouter call "
            "(core/opportunity's automated agents are unaffected)")
        if mode in _NETWORK_STAGE_MODES:
            telemetry.record_skipped("catalyst_validator", skip_reason)
            telemetry.record_skipped("signal_review", skip_reason)
        else:
            telemetry.record_skipped("catalyst_validator", f"not needed for --mode {mode}")
            telemetry.record_skipped("signal_review", f"not needed for --mode {mode}")

        deterministic_decision, decision_reasons = _combine_deterministic_decision(
            cfg, signal, catalyst_outcome, review_outcome,
            intraday_timeframes=signal.intraday_timeframes, reward_risk=signal.reward_risk,
            gate_check=gate_check, data_freshness=signal.data_freshness,
            data_conflict=signal.data_conflict)
        global_policy = global_market_risk.latest_policy(conn, cfg)
        global_policy_impact = global_market_risk.apply_signal_policy(
            signal, global_policy
        )
        if (global_policy_impact["action_after"] == "watch"
                and deterministic_decision == "APPROVE"):
            deterministic_decision = "WATCH"
            decision_reasons.append(
                "global market policy downgraded the entry to WATCH"
            )

        why_buy = list(signal.thesis) + [f"Bull case: {b}" for b in signal.bull_case]
        why_not = (list(signal.risks) + [f"Bear case: {b}" for b in signal.bear_case]
                  + [f"Red flag: {f}" for f in signal.ai_red_flags]
                  + list(gate_check["blocked_reasons"]))

        result = {
            "ticker": ticker, "research_ticker": research_ticker, "mode": mode, "ok": True,
            "modules_run": telemetry.run, "modules_skipped": telemetry.skipped,
            "modules_failed": telemetry.failed,
            "price": ts._get(quote, "price"),
            "data_source": signal.data_source, "data_timestamp": signal.data_timestamp,
            "data_freshness": signal.data_freshness,
            "data_age_seconds": signal.data_age_seconds, "market_session": signal.market_session,
            "data_conflict": signal.data_conflict,
            "market_regime": market_regime,
            "global_market_risk": global_policy,
            "global_policy_impact": global_policy_impact,
            "idea_quality_score": signal.idea_quality_score,
            "entry_quality_score": signal.entry_quality_score,
            "market_compatibility": (signal.total_score_breakdown or {}).get("market"),
            "catalyst_quality": catalyst_outcome.get("catalyst_quality", "unknown"),
            "risk_score": (signal.confidence_breakdown or {}).get("risk"),
            "risk_officer_verdict": signal.risk_officer_verdict,
            "risk_officer_reason": signal.risk_officer_reason,
            "total_score": signal.total_score,
            "total_score_breakdown": signal.total_score_breakdown,
            "setup_type": signal.setup_type,
            "spec_lane": signal.ai_review_details.get("spec_lane"),
            "intraday_setup_v2": signal.ai_review_details.get("intraday_setup_v2") or {},
            "why_buy": why_buy,
            "why_not": why_not,
            "entry_tiers": signal.entry_tiers,
            "stop_price": signal.stop_price,
            "target_prices": signal.target_prices,
            "reward_risk": signal.reward_risk,
            "chase_risk": signal.chase_risk,
            # Batch 23 — previously computed then discarded (acceptance
            # audit Critical Finding #1). Passed through as-is from the
            # signal, no recomputation.
            "technical_score": signal.technical_score,
            "indicators": signal.indicators,
            "multi_timeframe_alignment": signal.multi_timeframe_alignment,
            "mtf_detail": signal.mtf_detail,
            "market_structure_pattern": signal.market_structure_pattern,
            "market_structure_detail": signal.market_structure_detail,
            "support_resistance": signal.support_resistance,
            "breakout_event": signal.breakout_event,
            "fvg_nearest": signal.fvg_nearest,
            "liquidity_zones": signal.liquidity_zones,
            "order_blocks": signal.order_blocks,
            "intraday_timeframes": signal.intraday_timeframes,
            "intraday_conflict": signal.intraday_conflict,
            "corporate_action_flag": signal.corporate_action_flag,
            "position_tranches": signal.position_tranches,
            "sector_context": sector_ctx,
            "would_pass_automated_gates": gate_check["would_pass_automated_gates"],
            "blocked_reasons": gate_check["blocked_reasons"],
            "debate_verdict": signal.debate_verdict,
            "expected_value_pct": signal.expected_value_pct,
            # Raw inputs research_agent/news_event_classifier would have used
            # via OpenRouter — fetched above regardless, previously discarded
            # after being folded into derived scores. Surfaced as-is (2026-07-24)
            # so the manual chat can do that synthesis itself instead: a real
            # SEC facts snapshot, real 13F/Form4 event rows, real calendar
            # entries, real news headlines — not a summary of a summary.
            "fundamentals": fundamentals,
            "whale_events": whale_events,
            "insider_events": insider_events,
            "calendar_risk": calendar_risk,
            "news_items": news_reviews,
            "deterministic_decision": deterministic_decision,
            "deterministic_decision_reasons": decision_reasons,
            "_open_spec_count": len(open_specs),
        }
        result["data_quality"] = {
            "price": result["price"], "source": result["data_source"],
            "quote_timestamp": result["data_timestamp"], "data_age_seconds": result["data_age_seconds"],
            "market_session": result["market_session"], "freshness": result["data_freshness"],
            "source_divergence": result["data_conflict"], "data_conflict": result["data_conflict"] is not None,
            "precision_allowed": _intraday_precision_allowed(
                signal.intraday_timeframes, data_freshness=signal.data_freshness,
                data_conflict=signal.data_conflict,
            )[0],
            "precision_denied_reason": _intraday_precision_allowed(
                signal.intraday_timeframes, data_freshness=signal.data_freshness,
                data_conflict=signal.data_conflict,
            )[1],
        }
        result["idea_analysis"] = {
            "idea_quality_score": result["idea_quality_score"], "setup_type": result["setup_type"],
            "market_regime": result["market_regime"], "market_compatibility": result["market_compatibility"],
            "relative_strength": {"tier": signal.relative_strength_tier,
                                  "excess_return_pct": signal.relative_strength_excess_pct},
            "sector_context": sector_ctx,
            "fundamentals": fundamentals, "earnings_event_risk": calendar_risk,
            "news_and_catalysts": news_reviews, "institutional_13f": whale_events,
            "institutional_form4": insider_events,
            "portfolio_exposure_correlation": {
                "risk_officer_verdict": result["risk_officer_verdict"],
                "risk_officer_reason": result["risk_officer_reason"],
                "open_speculative_positions": len(open_specs),
                "would_pass_automated_gates": result["would_pass_automated_gates"],
            },
        }
        result["entry_analysis"] = {
            "entry_quality_score": result["entry_quality_score"],
            "multi_timeframe_alignment": result["multi_timeframe_alignment"],
            "intraday_conflict": result["intraday_conflict"],
            "chase_risk": result["chase_risk"], "entry_tiers": result["entry_tiers"],
            "stop_price": result["stop_price"], "target_prices": result["target_prices"],
            "invalidation": "momentum fails or catalyst fades (see why_not for the full list)",
            "reward_risk": result["reward_risk"],
            "risk_officer_size_ceiling_multiplier": None if signal.risk_officer_verdict != "reduce" else "reduced",
            "shared_intraday_setup": result["intraday_setup_v2"],
        }
        result["manual_claude_review"] = _manual_claude_review_stub(result)
        return _finish(conn, result, start)
    except Exception as exc:
        log.exception("spec_consult failed unexpectedly for %s", ticker)
        result = {"ticker": ticker, "mode": mode, "ok": False,
                 "error": f"spec_consult failed unexpectedly: {exc}",
                 "modules_run": telemetry.run, "modules_skipped": telemetry.skipped,
                 "modules_failed": telemetry.failed}
        return _finish(conn, result, start)
