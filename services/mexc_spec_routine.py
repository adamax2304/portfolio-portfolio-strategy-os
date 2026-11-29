"""MEXC full-universe speculative research — premarket + opening (user-set
enhancement, not from ТЗ, 2026-08-13).

Two dedicated scheduled jobs whose research logic is fully specified by
`prompts/mexc_spec_premarket_master.md` / `prompts/mexc_spec_opening_master.md`.
Unlike `spec-scan`/`manual-spec-research` — which source MEXC candidates from
a rotating batch of `mexc_stock_futures.external_scan_batch_size` (40 of the
~270 active contracts, refreshed every `scan_rotation_hours`) to bound cost —
these two jobs scan the FULL active MEXC individual-equity universe on every
run via `mexc_stock_futures.full_universe_symbols()`.

Reuses the existing deterministic signal-construction pipeline
(`trade_signals.build_speculative_signals` -> `_make_speculative_signal`,
the SAME function `pre_market`/`mid_session`/`spec_daily_scan` already use)
called DIRECTLY with the full eligible universe and no total candidate quota, and the
existing LLM agents (`news_event_classifier`, `research_agent`,
`speculative_catalyst_validator`, `signal_review_agent`) called directly —
never `agents.review_candidates()`, whose CORE/Opportunity-only stages don't
apply here and which unconditionally ends in
`trade_signals.select_final_signals()` (one BUY + one ARMED_WATCH for the
whole speculative lane) — disqualified by the "no artificial limit on good
ideas" requirement these two jobs exist to satisfy. Never a new agent.

Good ideas that clear every deterministic/agent gate but lose sector-
correlation capacity to a stronger independent setup, or never reach
scoring because the sleeve is already at its open-trade/capital cap, are
queued in `mexc_spec_qualified_queue` rather than discarded — both jobs
re-scan the full universe every run, so a queued idea is naturally
reconsidered next time, not abandoned.

Both directions are evaluated. A short is still a manual-review plan and
never an order. This module never writes `trade_signals`/
`transactions`, never calls `routine.py::_dedupe_persist_and_send` or
`trade_signals.render_telegram`. Every write is an `armed_watch` upsert, a
`mexc_spec_qualified_queue` upsert, or a `portfolio_alerts` row + Telegram
send via the exact 3-step pattern the existing armed-watch monitors use.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from services import (
    agents, armed_watch, core_ig_qs, data_quality, db, digest, global_market_risk,
    intraday_data, intraday_setup, macro_watch, mexc_stock_futures, news, portfolio,
    research_watch_alerts,
    speculative, speculative_data_quality, trade_signals,
)
from services.agent_runner import AgentRunner
from services.prices import Quote

log = logging.getLogger("mexc_spec_routine")

PREMARKET = "mexc_spec_premarket"
OPENING = "mexc_spec_opening"

# services/speculative_risk.py::risk_officer_review()'s reason text for the
# sector-correlation/concentration reduce case, distinct from the
# regime/intraday-conflict reduce reasons — see that function's docstring.
_SECTOR_REDUCE_MARKERS = ("open in", "speculative sleeve")
# services/speculative.py::check_add()'s violation text for the sleeve-wide
# open-trade-count/capital caps (a candidate never becomes a TradeSignal
# when this fires — it only survives in the audit trail).
_CAPACITY_REASON_MARKERS = ("max_open_spec_trades", "independent cap", "flat cap")

_ET = ZoneInfo("America/New_York")
_MINSK = ZoneInfo("Europe/Minsk")


def _as_et(now: datetime | None) -> datetime:
    point = now or datetime.now(_ET)
    if point.tzinfo is None:
        return point.replace(tzinfo=_ET)
    return point.astimezone(_ET)


def _us_session_state(now_et: datetime) -> str:
    """Classify the requested clock time without relying on a stale feed."""
    if now_et.weekday() >= 5:
        return "WEEKEND"
    minute = now_et.hour * 60 + now_et.minute
    if 4 * 60 <= minute < 9 * 60 + 30:
        return "PREMARKET"
    if 9 * 60 + 30 <= minute < 16 * 60:
        return "REGULAR"
    if 16 * 60 <= minute < 20 * 60:
        return "AFTER_HOURS"
    return "CLOSED"


def _quote_needs_provider_retry(quote: Any) -> bool:
    return bool(
        quote is None
        or not getattr(quote, "ok", False)
        or getattr(quote, "data_coverage_status", "") == "DEFERRED_PROVIDER_RETRY"
    )


def _retry_quotes(provider: Any, tickers: list[str], rt_cfg: dict[str, Any]) -> dict[str, Any]:
    """Run a bounded uncached retry for explicit coverage failures."""
    ordered = list(dict.fromkeys(str(ticker).upper() for ticker in tickers if ticker))
    limit = max(int(rt_cfg.get("quote_retry_limit", 48) or 48), 0)
    ordered = ordered[:limit]
    if not ordered:
        return {}
    kwargs = {
        "use_cache": False,
        "max_workers": int(rt_cfg.get("quote_retry_max_workers", 6) or 6),
        "deadline_seconds": float(rt_cfg.get("quote_retry_deadline_seconds", 60) or 60),
    }
    try:
        return provider.get_quotes(ordered, **kwargs)
    except TypeError:
        return provider.get_quotes(ordered, use_cache=False)


def _construction_retry_contracts(conn: Any, *, limit: int = 48,
                                  max_age_hours: int = 72) -> list[str]:
    """Return oldest unreviewed deep-construction work first."""
    cutoff = (datetime.now() - timedelta(hours=max_age_hours)).isoformat(
        timespec="seconds"
    )
    rows = conn.execute(
        """SELECT ticker FROM speculative_shadow_candidates
           WHERE last_seen_at >= ? AND reason_code = 'CONSTRUCTION_DEFERRED'
           ORDER BY created_at ASC, id ASC LIMIT ?""",
        (cutoff, max(int(limit), 1)),
    ).fetchall()
    return list(dict.fromkeys(str(row["ticker"]).upper() for row in rows))


def _persist_construction_queue(conn: Any, audit: list[dict[str, Any]], *,
                                run_id: int | None, job_name: str,
                                underlying_by_contract: dict[str, str]) -> dict[str, int]:
    """Persist scheduled deep work so a run deadline cannot discard it."""
    counts = {"deferred": 0, "reviewed": 0}
    for row in audit:
        ticker = str(row.get("ticker") or "").upper()
        if not ticker or ticker not in underlying_by_contract:
            continue
        deferred = bool(row.get("deferred"))
        selected = bool(row.get("selected"))
        if not deferred and not selected:
            continue
        reason_code = "CONSTRUCTION_DEFERRED" if deferred else "CONSTRUCTION_REVIEWED"
        reason = str(row.get("rejected_reason") or (
            "scheduled for a later bounded deep-analysis batch" if deferred
            else "deep construction completed in the current run"
        ))
        db.save_speculative_shadow_candidate(conn, {
            "run_id": run_id,
            "job_name": job_name,
            "ticker": ticker,
            "underlying_ticker": underlying_by_contract[ticker],
            "setup_type": "deep_construction_queue",
            "score": row.get("score"),
            "confidence": None,
            "reason_code": reason_code,
            "reason": reason,
            "details": {
                "selected": selected,
                "deferred": deferred,
                "features": row.get("features") or {},
            },
            "fingerprint": f"mexc_construction_queue:{ticker}",
        })
        counts["deferred" if deferred else "reviewed"] += 1
    return counts


def run_premarket(cfg, conn, provider, *, send: bool = True,
                  now: datetime | None = None) -> dict[str, Any]:
    """MEXC SPEC PREMARKET RESEARCH — prompts/mexc_spec_premarket_master.md."""
    from services import mode_lifecycle
    if mode_lifecycle.is_archived(cfg, "momentum"):
        return mode_lifecycle.archived_result("momentum", job_name=PREMARKET)
    return _run(
        cfg, conn, provider, job_name=PREMARKET, requested_job_name=PREMARKET,
        session_route="PREMARKET", send=send, now=_as_et(now),
    )


def run_opening(cfg, conn, provider, *, send: bool = True,
                now: datetime | None = None) -> dict[str, Any]:
    """MEXC SPEC OPENING VALIDATION — prompts/mexc_spec_opening_master.md."""
    from services import mode_lifecycle
    if mode_lifecycle.is_archived(cfg, "momentum"):
        return mode_lifecycle.archived_result("momentum", job_name=OPENING)
    now_et = _as_et(now)
    session = _us_session_state(now_et)
    # A manually invoked opening job before 09:30 ET used to consume the prior
    # session's 5m bars and then report a misleading technical rejection. It
    # now uses the established premarket research path and records the route.
    effective_job = OPENING if session == "REGULAR" else PREMARKET
    route = "OPENING" if effective_job == OPENING else f"OPENING_TO_PREMARKET:{session}"
    return _run(
        cfg, conn, provider, job_name=effective_job, requested_job_name=OPENING,
        session_route=route, send=send, now=now_et,
    )


def _run(cfg, conn, provider, *, job_name: str, requested_job_name: str,
        session_route: str, send: bool, now: datetime | None) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    started_clock = time.perf_counter()
    now_et = _as_et(now)
    now_iso = now_et.isoformat(timespec="seconds")
    rt_cfg = cfg.mexc_spec_routine_cfg
    db.init_db(conn)

    result: dict[str, Any] = {
        "job_name": job_name, "requested_job_name": requested_job_name,
        "session_route": session_route, "us_session": _us_session_state(now_et),
        "ok": True, "error": None,
        "tickers_scanned": 0, "candidates_built": 0, "agent_calls": 0,
        "telegram_sends": 0, "news_items": 0, "news_reviews": 0,
        "web_research_calls": 0, "web_pages_reviewed": 0,
        "web_evidence_added": 0,
        "intraday_snapshots": 0, "intraday_provider": None,
        "stage_durations_ms": {},
        "ready": [], "watched": [], "warm_watched": [], "research_pending": [],
        "queued": [], "rejected": [], "data_blocked": [],
        "deferred_review": [],
        "quote_retry_requested": 0, "quote_retry_recovered": 0,
        "quote_stale_retry_requested": 0, "quote_stale_retry_recovered": 0,
        "quote_stale_after_retry": 0,
        "construction_queue_prioritized": [],
        "construction_queue_deferred": 0, "construction_queue_reviewed": 0,
        
        "runtime_deadline_exceeded": False, "skipped_stages": [],
    }
    run_id: int | None = None
    max_scan_seconds = max(float(rt_cfg.get("max_scan_seconds", 420)), 30.0)
    # A provider/agent call that starts just before its deadline can still run
    # for one request timeout.  Reserve enough wall time to persist the
    # resulting WARM observations; otherwise a healthy discovery pass can
    # finish with zero watches simply because routing starts a few seconds late.
    routing_reserve = max(
        float(rt_cfg.get("routing_reserve_seconds", 15)),
        float(rt_cfg.get("agent_request_timeout_seconds", 20)) + 10.0,
        float(rt_cfg.get("research_request_timeout_seconds", 25)) + 10.0,
    )
    agent_reserve = max(
        float(rt_cfg.get("agent_min_reserve_seconds", 150)), routing_reserve,
    )
    scan_deadline = started_clock + max_scan_seconds

    def _remaining_seconds(*, reserve: float = 0.0) -> float:
        return max(scan_deadline - time.perf_counter() - reserve, 0.0)

    def _deadline(stage: str) -> bool:
        if _remaining_seconds() > 0:
            return False
        result["runtime_deadline_exceeded"] = True
        result["skipped_stages"].append(stage)
        return True

    try:
        if not rt_cfg.get("enabled", True):
            result["error"] = "mexc_spec_routine disabled in config"
            return result

        stage_started = time.perf_counter()
        run_id = db.start_routine_run(conn, job_name)
        db.expire_armed_watches(conn, now_iso)
        db.expire_mexc_spec_qualified_queue(conn, now_iso)
        result["retired_unreviewed_auto_watches"] = db.cancel_unreviewed_auto_spec_watches(conn)

        mexc_stock_futures.refresh_universe(cfg, conn)
        universe_rows = mexc_stock_futures.full_universe_rows(cfg, conn)
        universe = [str(row["ticker"]).upper() for row in universe_rows]
        result["tickers_scanned"] = len(universe)
        _stage(result, "universe", stage_started)
        if not universe:
            result["error"] = "empty MEXC universe (mexc_stock_futures disabled or no active contracts)"
            _finish(conn, run_id, result)
            return result

        stage_started = time.perf_counter()
        holdings_dicts = core_ig_qs.active_portfolio_holdings(cfg, conn)
        holdings_tickers = {str(h.get("ticker") or "").upper() for h in holdings_dicts}
        # A MEXC ticker like "MEXC:MUSTOCK_USDT" is not itself a fetchable
        # yfinance/stooq symbol — every analytical quote comes from the real
        # underlying (per CLAUDE.md's MEXC execution-availability-only rule),
        # mapped onto the contract ticker via the same helper the rest of the
        # pipeline uses (services/mexc_stock_futures.py::execution_contract_quotes).
        underlying_tickers = {str(row["underlying_ticker"]).upper() for row in universe_rows}
        retry_tickers = [
            ticker for ticker in research_watch_alerts.retry_underlyings(conn)
            if ticker in underlying_tickers
        ]
        result["retry_queue_prioritized"] = retry_tickers
        quote_order = research_watch_alerts.prioritized_scan_order(
            list(underlying_tickers | holdings_tickers),
            [*sorted(holdings_tickers), *retry_tickers],
            rotation_seed=(now_et.date().toordinal() * 137
                           + (len(underlying_tickers) // 2 if job_name == OPENING else 0)),
        )
        quote_kwargs = {
            # Broad daily context may be cached; fresh external intraday data
            # and the final quote gate own actionable levels.
            "use_cache": bool(rt_cfg.get("first_pass_use_cache", True)),
            "max_workers": int(rt_cfg.get("quote_stage_max_workers", 8) or 8),
            "deadline_seconds": float(rt_cfg.get("quote_stage_deadline_seconds", 90) or 90),
        }
        try:
            underlying_quotes = provider.get_quotes(
                quote_order, **quote_kwargs,
            )
        except TypeError:
            # Minimal fake providers and older provider adapters retain the
            # legacy two-argument contract; production PriceProvider honours
            # the bounded bulk budget above.
            underlying_quotes = provider.get_quotes(
                quote_order,
                use_cache=quote_kwargs["use_cache"],
            )
        retry_quote_tickers = [
            ticker for ticker in quote_order
            if _quote_needs_provider_retry(underlying_quotes.get(ticker))
        ]
        result["quote_retry_requested"] = len(retry_quote_tickers)
        retry_quotes = _retry_quotes(provider, retry_quote_tickers, rt_cfg)
        for ticker, quote in retry_quotes.items():
            prior = underlying_quotes.get(ticker)
            if getattr(quote, "ok", False) or _quote_needs_provider_retry(prior):
                underlying_quotes[ticker] = quote
            if getattr(quote, "ok", False):
                result["quote_retry_recovered"] += 1
        intraday_result = _apply_intraday_context(
            cfg, conn, underlying_quotes, sorted(underlying_tickers),
            job_name=job_name, now=now_et,
        )
        result["intraday_snapshots"] = int(intraday_result.get("snapshots") or 0)
        result["intraday_provider"] = intraday_result.get("provider")
        stale_tickers = [
            ticker for ticker in quote_order
            if ticker not in set(retry_quote_tickers)
            and data_quality.freshness_reason(
                cfg, underlying_quotes.get(ticker), "speculative", now=now_et,
            )
        ]
        result["quote_stale_retry_requested"] = len(stale_tickers)
        stale_retry_quotes = _retry_quotes(provider, stale_tickers, rt_cfg)
        for ticker, quote in stale_retry_quotes.items():
            if getattr(quote, "ok", False):
                underlying_quotes[ticker] = quote
        if stale_tickers:
            stale_intraday = _apply_intraday_context(
                cfg, conn, underlying_quotes, stale_tickers,
                job_name=f"{job_name}_stale_retry", now=now_et,
            )
            result["intraday_snapshots"] += int(stale_intraday.get("snapshots") or 0)
        result["quote_stale_retry_recovered"] = sum(
            data_quality.freshness_reason(
                cfg, underlying_quotes.get(ticker), "speculative", now=now_et,
            ) is None
            for ticker in stale_tickers
        )
        result["quote_stale_after_retry"] = (
            len(stale_tickers) - result["quote_stale_retry_recovered"]
        )
        result["quote_coverage_deferred"] = sum(
            1 for quote in underlying_quotes.values()
            if getattr(quote, "data_coverage_status", "") == "DEFERRED_PROVIDER_RETRY"
        )
        mexc_quotes = mexc_stock_futures.execution_contract_quotes(
            cfg, conn, underlying_quotes,
            symbols=[str(row["symbol"]).upper() for row in universe_rows],
        )
        quotes = {**underlying_quotes, **mexc_quotes}
        data_quality.apply_candidate_freshness(
            cfg, {}, [], quotes, now=now_et,
        )
        state = portfolio.build_state(
            holdings_dicts, quotes, cfg.target_allocations,
            cash_balance=(0.0 if core_ig_qs.enabled(cfg) else db.cash_balance(conn)),
        )
        _stage(result, "quotes_and_portfolio", stage_started)

        stage_started = time.perf_counter()
        report = digest.build_digest(cfg, conn, provider, use_cache=True, use_valuation=False)
        macro_active = bool(report.get("macro_kill_switch_active", False))
        market_regime = (report.get("market_regime") or {}).get("regime")
        _stage(result, "digest", stage_started)
        if _deadline("news_and_classification"):
            _finish(conn, run_id, result)
            return result

        stage_started = time.perf_counter()
        # Broad discovery gets a bounded early window. Candidate-specific
        # verification receives its own later window after construction, since
        # construction can outlast this early deadline.
        news_budget_seconds = min(
            float(rt_cfg.get("news_total_stage_deadline_seconds", 120)),
            _remaining_seconds(reserve=agent_reserve + routing_reserve),
        )
        news_deadline_at = time.perf_counter() + max(news_budget_seconds, 0.0)
        broad_limit = max(int(rt_cfg.get("broad_news_universe_size", 96)), 1)
        broad_underlyings = set(
            ticker for ticker in quote_order if ticker in underlying_tickers
        )
        broad_order = [
            ticker for ticker in quote_order if ticker in broad_underlyings
        ][:broad_limit]
        broad_set = set(broad_order)
        broad_rows = [
            row for row in universe_rows
            if str(row["underlying_ticker"]).upper() in broad_set
        ]
        result["broad_news_tickers"] = len(broad_set)
        news_reviews, news_calls, news_items, news_gate = _classify_universe_news(
            cfg, conn, run_id, job_name, broad_rows,
            [str(row["ticker"]).upper() for row in broad_rows],
            material_only=True,
            deadline_seconds=min(
                float(rt_cfg.get("broad_news_stage_deadline_seconds", 55)),
                max(news_deadline_at - time.perf_counter(), 0.0),
            ),
        )
        result["agent_calls"] += news_calls
        result["news_items"] = news_items
        result["news_reviews"] = len(news_reviews)
        result["news_gate"] = news_gate
        event_features = _event_features_from_news(news_reviews)
        _stage(result, "news_and_classification", stage_started)
        if _deadline("signal_construction"):
            _finish(conn, run_id, result)
            return result

        stage_started = time.perf_counter()
        audit: list[dict[str, Any]] = []
        quote_rank = {ticker: index for index, ticker in enumerate(quote_order)}
        construction_universe = [
            str(row["ticker"]).upper()
            for row in sorted(
                universe_rows,
                key=lambda row: quote_rank.get(
                    str(row["underlying_ticker"]).upper(), len(quote_rank)
                ),
            )
        ]
        underlying_by_contract = {
            str(row["ticker"]).upper(): str(row["underlying_ticker"]).upper()
            for row in universe_rows
        }
        construction_queue = _construction_retry_contracts(
            conn,
            limit=int(rt_cfg.get("construction_retry_limit", 48) or 48),
            max_age_hours=int(rt_cfg.get("construction_retry_max_age_hours", 72) or 72),
        )
        construction_queue = [
            ticker for ticker in construction_queue if ticker in underlying_by_contract
        ]
        result["construction_queue_prioritized"] = construction_queue
        deep_limit = max(int(rt_cfg.get("construction_deep_limit", 72) or 72), 1)
        candidates = trade_signals.build_speculative_signals(
            cfg, state, conn, quotes, construction_universe,
            macro_active=macro_active, audit=audit,
            event_features_by_ticker=event_features,
            max_candidates=deep_limit, unbounded_candidates=False,
            # The strict configured score is an entry gate; keep the broad
            # external-data research pass higher-recall.
            require_configured_score_floor=False,
            market_regime=market_regime,
            allow_mexc_offsession_candidates=False,
            construction_deadline_at=(
                scan_deadline - agent_reserve - routing_reserve
                - float(rt_cfg.get("candidate_news_stage_deadline_seconds", 60))
            ),
            deep_priority_tickers=set(construction_queue),
            defer_unselected_reason="deferred: scheduled deep-analysis queue",
        )
        result["construction_deferred"] = [
            str(row["ticker"]) for row in audit if row.get("deferred")
        ]
        result["deferred_review"].extend({
            "ticker": ticker, "stage": "signal_construction",
            "reason": "MEXC routine reserved agent time before deep construction",
        } for ticker in result["construction_deferred"])
        construction_counts = _persist_construction_queue(
            conn, audit, run_id=run_id, job_name=job_name,
            underlying_by_contract=underlying_by_contract,
        )
        result["construction_queue_deferred"] = construction_counts["deferred"]
        result["construction_queue_reviewed"] = construction_counts["reviewed"]
        warm_floor = float(rt_cfg.get("warm_watch_score_min", 42.0))
        candidates = [
            signal for signal in candidates
            if float(getattr(signal, "score", 0.0) or 0.0) >= warm_floor
        ]
        result["candidates_built"] = len(candidates)
        result["construction_audit"] = audit
        _stage(result, "signal_construction", stage_started)

        # The broad pass establishes market-wide context. Re-check the actual
        # technical shortlist separately so a Finnhub/RSS timeout for an
        # unrelated alphabetical slice cannot turn every candidate into
        # PROVIDER_UNAVAILABLE. This is bounded by the discovered shortlist,
        # uses the same source hierarchy and never treats an empty feed as a
        # bullish catalyst.
        candidate_news_budget = min(
            float(rt_cfg.get("candidate_news_stage_deadline_seconds", 40)),
            _remaining_seconds(reserve=agent_reserve + routing_reserve),
        )
        if candidates and candidate_news_budget > 5:
            candidate_tickers = {str(signal.ticker).upper() for signal in candidates}
            candidate_rows = [
                row for row in universe_rows if str(row["ticker"]).upper() in candidate_tickers
            ]
            if candidate_rows:
                stage_started = time.perf_counter()
                candidate_reviews, candidate_calls, candidate_items, candidate_gate = (
                    _classify_universe_news(
                        cfg, conn, run_id, f"{job_name}:candidate_news", candidate_rows,
                        sorted(candidate_tickers),
                        deadline_seconds=candidate_news_budget,
                    )
                )
                news_reviews = [*news_reviews, *candidate_reviews]
                result["agent_calls"] += candidate_calls
                result["news_items"] += candidate_items
                result["news_reviews"] = len(news_reviews)
                candidate_gate["candidate_recheck"] = True
                candidate_gate["broad_context_status"] = news_gate.get("status")
                news_gate = candidate_gate
                result["news_gate"] = news_gate
                _stage(result, "candidate_news_recheck", stage_started)

        policy = global_market_risk.latest_policy(conn, cfg)
        for sig in candidates:
            global_market_risk.apply_signal_policy(sig, policy)

        _queue_capacity_blocked(cfg, conn, audit, job_name=job_name, now_et=now_et,
                                now_iso=now_iso, rt_cfg=rt_cfg, result=result)
        if _deadline("agent_funnel"):
            result["deferred_review"].extend({
                "ticker": sig.ticker, "stage": "agent_funnel",
                "reason": "MEXC routine deadline reached before agent review",
            } for sig in candidates)
            _finish(conn, run_id, result)
            return result

        candidate_pool = list(candidates)
        stage_started = time.perf_counter()
        candidates, funnel = _run_agent_funnel(
            cfg, conn, run_id=run_id, job_name=job_name, candidates=candidates,
            news_reviews=news_reviews, news_gate=news_gate,
            quotes=quotes, report=report,
            deadline_at=scan_deadline - routing_reserve,
        )
        result["agent_calls"] += int(funnel.get("calls") or 0)
        result["web_research_calls"] += int(funnel.get("web_research_calls") or 0)
        result["web_pages_reviewed"] += int(funnel.get("web_pages_reviewed") or 0)
        result["web_evidence_added"] += int(funnel.get("web_evidence_added") or 0)
        result["rejected"].extend(funnel.get("filtered") or [])
        result["agent_pipeline_status"] = funnel.get("pipeline_status")
        result["agent_deadline_exceeded"] = bool(funnel.get("deadline_exceeded"))
        result["deferred_review"].extend(funnel.get("deferred_review") or [])
        _stage(result, "agent_funnel", stage_started)
        if _deadline("routing"):
            result["deferred_review"].extend({
                "ticker": sig.ticker, "stage": "routing",
                "reason": "MEXC routine deadline reached before safe routing",
            } for sig in candidates)
            _finish(conn, run_id, result)
            return result

        warm_candidates = _warm_watch_candidates(
            candidate_pool, reviewed=candidates, funnel=funnel,
            minimum_score=warm_floor, run_id=run_id, job_name=job_name,
        )
        stage_started = time.perf_counter()
        for sig in candidates:
            _route_candidate(cfg, conn, sig, job_name=job_name, now_et=now_et,
                             now_iso=now_iso, rt_cfg=rt_cfg, send=send, result=result,
                             run_id=run_id)
        for sig in warm_candidates:
            _retain_research_pending(
                conn, sig, run_id=run_id, job_name=job_name, result=result,
            )
        if bool(rt_cfg.get("warm_watch_send_telegram", False)):
            result["telegram_sends"] += research_watch_alerts.send_digest(
                cfg, conn, warm_candidates, lane="MOMENTUM", job_name=job_name,
                send=send, limit=int(rt_cfg.get("warm_watch_digest_limit", 3)),
            )
        _stage(result, "routing", stage_started)

        _finish(conn, run_id, result)
    except Exception as exc:
        log.exception("[%s] run failed", job_name)
        result["ok"] = False
        result["error"] = str(exc)
        if run_id is not None:
            _finish(conn, run_id, result)
    _record_health(conn, job_name, started, result)
    return result


def _finish(conn, run_id: int, result: dict[str, Any]) -> None:
    payload = _audit_payload(result)
    db.finish_routine_run(
        conn, run_id, status="ok" if result["ok"] else "error",
        error=result.get("error"),
        candidates_count=result["tickers_scanned"],
        signals_generated_count=result["candidates_built"],
        signals_sent_count=result["telegram_sends"],
        ai_used=bool(result["agent_calls"]),
        payload_json=json.dumps(payload, ensure_ascii=False, default=str),
    )


def _audit_payload(result: dict[str, Any]) -> dict[str, Any]:
    """Persist enough per-ticker state to explain a zero-signal run later."""
    construction = list(result.get("construction_audit") or [])
    rejected = list(result.get("rejected") or [])
    reasons = Counter(
        _reason_bucket(row.get("reason") or row.get("rejected_reason"))
        for row in [*construction, *rejected]
        if row.get("reason") or row.get("rejected_reason")
    )
    return {
        "job_name": result.get("job_name"),
        "requested_job_name": result.get("requested_job_name"),
        "session_route": result.get("session_route"),
        "us_session": result.get("us_session"),
        "tickers_scanned": result.get("tickers_scanned", 0),
        "retry_queue_prioritized": result.get("retry_queue_prioritized") or [],
        "construction_queue_prioritized": result.get("construction_queue_prioritized") or [],
        "construction_queue_deferred": result.get("construction_queue_deferred", 0),
        "construction_queue_reviewed": result.get("construction_queue_reviewed", 0),
        "candidates_built": result.get("candidates_built", 0),
        "broad_news_tickers": result.get("broad_news_tickers", 0),
        "news_items": result.get("news_items", 0),
        "news_reviews": result.get("news_reviews", 0),
        "construction_deferred": result.get("construction_deferred") or [],
        "quote_coverage_deferred": result.get("quote_coverage_deferred", 0),
        "quote_retry_requested": result.get("quote_retry_requested", 0),
        "quote_retry_recovered": result.get("quote_retry_recovered", 0),
        "quote_stale_retry_requested": result.get("quote_stale_retry_requested", 0),
        "quote_stale_retry_recovered": result.get("quote_stale_retry_recovered", 0),
        "quote_stale_after_retry": result.get("quote_stale_after_retry", 0),
        "intraday_snapshots": result.get("intraday_snapshots", 0),
        "intraday_provider": result.get("intraday_provider"),
        "news_gate": result.get("news_gate"),
        "agent_pipeline_status": result.get("agent_pipeline_status"),
        "agent_deadline_exceeded": bool(result.get("agent_deadline_exceeded")),
        "runtime_deadline_exceeded": bool(result.get("runtime_deadline_exceeded")),
        "skipped_stages": result.get("skipped_stages") or [],
        "ready": result.get("ready") or [],
        "watched": result.get("watched") or [],
        "warm_watched": result.get("warm_watched") or [],
        "queued": result.get("queued") or [],
        "research_pending": result.get("research_pending") or [],
        "data_blocked": result.get("data_blocked") or [],
        "deferred_review": result.get("deferred_review") or [],
        "rejected": rejected,
        "construction_audit": construction,
        "mexc_offsession_discovery": result.get("mexc_offsession_discovery"),
        "rejection_reason_counts": dict(reasons.most_common()),
        "stage_durations_ms": result.get("stage_durations_ms") or {},
    }


def _reason_bucket(value: Any) -> str:
    """Aggregate variable diagnostics without losing per-ticker raw reasons."""
    reason = str(value or "unclassified").strip()
    lowered = reason.lower()
    if "score" in lowered and ("below" in lowered or "minimum" in lowered):
        return "setup score below threshold"
    if "stale" in lowered or "freshness" in lowered:
        return "stale or insufficiently fresh market data"
    if "news_research_unresolved" in lowered:
        return "news research unresolved"
    if "mexc off-session" in lowered:
        return "MEXC off-session data unavailable"
    if "quote unavailable" in lowered or "price unavailable" in lowered:
        return "underlying market data unavailable"
    if "deferred: construction deadline" in lowered:
        return "deep construction deferred for agent time"
    if "scheduled deep-analysis queue" in lowered:
        return "scheduled for rotating deep analysis"
    if "deadline" in lowered or "timed out" in lowered or "timeout" in lowered:
        return "agent/provider deadline exceeded"
    if "final reviewer" in lowered:
        return "final reviewer rejected candidate"
    if "catalyst validator" in lowered:
        return "catalyst validation rejected candidate"
    return reason


def _record_health(conn, job_name: str, started: datetime, result: dict[str, Any]) -> None:
    """`_run_routine` only tracks pre_market/mid_session/post_close in
    scheduler_job_health — these two jobs never run through it, so
    discovery-status would otherwise never show them."""
    duration_ms = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
    finished_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        db.upsert_scheduler_job_health(conn, job_name, {
            "last_started_at": started.isoformat(timespec="seconds"),
            "last_success_at": finished_iso if result["ok"] else None,
            "last_failure_at": None if result["ok"] else finished_iso,
            "last_error": result.get("error"),
            "tickers_scanned": result["tickers_scanned"],
            "candidates_found": result["candidates_built"],
            "agent_calls": result["agent_calls"],
            "telegram_sends": result["telegram_sends"],
            "duration_ms": duration_ms,
            "metadata": {
                "ready": len(result["ready"]), "watched": len(result["watched"]),
                "warm_watched": len(result.get("warm_watched") or []),
                "queued": len(result["queued"]), "rejected": len(result["rejected"]),
                "data_blocked": len(result["data_blocked"]),
                "news_items": result.get("news_items", 0),
                "news_reviews": result.get("news_reviews", 0),
                "intraday_snapshots": result.get("intraday_snapshots", 0),
                "intraday_provider": result.get("intraday_provider"),
                "quote_coverage_deferred": result.get("quote_coverage_deferred", 0),
                "web_research_calls": result.get("web_research_calls", 0),
                "web_pages_reviewed": result.get("web_pages_reviewed", 0),
                "web_evidence_added": result.get("web_evidence_added", 0),
                "news_gate": result.get("news_gate"),
                "agent_pipeline_status": result.get("agent_pipeline_status"),
                "agent_deadline_exceeded": bool(result.get("agent_deadline_exceeded")),
                "runtime_deadline_exceeded": bool(result.get("runtime_deadline_exceeded")),
                "skipped_stages": result.get("skipped_stages") or [],
                "deferred_review": len(result.get("deferred_review") or []),
                "rejection_reason_counts": _audit_payload(result).get(
                    "rejection_reason_counts", {}
                ),
                "stage_durations_ms": result.get("stage_durations_ms", {}),
            },
        })
    except Exception:
        log.exception("[%s] scheduler_job_health write failed", job_name)


def _stage(result: dict[str, Any], name: str, started: float) -> None:
    result.setdefault("stage_durations_ms", {})[name] = round(
        (time.perf_counter() - started) * 1000
    )


def _apply_intraday_context(cfg, conn, quotes: dict[str, Any], tickers: list[str], *,
                            job_name: str, now: datetime) -> dict[str, Any]:
    """Overlay fresh session prices before any Momentum score is built."""
    try:
        if job_name == OPENING:
            response = intraday_data.fetch_snapshots(cfg, tickers, now=now)
            snapshots = list(response.get("snapshots") or [])
        else:
            rows = intraday_data.fetch_extended_hours_quotes(cfg, tickers)
            snapshots = list(rows.values())
            response = {
                "status": "ok" if snapshots else "empty",
                "provider": "yfinance_extended_hours", "error": None,
            }
        for snapshot in snapshots:
            ticker = str(snapshot.get("ticker") or "").upper()
            if not ticker:
                continue
            if ticker not in quotes:
                quotes[ticker] = Quote(ticker=ticker, ok=True)
            data_quality.apply_intraday_snapshot(quotes[ticker], snapshot, now=now)
        ages = [
            data_quality.age_minutes(row.get("as_of"), now=now) for row in snapshots
        ]
        ages = [age for age in ages if age is not None]
        db.upsert_source_health(
            conn, source=f"{job_name}_intraday_market_data",
            status=str(response.get("status") or "error"),
            data_as_of=max(
                (row.get("as_of") for row in snapshots if row.get("as_of")),
                default=None,
            ),
            age_minutes=min(ages) if ages else None,
            error=response.get("error"),
            metadata={
                "provider": response.get("provider"),
                "requested": len(tickers), "snapshots": len(snapshots),
            },
        )
        return {
            "status": response.get("status"), "provider": response.get("provider"),
            "snapshots": len(snapshots), "error": response.get("error"),
        }
    except Exception as exc:
        log.exception("[%s] intraday refresh failed", job_name)
        db.upsert_source_health(
            conn, source=f"{job_name}_intraday_market_data", status="error",
            error=str(exc), metadata={"requested": len(tickers), "snapshots": 0},
        )
        return {"status": "error", "provider": None, "snapshots": 0, "error": str(exc)}


def _apply_mexc_offsession_discovery(cfg, candidates: list[Any], *,
                                     now: datetime) -> tuple[list[Any], dict[str, Any]]:
    """Legacy contract-OHLC discovery bridge, disabled by source policy.

    This is an off-session discovery bridge, not a second scoring engine. It
    operates only on the already selected full-universe candidates, requires a
    fresh two-sided MEXC execution quote, and creates a conditional watch only.
    The existing Armed Watch monitor rebuilds and validates the plan again
    before it can emit a distinct MEXC SPEC ENTRY READY alert.
    """
    if (getattr(cfg, "mexc_stock_futures_cfg", {}) or {}).get(
        "analysis_source_policy", "external_underlying_only"
    ) == "external_underlying_only":
        return [], {"status": "external_underlying_required", "attempted": 0,
                    "watch_candidates": 0, "data_blocked": [], "setups": {}}
    output: list[Any] = []
    diagnostics: dict[str, Any] = {
        "attempted": 0, "watch_candidates": 0, "data_blocked": [], "setups": {},
        "deferred": [],
        "analysis_policy": mexc_stock_futures.OFFSESSION_ANALYSIS_POLICY,
    }
    min_rr = float((cfg.speculative_cfg.get("trade_construction", {}) or {}).get(
        "min_rr_to_tp1", 1.2
    ))
    settings = (getattr(cfg, "mexc_stock_futures_cfg", {}) or {}).get(
        "offsession_spec", {}
    ) or {}
    mexc_candidates = [
        (signal, str(getattr(signal, "ticker", "")).upper(), _signal_direction(signal))
        for signal in candidates
        if mexc_stock_futures.is_mexc_stock_future(str(getattr(signal, "ticker", "")).upper())
    ]

    # Every first-pass candidate gets a native structure check.  These calls
    # are independent network reads, so bounded parallelism prevents a large
    # discovery set from turning the scheduled job into a serial timeout.
    # The worker count is a transport budget, never an idea quota.
    max_workers = max(int(settings.get("max_parallel_requests", 4) or 4), 1)
    evidence: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

    def _native_evidence(ticker: str, direction: str) -> tuple[dict[str, Any], dict[str, Any]]:
        return (
            mexc_stock_futures.fetch_offsession_market_quality(cfg, ticker, now=now),
            mexc_stock_futures.build_offsession_breakout_setup(
                cfg, ticker, now=now, direction=direction,
            ),
        )

    if max_workers == 1 or len(mexc_candidates) < 2:
        for _signal, ticker, direction in mexc_candidates:
            try:
                evidence[ticker] = _native_evidence(ticker, direction)
            except Exception as exc:
                evidence[ticker] = (
                    {"status": "UNAVAILABLE", "activation_allowed": False,
                     "reasons": [f"MEXC off-session quote failed: {exc}"]},
                    {"status": "UNAVAILABLE", "ready": False,
                     "reasons": [f"MEXC off-session structure failed: {exc}"]},
                )
    else:
        native_deadline_seconds = max(float(settings.get(
            "native_discovery_deadline_seconds", 75
        ) or 75), 1.0)
        executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="mexc-native")
        try:
            submitted = {
                executor.submit(_native_evidence, ticker, direction): ticker
                for _signal, ticker, direction in mexc_candidates
            }
            completed, pending = wait(submitted, timeout=native_deadline_seconds)
            for future in completed:
                ticker = submitted[future]
                try:
                    evidence[ticker] = future.result()
                except Exception as exc:
                    evidence[ticker] = (
                        {"status": "UNAVAILABLE", "activation_allowed": False,
                         "reasons": [f"MEXC off-session quote failed: {exc}"]},
                        {"status": "UNAVAILABLE", "ready": False,
                         "reasons": [f"MEXC off-session structure failed: {exc}"]},
                    )
            for future in pending:
                ticker = submitted[future]
                future.cancel()
                diagnostics["deferred"].append({
                    "ticker": ticker,
                    "stage": "mexc_native_discovery",
                    "reason": (
                        "MEXC native 15m/1h research exceeded the per-run "
                        f"{native_deadline_seconds:g}s budget"
                    ),
                })
        finally:
            # A public endpoint may still be unwinding a bounded request. Do
            # not wait for it and let it delay news/agent routing; no result
            # from an unfinished future is ever used as trading evidence.
            executor.shutdown(wait=False, cancel_futures=True)
    deferred_tickers = {str(item["ticker"]).upper() for item in diagnostics["deferred"]}
    for signal in candidates:
        ticker = str(getattr(signal, "ticker", "")).upper()
        if not mexc_stock_futures.is_mexc_stock_future(ticker):
            output.append(signal)
            continue
        diagnostics["attempted"] += 1
        if ticker in deferred_tickers:
            diagnostics["setups"][ticker] = {
                "quality_status": "DEFERRED",
                "setup_status": "DEFERRED",
                "ready": False,
                "reasons": ["MEXC native research deferred within its run budget"],
            }
            continue
        direction = _signal_direction(signal)
        quality, setup = evidence.get(ticker, (
            {"status": "UNAVAILABLE", "activation_allowed": False,
             "reasons": ["MEXC off-session quote was not collected"]},
            {"status": "UNAVAILABLE", "ready": False,
             "reasons": ["MEXC off-session structure was not collected"]},
        ))
        details = signal.ai_review_details
        details["mexc_offsession_discovery"] = {
            "market_quality": quality,
            "setup": setup,
            "checked_at": now.isoformat(timespec="seconds"),
        }
        diagnostics["setups"][ticker] = {
            "quality_status": quality.get("status"), "setup_status": setup.get("status"),
            "ready": bool(setup.get("ready")), "reasons": list(
                quality.get("reasons") or setup.get("reasons") or []
            ),
        }
        if not quality.get("activation_allowed", False):
            reason = "MEXC execution preflight unavailable: " + "; ".join(
                quality.get("reasons") or [str(quality.get("status") or "UNAVAILABLE")]
            )
            diagnostics["data_blocked"].append({"ticker": ticker, "reason": reason})
            continue
        if str(setup.get("status") or "").upper() == "UNAVAILABLE":
            reason = "MEXC off-session structure unavailable: " + "; ".join(
                setup.get("reasons") or ["MEXC 15m/1h data unavailable"]
            )
            diagnostics["data_blocked"].append({"ticker": ticker, "reason": reason})
            continue
        trigger_level = setup.get("trigger_level") or (
            setup.get("breakout_level")
            if direction == "long" else setup.get("breakdown_level")
        )
        plan = mexc_stock_futures.build_offsession_trade_plan(
            cfg, setup, entry_price=trigger_level, direction=direction,
        )
        if not plan.get("valid"):
            diagnostics["data_blocked"].append({
                "ticker": ticker,
                "reason": str(plan.get("reason") or "MEXC structural plan unavailable"),
            })
            continue
        entry = float(plan["entry"])
        stop = float(plan["stop"])
        targets = [float(plan["tp1"]), float(plan["tp2"])]
        tiers = {"confirmation": entry}
        rr = speculative_data_quality.reward_risk_by_tier(
            tiers, stop, targets, min_rr=min_rr, direction=direction,
        )
        if rr.get("confirmation", {}).get("status") != speculative_data_quality.PASS:
            diagnostics["data_blocked"].append({
                "ticker": ticker,
                "reason": "MEXC structural plan does not clear the configured reward/risk floor",
            })
            continue
        if str(getattr(signal, "setup_regime_compatibility", "COMPATIBLE")).upper() == "BLOCKED":
            diagnostics["data_blocked"].append({
                "ticker": ticker,
                "reason": "MEXC structure is incompatible with the current market regime",
            })
            continue
        # Fresh MEXC contract data is now the explicit off-session price and
        # structure source. It replaces only the stale external 5m bundle;
        # event, agent, portfolio and global-risk gates run afterwards.
        signal.entry_price = round(entry, 4)
        signal.entry_tiers = tiers
        signal.stop_price = round(stop, 4)
        signal.target_prices = [round(value, 4) for value in targets]
        signal.reward_risk_by_tier = rr
        signal.reward_risk = {
            "ratio_tp1": float(rr["confirmation"].get("rr_tp1") or 0.0),
            "risk_pct": round(abs(entry - stop) / max(abs(entry), 1e-12) * 100.0, 2),
        }
        signal.target_source = "STRUCTURE"
        signal.execution_quality = quality
        signal.data_source = "mexc_offsession_15m_1h"
        signal.data_timestamp = setup.get("last_closed_at")
        signal.data_age_seconds = float(setup.get("bar_age_minutes") or 0.0) * 60.0
        signal.market_session = "MEXC_OFFSESSION"
        signal.data_freshness = "FRESH"
        signal.data_conflict = None
        signal.signal_status = "READY"
        signal.precision_allowed = True
        signal.activation_allowed = True
        # The provisional 55 ceiling prevents an unchecked external-daily
        # idea from reaching Telegram. Fresh venue quote, closed bars,
        # directional structure and R:R now passed, so restore only its
        # bounded deterministic score before agents can reduce confidence.
        signal.confidence = round(min(float(signal.score), 75.0), 1)
        signal.setup_type = "MEXC Off-session Breakout"
        signal.action = "armed_watch"
        signal.urgency = "Watch"
        details["trade_construction"] = {
            "source": plan["source"], "direction": direction,
            "delivery": "armed_watch",
            "delivery_reason": "; ".join(setup.get("reasons") or [
                "await two closed MEXC 15m breakout candles"
            ]),
            "direct_entry_valid": False,
        }
        details.setdefault("decision_trace", {}).update({
            "mexc_offsession_discovery": "APPLIED",
            "external_intraday_replaced": bool(
                (details.get("intraday_setup_v2") or {}).get("offsession_discovery_required")
            ),
        })
        output.append(signal)
        diagnostics["watch_candidates"] += 1
    return output, diagnostics


def _queue_capacity_blocked(cfg, conn, audit: list[dict[str, Any]], *, job_name: str,
                            now_et: datetime, now_iso: str, rt_cfg: dict[str, Any],
                            result: dict[str, Any]) -> None:
    """A ticker that hit speculative.check_add()'s sleeve-wide caps never
    became a TradeSignal — only the audit trail records it. Queue it so a
    genuinely good setup isn't silently lost just because the sleeve is
    already full; both jobs re-scan the full universe every run, so this
    gets a fair re-check once capacity frees up."""
    expiry_hours = float(rt_cfg.get("qualified_queue_expiry_hours", 48))
    expires_at = (now_et + timedelta(hours=expiry_hours)).isoformat(timespec="seconds")
    open_tickers = sorted({
        str(row["ticker"]).upper()
        for row in db.armed_watches(conn, status=["WATCHING", "ACTIVE"])
        if str(row["mode"]).lower() == "speculative"
    })
    for record in audit:
        reason = str(record.get("rejected_reason") or "")
        if not any(marker in reason for marker in _CAPACITY_REASON_MARKERS):
            continue
        ticker = str(record["ticker"]).upper()
        sector = cfg.sector_of(ticker)
        try:
            entry_id, is_new = db.upsert_mexc_spec_qualified_queue(conn, {
                "ticker": ticker, "mode": "speculative", "setup_type": "mexc_spec_capacity",
                "sector": sector, "source_job": job_name,
                "updated_at": now_iso, "expires_at": expires_at,
                "reason": reason, "occupying_tickers": open_tickers,
                "catalyst_summary": None, "payload": record.get("features"),
            })
            result["queued"].append({"ticker": ticker, "reason": reason, "kind": "capacity"})
        except Exception:
            log.exception("[%s] qualified-queue upsert failed for %s (capacity)", job_name, ticker)


def _classify_universe_news(cfg, conn, run_id: int | None, job_name: str,
                            universe_rows: list[Any],
                            contract_tickers: list[str], *,
                            material_only: bool = False,
                            deadline_seconds: float | None = None) -> tuple[
                                list[dict[str, Any]], int, int, dict[str, Any]
                            ]:
    """Fetch news by listed underlying before technical selection.

    Provider rate limits/caches remain intact, but editorial candidate quotas
    do not: every returned headline is classified in bounded payload batches
    and then aliased to its executable MEXC contract.
    """
    tickers = sorted({
        str(row["underlying_ticker"]).upper()
        for row in universe_rows if row["underlying_ticker"]
    })
    if not tickers:
        return [], 0, 0, {
            "status": "UNAVAILABLE", "complete": False,
            "reason": "no underlying tickers available for event check",
        }
    provider_status: dict[str, dict[str, Any]] = {}
    configured_deadline = float(cfg.mexc_spec_routine_cfg.get(
        "news_stage_deadline_seconds", 120
    ))
    bounded_deadline = min(configured_deadline, deadline_seconds) \
        if deadline_seconds is not None else configured_deadline
    news_deadline_at = time.perf_counter() + max(bounded_deadline, 0.0)
    # A semantic classification that cannot receive time is useless. Reserve
    # a bounded final window for it and give the source collectors only the
    # earlier portion of the news-stage budget.
    classifier_reserve = min(
        max(float(cfg.mexc_spec_routine_cfg.get(
            "news_classifier_min_reserve_seconds", 45
        )), 10.0),
        max(bounded_deadline - 5.0, 0.0),
    )
    source_budget = max(bounded_deadline - classifier_reserve, 0.0)
    fetch_failed = False
    try:
        securities = []
        for ticker in tickers:
            identity = db.global_discovery_security(conn, ticker) or {}
            securities.append({
                "ticker": ticker,
                "symbol": ticker,
                "name": (
                    identity.get("company_name") or identity.get("issuer_name")
                    or identity.get("name") or ticker
                ),
                "country": identity.get("country"),
                "exchange": identity.get("exchange"),
                "security_type": identity.get("security_type") or "equity",
            })
        news_cfg = (
            {**cfg.news_cfg, "top_n": max(int(cfg.news_cfg.get("top_n", 35)), len(tickers))}
            if material_only else cfg.news_cfg
        )
        items = news.run_pipeline(
            news_cfg, tickers, set(), set(),
            sector_of=cfg.sector_of, finnhub_api_key=cfg.finnhub_api_key,
            alpaca_cfg=cfg,
            provider_status=provider_status, securities=securities,
            deadline_seconds=source_budget,
        )
        # Explicit ticker mentions from the Telegram listener are discovery
        # hints. They enter the same classifier payload for traceability, but
        # cannot establish a capital-relevant event without independent
        # official/trusted confirmation in the event gate.
        try:
            telegram_hints = macro_watch.opportunity_news_documents(
                conn, now=datetime.now(timezone.utc),
                lookback_minutes=int(cfg.macro_watch_cfg.get(
                    "opportunity_lookback_minutes", 180
                )),
            )
        except Exception:
            log.exception("[%s] Telegram speculative hint lookup failed", job_name)
            telegram_hints = []
        known_underlyings = set(tickers)
        telegram_items = [
            news.NewsItem(
                ticker=str(item.get("ticker") or "").upper(),
                headline=str(item.get("headline") or ""),
                url=str(item.get("url") or ""),
                source=str(item.get("source") or "Telegram"),
                published_at=str(item.get("published_at") or ""),
                source_tier="hint", ingest_provider="telegram_mtproto",
                freshness_status=str(item.get("freshness_status") or "fresh"),
                age_minutes=data_quality.age_minutes(item.get("published_at")),
            )
            for item in telegram_hints
            if str(item.get("ticker") or "").upper() in known_underlyings
            and str(item.get("headline") or "").strip()
        ]
        if telegram_items:
            items = news.dedupe([*items, *telegram_items])
        news.persist_provider_health(conn, provider_status)
        active_states = [
            str(state.get("status") or "").lower()
            for state in provider_status.values()
            if str(state.get("status") or "").lower() != "disabled"
        ]
        if active_states and not any(
            state in {"ok", "no_items", "empty"} for state in active_states
        ):
            fetch_failed = True
    except Exception:
        log.exception("[%s] news fetch failed; continuing without fresh headlines", job_name)
        items = []
        fetch_failed = True
    news_items = [item.as_dict() for item in items]
    triaged_noise = 0
    if material_only:
        from services import speculative_swing
        news_items, counts = speculative_swing._triage_swing_news(news_items, cfg.news_cfg)
        triaged_noise = sum(row["noise"] for row in counts.values())
    remaining_for_classifier = max(news_deadline_at - time.perf_counter(), 0.0)
    if remaining_for_classifier <= 0:
        return [], 0, len(news_items), {
            "status": (
                "PROVIDER_UNAVAILABLE" if fetch_failed
                else "CLASSIFICATION_INCOMPLETE"
            ), "complete": False, "fetch_failed": fetch_failed,
            "reason": "MEXC routine deadline reached before news classification",
            "deadline_exceeded": True, "items": len(news_items),
            "triaged_noise": triaged_noise,
            "providers": provider_status,
        }
    classification_started = time.perf_counter()
    result = agents.classify_news(
        cfg, conn, run_id=run_id, job_name=job_name, news_items=news_items,
        process_all=True,
        request_timeout_seconds=float(cfg.mexc_spec_routine_cfg.get(
            "news_agent_request_timeout_seconds", 25
        )),
        deadline_seconds=remaining_for_classifier,
        max_timeout_failures=int(cfg.mexc_spec_routine_cfg.get(
            "news_agent_max_timeout_failures", 2
        )),
    )
    reviews = list(result.get("reviews") or [])
    calls = int(result.get("calls") or 0)
    timeout_failures = int(result.get("timeout_failures") or 0)
    deadline_exceeded = bool(result.get("deadline_exceeded"))
    circuit_open = bool(result.get("circuit_open"))
    recovery_attempts: list[dict[str, Any]] = []

    source_counts = Counter(str(item.get("ticker") or "").upper() for item in news_items)

    def _headline_key(item: dict[str, Any]) -> tuple[str, str]:
        ticker = str(item.get("ticker") or "").upper()
        # The classifier response preserves the source URL but does not carry
        # the headline verbatim. Prefer that stable source identity.
        return (ticker, str(item.get("url") or item.get("headline") or ""))

    def _reviewed_keys(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
        keys = {_headline_key(item) for item in rows if _headline_key(item)[1]}
        # Lightweight test/legacy providers may return only a ticker. Treat it
        # as a review only where there was exactly one requested headline, so
        # a missing identifier can never hide multiple unreviewed stories.
        anonymous_tickers = {
            str(item.get("ticker") or "").upper() for item in rows
            if not _headline_key(item)[1]
        }
        for item in news_items:
            ticker = str(item.get("ticker") or "").upper()
            if ticker in anonymous_tickers and source_counts[ticker] == 1:
                keys.add(_headline_key(item))
        return keys

    # A single timed-out classifier batch is an infrastructure fault, not a
    # conclusion about the ticker. Retry only still-unreviewed headlines in a
    # bounded, smaller payload before declaring the news gate unresolved.
    recovery_rounds = max(int(cfg.mexc_spec_routine_cfg.get(
        "news_classifier_recovery_rounds", 1
    )), 0)
    recovery_limit = max(int(cfg.mexc_spec_routine_cfg.get(
        "news_classifier_recovery_max_items", 12
    )), 1)
    reviewed_keys = _reviewed_keys(reviews)
    for attempt in range(recovery_rounds):
        unresolved_items = [
            item for item in news_items if _headline_key(item) not in reviewed_keys
        ]
        if not unresolved_items:
            break
        retry_items = unresolved_items[:recovery_limit]
        remaining = max(bounded_deadline - (time.perf_counter() - classification_started), 0.0)
        if remaining is not None and remaining <= 0:
            break
        retry = agents.classify_news(
            cfg, conn, run_id=run_id, job_name=f"{job_name}:news_recovery",
            news_items=retry_items, process_all=True,
            request_timeout_seconds=float(cfg.mexc_spec_routine_cfg.get(
                "news_agent_recovery_timeout_seconds", 15
            )),
            deadline_seconds=remaining,
            max_timeout_failures=1,
        )
        retry_reviews = list(retry.get("reviews") or [])
        reviews.extend(retry_reviews)
        reviewed_keys.update(_reviewed_keys(retry_reviews))
        calls += int(retry.get("calls") or 0)
        timeout_failures += int(retry.get("timeout_failures") or 0)
        deadline_exceeded = bool(deadline_exceeded or retry.get("deadline_exceeded"))
        circuit_open = bool(circuit_open or retry.get("circuit_open"))
        recovery_attempts.append({
            "attempt": attempt + 1, "items": len(retry_items),
            "reviews": len(retry_reviews), "status": retry.get("status"),
            "timeout_failures": int(retry.get("timeout_failures") or 0),
        })

    unresolved_items = [
        item for item in news_items if _headline_key(item) not in reviewed_keys
    ]
    unresolved_by_ticker: dict[str, list[dict[str, Any]]] = {}
    for item in unresolved_items:
        ticker = str(item.get("ticker") or "").upper()
        if not ticker:
            continue
        unresolved_by_ticker.setdefault(ticker, []).append({
            key: item.get(key) for key in (
                "ticker", "headline", "source", "source_tier", "url", "published_at",
            ) if item.get(key) is not None
        })
    reviews = mexc_stock_futures.alias_underlying_news(cfg, conn, contract_tickers, reviews)
    classification_status = str(result.get("status") or "").lower()
    unresolved = sorted(unresolved_by_ticker)
    if recovery_attempts and not unresolved and any(
            int(attempt.get("reviews") or 0) > 0 for attempt in recovery_attempts):
        classification_status = "recovered"
    complete = bool(
        not fetch_failed and not unresolved and (
            not news_items or classification_status in {
                "applied", "cached", "no_items", "ok", "recovered"
            }
            or bool(reviews)
        )
    )
    gate = {
        "status": (
            "CHECKED" if complete else
            "PROVIDER_UNAVAILABLE" if fetch_failed else
            "CLASSIFICATION_INCOMPLETE"
        ),
        "complete": complete,
        "fetch_failed": fetch_failed,
        "classification_status": classification_status or (
            "no_items" if not news_items and not fetch_failed else "unknown"
        ),
        "unresolved_tickers": unresolved,
        "deadline_exceeded": deadline_exceeded,
        "timeout_failures": timeout_failures,
        "circuit_open": circuit_open,
        "elapsed_ms": result.get("elapsed_ms"),
        "providers": provider_status,
        "checked_underlyings": len(tickers),
        "items": len(news_items),
        "triaged_noise": triaged_noise,
        "recovery_attempts": recovery_attempts,
        "unresolved_items_by_ticker": unresolved_by_ticker,
    }
    return reviews, calls, len(news_items), gate


def _event_features_from_news(
        reviews: list[dict[str, Any]], *,
        strict_confirmation: bool = False) -> dict[str, dict[str, Any]]:
    blocked_types = {
        "bankruptcy", "recall", "dilution", "secondary_offering",
        "clinical_trial_setback", "fundamental_reset", "guidance_cut",
    }
    strength_rank = {"low": 1, "medium": 2, "high": 3}
    catalyst_rank = {"unknown": 0, "weak": 1, "medium": 2, "strong": 3}
    output: dict[str, dict[str, Any]] = {}
    for item in reviews:
        ticker = str(item.get("ticker") or "").upper()
        event_type = str(item.get("event_type") or "unknown").lower()
        strength = str(item.get("event_strength") or "low").lower()
        if (not ticker or event_type in {"noise", "unknown", "technical_setup"}
                or strength not in {"medium", "high"}):
            continue
        source_tier = str(item.get("source_tier") or "secondary").lower()
        sentiment = str(item.get("sentiment") or "unknown").lower()
        catalyst_quality = str(item.get("catalyst_quality") or "unknown").lower()
        already_priced_in = item.get("already_priced_in")
        priced_in = str(already_priced_in or "unknown").lower()
        red_flags = [str(value).lower() for value in (item.get("red_flags") or [])]
        indirect = any(
            phrase in flag for flag in red_flags for phrase in (
                "ticker mismatch", "not directly about", "does not explicitly name",
                "generic sector", "sector relevance", "inferred",
            )
        )
        trusted = (
            source_tier in {"official", "trusted", "tier_1", "tier_2"}
            if strict_confirmation else
            source_tier not in {"opinion", "social", "tier_4"}
        )
        verified_positive = bool(
            trusted
            and (not strict_confirmation or not indirect)
            and strength in {"medium", "high"}
            and sentiment == "positive"
            and catalyst_quality in {"medium", "strong"}
            and already_priced_in is not True
            and priced_in not in {"likely", "yes", "true"}
        )
        blocked = event_type in blocked_types
        candidate = {
            "event_type": event_type,
            "event_strength": strength,
            "material_event": True,
            "event_risk": "BLOCKED" if blocked else strength.upper(),
            "sentiment": sentiment,
            "catalyst_quality": catalyst_quality,
            "already_priced_in": already_priced_in,
            "published_at": item.get("published_at"),
            "source": item.get("source"),
            "source_tier": item.get("source_tier"),
            "scout_verified_catalyst": verified_positive,
            "red_flags": item.get("red_flags") or [],
            "analysis_ticker": item.get("analysis_ticker"),
        }
        current = output.get(ticker)
        source_rank = 2 if source_tier in {"official", "tier_1"} else \
            1 if source_tier in {"trusted", "tier_2"} else 0
        candidate_rank = (
            int(blocked), int(verified_positive) if strict_confirmation else 0,
            source_rank if strict_confirmation else 0,
            strength_rank.get(strength, 0), catalyst_rank.get(catalyst_quality, 0),
        )
        current_rank = (
            int(str(current.get("event_risk") or "").upper() == "BLOCKED"),
            int(bool(current.get("scout_verified_catalyst"))) if strict_confirmation else 0,
            (2 if str(current.get("source_tier") or "").lower() in {"official", "tier_1"}
             else 1 if str(current.get("source_tier") or "").lower() in {"trusted", "tier_2"}
             else 0) if strict_confirmation else 0,
            strength_rank.get(str(current.get("event_strength") or "").lower(), 0),
            catalyst_rank.get(str(current.get("catalyst_quality") or "").lower(), 0),
        ) if current else (-1, -1, -1, -1, -1)
        if candidate_rank > current_rank:
            output[ticker] = candidate
    return output


def _resolve_candidate_news_gap(cfg, conn, signal: Any, *,
                                news_gate: dict[str, Any]) -> dict[str, Any]:
    """Use one bounded public-web confirmation attempt for a timed-out ticker.

    The gateway is deliberately evidence-only here. A confirmed page without a
    completed event classification is *not* converted into a catalyst or an
    entry. It simply records what was checked and gives the caller an explicit
    NEWS_RESEARCH_UNRESOLVED state instead of silently treating the gap as a
    clean event check.
    """
    underlying = str(getattr(signal, "analysis_ticker", None) or signal.ticker).upper()
    raw = list((news_gate.get("unresolved_items_by_ticker") or {}).get(underlying) or [])
    if not raw:
        return {
            "status": "NEWS_RESEARCH_UNRESOLVED",
            "reason": "news classification was incomplete and no candidate-specific headline was retained",
            "web_research_calls": 0, "pages_reviewed": 0, "evidence_added": 0,
        }
    maximum = max(int(cfg.mexc_spec_routine_cfg.get(
        "candidate_news_web_fallback_max_headlines", 1
    )), 1)
    from services import web_research_gateway
    resolver = web_research_gateway.gateway(cfg, conn)
    attempts: list[dict[str, Any]] = []
    web_calls = pages = evidence = 0
    for item in raw[:maximum]:
        hint = str(item.get("headline") or "").strip()
        if not hint:
            continue
        try:
            resolved = resolver.confirm_event(
                underlying, hint, requester="mexc_spec_news_timeout_fallback",
            )
        except Exception as exc:
            attempts.append({"headline": hint, "status": "ERROR", "reason": str(exc)})
            continue
        confirmation = dict(resolved.get("event_confirmation") or {})
        attempts.append({
            "headline": hint, "source": item.get("url"),
            "status": confirmation.get("status") or resolved.get("status"),
            "sources": confirmation.get("sources") or [],
        })
        web_calls += int(resolved.get("web_research_calls") or 0)
        pages += int(resolved.get("pages_reviewed") or 0)
        evidence += len(resolved.get("evidence") or [])
    confirmed = any(str(row.get("status") or "") == "EVENT_CONFIRMED" for row in attempts)
    detail = "confirmed source requires event reclassification" if confirmed else \
        "bounded public-web confirmation did not resolve the event classification"
    return {
        "status": "NEWS_RESEARCH_UNRESOLVED", "reason": detail,
        "attempts": attempts, "web_research_calls": web_calls,
        "pages_reviewed": pages, "evidence_added": evidence,
    }


def _run_agent_funnel(cfg, conn, *, run_id: int | None, job_name: str,
                      candidates: list[Any], news_reviews: list[dict[str, Any]],
                      news_gate: dict[str, Any] | None = None,
                      quotes: dict[str, Any], report: dict[str, Any],
                      deadline_at: float | None = None
                      ) -> tuple[list[Any], dict[str, Any]]:
    """Complete research and final review together before taking the next batch."""
    batch_size = max(int(cfg.mexc_spec_routine_cfg.get("agent_batch_size", 2)), 1)
    ranked = sorted(candidates, key=lambda signal: -float(signal.score))
    reviewed: list[Any] = []
    summary: dict[str, Any] = {
        "calls": 0, "web_research_calls": 0, "web_pages_reviewed": 0,
        "web_evidence_added": 0, "filtered": [], "deferred_review": [],
        "pipeline_status": "empty", "deadline_exceeded": False,
    }
    for start in range(0, len(ranked), batch_size):
        if deadline_at is not None and time.perf_counter() >= deadline_at:
            summary["deadline_exceeded"] = True
            summary["deferred_review"].extend({
                "ticker": signal.ticker, "stage": "agent_funnel",
                "reason": "MEXC routine deadline reached before agent review",
            } for signal in ranked[start:])
            break
        chunk = ranked[start:start + batch_size]
        kept, outcome = _run_agent_funnel_batch(
            cfg, conn, run_id=run_id, job_name=job_name,
            candidates=chunk, news_reviews=news_reviews, news_gate=news_gate,
            quotes=quotes, report=report, deadline_at=deadline_at,
        )
        reviewed.extend(kept)
        for key in ("calls", "web_research_calls", "web_pages_reviewed", "web_evidence_added"):
            summary[key] += int(outcome.get(key) or 0)
        for key in ("filtered", "deferred_review"):
            summary[key].extend(outcome.get(key) or [])
        summary["deadline_exceeded"] = bool(
            summary["deadline_exceeded"] or outcome.get("deadline_exceeded")
        )
        if outcome.get("resource_exhausted") or outcome.get("deadline_exceeded"):
            reason = (
                "agent budget or credentials unavailable before review"
                if outcome.get("resource_exhausted") else
                "MEXC routine deadline reached before agent review"
            )
            summary["deferred_review"].extend({
                "ticker": signal.ticker, "stage": "agent_funnel", "reason": reason,
            } for signal in ranked[start + batch_size:])
            break
    summary["pipeline_status"] = (
        "applied" if reviewed and not summary["deferred_review"] else
        "partial" if summary["deferred_review"] else "empty"
    )
    return reviewed, summary


def _run_agent_funnel_batch(cfg, conn, *, run_id: int | None, job_name: str,
                      candidates: list[Any], news_reviews: list[dict[str, Any]],
                      news_gate: dict[str, Any] | None = None,
                      quotes: dict[str, Any],
                      report: dict[str, Any], deadline_at: float | None = None
                      ) -> tuple[list[Any], dict[str, Any]]:
    """Calls the four existing agents directly — never
    agents.review_candidates() (see module docstring). Mirrors that
    function's own stage sequence for research_agent/
    speculative_catalyst_validator/signal_review_agent, minus every
    CORE/Opportunity-only stage (core_allocation_review,
    opportunity_catalyst_valuation, opportunity_timing,
    mandatory_news_gate) and minus the final select_final_signals trim."""
    if not candidates:
        return candidates, {
            "calls": 0, "web_research_calls": 0,
            "web_pages_reviewed": 0, "web_evidence_added": 0,
        }
    runner = AgentRunner(cfg, conn, run_id=run_id, job_name=job_name)
    started = time.perf_counter()
    settings = cfg.mexc_spec_routine_cfg
    configured_deadline = max(float(settings.get("agent_deadline_seconds", 300)), 1.0)
    if deadline_at is not None:
        configured_deadline = min(configured_deadline, max(deadline_at - started, 0.0))
    if configured_deadline <= 0:
        return [], {
            "calls": 0, "web_research_calls": 0, "web_pages_reviewed": 0,
            "web_evidence_added": 0, "filtered": [],
            "deferred_review": [
                {"ticker": signal.ticker, "stage": "agent_funnel",
                 "reason": "MEXC routine deadline reached before agent review"}
                for signal in candidates
            ],
            "pipeline_status": "deadline_exceeded", "deadline_exceeded": True,
        }
    deadline_seconds = configured_deadline
    final_reserve = min(
        max(float(settings.get("final_review_reserve_seconds", 90)), 30.0),
        deadline_seconds / 2,
    )
    research_deadline = started + deadline_seconds - final_reserve
    calls = 0
    filtered: list[dict[str, Any]] = []
    deferred_review: list[dict[str, Any]] = []
    briefs: dict[tuple[str, str], dict[str, Any]] = {}
    fallback_web_calls = fallback_pages = fallback_evidence = 0
    fallback_limit = max(int(settings.get("candidate_news_web_fallback_max_tickers", 3)), 0)
    fallback_used = 0

    news_gate = dict(news_gate or {})
    unresolved_news = {
        str(value).upper() for value in news_gate.get("unresolved_tickers") or []
    }
    current: list[Any] = []
    event_candidates: list[Any] = []
    for signal in candidates:
        details = signal.ai_review_details
        lane = str(details.get("spec_lane") or "").upper()
        underlying = str(signal.analysis_ticker or signal.ticker).upper()
        globally_unavailable = bool(
            news_gate.get("fetch_failed")
            or (not news_gate.get("complete") and not unresolved_news)
        )
        ticker_unresolved = underlying in unresolved_news or signal.ticker.upper() in unresolved_news
        if globally_unavailable or ticker_unresolved:
            fallback = None
            if ticker_unresolved and fallback_used < fallback_limit:
                fallback = _resolve_candidate_news_gap(
                    cfg, conn, signal, news_gate=news_gate,
                )
                fallback_used += 1
                fallback_web_calls += int(fallback.get("web_research_calls") or 0)
                fallback_pages += int(fallback.get("pages_reviewed") or 0)
                fallback_evidence += int(fallback.get("evidence_added") or 0)
                details.setdefault("decision_trace", {})["news_timeout_fallback"] = fallback
            filtered.append({
                "ticker": signal.ticker, "stage": "event_risk_gate",
                "verdict": "data_blocked",
                "reason": "NEWS_RESEARCH_UNRESOLVED: " + str(
                    (fallback or {}).get("reason")
                    or "fresh event/news check was unavailable or incomplete"
                ),
            })
            continue
        is_event = lane == intraday_setup.EVENT_SPEC
        # Reuse the main routine's ticker-scoped event contract. A completed
        # full-universe news batch is not evidence that this MEXC underlying
        # was reviewed; candidate_news above exists precisely to close that
        # distinction before a direct entry can be armed.
        from services.routine import _candidate_event_check
        event_check = _candidate_event_check(
            signal,
            {
                "status": news_gate.get("classification_status"),
                "reviews": news_reviews,
                "unresolved_tickers": news_gate.get("unresolved_tickers") or [],
                "ticker_scoped_blank": bool(
                    news_gate.get("complete")
                    and str(news_gate.get("classification_status") or "").lower() == "no_items"
                ),
            },
            checked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        if is_event:
            event_check["status"] = "MATERIAL_EVENT_PRESENT"
            event_check["checked"] = True
            event_check["provenance"] = "EVENT_SPEC_CLASSIFICATION"
        event_check["classification_status"] = news_gate.get("classification_status")
        event_check["news_items"] = news_gate.get("items", 0)
        details["event_check"] = event_check
        details["require_explicit_event_check"] = True
        details.setdefault("decision_trace", {})["event_check"] = event_check
        current.append(signal)
        if is_event:
            event_candidates.append(signal)

    # Apply the same narrow, deterministic event-narrative precheck as the
    # main pipeline before buying a research brief. Technical or unclassified
    # candidates remain untouched; no candidate-count limit is involved.
    from services.agents.speculative_catalyst_validator import prefilter_candidates
    prechecked_current, precheck_outcomes = prefilter_candidates(cfg, current, news_reviews)
    if precheck_outcomes:
        prechecked_keys = {(signal.ticker.upper(), signal.mode) for signal in prechecked_current}
        for key, outcome in precheck_outcomes.items():
            filtered.append({
                "ticker": key[0], "stage": "speculative_catalyst_precheck",
                "verdict": outcome.get("verdict") or "reject",
                "reason": outcome.get("reason") or "event narrative precheck rejected candidate",
            })
        current = prechecked_current
        event_candidates = [
            signal for signal in event_candidates
            if (signal.ticker.upper(), signal.mode) in prechecked_keys
        ]

    if agents.active(cfg, "research_agent"):
        from services.agents.research_agent import research
        research_result = research(
            cfg, conn, runner, current, report, news_reviews, quotes,
            process_all=True,
            deadline_at=research_deadline,
            request_timeout_seconds=float(settings.get(
                "research_request_timeout_seconds", 30
            )),
            max_timeout_retries=int(settings.get(
                "research_timeout_recovery_calls", 1
            )),
        )
        briefs = research_result.get("briefs") or {}
        calls += int(research_result.get("calls") or 0)
    else:
        research_result = {}

    # A full-universe technical scan is deliberately high recall, but an
    # automatic user-facing watch is not.  Every surviving candidate needs a
    # ticker-specific research brief so a timeout cannot be mistaken for a
    # conclusion that there is no catalyst or event risk.  Missing briefs stay
    # in the run audit/deferred queue; they never become a Telegram watch.
    if bool(settings.get("require_research_brief_for_auto_watch", True)):
        researched_keys = set(briefs)
        missing_research = [
            signal for signal in current
            if (signal.ticker.upper(), signal.mode) not in researched_keys
        ]
        if missing_research:
            deferred_review.extend({
                "ticker": signal.ticker,
                "stage": "research_agent",
                "reason": "ticker-specific research brief did not complete before automatic watch routing",
            } for signal in missing_research)
            missing_keys = {
                (signal.ticker.upper(), signal.mode) for signal in missing_research
            }
            current = [
                signal for signal in current
                if (signal.ticker.upper(), signal.mode) not in missing_keys
            ]
            event_candidates = [
                signal for signal in event_candidates
                if (signal.ticker.upper(), signal.mode) not in missing_keys
            ]

    # Event-backed momentum must complete research before catalyst validation.
    researched_event: list[Any] = []
    for signal in event_candidates:
        key = (signal.ticker.upper(), signal.mode)
        if key in briefs:
            researched_event.append(signal)
        else:
            deferred_review.append({
                "ticker": signal.ticker,
                "stage": "research_agent",
                "reason": "event-backed candidate research did not complete before deadline",
            })
    event_keys = {(signal.ticker.upper(), signal.mode) for signal in event_candidates}
    missing_event_keys = event_keys - {
        (signal.ticker.upper(), signal.mode) for signal in researched_event
    }
    current = [
        signal for signal in current
        if (signal.ticker.upper(), signal.mode) not in missing_event_keys
    ]
    event_candidates = researched_event

    batch_size = max(int(settings.get("agent_batch_size", 2)), 1)
    final_review_outcomes: dict[tuple[str, str], dict[str, Any]] = {}
    final_review_resource_exhausted = False
    if agents.active(cfg, "speculative_catalyst_validator") and event_candidates:
        from services.agents.speculative_catalyst_validator import validate
        # Chunking bounds payload size and preserves the global deadline. The
        # validator itself has no hidden candidate-count cap.
        reviewed_all: list[Any] = []
        spec_debate: dict[tuple[str, str], dict[str, Any]] = {}
        catalyst_batch_size = min(batch_size, 3)
        for start in range(0, len(event_candidates), catalyst_batch_size):
            if time.perf_counter() >= started + deadline_seconds:
                deferred_review.extend({
                    "ticker": signal.ticker,
                    "stage": "speculative_catalyst_validator",
                    "reason": "agent deadline reached before catalyst validation",
                } for signal in event_candidates[start:])
                break
            chunk = event_candidates[start:start + catalyst_batch_size]
            reviewed_chunk, spec_result = validate(
                cfg, runner, chunk, report, news_reviews, briefs,
                request_timeout_seconds=float(settings.get(
                    "agent_request_timeout_seconds", 30
                )),
                deadline_at=started + deadline_seconds,
            )
            calls += int(spec_result.get("calls") or 0)
            outcomes = spec_result.get("outcomes") or {}
            unresolved = {
                str(ticker).upper()
                for ticker in spec_result.get("unresolved_tickers") or []
            }
            spec_debate.update(outcomes)
            kept_keys = {
                (signal.ticker.upper(), signal.mode) for signal in reviewed_chunk
            }
            for signal in chunk:
                key = (signal.ticker.upper(), signal.mode)
                if key in kept_keys:
                    continue
                if signal.ticker.upper() in unresolved:
                    continue
                outcome = outcomes.get(key) or {}
                filtered.append({
                    "ticker": signal.ticker,
                    "stage": "speculative_catalyst_validator",
                    "verdict": outcome.get("verdict") or "reject",
                    "reason": outcome.get("reason") or "candidate rejected by catalyst validator",
                })
            reviewed_all.extend(reviewed_chunk)
            deferred_review.extend({
                "ticker": ticker,
                "stage": "speculative_catalyst_validator",
                "reason": "catalyst validation did not complete before deadline",
            } for ticker in unresolved)
        rejected_event_keys = event_keys - {
            (signal.ticker.upper(), signal.mode) for signal in reviewed_all
        }
        current = [
            signal for signal in current
            if (signal.ticker.upper(), signal.mode) not in rejected_event_keys
        ]
    else:
        spec_debate = {}
        if event_candidates:
            blocked_keys = {
                (signal.ticker.upper(), signal.mode) for signal in event_candidates
            }
            deferred_review.extend({
                "ticker": signal.ticker,
                "stage": "speculative_catalyst_validator",
                "reason": "event-backed candidate catalyst validation unavailable",
            } for signal in event_candidates)
            current = [
                signal for signal in current
                if (signal.ticker.upper(), signal.mode) not in blocked_keys
            ]

    if agents.active(cfg, "signal_review_agent") and current:
        from services.agents.signal_review_agent import review_with_recovery
        reviewed_all = []
        applied_keys: set[tuple[str, str]] = set()
        for start in range(0, len(current), batch_size):
            if time.perf_counter() >= started + deadline_seconds:
                deferred_review.extend({
                    "ticker": signal.ticker,
                    "stage": "signal_review_agent",
                    "reason": "agent deadline reached before final review",
                } for signal in current[start:])
                break
            chunk = current[start:start + batch_size]
            chunk_debate = {
                key: value for key, value in spec_debate.items()
                if key[0] in {signal.ticker.upper() for signal in chunk}
            }
            reviewed_chunk, review_result = review_with_recovery(
                cfg, runner, chunk, report, news_reviews, briefs,
                spec_debate=chunk_debate,
                request_timeout_seconds=float(settings.get(
                    "agent_request_timeout_seconds", 30
                )),
                deadline_at=started + deadline_seconds,
                max_recovery_calls=int(settings.get("max_final_review_recovery_calls", 1)),
            )
            calls += int(review_result.get("calls") or 0)
            final_review_resource_exhausted = bool(
                final_review_resource_exhausted
                or review_result.get("status") in {"budget_exceeded", "missing_api_key"}
                or review_result.get("initial_status") in {"budget_exceeded", "missing_api_key"}
            )
            outcomes = review_result.get("outcomes") or {}
            final_review_outcomes.update(outcomes)
            unresolved = {
                str(ticker).upper() for ticker in review_result.get("unresolved_tickers") or []
            }
            applied_keys.update(
                (signal.ticker.upper(), signal.mode) for signal in reviewed_chunk
                if signal.ticker.upper() not in unresolved
                and (review_result.get("applied") or
                     (signal.ticker.upper(), signal.mode) in outcomes)
            )
            kept_keys = {
                (signal.ticker.upper(), signal.mode) for signal in reviewed_chunk
            }
            for signal in chunk:
                key = (signal.ticker.upper(), signal.mode)
                if key in kept_keys:
                    continue
                outcome = outcomes.get(key) or {}
                filtered.append({
                    "ticker": signal.ticker,
                    "stage": "signal_review_agent",
                    "verdict": outcome.get("verdict") or "reject",
                    "reason": outcome.get("reason") or "candidate rejected by final reviewer",
                })
            reviewed_all.extend(reviewed_chunk)
            if not review_result.get("applied"):
                unresolved.update(
                    signal.ticker.upper() for signal in chunk
                    if (signal.ticker.upper(), signal.mode) not in outcomes
                )
            for ticker in sorted(unresolved):
                deferred_review.append({
                    "ticker": ticker, "stage": "signal_review_agent",
                    "reason": "final structured review remained unresolved after per-ticker retry",
                })
        current = [
            signal for signal in reviewed_all
            if (signal.ticker.upper(), signal.mode) in applied_keys
        ]
    else:
        for signal in current:
            deferred_review.append({
                "ticker": signal.ticker, "stage": "signal_review_agent",
                "reason": "final reviewer unavailable",
            })
        current = []

    for signal in current:
        key = (signal.ticker.upper(), signal.mode)
        signal.ai_review_details.setdefault("decision_trace", {}).update({
            "run_id": run_id,
            "job_name": job_name,
            "final_action": signal.action,
            "agent_pipeline_status": "applied",
        })
        signal.ai_review_details["agent_activation_gate"] = {
            "final_review_applied": True,
            "final_verdict": (final_review_outcomes.get(key) or {}).get("verdict"),
            "catalyst_verdict": (spec_debate.get(key) or {}).get("verdict"),
            "event_check": signal.ai_review_details.get("event_check"),
        }
        # Applied only after the final reviewer and ticker-scoped event check.
        # It can downgrade an unexplained large move to an Armed Watch, never
        # turn an idea into a direct entry.
        trade_signals.apply_speculative_event_provenance_policy(cfg, signal)

    return current, {
        "calls": calls,
        "web_research_calls": (
            int(research_result.get("web_research_calls") or 0) + fallback_web_calls
        ),
        "web_pages_reviewed": (
            int(research_result.get("web_pages_reviewed") or 0) + fallback_pages
        ),
        "web_evidence_added": (
            int(research_result.get("web_evidence_added") or 0) + fallback_evidence
        ),
        "filtered": filtered,
        "deferred_review": deferred_review,
        "pipeline_status": (
            "applied" if current and not deferred_review else
            "partial" if deferred_review else "empty"
        ),
        "deadline_exceeded": bool(
            research_result.get("deadline_exceeded")
            or time.perf_counter() - started >= deadline_seconds
        ),
        "resource_exhausted": bool(
            research_result.get("stop_reason") in {"budget_exceeded", "missing_api_key"}
            or final_review_resource_exhausted
        ),
    }


def _warm_watch_candidates(candidates: list[Any], *, reviewed: list[Any],
                           funnel: dict[str, Any], minimum_score: float,
                           run_id: int | None, job_name: str) -> list[Any]:
    """Retain technically coherent ideas when research infrastructure lags.

    This is intentionally a one-way downgrade: a WARM watch can be observed
    and later refreshed, but its persisted activation contract records an
    incomplete event/agent state so no monitor can turn it into ENTRY READY.
    Explicit agent rejections and deterministic data/capacity blocks are not
    resurrected.
    """
    reviewed_keys = {
        (str(signal.ticker).upper(), str(signal.mode).lower()) for signal in reviewed
    }
    explicit_rejects = {
        (str(row.get("ticker") or "").upper(), "speculative")
        for row in (funnel.get("filtered") or [])
        if str(row.get("verdict") or "").lower() in {"reject", "veto"}
    }
    reasons_by_ticker: dict[str, list[str]] = {}
    for row in list(funnel.get("deferred_review") or []) + list(funnel.get("filtered") or []):
        ticker = str(row.get("ticker") or "").upper()
        reason = str(row.get("reason") or "").strip()
        if ticker and reason:
            reasons_by_ticker.setdefault(ticker, []).append(reason)

    warm: list[Any] = []
    for signal in candidates:
        ticker = str(getattr(signal, "ticker", "")).upper()
        key = (ticker, str(getattr(signal, "mode", "speculative")).lower())
        if key in reviewed_keys or key in explicit_rejects:
            continue
        if float(getattr(signal, "score", 0.0) or 0.0) < minimum_score:
            continue
        if str(getattr(signal, "action", "") or "").lower() == "data_blocked":
            continue
        if not getattr(signal, "entry_price", None) or not getattr(signal, "stop_price", None):
            continue
        if not list(getattr(signal, "target_prices", None) or []):
            continue
        details = getattr(signal, "ai_review_details", {}) or {}
        details["watch_stage"] = "WARM"
        details["require_explicit_event_check"] = True
        details["event_check"] = {
            "status": "PENDING_RESEARCH",
            "checked": False,
            "reason": "candidate retained while fresh event/agent review completes",
        }
        details.setdefault("decision_trace", {}).update({
            "run_id": run_id,
            "job_name": job_name,
            "final_action": "warm_watch",
            "agent_pipeline_status": "pending_warm_watch",
            "warm_watch_reasons": list(dict.fromkeys(reasons_by_ticker.get(ticker) or [
                "full event/agent review is pending",
            ]))[:4],
        })
        details.setdefault("trade_construction", {}).update({
            "delivery": "warm_watch",
            "direct_entry_valid": False,
            "delivery_reason": "technical structure observed; event and agent confirmation pending",
        })
        signal.ai_review_details = details
        signal.action = "watch"
        # A calendar/event block is preserved in the payload and activation
        # contract; the warm stage is allowed to persist it as a reference
        # rather than silently dropping the candidate.
        signal.activation_allowed = True
        warm.append(signal)
    return warm


def _route_candidate(cfg, conn, sig: Any, *, job_name: str, now_et: datetime,
                     now_iso: str, rt_cfg: dict[str, Any], send: bool,
                     result: dict[str, Any], run_id: int | None = None) -> None:
    details = getattr(sig, "ai_review_details", {}) or {}
    warm_watch = str(details.get(
        "watch_stage"
    ) or "").upper() == "WARM"
    action = str(getattr(sig, "action", "watch") or "watch")
    direction = _signal_direction(sig)
    short_cfg = (getattr(cfg, "speculative_cfg", {}) or {}).get("auto_short", {}) or {}
    origin = str(details.get("spec_origin") or "AUTO_SPEC").upper()
    manual_short = bool(details.get("manual_directional_plan")) or origin.startswith("MANUAL")
    if direction == "short" and not bool(short_cfg.get("enabled", False)) and not manual_short:
        # The system must inspect both directions, but the configured phase-one
        # short boundary prohibits an autonomous activation. Retain the fully
        # grounded idea as a non-activatable observation instead of deleting it.
        details["watch_stage"] = "WARM"
        details.setdefault("decision_trace", {}).update({
            "final_action": "warm_watch",
            "short_manual_review_required": True,
            "warm_watch_reasons": [
                "short direction retained for manual review; autonomous short activation is disabled"
            ],
        })
        details.setdefault("trade_construction", {}).update({
            "delivery": "warm_watch", "direct_entry_valid": False,
            "delivery_reason": "short requires explicit manual directional confirmation",
        })
        sig.ai_review_details = details
        sig.action = "watch"
        action = "watch"
        warm_watch = True
    if action == "data_blocked":
        result["data_blocked"].append({"ticker": sig.ticker, "reason": (sig.risks or [None])[0]})
        return

    # WARM is discovery state, not a trading plan. It cannot create an Armed
    # Watch or entry alert; the bounded research digest is routed separately.
    if warm_watch:
        _retain_research_pending(conn, sig, run_id=run_id, job_name=job_name, result=result)
        return

    minimum_confidence = max(float(rt_cfg.get("min_outbound_confidence", 65)), 0.0)
    signal_confidence = float(getattr(sig, "confidence", 0.0) or 0.0)
    if signal_confidence < minimum_confidence:
        _retain_research_pending(
            conn, sig, run_id=run_id, job_name=job_name, result=result,
            reason_code="LOW_REVIEW_CONFIDENCE",
            reason=(f"reviewed confidence {signal_confidence:.0f} is below the "
                    f"{minimum_confidence:.0f} user-facing watch floor"),
        )
        return

    if _is_capacity_reduce(sig):
        _queue_sector_reduce(cfg, conn, sig, job_name=job_name, now_et=now_et,
                             now_iso=now_iso, rt_cfg=rt_cfg, result=result)
        return

    if action not in {"buy", "armed_watch"}:
        result["rejected"].append({"ticker": sig.ticker, "reason": sig.risk_officer_reason
                                   or "no arming condition"})
        return

    # armed_watch.sync_signal() only accepts the armed_watch/watch/
    # conditional_opportunity/pending_entry vocabulary — a "buy" signal is
    # fully deterministic-confirmed already, so create its watch the same
    # validated way, then immediately transition it to TRIGGERED.
    original_action = sig.action
    if action == "buy":
        sig.action = "armed_watch"
    try:
        outcome = armed_watch.sync_signal(cfg, conn, sig, source_signal_id=None,
                                          created_at=now_et)
    finally:
        sig.action = original_action

    if outcome is None:
        result["data_blocked"].append({
            "ticker": sig.ticker,
            "reason": "underlying data did not meet the fresh/precise/compatible bar for activation",
        })
        return

    watch_id, is_new = outcome
    if action == "buy":
        row = db.armed_watch_by_id(conn, watch_id)
        conditions = armed_watch._conditions(row) if row is not None else {}
        validation = conditions.get("validation") or {}
        gate_reason = armed_watch._agent_activation_block(validation)
        entry_price = armed_watch._number(getattr(sig, "entry_price", None))
        plan = (armed_watch._activation_plan(row, entry_price, cfg=cfg)
                if row is not None and entry_price is not None else
                {"valid": False, "reason": "current entry price is unavailable"})
        if gate_reason or not plan.get("valid"):
            reason = gate_reason or str(plan.get("reason") or "capital plan failed validation")
            conditions["activation_plan"] = {
                "valid": False, "reason": reason, "validated_at": now_iso,
            }
            db.update_armed_watch_conditions(
                conn, watch_id, conditions=conditions, checked_at=now_iso
            )
            result["watched"].append({
                "ticker": sig.ticker, "watch_id": watch_id,
                "reason": reason, "entry_ready_blocked": True,
            })
            if is_new and _send_new_watch_alert(
                    cfg, conn, sig, watch_id, job_name=job_name,
                    now_et=now_et, send=send, blocked_reason=reason):
                result["telegram_sends"] += 1
            return
        trigger_reason = f"{job_name}: deterministic and agent confirmation"
        conditions["activation_plan"] = {
            **plan, "validated_at": now_iso, "agent_gate": "PASS",
        }
        db.trigger_armed_watch_with_plan(
            conn, watch_id, checked_at=now_iso, reason=trigger_reason,
            plan=plan, conditions=conditions,
        )
        result["ready"].append({"ticker": sig.ticker, "watch_id": watch_id})
        if _send_ready_alert(
                cfg, conn, sig, watch_id, job_name=job_name, now_et=now_et,
                send=send, plan=plan):
            result["telegram_sends"] += 1
    elif is_new:
        result["watched"].append({"ticker": sig.ticker, "watch_id": watch_id})
        if _send_new_watch_alert(cfg, conn, sig, watch_id, job_name=job_name, now_et=now_et, send=send):
            result["telegram_sends"] += 1
    else:
        result["watched"].append({"ticker": sig.ticker, "watch_id": watch_id, "refreshed": True})


def _is_capacity_reduce(sig: Any) -> bool:
    if str(getattr(sig, "risk_officer_verdict", "") or "") != "reduce":
        return False
    reason = str(getattr(sig, "risk_officer_reason", "") or "")
    return any(marker in reason for marker in _SECTOR_REDUCE_MARKERS)


def _queue_sector_reduce(cfg, conn, sig: Any, *, job_name: str, now_et: datetime,
                         now_iso: str, rt_cfg: dict[str, Any], result: dict[str, Any]) -> None:
    """A good, fully-constructed idea that lost sector-correlation capacity
    to a stronger independent open position — QUALIFIED_QUEUED, not a
    silently shrunk/rejected watch."""
    expiry_hours = float(rt_cfg.get("qualified_queue_expiry_hours", 48))
    expires_at = (now_et + timedelta(hours=expiry_hours)).isoformat(timespec="seconds")
    sector = getattr(sig, "sector", None) or cfg.sector_of(sig.ticker)
    occupying = sorted({
        str(row["ticker"]).upper()
        for row in db.armed_watches(conn, status=["WATCHING", "ACTIVE"])
        if str(row["mode"]).lower() == "speculative" and cfg.sector_of(str(row["ticker"])) == sector
    })
    try:
        entry_id, is_new = db.upsert_mexc_spec_qualified_queue(conn, {
            "ticker": sig.ticker, "contract": getattr(sig, "analysis_ticker", None),
            "mode": "speculative", "setup_type": getattr(sig, "setup_type", None) or "mexc_spec",
            "sector": sector, "source_job": job_name,
            "updated_at": now_iso, "expires_at": expires_at,
            "reason": sig.risk_officer_reason, "occupying_tickers": occupying,
            "catalyst_summary": (sig.thesis or [None])[0],
            "evidence_refs": [], "payload": _compact_signal(sig),
        })
        result["queued"].append({"ticker": sig.ticker, "reason": sig.risk_officer_reason,
                                 "kind": "sector_correlation"})
    except Exception:
        log.exception("[%s] qualified-queue upsert failed for %s (sector reduce)", job_name, sig.ticker)


def _retain_research_pending(conn: Any, sig: Any, *, run_id: int | None,
                             job_name: str, result: dict[str, Any],
                             reason_code: str = "RESEARCH_PENDING",
                             reason: str = (
                                 "automatic event/agent review incomplete; retained internally"
                             )) -> None:
    """Persist a high-recall observation without creating a live watch."""
    details = getattr(sig, "ai_review_details", {}) or {}
    trace = details.get("decision_trace") or {}
    ticker = str(getattr(sig, "ticker", "")).upper()
    setup_type = str(getattr(sig, "setup_type", "mexc_spec") or "mexc_spec")
    db.save_speculative_shadow_candidate(conn, {
        "run_id": run_id,
        "job_name": job_name,
        "ticker": ticker,
        "underlying_ticker": getattr(sig, "analysis_ticker", None),
        "setup_type": setup_type,
        "score": getattr(sig, "score", None),
        "confidence": getattr(sig, "confidence", None),
        "reason_code": reason_code,
        "reason": reason,
        "details": {
            "agent_pipeline_status": trace.get("agent_pipeline_status"),
            "event_check": details.get("event_check"),
            "warm_watch_reasons": trace.get("warm_watch_reasons") or [],
            "entry": getattr(sig, "entry_price", None),
            "stop": getattr(sig, "stop_price", None),
            "targets": getattr(sig, "target_prices", None),
        },
        # Stable across repeated scans: this is a re-review queue, not a
        # stream of duplicate price snapshots.
        "fingerprint": f"mexc_research_pending:{job_name}:{ticker}:{setup_type}",
    })
    result.setdefault("research_pending", []).append({
        "ticker": ticker,
        "direction": str(getattr(sig, "direction", "long") or "long"),
        "setup": setup_type,
        "score": getattr(sig, "score", None),
        "entry": getattr(sig, "entry_price", None),
        "stop": getattr(sig, "stop_price", None),
        "targets": getattr(sig, "target_prices", None),
        "confidence": getattr(sig, "confidence", None),
        "reason": reason,
    })


def _compact_signal(sig: Any) -> dict[str, Any]:
    return {
        "score": getattr(sig, "score", None), "setup_type": getattr(sig, "setup_type", None),
        "entry_price": getattr(sig, "entry_price", None), "stop_price": getattr(sig, "stop_price", None),
        "target_prices": getattr(sig, "target_prices", None),
        "entry_tiers": getattr(sig, "entry_tiers", None),
    }


def _signal_direction(sig: Any) -> str:
    """Read the producer's explicit direction from its owned setup.

    ``TradeSignal`` intentionally has no top-level direction field. The
    intraday setup and trade-construction payload own it, so MEXC-native
    discovery must consult those fields before falling back to legacy-long.
    """
    details = getattr(sig, "ai_review_details", {}) or {}
    intraday = details.get("intraday_setup_v2") or {}
    construction = details.get("trade_construction") or {}
    value = (
        getattr(sig, "direction", None)
        or intraday.get("direction")
        or construction.get("direction")
        or "long"
    )
    value = str(value).lower()
    return value if value in {"long", "short"} else "long"


def _send_new_watch_alert(cfg, conn, sig: Any, watch_id: int, *, job_name: str,
                          now_et: datetime, send: bool,
                          blocked_reason: str | None = None) -> bool:
    if not bool(cfg.mexc_spec_routine_cfg.get("send_telegram", True)):
        return False
    warm_watch = str((getattr(sig, "ai_review_details", {}) or {}).get(
        "watch_stage"
    ) or "").upper() == "WARM"
    blocked_line = f"ENTRY READY blocked: {blocked_reason}\n" if blocked_reason else ""
    trace = (getattr(sig, "ai_review_details", {}) or {}).get("decision_trace") or {}
    pending = "; ".join(trace.get("warm_watch_reasons") or [])
    title = "AUTO MEXC SPEC WARM WATCH" if warm_watch else "AUTO MEXC SPEC WATCH"
    state_line = (
        f"Warm structure only — not activatable. {pending}\n"
        if warm_watch else
        "Watch created — needs opening confirmation, retest, or breakout hold.\n"
    )
    text = (
        f"👀 {title} — {sig.ticker} ({_signal_direction(sig).upper()})\n"
        f"Setup: {getattr(sig, 'setup_type', None) or 'n/a'}\n"
        f"{_local_time_line(cfg, now_et)}\n"
        f"{state_line}"
        f"{blocked_line}"
        f"Preferred entry: {_fmt(getattr(sig, 'entry_price', None))}  "
        f"Stop: {_fmt(getattr(sig, 'stop_price', None))}\n"
        f"Source: {job_name}"
    )
    return _send_alert(cfg, conn,
               category="AUTO_MEXC_SPEC_WARM_WATCH" if warm_watch else "AUTO_MEXC_SPEC_WATCH",
               ticker=sig.ticker, sector=getattr(sig, "sector", None), title=title,
               message=text, action="watch",
               fingerprint=f"mexc_spec_{'warm_' if warm_watch else ''}watch_created:{watch_id}",
               source_id=watch_id, send=send)


def _send_ready_alert(cfg, conn, sig: Any, watch_id: int, *, job_name: str,
                      now_et: datetime, send: bool,
                      plan: dict[str, Any] | None = None) -> bool:
    if not bool(cfg.mexc_spec_routine_cfg.get("send_telegram", True)):
        return False
    kind = "premarket entry review" if job_name == PREMARKET else "opening entry confirmation"
    plan = plan or {}
    entry = plan.get("entry", getattr(sig, "entry_price", None))
    stop = plan.get("stop", getattr(sig, "stop_price", None))
    targets = ", ".join(_fmt(t) for t in (
        plan.get("targets") or getattr(sig, "target_prices", None) or []
    ))
    rr_line = (
        f"Live R:R to TP1: {float(plan['rr_tp1']):.2f}:1\n"
        if plan.get("rr_tp1") is not None else ""
    )
    text = (
        f"🔥 MEXC SPEC ENTRY READY — {sig.ticker} ({kind})\n"
        f"{_local_time_line(cfg, now_et)}\n"
        f"Entry: {_fmt(entry)}  Stop: {_fmt(stop)}  Targets: {targets or 'n/a'}\n"
        f"{rr_line}"
        f"This is a manual entry review, not an order — confirm the MEXC contract's own "
        f"displayed price before acting.\n"
        f"Source: {job_name}"
    )
    return _send_alert(cfg, conn, category="MEXC_SPEC_ENTRY_READY", ticker=sig.ticker,
               sector=getattr(sig, "sector", None), title="MEXC SPEC ENTRY READY",
               message=text, action="armed_watch",
               fingerprint=f"mexc_spec_{'premarket' if job_name == PREMARKET else 'opening'}_ready:{watch_id}",
               source_id=watch_id, send=send)


def _send_alert(cfg, conn, *, category: str, ticker: str, sector: str | None, title: str,
                message: str, action: str, fingerprint: str, source_id: int,
                send: bool) -> bool:
    alert_id, is_new = db.add_portfolio_alert(conn, {
        "category": category, "ticker": ticker, "sector": sector, "severity": "info",
        "title": title, "message": message, "action": action,
        "fingerprint": fingerprint, "source_id": source_id,
    })
    if not (is_new and send and cfg.is_telegram_ready()):
        return False
    sent = digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, message)
    if sent:
        db.mark_portfolio_alert_sent(conn, alert_id)
        persisted = conn.execute(
            "SELECT sent_to_telegram FROM portfolio_alerts WHERE id=?", (alert_id,)
        ).fetchone()
        return bool(persisted and persisted["sent_to_telegram"])
    return False


def _local_time_line(cfg, now_et: datetime) -> str:
    display_tz_name = str(cfg.mexc_spec_routine_cfg.get("display_timezone", "Europe/Minsk"))
    try:
        display_tz = ZoneInfo(display_tz_name)
    except Exception:
        display_tz = _MINSK
    local = now_et.astimezone(display_tz)
    tz_label = display_tz_name.rsplit("/", 1)[-1]
    return f"{now_et.strftime('%H:%M')} ET ({local.strftime('%H:%M')} {tz_label})"


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"${float(value):,.2f}"
    except (TypeError, ValueError):
        return str(value)
