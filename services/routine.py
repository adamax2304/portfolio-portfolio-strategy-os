"""Two routine jobs per trading day — the background-analyst workflow
(user-set enhancement, not from ТЗ, layered on the existing rule-based core).

pre_market  (~08:35 America/New_York, after common 08:30 ET macro releases):
  context-building + candidate ranking. Collects overnight/pre-market news,
  macro headlines, fresh prices/technicals, valuation/risk gates, and ranks
  CORE/OPPORTUNITY/SPECULATIVE candidates. Sends a signal only if something
  is ALREADY strong enough pre-open (min_score_multiplier makes the bar
  slightly stricter here — thinner liquidity, no live-session confirmation
  yet). NOTE: futures/ETF pre-market direction is NOT fetched — no reliable
  free data source is wired into this project; the job simply runs without
  that input rather than faking it (degrades gracefully, same philosophy as
  every other external data source here).

mid_session (~12:30 America/New_York, 2-4h after the open):
  confirmation + the more confident send. Refreshes prices/technicals from
  the live session, re-runs the same three lanes, and compares against
  whatever pre_market already has PENDING: if mid-session's fresh score for
  the same (ticker, mode) is at least trade_signals.upgrade_score_delta
  higher, it sends a "SIGNAL UPGRADED" message; if it's about the same, the
  pending row is refreshed silently (no repeat Telegram spam); if nothing
  clears the bar anymore, nothing is sent — the pre-market signal simply
  stays pending for the user to act on (or not) from what was already sent.

Both jobs share `_run_job()` — they differ only in `job_name` and
`score_multiplier`. AI reasoning (services/ai_reasoning.py) runs AFTER the
rule-based lanes on whatever cleared the hard gates + score bar, and can only
reject or shrink — never approve a rule-rejected candidate or grow a size.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from app.config import Config
from services import (agent_storage, ai_reasoning, core_ig_qs, core_portfolio_manager, db, digest, mexc_stock_futures, portfolio,
                      strategic_universe, tokenized_assets, trade_signals)
from services.prices import PriceProvider, Quote

log = logging.getLogger("routine")

PRE_MARKET, MID_SESSION, OPPORTUNITY_RECHECK, POST_CLOSE, SIGNAL_NOW, EVENT_TRIGGER, SPEC_DAILY_SCAN, MANUAL_SPEC_RESEARCH = (
    "pre_market", "mid_session", "opportunity_recheck", "post_close", "signal_now", "event_trigger", "spec_daily_scan",
    "manual_spec_research",
)


def _speculative_universe(cfg: Config, conn) -> list[str]:
    from services.daily import _speculative_universe as _impl
    return _impl(cfg, conn)


def _opportunity_instrument_type(cfg: Config, conn, ticker: str) -> str | None:
    """Return a provider-facing instrument type without doing network work."""
    symbol = str(ticker or "").upper()
    security = db.global_discovery_security(conn, symbol) or {}
    security_type = str(security.get("security_type") or "").casefold()
    if security_type:
        return security_type
    funds = (
        cfg.strategy.get("issuer_taxonomy", {}).get("fund_classifications", {})
        or {}
    )
    return "etf" if symbol in funds else None


def _opportunity_estimates_due(conn, ticker: str, *, as_of: datetime) -> bool:
    cutoff = (as_of.date() - timedelta(days=3)).isoformat()
    stamp = as_of.isoformat(timespec="seconds")
    return conn.execute(
        """SELECT 1 FROM opportunity_estimate_snapshots
           WHERE ticker=? AND snapshot_date BETWEEN ? AND ? AND created_at<=?
             AND (fy1_eps_mean IS NOT NULL OR fy2_eps_mean IS NOT NULL
                  OR fy1_revenue IS NOT NULL OR fy2_revenue IS NOT NULL)
           LIMIT 1""",
        (ticker, cutoff, stamp, stamp),
    ).fetchone() is None


def _routine_lease_max_age(cfg: Config, owner_job: str | None) -> float:
    if owner_job == EVENT_TRIGGER:
        return max(float(cfg.event_monitor_cfg.get(
            "event_trigger_lease_stale_after_seconds", 180
        )), 30.0) / 60.0
    return 120.0


def _routine_lease_owner(conn):
    return conn.execute(
        "SELECT owner_job_name, acquired_at FROM routine_execution_leases "
        "WHERE lease_name='full_research_refresh'"
    ).fetchone()


def routine_refresh_busy(cfg: Config, conn) -> bool:
    owner = _routine_lease_owner(conn)
    if not owner:
        return False
    cutoff = datetime.now() - timedelta(minutes=_routine_lease_max_age(cfg, owner["owner_job_name"]))
    return owner["acquired_at"] >= cutoff.isoformat(timespec="seconds")


def _acquire_refresh_lease(cfg: Config, conn, run_id: int, job_name: str) -> dict:
    # Choose the existing owner's TTL under the same writer lock used to claim.
    conn.execute("BEGIN IMMEDIATE")
    try:
        owner = _routine_lease_owner(conn)
        return db.acquire_routine_execution_lease(
            conn, run_id, job_name,
            stale_after_minutes=_routine_lease_max_age(
                cfg, owner["owner_job_name"] if owner else None
            ),
        )
    except Exception:
        conn.rollback()
        raise


def _news_universe(cfg: Config, holdings: list[dict], discovered: list[str] | None = None,
                   execution_underlyings: list[str] | None = None,
                   job_name: str = SIGNAL_NOW) -> list[str]:
    from services.daily import _news_universe as _impl
    return _impl(cfg, holdings, discovered=discovered,
                 execution_underlyings=execution_underlyings, job_name=job_name)


def _candidate_event_check(candidate, agent_news_result: dict, *, checked_at: str) -> dict:
    """Describe event coverage for one candidate without promoting batch state.

    A successful classifier invocation only establishes that *some* headlines
    were processed.  It cannot establish that the ticker under review had a
    news/event check.  Direct technical entries need this distinction when a
    large move could be an earnings, offering, or sympathy-driven move.
    """
    details = getattr(candidate, "ai_review_details", {}) or {}
    event_context = getattr(candidate, "event_context", {}) or details.get("event_context") or {}
    targets = {str(getattr(candidate, "ticker", "") or "").upper()}
    analysis_ticker = str(getattr(candidate, "analysis_ticker", "") or "").upper()
    if analysis_ticker:
        targets.add(analysis_ticker)
    targets.discard("")
    reviews = list(agent_news_result.get("reviews") or [])
    matched = [
        item for item in reviews
        if str(item.get("ticker") or "").upper() in targets
    ]
    unresolved = {
        str(value).upper() for value in agent_news_result.get("unresolved_tickers") or []
    }
    event_blocked = bool(event_context.get("event_block"))
    source_order = {"official": 5, "primary": 5, "tier1": 5, "trusted": 4,
                    "high_quality": 4, "secondary": 3, "aggregator": 2,
                    "social": 1, "opinion": 1}
    tiers = [str(item.get("source_tier") or "secondary").lower() for item in matched]
    best_source_tier = max(tiers, key=lambda tier: source_order.get(tier, 0), default=None)
    is_preclassified = str(agent_news_result.get("status") or "").lower() == "preclassified"
    # Some bounded jobs explicitly query this ticker and receive a clean
    # no-items response. That is coverage for event *absence*, but deliberately
    # has no source tier and therefore cannot independently validate a large
    # unexplained momentum move.
    blank_ticker_checked = bool(agent_news_result.get("ticker_scoped_blank"))
    ticker_scoped = bool(matched) or blank_ticker_checked
    if event_blocked:
        status = "MATERIAL_EVENT_PRESENT"
    elif targets & unresolved:
        status = "EVENT_CHECK_INCOMPLETE"
    elif ticker_scoped:
        status = "NO_MATERIAL_EVENT_RISK"
    else:
        status = "EVENT_CHECK_INCOMPLETE"
    return {
        "status": status,
        "checked": bool(event_blocked or ticker_scoped),
        "checked_at": checked_at,
        "source": "routine_news_calendar",
        "news_status": str(agent_news_result.get("status") or "unknown").lower(),
        "calendar_event_block": event_blocked,
        "ticker_scoped": ticker_scoped,
        "provenance": (
            "CALENDAR_EVENT_BLOCK" if event_blocked else
            "TICKER_SCOPED_PRECLASSIFIED" if matched and is_preclassified else
            "TICKER_SCOPED_REVIEW" if matched else
            "TICKER_SCOPED_NO_ITEMS" if blank_ticker_checked else
            "BATCH_STATUS_ONLY"
        ),
        "headlines_reviewed": len(matched),
        "best_source_tier": best_source_tier,
        "source_urls": [str(item.get("url")) for item in matched if item.get("url")][:3],
        "unresolved_for_ticker": bool(targets & unresolved),
    }


def _opportunity_recheck_scope(cfg: Config, conn, *, now: datetime,
                               fallback_tickers: list[str]) -> tuple[list[str], str]:
    """Return only the current day's already-enriched Opportunity board.

    The post-open job replaces stale pre-market prices; it must not widen
    discovery. First prefer candidates that today's pre-market pass rejected
    only for stale price data; pipeline traces are the bounded fallback.
    """
    settings = cfg.routine_jobs_cfg.get("opportunity_recheck", {}) or {}
    limit = max(int(settings.get("max_candidates", 36)), 1)
    market_day = now.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    # decision_audit predates UTC-normalized timestamps and stores a naive
    # application-host timestamp. Around European midnight the same US market
    # session can therefore appear under the host's next calendar date. Read
    # both bounded, equivalent dates rather than silently discarding today's
    # pre-market stale-price rechecks. The downstream ticker cap still applies.
    audit_days = sorted({market_day, now.astimezone().date().isoformat()})
    placeholders = ",".join("?" for _ in audit_days)
    stale_rows = conn.execute(
        f"""SELECT ticker, MAX(created_at) AS latest_at
           FROM decision_audit
           WHERE job_name=? AND mode=? AND substr(created_at, 1, 10) IN ({placeholders})
             AND rejected_reason LIKE 'data freshness gate%'
           GROUP BY ticker
           ORDER BY latest_at DESC, ticker ASC LIMIT ?""",
        (PRE_MARKET, trade_signals.OPPORTUNITY, *audit_days, limit),
    ).fetchall()
    stale_tickers = [str(row["ticker"]).upper() for row in stale_rows if row["ticker"]]
    if stale_tickers:
        return list(dict.fromkeys(stale_tickers)), "current_day_stale_price_rejections"
    # Pipeline traces use an UTC `as_of`, whereas the recheck is scheduled in
    # the New York market session.  Around midnight UTC, treating the latter
    # as the former drops fresh traces and makes the job fall back to a stale
    # cached board.  Both dates describe the same bounded live session.
    trace_days = sorted({market_day, now.astimezone(timezone.utc).date().isoformat()})
    trace_placeholders = ",".join("?" for _ in trace_days)
    rows = conn.execute(
        f"""SELECT ticker, MAX(created_at) AS latest_at
           FROM opportunity_pipeline_traces
           WHERE stage='DETERMINISTIC_ENRICHMENT'
             AND substr(as_of,1,10) IN ({trace_placeholders})
           GROUP BY ticker
           ORDER BY latest_at DESC, ticker ASC LIMIT ?""",
        (*trace_days, limit),
    ).fetchall()
    traced = [str(row["ticker"]).upper() for row in rows if row["ticker"]]
    if traced:
        return list(dict.fromkeys(traced)), "current_day_pipeline_trace"
    return list(dict.fromkeys(
        str(ticker).upper() for ticker in fallback_tickers if ticker
    ))[:limit], "cached_candidate_fallback"


def _ownership_event_payload(event) -> dict:
    """Preserve direction and filing identity; never hand agents a lossy object string."""
    if isinstance(event, dict):
        return dict(event)
    if hasattr(event, "as_dict"):
        return event.as_dict()
    return {"detail": str(event)}


def _run_job(cfg: Config, conn, provider: PriceProvider, job_name: str, *,
            score_multiplier: float = 1.0, send: bool = True,
            use_news: bool = True, use_whale: bool = True,
            use_social: bool = True, use_ai: bool | None = None,
            scoped_tickers: set[str] | None = None,
            scoped_modes: set[str] | None = None,
            event_items: list[dict] | None = None,
            event_items_preclassified: bool = False,
            trigger_event: dict | None = None,
            persist_signals: bool = True,
            apply_previous_response: bool = True) -> dict:
    from services import (business_change, company_ir, data_quality, event_calendar, expectation_change,
                          insider_form4, intraday_data, news, opportunity,
                          issuer_identity,
                          opportunity_classification, opportunity_research,
                          opportunity_universe, post_earnings,
                          public_narrative, sec_companyfacts, sector_discovery, social_watch,
                          valuation_context, web_research_gateway, whale_13f)

    run_id = db.start_routine_run(conn, job_name)
    # A full routine refresh writes many shared evidence and signal tables.  A
    # second refresh must defer rather than contend with it and produce an
    # incomplete/error-looking result under SQLite contention.
    execution_lease = _acquire_refresh_lease(cfg, conn, run_id, job_name)
    if not execution_lease.get("acquired"):
        reason = str(execution_lease.get("reason") or "another routine refresh is active")
        db.finish_routine_run(conn, run_id, status="deferred", error=reason)
        return {
            "run_id": run_id,
            "job_name": job_name,
            "candidates": [],
            "sent": [],
            "ai_used": False,
            "ai_status": {},
            "results": [],
            "deferred": True,
            "source_results": {"execution_lease": execution_lease},
        }
    auto_apply_result: dict = {"status": "disabled", "request_id": None,
                               "signals_sent": 0, "error": None}
    try:
        if apply_previous_response:
            auto_apply_result = auto_apply_previous_response(cfg, conn, job_name, send=send)
        want_legacy_ai = (cfg.ai_reasoning_cfg.get("enabled", False)
                          if use_ai is None else use_ai)
        want_agent_ai = (cfg.agent_system_cfg.get("enabled", False)
                         if use_ai is None else use_ai)
        use_openrouter_agents = bool(want_agent_ai and cfg.is_openrouter_ready())

        run_now = datetime.now(ZoneInfo("America/New_York"))
        storage_now = run_now.replace(tzinfo=None)
        source_results: dict[str, dict] = {}
        cached_opportunity_state = job_name in {MID_SESSION, OPPORTUNITY_RECHECK}
        # An event wake-up must assess the affected security, not rebuild the
        # entire discovery universe before it can explain a fresh headline.
        # Portfolio state is still built below for all capital-safety checks.
        is_event_scope = bool(job_name == EVENT_TRIGGER and scoped_tickers)
        event_scope = {str(ticker).upper() for ticker in (scoped_tickers or set())}
        include_speculative_mode = (
            scoped_modes is None or trade_signals.SPECULATIVE in scoped_modes
        )

        report = digest.build_digest(cfg, conn, provider, use_cache=True, use_valuation=True)
        if report.get("sector_weights") is None:
            # Unknown account weights provide no allocation-gap metadata.
            report = {**report, "sector_weights": []}
        if is_event_scope:
            report = dict(report)
            report["buy_candidates"] = [
                item for item in report.get("buy_candidates", [])
                if str(item.get("ticker") or "").upper() in event_scope
            ]
        holdings = report["portfolio"]["positions"]
        holdings_set = {h["ticker"] for h in holdings}
        if job_name == OPPORTUNITY_RECHECK:
            # The post-open job consumes the pre-market research board. A
            # second broad discovery sweep wastes time and can create a new
            # candidate without its normal first-pass enrichment.
            source_results["sector_discovery"] = {
                "status": "cached_recheck", "candidates": 0, "inserted": 0,
            }
        elif is_event_scope:
            source_results["sector_discovery"] = {
                "status": "skipped_event_scope", "candidates": 0, "inserted": 0,
            }
        else:
            try:
                discovery_result = sector_discovery.refresh(cfg, conn, now=storage_now)
                source_results["sector_discovery"] = {
                    "status": discovery_result.get("status"),
                    "candidates": len(discovery_result.get("candidates", [])),
                    "inserted": discovery_result.get("inserted", 0),
                    "errors": discovery_result.get("errors", []),
                }
            except Exception as exc:
                log.exception("[%s] sector discovery failed", job_name)
                source_results["sector_discovery"] = {"status": "error", "error": str(exc)}
        all_discovered_rows = [] if is_event_scope else sector_discovery.load_recent(cfg, conn)
        active_discovery_limit = max(int(cfg.sector_discovery_cfg.get(
            "max_active_candidates_per_routine", 12
        )), 1)
        discovered_rows = all_discovered_rows[:active_discovery_limit]
        discovered_tickers = [row["ticker"] for row in discovered_rows if row.get("eligible")]
        business_discovery_docs: list[dict] = []
        broad_changed_tickers: list[str] = []
        business_discovered_tickers = db.recent_business_change_candidate_tickers(
            conn,
            since=(storage_now - timedelta(days=float(
                cfg.opportunity_discovery_v3_cfg.get("source_max_age_days", 550)
            ))).isoformat(timespec="seconds"),
            limit=int(cfg.opportunity_discovery_v3_cfg.get("high_recall_board_limit", 100)),
        )
        if (cfg.opportunity_discovery_v3_cfg.get("enabled", True)
                and job_name in {PRE_MARKET, POST_CLOSE} and use_news):
            universe_cfg = cfg.opportunity_discovery_v3_cfg.get("global_universe", {}) or {}
            if universe_cfg.get("enabled", True):
                universe_result = opportunity_universe.refresh(cfg, conn, now=run_now)
                source_results["global_discovery_universe"] = universe_result
            sec_discovery = business_change.collect_recent_sec_documents(cfg)
            business_discovery_docs = list(sec_discovery.get("documents") or [])
            business_discovered_tickers = list(dict.fromkeys([
                *business_discovered_tickers, *(sec_discovery.get("tickers") or [])
            ]))
            source_results["business_sec_discovery"] = {
                "status": sec_discovery.get("status"),
                "documents": len(business_discovery_docs),
                "tickers": len(sec_discovery.get("tickers") or []),
                "pages_scanned": sec_discovery.get("pages_scanned", 0),
                "feed_matches": sec_discovery.get("feed_matches", 0),
                "unique_matches": sec_discovery.get("unique_matches", 0),
                "pending": sec_discovery.get("pending", 0),
                "errors": sec_discovery.get("errors") or [],
            }
            changed_result = opportunity_universe.ingest_changed_pool(
                conn, documents=business_discovery_docs, as_of=run_now, cfg=cfg,
                lookback_hours=float(cfg.opportunity_discovery_v3_cfg.get(
                    "changed_ticker_lookback_hours", 36
                )),
                limit=int(cfg.opportunity_discovery_v3_cfg.get(
                    "changed_ticker_limit", 200
                )),
            )
            since = (run_now - timedelta(hours=float(
                cfg.opportunity_discovery_v3_cfg.get("changed_ticker_lookback_hours", 36)
            ))).isoformat(timespec="seconds")
            broad_changed_tickers = list(dict.fromkeys(
                str(row["ticker"]).upper() for row in db.active_changed_tickers(
                    conn, since=since, as_of=run_now.isoformat(timespec="seconds"),
                    limit=int(cfg.opportunity_discovery_v3_cfg.get(
                        "changed_ticker_limit", 200
                    )),
                )
            ))
            broad_changed_tickers = issuer_identity.dedupe_tickers(
                conn, broad_changed_tickers
            )
            source_results["changed_tickers"] = {
                **changed_result, "active_unique": len(broad_changed_tickers),
            }
        if job_name == OPPORTUNITY_RECHECK:
            # Replace stale pre-market prices for today's already-enriched
            # Opportunity board. Never turn this into a second broad scan.
            recheck_scope, recheck_origin = _opportunity_recheck_scope(
                cfg, conn, now=run_now, fallback_tickers=[
                    *business_discovered_tickers,
                    *broad_changed_tickers,
                    *discovered_tickers,
                    *(str(row["ticker"]).upper() for row in holdings
                      if str(row.get("mode") or "") == "opportunity"),
                ],
            )
            watch_set = set(recheck_scope)
            source_results["opportunity_recheck_scope"] = {
                "status": "cached_research_fresh_price", "tickers": len(watch_set),
                "origin": recheck_origin,
            }
            source_results["mexc_stock_futures"] = {
                "status": "skipped_recheck", "contracts": 0, "active": 0,
            }
            spec_universe: list[str] = []
            mexc_requested: list[str] = []
            mexc_underlyings: list[str] = []
        elif is_event_scope:
            # Existing security/issuer mappings are sufficient for a scoped
            # event review. Refreshing the full MEXC universe here used to
            # turn one headline into a broad and latency-prone routine.
            watch_set = set(event_scope)
            mexc_requested = [
                ticker for ticker in event_scope
                if mexc_stock_futures.is_mexc_stock_future(ticker)
            ]
            mexc_underlyings = mexc_stock_futures.underlying_tickers_for(
                conn, mexc_requested
            )
            watch_set.update(mexc_underlyings)
            spec_universe = (
                sorted(event_scope) if scoped_modes and "speculative" in scoped_modes else []
            )
            source_results["mexc_stock_futures"] = {
                "status": "cached_event_scope", "contracts": len(mexc_requested),
                "active": len(mexc_requested),
            }
        else:
            watch_set = set().union(*[
                {str(x).upper() for x in (e.get("etfs", []) or []) + (e.get("stocks", []) or [])}
                for e in cfg.watchlist.values() if isinstance(e, dict)
            ]) if cfg.watchlist else set()
            watch_set.update(discovered_tickers)
            watch_set.update(business_discovered_tickers)
            watch_set.update(broad_changed_tickers)
            if include_speculative_mode:
                try:
                    mexc_result = mexc_stock_futures.refresh_universe(cfg, conn)
                    source_results["mexc_stock_futures"] = {
                        "status": mexc_result.get("status"),
                        "contracts": mexc_result.get("contracts", 0),
                        "active": mexc_result.get("active", 0),
                        "error": mexc_result.get("error"),
                    }
                except Exception as exc:
                    log.exception("[%s] MEXC stock-futures refresh failed", job_name)
                    source_results["mexc_stock_futures"] = {
                        "status": "error", "error": str(exc),
                    }
                # Discovery is isolated from CORE/Opportunity construction.
                spec_priority_universe = _speculative_universe(cfg, conn)
                spec_universe = sorted(
                    set(spec_priority_universe) | set(discovered_tickers)
                )
                mexc_requested = [
                    ticker for ticker in spec_universe
                    if mexc_stock_futures.is_mexc_stock_future(ticker)
                ]
                mexc_requested += [
                    ticker for ticker in (scoped_tickers or set())
                    if mexc_stock_futures.is_mexc_stock_future(ticker)
                ]
                mexc_requested = list(dict.fromkeys(mexc_requested))
                mexc_underlyings = mexc_stock_futures.underlying_tickers_for(
                    conn, mexc_requested
                )
                watch_set.update(mexc_underlyings)
            else:
                spec_universe = []
                mexc_requested = []
                mexc_underlyings = []
                source_results["mexc_stock_futures"] = {
                    "status": "skipped_mode_scope", "contracts": 0, "active": 0,
                }

        # A macro keyword policy can change independently of the listener.
        # Reclassify recent stored headlines before signal construction so a
        # new oil-supply category is effective immediately, never as a trade
        # by itself.
        if is_event_scope:
            source_results["macro_watch"] = {"status": "skipped_event_scope"}
        else:
            try:
                from services import macro_watch
                reclassified = macro_watch.reclassify_recent(
                    conn, cfg.macro_watch_cfg,
                    lookback_hours=int(cfg.macro_watch_cfg.get("digest_lookback_days", 7)) * 24,
                )
                source_results["macro_watch"] = {"status": "ok", "reclassified": reclassified}
            except Exception as exc:
                log.exception("[%s] macro headline reclassification failed", job_name)
                source_results["macro_watch"] = {"status": "error", "error": str(exc)}

        news_items: list[dict] = list(event_items or [])
        if use_news and event_items is None:
            try:
                news_universe = _news_universe(
                    cfg, holdings, [*discovered_tickers, *business_discovered_tickers],
                    execution_underlyings=mexc_underlyings, job_name=job_name
                )
                if is_event_scope and scoped_modes == {trade_signals.OPPORTUNITY}:
                    news_universe = sorted(event_scope)
                news_provider_status: dict = {}
                items = news.run_pipeline(
                    cfg.news_cfg, news_universe, holdings_set, watch_set,
                    sector_of=cfg.sector_of, finnhub_api_key=cfg.finnhub_api_key,
                    alpaca_cfg=cfg,
                    provider_status=news_provider_status,
                    securities=db.global_discovery_securities(
                        conn, eligible_only=True, limit=100000
                    ),
                )
                news.persist_provider_health(conn, news_provider_status)
                news_items = [it.as_dict() for it in items]
                if is_event_scope and scoped_modes == {trade_signals.OPPORTUNITY}:
                    news_items = _scope_event_news(news_items, event_scope)
                for item in news_items:
                    db.save_news_item(conn, item)
                if cfg.opportunity_discovery_v3_cfg.get("enabled", True) and news_items:
                    news_changed = opportunity_universe.ingest_changed_pool(
                        conn, documents=news_items, as_of=run_now, cfg=cfg,
                        lookback_hours=float(cfg.opportunity_discovery_v3_cfg.get(
                            "changed_ticker_lookback_hours", 36)),
                        limit=int(cfg.opportunity_discovery_v3_cfg.get(
                            "changed_ticker_limit", 200)),
                    )
                    broad_changed_tickers = list(dict.fromkeys([
                        *broad_changed_tickers,
                        *(str(ticker).upper() for ticker in news_changed.get("tickers") or []),
                    ]))
                    watch_set.update(broad_changed_tickers)
                    source_results["changed_tickers_from_news"] = news_changed
            except Exception:
                log.exception("[%s] news pipeline failed — continuing without news", job_name)

        if (use_news and cfg.opportunity_discovery_v3_cfg.get("enabled", True)
                and job_name in {PRE_MARKET, POST_CLOSE}):
            try:
                from services import macro_watch
                telegram_docs = macro_watch.opportunity_news_documents(
                    conn, now=run_now,
                    lookback_minutes=int(cfg.macro_watch_cfg.get(
                        "opportunity_lookback_minutes", 180
                    )),
                )
                for item in telegram_docs:
                    db.save_news_item(conn, item)
                telegram_changed = opportunity_universe.ingest_changed_pool(
                    conn, documents=telegram_docs, as_of=run_now, cfg=cfg,
                    lookback_hours=float(cfg.opportunity_discovery_v3_cfg.get(
                        "changed_ticker_lookback_hours", 36)),
                    limit=int(cfg.opportunity_discovery_v3_cfg.get(
                        "changed_ticker_limit", 200)),
                )
                broad_changed_tickers = list(dict.fromkeys([
                    *broad_changed_tickers,
                    *(str(value).upper() for value in telegram_changed.get("tickers") or []),
                ]))
                watch_set.update(broad_changed_tickers)
                source_results["telegram_opportunity_news"] = {
                    "status": "ok", "items": len(telegram_docs),
                    "mapped_tickers": len(telegram_changed.get("tickers") or []),
                    "inserted": telegram_changed.get("inserted", 0),
                    "role": "hint_only_first_party_enrichment_trigger",
                }
            except Exception as exc:
                log.exception("[%s] Telegram Opportunity source failed", job_name)
                source_results["telegram_opportunity_news"] = {
                    "status": "degraded", "error": str(exc),
                }

            try:
                official_result = company_ir.refresh_triggered(
                    cfg, conn, broad_changed_tickers, as_of=run_now, persist=True,
                )
                official_docs = list(official_result.get("documents") or [])
                business_discovery_docs.extend(official_docs)
                business_discovered_tickers = list(dict.fromkeys([
                    *business_discovered_tickers,
                    *(str(row.get("ticker") or "").upper() for row in official_docs
                      if row.get("ticker")),
                ]))
                official_changed = opportunity_universe.ingest_changed_pool(
                    conn, documents=official_docs, as_of=run_now, cfg=cfg,
                    lookback_hours=float(cfg.opportunity_discovery_v3_cfg.get(
                        "changed_ticker_lookback_hours", 36)),
                    limit=int(cfg.opportunity_discovery_v3_cfg.get(
                        "changed_ticker_limit", 200)),
                ) if official_docs else {"inserted": 0, "tickers": []}
                broad_changed_tickers = list(dict.fromkeys([
                    *broad_changed_tickers,
                    *(str(value).upper() for value in official_changed.get("tickers") or []),
                ]))
                watch_set.update(broad_changed_tickers)
                source_results["official_company_documents"] = {
                    "status": official_result.get("status"),
                    "tickers": official_result.get("tickers", 0),
                    "documents": len(official_docs),
                    "changed_inserted": official_changed.get("inserted", 0),
                    "results": official_result.get("results") or {},
                }
            except Exception as exc:
                log.exception("[%s] official document ingestion failed", job_name)
                source_results["official_company_documents"] = {
                    "status": "DATA_DEGRADED", "error": str(exc),
                }

        agent_news_result: dict = {
            "status": "no_items" if not news_items else "disabled",
            "reviews": [], "calls": 0, "cost_usd": 0.0,
            "complete": not bool(news_items),
        }
        if event_items_preclassified and news_items:
            agent_news_result = {"status": "preclassified", "reviews": news_items,
                                 "calls": 0, "cost_usd": 0.0}
        elif use_openrouter_agents and news_items:
            try:
                from services import agents
                agent_news_result = agents.classify_news(
                    cfg, conn, run_id=run_id, job_name=job_name, news_items=news_items)
            except Exception:
                log.exception("[%s] news agent failed; continuing with rule-based news", job_name)
        if agent_news_result.get("reviews"):
            agent_news_result["reviews"] = mexc_stock_futures.alias_underlying_news(
                cfg, conn, mexc_requested, agent_news_result["reviews"]
            )

        whale_by_ticker: dict[str, list] = {}
        insider_by_ticker: dict[str, list] = {}
        if use_whale:
            wc = cfg.whale_cfg
            try:
                if wc.get("thirteen_f_enabled"):
                    whale_by_ticker = whale_13f.scan(
                        wc.get("tracked_institutions", {}), cfg.sec_contact_email, watch_set)
                    whale_by_ticker = whale_13f.reconcile_positive_with_history(
                        conn, whale_by_ticker
                    )
                if wc.get("form4_enabled"):
                    insider_by_ticker = insider_form4.scan(
                        list(holdings_set) + [c["ticker"] for c in report["buy_candidates"]]
                        + [ticker for ticker in spec_universe
                           if not tokenized_assets.is_configured_asset(cfg, ticker)
                           and not mexc_stock_futures.is_mexc_stock_future(ticker)]
                        + mexc_underlyings, cfg.sec_contact_email)
                for events in whale_by_ticker.values():
                    for event in events:
                        db.save_smart_money_event(conn, event.as_dict())
                for events in insider_by_ticker.values():
                    for event in events:
                        db.save_smart_money_event(conn, event.as_dict())
            except Exception:
                log.exception("[%s] whale/insider scan failed", job_name)
        whale_by_ticker = mexc_stock_futures.mirror_underlying_context(
            cfg, conn, mexc_requested, whale_by_ticker
        )
        insider_by_ticker = mexc_stock_futures.mirror_underlying_context(
            cfg, conn, mexc_requested, insider_by_ticker
        )

        broad_changed_tickers = issuer_identity.dedupe_tickers(
            conn, broad_changed_tickers
        )
        business_discovered_tickers = issuer_identity.dedupe_tickers(
            conn, business_discovered_tickers
        )
        enrich = list(holdings_set)
        for sector in cfg.target_allocations:
            lead = cfg.sector_lead_ticker(sector)
            if lead:
                enrich.append(lead)
        # Confirmation references are quote-only.  They inform the primary
        # speculative instrument (e.g. Brent confirming WTI) but never become
        # independent candidates or Telegram signals.
        enrich += ([item["ticker"] for item in report.get("buy_candidates", [])]
                   + strategic_universe.tickers(cfg, "opportunity")
                   + list(insider_by_ticker) + [n["ticker"] for n in news_items]
                    + spec_universe + mexc_underlyings
                    + cfg.speculative_market_confirmation_tickers()
                    + discovered_tickers + business_discovered_tickers
                    + broad_changed_tickers)
        if is_event_scope:
            enrich = list(dict.fromkeys([
                *[ticker for ticker in event_scope
                  if not mexc_stock_futures.is_mexc_stock_future(ticker)],
                *mexc_underlyings,
            ]))
        if job_name == OPPORTUNITY_RECHECK:
            # Avoid fetching every CORE lead/watch-list/market-confirmation
            # ticker after the open. New intraday data is required only for
            # candidates already eligible for Opportunity reconsideration.
            enrich = [ticker for ticker in dict.fromkeys([
                *watch_set,
                *(str(item.get("ticker") or "").upper() for item in news_items
                  if str(item.get("ticker") or "").upper() in watch_set),
            ]) if ticker]
        regular_enrich = [ticker for ticker in dict.fromkeys(enrich)
                          if not mexc_stock_futures.is_mexc_stock_future(ticker)]
        quotes = provider.get_quotes(regular_enrich, use_cache=True)
        if scoped_tickers:
            for ticker in scoped_tickers:
                if mexc_stock_futures.is_mexc_stock_future(ticker):
                    continue
                try:
                    fresh = provider.get_quote(ticker, use_cache=False)
                    if fresh is not None and getattr(fresh, "ok", False):
                        quotes[ticker] = fresh
                except Exception:
                    log.exception("[%s] scoped quote refresh failed for %s", job_name, ticker)

        # Tokenized assets have their own market-data adapter.  Asking the
        # equity/futures intraday provider for XAUT produces noisy 404s and
        # cannot improve a signal, so keep it out of this request entirely.
        intraday_targets = [ticker for ticker in dict.fromkeys(
            enrich + list(scoped_tickers or [])
        ) if not tokenized_assets.is_configured_asset(cfg, ticker)
           and not mexc_stock_futures.is_mexc_stock_future(ticker)]
        intraday_by_ticker: dict[str, dict] = {}
        try:
            intraday_result = intraday_data.fetch_snapshots(
                cfg, intraday_targets, now=run_now
            )
            source_results["intraday"] = {
                "status": intraday_result.get("status"),
                "provider": intraday_result.get("provider"),
                "snapshots": len(intraday_result.get("snapshots", [])),
                "error": intraday_result.get("error"),
            }
            for snapshot in intraday_result.get("snapshots", []):
                ticker = str(snapshot.get("ticker") or "").upper()
                if not ticker:
                    continue
                intraday_by_ticker[ticker] = snapshot
                if ticker not in quotes:
                    quotes[ticker] = Quote(ticker=ticker, ok=True)
                data_quality.apply_intraday_snapshot(quotes[ticker], snapshot, now=run_now)
            ages = [data_quality.age_minutes(item.get("as_of"), now=run_now)
                    for item in intraday_by_ticker.values()]
            ages = [age for age in ages if age is not None]
            db.upsert_source_health(
                conn, source="intraday_market_data", status=intraday_result.get("status", "error"),
                data_as_of=max((item.get("as_of") for item in intraday_by_ticker.values()
                                if item.get("as_of")), default=None),
                age_minutes=min(ages) if ages else None,
                error=intraday_result.get("error"),
                metadata={"provider": intraday_result.get("provider"),
                          "snapshots": len(intraday_by_ticker)},
            )
        except Exception as exc:
            log.exception("[%s] intraday refresh failed", job_name)
            source_results["intraday"] = {"status": "error", "error": str(exc),
                                           "snapshots": []}
        mexc_quotes = (
            mexc_stock_futures.execution_contract_quotes(
                cfg, conn, quotes, symbols=mexc_requested,
            ) if mexc_requested else {}
        )
        quotes.update(mexc_quotes)
        if "mexc_stock_futures" in source_results:
            source_results["mexc_stock_futures"].update({
                "execution_eligible": len(mexc_quotes),
                "external_analysis_available": sum(int(quote.ok) for quote in mexc_quotes.values()),
                "analysis_policy": mexc_stock_futures.ANALYSIS_SOURCE_POLICY,
            })

        reviewed_news = list(agent_news_result.get("reviews") or [])
        scout_result: dict = {
            "status": "disabled", "selected": [], "all": [],
            "calls": 0, "cost_usd": 0.0,
        }
        if job_name == OPPORTUNITY_RECHECK:
            scout_result["status"] = "skipped_recheck"
        defer_scout_for_expectations = bool(
            cfg.opportunity_v2_cfg.get("enabled", True)
            and job_name in {PRE_MARKET, POST_CLOSE}
        )
        if (use_openrouter_agents and reviewed_news and not defer_scout_for_expectations
                and job_name != OPPORTUNITY_RECHECK):
            try:
                from services import agents
                scout_result = agents.run_discovery_scout(
                    cfg, conn, run_id=run_id, job_name=job_name,
                    news_reviews=reviewed_news, quotes=quotes,
                    intraday_by_ticker=intraday_by_ticker, now=run_now,
                )
            except Exception as exc:
                log.exception("[%s] discovery scout failed; continuing with existing rules", job_name)
                scout_result = {
                    "status": "error", "selected": [], "all": [],
                    "calls": 0, "cost_usd": 0.0, "error": str(exc),
                }
        source_results["discovery_scout"] = {
            "status": scout_result.get("status"),
            "inputs": scout_result.get("input_count", 0),
            "selected": len(scout_result.get("selected", [])),
            "calls": scout_result.get("calls", 0),
            "cost_usd": scout_result.get("cost_usd", 0.0),
            "error": scout_result.get("error"),
        }
        scout_by_ticker = {
            str(item.get("ticker") or "").upper(): item
            for item in scout_result.get("selected", []) if item.get("ticker")
        }
        risk_news_reviews = list(reviewed_news)
        reviewed_keys = {
            (str(item.get("ticker") or "").upper(), str(item.get("headline") or ""))
            for item in reviewed_news
        }
        # The LLM classifier is optional. Objective destructive headline types
        # still block/reroute a technical setup when agents are unavailable.
        try:
            from services import event_monitor as event_monitor_module
            for raw_item in news_items:
                key = (str(raw_item.get("ticker") or "").upper(),
                       str(raw_item.get("headline") or ""))
                if key in reviewed_keys:
                    continue
                event_type = event_monitor_module.classify_event_type(key[1])
                if event_type not in {
                    "dilution", "bankruptcy", "recall", "lawsuit", "downgrade",
                }:
                    continue
                risk_news_reviews.append({
                    **raw_item, "event_type": event_type,
                    "event_strength": "high", "catalyst_quality": "weak",
                    "sentiment": "negative", "red_flags": [
                        "deterministic hidden-event safety classification"
                    ],
                })
        except Exception:
            log.exception("[%s] deterministic news-risk classification failed", job_name)
        for item in risk_news_reviews:
            scout = scout_by_ticker.get(str(item.get("ticker") or "").upper())
            if scout:
                item["discovery_scout"] = {
                    key: scout.get(key) for key in (
                        "decision", "recommended_mode", "priority_score", "confidence",
                        "time_horizon", "catalyst_assessment", "thesis", "key_risks",
                        "requires_opening_confirmation", "verified_catalyst",
                    )
                }
        agent_news_result["reviews"] = reviewed_news
        for item in scout_result.get("selected", []):
            if item.get("recommended_mode") != "speculative":
                continue
            ticker = str(item.get("ticker") or "").upper()
            if ticker and ticker in quotes and ticker not in spec_universe:
                spec_universe.append(ticker)

        for item in (event_items or []):
            ticker = str(item.get("ticker") or "").upper()
            if (ticker in quotes and (item.get("relative_volume") is not None
                                      or item.get("change_5m_pct") is not None)):
                event_as_of = item.get("as_of") or item.get("published_at")
                if event_as_of:
                    setattr(quotes[ticker], "market_as_of", event_as_of)
                    setattr(quotes[ticker], "source_checked_at", event_as_of)
                    setattr(quotes[ticker], "feed", item.get("feed") or "event_monitor")

        sector_status = {sw["sector"]: sw["status"] for sw in (report.get("sector_weights") or [])}
        if is_event_scope:
            # Business, earnings and SEC/IR evidence belong to the listed
            # underlying, never to a venue-prefixed MEXC contract. The
            # contract remains in ``spec_universe`` for execution/levels.
            opportunity_allowed = (
                {ticker for ticker in event_scope
                 if not mexc_stock_futures.is_mexc_stock_future(ticker)}
                | set(mexc_underlyings)
            )
        else:
            opportunity_allowed = set(strategic_universe.tickers(cfg, "opportunity"))
            opportunity_allowed.update(discovered_tickers)
            opportunity_allowed.update(business_discovered_tickers)
            opportunity_allowed.update(broad_changed_tickers)
            opportunity_allowed.update(
                ticker for ticker, item in scout_by_ticker.items()
                if item.get("recommended_mode") == "opportunity"
            )
            opportunity_allowed.update(
                str(row["ticker"]).upper() for row in holdings
                if str(row.get("mode") or "") == "opportunity"
            )
        opportunity_sectors = strategic_universe.primary_sector_map(
            cfg, "opportunity", report.get("sector_weights", [])
        )
        opportunity_sectors.update({
            ticker: cfg.sector_of(ticker) for ticker in discovered_tickers
            if cfg.sector_of(ticker)
        })
        expectation_by_ticker: dict[str, dict] = {}
        business_by_ticker: dict[str, dict] = {}
        # Bundle assembly also runs when automatic discovery is disabled.
        web_enrichment_by_ticker: dict[str, dict] = {}
        if cfg.opportunity_v2_cfg.get("enabled", True):
            business_universe = [
                ticker for ticker in opportunity_allowed if ticker in quotes
            ]
            if not cached_opportunity_state:
                try:
                    source_results["sec_companyfacts_discovery"] = sec_companyfacts.refresh(
                        cfg, conn, business_universe, now=storage_now
                    )
                except Exception as exc:
                    log.exception("[%s] discovery Company Facts refresh failed", job_name)
                    source_results["sec_companyfacts_discovery"] = {
                        "status": "degraded", "error": str(exc)
                    }
                try:
                    business_by_ticker = business_change.scan_universe(
                        cfg, conn, business_universe, quotes,
                        documents=[*business_discovery_docs, *news_items, *reviewed_news],
                        now=run_now,
                    )
                    board = business_change.discovery_board(
                        business_by_ticker,
                        limit=int(cfg.opportunity_discovery_v3_cfg.get(
                            "high_recall_board_limit", 100
                        )),
                    )
                    source_results["business_change"] = {
                        "status": "ok", "scanned": len(business_by_ticker),
                        "research_now": sum(
                            row.get("decision") == "RESEARCH_NOW"
                            for row in business_by_ticker.values()
                        ),
                        "risk_review": sum(
                            row.get("decision") == "RISK_REVIEW"
                            for row in business_by_ticker.values()
                        ),
                        "board_counts": {key: len(value) for key, value in board.items()},
                    }
                except Exception as exc:
                    log.exception("[%s] business-change discovery failed", job_name)
                    source_results["business_change"] = {"status": "degraded", "error": str(exc)}
            else:
                for ticker in business_universe:
                    saved = db.latest_business_change_state(conn, ticker)
                    if saved:
                        business_by_ticker[ticker] = saved
                source_results["business_change"] = {
                    "status": "cached", "loaded": len(business_by_ticker)
                }
            priority = [
                ticker for ticker, state_row in sorted(
                    business_by_ticker.items(),
                    key=lambda item: -float(item[1].get("discovery_priority") or 0),
                )
                if state_row.get("decision") in {"RESEARCH_NOW", "RISK_REVIEW", "WATCH"}
            ] + [
                str(item.get("ticker") or "").upper()
                for item in reviewed_news + list(scout_by_ticker.values())
                if item.get("ticker")
            ]
            priority = list(dict.fromkeys(priority))
            remaining = sorted(
                ticker for ticker in opportunity_allowed
                if ticker in quotes and ticker not in set(priority)
            )
            if remaining:
                limit = max(int(cfg.opportunity_v2_cfg.get(
                    "provider_tickers_per_run", 8
                )), 1)
                cycle = max((len(remaining) + limit - 1) // limit, 1)
                slot = (run_now.date().toordinal() * 2
                        + (1 if job_name == "mid_session" else 0)) % cycle
                start = slot * limit
                priority.extend(remaining[start:start + limit])
            refresh_limit = max(
                int(cfg.opportunity_v2_cfg.get("provider_tickers_per_run", 8)),
                int(cfg.opportunity_discovery_v3_cfg.get("enrichment_limit", 20)), 1,
            )
            refreshed_count = 0
            estimate_attempts: set[str] = set()
            estimate_recovery_limit = max(
                int(cfg.opportunity_v2_cfg.get("provider_tickers_per_run", 8)), 1
            )

            def refresh_estimates_for(ticker: str) -> bool:
                if ticker in estimate_attempts:
                    return False
                if job_name != POST_CLOSE and not (
                    job_name == PRE_MARKET
                    and len(estimate_attempts) < estimate_recovery_limit
                    and _opportunity_estimates_due(conn, ticker, as_of=run_now)
                ):
                    return False
                estimate_attempts.add(ticker)
                return True

            if not cached_opportunity_state:
                try:
                    refresh_estimate_symbols = {
                        ticker for ticker in priority[:refresh_limit]
                        if refresh_estimates_for(ticker)
                    }
                    provider_types = {
                        ticker: _opportunity_instrument_type(cfg, conn, ticker)
                        for ticker in priority[:refresh_limit]
                    }
                    refreshed = expectation_change.scan_universe(
                        cfg, conn, priority[:refresh_limit], quotes,
                        news_reviews=reviewed_news,
                        business_by_ticker=business_by_ticker, now=run_now,
                        provider_fetcher=lambda local_cfg, ticker: (
                            expectation_change.collect_provider_data(
                                local_cfg, ticker,
                                include_estimates=ticker in refresh_estimate_symbols,
                                instrument_type=provider_types.get(ticker),
                            )
                        ),
                    )
                    expectation_by_ticker.update(refreshed)
                    refreshed_count = len(refreshed)
                except Exception as exc:
                    # Revision feeds enrich discovery; a provider or persistence
                    # failure must degrade the scan, not stop every portfolio mode.
                    log.exception("[%s] expectation-change scan failed", job_name)
                    source_results["expectation_change"] = {
                        "status": "degraded", "error": str(exc), "refreshed": 0,
                    }
            for ticker in opportunity_allowed:
                if ticker not in expectation_by_ticker:
                    saved = db.latest_opportunity_revision_state(conn, ticker)
                    if saved:
                        expectation_by_ticker[ticker] = saved
            if business_by_ticker:
                business_by_ticker = business_change.rescore_with_expectations(
                    cfg, conn, business_by_ticker, expectation_by_ticker, quotes
                )
                for ticker, state_row in expectation_by_ticker.items():
                    business_state = business_by_ticker.get(ticker)
                    if not business_state:
                        continue
                    state_row["business_change"] = business_state
                    state_row["discovery_priority"] = business_state.get("discovery_priority")
                    state_row["discovery_stage"] = business_state.get("discovery_stage")
                    if business_state.get("decision") == "RISK_REVIEW":
                        state_row["decision"] = "RISK_REVIEW"
                        state_row["subtype"] = "TURNAROUND"
                    elif (business_state.get("decision") == "RESEARCH_NOW"
                          and state_row.get("decision") != "RISK_REVIEW"):
                        state_row["decision"] = "RESEARCH_NOW"
                        if state_row.get("subtype") == "QUALITY_DIP":
                            state_row["subtype"] = "RERATING"
                    db.upsert_opportunity_revision_state(conn, state_row)
            web_cfg = cfg.opportunity_discovery_v3_cfg.get("web_enrichment", {}) or {}
            if (job_name in {PRE_MARKET, POST_CLOSE} and web_cfg.get("enabled", True)
                    and web_cfg.get("auto_enabled", True) and business_by_ticker):
                auto_min = float(web_cfg.get("auto_discovery_priority_min", 72))
                auto_limit = max(int(web_cfg.get("auto_top_n", 3)), 0)
                ranked_web = [
                    (ticker, row) for ticker, row in sorted(
                        business_by_ticker.items(),
                        key=lambda item: -float(item[1].get("discovery_priority") or 0),
                    )
                    if float(row.get("discovery_priority") or 0) >= auto_min
                ][:auto_limit]
                web_runs = []
                # Retain the bounded research result until the final bundle is
                # assembled below.  Evidence is persisted immediately, but the
                # lifecycle record proves that the same cycle rebuilt its
                # deterministic bundle before scoring/agents can use it.
                if ranked_web:
                    auto_holdings = core_ig_qs.active_portfolio_holdings(cfg, conn)
                    auto_state = portfolio.build_state(
                        auto_holdings, quotes, cfg.target_allocations,
                        cash_balance=(0.0 if core_ig_qs.enabled(cfg)
                                      else db.cash_balance(conn)),
                    )
                    for ticker, business_state in ranked_web:
                        try:
                            fundamentals = sec_companyfacts.context_for(
                                conn, [ticker]
                            ).get(ticker) or {}
                            valuation = valuation_context.resolve(
                                cfg, ticker,
                                known_forward_pe=getattr(quotes.get(ticker), "forward_pe", None),
                                sec_fundamentals=fundamentals,
                            )
                            universe_row = db.global_discovery_security(conn, ticker)
                            classification = opportunity_classification.classify(
                                cfg, ticker, universe_row=universe_row,
                                metadata=valuation.get("company_metadata") or {},
                                conn=conn,
                            )
                            preliminary = opportunity_research.assemble_bundle(
                                cfg, conn, ticker, quote=quotes[ticker],
                                business_state=business_state,
                                expectation_state=expectation_by_ticker.get(ticker) or {},
                                valuation=valuation, state=auto_state, as_of=run_now,
                                universe_row=universe_row, classification=classification,
                                sec_fundamentals=fundamentals,
                                provider_status={"sec": "CHECKED", "company_ir": "CHECKED"},
                            )
                            critical = (preliminary.get("research_completeness") or {}).get(
                                "critical_failures") or []
                            material_gaps = [
                                row for row in (
                                    (preliminary.get("research_completeness") or {}).get(
                                        "gap_audit") or []
                                )
                                if row.get("required_for_capital")
                                and row.get("gap_class") in {
                                    "PROVIDER_NO_COVERAGE", "PROVIDER_UNAVAILABLE",
                                    "EXTRACTION_MISS", "ENTITY_MAPPING_MISS",
                                    "DOCUMENT_MISS", "DERIVABLE_BUT_NOT_COMPUTED",
                                }
                            ]
                            if not critical and not material_gaps:
                                web_runs.append({
                                    "ticker": ticker, "status": "SKIPPED_COMPLETE",
                                    "pages": 0, "evidence": 0,
                                    "pre_enrichment_critical_gaps": [], "elapsed_ms": 0,
                                    "cache_hits": 0,
                                })
                                continue
                            web = web_research_gateway.gateway(cfg, conn).enrich(
                                ticker, preliminary, as_of=run_now,
                                mode="OPPORTUNITY_AUTO", persist=True,
                                requester=f"{job_name}:opportunity_auto",
                            )
                            web_enrichment_by_ticker[ticker] = web
                            documents = list(web.get("_business_documents") or [])
                            if documents:
                                refreshed_business = business_change.scan_universe(
                                    cfg, conn, [ticker], quotes, documents=documents,
                                    expectations={ticker: expectation_by_ticker.get(ticker) or {}},
                                    now=run_now, persist=True,
                                ).get(ticker) or business_state
                                # Re-evaluate analyst/estimate and fundamental-inflexion
                                # state against the enriched business evidence. Without
                                # this bounded second pass, the final bundle could retain
                                # a pre-enrichment zero despite a new official release.
                                enriched_instrument_type = _opportunity_instrument_type(
                                    cfg, conn, ticker
                                )
                                refresh_enriched_estimates = refresh_estimates_for(ticker)
                                refreshed_expectation = expectation_change.scan_universe(
                                    cfg, conn, [ticker], quotes,
                                    business_by_ticker={ticker: refreshed_business}, now=run_now,
                                    provider_fetcher=lambda local_cfg, symbol: (
                                        expectation_change.collect_provider_data(
                                            local_cfg, symbol,
                                            include_estimates=refresh_enriched_estimates,
                                            instrument_type=enriched_instrument_type,
                                        )
                                    ),
                                ).get(ticker)
                                if refreshed_expectation:
                                    expectation_by_ticker[ticker] = refreshed_expectation
                                refreshed_business = business_change.rescore_with_expectations(
                                    cfg, conn, {ticker: refreshed_business},
                                    expectation_by_ticker, quotes, now=run_now, persist=True,
                                ).get(ticker) or refreshed_business
                                business_by_ticker[ticker] = refreshed_business
                                if ticker in expectation_by_ticker:
                                    expectation_by_ticker[ticker]["business_change"] = refreshed_business
                            lifecycle = dict(web.get("bundle_lifecycle") or {})
                            web_runs.append({
                                "ticker": ticker, "status": web.get("status"),
                                "pages": web.get("pages_reviewed"),
                                "evidence": len(web.get("evidence") or []),
                                "pre_enrichment_critical_gaps": critical,
                                "elapsed_ms": web.get("elapsed_ms"),
                                "cache_hits": web.get("cache_hits", 0),
                                "web_research_calls": web.get("web_research_calls", 0),
                                "page_requests": web.get("page_requests", 0),
                                "bundle_lifecycle": lifecycle,
                            })
                        except Exception as exc:
                            log.warning("[%s] bounded web enrichment failed for %s: %s",
                                        job_name, ticker, type(exc).__name__)
                            web_runs.append({"ticker": ticker, "status": "DATA_DEGRADED",
                                             "error": type(exc).__name__})
                source_results["opportunity_web_enrichment"] = {
                    "status": "ok", "candidates": len(ranked_web), "runs": web_runs,
                    "llm_calls": 0,
                }
            source_results.setdefault("expectation_change", {
                "status": "ok", "refreshed": refreshed_count,
                "available_states": len(expectation_by_ticker),
                "provider_tickers": min(len(priority), refresh_limit),
            })
            if defer_scout_for_expectations and use_openrouter_agents:
                expectation_scout_items = []
                for ticker, state_row in expectation_by_ticker.items():
                    decision = str(state_row.get("decision") or "IGNORE")
                    if decision == "IGNORE":
                        continue
                    score_value = float(state_row.get("opportunity_quality") or 0.0)
                    business_state = (state_row.get("business_change")
                                      or business_by_ticker.get(ticker) or {})
                    discovery_priority = float(
                        business_state.get("discovery_priority") or 0.0
                    )
                    triggers = business_state.get("triggers") or []
                    evidence = (business_state.get("latest_snapshot") or {}).get(
                        "evidence"
                    ) or []
                    expectation_scout_items.append({
                        "ticker": ticker,
                        "headline": (
                            f"{ticker} structured expectation change: "
                            f"{state_row.get('subtype') or 'OPPORTUNITY'}"
                        ),
                        "source": "deterministic expectation-change engine",
                        "source_tier": "trusted",
                        "ingest_provider": "internal_structured",
                        "published_at": state_row.get("updated_at"),
                        "event_type": "business_transformation",
                        "event_strength": "high" if max(
                            score_value, discovery_priority
                        ) >= 70 else "medium",
                        "catalyst_quality": "strong" if float(
                            business_state.get("business_change_score") or 0
                        ) >= 70 else "medium",
                        "sentiment": "negative" if decision == "RISK_REVIEW" else "positive",
                        "already_priced_in": "unknown",
                        "affected_modes": ["opportunity"],
                        "summary": "; ".join([
                            *[str(row.get("class") or "") for row in triggers[:6]],
                            *(state_row.get("reasons") or []),
                        ])[:500],
                        "red_flags": (["fundamental reset or deteriorating estimates"]
                                      if decision == "RISK_REVIEW" else []),
                        "discovery_priority": discovery_priority,
                        "discovery_stage": business_state.get("discovery_stage"),
                        "business_change": {
                            "decision": business_state.get("decision"),
                            "triggers": triggers[:10],
                            "discovery_confidence": business_state.get(
                                "discovery_confidence"
                            ),
                        },
                        "evidence_registry": evidence[:20],
                        "data_gaps": business_state.get("data_gaps") or [],
                    })
                combined_scout_inputs = [*reviewed_news, *expectation_scout_items]
                if combined_scout_inputs:
                    try:
                        from services import agents
                        scout_result = agents.run_discovery_scout(
                            cfg, conn, run_id=run_id, job_name=job_name,
                            news_reviews=combined_scout_inputs, quotes=quotes,
                            intraday_by_ticker=intraday_by_ticker, now=run_now,
                        )
                    except Exception as exc:
                        log.exception("[%s] deferred discovery scout failed", job_name)
                        scout_result = {
                            "status": "error", "selected": [], "all": [],
                            "calls": 0, "cost_usd": 0.0, "error": str(exc),
                        }
                    source_results["discovery_scout"] = {
                        "status": scout_result.get("status"),
                        "inputs": scout_result.get("input_count", 0),
                        "selected": len(scout_result.get("selected", [])),
                        "calls": scout_result.get("calls", 0),
                        "cost_usd": scout_result.get("cost_usd", 0.0),
                        "error": scout_result.get("error"),
                    }
                    scout_by_ticker = {
                        str(item.get("ticker") or "").upper(): item
                        for item in scout_result.get("selected", []) if item.get("ticker")
                    }
                    opportunity_allowed.update(
                        ticker for ticker, item in scout_by_ticker.items()
                        if item.get("recommended_mode") == "opportunity"
                    )
                    for item in scout_result.get("selected", []):
                        if item.get("recommended_mode") != "speculative":
                            continue
                        ticker = str(item.get("ticker") or "").upper()
                        if (include_speculative_mode and ticker and ticker in quotes
                                and ticker not in spec_universe):
                            spec_universe.append(ticker)
        narrative_by_ticker: dict[str, dict] = {}
        opportunity_narrative_enabled = bool(
            cfg.opportunity_discovery_v3_cfg.get("narrative_scan_enabled", True)
        )
        opportunity_narrative_tickers = (
            public_narrative.active_mention_tickers(
                conn, [ticker for ticker in opportunity_allowed if ticker in quotes],
                cfg.public_narrative_cfg,
            )
            if opportunity_narrative_enabled else []
        )
        if opportunity_narrative_tickers:
            try:
                narrative_by_ticker.update(public_narrative.scan_narrative(
                    cfg, conn, opportunity_narrative_tickers
                ))
                if cfg.social_watch_cfg.get("enabled") and cfg.is_reddit_configured():
                    narrative_by_ticker.update(social_watch.scan_narrative(
                        cfg, conn, opportunity_narrative_tickers
                    ))
            except Exception:
                log.exception("[%s] Opportunity narrative watch failed", job_name)

        opportunities = opportunity.find_opportunities(
            cfg, sector_status, quotes, whale_by_ticker, insider_by_ticker,
            news_reviews=reviewed_news, allowed_tickers=opportunity_allowed,
            sector_by_ticker=opportunity_sectors,
            expectation_by_ticker=expectation_by_ticker,
            narrative_by_ticker=narrative_by_ticker,
        )
        calendar_tickers = list(dict.fromkeys(
            [item["ticker"] for item in report.get("buy_candidates", [])]
            + [item["ticker"] for item in opportunities]
            + [mexc_stock_futures.calendar_ticker_for_ticker(ticker)
               if mexc_stock_futures.is_mexc_stock_future(ticker) else ticker
               for ticker in spec_universe
               if not tokenized_assets.is_configured_asset(cfg, ticker)
               and (not mexc_stock_futures.is_mexc_stock_future(ticker)
                    or mexc_stock_futures.calendar_ticker_for_ticker(ticker))]
        ))
        try:
            source_results["event_calendar"] = event_calendar.refresh(
                cfg, conn, calendar_tickers,
                priority_tickers=[
                    (mexc_stock_futures.calendar_ticker_for_ticker(ticker)
                     if mexc_stock_futures.is_mexc_stock_future(ticker) else ticker)
                    for ticker in spec_universe
                    if not tokenized_assets.is_configured_asset(cfg, ticker)
                    and (not mexc_stock_futures.is_mexc_stock_future(ticker)
                         or mexc_stock_futures.calendar_ticker_for_ticker(ticker))
                ],
                now=storage_now,
            )
        except Exception as exc:
            log.exception("[%s] event calendar refresh failed", job_name)
            source_results["event_calendar"] = {"status": "error", "error": str(exc)}
        report["_calendar_risks"] = event_calendar.apply_risks(
            cfg, conn, report, opportunities, quotes, now=storage_now,
            fast_lane_event=trigger_event,
        )
        data_quality.apply_candidate_freshness(
            cfg, report, opportunities, quotes, now=run_now
        )

        facts_targets = list(dict.fromkeys(
            [item["ticker"] for item in report.get("buy_candidates", [])]
            + [item["ticker"] for item in opportunities]
            + [mexc_stock_futures.calendar_ticker_for_ticker(ticker)
               if mexc_stock_futures.is_mexc_stock_future(ticker) else ticker
               for ticker in spec_universe
               if not tokenized_assets.is_configured_asset(cfg, ticker)
               and (not mexc_stock_futures.is_mexc_stock_future(ticker)
                    or mexc_stock_futures.calendar_ticker_for_ticker(ticker))]
        ))
        if job_name == OPPORTUNITY_RECHECK:
            source_results["sec_companyfacts"] = {
                "status": "cached_recheck", "tickers": len(facts_targets),
            }
        else:
            try:
                source_results["sec_companyfacts"] = sec_companyfacts.refresh(
                    cfg, conn, facts_targets, now=storage_now
                )
            except Exception as exc:
                log.exception("[%s] SEC Company Facts refresh failed", job_name)
                source_results["sec_companyfacts"] = {"status": "error", "error": str(exc)}
        facts_context = sec_companyfacts.context_for(conn, facts_targets)
        facts_context = mexc_stock_futures.mirror_underlying_context(
            cfg, conn, mexc_requested, facts_context
        )
        report["_sec_companyfacts"] = facts_context
        for item in report.get("buy_candidates", []):
            item["sec_fundamentals"] = facts_context.get(item["ticker"])
        for item in opportunities:
            item["sec_fundamentals"] = facts_context.get(item["ticker"])
        try:
            source_results["post_earnings_safety"] = post_earnings.enrich_opportunities(
                cfg, opportunities, quotes, reviewed_news, now=storage_now,
                history_loader=lambda ticker: provider.get_ohlc_history(ticker),
            )
        except Exception as exc:
            # This is a capital-safety layer. A failure must not manufacture an
            # overreaction bonus; trade construction will see no eligible
            # post-event override and remain conservative.
            log.exception("[%s] post-earnings safety enrichment failed", job_name)
            source_results["post_earnings_safety"] = {"status": "error", "error": str(exc)}
        try:
            universe_cfg = cfg.strategy.get("strategic_universe", {}) or {}
            discovery_cfg = cfg.opportunity_discovery_v3_cfg or {}
            source_results["opportunity_valuation_context"] = valuation_context.enrich(
                cfg, opportunities,
                limit=int(universe_cfg.get("opportunity_valuation_context_limit", 3)),
                priority_min=float(discovery_cfg.get("research_priority_min", 58)),
                extended_limit=int(universe_cfg.get(
                    "opportunity_signal_valuation_context_limit", 8
                )),
                fundamentals_by_ticker=facts_context,
            )
        except Exception as exc:
            # Valuation provenance is enrichment, not a reason to lose the
            # rule-based scan. Every unavailable result remains explicit.
            log.exception("[%s] opportunity valuation context failed", job_name)
            source_results["opportunity_valuation_context"] = {
                "status": "error", "error": str(exc),
            }
        core_event_cutoff = (storage_now - timedelta(days=180)).isoformat(timespec="seconds")
        for item in report.get("buy_candidates", []):
            recent_events = db.market_events_for_ticker(
                conn, item["ticker"], core_event_cutoff
            )
            item["negative_event_types"] = [
                str(event["event_type"]) for event in recent_events
                if str(event["event_type"] or "").lower()
                in {"dilution", "convertible_notes", "secondary_offering"}
            ]
        report["_source_results"] = source_results
        report["_business_change"] = business_by_ticker
        report["_discovered_tickers"] = all_discovered_rows
        report["_discovery_scout"] = scout_result.get("selected", [])

        # Scan speculative names and any late Opportunity candidate introduced
        # by a deferred scout/test adapter. Already scanned Opportunity names
        # are excluded so one cycle does not write duplicate snapshots.
        late_opportunity_tickers = (
            [str(item.get("ticker") or "").upper() for item in opportunities
             if str(item.get("ticker") or "").upper()
             not in set(opportunity_narrative_tickers)]
            if opportunity_narrative_enabled else []
        )
        if (use_social and spec_universe) or late_opportunity_tickers:
            try:
                speculative_narrative_tickers = (
                    [ticker for ticker in spec_universe
                     if not tokenized_assets.is_configured_asset(cfg, ticker)
                     and not mexc_stock_futures.is_mexc_stock_future(ticker)]
                    + mexc_underlyings
                ) if use_social else []
                narrative_scan_tickers = list(dict.fromkeys(
                    speculative_narrative_tickers + late_opportunity_tickers
                ))
                narrative_by_ticker.update(public_narrative.scan_narrative(
                    cfg, conn, narrative_scan_tickers
                ))
                if cfg.social_watch_cfg.get("enabled") and cfg.is_reddit_configured():
                    narrative_by_ticker.update(
                        social_watch.scan_narrative(cfg, conn, narrative_scan_tickers)
                    )
            except Exception:
                log.exception("[%s] public narrative watch failed", job_name)
        narrative_by_ticker = mexc_stock_futures.mirror_underlying_context(
            cfg, conn, mexc_requested, narrative_by_ticker
        )
        for item in opportunities:
            ticker = str(item.get("ticker") or "").upper()
            if ticker in narrative_by_ticker:
                item.setdefault("narrative_context", narrative_by_ticker[ticker])
        tickers_with_thesis = {t for t in spec_universe if db.get_theses(conn, t)}
        for ticker in mexc_requested:
            row = mexc_stock_futures.active_contract_for_ticker(conn, ticker)
            if row and db.get_theses(conn, str(row["underlying_ticker"]).upper()):
                tickers_with_thesis.add(ticker)

        refresh_trades = getattr(provider, "refresh_quotes_with_latest_trades", None)
        if callable(refresh_trades) and opportunities:
            quotes = refresh_trades(
                quotes, [str(item.get("ticker") or "").upper() for item in opportunities],
            )

        holdings_dicts = core_ig_qs.active_portfolio_holdings(cfg, conn)
        state = portfolio.build_state(holdings_dicts, quotes, cfg.target_allocations,
                                      cash_balance=(0.0 if core_ig_qs.enabled(cfg)
                                                    else db.cash_balance(conn)))
        try:
            research_bundles = {}
            for item in opportunities:
                ticker = str(item.get("ticker") or "").upper()
                if not ticker or ticker not in quotes:
                    continue
                valuation = item.get("valuation_context") or {
                    "valuation_status": item.get("valuation_status", "UNAVAILABLE"),
                    "valuation_source": item.get("valuation_source"),
                    "valuation_timestamp": item.get("valuation_timestamp"),
                    "valuation_reason": item.get("valuation_reason"),
                    "metrics": {}, "normalization": {"status": "NOT_REQUIRED"},
                }
                valuation = valuation_context.hydrate_from_sec(
                    valuation, facts_context.get(ticker),
                )
                item["valuation_context"] = valuation
                item["valuation_status"] = valuation.get("valuation_status", "UNAVAILABLE")
                item["valuation_source"] = valuation.get("valuation_source")
                item["valuation_timestamp"] = valuation.get("valuation_timestamp")
                item["valuation_reason"] = valuation.get("valuation_reason")
                classification = opportunity_classification.classify(
                    cfg, ticker, universe_row=db.global_discovery_security(conn, ticker),
                    metadata=valuation.get("company_metadata") or {}, conn=conn,
                )
                bundle = research_bundles[ticker] = opportunity_research.assemble_bundle(
                    cfg, conn, ticker, quote=quotes[ticker],
                    business_state=business_by_ticker.get(ticker) or item.get("business_change") or {},
                    expectation_state=expectation_by_ticker.get(ticker) or item.get("expectation_change") or {},
                    valuation=valuation, state=state,
                    as_of=datetime.now(run_now.tzinfo),
                    universe_row=db.global_discovery_security(conn, ticker),
                    classification=classification,
                    sec_fundamentals=facts_context.get(ticker),
                    provider_status={
                        "sec": (source_results.get("sec_companyfacts") or {}).get(
                            "status", "CHECKED"),
                        "company_ir": "CHECKED",
                    },
                    event_context=opportunity_research.event_context_from_calendar(
                        item.get("calendar_risk")
                    ),
                    narrative_context=(item.get("narrative_context")
                                       or narrative_by_ticker.get(ticker) or {}),
                    web_research=web_enrichment_by_ticker.get(ticker),
                )
                _sync_opportunity_quote_and_timing(item, quotes[ticker], bundle)
                if ticker in web_enrichment_by_ticker:
                    lifecycle = dict(
                        (web_enrichment_by_ticker[ticker].get("bundle_lifecycle") or {})
                    )
                    lifecycle["status"] = (
                        "CONSUMED" if lifecycle.get("evidence_added", 0)
                        else lifecycle.get("status", "NO_ACCEPTED_EVIDENCE")
                    )
                    lifecycle["final_bundle_fingerprint"] = bundle["bundle_fingerprint"]
                    bundle["web_research_lifecycle"] = lifecycle
                    bundle.setdefault("web_research", {})["bundle_lifecycle"] = lifecycle
                db.save_opportunity_trace(conn, {
                    "ticker": ticker, "as_of": bundle["as_of"],
                    "stage": "DETERMINISTIC_ENRICHMENT",
                    "decision": bundle.get("deterministic_floor"),
                    "payload": opportunity_research.compact_bundle(bundle),
                    "fingerprint": bundle["bundle_fingerprint"],
                })
                db.mark_changed_ticker_status(
                    conn, ticker,
                    "RESEARCHED" if bundle.get("deterministic_floor") in {
                        "RESEARCH_NOW", "PARTIAL", "SEND", "RISK_REVIEW"
                    } else "ENRICHED",
                )
            report["_opportunity_research_bundles"] = research_bundles
            source_results["opportunity_research_bundle"] = {
                "status": "ok", "bundles": len(research_bundles),
                "research_now": sum(
                    row.get("deterministic_floor") == "RESEARCH_NOW"
                    for row in research_bundles.values()
                ),
            }
        except Exception as exc:
            log.exception("[%s] opportunity research bundle assembly failed", job_name)
            report["_opportunity_research_bundles"] = {}
            source_results["opportunity_research_bundle"] = {
                "status": "degraded", "error": str(exc),
            }

        audit_records: list[dict] = []
        signal_report = report
        signal_opportunities = opportunities
        signal_spec_universe = spec_universe
        if scoped_tickers:
            scope = {ticker.upper() for ticker in scoped_tickers}
            signal_report = dict(report)
            signal_report["buy_candidates"] = [
                item for item in report.get("buy_candidates", [])
                if str(item.get("ticker", "")).upper() in scope
            ]
            signal_opportunities = [
                item for item in opportunities
                if str(item.get("ticker", "")).upper() in scope
            ]
            signal_spec_universe = [ticker for ticker in spec_universe if ticker.upper() in scope]
            if (scoped_modes and "speculative" in scoped_modes
                    and cfg.speculative_cfg.get("allow_event_tickers_from_main_watchlist", False)):
                signal_spec_universe = list(scope)

        event_features_by_ticker = {
            ticker: {
                "change_pct": item.get("change_pct"),
                "relative_volume": item.get("relative_volume"),
                "change_5m_pct": item.get("change_5m_pct"),
                "change_15m_pct": item.get("change_15m_pct"),
                "distance_from_vwap_pct": item.get("distance_from_vwap_pct"),
                "session_dollar_volume": item.get("session_dollar_volume"),
                "above_previous_day_high": item.get("above_previous_day_high"),
                "as_of": item.get("as_of"), "source": item.get("source"),
                "feed": item.get("feed"),
            }
            for ticker, item in intraday_by_ticker.items()
        }
        for item in mexc_stock_futures.contract_snapshots_from_underlyings(
                cfg, conn, list(intraday_by_ticker.values())):
            event_features_by_ticker[str(item["ticker"]).upper()] = {
                "change_pct": item.get("change_pct"),
                "relative_volume": item.get("relative_volume"),
                "change_5m_pct": item.get("change_5m_pct"),
                "change_15m_pct": item.get("change_15m_pct"),
                "distance_from_vwap_pct": item.get("distance_from_vwap_pct"),
                "session_dollar_volume": item.get("session_dollar_volume"),
                "above_previous_day_high": item.get("above_previous_day_high"),
                "as_of": item.get("as_of"), "source": item.get("source"),
                "feed": item.get("feed"),
            }
        for item in (event_items or []):
            ticker = str(item.get("ticker", "")).upper()
            if not ticker:
                continue
            event_features_by_ticker.setdefault(ticker, {}).update({
                "event_type": item.get("event_type"),
                "event_strength": item.get("event_strength"),
                "change_pct": item.get("change_pct"),
                "relative_volume": item.get("relative_volume"),
                "change_5m_pct": item.get("change_5m_pct"),
                "change_15m_pct": item.get("change_15m_pct"),
                "distance_from_vwap_pct": item.get("distance_from_vwap_pct"),
                "session_dollar_volume": item.get("session_dollar_volume"),
                "above_previous_day_high": item.get("above_previous_day_high"),
                "options_activity_proxy": item.get("options_activity_proxy"),
                "as_of": item.get("occurred_at") or item.get("as_of"),
                "source": item.get("source"), "feed": item.get("feed"),
            })
        for item in reviewed_news:
            ticker = str(item.get("ticker") or "").upper()
            event_type = str(item.get("event_type") or "unknown").lower()
            if not ticker or event_type in {"noise", "unknown", "technical_setup"}:
                continue
            if str(item.get("event_strength") or "low").lower() not in {"medium", "high"}:
                continue
            blocked_types = {
                "bankruptcy", "recall", "dilution", "secondary_offering",
                "clinical_trial_setback", "fundamental_reset", "guidance_cut",
            }
            event_features_by_ticker.setdefault(ticker, {}).update({
                "event_type": event_type,
                "event_strength": item.get("event_strength"),
                "material_event": True,
                "event_risk": "BLOCKED" if event_type in blocked_types else "HIGH",
                "published_at": item.get("published_at"),
                "source": item.get("source"),
                "source_tier": item.get("source_tier"),
            })
        for ticker, item in scout_by_ticker.items():
            event_features_by_ticker.setdefault(ticker, {}).update({
                "event_type": item.get("event_type"),
                "event_strength": item.get("event_strength"),
                "source": item.get("source"),
                "source_tier": item.get("source_tier"),
                "as_of": item.get("published_at"),
                "discovery_scout": True,
                "scout_priority_score": item.get("priority_score"),
                "scout_confidence": item.get("confidence"),
                "scout_verified_catalyst": bool(item.get("verified_catalyst")),
                "requires_opening_confirmation": bool(
                    item.get("requires_opening_confirmation")
                ),
            })
        shortlist_per_lane = max(int(cfg.trade_signals_cfg.get(
            "review_candidates_per_lane", 1
        )), 1)
        speculative_multiplier = score_multiplier
        if job_name == PRE_MARKET:
            speculative_multiplier = float(cfg.routine_jobs_cfg.get(
                "pre_market", {}
            ).get("speculative_min_score_multiplier", score_multiplier))
        candidates = trade_signals.generate_signals(
            cfg, conn, signal_report, state, signal_opportunities, quotes, signal_spec_universe,
            whale_by_ticker, insider_by_ticker, narrative_by_ticker, tickers_with_thesis,
            score_multiplier=score_multiplier, audit=audit_records,
            event_features_by_ticker=event_features_by_ticker,
            max_candidates_per_lane=shortlist_per_lane,
            speculative_score_multiplier=speculative_multiplier)
        for candidate in candidates:
            scout = scout_by_ticker.get(candidate.ticker.upper())
            if scout:
                candidate.ai_review_details["discovery_scout"] = {
                    key: scout.get(key) for key in (
                        "decision", "recommended_mode", "priority_score", "confidence",
                        "time_horizon", "catalyst_assessment", "thesis", "key_risks",
                        "requires_opening_confirmation", "verified_catalyst",
                    )
                }
        if scoped_modes:
            candidates = [candidate for candidate in candidates if candidate.mode in scoped_modes]
        elif job_name == MID_SESSION and cfg.opportunity_v2_cfg.get("enabled", True):
            # Opportunity v2 is daily/weekly and runs pre-market + post-close.
            # Removing it from the intraday review stage keeps specialist LLM
            # calls flat while Speculative retains its live-session cadence.
            candidates = [
                candidate for candidate in candidates
                if candidate.mode != trade_signals.OPPORTUNITY
            ]
        if job_name == EVENT_TRIGGER and len(candidates) > 1:
            candidates = [max(candidates, key=lambda candidate: candidate.score)]
        candidates_count = len(candidates)
        rule_candidates = list(candidates)
        # Data-integrity alerts are deterministic diagnostics, not trade ideas.
        # Never spend LLM budget reviewing a candidate for which precise
        # analysis was intentionally blocked.
        data_blocked_candidates = [
            candidate for candidate in candidates if candidate.action == "data_blocked"
        ]
        candidates = [
            candidate for candidate in candidates if candidate.action != "data_blocked"
        ]

        report["_candidate_features"] = {
            f"{row['mode']}:{row['ticker']}": row.get("features", {})
            for row in audit_records
        }
        report["_whale_insider_events"] = {
            ticker: {
                "whale": [_ownership_event_payload(event) for event in events[:10]],
                "insider": [_ownership_event_payload(event)
                            for event in insider_by_ticker.get(ticker, [])[:10]],
            }
            for ticker, events in whale_by_ticker.items()
        }
        for ticker, events in insider_by_ticker.items():
            report["_whale_insider_events"].setdefault(ticker, {"whale": [], "insider": []})
            report["_whale_insider_events"][ticker]["insider"] = [
                _ownership_event_payload(event) for event in events[:10]
            ]
        report["_recent_outcomes"] = [dict(row) | {"source": "trade_signals"}
                                      for row in conn.execute(
            """SELECT created_at, ticker, mode, status, score, confidence
               FROM trade_signals WHERE status!='pending'
               ORDER BY id DESC LIMIT 20"""
        ).fetchall()]
        report["_recent_outcomes"] += [dict(row) | {"source": "alerts"}
                                       for row in conn.execute(
            """SELECT created_at, ticker, mode, outcome AS status, score
               FROM alerts WHERE outcome!='pending'
               ORDER BY id DESC LIMIT 20"""
        ).fetchall()]
        audit_context = {
            (row["ticker"], row["mode"]): row for row in audit_records if row.get("selected")
        }
        for row in audit_records:
            if not row.get("selected"):
                agent_storage.save_rule_decision_audit(
                    conn, run_id=run_id, job_name=job_name, record=row
                )

        ai_status: dict = {"provider": None, "status": None, "request_id": None,
                           "prompt_path": None, "response_path": None}
        candidate_audit_saved = False
        if use_openrouter_agents and candidates:
            try:
                from services import agents
                candidate_news = agent_news_result.get("reviews") or mexc_stock_futures.alias_underlying_news(
                    cfg, conn, mexc_requested, news_items
                )
                candidates, ai_status = agents.review_candidates(
                    cfg, conn, run_id=run_id, job_name=job_name, report=report,
                    candidates=candidates, news_reviews=candidate_news, quotes=quotes,
                    audit_context=audit_context)
                candidate_audit_saved = True
                ai_status["news_agent_status"] = agent_news_result.get("status")
                ai_status["news_agent_calls"] = agent_news_result.get("calls", 0)
                ai_status["discovery_scout_status"] = scout_result.get("status")
                ai_status["discovery_scout_calls"] = scout_result.get("calls", 0)
                ai_status["agent_calls"] = (
                    ai_status.get("agent_calls", 0)
                    + agent_news_result.get("calls", 0)
                    + scout_result.get("calls", 0)
                )
                ai_status["agent_cost_usd"] = round(
                    float(ai_status.get("agent_cost_usd", 0.0))
                    + float(agent_news_result.get("cost_usd", 0.0))
                    + float(scout_result.get("cost_usd", 0.0)), 6)
            except Exception:
                log.exception("[%s] OpenRouter agents failed; keeping rule candidates", job_name)
                ai_status = {"provider": "openrouter", "status": "fallback_rules",
                             "request_id": None, "prompt_path": None, "response_path": None}
        elif use_openrouter_agents and (
                agent_news_result.get("status") in {"applied", "cached"}
                or scout_result.get("status") in {"applied", "cached"}):
            ai_status = {"provider": "openrouter", "status": "enriched",
                          "request_id": None, "prompt_path": None, "response_path": None,
                          "agent_calls": (agent_news_result.get("calls", 0)
                                          + scout_result.get("calls", 0)),
                          "agent_cost_usd": round(
                              float(agent_news_result.get("cost_usd", 0.0))
                              + float(scout_result.get("cost_usd", 0.0)), 6),
                          "news_agent_status": agent_news_result.get("status"),
                          "discovery_scout_status": scout_result.get("status"),
                          "discovery_scout_calls": scout_result.get("calls", 0)}
        elif want_legacy_ai and candidates:
            snapshot = ai_reasoning.build_snapshot(cfg, report, candidates, news_summary=news_items[:10])
            candidates, ai_status = ai_reasoning.review(cfg, conn, candidates, snapshot, job_name)
        # Numeric readiness and activation are deterministic gates. Reapply
        # them after every agent path so an explanatory LLM verdict cannot
        # leave an old high entry score beside a WATCH/event block.
        for candidate in candidates:
            trade_signals.apply_event_risk_and_entry_consistency(
                candidate,
                (candidate.ai_review_details or {}).get("calendar_risk"),
            )
            if (candidate.mode == trade_signals.SPECULATIVE
                    and str((candidate.ai_review_details or {}).get(
                        "spec_style") or "MOMENTUM").upper() != "SWING"):
                details = candidate.ai_review_details
                event_check = _candidate_event_check(
                    candidate, agent_news_result,
                    checked_at=storage_now.isoformat(timespec="seconds"),
                )
                details["event_check"] = event_check
                details["require_explicit_event_check"] = True
                details.setdefault("decision_trace", {})["event_check"] = event_check
                # This must run after the per-ticker evidence check, not just
                # during initial signal construction when only batch news
                # status was known. It can only downgrade BUY -> Armed Watch.
                trade_signals.apply_speculative_event_provenance_policy(cfg, candidate)
            if candidate.mode == trade_signals.OPPORTUNITY:
                trade_signals.apply_opportunity_capital_safety(
                    cfg, conn, candidate,
                    bundle=(report.get("_opportunity_research_bundles") or {}).get(
                        candidate.ticker.upper()
                    ),
                    state=state,
                )
        candidates.extend(data_blocked_candidates)
        # Delivery and persistence have different needs: data-blocked rows
        # remain a durable diagnostic/audit record, but are deliberately
        # excluded from Telegram selection.
        delivery_candidates = trade_signals.select_final_signals(cfg, candidates)
        _record_opportunity_delivery_suppressions(
            conn, candidates, run_id=run_id, job_name=job_name, audit_context=audit_context,
        )
        candidates = delivery_candidates + [
            signal for signal in data_blocked_candidates
            if signal not in delivery_candidates
        ]
        # Persist a compact, per-signal explanation even when the LLM layer is
        # disabled or falls back. This makes every Telegram alert traceable to
        # its routine run, rules, inputs and any agent decision.
        for signal in candidates:
            signal.ai_review_details.setdefault("decision_trace", {}).update({
                "run_id": run_id,
                "job_name": job_name,
                "final_action": signal.action,
                "agent_pipeline_status": ai_status.get("status") or "rules_only",
            })
            # Agent availability is a delivery gate for direct speculative
            # actions. A rules-only fallback remains a monitored idea, but it
            # cannot become a Telegram BUY simply because the review quota was
            # depleted at the wrong moment.
            trade_signals.require_agent_confirmation_for_direct_buy(cfg, signal)
            if signal.mode == trade_signals.CORE:
                # Persist a recommendation only after all deterministic and
                # agent gates have left it in the final delivery set. This
                # prevents a pre-review shortlist from masquerading as a
                # Telegram-ready "BUY TODAY" recommendation.
                core_portfolio_manager.reconcile_signal(
                    conn, signal,
                    persist_recommendation=(
                        persist_signals and send and cfg.is_telegram_ready()
                    ),
                )
            signal.ai_review_details["decision_trace"]["final_action"] = signal.action
        if not candidate_audit_saved:
            final_keys = {(signal.ticker.upper(), signal.mode) for signal in candidates}
            for signal in rule_candidates:
                key = (signal.ticker.upper(), signal.mode)
                agent_storage.save_decision_audit(
                    conn, run_id=run_id, job_name=job_name, signal=signal,
                    final_action=(
                        signal.action if signal.action in {
                            "armed_watch", "watch", "data_blocked"
                        } else "send"
                    ) if key in final_keys else "reject",
                    rejected_reason=None if key in final_keys else "legacy AI review rejected",
                    context=audit_context.get(key),
                )
        ai_used = ai_status.get("status") in {"applied", "enriched", "partial"}

        if persist_signals:
            results, sent = _dedupe_persist_and_send(cfg, conn, candidates, send, job_name)
        else:
            results, sent = [], []

        would_send_json = (json.dumps(auto_apply_result["would_send"], ensure_ascii=False)
                          if auto_apply_result.get("would_send") else None)
        db.finish_routine_run(
            conn, run_id, status="ok", candidates_count=candidates_count,
            signals_generated_count=len(candidates), signals_sent_count=len(sent),
            ai_used=ai_used,
            payload_json=json.dumps(_routine_audit_payload(
                job_name=job_name, candidates=candidates,
                candidates_before_agents=candidates_count, ai_status=ai_status,
                source_results=source_results, audit_records=audit_records,
                data_blocked=data_blocked_candidates,
            ), ensure_ascii=False, default=str),
            ai_provider=ai_status.get("provider"), ai_status=ai_status.get("status"),
            request_id=ai_status.get("request_id"), prompt_path=ai_status.get("prompt_path"),
            response_path=ai_status.get("response_path"),
            auto_applied_request_id=auto_apply_result.get("request_id"),
            auto_apply_status=auto_apply_result.get("status"),
            auto_apply_signals_sent=auto_apply_result.get("signals_sent", 0),
            auto_apply_error=auto_apply_result.get("error"),
            llm_applied_at=auto_apply_result.get("applied_at"),
            auto_apply_would_send_count=auto_apply_result.get("would_send_count", 0),
            auto_apply_would_send_json=would_send_json)
        return {"run_id": run_id, "job_name": job_name, "candidates": candidates,
                "sent": sent, "ai_used": ai_used, "ai_status": ai_status, "results": results,
                "auto_apply": auto_apply_result, "source_results": source_results}
    except Exception as exc:
        log.exception("[%s] routine job failed", job_name)
        would_send_json = (json.dumps(auto_apply_result["would_send"], ensure_ascii=False)
                          if auto_apply_result.get("would_send") else None)
        db.finish_routine_run(
            conn, run_id, status="error", error=str(exc),
            auto_applied_request_id=auto_apply_result.get("request_id"),
            auto_apply_status=auto_apply_result.get("status"),
            auto_apply_signals_sent=auto_apply_result.get("signals_sent", 0),
            auto_apply_error=auto_apply_result.get("error"),
            llm_applied_at=auto_apply_result.get("applied_at"),
            auto_apply_would_send_count=auto_apply_result.get("would_send_count", 0),
            auto_apply_would_send_json=would_send_json)
        return {"run_id": run_id, "job_name": job_name, "candidates": [], "sent": [],
                "ai_used": False, "ai_status": {}, "results": [], "error": str(exc),
                "auto_apply": auto_apply_result}
    finally:
        # Covers interrupts as well as normal/error returns.  A stale lease is
        # still TTL-recovered defensively by the DB helper after a hard crash.
        db.release_routine_execution_lease(conn, run_id)


def _scope_event_news(items: list[dict], event_scope: set[str]) -> list[dict]:
    """Prevent an issuer-specific wake-up from consuming unrelated news reviews."""
    return [item for item in items if str(item.get("ticker") or "").upper() in event_scope]


def _record_opportunity_delivery_suppressions(conn, candidates, *, run_id, job_name,
                                               audit_context):
    for signal in candidates:
        reason = (signal.ai_review_details or {}).get("decision_trace", {}).get(
            "outbound_suppressed_reason"
        )
        if signal.mode == trade_signals.OPPORTUNITY and reason:
            agent_storage.save_decision_audit(
                conn, run_id=run_id, job_name=job_name, signal=signal,
                final_action="delivery_suppressed", agent_verdict=signal.ai_verdict,
                agent_confidence=signal.confidence, rejected_reason=reason,
                context=audit_context.get((signal.ticker.upper(), signal.mode)),
            )


def _sync_opportunity_quote_and_timing(item: dict[str, Any], quote: Any,
                                       bundle: dict[str, Any]) -> None:
    """Use one market observation for the bundle and signal construction."""
    for name in ("price", "drawdown_pct", "rsi", "ma20", "ma50", "ma200"):
        item[name] = getattr(quote, name, None)
    timing = bundle.get("entry_timing") or {}
    item["current_entry_timing"] = timing.get("score")
    item["timing_decision"] = timing.get("decision")
    item["timing_confidence"] = timing.get("confidence")


def _telegram_delivery_contract(sig: trade_signals.TradeSignal) -> dict[str, Any]:
    """Return whether a persisted signal may become a Telegram alert.

    A speculative ``watch`` is useful research state, but it is not proof that
    a live Armed Watch exists.  Outbound alerts are capital-adjacent: they
    require the same completed research/event contract plus a currently
    activatable technical setup.  CORE and Opportunity retain their existing
    delivery semantics.
    """
    if sig.mode != trade_signals.SPECULATIVE:
        return {"eligible": True, "reason_code": None, "reason": None}
    if sig.action != "armed_watch":
        return {
            "eligible": False,
            "reason_code": "RESEARCH_ONLY_WATCH",
            "reason": "plain speculative WATCH has no live Armed Watch lifecycle",
        }

    details = sig.ai_review_details or {}
    if str(details.get("watch_stage") or "").upper() == "WARM":
        return {
            "eligible": False,
            "reason_code": "WARM_WATCH_PENDING",
            "reason": "warm candidate is retained internally pending reviewed promotion",
        }
    if not bool(sig.activation_allowed):
        return {
            "eligible": False,
            "reason_code": "ACTIVATION_NOT_ALLOWED",
            "reason": "candidate cannot currently activate from its stored plan",
        }

    trace = details.get("decision_trace") or {}
    pipeline_status = str(trace.get("agent_pipeline_status") or "").lower()
    if pipeline_status != "applied":
        return {
            "eligible": False,
            "reason_code": "AGENT_PIPELINE_INCOMPLETE",
            "reason": "automatic speculative alert requires a completed agent pipeline",
        }
    if str(sig.ai_verdict or "").lower() not in {"watch", "approve", "send"}:
        return {
            "eligible": False,
            "reason_code": "FINAL_REVIEW_MISSING",
            "reason": "automatic speculative alert requires an explicit final-review verdict",
        }

    event_check = details.get("event_check") or trace.get("event_check") or {}
    setup = details.get("intraday_setup_v2") or {}
    lane = str(details.get("spec_lane") or setup.get("lane") or "").upper()
    event_status = str(event_check.get("status") or "").upper()
    expected_event_statuses = (
        {"MATERIAL_EVENT_PRESENT"}
        if lane == "EVENT_SPEC" else {"NO_MATERIAL_EVENT_RISK", "PASS"}
    )
    if (not bool(event_check.get("checked"))
            or not bool(event_check.get("ticker_scoped"))
            or event_status not in expected_event_statuses):
        return {
            "eligible": False,
            "reason_code": "EVENT_RESEARCH_INCOMPLETE",
            "reason": "automatic speculative alert requires a current ticker-scoped event check",
        }

    setup_type = str(setup.get("setup_type") or sig.setup_type or "").upper()
    if setup_type in {"", "NONE", "DATA_BLOCKED", "UNAVAILABLE"}:
        return {
            "eligible": False,
            "reason_code": "NO_VALID_TECHNICAL_SETUP",
            "reason": "technical engine did not confirm a structural setup",
        }
    if str(setup.get("status") or "").upper() != "CANDIDATE":
        return {
            "eligible": False,
            "reason_code": "SETUP_NOT_ACTIVATABLE",
            "reason": "technical setup is still a non-activatable observation",
        }
    if not bool(setup.get("activation_ready")):
        return {
            "eligible": False,
            "reason_code": "ACTIVATION_CONFIRMATION_PENDING",
            "reason": "technical setup lacks the required current confirmation",
        }
    return {"eligible": True, "reason_code": None, "reason": None}


def _dedupe_persist_and_send(cfg: Config, conn, candidates: list[trade_signals.TradeSignal],
                             send: bool, job_name: str) -> tuple[list, list[trade_signals.TradeSignal]]:
    """Shared tail: dedupe/upsert against pending trade_signals, send whatever
    is new-or-upgraded to Telegram, mark sent. Used by _run_job AND by the
    manual `llm-apply` CLI path (apply_llm_response below) so both go through
    the exact same dedupe/send logic."""
    # Validate capital-adjacent watches *before* the trade-signal record is
    # created and before Telegram eligibility is calculated.  Previously an
    # invalid plan could fail Armed Watch persistence but still be delivered
    # because the signal had already been persisted as ``armed_watch``.
    from services import armed_watch
    for sig in candidates:
        if trade_signals.quarantine_inverted_speculative_plan(sig):
            continue
        if sig.mode != trade_signals.SPECULATIVE or sig.action != "armed_watch":
            continue
        contract = armed_watch.activation_contract_status(cfg, sig)
        if contract.get("valid"):
            continue
        details = sig.ai_review_details
        details.setdefault("decision_trace", {})["activation_contract"] = contract
        details["activation_contract"] = contract
        sig.action = "data_blocked"
        sig.amount_usd = 0.0
        sig.risks = [*list(sig.risks or []), str(contract.get("reason"))]
        sig.risk_officer_reason = str(contract.get("reason"))
        sig.ai_reason = str(contract.get("reason"))
    results = trade_signals.dedupe_and_persist(cfg, conn, candidates)
    # An ARMED WATCH is durable monitoring state, not a one-shot Telegram
    # message. Persist/refresh it even during --no-send rehearsal runs; the
    # watcher itself still cannot execute a trade.
    for sig, signal_id, _is_new, _is_upgrade in results:
        if sig.action != "armed_watch":
            # The same canonical idea may have advanced from an armed entry
            # to BUY/WATCH. Its old monitor must not later fire a stale,
            # contradictory activation.
            db.cancel_armed_watches_for_signal(conn, signal_id)
            continue
        try:
            armed_watch.sync_signal(cfg, conn, sig, source_signal_id=signal_id)
        except Exception:
            log.exception("failed to persist armed watch for %s/%s", sig.mode, sig.ticker)
    sent: list[trade_signals.TradeSignal] = []
    suppressed_delivery = False
    deliverable_results = []
    for item in results:
        sig, signal_id, is_new, is_upgrade = item
        if sig.action == "data_blocked":
            continue
        delivery = _telegram_delivery_contract(sig)
        if delivery["eligible"]:
            deliverable_results.append(item)
            continue

        # Preserve every candidate for later research/recalculation, but do
        # not turn a passive or incomplete speculative observation into an
        # AUTO SPEC WATCH notification.  Record the suppression so quality
        # audits can distinguish a quiet candidate from a delivery failure.
        if (is_new or is_upgrade) and send and cfg.is_telegram_ready():
            db.record_trade_signal_delivery(
                conn,
                signal_id=signal_id,
                delivery_status="SUPPRESSED_NOT_READY",
                rendered_message=None,
                state_fingerprint=trade_signals.notification_state_fingerprint(sig),
                signal_snapshot=sig.as_dict(),
                error=f"{delivery['reason_code']}: {delivery['reason']}",
            )
        suppressed_delivery = True
        log.info(
            "suppressed %s/%s Telegram delivery: %s",
            sig.mode, sig.ticker, delivery["reason_code"],
        )
    if send and cfg.is_telegram_ready():
        current_signal_ids = {signal_id for _sig, signal_id, _new, _upgrade in results}
        for sig, sid, is_new, is_upgrade in deliverable_results:
            persisted = conn.execute(
                "SELECT sent_to_telegram FROM trade_signals WHERE id=?", (sid,)
            ).fetchone()
            if not (is_new or is_upgrade or (persisted and not persisted["sent_to_telegram"])):
                continue
            state_fingerprint = trade_signals.notification_state_fingerprint(sig)
            cooldown_hours = float(cfg.trade_signals_cfg.get(
                "opportunity_material_notification_cooldown_hours", 168
            ) if sig.mode == trade_signals.OPPORTUNITY else cfg.trade_signals_cfg.get(
                "material_notification_cooldown_hours", 48
            ))
            since_utc = (datetime.now(timezone.utc) - timedelta(
                hours=max(cooldown_hours, 0.0)
            )).isoformat(timespec="seconds")
            recently_sent = db.has_recent_material_delivery(
                    conn, ticker=sig.ticker, mode=sig.mode,
                    state_fingerprint=state_fingerprint, since_utc=since_utc)
            if not recently_sent and sig.mode == trade_signals.OPPORTUNITY:
                # Compare immutable pre-v3 snapshots under the current
                # research-only fingerprint so a contract upgrade does not
                # itself generate a duplicate Telegram notification.
                for raw_snapshot in db.recent_sent_delivery_snapshots(
                        conn, ticker=sig.ticker, mode=sig.mode, since_utc=since_utc):
                    try:
                        previous = trade_signals.TradeSignal.from_dict(
                            json.loads(raw_snapshot)
                        )
                    except (TypeError, ValueError, KeyError):
                        continue
                    if trade_signals.notification_state_fingerprint(previous) == state_fingerprint:
                        recently_sent = True
                        break
            if recently_sent:
                db.record_trade_signal_delivery(
                    conn, signal_id=sid, delivery_status="SUPPRESSED_UNCHANGED",
                    rendered_message=None, state_fingerprint=state_fingerprint,
                    signal_snapshot=sig.as_dict(),
                )
                suppressed_delivery = True
                continue
            text = trade_signals.render_telegram(sig, upgraded=is_upgrade)
            ok = digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, text)
            if ok:
                db.mark_trade_signal_sent(conn, sid)
                db.record_trade_signal_delivery(
                    conn, signal_id=sid, delivery_status="SENT", rendered_message=text,
                    state_fingerprint=state_fingerprint, signal_snapshot=sig.as_dict(),
                )
                sent.append(sig)
            else:
                db.record_trade_signal_delivery(
                    conn, signal_id=sid, delivery_status="FAILED", rendered_message=text,
                    state_fingerprint=state_fingerprint, signal_snapshot=sig.as_dict(),
                    error="telegram send returned false",
                )
        if (not sent and deliverable_results
                and not suppressed_delivery and cfg.trade_signals_cfg.get("send_no_trade")):
            digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id,
                                    trade_signals.render_no_trade(job_name))
        # A transient Telegram failure must not orphan a live ARMED WATCH.
        # Only retry active, recent watches; one-shot signals and blocked data
        # are intentionally excluded to avoid resurrecting stale trade plans.
        # A recovery is for transient delivery faults, not a delayed replay of
        # yesterday's levels. Freshness is intentionally bounded to the next
        # normal monitor cycle.
        retry_cutoff = (datetime.now() - timedelta(minutes=30)).isoformat(timespec="seconds")
        for row in db.unsent_active_armed_watch_signals(conn, retry_cutoff):
            if int(row["id"]) in current_signal_ids:
                continue
            try:
                payload = json.loads(row["source_payload_json"] or "{}")
                retry_signal = trade_signals.TradeSignal.from_dict(payload)
            except (TypeError, ValueError, KeyError, json.JSONDecodeError):
                log.warning("cannot retry malformed armed-watch payload id=%s", row["id"])
                continue
            retry_delivery = _telegram_delivery_contract(retry_signal)
            if not retry_delivery["eligible"]:
                db.record_trade_signal_delivery(
                    conn, signal_id=int(row["id"]), delivery_status="SUPPRESSED_NOT_READY",
                    rendered_message=None,
                    state_fingerprint=trade_signals.notification_state_fingerprint(retry_signal),
                    signal_snapshot=retry_signal.as_dict(),
                    error=f"{retry_delivery['reason_code']}: {retry_delivery['reason']}",
                )
                continue
            if digest.send_to_telegram(
                cfg.telegram_token, cfg.allowed_chat_id,
                trade_signals.render_telegram(retry_signal),
            ):
                db.mark_trade_signal_sent(conn, int(row["id"]))
                db.record_trade_signal_delivery(
                    conn, signal_id=int(row["id"]), delivery_status="SENT",
                    rendered_message=trade_signals.render_telegram(retry_signal),
                    state_fingerprint=trade_signals.notification_state_fingerprint(retry_signal),
                    signal_snapshot=retry_signal.as_dict(),
                )
                sent.append(retry_signal)
                log.info("[%s] recovered Telegram delivery for armed watch %s", job_name,
                         retry_signal.ticker)
    return results, sent


def _routine_audit_payload(*, job_name: str, candidates: list[trade_signals.TradeSignal],
                           candidates_before_agents: int, ai_status: dict[str, Any],
                           source_results: dict[str, Any], audit_records: list[dict[str, Any]],
                           data_blocked: list[trade_signals.TradeSignal]) -> dict[str, Any]:
    """Store one queryable audit schema for every scheduled routine.

    Older rows stored only the final signal list, which made a legitimate
    zero-signal cycle indistinguishable from an agent or provider failure.
    Keep the final records intact while retaining bounded rule, source and
    agent context for an after-the-fact review.
    """
    source_summary = {
        name: {
            key: value for key, value in (value or {}).items()
            if key in {"status", "error", "provider", "snapshots", "items", "calls",
                       "selected", "documents", "tickers", "available_states",
                       "checked", "saved", "errors", "pages_scanned", "feed_matches",
                       "unique_matches", "pending", "scanned", "research_now",
                       "risk_review", "board_counts", "active_unique", "inserted"}
        }
        for name, value in source_results.items() if isinstance(value, dict)
    }
    rule_rejections = [
        {
            "ticker": row.get("ticker"), "mode": row.get("mode"),
            "reason": row.get("rejected_reason") or row.get("reason"),
        }
        for row in audit_records if not row.get("selected")
    ]
    return {
        "schema_version": "routine_run_v2",
        "job_name": job_name,
        "summary": {
            "candidates_before_agents": candidates_before_agents,
            "final_candidates": len(candidates),
            "data_blocked": len(data_blocked),
        },
        "agents": {
            key: ai_status.get(key) for key in (
                "provider", "status", "agent_calls", "agent_cost_usd",
                "news_agent_status", "news_agent_calls",
                "discovery_scout_status", "discovery_scout_calls",
                "research_briefs", "research_deferred_tickers",
                "research_unresolved_tickers", "research_deadline_exceeded",
                "research_stop_reason", "catalyst_deferred_tickers",
                "catalyst_deadline_exceeded", "timing_status",
                "timing_unresolved_tickers", "final_review_status",
                "final_review_initial_status", "final_review_recovered_tickers",
                "final_review_unresolved_tickers",
            )
        },
        "sources": source_summary,
        "rule_rejections": rule_rejections[:500],
        "final_candidates": [candidate.as_dict() for candidate in candidates],
    }


def pre_market(cfg: Config, conn, provider: PriceProvider, *, send: bool = True) -> dict:
    pm_cfg = cfg.routine_jobs_cfg.get("pre_market", {})
    mult = float(pm_cfg.get("min_score_multiplier", 1.0))
    from services import mode_lifecycle
    scoped_modes = (
        {trade_signals.OPPORTUNITY}
        if mode_lifecycle.is_archived(cfg, "momentum") else None
    )
    return _run_job(
        cfg, conn, provider, PRE_MARKET, score_multiplier=mult,
        send=send and pm_cfg.get("send_signals", True), scoped_modes=scoped_modes,
    )


def mid_session(cfg: Config, conn, provider: PriceProvider, *, send: bool = True) -> dict:
    from services import mode_lifecycle
    if mode_lifecycle.is_archived(cfg, "momentum"):
        return mode_lifecycle.archived_result("momentum", job_name=MID_SESSION)
    ms_cfg = cfg.routine_jobs_cfg.get("mid_session", {})
    return _run_job(cfg, conn, provider, MID_SESSION, score_multiplier=1.0,
                    send=send and ms_cfg.get("send_signals", True))


def opportunity_recheck(cfg: Config, conn, provider: PriceProvider, *, send: bool = True) -> dict:
    """Post-open Opportunity re-evaluation using fresh prices and cached research.

    The job cannot relax price freshness, evidence, event, portfolio, or
    capital rules. It deliberately skips a second full discovery/news/web
    sweep; only the previously collected research state is reconsidered after
    the market can provide a current quote. The event calendar and event
    monitors remain active, so skipping a duplicate broad news crawl does not
    create an event-safety blind spot.
    """
    settings = cfg.routine_jobs_cfg.get("opportunity_recheck", {})
    return _run_job(
        cfg, conn, provider, OPPORTUNITY_RECHECK, score_multiplier=1.0,
        send=send and settings.get("send_signals", True), use_news=False,
        use_whale=False, use_social=False, use_ai=False,
        scoped_modes={trade_signals.OPPORTUNITY}, apply_previous_response=False,
    )


def post_close(cfg: Config, conn, provider: PriceProvider, *, send: bool = True) -> dict:
    """Daily Opportunity-only refresh after the U.S. regular close."""
    settings = cfg.routine_jobs_cfg.get("post_close", {})
    return _run_job(
        cfg, conn, provider, POST_CLOSE, score_multiplier=1.0,
        send=send and settings.get("send_signals", True),
        use_social=False, scoped_modes={trade_signals.OPPORTUNITY},
        apply_previous_response=False,
    )


def signal_now(cfg: Config, conn, provider: PriceProvider, *, send: bool = True) -> dict:
    """Manual on-demand run for active shared-engine modes."""
    from services import mode_lifecycle
    scoped_modes = (
        {trade_signals.OPPORTUNITY}
        if mode_lifecycle.is_archived(cfg, "momentum") else None
    )
    return _run_job(
        cfg, conn, provider, SIGNAL_NOW, score_multiplier=1.0, send=send,
        scoped_modes=scoped_modes,
    )


def speculative_daily_scan(cfg: Config, conn, provider: PriceProvider, *,
                           send: bool = True) -> dict:
    """Dedicated once-daily speculative-only scan (user-set enhancement,
    intended for a Claude App scheduled routine — see scripts/register_
    spec_scan_task note in README). Same shared data-gathering as pre_market/
    mid_session (news/whale/insider/quotes/market regime all genuinely help
    speculative research too, and are read-only/shared infrastructure), but
    `scoped_modes={"speculative"}` filters candidates to mode='speculative'
    BEFORE the AI review + dedupe/send tail runs — core/opportunity
    candidates computed along the way (needed only as shared context, e.g.
    sector weights for quote enrichment) can NEVER reach Telegram or
    trade_signals from this job. This is the exact same isolation mechanism
    event_trigger() below already relies on for its own scoped runs — no new
    isolation code was needed, just this call shape.

    `apply_previous_response=False` for the same reason event_trigger() sets
    it: this is a scoped, single-purpose run, not the general pre_market/
    mid_session cadence auto_apply_previous_response is designed around — a
    stale cross-job pending file_handoff response (whatever mode it was for)
    must never be swept up and sent from this dedicated speculative job."""
    from services import mode_lifecycle
    if mode_lifecycle.is_archived(cfg, "momentum"):
        return mode_lifecycle.archived_result("momentum", job_name=SPEC_DAILY_SCAN)
    return _run_job(cfg, conn, provider, SPEC_DAILY_SCAN, score_multiplier=1.0,
                    send=send, scoped_modes={trade_signals.SPECULATIVE},
                    apply_previous_response=False)


def manual_speculative_research(cfg: Config, conn, provider: PriceProvider) -> dict:
    """Data-only speculative shortlist for a manual chat-led research session.

    The chat model performs the research/catalyst/timing/final-review roles
    directly from this output. This path is deliberately unable to call an
    external LLM, apply an earlier response, persist a trade signal, create an
    Armed Watch, or send Telegram. It may still persist factual source data and
    a routine audit row, just as other read-only research commands do.
    """
    from services import mode_lifecycle
    if mode_lifecycle.is_archived(cfg, "momentum"):
        return mode_lifecycle.archived_result("momentum", job_name=MANUAL_SPEC_RESEARCH)
    return _run_job(
        cfg, conn, provider, MANUAL_SPEC_RESEARCH, score_multiplier=1.0,
        send=False, use_ai=False, scoped_modes={trade_signals.SPECULATIVE},
        persist_signals=False, apply_previous_response=False,
    )


def event_trigger(cfg: Config, conn, provider: PriceProvider | None, *, ticker: str,
                  modes: set[str], event: dict, send: bool = False,
                  persist_signals: bool = False, use_ai: bool = True) -> dict:
    """Run the existing hard-gated pipeline for one event/ticker only.

    Market events are already deterministic structured records, so they skip a
    redundant news-classifier call. News events still receive the Flash
    classifier before candidate review. Dry-run callers can disable persistence
    to avoid creating pending rows that would suppress a later live signal.
    """
    from services import mode_lifecycle
    modes = mode_lifecycle.filter_runtime_modes(cfg, modes)
    if not modes:
        return mode_lifecycle.archived_result("momentum", job_name=EVENT_TRIGGER)
    # Scheduler jobs normally construct the provider. Retain a local fallback
    # for direct event-monitor callers so a valid event never dies on a
    # plumbing error before the deterministic gates get a chance to evaluate it.
    if provider is None:
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)

    payload = dict(event.get("payload") or {})
    payload.setdefault("ticker", ticker.upper())
    payload.setdefault("headline", event.get("headline") or event.get("trigger_reason") or "event")
    payload.setdefault("source", event.get("source") or "event_monitor")
    payload.setdefault("url", event.get("url") or "")
    payload.setdefault("published_at", event.get("occurred_at") or "")
    payload.setdefault("as_of", event.get("occurred_at")
                       or datetime.now(ZoneInfo("America/New_York")).isoformat())
    payload.setdefault("event_type", event.get("event_type"))
    payload.setdefault("event_strength", event.get("severity", "high"))
    payload.setdefault("affected_modes", sorted(modes))
    payload.setdefault("summary", event.get("trigger_reason") or payload["headline"])
    source_text = " ".join(str(value or "") for value in (
        event.get("source"), payload.get("source"), event.get("source_tier"),
        payload.get("source_tier"), event.get("ingest_provider"),
    )).casefold()
    weak_web_hint = any(token in source_text for token in (
        "telegram", "t.me", "reddit", "twitter", "x.com", "social", "tier_4",
    ))
    confirmed_event = event
    if weak_web_hint:
        confirmed_event = dict(event)
        from services import web_research_gateway
        try:
            confirmation = web_research_gateway.gateway(cfg, conn).confirm_event(
                ticker.upper(), str(payload["headline"]),
                as_of=datetime.now(timezone.utc), requester="event_trigger",
            )
            state = str((confirmation.get("event_confirmation") or {}).get("status")
                        or "EVENT_UNCONFIRMED")
            payload["web_confirmation"] = {
                "status": state,
                "sources": (confirmation.get("event_confirmation") or {}).get("sources") or [],
                "hint_is_capital_evidence": False,
            }
            confirmed_event["web_confirmation"] = payload["web_confirmation"]
            if state != "EVENT_CONFIRMED":
                payload["event_strength"] = "low"
                payload["catalyst_quality"] = "unknown"
                confirmed_event["severity"] = "low"
        except Exception as exc:
            payload["web_confirmation"] = {
                "status": "DATA_DEGRADED", "error": type(exc).__name__,
                "hint_is_capital_evidence": False,
            }
            confirmed_event["web_confirmation"] = payload["web_confirmation"]
            confirmed_event["severity"] = "low"
    return _run_job(
        cfg, conn, provider, EVENT_TRIGGER, score_multiplier=1.0,
        send=send and persist_signals, use_news=True, use_whale=False,
        use_social="speculative" in modes, scoped_tickers={ticker.upper()},
        scoped_modes=set(modes), event_items=[payload],
        event_items_preclassified=event.get("event_kind") in {"market", "technical"},
        trigger_event=confirmed_event,
        persist_signals=persist_signals, apply_previous_response=False,
        use_ai=use_ai,
    )


def auto_apply_previous_response(cfg: Config, conn, job_name: str, *, send: bool = True) -> dict:
    """Step 1 of _run_job (user-set enhancement, fully-background mode) — runs
    BEFORE this run collects fresh data / writes its own new request. Looks
    for the single freshest not-yet-consumed file_handoff response ACROSS ALL
    job_names — a Claude routine's answer to this morning's pre_market prompt
    should be picked up by whichever job runs next (mid_session, a manual
    signal_now, tomorrow's pre_market), not just another pre_market run — and
    applies it through the exact same hard-gate-safe path as manual
    `llm-apply`: apply_response()'s clamp (no invented ticker, amount can
    only shrink, decision must be valid/known) is unchanged and unbypassable
    from here; this function only decides WHETHER and WHEN to call it.

    No-op (status='disabled') unless provider=="file_handoff" and BOTH
    `file_handoff.auto_apply_previous_response` and
    `.auto_apply_before_new_run` are true (both default true). A response
    older than `file_handoff.max_response_age_minutes` is ignored
    (status='stale') — a separate knob from `accept_latest_response_minutes`
    since this path can trigger a real Telegram send, unlike review()'s own
    passive pickup.

    **Staged-rollout safe-by-default, on purpose (user-set requirement):**
    `dry_run_auto_apply` defaults to **true** and `send_on_auto_apply`
    defaults to **false** if EITHER key is missing from config — not just
    when explicitly set. Going fully live requires BOTH an explicit
    `dry_run_auto_apply: false` AND an explicit `send_on_auto_apply: true` —
    a single accidental/missing flag can never result in a real Telegram
    send. `dry_run_auto_apply` evaluates and logs what WOULD happen (incl. a
    read-only `would_send` preview — ticker/mode/amount_usd — via
    `_preview_would_send`, itself using only read queries, no writes)
    without persisting/sending/moving the file. A `cancel` decision is also
    preview-only in dry-run and cannot expire an existing pending signal.
    `send_on_auto_apply` is
    ANDed with this call's own `send` (so a `--no-send` routine run always
    wins) and gates only the Telegram push of an otherwise-real apply.

    Never raises — any failure returns status='error' with the exception
    message, matching ai_reasoning.review()'s own contract."""
    from services import llm_file_handoff

    empty = {"status": "disabled", "request_id": None, "signals_sent": 0,
            "error": None, "applied_at": None}
    ai_cfg = cfg.ai_reasoning_cfg
    if not ai_cfg.get("enabled", False) or ai_cfg.get("provider") != "file_handoff":
        return empty
    fh_cfg = ai_cfg.get("file_handoff", {})
    if not (fh_cfg.get("auto_apply_previous_response", True)
           and fh_cfg.get("auto_apply_before_new_run", True)):
        return empty

    try:
        max_age = float(fh_cfg.get("max_response_age_minutes", 90))
        resp_path, response, reason = llm_file_handoff.find_response(
            cfg, job_name=None, wait_seconds=0, max_age_minutes=max_age)
        found_id = resp_path.stem if resp_path is not None else None

        if response is None:
            if reason in ("invalid_json", "schema_error") and resp_path is not None:
                llm_file_handoff.move_response(cfg, resp_path, "errors")
            status = "no_pending" if reason == "no_response" else reason
            if status != "no_pending":
                log.info("[%s] auto-apply: %s (request_id=%s)", job_name, status, found_id)
            return {**empty, "status": status, "request_id": found_id}

        request_id = found_id
        req = llm_file_handoff.load_request(cfg, request_id)
        if req is None:
            log.warning("[%s] auto-apply: response %s has no matching request — skipped",
                       job_name, request_id)
            return {**empty, "status": "no_matching_request", "request_id": request_id}

        candidates = [trade_signals.TradeSignal.from_dict(c)
                     for c in req.get("snapshot", {}).get("candidates", [])]
        dry_run = bool(fh_cfg.get("dry_run_auto_apply", True))
        applied, notes = llm_file_handoff.apply_response(
            conn, candidates, response, apply_cancel_side_effects=not dry_run
        )

        if dry_run:
            would_send = _preview_would_send(cfg, conn, applied)
            log.info("[%s] auto-apply DRY RUN: %s would keep %d/%d candidate(s), "
                     "%d would actually send — %s", job_name, request_id, len(applied),
                     len(candidates), len(would_send), "; ".join(notes) or "no notes")
            return {**empty, "status": "dry_run", "request_id": request_id, "notes": notes,
                   "would_send_count": len(would_send), "would_send": would_send}

        really_send = send and bool(fh_cfg.get("send_on_auto_apply", False))
        _results, sent = _dedupe_persist_and_send(cfg, conn, applied, really_send, job_name)
        moved = llm_file_handoff.move_response(cfg, resp_path, "processed")
        applied_at = datetime.now().isoformat(timespec="seconds")
        log.info("[%s] auto-apply: applied %s — %d sent", job_name, request_id, len(sent))
        return {"status": "applied", "request_id": request_id, "signals_sent": len(sent),
               "error": None, "applied_at": applied_at, "notes": notes,
               "response_path": str(moved) if moved else str(resp_path)}
    except Exception as exc:
        log.exception("[%s] auto-apply failed", job_name)
        return {**empty, "status": "error", "error": str(exc)}


def _preview_would_send(cfg: Config, conn,
                        candidates: list[trade_signals.TradeSignal]) -> list[dict]:
    """Read-only preview of which candidates dedupe_and_persist would actually
    push to Telegram (is_new or is_upgrade) — mirrors db.upsert_trade_signal's
    own is_new/is_upgrade check but issues ONLY a SELECT (db.pending_trade_
    signal), never a write. Used exclusively by dry_run_auto_apply so a
    rehearsal can report accurate ticker/mode/amount_usd detail without any
    DB mutation — a candidate already covered by an equal-or-better pending
    signal (a silent refresh, not a real send) is correctly excluded."""
    ts_cfg = cfg.trade_signals_cfg
    window_h = float(ts_cfg.get("dedupe_window_hours", 48))
    upgrade_delta = float(ts_cfg.get("upgrade_score_delta", 10))
    since = (datetime.now() - timedelta(hours=window_h)).isoformat(timespec="seconds")

    out = []
    for c in candidates:
        if c.mode == trade_signals.OPPORTUNITY:
            from services import opportunity_capital_safety
            opportunity_capital_safety.clamp_signal(c)
        payload = c.as_dict()
        existing = db.pending_trade_idea(conn, payload["idea_key"], c.mode, since)
        if existing is None:
            existing = db.pending_trade_signal(conn, c.ticker.upper(), c.mode, c.action, since)
        if existing is None:
            would_send = True
        else:
            would_send = (
                str(existing["action"] or "").lower() != c.action.lower()
                or (float(c.score or 0.0) - float(existing["score"] or 0.0)) >= upgrade_delta
            )
        if would_send:
            out.append({"ticker": c.ticker.upper(), "mode": c.mode, "amount_usd": c.amount_usd})
    return out


def apply_llm_response(cfg: Config, conn, request_id: str | None, *, send: bool = True) -> dict:
    """CLI `llm-apply latest|REQUEST_ID` — manually apply a file_handoff
    response outside the normal routine schedule, without waiting on
    accept_latest_response_minutes. Reconstructs the original candidates from
    the stored request JSON (so clamping has the real rule-computed amounts
    to clamp against), applies the response through the exact same
    hard-gate-safe path as a live routine run, then runs the same
    dedupe/persist/send tail. `request_id=None` -> the most recently written
    request."""
    from services import llm_file_handoff

    req = llm_file_handoff.load_request(cfg, request_id)
    if req is None:
        return {"error": f"no request found for {request_id or 'latest'}"}
    rid = req["request_id"]
    job_name = req["job_name"]
    candidates = [trade_signals.TradeSignal.from_dict(c)
                 for c in req.get("snapshot", {}).get("candidates", [])]

    resp_path, response, reason = llm_file_handoff.find_response(cfg, request_id=rid)
    if response is None:
        return {"error": f"no usable response for {rid} ({reason})", "request_id": rid}

    applied, notes = llm_file_handoff.apply_response(conn, candidates, response)
    moved = llm_file_handoff.move_response(cfg, resp_path, "processed")
    results, sent = _dedupe_persist_and_send(cfg, conn, applied, send, job_name)
    return {"request_id": rid, "job_name": job_name, "candidates": applied,
           "sent": sent, "notes": notes, "response_path": str(moved) if moved else str(resp_path)}
