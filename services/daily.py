"""Full daily workflow (ТЗ §19) — Phase 2 orchestrator.

1-4.  load strategy/watchlist/holdings/prices  (digest.build_digest)
4a.   price source down -> skip ticker, don't block  (handled in prices)
5.    news -> dedupe -> relevance -> top-N          (news.run_pipeline)
6.    whale/flow: 13F + Form 4 (free); options_flow skipped (V3)
7-7a. portfolio value, weights, guardrail, macro    (in digest)
8.    scoring: core (digest) + opportunity engine
9.    filtered context -> Sonnet 5 (structured out)  (llm_analyzer.analyze)
10.   receive JSON -> validate -> repair loop
11-14 save report, send Telegram, store alerts (outcome='pending')

Every external step is wrapped: a failure degrades gracefully to the rule-based
digest instead of losing the day.
"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime
from zoneinfo import ZoneInfo

from app.config import Config, REPORTS_DIR
from services import (core_ig_qs, data_quality, db, digest, event_calendar, insider_form4,
                      mexc_stock_futures, mode_lifecycle, tokenized_assets,
                      intraday_data, llm_analyzer, news, opportunity, public_narrative,
                      sec_companyfacts, sector_discovery, social_watch, speculative,
                      strategic_universe,
                      whale_13f)
from services.prices import PriceProvider, Quote

log = logging.getLogger("daily")


def _isolate_ig_qs_daily_output(report: dict, llm_out: dict | None) -> dict | None:
    """Legacy daily analysis may not issue current IG-QS CORE advice."""
    if report.get("active_core_strategy") != core_ig_qs.STRATEGY_ID:
        return llm_out
    report["sell_trim"] = []
    if not isinstance(llm_out, dict) or "_parse_error" in llm_out:
        return llm_out
    output = dict(llm_out)
    core_alerts = [item for item in output.get("alerts") or []
                   if str(item.get("mode", "CORE")).upper() == "CORE"]
    report["legacy_core_suppressed"] = {
        "core_actions": len(output.get("core_actions") or []),
        "sell_or_trim": len(output.get("sell_or_trim") or []),
        "core_alerts": len(core_alerts),
    }
    output["core_actions"] = []
    output["sell_or_trim"] = []
    output["alerts"] = [item for item in output.get("alerts") or []
                        if str(item.get("mode", "CORE")).upper() != "CORE"]
    return output


def _news_universe(cfg: Config, holdings: list[dict], *,
                    discovered: list[str] | None = None,
                   execution_underlyings: list[str] | None = None,
                   job_name: str = "daily") -> list[str]:
    universe = strategic_universe.rotating_news_universe(
        cfg,
        (str(h["ticker"]).upper() for h in holdings),
        discovered or [],
        job_name=job_name,
    )
    return list(dict.fromkeys([*universe, *(execution_underlyings or [])]))


def _recent_journal(conn) -> list[dict]:
    rows = conn.execute(
        "SELECT action, ticker, price, quantity, mode, note, executed_at "
        "FROM transactions ORDER BY id DESC LIMIT 10"
    ).fetchall()
    return db.rows_to_dicts(rows)


def _speculative_universe(cfg: Config, conn) -> list[str]:
    """Dedicated speculative names plus configured manual market references.

    ``CL=F`` is a price reference for a manual crude-oil trade, not a broker
    symbol the system can execute.  Confirmation-only references (such as
    Brent) deliberately stay out of this list and can never be selected.
    """
    if mode_lifecycle.is_archived(cfg, "momentum"):
        return []
    from services import tokenized_assets
    tickers = set(tokenized_assets.enabled_tickers(cfg))
    tickers.update(cfg.speculative_market_signal_tickers())
    # MEXC only supplies the execution-eligible contract list. The bounded
    # subset controls external-data cost; it is not ranked by MEXC market data.
    tickers.update(mexc_stock_futures.candidate_symbols(cfg, conn))
    entry = cfg.watchlist.get("quantum_speculative")
    if isinstance(entry, dict):
        tickers.update(str(t).upper() for t in (entry.get("stocks") or []))
    for r in db.get_holdings(conn, mode="speculative", include_zero=False):
        tickers.add(str(r["ticker"]).upper())
    for r in db.get_watch_items(conn):
        if r["sector"] == "quantum_speculative":
            tickers.add(str(r["ticker"]).upper())
    return sorted(tickers)


def run_full(cfg: Config, conn, provider: PriceProvider, *, use_llm: bool = True,
             use_news: bool = True, use_whale: bool = True, use_cache: bool = True,
             use_valuation: bool = True, use_social: bool = True, send: bool = True) -> dict:
    # --- steps 1-8 (rule-based core + §7.1 valuation overlay) --------------
    run_now = datetime.now(ZoneInfo("America/New_York"))
    storage_now = run_now.replace(tzinfo=None)
    source_results: dict[str, dict] = {}
    report = digest.build_digest(cfg, conn, provider, use_cache=use_cache,
                                 use_valuation=use_valuation)
    holdings = report["portfolio"]["positions"]
    holdings_set = {h["ticker"] for h in holdings}
    include_speculative_mode = not mode_lifecycle.is_archived(cfg, "momentum")
    try:
        discovery_result = sector_discovery.refresh(cfg, conn, now=storage_now)
        source_results["sector_discovery"] = {
            "status": discovery_result.get("status"),
            "candidates": len(discovery_result.get("candidates", [])),
            "inserted": discovery_result.get("inserted", 0),
            "errors": discovery_result.get("errors", []),
        }
    except Exception as exc:
        log.exception("sector discovery failed")
        source_results["sector_discovery"] = {"status": "error", "error": str(exc)}
    all_discovered_rows = sector_discovery.load_recent(cfg, conn)
    active_discovery_limit = max(int(cfg.sector_discovery_cfg.get(
        "max_active_candidates_per_routine", 12
    )), 1)
    discovered_rows = all_discovered_rows[:active_discovery_limit]
    discovered_tickers = [row["ticker"] for row in discovered_rows if row.get("eligible")]
    watch_set = set().union(*[
        {str(x).upper() for x in (e.get("etfs", []) or []) + (e.get("stocks", []) or [])}
        for e in cfg.watchlist.values() if isinstance(e, dict)
    ]) if cfg.watchlist else set()
    watch_set.update(discovered_tickers)
    if include_speculative_mode:
        try:
            mexc_result = mexc_stock_futures.refresh_universe(cfg, conn)
            source_results["mexc_stock_futures"] = {
                "status": mexc_result.get("status"),
                "contracts": mexc_result.get("contracts", 0),
                "active": mexc_result.get("active", 0), "error": mexc_result.get("error"),
            }
        except Exception as exc:
            log.exception("MEXC stock-futures refresh failed")
            source_results["mexc_stock_futures"] = {"status": "error", "error": str(exc)}
    else:
        source_results["mexc_stock_futures"] = {
            "status": "archived", "contracts": 0, "active": 0,
        }
    spec_priority_universe = _speculative_universe(cfg, conn)
    spec_universe = sorted(set(spec_priority_universe) | set(discovered_tickers))
    mexc_requested = [ticker for ticker in spec_universe
                      if mexc_stock_futures.is_mexc_stock_future(ticker)]
    mexc_underlyings = mexc_stock_futures.underlying_tickers_for(conn, mexc_requested)
    watch_set.update(mexc_underlyings)

    # --- step 5: news ------------------------------------------------------
    news_items: list[dict] = []
    if use_news:
        try:
            news_universe = _news_universe(
                cfg, holdings, discovered=discovered_tickers,
                execution_underlyings=mexc_underlyings, job_name="daily"
            )
            news_provider_status: dict = {}
            items = news.run_pipeline(
                cfg.news_cfg, news_universe, holdings_set, watch_set,
                sector_of=cfg.sector_of, finnhub_api_key=cfg.finnhub_api_key,
                alpaca_cfg=cfg,
                provider_status=news_provider_status,
            )
            news.persist_provider_health(conn, news_provider_status)
            for it in items:
                db.save_news_item(conn, it.as_dict())
            news_items = [it.as_dict() for it in items]
            log.info("news: %d items after top-N filter", len(news_items))
        except Exception:
            log.exception("news pipeline failed — continuing without news")

    # --- step 6: whale / insider (free sources) ----------------------------
    whale_by_ticker: dict[str, list] = {}
    insider_by_ticker: dict[str, list] = {}
    if use_whale:
        wc = cfg.whale_cfg
        if wc.get("thirteen_f_enabled"):
            try:
                whale_by_ticker = whale_13f.scan(
                    wc.get("tracked_institutions", {}), cfg.sec_contact_email, watch_set)
            except Exception:
                log.exception("13F scan failed")
        if wc.get("form4_enabled"):
            try:
                tokenized = set(tokenized_assets.enabled_tickers(cfg))
                insider_universe = (list(holdings_set)
                                    + [c["ticker"] for c in report["buy_candidates"]]
                                    + [ticker for ticker in spec_universe
                                       if ticker not in tokenized
                                       and not mexc_stock_futures.is_mexc_stock_future(ticker)]
                                    + mexc_underlyings)
                insider_by_ticker = insider_form4.scan(
                    insider_universe, cfg.sec_contact_email
                )
            except Exception:
                log.exception("Form 4 scan failed")
        for tk, hs in whale_by_ticker.items():
            for h in hs:
                db.save_whale_event(conn, h.as_dict())
                db.save_smart_money_event(conn, h.as_dict())
        for tk, evs in insider_by_ticker.items():
            for e in evs:
                db.save_whale_event(conn, e.as_dict())
                db.save_smart_money_event(conn, e.as_dict())
    whale_by_ticker = mexc_stock_futures.mirror_underlying_context(
        cfg, conn, mexc_requested, whale_by_ticker
    )
    insider_by_ticker = mexc_stock_futures.mirror_underlying_context(
        cfg, conn, mexc_requested, insider_by_ticker
    )

    # --- opportunities (bounded quote universe) ----------------------------
    # Whale coverage is broad (dozens of names); scoring them all would mean
    # dozens of fresh quote fetches. Instead score a bounded universe with a
    # fresh catalyst (holdings + sector leads + insider + news) and use the
    # whale layer only as a boolean institutional_accumulation flag on those.
    enrich = list(holdings_set)
    for sector in cfg.target_allocations:
        lead = cfg.sector_lead_ticker(sector)
        if lead:
            enrich.append(lead)
    enrich += list(insider_by_ticker)
    enrich += [n["ticker"] for n in news_items]
    enrich += ([item["ticker"] for item in report.get("buy_candidates", [])]
               + strategic_universe.tickers(cfg, "opportunity")
               + spec_universe + mexc_underlyings + discovered_tickers)
    regular_enrich = [ticker for ticker in dict.fromkeys(enrich)
                      if not mexc_stock_futures.is_mexc_stock_future(ticker)]
    quotes = provider.get_quotes(regular_enrich, use_cache=use_cache)
    intraday_by_ticker: dict[str, dict] = {}
    try:
        intraday_result = intraday_data.fetch_snapshots(
            cfg, [ticker for ticker in dict.fromkeys(enrich)
                  if not mexc_stock_futures.is_mexc_stock_future(ticker)], now=run_now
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
            age_minutes=min(ages) if ages else None, error=intraday_result.get("error"),
            metadata={"provider": intraday_result.get("provider"),
                      "snapshots": len(intraday_by_ticker)},
        )
    except Exception as exc:
        log.exception("intraday refresh failed")
        source_results["intraday"] = {"status": "error", "error": str(exc)}
    mexc_quotes = (
        mexc_stock_futures.execution_contract_quotes(
            cfg, conn, quotes, symbols=mexc_requested,
        ) if include_speculative_mode else {}
    )
    quotes.update(mexc_quotes)
    if "mexc_stock_futures" in source_results:
        source_results["mexc_stock_futures"].update({
            "execution_eligible": len(mexc_quotes),
            "external_analysis_available": sum(int(quote.ok) for quote in mexc_quotes.values()),
            "analysis_policy": mexc_stock_futures.ANALYSIS_SOURCE_POLICY,
        })
    # IG-QS deliberately leaves allocation weights unavailable when account
    # cash is unknown.  That is not an empty, verified portfolio allocation.
    available_sector_weights = report.get("sector_weights") or []
    sector_status = {sw["sector"]: sw["status"] for sw in available_sector_weights}
    opportunity_allowed = set(strategic_universe.tickers(cfg, "opportunity"))
    opportunity_allowed.update(discovered_tickers)
    opportunity_allowed.update(
        str(row["ticker"]).upper() for row in holdings
        if str(row.get("mode") or "") == "opportunity"
    )
    opportunity_sectors = strategic_universe.primary_sector_map(
        cfg, "opportunity", available_sector_weights
    )
    opportunity_sectors.update({
        ticker: cfg.sector_of(ticker) for ticker in discovered_tickers
        if cfg.sector_of(ticker)
    })
    # The legacy screener defaults an unknown sector to underweight.  Do not
    # silently turn an unreconciled account into a favorable exposure signal.
    if report.get("sector_weights") is None:
        opportunities = []
        source_results["portfolio_allocation"] = {
            "status": "unavailable", "error": "account weights are not reconciled",
        }
    else:
        opportunities = opportunity.find_opportunities(
            cfg, sector_status, quotes, whale_by_ticker, insider_by_ticker,
            allowed_tickers=opportunity_allowed, sector_by_ticker=opportunity_sectors,
        )

    tokenized = set(tokenized_assets.enabled_tickers(cfg))
    calendar_tickers = list(dict.fromkeys(
        [item["ticker"] for item in report.get("buy_candidates", [])]
        + [item["ticker"] for item in opportunities]
        + [mexc_stock_futures.calendar_ticker_for_ticker(ticker)
           if mexc_stock_futures.is_mexc_stock_future(ticker) else ticker
           for ticker in spec_universe if ticker not in tokenized
           and (not mexc_stock_futures.is_mexc_stock_future(ticker)
                or mexc_stock_futures.calendar_ticker_for_ticker(ticker))]
    ))
    try:
        source_results["event_calendar"] = event_calendar.refresh(
            cfg, conn, calendar_tickers,
            priority_tickers=[
                mexc_stock_futures.calendar_ticker_for_ticker(ticker)
                if mexc_stock_futures.is_mexc_stock_future(ticker) else ticker
                for ticker in spec_universe if ticker not in tokenized
                and (not mexc_stock_futures.is_mexc_stock_future(ticker)
                     or mexc_stock_futures.calendar_ticker_for_ticker(ticker))
            ],
            now=storage_now,
        )
    except Exception as exc:
        log.exception("event calendar refresh failed")
        source_results["event_calendar"] = {"status": "error", "error": str(exc)}
    report["_calendar_risks"] = event_calendar.apply_risks(
        cfg, conn, report, opportunities, quotes, now=storage_now
    )
    data_quality.apply_candidate_freshness(cfg, report, opportunities, quotes, now=run_now)

    facts_targets = list(dict.fromkeys(
        [item["ticker"] for item in report.get("buy_candidates", [])]
        + [item["ticker"] for item in opportunities]
        + [ticker for ticker in spec_universe
           if ticker not in tokenized and not mexc_stock_futures.is_mexc_stock_future(ticker)]
        + mexc_underlyings
    ))
    try:
        source_results["sec_companyfacts"] = sec_companyfacts.refresh(
            cfg, conn, facts_targets, now=storage_now
        )
    except Exception as exc:
        log.exception("SEC Company Facts refresh failed")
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

    blocked_core = [item for item in report.get("buy_candidates", [])
                    if item.get("calendar_block_reason") or item.get("freshness_block_reason")]
    blocked_opportunities = [item for item in opportunities
                             if item.get("calendar_block_reason")
                             or item.get("freshness_block_reason")]
    report["_data_gate_blocks"] = {
        "core": blocked_core, "opportunity": blocked_opportunities,
    }
    report["buy_candidates"] = [item for item in report.get("buy_candidates", [])
                                if item not in blocked_core]
    opportunities = [item for item in opportunities if item not in blocked_opportunities]
    report["opportunities"] = opportunities
    report["_source_results"] = source_results
    report["_discovered_tickers"] = all_discovered_rows

    # --- speculative candidate scoring (§18 speculative_score, real features) --
    narrative_by_ticker: dict[str, dict] = {}
    if include_speculative_mode and use_social and spec_universe:
        try:
            narrative_by_ticker = public_narrative.scan_narrative(
                cfg, conn, [ticker for ticker in spec_universe
                            if ticker not in tokenized
                            and not mexc_stock_futures.is_mexc_stock_future(ticker)]
                + mexc_underlyings
            )
            if cfg.social_watch_cfg.get("enabled") and cfg.is_reddit_configured():
                narrative_by_ticker.update(
                    social_watch.scan_narrative(
                        cfg, conn, [ticker for ticker in spec_universe
                                    if ticker not in tokenized
                                    and not mexc_stock_futures.is_mexc_stock_future(ticker)]
                        + mexc_underlyings
                    )
                )
        except Exception:
            log.exception("public narrative scan failed")
    narrative_by_ticker = mexc_stock_futures.mirror_underlying_context(
        cfg, conn, mexc_requested, narrative_by_ticker
    )
    tickers_with_thesis = {t for t in spec_universe if db.get_theses(conn, t)}
    for ticker in mexc_requested:
        row = mexc_stock_futures.active_contract_for_ticker(conn, ticker)
        if row and db.get_theses(conn, str(row["underlying_ticker"]).upper()):
            tickers_with_thesis.add(ticker)
    spec_quotes = {
        ticker: quotes[ticker] for ticker in spec_universe
        if ticker in quotes
        and not getattr(quotes[ticker], "calendar_block_reason", None)
        and not getattr(quotes[ticker], "freshness_block_reason", None)
    }
    spec_candidates = (
        speculative.find_speculative_candidates(
            cfg, spec_quotes, whale_by_ticker, insider_by_ticker,
            narrative_by_ticker, tickers_with_thesis
        ) if include_speculative_mode else []
    )
    report.setdefault("speculative", {})["candidates"] = spec_candidates

    # --- steps 9-10: LLM ---------------------------------------------------
    # Compact whale summary (one line per ticker) — the raw 13F table is 100+
    # rows and would blow up the LLM context / cost (§13 rationale).
    whale_summary = [
        {"ticker": tk, "institutions": sorted({h.actor for h in hs}), "positions": len(hs)}
        for tk, hs in sorted(whale_by_ticker.items())
    ]
    insider_flat = [e.as_dict() for es in insider_by_ticker.values() for e in es]
    llm_out = None
    if use_llm:
        try:
            context = llm_analyzer.build_context(
                cfg, report, news_items, whale_summary, insider_flat,
                opportunities, _recent_journal(conn))
            llm_out = llm_analyzer.analyze(cfg, context, conn=conn)
        except Exception:
            log.exception("LLM analysis failed — shipping rule-based")
    report["llm"] = _isolate_ig_qs_daily_output(report, llm_out)
    report["generated_by"] = "llm+rule_based" if (llm_out and "_parse_error" not in llm_out) \
        else "rule_based_mvp"

    # --- steps 11-14: persist + alerts + telegram --------------------------
    _persist_full(conn, report)
    if send and cfg.is_telegram_ready():
        digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, render_full(report))
    return report


def _persist_full(conn, report: dict) -> None:
    d = report["date"]
    ig_qs_active = report.get("active_core_strategy") == core_ig_qs.STRATEGY_ID
    digest.persist(conn, report)          # rule-based alerts + json/md
    # overwrite md with the full Phase-2 render
    (REPORTS_DIR / f"{d}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORTS_DIR / f"{d}.md").write_text(render_full(report), encoding="utf-8")
    # opportunity alerts (§16 feedback loop)
    for o in report.get("opportunities", []):
        db.add_alert(conn, mode="OPPORTUNITY", ticker=o["ticker"], sector=o.get("sector"),
                     alert_type=o["type"], message=o["reason"], score=o["score"])
    for s in ([] if ig_qs_active else report.get("sell_trim", [])):
        db.add_alert(conn, mode="CORE", ticker=s.get("ticker"), sector=None,
                     alert_type=s["action"], message=s["reason"])
    for c in report.get("speculative", {}).get("candidates", []):
        db.add_alert(conn, mode="SPECULATIVE", ticker=c["ticker"], sector="quantum_speculative",
                     alert_type="speculative_candidate", message=c["reason"], score=c["score"])
    llm = report.get("llm")
    if isinstance(llm, dict) and "_parse_error" not in llm:
        for a in llm.get("alerts", []):
            if ig_qs_active and str(a.get("mode", "CORE")).upper() == "CORE":
                continue
            db.add_alert(conn, mode=a.get("mode", "CORE"), ticker=a.get("ticker"),
                         sector=None, alert_type=a.get("alert_type", "llm"),
                         message=a.get("message", ""))


def render_full(report: dict) -> str:
    lines = [digest.render_telegram(report)]
    ig_qs_active = report.get("active_core_strategy") == core_ig_qs.STRATEGY_ID

    opps = report.get("opportunities", [])
    if opps:
        lines += ["", "💡 Opportunities (1-6mo):"]
        for o in opps[:6]:
            tag = " 🐋" if o.get("institutional") else ""
            lines.append(f"   • {o['ticker']} [{o['sector']}] score {o['score']:.0f} "
                         f"{o['type']}{tag} — {o['reason']}")

    spec_candidates = report.get("speculative", {}).get("candidates", [])
    if spec_candidates:
        lines += ["", "🎯 Speculative candidates (§18 speculative_score):"]
        for c in spec_candidates[:5]:
            tags = "".join(f" {e}" for e, on in
                          (("🐋", c.get("whale_activity")), ("📈", c.get("insider_buying")),
                           ("🗣️", c.get("narrative_acceleration"))) if on)
            lines.append(f"   • {c['ticker']} score {c['score']:.0f}{tags} — {c['reason']}")

    news_items = report.get("_news_preview")  # optional
    llm = report.get("llm")
    if isinstance(llm, dict):
        lines += [""]
        if "_parse_error" in llm:
            lines.append("🤖 [PARSE ERROR] LLM output unusable — raw below:")
            lines.append(str(llm.get("raw", ""))[:800])
        else:
            lines.append("🤖 Sonnet 5 view:")
            lines.append(llm.get("market_summary", "")[:600])
            for a in ([] if ig_qs_active else llm.get("core_actions", [])[:4]):
                lines.append(f"   • CORE {a['ticker']}: {a['action']} "
                             f"(conf {a.get('confidence')}) — {a['reason']}")
            for a in llm.get("opportunity_actions", [])[:3]:
                lines.append(f"   • OPP {a['ticker']}: {a['action']} — {a['reason']}")
            for s in ([] if ig_qs_active else llm.get("sell_or_trim", [])[:3]):
                lines.append(f"   • SELL/TRIM {s['ticker']}: {s['action']} — {s['reason']}")
            lines.append("   (confidence = verbal hedge, not calibrated — §14)")
    return "\n".join(lines)
