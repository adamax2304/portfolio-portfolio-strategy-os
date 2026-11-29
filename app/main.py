"""Entry point / CLI (ТЗ §17).

Usage:
  python -m app.main init-db          create the SQLite schema
  python -m app.main seed             insert the known_holdings seed as planned (§5)
  python -m app.main digest           compute + print today's rule-based digest
  python -m app.main digest --send    also push it to Telegram
  python -m app.main digest --no-cache force fresh price fetch
  python -m app.main analyze          FULL Phase-2 run (news + filings + routed LLM analysis)
  python -m app.main analyze --send   ... and push it to Telegram
  python -m app.main news             run the news pipeline, print top-N
  python -m app.main whale            run 13F + Form 4 scan, print hits
  python -m app.main opportunities    print current opportunity candidates
  python -m app.main prices T1 T2 ..  quick price/technicals probe
  python -m app.main bot              run the interactive Telegram bot (long polling)
  python -m app.main schedule         run the daily scheduler (blocking service)
  python -m app.main opportunity-consult TICKER  deterministic manual research, zero LLM calls
  python -m app.main opportunity-replay TICKER --as-of ISO_TIMESTAMP  strict historical replay
  python -m app.main discovery-status | opportunity-trace TICKER | discovery-miss TICKER
  python -m app.main whoami           reminder on how to find your chat id
  python -m app.main telegram-auth --request         send a login code (macro watch, one-time)
  python -m app.main telegram-auth --code 12345       complete login (add --password for 2FA)
  python -m app.main telegram-listen  run the macro-watch Telegram listener (long-running service)
  python -m app.main macro            show macro_kill_switch state + recent candidates
  python -m app.main macro on|off     flip macro_kill_switch (takes effect immediately, no restart)
  python -m app.main analyze --no-social   skip public narrative velocity enrichment
  python -m app.main cash             show cash/gold reserve balance + recent ledger
  python -m app.main cash deposit|withdraw AMOUNT [--note TEXT]   record a cash movement (AMOUNT > 0)
  python -m app.main outcome ALERT_ID pending|followed|ignored|result_win|result_loss
  python -m app.main cleanup-alerts   one-time maintenance: collapse historical duplicate
                                       pending alerts (pre-dating the dedupe fix) into one each
  python -m app.main signal-now       run the 3-lane trade signal engine now, send what clears the bar
  python -m app.main signal-now --no-send   ...compute only, don't push to Telegram
  python -m app.main spec-scan        speculative-only daily scan (mode-isolated — never touches
                                       core/opportunity); --no-send to compute only
  python -m app.main signal-outcome ID result_win|result_loss|followed|ignored [--note TEXT]
  python -m app.main signal-calibration     show WR sample + report-only threshold suggestions
  python -m app.main routine pre-market     same engine, pre-market job_name + stricter score bar
  python -m app.main routine mid-session    same engine, mid-session job_name (confirms pre-market)
  python -m app.main routine-status         last pre-market/mid-session/signal-now runs
  python -m app.main event-monitor news     run one staged news-monitor pass
  python -m app.main event-monitor market   run one staged market-monitor pass
  python -m app.main event-monitor sec      run one SEC catalyst pass
  python -m app.main event-monitor official run USAspending/ClinicalTrials pass
  python -m app.main event-status           show recent event gates and trigger decisions
  python -m app.main llm-request latest     show the most recent file_handoff request (test mode)
  python -m app.main llm-request list       list recent file_handoff requests + response status
  python -m app.main llm-apply latest       apply the latest file_handoff response now (no waiting)
  python -m app.main llm-apply REQUEST_ID   apply a specific response by request_id
  python -m app.main watchdog         one detect-and-heal pass over bot/schedule/telegram-listen —
                                       see services/watchdog.py + scripts/register_watchdog_task.ps1
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import multiprocessing
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.config import Config
from services import db


_TELEGRAM_TOKEN_RE = re.compile(r"bot\d{5,}:[A-Za-z0-9_-]+")


class _SecretRedactionFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = _TELEGRAM_TOKEN_RE.sub("bot<redacted>", message)
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


def _force_utf8_streams() -> None:
    """Windows consoles default to cp1252 and crash on emoji in the digest/CLI.
    Force UTF-8 so stdout/stderr never raise UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _setup_logging() -> None:
    _force_utf8_streams()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for handler in logging.getLogger().handlers:
        handler.addFilter(_SecretRedactionFilter())
    # Telegram embeds the bot token in HTTP URLs logged at INFO.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def cmd_init_db(cfg: Config) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        print(f"✅ schema ready at {cfg.db_path}")
    finally:
        conn.close()


def cmd_seed(cfg: Config) -> None:
    """Seed the known_holdings from ТЗ §5 as planned entries (idempotent)."""
    seed = [
        ("XLV", "healthcare_medtech_pharma", "Healthcare defensive-growth; ageing population + medtech + AI in medicine."),
        ("URA", "energy_nuclear_grid_datacenters", "Uranium/nuclear — stable energy for AI/data centers."),
        ("FCX", "critical_minerals_copper_uranium", "Copper for grid, data centers, transformers, defense."),
    ]
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        for ticker, sector, note in seed:
            if db.get_holding(conn, ticker) is None:
                db.add_planned(conn, ticker, sector, note)
                print(f"  seeded {ticker} [{sector}] (planned)")
            else:
                print(f"  {ticker} already present — skipped")
    finally:
        conn.close()
    print("Use /bought to convert a planned entry into a real position.")


def cmd_digest(cfg: Config, send: bool, use_cache: bool, use_valuation: bool = False) -> None:
    from services import digest
    from services.prices import PriceProvider

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        report = digest.build_digest(cfg, conn, provider, use_cache=use_cache,
                                     use_valuation=use_valuation)
        digest.persist(conn, report)
        text = digest.render_telegram(report)
        print("\n" + text + "\n")
        if send:
            if cfg.is_telegram_ready():
                ok = digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, text)
                print("📨 sent to Telegram" if ok else "⚠️ Telegram send failed")
            else:
                print("⚠️ Telegram not configured (TELEGRAM_BOT_TOKEN / ALLOWED_CHAT_ID).")
    finally:
        conn.close()


def cmd_prices(cfg: Config, tickers: list[str], use_cache: bool) -> None:
    from services.prices import PriceProvider

    provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
    for t in tickers:
        q = provider.get_quote(t, use_cache=use_cache)
        if not q.ok:
            print(f"{t:6s}  — no data (all sources failed)")
            continue
        print(f"{q.ticker:6s} ${q.price:<9.2f} 52wH ${q.high_52w:<9.2f} "
              f"dd {q.drawdown_pct:>6.1f}%  RSI {q.rsi}  "
              f"MA50 {q.ma50}  MA200 {q.ma200}  [{q.source}]")


def cmd_spec_check(cfg: Config, ticker: str) -> None:
    """Batch 18: ad-hoc live entry check for the manual research chat —
    live price/freshness/intraday-aware entry timing for ONE ticker,
    without running the full spec-scan pipeline. See
    services/trade_signals.py::spec_check for exactly what is and isn't
    computed here. Batch 19: opens a conn so spec_check() can persist a
    snapshot of this call to spec_check_log (see `spec-check-history`)."""
    from services import trade_signals

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = trade_signals.spec_check(cfg, ticker, conn=conn)
    finally:
        conn.close()
    if not result["ok"]:
        print(f"{result['ticker']}: {result['error']}")
        return

    print(f"{result['ticker']}  ${result['price']:.2f}")
    print(f"Data: {result['data_freshness']} ({result['data_source']}, "
         f"age {result['data_age_seconds']:.0f}s, session {result['market_session']})"
         if result["data_age_seconds"] is not None else
         f"Data: {result['data_freshness']} ({result['data_source']})")
    if result["data_conflict"]:
        dc = result["data_conflict"]
        print(f"DATA CONFLICT: Finnhub {dc['finnhub_price']:g} vs yfinance "
             f"{dc['yfinance_price']:g} ({dc['divergence_pct']:+.1f}%)")
    # `analyze_intraday()` adds `_detail` with OHLCV freshness metadata.  It
    # is not itself a timeframe/trend and must not be rendered as one.
    timeframes = result["intraday_timeframes"]
    tf_txt = " / ".join(
        f"{key} {(value.get('direction') or 'n/a') if isinstance(value, dict) else 'n/a'}"
        for key in ("1h", "4h", "15m", "5m")
        if (value := timeframes.get(key)) is not None
    )
    print(f"Intraday (1H/4H/15m/5m): {tf_txt or 'n/a'}")
    print(f"Setup: {result['setup_type']} ({result['setup_rationale']})")
    print(f"Idea Quality: {result['idea_quality_score']:.0f}/100 (caveat: {result['idea_quality_caveat']})")
    print(f"Entry Quality: {result['entry_quality_score']:.0f}/100")
    et = result["entry_tiers"]
    if et:
        print(f"Entry tiers — Aggressive: {et.get('aggressive', 0):g} / "
             f"Preferred: {et.get('preferred', 0):g} / Confirmation: {et.get('confirmation', 0):g}")
    print(f"Chase risk: {result['chase_risk']}")
    print(f"PRECISION ALLOWED: {result['precision_allowed']}"
         + ("" if result["precision_allowed"] else
            f" — {result['precision_denied_reason']}: give a CONDITIONAL "
            "plan only, never a precise intraday entry"))


def _print_module_telemetry(result: dict) -> None:
    run, skipped, failed = result["modules_run"], result["modules_skipped"], result["modules_failed"]
    print(f"Modules run ({len(run)}):")
    for m in run:
        lat = f", {m['latency_ms']:.0f}ms" if m.get("latency_ms") is not None else ""
        note = f" — {m['reason']}" if m.get("reason") else ""
        print(f"  - {m['module']} [{m.get('source') or 'n/a'}{lat}]{note}")
    if skipped:
        print(f"Modules skipped ({len(skipped)}):")
        for m in skipped:
            print(f"  - {m['module']}: {m['reason']}")
    if failed:
        print(f"Modules FAILED ({len(failed)}):")
        for m in failed:
            fb = " [fallback used]" if m.get("fallback_used") else ""
            print(f"  - {m['module']}: {m['reason']}{fb}")
    print(f"Manual speculative LLM API calls: {result.get('manual_llm_api_calls', 0)}")
    print(f"Manual speculative LLM cost: ${float(result.get('manual_llm_cost_usd', 0.0)):.4f}")
    print(f"Claude review required: {'YES' if result.get('claude_review_required') else 'NO'}")


def cmd_spec_consult(cfg: Config, ticker: str, mode: str,
                     *, event_context: bool = False) -> None:
    """Batch 20 (+ Batch 23 finalization): the FULL speculative research
    workflow for one ad-hoc ticker — setup/technical/structure, market
    regime, relative strength, sector context, risk officer, fundamentals,
    earnings/event calendar, institutional 13F/Form4, news. No OpenRouter
    call for speculative (Batch 21/22) — the raw data is printed below for
    a human reader; the manual-chat Claude session reads the same fields
    from the returned dict and does the bull/bear/research/risk/final-
    judgement synthesis itself (see `manual_claude_review`). See
    services/spec_consult.py's docstring for exactly what each --mode does
    and doesn't run."""
    from services import prices as prices_module, spec_consult, web_research_gateway

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = prices_module.PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = spec_consult.consult(cfg, conn, provider, ticker, mode=mode)
        web_event = None
        if event_context and result.get("ok"):
            technical_before = json.loads(json.dumps(
                result.get("technical_score") or {}, default=str
            ))
            web_event = web_research_gateway.gateway(cfg, conn).enrich(
                ticker, {
                    "ticker": ticker.upper(), "company": ticker.upper(),
                    "universe": {"issuer_id": None, "security_type": "equity"},
                    "valuation_context": {"company_metadata": {}},
                    "evidence_registry": [], "research_completeness": {"gap_audit": []},
                    "technical_score": result.get("technical_score") or {},
                    "deterministic_floor": result.get("deterministic_decision"),
                }, mode="TECHNICAL_SPEC",
                explicit_question=(
                    f"Is there a material corporate or regulatory event explaining today's "
                    f"move in {ticker.upper()}?"
                ), requester="spec-consult --event-context", persist=True,
            )
            result["web_event_context"] = {
                "status": web_event.get("status"),
                "sources": [row.get("url") for row in web_event.get("documents") or []],
                "event_only": True,
                "technical_score_unchanged": technical_before == (result.get("technical_score") or {}),
                "web_research_calls": web_event.get("web_research_calls", 0),
                "pages_reviewed": web_event.get("pages_reviewed", 0),
            }
    finally:
        conn.close()

    if not result["ok"]:
        print(f"{result['ticker']}: {result.get('error')}")
        _print_module_telemetry(result)
        return

    print(f"{result['ticker']}  mode={result['mode']}  consult_id={result.get('consult_id')}")
    _print_module_telemetry(result)
    if result.get("web_event_context"):
        print("Shared web event context: " + json.dumps(
            result["web_event_context"], ensure_ascii=False, default=str
        ))

    if result["mode"] == "hold":
        print(f"\nNote: {result.get('note') or ''}")
        hc = result.get("hold_check")
        if hc:
            print(f"Position review: {hc}")
        print(f"DETERMINISTIC DECISION: {result['deterministic_decision']}")
        print("(Claude final verdict still required in the current chat — see CLAUDE.md.)")
        return

    price = result.get("price")
    print(f"\nPrice: ${price:.2f}" if price is not None else "\nPrice: n/a")
    age = result.get("data_age_seconds")
    print(f"Data: {result.get('data_freshness')} ({result.get('data_source')}, "
         f"age {age:.0f}s, session {result.get('market_session')})"
         if age is not None else f"Data: {result.get('data_freshness')} ({result.get('data_source')})")
    if result.get("data_conflict"):
        dc = result["data_conflict"]
        print(f"DATA CONFLICT: Finnhub {dc['finnhub_price']:g} vs yfinance "
             f"{dc['yfinance_price']:g} ({dc['divergence_pct']:+.1f}%)")
    dq = result.get("data_quality") or {}
    print(f"Precision allowed: {dq.get('precision_allowed')}"
         + (f" ({dq['precision_denied_reason']})" if dq.get("precision_denied_reason") else ""))
    print(f"Market regime: {result.get('market_regime')}")
    print(f"Setup: {result.get('setup_type')}")

    sec = result.get("sector_context") or {}
    if sec.get("sector") not in (None, "UNAVAILABLE"):
        vs_spy = sec.get("vs_spy") or {}
        print(f"Sector: {sec['sector']} (ETF {sec.get('sector_etf')}) — trend {sec.get('sector_trend')}, "
             f"alignment {sec.get('sector_alignment')}, vs SPY: {vs_spy.get('tier')} "
             f"({vs_spy.get('excess_return_pct')})")
    else:
        print("Sector: UNAVAILABLE")

    print()
    iq, eq = result.get("idea_quality_score"), result.get("entry_quality_score")
    print(f"Idea Quality: {iq:.0f}/100" if iq is not None else "Idea Quality: n/a")
    print(f"Entry Quality: {eq:.0f}/100" if eq is not None else "Entry Quality: n/a")
    mc = result.get("market_compatibility")
    print(f"Market Compatibility: {mc:.0f}/100" if mc is not None else "Market Compatibility: n/a")
    print(f"Catalyst Quality: {result.get('catalyst_quality')}")
    rs = result.get("risk_score")
    print(f"Risk Score: {rs:.0f}/100" if rs is not None else "Risk Score: n/a")
    print(f"Risk Officer: {result.get('risk_officer_verdict')} — {result.get('risk_officer_reason')}")
    ts = result.get("total_score")
    print(f"Total Score: {ts:.1f}/100" if ts is not None else "Total Score: n/a")

    tsc = result.get("technical_score")
    if tsc:
        def _technical_value(name: str) -> str:
            value = tsc.get(name)
            return f"{float(value):.0f}" if value is not None else "n/a"

        print(f"Technical Score: {_technical_value('total')}/100 "
              f"(trend {_technical_value('trend')} / momentum {_technical_value('momentum')} / "
              f"volume {_technical_value('volume')} / structure {_technical_value('structure')} / "
              f"entry {_technical_value('entry')})")
    ind = result.get("indicators")
    if ind:
        print(f"Indicators: RSI {ind.get('rsi_14')}, EMA20 {ind.get('ema_20')}, EMA50 {ind.get('ema_50')}, "
             f"ATR14 {ind.get('atr_14')}, ADX14 {ind.get('adx_14')}, rel.volume {ind.get('relative_volume')}")
    if result.get("market_structure_pattern"):
        print(f"Market structure: {result['market_structure_pattern']}")
    sr = result.get("support_resistance")
    if sr:
        print(f"Support: {sr.get('support')}  Resistance: {sr.get('resistance')}")
    bo = result.get("breakout_event")
    if bo:
        print(f"Breakout/retest: {bo.get('event')} of {bo.get('level_type')} {bo.get('level')} "
             f"({bo.get('distance_pct'):+.2f}%)")
    fvg = result.get("fvg_nearest")
    if fvg:
        print(f"Nearest FVG: {fvg.get('type')} {fvg.get('bottom')}-{fvg.get('top')} "
             f"({fvg.get('filled_pct')}% filled)")
    lz = result.get("liquidity_zones")
    if lz:
        print(f"Liquidity zones — equal highs: {lz.get('equal_highs')}  equal lows: {lz.get('equal_lows')}")
    ob = result.get("order_blocks") or []
    if ob:
        print(f"Order blocks ({len(ob)}): {ob[:3]}")
    mtf = result.get("multi_timeframe_alignment")
    if mtf:
        print(f"MTF alignment (D/W/M): {mtf}")
    itf = result.get("intraday_timeframes") or {}
    detail = itf.get("_detail") or {}
    if detail:
        print("Intraday timeframes:")
        for tf in ("5m", "15m", "1h", "4h"):
            d = detail.get(tf) or {}
            print(f"  {tf:>3s}: {d.get('availability', 'UNAVAILABLE')}  "
                 f"candles={d.get('candle_count')}  last={d.get('last_candle_timestamp')}  "
                 f"freshness={d.get('freshness')}")
    print(f"Chase risk: {result.get('chase_risk')}")

    print("\nWhy Buy:")
    for line in result.get("why_buy", []):
        print(f"  + {line}")
    print("Why Not:")
    for line in result.get("why_not", []):
        print(f"  - {line}")

    et = result.get("entry_tiers") or {}
    if et:
        print(f"\nEntry tiers — Aggressive: {et.get('aggressive', 0):g} / "
             f"Preferred: {et.get('preferred', 0):g} / Confirmation: {et.get('confirmation', 0):g}")
    sp, tp = result.get("stop_price"), result.get("target_prices") or []
    print(f"Stop: {sp:g}" if sp is not None else "Stop: n/a")
    print(f"Targets: {', '.join(f'{t:g}' for t in tp)}" if tp else "Targets: n/a")
    rr = result.get("reward_risk")
    if rr:
        print(f"Reward:Risk to TP1: {rr.get('ratio_tp1')}:1 "
             f"(risk {rr.get('risk_pct')}%, reward {rr.get('reward_pct_tp1')}%)")
    tranches = result.get("position_tranches") or []
    if tranches:
        print(f"Position tranches: {tranches}")

    fundamentals = result.get("fundamentals")
    if fundamentals:
        print("\nFundamentals (SEC):")
        for k, v in fundamentals.items():
            # metric_sources is raw XBRL tag/accession provenance — useful
            # for auditing a number, not for a quick read; kept in the
            # underlying dict (e.g. for the manual chat) but skipped here.
            if v is not None and k != "metric_sources":
                print(f"  {k}: {v}")
    whale = result.get("whale_events") or []
    insider = result.get("insider_events") or []
    if whale or insider:
        print("\nInstitutional activity:")
        for e in whale[:5]:
            print(f"  [13F] {e.get('actor')}: {e.get('direction')} "
                 f"({e.get('filed_at')})")
        for e in insider[:5]:
            print(f"  [Form4] {e.get('actor')}: {e.get('direction')} "
                 f"{e.get('shares')}sh ({e.get('filed_at')})")
    cal = result.get("calendar_risk")
    if cal and cal.get("events"):
        print("\nUpcoming calendar events:")
        for ev in cal["events"][:5]:
            print(f"  {ev}")
    news = result.get("news_items") or []
    if news:
        print(f"\nNews ({len(news)} items):")
        for n in news[:8]:
            print(f"  [{n.get('published_at')}] {n.get('headline')} ({n.get('source')})")

    if not result.get("would_pass_automated_gates", True):
        print(f"\nWould NOT pass the automated spec-scan gates: "
             f"{'; '.join(result.get('blocked_reasons', []))}")

    if result.get("debate_verdict"):
        print(f"\nDebate verdict: {result['debate_verdict']}")

    print(f"\nDETERMINISTIC DECISION: {result['deterministic_decision']}")
    for reason in result.get("deterministic_decision_reasons", []):
        print(f"  reason: {reason}")
    print("(This is the deterministic floor, not a finished verdict — Claude in the "
         "current chat performs the bull/bear debate, risk review, and final judgement. "
         "See `manual_claude_review` in the structured result.)")


def cmd_spec_consult_history(cfg: Config, ticker: str | None) -> None:
    """Batch 23: recent spec_consult_log rows (persisted automatically by
    consult() whenever a conn is given) shown next to a freshly-fetched
    CURRENT price and, where available, replay-snapshot trade outcomes —
    so a past manual consult can be checked against what price actually
    did afterward, same purpose as spec-check-history but for the full
    consult workflow."""
    from services import prices as prices_module, spec_consult_replay

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = db.recent_spec_consult_snapshots(conn, ticker)
        if not rows:
            print(f"No spec_consult history yet{' for ' + ticker.upper() if ticker else ''}.")
            return

        provider = prices_module.PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        current_price_cache: dict[str, float | None] = {}
        for r in rows:
            t = r["ticker"]
            if not r["ok"]:
                print(f"[{r['created_at']}] {t:6s} consult_id={r['id']} DATA UNAVAILABLE ({r['error']})")
                continue
            if t not in current_price_cache:
                try:
                    q = provider.get_quote(t)
                    current_price_cache[t] = q.price if getattr(q, "ok", False) else None
                except Exception:
                    current_price_cache[t] = None
            now_price = current_price_cache[t]
            then_price = r["price"]
            if now_price is not None and then_price:
                move_pct = (now_price - then_price) / then_price * 100.0
                move_txt = f"{then_price:.2f} -> {now_price:.2f} ({move_pct:+.1f}%)"
            else:
                move_txt = f"{then_price:.2f} -> current price unavailable" if then_price else "n/a"
            print(f"[{r['created_at']}] {t:6s} consult_id={r['id']} mode={r['mode']} {move_txt}  "
                 f"setup={r['setup_type']}  decision={r['deterministic_decision']}")
            print(f"  {spec_consult_replay.render_summary(r['id'], t, conn)}")
    finally:
        conn.close()


def cmd_spec_compare(cfg: Config, ticker1: str, ticker2: str) -> None:
    """Batch 23: deterministic two-ticker comparison — runs two
    INDEPENDENT `spec_consult.consult(mode="full")` calls back-to-back
    (closest achievable timestamps for two sequential live fetches, no
    shared code path between them) and compares the results. No LLM API
    call anywhere in this command. The comparison table/helper verdict
    below is a deterministic aid — the actual comparative conclusion is
    still the calling Claude session's job (see CLAUDE.md)."""
    from services import prices as prices_module, spec_consult

    t1, t2 = ticker1.upper(), ticker2.upper()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = prices_module.PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        r1 = spec_consult.consult(cfg, conn, provider, t1, mode="full")
        r2 = spec_consult.consult(cfg, conn, provider, t2, mode="full")
    finally:
        conn.close()

    print(f"spec-compare {t1} vs {t2}")
    print(f"External LLM API calls from manual pipeline: 0")
    for label, r in ((t1, r1), (t2, r2)):
        if not r["ok"]:
            print(f"\n{label}: FAILED — {r.get('error')}")
            continue
        print(f"\n{label}  (consult_id={r.get('consult_id')}, latency={r.get('latency_ms')}ms)")
        print(f"  freshness: {r.get('data_freshness')}  age={r.get('data_age_seconds')}")
        print(f"  Idea Quality: {r.get('idea_quality_score')}   Entry Quality: {r.get('entry_quality_score')}")
        print(f"  Technical Score: {(r.get('technical_score') or {}).get('total')}")
        print(f"  Setup: {r.get('setup_type')}   Regime: {r.get('market_regime')}")
        rel = (r.get("idea_analysis") or {}).get("relative_strength") or {}
        print(f"  Relative strength: {rel.get('tier')}")
        sec = r.get("sector_context") or {}
        print(f"  Sector alignment: {sec.get('sector_alignment')}")
        cal = r.get("calendar_risk") or {}
        print(f"  Event risk: hard_block={cal.get('hard_block')}")
        print(f"  Chase risk: {r.get('chase_risk')}")
        rr = r.get("reward_risk") or {}
        print(f"  Reward:Risk to TP1: {rr.get('ratio_tp1')}")
        print(f"  Deterministic decision: {r.get('deterministic_decision')}")

    helper_verdict = _spec_compare_helper_verdict(r1, r2)
    print(f"\nHelper verdict (deterministic aid only — NOT the final comparative "
         f"conclusion, see CLAUDE.md): {helper_verdict}")
    print("Claude in the current chat still forms the actual comparative conclusion "
         "from the two structured bundles above.")


def _spec_compare_helper_verdict(r1: dict, r2: dict) -> str:
    """Pure, deterministic — a coarse aid only, never the final word (see
    cmd_spec_compare's docstring/CLAUDE.md). Ranks by deterministic_decision
    first (APPROVE beats WAIT beats REDUCE SIZE beats REJECT/failure), then
    by idea_quality_score as a tiebreaker."""
    order = {"APPROVE": 3, "WAIT": 2, "REDUCE SIZE": 1, "REJECT": 0}

    def _rank(r: dict) -> tuple[int, float]:
        if not r.get("ok"):
            return (-1, -1.0)
        return (order.get(r.get("deterministic_decision"), 0), r.get("idea_quality_score") or 0.0)

    rank1, rank2 = _rank(r1), _rank(r2)
    if rank1 == (-1, -1.0) and rank2 == (-1, -1.0):
        return "REJECT BOTH"
    if rank1[0] <= 0 and rank2[0] <= 0:
        return "REJECT BOTH"
    if rank1[0] == 2 and rank2[0] == 2:
        return "WATCH BOTH"
    if rank1 > rank2:
        return "BETTER NOW" if rank1[0] == 3 else "BETTER ON PULLBACK"
    if rank2 > rank1:
        return "BETTER NOW" if rank2[0] == 3 else "BETTER ON PULLBACK"
    return "WATCH BOTH"


def cmd_spec_check_history(cfg: Config, ticker: str | None) -> None:
    """Batch 19: recent spec_check() snapshots (persisted automatically by
    spec_check() whenever cmd_spec_check opens a conn) shown next to a
    freshly-fetched CURRENT price, so a past manual recommendation can be
    checked against what price actually did afterward. On-demand
    comparison, not a scheduled job — see db.recent_spec_check_snapshots."""
    from services import prices as prices_module

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = db.recent_spec_check_snapshots(conn, ticker)
    finally:
        conn.close()
    if not rows:
        print(f"No spec_check history yet{' for ' + ticker.upper() if ticker else ''}.")
        return

    provider = prices_module.PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
    current_price_cache: dict[str, float | None] = {}
    for r in rows:
        t = r["ticker"]
        if not r["ok"]:
            print(f"[{r['created_at']}] {t:6s} DATA UNAVAILABLE ({r['error']})")
            continue
        if t not in current_price_cache:
            try:
                q = provider.get_quote(t)
                current_price_cache[t] = q.price if getattr(q, "ok", False) else None
            except Exception:
                current_price_cache[t] = None
        now_price = current_price_cache[t]
        then_price = r["price"]
        if now_price is not None and then_price:
            move_pct = (now_price - then_price) / then_price * 100.0
            move_txt = f"{then_price:.2f} -> {now_price:.2f} ({move_pct:+.1f}%)"
        else:
            move_txt = f"{then_price:.2f} -> current price unavailable" if then_price else "n/a"
        mode_txt = ("PRECISION" if r["precision_allowed"]
                   else f"CONDITIONAL ({r['precision_denied_reason']})")
        print(f"[{r['created_at']}] {t:6s} {move_txt}  setup={r['setup_type']}  {mode_txt}")


def cmd_analyze(cfg: Config, send: bool, use_cache: bool, use_llm: bool,
                use_news: bool, use_whale: bool, use_valuation: bool = True,
                use_social: bool = True) -> None:
    from services import daily
    from services.prices import PriceProvider

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        if use_llm and not cfg.is_llm_ready():
            print("OpenRouter is unavailable — running rule-based + Phase-2 data, no LLM.")
        report = daily.run_full(cfg, conn, provider, use_llm=use_llm, use_news=use_news,
                                use_whale=use_whale, use_cache=use_cache,
                                use_valuation=use_valuation, use_social=use_social, send=send)
        print("\n" + daily.render_full(report) + "\n")
        if send and cfg.is_telegram_ready():
            print("📨 sent to Telegram")
    finally:
        conn.close()


def cmd_news(cfg: Config) -> None:
    from services import news
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        from services import core_ig_qs
        holdings = core_ig_qs.active_portfolio_holdings(cfg, conn)
        from services.daily import _news_universe
        if core_ig_qs.enabled(cfg):
            watch = set(core_ig_qs.settings(cfg).get("targets") or {})
        else:
            watch = {str(x).upper() for e in cfg.watchlist.values() if isinstance(e, dict)
                     for x in (e.get("etfs", []) or []) + (e.get("stocks", []) or [])}
        hset = {str(h["ticker"]).upper() for h in holdings}
        provider_status: dict = {}
        items = news.run_pipeline(
            cfg.news_cfg, _news_universe(cfg, holdings), hset, watch,
            sector_of=cfg.sector_of, finnhub_api_key=cfg.finnhub_api_key,
            alpaca_cfg=cfg,
            provider_status=provider_status,
        )
        news.persist_provider_health(conn, provider_status)
        print(f"Top {len(items)} news:")
        for it in items:
            print(f"  [{it.relevance:>5.2f}] {it.sentiment:8s} {it.ticker:5s} {it.headline[:90]}")
    finally:
        conn.close()


def cmd_whale(cfg: Config) -> None:
    from services import core_ig_qs, insider_form4, whale_13f
    if core_ig_qs.enabled(cfg):
        watch = set(core_ig_qs.settings(cfg).get("targets") or {})
    else:
        watch = {str(x).upper() for e in cfg.watchlist.values() if isinstance(e, dict)
                 for x in (e.get("etfs", []) or []) + (e.get("stocks", []) or [])}
    wc = cfg.whale_cfg
    print("13F quarter-over-quarter increases (trend confirmation only):")
    hits = whale_13f.scan(wc.get("tracked_institutions", {}), cfg.sec_contact_email, watch)
    for tk, hs in hits.items():
        for h in hs:
            print(f"  {tk:5s} {h.actor:24s} {h.shares:>12,.0f} sh  ${h.value:,.0f}")
    if not hits:
        print("  (none matched our universe this run)")
    print("\nForm 4 insider buys:")
    conn = db.connect(cfg.db_path)
    try:
        rows = (core_ig_qs.active_portfolio_holdings(cfg, conn)
                if core_ig_qs.enabled(cfg)
                else db.get_holdings(conn, include_zero=False))
        holdings = [str(h["ticker"]).upper() for h in rows]
    finally:
        conn.close()
    ins = insider_form4.scan(
        holdings or (sorted(watch) if core_ig_qs.enabled(cfg) else ["XLV", "URA", "FCX"]),
        cfg.sec_contact_email,
    )
    for tk, evs in ins.items():
        for e in evs[:3]:
            print(f"  {tk:5s} {e.actor:24s} {e.detail[:70]}")
    if not ins:
        print("  (no recent insider buys found)")


def cmd_opportunities(cfg: Config, use_cache: bool) -> None:
    from services import daily
    from services.prices import PriceProvider
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        report = daily.run_full(cfg, conn, provider, use_llm=False, use_cache=use_cache,
                                send=False)
        opps = report.get("opportunities", [])
        print(f"{len(opps)} opportunity candidates:")
        for o in opps:
            print(f"  {o['ticker']:5s} [{o['sector']}] score {o['score']:.0f} "
                  f"{o['type']} — {o['reason']}")
    finally:
        conn.close()


def cmd_report(cfg: Config, kind: str, send: bool) -> None:
    from services import digest, reports
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        if kind == "monthly":
            report = reports.monthly_report(conn, cfg)
            text = reports.render_monthly(report)
        else:
            report = reports.weekly_report(conn, cfg)
            text = reports.render_weekly(report)
        print("\n" + text + "\n")
        if send and cfg.is_telegram_ready():
            digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, text)
            print("📨 sent to Telegram")
    finally:
        conn.close()


def cmd_bot(cfg: Config) -> None:
    from services import telegram_bot
    telegram_bot.run(cfg)


def cmd_schedule(cfg: Config) -> None:
    from services import scheduler
    scheduler.start(cfg)


def cmd_opportunity_consult(cfg: Config, ticker: str, *, deep: bool = False) -> None:
    from services import opportunity_research
    from services.prices import PriceProvider

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        # A normal consult is read-only.  A user-requested deep consult may
        # persist only grounded research evidence, never a trade or order.
        bundle = opportunity_research.build_manual_bundle(
            cfg, conn, provider, ticker, persist=deep, deep=deep
        )
    finally:
        conn.close()
    print(json.dumps(bundle, ensure_ascii=False, indent=2, default=str))


def cmd_core_consult(cfg: Config, ticker: str, *, deep: bool = False) -> None:
    from services import core_ig_qs, core_research
    if core_ig_qs.enabled(cfg):
        print(json.dumps({"status": "DEPRECATED_FOR_NEW_BUYS", "strategy": core_ig_qs.STRATEGY_ID,
                          "ticker": ticker.upper(), "action": "WATCH",
                          "reason": "legacy CORE consult cannot issue IG-QS capital advice; use core-ig-qs --shadow"}))
        return
    from services.prices import PriceProvider

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        bundle = core_research.build_manual_bundle(
            cfg, conn, provider, ticker, deep=deep,
        )
    finally:
        conn.close()
    print(json.dumps(bundle, ensure_ascii=False, indent=2, default=str))


def cmd_emerging_discovery(cfg: Config, *, ticker: str | None, stage: str,
                           dry_run: bool, send: bool,
                           force_research: bool = False) -> None:
    """Run the research-only Emerging Business Discovery branch."""
    from services import emerging_discovery
    from services.prices import PriceProvider

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = emerging_discovery.run(
            cfg, conn, provider=provider, ticker=ticker, stage=stage,
            dry_run=dry_run, send=send and not dry_run,
            force_research=force_research,
            job_name=f"manual_emerging_discovery_{stage}",
        )
        summary = {
            "status": result.get("status"), "version": result.get("version"),
            "stage": result.get("stage"), "as_of": result.get("as_of"),
            "agent_calls": result.get("agent_calls"), "web_calls": result.get("web_calls"),
            "cost_usd": result.get("cost_usd"), "telegram_sends": result.get("telegram_sends"),
            "legacy_reconciliation": result.get("legacy_reconciliation"),
            "run_health": {
                key: (result.get("stats") or {}).get(key)
                for key in ("agent_statuses", "web_statuses", "degraded_reasons",
                            "semantic_completed", "semantic_not_escalated",
                            "semantic_skipped_runtime", "semantic_skipped_provider",
                            "agent_circuit_open", "elapsed_ms", "universe_scan",
                            "research_refresh")
            },
            "automatic_trades": 0, "manual_confirmation_required": True,
            "candidates": [{
                "ticker": row.get("ticker"), "state": row.get("current_state"),
                "decision": row.get("decision"), "idea_type": row.get("idea_type"),
                "business_discovery": row.get("business_discovery_score"),
                "semantic_status": row.get("semantic_status"),
                "research_gate_status": (row.get("research_gate_status") or
                                         ((row.get("candidate_pack") or {}).get(
                                             "research_refresh") or {}).get(
                                                 "last_attempt_reason")),
                "research_refresh": {
                    key: ((row.get("candidate_pack") or {}).get(
                        "research_refresh") or {}).get(key)
                    for key in ("status", "last_attempt", "next_review_condition")
                },
                "survivability": row.get("survivability_score"),
                "expectations_gap": row.get("expectations_gap_score"),
                "freshness": row.get("freshness_score"),
                "evidence_quality": row.get("evidence_quality_score"),
                "research_completeness": (row.get("candidate_pack") or {}).get(
                    "research_completeness"),
                "capital_permission": "NONE", "proposed_amount": 0,
            } for row in result.get("candidates") or []],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_emerging_status(cfg: Config) -> None:
    from services import emerging_discovery

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        print(json.dumps(emerging_discovery.status(conn), ensure_ascii=False,
                         indent=2, default=str))
    finally:
        conn.close()


def cmd_ebd_funnel_status(cfg: Config) -> None:
    from services import emerging_funnel_experiment

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        print(json.dumps(emerging_funnel_experiment.status(cfg, conn),
                         ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_eit_validation_audit(cfg: Config, action: str) -> None:
    from services import eit_validation_gate_audit

    result = (eit_validation_gate_audit.run(cfg) if action == "run"
              else eit_validation_gate_audit.status(cfg))
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cmd_eit_expectations_audit(cfg: Config, action: str) -> None:
    from services import eit_expectations_audit

    result = (eit_expectations_audit.run(cfg) if action == "run"
              else eit_expectations_audit.status(cfg))
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cmd_eit_research_decision(cfg: Config, action: str) -> None:
    from services import eit_research_decision

    if action == "current":
        from pathlib import Path
        from services import eit_research_operational
        result = eit_research_operational.status(
            Path(cfg.db_path).with_name("eit_research_operational.db"))
    else:
        result = (eit_research_decision.run(cfg) if action == "run"
                  else eit_research_decision.status(cfg))
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cmd_eit_agent_benchmark(cfg: Config, action: str, *, agent: str,
                            tickers: list[str], max_pairs: int,
                            max_cost_usd: float) -> None:
    from services import eit_agent_benchmark

    if action == "freeze":
        result = eit_agent_benchmark.freeze(
            cfg, tickers=tuple(tickers) if tickers else eit_agent_benchmark.TICKERS)
    elif action == "run":
        result = eit_agent_benchmark.run(
            cfg, agent_name=agent,
            tickers=tuple(tickers) if tickers else eit_agent_benchmark.TICKERS,
            max_pairs=max_pairs, max_cost_usd=max_cost_usd,
        )
    else:
        result = eit_agent_benchmark.status(cfg)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cmd_eit(cfg: Config, action: str, tickers: list[str] | None = None) -> None:
    from services import emerging_inflection_trading as eit
    from services import eit_reporting
    from services import eit_paper_pilot

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        if action == "intake":
            result = eit.run_intake(cfg, conn, tickers=tickers or None)
        elif action == "review":
            result = eit.run_watch_review(cfg, conn)
        elif action == "weekly":
            result = eit.run_weekly_review(cfg, conn)
        elif action == "health":
            result = eit_reporting.health(cfg, conn)
        elif action == "paper-status":
            result = {"active": eit.paper_pilot_active(cfg, conn),
                      "activation": eit_paper_pilot.latest_activation(conn),
                      "current_manifest": eit_paper_pilot.policy_manifest(cfg),
                      "real_capital_permission": "NONE"}
        elif action == "paper-preflight":
            result = eit_paper_pilot.preflight(cfg, conn)
        elif action == "paper-activate":
            result = eit_paper_pilot.activate(cfg, conn)
        elif action == "paper-upgrade":
            result = eit_paper_pilot.upgrade(cfg, conn)
        elif action in {"paper-daily", "paper-weekly"}:
            result = eit_paper_pilot.paper_report(
                cfg, conn, days=7 if action == "paper-weekly" else 1)
        elif action == "card":
            if len(tickers or []) != 1:
                raise ValueError("eit-shadow card requires one ticker")
            result = eit_reporting.candidate_card(conn, tickers[0])
        else:
            result = eit.status(conn)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_emerging_replay(cfg: Config, ticker: str, as_of: str) -> None:
    from services import emerging_discovery
    from services.prices import PriceProvider

    parsed = datetime.fromisoformat(as_of.replace("Z", "+00:00"))
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = emerging_discovery.replay(
            cfg, conn, ticker, as_of=parsed, provider=provider
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_issuer_taxonomy_audit(cfg: Config, *, apply: bool = False) -> None:
    from services import issuer_taxonomy_audit
    from services.prices import PriceProvider

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        output = issuer_taxonomy_audit.run(
            cfg, conn, provider=provider, apply_high_confidence=apply,
        )
    finally:
        conn.close()
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


def cmd_web_research(cfg: Config, ticker: str, question: str) -> None:
    from services import opportunity_research, web_research_gateway
    from services.prices import PriceProvider

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        bundle = opportunity_research.build_manual_bundle(
            cfg, conn, provider, ticker, persist=False, deep=False,
        )
        result = web_research_gateway.gateway(cfg, conn).enrich(
            ticker, bundle, mode="DEBUG", explicit_question=question,
            requester="web-research CLI", persist=True,
        )
    finally:
        conn.close()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cmd_research_trace(cfg: Config, ticker: str) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        output = db.web_research_trace(conn, ticker)
    finally:
        conn.close()
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


def cmd_web_status(cfg: Config, *, live: bool = False) -> None:
    from services import web_research_gateway

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        output = {
            "runtime": web_research_gateway.gateway(cfg, conn).health(live=live),
            "history": db.latest_web_provider_health(conn),
            "automatic_trades": 0,
        }
    finally:
        conn.close()
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


def cmd_agent_web_proof(cfg: Config, ticker: str) -> None:
    """Controlled evidence-only agent -> gateway -> one re-evaluation proof."""
    from services import (opportunity_classification, opportunity_research,
                          opportunity_research_completeness, web_research_gateway)
    from services.agent_runner import AgentRunner
    from services.agent_schemas import ResearchBriefOutput

    ticker = ticker.upper()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        business = db.latest_business_change_state(conn, ticker) or {}
        expectation = db.latest_opportunity_revision_state(conn, ticker) or {}
        evidence = db.opportunity_evidence(conn, ticker, limit=120)
        classification = opportunity_classification.classify(
            cfg, ticker, evidence=evidence, conn=conn,
        )
        bundle = {
            "ticker": ticker,
            "discovery_stage": business.get("discovery_stage") or "UNAVAILABLE",
            "discovery_priority": business.get("discovery_priority") or 0,
            "business_change_summary": business,
            "expectation_change_summary": expectation,
            "classification": classification,
            "evidence_registry": evidence,
            "available_evidence_ids": [
                str(row.get("evidence_id")) for row in evidence
                if row.get("field_state") == "AVAILABLE" and row.get("evidence_id")
            ],
            "data_gaps": sorted(set(
                list(business.get("data_gaps") or [])
                + list(expectation.get("data_gaps") or [])
            )),
            "provider_status": {},
            "event_context": {},
        }
        profile = opportunity_classification.research_profile(classification, "")
        bundle["research_completeness"] = opportunity_research_completeness.assess(
            bundle, classification=classification, profile=profile,
            provider_status={}, event_context={},
        )
        payload = {
            "candidate": {
                "ticker": ticker, "mode": "opportunity", "action": "RESEARCH_NOW",
                "amount_usd": 0, "score": bundle["discovery_priority"],
            },
            "mode_contract": {"mode": "opportunity", "automatic_trades": 0},
            "opportunity_research_bundle": opportunity_research.compact_bundle(bundle),
            "evidence_registry": opportunity_research.compact_bundle(bundle).get(
                "evidence_registry", []
            ),
            "grounding_required": True,
            "controlled_proof": {
                "purpose": "Request only a material missing fact if one blocks assessment",
                "capital_mutation_allowed": False,
            },
        }
        runner = AgentRunner(cfg, conn, job_name="controlled_agent_web_proof")
        first = runner.run(
            agent_name="research_agent", task_type="financial_research_synthesis",
            prompt_file="prompts/agents/research_agent.md", payload=payload,
            schema_model=ResearchBriefOutput, max_tokens=2200,
            ticker=ticker, mode="opportunity",
        )
        requests_ = list((first.data or {}).get("research_requests") or [])
        enrichment = web_research_gateway.gateway(cfg, conn).resolve_agent_requests(
            ticker, bundle, mode="OPPORTUNITY_AUTO", requests_=requests_,
            requester="research_agent:controlled_proof",
        ) if requests_ else {"status": "NO_REQUEST", "evidence": []}
        new_rows = list(enrichment.get("evidence") or [])
        second = None
        if first.ok and requests_:
            merged = {
                row.get("evidence_id") or row.get("fingerprint"): row
                for row in [*evidence, *new_rows]
                if row.get("evidence_id") or row.get("fingerprint")
            }
            bundle["evidence_registry"] = list(merged.values())
            bundle["available_evidence_ids"] = [
                str(row.get("evidence_id")) for row in bundle["evidence_registry"]
                if row.get("field_state") == "AVAILABLE" and row.get("evidence_id")
            ]
            payload2 = dict(payload)
            payload2["opportunity_research_bundle"] = opportunity_research.compact_bundle(bundle)
            payload2["evidence_registry"] = payload2["opportunity_research_bundle"].get(
                "evidence_registry", []
            )
            payload2["research_round"] = {
                "round": 1, "status": enrichment.get("status"),
                "evidence_ids": [row.get("evidence_id") for row in new_rows],
                "no_more_research_rounds": True,
            }
            second = runner.run(
                agent_name="research_agent", task_type="financial_research_synthesis",
                prompt_file="prompts/agents/research_agent.md", payload=payload2,
                schema_model=ResearchBriefOutput, max_tokens=2200,
                ticker=ticker, mode="opportunity",
            )
        output = {
            "ticker": ticker,
            "first_agent": {
                "ok": first.ok, "status": first.status,
                "agent_run_id": first.agent_run_id, "research_requests": requests_,
                "cost_usd": first.cost_usd, "latency_ms": first.latency_ms,
            },
            "gateway": {
                "status": enrichment.get("status"),
                "evidence_ids": [row.get("evidence_id") for row in new_rows],
                "search_calls": enrichment.get("web_research_calls", 0),
                "fetch_calls": enrichment.get("page_requests", 0),
                "elapsed_ms": enrichment.get("elapsed_ms", 0),
            },
            "second_agent": ({
                "ok": second.ok, "status": second.status,
                "agent_run_id": second.agent_run_id, "cost_usd": second.cost_usd,
                "latency_ms": second.latency_ms,
                "remaining_requests": list((second.data or {}).get("research_requests") or []),
                "remaining_requests_status": "IGNORED_MAX_ROUNDS",
            } if second else None),
            "research_rounds": 1 if requests_ else 0,
            "capital_mutation": 0,
            "automatic_trades": 0,
        }
    finally:
        conn.close()
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


def cmd_opportunity_replay(cfg: Config, ticker: str, as_of: str) -> None:
    from services import opportunity_replay
    from services.prices import PriceProvider

    stamp = datetime.fromisoformat(as_of.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        bundle = opportunity_replay.replay(cfg, conn, provider, ticker, as_of=stamp)
    finally:
        conn.close()
    print(json.dumps(bundle, ensure_ascii=False, indent=2, default=str))


def cmd_discovery_status(cfg: Config) -> None:
    from services import runtime_identity
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        universe_total = int(conn.execute(
            "SELECT COUNT(*) FROM global_discovery_universe"
        ).fetchone()[0])
        universe_eligible = int(conn.execute(
            """SELECT COUNT(*) FROM global_discovery_universe
               WHERE eligibility_status!='EXCLUDED'"""
        ).fetchone()[0])
        eligible_issuers = int(conn.execute(
            """SELECT COUNT(DISTINCT issuer_id) FROM global_discovery_universe
               WHERE eligibility_status!='EXCLUDED'"""
        ).fetchone()[0])
        since = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0).isoformat()
        changed = db.active_changed_tickers(conn, since=since, limit=1000)
        health = [dict(row) for row in conn.execute(
            "SELECT * FROM scheduler_job_health ORDER BY job_name"
        ).fetchall()]
        providers = [dict(row) for row in conn.execute(
            """SELECT h.* FROM opportunity_provider_health h
               JOIN (SELECT provider,capability,MAX(id) AS max_id
                     FROM opportunity_provider_health GROUP BY provider,capability) latest
                 ON latest.max_id=h.id
               ORDER BY h.provider,h.capability"""
        ).fetchall()]
        funnel = {
            "deep_candidates": int(conn.execute(
                "SELECT COUNT(DISTINCT ticker) FROM opportunity_pipeline_traces WHERE created_at>=?",
                (since,),
            ).fetchone()[0]),
            "research_now": int(conn.execute(
                """SELECT COUNT(DISTINCT ticker) FROM opportunity_pipeline_traces
                   WHERE created_at>=? AND decision='RESEARCH_NOW'""", (since,),
            ).fetchone()[0]),
            "opportunity_signals": int(conn.execute(
                """SELECT COUNT(*) FROM trade_signals
                   WHERE created_at>=? AND mode='opportunity'""", (since,),
            ).fetchone()[0]),
            "documents_ingested": int(conn.execute(
                "SELECT COUNT(*) FROM opportunity_documents WHERE retrieved_at>=?", (since,)
            ).fetchone()[0]),
            "evidence_created": int(conn.execute(
                "SELECT COUNT(*) FROM opportunity_evidence_registry WHERE created_at>=?", (since,)
            ).fetchone()[0]),
            "business_triggers": int(conn.execute(
                "SELECT COUNT(*) FROM business_change_state WHERE updated_at>=?", (since,)
            ).fetchone()[0]),
            "telegram_news_items": int(conn.execute(
                """SELECT COUNT(*) FROM news_items
                   WHERE created_at>=? AND ingest_provider='telegram_mtproto'""", (since,)
            ).fetchone()[0]),
        }
        agent_impact = [dict(row) for row in conn.execute(
            """SELECT agent_name,COUNT(*) AS uses,SUM(cache_hit) AS cache_hits,
                      SUM(CASE WHEN status='ok' THEN 1 ELSE 0 END) AS api_successes,
                      SUM(COALESCE(input_tokens,0)) AS input_tokens,
                      SUM(COALESCE(output_tokens,0)) AS output_tokens,
                      ROUND(SUM(COALESCE(cost_usd,0)),6) AS cost_usd
               FROM agent_runs WHERE created_at>=? AND mode IN ('opportunity','discovery','batch')
               GROUP BY agent_name ORDER BY agent_name""", (since,),
        ).fetchall()]
        attribution = {
            str(row["agent_name"]): dict(row) for row in conn.execute(
                """SELECT agent_name,COUNT(*) AS attributed_candidates,
                          SUM(CASE WHEN impact_type NOT IN ('NONE','CONTEXT_ONLY')
                                   THEN 1 ELSE 0 END) AS decision_impacts,
                          SUM(CASE WHEN impact_type='VETO' THEN 1 ELSE 0 END) AS vetoes,
                          SUM(CASE WHEN impact_type='SIZE_REDUCTION' THEN 1 ELSE 0 END)
                            AS size_reductions,
                          SUM(CASE WHEN impact_type='CONTEXT_ONLY' THEN 1 ELSE 0 END)
                            AS context_only
                   FROM decision_attribution
                   WHERE created_at>=? AND mode='opportunity'
                   GROUP BY agent_name""",
                (since,),
            ).fetchall()
        }
        for row in agent_impact:
            impact = attribution.pop(str(row["agent_name"]), {})
            row.update({
                "attributed_candidates": int(impact.get("attributed_candidates") or 0),
                "decision_impacts": int(impact.get("decision_impacts") or 0),
                "vetoes": int(impact.get("vetoes") or 0),
                "size_reductions": int(impact.get("size_reductions") or 0),
                "context_only": int(impact.get("context_only") or 0),
            })
        for agent_name, impact in attribution.items():
            agent_impact.append({
                "agent_name": agent_name, "uses": 0, "cache_hits": 0,
                "api_successes": 0, "input_tokens": 0, "output_tokens": 0,
                "cost_usd": 0.0,
                "attributed_candidates": int(impact.get("attributed_candidates") or 0),
                "decision_impacts": int(impact.get("decision_impacts") or 0),
                "vetoes": int(impact.get("vetoes") or 0),
                "size_reductions": int(impact.get("size_reductions") or 0),
                "context_only": int(impact.get("context_only") or 0),
            })
        agent_impact.sort(key=lambda row: str(row["agent_name"]))
        counts = {}
        for table in ("business_change_snapshots", "business_change_state",
                      "opportunity_revision_state", "opportunity_expectation_events",
                      "opportunity_evidence_registry", "opportunity_changed_tickers",
                      "opportunity_estimate_snapshots", "opportunity_issuer_sources",
                      "opportunity_documents", "opportunity_web_research_cache",
                      "web_research_requests", "web_research_sources",
                      "web_provider_health"):
            counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        output = {
            "runtime": runtime_identity.latest(conn),
            "universe": {
                "total": universe_total, "eligible": universe_eligible,
                "eligible_issuers": eligible_issuers,
            },
            "changed_today": len(changed), "funnel_today": funnel,
            "table_counts": counts, "scheduler_jobs": health,
            "providers": providers, "agent_impact_today": agent_impact,
            "automatic_trades": 0,
        }
    finally:
        conn.close()
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


def _opportunity_trace(conn, ticker: str) -> dict:
    from services import business_change as business_change_service

    symbol = ticker.upper()
    universe = db.global_discovery_security(conn, symbol)
    business = db.latest_business_change_state(conn, symbol)
    expectation = db.latest_opportunity_revision_state(conn, symbol)
    evidence = db.opportunity_evidence(conn, symbol, limit=250)
    evidence.sort(key=lambda row: (
        row.get("field_state") == "AVAILABLE",
        row.get("metric") in business_change_service.MATERIAL_EVIDENCE_METRICS,
        row.get("source_type") in {"sec_filing", "company_release"},
        str(row.get("source_timestamp") or ""),
    ), reverse=True)
    compact_evidence = [{key: row.get(key) for key in (
        "evidence_id", "metric", "scope", "entity", "value", "unit", "period",
        "field_state", "source_type", "source_document", "source_span",
        "source_timestamp", "freshness_status", "confidence", "extraction_method",
    )} for row in evidence[:10]]
    event_rows = [dict(row) for row in conn.execute(
        "SELECT * FROM opportunity_changed_tickers WHERE ticker=? ORDER BY id DESC LIMIT 30",
        (symbol,),
    ).fetchall()]
    events = []
    for row in event_rows[:10]:
        try:
            metadata = json.loads(row.get("metadata_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            metadata = {}
        events.append({key: row.get(key) for key in (
            "id", "ticker", "trigger_type", "trigger_timestamp", "source",
            "priority_hint", "status", "dedupe_key",
        )} | {key: metadata.get(key) for key in (
            "headline", "event_type", "gate_status", "trigger_reason",
        )})
    agents = [dict(row) for row in conn.execute(
        """SELECT created_at,agent_name,status,verdict,confidence,decision_before,
                  decision_after,amount_before,amount_after,impact_type,cost_usd
           FROM agent_runs WHERE ticker=? AND mode='opportunity'
           ORDER BY id DESC LIMIT 30""", (symbol,),
    ).fetchall()]
    signal_rows = [dict(row) for row in conn.execute(
        "SELECT * FROM trade_signals WHERE ticker=? AND mode='opportunity' ORDER BY id DESC LIMIT 10",
        (symbol,),
    ).fetchall()]
    signals = [{key: row.get(key) for key in (
        "id", "created_at", "ticker", "mode", "action", "score", "amount_usd",
        "status", "sent_at",
    )} for row in signal_rows]
    latest = (business or {}).get("latest_snapshot") or {}
    business_summary = ({key: (business or {}).get(key) for key in (
        "ticker", "decision", "discovery_priority", "discovery_stage",
        "discovery_confidence", "primary_trigger", "triggers", "data_gaps",
        "company_quality_floor", "quality_flags", "updated_at",
    )} | {"latest_snapshot": {key: latest.get(key) for key in (
        "period_end", "document_date", "document_type", "source", "source_tier",
        "metrics", "data_quality",
    )}}) if business else None
    expectation_summary = {key: (expectation or {}).get(key) for key in (
        "decision", "subtype", "expectation_momentum", "analyst_revision_breadth",
        "revision_history_days", "revision_confidence", "opportunity_quality",
        "current_entry_timing", "timing_decision", "updated_at",
    )} if expectation else None
    if expectation_summary is not None:
        quality = (expectation or {}).get("data_quality") or {}
        expectation_summary["data_quality"] = {key: quality.get(key) for key in (
            "analyst_revision_feed", "estimate_revision_feed", "target_revision_feed",
            "critical_degraded",
        )}
        expectation_summary["provider_status"] = {
            name: {key: spec.get(key) for key in ("status", "capability", "error")}
            for name, spec in (quality.get("providers") or {}).items()
            if isinstance(spec, dict)
        }
    material_count = sum(
        row.get("field_state") == "AVAILABLE"
        and row.get("metric") in business_change_service.MATERIAL_EVIDENCE_METRICS
        for row in evidence
    )
    return {
        "ticker": symbol, "universe": universe, "triggers": events,
        "trigger_count": len(event_rows), "evidence": compact_evidence,
        "evidence_count": len(evidence), "material_evidence_count": material_count,
        "business_change": business_summary, "expectation_change": expectation_summary,
        "agents": agents, "signals": signals, "automatic_trades": 0,
    }


def cmd_opportunity_trace(cfg: Config, ticker: str) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        output = _opportunity_trace(conn, ticker)
    finally:
        conn.close()
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


def cmd_discovery_miss(cfg: Config, ticker: str) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        trace = _opportunity_trace(conn, ticker)
        business = trace.get("business_change") or {}
        expectation = trace.get("expectation_change") or {}
        if not trace.get("universe"):
            reason = "UNIVERSE_MISS"
        elif not trace.get("triggers") and not trace.get("evidence"):
            reason = "SOURCE_MISS"
        elif not int(trace.get("material_evidence_count") or 0):
            material_trigger_types = {
                "FILING", "FILING_FORM", "EARNINGS", "GUIDANCE", "CONTRACT", "M&A",
                "ANALYST_ACTION", "ESTIMATE_REVISION", "BUSINESS_CHANGE",
            }
            reason = "EXTRACTION_MISS" if any(
                str(row.get("trigger_type") or "").upper() in material_trigger_types
                for row in trace.get("triggers") or []
            ) else "SOURCE_MISS"
        elif not business or float(business.get("discovery_priority") or 0) < float(
                cfg.opportunity_discovery_v3_cfg.get("watch_priority_min", 35)):
            reason = "SCORING_MISS"
        elif business.get("decision") == "RESEARCH_NOW" and not trace.get("agents"):
            reason = "AGENT_MISS"
        elif float(expectation.get("opportunity_quality") or 0) >= 60 and float(
                expectation.get("current_entry_timing") or 0) < 58:
            reason = "TIMING_ONLY"
        elif trace.get("signals"):
            reason = "DEDUPED"
        else:
            reason = "DATA_QUALITY_BLOCK"
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        miss_id = db.save_discovery_miss(conn, {
            "ticker": ticker, "as_of": now, "reason_class": reason,
            "details": trace, "resolved": False,
        })
        output = {"miss_id": miss_id, "reason_class": reason, "trace": trace}
    finally:
        conn.close()
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


def cmd_telegram_auth(cfg: Config, request: bool, code: str | None, password: str | None) -> None:
    import asyncio
    from services import macro_watch

    if not cfg.is_macro_watch_configured():
        print("⚠️ Set TG_API_ID, TG_API_HASH, TG_PHONE in .env first "
              "(get API_ID/HASH from https://my.telegram.org/apps).")
        return
    if request:
        msg = asyncio.run(macro_watch.request_login_code(cfg))
    elif code:
        msg = asyncio.run(macro_watch.complete_login(cfg, code, password))
    else:
        print("Usage: telegram-auth --request   OR   telegram-auth --code 12345 [--password PWD]")
        return
    print(msg)


def cmd_telegram_listen(cfg: Config) -> None:
    import asyncio
    from services import macro_watch

    if not cfg.is_macro_watch_configured():
        print("⚠️ Set TG_API_ID, TG_API_HASH, TG_PHONE in .env first.")
        return
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        asyncio.run(macro_watch.run_listener(cfg, conn))
    finally:
        conn.close()


def cmd_cash(cfg: Config, action: str | None, amount: float | None, note: str | None) -> None:
    from services import core_ig_qs
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        if core_ig_qs.enabled(cfg):
            print("Active IG-QS cash balance is UNKNOWN in the reconciled position snapshot.")
            print("The legacy cash ledger is historical and is not used for active CORE decisions.")
            if action:
                print("Deposit/withdraw through this legacy command is disabled for the active strategy.")
            return
        if action:
            if amount is None or amount <= 0:
                print("AMOUNT must be > 0.")
                return
            db.record_cash(conn, action, amount, note=note)
            print(f"{action.capitalize()}ed ${amount:,.2f}")
        bal = db.cash_balance(conn)
        print(f"Cash/gold reserve balance: ${bal:,.2f}")
        rows = db.cash_ledger_recent(conn, limit=10)
        for r in rows:
            sign = "+" if r["action"] == "deposit" else "-"
            print(f"  {r['executed_at'][:10]} {sign}${r['amount']:,.2f} {r['note'] or ''}")
    finally:
        conn.close()


def cmd_outcome(cfg: Config, alert_id: int, outcome: str) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        ok = db.set_alert_outcome(conn, alert_id, outcome)
    finally:
        conn.close()
    if not ok:
        print(f"⚠️ Alert #{alert_id} not found.")
        return
    print(f"Alert #{alert_id} -> {outcome}")


def cmd_cleanup_alerts(cfg: Config) -> None:
    """Idempotent maintenance: collapses historical duplicate PENDING alerts
    that predate the add_alert() upsert fix — see db.cleanup_duplicate_pending_alerts."""
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        resolved = db.cleanup_duplicate_pending_alerts(conn)
    finally:
        conn.close()
    print(f"Resolved {resolved} duplicate pending alert(s) — marked 'ignored', tagged as superseded.")
    if resolved == 0:
        print("Nothing to clean up — no duplicate pending groups found.")


def _print_routine_result(result: dict) -> None:
    if result.get("error"):
        print(f"⚠️ routine job failed: {result['error']}")
        return
    print(f"[{result['job_name']}] {len(result['candidates'])} candidate(s) cleared the bar, "
          f"{len(result['sent'])} sent, ai_used={result['ai_used']}")
    auto_apply = result.get("auto_apply") or {}
    if auto_apply.get("status") and auto_apply["status"] != "disabled":
        if auto_apply["status"] == "dry_run":
            print(f"  auto_apply: status=dry_run request_id={auto_apply.get('request_id')} "
                  f"would_send_count={auto_apply.get('would_send_count', 0)}")
            for item in auto_apply.get("would_send") or []:
                print(f"      would send: {item.get('mode', '?'):12s} {item.get('ticker', '?'):6s} "
                      f"${item.get('amount_usd', 0):,.2f}")
        else:
            print(f"  auto_apply: status={auto_apply['status']} request_id={auto_apply.get('request_id')} "
                  f"sent={auto_apply.get('signals_sent', 0)}")
        if auto_apply.get("error"):
            print(f"      error: {auto_apply['error']}")
    ai_status = result.get("ai_status") or {}
    if ai_status.get("provider"):
        print(f"  ai: provider={ai_status.get('provider')} status={ai_status.get('status')} "
              f"request_id={ai_status.get('request_id')}")
        if ai_status.get("prompt_path"):
            print(f"      prompt: {ai_status['prompt_path']}")
        if ai_status.get("response_path"):
            print(f"      response: {ai_status['response_path']}")
        for key in (
            "research_deferred_tickers", "research_unresolved_tickers",
            "catalyst_deferred_tickers", "timing_unresolved_tickers",
            "final_review_recovered_tickers", "final_review_unresolved_tickers",
        ):
            values = ai_status.get(key) or []
            if values:
                print(f"      {key}: {', '.join(map(str, values))}")
        for key in (
            "timing_status", "final_review_status", "final_review_initial_status",
            "research_stop_reason",
        ):
            if ai_status.get(key):
                print(f"      {key}: {ai_status[key]}")
    for c in result["candidates"]:
        print(f"  {c.mode:12s} {c.ticker:6s} ${c.amount_usd:,.0f}  score {c.score:.0f}  {c.horizon}")


def _signal_cli_connection(cfg: Config, *, send: bool):
    """Keep no-send rehearsals from creating production dedupe/watch state."""
    if send:
        return db.connect(cfg.db_path)
    source = db.connect(cfg.db_path)
    conn = db.connect(":memory:")
    try:
        source.backup(conn)
    except Exception:
        conn.close()
        raise
    finally:
        source.close()
    return conn


def cmd_signal_now(cfg: Config, send: bool) -> None:
    from services import routine
    from services.prices import PriceProvider

    conn = _signal_cli_connection(cfg, send=send)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = routine.signal_now(cfg, conn, provider, send=send)
        _print_routine_result(result)
    finally:
        conn.close()


def cmd_spec_scan(cfg: Config, send: bool) -> None:
    """Dedicated once-daily speculative-only scan (see routine.py::
    speculative_daily_scan) — meant to be triggered by a Claude App scheduled
    task, but safe/useful to run by hand any time. Never generates or sends
    core/opportunity signals (scoped_modes={"speculative"} at the routine
    level, not just a display filter)."""
    from services import routine
    from services.prices import PriceProvider

    conn = _signal_cli_connection(cfg, send=send)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = routine.speculative_daily_scan(cfg, conn, provider, send=send)
        _print_routine_result(result)
    finally:
        conn.close()


def cmd_mexc_spec_premarket(cfg: Config, send: bool, *, dry_run: bool = False) -> None:
    """Full-MEXC-universe premarket speculative research — see
    prompts/mexc_spec_premarket_master.md and services/mexc_spec_routine.py.
    Meant to be triggered by the scheduler (08:05 ET), but safe/useful to
    run by hand any time."""
    _run_mexc_spec_cli(cfg, send, kind="premarket", dry_run=dry_run)


def cmd_mexc_spec_opening(cfg: Config, send: bool, *, dry_run: bool = False) -> None:
    """Full-MEXC-universe opening-session speculative research — see
    prompts/mexc_spec_opening_master.md and services/mexc_spec_routine.py.
    Meant to be triggered by the scheduler (10:05 ET), but safe/useful to
    run by hand any time."""
    _run_mexc_spec_cli(cfg, send, kind="opening", dry_run=dry_run)


def _run_mexc_spec_cli(cfg: Config, send: bool, *, kind: str,
                       dry_run: bool = False) -> None:
    from services import mexc_spec_routine
    from services.prices import PriceProvider

    if dry_run or not send:
        source = db.connect(cfg.db_path)
        conn = db.connect(":memory:")
        try:
            source.backup(conn)
        finally:
            source.close()
        send = False
        dry_run = True
    else:
        conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        runner = (mexc_spec_routine.run_premarket if kind == "premarket"
                 else mexc_spec_routine.run_opening)
        result = runner(cfg, conn, provider, send=send)
        print(f"mexc-spec-{kind}: ok={result['ok']} error={result['error']} dry_run={dry_run}")
        print(f"  MEXC universe scanned: {result['tickers_scanned']}")
        print(f"  candidates built: {result['candidates_built']}  agent calls: {result['agent_calls']}")
        print(f"  deep construction deferred: {len(result.get('construction_deferred') or [])}")
        print(f"  intraday: {result.get('intraday_snapshots', 0)} snapshots via "
              f"{result.get('intraday_provider') or 'UNAVAILABLE'}")
        print(f"  news: {result.get('news_items', 0)} items / {result.get('news_reviews', 0)} reviews")
        print(f"  web: {result.get('web_research_calls', 0)} searches / "
              f"{result.get('web_pages_reviewed', 0)} pages / "
              f"{result.get('web_evidence_added', 0)} evidence")
        print(f"  stage durations ms: {result.get('stage_durations_ms', {})}")
        print(f"  ready (MEXC SPEC ENTRY READY): {len(result['ready'])} {result['ready']}")
        print(f"  watched (AUTO MEXC SPEC WATCH): {len(result['watched'])} {result['watched']}")
        print(f"  warm watches (research pending): {len(result.get('warm_watched') or [])} "
              f"{result.get('warm_watched') or []}")
        print(f"  qualified queue: {len(result['queued'])} {result['queued']}")
        print(f"  data blocked: {len(result['data_blocked'])}")
        print(f"  rejected: {len(result['rejected'])}")
        news_gate = result.get("news_gate") or {}
        print(f"  news gate: status={news_gate.get('status', 'UNAVAILABLE')} "
              f"complete={news_gate.get('complete', False)} "
              f"unresolved={len(news_gate.get('unresolved_tickers') or [])}")
        print(f"  agent pipeline: {result.get('agent_pipeline_status')}  "
              f"agent_deadline_exceeded={result.get('agent_deadline_exceeded', False)}  "
              f"runtime_deadline_exceeded={result.get('runtime_deadline_exceeded', False)}")
        if result.get("skipped_stages"):
            print(f"  skipped stages: {result['skipped_stages']}")
        reason_counts = mexc_spec_routine._audit_payload(result).get(
            "rejection_reason_counts", {}
        )
        print(f"  rejection reasons: {dict(list(reason_counts.items())[:12])}")
    finally:
        conn.close()


def cmd_spec_swing_scan(cfg: Config, *, send: bool, dry_run: bool = False,
                        deterministic_only: bool = False) -> None:
    from services import speculative_swing
    from services.prices import PriceProvider

    if deterministic_only and not dry_run:
        raise ValueError("--deterministic-only requires --dry-run")
    if dry_run:
        source = db.connect(cfg.db_path)
        conn = db.connect(":memory:")
        try:
            source.backup(conn)
        finally:
            source.close()
        send = False
    else:
        conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = speculative_swing.run_scan(
            cfg, conn, provider, send=send, persist=not dry_run,
            use_agents=not deterministic_only,
        )
        _print_spec_swing_result(result, dry_run=dry_run)
    finally:
        conn.close()


def cmd_manual_spec_scan(cfg: Config, *, arm_watches: bool, send: bool) -> None:
    """Run the autonomous MEXC Momentum + Swing research chain on demand.

    This is retained as a compatibility command. It deliberately invokes the
    configured runtime agents and shared web gateway, so it is a
    production-pipeline replay, not a chat-assisted manual analysis.
    It writes only WARM/Armed Watch state when ``--arm-watches`` is supplied;
    it never creates a transaction or exchange order.
    """
    from services import mexc_spec_routine, speculative_swing
    from services.prices import PriceProvider

    if arm_watches:
        conn = db.connect(cfg.db_path)
    else:
        source = db.connect(cfg.db_path)
        conn = db.connect(":memory:")
        try:
            source.backup(conn)
        finally:
            source.close()
        send = False
    try:
        print(
            "manual-spec-scan: autonomous production replay; configured "
            "runtime agents may call OpenRouter. For chat-led research use "
            "manual-momentum-research or manual-swing-research."
        )
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        momentum = mexc_spec_routine.run_opening(cfg, conn, provider, send=send)
        swing = speculative_swing.run_scan(
            cfg, conn, provider, send=send, persist=arm_watches,
            job_name="manual_spec_full_scan", origin="MANUAL_SPEC_SCAN",
        )
        print(f"manual-spec-scan: arm_watches={arm_watches} automatic_trades=0")
        print(
            f"  momentum: candidates={momentum.get('candidates_built', 0)} "
            f"warm={len(momentum.get('warm_watched') or [])} "
            f"reviewed_watch={len(momentum.get('watched') or [])} "
            f"entry_ready={len(momentum.get('ready') or [])}"
        )
        print(
            f"  swing: candidates={swing.get('candidates_built', 0)} "
            f"warm={len(swing.get('warm_watched') or [])} "
            f"reviewed_watch={len(swing.get('watched') or [])} "
            f"entry_ready={len(swing.get('triggered') or [])}"
        )
        print("  Manual confirmation remains required. No order was placed.")
    finally:
        conn.close()


def _chat_research_cfg(cfg: Config) -> Config:
    """Return an isolated config for a chat-led, fact-only preparation pass.

    A command-line process cannot invoke the tools of the current chat. It
    gathers fresh provider/MEXC data for the chat, but explicitly disables
    every runtime LLM route. The copied strategy guarantees this toggle never
    mutates the scheduler's live configuration.
    """
    chat_cfg = copy.copy(cfg)
    chat_cfg.strategy = copy.deepcopy(cfg.strategy)
    agent_cfg = chat_cfg.strategy.setdefault("agent_system", {})
    agent_cfg["enabled"] = False
    agent_cfg["active_agents"] = {
        name: False for name in (agent_cfg.get("active_agents") or {})
    }
    chat_cfg.openrouter_api_key = ""
    chat_cfg.llm_provider = ""
    return chat_cfg


def _memory_research_connection(cfg: Config):
    """Clone production state into SQLite memory for a non-mutating scan."""
    source = db.connect(cfg.db_path)
    conn = db.connect(":memory:")
    try:
        source.backup(conn)
    finally:
        source.close()
    return conn


def cmd_manual_momentum_research(cfg: Config) -> None:
    """Build a MEXC Momentum fact/level package for this chat, never OpenRouter."""
    from services import mexc_spec_routine
    from services.prices import PriceProvider

    conn = _memory_research_connection(cfg)
    try:
        db.init_db(conn)
        chat_cfg = _chat_research_cfg(cfg)
        provider = PriceProvider(chat_cfg.alpha_vantage_key, chat_cfg.cache_ttl_hours,
                                 cfg=chat_cfg)
        result = mexc_spec_routine.run_opening(chat_cfg, conn, provider, send=False)
        # Automatic scans intentionally retain incomplete observations as
        # internal research-pending records rather than creating noisy live
        # WARM watches.  A chat-led manual pass needs that same factual
        # shortlist so the chat can perform the missing news/event review.
        shortlist = result.get("research_pending") or result.get("warm_watched") or []
        warm = sorted(
            shortlist,
            key=lambda item: float(item.get("score") or 0.0), reverse=True,
        )
        print("manual-momentum-research: CHAT_PREP")
        print("  OpenRouter/runtime-agent calls: 0 (forced)")
        print("  writes/Telegram/orders: 0 / 0 / 0")
        print(
            f"  MEXC universe={result.get('tickers_scanned', 0)} "
            f"technical candidates={result.get('candidates_built', 0)} "
            f"chat review shortlist={len(warm)}"
        )
        gate = result.get("news_gate") or {}
        print(
            f"  raw news items={result.get('news_items', 0)} "
            f"classification={gate.get('classification_status', 'NOT_RUN')} "
            "(the chat performs editorial/event review)"
        )
        for item in warm[:25]:
            print(
                f"  {item.get('ticker')}: {str(item.get('direction') or 'long').upper()} "
                f"{item.get('setup') or item.get('setup_type') or 'SETUP'} "
                f"score={float(item.get('score') or 0.0):.1f} "
                f"entry={item.get('entry')} stop={item.get('stop')}"
            )
        if len(warm) > 25:
            print(f"  ... {len(warm) - 25} further technical observations")
        print("  Next: provide this package to the chat for news, narrative, and entry review.")
    finally:
        conn.close()


def cmd_manual_swing_research(cfg: Config) -> None:
    """Build a MEXC Swing fact/structure package for this chat, never OpenRouter."""
    from services import speculative_swing
    from services.prices import PriceProvider

    conn = _memory_research_connection(cfg)
    try:
        db.init_db(conn)
        chat_cfg = _chat_research_cfg(cfg)
        provider = PriceProvider(chat_cfg.alpha_vantage_key, chat_cfg.cache_ttl_hours,
                                 cfg=chat_cfg)
        result = speculative_swing.run_scan(
            chat_cfg, conn, provider, send=False, persist=False, use_agents=False,
            job_name="manual_swing_chat_prep", origin="CHAT_SWING_RESEARCH",
        )
        print("manual-swing-research: CHAT_PREP")
        print("  OpenRouter/runtime-agent calls: 0 (forced)")
        print("  writes/Telegram/orders: 0 / 0 / 0")
        _print_spec_swing_result(result, dry_run=True)
        print("  Next: provide the structures and source context to the chat for catalyst/event review.")
    finally:
        conn.close()


def cmd_spec_swing_consult(cfg: Config, ticker: str, *, arm: bool,
                           send: bool, chat_prep: bool = False) -> None:
    from services import speculative_swing
    from services.prices import PriceProvider

    if arm and chat_prep:
        raise ValueError("--arm cannot be combined with --chat-prep")
    conn = _memory_research_connection(cfg) if chat_prep else db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        effective_cfg = _chat_research_cfg(cfg) if chat_prep else cfg
        provider = PriceProvider(effective_cfg.alpha_vantage_key,
                                 effective_cfg.cache_ttl_hours, cfg=effective_cfg)
        result = speculative_swing.run_scan(
            effective_cfg, conn, provider, send=bool(send and arm and not chat_prep),
            job_name="manual_spec_swing", requested_underlyings=[ticker],
            origin="CHAT_SWING_RESEARCH" if chat_prep else "MANUAL_SWING",
            persist=bool(arm and not chat_prep), use_agents=not chat_prep,
        )
        if chat_prep:
            print("spec-swing-consult: CHAT_PREP | OpenRouter/writes/Telegram/orders: 0 / 0 / 0 / 0")
        _print_spec_swing_result(result, dry_run=not arm)
    finally:
        conn.close()


def cmd_spec_swing_monitor(cfg: Config, *, send: bool) -> None:
    from services import speculative_swing

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = speculative_swing.run_monitor(cfg, conn, send=send)
        print(
            f"spec-swing-monitor: status={result['status']} checked={result['checked']} "
            f"triggered={len(result['triggered'])} waiting={len(result['waiting'])} "
            f"blocked={len(result['blocked'])} "
            f"quarantined={len(result.get('quarantined') or [])} sent={result['sent']}"
        )
        print(f"  automatic trades: {result['automatic_trades']}")
    finally:
        conn.close()


def _print_spec_swing_result(result: dict[str, Any], *, dry_run: bool) -> None:
    print(f"spec-swing: ok={result['ok']} error={result['error']} dry_run={dry_run}")
    print(
        f"  MEXC universe scanned: {result['tickers_scanned']} / "
        f"active={result.get('contracts_active', 0)} "
        f"identity_blocked={result.get('identity_blocked', 0)}"
    )
    print(f"  swing candidates: {result['candidates_built']}")
    if result.get("daily_structure_deadline_exceeded"):
        print(
            "  daily structure: bounded stage deadline reached; "
            f"deferred={result.get('daily_structure_deferred', 0)}"
        )
    print(f"  agent calls: {result['agent_calls']}  web calls: {result['web_research_calls']}")
    print(f"  agent deadline exceeded: {result.get('agent_deadline_exceeded', False)}")
    if result.get("diagnostic_without_agents"):
        print("  diagnostic: deterministic only (cannot persist or activate)")
    print(
        f"  watched: {len(result['watched'])}  "
        f"warm: {len(result.get('warm_watched') or [])}  sent: {result['telegram_sends']}"
    )
    print(
        f"  outbound eligible: {result.get('outbound_eligible', 0)}  "
        f"deferred review: {len(result.get('deferred_review') or [])}  "
        f"correlation/quality suppressed: {len(result.get('outbound_suppressed') or [])}"
    )
    print(f"  narrative candidates: {result.get('narrative_candidates', 0)}")
    print(f"  event-backed candidates: {result.get('event_backed_candidates', 0)}")
    print(
        f"  types: catalyst={result.get('catalyst_swing_candidates', 0)} "
        f"technical={result.get('technical_swing_candidates', 0)}"
    )
    print(
        f"  context: pass={result.get('context_passed', 0)} "
        f"research_required={result.get('context_research_required', 0)} "
        f"blocked={result.get('context_blocked', 0)} "
        f"post_earnings_review={result.get('context_post_earnings_review', 0)} "
        f"analyst={result.get('analyst_context', {})}"
    )
    print(f"  rejected/data gaps: {len(result['rejected'])}")
    if result.get("candidates"):
        for item in result["candidates"]:
            print(
                f"  {item['ticker']} ({item['underlying']}): "
                f"{item.get('signal_type') or 'UNRESOLVED'} / {item['setup']} "
                f"score={item['score']:.1f} confidence={item.get('confidence')} "
                f"entry={item['entry']} stop={item['stop']} targets={item['targets']} "
                f"context={item.get('context_gate')} event_gate={item.get('event_gate')} "
                f"analyst={item.get('analyst_status')} "
                f"event={item.get('event_backed')} narrative={item.get('narrative_backed')} "
                f"agents={item['agent_status']} outbound={item.get('outbound')}"
            )
    print(f"  stage durations ms: {result.get('stage_durations_ms', {})}")
    print("  Manual confirmation: required | Automatic trades: 0")


def cmd_manual_spec_research(cfg: Config) -> None:
    """Data-only broad speculative shortlist for chat-led manual research."""
    from services import routine
    from services.prices import PriceProvider

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = routine.manual_speculative_research(cfg, conn, provider)
        _print_routine_result(result)
    finally:
        conn.close()


def cmd_signal_outcome(cfg: Config, signal_id: int, outcome: str,
                       note: str | None = None, reason_code: str | None = None) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        ok = db.set_trade_signal_outcome(conn, signal_id, outcome, note, reason_code)
    finally:
        conn.close()
    if not ok:
        raise SystemExit(f"Trade signal #{signal_id} not found.")
    print(f"Trade signal #{signal_id} -> {outcome}")
    if outcome == "ignored" and reason_code is None:
        print(f"Tip: add --reason next time (one of: {', '.join(sorted(db.SKIP_REASON_CODES))}) "
             "to help spot repeating patterns.")


def cmd_feedback_stats(cfg: Config) -> None:
    """Human Feedback Loop (v3.0): most common reasons a delivered signal
    was skipped."""
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = db.common_skip_reasons(conn)
    finally:
        conn.close()
    if not rows:
        print("No skip reasons recorded yet (/signal_outcome ID ignored --reason CODE).")
        return
    for r in rows:
        print(f"  {r['reason_code']:20s} {r['count']}x")


def cmd_signal_calibration(cfg: Config) -> None:
    from services import signal_feedback
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        review = signal_feedback.build_threshold_review(cfg, conn, persist=True)
    finally:
        conn.close()
    print(signal_feedback.render_threshold_review(review))


def cmd_routine(cfg: Config, job: str, send: bool) -> None:
    from services import routine
    from services.prices import PriceProvider

    conn = _signal_cli_connection(cfg, send=send)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        fn = {
            "pre-market": routine.pre_market,
            "mid-session": routine.mid_session,
            "post-close": routine.post_close,
        }[job]
        result = fn(cfg, conn, provider, send=send)
        _print_routine_result(result)
    finally:
        conn.close()


def cmd_llm_request(cfg: Config, which: str) -> None:
    """`which`: "latest" or "list"."""
    from services import llm_file_handoff

    if which == "list":
        conn = db.connect(cfg.db_path)
        try:
            db.init_db(conn)
            reqs = llm_file_handoff.list_requests(cfg, conn=conn)
        finally:
            conn.close()
        if not reqs:
            print("No requests yet.")
            return
        for r in reqs:
            print(f"  {r['request_id']:32s} job={r['job_name']:12s} "
                  f"candidates={r['candidates']}  response={'yes' if r['has_response'] else 'no'}  "
                  f"processed={'yes' if r['processed'] else 'no'}  "
                  f"applied={'yes' if r['applied'] else 'no'}  "
                  f"{r['created_at']}")
        return

    req = llm_file_handoff.load_request(cfg, None)
    if req is None:
        print("No requests yet.")
        return
    print(f"request_id: {req['request_id']}")
    print(f"job_name:   {req['job_name']}")
    print(f"created_at: {req['created_at']}")
    print(f"prompt:     {llm_file_handoff.prompt_path(cfg, req['request_id'])}")
    print(f"response:   {'exists' if llm_file_handoff.response_exists(cfg, req['request_id']) else 'not yet'}")
    cands = req.get("snapshot", {}).get("candidates", [])
    print(f"candidates ({len(cands)}):")
    for c in cands:
        print(f"  {c.get('mode', '?'):12s} {c.get('ticker', '?'):6s} "
              f"${c.get('amount_usd', 0):,.2f}  score {c.get('score', 0)}")


def cmd_llm_apply(cfg: Config, request_id: str | None, send: bool) -> None:
    from services import routine
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = routine.apply_llm_response(cfg, conn, request_id, send=send)
    finally:
        conn.close()
    if result.get("error"):
        print(f"⚠️ {result['error']}")
        return
    print(f"[{result['job_name']}] applied {result['request_id']} — "
          f"{len(result['candidates'])} candidate(s) kept, {len(result['sent'])} sent")
    for note in result.get("notes", []):
        print(f"  · {note}")
    for c in result["candidates"]:
        print(f"  {c.mode:12s} {c.ticker:6s} ${c.amount_usd:,.2f}  score {c.score:.0f}")


def cmd_routine_status(cfg: Config) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = db.recent_routine_runs(conn, limit=10)
    finally:
        conn.close()
    if not rows:
        print("No routine runs yet.")
        return
    any_router_no_key = False
    any_pending_file_handoff = False
    any_auto_apply_issue = False
    for r in rows:
        ai_on = bool(r["ai_used"])
        print(f"  {r['job_name']:12s} [{r['status']:8s}] cand={r['candidates_count']} "
              f"sig={r['signals_generated_count']} sent={r['signals_sent_count']} "
              f"ai={ai_on}  {r['started_at']}")
        if r["ai_provider"]:
            print(f"    ai_provider={r['ai_provider']} ai_status={r['ai_status']} "
                  f"request_id={r['request_id']}")
            if r["prompt_path"]:
                print(f"    prompt_path={r['prompt_path']}")
            if r["response_path"]:
                print(f"    response_path={r['response_path']}")
            if r["ai_provider"] in {"router", "anthropic"} and not ai_on and not cfg.is_llm_ready():
                any_router_no_key = True
            if r["ai_provider"] == "file_handoff" and r["ai_status"] == "pending_response":
                any_pending_file_handoff = True
        if r["auto_apply_status"] and r["auto_apply_status"] != "disabled":
            aa_line = f"    auto_apply: status={r['auto_apply_status']}"
            if r["auto_applied_request_id"]:
                aa_line += f" request_id={r['auto_applied_request_id']}"
            if r["auto_apply_status"] == "applied":
                aa_line += f" sent={r['auto_apply_signals_sent']} at={r['llm_applied_at']}"
            elif r["auto_apply_status"] == "dry_run":
                aa_line += f" would_send_count={r['auto_apply_would_send_count'] or 0}"
            print(aa_line)
            if r["auto_apply_status"] == "dry_run" and r["auto_apply_would_send_json"]:
                try:
                    would_send = json.loads(r["auto_apply_would_send_json"])
                except Exception:
                    would_send = []
                for item in would_send:
                    print(f"      would send: {item.get('mode', '?'):12s} {item.get('ticker', '?'):6s} "
                          f"${item.get('amount_usd', 0):,.2f}")
            if r["auto_apply_error"]:
                print(f"    auto_apply_error: {r['auto_apply_error'][:160]}")
            if r["auto_apply_status"] in ("stale", "no_matching_request", "invalid_json",
                                          "schema_error", "error"):
                any_auto_apply_issue = True
        if r["error"]:
            print(f"    error: {r['error'][:160]}")
    if any_router_no_key:
        print("\nCentral LLM router is unavailable — runs fall back to rule-based ranking.")
    if any_pending_file_handoff:
        print("\nℹ️ file_handoff request(s) awaiting a response — no external agent has answered "
              "yet. Run again later, or `llm-apply latest` once a response file exists.")
    if any_auto_apply_issue:
        print("\nℹ️ some auto-apply attempts were skipped (stale/invalid/missing request) — "
              "see the auto_apply rows above; not necessarily an error, just nothing was applied.")


def cmd_event_monitor(cfg: Config, kind: str) -> None:
    from services import event_monitor, overnight_events
    from services.prices import PriceProvider
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        functions = {
            "hot-news": event_monitor.run_hot_news_watch,
            "news": event_monitor.run_news_watch,
            "market": event_monitor.run_market_watch,
            "sec": event_monitor.run_sec_watch,
            "official": event_monitor.run_official_watch,
            "overnight": overnight_events.run_watch,
            "opening": overnight_events.run_opening_watch,
            "premarket": overnight_events.run_premarket_report,
        }
        fn = functions[kind]
        if kind == "opening":
            result = fn(cfg, conn, provider, send=cfg.is_telegram_ready())
        elif kind in {"overnight", "premarket"}:
            result = fn(cfg, conn, send=cfg.is_telegram_ready())
        else:
            result = fn(cfg, conn, provider)
    finally:
        conn.close()
    print(f"event_{kind}: status={result.get('status')} "
          f"seen={result.get('events_seen', 0)} stored={result.get('events_stored', 0)}")
    for item in result.get("dispatched", []):
        print(f"  {item.get('ticker', '?'):6s} {item.get('status')}")


def cmd_event_status(cfg: Config) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        events = db.recent_market_events(conn, limit=10)
        triggers = db.recent_event_trigger_runs(conn, limit=10)
        try:
            from services import overnight_events
            queue = overnight_events.active_rows(cfg, conn)
        except Exception:
            queue = []
    finally:
        conn.close()
    stage = cfg.event_monitor_cfg.get("rollout_stage", "observe_only")
    print(f"Event monitor: enabled={bool(cfg.event_monitor_cfg.get('enabled'))} stage={stage}")
    print(f"Overnight/opening queue: {len(queue)} active event(s)")
    for row in queue[:8]:
        gap = f"{float(row['gap_pct']):+.1f}%" if row["gap_pct"] is not None else "gap=?"
        print(
            f"  {row['event_date']} {row['ticker']:6s} {row['status']:13s} "
            f"{gap:8s} action={row['action_state'] or 'pending'}"
        )
    print("Recent trigger decisions:")
    if not triggers:
        print("  (none)")
    for row in triggers:
        print(f"  {row['started_at']} {row['ticker']:6s} {row['status']:16s} "
              f"stage={row['rollout_stage']} signals={row['signals_count']} sent={row['sent_count']}")
    print("Recent events:")
    if not events:
        print("  (none)")
    for row in events:
        print(f"  {row['created_at']} {row['event_kind']:6s} {row['ticker']:6s} "
              f"{row['event_type']:24s} {row['gate_status']}")


def cmd_source_status(cfg: Config) -> None:
    from services import web_research_gateway
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        print("Data sources:")
        print("  daily prices: yfinance + stooq fallback"
              + (" + Alpha Vantage" if cfg.alpha_vantage_key else ""))
        print(f"  company/market news: Finnhub={'configured' if cfg.finnhub_api_key else 'not configured'} "
              "+ Yahoo Finance HTTP fallback")
        print("  analyst/estimate revisions: Finnhub plan-dependent"
              f" + FMP={'configured' if cfg.fmp_api_key else 'not configured'}"
              f" + Benzinga={'configured' if cfg.benzinga_api_key else 'optional/unconfigured'}"
              " + Yahoo free fallback")
        intraday_primary = str(cfg.intraday_data_cfg.get("primary_provider", "twelve_data"))
        if intraday_primary == "twelve_data":
            intraday_label = ("Twelve Data Free (configured; regular-session OHLCV)"
                              if cfg.twelve_data_api_key else
                              "Twelve Data (key missing) -> yfinance fallback")
        elif intraday_primary == "alpaca":
            intraday_label = ("Alpaca " + cfg.alpaca_feed if cfg.alpaca_api_key else
                              "Alpaca key missing -> yfinance fallback")
        else:
            intraday_label = "yfinance fallback (not realtime-grade)"
        print(f"  intraday: primary={intraday_label}")
        if cfg.twelve_data_api_key:
            from services import intraday_data
            twelve_credits = intraday_data.twelve_data_credit_status(cfg)
            if twelve_credits:
                print("  Twelve Data local credits: "
                      f"{twelve_credits['minute_used']}/{twelve_credits['minute_limit']} this minute, "
                      f"{twelve_credits['daily_used']}/{twelve_credits['daily_limit']} in the last 24h")
        tokenized = cfg.tokenized_commodities_cfg
        enabled_tokens = [ticker for ticker, item in (tokenized.get("assets", {}) or {}).items()
                          if isinstance(item, dict) and item.get("enabled")]
        print("  tokenized commodities: " + (", ".join(enabled_tokens) or "none")
              + " (XAUT public reference; venue-specific liquidity still dry-run)")
        print(f"  event calendar: enabled={bool(cfg.event_calendar_cfg.get('enabled', True))} "
              f"Alpaca_actions={'configured' if cfg.alpaca_api_key else 'fallback_only'} "
              f"Finnhub_earnings={'configured' if cfg.finnhub_api_key else 'unavailable'}")
        print(f"  sector discovery: enabled={bool(cfg.sector_discovery_cfg.get('enabled', True))}")
        print(f"  SEC Company Facts: enabled={bool(cfg.sec_companyfacts_cfg.get('enabled', True))}")
        print("  public narrative: enabled (news/source velocity); Reddit disabled")
        sec_placeholder = cfg.sec_contact_email.endswith("@example.com")
        print(f"  SEC EDGAR: enabled, contact={'placeholder [WARNING: set SEC_CONTACT_EMAIL]' if sec_placeholder else 'configured'}")
        web_status = web_research_gateway.gateway(cfg, conn).health(live=False)
        print(f"  shared web search: {web_status['search']['status']} "
              f"({web_status['search']['provider']})")
        print(f"  shared web fetch: {web_status['fetch']['status']} "
              f"({web_status['fetch']['provider']})")
        print(f"  USAspending: enabled={bool(cfg.official_catalysts_cfg.get('federal_awards', {}).get('enabled', True))}")
        print(f"  ClinicalTrials: enabled={bool(cfg.official_catalysts_cfg.get('clinical_trials', {}).get('enabled', True))}")
        for table in ("news_items", "market_events", "smart_money_events",
                      "narrative_snapshots", "news_event_reviews",
                      "discovery_scout_candidates",
                      "corporate_calendar_events", "discovered_tickers",
                      "company_facts_snapshots", "opportunity_revision_state",
                      "business_change_snapshots", "business_change_state"):
            timestamp = {
                "narrative_snapshots": "observed_at",
                "discovered_tickers": "discovered_at",
                "opportunity_revision_state": "updated_at",
                "business_change_state": "updated_at",
            }.get(table, "created_at")
            row = conn.execute(
                f"SELECT COUNT(*) AS n, MAX({timestamp}) AS latest FROM {table}"
            ).fetchone()
            print(f"  {table}: count={row['n']} latest={row['latest'] or '-'}")
        health = db.source_health_rows(conn)
        if health:
            print("  source health:")
            stale_after = float(cfg.strategy.get("data_source_resilience", {}).get(
                "source_health_warning_minutes", 90
            ))
            for row in health:
                age_value = (float(row["age_minutes"])
                             if row["age_minutes"] is not None else None)
                age = f" age={age_value:.1f}m" if age_value is not None else ""
                error = f" error={row['error'][:90]}" if row['error'] else ""
                display_status = str(row["status"])
                if display_status == "ok" and age_value is not None and age_value > stale_after:
                    display_status = "stale"
                print(f"    {row['source']:28s} [{display_status}] checked={row['checked_at']}"
                      f"{age}{error}")
        directions = conn.execute(
            "SELECT direction, COUNT(*) AS n FROM smart_money_events GROUP BY direction ORDER BY direction"
        ).fetchall()
        if directions:
            print("  smart-money directions: " + ", ".join(
                f"{row['direction']}={row['n']}" for row in directions
            ))
    finally:
        conn.close()


def cmd_data_refresh(cfg: Config, kind: str, tickers: list[str] | None = None) -> None:
    from datetime import datetime
    from services import (data_quality, event_calendar, intraday_data,
                          sec_companyfacts, sector_discovery)

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        if tickers:
            universe = list(dict.fromkeys(ticker.upper() for ticker in tickers))
        else:
            from services import core_ig_qs
            if core_ig_qs.enabled(cfg):
                universe = [str(row["ticker"]).upper() for row in
                            core_ig_qs.active_portfolio_holdings(cfg, conn)]
                universe += list(core_ig_qs.settings(cfg).get("targets") or {})
            else:
                universe = [str(row["ticker"]).upper() for row in
                            db.get_holdings(conn, include_zero=False)]
                for entry in cfg.watchlist.values():
                    if isinstance(entry, dict):
                        universe += [str(value).upper() for value in
                                     (entry.get("stocks") or []) + (entry.get("etfs") or [])]
            universe += [row["ticker"] for row in sector_discovery.load_recent(cfg, conn)]
            universe = list(dict.fromkeys(universe))
        results: dict[str, dict] = {}
        if kind in {"all", "discovery"}:
            results["discovery"] = sector_discovery.refresh(cfg, conn, force=True)
            universe += [row["ticker"] for row in sector_discovery.load_recent(cfg, conn)]
            universe = list(dict.fromkeys(universe))
        if kind in {"all", "calendar"}:
            results["calendar"] = event_calendar.refresh(
                cfg, conn, universe, force=True
            )
        if kind in {"all", "intraday"}:
            intraday_result = intraday_data.fetch_snapshots(
                cfg, universe, now=datetime.now().astimezone()
            )
            snapshots = intraday_result.get("snapshots", [])
            ages = [data_quality.age_minutes(item.get("as_of")) for item in snapshots]
            ages = [age for age in ages if age is not None]
            db.upsert_source_health(
                conn, source="intraday_market_data",
                status=intraday_result.get("status", "error"),
                data_as_of=max((item.get("as_of") for item in snapshots if item.get("as_of")),
                               default=None),
                age_minutes=max(ages) if ages else None,
                error=intraday_result.get("error"),
                metadata={"provider": intraday_result.get("provider"),
                          "snapshots": len(snapshots)},
            )
            results["intraday"] = {**intraday_result, "snapshots": len(snapshots)}
        if kind in {"all", "companyfacts"}:
            results["companyfacts"] = sec_companyfacts.refresh(cfg, conn, universe)
    finally:
        conn.close()
    print(json.dumps(results, ensure_ascii=False, indent=2, default=str))


def cmd_llm_budget(cfg: Config) -> None:
    from datetime import datetime, timedelta
    from services import agent_storage
    from services.llm_budget import BudgetManager
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        summary = BudgetManager(cfg, conn).summary()
        since = (datetime.now() - timedelta(hours=24)).isoformat(timespec="seconds")
        routing = agent_storage.llm_routing_metrics(conn, since_iso=since)
        provider_usage = [dict(row) for row in db.provider_usage_summary(conn, since)][:12]
        review_cfg = cfg.llm_router_cfg.get("independent_review", {})
        warnings = agent_storage.llm_routing_warnings(
            conn, since_iso=since,
            review_rate_warn_pct=float(review_cfg.get("warning_rate_pct", 5.0)),
            minimum_calls=int(review_cfg.get("minimum_calls_for_warning", 10)),
            distribution_shift_warn_pct=float(
                review_cfg.get("distribution_shift_warning_pct", 20.0)
            ),
        )
    finally:
        conn.close()
    print(f"OpenRouter agents: {'ready' if cfg.is_openrouter_ready() else 'off/no key'}")
    print(f"Rolling {summary['rolling_window_hours']:.0f}h: ${summary['daily_spent_usd']:.4f} spent + "
          f"${summary['daily_reserved_usd']:.4f} reserved / ${summary['daily_budget_usd']:.2f} "
          f"(remaining ${summary['daily_remaining_usd']:.4f})")
    print(f"Month: ${summary['monthly_spent_usd']:.4f} spent + "
          f"${summary['monthly_reserved_usd']:.4f} reserved / ${summary['monthly_budget_usd']:.2f} "
          f"(remaining ${summary['monthly_remaining_usd']:.4f})")
    print(f"Operating mode: {cfg.agent_operating_mode()}")
    print(f"Independent review: {'enabled' if cfg.independent_review_enabled() else 'disabled'}")
    print(f"Router production 24h: {routing['calls']} logical calls, "
          f"${routing['cost_usd']:.4f}, "
          f"review={routing['independent_review_rate_pct']:.2f}%")
    for row in routing["tiers"]:
        print(f"  {row['tier']}: {row['calls']} ({row['pct']:.1f}%), "
              f"${float(row['cost_usd']):.4f}")
    if provider_usage:
        print("External provider usage 24h:")
        for row in provider_usage:
            print(f"  {row['provider']}/{row['operation']}: {row['calls']} calls, "
                  f"{row['items']} items, status={row['status']}, "
                  f"est. ${float(row['estimated_cost_usd'] or 0.0):.4f}")
    if routing["shadow_calls"]:
        print(f"Router shadow 24h: {routing['shadow_calls']} calls, "
              f"${routing['shadow_cost_usd']:.4f}")
        for row in routing["shadow_tiers"]:
            print(f"  {row['tier']}: {row['calls']} ({row['pct']:.1f}%), "
                  f"valid={row['valid_calls']}, ${float(row['cost_usd']):.4f}")
    for warning in warnings:
        print(f"WARNING: {warning}")


def cmd_agent_costs(cfg: Config, days: int) -> None:
    from services import agent_storage
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = agent_storage.cost_breakdown(conn, days=days)
    finally:
        conn.close()
    if not rows:
        print(f"No LLM usage in the last {days} day(s).")
        return
    print(f"Agent costs, last {days} day(s):")
    for row in rows:
        tokens = int(row['prompt_tokens'] or 0) + int(row['completion_tokens'] or 0)
        print(f"  {row['agent_name']:32s} {row['model']:34s} calls={row['calls']:3d} "
              f"tokens={tokens:7d} cost=${float(row['cost_usd'] or 0):.5f}")


def cmd_agent_status(cfg: Config) -> None:
    from services import agent_storage
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = agent_storage.recent_agent_runs(conn, limit=15)
    finally:
        conn.close()
    if not rows:
        print("No agent runs yet.")
        return
    for row in rows:
        print(f"  {row['agent_name']:32s} [{row['status']:16s}] "
              f"{(row['ticker'] or '-'):6s} {(row['mode'] or '-'):12s} "
              f"schema={bool(row['schema_valid'])} fallback={bool(row['fallback_used'])} "
              f"cost=${float(row['cost_usd'] or 0):.5f} {row['created_at']}")
        if row['error']:
            print(f"      error: {row['error'][:160]}")


def cmd_agent_health(cfg: Config) -> None:
    """Run one bounded, evidence-only LLM agent probe without creating a signal.

    This intentionally exercises the normal module entrypoint used by the
    scheduler. It is useful on Windows where a direct stdin experiment cannot
    spawn the hard-timeout worker process used by bounded agent calls.
    """
    from services import agents, news

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        items, source = news.collect_finnhub(
            ["MU"], cfg.finnhub_api_key,
            cfg.news_cfg.get("providers", {}).get("finnhub", {}),
        )
        if not items:
            print(json.dumps({
                "status": "NO_FRESH_PROBE_HEADLINE",
                "source": {key: source.get(key) for key in ("status", "calls", "error")},
                "automatic_trades": 0,
            }, ensure_ascii=False, indent=2))
            return
        item = items[0].as_dict()
        result = agents.classify_news(
            cfg, conn, run_id=None, job_name="agent_health_probe",
            news_items=[item], process_all=True, bounded=True,
            request_timeout_seconds=float(cfg.speculative_swing_cfg.get(
                "news_agent_request_timeout_seconds", 30
            )),
            deadline_seconds=35,
            max_timeout_failures=1,
        )
        print(json.dumps({
            "status": result.get("status"), "calls": result.get("calls"),
            "complete": result.get("complete"),
            "reviews": len(result.get("reviews") or []),
            "timeout_failures": result.get("timeout_failures"),
            "elapsed_ms": result.get("elapsed_ms"), "cost_usd": result.get("cost_usd"),
            "source": item.get("source"), "ticker": item.get("ticker"),
            "automatic_trades": 0,
        }, ensure_ascii=False, indent=2))
    finally:
        conn.close()


def cmd_scout_status(cfg: Config) -> None:
    from services import agent_storage
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = agent_storage.recent_discovery_scout_candidates(
            conn, limit=30, active_only=False
        )
    finally:
        conn.close()
    print(
        "Discovery Scout: "
        f"enabled={bool(cfg.agent_system_cfg.get('active_agents', {}).get('discovery_scout'))}"
    )
    if not rows:
        print("  no scout candidates yet")
        return
    for row in rows:
        print(
            f"  {row['last_seen_at']} {row['ticker']:18s} "
            f"{row['status']:16s} {row['recommended_mode']:16s} "
            f"priority={float(row['priority_score'] or 0):5.1f} "
            f"verified={bool(row['verified_catalyst'])}"
        )


def cmd_spec_monitor(cfg: Config, send: bool = False) -> None:
    from services import agents
    from services.prices import PriceProvider
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = agents.run_speculative_monitor(cfg, conn, provider, send=send)
    finally:
        conn.close()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cmd_spec_risk(cfg: Config, send: bool = False) -> None:
    from services import speculative_risk
    from services.prices import PriceProvider
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = speculative_risk.run_monitor(cfg, conn, provider, send=send)
    finally:
        conn.close()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cmd_agent_calibrate(cfg: Config) -> None:
    from services import agents
    if not agents.active(cfg, "calibration_agent"):
        print("calibration_agent is disabled in agent_system.active_agents; no LLM call made.")
        return
    from services.agents.calibration_agent import run
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = run(cfg, conn)
    finally:
        conn.close()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cmd_attribution(cfg: Config, ticker: str, mode: str) -> None:
    """Decision Attribution Engine (v3.0): the per-pipeline-stage score/
    confidence trail for one signal — why it ended up at its final score,
    stage by stage, instead of having to re-derive that from agent_runs'
    free-form output_json."""
    from services import agent_storage
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = agent_storage.attribution_trail(conn, ticker, mode)
    finally:
        conn.close()
    if not rows:
        print(f"No decision attribution recorded yet for {ticker.upper()} [{mode}].")
        return
    print(f"Decision attribution trail — {ticker.upper()} [{mode}] "
         f"(run_id={rows[0]['run_id']}):")
    for row in rows:
        score = (f"{row['score_before']:.0f}->{row['score_after']:.0f}"
                 if row['score_before'] is not None and row['score_after'] is not None
                 else "-")
        print(f"  {row['sequence_order']}. {row['agent_name']:30s} "
             f"score={score:12s} {row['decision_effect'] or ''}")
        if row["reason"]:
            print(f"      reason: {row['reason']}")


def cmd_signal_diagnose(cfg: Config, ticker: str) -> None:
    """Explain the latest deterministic data-integrity decision for a signal."""
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        row = conn.execute(
            """SELECT * FROM trade_signals
               WHERE UPPER(ticker)=UPPER(?)
               ORDER BY id DESC LIMIT 1""",
            (ticker,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        print(f"No trade signal recorded yet for {ticker.upper()}.")
        return
    try:
        trace = json.loads(row["source_payload_json"] or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        trace = {}
    integrity = trace.get("data_integrity") or {}
    gates = (integrity.get("audit") or {}).get("gate_decisions") or {}
    failed = [name for name, passed in gates.items() if passed is False]
    defaults = []
    audit = integrity.get("audit") or {}
    legacy = integrity.get("signal_status") is None
    data_trace = trace.get("data") or {}
    if legacy:
        defaults.append("legacy_pre_batch24: deterministic data-integrity audit unavailable")
        if (row["action"] == "armed_watch"
                and str(data_trace.get("freshness") or "").upper() != "FRESH"):
            failed.append("legacy_armed_watch_used_non_fresh_data")
    if audit.get("fallback_used"):
        defaults.append("live quote fallback used")
    construction = (trace.get("ai_review") or {}).get("trade_construction") or {}
    if "fallback" in str(construction.get("source") or "").lower():
        defaults.append(f"trade-construction fallback: {construction.get('source')}")
    result = {
        "signal_id": int(row["id"]),
        "ticker": row["ticker"],
        "created_at": row["created_at"],
        "action": row["action"],
        "status": row["status"],
        "why_signal_was_created": (
            "legacy signal: rule candidate cleared the old discovery/delivery path before "
            "the Batch 24 pre-construction gates existed"
            if legacy else
            "rule candidate cleared discovery score and was then evaluated by data-integrity gates"
        ),
        "why_watch_instead_of_reject": (
            construction.get("delivery_reason")
            if row["action"] in {"watch", "armed_watch"} else None
        ),
        "signal_status": integrity.get("signal_status"),
        "precision_allowed": integrity.get("precision_allowed"),
        "failed_gates": failed,
        "defaults_or_fallbacks": defaults,
        "data": data_trace,
        "volume_confirmation": integrity.get("volume_confirmation"),
        "reward_risk_by_tier": integrity.get("reward_risk_by_tier"),
        "chase_risk_inputs": integrity.get("chase_inputs"),
        "setup_regime": {
            "compatibility": integrity.get("setup_regime_compatibility"),
            "penalty": integrity.get("compatibility_penalty"),
            "reason": integrity.get("compatibility_reason"),
        },
        "execution_quality": integrity.get("execution_quality"),
        "raw_audit": audit,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cmd_replay(cfg: Config, ticker: str, mode: str | None) -> None:
    """Trade Replay Engine (v3.0): the fixed-offset (1h/24h/7d) price
    checkpoint trail for the most recent delivered signal on this ticker."""
    from services import trade_replay
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        row = db.latest_trade_signal_for_ticker(conn, ticker, mode)
        if row is None:
            print(f"No trade signal recorded yet for {ticker.upper()}.")
            return
        if not row["sent_to_telegram"]:
            print(f"Latest {ticker.upper()} signal (#{row['id']}) was never delivered "
                 f"— nothing to replay.")
            return
        print(trade_replay.render_summary(row["id"], ticker, conn))
    finally:
        conn.close()


def cmd_signal_quality_audit(cfg: Config, days: int, *, persist: bool) -> None:
    """Read historical price paths for recent direct signals; never trades."""
    from services import signal_quality_audit
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        report = signal_quality_audit.run(conn, days=days, persist=persist)
        print(signal_quality_audit.render(report))
    finally:
        conn.close()


def cmd_quality_status(cfg: Config) -> None:
    from services import quality_health
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        print(json.dumps(quality_health.snapshot(cfg, conn), ensure_ascii=False,
                         indent=2, default=str))
    finally:
        conn.close()


def cmd_quality_rationalize(cfg: Config, *, apply_changes: bool,
                            expected_hash: str | None = None,
                            health_only: bool = False) -> None:
    from services import quality_rationalization
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        if health_only and apply_changes:
            raise ValueError("--health and --apply are mutually exclusive")
        if health_only:
            from services import quality_queue
            print(json.dumps(quality_queue.health(cfg, conn), ensure_ascii=False,
                             indent=2, default=str))
            return
        result = (quality_rationalization.apply(conn, expected_source_hash=expected_hash)
                  if apply_changes else quality_rationalization.census(conn))
        result.pop("cases", None)
        result["mode"] = "APPLIED" if apply_changes else "DRY_RUN"
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_quality_reopen(cfg: Config, case_id: str, reason: str) -> None:
    from services import quality_rationalization
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        quality_rationalization.reopen(conn, case_id, reason)
        print(json.dumps({"case_id": case_id, "disposition": "MUST_REVIEW",
                          "reason": reason}, ensure_ascii=False))
    finally:
        conn.close()


def cmd_quality_collect(cfg: Config, days: int, *, historical_audit: bool) -> None:
    from services import quality_outcomes, quality_reporting
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = quality_outcomes.collect(
            cfg, conn, days=max(days, 1),
            run_historical_audit=historical_audit,
        )
        result["integrity_notifications"] = quality_reporting.send_integrity_alerts(
            cfg, conn, send=False,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_quality_report(cfg: Config, mode: str, *, force: bool, send: bool) -> None:
    from services import quality_reporting
    modes = [mode.upper()] if mode != "all" else [
        "OPPORTUNITY", "MOMENTUM", "SWING", "CORE", "EMERGING",
    ]
    max_calls = int((cfg.quality_oversight_cfg.get("budget", {}) or {}).get(
        "max_calls_per_run", 2
    ))
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        results = []
        calls = 0
        for selected in modes:
            if calls >= max_calls:
                results.append({"mode": selected, "status": "deferred_by_run_call_limit"})
                continue
            result = quality_reporting.run_mode_report(
                cfg, conn, selected, force=force, send=send,
            )
            calls += int(result.get("calls") or 0)
            results.append(result)
        print(json.dumps({"results": results, "calls": calls,
                          "automatic_trades": 0}, ensure_ascii=False,
                         indent=2, default=str))
    finally:
        conn.close()


def cmd_quality_coordinate(cfg: Config, *, force: bool, send: bool) -> None:
    from services import quality_reporting
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = quality_reporting.run_coordinator(
            cfg, conn, force=force, send=send,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_quality_send_unsent(cfg: Config, *, send: bool, limit: int) -> None:
    from services import quality_reporting
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = quality_reporting.send_unsent_notifications(
            cfg, conn, send=send, limit=limit,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_improvement_proposals(cfg: Config, status: str | None) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = db.improvement_proposals(conn, status=status, limit=200)
        compact = [{
            "proposal_id": row["proposal_id"], "created_at": row["created_at"],
            "mode": row["mode"], "type": row["proposal_type"],
            "severity": row["severity"], "status": row["status"],
            "confidence": row["confidence"], "sample_size": row["sample_size"],
            "title": row["title"], "do_not_auto_apply": bool(row["do_not_auto_apply"]),
        } for row in rows]
        print(json.dumps(compact, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_improvement_proposal(cfg: Config, proposal_id: str) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        row = db.improvement_proposal(conn, proposal_id)
        if not row:
            print(f"Improvement proposal not found: {proposal_id}")
            return
        item = dict(row)
        for key in (
            "explicit_non_goals", "evidence_ids", "source_case_ids",
            "source_report_ids", "suspected_modules", "required_tests", "replay_cases",
        ):
            item[key] = json.loads(item.pop(f"{key}_json") or "[]")
        print(json.dumps(item, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_improvement_proposal_status(cfg: Config, proposal_id: str, status: str) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        changed = db.set_improvement_proposal_status(conn, proposal_id, status)
        print(json.dumps({"proposal_id": proposal_id, "status": status.upper(),
                          "updated": changed, "automatic_trades": 0}, indent=2))
    finally:
        conn.close()


def cmd_quality_case(cfg: Config, case_id: str) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        row = conn.execute(
            "SELECT * FROM quality_evaluation_cases WHERE case_id=?", (case_id,),
        ).fetchone()
        if not row:
            print(f"Quality case not found: {case_id}")
            return
        item = dict(row)
        disposition = conn.execute(
            "SELECT * FROM quality_case_dispositions WHERE case_id=?", (case_id,),
        ).fetchone()
        item["rationalization"] = dict(disposition) if disposition else None
        item["rationalization_history"] = [dict(event) for event in conn.execute(
            "SELECT * FROM quality_case_disposition_events WHERE case_id=? ORDER BY id",
            (case_id,),
        )]
        for key in ("metrics", "evidence", "agent_trace"):
            raw = item.pop(f"{key}_json") or "{}"
            try:
                item[key] = json.loads(raw)
            except (TypeError, ValueError):
                item[key] = {"_malformed_raw": raw}
        print(json.dumps(item, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_momentum_reversal_backtest(cfg: Config, days: int,
                                   tickers: list[str] | None = None) -> None:
    """Read-only point-in-time replay of production Momentum mechanics."""
    from services import momentum_reversal_backtest
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        report = momentum_reversal_backtest.run(
            cfg, conn, days=days, tickers=tickers or None,
        )
        print(momentum_reversal_backtest.render(report))
    finally:
        conn.close()


def cmd_regime_stats(cfg: Config) -> None:
    """Regime Memory (v3.0): win rate grouped by the market regime active
    when each speculative signal was created."""
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = db.win_rate_by_regime(conn)
    finally:
        conn.close()
    if not rows:
        print("No graded (result_win/result_loss) signals with a market_regime tag yet.")
        return
    for r in rows:
        print(f"  {r['regime']:14s} {r['wins']}W/{r['losses']}L "
             f"({r['win_rate_pct']:.0f}% win rate, n={r['total']})")


def cmd_setup_stats(cfg: Config) -> None:
    """Setup Classification Memory (v3.0): win rate grouped by setup_type."""
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = db.win_rate_by_setup_type(conn)
    finally:
        conn.close()
    if not rows:
        print("No graded (result_win/result_loss) signals with a setup_type tag yet.")
        return
    for r in rows:
        print(f"  {r['setup_type']:24s} {r['wins']}W/{r['losses']}L "
             f"({r['win_rate_pct']:.0f}% win rate, n={r['total']})")


def cmd_technical_stats(cfg: Config) -> None:
    """Batch 17.9: win rate + avg R-multiple/MFE/MAE grouped by
    technical_score_total bucket — does Module 16's Technical Score
    actually predict better outcomes?"""
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = db.technical_score_performance(conn)
    finally:
        conn.close()
    if not rows:
        print("No graded (result_win/result_loss) signals with a technical_score "
             "and a replay snapshot yet.")
        return
    for r in rows:
        r_txt = f"{r['avg_r_multiple']:+.2f}R" if r['avg_r_multiple'] is not None else "n/a"
        mfe_txt = f"{r['avg_mfe_pct']:+.1f}%" if r['avg_mfe_pct'] is not None else "n/a"
        mae_txt = f"{r['avg_mae_pct']:+.1f}%" if r['avg_mae_pct'] is not None else "n/a"
        print(f"  {r['bucket']:8s} {r['wins']}W/{r['losses']}L "
             f"({r['win_rate_pct']:.0f}% win rate, n={r['total']}) "
             f"avg {r_txt} | avg MFE {mfe_txt} | avg MAE {mae_txt}")


def cmd_analytics(cfg: Config) -> None:
    """Strategy Analytics Dashboard (v3.0): setup/regime win-rates, average
    agent impact, and common skip reasons in one view."""
    from services import analytics_dashboard
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        dashboard = analytics_dashboard.build_dashboard(conn)
    finally:
        conn.close()
    print(analytics_dashboard.render_dashboard(dashboard))


def cmd_post_mortem(cfg: Config, ticker: str) -> None:
    from services import agents
    if not agents.active(cfg, "speculative_post_mortem"):
        print("speculative_post_mortem is disabled in agent_system.active_agents; no LLM call made.")
        return
    from services.agents.speculative_post_mortem import run
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = run(cfg, conn, ticker)
    finally:
        conn.close()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cmd_agent_run(cfg: Config, agent_name: str, ticker: str | None = None) -> None:
    normalized = agent_name.replace("-", "_")
    quality_modes = {
        "opportunity_quality_auditor": "opportunity",
        "emerging_discovery_quality_auditor": "emerging",
        "momentum_quality_auditor": "momentum",
        "swing_quality_auditor": "swing",
        "core_quality_auditor": "core",
    }
    if normalized in quality_modes:
        cmd_quality_report(cfg, quality_modes[normalized], force=True, send=False)
    elif normalized == "system_improvement_coordinator":
        cmd_quality_coordinate(cfg, force=True, send=False)
    elif normalized == "speculative_position_monitor":
        cmd_spec_monitor(cfg, send=False)
    elif normalized == "calibration_agent":
        cmd_agent_calibrate(cfg)
    elif normalized == "speculative_post_mortem":
        if not ticker:
            print("--ticker is required for speculative_post_mortem")
            return
        cmd_post_mortem(cfg, ticker)
    elif normalized == "core_thesis_monitor":
        from services import agents
        if not agents.active(cfg, normalized):
            print(f"{normalized} is disabled in agent_system.active_agents; no LLM call made.")
            return
        from services.agent_runner import AgentRunner
        from services.agents.core_thesis_monitor import run
        from services.prices import PriceProvider
        conn = db.connect(cfg.db_path)
        try:
            db.init_db(conn)
            result = run(cfg, conn, AgentRunner(cfg, conn, job_name="manual_core_thesis"),
                         PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg))
        finally:
            conn.close()
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    elif normalized == "core_portfolio_steward":
        from services import agents, core_portfolio_steward
        from services.prices import PriceProvider
        if not agents.active(cfg, normalized):
            print(f"{normalized} is disabled in agent_system.active_agents; no LLM call made.")
            return
        conn = db.connect(cfg.db_path)
        try:
            db.init_db(conn)
            provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
            # Deliberately never sends from a manual diagnostic command.
            result = core_portfolio_steward.run(cfg, conn, provider, send=False)
        finally:
            conn.close()
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        print("This agent requires a live rule-generated candidate and runs only in routines.")


def cmd_watchdog(cfg: Config) -> None:
    """One detect-and-heal pass over bot/schedule/telegram-listen — see
    services/watchdog.py. Meant to be invoked by the registered Task
    Scheduler task (scripts/register_watchdog_task.ps1), but safe to run by
    hand any time to check/heal on demand."""
    from services import watchdog

    results = watchdog.run_check()
    for service, info in results.items():
        if info["status"] == "already_running":
            print(f"  {service:16s} ok — already running (pid={info['pid']})")
        elif info["status"] == "restarted":
            print(f"  {service:16s} ⚠️ was not running — restarted (pid={info['pid']})")
        else:
            print(f"  {service:16s} ❌ error: {info.get('error')}")
    print(f"\nLog: {watchdog.LOG_DIR / 'watchdog.log'}")


def cmd_armed_watch_monitor(cfg: Config, *, send: bool = False) -> None:
    from services import armed_watch
    from services.prices import PriceProvider

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = armed_watch.run_monitor(cfg, conn, provider, send=send)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_armed_watches(cfg: Config) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = db.armed_watches(conn, status=None, limit=50)
        if not rows:
            print("No armed watches.")
            return
        for row in rows:
            display_status = str(row["status"])
            if display_status == "WATCHING" and str(row["mode"]).lower() == "speculative":
                try:
                    conditions = json.loads(row["conditions_json"] or "{}")
                except (TypeError, ValueError, json.JSONDecodeError):
                    conditions = {}
                version = int(
                    ((conditions.get("validation") or {}).get("data_integrity_version"))
                    or 0
                )
                if version < 24:
                    display_status = "SUSPENDED_LEGACY"
            else:
                try:
                    conditions = json.loads(row["conditions_json"] or "{}")
                except (TypeError, ValueError, json.JSONDecodeError):
                    conditions = {}
            validation = conditions.get("validation") or {}
            origin = (
                "MANUAL_SPEC"
                if validation.get("manual_directional_plan")
                or validation.get("spec_origin") == "MANUAL_SPEC"
                or conditions.get("origin") == "MANUAL_SPEC"
                else "AUTO_SPEC" if str(row["mode"]).lower() == "speculative"
                else str(row["mode"]).upper()
            )
            print(
                f"#{row['id']} {display_status:16s} {row['ticker']:8s} "
                f"{origin:12s} preferred={row['preferred_entry']} "
                f"confirmation={row['confirmation_entry']} expires={row['expires_at']}"
            )
    finally:
        conn.close()


def cmd_seed_crypto_armed_watches(cfg: Config) -> None:
    """Create or refresh the configured manual crypto Armed Watches."""
    from services import crypto_market

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = crypto_market.seed_armed_watches(cfg, conn)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        conn.close()


def cmd_seed_manual_equity_armed_watches(cfg: Config) -> None:
    """Create or refresh explicitly configured chat-researched equity watches."""
    from services import manual_equity_watches

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = manual_equity_watches.seed_armed_watches(cfg, conn)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        conn.close()


def cmd_portfolio_guardian(cfg: Config, *, send: bool = False) -> None:
    from services import portfolio_guardian
    from services.prices import PriceProvider

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = portfolio_guardian.run_daily(cfg, conn, provider, send=send)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_portfolio_health(cfg: Config) -> None:
    from services import portfolio_guardian

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        print(portfolio_guardian.render_health(conn, cfg))
    finally:
        conn.close()


def cmd_core_queue(cfg: Config) -> None:
    from services import core_portfolio_manager
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        print(core_portfolio_manager.render_queue(conn))
    finally:
        conn.close()


def cmd_core_detail(cfg: Config, ticker: str) -> None:
    from services import core_portfolio_manager
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        print(core_portfolio_manager.render_detail(conn, ticker))
    finally:
        conn.close()


def cmd_core_plan(cfg: Config) -> None:
    from services import core_ig_qs, core_portfolio_manager
    if core_ig_qs.enabled(cfg):
        print("Legacy CORE plan is deprecated for new buys. Use core-ig-qs --shadow.")
        return
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        print(core_portfolio_manager.render_plan(cfg, conn))
    finally:
        conn.close()


def cmd_core_ig_qs(cfg: Config, *, migrate_legacy: bool = False,
                   shadow: bool = False, research: bool = False,
                   deep_ticker: str | None = None,
                   agent_ticker: str | None = None,
                   budget_usd: float = 0,
                   observation_path: str | None = None) -> None:
    from services import core_ig_qs
    from services.prices import PriceProvider
    if budget_usd < 0:
        raise ValueError("--budget-usd cannot be negative")
    if (research or deep_ticker or agent_ticker or budget_usd) and not shadow:
        raise ValueError("research, deep research and budget require --shadow")
    if (deep_ticker or agent_ticker) and not research:
        raise ValueError("--ticker and --agent-research require --research")
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        targets = core_ig_qs.validate(cfg)
        result: dict[str, Any] = {
            "strategy_id": core_ig_qs.STRATEGY_ID,
            "state": core_ig_qs.settings(cfg)["state"],
            "legacy_model": core_ig_qs.settings(cfg)["legacy_model"],
            "targets": targets,
            "automatic_trades": 0,
        }
        if observation_path:
            observation = json.loads(Path(observation_path).read_text(encoding="utf-8"))
            source = str(observation["source"])
            result["broker_observation"] = core_ig_qs.record_observed_values(
                cfg, conn, observation["market_values_usd"],
                observed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                source=source,
            )
            reconciled = []
            reconciliation_results = []
            for item in observation.get("positions") or []:
                ticker = str(item["ticker"]).upper()
                reconciliation_results.append(core_ig_qs.reconcile_position(
                    cfg, conn, ticker, float(item["quantity"]),
                    float(item["average_cost_usd"]),
                    f"{source}; user-provided screenshot quantity and average cost",
                ))
                reconciled.append(ticker)
            if observation.get("positions") and not db.get_setting(
                    conn, "core_ig_qs_position_baseline_at"):
                core_ig_qs.mark_position_snapshot_baseline(conn)
            result["reconciled_position_quantities"] = reconciled
            result["position_reconciliations"] = reconciliation_results
            result["broker_observation"] = core_ig_qs.observed_summary(conn, targets)
        else:
            result["broker_observation"] = core_ig_qs.observed_summary(conn, targets)
        if migrate_legacy:
            result["migration"] = core_ig_qs.deprecate_legacy(cfg, conn)
        if shadow:
            provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
            result["shadow"] = core_ig_qs.run_shadow(
                cfg, conn, provider, research=research, refresh_sec=research,
                available_usd=budget_usd,
            )
            result["monthly_plan"] = core_ig_qs.monthly_deployment_plan(
                cfg, result["shadow"],
            )
            if deep_ticker:
                from services import core_ig_qs_research
                ticker = deep_ticker.upper()
                if ticker not in targets:
                    raise ValueError("--ticker must be an IG-QS instrument")
                record = result["shadow"]["research"]["records"][ticker]
                result["deep_research"] = core_ig_qs_research.deep_research(
                    cfg, conn, ticker, record,
                )
            if agent_ticker:
                from services import core_ig_qs_research
                ticker = agent_ticker.upper()
                if ticker not in targets:
                    raise ValueError("--agent-research must be an IG-QS instrument")
                record = result["shadow"]["research"]["records"][ticker]
                result["agent_research"] = core_ig_qs_research.agent_research(
                    cfg, conn, ticker, record,
                )
                quote = provider.get_quote(ticker, use_cache=True)
                result["agent_assessment"] = core_ig_qs_research.assess_for_accumulation(
                    cfg, conn, ticker, record, quote.as_dict(),
                )
                result["shadow"] = core_ig_qs.run_shadow(
                    cfg, conn, provider, research=True, refresh_sec=False,
                    available_usd=budget_usd,
                )
                result["monthly_plan"] = core_ig_qs.monthly_deployment_plan(
                    cfg, result["shadow"],
                )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_portfolio_alerts(cfg: Config) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = db.recent_portfolio_alerts(conn, limit=30)
        if not rows:
            print("No portfolio alerts.")
            return
        for row in rows:
            print(
                f"#{row['id']} [{row['severity']}] {row['category']} "
                f"{row['ticker'] or row['sector'] or ''} - {row['title']} "
                f"(sent={bool(row['sent_to_telegram'])})"
            )
    finally:
        conn.close()


def cmd_portfolio_review(cfg: Config) -> None:
    from services import portfolio_guardian
    from services.prices import PriceProvider

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = portfolio_guardian.build_manual_review_bundle(cfg, conn, provider)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()


def cmd_macro(cfg: Config, action: str | None) -> None:
    from services import risk_manager

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        if action in ("on", "off"):
            db.set_setting(conn, risk_manager.MACRO_KILL_SWITCH_SETTING_KEY,
                           "active" if action == "on" else "inactive")
            print(f"macro_kill_switch -> {'ACTIVE' if action == 'on' else 'inactive'} "
                  "(takes effect immediately on running bot/scheduler)")
            return
        active = risk_manager.macro_kill_switch_active(conn, cfg.strategy)
        print(f"macro_kill_switch: {'🛑 ACTIVE' if active else 'inactive'}")
        rows = db.macro_signals_since(conn, "2000-01-01T00:00:00", candidates_only=True)
        print(f"\n{len(rows)} kill-switch candidate headline(s) on record:")
        for r in rows[:10]:
            print(f"  [{r['severity']:.1f}] [{r['channel']}] {r['headline'][:90]}")
    finally:
        conn.close()


def cmd_global_risk(cfg: Config, *, full: bool = False,
                    send: bool = False) -> None:
    from services import global_market_risk

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        result = global_market_risk.run(
            cfg, conn, report_type="morning" if full else "manual",
            send=send and cfg.is_telegram_ready(),
        )
        print(result["text"])
        snapshot = result["snapshot"]
        print(
            "\nDiagnostics: "
            f"snapshot_id={snapshot.get('snapshot_id')} "
            f"data_quality={snapshot['data_quality']['status']} "
            f"llm={result['llm'].get('status')} "
            f"telegram_sent={result['telegram_sent']} "
            "automatic_trades=0"
        )
    finally:
        conn.close()


def cmd_global_risk_history(cfg: Config, *, limit: int = 20) -> None:
    from services import global_market_risk

    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = db.global_market_risk_snapshots(conn, limit=max(limit, 1))
        print(global_market_risk.render_history(rows) if rows else "No global-risk snapshots yet.")
    finally:
        conn.close()


def cmd_global_risk_diagnose(cfg: Config) -> None:
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        row = db.latest_global_market_risk_snapshot(conn)
        if row is None:
            print("No global-risk snapshot yet. Run: python -m app.main global-risk --full")
            return
        blocks = json.loads(row["blocks_json"] or "{}")
        policy = json.loads(row["policy_json"] or "{}")
        quality = json.loads(row["data_quality_json"] or "{}")
        metrics = json.loads(row["metrics_json"] or "{}")
        print(
            f"Snapshot #{row['id']} | {row['created_at']} | {row['report_type']}\n"
            f"Score: {row['global_score']:.1f} | regime={row['regime']} "
            f"| raw={row['raw_regime']} | previous={row['previous_regime']}\n"
            f"Structural: {row['structural_score']} | Tactical: "
            f"{row['tactical_score']} ({row['tactical_regime']}) | "
            f"blended_raw={row['blended_raw_regime']}\n"
            f"Data quality: {json.dumps(quality, ensure_ascii=False)}"
        )
        print("\nBlock scores:")
        for name, block in sorted(
            blocks.items(), key=lambda item: float(item[1].get("score") or 0),
            reverse=True,
        ):
            print(
                f"  {name:28s} {float(block.get('score') or 0):5.1f} "
                f"{block.get('status')} | {block.get('comment')}"
            )
        print("\nPolicy:")
        for key, value in policy.items():
            print(f"  {key}: {value}")
        print("\nFetched metric timestamps:")
        for section in ("market", "fred"):
            for name, value in (metrics.get(section) or {}).items():
                if isinstance(value, dict):
                    print(
                        f"  {section}:{name}: source={value.get('source')} "
                        f"as_of={value.get('as_of')} status={value.get('status')}"
                    )
        llm = db.latest_global_market_risk_llm_review(conn)
        print(
            "\nLatest LLM review: "
            + (
                f"status={llm['status']} verdict={llm['verdict']} "
                f"model={llm['model']} created_at={llm['created_at']}"
                if llm else "none"
            )
        )
        print("Automatic trades: 0 | Manual confirmation: required")
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    _setup_logging()
    parser = argparse.ArgumentParser(prog="portfolio-strategy-os")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db")
    sub.add_parser("seed")
    sub.add_parser("bot")
    sub.add_parser("schedule")
    sub.add_parser("whoami")

    p_dig = sub.add_parser("digest")
    p_dig.add_argument("--send", action="store_true")
    p_dig.add_argument("--no-cache", action="store_true")
    p_dig.add_argument("--valuation", action="store_true", help="fetch §7.1 valuation gate (slower)")

    p_an = sub.add_parser("analyze")
    p_an.add_argument("--send", action="store_true")
    p_an.add_argument("--no-cache", action="store_true")
    p_an.add_argument("--no-llm", action="store_true")
    p_an.add_argument("--no-news", action="store_true")
    p_an.add_argument("--no-whale", action="store_true")
    p_an.add_argument("--no-valuation", action="store_true")
    p_an.add_argument(
        "--no-social",
        action="store_true",
        help="skip public narrative velocity enrichment (legacy flag name)",
    )

    sub.add_parser("news")
    sub.add_parser("whale")
    p_opp = sub.add_parser("opportunities")
    p_opp.add_argument("--no-cache", action="store_true")

    p_rep = sub.add_parser("report")
    p_rep.add_argument("kind", choices=["weekly", "monthly"])
    p_rep.add_argument("--send", action="store_true")

    p_pr = sub.add_parser("prices")
    p_pr.add_argument("tickers", nargs="+")
    p_pr.add_argument("--no-cache", action="store_true")

    p_sc = sub.add_parser("spec-check")
    p_sc.add_argument("ticker")

    p_sch = sub.add_parser("spec-check-history")
    p_sch.add_argument("ticker", nargs="?", default=None)

    p_scon = sub.add_parser("spec-consult")
    p_scon.add_argument("ticker")
    p_scon.add_argument("--mode", choices=["full", "idea", "stops", "hold"], default="full")
    p_scon.add_argument(
        "--event-context", action="store_true",
        help="tiny shared-web event safety check; technical calculations remain unchanged",
    )
    p_ocon = sub.add_parser("opportunity-consult")
    p_ocon.add_argument("ticker")
    p_ocon.add_argument(
        "--deep", action="store_true",
        help="bounded public-web evidence enrichment; no investment decision by the web service",
    )
    p_ccon = sub.add_parser("core-consult")
    p_ccon.add_argument("ticker")
    p_ccon.add_argument(
        "--deep", action="store_true",
        help="bounded shared public-web evidence enrichment; no strategy or execution mutation",
    )
    p_emerging = sub.add_parser("emerging-discovery")
    p_emerging.add_argument("--ticker")
    p_emerging.add_argument(
        "--stage", choices=["triage", "full", "theme_review"], default="full"
    )
    p_emerging.add_argument("--dry-run", action="store_true")
    p_emerging.add_argument("--no-send", action="store_true")
    p_emerging.add_argument("--force-research", action="store_true")
    sub.add_parser("emerging-status")
    p_ebd_funnel = sub.add_parser("ebd-funnel")
    p_ebd_funnel.add_argument("action", choices=["experiment-status"])
    p_validation_audit = sub.add_parser("eit-validation-audit")
    p_validation_audit.add_argument("action", choices=["run", "status"])
    p_expectations_audit = sub.add_parser("eit-expectations-audit")
    p_expectations_audit.add_argument("action", choices=["run", "status"])
    p_research_decision = sub.add_parser("eit-research-decision")
    p_research_decision.add_argument("action", choices=["run", "status", "current"])
    p_agent_benchmark = sub.add_parser("eit-agent-benchmark")
    p_agent_benchmark.add_argument("action", choices=["freeze", "run", "status"])
    p_agent_benchmark.add_argument("tickers", nargs="*")
    p_agent_benchmark.add_argument(
        "--agent", choices=["emerging_discovery_analyst", "emerging_business_analyst"],
        default="emerging_discovery_analyst")
    p_agent_benchmark.add_argument("--max-pairs", type=int, default=4)
    p_agent_benchmark.add_argument("--max-cost-usd", type=float, default=0.15)
    p_eit = sub.add_parser("eit-shadow")
    p_eit.add_argument("action", choices=["intake", "review", "weekly", "status", "health", "card",
                                          "paper-status", "paper-preflight", "paper-activate",
                                          "paper-upgrade",
                                          "paper-daily", "paper-weekly"])
    p_eit.add_argument("tickers", nargs="*")
    p_emerging_replay = sub.add_parser("emerging-replay")
    p_emerging_replay.add_argument("ticker")
    p_emerging_replay.add_argument("--as-of", required=True)
    p_taxonomy = sub.add_parser("issuer-taxonomy-audit")
    p_taxonomy.add_argument(
        "--apply", action="store_true",
        help="apply only HIGH-confidence canonical sector corrections to current holdings",
    )
    p_web = sub.add_parser("web-research")
    p_web.add_argument("ticker")
    p_web.add_argument("--question", required=True)
    p_rtrace = sub.add_parser("research-trace")
    p_rtrace.add_argument("ticker")
    p_wstatus = sub.add_parser("web-status")
    p_wstatus.add_argument("--live", action="store_true")
    p_awproof = sub.add_parser("agent-web-proof")
    p_awproof.add_argument("ticker")
    p_oreplay = sub.add_parser("opportunity-replay")
    p_oreplay.add_argument("ticker")
    p_oreplay.add_argument("--as-of", required=True)
    sub.add_parser("discovery-status")
    p_otrace = sub.add_parser("opportunity-trace")
    p_otrace.add_argument("ticker")
    p_dmiss = sub.add_parser("discovery-miss")
    p_dmiss.add_argument("ticker")

    p_scnh = sub.add_parser("spec-consult-history")
    p_scnh.add_argument("ticker", nargs="?", default=None)

    p_scmp = sub.add_parser("spec-compare")
    p_scmp.add_argument("ticker1")
    p_scmp.add_argument("ticker2")

    p_tga = sub.add_parser("telegram-auth")
    p_tga.add_argument("--request", action="store_true")
    p_tga.add_argument("--code")
    p_tga.add_argument("--password")

    sub.add_parser("telegram-listen")

    p_macro = sub.add_parser("macro")
    p_macro.add_argument("action", nargs="?", choices=["on", "off"])
    p_global_risk = sub.add_parser("global-risk")
    p_global_risk.add_argument("--full", action="store_true")
    p_global_risk.add_argument("--send", action="store_true")
    p_global_history = sub.add_parser("global-risk-history")
    p_global_history.add_argument("--limit", type=int, default=20)
    sub.add_parser("global-risk-diagnose")

    p_cash = sub.add_parser("cash")
    p_cash.add_argument("action", nargs="?", choices=["deposit", "withdraw"])
    p_cash.add_argument("amount", nargs="?", type=float)
    p_cash.add_argument("--note")

    p_out = sub.add_parser("outcome")
    p_out.add_argument("alert_id", type=int)
    p_out.add_argument("outcome",
                        choices=["pending", "followed", "ignored", "result_win", "result_loss"])

    sub.add_parser("cleanup-alerts")

    p_signal = sub.add_parser("signal-now")
    p_signal.add_argument("--no-send", action="store_true")
    p_spec_scan = sub.add_parser("spec-scan")
    p_spec_scan.add_argument("--no-send", action="store_true")
    sub.add_parser(
        "manual-spec-research",
        help="legacy broad chat-prep; prefer manual-momentum-research or manual-swing-research",
    )
    p_mexc_spec_premarket = sub.add_parser("mexc-spec-premarket")
    p_mexc_spec_premarket.add_argument("--no-send", action="store_true")
    p_mexc_spec_premarket.add_argument("--dry-run", action="store_true")
    p_mexc_spec_opening = sub.add_parser("mexc-spec-opening")
    p_mexc_spec_opening.add_argument("--no-send", action="store_true")
    p_mexc_spec_opening.add_argument("--dry-run", action="store_true")
    sub.add_parser(
        "manual-momentum-research",
        help="chat-prep MEXC Momentum data/levels; no OpenRouter, writes, or Telegram",
    )
    sub.add_parser(
        "manual-swing-research",
        help="chat-prep MEXC Swing data/structures; no OpenRouter, writes, or Telegram",
    )
    p_manual_spec_scan = sub.add_parser(
        "manual-spec-scan",
        help="legacy autonomous Momentum + Swing replay; configured runtime agents may call OpenRouter",
    )
    p_manual_spec_scan.add_argument("--arm-watches", action="store_true")
    p_manual_spec_scan.add_argument("--no-send", action="store_true")
    p_production_spec_scan = sub.add_parser(
        "production-spec-scan",
        help="autonomous Momentum + Swing replay; configured runtime agents may call OpenRouter",
    )
    p_production_spec_scan.add_argument("--arm-watches", action="store_true")
    p_production_spec_scan.add_argument("--no-send", action="store_true")
    p_swing_scan = sub.add_parser("spec-swing-scan")
    p_swing_scan.add_argument("--no-send", action="store_true")
    p_swing_scan.add_argument("--dry-run", action="store_true")
    p_swing_scan.add_argument("--deterministic-only", action="store_true")
    p_swing_consult = sub.add_parser("spec-swing-consult")
    p_swing_consult.add_argument("ticker")
    p_swing_mode = p_swing_consult.add_mutually_exclusive_group()
    p_swing_mode.add_argument("--arm", action="store_true")
    p_swing_consult.add_argument("--no-send", action="store_true")
    p_swing_mode.add_argument(
        "--chat-prep", action="store_true",
        help="fact/structure preparation for this chat; zero OpenRouter calls and no persistence",
    )
    p_swing_monitor = sub.add_parser("spec-swing-monitor")
    p_swing_monitor.add_argument("--no-send", action="store_true")
    p_signal_outcome = sub.add_parser("signal-outcome")
    p_signal_outcome.add_argument("signal_id", type=int)
    p_signal_outcome.add_argument(
        "outcome", choices=["followed", "ignored", "result_win", "result_loss"]
    )
    p_signal_outcome.add_argument("--note")
    p_signal_outcome.add_argument("--reason", choices=sorted(db.SKIP_REASON_CODES))
    sub.add_parser("signal-calibration")
    sub.add_parser("feedback-stats")

    p_routine = sub.add_parser("routine")
    p_routine.add_argument("job", choices=["pre-market", "mid-session", "post-close"])
    p_routine.add_argument("--no-send", action="store_true")

    sub.add_parser("routine-status")
    p_event = sub.add_parser("event-monitor")
    p_event.add_argument(
        "kind",
        choices=["hot-news", "news", "market", "sec", "official", "overnight", "premarket", "opening"],
    )
    sub.add_parser("event-status")
    sub.add_parser("source-status")
    p_data_refresh = sub.add_parser("data-refresh")
    p_data_refresh.add_argument(
        "kind", choices=["all", "discovery", "calendar", "intraday", "companyfacts"]
    )
    p_data_refresh.add_argument("tickers", nargs="*")
    sub.add_parser("llm-budget")
    sub.add_parser("agent-status")
    sub.add_parser("agent-health")
    sub.add_parser("scout-status")
    p_agent_costs = sub.add_parser("agent-costs")
    p_agent_costs.add_argument("--days", type=int, default=7)
    p_spec_monitor = sub.add_parser("spec-monitor")
    p_spec_monitor.add_argument("--send", action="store_true")
    p_spec_risk = sub.add_parser("spec-risk")
    p_spec_risk.add_argument("--send", action="store_true")
    sub.add_parser("agent-calibrate")
    p_post = sub.add_parser("post-mortem")
    p_post.add_argument("ticker")
    p_attr = sub.add_parser("attribution")
    p_attr.add_argument("ticker")
    p_attr.add_argument("mode", choices=["core", "opportunity", "speculative"])
    p_diagnose = sub.add_parser("signal-diagnose")
    p_diagnose.add_argument("ticker")
    p_replay = sub.add_parser("replay")
    p_replay.add_argument("ticker")
    p_replay.add_argument("mode", nargs="?", choices=["core", "opportunity", "speculative"])
    p_quality_audit = sub.add_parser(
        "signal-quality-audit",
        help="bounded historical OHLC audit of recent delivered Momentum/Swing entries",
    )
    p_quality_audit.add_argument("--days", type=int, default=14)
    p_quality_audit.add_argument("--no-persist", action="store_true")
    sub.add_parser(
        "quality-status",
        help="quality oversight backlog, budget, scheduler and proposal status",
    )
    p_quality_rationalize = sub.add_parser(
        "quality-rationalize",
        help="deterministic EBD queue census; dry-run unless --apply is given",
    )
    p_quality_rationalize.add_argument("--apply", action="store_true")
    p_quality_rationalize.add_argument("--expected-hash")
    p_quality_rationalize.add_argument("--health", action="store_true")
    p_quality_reopen = sub.add_parser("quality-reopen")
    p_quality_reopen.add_argument("case_id")
    p_quality_reopen.add_argument("--reason", required=True)
    p_quality_collect = sub.add_parser(
        "quality-collect",
        help="append-only deterministic outcome/lifecycle collection",
    )
    p_quality_collect.add_argument("--days", type=int, default=30)
    p_quality_collect.add_argument("--historical-audit", action="store_true")
    p_quality_report = sub.add_parser(
        "quality-report",
        help="run one eligible report-only quality auditor",
    )
    p_quality_report.add_argument(
        "mode", choices=["opportunity", "emerging", "momentum", "swing", "core", "all"],
    )
    p_quality_report.add_argument("--force", action="store_true")
    p_quality_report.add_argument("--send", action="store_true")
    p_quality_coordinate = sub.add_parser("quality-coordinate")
    p_quality_coordinate.add_argument("--force", action="store_true")
    p_quality_coordinate.add_argument("--send", action="store_true")
    p_quality_unsent = sub.add_parser(
        "quality-send-unsent",
        help="send already persisted unsent quality reports/proposals without LLM calls",
    )
    p_quality_unsent.add_argument("--send", action="store_true")
    p_quality_unsent.add_argument("--limit", type=int, default=20)
    p_improvements = sub.add_parser("improvement-proposals")
    p_improvements.add_argument("--status")
    p_improvement = sub.add_parser("improvement-proposal")
    p_improvement.add_argument("proposal_id")
    p_improvement_status = sub.add_parser("improvement-proposal-status")
    p_improvement_status.add_argument("proposal_id")
    p_improvement_status.add_argument(
        "status", choices=[
            "NEW", "ACKNOWLEDGED", "APPROVED_FOR_DEVELOPMENT", "IMPLEMENTED",
            "VALIDATING", "CLOSED", "REJECTED", "DUPLICATE",
            "INSUFFICIENT_EVIDENCE", "ROLLED_BACK",
        ],
    )
    p_quality_case = sub.add_parser("quality-case")
    p_quality_case.add_argument("case_id")
    p_reversal_backtest = sub.add_parser(
        "momentum-reversal-backtest",
        help="read-only point-in-time 5m replay for Momentum level reversals",
    )
    p_reversal_backtest.add_argument("--days", type=int, default=45)
    p_reversal_backtest.add_argument("tickers", nargs="*")
    sub.add_parser("regime-stats")
    sub.add_parser("setup-stats")
    sub.add_parser("technical-stats")
    sub.add_parser("analytics")
    p_agent_run = sub.add_parser("agent-run")
    p_agent_run.add_argument("agent")
    p_agent_run.add_argument("--ticker")

    p_llmreq = sub.add_parser("llm-request")
    p_llmreq.add_argument("which", choices=["latest", "list"])

    p_llmapply = sub.add_parser("llm-apply")
    p_llmapply.add_argument("request_id", help="'latest' or an exact request_id")
    p_llmapply.add_argument("--no-send", action="store_true")

    sub.add_parser("watchdog")
    p_armed_monitor = sub.add_parser("armed-watch-monitor")
    p_armed_monitor.add_argument("--send", action="store_true")
    sub.add_parser("armed-watches")
    sub.add_parser("crypto-armed-watch-seed")
    sub.add_parser("manual-equity-armed-watch-seed")
    p_guardian = sub.add_parser("portfolio-guardian")
    p_guardian.add_argument("--send", action="store_true")
    sub.add_parser("portfolio-health")
    sub.add_parser("portfolio-alerts")
    sub.add_parser("portfolio-review")
    sub.add_parser("core-queue")
    p_core_detail = sub.add_parser("core-detail")
    p_core_detail.add_argument("ticker")
    sub.add_parser("core-plan")
    p_ig_qs = sub.add_parser("core-ig-qs")
    p_ig_qs.add_argument("--migrate-legacy", action="store_true")
    p_ig_qs.add_argument("--observation", help="JSON broker screenshot holdings; quantities only reconciled when explicitly supplied")
    p_ig_qs.add_argument("--shadow", action="store_true")
    p_ig_qs.add_argument("--research", action="store_true")
    p_ig_qs.add_argument("--ticker", help="one bounded official-source web research round")
    p_ig_qs.add_argument("--agent-research", metavar="TICKER",
                          help="research and assess one IG-QS ticker for manual accumulation")
    p_ig_qs.add_argument("--budget-usd", type=float, default=0,
                          help="hypothetical new-strategy cash for shadow sizing only")

    args = parser.parse_args(argv)
    cfg = Config()

    if args.cmd == "init-db":
        cmd_init_db(cfg)
    elif args.cmd == "seed":
        cmd_seed(cfg)
    elif args.cmd == "digest":
        cmd_digest(cfg, send=args.send, use_cache=not args.no_cache,
                   use_valuation=args.valuation)
    elif args.cmd == "analyze":
        cmd_analyze(cfg, send=args.send, use_cache=not args.no_cache,
                    use_llm=not args.no_llm, use_news=not args.no_news,
                    use_whale=not args.no_whale, use_valuation=not args.no_valuation,
                    use_social=not args.no_social)
    elif args.cmd == "news":
        cmd_news(cfg)
    elif args.cmd == "whale":
        cmd_whale(cfg)
    elif args.cmd == "opportunities":
        cmd_opportunities(cfg, use_cache=not args.no_cache)
    elif args.cmd == "report":
        cmd_report(cfg, args.kind, send=args.send)
    elif args.cmd == "prices":
        cmd_prices(cfg, args.tickers, use_cache=not args.no_cache)
    elif args.cmd == "spec-check":
        cmd_spec_check(cfg, args.ticker)
    elif args.cmd == "spec-check-history":
        cmd_spec_check_history(cfg, args.ticker)
    elif args.cmd == "spec-consult":
        cmd_spec_consult(cfg, args.ticker, args.mode, event_context=args.event_context)
    elif args.cmd == "opportunity-consult":
        cmd_opportunity_consult(cfg, args.ticker, deep=args.deep)
    elif args.cmd == "core-consult":
        cmd_core_consult(cfg, args.ticker, deep=args.deep)
    elif args.cmd == "emerging-discovery":
        cmd_emerging_discovery(
            cfg, ticker=args.ticker, stage=args.stage,
            dry_run=args.dry_run, send=not args.no_send,
            force_research=args.force_research,
        )
    elif args.cmd == "emerging-status":
        cmd_emerging_status(cfg)
    elif args.cmd == "ebd-funnel":
        cmd_ebd_funnel_status(cfg)
    elif args.cmd == "eit-validation-audit":
        cmd_eit_validation_audit(cfg, args.action)
    elif args.cmd == "eit-expectations-audit":
        cmd_eit_expectations_audit(cfg, args.action)
    elif args.cmd == "eit-research-decision":
        cmd_eit_research_decision(cfg, args.action)
    elif args.cmd == "eit-agent-benchmark":
        cmd_eit_agent_benchmark(
            cfg, args.action, agent=args.agent, tickers=args.tickers,
            max_pairs=args.max_pairs, max_cost_usd=args.max_cost_usd)
    elif args.cmd == "eit-shadow":
        cmd_eit(cfg, args.action, args.tickers)
    elif args.cmd == "emerging-replay":
        cmd_emerging_replay(cfg, args.ticker, args.as_of)
    elif args.cmd == "issuer-taxonomy-audit":
        cmd_issuer_taxonomy_audit(cfg, apply=args.apply)
    elif args.cmd == "web-research":
        cmd_web_research(cfg, args.ticker, args.question)
    elif args.cmd == "research-trace":
        cmd_research_trace(cfg, args.ticker)
    elif args.cmd == "web-status":
        cmd_web_status(cfg, live=args.live)
    elif args.cmd == "agent-web-proof":
        cmd_agent_web_proof(cfg, args.ticker)
    elif args.cmd == "opportunity-replay":
        cmd_opportunity_replay(cfg, args.ticker, args.as_of)
    elif args.cmd == "discovery-status":
        cmd_discovery_status(cfg)
    elif args.cmd == "opportunity-trace":
        cmd_opportunity_trace(cfg, args.ticker)
    elif args.cmd == "discovery-miss":
        cmd_discovery_miss(cfg, args.ticker)
    elif args.cmd == "spec-consult-history":
        cmd_spec_consult_history(cfg, args.ticker)
    elif args.cmd == "spec-compare":
        cmd_spec_compare(cfg, args.ticker1, args.ticker2)
    elif args.cmd == "bot":
        cmd_bot(cfg)
    elif args.cmd == "schedule":
        cmd_schedule(cfg)
    elif args.cmd == "telegram-auth":
        cmd_telegram_auth(cfg, request=args.request, code=args.code, password=args.password)
    elif args.cmd == "telegram-listen":
        cmd_telegram_listen(cfg)
    elif args.cmd == "macro":
        cmd_macro(cfg, args.action)
    elif args.cmd == "global-risk":
        cmd_global_risk(cfg, full=args.full, send=args.send)
    elif args.cmd == "global-risk-history":
        cmd_global_risk_history(cfg, limit=args.limit)
    elif args.cmd == "global-risk-diagnose":
        cmd_global_risk_diagnose(cfg)
    elif args.cmd == "cash":
        if args.action and args.amount is None:
            print("Usage: python -m app.main cash deposit|withdraw AMOUNT [--note TEXT]")
            return 1
        if args.action and args.amount <= 0:
            print("AMOUNT must be > 0.")
            return 1
        cmd_cash(cfg, args.action, args.amount, args.note)
    elif args.cmd == "outcome":
        cmd_outcome(cfg, args.alert_id, args.outcome)
    elif args.cmd == "cleanup-alerts":
        cmd_cleanup_alerts(cfg)
    elif args.cmd == "signal-now":
        cmd_signal_now(cfg, send=not args.no_send)
    elif args.cmd == "spec-scan":
        cmd_spec_scan(cfg, send=not args.no_send)
    elif args.cmd == "manual-spec-research":
        cmd_manual_spec_research(cfg)
    elif args.cmd == "manual-momentum-research":
        cmd_manual_momentum_research(cfg)
    elif args.cmd == "manual-swing-research":
        cmd_manual_swing_research(cfg)
    elif args.cmd == "mexc-spec-premarket":
        cmd_mexc_spec_premarket(cfg, send=not args.no_send, dry_run=args.dry_run)
    elif args.cmd == "mexc-spec-opening":
        cmd_mexc_spec_opening(cfg, send=not args.no_send, dry_run=args.dry_run)
    elif args.cmd in {"manual-spec-scan", "production-spec-scan"}:
        cmd_manual_spec_scan(
            cfg, arm_watches=args.arm_watches, send=not args.no_send,
        )
    elif args.cmd == "spec-swing-scan":
        cmd_spec_swing_scan(
            cfg, send=not args.no_send, dry_run=args.dry_run,
            deterministic_only=args.deterministic_only,
        )
    elif args.cmd == "spec-swing-consult":
        cmd_spec_swing_consult(
            cfg, args.ticker, arm=args.arm, send=not args.no_send,
            chat_prep=args.chat_prep,
        )
    elif args.cmd == "spec-swing-monitor":
        cmd_spec_swing_monitor(cfg, send=not args.no_send)
    elif args.cmd == "signal-outcome":
        cmd_signal_outcome(cfg, args.signal_id, args.outcome, args.note, args.reason)
    elif args.cmd == "feedback-stats":
        cmd_feedback_stats(cfg)
    elif args.cmd == "signal-calibration":
        cmd_signal_calibration(cfg)
    elif args.cmd == "routine":
        cmd_routine(cfg, args.job, send=not args.no_send)
    elif args.cmd == "routine-status":
        cmd_routine_status(cfg)
    elif args.cmd == "event-monitor":
        cmd_event_monitor(cfg, args.kind)
    elif args.cmd == "event-status":
        cmd_event_status(cfg)
    elif args.cmd == "source-status":
        cmd_source_status(cfg)
    elif args.cmd == "data-refresh":
        cmd_data_refresh(cfg, args.kind, args.tickers)
    elif args.cmd == "llm-budget":
        cmd_llm_budget(cfg)
    elif args.cmd == "agent-status":
        cmd_agent_status(cfg)
    elif args.cmd == "agent-health":
        cmd_agent_health(cfg)
    elif args.cmd == "scout-status":
        cmd_scout_status(cfg)
    elif args.cmd == "agent-costs":
        cmd_agent_costs(cfg, max(args.days, 1))
    elif args.cmd == "spec-monitor":
        cmd_spec_monitor(cfg, send=args.send)
    elif args.cmd == "spec-risk":
        cmd_spec_risk(cfg, send=args.send)
    elif args.cmd == "agent-calibrate":
        cmd_agent_calibrate(cfg)
    elif args.cmd == "post-mortem":
        cmd_post_mortem(cfg, args.ticker)
    elif args.cmd == "attribution":
        cmd_attribution(cfg, args.ticker, args.mode)
    elif args.cmd == "signal-diagnose":
        cmd_signal_diagnose(cfg, args.ticker)
    elif args.cmd == "replay":
        cmd_replay(cfg, args.ticker, args.mode)
    elif args.cmd == "signal-quality-audit":
        cmd_signal_quality_audit(cfg, max(args.days, 1), persist=not args.no_persist)
    elif args.cmd == "quality-status":
        cmd_quality_status(cfg)
    elif args.cmd == "quality-rationalize":
        cmd_quality_rationalize(cfg, apply_changes=args.apply,
                                expected_hash=args.expected_hash,
                                health_only=args.health)
    elif args.cmd == "quality-reopen":
        cmd_quality_reopen(cfg, args.case_id, args.reason)
    elif args.cmd == "quality-collect":
        cmd_quality_collect(cfg, max(args.days, 1), historical_audit=args.historical_audit)
    elif args.cmd == "quality-report":
        cmd_quality_report(cfg, args.mode, force=args.force, send=args.send)
    elif args.cmd == "quality-coordinate":
        cmd_quality_coordinate(cfg, force=args.force, send=args.send)
    elif args.cmd == "quality-send-unsent":
        cmd_quality_send_unsent(cfg, send=args.send, limit=max(args.limit, 1))
    elif args.cmd == "improvement-proposals":
        cmd_improvement_proposals(cfg, args.status)
    elif args.cmd == "improvement-proposal":
        cmd_improvement_proposal(cfg, args.proposal_id)
    elif args.cmd == "improvement-proposal-status":
        cmd_improvement_proposal_status(cfg, args.proposal_id, args.status)
    elif args.cmd == "quality-case":
        cmd_quality_case(cfg, args.case_id)
    elif args.cmd == "momentum-reversal-backtest":
        cmd_momentum_reversal_backtest(cfg, max(args.days, 5), args.tickers)
    elif args.cmd == "regime-stats":
        cmd_regime_stats(cfg)
    elif args.cmd == "setup-stats":
        cmd_setup_stats(cfg)
    elif args.cmd == "technical-stats":
        cmd_technical_stats(cfg)
    elif args.cmd == "analytics":
        cmd_analytics(cfg)
    elif args.cmd == "agent-run":
        cmd_agent_run(cfg, args.agent, args.ticker)
    elif args.cmd == "llm-request":
        cmd_llm_request(cfg, args.which)
    elif args.cmd == "llm-apply":
        rid = None if args.request_id == "latest" else args.request_id
        cmd_llm_apply(cfg, rid, send=not args.no_send)
    elif args.cmd == "watchdog":
        cmd_watchdog(cfg)
    elif args.cmd == "armed-watch-monitor":
        cmd_armed_watch_monitor(cfg, send=args.send)
    elif args.cmd == "armed-watches":
        cmd_armed_watches(cfg)
    elif args.cmd == "crypto-armed-watch-seed":
        cmd_seed_crypto_armed_watches(cfg)
    elif args.cmd == "manual-equity-armed-watch-seed":
        cmd_seed_manual_equity_armed_watches(cfg)
    elif args.cmd == "portfolio-guardian":
        cmd_portfolio_guardian(cfg, send=args.send)
    elif args.cmd == "portfolio-health":
        cmd_portfolio_health(cfg)
    elif args.cmd == "portfolio-alerts":
        cmd_portfolio_alerts(cfg)
    elif args.cmd == "portfolio-review":
        cmd_portfolio_review(cfg)
    elif args.cmd == "core-queue":
        cmd_core_queue(cfg)
    elif args.cmd == "core-detail":
        cmd_core_detail(cfg, args.ticker)
    elif args.cmd == "core-plan":
        cmd_core_plan(cfg)
    elif args.cmd == "core-ig-qs":
        cmd_core_ig_qs(cfg, migrate_legacy=args.migrate_legacy, shadow=args.shadow,
                       research=args.research, deep_ticker=args.ticker,
                       agent_ticker=args.agent_research,
                       budget_usd=args.budget_usd,
                       observation_path=args.observation)
    elif args.cmd == "whoami":
        print("Message your bot, then run `python -m app.main bot` and send /whoami,\n"
              "or check @userinfobot. Put the number in ALLOWED_CHAT_ID in .env.")
    return 0


if __name__ == "__main__":
    # Required on Windows before `main()`: agent requests use the spawn start
    # method. Without this hand-off a spawned worker can re-enter this CLI as
    # `schedule`, registering a phantom scheduler runtime beside its parent.
    multiprocessing.freeze_support()
    sys.exit(main())
