"""Telegram bot (ТЗ §15) — interactive control surface.

SECURITY (§15/§22): every handler is wrapped so it silently ignores any chat_id
that is not ALLOWED_CHAT_ID. `/whoami` is the only unrestricted command — it just
echoes your own chat id so you can populate ALLOWED_CHAT_ID the first time.

Outbound scheduled digests use the raw Bot API in digest.send_to_telegram; this
module only handles inbound commands via long polling.
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from telegram import Update, InlineKeyboardMarkup, ForceReply
from telegram.error import NetworkError
from telegram.ext import Application, CommandHandler, CallbackQueryHandler, MessageHandler, filters, ContextTypes

from app.config import Config
from services import (core_ig_qs, core_portfolio_manager, db, digest, speculative,
                      speculative_risk, tokenized_assets)
from services.prices import PriceProvider

log = logging.getLogger("bot")

HELP = """Portfolio Strategy OS — commands

Portfolio
  /status            last computed snapshot (book, PnL, cluster)
  /system_health     latest CORE, EBD, Opportunity, EIT and provider receipts
  /today             FULL run now: prices + news + filings + routed LLM analysis
  /holdings          open positions
  /core_today        live IG-QS v1.4 review, budget and candidates
  /core_bought TICKER PRICE AMOUNT  report a completed CORE purchase in dollars
  /core_budget [set AMOUNT month=YYYY-MM]  user-confirmed planning budget, not broker cash
  /core_add AMOUNT     confirm additional contribution
  /core_confirm ID AMOUNT PRICE date=YYYY-MM-DD [fees=0] [qty=...] [ref=...]
  /core_skip ID        release a pending recommendation
  /core_why ID         explain a recommendation
  /core_portfolio      current confirmed CORE quantities
  /core_correct PURCHASE_ID AMOUNT PRICE date=YYYY-MM-DD [fees=0] [qty=...]
  /core              same current IG-QS review as /core_today
  /spec              legacy speculative holdings filter
  /core_queue        deferred CORE tranches and readiness
  /core_detail TICKER  full CORE score, budget and queue math
  /core_plan         target sectors and queued capital
  /core_reject TICKER [keep|cancel]  reject advice; optionally cancel queue
  /sector NAME       target vs actual for a sector
  /opportunities     current opportunity candidates
  /news              top relevant news
  /journal           recent transactions
  /journal spec      persisted speculative post-mortem lessons (trade journal)
  /attribution TICKER MODE  per-agent score/confidence trail for a signal (why it ended up where it did)
  /replay TICKER [MODE]  1h/24h/7d price checkpoints since a delivered signal (did the idea work out)
  /alerts            recent alerts
  /portfolio_health  latest Guardian snapshot and open review count
  /outcome ID OUTCOME  grade an alert: pending|followed|ignored|result_win|result_loss
  /weekly  /monthly  performance + review reports
  /macro [on|off]    macro_kill_switch state + candidate headlines (Telegram watch)
  /regime            market regime: Bull/Bear/Range/High-volatility, VIX, preferred strategy
  /globalrisk        latest global risk score, regime and policy
  /globalrisk_full   refresh and show the full global risk report
  /globalrisk_history  recent global risk regime history
  /cash [deposit|withdraw AMOUNT [NOTE...]]   cash/gold reserve balance + ledger

Trade signals (background analyst — strict, 0-3 actionable buy signals/run)
  /signals           last trade signals (any lane)
  /signal_outcome ID OUTCOME [REASON] [NOTE]  followed|ignored|result_win|result_loss
  /feedback_stats    most common reasons a signal was skipped
  /signal_calibration  WR sample and report-only threshold suggestions
  /signal_now        run the active Opportunity engine now (Momentum/Swing archived)
  /routine_status    last pre-market/mid-session/signal-now runs
  /llm_budget        OpenRouter daily/monthly spend and remaining caps
  /agent_status      recent agent results, schema failures and fallbacks
  /agent_costs       7-day cost breakdown by agent/model
  /ask QUESTION      read-only Portfolio Copilot (when enabled)
  /spec_monitor      review open speculative positions (when enabled)
  /spec_risk         deterministic stops / targets / time-stop status
  /calibration       latest report-only calibration
  /post_mortem TICKER  analyze a recorded speculative idea (when enabled)

Journal (manual confirmation — nothing auto-trades)
  /bought TICKER PRICE AMOUNT [BROKER] [NOTE...] [sector=SECTOR] [source=cash|broker]
          [mode=core|opportunity|speculative]
                     AMOUNT is dollars spent — quantity is computed as AMOUNT/PRICE.
                     sector=SECTOR is required if the ticker is ambiguous (e.g. TSM, CCJ).
                     source=cash withdraws AMOUNT from the cash/gold reserve (default: broker,
                     i.e. this money is assumed to come from outside the tracked reserve).
                     mode=... overrides the default (quantum_speculative sector -> speculative,
                     else core) — use this to record a /signal_now OPPORTUNITY buy correctly.
                     Rejected if the ticker already has an OPEN position in a different mode.
  /sold   TICKER PRICE QTY [NOTE...]
  /planned TICKER SECTOR [NOTE...]
  /thesis TICKER     show structured investment thesis
  /thesis TICKER TEXT...  save basic thesis
  /thesis TICKER THESIS | BULL | INVALIDATIONS | KEYWORDS  save structured thesis

Watchlist
  /watch TICKER SECTOR [NOTE...]
  /unwatch TICKER
  /watchlist         active armed watches + static/dynamic watchlist

/whoami   show your chat id (for first-time setup)
"""


def _conn(cfg: Config):
    return db.connect(cfg.db_path)


def restricted(func):
    @functools.wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        cfg: Config = context.application.bot_data["cfg"]
        chat = update.effective_chat
        if chat is None or cfg.allowed_chat_id is None or chat.id != cfg.allowed_chat_id:
            log.warning("ignored message from chat_id=%s", getattr(chat, "id", None))
            return  # silent
        return await func(update, context)
    return wrapper


async def handle_application_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Keep transient Telegram gateway failures concise while surfacing real defects."""
    error = context.error
    if isinstance(error, NetworkError):
        log.warning("transient Telegram network error; polling will retry: %s", error)
        return
    if error is None:
        log.error("Telegram application reported an unknown error")
        return
    log.error(
        "unhandled Telegram application error",
        exc_info=(type(error), error, error.__traceback__),
    )


# --- unrestricted -----------------------------------------------------------
async def cmd_whoami(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat
    await update.message.reply_text(
        f"chat_id = {chat.id}\nSet ALLOWED_CHAT_ID={chat.id} in your .env, then restart the bot."
    )


# --- info -------------------------------------------------------------------
@restricted
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("✅ Portfolio Strategy OS online.\n\n" + HELP)


@restricted
async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(HELP)


@restricted
async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        row = conn.execute(
            "SELECT payload_json FROM daily_reports ORDER BY report_date DESC LIMIT 1"
        ).fetchone()
        if not row:
            await update.message.reply_text("No snapshot yet. Run /today.")
            return
        report = json.loads(row["payload_json"])
        await update.message.reply_text(digest.render_telegram(report))
    finally:
        conn.close()


@restricted
async def cmd_today(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    await update.message.reply_text("Full run: prices + news + filings + opportunities"
                                    + (" + routed LLM" if cfg.is_llm_ready() else "") + "...")
    text = await asyncio.to_thread(_compute_and_persist, cfg)
    # message may be long — Telegram caps at 4096 chars
    for chunk in _chunks(text, 3900):
        await update.message.reply_text(chunk)


def _compute_and_persist(cfg: Config) -> str:
    from services import daily
    conn = _conn(cfg)
    try:
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        report = daily.run_full(cfg, conn, provider, send=False)
        return daily.render_full(report)
    finally:
        conn.close()


@restricted
async def cmd_signals(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        rows = db.recent_trade_signals(conn, limit=10)
    finally:
        conn.close()
    if not rows:
        await update.message.reply_text("No trade signals yet. Try /signal_now.")
        return
    lines = ["📶 Recent trade signals:"]
    for r in rows:
        lines.append(f"• #{r['id']} [{r['mode']}] {r['ticker']} ${r['amount_usd']:,.0f} "
                     f"score {r['score']:.0f} ({r['status']}) — {r['created_at'][:16]}")
    await update.message.reply_text("\n".join(lines))


@restricted
async def cmd_signal_outcome(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = context.args
    valid = {"followed", "ignored", "result_win", "result_loss"}
    if len(args) < 2:
        await update.message.reply_text(
            "Usage: /signal_outcome SIGNAL_ID followed|ignored|result_win|result_loss "
            "[reason_code] [note]\n"
            f"reason_code (only meaningful for ignored): {', '.join(sorted(db.SKIP_REASON_CODES))}\n"
            "See /signals for IDs."
        )
        return
    try:
        signal_id = int(args[0])
    except ValueError:
        await update.message.reply_text("SIGNAL_ID must be a number (see /signals).")
        return
    outcome = args[1].lower()
    if outcome not in valid:
        await update.message.reply_text(f"Outcome must be one of: {', '.join(sorted(valid))}")
        return
    # Human Feedback Loop (v3.0): if the next word matches the fixed skip-
    # reason vocabulary, pull it out as a structured reason_code — the rest
    # (or everything, if it didn't match) stays freeform note. Optional
    # either way, matching this project's advisory-only philosophy.
    rest = args[2:]
    reason_code = rest[0] if rest and rest[0].lower() in db.SKIP_REASON_CODES else None
    note = " ".join(rest[1:] if reason_code else rest).strip() or None
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        ok = db.set_trade_signal_outcome(conn, signal_id, outcome, note, reason_code)
    finally:
        conn.close()
    if not ok:
        await update.message.reply_text(f"⚠️ Trade signal #{signal_id} not found.")
        return
    reply = f"✅ Trade signal #{signal_id} → {outcome}"
    if outcome == "ignored" and reason_code is None:
        reply += (f"\nTip: add a reason next time (e.g. /signal_outcome {signal_id} ignored "
                 "too_extended) to help spot repeating patterns.")
    await update.message.reply_text(reply)


@restricted
async def cmd_signal_calibration(update: Update, context: ContextTypes.DEFAULT_TYPE):
    from services import signal_feedback
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        report = signal_feedback.build_threshold_review(cfg, conn, persist=True)
    finally:
        conn.close()
    await update.message.reply_text(signal_feedback.render_threshold_review(report))


@restricted
async def cmd_feedback_stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Human Feedback Loop (v3.0): most common reasons a delivered signal
    was skipped."""
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        rows = db.common_skip_reasons(conn)
    finally:
        conn.close()
    if not rows:
        await update.message.reply_text(
            "No skip reasons recorded yet (/signal_outcome ID ignored REASON).")
        return
    lines = ["📋 Most common skip reasons:"]
    lines += [f"  {r['reason_code']}: {r['count']}x" for r in rows]
    await update.message.reply_text("\n".join(lines))


@restricted
async def cmd_signal_now(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    await update.message.reply_text(
        "Running the active Opportunity engine. CORE runs in its dedicated "
        "portfolio cycle; Momentum and Swing are archived."
    )
    result = await asyncio.to_thread(_run_signal_now, cfg)
    n = len(result["candidates"])
    sent = len(result["sent"])
    if result.get("error"):
        await update.message.reply_text(f"⚠️ signal-now failed: {result['error']}")
        return
    if sent:
        await update.message.reply_text(f"✅ Done — {n} candidate(s) cleared the bar, "
                                        f"{sent} sent above (see previous message(s)).")
    else:
        await update.message.reply_text(
            f"✅ Done — {n} candidate(s) cleared the bar but none were new/upgraded "
            f"(already pending) — nothing re-sent." if n else
            "✅ Done — nothing cleared the bar this run. No trade."
        )


def _run_signal_now(cfg: Config) -> dict:
    from services import routine
    conn = _conn(cfg)
    try:
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        return routine.signal_now(cfg, conn, provider, send=True)
    finally:
        conn.close()


@restricted
async def cmd_routine_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        rows = db.recent_routine_runs(conn, limit=8)
    finally:
        conn.close()
    if not rows:
        await update.message.reply_text("No routine runs yet.")
        return
    lines = ["🗓️ Recent routine runs:"]
    any_router_no_key = False
    any_pending_file_handoff = False
    for r in rows:
        ai_on = bool(r["ai_used"])
        provider = r["ai_provider"]
        ai_txt = f"ai={provider}:{r['ai_status']}" if provider else "ai=off"
        if provider in {"router", "anthropic"} and not ai_on and not cfg.is_llm_ready():
            any_router_no_key = True
        if provider == "file_handoff" and r["ai_status"] == "pending_response":
            any_pending_file_handoff = True
        lines.append(f"• {r['job_name']} [{r['status']}] {ai_txt} "
                     f"{r['candidates_count']} cand / {r['signals_generated_count']} sig / "
                     f"{r['signals_sent_count']} sent — {(r['started_at'] or '')[:16]}")
        if r["request_id"]:
            lines.append(f"   request_id={r['request_id']}")
        if r["error"]:
            lines.append(f"   ⚠️ {r['error'][:120]}")
    if any_router_no_key:
        lines.append("\nCentral LLM router is unavailable; runs use rule-based fallback.")
    if any_pending_file_handoff:
        lines.append("\nℹ️ file_handoff request(s) awaiting a response — no external agent has "
                     "answered yet. Run /signal_now again later, or `llm-apply latest` once "
                     "a response file exists.")
    await update.message.reply_text("\n".join(lines))


def _chunks(text: str, size: int):
    for i in range(0, len(text), size):
        yield text[i:i + size]


@restricted
async def cmd_holdings(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _reply_holdings(update, context, mode=None)


@restricted
async def cmd_core(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await cmd_core_today(update, context)


def _core_today_report(cfg: Config) -> str:
    from services import core_ig_qs

    conn = _conn(cfg)
    try:
        db.init_db(conn)
        budget = core_ig_qs.monthly_budget_status(cfg, conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        result = core_ig_qs.run_shadow(
            cfg, conn, provider, research=False, available_usd=budget["remaining_usd"],
        )
        result["monthly_budget_status"] = budget
        return core_ig_qs.render_daily_accumulation_status(cfg, result)
    finally:
        conn.close()


@restricted
async def cmd_core_today(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    try:
        report = await asyncio.to_thread(_core_today_report, cfg)
    except Exception:
        log.exception("CORE on-demand review failed")
        await update.message.reply_text(
            "CORE review is temporarily unavailable. No purchase was recorded."
        )
        return
    for part in _chunks(report, 3900):
        await update.message.reply_text(part)


@restricted
async def cmd_core_bought(update: Update, context: ContextTypes.DEFAULT_TYPE):
    from services import core_ig_qs
    from services import core_budget

    cfg: Config = context.application.bot_data["cfg"]
    probe = _conn(cfg)
    try:
        budget_active = core_budget.configured(probe)
    finally:
        probe.close()
    if budget_active:
        await _core_budget_command(update, context, "bought")
        return

    if len(context.args) < 3:
        await update.message.reply_text(
            "After a completed broker trade: /core_bought TICKER EXECUTED_PRICE DOLLARS_SPENT\n"
            "Example: /core_bought VTV 218.12 25.00. This records a fill; it never places an order."
        )
        return
    try:
        ticker = context.args[0].upper()
        price, amount = map(float, context.args[1:3])
        cfg: Config = context.application.bot_data["cfg"]
        source_id = f"telegram:{update.effective_chat.id}:{update.message.message_id}"
        conn = _conn(cfg)
        try:
            result = core_ig_qs.record_manual_fill(
                cfg, conn, ticker, price, amount, source_id,
            )
        finally:
            conn.close()
    except ValueError as exc:
        await update.message.reply_text(f"CORE fill rejected: {exc}")
        return
    except Exception:
        log.exception("CORE manual fill recording failed")
        await update.message.reply_text(
            "CORE fill was not confirmed. Check /core_today before retrying."
        )
        return
    budget = result["monthly_budget"]
    label = "Already recorded" if result["duplicate"] else "Recorded broker fill"
    await update.message.reply_text(
        f"{label}: {ticker} +{result['quantity_delta']:.8f} shares, "
        f"${result['estimated_purchase_cost_usd']:.2f}.\n"
        f"CORE monthly: ${budget['reconciled_spent_usd']:.2f} recorded / "
        f"${budget['approved_usd']:.2f}; ${budget['remaining_usd']:.2f} uncommitted.\n"
        "No order was placed by the system. Use /core_today for the updated review."
    )


def _core_budget_authorized(update, cfg):
    user = getattr(update, "effective_user", None)
    user_id = getattr(user, "id", None)
    allowed = (cfg.strategy.get("core_ig_qs", {}).get("intelligence", {}) or {}).get("authorized_telegram_user_ids", [])
    return bool(user_id is not None and (user_id in allowed or (
        cfg.allowed_chat_id is not None and cfg.allowed_chat_id > 0
        and update.effective_chat.id == cfg.allowed_chat_id == user_id)))


def _core_confirmation_refresh(cfg):
    from services import core_intelligence
    return core_intelligence.run_job(cfg, "core_manual_confirmation", send=True)


def _core_one_click_confirm(cfg, identity):
    from services import core_budget, core_telegram
    conn = _conn(cfg)
    try:
        return core_budget.one_click_purchase(cfg, conn, identity)
    finally:
        try:
            core_telegram.flush_invalidations(cfg, conn)
        finally:
            conn.close()


def _core_recommendation_maintenance(cfg, previous_state):
    from services import core_budget, core_intelligence as ci, core_telegram
    conn = _conn(cfg)
    point = ci.stamp()
    details = {'llm_calls': 0, 'automatic_orders': 0}
    state = None
    status = 'SUCCESS_NO_CHANGE'
    try:
        core_budget.ensure_schema(conn)
        details['expired_recommendations'] = conn.execute("SELECT COUNT(*) FROM core_budget_recommendations WHERE status='PENDING' AND expires_at<=?", (point,)).fetchone()[0]
        ci.write(conn, lambda c: core_budget._expire(c, datetime.now(timezone.utc)))
        if details['expired_recommendations']:
            status = 'SUCCESS_WITH_CHANGES'
        state = ci.recommendation_state_hash(cfg, conn)
        if state != previous_state:
            details['revalidation'] = ci.revalidate_recommendations(cfg, conn)
            state = ci.recommendation_state_hash(cfg, conn)
            status = 'SUCCESS_WITH_CHANGES' if any(not r['valid'] for r in details['revalidation']['reviews']) else status
            if details['revalidation']['status'] != 'OK':
                status = 'PARTIAL'
                state = None  # bounded next natural maintenance run retries a failed provider.
        details['telegram'] = core_telegram.flush_invalidations(cfg, conn)
        if details['telegram']['sent'] and status == 'SUCCESS_NO_CHANGE':
            status = 'SUCCESS_WITH_CHANGES'
    except ValueError as exc:
        status, state = 'SKIPPED_VALID_REASON', None
        details['reason'] = str(exc)[:200]
    except Exception as exc:
        status, state = 'FAILED', None
        details['error'] = type(exc).__name__
    finally:
        ci.ensure_schema(conn)
        ci.write(conn, lambda c: c.execute('INSERT INTO core_intelligence_runs(job_name,started_at,finished_at,status,policy_version,details_json) VALUES(?,?,?,?,?,?)',
            ('core_recommendation_maintenance', point, ci.stamp(), status, ci.POLICY_VERSION, json.dumps(details))))
        conn.close()
    return state


async def core_recommendation_maintenance(context):
    cfg = context.application.bot_data['cfg']
    context.job.data['state'] = await asyncio.to_thread(_core_recommendation_maintenance, cfg, context.job.data.get('state'))


async def _core_safe_refresh(cfg):
    try:
        await asyncio.to_thread(_core_confirmation_refresh, cfg)
    except Exception:
        log.exception("CORE confirmation persisted; scheduled refresh will retry")


async def core_inline_callback(update, context):
    from services import core_budget as budget, core_telegram as controls
    from services.core_intelligence import write
    cfg = context.application.bot_data["cfg"]
    query = update.callback_query
    if update.effective_chat.id != cfg.allowed_chat_id or not _core_budget_authorized(update, cfg):
        await query.answer("Нет доступа", show_alert=True)
        return
    conn = _conn(cfg)
    refresh = False
    try:
        controls.ensure_schema(conn)
        _, action, identity = query.data.split(":", 2)
        if action == "test":
            row = conn.execute("SELECT * FROM core_telegram_callback_tests WHERE nonce=?", (identity,)).fetchone()
            if not row or row['chat_id'] != update.effective_chat.id or row['message_id'] != query.message.message_id or row['expires_at'] <= budget.stamp():
                raise ValueError("TEST expired or unrecognized")
            write(conn, lambda c: c.execute("UPDATE core_telegram_callback_tests SET received_at=?,user_id=? WHERE nonce=? AND received_at IS NULL",
                (budget.stamp(), update.effective_user.id, identity)))
            await query.answer("TEST прошел; учет не изменен")
            await query.edit_message_text("TEST | CORE: авторизованная кнопка работает. Покупок и списаний нет.")
            return
        rec = controls.validate_binding(conn, identity, update.effective_chat.id, query.message.message_id)
        if action == "buy":
            result = await asyncio.to_thread(_core_one_click_confirm, cfg, identity)
            refresh = not result['duplicate']
            await query.answer("Уже записано" if result['duplicate'] else "Покупка записана")
            text = controls.confirmation_text(conn, result['purchase_id'])
            await query.edit_message_text(text, reply_markup=InlineKeyboardMarkup.de_json(controls.buttons(identity, confirmed=True), context.bot))
        elif action == "cancel":
            if rec['status'] == 'CONFIRMED':
                await query.answer("Покупка уже записана. CANCEL не является продажей.", show_alert=True)
                return
            state = budget.cancel(conn, identity)
            await query.answer("Рекомендация отменена")
            await query.edit_message_text(f"CORE | CANCEL\n{rec['ticker']}: рекомендация закрыта. Покупки нет.\nСвободный бюджет: ${state['uncommitted_usd']:.2f}")
        elif action == "correct":
            row = conn.execute("SELECT id FROM core_budget_purchases WHERE recommendation_id=? AND corrected_from IS NULL", (identity,)).fetchone()
            if not row:
                raise ValueError("No confirmed purchase to correct")
            purchase = budget.latest_purchase(conn, row[0])
            await query.answer()
            prompt = await query.message.reply_text("Введите фактическую цену одним числом. Можно: price=102.50 qty=0.25 amount=25 date=2026-10-15 fees=0.\nСумма — стоимость акций до комиссии. Ответьте на это сообщение.", reply_markup=ForceReply(selective=True))
            write(conn, lambda c: c.execute("INSERT INTO core_telegram_corrections VALUES(?,?,?,?,?,'PENDING')",
                (update.effective_chat.id, update.effective_user.id, prompt.message_id, purchase['id'],
                 budget.stamp(datetime.now(timezone.utc) + timedelta(minutes=30)))))
        else:
            raise ValueError("Unknown action")
    except (ValueError, TypeError) as exc:
        await query.answer(str(exc)[:180], show_alert=True)
    except Exception:
        log.exception("CORE callback failed; durable state must be checked before retry")
        await query.answer("Проверьте /core_budget. Повтор не списывает дважды.", show_alert=True)
    finally:
        conn.close()
    if refresh:
        await _core_safe_refresh(cfg)


async def core_correction_reply(update, context):
    from services import core_budget as budget, core_telegram as controls
    from services.core_intelligence import write
    cfg = context.application.bot_data["cfg"]
    if update.effective_chat.id != cfg.allowed_chat_id or not _core_budget_authorized(update, cfg) or not update.message.reply_to_message:
        return
    conn = _conn(cfg)
    result = None
    try:
        controls.ensure_schema(conn)
        prompt = conn.execute("SELECT * FROM core_telegram_corrections WHERE chat_id=? AND user_id=? AND prompt_id=?",
            (update.effective_chat.id, update.effective_user.id, update.message.reply_to_message.message_id)).fetchone()
        if not prompt:
            return
        if prompt['status'] == 'COMPLETED':
            await update.message.reply_text(controls.confirmation_text(conn, prompt['purchase_id']))
            return
        if prompt['status'] != 'PENDING' or prompt['expires_at'] <= budget.stamp():
            raise ValueError("Correction request expired or already used")
        purchase = dict(conn.execute("SELECT * FROM core_budget_purchases WHERE id=?", (prompt['purchase_id'],)).fetchone())
        parts = update.message.text.split()
        opts = {'price': parts[0]} if len(parts) == 1 and '=' not in parts[0] else dict(p.split('=', 1) for p in parts)
        if set(opts) - {'price','qty','amount','date','fees'} or not {'price','qty'} & set(opts):
            raise ValueError("Use a price or qty and optional amount/date/fees")
        amount = float(opts.get('amount', purchase['amount_cents'] / 100))
        quantity = float(opts['qty']) if 'qty' in opts else None
        price = float(opts['price']) if 'price' in opts else amount / quantity
        result = budget.confirm_purchase(cfg, conn, purchase['ticker'], amount, price,
            opts.get('date', purchase['execution_date']), f"CORE-CORRECTION:{update.effective_chat.id}:{prompt['prompt_id']}",
            fees=opts.get('fees'), quantity=quantity, correction_of=purchase['id'])
        write(conn, lambda c: c.execute("UPDATE core_telegram_corrections SET status='COMPLETED' WHERE chat_id=? AND user_id=? AND prompt_id=?",
            (prompt['chat_id'], prompt['user_id'], prompt['prompt_id'])))
        await update.message.reply_text(controls.confirmation_text(conn, result['purchase_id']))
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        await update.message.reply_text(f"Не записано: {exc}")
    finally:
        conn.close()
    if result and not result['duplicate']:
        await _core_safe_refresh(cfg)


async def _core_budget_command(update, context, command):
    from services import core_budget
    cfg = context.application.bot_data["cfg"]
    if not _core_budget_authorized(update, cfg):
        await update.message.reply_text("CORE budget changes require the configured authorized user in a private chat, or an explicit user allowlist.")
        return
    args = list(context.args)
    option_pairs = [item.split("=", 1) for item in args if "=" in item]
    allowed_options = {"budget": {"month"}, "add": {"month"},
                       "confirm": {"date", "fees", "qty", "ref"},
                       "bought": {"date", "fees", "qty", "ref"},
                       "correct": {"date", "fees", "qty", "ref"}}
    if (any(key not in allowed_options.get(command, set()) or not value for key, value in option_pairs)
            or len({key for key, _ in option_pairs}) != len(option_pairs)):
        await update.message.reply_text("CORE request rejected: unknown, empty or repeated command option. No purchase recorded.")
        return
    options = dict(option_pairs)
    values = [item for item in args if "=" not in item]
    operation = f"telegram-core:{update.effective_chat.id}:{update.message.message_id}"
    conn = _conn(cfg)
    confirmed = None
    try:
        core_budget.ensure_schema(conn)
        if command == "budget":
            if values:
                if len(values) != 2 or values[0].lower() != "set":
                    raise ValueError("Usage: /core_budget [set AMOUNT month=YYYY-MM]")
                budget = core_budget.set_remaining(conn, options.get("month", core_budget.month_of()), values[1], operation,
                                                    source="authorized Telegram user")
            else:
                budget = core_budget.status(conn)
            message = core_budget.render_status(budget)
        elif command == "add":
            if len(values) != 1:
                raise ValueError("Usage: /core_add AMOUNT [month=YYYY-MM]")
            message = core_budget.render_status(core_budget.add_contribution(conn, values[0], operation,
                         month=options.get("month"), source="authorized Telegram user"))
        elif command == "skip":
            if len(values) != 1:
                raise ValueError("Usage: /core_skip RECOMMENDATION_ID")
            message = "Recommendation skipped; no purchase recorded.\n" + core_budget.render_status(core_budget.cancel(conn, values[0]))
        elif command == "why":
            if len(values) != 1:
                raise ValueError("Usage: /core_why RECOMMENDATION_ID")
            row = conn.execute("SELECT decision_json,status FROM core_budget_recommendations WHERE id=?", (values[0],)).fetchone()
            if not row:
                raise ValueError("Unknown recommendation ID")
            d = json.loads(row[0])
            message = (f"CORE {d['ticker']} | {row['status']}\n{d.get('why_now')}\n"
                       f"Thesis: {d.get('thesis_status')}; valuation: {d.get('valuation_state')}\n"
                       f"Data: {d.get('price_as_of')}; card {d.get('card_id')}\n"
                       "Manual execution only. A reference price is not your fill.")
        elif command == "portfolio":
            message = core_budget.render_portfolio(cfg, conn)
        elif command in {"confirm", "bought", "correct"}:
            if len(values) != 3 or "date" not in options:
                raise ValueError("Actual fill details required: /core_confirm ID AMOUNT PRICE date=YYYY-MM-DD [fees=0] [qty=...] [ref=...]\nDirect fill: /core_bought TICKER PRICE AMOUNT date=YYYY-MM-DD. No fill inferred.")
            related, correction = None, None
            if command == "bought":
                ticker, price, amount = values[0].upper(), float(values[1]), values[2]
            else:
                table = "core_budget_purchases" if command == "correct" else "core_budget_recommendations"
                row = conn.execute(f"SELECT ticker FROM {table} WHERE id=?", (values[0],)).fetchone()
                if not row:
                    raise ValueError("Unknown purchase/recommendation ID")
                ticker, amount, price = row[0], values[1], float(values[2])
                related = values[0] if command == "confirm" else None
                correction = values[0] if command == "correct" else None
            confirmed = core_budget.confirm_purchase(cfg, conn, ticker, amount, price, options["date"], operation,
                fees=options.get("fees"), quantity=float(options["qty"]) if "qty" in options else None,
                recommendation_id=related, correction_of=correction, trade_reference=options.get("ref"))
            message = (f"{'Already recorded' if confirmed['duplicate'] else 'USER-CONFIRMED purchase/correction'}: {ticker}\n"
                       f"Purchase ID: {confirmed['purchase_id']}\n" + core_budget.render_status(confirmed["monthly_budget"]) +
                       "\nNo order placed by this system. Execution is user-reported, not broker-verified.")
        else:
            raise ValueError("Unknown CORE command")
    except (ValueError, TypeError) as exc:
        await update.message.reply_text(f"CORE request rejected: {exc}")
        return
    except Exception:
        log.exception("CORE budget operation failed")
        await update.message.reply_text("CORE operation unavailable. Check /core_budget before retrying; no inferred purchase.")
        return
    finally:
        conn.close()
    await update.message.reply_text(message)
    if confirmed and not confirmed["duplicate"]:
        try:
            result = await asyncio.to_thread(_core_confirmation_refresh, cfg)
            await update.message.reply_text(f"Updated accumulation/risk cycle: {result.get('status')}. Use /core_today for the plan.")
        except Exception:
            log.exception("CORE purchase recorded; follow-up plan unavailable")
            await update.message.reply_text("Purchase is recorded; refreshed plan is temporarily unavailable and will be reviewed on schedule.")


@restricted
async def cmd_core_budget(update, context):
    await _core_budget_command(update, context, "budget")


@restricted
async def cmd_core_add(update, context):
    await _core_budget_command(update, context, "add")


@restricted
async def cmd_core_confirm(update, context):
    await _core_budget_command(update, context, "confirm")


@restricted
async def cmd_core_skip(update, context):
    await _core_budget_command(update, context, "skip")


@restricted
async def cmd_core_why(update, context):
    await _core_budget_command(update, context, "why")


@restricted
async def cmd_core_portfolio(update, context):
    await _core_budget_command(update, context, "portfolio")


@restricted
async def cmd_core_correct(update, context):
    await _core_budget_command(update, context, "correct")


@restricted
async def cmd_core_queue(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        await update.message.reply_text(core_portfolio_manager.render_queue(conn))
    finally:
        conn.close()


@restricted
async def cmd_core_detail(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /core_detail TICKER")
        return
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        await update.message.reply_text(
            core_portfolio_manager.render_detail(conn, context.args[0])
        )
    finally:
        conn.close()


@restricted
async def cmd_core_plan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        await update.message.reply_text(core_portfolio_manager.render_plan(cfg, conn))
    finally:
        conn.close()


@restricted
async def cmd_core_reject(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /core_reject TICKER [keep|cancel]")
        return
    ticker = context.args[0].upper()
    cancel = len(context.args) > 1 and context.args[1].lower() == "cancel"
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        changed = db.reject_core_recommendation(conn, ticker, cancel_queue=cancel)
        if not changed:
            await update.message.reply_text(f"No active CORE recommendation for {ticker}.")
            return
        queue_action = "cancelled" if cancel else "kept for later review"
        await update.message.reply_text(
            f"{ticker} recommendation rejected; queue {queue_action}. No position changed."
        )
    finally:
        conn.close()


@restricted
async def cmd_spec(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _reply_holdings(update, context, mode="speculative")


async def _reply_holdings(update, context, mode):
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        if core_ig_qs.enabled(cfg) and mode is None:
            rows = core_ig_qs.active_portfolio_holdings(cfg, conn)
        elif mode == "core" and core_ig_qs.enabled(cfg):
            rows = core_ig_qs.active_core_holdings(cfg, conn)
        else:
            rows = db.get_holdings(conn, mode=mode, include_zero=False)
        if not rows:
            await update.message.reply_text("No open positions.")
            return
        lines = [f"Holdings{f' [{mode}]' if mode else ''}:"]
        for r in rows:
            lines.append(
                f"• {r['ticker']} [{r['sector'] or '?'}] {r['mode']} — "
                f"{r['quantity']:g} @ {r['avg_price']:g} (cost ${r['quantity']*r['avg_price']:,.0f})"
            )
        await update.message.reply_text("\n".join(lines))
    finally:
        conn.close()


@restricted
async def cmd_sector(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    if not context.args:
        await update.message.reply_text("Usage: /sector SECTOR_NAME")
        return
    sector = context.args[0]
    target = cfg.target_allocations.get(sector)
    if target is None:
        await update.message.reply_text(
            "Unknown sector. One of:\n" + ", ".join(cfg.target_allocations)
        )
        return
    conn = _conn(cfg)
    try:
        row = conn.execute(
            "SELECT payload_json FROM daily_reports ORDER BY report_date DESC LIMIT 1"
        ).fetchone()
        actual_line = ""
        if row:
            rep = json.loads(row["payload_json"])
            sw = next((s for s in rep["sector_weights"] if s["sector"] == sector), None)
            if sw:
                actual_line = (f"\nActual: {sw['actual_pct']:.1f}%  "
                               f"(Δ {sw['delta']:+.1f}, {sw['status']})")
        entry = cfg.watchlist.get(sector, {})
        etfs = ", ".join(entry.get("etfs", []) or []) or "—"
        stocks = ", ".join(entry.get("stocks", []) or []) or "—"
        await update.message.reply_text(
            f"📁 {sector}\nTarget: {target}%{actual_line}\n\nETFs: {etfs}\nStocks: {stocks}"
        )
    finally:
        conn.close()


@restricted
async def cmd_alerts(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        rows = db.recent_alerts(conn, limit=10)
        portfolio_rows = db.recent_portfolio_alerts(conn, limit=10)
        if core_ig_qs.enabled(cfg):
            rows = [row for row in rows if str(row["mode"] or "").lower() != "core"]
            retired_categories = {
                "ADD_FROM_QUEUE", "ADD_REVIEW", "QUEUE_READY",
                "QUEUE_PENDING_REVIEW", "REBALANCE_REVIEW", "PAUSE_DCA",
                "CORE_STEWARD", "THESIS_REVIEW", "PORTFOLIO_ALERT",
            }
            portfolio_rows = [
                row for row in portfolio_rows
                if str(row["status"] or "").upper() == "OPEN"
                and str(row["category"] or "").upper() not in retired_categories
            ]
        if not rows and not portfolio_rows:
            await update.message.reply_text("No alerts yet.")
            return
        lines = ["Recent alerts:"]
        for r in portfolio_rows:
            target = r["ticker"] or r["sector"] or ""
            lines.append(
                f"• [GUARDIAN #{r['id']}] [{r['severity']}] "
                f"{r['category']} {target} — {r['title']}"
            )
        for r in rows:
            lines.append(
                f"• #{r['id']} [{r['mode']}] {r['alert_type']} "
                f"{r['ticker'] or ''} — {r['message']} ({r['outcome']})"
            )
        await update.message.reply_text("\n".join(lines))
    finally:
        conn.close()


@restricted
async def cmd_outcome(update: Update, context: ContextTypes.DEFAULT_TYPE):
    a = context.args
    valid = {"pending", "followed", "ignored", "result_win", "result_loss"}
    if len(a) < 2:
        await update.message.reply_text(
            "Usage: /outcome ALERT_ID pending|followed|ignored|result_win|result_loss\n"
            "See /alerts for IDs."
        )
        return
    try:
        alert_id = int(a[0])
    except ValueError:
        await update.message.reply_text("ALERT_ID must be a number (see /alerts).")
        return
    outcome = a[1].lower()
    if outcome not in valid:
        await update.message.reply_text(f"Outcome must be one of: {', '.join(sorted(valid))}")
        return
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        ok = db.set_alert_outcome(conn, alert_id, outcome)
    finally:
        conn.close()
    if not ok:
        await update.message.reply_text(f"⚠️ Alert #{alert_id} not found.")
        return
    await update.message.reply_text(f"✅ Alert #{alert_id} → {outcome}")


@restricted
async def cmd_cash(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    a = context.args
    conn = _conn(cfg)
    try:
        if core_ig_qs.enabled(cfg):
            text = (
                "Active IG-QS cash balance is UNKNOWN in the reconciled position snapshot. "
                "The legacy cash ledger is historical and does not affect active CORE decisions."
            )
            if a:
                text += " Legacy deposit/withdraw is disabled for the active strategy."
            await update.message.reply_text(text)
            return
        if not a:
            bal = db.cash_balance(conn)
            rows = db.cash_ledger_recent(conn, limit=10)
            lines = [f"💵 Cash/gold reserve balance: ${bal:,.2f}"]
            if rows:
                lines.append("\nRecent:")
                for r in rows:
                    sign = "+" if r["action"] == "deposit" else "-"
                    lines.append(f"• {r['executed_at'][:10]} {sign}${r['amount']:,.2f} "
                                f"{r['note'] or ''}".rstrip())
            else:
                lines.append("No transactions yet — /cash deposit AMOUNT [NOTE...]")
            await update.message.reply_text("\n".join(lines))
            return
        action = a[0].lower()
        if action not in ("deposit", "withdraw") or len(a) < 2:
            await update.message.reply_text("Usage: /cash [deposit|withdraw AMOUNT [NOTE...]]")
            return
        try:
            amount = float(a[1])
        except ValueError:
            await update.message.reply_text("AMOUNT must be a number.")
            return
        if amount <= 0:
            await update.message.reply_text("AMOUNT must be > 0.")
            return
        note = " ".join(a[2:]) if len(a) > 2 else None
        db.record_cash(conn, action, amount, note=note)
        bal = db.cash_balance(conn)
        await update.message.reply_text(
            f"✅ {action.capitalize()}ed ${amount:,.2f}. New balance: ${bal:,.2f}"
        )
    finally:
        conn.close()


@restricted
async def cmd_opportunities(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        row = conn.execute(
            "SELECT payload_json FROM daily_reports ORDER BY report_date DESC LIMIT 1"
        ).fetchone()
    finally:
        conn.close()
    if not row:
        await update.message.reply_text("No report yet. Run /today.")
        return
    opps = json.loads(row["payload_json"]).get("opportunities", [])
    if not opps:
        await update.message.reply_text("No opportunity candidates in the last run.")
        return
    lines = ["💡 Opportunities (last run):"]
    for o in opps[:10]:
        tag = " 🐋" if o.get("institutional") else ""
        lines.append(f"• {o['ticker']} [{o['sector']}] {o['score']:.0f} {o['type']}{tag}")
    await update.message.reply_text("\n".join(lines))


@restricted
async def cmd_news(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        rows = db.recent_news(conn, limit=15)
    finally:
        conn.close()
    if not rows:
        await update.message.reply_text("No stored news yet. Run /today.")
        return
    lines = ["📰 Top news (last run):"]
    for r in rows:
        lines.append(f"• [{r['relevance']:.1f}] {r['sentiment']} {r['ticker']}: {r['headline'][:80]}")
    await update.message.reply_text("\n".join(lines))


@restricted
async def cmd_journal(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    if context.args and context.args[0].lower() == "spec":
        await _reply_post_mortem_journal(update, cfg)
        return
    conn = _conn(cfg)
    try:
        rows = conn.execute(
            "SELECT action, ticker, price, quantity, mode, executed_at "
            "FROM transactions ORDER BY id DESC LIMIT 15"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        await update.message.reply_text("No transactions logged yet.")
        return
    lines = ["📒 Journal (recent):"]
    for r in rows:
        lines.append(f"• {r['executed_at'][:10]} {r['action']} {r['quantity']:g} "
                     f"{r['ticker']} @ {r['price']:g} [{r['mode']}]")
    lines.append("")
    lines.append("Use /journal spec for persisted post-mortem lessons.")
    await update.message.reply_text("\n".join(lines))


@restricted
async def cmd_attribution(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Decision Attribution Engine (v3.0): per-pipeline-stage score/
    confidence trail for one signal, e.g. /attribution IONQ speculative."""
    cfg: Config = context.application.bot_data["cfg"]
    if len(context.args) < 2:
        await update.message.reply_text("Usage: /attribution TICKER core|opportunity|speculative")
        return
    ticker, mode = context.args[0].upper(), context.args[1].lower()
    if mode not in {"core", "opportunity", "speculative"}:
        await update.message.reply_text("Mode must be core, opportunity, or speculative.")
        return
    from services import agent_storage
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        rows = agent_storage.attribution_trail(conn, ticker, mode)
    finally:
        conn.close()
    if not rows:
        await update.message.reply_text(f"No decision attribution recorded yet for {ticker} [{mode}].")
        return
    lines = [f"🔍 Decision attribution — {ticker} [{mode}]:"]
    for r in rows:
        score = (f"{r['score_before']:.0f}→{r['score_after']:.0f}"
                if r["score_before"] is not None and r["score_after"] is not None else "-")
        lines.append(f"{r['sequence_order']}. {r['agent_name']}: {score} {r['decision_effect'] or ''}")
        if r["reason"]:
            lines.append(f"   {r['reason']}")
    await update.message.reply_text("\n".join(lines))


@restricted
async def cmd_replay(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Trade Replay Engine (v3.0): 1h/24h/7d price checkpoint trail for the
    most recently delivered signal on a ticker, e.g. /replay ARWR."""
    cfg: Config = context.application.bot_data["cfg"]
    if not context.args:
        await update.message.reply_text("Usage: /replay TICKER [core|opportunity|speculative]")
        return
    ticker = context.args[0].upper()
    mode = context.args[1].lower() if len(context.args) > 1 else None
    from services import trade_replay
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        row = db.latest_trade_signal_for_ticker(conn, ticker, mode)
        if row is None:
            await update.message.reply_text(f"No trade signal recorded yet for {ticker}.")
            return
        if not row["sent_to_telegram"]:
            await update.message.reply_text(
                f"Latest {ticker} signal (#{row['id']}) was never delivered — nothing to replay.")
            return
        text = trade_replay.render_summary(row["id"], ticker, conn)
    finally:
        conn.close()
    await update.message.reply_text("\U0001F4C8 " + text)


@restricted
async def cmd_analytics(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Strategy Analytics Dashboard (v3.0): setup/regime win-rates, average
    agent impact, and common skip reasons in one view."""
    from services import analytics_dashboard
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        dashboard = analytics_dashboard.build_dashboard(conn)
    finally:
        conn.close()
    await update.message.reply_text(analytics_dashboard.render_dashboard(dashboard))


async def _reply_post_mortem_journal(update: Update, cfg: Config) -> None:
    from services import agent_storage
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        rows = agent_storage.recent_post_mortems(conn, limit=10)
    finally:
        conn.close()
    if not rows:
        await update.message.reply_text(
            "No post-mortems recorded yet. Run /post_mortem TICKER on a closed "
            "speculative idea, or close one with /sold (auto-triggers it)."
        )
        return
    lines = ["📒 SPEC Trade Journal (recent post-mortems):"]
    for r in rows:
        lines.append(
            f"• {r['created_at'][:10]} {r['ticker']} — entry: {r['entry_quality']}, "
            f"catalyst: {r['catalyst_assessment']}, exit: {r['exit_quality']}"
        )
        if r["outcome_summary"]:
            lines.append(f"  {r['outcome_summary']}")
        if r["lessons"]:
            lines.append(f"  Lesson: {r['lessons'][0]}")
    await update.message.reply_text("\n".join(lines)[:3900])


@restricted
async def cmd_weekly(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _reply_report(update, context, "weekly")


@restricted
async def cmd_monthly(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _reply_report(update, context, "monthly")


async def _reply_report(update, context, kind: str):
    cfg: Config = context.application.bot_data["cfg"]
    from services import reports
    conn = _conn(cfg)
    try:
        if kind == "monthly":
            text = reports.render_monthly(reports.monthly_report(conn, cfg))
        else:
            text = reports.render_weekly(reports.weekly_report(conn, cfg))
    finally:
        conn.close()
    for chunk in _chunks(text, 3900):
        await update.message.reply_text(chunk)


@restricted
async def cmd_macro(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    from services import risk_manager

    action = context.args[0].lower() if context.args else None
    conn = _conn(cfg)
    try:
        if action in ("on", "off"):
            db.set_setting(conn, risk_manager.MACRO_KILL_SWITCH_SETTING_KEY,
                           "active" if action == "on" else "inactive")
            await update.message.reply_text(
                f"macro_kill_switch → {'🛑 ACTIVE' if action == 'on' else 'inactive'} "
                "(effective immediately — freezes new ai_capex_cluster buys)"
                if action == "on" else
                f"macro_kill_switch → inactive")
            return
        active = risk_manager.macro_kill_switch_active(conn, cfg.strategy)
        rows = db.macro_signals_since(conn, "2000-01-01T00:00:00", candidates_only=True)
        lines = [f"macro_kill_switch: {'🛑 ACTIVE' if active else 'inactive'}",
                f"\n{len(rows)} kill-switch candidate headline(s) on record:"]
        for r in rows[:8]:
            lines.append(f"• [{r['severity']:.1f}] [{r['channel']}] {r['headline'][:90]}")
        lines.append("\nUse /macro on or /macro off to flip.")
        await update.message.reply_text("\n".join(lines))
    finally:
        conn.close()


def _run_regime_detect(cfg: Config) -> dict:
    from services import market_regime
    provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
    return market_regime.detect(cfg, provider)


@restricted
async def cmd_regime(update: Update, context: ContextTypes.DEFAULT_TYPE):
    info = await asyncio.to_thread(_run_regime_detect, context.application.bot_data["cfg"])
    if info["status"] != "ok":
        await update.message.reply_text(
            f"Market regime unavailable ({info['status']}) — advisory only, "
            "no routine job is blocked by this."
        )
        return
    label = info["regime"].replace("_", " ").upper()
    lines = [
        f"📊 MARKET REGIME: {label}",
        f"VIX: {info['vix_price']:.1f} ({info['vix_level']})" if info["vix_price"] else
        f"VIX level: {info['vix_level']}",
        f"QQQ trend: {info['trend']}",
        f"Preferred strategy: {info['preferred_strategy']}",
    ]
    await update.message.reply_text("\n".join(lines))


@restricted
async def cmd_globalrisk(update: Update, context: ContextTypes.DEFAULT_TYPE):
    from services import global_market_risk

    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        latest = global_market_risk.latest_policy(conn, cfg)
    finally:
        conn.close()
    if latest["status"] == "NO_SNAPSHOT":
        await update.message.reply_text(
            "Global risk has no snapshot yet. Use /globalrisk_full."
        )
        return
    policy = latest["policy"]
    await update.message.reply_text(
        "🌍 GLOBAL MARKET RISK\n"
        f"Regime: {latest['market_regime']}\n"
        f"Score: {latest['global_risk_score']:.0f}/100\n"
        f"As of: {latest['created_at']}\n"
        f"CORE {float(policy.get('core_dca_multiplier', 1)):.2f}× | "
        f"OPP {float(policy.get('opportunity_size_multiplier', 1)):.2f}× | "
        f"SPEC {float(policy.get('speculative_size_multiplier', 1)):.2f}×\n"
        f"Breakouts: {policy.get('breakout_entries')}\n"
        f"Minimum cash reserve: {policy.get('minimum_cash_reserve_pct')}%\n"
        "Manual confirmation required. Automatic trades: 0."
    )


def _run_globalrisk_full(cfg: Config) -> str:
    from services import global_market_risk

    conn = _conn(cfg)
    try:
        db.init_db(conn)
        return global_market_risk.run(
            cfg, conn, report_type="manual", send=False
        )["text"]
    finally:
        conn.close()


@restricted
async def cmd_globalrisk_full(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = await asyncio.to_thread(
        _run_globalrisk_full, context.application.bot_data["cfg"]
    )
    for chunk in _chunks(text, 3900):
        await update.message.reply_text(chunk)


@restricted
async def cmd_globalrisk_history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    from services import global_market_risk

    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        rows = db.global_market_risk_snapshots(conn, limit=12)
        text = global_market_risk.render_history(rows) if rows else "No global-risk snapshots yet."
    finally:
        conn.close()
    await update.message.reply_text(text)


@restricted
async def cmd_llm_budget(update: Update, context: ContextTypes.DEFAULT_TYPE):
    from datetime import datetime, timedelta
    from services import agent_storage
    from services.llm_budget import BudgetManager
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        summary = BudgetManager(cfg, conn).summary()
        since = (datetime.now() - timedelta(hours=24)).isoformat(timespec="seconds")
        routing = agent_storage.llm_routing_metrics(conn, since_iso=since)
        provider_usage = [dict(row) for row in db.provider_usage_summary(conn, since)][:8]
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
    await update.message.reply_text(
        f"OpenRouter agents: {'ready' if cfg.is_openrouter_ready() else 'off/no key'}\n"
        f"Rolling {summary['rolling_window_hours']:.0f}h: ${summary['daily_spent_usd']:.4f} spent + "
        f"${summary['daily_reserved_usd']:.4f} reserved / ${summary['daily_budget_usd']:.2f}\n"
        f"Remaining today: ${summary['daily_remaining_usd']:.4f}\n"
        f"Month: ${summary['monthly_spent_usd']:.4f} spent + "
        f"${summary['monthly_reserved_usd']:.4f} reserved / ${summary['monthly_budget_usd']:.2f}\n"
        f"Remaining month: ${summary['monthly_remaining_usd']:.4f}\n"
        f"Operating mode: {cfg.agent_operating_mode()}\n"
        f"Independent review: {'enabled' if cfg.independent_review_enabled() else 'disabled'}\n"
        f"Router production 24h: {routing['calls']} logical calls, "
        f"${routing['cost_usd']:.4f}, "
        f"review={routing['independent_review_rate_pct']:.2f}%\n"
        + "\n".join(
            f"{row['tier']}: {row['calls']} ({row['pct']:.1f}%), "
            f"${float(row['cost_usd']):.4f}" for row in routing["tiers"]
        )
        + (("\nExternal providers 24h:\n" + "\n".join(
            f"{row['provider']}: {row['calls']} calls, {row['items']} items, {row['status']}"
            for row in provider_usage
        )) if provider_usage else "")
        + ((
            f"\nRouter shadow 24h: {routing['shadow_calls']} calls, "
            f"${routing['shadow_cost_usd']:.4f}\n"
            + "\n".join(
                f"shadow {row['tier']}: {row['calls']} ({row['pct']:.1f}%), "
                f"valid={row['valid_calls']}, ${float(row['cost_usd']):.4f}"
                for row in routing["shadow_tiers"]
            )
        ) if routing["shadow_calls"] else "")
        + (("\nWARNING: " + "; ".join(warnings)) if warnings else "")
    )


@restricted
async def cmd_agent_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    from services import agent_storage
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        rows = agent_storage.recent_agent_runs(conn, limit=8)
    finally:
        conn.close()
    if not rows:
        await update.message.reply_text("No agent runs yet.")
        return
    lines = ["Recent agent runs:"]
    for row in rows:
        target = f" {row['ticker']}[{row['mode']}]" if row['ticker'] else ""
        lines.append(f"- {row['agent_name']}{target}: {row['status']} "
                     f"schema={bool(row['schema_valid'])} fallback={bool(row['fallback_used'])} "
                     f"${float(row['cost_usd'] or 0):.5f}")
    await update.message.reply_text("\n".join(lines))


@restricted
async def cmd_agent_costs(update: Update, context: ContextTypes.DEFAULT_TYPE):
    from services import agent_storage
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        rows = agent_storage.cost_breakdown(conn, days=7)
    finally:
        conn.close()
    if not rows:
        await update.message.reply_text("No LLM usage in the last 7 days.")
        return
    lines = ["Agent costs, last 7 days:"]
    for row in rows:
        lines.append(f"- {row['agent_name']}: {row['calls']} call(s), "
                     f"${float(row['cost_usd'] or 0):.5f} [{row['model']}]")
    await update.message.reply_text("\n".join(lines))


def _run_copilot(cfg: Config, question: str) -> dict:
    from services.agents.portfolio_copilot import answer
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        return answer(cfg, conn, question)
    finally:
        conn.close()


@restricted
async def cmd_ask(update: Update, context: ContextTypes.DEFAULT_TYPE):
    from services import agents
    cfg: Config = context.application.bot_data["cfg"]
    if not agents.active(cfg, "portfolio_copilot"):
        await update.message.reply_text(
            "Portfolio Copilot is disabled in agent_system.active_agents; no LLM call was made."
        )
        return
    question = " ".join(context.args).strip()
    if not question:
        await update.message.reply_text("Usage: /ask QUESTION")
        return
    result = await asyncio.to_thread(_run_copilot, cfg, question)
    if result.get("status") != "ok":
        await update.message.reply_text(
            f"Copilot unavailable: {result.get('status', 'error')}. Rule-based system is unaffected."
        )
        return
    await update.message.reply_text(result["answer"][:3500])


def _run_spec_monitor(cfg: Config) -> dict:
    from services import agents
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        return agents.run_speculative_monitor(cfg, conn, provider, send=False)
    finally:
        conn.close()


def _run_spec_risk(cfg: Config, *, send: bool = False) -> dict:
    from services.prices import PriceProvider
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
        return speculative_risk.run_monitor(cfg, conn, provider, send=send)
    finally:
        conn.close()


@restricted
async def cmd_spec_risk(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    result = await asyncio.to_thread(_run_spec_risk, cfg, send=False)
    if result.get("status") == "no_positions":
        await update.message.reply_text("No open speculative positions with risk plans.")
        return
    conn = _conn(cfg)
    try:
        plans = db.open_speculative_risk_plans(conn)
    finally:
        conn.close()
    lines = ["SPEC RISK PLANS:"]
    for plan in plans:
        lines.append(
            f"- {plan['ticker']}: stop ${plan['active_stop_price']:.4f}; "
            f"TP1/TP2 ${plan['tp1_price']:.4f}/${plan['tp2_price']:.4f}; "
            f"time stop {plan['max_holding_until'][:16]}"
        )
    for stale in result.get("stale", []):
        lines.append(f"- {stale['ticker']}: price check skipped ({stale['reason']})")
    await update.message.reply_text("\n".join(lines)[:3900])


@restricted
async def cmd_spec_monitor(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    result = await asyncio.to_thread(_run_spec_monitor, cfg)
    if result.get("status") == "disabled":
        await update.message.reply_text(
            "Speculative Position Monitor is disabled; no LLM call was made."
        )
        return
    if result.get("status") == "no_positions":
        await update.message.reply_text("No open speculative positions.")
        return
    from services.agents.speculative_position_monitor import render_alert
    reviews = result.get("reviews", [])
    text = "\n\n".join(render_alert(review) for review in reviews) or (
        f"Monitor unavailable: {result.get('status')}. No trading action was taken."
    )
    await update.message.reply_text(text[:3900])


@restricted
async def cmd_calibration(update: Update, context: ContextTypes.DEFAULT_TYPE):
    from services import agent_storage
    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        report = agent_storage.latest_calibration_report(conn)
    finally:
        conn.close()
    if not report:
        await update.message.reply_text("No calibration report yet. No configuration was changed.")
        return
    suggestions = report.get("threshold_suggestions") or []
    lines = ["Latest calibration (report only):", report.get("summary", "")]
    lines.extend(
        f"- {item.get('config_path')}: {item.get('current_value')} -> "
        f"{item.get('suggested_value')} ({item.get('reason')})"
        for item in suggestions[:5]
    )
    lines.append("No configuration was changed automatically.")
    await update.message.reply_text("\n".join(lines)[:3900])


def _run_post_mortem(cfg: Config, ticker: str) -> dict:
    from services import agent_storage
    from services.agents.speculative_post_mortem import run
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        result = run(cfg, conn, ticker)
        if result.get("status") == "ok":
            agent_storage.save_post_mortem(
                conn, result, source_agent_run_id=result.get("agent_run_id")
            )
        return result
    finally:
        conn.close()


@restricted
async def cmd_post_mortem(update: Update, context: ContextTypes.DEFAULT_TYPE):
    from services import agents
    cfg: Config = context.application.bot_data["cfg"]
    if not agents.active(cfg, "speculative_post_mortem"):
        await update.message.reply_text(
            "Speculative Post-Mortem is disabled; no LLM call was made."
        )
        return
    if not context.args:
        await update.message.reply_text("Usage: /post_mortem TICKER")
        return
    result = await asyncio.to_thread(_run_post_mortem, cfg, context.args[0].upper())
    if result.get("status") != "ok":
        await update.message.reply_text(f"Post-mortem unavailable: {result.get('status')}.")
        return
    lessons = "; ".join(result.get("lessons") or []) or "none"
    await update.message.reply_text(
        f"POST-MORTEM {result['ticker']}\n{result['outcome_summary']}\n"
        f"Entry: {result['entry_quality']} | Catalyst: {result['catalyst_assessment']} | "
        f"Exit: {result['exit_quality']}\nLessons: {lessons}\nReport only; no settings changed."
    )


def _spec_add_warnings(cfg: Config, ticker: str, price: float, qty: float) -> list[str]:
    """§7.3/§8 limit checks when opening a speculative position (advisory)."""
    conn = _conn(cfg)
    try:
        row = conn.execute(
            "SELECT payload_json FROM daily_reports ORDER BY report_date DESC LIMIT 1"
        ).fetchone()
        book = 0.0
        if row:
            book = (json.loads(row["payload_json"]).get("portfolio", {})
                    .get("long_term_book_value") or 0.0)
        if book <= 0:                      # fallback: core cost basis
            core = (core_ig_qs.active_core_holdings(cfg, conn)
                    if core_ig_qs.enabled(cfg)
                    else db.get_holdings(conn, mode="core", include_zero=False))
            book = sum((r["quantity"] or 0) * (r["avg_price"] or 0) for r in core)
        specs = db.get_holdings(conn, mode="speculative", include_zero=False)
        spec_value = sum((r["quantity"] or 0) * (r["avg_price"] or 0) for r in specs)
        return speculative.check_add(book, len(specs), spec_value, price * qty,
                                     high_conviction=False, spec_cfg=cfg.speculative_cfg)
    finally:
        conn.close()


# --- journal ----------------------------------------------------------------
def _extract_sector_override(args: list[str]) -> tuple[list[str], str | None]:
    """Pull an optional `sector=XXX` token out of a command's args (order-
    independent) so it doesn't collide with the existing [BROKER] [NOTE...]
    positional convention."""
    remaining, sector = [], None
    for tok in args:
        if tok.lower().startswith("sector="):
            sector = tok.split("=", 1)[1].strip().lower()
        else:
            remaining.append(tok)
    return remaining, sector


def _extract_source_override(args: list[str]) -> tuple[list[str], str | None]:
    """Pull an optional `source=cash|broker` token out of /bought's args —
    see the "Cash model" note on `db.record_buy`. Determines whether this buy
    also withdraws from the tracked cash_gold_reserve ledger."""
    remaining, source = [], None
    for tok in args:
        if tok.lower().startswith("source="):
            source = tok.split("=", 1)[1].strip().lower()
        else:
            remaining.append(tok)
    return remaining, source


def _extract_mode_override(args: list[str]) -> tuple[list[str], str | None]:
    """Pull an optional `mode=core|opportunity|speculative` token out of
    /bought's args. Explicit mode always wins over the sector-derived default
    (quantum_speculative sector -> speculative, else core) — this is what
    lets an OPPORTUNITY-lane trade signal actually get recorded as an
    opportunity buy instead of silently landing in 'core'."""
    remaining, mode = [], None
    for tok in args:
        if tok.lower().startswith("mode="):
            mode = tok.split("=", 1)[1].strip().lower()
        else:
            remaining.append(tok)
    return remaining, mode


@restricted
async def cmd_bought(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    a, sector_override = _extract_sector_override(context.args)
    a, source_override = _extract_source_override(a)
    a, mode_override = _extract_mode_override(a)
    from services import core_budget
    probe = _conn(cfg)
    try:
        budget_active = core_budget.configured(probe)
    finally:
        probe.close()
    if (budget_active and a and a[0].upper() in set(core_ig_qs.validate(cfg)) | set(core_ig_qs.EXPOSURE_PROXIES)
            and mode_override in (None, "core")):
        await update.message.reply_text("Current CORE purchases use /core_bought TICKER PRICE AMOUNT date=YYYY-MM-DD [fees=0] [qty=...]. No legacy transaction or budget deduction was inferred.")
        return
    if len(a) < 3:
        await update.message.reply_text(
            "Usage: /bought TICKER PRICE AMOUNT [BROKER] [NOTE...] [sector=SECTOR] "
            "[source=cash|broker] [mode=core|opportunity|speculative]\n"
            "AMOUNT is dollars spent, not share count — quantity is computed as AMOUNT/PRICE."
        )
        return
    if mode_override and mode_override not in ("core", "opportunity", "speculative"):
        await update.message.reply_text(
            "mode must be 'core', 'opportunity' or 'speculative'."
        )
        return
    try:
        ticker, price, amount = a[0].upper(), float(a[1]), float(a[2])
    except ValueError:
        await update.message.reply_text("PRICE and AMOUNT must be numbers.")
        return
    if price <= 0:
        await update.message.reply_text("PRICE must be > 0.")
        return
    if amount <= 0:
        await update.message.reply_text("AMOUNT must be > 0.")
        return
    source = source_override or "broker"
    if source not in ("broker", "cash"):
        await update.message.reply_text("source must be 'cash' or 'broker'.")
        return
    broker = a[3] if len(a) > 3 else None
    note = " ".join(a[4:]) if len(a) > 4 else None
    quantity = amount / price

    token_sector = tokenized_assets.sector_for(cfg, ticker)
    mexc_sector = "mexc_stock_futures" if cfg.is_mexc_stock_future(ticker) else None
    if sector_override:
        sector = sector_override
        if (sector not in cfg.target_allocations and sector not in cfg.watchlist
                and sector != token_sector and sector != mexc_sector):
            await update.message.reply_text(
                "Unknown sector '" + sector + "'. One of:\n"
                + ", ".join(sorted(cfg.target_allocations))
            )
            return
    elif token_sector:
        sector = token_sector
    elif mexc_sector:
        sector = mexc_sector
    else:
        conn_check = _conn(cfg)
        try:
            sector, candidates = cfg.resolve_sector(ticker, conn=conn_check)
        finally:
            conn_check.close()
        if sector is None and candidates:
            await update.message.reply_text(
                f"⚠️ {ticker} matches multiple sectors: {', '.join(candidates)}.\n"
                f"Specify which one, e.g.:\n"
                f"/bought {ticker} {price:g} {amount:g} sector={candidates[0]}"
            )
            return
    token_mode = tokenized_assets.mode_for(cfg, ticker)
    market_mode = cfg.speculative_market_mode(ticker)
    mode = mode_override or token_mode or market_mode or (
        "speculative" if sector in {"quantum_speculative", "crude_oil_speculative", "mexc_stock_futures"} else "core"
    )
    token_error = tokenized_assets.manual_trade_error(cfg, ticker)
    if token_error:
        await update.message.reply_text(f"⚠️ {token_error}")
        return
    if token_mode and mode != "speculative":
        await update.message.reply_text(f"⚠️ {ticker} is restricted to mode=speculative.")
        return
    if mexc_sector and mode != "speculative":
        await update.message.reply_text(f"⚠️ {ticker} is restricted to mode=speculative.")
        return
    core_policy = cfg.strategy.get("core_eligibility", {})
    core_excluded = {str(value).upper() for value in core_policy.get("excluded_tickers", [])}
    core_overrides = {str(value).upper()
                      for value in core_policy.get("non_earnings_override_tickers", [])}
    if mode == "core" and ticker in core_excluded and ticker not in core_overrides:
        await update.message.reply_text(
            f"{ticker} is blocked from CORE by strategy policy. Record it as "
            "mode=opportunity or mode=speculative after your manual decision."
        )
        return

    # §7.3/§8 speculative limit warnings — advisory, recorded anyway (manual confirm)
    warnings = _spec_add_warnings(cfg, ticker, price, quantity) if mode == "speculative" else []
    token_cap = tokenized_assets.risk_overrides(cfg, ticker).get("max_trade_usd")
    if token_cap is not None and amount > float(token_cap):
        warnings.append(f"tokenized-asset cap is ${float(token_cap):.0f}/trade; recorded amount is higher")

    conn = _conn(cfg)
    core_fill = None
    core_fill_error = None
    try:
        try:
            db.record_buy(conn, ticker, price, quantity, sector=sector, mode=mode,
                          broker=broker, note=note, source=source)
        except ValueError as exc:
            await update.message.reply_text(f"⚠️ {exc}")
            return
        from services import core_ig_qs
        if (mode == "core" and core_ig_qs.enabled(cfg)
                and ticker in core_ig_qs.validate(cfg)):
            message_id = getattr(update.message, "message_id", None)
            if message_id is None:
                core_fill_error = "Telegram message ID unavailable; IG-QS fill needs separate confirmation"
            else:
                try:
                    core_fill = core_ig_qs.record_manual_fill(
                        cfg, conn, ticker, price, amount,
                        f"telegram-bought:{update.effective_chat.id}:{message_id}",
                    )
                except Exception as exc:
                    log.exception("legacy buy recorded but IG-QS reconciliation failed")
                    core_fill_error = f"IG-QS reconciliation failed ({type(exc).__name__})"
        risk_plan = speculative_risk.sync_after_buy(cfg, conn, ticker) if mode == "speculative" else None
        cash_bal = db.cash_balance(conn) if source == "cash" else None
    finally:
        conn.close()
    sec_txt = sector or "unassigned (set via /watch or edit later)"
    msg = (f"✅ Bought ${amount:,.2f} of {ticker} @ {price:g} ({quantity:g} shares) "
           f"[{sec_txt}, {mode}]"
           + (f"\nbroker: {broker}" if broker else ""))
    if source == "cash":
        msg += f"\n💵 funded from cash reserve — new balance: ${cash_bal:,.2f}"
    if risk_plan:
        msg += (f"\n🛡️ stop ${risk_plan['active_stop_price']:.4f}; "
                f"TP1/TP2 ${risk_plan['tp1_price']:.4f}/${risk_plan['tp2_price']:.4f}; "
                f"time stop {risk_plan['max_holding_until'][:16]}")
    if warnings:
        msg += "\n\n⚠️ Speculative limits (§7.3/§8):\n" + "\n".join(f"   • {w}" for w in warnings)
    if core_fill:
        msg += (f"\nIG-QS monthly allowance remaining: "
                f"${core_fill['monthly_budget']['remaining_usd']:.2f}.")
    if core_fill_error:
        msg += (f"\nCORE ACCOUNTING WARNING: {core_fill_error}. "
                "Check /core_today before relying on remaining allowance.")
    await update.message.reply_text(msg)


@restricted
async def cmd_sold(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    a = context.args
    if len(a) < 3:
        await update.message.reply_text("Usage: /sold TICKER PRICE QTY [NOTE...]")
        return
    try:
        ticker, price, qty = a[0].upper(), float(a[1]), float(a[2])
    except ValueError:
        await update.message.reply_text("PRICE and QTY must be numbers.")
        return
    note = " ".join(a[3:]) if len(a) > 3 else None
    conn = _conn(cfg)
    try:
        before = db.get_holding(conn, ticker)
        closed_speculative = bool(
            before and before["mode"] == "speculative"
            and float(qty) >= float(before["quantity"] or 0)
        )
        ok, msg = db.record_sell(conn, ticker, price, qty, note=note)
    finally:
        conn.close()
    await update.message.reply_text(("✅ " if ok else "⚠️ ") + msg)
    if ok and closed_speculative:
        from services import agents
        if agents.active(cfg, "speculative_post_mortem"):
            try:
                result = await asyncio.to_thread(_run_post_mortem, cfg, ticker)
                if result.get("status") == "ok":
                    await update.message.reply_text(
                        f"POST-MORTEM {ticker}\n{result['outcome_summary']}\n"
                        "Report only; no settings or orders were changed."
                    )
            except Exception:
                log.exception("post-mortem failed after closing %s", ticker)


@restricted
async def cmd_planned(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    a = context.args
    if len(a) < 2:
        await update.message.reply_text("Usage: /planned TICKER SECTOR [NOTE...]")
        return
    ticker, sector = a[0].upper(), a[1]
    note = " ".join(a[2:]) if len(a) > 2 else None
    conn = _conn(cfg)
    try:
        db.add_planned(conn, ticker, sector, note)
    finally:
        conn.close()
    await update.message.reply_text(f"📝 Planned {ticker} → {sector}")


@restricted
async def cmd_thesis(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    a = context.args
    if not a:
        await update.message.reply_text(
            "Usage: /thesis TICKER\n"
            "or /thesis TICKER THESIS | BULL | INVALIDATIONS | KEYWORDS"
        )
        return
    from services import portfolio_guardian

    ticker = a[0].upper()
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        if len(a) == 1:
            await update.message.reply_text(
                portfolio_guardian.render_thesis(conn, ticker)
            )
            return
        raw = " ".join(a[1:]).strip()
        parts = [part.strip() for part in raw.split("|")]
        text = parts[0]
        existing = db.get_investment_thesis(conn, ticker)
        bull_case = json.loads(existing["bull_case_json"]) if existing else []
        invalidations = (
            json.loads(existing["invalidation_conditions_json"]) if existing else []
        )
        keywords = json.loads(existing["monitoring_keywords_json"]) if existing else []
        if len(parts) > 1:
            bull_case = [item.strip() for item in parts[1].split(";") if item.strip()]
        if len(parts) > 2:
            invalidations = [item.strip() for item in parts[2].split(";") if item.strip()]
        if len(parts) > 3:
            keywords = [item.strip() for item in parts[3].split(";") if item.strip()]
        db.set_thesis(conn, ticker, text, sector=cfg.sector_of(ticker))
        db.set_investment_thesis(
            conn, ticker, text, sector=cfg.sector_of(ticker),
            bull_case=bull_case, invalidation_conditions=invalidations,
            monitoring_keywords=keywords,
        )
    finally:
        conn.close()
    await update.message.reply_text(
        f"🧠 Thesis saved for {ticker}. "
        f"Invalidations={len(invalidations)}, keywords={len(keywords)}."
    )


@restricted
async def cmd_portfolio_health(update: Update, context: ContextTypes.DEFAULT_TYPE):
    from services import portfolio_guardian

    cfg: Config = context.application.bot_data["cfg"]
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        text = portfolio_guardian.render_health(conn, cfg)
    finally:
        conn.close()
    await update.message.reply_text(text)


# --- watchlist --------------------------------------------------------------
@restricted
async def cmd_watch(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    a = context.args
    if len(a) < 2:
        await update.message.reply_text("Usage: /watch TICKER SECTOR [NOTE...]")
        return
    ticker, sector = a[0].upper(), a[1]
    note = " ".join(a[2:]) if len(a) > 2 else None
    conn = _conn(cfg)
    try:
        db.add_watch(conn, ticker, sector, note)
    finally:
        conn.close()
    await update.message.reply_text(f"👀 Watching {ticker} [{sector}]")


@restricted
async def cmd_unwatch(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    if not context.args:
        await update.message.reply_text("Usage: /unwatch TICKER")
        return
    conn = _conn(cfg)
    try:
        removed = db.remove_watch(conn, context.args[0])
    finally:
        conn.close()
    await update.message.reply_text("🗑️ removed" if removed else "not on watchlist")


@restricted
async def cmd_watchlist(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg: Config = context.application.bot_data["cfg"]
    lines: list[str] = []
    conn = _conn(cfg)
    try:
        db.init_db(conn)
        active = db.armed_watches(conn, status="WATCHING", limit=30)
        dyn = db.get_watch_items(conn)
    finally:
        conn.close()
    if active:
        lines.append("🔥 Active armed watches:")
        for row in active:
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
            lines.append(
                f"• #{row['id']} {row['ticker']} [{origin}] "
                f"preferred={row['preferred_entry'] or 'n/a'} "
                f"confirm={row['confirmation_entry'] or 'n/a'}"
            )
        lines.append("")
    lines.append("Static watchlist (strategy):")
    for sector, entry in cfg.watchlist.items():
        if not isinstance(entry, dict):
            continue
        pool = (entry.get("etfs", []) or []) + (entry.get("stocks", []) or [])
        lines.append(f"• {sector}: {', '.join(pool)}")
    if dyn:
        lines.append("\nAdded via /watch:")
        for r in dyn:
            lines.append(f"• {r['ticker']} [{r['sector']}] {r['note'] or ''}".rstrip())
    await update.message.reply_text("\n".join(lines))


@restricted
async def cmd_system_health(update, context):
    from services import ops_status

    cfg = context.application.bot_data["cfg"]
    state = await asyncio.to_thread(ops_status.read_snapshot, cfg)
    await update.message.reply_text(ops_status.render(state))


async def system_health_daily(context):
    from services import ops_status

    cfg = context.application.bot_data["cfg"]
    await asyncio.to_thread(ops_status.send_daily, cfg)


def build_application(cfg: Config) -> Application:
    if not cfg.telegram_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set (.env).")
    if cfg.allowed_chat_id is None:
        log.warning("ALLOWED_CHAT_ID not set — every command except /whoami will be ignored.")

    app = Application.builder().token(cfg.telegram_token).build()
    app.bot_data["cfg"] = cfg
    app.add_error_handler(handle_application_error)
    if cfg.strategy.get('core_ig_qs', {}).get('intelligence', {}).get('enabled'):
        app.job_queue.run_repeating(core_recommendation_maintenance, interval=300, first=30,
            data={'state': None}, name='core_recommendation_maintenance',
            job_kwargs={'max_instances': 1, 'coalesce': True})
        app.job_queue.run_daily(system_health_daily,
            time=time(12, 15, tzinfo=ZoneInfo("America/New_York")),
            days=(1, 2, 3, 4, 5), name="portfolio_system_health",
            job_kwargs={"max_instances": 1, "coalesce": True})

    app.add_handler(CommandHandler("whoami", cmd_whoami))
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("system_health", cmd_system_health))
    app.add_handler(CommandHandler(["today", "digest"], cmd_today))
    app.add_handler(CommandHandler("holdings", cmd_holdings))
    app.add_handler(CommandHandler("core", cmd_core))
    app.add_handler(CommandHandler("core_today", cmd_core_today))
    app.add_handler(CommandHandler("core_bought", cmd_core_bought))
    app.add_handler(CallbackQueryHandler(core_inline_callback, pattern=r"^core:(buy|cancel|correct|test):[A-Za-z0-9_-]{1,64}$"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, core_correction_reply))
    for name, handler in (("core_budget", cmd_core_budget), ("core_add", cmd_core_add),
                          ("core_confirm", cmd_core_confirm), ("core_skip", cmd_core_skip),
                          ("core_why", cmd_core_why), ("core_portfolio", cmd_core_portfolio),
                          ("core_correct", cmd_core_correct)):
        app.add_handler(CommandHandler(name, handler))
    app.add_handler(CommandHandler("core_queue", cmd_core_queue))
    app.add_handler(CommandHandler("core_detail", cmd_core_detail))
    app.add_handler(CommandHandler("core_plan", cmd_core_plan))
    app.add_handler(CommandHandler("core_reject", cmd_core_reject))
    app.add_handler(CommandHandler("spec", cmd_spec))
    app.add_handler(CommandHandler("sector", cmd_sector))
    app.add_handler(CommandHandler(["opportunities", "opps"], cmd_opportunities))
    app.add_handler(CommandHandler("news", cmd_news))
    app.add_handler(CommandHandler("journal", cmd_journal))
    app.add_handler(CommandHandler("attribution", cmd_attribution))
    app.add_handler(CommandHandler("replay", cmd_replay))
    app.add_handler(CommandHandler("weekly", cmd_weekly))
    app.add_handler(CommandHandler("monthly", cmd_monthly))
    app.add_handler(CommandHandler("macro", cmd_macro))
    app.add_handler(CommandHandler("regime", cmd_regime))
    app.add_handler(CommandHandler("globalrisk", cmd_globalrisk))
    app.add_handler(CommandHandler("globalrisk_full", cmd_globalrisk_full))
    app.add_handler(CommandHandler("globalrisk_history", cmd_globalrisk_history))
    app.add_handler(CommandHandler("alerts", cmd_alerts))
    app.add_handler(CommandHandler(["portfolio_health", "portfoliohealth"], cmd_portfolio_health))
    app.add_handler(CommandHandler("outcome", cmd_outcome))
    app.add_handler(CommandHandler("cash", cmd_cash))
    app.add_handler(CommandHandler("signals", cmd_signals))
    app.add_handler(CommandHandler("signal_outcome", cmd_signal_outcome))
    app.add_handler(CommandHandler("signal_calibration", cmd_signal_calibration))
    app.add_handler(CommandHandler("feedback_stats", cmd_feedback_stats))
    app.add_handler(CommandHandler("analytics", cmd_analytics))
    app.add_handler(CommandHandler("signal_now", cmd_signal_now))
    app.add_handler(CommandHandler("routine_status", cmd_routine_status))
    app.add_handler(CommandHandler("llm_budget", cmd_llm_budget))
    app.add_handler(CommandHandler("agent_status", cmd_agent_status))
    app.add_handler(CommandHandler("agent_costs", cmd_agent_costs))
    app.add_handler(CommandHandler("ask", cmd_ask))
    app.add_handler(CommandHandler("spec_monitor", cmd_spec_monitor))
    app.add_handler(CommandHandler("spec_risk", cmd_spec_risk))
    app.add_handler(CommandHandler("calibration", cmd_calibration))
    app.add_handler(CommandHandler("post_mortem", cmd_post_mortem))
    app.add_handler(CommandHandler("bought", cmd_bought))
    app.add_handler(CommandHandler("sold", cmd_sold))
    app.add_handler(CommandHandler("planned", cmd_planned))
    app.add_handler(CommandHandler("thesis", cmd_thesis))
    app.add_handler(CommandHandler("watch", cmd_watch))
    app.add_handler(CommandHandler("unwatch", cmd_unwatch))
    app.add_handler(CommandHandler("watchlist", cmd_watchlist))
    return app


def run(cfg: Config) -> None:
    app = build_application(cfg)
    log.info("bot polling…")
    app.run_polling(allowed_updates=Update.ALL_TYPES)
