"""Macro news watch via Telegram (user-set enhancement, not from ТЗ).

Reads breaking macro/geopolitics headlines from public channels (WalterBloomberg,
zerohedge, disclosetv, ...) via a personal-account MTProto client (Telethon) —
**not** the python-telegram-bot Bot API used elsewhere in this project. Bots
cannot read messages in channels they don't own; a userbot (logged in as a real
Telegram account) can.

Architecture, deliberately narrow (see crypto-ai-desk's own audit findings that
motivated these choices):
- Ingest only. Never sends a Telegram alert or flips macro_kill_switch itself —
  it writes rows to `macro_signals`; the DAILY DIGEST surfaces candidates for
  human review (§26: system advises, user decides). Mirrors crypto-ai-desk's
  proven "ingest != alert" separation.
- Keyword classification only (no per-message LLM call) — deterministic,
  offline-testable, no dependency on ANTHROPIC_API_KEY.
- NOT used for per-ticker opportunity scoring: a prior project's own audit found
  ~0% ticker-match rate on this exact kind of macro-headline channel (these
  headlines are things like "Fed cuts rates", almost never "$NVDA misses").

`classify_headline` / `severity_score` / `is_low_signal` / `build_signal` are
pure and unit-tested. Everything else here needs a live Telegram session.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger("macro_watch")

_PENDING_AUTH_FILENAME = ".pending_auth.json"
_EXPLICIT_TICKER_PATTERNS = (
    re.compile(r"\$([A-Z][A-Z0-9.\-]{0,9})\b"),
    re.compile(r"\b(?:NASDAQ|NYSE|NYSEAMERICAN|AMEX)\s*[:\-]?\s*([A-Z][A-Z0-9.\-]{0,9})\b", re.I),
)


# --- pure classification (unit-tested, no network) --------------------------
def is_low_signal(text: str, patterns: list[str]) -> bool:
    if not text or not text.strip():
        return True
    low = text.lower()
    for pat in patterns:
        try:
            if re.search(pat, low, re.IGNORECASE):
                return True
        except re.error:
            if pat.lower() in low:
                return True
    return False


def _keyword_matches(haystack: str, keyword: str) -> bool:
    """Word-boundary match — a naive substring check makes "war" match "award"
    or "software". \\b works for both single words and multi-word phrases."""
    return re.search(r"\b" + re.escape(keyword.lower()) + r"\b", haystack) is not None


def classify_headline(headline: str, keyword_categories: dict[str, list[str]]) -> list[str]:
    h = (headline or "").lower()
    return [cat for cat, keywords in keyword_categories.items()
            if any(_keyword_matches(h, kw) for kw in keywords)]


def severity_score(categories: list[str], severity_weights: dict[str, float]) -> float:
    return round(sum(float(severity_weights.get(c, 1.0)) for c in categories), 2)


def extract_explicit_tickers(headline: str) -> list[str]:
    """Return only cashtags/exchange-qualified symbols from a breaking headline.

    The result is a *verification hint* for the hot corporate-news lane.  It
    is never a trade recommendation and deliberately avoids guessing tickers
    from ordinary words or company names.
    """
    found: list[str] = []
    for pattern in _EXPLICIT_TICKER_PATTERNS:
        for match in pattern.finditer(str(headline or "").upper()):
            ticker = match.group(1).upper()
            if ticker not in found:
                found.append(ticker)
    return found


def opportunity_news_documents(conn, *, now: datetime | None = None,
                               lookback_minutes: int = 180,
                               limit: int = 100) -> list[dict[str, Any]]:
    """Map explicit Telegram symbols into the cheap Opportunity event pool.

    Telegram remains hint-only: these rows can trigger first-party enrichment,
    but are never accepted as business evidence and never create a BUY.
    """
    from services import news as news_service

    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    output: list[dict[str, Any]] = []
    for row in conn.execute(
        "SELECT * FROM macro_signals ORDER BY id DESC LIMIT ?", (max(int(limit), 1),)
    ).fetchall():
        quality = news_service.freshness(
            row["published_at"], now=current, max_age_minutes=max(int(lookback_minutes), 1)
        )
        if quality["status"] != "fresh":
            continue
        for ticker in extract_explicit_tickers(str(row["headline"] or "")):
            output.append({
                "ticker": ticker, "headline": str(row["headline"] or ""),
                "url": str(row["url"] or ""),
                "source": f"Telegram:{row['channel']}", "source_tier": "hint",
                "ingest_provider": "telegram_mtproto",
                "published_at": str(row["published_at"] or row["created_at"]),
                "freshness_status": "fresh", "age_minutes": quality.get("age_minutes"),
                "event_type": "telegram_corporate_hint", "relevance": 0.25,
                "sentiment": "neutral", "fingerprint": f"telegram:{row['id']}:{ticker}",
            })
    return output


def refresh_channel_health(cfg, conn, *, now: datetime | None = None) -> None:
    """Make configured-but-silent Telegram sources visible in source-status.

    A channel heartbeat is deliberately independent from whether its last
    message survived the macro classifier. Otherwise a chat full of low-signal
    posts is incorrectly reported as disconnected/silent.
    """
    from services import db, news

    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    settings = cfg.macro_watch_cfg
    silence_minutes = max(float(settings.get("channel_silence_minutes", 360)), 1.0)
    for entry in settings.get("channels", []):
        handle = str(entry.get("handle") or "").strip()
        if not handle:
            continue
        signal_row = conn.execute(
            """SELECT published_at, created_at FROM macro_signals WHERE channel=?
               ORDER BY id DESC LIMIT 1""", (handle,)
        ).fetchone()
        heartbeat_row = conn.execute(
            """SELECT data_as_of FROM source_health
               WHERE lower(source)=lower(?) LIMIT 1""",
            (f"macro_telegram:{handle}",),
        ).fetchone()
        timestamps = [
            value for value in (
                ((signal_row["published_at"] or signal_row["created_at"])
                 if signal_row else None),
                (heartbeat_row["data_as_of"] if heartbeat_row else None),
            ) if value
        ]
        parsed = [news.published_at_datetime(value) for value in timestamps]
        parsed = [value for value in parsed if value is not None]
        timestamp = max(parsed).isoformat() if parsed else None
        quality = news.freshness(timestamp, now=current, max_age_minutes=silence_minutes)
        status = "ok" if quality["status"] == "fresh" else "silent"
        db.upsert_source_health(
            conn, source=f"macro_telegram:{handle}", status=status,
            data_as_of=quality["published_at"], age_minutes=quality["age_minutes"],
            error=None if timestamp else "no received message from this configured channel",
            metadata={"channel": handle, "configured": True,
                      "last_message_observed": bool(heartbeat_row),
                      "last_macro_signal_saved": bool(signal_row)},
        )


def build_signal(channel: str, headline: str, url: str, published_at: str,
                 cfg_macro_watch: dict[str, Any]) -> dict[str, Any] | None:
    """Returns None if the headline is low-signal noise (caller should skip it)."""
    if is_low_signal(headline, cfg_macro_watch.get("low_signal_patterns", [])):
        return None
    categories = classify_headline(headline, cfg_macro_watch.get("keyword_categories", {}))
    severity = severity_score(categories, cfg_macro_watch.get("severity_weights", {}))
    threshold = float(cfg_macro_watch.get("kill_switch_candidate_threshold", 2.0))
    return {
        "channel": channel,
        "headline": headline,
        "url": url,
        "categories": categories,
        "severity": severity,
        "kill_switch_candidate": severity >= threshold,
        "published_at": published_at,
    }


def reclassify_recent(conn, cfg_macro_watch: dict[str, Any], *, lookback_hours: int = 168) -> int:
    """Refresh stored macro classifications after a keyword-policy update.

    Ingestion remains read-only with respect to trading: this only corrects
    the local labels/severity of already stored headlines so a newly added
    category (for example oil-supply disruption) is usable immediately.
    """
    from datetime import datetime, timedelta
    from services import db

    since = (datetime.now() - timedelta(hours=max(int(lookback_hours), 1))).isoformat(
        timespec="seconds"
    )
    changed = 0
    for row in db.macro_signals_since(conn, since, candidates_only=False):
        signal = build_signal(
            str(row["channel"] or ""), str(row["headline"] or ""),
            str(row["url"] or ""), str(row["published_at"] or ""), cfg_macro_watch,
        )
        if signal is None:
            continue
        categories = ",".join(signal["categories"])
        severity = float(signal["severity"])
        candidate = int(bool(signal["kill_switch_candidate"]))
        if (categories == str(row["categories"] or "")
                and severity == float(row["severity"] or 0.0)
                and candidate == int(row["kill_switch_candidate"] or 0)):
            continue
        conn.execute(
            "UPDATE macro_signals SET categories=?, severity=?, kill_switch_candidate=? WHERE id=?",
            (categories, severity, candidate, row["id"]),
        )
        changed += 1
    if changed:
        conn.commit()
    return changed


# --- auth (two-step, no blocking stdin — see app/main.py telegram-auth) -----
def _pending_auth_path(session_path: str) -> Path:
    return Path(session_path).parent / _PENDING_AUTH_FILENAME


async def request_login_code(cfg) -> str:
    """Step 1: send a login code to the user's Telegram app. Returns a
    human-readable status message. Persists phone_code_hash for step 2 —
    Telethon keeps it in-memory only, and each CLI invocation is a fresh
    process, so it must be handed off explicitly."""
    from telethon import TelegramClient

    mw = cfg.macro_watch_cfg
    session_path = Path(cfg.root) / mw.get("session_path", "data/telegram/portfolio_os_tg.session")
    session_path.parent.mkdir(parents=True, exist_ok=True)

    client = TelegramClient(str(session_path), cfg.tg_api_id, cfg.tg_api_hash)
    await client.connect()
    try:
        if await client.is_user_authorized():
            return "Already logged in — no code needed. Run `telegram-listen` directly."
        sent = await client.send_code_request(cfg.tg_phone)
        _pending_auth_path(str(session_path)).write_text(
            json.dumps({"phone": cfg.tg_phone, "phone_code_hash": sent.phone_code_hash}),
            encoding="utf-8",
        )
        return (f"Code sent to the Telegram app for {cfg.tg_phone}. "
                f"Run: python -m app.main telegram-auth --code 12345")
    finally:
        await client.disconnect()


async def complete_login(cfg, code: str, password: str | None = None) -> str:
    """Step 2: finish sign-in with the code (and 2FA password if enabled)."""
    from telethon import TelegramClient
    from telethon.errors import SessionPasswordNeededError

    mw = cfg.macro_watch_cfg
    session_path = Path(cfg.root) / mw.get("session_path", "data/telegram/portfolio_os_tg.session")
    pending_path = _pending_auth_path(str(session_path))
    if not pending_path.exists():
        return ("No pending login request found. Run "
                "`python -m app.main telegram-auth --request` first.")
    pending = json.loads(pending_path.read_text(encoding="utf-8"))

    client = TelegramClient(str(session_path), cfg.tg_api_id, cfg.tg_api_hash)
    await client.connect()
    try:
        try:
            await client.sign_in(phone=pending["phone"], code=code,
                                 phone_code_hash=pending["phone_code_hash"])
        except SessionPasswordNeededError:
            if not password:
                return ("2FA is enabled on this account. Re-run with --password 'your2FApassword'.")
            await client.sign_in(password=password)
        me = await client.get_me()
        pending_path.unlink(missing_ok=True)
        return f"✅ Logged in as {me.first_name} (@{me.username or me.id}). Session saved at {session_path}."
    finally:
        await client.disconnect()


# --- live collector (network) ------------------------------------------------
async def run_listener(cfg, conn) -> None:
    """Long-running event listener — connects, resolves configured channels
    (rate-limited to avoid a FloodWait storm, mirroring the 0.8s pattern that
    proved necessary in practice), then listens forever."""
    from telethon import TelegramClient, events

    mw = cfg.macro_watch_cfg
    session_path = Path(cfg.root) / mw.get("session_path", "data/telegram/portfolio_os_tg.session")
    client = TelegramClient(str(session_path), cfg.tg_api_id, cfg.tg_api_hash)
    await client.connect()
    if not await client.is_user_authorized():
        raise RuntimeError(
            "Telegram session not authorized. Run `python -m app.main telegram-auth --request` "
            "then `telegram-auth --code NNNNN` first.")

    entities = []
    for ch in mw.get("channels", []):
        handle = ch.get("handle")
        try:
            entities.append(await client.get_entity(handle))
        except Exception as exc:
            log.warning("could not resolve channel %s: %s — skipping", handle, exc)
        await asyncio.sleep(0.8)   # avoid FloodWait when resolving many entities at once

    if not entities:
        raise RuntimeError("No macro_watch channels resolved — nothing to listen to.")

    from services import db as db_module

    @client.on(events.NewMessage(chats=entities))
    async def _on_message(event):
        try:
            channel = getattr(event.chat, "username", None) or str(event.chat_id)
            canonical_channel = next(
                (str(entry.get("handle")) for entry in mw.get("channels", [])
                 if str(entry.get("handle") or "").casefold() == str(channel).casefold()),
                channel,
            )
            text = (event.raw_text or "").strip()
            url = f"https://t.me/{channel}/{event.id}"
            published = (event.date.isoformat() if event.date else
                        datetime.now().isoformat(timespec="seconds"))
            sig = build_signal(channel, text, url, published, mw)
            db_module.upsert_source_health(
                conn, source=f"macro_telegram:{canonical_channel}", status="ok",
                data_as_of=published, age_minutes=0.0,
                metadata={"channel": canonical_channel, "message_observed": True,
                          "macro_signal_saved": sig is not None},
            )
            if sig is not None:
                db_module.save_macro_signal(conn, sig)
                if sig["kill_switch_candidate"]:
                    log.info("macro candidate [%s] severity=%.1f: %s",
                             channel, sig["severity"], text[:100])
        except Exception:
            log.exception("failed to process macro watch message")

    refresh_channel_health(cfg, conn)
    log.info("macro watch listening on %d channel(s): %s", len(entities),
              ", ".join(str(e.username or e.id) for e in entities))
    await client.run_until_disconnected()
