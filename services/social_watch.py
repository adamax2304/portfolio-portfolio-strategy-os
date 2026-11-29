"""Social watch via Reddit (user-set enhancement, not from ТЗ).

Feeds `narrative_acceleration` in the SPECULATIVE mode's §18 scoring — the one
feature that genuinely needs a new source (macro_watch's Telegram channels are
macro-headline-only, not stock-specific chatter; see the discussion that led
here). Read-only PRAW app, no OAuth user login required.

Deliberately narrow: counts ticker mentions per subreddit per day, compares
today's count against a trailing DB-stored baseline. No sentiment analysis, no
LLM call — a spike in raw mention volume is itself the signal (same "keyword/
count over calling an LLM per item" discipline as macro_watch).

`mention_ratio` / `is_narrative_accelerating` are pure and unit-tested; the
fetch/scan functions need a live Reddit connection.
"""
from __future__ import annotations

import logging
import re
from datetime import date
from typing import Iterable

log = logging.getLogger("social_watch")


# --- pure ---------------------------------------------------------------
def mention_ratio(today_count: int, history_counts: list[int]) -> float | None:
    """today / avg(history) — None if there's no history yet to compare against."""
    if not history_counts:
        return None
    avg = sum(history_counts) / len(history_counts)
    if avg <= 0:
        return None
    return round(today_count / avg, 2)


def is_narrative_accelerating(today_count: int, history_counts: list[int],
                              threshold: float, min_mentions: int) -> bool:
    """Requires BOTH a ratio spike AND an absolute floor — otherwise a ticker
    with 1 historical mention going to 2 today reads as "2x accelerated"."""
    if today_count < min_mentions:
        return False
    ratio = mention_ratio(today_count, history_counts)
    return ratio is not None and ratio >= threshold


def ticker_mentioned(text: str, ticker: str) -> bool:
    """Word-boundary match (same lesson as macro_watch: a naive substring
    check would match e.g. ticker "S" inside almost every word)."""
    if not text or not ticker:
        return False
    return re.search(r"\$?\b" + re.escape(ticker.upper()) + r"\b", text.upper()) is not None


# --- live fetch (network) -------------------------------------------------
def fetch_mention_count(cfg, ticker: str, lookback_hours: int | None = None) -> int:
    import time

    import praw

    sw = cfg.social_watch_cfg
    lookback_hours = lookback_hours or int(sw.get("lookback_hours", 24))
    reddit = praw.Reddit(
        client_id=cfg.reddit_client_id,
        client_secret=cfg.reddit_client_secret,
        user_agent=cfg.reddit_user_agent or "portfolio-strategy-os/0.1",
    )
    reddit.read_only = True

    cutoff = time.time() - lookback_hours * 3600
    count = 0
    for sub_name in sw.get("subreddits", []):
        try:
            for post in reddit.subreddit(sub_name).search(ticker, sort="new",
                                                           time_filter="week", limit=50):
                if post.created_utc < cutoff:
                    continue
                if ticker_mentioned(post.title, ticker) or ticker_mentioned(
                    getattr(post, "selftext", "") or "", ticker
                ):
                    count += 1
        except Exception as exc:
            log.info("reddit search failed r/%s ticker=%s: %s", sub_name, ticker, exc)
    return count


def scan_narrative(cfg, conn, tickers: Iterable[str]) -> dict[str, dict]:
    """For each ticker: fetch+save today's mention count, compare to trailing
    history, decide narrative_acceleration. Returns only ACCELERATING tickers
    (mirrors whale_13f.scan / insider_form4.scan shape — empty entries omitted).
    Best-effort: any per-ticker failure is logged and skipped, never blocks."""
    sw = cfg.social_watch_cfg
    if not sw.get("enabled") or not cfg.is_reddit_configured():
        return {}

    from services import db

    threshold = float(sw.get("acceleration_threshold", 2.0))
    min_mentions = int(sw.get("min_mentions", 3))
    history_days = int(sw.get("history_days", 14))
    today = date.today().isoformat()

    out: dict[str, dict] = {}
    for ticker in dict.fromkeys(t.upper() for t in tickers):
        try:
            count = fetch_mention_count(cfg, ticker)
        except Exception:
            log.exception("reddit mention fetch failed for %s", ticker)
            continue
        db.save_social_mentions(conn, ticker, "reddit", count, today)
        history = db.social_mentions_history(conn, ticker, "reddit", today, history_days)
        if is_narrative_accelerating(count, history, threshold, min_mentions):
            out[ticker] = {
                "ticker": ticker,
                "mentions_today": count,
                "ratio": mention_ratio(count, history),
            }
    return out
