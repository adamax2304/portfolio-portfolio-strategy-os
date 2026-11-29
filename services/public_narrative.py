"""Authentication-free public narrative velocity from collected media events."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from typing import Any, Iterable

from services import db


def _local_naive(value: datetime) -> datetime:
    return value.astimezone().replace(tzinfo=None) if value.tzinfo is not None else value


def _parse_iso(value: str | None, fallback: datetime) -> datetime:
    if not value:
        return fallback
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            return parsed.astimezone().replace(tzinfo=None)
        return parsed
    except ValueError:
        return fallback


def _dedupe_key(url: str | None, headline: str | None) -> str:
    value = (url or headline or "").strip().lower()
    return " ".join(value.split())


def _event_sentiment(event_type: str, direction: str | None = None) -> str:
    if direction in {"buy", "new_position", "increased"}:
        return "positive"
    if direction in {"sell", "reduced", "exited"}:
        return "negative"
    if event_type in {"federal_contract", "clinical_trial_results", "insider_buy"}:
        return "positive"
    if event_type in {"dilution", "bankruptcy", "recall", "lawsuit", "insider_sell"}:
        return "negative"
    return "unknown"


def collected_mentions(conn, ticker: str, since: datetime) -> list[dict[str, Any]]:
    """Combine existing news and official events, deduplicating syndicated URLs."""
    ticker = ticker.upper()
    rows: list[dict[str, Any]] = []
    for row in conn.execute(
        """SELECT headline, url, source, sentiment, published_at, created_at
           FROM news_items
           WHERE ticker=?
             AND COALESCE(NULLIF(published_at, ''), created_at)>=?""",
        (ticker, since.isoformat(timespec="seconds")),
    ).fetchall():
        rows.append({
            "headline": row["headline"], "url": row["url"],
            "source": row["source"] or "unknown", "sentiment": row["sentiment"] or "unknown",
            "at": _parse_iso(row["published_at"] or row["created_at"], since),
            "kind": "news",
        })
    for row in conn.execute(
        """SELECT headline, url, source, event_type, occurred_at, created_at, payload_json
           FROM market_events
           WHERE ticker=?
             AND COALESCE(NULLIF(occurred_at, ''), created_at)>=?
             AND event_kind!='market'
             AND gate_status='eligible'""",
        (ticker, since.isoformat(timespec="seconds")),
    ).fetchall():
        payload: dict[str, Any] = {}
        try:
            payload = json.loads(row["payload_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            pass
        rows.append({
            "headline": row["headline"], "url": row["url"],
            "source": row["source"] or row["event_type"],
            "sentiment": payload.get("sentiment") or _event_sentiment(
                str(row["event_type"]), payload.get("direction")
            ),
            "at": _parse_iso(row["occurred_at"] or row["created_at"], since),
            "kind": row["event_type"],
        })
    deduped: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = _dedupe_key(row.get("url"), row.get("headline"))
        if key and key not in deduped:
            deduped[key] = row
    return list(deduped.values())


def active_mention_tickers(conn, tickers: Iterable[str], cfg: dict[str, Any],
                           *, now: datetime | None = None) -> list[str]:
    """Return allowed tickers with collected mentions in the baseline window.

    The broad Opportunity universe can contain thousands of securities. One
    set-based prefilter avoids a per-ticker query and empty persisted snapshot
    for every security while retaining every ticker that can actually have a
    non-zero narrative velocity.
    """
    current = _local_naive(now or datetime.now())
    baseline_hours = max(float(cfg.get("baseline_hours", 24)), 1.0)
    since = (current - timedelta(hours=baseline_hours)).isoformat(timespec="seconds")
    allowed = {str(value).upper() for value in tickers if value}
    if not allowed:
        return []
    rows = conn.execute(
        """SELECT DISTINCT UPPER(ticker) AS ticker
           FROM news_items
           WHERE COALESCE(NULLIF(published_at, ''), created_at)>=?
           UNION
           SELECT DISTINCT UPPER(ticker) AS ticker
           FROM market_events
           WHERE COALESCE(NULLIF(occurred_at, ''), created_at)>=?
             AND event_kind!='market'
             AND gate_status='eligible'""",
        (since, since),
    ).fetchall()
    return sorted(str(row["ticker"]).upper() for row in rows
                  if str(row["ticker"]).upper() in allowed)


def velocity_snapshot(conn, ticker: str, cfg: dict[str, Any],
                      *, now: datetime | None = None,
                      persist: bool = True) -> dict[str, Any]:
    now = _local_naive(now or datetime.now())
    window_minutes = max(int(cfg.get("window_minutes", 60)), 5)
    baseline_hours = max(float(cfg.get("baseline_hours", 24)), window_minutes / 60 + 1)
    recent_start = now - timedelta(minutes=window_minutes)
    baseline_start = now - timedelta(hours=baseline_hours)
    mentions = collected_mentions(conn, ticker, baseline_start)
    recent = [row for row in mentions if row["at"] >= recent_start]
    history = [row for row in mentions if row["at"] < recent_start]
    history_hours = max(baseline_hours - window_minutes / 60.0, 1.0)
    baseline_per_hour = len(history) / history_hours
    expected = baseline_per_hour * (window_minutes / 60.0)
    velocity_ratio = len(recent) / expected if expected > 0 else None
    source_count = len({str(row["source"]).lower() for row in recent})
    min_mentions = max(int(cfg.get("min_mentions", 3)), 1)
    min_sources = max(int(cfg.get("min_independent_sources", 2)), 1)
    threshold = float(cfg.get("acceleration_threshold", 2.0))
    enough_absolute = len(recent) >= min_mentions and source_count >= min_sources
    accelerating = enough_absolute and (velocity_ratio is None or velocity_ratio >= threshold)
    positive_count = sum(row["sentiment"] == "positive" for row in recent)
    negative_count = sum(row["sentiment"] == "negative" for row in recent)
    direction = ("positive" if positive_count > negative_count else
                 "negative" if negative_count > positive_count else "mixed")
    bucket_minutes = max(int(cfg.get("snapshot_bucket_minutes", 10)), 1)
    bucket = now.replace(minute=(now.minute // bucket_minutes) * bucket_minutes,
                         second=0, microsecond=0)
    payload = {
        "recent_headlines": [str(row.get("headline") or "")[:240] for row in recent[:10]],
        "recent_sources": sorted({str(row["source"]) for row in recent}),
    }
    fp_value = f"public_media|{ticker.upper()}|{window_minutes}|{bucket.isoformat()}"
    snapshot = {
        "observed_at": now.isoformat(timespec="seconds"), "ticker": ticker.upper(),
        "source": "public_media_velocity", "window_minutes": window_minutes,
        "mention_count": len(recent), "source_count": source_count,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "direction": direction,
        "baseline_per_hour": round(baseline_per_hour, 4),
        "velocity_ratio": round(velocity_ratio, 3) if velocity_ratio is not None else None,
        "accelerating": accelerating,
        "payload_json": json.dumps(payload, ensure_ascii=False),
        "fingerprint": hashlib.sha256(fp_value.encode("utf-8")).hexdigest(),
        **payload,
    }
    if persist:
        db.save_narrative_snapshot(conn, snapshot)
    return snapshot


def scan_narrative(cfg, conn, tickers: Iterable[str],
                   *, now: datetime | None = None,
                   persist: bool = True) -> dict[str, dict[str, Any]]:
    settings = cfg.public_narrative_cfg
    if not settings.get("enabled", True):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for ticker in dict.fromkeys(str(value).upper() for value in tickers):
        snapshot = velocity_snapshot(conn, ticker, settings, now=now, persist=persist)
        # Only positively skewed acceleration can improve speculative scoring.
        # Negative/mixed velocity remains persisted for agents and audit.
        if snapshot["accelerating"] and snapshot["direction"] == "positive":
            out[ticker] = snapshot
    return out
