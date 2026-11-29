"""Shared request cache + rate limiting for Finnhub live quotes and
yfinance intraday timeframe fetches (Batch 18.4) — so a ticker queried by
the automated pipeline, the manual research chat, AND multiple stages
within one run isn't independently re-fetched every time.

File-based (not in-memory): the manual chat and the automated pipeline run
as SEPARATE OS processes and need to share state across them, same
reasoning as prices.py's own quote cache — but the TTL here is much
shorter (default 45s) since a "live" quote or intraday bar older than
that isn't meaningfully live anymore (see live_quote.classify_freshness's
own FRESH cutoff, also 60s by default — the cache TTL is deliberately at
or below that, so caching never itself becomes a source of staleness).

Both caching and rate limiting are OPT-IN via the `cache_dir` parameter on
the calling functions (services/live_quote.py, services/
intraday_timeframes.py) — passing None (the default) preserves their
exact pre-Batch-18 behavior byte for byte, so every existing caller/test
is unaffected unless it explicitly opts in.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable


def _cache_path(cache_dir: Path, key: str) -> Path:
    safe_key = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
    return cache_dir / f"{safe_key}.json"


def cached_call(key: str, ttl_seconds: float, fetch_fn: Callable[[], Any], *,
                cache_dir: Path, return_metadata: bool = False) -> Any:
    """Reuse a cached value younger than ttl_seconds; otherwise call
    fetch_fn(), cache the result, and return it. fetch_fn's return value
    must be JSON-serializable. Cache read/write failures never block a
    fetch — they just mean no caching happened this time (fail open, same
    convention as every other cache in this project)."""
    cache_dir = Path(cache_dir)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    path = _cache_path(cache_dir, key)
    now = time.time()
    try:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if now - float(payload.get("cached_at", 0)) <= ttl_seconds:
                value = payload["value"]
                if return_metadata:
                    return value, {
                        "cache_hit": True,
                        "cache_created_at": float(payload.get("cached_at", 0)),
                        "cache_age_seconds": max(0.0, now - float(payload.get("cached_at", 0))),
                    }
                return value
    except Exception:
        pass
    value = fetch_fn()
    try:
        path.write_text(json.dumps({"cached_at": now, "value": value}, ensure_ascii=False),
                        encoding="utf-8")
    except Exception:
        pass
    if return_metadata:
        return value, {
            "cache_hit": False, "cache_created_at": now, "cache_age_seconds": 0.0,
        }
    return value


class RateLimiter:
    """Sliding-window rate limiter backed by one small JSON file per
    bucket — good enough for this project's actual call volume (a handful
    of tickers per run), not a distributed-systems-grade token bucket."""

    def __init__(self, bucket: str, max_calls: int, per_seconds: float, *, cache_dir: Path):
        self.max_calls = max_calls
        self.per_seconds = per_seconds
        self.state_path = Path(cache_dir) / f"_rate_limit_{bucket}.json"

    def _load(self) -> list[float]:
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _save(self, timestamps: list[float]) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(timestamps), encoding="utf-8")
        except Exception:
            pass

    def allow(self) -> bool:
        """True (and records the call) if under the limit; False (records
        nothing new) if the caller should skip/degrade instead of calling."""
        now = time.time()
        timestamps = [t for t in self._load() if now - t <= self.per_seconds]
        if len(timestamps) >= self.max_calls:
            self._save(timestamps)   # still prune stale entries even on reject
            return False
        timestamps.append(now)
        self._save(timestamps)
        return True


class CreditLimiter(RateLimiter):
    """Shared credit counter for providers that charge per returned symbol.

    Twelve Data batches symbols into one HTTP request, but every symbol costs
    one plan credit. Counting only HTTP calls would eventually cause a 429.
    """

    def remaining(self) -> int:
        now = time.time()
        timestamps = [t for t in self._load() if now - t <= self.per_seconds]
        self._save(timestamps)
        return max(self.max_calls - len(timestamps), 0)

    def consume(self, credits: int) -> bool:
        credits = max(int(credits), 0)
        if credits == 0:
            return True
        now = time.time()
        timestamps = [t for t in self._load() if now - t <= self.per_seconds]
        if len(timestamps) + credits > self.max_calls:
            self._save(timestamps)
            return False
        timestamps.extend([now] * credits)
        self._save(timestamps)
        return True
