"""Relative Strength (v2.0, user-set enhancement) — a fast, rule-based,
zero-LLM classifier: how a speculative candidate's own recent return compares
to the broad market's. Same philosophy and shape as market_regime.py: a
single reference fetch computed once per run (services/digest.py wires this
into report["relative_strength_benchmark"] the same way it wires in
market_regime), never a hard gate on its own — a missing/partial read means
"no opinion", not a block.

Benchmark is SPY only. This codebase has no sector -> representative-ETF
mapping anywhere (checked target_allocations in data/strategy.yaml — sector
weights only, no tickers), and guessing one for niche sectors like
critical_minerals_copper_uranium or spacex_space_frontier would be exactly
the kind of fabricated data this project's agents are explicitly told never
to invent. SPY is unambiguous and always available.
"""
from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("relative_strength")

BENCHMARK_TICKER = "SPY"


def compute(cfg, provider, benchmark_ticker: str = BENCHMARK_TICKER) -> dict[str, Any]:
    """Never raises — any fetch failure degrades to status='error' with
    return_20d_pct=None, matching market_regime.detect's fail-open shape.

    `benchmark_ticker` (Batch 23 — sector context): defaults to SPY,
    preserving every existing caller's exact behavior. Passing a different
    real, liquid ticker (QQQ, or a sector ETF from
    services/sector_context.py's mapping) reuses this SAME fetch+degrade
    logic instead of a second hand-written comparison function — see
    sector_context.py, which is the only caller that passes a non-default
    value today."""
    try:
        quote = provider.get_quote(benchmark_ticker, include_metadata=False)
    except Exception as exc:
        log.info("relative_strength: %s fetch failed: %s", benchmark_ticker, exc)
        return {"status": "error", "benchmark_ticker": benchmark_ticker,
               "return_20d_pct": None, "error": str(exc)}
    if not getattr(quote, "ok", False) or getattr(quote, "return_20d_pct", None) is None:
        return {"status": "partial", "benchmark_ticker": benchmark_ticker,
               "return_20d_pct": None, "error": None}
    return {"status": "ok", "benchmark_ticker": benchmark_ticker,
           "return_20d_pct": quote.return_20d_pct, "error": None}


def classify(ticker_return_pct: float | None, benchmark_return_pct: float | None,
            cfg=None, benchmark_ticker: str = BENCHMARK_TICKER) -> dict[str, Any] | None:
    """Pure function: None when either input is missing (graceful
    degradation — never fabricates a comparison without both numbers).
    `benchmark_ticker` (Batch 23): labels the result correctly when reused
    for a non-SPY comparison (QQQ/sector ETF) — defaults to SPY, matching
    every existing caller unchanged."""
    if ticker_return_pct is None or benchmark_return_pct is None:
        return None
    thresholds = cfg.strategy.get("relative_strength", {}) if cfg is not None else {}
    leading_min = float(thresholds.get("leading_min_pct", 5.0))
    lagging_max = float(thresholds.get("lagging_max_pct", -5.0))
    excess = round(ticker_return_pct - benchmark_return_pct, 2)
    if excess >= leading_min:
        tier = "Leading"
    elif excess <= lagging_max:
        tier = "Lagging"
    else:
        tier = "In-line"
    return {"tier": tier, "excess_return_pct": excess, "benchmark_ticker": benchmark_ticker}
