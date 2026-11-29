"""Sector Context (Batch 23 — spec-consult finalization) — minimal
deterministic layer, no new paid API, no LLM call.

Reuses two pieces that already exist rather than inventing anything:
`cfg.sector_of(ticker)` (already used by news.py/event_calendar.py) for
ticker -> sector, and `relative_strength.compute()`/`classify()`
(extended in Batch 23 with an optional `benchmark_ticker` param) for the
actual "how has this done vs a benchmark" math — the same fetch/degrade/
tier logic already used for the SPY comparison, just pointed at QQQ or a
sector ETF instead of writing a second comparison function.

SECTOR_ETF is an explicit, stated-in-code mapping from this project's own
sector buckets (data/strategy.yaml's target_allocations) to a standard,
liquid, well-known ETF — the same reasoning relative_strength.py's own
docstring already used to justify SPY: a real, unambiguous ticker, not a
guess. Sectors with no reasonably liquid single-ETF proxy (spacex_space_
frontier, emerging_markets, financials_banks, broad_index,
cash_gold_reserve — none of these are the kind of narrow "sector" this
mapping is for) are deliberately left OUT of the map; `compute_for_ticker`
returns "UNAVAILABLE" for the sector fields rather than guessing one.

This is explicitly NOT fund-flow or institutional-rotation data — it is a
plain price-return comparison against an ETF, nothing more. Do not relabel
it as flow data anywhere it's surfaced.
"""
from __future__ import annotations

import logging
from typing import Any

from services import relative_strength

log = logging.getLogger("sector_context")

UNAVAILABLE = "UNAVAILABLE"

QQQ_TICKER = "QQQ"

# sector bucket (data/strategy.yaml target_allocations key) -> representative,
# liquid, well-known sector ETF. Stated explicitly here, not presented as
# the one true mapping.
SECTOR_ETF: dict[str, str] = {
    "healthcare_medtech_pharma": "XLV",
    "energy_nuclear_grid_datacenters": "URA",
    "defense_aerospace": "ITA",
    "ai_semiconductors": "SMH",
    "cybersecurity": "CIBR",
    "critical_minerals_copper_uranium": "PICK",
    "water_infrastructure": "PHO",
}

# Sectors where QQQ (Nasdaq-100, tech-heavy) is a meaningfully relevant
# second comparison beyond SPY/the sector ETF — deliberately narrow, not
# every sector is "tech-adjacent" enough for this to mean anything.
_QQQ_RELEVANT_SECTORS = {"ai_semiconductors", "cybersecurity"}


def sector_etf_for(sector: str | None) -> str | None:
    if not sector:
        return None
    return SECTOR_ETF.get(sector)


def compute_for_ticker(cfg, provider, ticker: str,
                       ticker_return_20d_pct: float | None) -> dict[str, Any]:
    """One deterministic bundle: sector, its representative ETF, and a
    return comparison against SPY / QQQ (if relevant) / the sector ETF —
    each computed via relative_strength.compute()+classify() with a
    different benchmark_ticker, no duplicated comparison logic.

    `ticker_return_20d_pct` is the SAME Quote.return_20d_pct value every
    other relative-strength read in this codebase already uses — passed in
    rather than re-fetched, so this never double-fetches the ticker itself.

    Never raises. Every field is UNAVAILABLE (the literal string), not a
    guess, when the sector can't be determined or a fetch fails."""
    sector = cfg.sector_of(ticker)
    if not sector:
        return {
            "sector": UNAVAILABLE, "sector_etf": UNAVAILABLE,
            "vs_spy": None, "vs_qqq": None, "vs_sector_etf": None,
            "sector_trend": UNAVAILABLE, "sector_alignment": UNAVAILABLE,
        }

    etf = sector_etf_for(sector)
    vs_spy = None
    vs_qqq = None
    vs_sector_etf = None
    sector_trend = UNAVAILABLE
    sector_alignment = UNAVAILABLE

    spy_bench = relative_strength.compute(cfg, provider, benchmark_ticker=relative_strength.BENCHMARK_TICKER)
    vs_spy = relative_strength.classify(
        ticker_return_20d_pct, spy_bench.get("return_20d_pct"), cfg,
        benchmark_ticker=relative_strength.BENCHMARK_TICKER)

    if sector in _QQQ_RELEVANT_SECTORS:
        qqq_bench = relative_strength.compute(cfg, provider, benchmark_ticker=QQQ_TICKER)
        vs_qqq = relative_strength.classify(
            ticker_return_20d_pct, qqq_bench.get("return_20d_pct"), cfg,
            benchmark_ticker=QQQ_TICKER)

    if etf:
        try:
            etf_quote = provider.get_quote(etf, include_metadata=False)
        except Exception as exc:
            log.info("sector_context: %s fetch failed: %s", etf, exc)
            etf_quote = None
        etf_return = (etf_quote.return_20d_pct
                     if etf_quote is not None and getattr(etf_quote, "ok", False) else None)
        vs_sector_etf = relative_strength.classify(
            ticker_return_20d_pct, etf_return, cfg, benchmark_ticker=etf)
        if etf_return is not None:
            sector_trend = "up" if etf_return > 0 else ("down" if etf_return < 0 else "flat")
        if vs_sector_etf is not None:
            sector_alignment = "aligned" if vs_sector_etf["tier"] != "Lagging" else "diverging"
    else:
        vs_sector_etf = None

    return {
        "sector": sector, "sector_etf": etf or UNAVAILABLE,
        "vs_spy": vs_spy, "vs_qqq": vs_qqq, "vs_sector_etf": vs_sector_etf,
        "sector_trend": sector_trend, "sector_alignment": sector_alignment,
    }
