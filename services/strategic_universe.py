"""Configuration-owned investable universe and bounded review helpers.

The static watchlist is cheap to scan with market data.  LLM agents never see
this whole universe: downstream rule scorers first reduce it to actionable
candidates, and the existing agent candidate limits apply after that.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from services import core_strategy


VALID_MODES = {"core", "opportunity", "speculative"}


def _declared_modes(entry: dict[str, Any]) -> set[str]:
    policy = str(entry.get("mode") or "").strip().lower()
    if policy == "speculative_only":
        return {"speculative"}
    if policy == "opportunity_only":
        return {"opportunity"}
    if policy == "opportunity_or_speculative_only":
        return {"opportunity", "speculative"}
    if policy == "core_only":
        return {"core"}
    if policy == "monitoring_only":
        return set()
    return {"core", "opportunity"}


def asset_rows(cfg, mode: str) -> list[dict[str, Any]]:
    """Return static watchlist assets eligible for one portfolio lane.

    Duplicate tickers are retained once per declared sector so a cross-theme
    company can be ranked against each relevant allocation gap.  Network
    requests should use :func:`tickers`, which deduplicates the symbols.
    """
    mode = str(mode).lower()
    if mode not in VALID_MODES:
        return []
    forced = cfg.strategy.get("mode_policy", {}).get("ticker_modes", {})
    core_excluded = {
        str(value).upper()
        for value in cfg.strategy.get("core_eligibility", {}).get("excluded_tickers", [])
    }
    rows: list[dict[str, Any]] = []
    for sector, entry in cfg.watchlist.items():
        if not isinstance(entry, dict) or mode not in _declared_modes(entry):
            continue
        if mode == "core" and sector not in cfg.target_allocations:
            continue
        for kind in ("etfs", "stocks"):
            for raw_ticker in entry.get(kind, []) or []:
                ticker = str(raw_ticker).upper().strip()
                if not ticker:
                    continue
                allowed = forced.get(ticker) or forced.get(str(raw_ticker))
                if allowed and mode not in {str(value).lower() for value in allowed}:
                    continue
                if mode == "core" and ticker in core_excluded:
                    continue
                if mode == "core" and not core_strategy.core_asset_allowed(
                        cfg, ticker, sector, "etf" if kind == "etfs" else "stock"):
                    continue
                rows.append({
                    "ticker": ticker,
                    "sector": sector,
                    "asset_kind": "etf" if kind == "etfs" else "stock",
                    "mode": mode,
                })
    return rows


def tickers(cfg, mode: str) -> list[str]:
    return list(dict.fromkeys(row["ticker"] for row in asset_rows(cfg, mode)))


def monitoring_rows(cfg) -> list[dict[str, Any]]:
    """Assets tracked for price/news context but not automatically CORE-ranked."""
    rows: list[dict[str, Any]] = []
    policy_by_sector = core_strategy.settings(cfg).get("sector_policies", {})
    declared: set[tuple[str, str]] = set()
    for sector, policy in policy_by_sector.items():
        for ticker in policy.get("monitoring_only", []) or []:
            key = (str(ticker).upper(), sector)
            if key not in declared:
                declared.add(key)
                rows.append({"ticker": key[0], "sector": sector, "mode": "monitoring"})
    for sector, entry in cfg.watchlist.items():
        if not isinstance(entry, dict):
            continue
        if str(entry.get("mode") or "").lower() == "monitoring_only":
            values = list(entry.get("etfs", []) or []) + list(entry.get("stocks", []) or [])
        else:
            values = list(entry.get("monitoring", []) or [])
        for ticker in values:
            key = (str(ticker).upper(), sector)
            if key not in declared:
                declared.add(key)
                rows.append({"ticker": key[0], "sector": sector, "mode": "monitoring"})
    return rows


def monitoring_tickers(cfg) -> list[str]:
    return list(dict.fromkeys(row["ticker"] for row in monitoring_rows(cfg)))


def primary_sector_map(cfg, mode: str, sector_rows: Iterable[dict[str, Any]] | None = None) \
        -> dict[str, str]:
    """Resolve multi-theme names to the largest current allocation gap.

    This is candidate-ranking metadata only.  It does not silently choose the
    accounting sector for a manually recorded holding; ``/bought`` keeps its
    existing ambiguity guard.
    """
    gaps: dict[str, float] = {}
    statuses: dict[str, str] = {}
    for row in sector_rows or []:
        sector = str(row.get("sector") or "")
        gaps[sector] = float(row.get("delta") or 0.0)
        statuses[sector] = str(row.get("status") or "")
    status_rank = {"missing": 3, "underweight": 2, "balanced": 1, "overweight": 0}
    grouped: dict[str, list[str]] = {}
    for row in asset_rows(cfg, mode):
        grouped.setdefault(row["ticker"], []).append(row["sector"])
    out: dict[str, str] = {}
    for ticker, sectors in grouped.items():
        preferred = cfg.preferred_sectors.get(ticker)
        if preferred in sectors:
            out[ticker] = preferred
            continue
        out[ticker] = max(
            sectors,
            key=lambda sector: (
                status_rank.get(statuses.get(sector, ""), 1),
                max(-gaps.get(sector, 0.0), 0.0),
                -sectors.index(sector),
            ),
        )
    return out


def rotating_news_universe(cfg, holdings: Iterable[str], discovered: Iterable[str],
                           *, job_name: str) -> list[str]:
    """Cover the full strategic universe across the two daily routines.

    Holdings and fresh discovery names stay in every batch.  The remaining
    static symbols are split deterministically between pre-market and
    mid-session, keeping company-news calls bounded without starving half of
    the watchlist forever.
    """
    settings = cfg.strategy.get("strategic_universe", {})
    batch_size = max(int(settings.get("news_company_batch_size", 48)), 1)
    priority = list(dict.fromkeys(
        str(value).upper() for value in [*holdings, *discovered] if value
    ))
    static = list(dict.fromkeys(tickers(cfg, "opportunity") + monitoring_tickers(cfg)))
    rotating = [ticker for ticker in static if ticker not in priority]
    if not rotating:
        return priority
    if job_name == "mid_session":
        offset = batch_size % len(rotating)
    elif job_name == "pre_market":
        offset = 0
    else:
        offset = 0
    selected = [rotating[(offset + index) % len(rotating)]
                for index in range(min(batch_size, len(rotating)))]
    return list(dict.fromkeys(priority + selected))
