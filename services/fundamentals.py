"""Valuation overlay (ТЗ §7.1).

Gate = forward P/E vs the ticker's own multi-year average P/E. If
`forward_pe > own_avg_pe * tolerance` the gate FAILS and the core scorer must
downgrade the action to watch_only ("valuation extended") even on a strong dip.

Data source is the same yfinance fundamentals layer used elsewhere. Forward-P/E
*history* is not on a free feed, so the "own average" is the mean of annual
(avg price / annual EPS) from income_stmt + 5y prices — an honest trailing-based
proxy. Falls back to current trailing P/E, then to neutral. ETFs are explicitly
exempted (`is_etf=True` / `gate_map(..., etf_tickers=...)`) and resolve straight
to neutral WITHOUT ever calling `.info` — the single-stock gate doesn't apply to
a diversified basket, and yfinance doesn't reliably omit forward/trailing P/E
for ETFs (it can return a number unrelated to the basket's real valuation).
Cached 24h (fundamentals move slowly); ETF-exempt results aren't cached — the
exemption is a free O(1) lookup, cheaper than a cache read.

`compute_gate_state` is pure and unit-tested; only `fetch_valuation` hits network.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from app.config import CACHE_DIR

log = logging.getLogger("fundamentals")

PASSED, FAILED, NEUTRAL = "passed", "failed", "neutral"


@dataclass
class ValuationGate:
    ticker: str
    state: str = NEUTRAL
    forward_pe: float | None = None
    baseline_pe: float | None = None
    tolerance: float = 1.1
    method: str = "none"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_gate_state(forward_pe: float | None, baseline_pe: float | None,
                       tolerance: float) -> str:
    """Pure gate logic (§7.1)."""
    # A negative P/E means the company is loss-making. It cannot pass a
    # P/E-based valuation gate; treating it as neutral can make a loss-maker
    # look like a valid CORE value entry.
    if forward_pe is not None and forward_pe <= 0:
        return FAILED
    if forward_pe is None or baseline_pe is None or baseline_pe <= 0:
        return NEUTRAL
    return FAILED if forward_pe > baseline_pe * tolerance else PASSED


def _own_avg_pe(t) -> tuple[float | None, str]:
    """mean(annual avg price / annual EPS) from income_stmt + 5y prices."""
    import pandas as pd

    try:
        stmt = t.income_stmt
        if stmt is None or getattr(stmt, "empty", True):
            return None, "none"
        eps_row = None
        for name in ("Diluted EPS", "Basic EPS"):
            if name in stmt.index:
                eps_row = stmt.loc[name]
                break
        if eps_row is None:
            return None, "none"
        hist = t.history(period="5y")["Close"]
        if hist is None or hist.empty:
            return None, "none"
        yearly = hist.groupby(hist.index.year).mean()
        pes: list[float] = []
        for col_date, eps in eps_row.items():
            try:
                eps_f = float(eps)
                year = col_date.year
            except (TypeError, ValueError, AttributeError):
                continue
            if eps_f <= 0 or year not in yearly.index:
                continue
            pes.append(float(yearly.loc[year]) / eps_f)
        if pes:
            return sum(pes) / len(pes), "avg_annual_trailing_pe"
    except Exception as exc:
        log.info("own-avg P/E calc failed: %s", exc)
    return None, "none"


def fetch_valuation(ticker: str, tolerance: float = 1.1,
                    cache_ttl_hours: float = 24.0, is_etf: bool = False) -> ValuationGate:
    ticker = ticker.upper()
    if is_etf:
        # README promise: "ETF without a forward P/E -> neutral". In practice
        # yfinance doesn't reliably omit forwardPE/trailingPE for ETFs — it
        # can return a number that has nothing to do with the basket's real
        # valuation (observed live: PHO, a water-infrastructure ETF, got a
        # forward P/E of 770 against its own ~26 baseline and landed in
        # do_not_buy). The single-stock gate simply doesn't apply to a
        # diversified basket, so skip the fetch entirely rather than trust
        # whatever `.info` happens to return.
        return ValuationGate(ticker=ticker, state=NEUTRAL, tolerance=tolerance, method="etf_exempt")
    cached = _from_cache(ticker, cache_ttl_hours)
    if cached is not None:
        return cached

    gate = ValuationGate(ticker=ticker, tolerance=tolerance)
    try:
        import yfinance as yf

        t = yf.Ticker(ticker)
        info = t.info or {}
        gate.forward_pe = _num(info.get("forwardPE"))
        baseline, method = _own_avg_pe(t)
        if baseline is None:
            trailing = _num(info.get("trailingPE"))
            if trailing and trailing > 0:
                baseline, method = trailing, "current_trailing_pe"
        gate.baseline_pe = baseline
        gate.method = method
        gate.state = compute_gate_state(gate.forward_pe, gate.baseline_pe, tolerance)
    except Exception as exc:
        log.info("valuation fetch failed for %s: %s", ticker, exc)
        gate.state = NEUTRAL

    _to_cache(gate)
    return gate


def gate_map(tickers: list[str], tolerance: float = 1.1,
             cache_ttl_hours: float = 24.0,
             etf_tickers: set[str] | None = None) -> dict[str, ValuationGate]:
    etfs = {str(t).upper() for t in (etf_tickers or set())}
    out: dict[str, ValuationGate] = {}
    for t in dict.fromkeys(x.upper() for x in tickers):
        out[t] = fetch_valuation(t, tolerance, cache_ttl_hours, is_etf=(t in etfs))
    return out


# --- cache ------------------------------------------------------------------
def _cache_path(ticker: str) -> Path:
    return Path(CACHE_DIR) / f"val_{ticker}.json"


def _from_cache(ticker: str, ttl_hours: float) -> ValuationGate | None:
    path = _cache_path(ticker)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        fetched = datetime.fromisoformat(payload.pop("_fetched_at"))
        if datetime.now() - fetched > timedelta(hours=ttl_hours):
            return None
        return ValuationGate(**payload)
    except Exception:
        return None


def _to_cache(gate: ValuationGate) -> None:
    try:
        payload = gate.as_dict()
        payload["_fetched_at"] = datetime.now().isoformat(timespec="seconds")
        _cache_path(gate.ticker).write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass


def _num(v: Any) -> float | None:
    try:
        f = float(v)
        return f if f == f else None       # drop NaN
    except (TypeError, ValueError):
        return None
