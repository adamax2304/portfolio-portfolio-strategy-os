"""Best-effort option-chain activity proxy; not directional options flow."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any


def _sum(frame, column: str) -> float | None:
    if frame is None or column not in frame:
        return None
    values = frame[column].dropna()
    if values.empty:
        return None
    return float(values.sum())


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _top(frame, side: str, limit: int = 3) -> list[dict[str, Any]]:
    if frame is None or frame.empty or "volume" not in frame:
        return []
    rows = frame.assign(_volume=frame["volume"].fillna(0)).nlargest(limit, "_volume")
    out = []
    for _, row in rows.iterrows():
        out.append({
            "side": side, "contract": str(row.get("contractSymbol") or ""),
            "strike": _optional_float(row.get("strike")),
            "volume": _optional_float(row.get("volume")),
            "open_interest": _optional_float(row.get("openInterest")),
            "implied_volatility": _optional_float(row.get("impliedVolatility")),
        })
    return out


def summarize_chain(ticker: str, expiration: str, calls, puts,
                    *, as_of: str | None = None) -> dict[str, Any]:
    call_volume = _sum(calls, "volume")
    put_volume = _sum(puts, "volume")
    call_oi = _sum(calls, "openInterest")
    put_oi = _sum(puts, "openInterest")
    return {
        "ticker": ticker.upper(), "expiration": expiration,
        "as_of": as_of or datetime.now().isoformat(timespec="seconds"),
        "call_volume": call_volume, "put_volume": put_volume,
        "put_call_volume_ratio": (
            round(put_volume / call_volume, 3)
            if call_volume not in (None, 0) and put_volume is not None else None
        ),
        "call_open_interest": call_oi, "put_open_interest": put_oi,
        "put_call_oi_ratio": (
            round(put_oi / call_oi, 3)
            if call_oi not in (None, 0) and put_oi is not None else None
        ),
        "top_contracts": _top(calls, "call") + _top(puts, "put"),
        "interpretation_limit": (
            "Snapshot of chain volume/open interest only; it does not identify buyer/seller "
            "direction and is not a real-time whale-flow feed."
        ),
    }


def fetch_snapshot(ticker: str, *, max_days_to_expiry: int = 45) -> dict[str, Any] | None:
    import yfinance as yf

    instrument = yf.Ticker(ticker.upper())
    expirations = list(instrument.options or [])
    today = date.today()
    eligible = []
    for value in expirations:
        try:
            days = (date.fromisoformat(value) - today).days
        except ValueError:
            continue
        if 1 <= days <= max_days_to_expiry:
            eligible.append((days, value))
    if not eligible:
        return None
    expiration = min(eligible)[1]
    chain = instrument.option_chain(expiration)
    return summarize_chain(ticker, expiration, chain.calls, chain.puts)
