"""Corporate Actions Safety Check (Batch 17.8).

Splits and dividends are ALREADY correctly adjusted across the FULL OHLC
(not just Close) by yfinance's auto_adjust=True — used everywhere in this
project already. Confirmed live against a real split-crossing date, not
assumed: raw vs adjusted history for the same range showed a uniformly
scaled OHLC relationship, proving the adjustment applies consistently to
every price column.

What free data genuinely CANNOT do: reliably track ticker renames/symbol
changes. That needs a paid reference-data service mapping historical
CIK-to-symbol changes — no free source was found. This module does NOT
attempt it; a renamed ticker will just look like "data unavailable" under
its old symbol, which is honest (not silently wrong), if not complete.

What this module DOES do: flag a suspicious single-day discontinuity that
doesn't look like normal volatility for this ticker — a possible sign of
an unadjusted action slipping through, a bad data point, or a real halt/
gap the user should double-check before trusting entry/stop levels built
from it. Advisory only, same as every other Module 16/17 confirmation.
"""
from __future__ import annotations

import pandas as pd


def normalize_per_share_snapshot(snapshot: dict, split_events: list[dict]) -> dict:
    """Convert dated EPS and target-consensus observations to current share basis."""
    row = dict(snapshot)
    prior_status = (row.get("corporate_action_normalization") or {}).get("status")
    if prior_status == "ADJUSTED":
        return row
    captured = str(row.get("captured_at") or row.get("snapshot_date") or "")[:10]
    applied = []
    for event in sorted(split_events, key=lambda item: str(item.get("effective_date") or "")):
        effective = str(event.get("effective_date") or "")[:10]
        factor = float(event.get("factor") or 0)
        if not captured or not effective or captured >= effective or factor <= 0:
            continue
        for key in ("eps", "eps_high", "eps_low", "target_consensus",
                    "target_high", "target_low", "mean", "high", "low"):
            if isinstance(row.get(key), (int, float)):
                row[key] = row[key] / factor
        for horizon in ("fy1", "fy2"):
            nested = row.get(horizon)
            if not isinstance(nested, dict):
                continue
            nested = dict(nested)
            for key in ("eps", "eps_high", "eps_low"):
                if isinstance(nested.get(key), (int, float)):
                    nested[key] = nested[key] / factor
            row[horizon] = nested
        applied.append({"split_factor": factor, "split_date": effective})
    row["corporate_action_normalization"] = {
        "status": "ADJUSTED" if applied else "NO_ADJUSTMENT_REQUIRED",
        "applied_splits": applied,
    }
    return row


def normalize_target_pair(previous: float | None, current: float | None,
                          action_date: str | None, split_events: list[dict]
                          ) -> dict:
    """Put analyst targets on today's share basis or reject ambiguous jumps."""
    old = float(previous) if previous is not None and previous > 0 else None
    new = float(current) if current is not None and current > 0 else None
    result = {
        "previous": old, "current": new, "status": "NO_SPLIT_APPLICABLE",
        "split_factor": None, "split_date": None, "adjusted": False,
    }
    action_day = str(action_date or "")[:10]
    for event in sorted(split_events, key=lambda row: str(row.get("effective_date") or "")):
        effective = str(event.get("effective_date") or "")[:10]
        factor = float(event.get("factor") or 0)
        if not effective or factor <= 0 or not action_day:
            continue
        result["split_factor"] = factor
        result["split_date"] = effective
        if action_day < effective:
            old = old / factor if old is not None else None
            new = new / factor if new is not None else None
            result["status"] = "BOTH_TARGETS_ADJUSTED"
            result["adjusted"] = True
        elif old and new and factor >= 2 and 0.75 <= old / (new * factor) <= 1.25:
            old /= factor
            result["status"] = "MIXED_BASIS_CORRECTED"
            result["adjusted"] = True
        elif old and new and factor >= 2 and 0.75 <= new / (old * factor) <= 1.25:
            new /= factor
            result["status"] = "MIXED_BASIS_CORRECTED"
            result["adjusted"] = True
    result["previous"] = old
    result["current"] = new
    if old and new and (new / old >= 8 or old / new >= 8):
        result["status"] = "IMPLAUSIBLE_TARGET_JUMP_UNVERIFIED"
        result["previous"] = None
        result["current"] = None
    return result


def detect_discontinuity(ohlc: pd.DataFrame, threshold_pct: float = 40.0,
                         lookback: int = 60) -> dict | None:
    """Flags the most recent close-to-close move when it exceeds
    `threshold_pct` in absolute terms, UNLESS this ticker is normally
    that volatile too (move < 5x its own trailing `lookback`-day typical
    daily move) — so a genuinely volatile small-cap having a big news day
    isn't flagged just for being volatile; a quiet ticker suddenly jumping
    past the threshold always is, regardless of the multiple."""
    close = ohlc["close"]
    if len(close) < lookback + 2:
        return None
    daily_pct = close.pct_change().abs() * 100.0
    recent = daily_pct.iloc[-(lookback + 1):-1]
    typical = recent.median()
    latest = daily_pct.iloc[-1]
    if pd.isna(latest) or pd.isna(typical):
        return None
    if latest < threshold_pct:
        return None
    # Relative check only SUPPRESSES the flag (for a ticker that's simply
    # always this volatile) — it never suppresses on its own when typical
    # is ~0 (a quiet ticker), where any move past threshold_pct is already
    # anomalous by definition and doesn't need a relative comparison too.
    if typical > 0 and latest < typical * 5:
        return None
    return {
        "date": str(close.index[-1].date()),
        "change_pct": round(float(close.iloc[-1] / close.iloc[-2] - 1.0) * 100.0, 2),
        "typical_daily_move_pct": round(float(typical), 2),
        "note": ("Unusually large single-day move vs this ticker's own recent "
                "volatility — verify it isn't a data artifact or an unadjusted "
                "corporate action before trusting entry/stop levels."),
    }
