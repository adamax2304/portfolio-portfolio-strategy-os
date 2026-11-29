"""Scoring engine (ТЗ §18).

Rule-based, additive scores. `features` is a dict of {feature_name: bool}; the
score sums the configured weight for every feature that is True. Weights come
straight from strategy.yaml so they can be recalibrated monthly against
alerts.outcome without touching code.
"""
from __future__ import annotations

from typing import Any


def score(features: dict[str, bool], weights: dict[str, float]) -> float:
    return round(sum(weights.get(name, 0.0) for name, on in features.items() if on), 2)


def include_in_report(total: float, threshold: float) -> bool:
    return total >= threshold


# --- feature builders -------------------------------------------------------
def core_features(
    sector_status: str,
    quote: Any,
    thresholds: dict[str, Any],
    *,
    thesis_alive: bool = True,
    quality_asset: bool = False,
    valuation_gate: str = "neutral",   # passed / failed / neutral
    bad_company_news: bool = False,
) -> dict[str, bool]:
    """Translate real portfolio/price data into the boolean features of §18."""
    rsi = _get(quote, "rsi")
    drawdown = _get(quote, "drawdown_pct")
    dd_starter = float(thresholds.get("drawdown_starter", -10))
    rsi_ob = float(thresholds.get("rsi_overbought", 70))

    drawdown_attractive = drawdown is not None and drawdown <= dd_starter
    hype_overload = rsi is not None and rsi >= rsi_ob

    return {
        "sector_underweight": sector_status in ("underweight",),
        "sector_missing": sector_status == "missing",
        "drawdown_attractive": bool(drawdown_attractive),
        "valuation_gate_passed": valuation_gate == "passed",
        "thesis_alive": bool(thesis_alive),
        "quality_asset": bool(quality_asset),
        "news_positive_or_neutral": not bad_company_news,
        "sector_overweight": sector_status == "overweight",
        "valuation_gate_failed": valuation_gate == "failed",
        "bad_company_news": bool(bad_company_news),
        "hype_overload": bool(hype_overload),
    }


def score_core_candidate(
    sector_status: str,
    quote: Any,
    scoring_cfg: dict[str, Any],
    thresholds: dict[str, Any],
    **kwargs: Any,
) -> tuple[float, dict[str, bool], bool]:
    core = scoring_cfg.get("core_score", {})
    weights = core.get("weights", {})
    threshold = float(core.get("include_in_report_if", 5))
    feats = core_features(sector_status, quote, thresholds, **kwargs)
    total = score(feats, weights)
    return total, feats, include_in_report(total, threshold)


def _get(quote: Any, attr: str) -> Any:
    if quote is None:
        return None
    if isinstance(quote, dict):
        return quote.get(attr)
    return getattr(quote, attr, None)
