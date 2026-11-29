"""Rule-based speculative setup classification — no LLM call.

Labels a speculative candidate's technical/catalyst shape purely from data
`speculative.build_speculative_features()` and `technicals.py` already
compute by the time a candidate reaches `_make_speculative_signal`. Same
"free, deterministic" precedent as `market_regime.py`: informational context
for entry optimization and Telegram rendering, never a new gate that blocks
a signal.
"""
from __future__ import annotations

from typing import Any

MOMENTUM_BREAKOUT = "Momentum Breakout"
PULLBACK_CONTINUATION = "Pullback Continuation"
MEAN_REVERSION = "Mean Reversion"
CATALYST_TRADE = "Catalyst Trade"
EVENT_DRIVEN = "Event Driven"
FALLBACK = "Momentum"


def _get(quote: Any, attr: str) -> Any:
    if quote is None:
        return None
    if isinstance(quote, dict):
        return quote.get(attr)
    return getattr(quote, attr, None)


def classify(feats: dict[str, Any], quote: Any, cfg=None,
            intraday_context: dict[str, Any] | None = None) -> dict[str, str]:
    """Return {"setup_type": ..., "rationale": ...}. Priority mirrors the
    thesis-bullet ordering already used in
    trade_signals.py::_make_speculative_signal, so the label agrees with
    what the thesis text says.

    `intraday_context` (Batch 18): when the majority of available 1H/4H/
    15m/5m bars move against the daily trend (see
    trade_signals.py::_intraday_context), the returned setup_type itself
    gets an " (Intraday Conflict)" suffix — a real, distinct label (it
    lands in trade_signals.setup_type and therefore in
    db.win_rate_by_setup_type's own bucket), not just a note shown
    alongside. The underlying daily-technical classification is left
    unchanged — intraday noise doesn't retroactively rewrite what pattern
    exists on the daily chart, only how confidently "right now" fits it."""
    result = _classify_base(feats, quote, cfg)
    if intraday_context and intraday_context.get("intraday_conflict"):
        result = {
            "setup_type": f"{result['setup_type']} (Intraday Conflict)",
            "rationale": (f"{result['rationale']} — recent 1H/4H/15m/5m price action "
                         "conflicts with the daily trend"),
        }
    return result


def _classify_base(feats: dict[str, Any], quote: Any, cfg=None) -> dict[str, str]:
    if feats.get("event_catalyst"):
        return {
            "setup_type": CATALYST_TRADE,
            "rationale": "High-priority news event cleared the deterministic trigger gate",
        }
    if feats.get("event_momentum"):
        return {
            "setup_type": EVENT_DRIVEN,
            "rationale": "Intraday price/relative-volume event cleared the deterministic trigger gate",
        }
    if feats.get("breakout_setup"):
        return {
            "setup_type": MOMENTUM_BREAKOUT,
            "rationale": "Price above both MA20 and MA50 with RSI in the breakout band",
        }

    thresholds = cfg.speculative_cfg.get("setup_classification", {}) if cfg is not None else {}
    pullback_lo = float(thresholds.get("pullback_rsi_low", 40))
    pullback_hi = float(thresholds.get("pullback_rsi_high", 55))
    mean_reversion_max = float(thresholds.get("mean_reversion_rsi_max", 35))

    price = _get(quote, "price")
    ma20 = _get(quote, "ma20")
    ma50 = _get(quote, "ma50")
    rsi = _get(quote, "rsi")

    if (price is not None and ma20 is not None and ma50 is not None and rsi is not None
            and ma20 > ma50 and ma50 < price < ma20 and pullback_lo <= rsi <= pullback_hi):
        return {
            "setup_type": PULLBACK_CONTINUATION,
            "rationale": "Uptrend intact (MA20 > MA50) with price pulled back toward MA20/MA50, RSI neutral",
        }

    if (rsi is not None and rsi <= mean_reversion_max
            and price is not None and ma50 is not None and price > ma50):
        return {
            "setup_type": MEAN_REVERSION,
            "rationale": "RSI oversold while price remains above MA50 — a dip inside a larger uptrend",
        }

    return {
        "setup_type": FALLBACK,
        "rationale": "No single technical/catalyst pattern matched cleanly",
    }


def classify_volume(quote: Any, cfg=None) -> dict[str, str]:
    """Volume Intelligence (v2.0): pure tiering of Quote.volume_ratio/
    avg_dollar_volume — both already computed by PriceProvider.get_quote(),
    no new data fetch. Same "free, deterministic, no LLM" precedent as
    classify() above and market_regime.py."""
    thresholds = cfg.speculative_cfg.get("volume_intelligence", {}) if cfg is not None else {}
    elevated_min = float(thresholds.get("elevated_ratio", 2.0))
    extreme_min = float(thresholds.get("extreme_ratio", 4.0))
    thin_max_usd = float(thresholds.get("thin_liquidity_usd", 500_000))
    deep_min_usd = float(thresholds.get("deep_liquidity_usd", 5_000_000))

    ratio = _get(quote, "volume_ratio")
    if ratio is None:
        volume_tier = "Unknown"
    elif ratio >= extreme_min:
        volume_tier = "Extreme"
    elif ratio >= elevated_min:
        volume_tier = "Elevated"
    elif ratio >= 1.0:
        volume_tier = "Normal"
    else:
        volume_tier = "Low"

    dollar_vol = _get(quote, "avg_dollar_volume")
    if dollar_vol is None:
        liquidity_tier = "Unknown"
    elif dollar_vol < thin_max_usd:
        liquidity_tier = "Thin"
    elif dollar_vol >= deep_min_usd:
        liquidity_tier = "Deep"
    else:
        liquidity_tier = "Adequate"

    return {"volume_tier": volume_tier, "liquidity_tier": liquidity_tier}
