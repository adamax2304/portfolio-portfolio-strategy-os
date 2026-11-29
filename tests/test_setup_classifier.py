"""Rule-based speculative setup classification (v2.0 Module A) — no LLM call."""
from types import SimpleNamespace

from services import setup_classifier


def _feats(**kw) -> dict:
    base = {
        "breakout_setup": False, "event_momentum": False, "event_catalyst": False,
        "narrative_acceleration": False, "whale_activity": False, "insider_buying": False,
        "already_pumped_too_much": False, "poor_liquidity": False,
    }
    base.update(kw)
    return base


def _q(**kw):
    return SimpleNamespace(**kw)


def test_catalyst_trade_takes_priority_over_everything_else():
    feats = _feats(event_catalyst=True, event_momentum=True, breakout_setup=True)
    result = setup_classifier.classify(feats, _q(price=100, ma20=95, ma50=90, rsi=65))
    assert result["setup_type"] == setup_classifier.CATALYST_TRADE


def test_event_driven_when_only_momentum_event_fires():
    feats = _feats(event_momentum=True, breakout_setup=True)
    result = setup_classifier.classify(feats, _q(price=100, ma20=95, ma50=90, rsi=65))
    assert result["setup_type"] == setup_classifier.EVENT_DRIVEN


def test_momentum_breakout_when_price_above_both_mas_in_rsi_band():
    feats = _feats(breakout_setup=True)
    result = setup_classifier.classify(feats, _q(price=105, ma20=100, ma50=95, rsi=65))
    assert result["setup_type"] == setup_classifier.MOMENTUM_BREAKOUT


def test_pullback_continuation_uptrend_intact_price_between_mas():
    feats = _feats()
    # ma20 > ma50 (uptrend), price sits between them, RSI neutral (default band 40-55)
    result = setup_classifier.classify(feats, _q(price=97, ma20=100, ma50=95, rsi=47))
    assert result["setup_type"] == setup_classifier.PULLBACK_CONTINUATION


def test_mean_reversion_oversold_rsi_price_still_above_ma50():
    feats = _feats()
    result = setup_classifier.classify(feats, _q(price=96, ma20=100, ma50=95, rsi=30))
    assert result["setup_type"] == setup_classifier.MEAN_REVERSION


def test_fallback_when_nothing_matches_cleanly():
    feats = _feats(whale_activity=True)  # a real candidate reason, but not a technical pattern
    result = setup_classifier.classify(feats, _q(price=100, ma20=None, ma50=None, rsi=None))
    assert result["setup_type"] == setup_classifier.FALLBACK


def test_missing_quote_fields_fall_back_cleanly():
    feats = _feats()
    result = setup_classifier.classify(feats, None)
    assert result["setup_type"] == setup_classifier.FALLBACK


def test_config_overrides_pullback_and_mean_reversion_thresholds():
    feats = _feats()
    cfg = SimpleNamespace(speculative_cfg={
        "setup_classification": {
            "pullback_rsi_low": 20, "pullback_rsi_high": 30, "mean_reversion_rsi_max": 15,
        }
    })
    # RSI 47 no longer lands in the narrowed 20-30 pullback band, and price is
    # still above ma50, but rsi 47 is also above the narrowed mean-reversion
    # ceiling of 15 => falls through to the generic fallback label.
    result = setup_classifier.classify(feats, _q(price=97, ma20=100, ma50=95, rsi=47), cfg=cfg)
    assert result["setup_type"] == setup_classifier.FALLBACK

    # But RSI 12 now clears the narrowed oversold ceiling of 15.
    result = setup_classifier.classify(feats, _q(price=96, ma20=100, ma50=95, rsi=12), cfg=cfg)
    assert result["setup_type"] == setup_classifier.MEAN_REVERSION


def test_rationale_is_always_a_nonempty_string():
    feats = _feats()
    result = setup_classifier.classify(feats, _q(price=100, ma20=None, ma50=None, rsi=None))
    assert isinstance(result["rationale"], str) and result["rationale"]


# --- classify_volume (v2.0 Volume Intelligence) — no LLM call ---------------
# --- Batch 18: intraday_context genuinely changes the returned setup_type --
def test_classify_appends_intraday_conflict_suffix_when_flagged():
    feats = _feats(breakout_setup=True)
    result = setup_classifier.classify(
        feats, _q(price=105, ma20=100, ma50=95, rsi=65),
        intraday_context={"intraday_conflict": True})
    assert result["setup_type"] == "Momentum Breakout (Intraday Conflict)"
    assert "conflicts with the daily trend" in result["rationale"]


def test_classify_no_suffix_when_intraday_agrees():
    feats = _feats(breakout_setup=True)
    result = setup_classifier.classify(
        feats, _q(price=105, ma20=100, ma50=95, rsi=65),
        intraday_context={"intraday_conflict": False})
    assert result["setup_type"] == setup_classifier.MOMENTUM_BREAKOUT


def test_classify_no_suffix_without_intraday_context():
    feats = _feats(breakout_setup=True)
    result = setup_classifier.classify(feats, _q(price=105, ma20=100, ma50=95, rsi=65))
    assert result["setup_type"] == setup_classifier.MOMENTUM_BREAKOUT


def test_classify_intraday_conflict_suffix_applies_to_fallback_too():
    feats = _feats()
    result = setup_classifier.classify(
        feats, _q(price=100, ma20=100, ma50=100, rsi=50),
        intraday_context={"intraday_conflict": True})
    assert result["setup_type"] == "Momentum (Intraday Conflict)"


def test_classify_volume_tiers_by_ratio():
    assert setup_classifier.classify_volume(_q(volume_ratio=0.5))["volume_tier"] == "Low"
    assert setup_classifier.classify_volume(_q(volume_ratio=1.5))["volume_tier"] == "Normal"
    assert setup_classifier.classify_volume(_q(volume_ratio=2.5))["volume_tier"] == "Elevated"
    assert setup_classifier.classify_volume(_q(volume_ratio=5.0))["volume_tier"] == "Extreme"


def test_classify_volume_tier_boundaries_are_inclusive():
    assert setup_classifier.classify_volume(_q(volume_ratio=2.0))["volume_tier"] == "Elevated"
    assert setup_classifier.classify_volume(_q(volume_ratio=4.0))["volume_tier"] == "Extreme"


def test_classify_liquidity_tiers_by_dollar_volume():
    assert setup_classifier.classify_volume(
        _q(avg_dollar_volume=100_000))["liquidity_tier"] == "Thin"
    assert setup_classifier.classify_volume(
        _q(avg_dollar_volume=1_000_000))["liquidity_tier"] == "Adequate"
    assert setup_classifier.classify_volume(
        _q(avg_dollar_volume=10_000_000))["liquidity_tier"] == "Deep"


def test_classify_volume_unknown_when_data_missing():
    result = setup_classifier.classify_volume(_q(volume_ratio=None, avg_dollar_volume=None))
    assert result == {"volume_tier": "Unknown", "liquidity_tier": "Unknown"}


def test_classify_volume_config_overrides_thresholds():
    cfg = SimpleNamespace(speculative_cfg={
        "volume_intelligence": {"elevated_ratio": 1.2, "extreme_ratio": 1.8,
                                "thin_liquidity_usd": 1000, "deep_liquidity_usd": 2000}
    })
    result = setup_classifier.classify_volume(_q(volume_ratio=1.5, avg_dollar_volume=1500), cfg=cfg)
    assert result == {"volume_tier": "Elevated", "liquidity_tier": "Adequate"}
