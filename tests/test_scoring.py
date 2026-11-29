"""Core scoring engine (ТЗ §18) — additive weights + report threshold."""
from services import scoring

CORE_WEIGHTS = {
    "sector_underweight": 3, "sector_missing": 4, "drawdown_attractive": 2,
    "valuation_gate_passed": 2, "thesis_alive": 2, "quality_asset": 1,
    "news_positive_or_neutral": 1, "sector_overweight": -3,
    "valuation_gate_failed": -3, "bad_company_news": -3, "hype_overload": -2,
}
THRESHOLDS = {"drawdown_starter": -10, "rsi_overbought": 70}
SCORING_CFG = {"core_score": {"weights": CORE_WEIGHTS, "include_in_report_if": 5}}


def test_score_sums_only_true_features():
    feats = {"sector_underweight": True, "drawdown_attractive": True,
             "thesis_alive": True, "news_positive_or_neutral": True}
    assert scoring.score(feats, CORE_WEIGHTS) == 8


def test_underweight_dip_passes_threshold():
    quote = {"rsi": 45, "drawdown_pct": -12}   # attractive dip, not overbought
    total, feats, include = scoring.score_core_candidate(
        "underweight", quote, SCORING_CFG, THRESHOLDS)
    assert feats["sector_underweight"] and feats["drawdown_attractive"]
    assert not feats["hype_overload"]
    assert total == 8          # +3 +2 +2(thesis) +1(news)
    assert include is True


def test_overweight_hyped_is_penalised_and_excluded():
    quote = {"rsi": 78, "drawdown_pct": -2}    # near high, overbought
    total, feats, include = scoring.score_core_candidate(
        "overweight", quote, SCORING_CFG, THRESHOLDS,
        valuation_gate="failed", bad_company_news=True)
    assert feats["sector_overweight"] and feats["hype_overload"]
    assert feats["valuation_gate_failed"] and feats["bad_company_news"]
    assert total < 0
    assert include is False


def test_missing_sector_scores_higher_than_underweight():
    quote = {"rsi": 50, "drawdown_pct": -5}
    miss, _, _ = scoring.score_core_candidate("missing", quote, SCORING_CFG, THRESHOLDS)
    under, _, _ = scoring.score_core_candidate("underweight", quote, SCORING_CFG, THRESHOLDS)
    assert miss > under        # sector_missing (+4) > sector_underweight (+3)


def test_threshold_boundary():
    assert scoring.include_in_report(5, 5) is True
    assert scoring.include_in_report(4.9, 5) is False
