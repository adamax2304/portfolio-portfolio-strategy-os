"""Opportunity engine (ТЗ §7.2, §18 opportunity_score)."""
from types import SimpleNamespace

from services import opportunity

OPP_WEIGHTS = {
    "quality_dip": 3, "post_earnings_overreaction": 2, "institutional_accumulation": 2,
    "positive_news_catalyst": 3, "negative_news_catalyst": -4,
    "strong_sector_thesis": 2, "technical_support": 1, "sector_crowded": -2,
    "valuation_extreme": -3,
}
THRESHOLDS = {"rsi_oversold": 30, "near_high_pct": -5}


def _q(**kw):
    kw.setdefault("ok", True)
    return SimpleNamespace(**kw)


def test_quality_dip_features():
    feats = opportunity.build_opportunity_features(
        _q(rsi=45, drawdown_pct=-15, price=100, ma200=95), "underweight", False, THRESHOLDS)
    assert feats["quality_dip"] and feats["technical_support"]
    assert not feats["valuation_extreme"] and not feats["sector_crowded"]


def test_overreaction_and_institutional():
    feats = opportunity.build_opportunity_features(
        _q(rsi=25, drawdown_pct=-20, price=80, ma200=90), "underweight", True, THRESHOLDS)
    assert feats["post_earnings_overreaction"]        # deep dip + oversold
    assert feats["institutional_accumulation"]
    assert not feats["technical_support"]             # price below MA200


def test_valuation_extreme_and_crowded_penalise():
    feats = opportunity.build_opportunity_features(
        _q(rsi=80, drawdown_pct=-1, price=100, ma200=90), "overweight", False, THRESHOLDS)
    assert feats["valuation_extreme"] and feats["sector_crowded"]
    from services import scoring
    assert scoring.score(feats, OPP_WEIGHTS) < 4     # excluded by threshold


class _Cfg:
    scoring = {"opportunity_score": {"weights": OPP_WEIGHTS, "include_in_report_if": 4}}
    target_allocations = {"ai_semiconductors": 7.5, "healthcare_medtech_pharma": 20}
    technical_thresholds = THRESHOLDS
    strategy = {"strategic_universe": {"opportunity_deep_review_limit": 18,
        "news_catalyst": {
            "enabled": True, "allowed_source_tiers": ["official", "trusted"],
            "allowed_event_strengths": ["medium", "high"],
            "allowed_catalyst_qualities": ["medium", "strong"],
            "reject_if_already_priced_in": ["likely"],
            "require_positive_sentiment": True,
        }}}
    _map = {"NVDA": "ai_semiconductors", "XLV": "healthcare_medtech_pharma"}

    def sector_of(self, t):
        return self._map.get(t.upper())


def test_find_opportunities_ranks_and_flags_institutional():
    cfg = _Cfg()
    quotes = {
        "NVDA": _q(rsi=45, drawdown_pct=-15, price=100, ma200=95),   # quality dip
        "XLV": _q(rsi=80, drawdown_pct=-1, price=100, ma200=90),     # extended, excluded
    }
    whale = {"NVDA": [SimpleNamespace(
        actor="Berkshire Hathaway", direction="increased", filed_at="2026-05-15",
        accession="0001067983-26-000001", delta_pct=20.0,
    )]}
    opps = opportunity.find_opportunities(cfg, {"ai_semiconductors": "underweight",
                                                "healthcare_medtech_pharma": "overweight"},
                                          quotes, whale_by_ticker=whale)
    tickers = {o["ticker"] for o in opps}
    assert "NVDA" in tickers and "XLV" not in tickers
    nvda = next(o for o in opps if o["ticker"] == "NVDA")
    # Delayed 13F remains ownership context, not a timing catalyst.
    # quality_dip +3, support +1, thesis_sector +2 = 6
    assert nvda["score"] == 6
    assert nvda["ownership_context"] is True
    assert nvda["timing_ownership_confirmation"] is False
    assert nvda["institutional"] is False
    assert "Berkshire Hathaway" in nvda["whale_actors"]
    evidence = nvda["institutional_evidence"][0]
    assert evidence["filed_at"] == "2026-05-15"
    assert evidence["url"].startswith("https://www.sec.gov/Archives/")


def test_reduced_or_exited_13f_is_not_counted_as_accumulation():
    cfg = _Cfg()
    quotes = {"NVDA": _q(rsi=45, drawdown_pct=-15, price=100, ma200=95)}
    whale = {"NVDA": [SimpleNamespace(
        actor="Bridgewater", direction="reduced", filed_at="2026-05-15",
        accession="0001350694-26-000002", delta_pct=-61.5,
    )]}
    result = opportunity.find_opportunities(
        cfg, {"ai_semiconductors": "underweight"}, quotes, whale_by_ticker=whale
    )
    nvda = next(row for row in result if row["ticker"] == "NVDA")
    assert nvda["institutional"] is False
    assert nvda["institutional_evidence"] == []
    assert nvda["ownership_red_flags"][0]["direction"] == "reduced"


def test_trusted_positive_news_can_admit_strategy_fit_opportunity_after_review():
    cfg = _Cfg()
    quotes = {"NVDA": _q(rsi=50, drawdown_pct=-6, price=100, ma200=95)}
    reviews = [{
        "ticker": "NVDA", "headline": "Nvidia wins a material new contract",
        "source": "Reuters", "source_tier": "trusted", "sentiment": "positive",
        "event_type": "contract", "event_strength": "high",
        "catalyst_quality": "strong", "already_priced_in": "unlikely",
        "url": "https://example.test/nvda-contract",
    }]
    result = opportunity.find_opportunities(
        cfg, {"ai_semiconductors": "underweight"}, quotes,
        news_reviews=reviews, allowed_tickers={"NVDA"},
        sector_by_ticker={"NVDA": "ai_semiconductors"},
    )

    assert result[0]["type"] == "news_catalyst"
    assert result[0]["news_triggered"] is True
    assert result[0]["news_catalyst"]["source"] == "Reuters"


def test_untrusted_or_out_of_strategy_news_cannot_create_opportunity():
    cfg = _Cfg()
    quotes = {
        "NVDA": _q(rsi=50, drawdown_pct=-6, price=100, ma200=95),
        "MEME": _q(rsi=50, drawdown_pct=-6, price=10, ma200=9),
    }
    reviews = [{
        "ticker": "NVDA", "headline": "Anonymous bullish claim",
        "source": "Social", "source_tier": "social", "sentiment": "positive",
        "event_type": "product", "event_strength": "high",
        "catalyst_quality": "strong", "already_priced_in": "unlikely",
    }]
    result = opportunity.find_opportunities(
        cfg, {"ai_semiconductors": "underweight"}, quotes,
        news_reviews=reviews, allowed_tickers={"NVDA"},
        sector_by_ticker={"NVDA": "ai_semiconductors"},
    )
    assert result == []


def test_positive_narrative_acceleration_is_research_hint_not_catalyst():
    cfg = _Cfg()
    quotes = {"NVDA": _q(rsi=50, drawdown_pct=-2, price=100, ma200=95)}
    narrative = {
        "NVDA": {
            "accelerating": True, "direction": "positive",
            "mention_count": 4, "source_count": 3,
            "source": "public_media_velocity",
        }
    }

    result = opportunity.find_opportunities(
        cfg, {"ai_semiconductors": "underweight"}, quotes,
        allowed_tickers={"NVDA"}, sector_by_ticker={"NVDA": "ai_semiconductors"},
        narrative_by_ticker=narrative,
    )

    assert len(result) == 1
    assert result[0]["subtype"] == "SPECIAL_SITUATION"
    assert result[0]["narrative_only_research_hint"] is True
    assert result[0]["discovery_source"] == "NARRATIVE_ACCELERATION"
    assert result[0]["news_triggered"] is False
