"""Short Interest Intelligence (v2.0) — free via yfinance's `.info`, faked
here (no network in tests) by injecting info_fetcher."""
from types import SimpleNamespace

from services import short_interest


def test_fetch_ok_converts_fraction_to_percent():
    result = short_interest.fetch("GME", info_fetcher=lambda t: {
        "shortPercentOfFloat": 0.24, "shortRatio": 3.5,
    })
    assert result["status"] == "ok"
    assert result["short_percent_of_float"] == 24.0
    assert result["short_ratio"] == 3.5


def test_fetch_partial_when_field_missing():
    result = short_interest.fetch("AAPL", info_fetcher=lambda t: {"shortRatio": 2.1})
    assert result["status"] == "partial"
    assert result["short_percent_of_float"] is None


def test_fetch_error_when_fetcher_raises():
    def _raise(ticker):
        raise RuntimeError("rate limited")
    result = short_interest.fetch("AAPL", info_fetcher=_raise)
    assert result["status"] == "error"
    assert result["short_percent_of_float"] is None
    assert "rate limited" in result["error"]


def test_fetch_handles_none_info():
    result = short_interest.fetch("AAPL", info_fetcher=lambda t: None)
    assert result["status"] == "partial"


# --- classify ------------------------------------------------------------------
def test_classify_tiers_by_percent():
    assert short_interest.classify(2.0) == "Low"
    assert short_interest.classify(15.0) == "Elevated"
    assert short_interest.classify(25.0) == "High"


def test_classify_boundaries_are_inclusive():
    assert short_interest.classify(10.0) == "Elevated"
    assert short_interest.classify(20.0) == "High"


def test_classify_none_when_missing():
    assert short_interest.classify(None) is None


def test_classify_respects_custom_thresholds():
    cfg = SimpleNamespace(strategy={"short_interest": {"elevated_pct": 5.0, "high_pct": 12.0}})
    assert short_interest.classify(6.0, cfg=cfg) == "Elevated"
    assert short_interest.classify(13.0, cfg=cfg) == "High"
