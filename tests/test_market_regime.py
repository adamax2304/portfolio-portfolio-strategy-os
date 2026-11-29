"""Market regime detection — rule-based, no LLM, no network in tests
(PriceProvider is a fake with canned Quote-like objects)."""
from types import SimpleNamespace

from app.config import Config
from services import market_regime


def _cfg():
    return Config(load_env=False)


def _quote(price=None, ma50=None, ma200=None, ok=True):
    return SimpleNamespace(ok=ok, price=price, ma50=ma50, ma200=ma200)


class _FakeProvider:
    def __init__(self, quotes: dict):
        self._quotes = quotes

    def get_quote(self, ticker, use_cache=True, include_metadata=True):
        return self._quotes.get(ticker, SimpleNamespace(ok=False))


# --- _vix_level ----------------------------------------------------------------
def test_vix_level_thresholds():
    thresholds = {"vix_low": 15, "vix_high": 25}
    assert market_regime._vix_level(12.0, thresholds) == "low"
    assert market_regime._vix_level(20.0, thresholds) == "medium"
    assert market_regime._vix_level(30.0, thresholds) == "high"
    assert market_regime._vix_level(None, thresholds) is None


# --- _trend ----------------------------------------------------------------------
def test_trend_bull_when_price_above_ma50_above_ma200():
    assert market_regime._trend(_quote(price=100, ma50=95, ma200=90)) == "bull"


def test_trend_bear_when_price_below_ma50_below_ma200():
    assert market_regime._trend(_quote(price=80, ma50=90, ma200=95)) == "bear"


def test_trend_range_when_mas_not_stacked():
    assert market_regime._trend(_quote(price=90, ma50=95, ma200=85)) == "range"


def test_trend_none_when_data_missing():
    assert market_regime._trend(_quote(price=None, ma50=95, ma200=90)) is None


# --- detect ------------------------------------------------------------------------
def test_detect_bull_low_vix():
    cfg = _cfg()
    provider = _FakeProvider({
        "^VIX": _quote(price=12.0),
        "QQQ": _quote(price=500, ma50=480, ma200=450),
    })
    result = market_regime.detect(cfg, provider)
    assert result["status"] == "ok"
    assert result["regime"] == "bull"
    assert result["vix_level"] == "low"
    assert result["trend"] == "bull"
    assert "Buy dips" in result["preferred_strategy"]


def test_detect_high_volatility_overrides_trend():
    """Regime bucket is "high_volatility" whenever VIX is high — regardless
    of the underlying trend, matching the user's 4-category Bull/Bear/Range/
    High-volatility request (high vol is its own bucket, not a bull/bear
    sub-state)."""
    cfg = _cfg()
    provider = _FakeProvider({
        "^VIX": _quote(price=35.0),
        "QQQ": _quote(price=500, ma50=480, ma200=450),   # would otherwise be "bull"
    })
    result = market_regime.detect(cfg, provider)
    assert result["status"] == "ok"
    assert result["regime"] == "high_volatility"
    assert result["vix_level"] == "high"
    assert result["trend"] == "bull"   # still reported, just not the top-level regime


def test_detect_bear_medium_vix():
    cfg = _cfg()
    provider = _FakeProvider({
        "^VIX": _quote(price=20.0),
        "QQQ": _quote(price=400, ma50=420, ma200=450),
    })
    result = market_regime.detect(cfg, provider)
    assert result["regime"] == "bear"
    assert "Avoid longs" in result["preferred_strategy"]


def test_detect_partial_when_vix_unavailable():
    cfg = _cfg()
    provider = _FakeProvider({
        "^VIX": SimpleNamespace(ok=False),
        "QQQ": _quote(price=500, ma50=480, ma200=450),
    })
    result = market_regime.detect(cfg, provider)
    assert result["status"] == "partial"
    assert result["regime"] is None
    assert result["trend"] == "bull"   # whatever WAS available is still reported


def test_detect_error_when_provider_raises():
    cfg = _cfg()

    class _RaisingProvider:
        def get_quote(self, *a, **k):
            raise RuntimeError("network down")

    result = market_regime.detect(cfg, _RaisingProvider())
    assert result["status"] == "error"
    assert result["regime"] is None
    assert "network down" in result["error"]


def test_detect_respects_custom_thresholds():
    cfg = _cfg()
    cfg.strategy["market_regime"] = {"vix_low": 10, "vix_high": 18}
    provider = _FakeProvider({
        "^VIX": _quote(price=20.0),   # "medium" under defaults (15/25), "high" under this override (10/18)
        "QQQ": _quote(price=500, ma50=480, ma200=450),
    })
    result = market_regime.detect(cfg, provider)
    assert result["vix_level"] == "high"
    assert result["regime"] == "high_volatility"
