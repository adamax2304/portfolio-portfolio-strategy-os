"""Relative Strength (v2.0 Phase 2) — rule-based, no LLM, no network in tests
(PriceProvider is a fake with canned Quote-like objects). Mirrors
tests/test_market_regime.py's shape since relative_strength.py deliberately
mirrors market_regime.py's."""
from types import SimpleNamespace

from app.config import Config
from services import relative_strength


def _cfg():
    return Config(load_env=False)


def _quote(return_20d_pct=None, ok=True):
    return SimpleNamespace(ok=ok, return_20d_pct=return_20d_pct)


class _FakeProvider:
    def __init__(self, quotes: dict):
        self._quotes = quotes

    def get_quote(self, ticker, use_cache=True, include_metadata=True):
        return self._quotes.get(ticker, SimpleNamespace(ok=False, return_20d_pct=None))


# --- compute -----------------------------------------------------------------
def test_compute_ok_reads_spy_return():
    cfg = _cfg()
    provider = _FakeProvider({"SPY": _quote(return_20d_pct=6.4)})
    result = relative_strength.compute(cfg, provider)
    assert result["status"] == "ok"
    assert result["benchmark_ticker"] == "SPY"
    assert result["return_20d_pct"] == 6.4


def test_compute_partial_when_spy_quote_not_ok():
    cfg = _cfg()
    provider = _FakeProvider({"SPY": SimpleNamespace(ok=False, return_20d_pct=None)})
    result = relative_strength.compute(cfg, provider)
    assert result["status"] == "partial"
    assert result["return_20d_pct"] is None


def test_compute_partial_when_return_missing():
    cfg = _cfg()
    provider = _FakeProvider({"SPY": _quote(return_20d_pct=None, ok=True)})
    result = relative_strength.compute(cfg, provider)
    assert result["status"] == "partial"


def test_compute_error_when_provider_raises():
    cfg = _cfg()

    class _RaisingProvider:
        def get_quote(self, *a, **k):
            raise RuntimeError("network down")

    result = relative_strength.compute(cfg, _RaisingProvider())
    assert result["status"] == "error"
    assert result["return_20d_pct"] is None
    assert "network down" in result["error"]


# --- classify ------------------------------------------------------------------
def test_classify_leading_when_excess_above_threshold():
    result = relative_strength.classify(15.0, 5.0)   # +10 excess
    assert result["tier"] == "Leading"
    assert result["excess_return_pct"] == 10.0
    assert result["benchmark_ticker"] == "SPY"


def test_classify_lagging_when_excess_below_threshold():
    result = relative_strength.classify(-2.0, 8.0)   # -10 excess
    assert result["tier"] == "Lagging"
    assert result["excess_return_pct"] == -10.0


def test_classify_in_line_between_thresholds():
    result = relative_strength.classify(6.0, 5.0)   # +1 excess, default band is +-5
    assert result["tier"] == "In-line"


def test_classify_boundary_values_are_inclusive():
    result = relative_strength.classify(10.0, 5.0)   # exactly +5 excess
    assert result["tier"] == "Leading"
    result = relative_strength.classify(0.0, 5.0)   # exactly -5 excess
    assert result["tier"] == "Lagging"


def test_classify_none_when_either_input_missing():
    assert relative_strength.classify(None, 5.0) is None
    assert relative_strength.classify(10.0, None) is None
    assert relative_strength.classify(None, None) is None


def test_classify_respects_custom_thresholds():
    cfg = SimpleNamespace(strategy={"relative_strength": {
        "leading_min_pct": 2.0, "lagging_max_pct": -2.0,
    }})
    result = relative_strength.classify(4.0, 2.0, cfg=cfg)   # +2 excess
    assert result["tier"] == "Leading"
