"""Sector Context (Batch 23) — deterministic, no LLM, no new paid API.
Reuses relative_strength.compute()/classify() with different
benchmark_ticker values, so provider is faked exactly like
test_relative_strength.py's own fixtures."""
from types import SimpleNamespace

from app.config import Config
from services import sector_context


def _cfg():
    return Config(load_env=False)


def _quote(return_20d_pct=None, ok=True):
    return SimpleNamespace(ok=ok, return_20d_pct=return_20d_pct)


class _FakeProvider:
    def __init__(self, quotes: dict):
        self._quotes = quotes

    def get_quote(self, ticker, use_cache=True, include_metadata=True):
        return self._quotes.get(ticker, SimpleNamespace(ok=False, return_20d_pct=None))


def test_sector_etf_for_known_sector():
    assert sector_context.sector_etf_for("ai_semiconductors") == "SMH"
    assert sector_context.sector_etf_for("healthcare_medtech_pharma") == "XLV"


def test_sector_etf_for_unmapped_sector_is_none_not_a_guess():
    assert sector_context.sector_etf_for("spacex_space_frontier") is None
    assert sector_context.sector_etf_for(None) is None


def test_compute_for_ticker_unavailable_when_sector_unknown(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(cfg, "sector_of", lambda t: None)
    provider = _FakeProvider({})
    result = sector_context.compute_for_ticker(cfg, provider, "ZZZZ", 5.0)
    assert result["sector"] == sector_context.UNAVAILABLE
    assert result["sector_etf"] == sector_context.UNAVAILABLE
    assert result["vs_spy"] is None
    assert result["sector_trend"] == sector_context.UNAVAILABLE
    assert result["sector_alignment"] == sector_context.UNAVAILABLE


def test_compute_for_ticker_leading_vs_spy_and_sector_etf(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(cfg, "sector_of", lambda t: "ai_semiconductors")
    provider = _FakeProvider({
        "SPY": _quote(return_20d_pct=2.0),
        "QQQ": _quote(return_20d_pct=3.0),
        "SMH": _quote(return_20d_pct=4.0),
    })
    result = sector_context.compute_for_ticker(cfg, provider, "AMD", 12.0)
    assert result["sector"] == "ai_semiconductors"
    assert result["sector_etf"] == "SMH"
    assert result["vs_spy"]["tier"] == "Leading"
    assert result["vs_spy"]["benchmark_ticker"] == "SPY"
    # ai_semiconductors is in the QQQ-relevant set
    assert result["vs_qqq"]["tier"] == "Leading"
    assert result["vs_qqq"]["benchmark_ticker"] == "QQQ"
    assert result["vs_sector_etf"]["tier"] == "Leading"
    assert result["vs_sector_etf"]["benchmark_ticker"] == "SMH"
    assert result["sector_trend"] == "up"
    assert result["sector_alignment"] == "aligned"


def test_compute_for_ticker_qqq_omitted_for_non_qqq_relevant_sector(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(cfg, "sector_of", lambda t: "healthcare_medtech_pharma")
    provider = _FakeProvider({
        "SPY": _quote(return_20d_pct=2.0),
        "XLV": _quote(return_20d_pct=1.0),
    })
    result = sector_context.compute_for_ticker(cfg, provider, "PFE", 0.0)
    assert result["vs_qqq"] is None


def test_compute_for_ticker_no_etf_mapping_leaves_sector_etf_fields_unavailable(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(cfg, "sector_of", lambda t: "spacex_space_frontier")
    provider = _FakeProvider({"SPY": _quote(return_20d_pct=2.0)})
    result = sector_context.compute_for_ticker(cfg, provider, "SPCX", 5.0)
    assert result["sector"] == "spacex_space_frontier"
    assert result["sector_etf"] == sector_context.UNAVAILABLE
    assert result["vs_sector_etf"] is None
    assert result["sector_trend"] == sector_context.UNAVAILABLE
    assert result["sector_alignment"] == sector_context.UNAVAILABLE
    # vs_spy still computed independently of the sector-ETF mapping
    assert result["vs_spy"] is not None


def test_compute_for_ticker_sector_etf_fetch_failure_degrades_cleanly(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(cfg, "sector_of", lambda t: "ai_semiconductors")

    class _RaisingProvider(_FakeProvider):
        def get_quote(self, ticker, use_cache=True, include_metadata=True):
            if ticker == "SMH":
                raise RuntimeError("network down")
            return super().get_quote(ticker, use_cache, include_metadata)

    provider = _RaisingProvider({"SPY": _quote(return_20d_pct=2.0), "QQQ": _quote(return_20d_pct=2.0)})
    result = sector_context.compute_for_ticker(cfg, provider, "AMD", 5.0)
    assert result["sector_etf"] == "SMH"
    assert result["vs_sector_etf"] is None
    assert result["sector_trend"] == sector_context.UNAVAILABLE
    assert result["sector_alignment"] == sector_context.UNAVAILABLE
    assert result["vs_spy"] is not None   # unaffected by the sector-ETF failure


def test_compute_for_ticker_ticker_return_none_degrades_all_comparisons_to_none(monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(cfg, "sector_of", lambda t: "ai_semiconductors")
    provider = _FakeProvider({
        "SPY": _quote(return_20d_pct=2.0), "QQQ": _quote(return_20d_pct=2.0),
        "SMH": _quote(return_20d_pct=2.0),
    })
    result = sector_context.compute_for_ticker(cfg, provider, "AMD", None)
    assert result["vs_spy"] is None
    assert result["vs_qqq"] is None
    assert result["vs_sector_etf"] is None
