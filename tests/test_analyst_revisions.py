"""Analyst Revision Engine (v2.0) — free via yfinance's `.recommendations`,
faked here (no network in tests) with real pandas DataFrames matching the
period/strongBuy/buy/hold/sell/strongSell shape yfinance returns."""
from types import SimpleNamespace

import pandas as pd

from services import analyst_revisions


def _recommendations(rows: dict[str, dict]) -> pd.DataFrame:
    """rows: {"0m": {"strongBuy":..,"buy":..,"hold":..,"sell":..,"strongSell":..}, "-3m": {...}}"""
    records = [{"period": period, **counts} for period, counts in rows.items()]
    return pd.DataFrame.from_records(records)


def test_fetch_ok_computes_buy_share_delta():
    df = _recommendations({
        "0m": {"strongBuy": 10, "buy": 10, "hold": 5, "sell": 0, "strongSell": 0},   # 80% buy-leaning
        "-3m": {"strongBuy": 5, "buy": 10, "hold": 10, "sell": 0, "strongSell": 0},   # 60% buy-leaning
    })
    result = analyst_revisions.fetch("NVDA", recommendations_fetcher=lambda t: df)
    assert result["status"] == "ok"
    assert result["latest_buy_share_pct"] == 80.0
    assert result["buy_share_delta_pct"] == 20.0


def test_fetch_partial_when_period_missing():
    df = _recommendations({"0m": {"strongBuy": 10, "buy": 10, "hold": 5, "sell": 0, "strongSell": 0}})
    result = analyst_revisions.fetch("NVDA", recommendations_fetcher=lambda t: df)
    assert result["status"] == "partial"
    assert result["buy_share_delta_pct"] is None


def test_fetch_partial_when_dataframe_empty():
    result = analyst_revisions.fetch("NVDA", recommendations_fetcher=lambda t: pd.DataFrame())
    assert result["status"] == "partial"


def test_fetch_partial_when_none_returned():
    result = analyst_revisions.fetch("NVDA", recommendations_fetcher=lambda t: None)
    assert result["status"] == "partial"


def test_fetch_error_when_fetcher_raises():
    def _raise(ticker):
        raise RuntimeError("no data")
    result = analyst_revisions.fetch("NVDA", recommendations_fetcher=_raise)
    assert result["status"] == "error"
    assert "no data" in result["error"]


# --- classify ------------------------------------------------------------------
def test_classify_upgrade_momentum():
    assert analyst_revisions.classify(20.0) == "Upgrade momentum"


def test_classify_downgrade_momentum():
    assert analyst_revisions.classify(-20.0) == "Downgrade momentum"


def test_classify_stable_between_thresholds():
    assert analyst_revisions.classify(1.0) == "Stable"


def test_classify_none_when_missing():
    assert analyst_revisions.classify(None) is None


def test_classify_respects_custom_thresholds():
    cfg = SimpleNamespace(strategy={"analyst_revisions": {
        "upgrade_min_delta_pct": 2.0, "downgrade_max_delta_pct": -2.0,
    }})
    assert analyst_revisions.classify(3.0, cfg=cfg) == "Upgrade momentum"
    assert analyst_revisions.classify(-3.0, cfg=cfg) == "Downgrade momentum"
