import sys
import types

from app.config import Config
from services import valuation_context


class _Response:
    def raise_for_status(self):
        return None

    def json(self):
        return {"metric": {"evToEbitdaTTM": 12.5, "psTTM": 3.4, "epsGrowth3Y": 0.18}}


class _Session:
    def get(self, *args, **kwargs):
        return _Response()


def test_valuation_context_keeps_metric_provenance(monkeypatch):
    cfg = Config(load_env=False)
    cfg.finnhub_api_key = "test"
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(
        Ticker=lambda ticker: types.SimpleNamespace(info={"forwardPE": 21.0})
    ))

    result = valuation_context.resolve(cfg, "NVO", session=_Session())

    assert result["valuation_status"] == "AVAILABLE"
    assert result["metrics"]["forward_pe"] == 21.0
    assert result["metrics"]["ev_to_ebitda"] == 12.5
    assert "finnhub_stock_metric" in result["valuation_source"]
    assert "yfinance_info" in result["valuation_source"]


def test_valuation_context_is_explicit_when_all_sources_are_unavailable(monkeypatch):
    cfg = Config(load_env=False)
    cfg.finnhub_api_key = ""
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(
        Ticker=lambda ticker: (_ for _ in ()).throw(RuntimeError("offline"))
    ))

    result = valuation_context.resolve(cfg, "NVO")

    assert result["valuation_status"] == "UNAVAILABLE"
    assert result["valuation_source"] is None


def test_sec_hydration_closes_balance_sheet_gap_without_provider_call():
    result = valuation_context.hydrate_from_sec(
        {"valuation_status": "UNAVAILABLE", "metrics": {}},
        {
            "filed_at": "2026-08-07", "cash": 1_200.0, "debt": 75.0,
            "free_cash_flow": -30.0, "revenue": 20.0,
        },
    )

    assert result["metrics"]["cash"] == 1_200.0
    assert result["metrics"]["debt"] == 75.0
    assert result["metrics"]["net_debt"] == -1_125.0
    assert result["metrics"]["total_revenue"] == 20.0
    assert result["valuation_source"] == "sec_company_facts"
    assert result["valuation_status"] == "PARTIAL"


def test_high_priority_research_candidate_gets_bounded_provider_context(monkeypatch):
    cfg = Config(load_env=False)
    calls = []

    def fake_resolve(cfg, ticker, **kwargs):
        calls.append(ticker)
        return {
            "valuation_status": "AVAILABLE", "valuation_source": "test",
            "valuation_timestamp": "2026-08-21T00:00:00+00:00",
            "valuation_reason": None, "metrics": {"forward_pe": 20.0},
        }

    monkeypatch.setattr(valuation_context, "resolve", fake_resolve)
    candidates = [
        {"ticker": "BASE", "score": 90.0},
        {"ticker": "SURFACED", "score": 40.0, "discovery_priority": 60.0},
        {"ticker": "UNSURFACED", "score": 30.0, "discovery_priority": 20.0},
    ]

    result = valuation_context.enrich(
        cfg, candidates, limit=1, priority_min=58.0, extended_limit=2,
    )

    assert calls == ["BASE", "SURFACED"]
    assert result["selected"] == ["BASE", "SURFACED"]
    assert candidates[1]["valuation_status"] == "AVAILABLE"
    assert candidates[2]["valuation_status"] == "UNAVAILABLE"


def test_cross_currency_adr_metrics_are_normalized_and_implausible_ev_is_reconciled(
        monkeypatch):
    cfg = Config(load_env=False)
    cfg.finnhub_api_key = ""

    def ticker(symbol):
        if symbol == "EURUSD=X":
            return types.SimpleNamespace(fast_info={"last_price": 1.2})
        return types.SimpleNamespace(info={
            "currency": "USD", "financialCurrency": "EUR",
            "marketCap": 1_000.0, "enterpriseValue": 10_000.0,
            "totalCash": 100.0, "totalDebt": 200.0,
            "ebitda": 60.0, "freeCashflow": 20.0, "forwardPE": 18.0,
        })

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=ticker))
    result = valuation_context.resolve(cfg, "ADR")
    metrics = result["metrics"]

    assert metrics["cash"] == 120.0
    assert metrics["debt"] == 240.0
    assert metrics["enterprise_value"] == 1_120.0
    assert round(metrics["ev_to_ebitda"], 4) == 15.5556
    assert metrics["fcf_yield"] == 0.024
    assert metrics["reported_enterprise_value"] == 10_000.0
    assert result["normalization"]["status"] == "PROVIDER_VALUE_RECONCILED"
    assert "yfinance_fx" in result["valuation_source"]
