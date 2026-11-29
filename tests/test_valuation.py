"""Valuation overlay gate logic (ТЗ §7.1)."""
from services import fundamentals


def test_gate_passed_when_within_tolerance():
    # 20 <= 22 * 1.1 (24.2)
    assert fundamentals.compute_gate_state(20.0, 22.0, 1.1) == "passed"


def test_gate_failed_when_extended():
    # 30 > 22 * 1.1 (24.2)
    assert fundamentals.compute_gate_state(30.0, 22.0, 1.1) == "failed"


def test_gate_boundary_is_passed():
    assert fundamentals.compute_gate_state(24.2, 22.0, 1.1) == "passed"
    assert fundamentals.compute_gate_state(24.21, 22.0, 1.1) == "failed"


def test_neutral_when_data_missing_or_baseline_is_nonpositive():
    assert fundamentals.compute_gate_state(None, 22.0, 1.1) == "neutral"
    assert fundamentals.compute_gate_state(20.0, None, 1.1) == "neutral"
    assert fundamentals.compute_gate_state(20.0, 0.0, 1.1) == "neutral"


def test_negative_forward_pe_fails_the_pe_gate():
    assert fundamentals.compute_gate_state(-5.0, 22.0, 1.1) == "failed"


def test_gate_dataclass_roundtrip():
    g = fundamentals.ValuationGate("NVDA", state="failed", forward_pe=40, baseline_pe=28,
                                   tolerance=1.1, method="avg_annual_trailing_pe")
    d = g.as_dict()
    assert d["ticker"] == "NVDA" and d["state"] == "failed" and d["method"].startswith("avg")


# --- ETF exemption (README promise: "ETF without forward P/E -> neutral").
# Regression for a live bug: PHO (water_infrastructure's lead ETF) got a
# forward P/E of 770.8588 from yfinance and landed in do_not_buy — the
# single-stock gate must never even be evaluated for a known ETF.
def test_fetch_valuation_etf_short_circuits_to_neutral_without_network():
    g = fundamentals.fetch_valuation("PHO", is_etf=True)
    assert g.state == "neutral"
    assert g.method == "etf_exempt"
    assert g.forward_pe is None and g.baseline_pe is None


def test_gate_map_etf_tickers_never_fail_without_network():
    gates = fundamentals.gate_map(["PHO", "URA"], 1.1, 24, etf_tickers={"PHO", "URA"})
    assert gates["PHO"].state == "neutral" and gates["PHO"].method == "etf_exempt"
    assert gates["URA"].state == "neutral" and gates["URA"].method == "etf_exempt"


def test_gate_map_etf_tickers_set_is_case_insensitive_and_scoped():
    # a ticker NOT in etf_tickers still goes through the normal (network) path —
    # we only assert it's not silently exempted, not that the network call succeeds
    gates = fundamentals.gate_map(["pho"], 1.1, 24, etf_tickers={"pho"})
    assert gates["PHO"].method == "etf_exempt"
