import pandas as pd

from services import options_activity


def test_chain_summary_is_explicit_non_directional_proxy():
    calls = pd.DataFrame([
        {"contractSymbol": "IONQC", "strike": 15, "volume": 100,
         "openInterest": 500, "impliedVolatility": 0.7}
    ])
    puts = pd.DataFrame([
        {"contractSymbol": "IONQP", "strike": 10, "volume": 50,
         "openInterest": 400, "impliedVolatility": 0.8}
    ])
    result = options_activity.summarize_chain("IONQ", "2026-08-21", calls, puts)
    assert result["put_call_volume_ratio"] == 0.5
    assert result["put_call_oi_ratio"] == 0.8
    assert "does not identify buyer/seller" in result["interpretation_limit"]
