import json

from services.agent_context import compact_core_signal
from services.trade_signals import TradeSignal


def test_compact_core_signal_keeps_gates_and_drops_large_overlay_inventory():
    signal = TradeSignal(
        ticker="COPX", mode="core", amount_usd=15.0, score=70,
        confidence=75, horizon="3-5 years", thesis=["sector underweight"],
        risks=["cash reserve"],
    )
    signal.core_portfolio_context = {
        "thesis_status": "ALIVE",
        "capital_permitted": False,
        "capital_block_reason": "cash ledger unsynced",
        "deterministic_max_amount_usd": 15.0,
        "projected_exposure": {"sector_weight_after_pct": 5.1},
        "projected_caps": {"binding_cap": "cash"},
        "cash_reserve": {"status": "UNVERIFIED"},
        "ai_cycle_overlay": {
            "effective_ai_capex_pct": 12.5,
            "instrument_exposures": ["x" * 2000],
        },
        "company_profile": ["y" * 5000],
    }

    compact = compact_core_signal(signal)

    context = compact["core_portfolio_context"]
    assert context["capital_permitted"] is False
    assert context["deterministic_max_amount_usd"] == 15.0
    assert context["ai_cycle_overlay"] == {"effective_ai_capex_pct": 12.5}
    assert "company_profile" not in context
    assert len(json.dumps(compact)) < 3000
