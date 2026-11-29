"""LLM output contract (ТЗ §14): schema keys, graceful degrade, context assembly."""
from services import llm_analyzer

V1_KEYS = {"market_summary", "core_actions", "opportunity_actions", "speculative_actions",
           "do_not_buy", "sell_or_trim", "watchlist_updates", "alerts"}


def test_schema_covers_the_v1_output_keys():
    assert llm_analyzer.REQUIRED_KEYS == V1_KEYS
    assert llm_analyzer.OUTPUT_SCHEMA["additionalProperties"] is False
    # every object in the schema forbids extra keys (strict structured output)
    for prop in llm_analyzer.OUTPUT_SCHEMA["properties"].values():
        if prop.get("type") == "array":
            assert prop["items"]["additionalProperties"] is False


def test_required_keys_membership_check():
    good = {k: [] for k in V1_KEYS}
    good["market_summary"] = "ok"
    assert llm_analyzer.REQUIRED_KEYS <= set(good)
    bad = dict(good)
    del bad["alerts"]
    assert not llm_analyzer.REQUIRED_KEYS <= set(bad)


class _NoKeyCfg:
    def is_openrouter_ready(self):
        return False


def test_analyze_returns_none_without_api_key():
    assert llm_analyzer.analyze(_NoKeyCfg(), {"date": "2026-07-08"}) is None


def test_build_context_shape():
    report = {
        "date": "2026-07-08",
        "portfolio": {
            "long_term_book_value": 10000, "total_pnl_core": 500, "total_pnl_pct_core": 5.0,
            "positions": [{"ticker": "XLV", "sector": "healthcare_medtech_pharma",
                           "mode": "core", "unrealized_pnl_pct": 5.0}],
            "unpriced": [],
        },
        "sector_weights": [], "correlation_guardrail": {"exceeded": False},
        "macro_kill_switch_active": False, "speculative_sleeve": {"exceeded": False},
        "buy_candidates": [], "overheated": [], "limit_violations": [], "sell_trim": [],
    }
    ctx = llm_analyzer.build_context(None, report, news=[{"ticker": "XLV"}],
                                     whale_13f=[], insider=[], opportunities=[])
    assert ctx["date"] == "2026-07-08"
    assert ctx["portfolio_state"]["positions"][0]["ticker"] == "XLV"
    assert ctx["filtered_news"] == [{"ticker": "XLV"}]
    assert "whale_flow" in ctx and "form_13f" in ctx["whale_flow"]
