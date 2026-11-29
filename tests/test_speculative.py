"""Speculative sleeve rule layer (ТЗ §7.3, §8)."""
from types import SimpleNamespace

from services import speculative

SPEC = {
    "stop_loss": {"normal": -10, "volatile": -15},
    "take_profit": {"tp1": 20, "tp2": 40},
    "max_open_spec_trades": 5,
    "max_single_trade_weight": 1,
    "max_high_conviction_trade_weight": 2,
    "max_total_weight": 10,
    "volatile_beta_threshold": 1.5,
    "volatile_sectors": ["quantum_speculative"],
}


def test_stop_tp_levels_normal_and_volatile():
    normal = speculative.stop_tp_levels(100.0, False, SPEC)
    assert normal["stop"] == 90.0 and normal["tp1"] == 120.0 and normal["tp2"] == 140.0
    volatile = speculative.stop_tp_levels(100.0, True, SPEC)
    assert volatile["stop"] == 85.0        # -15% for volatile


def test_is_volatile():
    assert speculative.is_volatile(2.0, "ai_semiconductors", SPEC) is True     # high beta
    assert speculative.is_volatile(1.0, "ai_semiconductors", SPEC) is False
    assert speculative.is_volatile(None, "quantum_speculative", SPEC) is True   # volatile sector


def test_position_signal():
    levels = speculative.stop_tp_levels(100.0, False, SPEC)   # stop 90 / tp1 120 / tp2 140
    assert speculative.position_signal(88, levels) == "STOP_HIT"
    assert speculative.position_signal(145, levels) == "TP2_HIT"
    assert speculative.position_signal(125, levels) == "TP1_HIT"
    assert speculative.position_signal(105, levels) == "open"


def test_check_add_limits():
    # max_open reached
    v = speculative.check_add(10000, 5, 500, 50, False, SPEC)
    assert any("max_open_spec_trades" in x for x in v)
    # single trade > 1% of book
    v = speculative.check_add(10000, 1, 500, 200, False, SPEC)   # 200 = 2%
    assert any("single" in x and ">" in x for x in v)
    # high-conviction allows up to 2%
    v = speculative.check_add(10000, 1, 500, 200, True, SPEC)    # 2% ok
    assert not any("single" in x for x in v)
    # sleeve total > 10%
    v = speculative.check_add(10000, 1, 900, 200, False, SPEC)   # (900+200)/10000 = 11%
    assert any("sleeve" in x for x in v)


def test_check_add_clean_passes():
    assert speculative.check_add(100000, 1, 500, 500, False, SPEC) == []


def test_check_add_flat_usd_cap_applies_with_zero_book():
    spec = {**SPEC, "max_single_trade_usd": 50}
    # book_value == 0 (e.g. only 'planned' qty=0 holdings) => % checks are skipped
    # entirely (book_value > 0 gate), but the flat $ cap still catches an oversized trade.
    v = speculative.check_add(0.0, 0, 0, 75, False, spec)
    assert v == ["trade $75.00 > flat cap $50/trade"]
    assert speculative.check_add(0.0, 0, 0, 50, False, spec) == []   # at the cap: ok
    assert speculative.check_add(10000, 0, 0, 40, False, spec) == []  # under cap, plenty of book


def test_check_add_flat_and_pct_caps_can_both_fire_on_a_small_book():
    spec = {**SPEC, "max_single_trade_usd": 50}
    v = speculative.check_add(60.06, 0, 0, 60, False, spec)   # real-world small core book, over both caps
    assert any("flat cap" in x for x in v)
    assert any("single trade" in x for x in v)


def test_check_add_no_usd_cap_when_unset():
    assert "flat cap" not in "".join(speculative.check_add(0.0, 0, 0, 10000, False, SPEC))


def test_independent_pool_does_not_use_core_book_percentage():
    spec = {
        **SPEC, "budget_model": "independent_capital_pool",
        "max_total_capital_usd": 250, "max_single_trade_usd": 50,
    }
    assert speculative.check_add(0.0, 1, 100, 50, False, spec) == []
    assert speculative.check_add(25.0, 1, 100, 50, False, spec) == []
    violations = speculative.check_add(1_000_000.0, 4, 225, 50, False, spec)
    assert any("independent cap" in item for item in violations)


def test_independent_pool_summary_reports_usd_budget_not_core_weight():
    spec = {**SPEC, "budget_model": "independent_capital_pool",
            "max_total_capital_usd": 250}
    state = SimpleNamespace(positions=[], long_term_book_value=1.0, speculative_value=100.0)
    summary = speculative.sleeve_summary(state, spec)
    assert summary["budget_model"] == "independent_capital_pool"
    assert summary["remaining_capital_usd"] == 150.0
    assert "weight_pct_of_book" not in summary


def test_evaluate_positions_and_sleeve():
    pos = SimpleNamespace(ticker="IONQ", sector="quantum_speculative", avg_price=10.0,
                          price=8.0, is_speculative=True, priced=True,
                          unrealized_pnl_pct=-20.0, market_value=800.0)
    state = SimpleNamespace(positions=[pos], long_term_book_value=10000.0,
                            speculative_value=800.0)
    quotes = {"IONQ": SimpleNamespace(beta=2.0)}
    views = speculative.evaluate_positions(state, SPEC, quotes)
    assert views[0]["signal"] == "STOP_HIT"        # -20% below -15% volatile stop
    assert views[0]["volatile"] is True
    sleeve = speculative.sleeve_summary(state, SPEC)
    assert sleeve["weight_pct_of_book"] == 8.0 and sleeve["open_trades"] == 1


# --- candidate scoring (§18 speculative_score — was dead config, now wired) ---
THRESHOLDS = {
    "unusual_volume_ratio": 2.0, "breakout_rsi_low": 55, "breakout_rsi_high": 75,
    "already_pumped_rsi": 80,
}
SPEC_WEIGHTS = {
    "unusual_volume": 2, "whale_activity": 2, "insider_buying": 3,
    "narrative_acceleration": 1, "breakout_setup": 2,
    "already_pumped_too_much": -3, "no_exit_plan": -2,
}
SCORING_CFG = {"speculative_score": {"weights": SPEC_WEIGHTS, "include_in_report_if": 6}}


def _q(**kw):
    kw.setdefault("ok", True)
    return SimpleNamespace(**kw)


def test_build_speculative_features_unusual_volume_and_breakout():
    q = _q(rsi=65, price=105, ma20=100, ma50=95, volume_ratio=3.0, avg_dollar_volume=2_000_000)
    feats = speculative.build_speculative_features(q, False, False, False, True, THRESHOLDS)
    assert feats["unusual_volume"] is True      # 3.0 >= 2.0
    assert feats["breakout_setup"] is True       # price > ma20 > ma50, RSI in [55,75]
    assert feats["already_pumped_too_much"] is False
    assert feats["poor_liquidity"] is False
    assert feats["no_exit_plan"] is False        # has_thesis=True


def test_build_speculative_features_does_not_gate_small_manual_trade_on_liquidity():
    q = _q(rsi=85, price=50, ma20=40, ma50=30, volume_ratio=1.0, avg_dollar_volume=100_000)
    feats = speculative.build_speculative_features(q, False, False, False, False, THRESHOLDS)
    assert feats["already_pumped_too_much"] is True     # RSI 85 >= 80
    assert feats["poor_liquidity"] is False               # display-only, never a gate
    assert feats["no_exit_plan"] is True                   # has_thesis=False
    assert feats["unusual_volume"] is False


def test_build_speculative_features_passes_through_external_signals():
    q = _q(rsi=None, price=None, ma20=None, ma50=None, volume_ratio=None, avg_dollar_volume=None)
    feats = speculative.build_speculative_features(q, True, True, True, True, THRESHOLDS)
    assert feats["whale_activity"] is True
    assert feats["insider_buying"] is True
    assert feats["narrative_acceleration"] is True


def test_score_speculative_candidate_combines_positives():
    # unusual_volume(2) + whale(2) + insider(3) + narrative(1) + breakout(2) = 10, no penalties
    q = _q(rsi=65, price=105, ma20=100, ma50=95, volume_ratio=3.0, avg_dollar_volume=2_000_000)
    total, feats, include = speculative.score_speculative_candidate(
        q, True, True, True, True, SCORING_CFG, THRESHOLDS)
    assert total == 10
    assert include is True


def test_score_speculative_candidate_penalised_below_threshold():
    q = _q(rsi=85, price=50, ma20=40, ma50=30, volume_ratio=1.0, avg_dollar_volume=100_000)
    total, feats, include = speculative.score_speculative_candidate(
        q, False, False, False, False, SCORING_CFG, THRESHOLDS)
    # already_pumped(-3) + no_exit_plan(-2) = -5; small volume is informational.
    assert total == -5
    assert include is False


class _Cfg:
    scoring = SCORING_CFG
    strategy = {"speculative_thresholds": THRESHOLDS}


def test_find_speculative_candidates_ranks_and_flags_tags():
    quotes = {
        "IONQ": _q(rsi=65, price=105, ma20=100, ma50=95, volume_ratio=3.0, avg_dollar_volume=2_000_000),
        "RGTI": _q(rsi=85, price=50, ma20=40, ma50=30, volume_ratio=1.0, avg_dollar_volume=100_000),
        "QBTS": _q(ok=False),   # unpriced — must be skipped, not crash
    }
    whale = {"IONQ": [SimpleNamespace(actor="Scion")]}
    candidates = speculative.find_speculative_candidates(
        _Cfg(), quotes, whale_by_ticker=whale, insider_by_ticker={"IONQ": []},
        narrative_by_ticker={"IONQ": {}}, tickers_with_thesis={"IONQ"})
    tickers = {c["ticker"] for c in candidates}
    assert tickers == {"IONQ"}          # RGTI penalised below threshold, QBTS unpriced
    ionq = candidates[0]
    assert ionq["whale_activity"] is True and ionq["insider_buying"] is True
    assert ionq["narrative_acceleration"] is True
