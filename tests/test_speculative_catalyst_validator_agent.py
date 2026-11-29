import pytest

from services.agent_runner import AgentRunResult
from services.agents.speculative_catalyst_validator import (
    _enforce_veto_rules, _expected_value_pct, _normalized_scenarios, validate,
)
from services.trade_signals import TradeSignal


def _signal(**overrides):
    base = dict(ticker="IONQ", mode="speculative", amount_usd=50, score=90,
               confidence=80, horizon="2-7 days", thesis=["x"], risks=["y"])
    base.update(overrides)
    return TradeSignal(**base)


def _scenarios(**overrides):
    data = [
        {"name": "bull", "price_target": 12.0, "probability_pct": 35, "rationale": "breakout"},
        {"name": "base", "price_target": 9.0, "probability_pct": 45, "rationale": "range"},
        {"name": "bear", "price_target": 7.0, "probability_pct": 20, "rationale": "stop"},
    ]
    data[0].update(overrides.get("bull", {}))
    data[1].update(overrides.get("base", {}))
    data[2].update(overrides.get("bear", {}))
    return data


def _review(**overrides):
    data = {"verdict": "approve", "confidence": 80, "catalyst_quality": "strong",
            "chase_risk": "low", "liquidity_risk": "low", "exit_plan_quality": "clear",
            "suggested_horizon": "2-7 days", "red_flags": [], "reason": "validated",
            "bull_case": ["confirmed breakout"], "bear_case": ["thin liquidity"],
            "scenarios": _scenarios()}
    data.update(overrides)
    return data


def test_code_enforces_documented_veto_rules_without_liquidity_veto_for_small_manual_trades():
    assert _enforce_veto_rules(_review(exit_plan_quality="missing"), None)["verdict"] == "watch"
    assert _enforce_veto_rules(_review(chase_risk="high", catalyst_quality="weak"), None)["verdict"] == "reject"
    liquidity_only = _enforce_veto_rules(_review(liquidity_risk="high"), None)
    assert liquidity_only["verdict"] == "approve"
    assert any("informational" in flag for flag in liquidity_only["red_flags"])


def test_enforce_veto_rules_stores_expected_value_pct_regardless_of_verdict():
    out = _enforce_veto_rules(_review(), 8.4)
    assert out["expected_value_pct"] == 8.4


def test_negative_expected_value_rejects_approve():
    out = _enforce_veto_rules(_review(verdict="approve"), -3.5)
    assert out["verdict"] == "reject"
    assert "negative expected value across scenarios" in out["red_flags"]


def test_negative_expected_value_does_not_escalate_an_already_watch_or_reject():
    assert _enforce_veto_rules(_review(verdict="watch"), -3.5)["verdict"] == "watch"
    assert _enforce_veto_rules(_review(verdict="reject"), -3.5)["verdict"] == "reject"


def test_positive_expected_value_leaves_approve_untouched():
    out = _enforce_veto_rules(_review(verdict="approve"), 8.4)
    assert out["verdict"] == "approve"
    assert "negative expected value across scenarios" not in out["red_flags"]


# --- Scenario Engine / Expected Value Engine (v2.0) arithmetic --------------
def test_normalized_scenarios_rescales_to_sum_100():
    raw = _scenarios(bull={"probability_pct": 34}, base={"probability_pct": 44},
                     bear={"probability_pct": 21})   # sums to 99
    normalized = _normalized_scenarios(raw)
    # Per-item rounding to 1 decimal means the sum can drift a hair from
    # exactly 100 — close enough for display, not a precision guarantee.
    assert sum(s["probability_pct"] for s in normalized) == pytest.approx(100.0, abs=0.2)
    # proportions preserved
    assert normalized[0]["probability_pct"] == round(34 / 99 * 100, 1)


def test_expected_value_pct_hand_computed():
    scenarios = _scenarios(bull={"price_target": 12.0, "probability_pct": 40},
                           base={"price_target": 10.0, "probability_pct": 40},
                           bear={"price_target": 8.0, "probability_pct": 20})
    entry_price = 10.0
    # 0.4*(12-10)/10*100 + 0.4*(10-10)/10*100 + 0.2*(8-10)/10*100
    # = 0.4*20 + 0.4*0 + 0.2*(-20) = 8 + 0 - 4 = 4.0
    assert _expected_value_pct(scenarios, entry_price) == 4.0


def test_expected_value_pct_negative_when_downside_dominates():
    scenarios = _scenarios(bull={"price_target": 10.5, "probability_pct": 15},
                           base={"price_target": 9.5, "probability_pct": 25},
                           bear={"price_target": 7.0, "probability_pct": 60})
    ev = _expected_value_pct(scenarios, 10.0)
    assert ev < 0


def test_expected_value_pct_none_without_entry_price():
    assert _expected_value_pct(_scenarios(), None) is None
    assert _expected_value_pct(_scenarios(), 0.0) is None


class _Runner:
    run_id = 1
    job_name = "test"
    def __init__(self, data):
        self.data = data
    def run(self, **kwargs):
        return AgentRunResult(True, "ok", dict(self.data), 1, "deepseek/test", 0.001)


class _FailedRunner:
    run_id = 1
    job_name = "test"
    def run(self, **kwargs):
        return AgentRunResult(False, "timeout", None, None, "deepseek/test", 0.0)


def test_validator_approves_without_increasing_amount():
    sig = _signal()
    kept, result = validate(type("Cfg", (), {"speculative_cfg": {}})(),
                            _Runner(_review()), [sig], {}, [], {})
    assert kept == [sig] and sig.amount_usd == 50
    assert sig.ai_verdict == "approve"
    assert result["outcomes"][("IONQ", "speculative")]["verdict"] == "approve"


def test_validator_keeps_watch_as_armed_and_reject_removes_candidate():
    watched, _ = validate(type("Cfg", (), {"speculative_cfg": {}})(),
                          _Runner(_review(verdict="watch")), [_signal()], {}, [], {})
    assert len(watched) == 1 and watched[0].action == "armed_watch"
    rejected, _ = validate(type("Cfg", (), {"speculative_cfg": {}})(),
                           _Runner(_review(verdict="reject")), [_signal()], {}, [], {})
    assert rejected == []


def test_validator_stores_scenarios_and_expected_value_on_approve():
    sig = _signal(entry_price=10.0)
    scenarios = _scenarios(bull={"price_target": 12.0, "probability_pct": 40},
                           base={"price_target": 10.0, "probability_pct": 40},
                           bear={"price_target": 8.0, "probability_pct": 20})
    kept, result = validate(type("Cfg", (), {"speculative_cfg": {}})(),
                            _Runner(_review(scenarios=scenarios)), [sig], {}, [], {})
    assert kept == [sig]
    assert sig.expected_value_pct == 4.0
    assert {s["name"] for s in sig.scenarios} == {"bull", "base", "bear"}
    assert result["outcomes"][("IONQ", "speculative")]["expected_value_pct"] == 4.0


def test_validator_rejects_negative_expected_value():
    """A candidate that would otherwise approve gets vetoed by negative EV
    even though every other structured field looks clean."""
    sig = _signal(entry_price=10.0)
    scenarios = _scenarios(bull={"price_target": 10.5, "probability_pct": 15},
                           base={"price_target": 9.5, "probability_pct": 25},
                           bear={"price_target": 7.0, "probability_pct": 60})
    kept, result = validate(type("Cfg", (), {"speculative_cfg": {}})(),
                            _Runner(_review(scenarios=scenarios)), [sig], {}, [], {})
    assert kept == []   # not approved => filtered out, same as any watch/reject
    outcome = result["outcomes"][("IONQ", "speculative")]
    assert outcome["verdict"] == "reject"
    assert "negative expected value across scenarios" in outcome["red_flags"]


def test_bounded_validator_failure_is_unresolved_not_fail_open():
    sig = _signal()
    kept, result = validate(
        type("Cfg", (), {"speculative_cfg": {}, "speculative_swing_cfg": {}})(),
        _FailedRunner(), [sig], {}, [], {}, request_timeout_seconds=2,
    )
    assert kept == []
    assert result["status"] == "partial"
    assert result["unresolved_tickers"] == ["IONQ"]
