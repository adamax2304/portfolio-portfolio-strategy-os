"""v2.0 Debate Engine: end-to-end through the real agents.review_candidates
pipeline — speculative_catalyst_validator's bull_case/bear_case must reach
signal_review_agent's payload as debate_context, and its debate_verdict must
land on the final TradeSignal. No new agents, no new LLM calls: exactly the
two pre-existing agent calls, in the pre-existing order."""
import json
from types import SimpleNamespace

from app.config import Config
from services import agents, db
from services.trade_signals import TradeSignal


class _SequenceClient:
    """Same shape as tests/test_agent_runner.py::_SequenceClient — one
    queued chat-completion JSON response per successive .create() call."""
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.chat = SimpleNamespace(completions=self)
        self.calls = 0

    def create(self, **kwargs):
        content = self.outputs[self.calls]
        self.calls += 1
        return SimpleNamespace(
            id=f"r{self.calls}", model=kwargs["model"],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, cost=0.001),
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        )


def _only_debate_agents_active(cfg):
    cfg.strategy["agent_system"]["active_agents"] = {
        name: False for name in cfg.strategy["agent_system"]["active_agents"]
    }
    cfg.strategy["agent_system"]["active_agents"]["speculative_catalyst_validator"] = True
    cfg.strategy["agent_system"]["active_agents"]["signal_review_agent"] = True


def _validator_response(**overrides):
    data = {
        "verdict": "approve", "confidence": 80, "catalyst_quality": "strong",
        "chase_risk": "low", "liquidity_risk": "low", "exit_plan_quality": "clear",
        "suggested_horizon": "2-7 days", "red_flags": [],
        "reason": "Clean breakout with volume confirmation",
        "bull_case": ["Breakout confirmed on volume", "Whale accumulation detected"],
        "bear_case": ["Thin after-hours liquidity"],
        "scenarios": [
            {"name": "bull", "price_target": 12.0, "probability_pct": 40,
             "rationale": "breakout continuation"},
            {"name": "base", "price_target": 10.0, "probability_pct": 40,
             "rationale": "range-bound"},
            {"name": "bear", "price_target": 8.0, "probability_pct": 20,
             "rationale": "stop hit"},
        ],
    }
    data.update(overrides)
    return json.dumps(data)


def _review_response(**decision_overrides):
    decision = {
        "ticker": "IONQ", "mode": "speculative", "decision": "send",
        "reason": "Bull case outweighs the liquidity concern given tight stop discipline",
        "adjusted_amount_usd": None, "adjusted_confidence": None,
        "red_flags": [], "human_review_required": False,
        "debate_verdict": "bull_case_wins",
    }
    decision.update(decision_overrides)
    return json.dumps({"market_context": "Speculative breakout under review",
                       "decisions": [decision]})


def _cfg():
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.openrouter_api_key = "test"
    _only_debate_agents_active(cfg)
    return cfg


def _spec_signal():
    return TradeSignal(ticker="IONQ", mode="speculative", amount_usd=12.5, score=90,
                       confidence=90, horizon="2-7 days", thesis=["breakout"],
                       risks=["stop discipline required"], entry_price=10.0)


def test_validator_bull_bear_case_reaches_final_judge_as_debate_context():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    client = _SequenceClient([_validator_response(), _review_response()])
    out, status = agents.review_candidates(
        cfg, conn, run_id=1, job_name="test", report={}, candidates=[_spec_signal()],
        news_reviews=[], quotes={}, client=client,
    )
    assert client.calls == 2   # exactly the two existing agents — no new LLM call
    assert len(out) == 1
    sig = out[0]
    assert sig.bull_case == ["Breakout confirmed on volume", "Whale accumulation detected"]
    assert sig.bear_case == ["Thin after-hours liquidity"]
    assert sig.debate_verdict == "bull_case_wins"
    assert sig.ai_verdict == "send"
    assert status["status"] == "applied"
    # Scenario Engine / Expected Value Engine (v2.0): computed in code from
    # the validator's scenarios + entry_price=10.0 —
    # 0.4*(12-10)/10*100 + 0.4*(10-10)/10*100 + 0.2*(8-10)/10*100 = 8+0-4 = 4.0
    assert sig.expected_value_pct == 4.0
    assert {s["name"] for s in sig.scenarios} == {"bull", "base", "bear"}
    conn.close()


def test_negative_expected_value_downgrades_before_final_review_end_to_end():
    """A validator response that itself says 'approve' but whose own
    scenarios compute to a negative expected value must still be vetoed by
    code (_enforce_veto_rules) before signal_review_agent ever sees it —
    proves the veto rule is real through the actual pipeline, not just the
    unit-tested helper."""
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    losing_scenarios = [
        {"name": "bull", "price_target": 10.5, "probability_pct": 15, "rationale": "weak upside"},
        {"name": "base", "price_target": 9.5, "probability_pct": 25, "rationale": "range"},
        {"name": "bear", "price_target": 7.0, "probability_pct": 60, "rationale": "likely stop"},
    ]
    client = _SequenceClient([_validator_response(verdict="approve", scenarios=losing_scenarios)])
    out, status = agents.review_candidates(
        cfg, conn, run_id=1, job_name="test", report={}, candidates=[_spec_signal()],
        news_reviews=[], quotes={}, client=client,
    )
    assert client.calls == 1   # negative EV vetoed before signal_review_agent runs
    assert out == []
    conn.close()


def test_debate_verdict_stays_none_when_validator_rejects_before_final_review():
    """A validator reject means the candidate never reaches signal_review_agent
    at all (existing veto-only gate, unchanged) — so no debate_verdict."""
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    client = _SequenceClient([_validator_response(verdict="reject")])
    out, status = agents.review_candidates(
        cfg, conn, run_id=1, job_name="test", report={}, candidates=[_spec_signal()],
        news_reviews=[], quotes={}, client=client,
    )
    assert client.calls == 1   # signal_review_agent never runs — nothing left to review
    assert out == []
    conn.close()
