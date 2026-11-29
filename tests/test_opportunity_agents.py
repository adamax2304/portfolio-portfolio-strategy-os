from services.agent_runner import AgentRunResult
from services.agents.opportunity_catalyst_valuation import review as catalyst_review
from services.agents.opportunity_timing import review as timing_review
from services.trade_signals import TradeSignal


def _signal():
    return TradeSignal(ticker="UNH", mode="opportunity", amount_usd=80, score=88,
                       confidence=80, horizon="1-6 months", thesis=["dip"], risks=["trap"])


class _Runner:
    run_id = 1
    job_name = "test"
    def __init__(self, timing="send", catalyst="supports"):
        self.timing = timing
        self.catalyst = catalyst
    def run(self, **kwargs):
        if kwargs["agent_name"] == "opportunity_catalyst_valuation":
            data = {"ticker": "UNH", "opportunity_type": "quality_dip",
                    "valuation_view": "attractive", "catalyst_quality": "medium",
                    "value_trap_risk": "low", "verdict": self.catalyst,
                    "reason": "data supports", "confidence": 70}
        else:
            data = {"entry_quality": "acceptable", "falling_knife_risk": "medium",
                    "risk_reward_view": "mixed", "recommended_signal_state": self.timing,
                    "reason": "timing review", "confidence": 65}
        return AgentRunResult(True, "ok", data, 1, "deepseek/test", 0.001)


class _FailRunner(_Runner):
    def run(self, **kwargs):
        return AgentRunResult(False, "budget_exceeded", None, 1, "deepseek/test", 0.0)


def test_opportunity_catalyst_enriches_without_sizing_change():
    sig = _signal()
    result = catalyst_review(type("Cfg", (), {"valuation_cfg": {}})(), _Runner(),
                             [sig], {}, [], {})
    assert sig.amount_usd == 80
    assert result["outcomes"][("UNH", "opportunity")]["verdict"] == "supports"


def test_opportunity_timing_can_only_keep_or_downgrade():
    sig = _signal()
    kept, _ = timing_review(None, _Runner(timing="send"), [sig], {}, {})
    assert kept == [sig] and sig.amount_usd == 80
    watched, result = timing_review(None, _Runner(timing="watch"), [_signal()], {}, {})
    assert len(watched) == 1 and watched[0].action == "research_required"
    assert result["outcomes"][("UNH", "opportunity")]["verdict"] == "watch"


def test_timing_agent_receives_structured_research_gaps():
    class CapturingRunner(_Runner):
        def run(self, **kwargs):
            self.payload = kwargs["payload"]
            return super().run(**kwargs)

    runner = CapturingRunner()
    gap = {"field": "debt", "gap_class": "DOCUMENT_MISS"}
    report = {"_opportunity_research_bundles": {"UNH": {
        "ticker": "UNH", "research_completeness": {"gap_audit": [gap]},
        "evidence_registry": [],
    }}}
    timing_review(None, runner, [_signal()], {}, {}, report)
    assert runner.payload["research_completeness"]["gap_audit"] == [gap]


def test_weakened_catalyst_downgrades_before_timing_call():
    runner = _Runner()
    watched, result = timing_review(None, runner, [_signal()], {}, {
        ("UNH", "opportunity"): {"verdict": "weakens", "reason": "value trap", "confidence": 80}
    })
    assert len(watched) == 1 and watched[0].action == "research_required"
    assert result["outcomes"][("UNH", "opportunity")]["verdict"] == "watch"


def test_news_triggered_opportunity_fails_closed_when_timing_review_is_unavailable():
    sig = _signal()
    sig.ai_review_details["mandatory_agent_review"] = True
    kept, result = timing_review(None, _FailRunner(), [sig], {}, {
        ("UNH", "opportunity"): {"verdict": "supports", "confidence": 80}
    })

    assert len(kept) == 1 and kept[0].action == "research_required"
    assert result["outcomes"][("UNH", "opportunity")]["verdict"] == "watch"
