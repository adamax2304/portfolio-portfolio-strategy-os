from services.agent_runner import AgentRunResult
from services.agents.signal_review_agent import apply_decisions, review, review_with_recovery
from services.trade_signals import TradeSignal, render_telegram


def _sig(ticker="SMH", mode="core", amount=100, confidence=80):
    return TradeSignal(ticker=ticker, mode=mode, amount_usd=amount, score=80,
                       confidence=confidence, horizon="long", thesis=["why"],
                       risks=["risk"], tradingview_url="https://example.test")


def _decision(ticker="SMH", mode="core", decision="send", amount=None, confidence=None):
    return {"ticker": ticker, "mode": mode, "decision": decision, "reason": "reviewed",
            "adjusted_amount_usd": amount, "adjusted_confidence": confidence,
            "red_flags": ["flag"], "human_review_required": False}


def test_v2_can_reject_or_watch_but_not_create_signal():
    sigs = [_sig("SMH"), _sig("PHO")]
    kept, outcomes = apply_decisions(
        sigs, [_decision("SMH", decision="reject"), _decision("PHO", decision="watch"),
               _decision("GHOST")]
    )
    assert [signal.ticker for signal in kept] == ["PHO"]
    assert kept[0].action == "armed_watch"
    assert ("GHOST", "core") not in outcomes


def test_v2_omitted_decision_defaults_to_watch_not_buy():
    kept, outcomes = apply_decisions([_sig("SMH")], [])
    assert len(kept) == 1 and kept[0].action == "armed_watch"
    assert outcomes[("SMH", "core")]["verdict"] == "watch"


def test_v2_human_review_flag_suppresses_buy_signal():
    decision = _decision()
    decision["human_review_required"] = True
    kept, outcomes = apply_decisions([_sig()], [decision])
    assert len(kept) == 1 and kept[0].action == "armed_watch"
    assert outcomes[("SMH", "core")]["verdict"] == "watch"


def test_v2_never_increases_amount_or_confidence():
    sig = _sig(amount=100, confidence=80)
    kept, _ = apply_decisions([sig], [_decision(amount=999, confidence=99)])
    assert kept[0].amount_usd == 100
    assert kept[0].confidence == 80


def test_v2_can_only_shrink_matching_ticker_and_mode():
    wrong_mode, _ = apply_decisions(
        [_sig()], [_decision(mode="opportunity", amount=10), _decision(amount=100)]
    )
    assert wrong_mode[0].amount_usd == 100
    shrunk, _ = apply_decisions([_sig()], [_decision(amount=40, confidence=60)])
    assert shrunk[0].amount_usd == 40 and shrunk[0].confidence == 60
    assert shrunk[0].ai_verdict == "send"


def test_v2_can_send_lower_ranked_fallback_when_lane_leader_is_watch():
    leader = _sig("SMH")
    fallback = _sig("COPX")
    leader.score = 90
    fallback.score = 82
    kept, outcomes = apply_decisions(
        [leader, fallback],
        [_decision("SMH", decision="watch"), _decision("COPX", decision="send")],
    )
    assert [(signal.ticker, signal.action) for signal in kept] == [
        ("SMH", "armed_watch"), ("COPX", "buy")
    ]
    assert outcomes[("SMH", "core")]["verdict"] == "watch"


def test_telegram_signal_contains_short_ai_review_block():
    sig = _sig()
    kept, _ = apply_decisions([sig], [_decision()])
    text = render_telegram(kept[0])
    assert "AI Review: SEND" in text
    assert "Main red flag: flag" in text
    assert "Rule score:" in text
    assert "Confidence:" not in text


# --- v2.0 Debate Engine: thread validator bull/bear case, set debate_verdict
def test_v2_apply_decisions_sets_debate_verdict_on_send():
    sig = _sig(mode="speculative")
    decision = _decision(mode="speculative")
    decision["debate_verdict"] = "bull_case_wins"
    kept, _ = apply_decisions([sig], [decision])
    assert kept[0].debate_verdict == "bull_case_wins"


def test_v2_apply_decisions_leaves_debate_verdict_none_when_omitted():
    kept, _ = apply_decisions([_sig(mode="speculative")], [_decision(mode="speculative")])
    assert kept[0].debate_verdict is None


class _DebateRunner:
    run_id = 1
    job_name = "signal_now"
    payload = None

    def __init__(self, tickers_modes):
        self._tickers_modes = tickers_modes

    def run(self, **kwargs):
        self.payload = kwargs["payload"]
        self.max_tokens = kwargs["max_tokens"]
        decisions = [_decision(t, m) for t, m in self._tickers_modes]
        return AgentRunResult(
            True, "ok", {"market_context": "x", "decisions": decisions}, 1, "deepseek/test", 0.0,
        )


def test_swing_final_review_has_room_for_two_complete_decisions():
    signals = [_sig("MEXC:AAA_USDT", mode="speculative"),
               _sig("MEXC:BBB_USDT", mode="speculative")]
    for signal in signals:
        signal.ai_review_details["swing_setup_v1"] = {"style": "SWING"}
    runner = _DebateRunner([(signal.ticker, signal.mode) for signal in signals])

    review({}, runner, signals, {}, [], {})

    assert runner.max_tokens == 2000


class _BlockingReviewRunner:
    run_id = 1
    job_name = "signal_now"

    def __init__(self, status):
        self.status = status
        self.calls = 0

    def run(self, **kwargs):
        self.calls += 1
        return AgentRunResult(
            False, self.status, None, 1, "approved/router/model", 0.0,
            model_disagreement=self.status == "model_disagreement",
        )


def test_independent_model_disagreement_blocks_signal_and_is_not_retried():
    runner = _BlockingReviewRunner("model_disagreement")
    signals = [_sig("SMH"), _sig("COPX")]
    kept, result = review_with_recovery({}, runner, signals, {}, [], {})
    assert kept == []
    assert runner.calls == 1
    assert result["status"] == "model_disagreement"
    assert result["blocking_review_failure"] is True
    assert result["model_disagreement"] is True
    assert set(result["unresolved_tickers"]) == {"SMH", "COPX"}
    assert all(item["verdict"] == "veto" for item in result["outcomes"].values())


def test_budget_exhaustion_does_not_retry_final_review():
    runner = _BlockingReviewRunner("budget_exceeded")
    signals = [_sig("SMH"), _sig("COPX")]
    kept, result = review_with_recovery({}, runner, signals, {}, [], {})
    assert kept == signals
    assert runner.calls == 1
    assert result["applied"] is False
    assert result["status"] == "budget_exceeded"


def test_required_independent_review_unavailable_blocks_signal():
    runner = _BlockingReviewRunner("review_unavailable")
    kept, result = review({}, runner, [_sig("SMH")], {}, [], {})
    assert kept == []
    assert result["blocking_review_failure"] is True
    assert result["outcomes"][("SMH", "core")]["verdict"] == "veto"


def test_debate_context_included_for_speculative_candidate_validator_reached():
    spec = _sig("IONQ", "speculative")
    runner = _DebateRunner([("IONQ", "speculative")])
    spec_debate = {("IONQ", "speculative"): {
        "verdict": "approve", "reason": "clean breakout",
        "bull_case": ["Breakout confirmed on volume"],
        "bear_case": ["Thin after-hours liquidity"],
    }}
    kept, result = review({}, runner, [spec], {}, [], {}, spec_debate=spec_debate)
    assert len(kept) == 1 and result["applied"] is True
    candidate = runner.payload["candidates"][0]
    assert candidate["debate_context"] == {
        "bull_case": ["Breakout confirmed on volume"],
        "bear_case": ["Thin after-hours liquidity"],
        "validator_verdict": "approve",
        "validator_reason": "clean breakout",
        "scenarios": None,
        "expected_value_pct": None,
        "news_impact_score": None,
    }


def test_debate_context_includes_scenarios_and_expected_value_when_present():
    spec = _sig("IONQ", "speculative")
    runner = _DebateRunner([("IONQ", "speculative")])
    scenarios = [
        {"name": "bull", "price_target": 12.0, "probability_pct": 40.0, "rationale": "breakout"},
        {"name": "base", "price_target": 10.0, "probability_pct": 40.0, "rationale": "range"},
        {"name": "bear", "price_target": 8.0, "probability_pct": 20.0, "rationale": "stop"},
    ]
    spec_debate = {("IONQ", "speculative"): {
        "verdict": "approve", "reason": "clean breakout",
        "bull_case": ["x"], "bear_case": ["y"],
        "scenarios": scenarios, "expected_value_pct": 4.0,
    }}
    review({}, runner, [spec], {}, [], {}, spec_debate=spec_debate)
    candidate = runner.payload["candidates"][0]
    assert candidate["debate_context"]["scenarios"] == scenarios
    assert candidate["debate_context"]["expected_value_pct"] == 4.0


def test_debate_context_absent_when_validator_never_reached_candidate():
    """spec_debate defaults to {} — e.g. speculative_catalyst_validator is
    disabled, or this candidate was beyond its first-3-per-run cap."""
    spec = _sig("IONQ", "speculative")
    runner = _DebateRunner([("IONQ", "speculative")])
    kept, result = review({}, runner, [spec], {}, [], {})
    assert len(kept) == 1 and result["applied"] is True
    assert "debate_context" not in runner.payload["candidates"][0]


def test_debate_context_never_attached_to_core_or_opportunity_candidates():
    core = _sig("SMH", "core")
    runner = _DebateRunner([("SMH", "core")])
    # Even if a stray key happened to collide, only speculative candidates
    # are eligible for debate_context — core/opportunity payload construction
    # never looks at spec_debate.
    spec_debate = {("SMH", "core"): {"bull_case": ["x"], "bear_case": ["y"]}}
    review({}, runner, [core], {}, [], {}, spec_debate=spec_debate)
    assert "debate_context" not in runner.payload["candidates"][0]


def test_final_review_payload_scopes_core_allocation_to_core_candidate_only():
    core = _sig("SMH", "core")
    core.sector = "ai_semiconductors"
    opportunity = _sig("LMT", "opportunity")
    opportunity.sector = "defense_aerospace"

    class Runner:
        run_id = 1
        job_name = "signal_now"
        payload = None

        def run(self, **kwargs):
            self.payload = kwargs["payload"]
            decisions = [
                _decision(signal.ticker, signal.mode) for signal in (core, opportunity)
            ]
            return AgentRunResult(
                True, "ok", {"market_context": "x", "decisions": decisions},
                1, "deepseek/test", 0.0,
            )

    runner = Runner()
    report = {
        "portfolio": {}, "budget": {"remaining": 40},
        "sector_weights": [
            {"sector": "ai_semiconductors", "delta": -7.5},
            {"sector": "defense_aerospace", "delta": -12.5},
        ],
    }
    kept, result = review({}, runner, [core, opportunity], report, [], {})
    assert len(kept) == 2 and result["applied"] is True
    assert "sector_weights" not in runner.payload and "budget" not in runner.payload
    payload_by_ticker = {row["ticker"]: row for row in runner.payload["candidates"]}
    assert payload_by_ticker["SMH"]["core_allocation_context"] == [
        {"sector": "ai_semiconductors", "delta": -7.5}
    ]
    assert "core_allocation_context" not in payload_by_ticker["LMT"]
    assert "core_target_sector_gap" in payload_by_ticker["LMT"]["mode_contract"][
        "forbidden_primary_evidence"
    ]


def test_core_review_exposes_groundable_allocation_facts():
    from services import agent_grounding

    core = _sig("SGOV", "core", amount=4.5)
    core.sector = "cash_gold_reserve"
    core.core_portfolio_context = {
        "asset_kind": "etf", "asset_role": "core_default", "rsi": 100,
    }
    runner = _DebateRunner([("SGOV", "core")])
    review({}, runner, [core], {
        "sector_weights": [{
            "sector": "cash_gold_reserve", "actual_pct": 0.0,
            "target_pct": 6.0, "delta": -6.0,
        }],
    }, [], {})
    candidate = runner.payload["candidates"][0]
    evidence = {
        row["evidence_id"]: row
        for row in candidate["review_bundle"]["evidence_registry"]
    }
    assert evidence["core_allocation_context.actual_pct"]["value"] == 0.0
    assert evidence["core_allocation_context.target_pct"]["value"] == 6.0
    assert evidence["core_portfolio_context.asset_kind"]["value"] == "etf"
    result = agent_grounding.enforce({"decisions": [{
        "ticker": "SGOV", "mode": "core", "decision": "send", "claims": [{
            "claim_type": "FACT", "claim": "The sector gap is six points.",
            "evidence_ids": [
                "core_allocation_context.actual_pct",
                "core_allocation_context.target_pct",
            ],
        }],
    }]}, runner.payload, agent_name="signal_review_agent")
    assert result["decisions"][0]["decision"] == "send"


def test_core_review_still_blocks_unprovided_fact():
    from services import agent_grounding

    payload = {"candidates": [{"ticker": "SGOV", "mode": "core", "review_bundle": {"evidence_registry": [{
        "evidence_id": "core_allocation_context.target_pct",
        "field_state": "AVAILABLE", "value": 6.0,
    }]}}]}
    result = agent_grounding.enforce({"decisions": [{
        "ticker": "SGOV", "mode": "core", "decision": "send", "claims": [{
            "claim_type": "FACT", "claim": "The fund has no credit risk.",
            "evidence_ids": ["unprovided.credit_risk"],
        }],
    }]}, payload, agent_name="signal_review_agent")
    assert result["decisions"][0]["decision"] == "watch"
    assert result["decisions"][0]["grounding"]["rejected_claims"]


def test_review_cannot_ground_claim_using_another_tickers_evidence():
    from services import agent_grounding

    payload = {"candidates": [
        {"ticker": "SGOV", "mode": "core", "review_bundle": {"evidence_registry": [{
            "evidence_id": "core_allocation_context.target_pct",
            "field_state": "AVAILABLE", "value": 6.0,
        }]}},
        {"ticker": "XAR", "mode": "core", "review_bundle": {"evidence_registry": [{
            "evidence_id": "core_portfolio_context.rsi",
            "field_state": "AVAILABLE", "value": 42.0,
        }]}},
    ]}
    result = agent_grounding.enforce({"decisions": [{
        "ticker": "SGOV", "mode": "core", "decision": "send", "claims": [{
            "claim_type": "FACT", "claim": "SGOV RSI is 42.",
            "evidence_ids": ["core_portfolio_context.rsi"],
        }],
    }]}, payload, agent_name="signal_review_agent")
    assert result["decisions"][0]["decision"] == "watch"
