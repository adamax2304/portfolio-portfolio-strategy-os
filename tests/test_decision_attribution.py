"""Decision Attribution Engine (v3.0): per-pipeline-stage score/confidence
trail — services/agent_storage.py's save_decision_attribution/attribution_trail,
and end-to-end capture through the real services/agents/__init__.py::
review_candidates() pipeline. No new agents, no new LLM calls: attribution is
recorded around the pre-existing stages, using the pre-existing outcomes."""
import json
from types import SimpleNamespace

from app.config import Config
from services import agent_storage, agents, db
from services.trade_signals import TradeSignal


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


# --- agent_storage unit tests --------------------------------------------------
def test_save_decision_attribution_computes_impact():
    conn = _conn()
    agent_storage.save_decision_attribution(
        conn, run_id=1, job_name="test", ticker="ionq", mode="speculative",
        sequence_order=1, agent_name="signal_review_agent",
        score_before=70.0, score_after=82.0,
        confidence_before=70.0, confidence_after=85.0,
        decision_effect="score 70->82", reason="catalyst confirmed")
    row = agent_storage.attribution_trail(conn, "IONQ", "speculative")[0]
    assert row["ticker"] == "IONQ"   # normalized upper, regardless of input case
    assert row["score_impact"] == 12.0
    assert row["confidence_impact"] == 15.0
    assert row["reason"] == "catalyst confirmed"
    conn.close()


def test_save_decision_attribution_impact_none_when_removed():
    """A candidate filtered out at a stage has no score_after — impact must
    be None, not a crash from subtracting None."""
    conn = _conn()
    agent_storage.save_decision_attribution(
        conn, run_id=1, job_name="test", ticker="IONQ", mode="speculative",
        sequence_order=2, agent_name="mandatory_news_gate",
        score_before=70.0, score_after=None,
        confidence_before=70.0, confidence_after=None,
        decision_effect="removed from shortlist", reason="filtered out at this stage")
    row = agent_storage.attribution_trail(conn, "IONQ", "speculative", run_id=1)[0]
    assert row["score_impact"] is None
    assert row["confidence_impact"] is None
    assert row["decision_effect"] == "removed from shortlist"
    conn.close()


def test_attribution_trail_orders_by_sequence_regardless_of_insert_order():
    conn = _conn()
    agent_storage.save_decision_attribution(
        conn, run_id=5, job_name="test", ticker="IONQ", mode="speculative",
        sequence_order=2, agent_name="signal_review_agent",
        score_before=80.0, score_after=80.0)
    agent_storage.save_decision_attribution(
        conn, run_id=5, job_name="test", ticker="IONQ", mode="speculative",
        sequence_order=1, agent_name="speculative_catalyst_validator",
        score_before=75.0, score_after=80.0)
    # Pinned by run_id=5 (both rows share it) — the id/sequence_order
    # correlation the run_id-less auto-detect path relies on doesn't apply
    # to this deliberately out-of-insertion-order setup.
    trail = agent_storage.attribution_trail(conn, "IONQ", "speculative", run_id=5)
    assert [r["agent_name"] for r in trail] == [
        "speculative_catalyst_validator", "signal_review_agent"]
    conn.close()


def test_attribution_trail_without_run_id_scopes_to_most_recent_run_only():
    """Two separate pipeline runs for the same ticker/mode (run_id differs,
    and older code paths can even use run_id=None) must not have their rows
    merged into one trail."""
    conn = _conn()
    agent_storage.save_decision_attribution(
        conn, run_id=None, job_name="signal_now", ticker="IONQ", mode="speculative",
        sequence_order=1, agent_name="signal_review_agent",
        score_before=60.0, score_after=60.0, reason="first run")
    agent_storage.save_decision_attribution(
        conn, run_id=None, job_name="signal_now", ticker="IONQ", mode="speculative",
        sequence_order=1, agent_name="signal_review_agent",
        score_before=90.0, score_after=95.0, reason="second run")
    trail = agent_storage.attribution_trail(conn, "IONQ", "speculative")
    assert len(trail) == 1
    assert trail[0]["reason"] == "second run"
    conn.close()


def test_attribution_trail_pins_to_explicit_run_id():
    conn = _conn()
    agent_storage.save_decision_attribution(
        conn, run_id=1, job_name="pre_market", ticker="IONQ", mode="speculative",
        sequence_order=1, agent_name="signal_review_agent",
        score_before=60.0, score_after=60.0, reason="run 1")
    agent_storage.save_decision_attribution(
        conn, run_id=2, job_name="pre_market", ticker="IONQ", mode="speculative",
        sequence_order=1, agent_name="signal_review_agent",
        score_before=90.0, score_after=95.0, reason="run 2")
    trail = agent_storage.attribution_trail(conn, "IONQ", "speculative", run_id=1)
    assert len(trail) == 1
    assert trail[0]["reason"] == "run 1"
    conn.close()


def test_attribution_trail_empty_when_nothing_recorded():
    conn = _conn()
    assert agent_storage.attribution_trail(conn, "ZZZZ", "speculative") == []
    conn.close()


# --- end-to-end through the real review_candidates() pipeline -----------------
class _SequenceClient:
    """Same shape as tests/test_debate_engine_integration.py::_SequenceClient."""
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


def _validator_response(**overrides):
    data = {
        "verdict": "approve", "confidence": 80, "catalyst_quality": "strong",
        "chase_risk": "low", "liquidity_risk": "low", "exit_plan_quality": "clear",
        "suggested_horizon": "2-7 days", "red_flags": [],
        "reason": "Clean breakout with volume confirmation",
        "bull_case": ["Breakout confirmed on volume"], "bear_case": ["Thin liquidity"],
        "scenarios": [
            {"name": "bull", "price_target": 12.0, "probability_pct": 40, "rationale": "x"},
            {"name": "base", "price_target": 10.0, "probability_pct": 40, "rationale": "x"},
            {"name": "bear", "price_target": 8.0, "probability_pct": 20, "rationale": "x"},
        ],
    }
    data.update(overrides)
    return json.dumps(data)


def _review_response(**decision_overrides):
    decision = {
        "ticker": "IONQ", "mode": "speculative", "decision": "send",
        "reason": "Bull case outweighs the liquidity concern",
        "adjusted_amount_usd": None, "adjusted_confidence": None,
        "red_flags": [], "human_review_required": False,
        "debate_verdict": "bull_case_wins",
    }
    decision.update(decision_overrides)
    return json.dumps({"market_context": "Speculative breakout under review",
                       "decisions": [decision]})


def test_review_candidates_records_attribution_trail_for_approved_signal():
    cfg = _cfg()
    conn = _conn()
    client = _SequenceClient([_validator_response(), _review_response()])
    out, _status = agents.review_candidates(
        cfg, conn, run_id=1, job_name="test", report={}, candidates=[_spec_signal()],
        news_reviews=[], quotes={}, client=client,
    )
    assert len(out) == 1
    trail = agent_storage.attribution_trail(conn, "IONQ", "speculative", run_id=1)
    stages = [r["agent_name"] for r in trail]
    # mandatory_news_gate sits ahead of speculative_catalyst_validator in the
    # real pipeline (services/agents/__init__.py::review_candidates); it and
    # lane_selection always run, the two LLM stages run because
    # _only_debate_agents_active enabled them.
    assert stages == [
        "mandatory_news_gate", "speculative_catalyst_validator",
        "signal_review_agent", "lane_selection",
    ]
    assert all(r["sequence_order"] == i + 1 for i, r in enumerate(trail))
    final_row = trail[-1]
    assert final_row["decision_effect"] == "verdict: send"
    conn.close()


def test_review_candidates_records_removal_when_validator_rejects():
    """A rejected candidate must show up in the trail as removed at the
    stage that actually dropped it, not silently vanish."""
    cfg = _cfg()
    conn = _conn()
    client = _SequenceClient([_validator_response(verdict="reject")])
    out, _status = agents.review_candidates(
        cfg, conn, run_id=1, job_name="test", report={}, candidates=[_spec_signal()],
        news_reviews=[], quotes={}, client=client,
    )
    assert out == []
    trail = agent_storage.attribution_trail(conn, "IONQ", "speculative", run_id=1)
    stages = [r["agent_name"] for r in trail]
    assert "speculative_catalyst_validator" in stages
    validator_row = next(r for r in trail if r["agent_name"] == "speculative_catalyst_validator")
    assert validator_row["decision_effect"] == "removed from shortlist"
    assert validator_row["score_after"] is None
    # signal_review_agent never runs on an empty candidate list, so it must
    # not appear in the trail at all — no phantom stage.
    assert "signal_review_agent" not in stages
    conn.close()


def test_attribution_disabled_agents_produce_no_extra_stage_rows():
    """With every agent disabled, only the always-on deterministic stages
    (mandatory_news_gate, lane_selection) should appear — proves attribution
    tracks what actually ran, not a hardcoded stage list."""
    cfg = Config(load_env=False)
    cfg.strategy["agent_system"]["active_agents"] = {
        name: False for name in cfg.strategy["agent_system"]["active_agents"]
    }
    conn = _conn()
    signal = TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                         confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])
    out, _status = agents.review_candidates(
        cfg, conn, run_id=1, job_name="test", report={}, candidates=[signal],
        news_reviews=[], quotes={},
    )
    assert len(out) == 1
    trail = agent_storage.attribution_trail(conn, "SMH", "core", run_id=1)
    stages = [r["agent_name"] for r in trail]
    assert stages == ["mandatory_news_gate", "lane_selection"]
    conn.close()
