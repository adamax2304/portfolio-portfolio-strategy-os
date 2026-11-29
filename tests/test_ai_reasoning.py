"""AI reasoning layer — structured JSON validation, graceful fallback, and the
hard_gates_override_model invariant (the model can only reject or shrink a
candidate that already passed every rule-based hard gate; it can never grow
an amount or approve something not already in the candidate list)."""
from app.config import Config
from services import ai_reasoning
from services.trade_signals import TradeSignal


def _cfg(enabled=True, has_key=False):
    cfg = Config(load_env=False)
    cfg.strategy.setdefault("ai_reasoning", {})["enabled"] = enabled
    if has_key:
        cfg.anthropic_api_key = "fake-key-for-test"
    else:
        cfg.anthropic_api_key = ""
    return cfg


def _sig(ticker="SMH", mode="core", amount=100.0, score=80.0):
    return TradeSignal(ticker=ticker, mode=mode, amount_usd=amount, score=score,
                       confidence=score, horizon="3-5y", thesis=["x"], risks=["y"])


# --- fallback --------------------------------------------------------------
def test_fallback_when_ai_reasoning_disabled():
    cfg = _cfg(enabled=False, has_key=True)
    sigs = [_sig()]
    out, used = ai_reasoning.review_signals(cfg, sigs, {})
    assert out is sigs and used is False


def test_fallback_when_no_api_key():
    cfg = _cfg(enabled=True, has_key=False)
    sigs = [_sig()]
    out, used = ai_reasoning.review_signals(cfg, sigs, {})
    assert out is sigs and used is False


def test_fallback_when_no_candidates():
    cfg = _cfg(enabled=True, has_key=True)
    out, used = ai_reasoning.review_signals(cfg, [], {})
    assert out == [] and used is False


# --- decision application: hard_gates_override_model -------------------------
def test_model_can_reject_a_candidate():
    sigs = [_sig(ticker="SMH"), _sig(ticker="PHO")]
    decisions = {("SMH", "core"): {"send": False, "reason": "weak"}}
    out = ai_reasoning._apply_decisions(sigs, decisions)
    tickers = {s.ticker for s in out}
    assert tickers == {"PHO"}    # SMH dropped, PHO untouched (not mentioned)


def test_model_can_shrink_but_never_grow_amount():
    sigs = [_sig(ticker="SMH", amount=100.0)]
    shrink = ai_reasoning._apply_decisions(
        sigs, {("SMH", "core"): {"send": True, "adjusted_amount_usd": 40.0, "adjusted_confidence": None}})
    assert shrink[0].amount_usd == 40.0

    sigs2 = [_sig(ticker="SMH", amount=100.0)]
    grow_attempt = ai_reasoning._apply_decisions(
        sigs2, {("SMH", "core"): {"send": True, "adjusted_amount_usd": 99999.0, "adjusted_confidence": None}})
    assert grow_attempt[0].amount_usd == 100.0    # hard gate: rule-computed amount is a ceiling


def test_model_cannot_resurrect_or_invent_candidates():
    """A decision for a ticker/mode NOT in the candidate list is simply
    irrelevant — it can never cause a new signal to appear."""
    sigs = [_sig(ticker="SMH")]
    decisions = {("GHOST", "core"): {"send": True, "adjusted_amount_usd": 500.0,
                                     "adjusted_confidence": 99}}
    out = ai_reasoning._apply_decisions(sigs, decisions)
    assert [s.ticker for s in out] == ["SMH"]
    assert out[0].amount_usd == sigs[0].amount_usd    # untouched, decision was for a different key


def test_model_invalid_adjustments_are_ignored():
    sigs = [_sig(ticker="SMH", amount=100.0, score=80.0)]
    out = ai_reasoning._apply_decisions(
        sigs, {("SMH", "core"): {"send": True, "adjusted_amount_usd": -5.0,
                                 "adjusted_confidence": 200}})   # both out of range
    assert out[0].amount_usd == 100.0
    assert out[0].confidence == 80.0    # unchanged — 200 is out of [0,100]


def test_snapshot_includes_expected_sections():
    cfg = _cfg()
    report = {"date": "2026-07-08", "portfolio": {"long_term_book_value": 1000, "cash_balance": 50,
                                                   "total_pnl_pct_core": 5.0},
             "sector_weights": [], "budget": {"remaining": 40}, "correlation_guardrail": {},
             "macro_kill_switch_active": False, "speculative_sleeve": {}}
    snap = ai_reasoning.build_snapshot(cfg, report, [_sig()])
    assert snap["portfolio_state"]["long_term_book_value"] == 1000
    assert snap["budget"] == {"remaining": 40}
    assert len(snap["candidates"]) == 1
    assert snap["candidates"][0]["ticker"] == "SMH"
