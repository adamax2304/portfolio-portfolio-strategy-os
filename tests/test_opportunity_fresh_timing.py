from types import SimpleNamespace

from app.config import Config
from services import agents, db, opportunity_research, routine, trade_signals
from services.prices import Quote


def test_changed_quote_recalculates_timing_from_new_observation():
    cfg = SimpleNamespace(opportunity_v2_cfg={"timing": {}})
    old = {"raw_entry_timing": 75, "timing_confidence": "HIGH",
           "timing_inputs": {"price": 0.4502}}
    quote = Quote(ticker="TEST", ok=True, price=0.2185, rsi=35, weekly_rsi=40,
                  ma20=0.30, ma50=0.32, ma200=0.35, atr=0.02,
                  high_52w=0.6, volume_ratio=1.2, drawdown_pct=-63.58)
    refreshed, receipt = opportunity_research._refresh_timing_state(cfg, old, quote)
    assert refreshed["timing_inputs"]["price"] == 0.2185
    assert old["timing_inputs"]["price"] == 0.4502
    assert receipt["previous_price"] == 0.4502 and receipt["current_price"] == 0.2185


def test_changed_quote_does_not_clear_fundamental_reset():
    cfg = SimpleNamespace(opportunity_v2_cfg={})
    state = {"timing_inputs": {"price": 20}, "fundamental_reset": True}
    quote = Quote(ticker="TEST", ok=True, price=10)
    refreshed, _ = opportunity_research._refresh_timing_state(cfg, state, quote)
    assert refreshed["timing_decision"] == "POST_EVENT_BASE_REQUIRED"
    assert refreshed["timing_confidence"] == "LOW"


def test_timing_without_its_original_price_is_recalculated_not_reused():
    state = {"raw_entry_timing": 90, "timing_confidence": "HIGH", "timing_inputs": {}}
    refreshed, receipt = opportunity_research._refresh_timing_state(
        SimpleNamespace(opportunity_v2_cfg={}), state, Quote(ticker="TEST", price=10))
    assert receipt["previous_price"] is None
    assert refreshed["timing_inputs"]["price"] == 10
    assert refreshed["timing_confidence"] == "LOW"


def test_business_reset_is_applied_even_when_price_is_unchanged():
    state = {"raw_entry_timing": 90, "timing_confidence": "HIGH",
             "timing_inputs": {"price": 10}}
    refreshed, receipt = opportunity_research._refresh_timing_state(
        SimpleNamespace(opportunity_v2_cfg={}), state, Quote(ticker="TEST", price=10),
        business_state={"negative_reset": True})
    assert refreshed["timing_decision"] == "POST_EVENT_BASE_REQUIRED"
    assert receipt["reason"] == "fundamental_reset_not_applied"


def test_unchanged_quote_does_not_trigger_recalculation():
    state = {"timing_inputs": {"price": 100}}
    same, receipt = opportunity_research._refresh_timing_state(
        SimpleNamespace(opportunity_v2_cfg={}), state, Quote(ticker="TEST", price=100))
    assert same is state and receipt is None


def test_missing_timing_cannot_be_marked_actionable():
    view = opportunity_research._timing_view({}, {"status": "EVENT_CHECKED"})
    assert view["score"] is None and view["is_actionable"] is False
    assert view["actionability_status"] == "BLOCKED_LOW_CONFIDENCE"


def test_signal_input_is_synchronized_with_recalculated_bundle():
    item = {"price": 541.47, "current_entry_timing": 90, "timing_decision": "BUY_NOW"}
    quote = Quote(ticker="PWR", price=565.30, rsi=41, ma20=590, ma50=620,
                  ma200=635, drawdown_pct=-28.0)
    bundle = {"entry_timing": {"score": 55, "decision": "WAIT", "confidence": "HIGH"}}
    routine._sync_opportunity_quote_and_timing(item, quote, bundle)
    assert item["price"] == 565.30 and item["drawdown_pct"] == -28.0
    assert item["current_entry_timing"] == 55 and item["timing_decision"] == "WAIT"


def test_suppressed_opportunity_watch_records_the_delivery_reason():
    conn = db.connect(":memory:")
    db.init_db(conn)
    signal = trade_signals.TradeSignal(
        ticker="ETN", mode=trade_signals.OPPORTUNITY, action="watch", amount_usd=0,
        score=44.9, confidence=52, horizon="weeks", thesis=[], risks=[], ai_verdict="watch",
        ai_review_details={"opportunity_v2": {"opportunity_quality": 44.9}},
    )
    assert trade_signals.select_final_signals(Config(load_env=False), [signal]) == []
    action, reason = agents._lane_selection_outcome(signal, {"verdict": "watch"}, False)
    assert action == "delivery_suppressed" and "below watch floor" in reason
    routine._record_opportunity_delivery_suppressions(
        conn, [signal], run_id=1, job_name="post_close", audit_context={})
    row = conn.execute("SELECT final_action,rejected_reason FROM decision_audit").fetchone()
    assert row["final_action"] == "delivery_suppressed"
    assert "below watch floor" in row["rejected_reason"]


def test_scoped_news_excludes_unrelated_issuers():
    items = [{"ticker": "ETN", "headline": "Eaton results"},
             {"ticker": "OTHER", "headline": "unrelated"}]
    assert routine._scope_event_news(items, {"ETN"}) == [items[0]]
