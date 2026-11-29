from datetime import datetime
from types import SimpleNamespace

import pytest

from app.config import Config
from services import core_portfolio_manager as manager
from services import db
from services.portfolio import PortfolioState, Position, SectorWeight
from services.prices import Quote


def cfg():
    value = Config(load_env=False)
    value.strategy["budgeting"]["monthly_core_budget_usd"] = 300
    value.strategy["trade_budgets"]["core_monthly_usd"] = 300
    return value


def conn():
    value = db.connect(":memory:")
    db.init_db(value)
    return value


def candidate(**changes):
    value = {
        "ticker": "SOXQ", "sector": "ai_semiconductors", "asset_kind": "etf",
        "core_policy_role": "core_default", "pacing_rank_score": 80,
        "actual_pct": 0, "price": 100, "rsi": 55, "ma20": 98,
        "ma50": 96, "ma200": 88, "drawdown_pct": -8,
        "return_20d_pct": 1, "valuation": "neutral",
        "core_overlap_penalty": 0, "core_ticker_market_value": 0,
        "core_book_market_value": 200, "price_ok": True,
    }
    value.update(changes)
    return value


def plan(**changes):
    value = {
        "sector": "ai_semiconductors", "ticker": "SOXQ", "strategic_tier": 1,
        "target_pct": 7, "final_target_value_usd": 168,
        "current_market_value_usd": 0, "required_topup_usd": 100,
        "nominal_monthly_tranche_usd": 25, "months_behind": 2,
        "cycle_tranche_usd": 25, "monthly_remaining_budget_usd": 300,
    }
    value.update(changes)
    return value


def state(actual=0, status="missing"):
    return PortfolioState(
        positions=[],
        sector_weights=[SectorWeight(
            sector="ai_semiconductors", target_pct=7, actual_pct=actual,
            market_value=0, delta=actual - 7, status=status,
        )],
        long_term_book_value=200, speculative_value=0,
        total_cost_core=200, total_pnl_core=0, total_pnl_pct_core=0,
    )


def test_strategic_need_is_zero_at_target_and_ignores_rsi():
    low_rsi = manager.strategic_need_score(candidate(actual_pct=7, rsi=20), plan())
    high_rsi = manager.strategic_need_score(candidate(actual_pct=7, rsi=90), plan())
    assert low_rsi == high_rsi == 0


def test_queue_reduces_urgency_but_is_not_invested():
    without = manager.strategic_need_score(candidate(), plan(), 0)
    with_queue = manager.strategic_need_score(candidate(), plan(), 80)
    assert 0 < with_queue < without


@pytest.mark.parametrize(
    ("rsi", "expected_max"), [(69, 70), (76, 45), (85, 35)],
)
def test_current_timing_penalises_overbought(rsi, expected_max):
    score, _ = manager.timing_score(candidate(rsi=rsi))
    assert score <= expected_max


def test_current_timing_penalises_ma_and_atr_extension():
    normal, _ = manager.timing_score(candidate())
    stretched, reasons = manager.timing_score(
        candidate(price=125, ma20=100, ma50=100, atr=5, recent_base=100)
    )
    assert stretched < normal
    assert any("ATR" in reason or "stretched" in reason for reason in reasons)


@pytest.mark.parametrize(("days", "cap"), [(1, 20), (3, 35), (5, 50)])
def test_event_window_caps_current_timing(days, cap):
    score, _ = manager.timing_score(candidate(event_days=days))
    assert score <= cap


def test_overheated_is_not_a_blanket_timing_cut():
    baseline, _ = manager.timing_score(candidate())
    overheated, _ = manager.timing_score(
        candidate(), global_policy={"market_regime": "OVERHEATED", "policy": {}}
    )
    assert overheated == baseline


def test_correction_risk_reduces_timing_and_size_once():
    normal = manager.build_context(
        cfg(), candidate(), plan(),
        global_policy={"market_regime": "NORMAL", "policy": {"core_dca_multiplier": 1}},
    )
    risky = manager.build_context(
        cfg(), candidate(), plan(),
        global_policy={
            "market_regime": "CORRECTION_RISK",
            "tactical_regime": "CORRECTION_RISK",
            "policy": {"core_dca_multiplier": 0.5},
        },
    )
    assert risky["current_entry_timing_score"] < normal["current_entry_timing_score"]
    assert risky["executed_tranche_usd"] < normal["executed_tranche_usd"]
    assert risky["global_multiplier"] == 0.5


def test_monthly_and_sector_gap_caps_are_hard():
    context = manager.build_context(
        cfg(), candidate(rsi=42),
        plan(cycle_tranche_usd=25, monthly_remaining_budget_usd=7, required_topup_usd=6),
    )
    assert context["executed_tranche_usd"] <= 6
    assert context["executed_tranche_usd"] + context["queued_tranche_usd"] == 25


def test_overweight_sector_is_no_add_even_with_good_timing():
    context = manager.build_context(
        cfg(), candidate(actual_pct=8, rsi=42), plan(target_pct=7)
    )
    assert context["strategic_need_score"] == 0
    assert context["executed_tranche_usd"] == 0
    assert context["decision"] == "NO_ADD"


def test_minimum_order_queues_the_whole_tranche():
    context = manager.build_context(
        cfg(), candidate(rsi=80, ma50=80, ma200=110), plan(cycle_tranche_usd=12)
    )
    assert context["executed_tranche_usd"] == 0
    assert context["queued_tranche_usd"] == 12
    assert context["decision"] == "WAIT"


def test_consistency_validator_blocks_negative_and_over_budget():
    context = {
        "executed_tranche_usd": 11, "queued_tranche_usd": -1,
        "planned_tranche_usd": 10, "monthly_remaining_budget_usd": 5,
        "strategic_need_score": 80, "diversification": {"level": "HIGH"},
        "global_multiplier": 1, "rsi": 50,
    }
    errors = manager.consistency_errors(context)
    assert "negative recommendation or queue amount" in errors
    assert "recommendation exceeds monthly remaining budget" in errors


def test_queue_upsert_is_idempotent_and_uses_four_states():
    c = conn()
    context = manager.build_context(cfg(), candidate(), plan())
    db.upsert_core_accumulation_queue(c, context)
    db.upsert_core_accumulation_queue(c, {**context, "current_entry_timing_score": 75})
    rows = db.get_core_accumulation_queue(c)
    assert len(rows) == 1
    assert rows[0]["status"] in {"WAITING", "READY", "COMPLETED", "CANCELLED"}
    assert rows[0]["id"] is not None


def test_prepare_plans_cannot_reopen_queue_for_on_target_sector():
    c, config = conn(), cfg()
    context = manager.build_context(config, candidate(), plan())
    context.update({
        "executed_tranche_usd": 0, "queued_tranche_usd": 12,
        "queued_amount_usd": 12, "status": "WAITING",
    })
    db.upsert_core_accumulation_queue(c, context)
    on_target_plan = plan(
        required_topup_usd=0, cycle_tranche_usd=0, target_pct=7,
    )
    on_target_candidate = candidate(actual_pct=8, target_pct=7)

    manager.prepare_plans(config, c, [on_target_plan], [on_target_candidate])

    row = db.get_core_accumulation_queue(c)[0]
    assert row["status"] == "COMPLETED"
    db.init_db(c)
    assert db.get_core_accumulation_queue(c)[0]["status"] == "COMPLETED"
    assert c.execute("SELECT COUNT(*) n FROM transactions").fetchone()["n"] == 0


def test_queue_waiting_to_ready_emits_once():
    c, config = conn(), cfg()
    context = manager.build_context(config, candidate(rsi=65), plan())
    context.update({"executed_tranche_usd": 0, "queued_tranche_usd": 25, "status": "WAITING"})
    db.upsert_core_accumulation_queue(c, context)
    c.execute(
        "UPDATE core_accumulation_queue SET last_alerted_at=?",
        ("2026-07-01T00:00:00+00:00",),
    )
    c.commit()
    quotes = {"SOXQ": Quote(
        ticker="SOXQ", ok=True, price=95, rsi=45, ma20=96, ma50=95,
        ma200=85, drawdown_pct=-10, return_20d_pct=-2, data_age_minutes=1,
    )}
    first = manager.review_queue(
        config, c, state(), quotes,
        {"market_regime": "NORMAL", "policy": {"core_dca_multiplier": 1}},
        thesis_by_ticker={"SOXQ": "ALIVE"}, now=datetime(2026, 8, 4, 16, 20),
    )
    second = manager.review_queue(
        config, c, state(), quotes,
        {"market_regime": "NORMAL", "policy": {"core_dca_multiplier": 1}},
        thesis_by_ticker={"SOXQ": "ALIVE"}, now=datetime(2026, 8, 4, 17, 20),
    )
    assert [event["kind"] for event in first] == ["QUEUE_READY"]
    assert second == []
    assert db.get_core_accumulation_queue(c)[0]["status"] == "READY"


def test_removed_ticker_does_not_cancel_sector_intent():
    c, config = conn(), cfg()
    context = manager.build_context(config, candidate(ticker="FAKE"), plan(ticker="FAKE"))
    context.update({"executed_tranche_usd": 0, "queued_tranche_usd": 10, "status": "WAITING"})
    db.upsert_core_accumulation_queue(c, context)
    events = manager.review_queue(
        config, c, state(), {}, {"policy": {"core_dca_multiplier": 1}},
        now=datetime(2026, 8, 4, 16, 20),
    )
    assert events == []
    assert db.get_core_accumulation_queue(c)[0]["status"] == "WAITING"


def test_manual_buy_confirms_recommendation_and_reduces_queue_only_then():
    c, config = conn(), cfg()
    context = manager.build_context(config, candidate(), plan())
    context.update({"executed_tranche_usd": 10, "queued_tranche_usd": 15, "status": "WAITING"})
    recommendation_id = db.save_core_recommendation(c, context)
    context["source_recommendation_id"] = recommendation_id
    db.upsert_core_accumulation_queue(c, context)
    assert c.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"] == 0
    db.record_buy(
        c, "SOXQ", 100, 0.05, sector="ai_semiconductors", mode="core"
    )
    row = db.get_core_accumulation_queue(c)[0]
    # The fresh recommendation was $10 now + $15 deferred. Buying only $5
    # preserves the $15 remainder and queues the unfilled $5 recommendation.
    assert row["queued_amount_usd"] == pytest.approx(20)
    assert db.latest_core_recommendation(c, "SOXQ")["status"] == "CONFIRMED"
    assert c.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"] == 1


def test_queue_ready_purchase_consumes_existing_queue_balance():
    c, config = conn(), cfg()
    context = manager.build_context(config, candidate(), plan(cycle_tranche_usd=25))
    context.update({
        "executed_tranche_usd": 10, "queued_tranche_usd": 15,
        "queued_amount_usd": 25, "existing_queued_amount_usd": 25,
        "queue_trigger_reason": "Timing improved", "status": "READY",
    })
    recommendation_id = db.save_core_recommendation(c, context)
    context["source_recommendation_id"] = recommendation_id
    db.upsert_core_accumulation_queue(c, context)
    db.record_buy(c, "SOXQ", 100, 0.10, sector="ai_semiconductors", mode="core")
    assert db.get_core_accumulation_queue(c)[0]["queued_amount_usd"] == pytest.approx(15)


def test_reject_can_keep_or_cancel_queue():
    c = conn()
    context = manager.build_context(cfg(), candidate(), plan())
    context.update({"executed_tranche_usd": 10, "queued_tranche_usd": 15, "status": "WAITING"})
    db.save_core_recommendation(c, context)
    db.upsert_core_accumulation_queue(c, context)
    assert db.reject_core_recommendation(c, "SOXQ", cancel_queue=False)
    assert db.get_core_accumulation_queue(c)[0]["status"] == "WAITING"
    db.save_core_recommendation(c, context)
    assert db.reject_core_recommendation(c, "SOXQ", cancel_queue=True)
    assert db.get_core_accumulation_queue(c)[0]["status"] == "CANCELLED"


def test_pending_recommendation_prevents_duplicate_scanner_proposal():
    c, config = conn(), cfg()
    context = manager.build_context(config, candidate(), plan())
    db.save_core_recommendation(c, context)
    plans = [plan()]
    manager.prepare_plans(config, c, plans, [candidate()])
    assert plans[0]["portfolio_manager"]["decision"] == "RECOMMENDATION_PENDING"
    assert plans[0]["portfolio_manager"]["planned_tranche_usd"] == 0


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"thesis_status": "RISK"}, "THESIS_REVIEW"),
        ({"sector_status": "overweight"}, "REBALANCE_REVIEW"),
        ({"event_days": 2}, "PAUSE_DCA"),
        ({"rsi": 80}, "PAUSE_DCA"),
        ({"queue_status": "READY"}, "ADD_FROM_QUEUE"),
    ],
)
def test_position_monitor_actions(kwargs, expected):
    base = dict(
        sector_status="underweight", thesis_status="ALIVE",
        fundamental_status="STABLE", event_days=None, timing=70, rsi=50,
        queue_status="WAITING", global_multiplier=1,
    )
    base.update(kwargs)
    assert manager.position_action(**base) == expected


def test_etf_metadata_is_reference_dated_and_missing_is_honest():
    context = manager.build_context(cfg(), candidate(), plan())
    assert context["etf_metadata"]["updated_at"]
    unknown = manager.build_context(
        cfg(), candidate(ticker="MDT", asset_kind="stock", core_policy_role="conviction_upgrade"),
        plan(ticker="MDT"),
    )
    assert unknown["etf_metadata"] == {}


def test_queue_render_says_capital_is_not_invested():
    c = conn()
    context = manager.build_context(cfg(), candidate(), plan())
    context.update({
        "executed_tranche_usd": 0,
        "queued_tranche_usd": 25,
        "status": "WAITING",
        "cash_reserve": {
            "status": "UNVERIFIED",
            "capital_permitted": False,
        },
    })
    db.upsert_core_accumulation_queue(c, context)
    text = manager.render_queue(c)
    assert "executable $0.00" in text
    assert "deferred $25.00" in text
    assert "cash UNVERIFIED" in text
    assert "not counted as invested" in text
