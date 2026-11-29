from datetime import datetime
from types import SimpleNamespace

import pytest

from app.config import Config
from services import (agent_storage, core_capital_safety as safety,
                      core_portfolio_manager as manager, core_strategy, db,
                      portfolio, strategic_universe, trade_signals)
from services.agents import signal_review_agent
from services.portfolio import PortfolioState, SectorWeight
from services.prices import Quote, _market_age_minutes


def cfg():
    value = Config(load_env=False)
    value.strategy["budgeting"]["monthly_core_budget_usd"] = 300
    value.strategy["trade_budgets"]["core_monthly_usd"] = 300
    return value


def conn():
    value = db.connect(":memory:")
    db.init_db(value)
    return value


def policy(regime="NORMAL", multiplier=1.0):
    return {
        "market_regime": regime, "status": "OK", "data_status": "OK",
        "policy": {"core_dca_multiplier": multiplier},
    }


def candidate(**changes):
    value = {
        "ticker": "PICK", "sector": "critical_minerals_copper_uranium",
        "asset_kind": "etf", "core_policy_role": core_strategy.CORE_DEFAULT,
        "pacing_rank_score": 80, "score": 8, "actual_pct": 0,
        "price": 50, "rsi": 50, "weekly_rsi": 52, "ma20": 49,
        "ma50": 48, "ma200": 42, "atr": 1.5, "drawdown_pct": -10,
        "return_20d_pct": 1, "valuation": "neutral", "price_ok": True,
        "data_freshness": "FRESH", "data_age_minutes": 1,
        "core_overlap_penalty": 0, "core_ticker_market_value": 0,
        "core_book_market_value": 1000,
        "core_conviction_sector_market_value": 0,
        "core_asset_cluster_market_values": {},
        "thesis_status": "ALIVE",
    }
    value.update(changes)
    return value


def plan(**changes):
    value = {
        "sector": "critical_minerals_copper_uranium", "ticker": "PICK",
        "strategic_tier": 1, "target_pct": 9,
        "final_target_value_usd": 90, "current_market_value_usd": 0,
        "required_topup_usd": 90, "nominal_monthly_tranche_usd": 27,
        "months_behind": 1, "cycle_tranche_usd": 25,
        "monthly_remaining_budget_usd": 300,
    }
    value.update(changes)
    return value


@pytest.mark.parametrize(("status", "role", "allowed", "maximum"), [
    ("ALIVE", core_strategy.CONVICTION_UPGRADE, True, 1.0),
    ("WATCH", core_strategy.CONVICTION_UPGRADE, True, 0.5),
    ("DAMAGED", core_strategy.CONVICTION_UPGRADE, True, 0.25),
    ("BROKEN", core_strategy.CONVICTION_UPGRADE, False, 0.0),
    ("UNKNOWN", core_strategy.CONVICTION_UPGRADE, False, 0.0),
    ("UNKNOWN", core_strategy.CORE_DEFAULT, True, 1.0),
])
def test_thesis_hierarchy(status, role, allowed, maximum):
    result = safety.thesis_gate(status, role, cfg())
    assert result["allowed"] is allowed
    assert result["multiplier"] <= maximum


def test_broken_thesis_never_creates_buy():
    context = manager.build_context(
        cfg(), candidate(
            ticker="RIO", asset_kind="stock",
            core_policy_role=core_strategy.CONVICTION_UPGRADE,
            thesis_status="BROKEN", core_book_market_value=1000,
            core_conviction_sector_market_value=10,
        ), plan(ticker="RIO", current_market_value_usd=50),
        global_policy=policy(), thesis_status="BROKEN",
    )
    assert context["executed_tranche_usd"] == 0
    assert context["decision"] == "THESIS_REVIEW"


def test_unknown_conviction_is_blocked_but_etf_is_eligible():
    stock = manager.build_context(
        cfg(), candidate(ticker="RIO", asset_kind="stock",
                         core_policy_role=core_strategy.CONVICTION_UPGRADE,
                         thesis_status="UNKNOWN"),
        plan(ticker="RIO", current_market_value_usd=40),
        global_policy=policy(), thesis_status="UNKNOWN",
    )
    fund = manager.build_context(
        cfg(), candidate(thesis_status="UNKNOWN"), plan(),
        global_policy=policy(), thesis_status="UNKNOWN",
    )
    assert stock["executed_tranche_usd"] == 0
    assert fund["executed_tranche_usd"] > 0


def test_damaged_thesis_can_only_use_small_fraction():
    alive = manager.build_context(cfg(), candidate(), plan(), global_policy=policy())
    damaged = manager.build_context(
        cfg(), candidate(thesis_status="DAMAGED"), plan(),
        global_policy=policy(), thesis_status="DAMAGED",
    )
    assert 0 <= damaged["executed_tranche_usd"] <= alive["executed_tranche_usd"] * .25 + .01


def test_projected_sector_cap_reduces_amount_before_target():
    context = manager.build_context(
        cfg(), candidate(actual_pct=8, core_book_market_value=1000),
        plan(current_market_value_usd=80, required_topup_usd=10),
        global_policy=policy(),
    )
    assert context["executed_tranche_usd"] <= 10
    assert context["projected_exposure"]["sector_weight_after_pct"] <= 9.01


def test_small_portfolio_fractional_logic_cannot_oversize_sector():
    context = manager.build_context(
        cfg(), candidate(
            sector="robotics_physical_automation", ticker="BOTZ",
            core_book_market_value=100, actual_pct=4,
        ),
        plan(
            sector="robotics_physical_automation", ticker="BOTZ", target_pct=4.5,
            current_market_value_usd=4, final_target_value_usd=4.5,
            required_topup_usd=.5,
        ), global_policy=policy(),
    )
    assert context["executed_tranche_usd"] <= .53
    assert context["executed_tranche_usd"] == 0


def test_position_cap_reduces_individual_add():
    caps = safety.projected_caps(
        cfg(), candidate(
            ticker="RIO", asset_kind="stock",
            core_policy_role=core_strategy.CONVICTION_UPGRADE,
            core_ticker_market_value=69, core_book_market_value=1000,
            core_conviction_sector_market_value=20,
        ), plan(current_market_value_usd=80),
    )
    assert caps.position_cap_amount_usd is not None
    assert caps.position_cap_amount_usd < 7


def test_cluster_cap_is_projected_and_binding():
    caps = safety.projected_caps(
        cfg(), candidate(
            ticker="TSM", sector="ai_semiconductors", asset_kind="stock",
            core_policy_role=core_strategy.CONVICTION_UPGRADE,
            core_book_market_value=1000,
            core_asset_cluster_market_values={"ai_semiconductor_supply_chain": 119},
        ), plan(sector="ai_semiconductors", target_pct=20,
                current_market_value_usd=80),
    )
    assert caps.asset_cluster_cap_amount_usd is not None
    assert caps.asset_cluster_cap_amount_usd < 2


def test_conviction_cap_blocks_more_stock_but_leaves_etf_capacity():
    config = cfg()
    stock = safety.projected_caps(
        config, candidate(
            ticker="RIO", asset_kind="stock",
            core_policy_role=core_strategy.CONVICTION_UPGRADE,
            core_conviction_sector_market_value=27,
        ), plan(current_market_value_usd=90),
    )
    fund = safety.projected_caps(
        config, candidate(), plan(current_market_value_usd=90),
    )
    assert stock.conviction_cap_amount_usd == 0
    assert fund.conviction_cap_amount_usd is None


def test_etf_wins_unless_conviction_advantage_is_explicit():
    config = cfg()
    base = {"ticker": "PICK", "sector": "critical_minerals_copper_uranium",
            "asset_kind": "etf", "score": 7, "valuation": "neutral",
            "rsi": 55, "drawdown_pct": -3}
    unclear = {"ticker": "RIO", "sector": "critical_minerals_copper_uranium",
               "asset_kind": "stock", "score": 9, "valuation": "neutral",
               "thesis_status": "ALIVE", "rsi": 40, "drawdown_pct": -15,
               "sec_fundamentals": {"net_income": 1, "free_cash_flow": 1}}
    rows = core_strategy.annotate_candidates(config, [base, unclear])
    assert next(row for row in rows if row["ticker"] == "RIO")["core_policy_eligible"] is False
    clear = {**unclear, "valuation": "passed"}
    rows = core_strategy.annotate_candidates(config, [base, clear])
    rio = next(row for row in rows if row["ticker"] == "RIO")
    assert rio["core_policy_eligible"] is True
    assert rio["core_conviction_safety_ready"] is True


@pytest.mark.parametrize(("regime", "multiplier"), [
    ("NORMAL", 1.0), ("ELEVATED", .9), ("OVERHEATED", .75),
    ("CORRECTION_RISK", .5), ("CRISIS_WATCH", .2), ("CRISIS", 0.0),
])
def test_global_risk_is_final_downgrade_only_envelope(regime, multiplier):
    result = safety.global_risk_envelope(25, policy(regime, multiplier), cfg())
    assert result["maximum_amount_usd"] == pytest.approx(25 * multiplier)
    assert result["maximum_amount_usd"] <= 25


def test_missing_global_risk_is_conservative():
    result = safety.global_risk_envelope(25, None, cfg())
    assert result["data_status"] == "UNAVAILABLE"
    assert result["maximum_amount_usd"] == 12.5


def test_stale_price_removes_buy_instead_of_creating_risk():
    context = manager.build_context(
        cfg(), candidate(data_freshness="STALE"), plan(), global_policy=policy(),
    )
    assert context["executed_tranche_usd"] == 0
    assert context["decision"] in {"SAFETY_REVIEW", "REVIEW"}


def test_missing_timing_inputs_lower_confidence():
    context = manager.build_context(
        cfg(), candidate(weekly_rsi=None, atr=None, ma200=None), plan(),
        global_policy=policy(),
    )
    assert context["timing_confidence"]["level"] in {"LOW", "MEDIUM"}
    assert {"weekly_rsi", "atr"} <= set(context["timing_confidence"]["missing"])


def test_queue_reselects_sector_instrument_and_does_not_lock_old_ticker():
    config, connection = cfg(), conn()
    db.upsert_core_accumulation_queue(connection, {
        "sector": "robotics_physical_automation", "ticker": "ROK",
        "asset_role": "monitoring_only", "planned_tranche_usd": 25,
        "queued_tranche_usd": 25, "queued_amount_usd": 25,
        "capital_intent_usd": 25, "status": "WAITING",
    })
    state = PortfolioState(
        positions=[], sector_weights=[SectorWeight(
            "robotics_physical_automation", 4.5, 0, 0, -4.5, "missing"
        )], long_term_book_value=1000, speculative_value=0,
        total_cost_core=0, total_pnl_core=0, total_pnl_pct_core=0,
        core_nav=1000, total_portfolio_value=1000,
    )
    quotes = {
        "BOTZ": Quote(ticker="BOTZ", ok=True, price=120, rsi=82, ma20=100,
                       ma50=95, ma200=80, drawdown_pct=-1, data_age_minutes=1),
        "ROBO": Quote(ticker="ROBO", ok=True, price=50, rsi=43, ma20=51,
                       ma50=50, ma200=45, drawdown_pct=-10, data_age_minutes=1),
    }
    events = manager.review_queue(
        config, connection, state, quotes, policy(), now=datetime(2026, 8, 10, 17),
    )
    row = db.get_core_accumulation_queue(connection)[0]
    assert row["ticker"] == "ROBO"
    assert row["previous_preferred_ticker"] == "ROK"
    assert events and events[0]["kind"] == "QUEUE_READY"
    assert connection.execute("SELECT COUNT(*) n FROM transactions").fetchone()["n"] == 0


def test_queue_under_correction_risk_cannot_restore_normal_size():
    normal = manager.build_context(cfg(), candidate(), plan(), global_policy=policy())
    correction = manager.build_context(
        cfg(), candidate(), plan(), global_policy=policy("CORRECTION_RISK", .5),
    )
    assert correction["executed_tranche_usd"] <= correction["deterministic_max_amount_usd"]
    assert correction["executed_tranche_usd"] < normal["executed_tranche_usd"]


def test_queue_intent_is_reduced_to_fresh_sector_gap():
    config, connection = cfg(), conn()
    db.upsert_core_accumulation_queue(connection, {
        "sector": "healthcare_medtech_pharma", "ticker": "ABT",
        "asset_role": "conviction_upgrade", "planned_tranche_usd": 20,
        "queued_tranche_usd": 20, "queued_amount_usd": 20,
        "capital_intent_usd": 20, "status": "WAITING",
    })
    state = PortfolioState(
        positions=[], sector_weights=[SectorWeight(
            "healthcare_medtech_pharma", 18, 17.5, 175, -0.5, "on_target"
        )], long_term_book_value=1000, speculative_value=0,
        total_cost_core=0, total_pnl_core=0, total_pnl_pct_core=0,
        core_nav=1000, total_portfolio_value=1000,
    )
    quotes = {
        "XLV": Quote(ticker="XLV", ok=True, price=150, rsi=55, weekly_rsi=55,
                     ma20=149, ma50=145, ma200=130, atr=2,
                     drawdown_pct=-5, data_age_minutes=1),
    }
    manager.review_queue(
        config, connection, state, quotes, policy(), now=datetime(2026, 8, 10, 17),
    )
    row = db.get_core_accumulation_queue(connection)[0]
    assert row["capital_intent_usd"] == pytest.approx(5)
    assert row["queued_amount_usd"] == pytest.approx(5)


def test_valid_pending_recommendation_blocks_duplicate_queue_activation():
    config, connection = cfg(), conn()
    context = manager.build_context(config, candidate(), plan(), global_policy=policy())
    db.save_core_recommendation(connection, context)
    db.upsert_core_accumulation_queue(connection, {
        **context, "queued_amount_usd": 20, "capital_intent_usd": 20,
        "status": "WAITING",
    })
    state = PortfolioState(
        positions=[], sector_weights=[SectorWeight(
            "critical_minerals_copper_uranium", 9, 0, 0, -9, "missing"
        )], long_term_book_value=1000, speculative_value=0,
        total_cost_core=0, total_pnl_core=0, total_pnl_pct_core=0,
        core_nav=1000, total_portfolio_value=1000,
    )
    quotes = {"PICK": Quote(
        ticker="PICK", ok=True, price=50, rsi=40, weekly_rsi=45,
        ma20=49, ma50=48, ma200=42, atr=1.5, drawdown_pct=-10,
        data_age_minutes=1,
    )}
    events = manager.review_queue(
        config, connection, state, quotes, policy(), now=datetime(2026, 8, 10, 17),
    )
    assert events == []
    assert connection.execute(
        "SELECT COUNT(*) n FROM core_recommendations WHERE status='RECOMMENDED'"
    ).fetchone()["n"] == 1


def test_ready_pending_queue_reminds_without_creating_a_second_recommendation():
    config, connection = cfg(), conn()
    context = manager.build_context(config, candidate(), plan(), global_policy=policy())
    db.save_core_recommendation(connection, context)
    db.upsert_core_accumulation_queue(connection, {
        **context, "queued_amount_usd": 20, "capital_intent_usd": 20,
        "status": "READY",
    })
    connection.execute(
        "UPDATE core_accumulation_queue SET last_alerted_at=?",
        ("2026-08-04T16:20:00",),
    )
    connection.commit()
    state = PortfolioState(
        positions=[], sector_weights=[SectorWeight(
            "critical_minerals_copper_uranium", 9, 0, 0, -9, "missing"
        )], long_term_book_value=1000, speculative_value=0,
        total_cost_core=0, total_pnl_core=0, total_pnl_pct_core=0,
        core_nav=1000, total_portfolio_value=1000,
    )
    quotes = {"PICK": Quote(
        ticker="PICK", ok=True, price=50, rsi=40, ma20=49, ma50=48,
        ma200=42, drawdown_pct=-10, data_age_minutes=1,
    )}

    events = manager.review_queue(
        config, connection, state, quotes, policy(),
        now=datetime(2026, 8, 10, 17),
    )

    assert [event["kind"] for event in events] == ["QUEUE_PENDING_REVIEW"]
    assert "not a new buy instruction" in events[0]["message"]
    assert connection.execute(
        "SELECT COUNT(*) n FROM core_recommendations WHERE status='RECOMMENDED'"
    ).fetchone()["n"] == 1
    assert manager.review_queue(
        config, connection, state, quotes, policy(),
        now=datetime(2026, 8, 10, 18),
    ) == []


def test_ready_pending_queue_does_not_remind_with_stale_quote():
    config, connection = cfg(), conn()
    context = manager.build_context(config, candidate(), plan(), global_policy=policy())
    db.save_core_recommendation(connection, context)
    db.upsert_core_accumulation_queue(connection, {
        **context, "queued_amount_usd": 20, "capital_intent_usd": 20,
        "status": "READY",
    })
    connection.execute(
        "UPDATE core_accumulation_queue SET last_alerted_at=?",
        ("2026-08-04T16:20:00",),
    )
    connection.commit()
    state = PortfolioState(
        positions=[], sector_weights=[SectorWeight(
            "critical_minerals_copper_uranium", 9, 0, 0, -9, "missing"
        )], long_term_book_value=1000, speculative_value=0,
        total_cost_core=0, total_pnl_core=0, total_pnl_pct_core=0,
        core_nav=1000, total_portfolio_value=1000,
    )
    quotes = {"PICK": Quote(
        ticker="PICK", ok=True, price=50, data_age_minutes=10_000,
    )}

    assert manager.review_queue(
        config, connection, state, quotes, policy(),
        now=datetime(2026, 8, 10, 17),
    ) == []


@pytest.mark.parametrize(("ticker", "sector", "current_pct", "target_pct"), [
    ("PICK", "critical_minerals_copper_uranium", 10.13, 9.0),
    ("FXI", "emerging_markets", 10.15, 10.0),
    ("SOXQ", "ai_semiconductors", 10.84, 7.0),
])
def test_historical_core_buys_are_no_add_when_sector_is_now_overweight(
        ticker, sector, current_pct, target_pct):
    context = manager.build_context(
        cfg(), candidate(
            ticker=ticker, sector=sector, actual_pct=current_pct,
            thesis_status="ALIVE",
        ),
        plan(
            ticker=ticker, sector=sector, target_pct=target_pct,
            current_market_value_usd=current_pct * 10,
            required_topup_usd=0,
        ),
        global_policy=policy(), thesis_status="ALIVE",
    )
    assert context["decision"] == "NO_ADD"
    assert context["executed_tranche_usd"] == 0


def test_legacy_recommendation_cannot_reserve_sector_after_v31():
    config, connection = cfg(), conn()
    legacy = manager.build_context(config, candidate(), plan(), global_policy=policy())
    legacy["version"] = "lite-1.0"
    db.save_core_recommendation(connection, legacy)
    plans = [plan()]
    manager.prepare_plans(config, connection, plans, [candidate()])
    assert plans[0]["portfolio_manager"]["decision"] != "RECOMMENDATION_PENDING"
    assert connection.execute(
        "SELECT status FROM core_recommendations ORDER BY id DESC LIMIT 1"
    ).fetchone()["status"] == "EXPIRED"


def test_opportunity_position_does_not_distort_core_completion():
    holdings = [
        {"ticker": "LMT", "sector": "defense_aerospace", "mode": "core",
         "quantity": 1, "avg_price": 50},
        {"ticker": "PAVE", "sector": "energy_nuclear_grid_datacenters", "mode": "core",
         "quantity": 1, "avg_price": 50},
        {"ticker": "RKLB", "sector": "defense_aerospace", "mode": "opportunity",
         "quantity": 10, "avg_price": 90},
    ]
    quotes = {ticker: {"price": price} for ticker, price in {
        "LMT": 50, "PAVE": 50, "RKLB": 90,
    }.items()}
    state = portfolio.build_state(holdings, quotes, cfg().target_allocations)
    assert state.core_nav == 100
    assert state.long_term_book_value == 1000
    assert state.sector_map()["defense_aerospace"].actual_pct == 50


def test_multitheme_company_is_counted_once_in_primary_sector():
    holdings = [{"ticker": "ABBNY", "sector": "energy_nuclear_grid_datacenters",
                 "mode": "core", "quantity": 1, "avg_price": 100}]
    state = portfolio.build_state(
        holdings, {"ABBNY": {"price": 100}}, cfg().target_allocations,
    )
    assert state.core_nav == 100
    assert state.sector_map()["energy_nuclear_grid_datacenters"].market_value == 100
    assert state.sector_map()["robotics_physical_automation"].market_value == 0
    assert core_strategy.theme_attribution(
        cfg(), "ABBNY", "energy_nuclear_grid_datacenters"
    )["allocation_counted_once"] is True


def test_non_cluster_purchase_does_not_increase_projected_cluster_exposure():
    guardrail = SimpleNamespace(
        combined_weight=60.0,
        cluster=["ai_semiconductors", "energy_nuclear_grid_datacenters"],
    )
    result = safety.projected_state(
        candidate(sector="cash_gold_reserve", ticker="SGOV"),
        plan(sector="cash_gold_reserve", ticker="SGOV"), 25, guardrail,
    )
    assert result["cluster_weight_after_pct"] < 60.0


def test_cash_gold_suballocation_prefers_cash_first_then_gold():
    config = cfg()
    assert core_strategy.suballocation_gap_score(
        config, "cash_gold_reserve", "SGOV", []
    ) > core_strategy.suballocation_gap_score(
        config, "cash_gold_reserve", "GLDM", []
    )
    positions = [{
        "ticker": "SGOV", "sector": "cash_gold_reserve", "mode": "core",
        "market_value": 10,
    }]
    assert core_strategy.suballocation_gap_score(
        config, "cash_gold_reserve", "GLDM", positions
    ) > core_strategy.suballocation_gap_score(
        config, "cash_gold_reserve", "SGOV", positions
    )


def test_em_suballocation_prefers_broad_anchor_when_china_satellite_is_full():
    config = cfg()
    positions = [
        {"ticker": "FXI", "sector": "emerging_markets", "mode": "core",
         "market_value": 24.31},
        {"ticker": "EWZ", "sector": "emerging_markets", "mode": "core",
         "market_value": 21.27},
    ]

    broad_gap = core_strategy.suballocation_gap_score(
        config, "emerging_markets", "EEM", positions
    )
    china_gap = core_strategy.suballocation_gap_score(
        config, "emerging_markets", "FXI", positions
    )

    assert broad_gap == 70.0
    assert china_gap < 0


def test_short_duration_reserve_does_not_use_equity_overbought_penalty():
    context = manager.build_context(
        cfg(), candidate(
            sector="cash_gold_reserve", ticker="SGOV", rsi=99,
            weekly_rsi=99, drawdown_pct=0, ma20=99, ma50=98, ma200=95,
        ),
        plan(
            sector="cash_gold_reserve", ticker="SGOV", target_pct=5,
            current_market_value_usd=0, final_target_value_usd=50,
            required_topup_usd=50,
        ),
        global_policy=policy(),
    )
    assert context["current_entry_timing_score"] == 65
    assert context["timing_confidence"]["model"] == "short_duration_reserve"
    assert context["executed_tranche_usd"] > 0


def test_cash_gold_has_real_eligible_accumulation_universe():
    config = cfg()
    core = set(strategic_universe.tickers(config, "core"))
    policy_row = core_strategy.sector_policy(config, "cash_gold_reserve")
    assert {"SGOV", "GLDM"} <= core
    assert policy_row["core_default"] == ["SGOV", "GLDM"]


def test_overweight_sector_never_adds_even_with_good_timing():
    context = manager.build_context(
        cfg(), candidate(actual_pct=10, rsi=35), plan(), global_policy=policy(),
    )
    assert context["decision"] == "NO_ADD"
    assert context["executed_tranche_usd"] == 0


def _signal(context, amount=5):
    return trade_signals.TradeSignal(
        ticker="PICK", mode="core", amount_usd=amount, score=80, confidence=80,
        horizon="years", thesis=["test"], risks=[],
        sector="critical_minerals_copper_uranium", action="buy",
        core_portfolio_context=context,
    )


def test_llm_cannot_increase_deterministic_amount():
    context = manager.build_context(cfg(), candidate(), plan(), global_policy=policy())
    context["deterministic_max_amount_usd"] = 5
    signal = _signal(context, 5)
    kept, outcomes = signal_review_agent.apply_decisions([signal], [{
        "ticker": "PICK", "mode": "core", "decision": "send",
        "reason": "increase position", "adjusted_amount_usd": 10,
        "adjusted_confidence": 80, "red_flags": [],
        "human_review_required": False, "debate_verdict": None,
    }])
    assert kept[0].action == "armed_watch"
    assert kept[0].amount_usd <= 5
    assert outcomes[("PICK", "core")]["verdict"] == "watch"


def test_llm_cannot_approve_broken_thesis():
    context = manager.build_context(
        cfg(), candidate(thesis_status="BROKEN"), plan(),
        global_policy=policy(), thesis_status="BROKEN",
    )
    signal = _signal(context, 0)
    kept, outcomes = signal_review_agent.apply_decisions([signal], [{
        "ticker": "PICK", "mode": "core", "decision": "send",
        "reason": "approve", "adjusted_amount_usd": None,
        "adjusted_confidence": 80, "red_flags": [],
        "human_review_required": False, "debate_verdict": None,
    }])
    assert kept[0].action == "armed_watch"
    assert kept[0].amount_usd == 0
    assert outcomes[("PICK", "core")]["verdict"] == "watch"


def test_recommendation_never_creates_transaction():
    connection = conn()
    context = manager.build_context(cfg(), candidate(), plan(), global_policy=policy())
    db.save_core_recommendation(connection, context)
    db.upsert_core_accumulation_queue(connection, context)
    assert connection.execute("SELECT COUNT(*) n FROM transactions").fetchone()["n"] == 0


def test_negative_queue_is_clamped_and_duplicate_sector_is_idempotent():
    connection = conn()
    item = {"sector": "broad_index", "ticker": "IVV", "planned_tranche_usd": 25,
            "queued_tranche_usd": -5, "queued_amount_usd": -5, "status": "WAITING"}
    db.upsert_core_accumulation_queue(connection, item)
    db.upsert_core_accumulation_queue(connection, {**item, "ticker": "VOO"})
    rows = db.get_core_accumulation_queue(connection)
    assert len(rows) == 1
    assert rows[0]["queued_amount_usd"] >= 0


def test_market_observation_age_is_derived_from_market_time():
    age = _market_age_minutes("2026-08-10", datetime.fromisoformat(
        "2026-08-10T21:00:00+00:00"
    ))
    assert age == pytest.approx(60)


def test_agent_value_metrics_distinguish_context_from_decision_impact():
    connection = conn()
    agent_storage.save_agent_run(
        connection, run_id=1, job_name="test", agent_name="signal_review_agent",
        model="test", status="ok", input_data={}, output_data={"status": "ok"},
        schema_valid=True, fallback_used=False, cost_usd=.01,
    )
    agent_storage.save_decision_attribution(
        connection, run_id=1, job_name="test", ticker="PICK", mode="core",
        sequence_order=1, agent_name="signal_review_agent",
        score_before=80, score_after=80, amount_before=10, amount_after=5,
        decision_before="buy", decision_after="buy", impact_type="SIZE_REDUCTION",
    )
    metrics = agent_storage.agent_value_metrics(connection)
    row = next(item for item in metrics if item["agent"] == "signal_review_agent")
    assert row["calls"] == 1
    assert row["size_reduction_count"] == 1
    assert row["decision_impact_count"] == 1
