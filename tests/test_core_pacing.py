import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from app.config import Config
from services import core_pacing, db, digest, portfolio, trade_signals


NOW = datetime(2026, 7, 25, 12, 0, 0)


def _cfg(*, live: bool = False):
    cfg = Config(load_env=False)
    cfg.strategy.pop("core_ig_qs", None)  # exercise the historical v3.3 pacing contract
    cfg.strategy["budgeting"]["monthly_core_budget_usd"] = 100
    cfg.strategy["accumulation_phase"]["pacing"]["rollout_stage"] = (
        "live" if live else "dry_run"
    )
    return cfg


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _candidate(**overrides):
    row = {
        "ticker": "SOXQ",
        "sector": "ai_semiconductors",
        "asset_kind": "etf",
        "score": 80.0,
        "action": "starter_buy",
        "target_pct": 7.0,
        "actual_pct": 0.0,
        "delta": -7.0,
        "price": 300.0,
        "drawdown_pct": -5.0,
        "rsi": 45.0,
        "valuation": "neutral",
        "core_sector_market_value": 0.0,
        "return_20d_pct": 2.0,
        "sector_benchmark_ticker": "SOXQ",
        "sector_return_20d_pct": 2.0,
        "price_ok": True,
    }
    row.update(overrides)
    return row


def _snapshots(conn, ticker: str, drawdowns: list[float]):
    for offset, value in enumerate(reversed(drawdowns)):
        when = NOW - timedelta(days=offset)
        conn.execute(
            """INSERT INTO price_snapshots
               (ticker, price, drawdown_pct, snapshot_at)
               VALUES (?,?,?,?)""",
            (ticker, 100.0, value, when.isoformat(timespec="seconds")),
        )
    conn.commit()


def _plan(cfg, conn, candidate=None):
    plans = core_pacing.get_cycle_tranches(
        cfg,
        conn,
        [candidate or _candidate()],
        remaining_core_budget=100.0,
        current=NOW,
    )
    return next(
        row for row in plans if row["sector"] == "ai_semiconductors"
    )


def test_target_value_path_is_linear_over_vintage():
    assert core_pacing.target_value_path(10, 100, 24, 1) == pytest.approx(10)
    assert core_pacing.target_value_path(10, 100, 24, 12) == pytest.approx(120)
    assert core_pacing.target_value_path(10, 100, 24, 30) == pytest.approx(240)


def test_production_config_enables_live_pacing_with_250_monthly_budget():
    cfg = Config(load_env=False)
    assert cfg.budgeting_cfg["monthly_core_budget_usd"] == 250
    assert core_pacing.rollout_stage(cfg) == "live"


def test_target_reconciliation_retires_legacy_targets_and_queue_intents():
    cfg = _cfg(live=True)
    conn = _conn()
    conn.execute(
        """INSERT INTO core_sector_pacing
           (sector,target_pct,vintage_start,vintage_months,cumulative_invested_usd,
            last_buy_at,months_since_last_buy,last_drawdown_tier,last_computed_at)
           VALUES ('broad_index',3,'2026-07-01',24,10,NULL,0,'none',?)""",
        (NOW.isoformat(timespec="seconds"),),
    )
    conn.execute(
        """INSERT INTO core_accumulation_queue
           (sector,ticker,status,queued_amount_usd,queued_tranche_usd,
            recommended_now_usd,capital_intent_usd,decision,updated_at)
           VALUES ('broad_index','IVV','READY',12,12,12,12,'BUY_TODAY',?)""",
        (NOW.isoformat(timespec="seconds"),),
    )
    conn.commit()

    result = core_pacing.reconcile_target_state(cfg, conn, current=NOW)

    assert "broad_index" in result["target_updates"]
    assert "broad_index" in result["queue_cancelled"]
    state = conn.execute(
        "SELECT target_pct FROM core_sector_pacing WHERE sector='broad_index'"
    ).fetchone()
    queue = conn.execute(
        """SELECT status,queued_amount_usd,capital_intent_usd,decision
           FROM core_accumulation_queue WHERE sector='broad_index'"""
    ).fetchone()
    assert state["target_pct"] == 0
    assert queue["status"] == "CANCELLED"
    assert queue["queued_amount_usd"] == 0
    assert queue["capital_intent_usd"] == 0
    assert queue["decision"] == "TARGET_REMOVED"
    conn.close()


@pytest.mark.parametrize(
    ("drawdown", "tier"),
    [
        (-2, "none"),
        (-8, "mild"),
        (-14.9, "mild"),
        (-15, "good"),
        (-24.9, "good"),
        (-25, "deep"),
        (-50, "deep"),
    ],
)
def test_drawdown_tiers_are_config_driven(drawdown, tier):
    cfg = _cfg()
    assert core_pacing.classify_drawdown(
        drawdown, cfg.accumulation_phase_cfg["pacing"]
    ) == tier


def test_sector_ahead_of_path_receives_no_new_capital():
    cfg = _cfg()
    conn = _conn()
    plan = _plan(cfg, conn, _candidate(core_sector_market_value=200.0))
    assert plan["required_topup_usd"] < 0
    assert plan["ahead_of_target_path"] is True
    assert plan["tranche_type"] == "no_add"
    assert plan["floor_tranche_usd"] == pytest.approx(1.0, abs=0.01)
    assert plan["requested_tranche_usd"] == 0.0
    assert plan["cycle_tranche_usd"] == 0.0
    assert "ahead of its current target path" in plan["blocked_reason"]


def test_good_drawdown_accelerates_only_after_three_distinct_days():
    cfg = _cfg()
    conn = _conn()
    _snapshots(conn, "SOXQ", [-20, -20])
    plan = _plan(cfg, conn, _candidate(drawdown_pct=-20))
    assert plan["persistence_days"] == 2
    assert plan["effective_drawdown_tier"] == "none"
    assert plan["cycle_tranche_usd"] == pytest.approx(4.0)

    _snapshots(conn, "SOXQ", [-20, -20, -20])
    plan = _plan(cfg, conn, _candidate(drawdown_pct=-20))
    assert plan["persistence_days"] >= 3
    assert plan["effective_drawdown_tier"] == "good"
    assert plan["cycle_tranche_usd"] == pytest.approx(10.0)


def test_deep_drawdown_downgrades_without_recent_alive_thesis():
    cfg = _cfg()
    conn = _conn()
    _snapshots(conn, "SOXQ", [-30, -30, -30])
    plan = _plan(cfg, conn, _candidate(drawdown_pct=-30))
    assert plan["drawdown_tier"] == "deep"
    assert plan["thesis_alive"] is False
    assert plan["effective_drawdown_tier"] == "good"
    assert plan["drawdown_multiplier"] == pytest.approx(2.5)


def test_deep_drawdown_uses_deep_multiplier_with_alive_thesis():
    cfg = _cfg()
    cfg.trade_signals_cfg["max_core_trade_usd"] = 100
    conn = _conn()
    _snapshots(conn, "SOXQ", [-30, -30, -30])
    conn.execute(
        """INSERT INTO agent_runs
           (created_at, agent_name, ticker, mode, model, status, output_json,
            schema_valid, fallback_used, cost_usd)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            NOW.isoformat(timespec="seconds"),
            "core_thesis_monitor",
            "SOXQ",
            "core",
            "test",
            "ok",
            json.dumps({"thesis_status": "alive"}),
            1,
            0,
            0.0,
        ),
    )
    conn.commit()
    plan = _plan(cfg, conn, _candidate(drawdown_pct=-30))
    assert plan["thesis_alive"] is True
    assert plan["effective_drawdown_tier"] == "deep"
    assert plan["cycle_tranche_usd"] == pytest.approx(12.0)


def test_ticker_specific_drawdown_requires_alive_thesis():
    cfg = _cfg()
    conn = _conn()
    _snapshots(conn, "NVDA", [-20, -20, -20])
    plan = _plan(
        cfg,
        conn,
        _candidate(
            ticker="NVDA",
            asset_kind="stock",
            drawdown_pct=-20,
            return_20d_pct=-10,
            sector_benchmark_ticker="SOXQ",
            sector_return_20d_pct=0,
        ),
    )
    assert plan["scope"] == "ticker_specific"
    assert plan["effective_drawdown_tier"] == "none"
    assert plan["cycle_tranche_usd"] == pytest.approx(4.0)


def test_accelerator_respects_final_gap_cap():
    cfg = _cfg()
    cfg.accumulation_phase_cfg["pacing"]["accelerator_tiers"]["deep"][
        "multiplier"
    ] = 100
    cfg.trade_signals_cfg["max_core_trade_usd"] = 100
    conn = _conn()
    _snapshots(conn, "SOXQ", [-30, -30, -30])
    conn.execute(
        """INSERT INTO agent_runs
           (created_at, agent_name, ticker, mode, model, status, output_json,
            schema_valid, fallback_used, cost_usd)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            NOW.isoformat(timespec="seconds"),
            "core_thesis_monitor",
            "SOXQ",
            "core",
            "test",
            "ok",
            json.dumps({"thesis_status": "alive"}),
            1,
            0,
            0.0,
        ),
    )
    conn.commit()
    plan = _plan(cfg, conn, _candidate(drawdown_pct=-30))
    assert plan["cycle_tranche_usd"] == pytest.approx(33.6)


def test_recent_pending_core_tranche_is_accounted_for():
    cfg = _cfg()
    conn = _conn()
    db.save_trade_signal(conn, {
        "ticker": "SOXQ",
        "mode": "core",
        "sector": "ai_semiconductors",
        "action": "buy",
        "amount_usd": 9.5,
        "score": 80,
        "confidence": 80,
        "horizon": "3-5 years",
        "thesis": "",
        "risks": "",
        "tradingview_url": "",
        "fingerprint": "SOXQ|core|buy",
    })
    plan = _plan(cfg, conn)
    assert plan["pending_tranches_usd"] == pytest.approx(9.5)
    assert plan["cycle_tranche_usd"] == 0


def test_each_sector_keeps_only_best_representative():
    cfg = _cfg()
    conn = _conn()
    candidates = [
        _candidate(ticker="SOXQ", score=70),
        _candidate(ticker="SOXX", score=90, sector_benchmark_ticker="SOXQ"),
        _candidate(
            ticker="ITA",
            sector="defense_aerospace",
            score=80,
            target_pct=12.5,
            sector_benchmark_ticker="ITA",
        ),
    ]
    plans = core_pacing.get_cycle_tranches(
        cfg, conn, candidates, remaining_core_budget=100, current=NOW
    )
    by_sector = {row["sector"]: row for row in plans}
    assert by_sector["ai_semiconductors"]["ticker"] == "SOXX"
    assert by_sector["defense_aerospace"]["ticker"] == "ITA"


def test_cycle_allocations_share_one_budget_and_reserve_sector_floors():
    cfg = _cfg()
    cfg.trade_signals_cfg["max_core_trade_usd"] = 100
    conn = _conn()
    candidates = [
        _candidate(),
        _candidate(
            ticker="ITA",
            sector="defense_aerospace",
            target_pct=12.5,
            sector_benchmark_ticker="ITA",
        ),
        _candidate(
            ticker="CIBR",
            sector="cybersecurity",
            target_pct=7.5,
            sector_benchmark_ticker="CIBR",
        ),
    ]
    plans = core_pacing.get_cycle_tranches(
        cfg, conn, candidates, remaining_core_budget=8.0, current=NOW
    )
    represented = [
        row for row in plans
        if row["sector"] in {
            "ai_semiconductors", "defense_aerospace", "cybersecurity"
        }
    ]
    assert sum(row["cycle_tranche_usd"] for row in represented) <= 8.0
    assert all(row["cycle_tranche_usd"] > 0 for row in represented)


def test_state_table_is_updated_idempotently():
    cfg = _cfg()
    conn = _conn()
    _plan(cfg, conn)
    _plan(cfg, conn)
    rows = conn.execute(
        "SELECT * FROM core_sector_pacing WHERE sector='ai_semiconductors'"
    ).fetchall()
    assert len(rows) == 1
    assert rows[0]["vintage_months"] == 24


def test_trade_signal_schema_persists_sector():
    conn = _conn()
    signal_id = db.save_trade_signal(conn, {
        "ticker": "SOXQ",
        "mode": "core",
        "sector": "ai_semiconductors",
        "action": "buy",
        "amount_usd": 10,
        "score": 80,
        "confidence": 80,
        "horizon": "3-5 years",
        "thesis": "",
        "risks": "",
        "tradingview_url": "",
        "fingerprint": "SOXQ|core|buy",
    })
    row = conn.execute(
        "SELECT sector FROM trade_signals WHERE id=?", (signal_id,)
    ).fetchone()
    assert row["sector"] == "ai_semiconductors"


def test_pacing_pool_keeps_low_score_sector_representative():
    cfg = _cfg()
    state = portfolio.build_state([], {}, cfg.target_allocations)
    quote = SimpleNamespace(
        ok=True,
        price=100.0,
        drawdown_pct=-1.0,
        rsi=69.0,
        return_20d_pct=1.0,
    )
    rows, blocked = digest._score_buy_candidates(
        cfg,
        state,
        {"SOXQ": quote},
        {},
        [{
            "ticker": "SOXQ",
            "sector": "ai_semiconductors",
            "asset_kind": "etf",
            "pre_score": 0,
        }],
        include_below_report_threshold=True,
    )
    assert blocked == []
    assert [row["ticker"] for row in rows] == ["SOXQ"]


def test_live_generate_uses_pacing_pool():
    cfg = _cfg(live=True)
    conn = _conn()
    candidate = _candidate(rsi=85)
    state = portfolio.build_state([], {}, cfg.target_allocations)
    report = {
        "macro_kill_switch_active": False,
        "correlation_guardrail": {"combined_weight": 0, "max_combined": 58},
        "sector_weights": [],
        "buy_candidates": [],
        "core_pacing_candidates": [candidate],
        "relative_strength_benchmark": {"return_20d_pct": 0},
        "market_regime": {"regime": "Range"},
    }
    signals = trade_signals.generate_signals(
        cfg,
        conn,
        report,
        state,
        opportunities=[],
        quotes={"SOXQ": SimpleNamespace(ok=True, price=300.0)},
        spec_universe=[],
    )
    core = [signal for signal in signals if signal.mode == "core"]
    assert len(core) == 1
    assert core[0].ticker == "SOXQ"


def test_update_state_is_deterministic_and_has_no_llm_dependency():
    cfg = _cfg()
    conn = _conn()

    class Provider:
        def get_quotes(self, tickers, use_cache=True):
            return {
                ticker: SimpleNamespace(
                    ok=True,
                    price=100.0,
                    drawdown_pct=-5.0,
                    return_20d_pct=1.0,
                )
                for ticker in tickers
            }

    result = core_pacing.update_state(cfg, conn, Provider(), current=NOW)
    assert result["status"] == "ok"
    assert result["rollout_stage"] == "dry_run"
    assert len(result["sectors"]) >= 1
    assert conn.execute(
        "SELECT COUNT(*) AS n FROM core_sector_pacing"
    ).fetchone()["n"] == len(result["sectors"])


def test_dry_run_keeps_legacy_rsi_veto():
    cfg = _cfg(live=False)
    conn = _conn()
    signal = trade_signals.build_core_signal(
        cfg,
        [_candidate(rsi=85)],
        conn,
        False,
        SimpleNamespace(combined_weight=0, max_combined=58, cluster=[]),
    )
    assert signal is None


def test_live_pacing_queues_computed_tranche_when_current_timing_is_poor():
    cfg = _cfg(live=True)
    conn = _conn()
    signal = trade_signals.build_core_signal(
        cfg,
        [_candidate(rsi=85)],
        conn,
        False,
        SimpleNamespace(combined_weight=0, max_combined=58, cluster=[]),
    )
    assert signal is not None
    assert signal.action == "watch"
    assert signal.amount_usd == 0
    assert signal.core_portfolio_context["planned_tranche_usd"] == pytest.approx(4.0)
    assert signal.core_portfolio_context["queued_tranche_usd"] == pytest.approx(4.0)
    assert "timing warning" in "\n".join(signal.thesis)


def test_live_pacing_keeps_macro_freeze_but_does_not_use_a_broad_bucket_as_a_hard_gate():
    cfg = _cfg(live=True)
    conn = _conn()
    candidate = _candidate(rsi=85)
    macro_signal = trade_signals.build_core_signal(
        cfg,
        [candidate],
        conn,
        True,
        SimpleNamespace(
            combined_weight=0,
            max_combined=58,
            cluster=cfg.correlation_guardrail["ai_capex_cluster"],
        ),
    )
    assert macro_signal is None

    correlation_signal = trade_signals.build_core_signal(
        cfg,
        [candidate],
        conn,
        False,
        SimpleNamespace(
            combined_weight=55,
            max_combined=58,
            cluster=cfg.correlation_guardrail["ai_capex_cluster"],
        ),
    )
    # The legacy broad sector aggregate is diagnostic only.  The live manager
    # applies issuer-sensitive AI-cycle sizing; it must not reject every
    # candidate merely because another member sector is full.
    assert correlation_signal is not None
    assert correlation_signal.amount_usd == 0.0
    assert correlation_signal.action == "watch"
