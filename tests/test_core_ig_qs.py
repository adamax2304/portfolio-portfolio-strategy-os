"""IG-QS v1.4 research acceptance scenarios and migration safety."""
from __future__ import annotations

from datetime import datetime, timezone

from app.config import Config
from services import core_ig_qs, db, digest, portfolio, trade_signals

NOW = datetime(2026, 9, 30, 20, 0, tzinfo=timezone.utc)


def _cfg():
    result = Config(load_env=False)
    # These are frozen legacy CONTROL/reconciliation cases. The modern path
    # has its own end-to-end fixtures in test_core_intelligence.py.
    result.strategy["core_ig_qs"]["intelligence"]["enabled"] = False
    return result


def _evidence(ticker: str, **changes):
    row = {
        "price": 100.0, "price_as_of": NOW.isoformat(), "drawdown_pct": -20,
        "high_52w": 120.0,
        "thesis_status": "THESIS_INTACT", "thesis_as_of": NOW.isoformat(),
        "valuation_state": "ATTRACTIVE", "revisions": "STABLE",
        "forward_return": {
            "base_5y_pct": 12.0, "bear_5y_pct": 2.0, "bull_5y_pct": 18.0,
            "assumptions": ["verified company-specific inputs"],
            "source_as_of": NOW.isoformat(),
        },
        "factor_exposures": {"physical_ai_power": 1.0},
        "diversification_score": 80, "implementation_score": 80,
        "liquidity_ok": True, "fundamental_change_verified": True,
        "holdings_fee_reviewed": True, "wrapper_exposure_reviewed": True,
        "fundamental_change": "verified stable KPIs", "sources": ["official-test-fixture"],
        "key_risk": "execution", "invalidation": "persistent order collapse",
        "why_not_wait": "documented return improvement", "confidence": 80,
    }
    row.update(changes)
    return {ticker: row}


def _run(ticker="GEV", *, evidence=None, ledger=None, other=None, cash=1000):
    return core_ig_qs.evaluate(
        _cfg(), evidence if evidence is not None else _evidence(ticker),
        ledger or {}, available_usd=cash,
        other_factor_exposure={} if other is None else other, now=NOW,
    )


def _row(result, ticker):
    return next(item for item in result["decisions"] if item["ticker"] == ticker)


def test_01_expensive_bull_market_does_not_force_target_fill():
    result = _run(evidence=_evidence("GEV", valuation_state="EXPENSIVE"))
    row = _row(result, "GEV")
    assert row["action"] == "HOLD" and row["proposed_tranche_usd"] == 0


def test_explicit_telegram_core_fill_is_idempotent_and_reduces_budget():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    core_ig_qs.ensure_schema(conn)
    core_ig_qs.mark_position_snapshot_baseline(conn)
    first = core_ig_qs.record_manual_fill(
        cfg, conn, "VTV", 200.0, 25.0, "telegram:42:101",
    )
    again = core_ig_qs.record_manual_fill(
        cfg, conn, "VTV", 200.0, 25.0, "telegram:42:101",
    )
    assert first["purchase_recorded"] is True
    assert first["monthly_budget"]["remaining_usd"] == 225.0
    assert again["duplicate"] is True
    assert conn.execute("SELECT quantity FROM core_ig_qs_ledger WHERE ticker='VTV'").fetchone()[0] == 0.125
    assert conn.execute("SELECT COUNT(*) FROM core_ig_qs_purchase_reconciliations").fetchone()[0] == 1
    conn.close()


def test_near_high_never_forces_equity_buy_for_monthly_budget():
    row = _row(_run(evidence=_evidence("GEV", high_52w=101.0)), "GEV")
    assert row["shadow_candidate"] is None
    assert "near 52-week high" in row["why_now"]


def test_expensive_fund_with_missing_forecast_explains_wait_without_bypassing_gap():
    evidence = _evidence(
        "IVV", valuation_state="EXPENSIVE", revisions="NOT_APPLICABLE",
        factor_exposures={}, capital_readiness="WATCH",
        forward_return={"base_5y_pct": None, "bear_5y_pct": None,
                        "bull_5y_pct": None, "assumptions": [],
                        "source_as_of": None},
        assessment_data_gaps=["dated forward scenario missing"],
    )
    row = _row(_run("IVV", evidence=evidence, cash=250), "IVV")
    assert row["action"] == "WATCH"
    assert row["proposed_tranche_usd"] == 0
    assert "valuation unattractive" in row["why_now"]
    assert "grounded_forward_return" in row["blocking_data_gaps"]
    message = core_ig_qs.render_daily_accumulation_status(
        _cfg(), {"available_usd": 250, "decisions": [row]}, now=NOW)
    assert "valuation unattractive" in message
    assert "checks:" in message and "five-year scenario not yet validated" in message


def test_02_healthy_drawdown_proposes_manual_pilot_tranche():
    row = _row(_run(), "GEV")
    assert row["action"] == "SMALL ADD" and row["shadow_candidate"] is None
    assert 0 < row["proposed_tranche_usd"] < 1000


def test_03_broken_thesis_blocks_averaging():
    row = _row(_run(evidence=_evidence("GEV", thesis_status="THESIS_BROKEN")), "GEV")
    assert row["action"] == "THESIS REVIEW"
    assert row["proposed_tranche_usd"] == 0


def test_04_common_factor_shock_blocks_joint_averaging():
    row = _row(_run(other={"physical_ai_power": 24.5}), "GEV")
    assert row["action"] == "WATCH"
    assert "physical_ai_power" in row["why_now"]


def test_05_taiwan_shock_checks_total_exposure():
    row = _row(_run("TSM", evidence=_evidence(
        "TSM", factor_exposures={"taiwan": 1.0}),
        other={"taiwan": 9.5}), "TSM")
    assert row["shadow_candidate"] is None
    assert "taiwan" in row["why_now"]


def test_06_healthcare_can_compete_for_capital():
    evidence = _evidence("ISRG", factor_exposures={"healthcare": 1.0})
    row = _row(_run("ISRG", evidence=evidence), "ISRG")
    assert row["action"] == "SMALL ADD"
    assert row["proposed_tranche_usd"] > 0


def test_07_trend_whipsaw_does_not_break_wrapper_thesis():
    evidence = _evidence(
        "RSST", factor_exposures={"managed_futures": .7},
        drawdown_pct=-10, fundamental_change="wrapper still functioning",
        revisions="NOT_APPLICABLE",
    )
    row = _row(_run("RSST", evidence=evidence), "RSST")
    assert row["action"] != "THESIS REVIEW"
    assert "revisions" not in row["data_gaps"]


def test_diversified_fund_does_not_require_company_kpis_or_nonempty_factor_map():
    evidence = _evidence(
        "VTV", factor_exposures={}, fundamental_change_verified=False,
        revisions="NOT_APPLICABLE",
    )
    row = _row(_run("VTV", evidence=evidence), "VTV")
    assert row["action"] == "SMALL ADD"
    assert "fundamental_kpis" not in row["data_gaps"]
    assert "portfolio_factor_lookthrough" not in row["data_gaps"]


def test_broad_etf_can_use_bounded_dca_when_only_forward_scenario_is_pending():
    evidence = _evidence(
        "VEA", factor_exposures={}, fundamental_change_verified=False,
        valuation_state="FAIR", revisions="NOT_APPLICABLE", drawdown_pct=-4.5,
        confidence=85, capital_readiness="WATCH",
        forward_return={"base_5y_pct": None, "bear_5y_pct": None,
                        "bull_5y_pct": None, "assumptions": [],
                        "source_as_of": None},
        assessment_data_gaps=["fund_specific_valuation_and_forward_return"],
    )
    row = _row(_run("VEA", evidence=evidence, cash=250), "VEA")
    assert row["action"] == "SMALL ADD"
    assert row["decision_method"] == "BOUNDED_BROAD_ETF_DCA"
    assert row["blocking_data_gaps"] == []
    assert 0 < row["proposed_tranche_usd"] <= 40


def test_bounded_dca_does_not_waive_low_confidence_or_material_gaps():
    evidence = _evidence(
        "VEA", factor_exposures={}, fundamental_change_verified=False,
        valuation_state="FAIR", revisions="NOT_APPLICABLE", drawdown_pct=-4.5,
        confidence=65, capital_readiness="WATCH",
        forward_return={"base_5y_pct": None, "bear_5y_pct": None,
                        "bull_5y_pct": None, "assumptions": [],
                        "source_as_of": None},
        assessment_data_gaps=["fund_specific_valuation_and_forward_return"],
    )
    row = _row(_run("VEA", evidence=evidence, cash=250), "VEA")
    assert row["action"] == "WATCH"
    assert "confidence" not in row["data_gaps"]
    assert row["blocking_data_gaps"]


def test_approved_company_deep_pullback_can_use_bounded_dca_without_5y_model():
    evidence = _evidence(
        "AVGO", valuation_state="FAIR", revisions="IMPROVING",
        drawdown_pct=-22, confidence=75, capital_readiness="WATCH",
        fundamental_change_verified=True,
        forward_return={"base_5y_pct": None, "bear_5y_pct": None,
                        "bull_5y_pct": None, "assumptions": [],
                        "source_as_of": None},
        assessment_data_gaps=[
            "Five-year scenario model with dated baseline return assumptions is missing."
        ],
    )
    row = _row(_run("AVGO", evidence=evidence, cash=250), "AVGO")
    assert row["action"] == "SMALL ADD"
    assert row["decision_method"] == "BOUNDED_COMPANY_DCA"
    assert row["blocking_data_gaps"] == []
    assert 0 < row["proposed_tranche_usd"] <= 40


def test_company_pullback_without_verified_kpis_stays_research_only():
    evidence = _evidence(
        "AVGO", valuation_state="FAIR", revisions="IMPROVING",
        drawdown_pct=-22, confidence=85, capital_readiness="WATCH",
        fundamental_change_verified=False,
        forward_return={"base_5y_pct": None, "bear_5y_pct": None,
                        "bull_5y_pct": None, "assumptions": [],
                        "source_as_of": None},
        assessment_data_gaps=["Five-year scenario model is missing."],
    )
    row = _row(_run("AVGO", evidence=evidence, cash=250), "AVGO")
    assert row["action"] == "WATCH"
    assert row["proposed_tranche_usd"] == 0
    assert "fundamental_kpis" in row["blocking_data_gaps"]


def test_company_dca_still_blocks_shallow_pullback_or_expensive_valuation():
    common = {
        "revisions": "IMPROVING", "confidence": 80,
        "capital_readiness": "WATCH", "fundamental_change_verified": False,
        "forward_return": {"base_5y_pct": None, "bear_5y_pct": None,
                           "bull_5y_pct": None, "assumptions": [],
                           "source_as_of": None},
        "assessment_data_gaps": ["Five-year forward return model unavailable."],
    }
    shallow = _row(_run(
        "ETN", evidence=_evidence("ETN", valuation_state="FAIR",
                                  drawdown_pct=-6.5, **common), cash=250,
    ), "ETN")
    expensive = _row(_run(
        "GEV", evidence=_evidence("GEV", valuation_state="EXPENSIVE",
                                  drawdown_pct=-20, **common), cash=250,
    ), "GEV")
    assert shallow["action"] == "WATCH"
    assert expensive["action"] == "WATCH"


def test_08_no_attractive_entry_preserves_cash():
    result = _run(evidence={})
    assert all(row["shadow_candidate"] is None for row in result["decisions"])
    assert result["available_usd"] == 1000


def test_09_position_above_target_does_not_auto_sell():
    result = _run(ledger={"GEV": {"quantity": 10}}, cash=1000)
    row = _row(result, "GEV")
    assert row["current_actual_pct"] > row["strategic_target_pct"]
    assert row["action"] == "HOLD"


def test_near_target_bounded_dca_does_not_propose_pennies():
    evidence = _evidence(
        "AVGO", valuation_state="FAIR", revisions="IMPROVING",
        confidence=80, capital_readiness="WATCH",
        fundamental_change_verified=True,
        forward_return={"base_5y_pct": None, "bear_5y_pct": None,
                        "bull_5y_pct": None, "assumptions": [],
                        "source_as_of": None},
        assessment_data_gaps=["Five-year scenario model is missing."],
    )
    result = _run("AVGO", evidence=evidence,
                  ledger={"AVGO": {"quantity": .0599}}, cash=94.01)
    row = _row(result, "AVGO")
    assert row["current_actual_pct"] == 5.99
    assert row["action"] == "HOLD"
    assert row["proposed_tranche_usd"] == 0
    assert "too small" in row["why_now"]
    assert "QUALIFIED REVIEW" not in core_ig_qs.render_daily_accumulation_status(
        _cfg(), result, now=NOW)


def test_core_watch_notification_names_the_missing_research_not_internal_status():
    result = {"available_usd": 250, "decisions": [{
        "ticker": "IVV", "action": "WATCH", "proposed_tranche_usd": 0,
        "current_actual_pct": 0.0, "strategic_target_pct": 6.0,
        "blocking_data_gaps": ["assessment_not_ready", "fund_holdings_not_supplied",
                               "fund_specific_valuation_and_forward_return"],
    }]}
    message = core_ig_qs.render_daily_accumulation_status(_cfg(), result, now=NOW)
    assert "current fund holdings" in message
    assert "five-year scenario not yet validated" in message
    assert "assessment_not_ready" not in message
    assert "uncommitted allowance" in message


def test_strong_verified_opportunity_can_temporarily_exceed_target_within_band():
    evidence = _evidence(
        "AVGO", thesis_status="THESIS_STRENGTHENING", revisions="IMPROVING",
        factor_exposures={"ai_compute_semiconductors": 1.0},
        fundamental_change="current verified earnings improvement",
    )
    result = _run("AVGO", evidence=evidence,
                  ledger={"AVGO": {"quantity": .63}}, cash=937)
    row = _row(result, "AVGO")
    assert row["current_actual_pct"] == 6.3
    assert row["action"] == "ADD"
    assert row["opportunistic_over_target"] is True
    assert 10 <= row["proposed_tranche_usd"] <= 60
    assert row["post_trade_pct"] <= row["operating_band_pct"][1]
    assert "temporary weight above target" in row["why_now"]
    assert result["forward_contribution_context"] == {
        "months_after_current": 3, "future_approved_usd": 750.0,
        "spendable_now_usd": 0.0,
    }


def test_deep_verified_company_pullback_can_add_above_target_without_full_model():
    evidence = _evidence(
        "AVGO", thesis_status="THESIS_STRENGTHENING",
        valuation_state="ATTRACTIVE", revisions="IMPROVING",
        factor_exposures={"ai_compute_semiconductors": 1.0},
        confidence=82, drawdown_pct=-24, high_52w=132,
        diversification_score=None, implementation_score=None,
        forward_return={"base_5y_pct": None, "bear_5y_pct": None,
                        "bull_5y_pct": None, "assumptions": [], "source_as_of": None},
        capital_readiness="WATCH",
        assessment_data_gaps=["five-year scenario model missing"],
    )
    ledger = {"AVGO": {"quantity": 2.1, "avg_price": 100}}
    row = _row(_run("AVGO", evidence=evidence, ledger=ledger, cash=3000), "AVGO")
    assert row["action"] == "SMALL ADD"
    assert row["decision_method"] == "BOUNDED_COMPANY_OPPORTUNISTIC_DCA"
    assert row["opportunistic_over_target"] is True
    assert 10 <= row["proposed_tranche_usd"] <= 40
    assert row["post_trade_pct"] <= 7.5


def test_deep_verified_company_does_not_stop_at_penny_target_gap():
    evidence = _evidence(
        "AVGO", thesis_status="THESIS_STRENGTHENING",
        valuation_state="ATTRACTIVE", revisions="IMPROVING",
        factor_exposures={"ai_compute_semiconductors": 1.0},
        confidence=82, drawdown_pct=-24, high_52w=132,
        forward_return={"base_5y_pct": None, "bear_5y_pct": None,
                        "bull_5y_pct": None, "assumptions": [], "source_as_of": None},
        capital_readiness="WATCH",
        assessment_data_gaps=["five-year scenario model missing"],
    )
    row = _row(_run("AVGO", evidence=evidence,
                    ledger={"AVGO": {"quantity": 1.8, "avg_price": 100}},
                    cash=3000), "AVGO")
    assert row["current_actual_pct"] < 6
    assert row["action"] == "SMALL ADD"
    assert row["proposed_tranche_usd"] >= 10
    assert row["post_trade_pct"] > 6
    assert row["post_trade_pct"] <= 7.5


def test_policy_timing_inference_needs_cited_business_and_risk_evidence():
    assessment = {
        "thesis_status": "THESIS_STRENGTHENING",
        "valuation_state": "ATTRACTIVE", "revisions": "IMPROVING",
        "fundamental_change_verified": True, "confidence": 80,
        "key_risk": "demand concentration", "invalidation": "growth stalls",
        "validated_evidence_ids": ["ev_issuer"],
        "data_gaps": ["five-year model pending"],
    }
    quote = {"drawdown_pct": -24}
    assert "manual add" in core_ig_qs._bounded_company_timing_rationale(
        assessment, quote)
    assert core_ig_qs._bounded_company_timing_rationale(
        {**assessment, "validated_evidence_ids": []}, quote) is None
    assert core_ig_qs._bounded_company_timing_rationale(
        assessment, {"drawdown_pct": -5}) is None


def test_opportunistic_company_dca_remains_strict_on_evidence_and_price():
    base = _evidence(
        "AVGO", thesis_status="THESIS_STRENGTHENING",
        valuation_state="ATTRACTIVE", revisions="IMPROVING",
        factor_exposures={"ai_compute_semiconductors": 1.0},
        confidence=82, drawdown_pct=-24, high_52w=132,
        forward_return={"base_5y_pct": None, "bear_5y_pct": None,
                        "bull_5y_pct": None, "assumptions": [], "source_as_of": None},
        capital_readiness="WATCH",
        assessment_data_gaps=["five-year scenario model missing"],
    )["AVGO"]
    ledger = {"AVGO": {"quantity": 2.1, "avg_price": 100}}
    for change in (
            {"confidence": 70}, {"valuation_state": "FAIR"},
            {"fundamental_change_verified": False}, {"drawdown_pct": -10},
            {"thesis_status": "THESIS_WEAKENING"}, {"high_52w": 101}):
        row = _row(_run("AVGO", evidence={"AVGO": {**base, **change}},
                        ledger=ledger, cash=3000), "AVGO")
        assert row["action"] not in core_ig_qs.ADD_ACTIONS
        assert row["proposed_tranche_usd"] == 0


def test_opportunistic_overweight_cannot_break_band_or_factor_cap():
    evidence = _evidence(
        "AVGO", thesis_status="THESIS_STRENGTHENING", revisions="IMPROVING",
        factor_exposures={"ai_compute_semiconductors": 1.0},
    )
    above_band = _row(_run(
        "AVGO", evidence=evidence, ledger={"AVGO": {"quantity": .81}},
        cash=919,
    ), "AVGO")
    factor_blocked = _row(_run(
        "AVGO", evidence=evidence, ledger={"AVGO": {"quantity": .63}},
        cash=937, other={"ai_compute_semiconductors": 19},
    ), "AVGO")
    assert above_band["proposed_tranche_usd"] == 0
    assert factor_blocked["action"] == "WATCH"
    assert factor_blocked["proposed_tranche_usd"] == 0


def test_over_target_needs_current_verified_business_improvement():
    evidence = _evidence(
        "AVGO", thesis_status="THESIS_STRENGTHENING", revisions="IMPROVING",
        factor_exposures={"ai_compute_semiconductors": 1.0},
        fundamental_change_verified=False,
    )
    row = _row(_run(
        "AVGO", evidence=evidence, ledger={"AVGO": {"quantity": .63}},
        cash=937,
    ), "AVGO")
    assert row["opportunistic_over_target"] is False
    assert row["proposed_tranche_usd"] == 0


def test_10_end_to_end_journal_readback_and_legacy_isolation():
    cfg = _cfg()
    assert sum(float(item["target"]) for item in core_ig_qs.validate(cfg).values()) == 100
    assert len(core_ig_qs.validate(cfg)) == 22
    assert cfg.strategy["core_ig_qs"]["targets"]["CIBR"]["target"] == 5
    conn = db.connect(":memory:")
    try:
        db.init_db(conn)
        conn.execute("INSERT INTO core_accumulation_queue(sector,status,updated_at) VALUES ('old','READY',?)",
                     (NOW.isoformat(),))
        conn.execute("INSERT INTO core_recommendations(created_at,ticker,sector,decision,status) "
                     "VALUES (?,?,?,?,?)", (NOW.isoformat(), "GRID", "old", "ADD", "RECOMMENDED"))
        conn.commit()
        migration = core_ig_qs.deprecate_legacy(cfg, conn)
        assert migration["legacy_queue_cancelled"] == 1
        assert migration["legacy_recommendations_expired"] == 1
        assert migration["legacy_allocation_alerts_resolved"] == 0
        assert conn.execute("SELECT status FROM core_accumulation_queue").fetchone()[0] == "CANCELLED"
        assert conn.execute("SELECT count(1) FROM core_ig_qs_ledger").fetchone()[0] == 0
        result = _run()
        assert core_ig_qs.journal(conn, result) == 22
        assert conn.execute("SELECT count(1) FROM core_ig_qs_journal WHERE qa_status='PASS'").fetchone()[0] == 22
        assert result["automatic_trades"] == 0
    finally:
        conn.close()


def test_legacy_core_candidates_cannot_escape_shared_signal_pipeline():
    cfg = _cfg()
    conn = db.connect(":memory:")
    try:
        db.init_db(conn)
        state = portfolio.build_state([], {}, cfg.target_allocations)
        report = {
            "macro_kill_switch_active": False,
            "correlation_guardrail": {"combined_weight": 0, "max_combined": 58},
            "sector_weights": [], "buy_candidates": [{"ticker": "SOXQ", "score": 100}],
            "core_pacing_candidates": [{"ticker": "SOXQ", "score": 100}],
            "relative_strength_benchmark": {}, "market_regime": {},
        }
        signals = trade_signals.generate_signals(
            cfg, conn, report, state, [], {}, spec_universe=[],
        )
        assert not [signal for signal in signals if signal.mode == "core"]
    finally:
        conn.close()


def test_legacy_core_alerts_are_archived_not_deleted_or_shown_as_active():
    cfg = _cfg()
    conn = db.connect(":memory:")
    try:
        db.init_db(conn)
        core_ig_qs.ensure_schema(conn)
        conn.execute(
            "INSERT INTO alerts (mode,ticker,sector,alert_type,message,outcome,created_at) "
            "VALUES ('core','FTNT','cybersecurity','trim_partial','legacy trim','pending',?)",
            (NOW.isoformat(),),
        )
        db.add_portfolio_alert(conn, {
            "created_at": NOW.isoformat(), "category": "THESIS_REVIEW",
            "ticker": "AMKR", "sector": "ai_semiconductors", "severity": "LOW",
            "title": "Legacy CORE thesis review", "message": "historical review",
            "action": "review", "fingerprint": "legacy-amkr-review",
        })
        db.add_portfolio_alert(conn, {
            "created_at": NOW.isoformat(), "category": "SWING_RESEARCH_WATCH",
            "ticker": None, "sector": None, "severity": "LOW",
            "title": "Separate research watch", "message": "keep separate lane",
            "action": "research_pending", "fingerprint": "separate-swing-watch",
        })

        result = core_ig_qs.archive_legacy_core_alerts(cfg, conn)
        assert result == {
            "legacy_alerts_archived": 1,
            "legacy_portfolio_alerts_archived": 1,
        }
        assert conn.execute(
            "SELECT outcome FROM alerts WHERE ticker='FTNT'"
        ).fetchone()[0] == "ignored"
        assert conn.execute(
            "SELECT status FROM portfolio_alerts WHERE ticker='AMKR'"
        ).fetchone()[0] == "RESOLVED"
        assert conn.execute(
            "SELECT status FROM portfolio_alerts WHERE category='SWING_RESEARCH_WATCH'"
        ).fetchone()[0] == "OPEN"
        saved = conn.execute(
            "SELECT count(*) FROM core_ig_qs_legacy_alert_archive"
        ).fetchone()[0]
        assert saved == 2
        original = conn.execute(
            "SELECT original_record_json FROM core_ig_qs_legacy_alert_archive "
            "WHERE source_table='alerts'"
        ).fetchone()[0]
        assert '"outcome": "pending"' in original
        assert core_ig_qs.archive_legacy_core_alerts(cfg, conn) == {
            "legacy_alerts_archived": 0,
            "legacy_portfolio_alerts_archived": 0,
        }
    finally:
        conn.close()


def test_date_only_daily_bar_is_not_confirmed_before_market_close():
    early = datetime(2026, 9, 30, 19, 0, tzinfo=timezone.utc)
    late = datetime(2026, 9, 30, 21, 0, tzinfo=timezone.utc)
    assert core_ig_qs._price_age_hours("2026-09-30", early) is None
    assert core_ig_qs._price_age_hours("2026-09-30", late) == 1


def test_daily_digest_does_not_advertise_legacy_target_gaps():
    report = {
        "date": "2026-10-01", "mode": "CORE", "active_core_strategy": "IG_QS_V1_4",
        "portfolio": {"long_term_book_value": 500, "total_pnl_core": 0,
                      "total_pnl_pct_core": 0, "cash_balance": 100,
                      "unpriced": []},
        "core_ig_qs_observation": {"observed_target_holdings_usd": 369.39,
                                   "positions": [{"ticker": "CIBR"}]},
        "budget": {"monthly_core_budget_usd": 250},
        "buy_candidates": [{"ticker": "GRID", "score": 99}],
        "speculative": {"positions": [], "sleeve": {}},
    }
    rendered = digest.render_telegram(report)
    assert "research active" in rendered
    assert "$369.39" in rendered and "Book: $500" not in rendered
    assert "Monthly contribution plan: $250.00" in rendered
    assert "Cash/gold reserve" not in rendered
    assert "GRID" not in rendered
    assert "Underweight / buy candidates" not in rendered


def test_observed_broker_values_do_not_create_shares_or_imply_sales():
    cfg = _cfg()
    conn = db.connect(":memory:")
    try:
        db.init_db(conn)
        summary = core_ig_qs.record_observed_values(
            cfg, conn, {"CIBR": 23.32, "XAR": 35.71, "GLD": 47.92},
            observed_at=NOW.isoformat(), source="test broker screenshot",
        )
        assert summary["observed_target_holdings_usd"] == 106.95
        assert summary["direct_target_holdings_usd"] == 59.03
        assert summary["existing_proxy_exposure_usd"] == 47.92
        assert summary["actual_target_weights_available"] is False
        assert "GLDM" not in summary["not_shown"]
        assert "GLDM" in summary["not_shown_exact_ticker"]
        assert conn.execute("SELECT count(*) FROM core_ig_qs_ledger").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM holdings").fetchone()[0] == 0
        try:
            core_ig_qs.record_observed_values(
                cfg, conn, {"COPX": 14.41}, observed_at=NOW.isoformat(), source="test"
            )
            assert False, "non-target must be rejected"
        except ValueError:
            pass
    finally:
        conn.close()


def test_explicit_screenshot_quantities_reconcile_including_gld_proxy():
    cfg = _cfg()
    conn = db.connect(":memory:")
    try:
        db.init_db(conn)
        source = "user screenshot; exact displayed quantity and cost"
        core_ig_qs.record_observed_values(
            cfg, conn, {"GLD": 47.92, "VEA": 39.84},
            observed_at=NOW.isoformat(), source=source,
        )
        core_ig_qs.reconcile_position(cfg, conn, "GLD", 0.12519549, 415.83, source)
        core_ig_qs.reconcile_position(cfg, conn, "VEA", 0.56747846, 70.49, source)
        summary = core_ig_qs.observed_summary(conn, core_ig_qs.validate(cfg))
        by_ticker = {item["ticker"]: item for item in summary["positions"]}
        assert by_ticker["GLD"]["quantity"] == 0.12519549
        assert by_ticker["GLD"]["average_cost_usd"] == 415.83
        assert by_ticker["GLD"]["target_sleeve"] == "GLDM"
        assert by_ticker["VEA"]["quantity"] == 0.56747846
        assert summary["actual_target_weights_available"] is False
        context = core_ig_qs.research_portfolio_context(
            conn, core_ig_qs.validate(cfg), "VEA",
            position_snapshot_complete=True,
        )
        assert context["approved_position_snapshot_complete"] is True
        assert "currently have no recorded position" in context["instruction"]
        assert context["cash_balance_known"] is False
        assert conn.execute("SELECT count(*) FROM holdings").fetchone()[0] == 0
    finally:
        conn.close()


def test_screenshot_purchase_reduces_monthly_budget_once():
    cfg = _cfg()
    conn = db.connect(":memory:")
    try:
        db.init_db(conn)
        baseline_at = "2026-10-01T14:00:00+00:00"
        core_ig_qs.reconcile_position(
            cfg, conn, "VEA", 1.0, 100.0, "initial screenshot",
            reconciled_at=baseline_at,
        )
        core_ig_qs.mark_position_snapshot_baseline(conn, observed_at=baseline_at)

        initial = core_ig_qs.monthly_budget_status(
            cfg, conn, now=datetime(2026, 10, 1, 15, 0, tzinfo=timezone.utc),
        )
        assert initial["reconciled_spent_usd"] == 0
        assert initial["remaining_usd"] == 250

        purchase_at = "2026-10-07T15:00:00+00:00"
        purchase = core_ig_qs.reconcile_position(
            cfg, conn, "VEA", 1.2, 102.0, "purchase screenshot",
            reconciled_at=purchase_at,
        )
        assert purchase["purchase_recorded"] is True
        assert purchase["quantity_delta"] == 0.2
        assert purchase["estimated_purchase_cost_usd"] == 22.4
        assert purchase["monthly_budget"]["remaining_usd"] == 227.6

        duplicate = core_ig_qs.reconcile_position(
            cfg, conn, "VEA", 1.2, 102.0, "same screenshot resent",
            reconciled_at=purchase_at,
        )
        assert duplicate["purchase_recorded"] is False
        assert duplicate["estimated_purchase_cost_usd"] == 0
        assert duplicate["monthly_budget"]["remaining_usd"] == 227.6
        assert conn.execute(
            "SELECT count(*) FROM core_ig_qs_purchase_reconciliations"
        ).fetchone()[0] == 1
    finally:
        conn.close()


def test_new_position_counts_after_baseline_but_sale_does_not_refund_budget():
    cfg = _cfg()
    conn = db.connect(":memory:")
    try:
        db.init_db(conn)
        core_ig_qs.mark_position_snapshot_baseline(
            conn, observed_at="2026-10-01T14:00:00+00:00",
        )
        purchase = core_ig_qs.reconcile_position(
            cfg, conn, "AVGO", 0.1, 350.0, "new position screenshot",
            reconciled_at="2026-10-07T15:00:00+00:00",
        )
        assert purchase["estimated_purchase_cost_usd"] == 35.0

        sale = core_ig_qs.reconcile_position(
            cfg, conn, "AVGO", 0.05, 350.0, "sale screenshot",
            reconciled_at="2026-10-08T15:00:00+00:00",
        )
        assert sale["purchase_recorded"] is False
        assert sale["monthly_budget"]["reconciled_spent_usd"] == 35.0
        assert sale["monthly_budget"]["remaining_usd"] == 215.0

        november = core_ig_qs.monthly_budget_status(
            cfg, conn, now=datetime(2026, 11, 2, 15, 0, tzinfo=timezone.utc),
        )
        assert november["reconciled_spent_usd"] == 0
        assert november["remaining_usd"] == 250
    finally:
        conn.close()


def test_gld_proxy_market_value_counts_toward_gldm_sleeve():
    weights, nav = core_ig_qs._actual_weights(
        {"GLDM": {"target": 6}},
        {"GLD": {"quantity": 0.12519549}, "GLDM": {"quantity": 0.1}},
        {"GLD": 382.80, "GLDM": 40.00}, 250.0,
    )
    assert round(nav, 2) == 301.92
    assert round(weights["GLDM"], 2) == 17.20


def test_research_watch_requires_accepted_document_price_and_stays_non_actionable():
    decision = {"strategic_target_pct": 5, "price": 100.0,
                "price_as_of": NOW.isoformat(), "data_gaps": ["valuation"]}
    research = {"evidence_ids": ["sec-1"],
                "assessment": {"thesis_status": "THESIS_WATCH", "confidence": 60,
                               "key_risk": "A material risk needs review.",
                               "invalidation": "The risk is resolved."},
                "documents": [{"url": "https://www.sec.gov/example",
                               "evidence_count": 1}]}
    observation = {"positions": [{"ticker": "CIBR", "market_value_usd": 23.32}]}
    message = core_ig_qs.render_research_watch("CIBR", decision, research, observation)
    assert "Research only" in message and "No buy/amount" in message
    assert "valuation" in message
    assert "THESIS WATCH" in message and "confidence 60/100" in message
    assert "Why watch: A material risk needs review." in message
    assert core_ig_qs.render_research_watch(
        "CIBR", decision,
        {"evidence_ids": ["sec-1"],
         "assessment": {"thesis_status": "THESIS_INTACT"}},
        observation,
    ) is None
    assert core_ig_qs.render_research_watch(
        "CIBR", {**decision, "price": None}, research, observation,
    ) is None
    assert core_ig_qs.render_research_watch(
        "CIBR", {**decision, "data_gaps": ["fresh_price"]}, research, observation,
    ) is None


def test_shadow_observation_never_reports_missing_ledger_as_zero_weight():
    cfg = _cfg()
    conn = db.connect(":memory:")
    try:
        db.init_db(conn)
        core_ig_qs.record_observed_values(
            cfg, conn, {"CIBR": 23.32}, observed_at=NOW.isoformat(),
            source="test broker screenshot",
        )

        class Provider:
            def get_quotes(self, tickers, **kwargs):
                return {}

        result = core_ig_qs.run_shadow(cfg, conn, Provider(), persist=False)
        assert result["nav_usd"] is None
        assert result["nav_basis"].startswith("UNKNOWN")
        assert all(item["current_actual_pct"] is None
                   and item["proposed_tranche_usd"] == 0
                   and "broker_cash_or_unshown_positions_unreconciled" in item["data_gaps"]
                   for item in result["decisions"])
    finally:
        conn.close()


def test_monthly_budget_stays_cash_when_equities_do_not_pass_entry_gates():
    cfg = _cfg()
    result = {
        "decisions": [
            {"ticker": "GEV", "action": "HOLD", "data_gaps": [],
             "proposed_tranche_usd": 0},
            {"ticker": "SGOV", "action": "WATCH", "price": 100.5,
             "price_as_of": NOW.isoformat(), "data_gaps": []},
        ],
        "research": {"records": {"SGOV": {"fund_holdings": {
            "as_of": "2026-09-30", "source_url": "https://www.ishares.com/holdings.csv",
        }}}},
    }
    plan = core_ig_qs.monthly_deployment_plan(cfg, result, now=NOW)
    assert plan["monthly_budget_usd"] == 250
    assert plan["allocations"] == [{
        "ticker": "CASH", "amount_usd": 250.0,
        "status": "CASH_RESERVE",
    }]
    message = core_ig_qs.render_monthly_deployment_plan(plan)
    assert "no bond or ETF purchase" in message
    assert "not proof of deposit or purchase" in message
    assert "Do not buy an asset just to spend" in message


def test_monthly_budget_only_suggests_qualified_equity_and_keeps_remainder_cash():
    cfg = _cfg()
    result = {"decisions": [{
        "ticker": "GEV", "action": "ADD", "data_gaps": [],
        "proposed_tranche_usd": 60, "opportunity_score": 80,
    }]}
    plan = core_ig_qs.monthly_deployment_plan(cfg, result, now=NOW)
    assert plan["status"] == "MANUAL_PLAN_WITH_CASH_RESERVE"
    assert plan["allocations"] == [
        {"ticker": "GEV", "amount_usd": 60.0,
         "status": "MANUAL_EQUITY_CANDIDATE"},
        {"ticker": "CASH", "amount_usd": 190.0,
         "status": "CASH_RESERVE"},
    ]


def test_monthly_plan_never_recommends_more_than_reconciled_remaining_budget():
    cfg = _cfg()
    result = {
        "monthly_budget_status": {
            "approved_usd": 250.0,
            "reconciled_spent_usd": 230.0,
            "remaining_usd": 20.0,
        },
        "decisions": [{
            "ticker": "AVGO", "action": "SMALL ADD", "data_gaps": [],
            "proposed_tranche_usd": 60, "opportunity_score": 90,
        }],
    }
    plan = core_ig_qs.monthly_deployment_plan(cfg, result, now=NOW)
    assert plan["reconciled_spent_usd"] == 230.0
    assert plan["remaining_budget_usd"] == 20.0
    assert plan["allocations"] == [{
        "ticker": "AVGO", "amount_usd": 20.0,
        "status": "MANUAL_EQUITY_CANDIDATE",
    }]


def test_monthly_plan_accepts_bounded_dca_advisory_gap_but_not_blocking_gap():
    cfg = _cfg()
    result = {"decisions": [{
        "ticker": "VEA", "action": "SMALL ADD",
        "data_gaps": ["grounded_forward_return"], "blocking_data_gaps": [],
        "proposed_tranche_usd": 40, "opportunity_score": 78,
    }]}
    plan = core_ig_qs.monthly_deployment_plan(cfg, result, now=NOW)
    assert plan["allocations"][0] == {
        "ticker": "VEA", "amount_usd": 40.0,
        "status": "MANUAL_EQUITY_CANDIDATE",
    }
