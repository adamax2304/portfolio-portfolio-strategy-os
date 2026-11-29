from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from services import db, eit_notifications, eit_reporting, eit_shadow
from services import emerging_current_state as current
from services import emerging_inflection_trading as eit
from services import quality_reporting
from services.prices import Quote

NOW = datetime(2026, 10, 9, 18, 0, tzinfo=timezone.utc)


@pytest.fixture
def conn():
    connection = db.connect(":memory:")
    db.init_db(connection)
    yield connection
    connection.close()


@pytest.fixture
def cfg():
    policy = {
        "enabled": True, "shadow_only": True, "eit_capital_enabled": False,
        "eit_capital_amount": None, "shadow_reference_capital_usd": 10000,
        "intake": {"max_source_age_days": 14, "min_business_score": 58,
                   "min_evidence_confidence": 65, "min_survivability_score": 55,
                   "min_avg_dollar_volume_usd": 250000, "max_candidates_per_run": 12},
        "setup": {"min_history_bars": 60, "minimum_gross_rr": 2.5,
                  "expiry_days": 15, "horizon_days": 84,
                  "max_quote_age_minutes_rth": 30,
                  "max_quote_age_hours_offsession": 96},
        "shadow_risk": {"risk_per_trade_pct": 0.5, "max_position_cash_pct": 20,
                        "max_cluster_heat_pct": 1.5, "max_total_heat_pct": 4,
                        "regime_version": "test",
                        "regime_multipliers": {"RISK_ON": 1, "RISK_OFF": 0.4,
                                               "UNKNOWN": 0}},
        "winner_management": {"version": "test", "trailing_lookback_days": 20,
                              "policy_b_partial_fraction": 0.25,
                              "policy_b_partial_at_r": 2},
    }
    return SimpleNamespace(emerging_inflection_trading_cfg=policy,
                           strategy={"emerging_inflection_trading": policy},
                           alpha_vantage_key="", cache_ttl_hours=12)


def seed_ebd(conn, ticker="TEST", *, as_of=None, score=80, quality=75,
             survivability=70, decision="WATCH", confirmed=True,
             validated=False):
    stamp = (as_of or NOW - timedelta(days=1)).isoformat()
    pack = {
        "version": "2.2", "universe": {"avg_dollar_volume": 1_000_000},
        "classification": {"sector": "Industrials"},
        "deterministic": {"hard_blockers": [],
                          "deep_research_dossier": {
                              "business_model": "OPERATING_COMPANY",
                              "growth": {"organic_vs_acquired": {"status": "AVAILABLE" if validated else "UNVERIFIED"}},
                              "cash_flow": {"status": "AVAILABLE" if validated else "UNVERIFIED"},
                              "capital_structure": {"full_review_complete": validated},
                              "current_expectations": {"status": "AVAILABLE" if validated else "INSUFFICIENT_DATA"},
                              "required_output_contract": {
                                  "status": "COMPLETE" if validated else "INCOMPLETE",
                                  "missing": [] if validated else ["organic_acquisition_bridge"],
                                  "not_applicable": [],
                              }}},
    }
    db.upsert_emerging_candidate(conn, {
        "candidate_id": "emd_" + ticker, "ticker": ticker,
        "issuer_id": "issuer_" + ticker, "current_state": "WATCHLIST",
        "decision": decision, "business_discovery_score": score,
        "survivability_score": survivability, "evidence_quality_score": quality,
        "thesis_fingerprint": "thesis_" + ticker,
        "evidence_ids": ["source1"], "candidate_pack": pack,
        "discovery_review": {"business_change": "YES" if confirmed else "NO"},
        "analyst_review": {
            "thesis": "Growing product adoption", "fallback": False,
            "catalyst_calendar": [{"date": "2026-11-20", "event": "Results"}] if validated else [],
            "falsification_conditions": ["organic growth reverses"] if validated else [],
            "operating_scenarios": ([{"name": name} for name in ("BULL", "BASE", "BEAR")]
                                     if validated else []),
        },
        "updated_at": stamp, "created_at": stamp,
    })


def seed_run(conn, ticker="TEST", *, as_of=None, stage="full",
             decision="DROP", reason="market-cap band"):
    stamp = (as_of or NOW).isoformat()
    db.save_emerging_discovery_run(conn, {
        "stage": stage, "as_of": stamp, "status": "ok",
        "fingerprint": f"{ticker}:{stage}:{stamp}",
        "stats": {"candidate_decisions": [{"ticker": ticker, "decision": decision,
                                           "reason": reason,
                                           "semantic_status": "INELIGIBLE"}]},
    })


def test_later_full_drop_supersedes_stale_high_score(conn, cfg):
    seed_ebd(conn, "FUTU", score=100)
    seed_run(conn, "FUTU", as_of=NOW - timedelta(hours=1))
    state = current.get_current_ebd_candidate_state(conn, "FUTU", now=NOW)
    assert state["state"] == "SUPERSEDED_DROP"
    assert not eit.intake_policy(cfg, state)[0]


def test_later_triage_watch_does_not_clear_full_drop(conn):
    seed_ebd(conn)
    seed_run(conn, as_of=NOW - timedelta(hours=2))
    seed_run(conn, as_of=NOW - timedelta(hours=1), stage="triage", decision="WATCH", reason=None)
    assert current.get_current_ebd_candidate_state(conn, "TEST", now=NOW)["state"] == "SUPERSEDED_DROP"


def test_fresh_screen_does_not_refresh_stale_research(conn, cfg):
    seed_ebd(conn, as_of=NOW - timedelta(days=20))
    seed_run(conn, as_of=NOW - timedelta(hours=1), decision="WATCH", reason=None)
    state = current.get_current_ebd_candidate_state(conn, "TEST", now=NOW)
    assert state["state"] == "STALE"
    assert not state["candidate_fresh"]
    assert state["screen_fresh"]
    assert not eit.intake_policy(cfg, state)[0]


def test_resolver_never_uses_future_mutable_candidate(conn):
    seed_ebd(conn, as_of=NOW + timedelta(days=1))
    state = current.get_current_ebd_candidate_state(conn, "TEST", now=NOW)
    assert state["candidate"] is None
    assert state["state"] == "NOT_FOUND"


def test_missing_evidence_and_unconfirmed_change_not_validated(conn, cfg):
    seed_ebd(conn, confirmed=False)
    state = current.get_current_ebd_candidate_state(conn, "TEST", now=NOW)
    assert eit.validate_inflection(state)["status"] == "PENDING"
    assert eit.intake_policy(cfg, state)[0]
    seed_ebd(conn, quality=25)
    state = current.get_current_ebd_candidate_state(conn, "TEST", now=NOW)
    assert not eit.intake_policy(cfg, state)[0]


def test_grounded_no_business_change_is_rejected_without_a_trade(conn, cfg, monkeypatch):
    seed_ebd(conn, "NOCHANGE", confirmed=False)
    row = conn.execute("SELECT discovery_review_json FROM emerging_candidates WHERE ticker='NOCHANGE'").fetchone()
    review = json.loads(row[0])
    review["grounding"] = {"status": "PASS"}
    conn.execute("UPDATE emerging_candidates SET discovery_review_json=? WHERE ticker='NOCHANGE'",
                 (json.dumps(review),))
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k: {
        "state": "DATA_BLOCKED", "multiplier": 0, "version": "test"})
    result = eit.run_intake(cfg, conn, tickers=["NOCHANGE"], now=NOW)
    assert result["candidates"][0]["research_decision"] == "REJECTED"
    assert result["candidates"][0]["status"] == "INVALIDATED"
    assert conn.execute("SELECT COUNT(*) FROM eit_setups").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == 0
    assert eit_reporting.candidate_card(conn, "NOCHANGE", now=NOW)[
        "research_blocker_type"] == "BUSINESS_CHANGE_NOT_CONFIRMED"


def test_later_ineligible_research_invalidates_old_pending_candidate(conn, cfg, monkeypatch):
    seed_ebd(conn, "STALE", score=80)
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k: {
        "state": "DATA_BLOCKED", "multiplier": 0, "version": "test"})
    first = eit.run_intake(cfg, conn, tickers=["STALE"], now=NOW)
    assert first["candidates"][0]["status"] == "VALIDATION_PENDING"
    conn.execute("UPDATE emerging_candidates SET business_discovery_score=40 WHERE ticker='STALE'")
    second = eit.run_intake(cfg, conn, tickers=["STALE"], now=NOW)
    assert second["candidates"][0]["status"] == "INVALIDATED"
    assert conn.execute("SELECT status FROM eit_candidates WHERE ticker='STALE'").fetchone()[0] == "INVALIDATED"
    assert eit.run_intake(cfg, conn, tickers=["STALE"], now=NOW)["candidates"][0][
        "status"] == "INVALIDATED"
    assert conn.execute("SELECT source_as_of FROM eit_candidates WHERE ticker='STALE'").fetchone()[0] == (
        NOW - timedelta(days=1)).isoformat()
    conn.execute("UPDATE emerging_candidates SET business_discovery_score=80, updated_at=? WHERE ticker='STALE'",
                 ((NOW + timedelta(hours=1)).isoformat(),))
    later = eit.run_intake(cfg, conn, tickers=["STALE"], now=NOW + timedelta(hours=2))
    assert later["candidates"][0]["status"] == "VALIDATION_PENDING"
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == 0


def test_incomplete_ebd_contract_is_advisory_when_eit_essentials_complete(conn):
    seed_ebd(conn, "WATCH", validated=True)
    state = current.get_current_ebd_candidate_state(conn, "WATCH", now=NOW)
    dossier = state["candidate"]["candidate_pack"]["deterministic"]["deep_research_dossier"]
    dossier["required_output_contract"] = {
        "status": "INCOMPLETE", "missing": ["customer_platform_concentration", "backlog_quality"],
        "not_applicable": []}
    result = eit.validate_inflection(state)
    assert result["status"] == "VALIDATED"
    assert result["research_decision"] == "VALIDATED_WATCH"
    assert result["ebd_dossier_gaps"] == ["customer_platform_concentration", "backlog_quality"]


def test_weekend_data_block_allows_validated_research_watch(conn, cfg, monkeypatch):
    seed_ebd(conn, "WEEKEND", validated=True)
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k: {
        "state": "DATA_BLOCKED", "data_quality": "DATA_STALE",
        "multiplier": 0, "version": "test"})
    result = eit.run_intake(cfg, conn, tickers=["WEEKEND"], now=NOW)
    assert result["candidates"][0]["status"] == "VALIDATED_WATCH"
    assert result["candidates"][0]["setup_reason"] == "DATA_BLOCKED"
    assert conn.execute("SELECT COUNT(*) FROM eit_setups").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_industry_essentials_still_block_research_watch(conn):
    seed_ebd(conn, "SECURITY", validated=True)
    state = current.get_current_ebd_candidate_state(conn, "SECURITY", now=NOW)
    pack = state["candidate"]["candidate_pack"]
    pack["playbook"] = {"name": "SAAS_SECURITY"}
    assert "recurring_revenue_mix unverified" in eit.validate_inflection(state)["missing"]
    pack["deterministic"]["deep_research_dossier"]["revenue_mix"] = {"status": "AVAILABLE"}
    assert eit.validate_inflection(state)["status"] == "VALIDATED"


def test_intake_capacity_defer_is_not_an_investment_rejection(conn, cfg):
    seed_ebd(conn, "FIRST", confirmed=False)
    seed_ebd(conn, "SECOND", confirmed=False)
    cfg.emerging_inflection_trading_cfg["intake"]["max_candidates_per_run"] = 1
    result = eit.run_intake(cfg, conn, tickers=["FIRST", "SECOND"], now=NOW)
    assert [item["ticker"] for item in result["candidates"]] == ["FIRST"]
    assert result["capacity_deferred"] == [
        {"ticker": "SECOND", "reason": "CAPACITY_EIT_INTAKE_LIMIT"}]
    assert conn.execute("SELECT COUNT(*) FROM eit_rejections WHERE ticker='SECOND'").fetchone()[0] == 0


def test_validation_uses_actual_dossier_fields_and_financial_playbook(conn):
    seed_ebd(conn, validated=True)
    state = current.get_current_ebd_candidate_state(conn, "TEST", now=NOW)
    assert eit.validate_inflection(state)["status"] == "VALIDATED"
    dossier = state["candidate"]["candidate_pack"]["deterministic"]["deep_research_dossier"]
    dossier["business_model"] = "FINANCIAL_INSTITUTION"
    dossier["financial_institution_profile"] = {"essential_complete": True}
    dossier["cash_flow"] = {"status": "NOT_APPLICABLE"}
    dossier["growth"]["organic_vs_acquired"] = {"status": "UNVERIFIED"}
    dossier["required_output_contract"]["not_applicable"] = [
        "organic_acquisition_bridge", "cash_flow_periods"]
    assert eit.validate_inflection(state)["status"] == "VALIDATED"
    dossier["financial_institution_profile"]["essential_complete"] = False
    assert eit.validate_inflection(state)["status"] == "PENDING"


def test_post_period_capital_event_blocks_balance_sheet_validation(conn):
    seed_ebd(conn, validated=True)
    state = current.get_current_ebd_candidate_state(conn, "TEST", now=NOW)
    assert eit.validate_inflection(state)["status"] == "VALIDATED"
    pack = state["candidate"]["candidate_pack"]
    pack["deterministic"]["deep_research_dossier"]["financing_snapshot"] = {
        "financial_period": "2026-06-30"}
    pack.setdefault("evidence_registry", []).append({
        "metric": "post_period_capital_event", "field_state": "AVAILABLE",
        "period": "2026-08-15",
        "value": {"event_type": "CONVERTIBLE_NOTES_ISSUED",
                  "reported_amount_usd": 375_000_000},
        "metadata": {"reconciliation_status": "VERIFIED",
                     "balance_sheet_period": "2026-06-30"},
    })
    result = eit.validate_inflection(state)
    assert result["status"] == "PENDING"
    assert "post-period capital event without updated balance sheet" in result["missing"]


def test_economic_clusters_do_not_follow_marketing_keywords():
    def item(sector, industry, playbook, description):
        return {"candidate_pack": {
            "classification": {"sector": sector, "industry": industry},
            "playbook": {"name": playbook},
            "quote": {"business_description": description},
        }}

    defense = [
        item("ai_productivity_tier_c", "Professional Information & Analytics",
             "GENERAL_OPERATING_COMPANY", "Manufactures strategic missile defense and space and launch systems"),
        item("defense_aerospace", "Space Systems & Launch Services", "SPACE",
             "Provides launch vehicles"),
        item("defense_aerospace", "Defense & Aerospace", "GENERAL_OPERATING_COMPANY",
             "Develops national security space systems"),
    ]
    assert all("Defense / Space" in eit.classify_clusters(candidate) for candidate in defense)
    cyber = item("cybersecurity", "Cybersecurity", "SAAS_SECURITY",
                 "AI-powered endpoint security")
    assert eit.classify_clusters(cyber) == ["Cybersecurity"]
    life_sciences = item("healthcare_medtech_pharma", "Healthcare",
                         "GENERAL_OPERATING_COMPANY", "Microfluidic chips for genomics")
    assert "Semiconductors" not in eit.classify_clusters(life_sciences)
    semiconductors = item("energy_nuclear_grid_datacenters", "Power & Grid Infrastructure",
                          "SEMICONDUCTOR", "Makes semiconductor power devices")
    assert eit.classify_clusters(semiconductors) == ["Semiconductors"]


def test_defense_backlog_quality_gate_does_not_follow_keyword_only_cluster():
    materion = {"candidate_pack": {
        "classification": {"sector": "defense_aerospace", "industry": "Defense & Aerospace",
                            "confidence": "MEDIUM",
                            "method": "structured_metadata_semantic_taxonomy",
                            "matched_terms": ["aerospace and defense"]},
        "playbook": {"name": "GENERAL_OPERATING_COMPANY"},
        "quote": {"business_description": "materials for defense applications"},
        "evidence_registry": [{"metric": "backlog_growth", "field_state": "NOT_DISCLOSED",
                               "source_tier": "TIER_1"}],
    }}
    bwxt = {"candidate_pack": {
        "classification": {"sector": "energy_nuclear_grid_datacenters",
                            "confidence": "HIGH"},
        "playbook": {"name": "GENERAL_OPERATING_COMPANY"},
        "evidence_registry": [{"metric": "backlog_unfunded", "field_state": "AVAILABLE",
                               "source_tier": "TIER_1",
                               "metadata": {"contract_scope": "U.S. GOVERNMENT"}}],
    }}
    assert "Defense / Space" in eit.classify_clusters(materion)
    assert not eit._requires_defense_backlog_quality(materion)
    assert eit._requires_defense_backlog_quality(bwxt)

    strong_defense = {"candidate_pack": {
        "classification": {"sector": "defense_aerospace", "confidence": "HIGH"},
        "playbook": {"name": "GENERAL_OPERATING_COMPANY"},
    }}
    assert eit._requires_defense_backlog_quality(strong_defense)


def test_candidate_intake_is_idempotent_and_does_not_touch_core(conn, cfg, monkeypatch):
    seed_ebd(conn)
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k: {"state": "RISK_ON",
                        "multiplier": 1, "version": "test"})
    before = conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0]
    first = eit.run_intake(cfg, conn, tickers=["TEST"], now=NOW)
    second = eit.run_intake(cfg, conn, tickers=["TEST"], now=NOW)
    assert first["candidates"][0]["status"] == "VALIDATION_PENDING"
    assert first["policy_fingerprint"] == second["policy_fingerprint"]
    assert first["policy_snapshot"]["shadow_only"] is True
    assert second["candidates"][0]["status"] == "VALIDATION_PENDING"
    assert conn.execute("SELECT COUNT(*) FROM eit_candidates").fetchone()[0] == 1
    candidate_snapshot = conn.execute(
        "SELECT decision_snapshot_id FROM eit_candidates WHERE ticker='TEST'"
    ).fetchone()[0]
    assert candidate_snapshot is not None
    assert conn.execute(
        "SELECT 1 FROM eit_decision_snapshots WHERE id=?", (candidate_snapshot,)
    ).fetchone()
    assert eit_reporting.candidate_card(conn, "TEST", now=NOW)[
        "decision_snapshot_id"] == candidate_snapshot
    pending = eit_reporting.candidate_card(conn, "TEST", now=NOW)["pending_reasons"]
    assert pending["research_decision"] == "RESEARCH_INCOMPLETE"
    assert pending["next_review_condition"] == (
        "DATED_GUIDANCE_VALUATION_OR_CONSENSUS_UPDATE"
    )
    assert conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == before
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_validation_distinguishes_negative_thesis_from_research_capacity(conn):
    seed_ebd(conn, confirmed=False)
    state = current.get_current_ebd_candidate_state(conn, "TEST", now=NOW)
    state["candidate"]["discovery_review"]["grounding"] = {"status": "PASS"}
    negative = eit.validate_inflection(state)
    assert negative["research_decision"] == "REJECTED"
    assert negative["blocker_type"] == "BUSINESS_CHANGE_NOT_CONFIRMED"
    assert negative["next_review_condition"] == (
        "NEW_QUARTERLY_PRIMARY_EVIDENCE_OF_BUSINESS_CHANGE")

    state["candidate"]["discovery_review"]["business_change"] = "UNCLEAR"
    state["candidate"]["analyst_review"]["semantic_status"] = "AGENT_PROVIDER_DEGRADED"
    blocked = eit.validate_inflection(state)
    assert blocked["research_decision"] == "RESEARCH_INCOMPLETE"
    assert blocked["blocker_type"] == "RESEARCH_CAPACITY_BLOCKED"
    assert blocked["next_review_conditions"]


def test_card_suppresses_stale_financial_prose_after_capital_event(conn, cfg, monkeypatch):
    seed_ebd(conn, ticker="DEAL")
    conn.execute(
        "UPDATE emerging_candidates SET discovery_review_json=?, analyst_review_json=? "
        "WHERE ticker='DEAL'",
        (json.dumps({"reasoning_summary": "Old net cash position $390m"}),
         json.dumps({"thesis": "Old debt is negligible"})),
    )
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k: {
        "state": "DATA_BLOCKED", "multiplier": 0, "version": "test",
    })
    eit.run_intake(cfg, conn, tickers=["DEAL"], now=NOW)
    conn.execute(
        "UPDATE eit_candidates SET validation_json=? WHERE ticker='DEAL'",
        (json.dumps({
            "missing": ["post-period capital event without updated balance sheet"],
            "market_may_miss": "Old net cash can fund the deal",
        }),),
    )
    card = eit_reporting.candidate_card(conn, "DEAL", now=NOW)
    assert card["business"]["financial_narrative_status"] == (
        "BLOCKED_POST_PERIOD_CAPITAL_EVENT")
    assert "390" not in json.dumps(card["business"])
    assert card["business"]["why_persist"] is None
    assert card["real_position"] is None

    pack = json.loads(conn.execute(
        "SELECT candidate_pack_json FROM emerging_candidates WHERE ticker='DEAL'"
    ).fetchone()[0])
    pack["deterministic"]["deep_research_dossier"]["financing_snapshot"] = {
        "financial_period": "2026-06-30",
    }
    pack["evidence_registry"] = [{
        "metric": "post_period_capital_event", "field_state": "AVAILABLE",
        "period": "2026-08-18", "metadata": {"reconciliation_status": "VERIFIED"},
    }]
    conn.execute("UPDATE emerging_candidates SET candidate_pack_json=? WHERE ticker='DEAL'",
                 (json.dumps(pack),))
    conn.execute("UPDATE eit_candidates SET validation_json=? WHERE ticker='DEAL'",
                 (json.dumps({"missing": []}),))
    assert eit_reporting.candidate_card(conn, "DEAL", now=NOW)["business"][
        "financial_narrative_status"] == "BLOCKED_POST_PERIOD_CAPITAL_EVENT"


def test_card_does_not_publish_unverified_balance_sheet_thesis(conn, cfg, monkeypatch):
    seed_ebd(conn, ticker="PARTIAL")
    conn.execute(
        "UPDATE emerging_candidates SET analyst_review_json=? WHERE ticker='PARTIAL'",
        (json.dumps({"thesis": "Verified net cash supports the inflection"}),),
    )
    conn.execute(
        "UPDATE emerging_candidates SET discovery_review_json=? WHERE ticker='PARTIAL'",
        (json.dumps({"reasoning_summary": "Solid regulatory capital supports growth"}),),
    )
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k: {
        "state": "DATA_BLOCKED", "multiplier": 0, "version": "test",
    })
    eit.run_intake(cfg, conn, tickers=["PARTIAL"], now=NOW)
    conn.execute(
        "UPDATE eit_candidates SET validation_json=? WHERE ticker='PARTIAL'",
        (json.dumps({"missing": ["balance_sheet unverified"],
                     "market_may_miss": "Its net cash is overlooked"}),),
    )
    card = eit_reporting.candidate_card(conn, "PARTIAL", now=NOW)
    assert card["business"]["financial_narrative_status"] == "UNVERIFIED_BALANCE_SHEET"
    assert card["business"]["what_changed"] is None
    assert card["business"]["why_persist"] is None
    assert card["business"]["market_may_miss"] is None
    assert card["eit_state"] == "VALIDATION_PENDING"
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_pending_card_does_not_claim_positive_expectations_gap(conn, cfg, monkeypatch):
    seed_ebd(conn, ticker="PENDING")
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k: {
        "state": "DATA_BLOCKED", "multiplier": 0, "version": "test",
    })
    eit.run_intake(cfg, conn, tickers=["PENDING"], now=NOW)
    conn.execute(
        "UPDATE eit_candidates SET validation_json=? WHERE ticker='PENDING'",
        (json.dumps({"missing": ["expectations unverified"],
                     "market_may_miss": "The market missed a durable inflection"}),),
    )
    card = eit_reporting.candidate_card(conn, "PENDING", now=NOW)
    assert card["eit_state"] == "VALIDATION_PENDING"
    assert card["business"]["market_may_miss"] is None
    assert card["business"]["financial_narrative_status"] == "AS_RECORDED"
    assert card["real_position"] is None


def test_stop_and_rr_use_structural_supply(cfg):
    dates = pd.bdate_range(end="2026-10-08", periods=100, tz="UTC")
    closes = [80 + i * 0.15 for i in range(100)]
    highs = [value + 4 for value in closes]
    highs[20] = 125
    highs[30] = 110
    bars = pd.DataFrame({"open": closes, "high": highs,
                         "low": [x - 3 for x in closes], "close": closes,
                         "volume": [100000] * 100}, index=dates)
    quote = Quote(ticker="TEST", ok=True, price=96, source="test_feed",
                  price_adjustment="current_split_basis",
                  market_as_of=(NOW - timedelta(minutes=2)).isoformat(), atr=4)
    event = {"calendar_fresh": True, "hard_block": False, "next_earnings": None}
    setup, reason = eit.construct_setup(cfg, ticker="TEST", quote=quote,
                                         bars=bars, event=event, now=NOW)
    assert setup is not None, reason
    assert setup["family"] == "PULLBACK_IN_UPTREND"
    assert setup["stop_price"] < setup["entry_low"] <= setup["entry_high"]
    assert setup["tp2"] > setup["tp1"]
    assert setup["gross_rr"] == pytest.approx(
        (setup["tp2"] - setup["entry_high"]) /
        (setup["entry_high"] - setup["stop_price"]), abs=0.001,
    )


def test_base_breakout_uses_observed_supply_and_rejects_manufactured_rr(cfg):
    dates = pd.bdate_range(end="2026-10-08", periods=100, tz="UTC")
    closes = [100.0] * 100
    highs = [103.0] * 100
    highs[10], highs[20], highs[30] = 160.0, 135.0, 125.0
    bars = pd.DataFrame({
        "open": closes, "high": highs, "low": [96.0] * 100,
        "close": closes, "volume": [100000] * 100,
    }, index=dates)
    quote = Quote(ticker="TEST", ok=True, price=105, source="test_feed",
                  price_adjustment="current_split_basis",
                  market_as_of=(NOW - timedelta(minutes=2)).isoformat(), atr=3)
    event = {"calendar_fresh": True, "hard_block": False, "next_earnings": None}
    setup, reason = eit.construct_setup(
        cfg, ticker="TEST", quote=quote, bars=bars, event=event, now=NOW,
    )
    assert setup is not None, reason
    assert setup["family"] == "BASE_BREAKOUT"
    assert setup["stop_price"] < min(bars["low"].tail(15))
    assert setup["tp1"] in highs and setup["tp2"] in highs
    assert setup["closed_bar_as_of"] == dates[-1].isoformat()

    cfg.emerging_inflection_trading_cfg["setup"]["minimum_gross_rr"] = 100
    rejected, reason = eit.construct_setup(
        cfg, ticker="TEST", quote=quote, bars=bars, event=event, now=NOW,
    )
    assert rejected is None and reason == "STRUCTURAL_REWARD_RISK_BELOW_FLOOR"


def test_watch_requires_fresh_quote_and_event(cfg):
    stale = Quote(ticker="TEST", ok=True, price=100,
                  market_as_of=(NOW - timedelta(days=20)).isoformat())
    assert not eit._fresh_quote(stale, NOW, cfg.emerging_inflection_trading_cfg["setup"])
    assert eit.construct_setup(cfg, ticker="TEST", quote=stale, bars=None,
                               event={}, now=NOW)[1] == "QUOTE_UNVERIFIED"
    unknown_adjustment = Quote(
        ticker="TEST", ok=True, price=100, source="fallback",
        price_adjustment="unknown",
        market_as_of=(NOW - timedelta(minutes=2)).isoformat(),
    )
    assert not eit._fresh_quote(
        unknown_adjustment, NOW, cfg.emerging_inflection_trading_cfg["setup"])


def test_risk_sizing_cluster_heat_and_regime(conn, cfg):
    on = {"state": "RISK_ON", "multiplier": 1, "version": "test"}
    off = {"state": "RISK_OFF", "multiplier": 0.4, "version": "test"}
    first = eit.risk_plan(cfg, conn, entry=50, stop=45,
                          clusters=["Defense / Space"], regime=on)
    reduced = eit.risk_plan(cfg, conn, entry=50, stop=45,
                            clusters=["Defense / Space"], regime=off)
    assert first["shadow_quantity"] == 10
    assert reduced["shadow_quantity"] == 4
    assert first["real_capital_reserved"] == 0
    assert eit.risk_plan(cfg, conn, entry=50, stop=45,
                         clusters=["Defense / Space"],
                         regime={"multiplier": 0})["shadow_quantity"] == 0
    with pytest.raises(ValueError):
        eit.risk_plan(cfg, conn, entry=50, stop=50,
                      clusters=["Defense / Space"], regime=on)
    wide = eit.risk_plan(cfg, conn, entry=100, stop=1,
                         clusters=["Defense / Space"], regime=on)
    assert wide["shadow_risk_usd"] <= 50
    cfg.emerging_inflection_trading_cfg["shadow_reference_capital_usd"] = 0
    empty = eit.risk_plan(cfg, conn, entry=50, stop=45,
                          clusters=["Defense / Space"], regime=on)
    assert empty["shadow_quantity"] == 0


def test_no_actual_fill_when_shadow_locked(conn, cfg):
    with pytest.raises(PermissionError):
        eit.confirm_fill(cfg, conn, setup_id=1, price=50, quantity=10,
                         executed_at=NOW.isoformat(), user_statement="I bought 10 shares")
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_rejected_candidate_forward_outcome_is_point_in_time_and_idempotent(conn, cfg):
    seed_ebd(conn, decision="DROP")
    source = current.get_current_ebd_candidate_state(conn, "TEST", now=NOW)
    source["candidate"]["candidate_pack"]["quote"] = {
        "ok": True, "price": 50, "source": "test_feed",
        "price_adjustment": "current_split_basis",
        "market_as_of": (NOW - timedelta(minutes=1)).isoformat(),
    }
    eit._record_rejection(cfg, conn, source, ["EBD_DROP"], NOW)
    eit._record_rejection(cfg, conn, source, ["EBD_DROP"], NOW + timedelta(minutes=1))
    assert conn.execute("SELECT COUNT(*) FROM eit_rejections").fetchone()[0] == 1
    due = NOW + timedelta(days=85)
    report = eit.weekly_review(
        conn, cfg=cfg, provider=Provider(65, due - timedelta(minutes=1)), now=due)
    rejected = report["rejected_candidate_outperformance"]
    assert rejected["evaluated"] == 1
    assert rejected["strong_outperformance_30pct"] == 1
    assert conn.execute("SELECT price_change_pct FROM eit_rejections").fetchone()[0] == 30
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_preentry_cancel_not_stop(conn):
    with pytest.raises(ValueError):
        eit._record_state(conn, "TEST", "ARMED", "CLOSED", "stop", now=NOW)
    eit._record_state(conn, "TEST", "ARMED", "CANCELLED", "price invalidation", now=NOW)
    assert conn.execute("SELECT new_state FROM eit_state_history").fetchone()[0] == "CANCELLED"


def seed_setup(conn, cfg):
    seed_ebd(conn, validated=True)
    source = current.get_current_ebd_candidate_state(conn, "TEST", now=NOW)
    validation = eit.validate_inflection(source)
    assert validation["status"] == "VALIDATED"
    candidate_id, state = eit._save_candidate(conn, source, validation, run_id=None, now=NOW)
    assert state == "VALIDATED_WATCH"
    setup = {"family": "PULLBACK_IN_UPTREND", "horizon_days": 84,
             "reference_market_as_of": (NOW - timedelta(minutes=1)).isoformat(),
             "reference_price": 49, "entry_low": 49, "entry_high": 50,
             "trigger_price": 50, "no_chase_price": 52,
             "invalidation_price": 45, "stop_price": 45,
             "tp1": 60, "tp2": 80, "gross_rr": 6, "net_rr": None,
             "expiry_at": (NOW + timedelta(days=15)).isoformat(),
             "earnings_date": None}
    regime = {"state": "RISK_ON", "multiplier": 1, "version": "test"}
    risk = eit.risk_plan(cfg, conn, entry=50, stop=45,
                         clusters=["Industrials"], regime=regime)
    source["screening"] = {}
    setup_id = eit._save_setup(cfg, conn, source, candidate_id, setup,
                                {"calendar_fresh": True}, regime, risk, now=NOW)
    conn.commit()
    return setup_id, source, candidate_id, setup, regime, risk


def allow_test_execution(conn, setup_id):
    conn.execute("UPDATE eit_setups SET execution_json=? WHERE id=?", (
        json.dumps({"status": "VERIFIED", "type": "UNDERLYING_EQUITY",
                    "underlying": "TEST", "venue": "TEST_BROKER",
                    "trading_hours": "XNYS", "liquidity_verified_at": NOW.isoformat(),
                    "corporate_actions_verified_at": NOW.isoformat()}), setup_id))


class Provider:
    def __init__(self, price, market_as_of):
        self.price = price
        self.market_as_of = market_as_of

    def get_quote(self, ticker, **kwargs):
        return Quote(ticker=ticker, ok=True, price=self.price,
                     market_as_of=self.market_as_of.isoformat(),
                     source="test_feed", price_adjustment="current_split_basis")

    def get_ohlc_history(self, ticker, **kwargs):
        return None


def test_duplicate_setup_and_cluster_heat(conn, cfg):
    setup_id, source, candidate_id, setup, regime, risk = seed_setup(conn, cfg)
    assert eit._save_setup(cfg, conn, source, candidate_id, setup,
                           {"calendar_fresh": True}, regime, risk, now=NOW) == setup_id
    assert conn.execute("SELECT COUNT(*) FROM eit_setups").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM eit_policy_trials").fetchone()[0] == 2
    conn.execute("""INSERT INTO eit_shadow_positions
       (setup_id,status,signal_at,expected_entry,fill_rule_version,slippage_bps,
        filled_at,simulated_fill,quantity,initial_risk_usd,cash_used_usd)
       VALUES (?,'OPEN',?,50,'test',0,?,50,28,140,1400)""",
       (setup_id, NOW.isoformat(), NOW.isoformat()))
    next_risk = eit.risk_plan(cfg, conn, entry=50, stop=45,
                              clusters=["Industrials"], regime=regime)
    assert next_risk["shadow_risk_pct"] <= 0.1 + 1e-5
    conn.execute("UPDATE eit_setups SET status='EXIT_PENDING' WHERE id=?", (setup_id,))
    pending_exit_risk = eit.risk_plan(cfg, conn, entry=50, stop=45,
                                      clusters=["Industrials"], regime=regime)
    assert pending_exit_risk["shadow_risk_pct"] <= 0.1 + 1e-5


def test_trigger_ready_without_fill(conn, cfg, monkeypatch):
    setup_id, *_ = seed_setup(conn, cfg)
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k:
                        {"state": "RISK_ON", "multiplier": 1, "version": "test"})
    monkeypatch.setattr(eit, "event_context", lambda *a, **k:
                        {"calendar_fresh": True, "hard_block": False,
                         "days_until_earnings": None})
    before = eit.run_watch_review(
        cfg, conn, provider=Provider(50, NOW - timedelta(minutes=1)),
        now=NOW + timedelta(minutes=2), armed_only=True,
    )
    assert before["setups"][0]["status"] == "ARMED"
    result = eit.run_watch_review(
        cfg, conn, provider=Provider(50, NOW + timedelta(minutes=3)),
        now=NOW + timedelta(minutes=4), armed_only=True,
    )
    assert result["setups"][0]["status"] == "ARMED"
    assert result["setups"][0]["review_flag"] == "EXECUTION_MAPPING_UNVERIFIED"
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM eit_policy_trials WHERE status='OPEN'").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM eit_shadow_positions").fetchone()[0] == 0
    allow_test_execution(conn, setup_id)
    signaled = eit.run_watch_review(
        cfg, conn, provider=Provider(50, NOW + timedelta(minutes=5)),
        now=NOW + timedelta(minutes=6), armed_only=True,
    )
    assert signaled["setups"][0]["status"] == "ENTRY_READY"
    assert conn.execute("SELECT status FROM eit_shadow_positions").fetchone()[0] == "PENDING_FILL"
    filled = eit.run_watch_review(
        cfg, conn, provider=Provider(50.5, NOW + timedelta(minutes=7)),
        now=NOW + timedelta(minutes=8), armed_only=True,
    )
    assert filled["setups"][0]["shadow_fill"] == "SHADOW_FILLED"
    shadow = conn.execute("SELECT simulated_fill,status FROM eit_shadow_positions").fetchone()
    assert shadow["simulated_fill"] == pytest.approx(50.5505)
    assert shadow["status"] == "OPEN"
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0
    assert eit_shadow.fill_on_next_observation(
        conn, conn.execute("SELECT * FROM eit_setups WHERE id=?", (setup_id,)).fetchone(),
        Provider(50.5, NOW + timedelta(minutes=7)).get_quote("TEST"),
        NOW + timedelta(minutes=7), capital=10000, cash_available=10000,
    ) == "NO_PENDING_SHADOW_FILL"
    assert conn.execute("SELECT COUNT(*) FROM eit_shadow_positions").fetchone()[0] == 1


def test_intraday_stop_closes_shadow_without_real_execution(conn, cfg, monkeypatch):
    setup_id, *_ = seed_setup(conn, cfg)
    allow_test_execution(conn, setup_id)
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k:
                        {"state": "RISK_ON", "multiplier": 1, "version": "test"})
    monkeypatch.setattr(eit, "event_context", lambda *a, **k:
                        {"calendar_fresh": True, "hard_block": False,
                         "days_until_earnings": None})
    eit.run_watch_review(
        cfg, conn, provider=Provider(50, NOW + timedelta(minutes=3)),
        now=NOW + timedelta(minutes=4), armed_only=True,
    )
    eit.run_watch_review(
        cfg, conn, provider=Provider(50.5, NOW + timedelta(minutes=5)),
        now=NOW + timedelta(minutes=6), armed_only=True,
    )
    stopped = eit.run_watch_review(
        cfg, conn, provider=Provider(44, NOW + timedelta(minutes=7)),
        now=NOW + timedelta(minutes=8), armed_only=True,
    )
    assert stopped["setups"][0]["shadow_exit"] == "PRICE_INVALIDATION"
    assert conn.execute("SELECT status FROM eit_shadow_positions WHERE setup_id=?",
                        (setup_id,)).fetchone()[0] == "CLOSED"
    assert conn.execute("SELECT COUNT(*) FROM eit_outcomes WHERE setup_id=?",
                        (setup_id,)).fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_shadow_lifecycle_survives_database_restart_without_duplicate_fill(tmp_path, cfg, monkeypatch):
    path = tmp_path / "restart-shadow.db"
    connection = db.connect(path)
    db.init_db(connection)
    setup_id, *_ = seed_setup(connection, cfg)
    allow_test_execution(connection, setup_id)
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k:
                        {"state": "RISK_ON", "multiplier": 1, "version": "test"})
    monkeypatch.setattr(eit, "event_context", lambda *a, **k:
                        {"calendar_fresh": True, "hard_block": False,
                         "days_until_earnings": None})

    trigger_at = NOW + timedelta(minutes=4)
    result = eit.run_watch_review(
        cfg, connection, provider=Provider(50, trigger_at - timedelta(minutes=1)),
        now=trigger_at, armed_only=True,
    )
    assert result["setups"][0]["status"] == "ENTRY_READY"
    assert connection.execute("SELECT status FROM eit_shadow_positions").fetchone()[0] == "PENDING_FILL"
    connection.close()

    connection = db.connect(path)
    fill_at = trigger_at + timedelta(minutes=2)
    result = eit.run_watch_review(
        cfg, connection, provider=Provider(50.5, fill_at - timedelta(minutes=1)),
        now=fill_at, armed_only=True,
    )
    assert result["setups"][0]["shadow_fill"] == "SHADOW_FILLED"
    assert connection.execute("SELECT COUNT(*) FROM eit_shadow_positions").fetchone()[0] == 1
    connection.close()

    connection = db.connect(path)
    eit.run_watch_review(
        cfg, connection, provider=Provider(50.5, fill_at - timedelta(minutes=1)),
        now=fill_at, armed_only=True,
    )
    exit_at = fill_at + timedelta(minutes=2)
    result = eit.run_watch_review(
        cfg, connection, provider=Provider(44, exit_at - timedelta(minutes=1)),
        now=exit_at, armed_only=True,
    )
    assert result["setups"][0]["shadow_exit"] == "PRICE_INVALIDATION"
    connection.close()

    connection = db.connect(path)
    eit.run_watch_review(
        cfg, connection, provider=Provider(44, exit_at - timedelta(minutes=1)),
        now=exit_at, armed_only=True,
    )
    assert connection.execute("SELECT status FROM eit_shadow_positions").fetchone()[0] == "CLOSED"
    assert connection.execute("SELECT COUNT(*) FROM eit_shadow_positions").fetchone()[0] == 1
    assert connection.execute("SELECT COUNT(*) FROM eit_outcomes").fetchone()[0] == 2
    assert connection.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0
    assert connection.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == 0
    connection.close()


def test_preentry_invalidation_and_expiry(conn, cfg, monkeypatch):
    setup_id, *_ = seed_setup(conn, cfg)
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k:
                        {"state": "RISK_ON", "multiplier": 1, "version": "test"})
    cancelled = eit.run_watch_review(
        cfg, conn, provider=Provider(44, NOW + timedelta(minutes=3)),
        now=NOW + timedelta(minutes=4), armed_only=True,
    )
    assert cancelled["setups"][0]["status"] == "CANCELLED"
    assert eit_reporting.candidate_card(conn, "TEST", now=NOW + timedelta(minutes=4))[
        "trade"]["setup_family"] is None
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM eit_outcomes").fetchone()[0] == 0
    conn.execute("UPDATE eit_setups SET status='ARMED' WHERE id=?", (setup_id,))
    expired = eit.run_watch_review(
        cfg, conn, provider=Provider(50, NOW + timedelta(days=16)),
        now=NOW + timedelta(days=16), armed_only=True,
    )
    assert expired["setups"][0]["status"] == "EXPIRED"


def test_confirmed_fill_only_after_capital_permission_and_explicit_details(conn, cfg):
    setup_id, *_ = seed_setup(conn, cfg)
    conn.execute("UPDATE eit_setups SET status='ENTRY_READY' WHERE id=?", (setup_id,))
    cfg.emerging_inflection_trading_cfg.update({
        "shadow_only": False, "eit_capital_enabled": True,
        "eit_capital_amount": 10000,
    })
    allow_test_execution(conn, setup_id)
    with pytest.raises(ValueError):
        eit.confirm_fill(cfg, conn, setup_id=setup_id, price=55, quantity=2,
                         executed_at=NOW.isoformat(), user_statement="I bought 2 shares")
    fill_id = eit.confirm_fill(cfg, conn, setup_id=setup_id, price=50, quantity=2,
                               executed_at=NOW.isoformat(), user_statement="I bought 2 shares")
    assert fill_id > 0
    assert conn.execute("SELECT actual_quantity FROM eit_positions").fetchone()[0] == 2
    assert conn.execute("SELECT status FROM eit_setups WHERE id=?", (setup_id,)).fetchone()[0] == "OPEN"


def test_winner_policies_are_frozen_and_prospective(conn, cfg):
    setup_id, *_ = seed_setup(conn, cfg)
    activated = NOW + timedelta(minutes=2)
    conn.execute("UPDATE eit_setups SET status='ENTRY_READY',activated_at=? WHERE id=?",
                 (activated.isoformat(), setup_id))
    conn.execute("UPDATE eit_policy_trials SET status='OPEN',virtual_entry_at=?,virtual_entry_price=50,trail_stop=45 WHERE setup_id=?",
                 (activated.isoformat(), setup_id))
    bars = pd.DataFrame({"open": [50, 45], "high": [62, 55],
                         "low": [49, 44], "close": [60, 46]},
                        index=pd.DatetimeIndex([NOW + timedelta(days=1), NOW + timedelta(days=2)]))
    setup = conn.execute("SELECT * FROM eit_setups WHERE id=?", (setup_id,)).fetchone()
    eit._trial_on_daily_bars(cfg, conn, setup, bars, NOW + timedelta(days=3))
    rows = {x["policy"]: x for x in conn.execute(
        "SELECT policy,final_r,mfe_r,mae_r FROM eit_policy_trials WHERE setup_id=?", (setup_id,))}
    assert rows["A"]["final_r"] == pytest.approx(-1)
    assert rows["B"]["final_r"] == pytest.approx(-0.25)
    assert rows["A"]["mfe_r"] >= 2
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_activated_paper_policy_mismatch_cannot_fall_back_to_legacy_fill(conn, cfg):
    setup_id, *_ = seed_setup(conn, cfg)
    conn.execute(
        """INSERT INTO eit_runs(kind,started_at,status,details_json)
           VALUES ('PAPER_ACTIVATION',?,'OK',?)""",
        (NOW.isoformat(), json.dumps({"version": "old", "manifest_hash": "old"})),
    )
    assert eit.paper_policy_mismatch(cfg, conn)
    result = eit.run_watch_review(cfg, conn, provider=Provider(52, NOW + timedelta(minutes=1)),
                                  now=NOW + timedelta(minutes=2), armed_only=True)
    assert result["status"] == "PAPER_POLICY_MISMATCH"
    assert result["setups"][0]["review_flag"] == "PAPER_POLICY_MISMATCH"
    assert conn.execute("SELECT status FROM eit_setups WHERE id=?", (setup_id,)).fetchone()[0] == "ARMED"
    assert conn.execute("SELECT COUNT(*) FROM eit_shadow_positions").fetchone()[0] == 0


def test_paper_policy_ignores_partial_bar_and_stops_on_first_completed_horizon(
        conn, cfg, monkeypatch):
    setup_id, *_ = seed_setup(conn, cfg)
    activated = NOW + timedelta(minutes=2)
    conn.execute(
        "UPDATE eit_setups SET status='ENTRY_READY',activated_at=?,horizon_days=2 WHERE id=?",
        (activated.isoformat(), setup_id),
    )
    conn.execute(
        """UPDATE eit_policy_trials SET status='OPEN',virtual_entry_at=?,
           virtual_entry_price=50,trail_stop=45 WHERE setup_id=?""",
        (activated.isoformat(), setup_id),
    )
    monkeypatch.setattr(eit, "paper_pilot_active", lambda *a, **k: True)
    bars = pd.DataFrame(
        {"open": [50, 62], "high": [52, 70], "low": [48, 60],
         "close": [51, 68], "volume": [1000, 1000]},
        index=pd.to_datetime(["2026-10-12", "2026-10-13"]),
    )
    review_at = datetime(2026, 10, 13, 13, 45, tzinfo=timezone.utc)
    completed = eit.completed_cash_daily_bars(bars, review_at)
    assert list(completed.index.date) == [datetime(2026, 10, 12).date()]
    setup = conn.execute("SELECT * FROM eit_setups WHERE id=?", (setup_id,)).fetchone()
    eit._trial_on_daily_bars(cfg, conn, setup, bars, review_at)
    rows = list(conn.execute(
        "SELECT status,final_r,resolved_at FROM eit_policy_trials WHERE setup_id=?",
        (setup_id,),
    ))
    assert all(row["status"] == "CLOSED" and row["final_r"] == pytest.approx(0.2)
               and row["resolved_at"].startswith("2026-10-12T20:00") for row in rows)


def test_no_chase_never_activates(conn, cfg, monkeypatch):
    seed_setup(conn, cfg)
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k:
                        {"state": "RISK_ON", "multiplier": 1, "version": "test"})
    monkeypatch.setattr(eit, "event_context", lambda *a, **k:
                        {"calendar_fresh": True, "hard_block": False,
                         "days_until_earnings": None})
    result = eit.run_watch_review(
        cfg, conn, provider=Provider(54, NOW + timedelta(minutes=1)),
        now=NOW + timedelta(minutes=2), armed_only=True,
    )
    assert result["setups"][0]["review_flag"] == "NO_CHASE"
    assert conn.execute("SELECT COUNT(*) FROM eit_policy_trials WHERE status='OPEN'").fetchone()[0] == 0


def test_later_business_drop_invalidates_armed_setup(conn, cfg, monkeypatch):
    seed_setup(conn, cfg)
    seed_run(conn, as_of=NOW + timedelta(minutes=1))
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k:
                        {"state": "RISK_ON", "multiplier": 1, "version": "test"})
    result = eit.run_watch_review(cfg, conn, provider=Provider(50, NOW + timedelta(minutes=1)),
                                  now=NOW + timedelta(minutes=2), armed_only=True)
    assert result["setups"][0]["status"] == "INVALIDATED"
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_earnings_within_setup_window_expires_before_event(cfg):
    dates = pd.bdate_range(end="2026-10-08", periods=100, tz="UTC")
    close = [80 + i * 0.15 for i in range(100)]
    high = [x + 4 for x in close]
    high[20], high[30] = 125, 110
    bars = pd.DataFrame({"open": close, "high": high,
                         "low": [x - 3 for x in close], "close": close}, index=dates)
    quote = Quote(ticker="TEST", ok=True, price=96, source="test_feed",
                  price_adjustment="current_split_basis", atr=4,
                  market_as_of=(NOW - timedelta(minutes=1)).isoformat())
    event = {"calendar_fresh": True, "hard_block": False,
             "next_earnings": {"event_date": "2026-10-16"}}
    setup, reason = eit.construct_setup(cfg, ticker="TEST", quote=quote,
                                         bars=bars, event=event, now=NOW)
    assert setup is not None, reason
    assert setup["expiry_at"].startswith("2026-10-15")
    assert setup["hold_earnings"] == 0


def test_activated_shadow_trial_exits_before_earnings_without_real_fill(conn, cfg, monkeypatch):
    setup_id, *_ = seed_setup(conn, cfg)
    activated = NOW + timedelta(minutes=2)
    conn.execute("UPDATE eit_setups SET status='ENTRY_READY',activated_at=? WHERE id=?",
                 (activated.isoformat(), setup_id))
    conn.execute("UPDATE eit_policy_trials SET status='OPEN',virtual_entry_at=?,virtual_entry_price=50,trail_stop=45 WHERE setup_id=?",
                 (activated.isoformat(), setup_id))
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k:
                        {"state": "RISK_ON", "multiplier": 1, "version": "test"})
    monkeypatch.setattr(eit, "event_context", lambda *a, **k:
                        {"calendar_fresh": True, "hard_block": False,
                         "days_until_earnings": 1})
    review_at = NOW + timedelta(days=1)
    result = eit.run_watch_review(
        cfg, conn, provider=Provider(55, review_at - timedelta(minutes=1)), now=review_at)
    assert result["setups"][0]["status"] == "CANCELLED"
    assert {row[0] for row in conn.execute("SELECT outcome_type FROM eit_outcomes")} == {"EVENT_EXIT"}
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_confirmed_position_flags_event_exit_but_never_auto_sells(conn, cfg, monkeypatch):
    setup_id, *_ = seed_setup(conn, cfg)
    conn.execute("UPDATE eit_setups SET status='ENTRY_READY' WHERE id=?", (setup_id,))
    cfg.emerging_inflection_trading_cfg.update({
        "shadow_only": False, "eit_capital_enabled": True,
        "eit_capital_amount": 10000,
    })
    allow_test_execution(conn, setup_id)
    position_id = eit.confirm_fill(cfg, conn, setup_id=setup_id, price=50, quantity=10,
                                   executed_at=NOW.isoformat(),
                                   user_statement="I bought 10 shares")
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k:
                        {"state": "RISK_ON", "multiplier": 1, "version": "test"})
    monkeypatch.setattr(eit, "event_context", lambda *a, **k:
                        {"calendar_fresh": True, "hard_block": False,
                         "days_until_earnings": 1})
    review_at = NOW + timedelta(days=1)
    result = eit.run_watch_review(
        cfg, conn, provider=Provider(55, review_at - timedelta(minutes=1)), now=review_at)
    assert result["setups"][0]["status"] == "EXIT_PENDING"
    assert conn.execute("SELECT status FROM eit_positions WHERE id=?",
                        (position_id,)).fetchone()[0] == "OPEN"
    assert eit.record_confirmed_exit(
        conn, position_id=position_id, price=55, quantity=2,
        executed_at=review_at.isoformat(), user_statement="I sold 2 shares") == "PARTIAL"
    assert conn.execute("SELECT status FROM eit_setups WHERE id=?",
                        (setup_id,)).fetchone()[0] == "EXIT_PENDING"
    assert eit.record_confirmed_exit(
        conn, position_id=position_id, price=54, quantity=8,
        executed_at=(review_at + timedelta(minutes=5)).isoformat(),
        user_statement="I sold 8 shares") == "CLOSED"


def test_later_ebd_drop_requests_manual_exit_without_inferred_sale(conn, cfg, monkeypatch):
    setup_id, *_ = seed_setup(conn, cfg)
    conn.execute("UPDATE eit_setups SET status='ENTRY_READY' WHERE id=?", (setup_id,))
    cfg.emerging_inflection_trading_cfg.update({
        "shadow_only": False, "eit_capital_enabled": True,
        "eit_capital_amount": 10000,
    })
    allow_test_execution(conn, setup_id)
    position_id = eit.confirm_fill(cfg, conn, setup_id=setup_id, price=50, quantity=5,
                                   executed_at=NOW.isoformat(),
                                   user_statement="I bought 5 shares")
    seed_run(conn, as_of=NOW + timedelta(minutes=1))
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k:
                        {"state": "RISK_ON", "multiplier": 1, "version": "test"})
    result = eit.run_watch_review(
        cfg, conn, provider=Provider(44, NOW + timedelta(minutes=1)),
        now=NOW + timedelta(minutes=2))
    assert result["setups"][0]["status"] == "EXIT_PENDING"
    assert conn.execute("SELECT status FROM eit_positions WHERE id=?",
                        (position_id,)).fetchone()[0] == "OPEN"
    assert conn.execute("SELECT COUNT(*) FROM eit_position_events WHERE event_type LIKE 'USER_CONFIRMED_EXIT:%'").fetchone()[0] == 0


def test_emerging_quality_backlog_includes_old_and_recent(monkeypatch):
    rows = [{"case_id": f"case_{index}", "severity": "LOW"} for index in range(100)]
    monkeypatch.setattr(quality_reporting, "_case_payload", lambda row: {
        "case_id": row["case_id"], "severity": "LOW", "metrics": {},
        "evidence": {}, "agent_trace": {},
    })
    cfg = SimpleNamespace(quality_oversight_cfg={
        "modes": {"emerging": {"max_cases_per_report": 24}},
        "max_payload_chars": 28000,
    })
    selected = quality_reporting._bounded_cases(cfg, rows, "EMERGING", "NORMAL", {})
    ids = {row["case_id"] for row in selected}
    assert "case_0" in ids and "case_99" in ids
    assert len(selected) == 24


def test_confirmed_partial_and_full_exit_never_infers_stop(conn, cfg):
    setup_id, *_ = seed_setup(conn, cfg)
    conn.execute("UPDATE eit_setups SET status='ENTRY_READY' WHERE id=?", (setup_id,))
    cfg.emerging_inflection_trading_cfg.update({
        "shadow_only": False, "eit_capital_enabled": True,
        "eit_capital_amount": 10000,
    })
    allow_test_execution(conn, setup_id)
    position_id = eit.confirm_fill(cfg, conn, setup_id=setup_id, price=50, quantity=10,
                                   executed_at=NOW.isoformat(),
                                   user_statement="I bought 10 shares")
    assert eit.record_confirmed_exit(
        conn, position_id=position_id, price=58, quantity=2,
        executed_at=(NOW + timedelta(days=1)).isoformat(),
        user_statement="I sold 2 shares", reason="USER_EXIT",
    ) == "PARTIAL"
    with pytest.raises(ValueError):
        eit.record_confirmed_exit(
            conn, position_id=position_id, price=45, quantity=10,
            executed_at=(NOW + timedelta(days=2)).isoformat(),
            user_statement="I sold 10 shares", reason="PRICE_INVALIDATION",
        )
    assert eit.record_confirmed_exit(
        conn, position_id=position_id, price=45, quantity=8,
        executed_at=(NOW + timedelta(days=2)).isoformat(),
        user_statement="I sold 8 shares", reason="PRICE_INVALIDATION",
    ) == "CLOSED"
    assert conn.execute("SELECT COUNT(*) FROM eit_position_events").fetchone()[0] == 3
    assert conn.execute("SELECT actual_exit_price FROM eit_positions").fetchone()[0] == 45


def test_real_futu_precedence_with_screen_row(conn, cfg):
    seed_ebd(conn, "FUTU", score=100)
    seed_run(conn, "FUTU", as_of=NOW - timedelta(hours=1))
    state = current.get_current_ebd_candidate_state(conn, "FUTU", now=NOW)
    assert state["state"] == "SUPERSEDED_DROP"
    assert state["screening"]["reason"] == "market-cap band"
    assert not eit.intake_policy(cfg, state)[0]


def test_regime_outage_is_not_risk_off(conn, cfg, monkeypatch):
    monkeypatch.setattr(eit.global_market_risk, "latest_policy", lambda *a: {
        "status": "ERROR", "market_regime": "CRISIS", "created_at": NOW.isoformat()})
    blocked = eit.regime_state(conn, cfg, now=NOW)
    assert blocked["state"] == "DATA_BLOCKED"
    assert blocked["data_quality"] == "SERVICE_FAILURE"
    assert blocked["multiplier"] == 0
    monkeypatch.setattr(eit.global_market_risk, "latest_policy", lambda *a: {
        "status": "OK", "market_regime": "CRISIS", "created_at": NOW.isoformat()})
    actual = eit.regime_state(conn, cfg, now=NOW)
    assert actual["state"] == "VOLATILITY_SHOCK"
    assert actual["data_quality"] == "OK"


def test_immutable_intake_snapshot_survives_ebd_mutation(conn, cfg, monkeypatch):
    seed_ebd(conn)
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k: {
        "state": "DATA_BLOCKED", "multiplier": 0, "data_quality": "DATA_STALE",
        "version": "test"})
    eit.run_intake(cfg, conn, tickers=["TEST"], now=NOW)
    old = conn.execute("SELECT payload_json FROM eit_decision_snapshots ORDER BY id LIMIT 1").fetchone()[0]
    seed_ebd(conn, score=10, as_of=NOW + timedelta(minutes=1))
    assert json.loads(old)["source"]["candidate"]["business_discovery_score"] == 80
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_execution_mapping_fails_closed_for_synthetic_and_equity():
    assert eit_shadow.execution_gate(None, "TEST", NOW)[0] is False
    incomplete = {"status": "VERIFIED", "type": "EQUITY_PERPETUAL",
                  "underlying": "TEST", "contract": "TESTUSDT"}
    assert eit_shadow.execution_gate(incomplete, "TEST", NOW)[1] == "EXECUTION_SPEC_INCOMPLETE"
    stale = {"status": "VERIFIED", "type": "UNDERLYING_EQUITY", "underlying": "TEST",
             "venue": "TEST_BROKER", "trading_hours": "XNYS",
             "liquidity_verified_at": (NOW - timedelta(days=2)).isoformat(),
             "corporate_actions_verified_at": NOW.isoformat()}
    assert eit_shadow.execution_gate(stale, "TEST", NOW)[1] == "EXECUTION_VERIFICATION_STALE"
    synthetic = {key: "VERIFIED" for key in eit_shadow.REQUIRED_SYNTHETIC}
    synthetic.update(status="VERIFIED", type="EQUITY_PERPETUAL", underlying="TEST",
                     liquidity_verified_at=NOW.isoformat(),
                     mapping_verified_at=NOW.isoformat(),
                     tracking_verified_at=NOW.isoformat())
    assert eit_shadow.execution_gate(synthetic, "TEST", NOW)[0] is True
    synthetic.pop("special_distribution_method")
    assert eit_shadow.execution_gate(synthetic, "TEST", NOW)[1] == "EXECUTION_SPEC_INCOMPLETE"


def test_four_hour_data_is_optional_but_daily_history_is_not(cfg):
    cfg.strategy["emerging_inflection_trading"]["setup"]["four_hour_policy"] = "OPTIONAL"
    quote = Quote(ticker="TEST", ok=True, price=50, source="test_feed",
                  price_adjustment="current_split_basis",
                  market_as_of=NOW.isoformat())
    setup, reason = eit.construct_setup(
        cfg, ticker="TEST", quote=quote, bars=None,
        event={"hard_block": False, "calendar_fresh": True}, now=NOW,
    )
    assert setup is None
    assert reason == "DAILY_HISTORY_INSUFFICIENT"


def test_shadow_trigger_alert_is_distinct_from_real_entry_ready(conn, cfg):
    setup_id, *_ = seed_setup(conn, cfg)
    setup = conn.execute("SELECT * FROM eit_setups WHERE id=?", (setup_id,)).fetchone()
    eit_notifications.initialize_cursor(conn)
    db.set_setting(conn, "eit_notification_cutover_at", (NOW - timedelta(seconds=1)).isoformat())
    eit_shadow.signal_shadow(conn, setup, observed_at=NOW,
                             expected_entry=50, slippage_bps=10)
    conn.commit()
    assert eit_notifications.collect(conn) == 1
    event = conn.execute("SELECT event_type,payload_json FROM eit_notification_events").fetchone()
    assert event["event_type"] == "SHADOW ENTRY_READY"
    assert "REAL CAPITAL: DISABLED" in eit_notifications.render({
        "event_type": event["event_type"], "ticker": "TEST",
        "payload_json": event["payload_json"]})
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_shadow_fill_waits_for_next_quote_and_respects_cash_no_chase(conn, cfg):
    setup_id, *_ = seed_setup(conn, cfg)
    setup = conn.execute("SELECT * FROM eit_setups WHERE id=?", (setup_id,)).fetchone()
    eit_shadow.signal_shadow(conn, setup, observed_at=NOW,
                             expected_entry=50, slippage_bps=10)
    same = Quote(ticker="TEST", ok=True, price=50, market_as_of=NOW.isoformat())
    assert eit_shadow.fill_on_next_observation(
        conn, setup, same, NOW, capital=10000, cash_available=10000
    ) == "AWAITING_NEXT_OBSERVATION"
    later = NOW + timedelta(minutes=1)
    expensive = Quote(ticker="TEST", ok=True, price=52,
                      market_as_of=later.isoformat())
    assert eit_shadow.fill_on_next_observation(
        conn, setup, expensive, later, capital=10000, cash_available=10000
    ) == "SHADOW_FILL_CANCELLED"
    assert conn.execute("SELECT status FROM eit_shadow_positions").fetchone()[0] == "CANCELLED"
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_simplified_paper_fill_is_next_observation_without_friction(conn, cfg):
    setup_id, *_ = seed_setup(conn, cfg)
    setup = conn.execute("SELECT * FROM eit_setups WHERE id=?", (setup_id,)).fetchone()
    eit_shadow.signal_shadow(
        conn, setup, observed_at=NOW, expected_entry=50, slippage_bps=0,
        fill_rule_version="eit-next-observation-simplified-v1")
    same = Quote(ticker="TEST", ok=True, price=50, market_as_of=NOW.isoformat())
    assert eit_shadow.fill_on_next_observation(
        conn, setup, same, NOW, capital=10000, cash_available=10000
    ) == "AWAITING_NEXT_OBSERVATION"
    later = NOW + timedelta(minutes=1)
    quote = Quote(ticker="TEST", ok=True, price=50.5, market_as_of=later.isoformat())
    assert eit_shadow.fill_on_next_observation(
        conn, setup, quote, later, capital=10000, cash_available=10000
    ) == "SHADOW_FILLED"
    row = conn.execute("SELECT * FROM eit_shadow_positions WHERE setup_id=?",
                       (setup_id,)).fetchone()
    assert row["simulated_fill"] == pytest.approx(50.5)
    assert row["slippage_bps"] == 0
    assert row["fill_rule_version"] == "eit-next-observation-simplified-v1"
    assert eit_shadow.fill_on_next_observation(
        conn, setup, quote, later, capital=10000, cash_available=10000
    ) == "NO_PENDING_SHADOW_FILL"
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_shadow_fill_respects_rechecked_portfolio_risk_cap(conn, cfg):
    setup_id, *_ = seed_setup(conn, cfg)
    setup = conn.execute("SELECT * FROM eit_setups WHERE id=?", (setup_id,)).fetchone()
    eit_shadow.signal_shadow(conn, setup, observed_at=NOW,
                             expected_entry=50, slippage_bps=10)
    later = NOW + timedelta(minutes=1)
    quote = Quote(ticker="TEST", ok=True, price=50.5,
                  market_as_of=later.isoformat())
    assert eit_shadow.fill_on_next_observation(
        conn, setup, quote, later, capital=10000, cash_available=10000,
        risk_cap_usd=10) == "SHADOW_FILLED"
    row = conn.execute("SELECT initial_risk_usd FROM eit_shadow_positions").fetchone()
    assert row[0] <= 10.00001
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_shadow_portfolio_heat_equity_and_core_isolation(conn, cfg):
    setup_id, *_ = seed_setup(conn, cfg)
    setup = conn.execute("SELECT * FROM eit_setups WHERE id=?", (setup_id,)).fetchone()
    before = {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
              for table in ("holdings", "transactions", "core_recommendations")}
    eit_shadow.signal_shadow(conn, setup, observed_at=NOW,
                             expected_entry=50, slippage_bps=10)
    later = NOW + timedelta(minutes=1)
    quote = Quote(ticker="TEST", ok=True, price=50,
                  market_as_of=later.isoformat())
    assert eit_shadow.fill_on_next_observation(
        conn, setup, quote, later, capital=10000, cash_available=10000) == "SHADOW_FILLED"
    state = eit_shadow.portfolio_snapshot(conn, capital=10000, now=later,
                                          source_health="OK", persist=True)
    assert state["shadow_open"] == 1
    assert state["available_cash_usd"] < 10000
    assert state["current_heat_pct"] > 0
    assert state["cluster_heat_pct"]["Industrials"] > 0
    assert state["real_capital_reserved"] == 0
    after = {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
             for table in before}
    assert before == after
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0


def test_gap_through_structural_stop_uses_open_not_stop(conn, cfg):
    setup_id, *_ = seed_setup(conn, cfg)
    activated = NOW + timedelta(minutes=1)
    conn.execute("UPDATE eit_setups SET activated_at=? WHERE id=?",
                 (activated.isoformat(), setup_id))
    conn.execute("""UPDATE eit_policy_trials SET status='OPEN',virtual_entry_at=?,
       virtual_entry_price=50,trail_stop=45 WHERE setup_id=?""",
       (activated.isoformat(), setup_id))
    bar = pd.DataFrame({"open": [40], "high": [47], "low": [39], "close": [42]},
                       index=pd.DatetimeIndex([NOW + timedelta(days=1)]))
    setup = conn.execute("SELECT * FROM eit_setups WHERE id=?", (setup_id,)).fetchone()
    eit._trial_on_daily_bars(cfg, conn, setup, bar, NOW + timedelta(days=2))
    assert all(row[0] == pytest.approx(-2) for row in conn.execute(
        "SELECT final_r FROM eit_policy_trials WHERE setup_id=?", (setup_id,)))


def test_card_does_not_invent_entry_for_pending_candidate(conn):
    seed_ebd(conn)
    card = eit_reporting.candidate_card(conn, "TEST", now=NOW)
    assert card["trade"]["entry_zone"] is None
    assert card["real_position"] is None
    assert card["decision"] == "REJECTED_OR_NOT_INTAKEN"


def test_policy_b_partial_has_distinct_shadow_cash_and_equity(conn, cfg):
    setup_id, *_ = seed_setup(conn, cfg)
    setup = conn.execute("SELECT * FROM eit_setups WHERE id=?", (setup_id,)).fetchone()
    eit_shadow.signal_shadow(conn, setup, observed_at=NOW,
                             expected_entry=50, slippage_bps=0)
    observed = NOW + timedelta(minutes=1)
    quote = Quote(ticker="TEST", ok=True, price=50,
                  market_as_of=observed.isoformat())
    assert eit_shadow.fill_on_next_observation(
        conn, setup, quote, observed, capital=10000, cash_available=10000) == "SHADOW_FILLED"
    conn.execute("UPDATE eit_shadow_positions SET last_mark=70 WHERE setup_id=?", (setup_id,))
    conn.execute("""UPDATE eit_policy_trials SET remaining_fraction=.75,
       partial_realized_r=.5 WHERE setup_id=? AND policy='B'""", (setup_id,))
    state = eit_shadow.portfolio_snapshot(conn, capital=10000, now=observed,
                                          source_health="OK")
    assert state["cash_b_usd"] > state["cash_a_usd"]
    assert state["equity_b_usd"] < state["equity_a_usd"]


def test_correlated_position_counts_in_each_cluster(conn, cfg):
    setup_id, *_ = seed_setup(conn, cfg)
    conn.execute("UPDATE eit_candidates SET clusters_json=? WHERE ticker='TEST'",
                 (json.dumps(["Industrials", "Defense / Space"]),))
    conn.execute("""INSERT INTO eit_shadow_positions
       (setup_id,status,signal_at,expected_entry,fill_rule_version,slippage_bps,
        filled_at,simulated_fill,quantity,initial_risk_usd,cash_used_usd)
       VALUES (?,'OPEN',?,50,'test',0,?,50,28,140,1400)""",
       (setup_id, NOW.isoformat(), NOW.isoformat()))
    plan = eit.risk_plan(
        cfg, conn, entry=50, stop=45,
        clusters=["Industrials", "Defense / Space"],
        regime={"state": "RISK_ON", "multiplier": 1, "version": "test"},
    )
    assert plan["cluster_heat_before_pct"] == {
        "Industrials": 1.4, "Defense / Space": 1.4}
    assert plan["shadow_risk_pct"] <= 0.1 + 1e-5


def test_rejection_horizons_do_not_backfill_with_late_quote(conn, cfg):
    seed_ebd(conn, decision="DROP")
    source = current.get_current_ebd_candidate_state(conn, "TEST", now=NOW)
    source["candidate"]["candidate_pack"]["quote"] = {
        "ok": True, "price": 50, "source": "test_feed",
        "price_adjustment": "current_split_basis",
        "market_as_of": (NOW - timedelta(minutes=1)).isoformat(),
    }
    eit._record_rejection(cfg, conn, source, ["EBD_DROP"], NOW)
    later = NOW + timedelta(days=85)
    eit.weekly_review(conn, cfg=cfg, provider=Provider(65, later - timedelta(minutes=1)),
                      now=later)
    rows = dict(conn.execute(
        "SELECT horizon_days,status FROM eit_rejection_observations"))
    assert rows[14] == "MISSED_HORIZON"
    assert rows[42] == "MISSED_HORIZON"
    assert rows[84] == "EVALUATED"


def test_full_ebd_screen_drop_is_ledgered_without_candidate_row(conn, cfg, monkeypatch):
    seed_run(conn, "UNSAVED", as_of=NOW - timedelta(minutes=5))
    monkeypatch.setattr(eit, "regime_state", lambda *a, **k: {
        "state": "DATA_BLOCKED", "multiplier": 0, "data_quality": "DATA_STALE",
        "version": "test"})
    result = eit.run_intake(cfg, conn, provider=Provider(50, NOW - timedelta(minutes=1)),
                            now=NOW)
    assert result["screen_rejection_ledger"]["screen_rejections"] == 1
    row = conn.execute(
        "SELECT rejection_stage,source_run_id,status,reference_price,evidence_json "
        "FROM eit_rejections WHERE ticker='UNSAVED'"
    ).fetchone()
    assert row["rejection_stage"] == "EBD_SCREEN"
    assert row["source_run_id"] is not None
    assert row["status"] == "BASELINE_UNVERIFIED"
    assert row["reference_price"] is None
    assert json.loads(row["evidence_json"])["screening"]["reason"] == "market-cap band"
