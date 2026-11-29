from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from services import db, eit_paper_pilot
from services import emerging_inflection_trading as eit
from services.prices import Quote


NOW = datetime(2026, 10, 13, 13, 45, tzinfo=timezone.utc)


def _cfg():
    root = Path(__file__).resolve().parents[1]
    policy = {
        "enabled": True, "shadow_only": True, "eit_capital_enabled": False,
        "eit_capital_amount": None, "shadow_reference_capital_usd": 10000,
        "paper_pilot": {"enabled": True, "version": "EIT-PAPER-PILOT-v1.0",
                        "discovery_variant": "CONTROL"},
        "intake": {"min_avg_dollar_volume_usd": 250000},
        "setup": {"max_quote_age_minutes_rth": 30},
    }
    return SimpleNamespace(root=root, strategy={"emerging_inflection_trading": policy},
                           emerging_inflection_trading_cfg=policy)


def _quote(at=NOW):
    return Quote(ticker="TEST", ok=True, price=51,
                 market_as_of=at.isoformat(), source="alpaca_latest_trade",
                 market_session="regular_trade", price_adjustment="current_split_basis",
                 avg_dollar_volume=1_000_000)


def test_completed_daily_trigger_requires_closed_bar_after_setup():
    setup = {"created_at": datetime(2026, 10, 9, 18, tzinfo=timezone.utc).isoformat(),
             "trigger_price": 50, "no_chase_price": 52}
    bars = pd.DataFrame({"close": [51.0, 53.0], "volume": [1000, 1000]},
                        index=pd.to_datetime(["2026-10-12", "2026-10-13"]))
    provider = SimpleNamespace(get_ohlc_history=lambda *a, **k: bars)
    passed, reason, stamp = eit._completed_daily_trigger(provider, "TEST", setup, NOW)
    assert passed and reason == "COMPLETED_DAILY_TRIGGER" and stamp.startswith("2026-10-12")
    bars.loc[pd.Timestamp("2026-10-12"), "close"] = 49
    passed, reason, _ = eit._completed_daily_trigger(provider, "TEST", setup, NOW)
    assert not passed and reason == "DAILY_CLOSE_BELOW_TRIGGER"
    bars = pd.DataFrame(
        {"close": [51.0], "volume": [1000]}, index=pd.to_datetime(["2026-10-09"]))
    provider = SimpleNamespace(get_ohlc_history=lambda *a, **k: bars)
    assert eit._completed_daily_trigger(provider, "TEST", setup, NOW)[1] == (
        "DAILY_TRIGGER_BAR_STALE")
    assert not eit._paper_observation_ready(_quote(NOW - timedelta(days=1)), NOW,
                                            {"max_quote_age_minutes_rth": 30})


def test_paper_execution_mapping_is_virtual_and_fails_closed():
    cfg = _cfg()
    source = {"candidate": {"ticker": "TEST", "issuer_id": "CIK:123",
             "candidate_pack": {"universe": {"security_type": "equity", "exchange": "NYSE"}}}}
    event = {"calendar_fresh": True, "corporate_actions_source_ok": True,
             "calendar_checked_at": NOW.isoformat(),
             "earnings_date_verified": True}
    mapping, reason = eit.paper_execution_snapshot(cfg, source, _quote(), event, NOW)
    assert reason == "VERIFIED" and mapping["broker_order_permission"] == "NONE"
    assert mapping["venue"] == "VIRTUAL_CASH_EQUITY_ONLY"
    event["earnings_date_verified"] = False
    assert eit.paper_execution_snapshot(cfg, source, _quote(), event, NOW)[1] == (
        "EARNINGS_DATE_UNRESOLVED")
    event["earnings_date_verified"] = True
    event["next_unmodeled_paper_action"] = {
        "event_type": "cash_dividend", "days": 14}
    assert eit.paper_execution_snapshot(cfg, source, _quote(), event, NOW)[1] == (
        "UNMODELED_CORPORATE_ACTION_IN_HOLD_WINDOW")
    event.pop("next_unmodeled_paper_action")
    from services import eit_shadow
    assert eit_shadow.execution_gate(mapping, "TEST", NOW)[0]
    event["corporate_actions_source_ok"] = False
    assert eit.paper_execution_snapshot(cfg, source, _quote(), event, NOW)[1] == (
        "CORPORATE_ACTION_SOURCE_UNVERIFIED")
    source["candidate"]["candidate_pack"]["universe"]["security_type"] = "etf"
    assert eit.paper_execution_snapshot(cfg, source, _quote(), event, NOW)[1] == (
        "CASH_EQUITY_IDENTITY_UNVERIFIED")


def test_missing_earnings_date_is_not_treated_as_no_event(monkeypatch):
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.set_setting(conn, "calendar_ok:TEST", "1")
    observed = {}

    def risk(*args, **kwargs):
        observed["lookahead_days"] = kwargs["lookahead_days"]
        return {"calendar_fresh": True, "calendar_status": "AVAILABLE",
                "calendar_checked_at": NOW.isoformat(), "events": [],
                "hard_block": False}

    monkeypatch.setattr(eit.event_calendar, "risk_for_ticker", risk)
    event = eit.event_context(cfg, conn, "TEST", now=NOW)
    assert event["calendar_fresh"] is True
    assert event["earnings_date_verified"] is False
    assert observed["lookahead_days"] == 98
    conn.close()


def test_pilot_freeze_is_required_and_detects_policy_change():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    assert not eit.paper_pilot_active(cfg, conn)
    manifest = eit_paper_pilot.policy_manifest(cfg)
    conn.execute(
        """INSERT INTO eit_runs(kind,started_at,status,details_json)
           VALUES ('PAPER_ACTIVATION',?,'OK',?)""",
        (NOW.isoformat(), json.dumps({"version": manifest["version"],
                                     "manifest_hash": manifest["manifest_hash"]})),
    )
    assert eit.paper_pilot_active(cfg, conn)
    cfg.emerging_inflection_trading_cfg["intake"]["min_avg_dollar_volume_usd"] = 300000
    assert not eit.paper_pilot_active(cfg, conn)
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == 0
    conn.close()


def test_preflight_does_not_activate_on_unproven_live_path():
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    result = eit_paper_pilot.preflight(cfg, conn, now=NOW, live=False)
    assert not result["ready"]
    assert result["checks"]["cash_mapping_ready"] is False
    assert conn.execute("SELECT COUNT(*) FROM eit_runs WHERE kind='PAPER_ACTIVATION'").fetchone()[0] == 0
    conn.close()


def test_prospective_upgrade_allows_only_versioned_research_file_changes():
    cfg = _cfg()
    cfg.strategy["emerging_inflection_trading"]["paper_pilot"]["version"] = \
        "EIT-PAPER-PILOT-v1.0.1"
    current = eit_paper_pilot.policy_manifest(cfg)
    previous = dict(current)
    previous["version"] = "EIT-PAPER-PILOT-v1.0"
    previous.pop("paper_rules_hash", None)
    old_paper = dict(cfg.strategy["emerging_inflection_trading"]["paper_pilot"])
    old_paper["version"] = previous["version"]
    previous["paper_config_hash"] = eit_paper_pilot._digest(old_paper)
    previous["file_hashes"] = dict(current["file_hashes"])
    previous["file_hashes"]["services/opportunity_evidence.py"] = "old-evidence-code"

    previous_receipt = {"version": previous["version"], "manifest": previous}
    compatible, reason = eit_paper_pilot._compatible_prospective_upgrade(
        cfg, previous_receipt, current)
    assert compatible and reason == "RESEARCH_ROUTING_CORRECTION_AND_VERSION_ONLY"

    previous["file_hashes"]["services/prices.py"] = "changed-execution-data-code"
    compatible, reason = eit_paper_pilot._compatible_prospective_upgrade(
        cfg, previous_receipt, current)
    assert not compatible and reason.startswith("NON_EVIDENCE_FILE_CHANGED:")

    previous["file_hashes"]["services/prices.py"] = current["file_hashes"][
        "services/prices.py"]
    previous["risk_policy_hash"] = "changed-risk-policy"
    compatible, reason = eit_paper_pilot._compatible_prospective_upgrade(
        cfg, previous_receipt, current)
    assert not compatible and reason.startswith("STRATEGY_OR_PERMISSION_CHANGE:")


def test_upgrade_uses_full_prior_receipt_and_appends_new_activation(monkeypatch):
    cfg = _cfg()
    cfg.strategy["emerging_inflection_trading"]["paper_pilot"]["version"] = \
        "EIT-PAPER-PILOT-v1.0.1"
    current = eit_paper_pilot.policy_manifest(cfg)
    previous_manifest = dict(current)
    previous_manifest["version"] = "EIT-PAPER-PILOT-v1.0"
    previous_manifest.pop("paper_rules_hash", None)
    old_paper = dict(cfg.strategy["emerging_inflection_trading"]["paper_pilot"])
    old_paper["version"] = previous_manifest["version"]
    previous_manifest["paper_config_hash"] = eit_paper_pilot._digest(old_paper)
    previous_manifest["file_hashes"] = dict(current["file_hashes"])
    previous_manifest["file_hashes"]["services/opportunity_evidence.py"] = "old-code"
    previous_receipt = {
        "version": previous_manifest["version"],
        "manifest_hash": "previous-manifest-hash",
        "manifest": previous_manifest,
    }

    conn = db.connect(":memory:")
    db.init_db(conn)
    conn.execute(
        """INSERT INTO eit_runs(kind,started_at,status,details_json)
           VALUES ('PAPER_ACTIVATION',?,'OK',?)""",
        (NOW.isoformat(), json.dumps(previous_receipt)),
    )
    monkeypatch.setattr(eit_paper_pilot, "preflight", lambda *a, **k: {
        "ready": True,
        "as_of": NOW.isoformat(),
        "checks": {key: True for key in (
            "no_actual_positions", "no_existing_shadow_positions",
            "real_capital_disabled", "shadow_only", "control_only",
            "scheduler_heartbeat", "scheduler_process_verified",
            "scheduler_current_code")},
    })

    result = eit_paper_pilot.upgrade(cfg, conn)

    assert result["status"] == "ACTIVE_AFTER_PROSPECTIVE_UPGRADE"
    assert result["activation"]["previous_manifest_hash"] == "previous-manifest-hash"
    assert result["activation"]["historical_records_rewritten"] is False
    assert conn.execute(
        "SELECT COUNT(*) FROM eit_runs WHERE kind='PAPER_ACTIVATION'").fetchone()[0] == 2
    conn.close()


def test_prospective_upgrade_pins_research_gate_correction_hashes():
    cfg = _cfg()
    current = eit_paper_pilot.policy_manifest(cfg)
    current["file_hashes"] = dict(current["file_hashes"])
    current["file_hashes"]["services/emerging_inflection_trading.py"] = (
        "7f479ce44abdd2c0a7a1b1fe34fc990e0a84d8e5ddb89e422dba0c318076d53d")
    previous = dict(current)
    previous["version"] = "EIT-PAPER-PILOT-v0.9"
    previous["file_hashes"] = dict(current["file_hashes"])
    previous["file_hashes"]["services/emerging_inflection_trading.py"] = (
        "b4d4f785f9d21ec48094282e5f54b863d59e6ed7b4d7321c18ec8aa53ca13491")
    receipt = {"version": previous["version"], "manifest": previous}

    compatible, reason = eit_paper_pilot._compatible_prospective_upgrade(
        cfg, receipt, current)
    assert compatible and reason == "RESEARCH_ROUTING_CORRECTION_AND_VERSION_ONLY"

    previous["file_hashes"]["services/emerging_inflection_trading.py"] = "unexpected"
    compatible, reason = eit_paper_pilot._compatible_prospective_upgrade(
        cfg, {"version": previous["version"], "manifest": previous}, current)
    assert not compatible and reason == "UNAPPROVED_EIT_LOGIC_TRANSITION"


def test_empty_paper_report_is_observable_without_fabricated_returns(monkeypatch):
    from services import eit_reporting

    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    monkeypatch.setattr(eit, "paper_pilot_active", lambda *a, **k: False)
    monkeypatch.setattr(eit_reporting, "health", lambda *a, **k: {
        "pipeline": {"validation_pending": 0, "armed": 0, "shadow_open": 0},
        "risk": {"available_cash_usd": 10000, "data_quality": "OK"},
        "paper_pilot": {"event_calendar_fresh_by_candidate": {}},
        "quality_auditor": {"operational_status": "DEGRADED",
                            "queue": {"actionable_review_pending": 296}},
    })
    report = eit_paper_pilot.paper_report(cfg, conn, now=NOW)
    assert report["virtual_trading"]["fills"] == 0
    assert report["virtual_trading"]["exits"] == 0
    assert report["virtual_trading"]["no_trade_reason"] == "NO_VALIDATED_WATCH_OR_ARMED_SETUP"
    assert report["virtual_trading"]["realized_r_a"] is None
    assert report["virtual_trading"]["realized_r_b"] is None
    assert report["broker_order_permission"] == "NONE"
    assert report["portfolio"]["available_cash_usd"] == 10000
    assert report["quality_auditor"]["actionable"] == 296
    conn.close()


def test_simplified_execution_upgrade_is_versioned_and_cannot_change_risk(monkeypatch):
    cfg = _cfg()
    policy = cfg.strategy["emerging_inflection_trading"]
    policy["paper_pilot"]["version"] = "EIT-PAPER-PILOT-v1.0.2"
    policy["shadow_fill"] = {"version": "eit-next-observation-adverse-v1",
                             "adverse_slippage_bps": 10}
    old = eit_paper_pilot.policy_manifest(cfg)
    monkeypatch.setattr(eit_paper_pilot, "SIMPLIFIED_PRIOR_MANIFEST_HASH",
                        old["manifest_hash"])
    prior = {"version": old["version"], "manifest_hash": old["manifest_hash"],
             "manifest": old}
    policy["paper_pilot"]["version"] = "EIT-PAPER-PILOT-v1.0.3"
    policy["shadow_fill"] = {"version": "eit-next-observation-simplified-v1",
                             "adverse_slippage_bps": 0}
    current = eit_paper_pilot.policy_manifest(cfg)
    assert eit_paper_pilot._compatible_prospective_upgrade(cfg, prior, current) == (
        True, "SIMPLIFIED_EXECUTION_PROSPECTIVE_VERSION")
    policy["shadow_risk"] = {"risk_per_trade_pct": 9}
    changed = eit_paper_pilot.policy_manifest(cfg)
    assert eit_paper_pilot._compatible_prospective_upgrade(
        cfg, prior, changed)[1].startswith("STRATEGY_OR_PERMISSION_CHANGE:")
    policy.pop("shadow_risk")
    policy["shadow_fill"]["adverse_slippage_bps"] = 1
    changed = eit_paper_pilot.policy_manifest(cfg)
    assert eit_paper_pilot._compatible_prospective_upgrade(
        cfg, prior, changed) == (False, "UNAPPROVED_EXECUTION_MODEL_TRANSITION")
