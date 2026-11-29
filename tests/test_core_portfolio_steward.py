"""Safety and routing coverage for the bounded CORE Portfolio Steward."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config import Config
from services import core_portfolio_steward as steward, db
from services.agent_runner import AgentRunResult
from services.agent_schemas import CorePortfolioStewardOutput


def _cfg() -> Config:
    cfg = Config(load_env=False)
    cfg.strategy.pop("core_ig_qs", None)
    cfg.strategy["agent_system"]["active_agents"]["core_portfolio_steward"] = True
    return cfg


def _snapshot(*, candidate_status: str = "ELIGIBLE_FOR_REVIEW",
              material_holding: bool = True) -> dict:
    return {
        "schema_version": "core_portfolio_steward_v1",
        "snapshot_fingerprint": "test-steward-snapshot",
        "grounding_required": True,
        "global_risk": {"policy": {"core_dca_multiplier": 1.0}},
        "allowed_sectors": ["cybersecurity"],
        "allowed_tickers": ["CIBR", "FTNT"],
        "risk_tickers": ["FTNT"] if material_holding else [],
        "evidence_registry": [{"evidence_id": "ev-cibr", "metric": "guidance"}],
        "sectors": [{
            "sector": "cybersecurity",
            "pacing": {"ahead_of_target_path": False, "cycle_tranche_usd": 25.0},
        }],
        "candidates": [{
            "ticker": "CIBR", "sector": "cybersecurity",
            "deterministic_precheck": {
                "status": candidate_status,
                "blockers": ([] if candidate_status == "ELIGIBLE_FOR_REVIEW" else ["timing not ready"]),
            },
        }],
        "holdings": [{
            "ticker": "FTNT", "sector": "cybersecurity",
            "material_review_required": material_holding,
            "thesis_status": "DAMAGED" if material_holding else "ALIVE",
        }],
    }


def test_steward_schema_has_no_capital_or_execution_field():
    base = {
        "portfolio_posture": "NORMAL", "summary": "review",
        "confidence": 70, "claims": [], "research_requests": [],
        "actions": [{
            "sector": "cybersecurity", "ticker": "CIBR", "action": "CORE_ADD_REVIEW",
            "priority": "MEDIUM", "reason": "deterministic review is eligible",
            "evidence_ids": [], "blockers": [],
        }],
    }
    assert CorePortfolioStewardOutput.model_validate(base).actions[0].action == "CORE_ADD_REVIEW"
    base["actions"][0]["amount_usd"] = 100
    with pytest.raises(ValidationError):
        CorePortfolioStewardOutput.model_validate(base)


def test_steward_downgrades_add_when_deterministic_precheck_is_not_eligible():
    actions = steward._validate_actions(_snapshot(candidate_status="WATCH_ONLY"), {
        "actions": [{
            "sector": "cybersecurity", "ticker": "CIBR", "action": "CORE_ADD_REVIEW",
            "priority": "HIGH", "reason": "looks cheap", "evidence_ids": ["ev-cibr"],
            "blockers": [],
        }],
    })
    assert actions[0]["action"] == "CORE_WATCH"
    assert "timing not ready" in actions[0]["blockers"]
    assert actions[0]["validation"]["amount_usd"] == 0.0


def test_open_guardian_pause_overrides_an_advisory_add_review():
    snapshot = _snapshot()
    snapshot["guardian_alerts"] = [{
        "ticker": "CIBR", "status": "OPEN", "category": "PORTFOLIO_ALERT",
        "severity": "HIGH", "action": "PAUSE_DCA",
    }]
    actions = steward._validate_actions(snapshot, {
        "actions": [{
            "sector": "cybersecurity", "ticker": "CIBR", "action": "CORE_ADD_REVIEW",
            "priority": "HIGH", "reason": "candidate is ready", "evidence_ids": [],
            "blockers": [],
        }],
    })
    assert actions[0]["action"] == "CORE_WATCH"
    assert "open Guardian risk control: PAUSE_DCA" in actions[0]["blockers"]


def test_open_guardian_pause_is_a_valid_pause_dca_trigger():
    snapshot = _snapshot()
    snapshot["guardian_alerts"] = [{
        "ticker": "CIBR", "status": "OPEN", "category": "PORTFOLIO_ALERT",
        "severity": "HIGH", "action": "PAUSE_DCA",
    }]
    actions = steward._validate_actions(snapshot, {
        "actions": [{
            "sector": "cybersecurity", "ticker": "CIBR", "action": "PAUSE_DCA",
            "priority": "HIGH", "reason": "Guardian pause", "evidence_ids": [],
            "blockers": [],
        }],
    })
    assert actions[0]["action"] == "PAUSE_DCA"


def test_stale_required_guardian_pass_downgrades_add_review():
    snapshot = _snapshot()
    snapshot["guardian_run"] = {"status": "STALE_OR_FAILED", "capital_adds_allowed": False}
    actions = steward._validate_actions(snapshot, {
        "actions": [{
            "sector": "cybersecurity", "ticker": "CIBR", "action": "CORE_ADD_REVIEW",
            "priority": "HIGH", "reason": "candidate is ready", "evidence_ids": [],
            "blockers": [],
        }],
    })
    assert actions[0]["action"] == "CORE_WATCH"
    assert "fresh Guardian health pass is required before add review" in actions[0]["blockers"]


def test_steward_rejects_unsupported_evidence_for_material_action():
    actions = steward._validate_actions(_snapshot(), {
        "actions": [{
            "sector": "cybersecurity", "ticker": "CIBR", "action": "CORE_ADD_REVIEW",
            "priority": "HIGH", "reason": "unsupported claim", "evidence_ids": ["invented"],
            "blockers": [],
        }],
    })
    assert actions[0]["action"] == "CORE_WATCH"
    assert "unsupported evidence references" in actions[0]["blockers"]
    assert actions[0]["validation"]["status"] == "DOWNGRADED_UNSUPPORTED_EVIDENCE"


def test_steward_only_permits_thesis_review_for_real_material_trigger():
    actions = steward._validate_actions(_snapshot(material_holding=False), {
        "actions": [{
            "sector": "cybersecurity", "ticker": "FTNT", "action": "THESIS_REVIEW",
            "priority": "HIGH", "reason": "review", "evidence_ids": [], "blockers": [],
        }],
    })
    assert actions[0]["action"] == "CORE_WATCH"
    assert "no deterministic material review trigger" in actions[0]["blockers"]


def test_steward_snapshot_does_not_treat_missing_company_thesis_as_etf_risk(monkeypatch):
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "XLV", 100, 1, sector="healthcare_medtech_pharma", mode="core")

    monkeypatch.setattr(steward.digest, "build_digest", lambda *args, **kwargs: {
        "portfolio": {"positions": [{
            "ticker": "XLV", "sector": "healthcare_medtech_pharma", "mode": "core",
        }]},
        "core_pacing": {"sectors": []}, "sector_weights": [],
        "core_pacing_candidates": [], "do_not_buy": [], "ai_cycle_overlay": {},
    })
    monkeypatch.setattr(steward.global_market_risk, "latest_policy", lambda *args, **kwargs: {
        "policy": {"core_dca_multiplier": 1.0},
    })
    provider = SimpleNamespace(get_quotes=lambda *args, **kwargs: {})

    snapshot = steward.build_snapshot(cfg, conn, provider)

    assert snapshot["holdings"][0]["security_type"] == "FUND"
    assert snapshot["holdings"][0]["material_review_required"] is False
    assert snapshot["risk_tickers"] == []
    conn.close()


def test_steward_never_uses_its_own_alerts_as_input():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.add_portfolio_alert(conn, {
        "category": "CORE_STEWARD", "ticker": "CIBR", "sector": "cybersecurity",
        "severity": "HIGH", "title": "old steward output", "message": "old",
        "action": "Manual CORE review", "fingerprint": "own-steward-alert",
    })
    db.add_portfolio_alert(conn, {
        "category": "THESIS_RISK", "ticker": "AMKR", "sector": "ai_semiconductors",
        "severity": "HIGH", "title": "real guardian output", "message": "real",
        "action": "Review thesis", "fingerprint": "guardian-alert",
    })

    rows = steward._alert_rows(conn)

    assert [row["ticker"] for row in rows] == ["AMKR"]
    conn.close()


def test_steward_alert_filter_keeps_guardian_input_when_many_own_alerts_exist():
    conn = db.connect(":memory:")
    db.init_db(conn)
    for index in range(30):
        db.add_portfolio_alert(conn, {
            "category": "CORE_STEWARD", "ticker": f"T{index}", "sector": "x",
            "severity": "LOW", "title": "old", "message": "old",
            "action": "Manual CORE review", "fingerprint": f"own-{index}",
        })
    db.add_portfolio_alert(conn, {
        "category": "THESIS_RISK", "ticker": "AMKR", "sector": "ai_semiconductors",
        "severity": "HIGH", "title": "real", "message": "real",
        "action": "Review thesis", "fingerprint": "guardian-after-own-alerts",
    })

    rows = steward._alert_rows(conn, limit=5)

    assert len(rows) == 1
    assert rows[0]["ticker"] == "AMKR"
    conn.close()


def test_steward_is_advisory_only_and_persists_a_deduplicated_review_alert(monkeypatch):
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    snapshot = _snapshot()
    monkeypatch.setattr(steward, "build_snapshot", lambda *args, **kwargs: snapshot)

    class Runner:
        run_id = 7

        def __init__(self, *args, **kwargs):
            pass

        def run(self, **kwargs):
            return AgentRunResult(True, "ok", {
                "portfolio_posture": "NORMAL", "summary": "cyber review is ready",
                "confidence": 75, "claims": [], "research_requests": [],
                "actions": [{
                    "sector": "cybersecurity", "ticker": "CIBR", "action": "CORE_ADD_REVIEW",
                    "priority": "MEDIUM", "reason": "deterministic pre-check passed",
                    "evidence_ids": ["ev-cibr"], "blockers": [],
                }],
            }, 1, "test", 0.0)

    monkeypatch.setattr(steward, "AgentRunner", Runner)
    provider = SimpleNamespace()
    first = steward.run(cfg, conn, provider, send=False)
    second = steward.run(cfg, conn, provider, send=False)

    assert first["actions"][0]["action"] == "CORE_ADD_REVIEW"
    assert first["automatic_trades"] == 0
    assert second["sent"] == 0
    assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
    rows = db.recent_portfolio_alerts(conn, category="CORE_STEWARD")
    assert len(rows) == 1
    assert rows[0]["action"] == "Manual CORE review"
    conn.close()


def test_no_send_diagnostic_cannot_suppress_later_scheduled_delivery(monkeypatch):
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    actions = [{
        "sector": "cybersecurity", "ticker": "CIBR", "action": "CORE_ADD_REVIEW",
        "priority": "MEDIUM", "reason": "deterministic review", "evidence_ids": [],
        "blockers": [],
    }]
    first = steward._persist_material_actions(cfg, conn, actions, send=False)
    calls: list[str] = []
    monkeypatch.setattr(steward.digest, "send_to_telegram", lambda *args: calls.append("sent") or True)

    second = steward._persist_material_actions(cfg, conn, actions, send=True)
    third = steward._persist_material_actions(cfg, conn, actions, send=True)

    assert first == 0
    assert second == 1
    assert third == 0
    assert calls == ["sent"]
    row = db.recent_portfolio_alerts(conn, category="CORE_STEWARD")[0]
    assert row["sent_to_telegram"] == 1
    conn.close()


def test_steward_uses_at_most_one_bounded_research_round(monkeypatch):
    cfg = _cfg()
    conn = db.connect(":memory:")
    db.init_db(conn)
    snapshot = _snapshot()
    monkeypatch.setattr(steward, "build_snapshot", lambda *args, **kwargs: snapshot)

    class Runner:
        run_id = 11
        calls = 0

        def __init__(self, *args, **kwargs):
            pass

        def run(self, **kwargs):
            Runner.calls += 1
            return AgentRunResult(True, "ok", {
                "portfolio_posture": "CAUTION", "summary": "need one official fact",
                "confidence": 70, "claims": [],
                "research_requests": ([{
                    "ticker": "CIBR", "question": "Find latest official guidance",
                    "reason": "material valuation input", "category": "financials",
                    "missing_fields": ["guidance"], "priority": "HIGH",
                }] if Runner.calls == 1 else []),
                "actions": [],
            }, Runner.calls, "test", 0.0)

    class Gateway:
        calls = 0

        def resolve_agent_requests(self, *args, **kwargs):
            Gateway.calls += 1
            return {"status": "FOUND", "evidence": [{
                "evidence_id": "ev-guidance", "metric": "guidance",
                "source_document": "https://issuer.example/guidance",
            }]}

    monkeypatch.setattr(steward, "AgentRunner", Runner)
    monkeypatch.setattr(steward.web_research_gateway, "gateway", lambda *args, **kwargs: Gateway())
    result = steward.run(cfg, conn, SimpleNamespace(), send=False)

    assert Runner.calls == 2
    assert Gateway.calls == 1
    assert result["calls"] == 2
    assert result["automatic_trades"] == 0
    conn.close()
