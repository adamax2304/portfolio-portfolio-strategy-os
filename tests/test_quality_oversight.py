from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
import pytest

from app.config import Config
from services import db, quality_outcomes, quality_reporting


UTC = timezone.utc


class _Client:
    def __init__(self, outputs):
        self.outputs = [json.dumps(value) for value in outputs]
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        content = self.outputs[self.calls]
        self.calls += 1
        return SimpleNamespace(
            id=f"quality-{self.calls}", model=kwargs["model"],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=200, cost=0.001),
            choices=[SimpleNamespace(message=SimpleNamespace(content=content),
                                     finish_reason="stop")],
        )


def _setup():
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy["mode_lifecycle"]["swing"]["status"] = "ACTIVE"
    cfg.strategy["agent_system"]["active_agents"]["momentum_quality_auditor"] = True
    cfg.strategy["agent_system"]["active_agents"]["swing_quality_auditor"] = True
    # Earlier tests may have loaded .env into the process environment. Keep
    # this in-memory unit suite deterministic and prevent a real Telegram send.
    cfg.telegram_token = ""
    cfg.allowed_chat_id = None
    cfg.openrouter_api_key = "test"
    conn = db.connect(":memory:")
    db.init_db(conn)
    return cfg, conn


def _signal(conn, *, action="watch", amount=0.0, capital=True):
    now = datetime.now(UTC).isoformat(timespec="seconds")
    payload = {
        "decision_contract_version": "trade_signal_v2",
        "activation_allowed": action == "buy",
        "data": {"price": 100.0, "freshness": "FRESH"},
        "ai_review": {
            "capital_safety": {
                "can_allocate_capital": capital,
                "deterministic_max_amount_usd": amount if capital else 0.0,
                "timing_confidence": "HIGH",
            },
            "decision_trace": {"agent_pipeline_status": "applied"},
        },
    }
    cur = conn.execute(
        """INSERT INTO trade_signals(
             created_at,created_at_utc,ticker,mode,action,amount_usd,score,confidence,
             horizon,thesis,risks,status,source_payload_json,sent_to_telegram,fingerprint,
             entry_price,stop_price,target_prices_json,setup_type)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            now, now, "TEST", "speculative", action, amount, 70.0, 75.0,
            "same session", "test", "risk", "pending", json.dumps(payload), 1,
            f"TEST|{action}|{amount}", 100.0, 95.0, "[110]", "LEVEL_REVERSAL",
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def _case(conn, mode="MOMENTUM", index=1, severity="LOW", terminal=False):
    fingerprint = f"fp-{mode}-{index}"
    return db.save_quality_evaluation_case(conn, {
        "case_id": f"case-{mode}-{index}", "mode": mode,
        "case_type": "OUTCOME", "entity_type": "TRADE_SIGNAL",
        "entity_id": str(index), "ticker": "TEST", "severity": severity,
        "terminal": terminal, "measurement_quality": "HISTORICAL_15M_OHLC",
        "classification": "TP1_HIT" if terminal else "WATCH",
        "source_as_of": datetime.now(UTC).isoformat(),
        "source_fingerprint": fingerprint,
        "metrics": {"mfe_r": 1.2}, "evidence": {"source": "test"},
        "agent_trace": {},
    })


def _auditor_output(case_id="case-MOMENTUM-1", mode="MOMENTUM"):
    output = {
        "status": "OK", "mode": mode,
        "period_start": "2026-09-01T00:00:00+00:00",
        "period_end": "2026-09-19T00:00:00+00:00",
        "summary": "One grounded process issue.",
        "findings": [{
            "finding_code": "ENTRY_QUALITY", "severity": "MEDIUM",
            "title": "Late entry", "summary": "Entry was late.",
            "root_cause": "Stored level lagged structure.",
            "recommendation": "Investigate level freshness.",
            "action": "INVESTIGATE", "confidence": 80,
            "sample_size": 1, "recurrence_count": 1,
            "case_ids": [case_id], "evidence_refs": [case_id],
        }],
        "positive_observations": ["No capital bypass."], "data_gaps": [],
        "confidence": 80, "do_not_auto_apply": True,
    }
    if mode == "EMERGING":
        output["case_reviews"] = [{"case_id": case_id, "verdict": "ISSUE",
                                   "summary": "Evidence conflict requires review."}]
    return output


def test_quality_schema_is_append_only_and_has_human_workflow_tables():
    _, conn = _setup()
    names = {row["name"] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    assert {
        "quality_lifecycle_events", "quality_evaluation_cases",
        "quality_mode_reports", "improvement_proposals",
        "proposal_validation_runs", "quality_integrity_alerts",
    }.issubset(names)
    assert conn.execute(
        "PRAGMA table_info(proposal_validation_runs)"
    ).fetchall()
    conn.close()


def test_collector_deduplicates_cases_without_mutating_source_signal():
    cfg, conn = _setup()
    signal_id = _signal(conn)
    before = dict(conn.execute("SELECT * FROM trade_signals WHERE id=?", (signal_id,)).fetchone())

    first = quality_outcomes.collect(cfg, conn, days=1)
    second = quality_outcomes.collect(cfg, conn, days=1)

    after = dict(conn.execute("SELECT * FROM trade_signals WHERE id=?", (signal_id,)).fetchone())
    assert first["cases"] >= 1
    assert second["cases"] == 0
    assert before == after
    row = conn.execute(
        "SELECT * FROM quality_evaluation_cases WHERE entity_type='TRADE_SIGNAL' AND entity_id=?",
        (str(signal_id),),
    ).fetchone()
    assert row["mode"] == "MOMENTUM"
    assert row["terminal"] == 0
    assert first["automatic_trades"] == 0
    conn.close()


def test_collector_raises_integrity_alert_for_capital_gate_bypass():
    cfg, conn = _setup()
    _signal(conn, action="buy", amount=25.0, capital=False)

    result = quality_outcomes.collect(cfg, conn, days=1)

    alert = conn.execute(
        "SELECT * FROM quality_integrity_alerts WHERE title='Capital safety bypass'"
    ).fetchone()
    assert result["alerts"] >= 1
    assert alert["severity"] == "CRITICAL"
    assert conn.execute("SELECT COUNT(*) n FROM transactions").fetchone()["n"] == 0
    conn.close()


def test_short_watch_is_not_treated_as_inverted_long_or_committed_capital():
    cfg, conn = _setup()
    signal_id = _signal(conn, action="armed_watch", amount=12.0, capital=False)
    row = conn.execute(
        "SELECT source_payload_json FROM trade_signals WHERE id=?", (signal_id,),
    ).fetchone()
    payload = json.loads(row["source_payload_json"])
    payload["direction"] = "short"
    payload["event_context"] = {"event_block": True, "activation_allowed": False}
    conn.execute(
        "UPDATE trade_signals SET stop_price=?,source_payload_json=? WHERE id=?",
        (102.0, json.dumps(payload), signal_id),
    )
    conn.commit()

    quality_outcomes.collect(cfg, conn, days=1)

    assert conn.execute(
        "SELECT COUNT(*) n FROM quality_integrity_alerts"
    ).fetchone()["n"] == 0
    conn.close()


def test_watching_watch_is_not_mislabeled_as_a_loss():
    cfg, conn = _setup()
    now = datetime.now(UTC)
    conn.execute(
        """INSERT INTO armed_watch(
             ticker,mode,setup_type,created_at,expires_at,status,conditions_json,
             preferred_entry,confirmation_entry,stop_level,targets_json)
           VALUES ('TEST','speculative','SWING_PULLBACK',?,?,?,?,100,101,95,'[110]')""",
        (now.isoformat(), (now + timedelta(days=10)).isoformat(), "WATCHING", "{}"),
    )
    conn.commit()

    quality_outcomes.collect(cfg, conn, days=1)

    row = conn.execute(
        "SELECT * FROM quality_evaluation_cases WHERE case_type='WATCH_LIFECYCLE'"
    ).fetchone()
    assert row["classification"] == "WATCHING"
    assert row["terminal"] == 0
    conn.close()


def test_mode_auditor_persists_report_and_marks_only_supplied_cases():
    cfg, conn = _setup()
    _case(conn, index=1)
    _case(conn, index=2)
    client = _Client([_auditor_output()])

    result = quality_reporting.run_mode_report(
        cfg, conn, "MOMENTUM", client=client, force=True, send=False,
    )

    assert result["status"] == "ok"
    assert result["report"]["severity"] == "MEDIUM"
    assert result["report"]["telegram_sent"] is False
    assert conn.execute("SELECT COUNT(*) n FROM quality_mode_reports").fetchone()["n"] == 1
    statuses = [row["status"] for row in conn.execute(
        "SELECT status FROM quality_evaluation_cases ORDER BY case_id"
    ).fetchall()]
    assert statuses == ["ANALYZED", "ANALYZED"]
    assert client.calls == 1
    conn.close()


def test_emerging_auditor_payload_names_every_required_case(monkeypatch):
    cfg, conn = _setup()
    _case(conn, mode="EMERGING", index=1)
    _case(conn, mode="EMERGING", index=2)
    seen = []

    def audit(_cfg, _conn, _mode, payload, **_kwargs):
        seen.append(payload)
        output = _auditor_output(case_id="case-EMERGING-1", mode="EMERGING")
        output["case_reviews"].append({
            "case_id": "case-EMERGING-2", "verdict": "NO_ISSUE",
            "summary": "Evidence checked independently.",
        })
        return output

    monkeypatch.setattr(quality_reporting, "run_mode", audit)
    result = quality_reporting.run_mode_report(cfg, conn, "EMERGING", force=True)
    assert result["status"] == "ok"
    assert set(seen[0]["required_case_ids"]) == {
        "case-EMERGING-1", "case-EMERGING-2",
    }
    assert len(seen[0]["cases"]) == 2
    assert conn.execute("SELECT COUNT(*) FROM quality_case_reviews").fetchone()[0] == 2
    conn.close()


def test_emerging_attribution_payload_retains_baseline_evidence():
    case = {
        "case_type": "ATTRIBUTION", "ticker": "ALMS",
        "evidence": {
            "baseline": {
                "as_of": "2026-09-04T21:15:00+00:00",
                "decision": "WATCH", "state": "TRIAGED",
                "price": 11.1, "evidence_ids": ["ev_original"],
                "candidate_pack_fingerprint": "saved-pack-hash",
            },
            "original_decision": "WATCH", "original_state": "TRIAGED",
            "horizon_days": 30,
        },
        "metrics": {"evaluation_completeness": "FULL",
                    "initial_price": 11.1, "current_price": 7.17,
                    "price_change_pct": -35.41,
                    "fundamental_metric_changes": {"revenue": {"change_pct": 0.0}}},
        "agent_trace": {"runs": [{"agent_name": "emerging_theme_mapper",
                                   "status": "timeout", "fallback_used": True}]},
    }
    summary = quality_reporting._emerging_audit_summary(case)
    assert summary["evidence"]["baseline"]["decision"] == "WATCH"
    assert summary["evidence"]["baseline_evidence_ids"] == ["ev_original"]
    assert summary["metrics"]["price_change_pct"] == -35.41
    assert "not original research-dossier" in summary["measurement_note"]
    assert "discovery_review" not in summary["evidence"]
    assert summary["agent_trace"]["runs"][0]["status"] == "timeout"


def test_mode_auditor_sends_report_when_shadow_mode_disabled(monkeypatch):
    cfg, conn = _setup()
    cfg.strategy["quality_oversight"]["shadow_mode"] = False
    _case(conn, index=1)
    client = _Client([_auditor_output()])
    sent = []
    monkeypatch.setattr(
        quality_reporting, "_send", lambda cfg, text: sent.append(text) or True
    )

    result = quality_reporting.run_mode_report(
        cfg, conn, "MOMENTUM", client=client, force=True, send=True,
    )

    assert result["status"] == "ok"
    assert result["shadow_mode"] is False
    assert result["report"]["telegram_sent"] is True
    row = conn.execute(
        "SELECT telegram_sent FROM quality_mode_reports"
    ).fetchone()
    assert row["telegram_sent"] == 1
    assert len(sent) == 1
    conn.close()


def test_unsent_shadow_report_can_be_sent_after_shadow_is_disabled(monkeypatch):
    cfg, conn = _setup()
    cfg.strategy["quality_oversight"]["shadow_mode"] = True
    _case(conn, index=1)
    first_client = _Client([_auditor_output()])

    first = quality_reporting.run_mode_report(
        cfg, conn, "MOMENTUM", client=first_client, force=True, send=True,
    )
    assert first["shadow_mode"] is True
    assert first["report"]["telegram_sent"] is False

    cfg.strategy["quality_oversight"]["shadow_mode"] = False
    sent = []
    monkeypatch.setattr(
        quality_reporting, "_send", lambda cfg, text: sent.append(text) or True
    )

    second = quality_reporting.send_unsent_notifications(
        cfg, conn, send=True, limit=10,
    )

    assert second["calls"] == 0
    assert second["sent_reports"] == 1
    assert len(sent) == 1
    conn.close()


def test_unsent_dispatcher_sends_persisted_reports_without_llm(monkeypatch):
    cfg, conn = _setup()
    _case(conn, index=1)
    client = _Client([_auditor_output()])
    quality_reporting.run_mode_report(
        cfg, conn, "MOMENTUM", client=client, force=True, send=True,
    )
    assert client.calls == 1
    sent = []
    monkeypatch.setattr(
        quality_reporting, "_send", lambda cfg, text: sent.append(text) or True
    )

    result = quality_reporting.send_unsent_notifications(
        cfg, conn, send=True, limit=10,
    )

    assert result["calls"] == 0
    assert result["sent_reports"] == 1
    assert result["sent_proposals"] == 0
    assert len(sent) == 1
    conn.close()


def test_mode_auditor_downgrades_ungrounded_finding():
    cfg, conn = _setup()
    _case(conn, index=1)
    client = _Client([_auditor_output(case_id="invented-case")])

    result = quality_reporting.run_mode_report(
        cfg, conn, "MOMENTUM", client=client, force=True,
    )

    finding = result["report"]["findings"][0]
    assert finding["case_ids"] == []
    assert finding["action"] == "OBSERVE"
    assert finding["confidence"] == 40.0
    conn.close()


def test_nested_confidence_and_expired_lifecycle_are_normalized():
    cfg, conn = _setup()
    _case(conn, index=1)
    conn.execute(
        "UPDATE quality_evaluation_cases SET classification='EXPIRED',terminal=0"
    )
    conn.commit()
    output = _auditor_output()
    output["findings"][0]["confidence"] = 0.92
    sanitized = quality_reporting._sanitize_findings(
        output, {"case-MOMENTUM-1"},
    )
    row = conn.execute("SELECT * FROM quality_evaluation_cases").fetchone()

    assert sanitized["findings"][0]["confidence"] == 92.0
    assert quality_reporting._case_payload(row)["terminal"] is True
    conn.close()


def test_collector_includes_ig_qs_journal_decisions_and_asof_assessment():
    from services import core_ig_qs

    cfg, conn = _setup()
    now = datetime.now(UTC).replace(microsecond=0)
    core_ig_qs.ensure_schema(conn)
    core_ig_qs.journal(conn, {"decisions": [{
        "ticker": "AVGO", "action": "WATCH",
        "decision_at": (now - timedelta(days=2)).isoformat(),
        "strategy_id": "IG_QS_V1_4", "thesis_status": "THESIS_INTACT",
    }]})
    core_ig_qs.save_assessment(conn, "AVGO", {
        "ticker": "AVGO", "thesis_status": "THESIS_INTACT",
        "capital_readiness": "WATCH", "confidence": 72,
        "key_risk": "Valuation remains elevated.",
    }, assessed_at=(now - timedelta(minutes=1)).isoformat())
    core_ig_qs.journal(conn, {"decisions": [{
        "ticker": "AVGO", "action": "WATCH", "decision_at": now.isoformat(),
        "strategy_id": "IG_QS_V1_4", "thesis_status": "THESIS_INTACT",
        "strategic_target_pct": 6, "current_actual_pct": 3.2,
        "confidence": 70, "price": 350, "price_as_of": now.isoformat(),
        "blocking_data_gaps": ["valuation"], "proposed_tranche_usd": 0,
    }]})

    result = quality_outcomes.collect(
        cfg, conn, now=now + timedelta(minutes=2), days=30,
    )

    case = conn.execute(
        """SELECT * FROM quality_evaluation_cases
            WHERE mode='CORE' AND case_type='IG_QS_DECISION'"""
    ).fetchone()
    assert result["pending_by_mode"]["CORE"] == 1
    assert conn.execute(
        "SELECT COUNT(*) FROM quality_evaluation_cases WHERE mode='CORE' AND case_type='IG_QS_DECISION'"
    ).fetchone()[0] == 1
    assert case["ticker"] == "AVGO"
    assert case["classification"] == "WATCH"
    assert case["measurement_quality"] == "PRODUCTION_RECORD"
    metrics = json.loads(case["metrics_json"])
    evidence = json.loads(case["evidence_json"])
    assert metrics["strategic_target_pct"] == 6
    assert evidence["assessment"]["thesis_status"] == "THESIS_INTACT"
    assert evidence["assessment_as_of"] == (now - timedelta(minutes=1)).isoformat()
    conn.close()


def test_core_quality_auditor_ignores_retired_legacy_cases():
    cfg, conn = _setup()
    db.save_quality_evaluation_case(conn, {
        "case_id": "legacy-core-case", "mode": "CORE",
        "case_type": "ALLOCATION_PROCESS", "entity_type": "CORE_RECOMMENDATION",
        "entity_id": "old-v33", "ticker": "AVGO", "severity": "LOW",
        "terminal": False, "measurement_quality": "PRODUCTION_RECORD",
        "classification": "WATCH", "source_as_of": datetime.now(UTC).isoformat(),
        "source_fingerprint": "legacy-core-fingerprint", "metrics": {},
        "evidence": {}, "agent_trace": {},
    })

    result = quality_reporting.run_mode_report(
        cfg, conn, "CORE", force=True,
    )

    assert result["status"] == "not_due"
    assert result["reason"] == "no_pending_cases"
    conn.close()


def test_coordinator_report_compaction_bounds_large_report_payload():
    report = {
        "report_id": "report-large", "created_at": "2026-10-01T00:00:00Z",
        "mode": "CORE", "severity": "HIGH", "case_count": 24,
        "terminal_count": 0, "summary": "S" * 5000,
        "findings": [{
            "finding_code": "PIPELINE_HEALTH", "severity": "HIGH",
            "title": "T" * 1000, "summary": "S" * 2000,
            "root_cause": "R" * 1500, "action": "INVESTIGATE",
            "confidence": 80, "sample_size": 24,
            "case_ids": [f"case-{index}" for index in range(20)],
        } for _ in range(8)],
        "positives": ["P" * 1000] * 6, "data_gaps": ["G" * 1000] * 8,
        "metrics": {"high_or_critical_count": 3,
                    "agent_status": {"slow": 8}, "budget_state": "OK"},
    }

    compact = quality_reporting._coordinator_report_payload(report)

    assert len(json.dumps(compact, ensure_ascii=False)) < 5000
    assert len(compact["findings"]) == 3
    assert len(compact["findings"][0]["case_ids"]) == 8


def test_quality_case_payload_compacts_nested_production_noise():
    cfg, conn = _setup()
    _case(conn, mode="SWING", index=1)
    large = {
        "conditions": {
            "validation": {
                "business_description": "x" * 5000,
                "raw_headlines": ["headline" for _ in range(30)],
                "levels_status": "CURRENT",
                "event_gate": "CLEAR",
            }
        }
    }
    conn.execute(
        "UPDATE quality_evaluation_cases SET evidence_json=?",
        (json.dumps(large),),
    )
    row = conn.execute("SELECT * FROM quality_evaluation_cases").fetchone()

    payload = quality_reporting._case_payload(row)

    serialized = json.dumps(payload)
    assert "business_description" not in serialized
    assert "raw_headlines" not in serialized
    assert "levels_status" in serialized
    assert len(serialized) < 2000
    conn.close()


def test_quality_auditor_retries_timeout_with_compact_same_case_set(monkeypatch):
    cfg, conn = _setup()
    _case(conn, mode="SWING", index=1)
    seen = []

    def fake_run_mode(cfg, conn, mode, payload, **kwargs):
        seen.append(payload)
        if len(seen) == 1:
            return {"status": "timeout", "calls": 1, "cost_usd": 0.0}
        return {**_auditor_output("case-SWING-1", "SWING"),
                "calls": 1, "cost_usd": 0.001, "agent_run_id": 2}

    monkeypatch.setattr(quality_reporting, "run_mode", fake_run_mode)

    result = quality_reporting.run_mode_report(
        cfg, conn, "SWING", force=True, send=False,
    )

    assert result["status"] == "ok"
    assert result["calls"] == 2
    assert [row["case_id"] for row in seen[0]["cases"]] == [
        row["case_id"] for row in seen[1]["cases"]
    ]
    assert seen[1]["recovery_context"]
    conn.close()


def test_coordinator_creates_human_only_grounded_proposal():
    cfg, conn = _setup()
    _case(conn, index=1, severity="HIGH")
    finding = _auditor_output()["findings"][0]
    finding["severity"] = "HIGH"
    finding["action"] = "CREATE_PROPOSAL"
    db.save_quality_mode_report(conn, {
        "report_id": "report-1", "period_start": "2026-09-01",
        "period_end": "2026-09-19", "mode": "MOMENTUM", "status": "OK",
        "case_count": 1, "terminal_count": 0, "severity": "HIGH",
        "summary": "Repeated issue", "findings": [finding], "positives": [],
        "data_gaps": [], "metrics": {}, "fingerprint": "report-fp-1",
    })
    output = {
        "status": "OK", "summary": "One proposal is evidenced.",
        "proposals": [{
            "mode": "MOMENTUM", "proposal_type": "BUG_FIX", "severity": "HIGH",
            "confidence": 85, "sample_size": 1, "recurrence_count": 1,
            "title": "Refresh stale entry levels", "observed_behavior": "Level lagged.",
            "expected_behavior": "Level is recomputed after structure change.",
            "root_cause": "Freshness version is not checked.",
            "proposed_change": "Invalidate the stored setup after a structure flip.",
            "explicit_non_goals": ["Do not loosen risk gates"],
            "evidence_ids": ["case-MOMENTUM-1"],
            "source_case_ids": ["case-MOMENTUM-1"],
            "source_report_ids": ["report-1"],
            "suspected_modules": ["services/armed_watch.py"],
            "safety_impact": "Prevents stale activation.",
            "expected_metric_change": "Fewer invalidated entries.",
            "required_tests": ["structure flip invalidates watch"],
            "replay_cases": ["case-MOMENTUM-1"],
            "rollback_plan": "Revert code change, preserve audit rows.",
            "validation_window": "20 terminal cases or 30 days.",
            "developer_prompt": "Implement the narrow stale-level invalidation and tests.",
            "do_not_auto_apply": True,
        }],
        "deferred_findings": [], "do_not_auto_apply": True,
    }
    client = _Client([output])

    result = quality_reporting.run_coordinator(
        cfg, conn, client=client, force=True, send=False,
    )

    assert result["status"] == "ok"
    row = conn.execute("SELECT * FROM improvement_proposals").fetchone()
    assert row["status"] == "NEW"
    assert row["do_not_auto_apply"] == 1
    assert row["telegram_sent"] == 0
    assert conn.execute("SELECT COUNT(*) n FROM transactions").fetchone()["n"] == 0
    conn.close()


def test_filter_calibration_requires_larger_sample_even_when_model_requests_it():
    cfg, conn = _setup()
    _case(conn, index=1, severity="HIGH")
    finding = _auditor_output()["findings"][0]
    finding.update({"severity": "HIGH", "action": "CREATE_PROPOSAL"})
    db.save_quality_mode_report(conn, {
        "report_id": "report-2", "period_start": "2026-09-01",
        "period_end": "2026-09-19", "mode": "MOMENTUM", "status": "OK",
        "case_count": 1, "terminal_count": 0, "severity": "HIGH",
        "summary": "Small sample", "findings": [finding], "positives": [],
        "data_gaps": [], "metrics": {}, "fingerprint": "report-fp-2",
    })
    output = {
        "status": "OK", "summary": "Calibration requested.",
        "proposals": [{
            "mode": "MOMENTUM", "proposal_type": "FILTER_CALIBRATION",
            "severity": "HIGH", "confidence": 80, "sample_size": 1,
            "recurrence_count": 1, "title": "Change threshold",
            "observed_behavior": "One case.", "expected_behavior": "More cases.",
            "root_cause": "Threshold.", "proposed_change": "Change threshold.",
            "explicit_non_goals": [], "evidence_ids": ["case-MOMENTUM-1"],
            "source_case_ids": ["case-MOMENTUM-1"],
            "source_report_ids": ["report-2"], "suspected_modules": ["strategy.yaml"],
            "safety_impact": "Unknown.", "expected_metric_change": "Unknown.",
            "required_tests": ["replay"], "replay_cases": ["case-MOMENTUM-1"],
            "rollback_plan": "Restore old threshold.", "validation_window": "30 days.",
            "developer_prompt": "Do not apply without enough evidence.",
            "do_not_auto_apply": True,
        }], "deferred_findings": [], "do_not_auto_apply": True,
    }

    result = quality_reporting.run_coordinator(
        cfg, conn, client=_Client([output]), force=True,
    )

    assert result["proposals_created"] == []
    assert result["proposals_skipped"][0]["reason"] == "insufficient_calibration_sample"
    conn.close()


def test_scheduler_registers_active_quality_jobs_and_ig_qs_shadow(tmp_path, monkeypatch):
    from services import scheduler

    class _Scheduler:
        instance = None

        def __init__(self, **kwargs):
            self.jobs = []
            _Scheduler.instance = self

        def add_job(self, *args, **kwargs):
            self.jobs.append(kwargs.get("id"))

        def start(self):
            return None

    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy["mode_lifecycle"]["swing"]["status"] = "ACTIVE"
    cfg.strategy["quality_oversight"]["schedules"]["momentum"]["enabled"] = True
    cfg.strategy["quality_oversight"]["schedules"]["swing"]["enabled"] = True
    cfg.db_path = str(tmp_path / "quality-schedule.db")
    monkeypatch.setattr(scheduler, "BlockingScheduler", _Scheduler)

    scheduler.start(cfg, register_runtime=False)

    jobs = set(_Scheduler.instance.jobs)
    assert len(_Scheduler.instance.jobs) == len(jobs)
    assert {
        "quality_outcome_collector", "quality_opportunity_auditor",
        "quality_momentum_auditor", "quality_swing_auditor",
        "quality_emerging_auditor", "quality_core_auditor", "core_ig_qs_shadow",
        "quality_improvement_coordinator",
        "eit_shadow_intake", "eit_shadow_premarket", "eit_shadow_postmarket",
        "eit_shadow_armed", "eit_shadow_weekly",
    }.issubset(jobs)


def test_conservation_mode_keeps_case_linked_to_high_integrity_alert(monkeypatch):
    cfg, conn = _setup()
    case_id, _ = _case(conn, mode="EMERGING", index=1, severity="LOW")
    db.save_quality_integrity_alert(conn, {
        "mode": "EMERGING", "severity": "HIGH", "title": "Evidence conflict",
        "message": "Numeric score conflicts with unavailable evidence.",
        "source_case_id": case_id, "fingerprint": "integrity-high-1",
    })
    monkeypatch.setattr(
        "services.quality_health.quality_budget_status",
        lambda cfg, conn: {
            "state": "CONSERVATION", "used_pct": 90.0,
            "usage_usd": {}, "caps_usd": {}, "calls": {},
            "primary_budget_reserve_pct": 80, "agent_names": [],
        },
    )
    output = _auditor_output(case_id=case_id, mode="EMERGING")
    output["findings"][0]["severity"] = "HIGH"

    result = quality_reporting.run_mode_report(
        cfg, conn, "EMERGING", client=_Client([output]), force=True,
    )

    assert result["status"] == "ok"
    assert result["report"]["case_count"] == 1
    assert result["report"]["metrics"]["high_or_critical_count"] == 1
    conn.close()


@pytest.mark.parametrize("result,failed", [
    ({"status": "schema_error", "error": "invalid case_ids"}, True),
    ({"status": "ok", "report": {"status": "DEGRADED", "case_count": 1}}, False),
])
def test_emerging_auditor_failure_is_visible_in_scheduler_health(tmp_path, monkeypatch, result, failed):
    from services import scheduler

    cfg = Config(load_env=False)
    cfg.db_path = str(tmp_path / "quality-health.db")
    cfg.telegram_token = ""
    cfg.allowed_chat_id = None
    monkeypatch.setattr(quality_reporting, "run_mode_report", lambda *a, **k: result)
    if failed:
        with pytest.raises(RuntimeError):
            scheduler._run_quality_report_job(cfg, "emerging")
    else:
        scheduler._run_quality_report_job(cfg, "emerging")
    conn = db.connect(cfg.db_path)
    row = conn.execute(
        "SELECT last_success_at,last_failure_at,last_error FROM scheduler_job_health "
        "WHERE job_name='quality_emerging_auditor'"
    ).fetchone()
    assert bool(row["last_success_at"]) != failed
    assert bool(row["last_failure_at"]) == failed
    if failed:
        assert row["last_error"]
    conn.close()


def test_emerging_auditor_preserves_completed_batch_when_budget_defers_next(tmp_path, monkeypatch):
    from services import scheduler

    cfg = Config(load_env=False)
    cfg.db_path = str(tmp_path / "quality-batched.db")
    cfg.telegram_token = ""
    cfg.allowed_chat_id = None
    calls = iter([
        {"status": "ok", "report": {"status": "DEGRADED", "case_count": 6}, "calls": 1},
        {"status": "budget_exhausted", "calls": 0},
    ])
    monkeypatch.setattr(quality_reporting, "run_mode_report", lambda *a, **k: next(calls))
    result = scheduler._run_quality_report_job(cfg, "emerging")
    assert result["status"] == "ok"
    assert result["batches_completed"] == 1
    assert result["cases_reported"] == 6
    assert result["backlog_deferred_by_budget"] is True
    conn = db.connect(cfg.db_path)
    row = conn.execute(
        "SELECT last_success_at,last_error FROM scheduler_job_health WHERE job_name='quality_emerging_auditor'"
    ).fetchone()
    assert row["last_success_at"] is not None
    assert row["last_error"] is None
    conn.close()


def test_emerging_auditor_enforces_job_call_limit_across_batches(tmp_path, monkeypatch):
    from services import scheduler

    cfg = Config(load_env=False)
    cfg.db_path = str(tmp_path / "quality-call-cap.db")
    cfg.telegram_token = ""
    cfg.allowed_chat_id = None
    cfg.strategy["quality_oversight"]["budget"]["max_calls_per_run"] = 3
    invocations = []

    def batch(*_args, **kwargs):
        invocations.append(kwargs["max_calls"])
        return {"status": "ok", "report": {"status": "OK", "case_count": 2},
                "calls": 1}

    monkeypatch.setattr(quality_reporting, "run_mode_report", batch)
    result = scheduler._run_quality_report_job(cfg, "emerging")

    assert invocations == [2, 2, 1]
    assert result["batches_completed"] == 3
    assert result["calls"] == result["call_limit"] == 3
    assert result["backlog_deferred_by_budget"] is True
    conn = db.connect(cfg.db_path)
    assert conn.execute("SELECT status FROM scheduler_invocation_receipts").fetchone()[0] == "ok"
    conn.close()
