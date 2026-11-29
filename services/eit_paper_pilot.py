"""Virtual-only EIT pilot preflight and immutable evaluation baseline."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import psutil

from services import db, emerging_current_state, emerging_inflection_trading as eit
from services import event_calendar, watchdog
from services.prices import PriceProvider


SIMPLIFIED_PRIOR_MANIFEST_HASH = (
    "6dc589f66097187e7eebb4007c450cba07860fc8f4aae25442bc45c11d828d11"
)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def policy_manifest(cfg: Any) -> dict[str, Any]:
    policy = cfg.strategy.get("emerging_inflection_trading") or {}
    root = Path(cfg.root)
    files = (
        "services/scheduler.py",
        "services/emerging_inflection_trading.py", "services/eit_shadow.py",
        "services/event_calendar.py", "prompts/agents/emerging_discovery_analyst.md",
        "services/emerging_discovery.py", "services/opportunity_evidence.py",
        "services/emerging_research_integrity.py", "services/eit_research_decision.py",
        "services/db.py", "services/agents/emerging_common.py", "app/main.py",
        "services/emerging_current_state.py", "services/prices.py",
        "services/eit_paper_pilot.py",
        "prompts/agents/emerging_theme_mapper.md",
        "prompts/agents/emerging_business_analyst.md",
        "prompts/agents/emerging_discovery_quality_auditor.md",
        "data/sec_filing_publication_corrections.json",
    )
    file_hashes = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        if (root / name).is_file() else None for name in files
    }
    components = {
        "version": (policy.get("paper_pilot") or {}).get("version"),
        "capital_usd": policy.get("shadow_reference_capital_usd"),
        "discovery_config_hash": _digest(cfg.strategy.get("emerging_discovery") or {}),
        "research_policy_hash": _digest(policy.get("intake") or {}),
        "technical_policy_hash": _digest(policy.get("setup") or {}),
        "risk_policy_hash": _digest(policy.get("shadow_risk") or {}),
        "winner_policy_hash": _digest(policy.get("winner_management") or {}),
        "execution_model_hash": _digest(policy.get("shadow_fill") or {}),
        "market_data_config_hash": _digest(cfg.strategy.get("intraday_data") or {}),
        "event_policy_hash": _digest(cfg.strategy.get("event_calendar") or {}),
        "paper_config_hash": _digest(policy.get("paper_pilot") or {}),
        "paper_rules_hash": _digest({
            key: value for key, value in (policy.get("paper_pilot") or {}).items()
            if key != "version"
        }),
        "file_hashes": file_hashes,
        "broker_order_permission": "NONE",
        "discovery_variant": "CONTROL",
    }
    return {**components, "manifest_hash": _digest(components)}


def latest_activation(conn: Any) -> dict[str, Any] | None:
    row = conn.execute(
        """SELECT id,started_at,details_json FROM eit_runs
           WHERE kind='PAPER_ACTIVATION' AND status='OK'
           ORDER BY id DESC LIMIT 1"""
    ).fetchone()
    if not row:
        return None
    return {"run_id": row["id"], "activated_at": row["started_at"],
            **json.loads(row["details_json"])}


def recent_intake_readiness(cfg: Any, conn: Any, point: datetime) -> dict[str, Any]:
    """Prove scheduled research ran, independently of frozen paper permission."""
    cutoff = point - timedelta(days=2)
    rows = conn.execute(
        """SELECT id,actual_at,completed_at,status,error,candidates_read,result_json
           FROM scheduler_invocation_receipts
           WHERE job_name='eit_shadow_intake' AND invocation_source='APScheduler'
             AND completed_at>=? ORDER BY id DESC LIMIT 8""",
        (cutoff.isoformat(),),
    ).fetchall()
    for row in rows:
        try:
            started = datetime.fromisoformat(row["actual_at"])
            completed = datetime.fromisoformat(row["completed_at"])
            if not (cutoff <= started <= completed <= point) or row["error"]:
                continue
            if row["status"] == "OK":
                return {"ready": True, "receipt_id": row["id"],
                        "original_status": "OK", "reason": "COMPLETED_SCHEDULED_INTAKE"}
            if row["status"] != "PAPER_POLICY_MISMATCH":
                continue
            result = json.loads(row["result_json"] or "{}")
            if not isinstance(result, dict):
                continue
            candidates = result.get("candidates")
            if (result.get("status") != "PAPER_POLICY_MISMATCH"
                    or result.get("paper_pilot_active") is not False
                    or result.get("automatic_trades") != 0
                    or result.get("capital_permission") != "NONE"
                    or result.get("policy_snapshot") != cfg.emerging_inflection_trading_cfg
                    or not isinstance(candidates, list)
                    or len(candidates) != row["candidates_read"]):
                continue
            linked = conn.execute(
                "SELECT kind,started_at,completed_at,status,details_json FROM eit_runs WHERE id=?",
                (result.get("run_id"),),
            ).fetchone()
            if not linked or linked["kind"] != "INTAKE" or linked["status"] != "OK":
                continue
            if not (started <= datetime.fromisoformat(linked["started_at"])
                    <= datetime.fromisoformat(linked["completed_at"]) <= completed):
                continue
            recorded = json.loads(linked["details_json"] or "{}")
            # Scheduler adds calendar/notification details after the linked run.
            keys = ("run_id", "status", "candidates", "automatic_trades",
                    "capital_permission", "policy_snapshot", "paper_pilot_active")
            if not isinstance(recorded, dict) or any(
                    recorded.get(key) != result.get(key) for key in keys):
                continue
            return {"ready": True, "receipt_id": row["id"],
                    "eit_run_id": result["run_id"], "original_status": row["status"],
                    "reason": "COMPLETED_RESEARCH_WITH_PAPER_PERMISSION_BLOCKED"}
        except (TypeError, ValueError):
            continue
    return {"ready": False, "reason": "NO_RECENT_COMPLETED_SCHEDULED_INTAKE"}


def preflight(cfg: Any, conn: Any, *, provider: Any | None = None,
              now: datetime | None = None, live: bool = True) -> dict[str, Any]:
    point = now or datetime.now(timezone.utc)
    if point.tzinfo is None:
        raise ValueError("paper preflight requires timezone-aware time")
    point = point.astimezone(timezone.utc)
    policy = cfg.strategy.get("emerging_inflection_trading") or {}
    paper = policy.get("paper_pilot") or {}
    checks = {
        "shadow_only": bool(policy.get("shadow_only") and eit.capital_locked(cfg)),
        "real_capital_disabled": (policy.get("eit_capital_enabled") is False
                                  and policy.get("eit_capital_amount") is None),
        "capital_10000": float(policy.get("shadow_reference_capital_usd") or 0) == 10000,
        "control_only": paper.get("discovery_variant") == "CONTROL",
        "policy_configured": bool(paper.get("enabled") and paper.get("version")),
        "no_actual_positions": conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0,
        "no_existing_shadow_positions": conn.execute(
            "SELECT COUNT(*) FROM eit_shadow_positions WHERE status='OPEN'").fetchone()[0] == 0,
    }
    runtime = conn.execute(
        """SELECT pid,started_at,heartbeat_at,status FROM scheduler_runtime_builds
           WHERE process_role='scheduler' ORDER BY id DESC LIMIT 1"""
    ).fetchone()
    heartbeat = None
    if runtime and runtime["heartbeat_at"]:
        try:
            heartbeat = datetime.fromisoformat(runtime["heartbeat_at"]).astimezone(timezone.utc)
        except ValueError:
            pass
    checks["scheduler_heartbeat"] = bool(
        runtime and runtime["status"] == "RUNNING" and heartbeat
        and timedelta(0) <= point - heartbeat <= timedelta(minutes=10)
        and conn.execute(
            """SELECT COUNT(*) FROM scheduler_runtime_builds
               WHERE process_role='scheduler' AND status='RUNNING'"""
        ).fetchone()[0] == 1
    )
    try:
        process = psutil.Process(int(runtime["pid"]))
        checks["scheduler_process_verified"] = watchdog._matches_service(
            process.cmdline(), "schedule", cwd=process.cwd(), exe=process.exe())
    except (TypeError, ValueError, KeyError, psutil.NoSuchProcess,
            psutil.AccessDenied, OSError):
        checks["scheduler_process_verified"] = False
    runtime_start = None
    if runtime and runtime["started_at"]:
        try:
            runtime_start = datetime.fromisoformat(runtime["started_at"]).astimezone(timezone.utc)
        except ValueError:
            pass
    runtime_modules = (
        "services/scheduler.py", "services/emerging_inflection_trading.py",
        "services/event_calendar.py", "services/eit_shadow.py",
        "services/emerging_discovery.py", "services/opportunity_evidence.py",
        "services/emerging_research_integrity.py", "services/eit_paper_pilot.py",
        "services/agents/emerging_common.py", "services/db.py", "app/main.py",
    )
    latest_code_change = max(datetime.fromtimestamp(
        (Path(cfg.root) / name).stat().st_mtime, tz=timezone.utc)
        for name in runtime_modules)
    checks["scheduler_current_code"] = bool(runtime_start and runtime_start >= latest_code_change)
    intake_readiness = recent_intake_readiness(cfg, conn, point)
    checks["recent_intake_receipt"] = intake_readiness["ready"]
    observations: list[dict[str, Any]] = []
    if live and all(checks[key] for key in (
            "shadow_only", "real_capital_disabled", "control_only", "policy_configured")):
        names = ["PIPR", "MTRN", "BWXT"]
        refresh = event_calendar.refresh(
            cfg, conn, names, priority_tickers=names, force=True,
            now=point.astimezone(ZoneInfo("America/New_York")),
            lookahead_days=int(paper.get("event_lookahead_days", 98)))
        provider = provider or PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours,
                                             cfg=cfg)
        for ticker in names:
            quote = provider.get_quote(ticker, use_cache=False, include_metadata=False)
            bars = provider.get_ohlc_history(ticker, use_cache=True)
            completed_bars = eit.completed_cash_daily_bars(bars, point)
            event = eit.event_context(cfg, conn, ticker, now=point)
            source = emerging_current_state.get_current_ebd_candidate_state(
                conn, ticker, now=point)
            mapping, reason = eit.paper_execution_snapshot(
                cfg, source, quote, event, point)
            bar_date = (str(completed_bars.index[-1].date())
                        if completed_bars is not None and not completed_bars.empty else None)
            observations.append({
                "ticker": ticker, "quote_source": quote.source,
                "quote_as_of": quote.market_as_of, "quote_session": quote.market_session,
                "bar_count": len(bars) if bars is not None else 0,
                "last_completed_daily_bar": bar_date,
                "calendar_fresh": event["calendar_fresh"],
                "earnings_date_verified": event["earnings_date_verified"],
                "corporate_actions_source_ok": event["corporate_actions_source_ok"],
                "cash_mapping_status": reason,
                "cash_mapping": mapping,
            })
        checks["market_data_ready"] = all(
            item["quote_source"] == "alpaca_latest_trade"
            and item["bar_count"] >= 120 and item["last_completed_daily_bar"]
            and (point.date() - datetime.fromisoformat(
                item["last_completed_daily_bar"]).date()).days <= 5
            for item in observations)
        checks["event_calendar_ready"] = all(
            item["calendar_fresh"] and item["earnings_date_verified"]
            for item in observations)
        checks["corporate_actions_ready"] = all(
            item["corporate_actions_source_ok"] for item in observations)
        checks["cash_mapping_ready"] = any(
            item["cash_mapping_status"] == "VERIFIED" for item in observations)
    else:
        refresh = {"status": "NOT_RUN"}
        for key in ("market_data_ready", "event_calendar_ready",
                    "corporate_actions_ready", "cash_mapping_ready"):
            checks[key] = False
    return {"as_of": point.isoformat(), "checks": checks,
            "ready": all(checks.values()), "observations": observations,
            "intake_readiness": intake_readiness,
            "event_refresh": refresh, "manifest": policy_manifest(cfg),
            "real_capital_permission": "NONE", "broker_order_permission": "NONE"}


def activate(cfg: Any, conn: Any, *, provider: Any | None = None,
             now: datetime | None = None) -> dict[str, Any]:
    existing = latest_activation(conn)
    if existing:
        return {"status": "ALREADY_ACTIVE" if eit.paper_pilot_active(cfg, conn)
                else "FROZEN_POLICY_MISMATCH", "activation": existing}
    result = preflight(cfg, conn, provider=provider, now=now, live=True)
    if not result["ready"]:
        return {"status": "BLOCKED", **result}
    manifest = result["manifest"]
    point = result["as_of"]
    activation = {
        "version": manifest["version"], "manifest_hash": manifest["manifest_hash"],
        "manifest": manifest, "preflight": result, "capital_usd": 10000,
        "broker_order_permission": "NONE", "real_capital_permission": "NONE",
    }
    conn.execute(
        """INSERT INTO eit_runs(kind,started_at,completed_at,status,details_json)
           VALUES ('PAPER_ACTIVATION',?,?, 'OK',?)""",
        (point, point, json.dumps(activation, sort_keys=True, default=str)),
    )
    conn.commit()
    return {"status": "ACTIVE", "activation": latest_activation(conn)}


def _compatible_prospective_upgrade(cfg: Any, previous: dict[str, Any],
                                    current: dict[str, Any]) -> tuple[bool, str]:
    prior_version = str(previous.get("version") or "")
    current_version = str(current.get("version") or "")
    if not prior_version or prior_version == current_version:
        return False, "POLICY_VERSION_NOT_ADVANCED"
    if (prior_version, current_version) == (
            "EIT-PAPER-PILOT-v1.0.2", "EIT-PAPER-PILOT-v1.0.3"):
        return _compatible_simplified_execution_upgrade(cfg, previous, current)
    old = previous.get("manifest") or {}
    immutable_components = (
        "capital_usd", "discovery_config_hash", "research_policy_hash",
        "technical_policy_hash", "risk_policy_hash", "winner_policy_hash",
        "execution_model_hash", "market_data_config_hash", "event_policy_hash",
        "discovery_variant", "broker_order_permission",
    )
    changed = [key for key in immutable_components if old.get(key) != current.get(key)]
    if changed:
        return False, "STRATEGY_OR_PERMISSION_CHANGE:" + ",".join(changed)
    old_files = old.get("file_hashes")
    current_files = current.get("file_hashes") or {}
    if not isinstance(old_files, dict) or not old_files:
        return False, "PREVIOUS_FILE_MANIFEST_UNAVAILABLE"
    prospective_files = {
        "services/emerging_discovery.py",
        "services/opportunity_evidence.py",
        "services/emerging_research_integrity.py",
        "services/emerging_inflection_trading.py",
        "services/eit_paper_pilot.py",
        "services/agents/emerging_common.py",
        "services/db.py",
        "app/main.py",
        "data/sec_filing_publication_corrections.json",
    }
    unapproved_file_changes = [
        name for name, digest in current_files.items()
        if old_files.get(name) != digest and name not in prospective_files
    ]
    if unapproved_file_changes:
        return False, "NON_EVIDENCE_FILE_CHANGED:" + ",".join(unapproved_file_changes)
    eit_logic_path = "services/emerging_inflection_trading.py"
    approved_eit_logic_transitions = {
        (
            "f0a1b11a0910b530faabdf402063a3007f3f43cf46f1d568002bd167253c65da",
            "b4d4f785f9d21ec48094282e5f54b863d59e6ed7b4d7321c18ec8aa53ca13491",
        ),
        (
            "b4d4f785f9d21ec48094282e5f54b863d59e6ed7b4d7321c18ec8aa53ca13491",
            "7f479ce44abdd2c0a7a1b1fe34fc990e0a84d8e5ddb89e422dba0c318076d53d",
        ),
    }
    if (old_files.get(eit_logic_path) != current_files.get(eit_logic_path)
            and (old_files.get(eit_logic_path), current_files.get(eit_logic_path))
            not in approved_eit_logic_transitions):
        return False, "UNAPPROVED_EIT_LOGIC_TRANSITION"
    if old.get("paper_rules_hash"):
        same_paper_rules = old.get("paper_rules_hash") == current.get("paper_rules_hash")
    else:
        # Legacy v1.0 manifests recorded the whole paper section. Recompute it
        # with only its recorded version restored to prove version-only change.
        policy = cfg.strategy.get("emerging_inflection_trading") or {}
        old_paper = dict(policy.get("paper_pilot") or {})
        old_paper["version"] = prior_version
        same_paper_rules = _digest(old_paper) == old.get("paper_config_hash")
    if not same_paper_rules:
        return False, "PAPER_EXECUTION_CONFIGURATION_CHANGED"
    return True, "RESEARCH_ROUTING_CORRECTION_AND_VERSION_ONLY"


def _compatible_simplified_execution_upgrade(
        cfg: Any, previous: dict[str, Any], current: dict[str, Any]
) -> tuple[bool, str]:
    """Admit only the reviewed 10-bp to zero-friction prospective transition."""
    old = previous.get("manifest") or {}
    prior_hash = SIMPLIFIED_PRIOR_MANIFEST_HASH
    if (previous.get("manifest_hash") != prior_hash
            or old.get("manifest_hash") != prior_hash
            or _digest({key: value for key, value in old.items()
                        if key != "manifest_hash"}) != prior_hash):
        return False, "UNRECOGNIZED_PRIOR_PAPER_MANIFEST"
    old_fill = {"version": "eit-next-observation-adverse-v1",
                "adverse_slippage_bps": 10}
    new_fill = {"version": "eit-next-observation-simplified-v1",
                "adverse_slippage_bps": 0}
    policy = cfg.strategy.get("emerging_inflection_trading") or {}
    if (old.get("execution_model_hash") != _digest(old_fill)
            or (policy.get("shadow_fill") or {}) != new_fill
            or current.get("execution_model_hash") != _digest(new_fill)):
        return False, "UNAPPROVED_EXECUTION_MODEL_TRANSITION"
    unchanged = (
        "capital_usd", "discovery_config_hash", "research_policy_hash",
        "technical_policy_hash", "risk_policy_hash", "winner_policy_hash",
        "market_data_config_hash", "event_policy_hash", "paper_rules_hash",
        "discovery_variant", "broker_order_permission",
    )
    changed = [key for key in unchanged if old.get(key) != current.get(key)]
    if changed:
        return False, "STRATEGY_OR_PERMISSION_CHANGE:" + ",".join(changed)
    old_files = old.get("file_hashes") or {}
    new_files = current.get("file_hashes") or {}
    if not old_files or not old_files.keys() <= new_files.keys():
        return False, "PAPER_FILE_MANIFEST_CHANGED"
    added_files = new_files.keys() - old_files.keys()
    if added_files and (added_files != {"services/scheduler.py"}
                        or new_files["services/scheduler.py"] !=
                        "70b275cce0672f450b6a8bd5429e6a9702ddaf0ecc44446a8bd487cc425a0fb4"):
        return False, "UNREVIEWED_SCHEDULER_HANDOFF"
    approved_changes = {
        "services/eit_shadow.py", "services/emerging_inflection_trading.py",
        "services/eit_paper_pilot.py", "services/emerging_discovery.py",
        "app/main.py",
    }
    # The resumed release also excludes a proven generic-name issuer misbinding.
    # Pin that correction, rather than authorizing arbitrary research changes.
    binding_corrections = {
        "services/emerging_research_integrity.py": (
            "909317ba7c90ff7f2503f20f124b8da95eaed3ae32b0c0d32312124f725d7607",
            "a4b5962d0912b5a4f680fbd9f249f440024d77a8314da56a9887a6c6b01a28b6"),
        "services/agents/emerging_common.py": (
            "4256a652d4e47adb9a36a56afb5303d687b6aec9683e95d362469788a2e57752",
            "a1c5a15b190c889c5d656d113d6d4d7ab54bb801890871d3d7eaae94c196c621"),
    }
    changed_files = {name for name in old_files
                     if old_files[name] != new_files[name]}
    for name, transition in binding_corrections.items():
        if name in changed_files:
            if (old_files[name], new_files[name]) != transition:
                return False, "UNREVIEWED_ISSUER_BINDING_CORRECTION:" + name
            approved_changes.add(name)
    if changed_files - approved_changes:
        return False, "UNAPPROVED_FILE_CHANGE:" + ",".join(sorted(changed_files - approved_changes))
    # These two files had already drifted before this phase. Pin their observed
    # bytes instead of letting the execution upgrade authorize arbitrary edits.
    pinned_drift = {
        "services/emerging_discovery.py": "4b9b90f80c1f6b6024d8b6acf212d87d0d3f4f9affb2ae4e73069ae4c4081b62",
        "app/main.py": "224d8052011728637c3e563c65a62282bf48664fb1c59cee776d0fe36ba4bb1a",
    }
    if any(new_files[name] != digest for name, digest in pinned_drift.items()):
        return False, "UNREVIEWED_PREEXISTING_FILE_DRIFT"
    return True, "SIMPLIFIED_EXECUTION_PROSPECTIVE_VERSION"


def upgrade(cfg: Any, conn: Any, *, provider: Any | None = None,
            now: datetime | None = None) -> dict[str, Any]:
    """Append a prospective policy receipt without rewriting old records.

    The v1.0.2 to v1.0.3 transition is restricted to the reviewed virtual
    fill model; research admission, risk and real permissions stay frozen.
    """
    previous = latest_activation(conn)
    if not previous:
        return {"status": "NOT_ACTIVE", "reason": "NO_PREVIOUS_PAPER_ACTIVATION"}
    current = policy_manifest(cfg)
    if (previous.get("version") == current.get("version")
            and previous.get("manifest_hash") == current.get("manifest_hash")):
        return {"status": "ALREADY_ACTIVE", "activation": previous}
    compatible, reason = _compatible_prospective_upgrade(
        cfg, previous, current)
    if not compatible:
        return {"status": "BLOCKED", "reason": reason,
                "previous_version": previous.get("version"),
                "current_version": current.get("version")}
    precheck = preflight(cfg, conn, provider=provider, now=now, live=True)
    if not precheck.get("ready"):
        return {"status": "BLOCKED_PREFLIGHT", "upgrade_reason": reason,
                "previous_version": previous.get("version"),
                "previous_manifest_hash": previous.get("manifest_hash"),
                **precheck}
    if not all((precheck.get("checks") or {}).get(key) for key in (
            "no_actual_positions", "no_existing_shadow_positions",
            "real_capital_disabled", "shadow_only", "control_only",
            "scheduler_heartbeat", "scheduler_process_verified",
            "scheduler_current_code")):
        return {"status": "BLOCKED_PREFLIGHT", "upgrade_reason": reason,
                "reason": "REQUIRED_UPGRADE_GUARD_FAILED", **precheck}
    point = precheck["as_of"]
    receipt = {
        "transition_type": "PROSPECTIVE_POLICY_UPGRADE",
        "upgrade_reason": reason,
        "previous_version": previous.get("version"),
        "previous_manifest_hash": previous.get("manifest_hash"),
        "version": current["version"], "manifest_hash": current["manifest_hash"],
        "manifest": current, "preflight": precheck, "capital_usd": 10000,
        "broker_order_permission": "NONE", "real_capital_permission": "NONE",
        "historical_records_rewritten": False,
    }
    conn.execute(
        """INSERT INTO eit_runs(kind,started_at,completed_at,status,details_json)
           VALUES ('PAPER_ACTIVATION',?,?, 'OK',?)""",
        (point, point, json.dumps(receipt, sort_keys=True, default=str)),
    )
    conn.commit()
    return {"status": "ACTIVE_AFTER_PROSPECTIVE_UPGRADE",
            "previous_version": previous.get("version"),
            "previous_manifest_hash": previous.get("manifest_hash"),
            "activation": latest_activation(conn)}


def paper_report(cfg: Any, conn: Any, *, days: int = 1,
                 now: datetime | None = None) -> dict[str, Any]:
    """Compact persisted-state view; never treats an absent trade as a win."""
    from services import eit_reporting

    point = now or datetime.now(timezone.utc)
    point = point.astimezone(timezone.utc)
    start = (point.replace(hour=0, minute=0, second=0, microsecond=0)
             if days == 1 else point - timedelta(days=days))
    since = start.isoformat()
    health = eit_reporting.health(cfg, conn)
    transitions = [dict(row) for row in conn.execute(
        """SELECT ticker,previous_state,new_state,reason,at FROM eit_state_history
           WHERE at>=? ORDER BY id""", (since,),
    )]
    receipts = [dict(row) for row in conn.execute(
        """SELECT job_name,actual_at,status,data_quality,error FROM
           scheduler_invocation_receipts WHERE job_name LIKE 'eit_shadow_%'
           AND actual_at>=? ORDER BY id""", (since,),
    )]
    fills = conn.execute(
        "SELECT COUNT(*) FROM eit_shadow_positions WHERE filled_at>=?", (since,)
    ).fetchone()[0]
    exits = conn.execute(
        "SELECT COUNT(*) FROM eit_shadow_positions WHERE closed_at>=?", (since,)
    ).fetchone()[0]
    discovered = conn.execute(
        "SELECT COUNT(DISTINCT ticker) FROM emerging_candidates WHERE created_at>=?",
        (since,),
    ).fetchone()[0]
    researched = conn.execute(
        "SELECT COUNT(DISTINCT ticker) FROM emerging_candidates WHERE updated_at>=?",
        (since,),
    ).fetchone()[0]
    pending = [dict(row) for row in conn.execute(
        "SELECT ticker,validation_json FROM eit_candidates WHERE status='VALIDATION_PENDING' "
        "ORDER BY ticker"
    )]
    blockers = []
    for row in pending:
        try:
            validation = json.loads(row["validation_json"] or "{}")
        except json.JSONDecodeError:
            validation = {}
        blockers.append({"ticker": row["ticker"],
                         "missing": validation.get("missing") or [],
                         "next_review": validation.get("next_review_condition")})
    pipeline = health.get("pipeline") or {}
    closed_r = conn.execute(
        """SELECT SUM(closed_r_a),SUM(closed_r_b) FROM eit_shadow_positions
           WHERE closed_at>=?""", (since,),
    ).fetchone()
    return {
        "report": "DAILY" if days == 1 else "WEEKLY",
        "as_of": point.isoformat(), "since": since,
        "pilot_active": eit.paper_pilot_active(cfg, conn),
        "paper_state": ("RUNNING" if eit.paper_pilot_active(cfg, conn)
                        else "POLICY_MISMATCH_OR_INACTIVE"),
        "version": (cfg.strategy.get("emerging_inflection_trading") or {}).get(
            "paper_pilot", {}).get("version"),
        "execution_policy": (
            "SIMPLIFIED_PAPER_EXECUTION - EXCLUDES REAL-WORLD FRICTION"
            if ((cfg.strategy.get("emerging_inflection_trading") or {})
                .get("shadow_fill") or {}).get("version") ==
            "eit-next-observation-simplified-v1"
            else "FROZEN_PRIOR_EXECUTION_MODEL"),
        "research": {"new_ebd_candidate_tickers": discovered,
                     "ebd_candidate_tickers_updated": researched,
                     "validation_pending_blockers": blockers},
        "transitions": transitions,
        "pipeline": {key: pipeline.get(key) for key in (
            "validation_pending", "validated_watch", "armed", "entry_ready",
            "shadow_open", "closed", "rejected")},
        "virtual_trading": {"fills": fills, "exits": exits,
                            "armed_not_triggered": pipeline.get("armed"),
                            "no_trade_reason": (
                                "NO_VALIDATED_WATCH_OR_ARMED_SETUP"
                                if not fills and not pipeline.get("validated_watch")
                                and not pipeline.get("armed") else
                                "NO_COMPLETED_ELIGIBLE_TRIGGER" if not fills else None),
                            "realized_r_a": closed_r[0] if exits else None,
                            "realized_r_b": closed_r[1] if exits else None},
        "portfolio": health.get("risk"),
        "market_data_quality": (health.get("risk") or {}).get("data_quality"),
        "event_calendar_fresh_by_candidate": (
            health.get("paper_pilot") or {}).get("event_calendar_fresh_by_candidate"),
        "scheduler_receipts": receipts,
        "operational_incidents": [row for row in receipts if row["status"] == "ERROR"
                                  or row["data_quality"] in {
                                      "SERVICE_FAILURE", "EVENT_CALENDAR_BLOCKED"}],
        "quality_auditor": {
            "status": (health.get("quality_auditor") or {}).get("operational_status"),
            "actionable": ((health.get("quality_auditor") or {}).get("queue") or {}).get(
                "actionable_review_pending"),
        },
        "research_cost_usd": None,
        "broker_order_permission": "NONE", "real_capital_permission": "NONE",
    }
