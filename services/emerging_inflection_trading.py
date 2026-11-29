"""EIT v0.1: isolated, prospective shadow trading research."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from services import db, eit_shadow, emerging_current_state, event_calendar, global_market_risk
from services.prices import PriceProvider

VERSION = "EIT-MASTER-v0.1.2-SHADOW"
UNMODELED_PAPER_ACTIONS = {
    "forward_split", "reverse_split", "unit_split", "cash_dividend",
    "stock_dividend", "spin_off", "cash_merger", "stock_merger",
    "stock_and_cash_merger", "redemption", "rights_distribution",
    "reorganization", "ex_dividend", "dividend_payment",
}
ACTIVE = {"RESEARCH_QUEUE", "VALIDATION_PENDING", "VALIDATED_WATCH",
          "ARMED", "ENTRY_READY", "OPEN", "PARTIAL", "EXIT_PENDING"}
TERMINAL = {"CLOSED", "CANCELLED", "EXPIRED", "INVALIDATED"}
TRANSITIONS = {
    "RESEARCH_QUEUE": {"VALIDATION_PENDING", "VALIDATED_WATCH", "INVALIDATED"},
    "VALIDATION_PENDING": {"VALIDATED_WATCH", "INVALIDATED"},
    "VALIDATED_WATCH": {"ARMED", "INVALIDATED", "EXPIRED"},
    "ARMED": {"ENTRY_READY", "CANCELLED", "EXPIRED", "INVALIDATED"},
    "ENTRY_READY": {"OPEN", "CANCELLED", "EXPIRED", "INVALIDATED"},
    "OPEN": {"PARTIAL", "EXIT_PENDING", "CLOSED"},
    "PARTIAL": {"EXIT_PENDING", "CLOSED"},
    "EXIT_PENDING": {"CLOSED"},
    "INVALIDATED": {"VALIDATION_PENDING", "VALIDATED_WATCH"},
}


def _time(value: Any) -> datetime | None:
    try:
        point = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return point.replace(tzinfo=timezone.utc) if point.tzinfo is None else point.astimezone(timezone.utc)
    except (ValueError, TypeError):
        return None


def _now(now: datetime | None = None) -> datetime:
    point = now or datetime.now(timezone.utc)
    if point.tzinfo is None:
        raise ValueError("EIT timestamps require a timezone")
    return point.astimezone(timezone.utc)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _fingerprint(*parts: Any) -> str:
    return hashlib.sha256(_json(parts).encode("utf-8")).hexdigest()


def _settings(cfg: Any) -> dict[str, Any]:
    value = getattr(cfg, "emerging_inflection_trading_cfg", None)
    return value if isinstance(value, dict) else (cfg.strategy.get("emerging_inflection_trading") or {})


def capital_locked(cfg: Any) -> bool:
    policy = _settings(cfg)
    return (policy.get("shadow_only", True) or not policy.get("eit_capital_enabled", False)
            or policy.get("eit_capital_amount") is None)


def paper_pilot_active(cfg: Any, conn: Any) -> bool:
    paper = _settings(cfg).get("paper_pilot") or {}
    if not paper.get("enabled") or not capital_locked(cfg):
        return False
    row = conn.execute(
        """SELECT details_json FROM eit_runs
           WHERE kind='PAPER_ACTIVATION' AND status='OK'
           ORDER BY id DESC LIMIT 1"""
    ).fetchone()
    if not row:
        return False
    try:
        from services.eit_paper_pilot import policy_manifest
        frozen = json.loads(row["details_json"])
        current = policy_manifest(cfg)
        return (frozen.get("version") == paper.get("version") and
                frozen.get("manifest_hash") == current["manifest_hash"])
    except (TypeError, ValueError):
        return False


def paper_policy_mismatch(cfg: Any, conn: Any) -> bool:
    activated = conn.execute(
        "SELECT 1 FROM eit_runs WHERE kind='PAPER_ACTIVATION' AND status='OK' LIMIT 1"
    ).fetchone()
    return bool(activated and not paper_pilot_active(cfg, conn))


def _record_state(conn: Any, ticker: str, previous: str | None,
                  target: str, reason: str, *, setup_id: int | None = None,
                  now: datetime | None = None) -> None:
    if previous == target:
        return
    if previous is not None and target not in TRANSITIONS.get(previous, set()):
        raise ValueError(f"invalid EIT transition: {previous} -> {target}")
    conn.execute(
        """INSERT INTO eit_state_history
           (ticker,setup_id,previous_state,new_state,reason,at)
           VALUES (?,?,?,?,?,?)""",
        (ticker, setup_id, previous, target, reason, _now(now).isoformat()),
    )


def classify_clusters(candidate: dict[str, Any]) -> list[str]:
    pack = candidate.get("candidate_pack") or {}
    classification = pack.get("classification") or {}
    playbook = str((pack.get("playbook") or {}).get("name") or "").upper()
    sector = str(classification.get("sector") or "").lower()
    industry = str(classification.get("industry") or "").lower()
    description = str((pack.get("quote") or {}).get("business_description") or "").lower()
    clusters: list[str] = []

    def add(name: str, matched: bool) -> None:
        if matched and name not in clusters:
            clusters.append(name)

    defense_description = bool(re.search(
        r"missile defense|strategic missile|space and launch|national security|"
        r"defense systems|defense technology|defence technology|"
        r"defense applications|naval nuclear", description))
    add("Defense / Space", playbook in {"DEFENSE", "SPACE", "COMMERCIAL_AEROSPACE"}
        or "defense" in sector or "aerospace" in sector
        or "defense" in industry or "aerospace" in industry
        or defense_description)
    add("Semiconductors", playbook == "SEMICONDUCTOR"
        or "semiconductor" in sector or "semiconductor" in industry)
    add("Cybersecurity", playbook == "SAAS_SECURITY"
        or "cybersecurity" in sector or "cybersecurity" in industry)
    add("Nuclear", "nuclear" in industry or playbook == "NUCLEAR")
    add("Power / Grid", playbook in {"POWER_GRID", "ELECTRIFICATION"}
        or ("grid" in industry or "electrification" in industry)
        and "Semiconductors" not in clusters and "Nuclear" not in clusters)
    add("AI Infrastructure", "data center" in industry or "datacenter" in industry
        or "ai infrastructure" in industry)
    add("Fintech", playbook in {"DIGITAL_BROKERAGE", "CAPITAL_MARKETS"}
        or "fintech" in sector or "brokerage" in industry)
    add("Healthcare / Life Sciences", "healthcare" in sector
        or "genomics" in industry or "biotechnology" in industry)
    add("Industrials", "industrial" in sector or "manufactur" in industry
        or ("Defense / Space" in clusters and "manufactur" in description))
    return clusters or ([str(classification["sector"])] if classification.get("sector") else ["UNCLASSIFIED"])


def _requires_defense_backlog_quality(candidate: dict[str, Any]) -> bool:
    """Require contract-backlog diligence only on evidenced defense businesses."""
    pack = candidate.get("candidate_pack") or {}
    classification = pack.get("classification") or {}
    playbook = str((pack.get("playbook") or {}).get("name") or "").upper()
    sector = str(classification.get("sector") or "").casefold()
    if playbook in {"DEFENSE", "SPACE", "COMMERCIAL_AEROSPACE"}:
        return True
    if sector == "defense_aerospace" and str(
            classification.get("confidence") or "").upper() == "HIGH":
        return True

    # Product exposure to defense is not equivalent to a contract-backed
    # defense business. Accept explicit primary backlog evidence as a signal.
    for item in pack.get("evidence_registry") or []:
        if not isinstance(item, dict):
            continue
        metadata = item.get("metadata") or {}
        scope = str(metadata.get("contract_scope") or "").casefold()
        metric = str(item.get("metric") or "").casefold()
        if (str(item.get("source_tier") or "").upper() == "TIER_1"
                and str(item.get("field_state") or "").upper() == "AVAILABLE"
                and "government" in scope
                and metric in {"backlog_current", "backlog_unfunded"}):
            return True
    return False


def validate_inflection(state: dict[str, Any]) -> dict[str, Any]:
    """Deterministic EIT validation of the already researched EBD dossier.

    Gaps remain gaps. EBD agent prose is evidence context, never a substitute
    for a confirmed change, primary evidence, or a complete operating bridge.
    """
    candidate = state.get("candidate") or {}
    pack = candidate.get("candidate_pack") or {}
    det = pack.get("deterministic") or {}
    dossier = det.get("deep_research_dossier") or {}
    contract = dossier.get("required_output_contract") or {}
    not_applicable = set(contract.get("not_applicable") or [])
    capital = dossier.get("capital_structure") or {}
    financial = dossier.get("financial_institution_profile") or {}
    cash = dossier.get("cash_flow") or {}
    financing = (dossier.get("financing_snapshot") or {}).get("latest") or {}
    model = dossier.get("business_model") or "UNKNOWN"
    discovery = candidate.get("discovery_review") or {}
    analyst = candidate.get("analyst_review") or {}
    from services.emerging_research_integrity import issuer_binding_usable
    excluded_binding_ids = {row.get("evidence_id")
                            for row in pack.get("evidence_registry") or []
                            if not issuer_binding_usable(row)}
    evidence = [row for row in pack.get("evidence_registry") or []
                if issuer_binding_usable(row)]
    primary_evidence_ids = [ref for ref in candidate.get("evidence_ids") or []
                            if ref not in excluded_binding_ids]
    evidence_metrics = {str(row.get("metric")) for row in evidence
                        if row.get("field_state") == "AVAILABLE"}
    playbook = str((pack.get("playbook") or {}).get("name") or "").upper()
    acquisition_bridge_critical = (
        model == "OPERATING_COMPANY" and
        "acquisition_revenue_contribution" in evidence_metrics
    )
    capital_values = capital.get("values") or {}
    balance_sheet_ready = bool(capital.get("full_review_complete") or (
        capital_values.get("cash") is not None and
        capital_values.get("gross_debt") is not None
    ))
    financing_snapshot = dossier.get("financing_snapshot") or {}
    stale_financial_fields = set(financing_snapshot.get("stale_financial_fields") or [])
    if financing_snapshot.get("financial_period") and (
            financing.get("cash") is None or financing.get("debt") is None):
        balance_sheet_ready = False
    post_period_capital_events = [row for row in evidence
                                  if row.get("metric") == "post_period_capital_event"
                                  and row.get("field_state") == "AVAILABLE"
                                  and (row.get("metadata") or {}).get(
                                      "reconciliation_status") == "VERIFIED"
                                  and financing_snapshot.get("financial_period")
                                  and str(row.get("period") or "") >
                                  str(financing_snapshot["financial_period"])]
    if post_period_capital_events:
        balance_sheet_ready = False
    valuation = dossier.get("valuation_and_peers") or {}
    expectations = dossier.get("current_expectations") or {}
    expectations_ready = bool(
        expectations.get("status") == "AVAILABLE" or
        (valuation.get("minimum_for_deep_research") and
         (expectations.get("fields") or {}).get("guidance_changes"))
    )
    cash_periods = cash.get("periods") or {}
    cash_verified = cash.get("status") in {"AVAILABLE", "NOT_APPLICABLE"} and (
        model == "FINANCIAL_INSTITUTION" or not cash_periods or
        any(item.get("formula_verified") for item in cash_periods.values())
    ) and not stale_financial_fields.intersection({"free_cash_flow", "operating_cash_flow",
                                                   "capital_expenditures"})
    checks = {
        "business_model": model,
        "business_change_confirmed": discovery.get("business_change") == "YES",
        "organic_vs_acquired_growth": ((dossier.get("growth") or {}).get("organic_vs_acquired") or {}).get("status"),
        "revenue_quality": (dossier.get("revenue_mix") or {}).get("status"),
        "backlog_quality": (((dossier.get("demand_and_backlog") or {}).get("backlog_quality") or {}).get("status")),
        "cash_conversion": cash.get("status"),
        "balance_sheet": (financial.get("essential_complete") if model == "FINANCIAL_INSTITUTION"
                          else financing.get("cash") is not None and financing.get("share_count") is not None
                          if model == "PRECOMMERCIAL" else balance_sheet_ready),
        "dilution": (financial.get("essential_complete") if model == "FINANCIAL_INSTITUTION"
                     else financing.get("share_count") is not None if model == "PRECOMMERCIAL"
                     else capital_values.get("share_dilution") is not None),
        "customer_concentration": (dossier.get("customer_platform_concentration") or {}).get("status"),
        "expectations": "AVAILABLE" if expectations_ready else expectations.get("status"),
        "catalysts": bool(analyst.get("catalyst_calendar") or
                          (dossier.get("catalysts") or {}).get("complete_items")),
        "dossier_contract": contract.get("status"),
    }
    missing: list[str] = []
    if not checks["business_change_confirmed"]:
        missing.append("current material business change unconfirmed")
    if not analyst.get("thesis") or analyst.get("fallback"):
        missing.append("attributable business thesis unavailable")
    if not primary_evidence_ids:
        missing.append("primary evidence references unavailable")
    if excluded_binding_ids.intersection(candidate.get("evidence_ids") or []):
        missing.append("cited issuer evidence binding failed")
    if det.get("hard_blockers"):
        missing.extend(det["hard_blockers"])
    if acquisition_bridge_critical and "organic_acquisition_bridge" not in not_applicable \
            and checks["organic_vs_acquired_growth"] != "AVAILABLE":
        missing.append("organic_vs_acquired_growth unverified")
    if "cash_flow_periods" not in not_applicable and not cash_verified:
        missing.append("cash_conversion unverified")
    if not checks["balance_sheet"]:
        missing.append("balance_sheet unverified")
    if post_period_capital_events:
        missing.append("post-period capital event without updated balance sheet")
    if checks["expectations"] != "AVAILABLE":
        missing.append("expectations unverified")
    optional_missing = []
    if not acquisition_bridge_critical and checks["organic_vs_acquired_growth"] != "AVAILABLE":
        optional_missing.append("organic_vs_acquired_growth unverified")
    if checks["dilution"] is not True:
        optional_missing.append("dilution unverified")
    if playbook == "SAAS_SECURITY" and checks["revenue_quality"] not in {
            "AVAILABLE", "COMPLETE", "VERIFIED"}:
        recurring_evidence = bool(evidence_metrics & {
            "annual_recurring_revenue", "annual_recurring_revenue_growth",
            "subscription_revenue", "subscription_revenue_growth",
        })
        (optional_missing if recurring_evidence else missing).append(
            "recurring_revenue_mix unverified")
    if _requires_defense_backlog_quality(candidate) and checks["backlog_quality"] not in {
            "AVAILABLE", "COMPLETE", "VERIFIED"}:
        missing.append("defense_backlog_quality unverified")
    if not checks["catalysts"]:
        missing.append("dated catalyst or milestone unavailable")
    scenarios = {str(x.get("name") or "").upper(): x
                 for x in analyst.get("operating_scenarios") or [] if isinstance(x, dict)}
    if not {"BULL", "BASE", "BEAR"}.issubset(scenarios):
        missing.append("bull/base/bear operating scenarios unavailable")
    if not analyst.get("falsification_conditions"):
        missing.append("thesis invalidation unavailable")
    missing = list(dict.fromkeys(missing))
    optional_missing = list(dict.fromkeys(optional_missing + list(contract.get("missing") or [])))
    grounded_no = (discovery.get("business_change") == "NO" and
                   (discovery.get("grounding") or {}).get("status") == "PASS")
    refresh = pack.get("research_refresh") or {}
    semantic_status = str(analyst.get("semantic_status") or "")
    capacity_blocked = bool(state.get("research_capacity_blocked") or
                            semantic_status in {
                                "NOT_ESCALATED_BUDGET", "RUNTIME_BUDGET_EXHAUSTED",
                                "AGENT_PROVIDER_DEGRADED", "AGENT_CALL_FAILED",
                            })
    next_conditions = []
    if "current material business change unconfirmed" in missing:
        next_conditions.append("NEW_QUARTERLY_PRIMARY_EVIDENCE_OF_BUSINESS_CHANGE")
    if "post-period capital event without updated balance sheet" in missing:
        next_conditions.append("POST_EVENT_BALANCE_SHEET_OR_PRO_FORMA_LIQUIDITY_DISCLOSURE")
    if "organic_vs_acquired_growth unverified" in missing:
        next_conditions.append("PRIMARY_ORGANIC_ACQUISITION_REVENUE_BRIDGE")
    if "expectations unverified" in missing:
        next_conditions.append("DATED_GUIDANCE_VALUATION_OR_CONSENSUS_UPDATE")
    if "cash_conversion unverified" in missing:
        next_conditions.append("NEW_VERIFIED_CASH_FLOW_STATEMENT")
    if not next_conditions and missing:
        next_conditions.append("NEW_PRIMARY_EVIDENCE_RESOLVING_LISTED_CRITICAL_GAPS")
    if grounded_no:
        decision = "REJECTED"
        blocker_type = "BUSINESS_CHANGE_NOT_CONFIRMED"
        next_review = "NEW_QUARTERLY_PRIMARY_EVIDENCE_OF_BUSINESS_CHANGE"
    elif missing:
        decision = "RESEARCH_INCOMPLETE"
        blocker_type = ("RESEARCH_CAPACITY_BLOCKED" if capacity_blocked
                        else "EVIDENCE_UNAVAILABLE" if state.get("evidence_unavailable")
                        else "RESEARCH_INCOMPLETE_CRITICAL")
        next_review = next_conditions[0]
    else:
        decision = "VALIDATED_WATCH"
        blocker_type = None
        next_review = "NEXT_DAILY_TECHNICAL_REVIEW"
    return {
        "status": "VALIDATED" if decision == "VALIDATED_WATCH" else
                  "REJECTED" if decision == "REJECTED" else "PENDING",
        "research_decision": decision,
        "blocker_type": blocker_type,
        "next_review_condition": next_review,
        "next_review_conditions": next_conditions,
        "bull_case": scenarios.get("BULL"), "base_case": scenarios.get("BASE"),
        "bear_case": scenarios.get("BEAR"),
        "thesis_invalidation": analyst.get("falsification_conditions") or [],
        "key_milestones": analyst.get("milestones") or [],
        "market_may_miss": analyst.get("handoff_hypothesis") or None,
        "checks": checks, "missing": missing,
        "missing_critical_evidence": missing,
        "missing_optional_evidence": optional_missing,
        "attempted_sources": list(dict.fromkeys(str(row.get("source_document"))
                         for row in evidence if row.get("source_document")))[:20],
        "last_research_attempt": refresh.get("last_attempt") or candidate.get("updated_at"),
        "responsible_research_component": "EBD_PRIMARY_EVIDENCE_AND_EIT_VALIDATION",
        "retry_policy": refresh.get("next_review_condition") or
                        "At most two identical-source attempts; retry on new filing, earnings, debt bridge, or material event.",
        "ebd_dossier_gaps": contract.get("missing") or [],
        "ebd_dossier_status": contract.get("status"),
        "evidence_ids": primary_evidence_ids,
    }


def intake_policy(cfg: Any, state: dict[str, Any]) -> tuple[bool, list[str]]:
    candidate = state.get("candidate") or {}
    pack = candidate.get("candidate_pack") or {}
    settings = _settings(cfg).get("intake") or {}
    reasons = []
    if not state.get("intake_allowed"):
        reasons.append(state.get("state") or "EBD_UNAVAILABLE")
    if candidate.get("decision") not in {"WATCH", "DEEP_RESEARCH", "PROMOTE_TO_OPPORTUNITY"}:
        reasons.append("EBD_DECISION_NOT_RESEARCHABLE")
    for key, floor in (("business_discovery_score", "min_business_score"),
                       ("evidence_quality_score", "min_evidence_confidence"),
                       ("survivability_score", "min_survivability_score")):
        if candidate.get(key) is None or float(candidate[key]) < float(settings.get(floor, 0)):
            reasons.append(key.upper() + "_BELOW_FLOOR")
    universe = pack.get("universe") or {}
    quote = pack.get("quote") or {}
    liquidity = universe.get("avg_dollar_volume") or quote.get("avg_dollar_volume")
    if liquidity is None or float(liquidity) < float(settings.get("min_avg_dollar_volume_usd", 250000)):
        reasons.append("LIQUIDITY_UNVERIFIED_OR_LOW")
    if not candidate.get("issuer_id") or not candidate.get("evidence_ids"):
        reasons.append("ISSUER_OR_EVIDENCE_UNVERIFIED")
    if state.get("hard_blockers"):
        reasons.extend(state["hard_blockers"])
    return not reasons, reasons


def regime_state(conn: Any, cfg: Any, *, now: datetime | None = None) -> dict[str, Any]:
    snapshot = global_market_risk.latest_policy(conn, cfg)
    as_of = _time(snapshot.get("created_at"))
    age_hours = (_now(now) - as_of).total_seconds() / 3600 if as_of else None
    raw = str(snapshot.get("tactical_regime") or snapshot.get("market_regime") or "").upper()
    data_quality = ("DATA_UNAVAILABLE" if as_of is None else
                    "DATA_STALE" if age_hours is None or age_hours > 24 else
                    "SERVICE_FAILURE" if snapshot.get("status") != "OK" else "OK")
    if data_quality != "OK":
        regime = "DATA_BLOCKED"
    elif raw in {"CRISIS", "CRISIS_WATCH"}:
        regime = "VOLATILITY_SHOCK"
    elif raw in {"CORRECTION_RISK", "RISK_OFF"}:
        regime = "RISK_OFF"
    elif raw in {"NORMAL", "ELEVATED", "RISK_ON"}:
        regime = "RISK_ON"
    else:
        regime = "NEUTRAL_ROTATION"
    settings = (_settings(cfg).get("shadow_risk") or {})
    multiplier = float((settings.get("regime_multipliers") or {}).get(regime, 0))
    return {"state": regime, "data_quality": data_quality,
            "raw_market_state": raw or None,
            "multiplier": max(0.0, min(multiplier, 1.0)),
            "source_snapshot_id": snapshot.get("snapshot_id"), "age_hours": age_hours,
            "version": settings.get("regime_version", "eit-regime-v0.1")}


def risk_plan(cfg: Any, conn: Any, *, entry: float, stop: float,
              clusters: list[str], regime: dict[str, Any]) -> dict[str, Any]:
    if not 0 < stop < entry:
        raise ValueError("structural stop must be below long entry")
    settings = _settings(cfg).get("shadow_risk") or {}
    capital = float(_settings(cfg).get("shadow_reference_capital_usd") or 0)
    pct = float(settings.get("risk_per_trade_pct", 0.5)) * regime["multiplier"]
    allowed = capital * pct / 100
    quantity = allowed / (entry - stop) if allowed else 0
    cash_cap = min(capital * float(settings.get("max_position_cash_pct", 20)) / 100,
                   eit_shadow.available_cash(conn, capital))
    quantity = min(quantity, cash_cap / entry) if entry else 0
    existing = conn.execute(
        """SELECT 100*p.initial_risk_usd/? AS planned_risk_pct,c.clusters_json
           FROM eit_shadow_positions p JOIN eit_setups s ON s.id=p.setup_id
           JOIN eit_candidates c ON c.id=s.candidate_id WHERE p.status='OPEN'""",
        (capital if capital else 1,),
    ).fetchall()
    heat = {cluster: 0.0 for cluster in clusters}
    total = 0.0
    for row in existing:
        value = float(row["planned_risk_pct"] or 0)
        total += value
        for cluster in clusters:
            if cluster in json.loads(row["clusters_json"] or "[]"):
                heat[cluster] += value
    proposed_pct = quantity * (entry - stop) / capital * 100 if capital else 0
    cluster_cap = float(settings.get("max_cluster_heat_pct", 1.5))
    total_cap = float(settings.get("max_total_heat_pct", 4))
    room = min([total_cap - total] + [cluster_cap - x for x in heat.values()])
    if room <= 0:
        quantity = 0
    elif proposed_pct > room:
        quantity *= room / proposed_pct
    risk_usd = quantity * (entry - stop)
    return {"shadow_quantity": round(quantity, 6),
            "shadow_risk_usd": round(risk_usd, 2),
            "shadow_risk_pct": round(risk_usd / capital * 100, 4) if capital else 0,
            "shadow_cash_usd": round(quantity * entry, 2),
            "cluster_heat_before_pct": heat, "total_heat_before_pct": total,
            "capital_permission": "NONE", "real_capital_reserved": 0}


def _regular_session(now: datetime) -> bool:
    import exchange_calendars as xcals

    calendar = xcals.get_calendar("XNYS")
    return bool(calendar.is_open_on_minute(pd.Timestamp(now), ignore_breaks=True))


def completed_cash_daily_bars(bars: pd.DataFrame | None,
                              now: datetime) -> pd.DataFrame | None:
    """Exclude an in-progress daily candle from prospective structure/outcomes."""
    if bars is None or bars.empty:
        return bars
    import exchange_calendars as xcals

    calendar = xcals.get_calendar("XNYS")
    completed = []
    for stamp in bars.index:
        label = pd.Timestamp(pd.Timestamp(stamp).date())
        if (calendar.is_session(label)
                and calendar.session_close(label).to_pydatetime() <= now):
            completed.append(stamp)
    return bars.loc[completed]


def _fresh_quote(quote: Any, now: datetime, settings: dict[str, Any]) -> bool:
    stamp = _time(getattr(quote, "market_as_of", None))
    if not getattr(quote, "ok", False) or not getattr(quote, "price", None) or not stamp:
        return False
    if not getattr(quote, "source", None) or getattr(quote, "price_adjustment", None) not in {
            "current_split_basis", "split_and_dividend_adjusted"}:
        return False
    age_minutes = (now - stamp).total_seconds() / 60
    if age_minutes < -5:
        return False
    max_age = (float(settings.get("max_quote_age_minutes_rth", 30))
               if _regular_session(now) else
               float(settings.get("max_quote_age_hours_offsession", 96)) * 60)
    return age_minutes <= max_age


def _paper_observation_ready(quote: Any, now: datetime,
                             settings: dict[str, Any]) -> bool:
    return (_regular_session(now) and _fresh_quote(quote, now, settings)
            and getattr(quote, "source", None) == "alpaca_latest_trade"
            and getattr(quote, "market_session", None) == "regular_trade"
            and _regular_session(_time(getattr(quote, "market_as_of", None)) or now))


def _virtual_exit_quote_ready(cfg: Any, conn: Any, quote: Any,
                              now: datetime) -> bool:
    setup = _settings(cfg).get("setup") or {}
    return (_paper_observation_ready(quote, now, setup) if paper_pilot_active(cfg, conn)
            else _fresh_quote(quote, now, setup))


def _completed_daily_trigger(provider: Any, ticker: str, setup: Any,
                             now: datetime) -> tuple[bool, str, str | None]:
    """A price touch is insufficient: require a completed XNYS daily close."""
    import exchange_calendars as xcals

    bars = provider.get_ohlc_history(ticker, use_cache=True)
    if bars is None or bars.empty or "volume" not in bars:
        return False, "DAILY_TRIGGER_BAR_UNAVAILABLE", None
    calendar = xcals.get_calendar("XNYS")
    local_date = now.astimezone(ZoneInfo("America/New_York")).date()
    current_label = pd.Timestamp(local_date)
    if not calendar.is_session(current_label):
        return False, "OFF_EXCHANGE_SESSION", None
    expected_session = calendar.previous_session(current_label).date()
    created = _time(setup["created_at"])
    for stamp, bar in bars.sort_index().iloc[::-1].iterrows():
        session = pd.Timestamp(stamp).date()
        session_label = pd.Timestamp(session)
        if not calendar.is_session(session_label):
            continue
        completed_at = calendar.session_close(session_label).to_pydatetime()
        if completed_at > now:
            continue
        if session != expected_session:
            return False, "DAILY_TRIGGER_BAR_STALE", None
        if created and completed_at <= created:
            return False, "AWAITING_POST_SETUP_DAILY_CLOSE", None
        close = float(bar["close"])
        volume = float(bar["volume"])
        if not math.isfinite(close) or not math.isfinite(volume) or volume <= 0:
            return False, "DAILY_TRIGGER_BAR_INVALID", None
        if close < float(setup["trigger_price"]):
            return False, "DAILY_CLOSE_BELOW_TRIGGER", completed_at.isoformat()
        if close > float(setup["no_chase_price"]):
            return False, "DAILY_CLOSE_NO_CHASE", completed_at.isoformat()
        return True, "COMPLETED_DAILY_TRIGGER", completed_at.isoformat()
    return False, "DAILY_TRIGGER_BAR_UNAVAILABLE", None


def paper_execution_snapshot(cfg: Any, source: dict[str, Any], quote: Any,
                             event: dict[str, Any], now: datetime
                             ) -> tuple[dict[str, Any] | None, str]:
    """Verify a cash equity as a virtual observation, never a broker route."""
    candidate = source.get("candidate") or {}
    universe = (candidate.get("candidate_pack") or {}).get("universe") or {}
    ticker = str(candidate.get("ticker") or "").upper()
    if (not ticker or not candidate.get("issuer_id") or
            universe.get("security_type") != "equity" or
            universe.get("exchange") not in {"NYSE", "NASDAQ", "NYSE AMERICAN"}):
        return None, "CASH_EQUITY_IDENTITY_UNVERIFIED"
    if not _paper_observation_ready(quote, now, _settings(cfg).get("setup") or {}):
        return None, "CASH_OBSERVATION_UNVERIFIED"
    minimum = float((_settings(cfg).get("intake") or {}).get(
        "min_avg_dollar_volume_usd", 250000))
    liquidity = getattr(quote, "avg_dollar_volume", None)
    if liquidity is None or float(liquidity) < minimum:
        return None, "EXECUTION_LIQUIDITY_UNVERIFIED_OR_LOW"
    if not event.get("calendar_fresh"):
        return None, "EVENT_CALENDAR_UNVERIFIED"
    if not event.get("earnings_date_verified"):
        return None, "EARNINGS_DATE_UNRESOLVED"
    if not event.get("corporate_actions_source_ok"):
        return None, "CORPORATE_ACTION_SOURCE_UNVERIFIED"
    action = event.get("next_unmodeled_paper_action")
    if action and 0 <= int(action.get("days", -1)) <= int(
            (_settings(cfg).get("setup") or {}).get("horizon_days", 84)):
        return None, "UNMODELED_CORPORATE_ACTION_IN_HOLD_WINDOW"
    checked = _time(event.get("calendar_checked_at"))
    if checked is None or not 0 <= (now - checked).total_seconds() <= 86400:
        return None, "CORPORATE_ACTION_VERIFICATION_STALE"
    observed = _time(getattr(quote, "market_as_of", None))
    snapshot = {
        "status": "VERIFIED", "type": "UNDERLYING_EQUITY",
        "underlying": ticker, "issuer_id": candidate["issuer_id"],
        "exchange": universe["exchange"], "venue": "VIRTUAL_CASH_EQUITY_ONLY",
        "trading_hours": "XNYS", "source": quote.source,
        "market_as_of": observed.isoformat(),
        "liquidity_usd": float(liquidity),
        "liquidity_verified_at": observed.isoformat(),
        "corporate_actions_verified_at": checked.isoformat(),
        "broker_order_permission": "NONE",
    }
    return snapshot, "VERIFIED"


def event_context(cfg: Any, conn: Any, ticker: str, *,
                  now: datetime | None = None) -> dict[str, Any]:
    point = _now(now)
    lookahead = int((_settings(cfg).get("paper_pilot") or {}).get(
        "event_lookahead_days", 98))
    risk = event_calendar.risk_for_ticker(
        cfg, conn, ticker, "opportunity", now=point.astimezone(ZoneInfo("America/New_York")),
        lookahead_days=lookahead,
    )
    events = risk.get("events") or []
    earnings = sorted((event for event in events if event.get("event_type") == "earnings"
                       and not event.get("superseded_by_higher_confidence_calendar_fact")
                       and event.get("days") is not None and event["days"] >= 0),
                      key=lambda event: event["days"])
    milestones = sorted((event for event in events if event.get("event_type") != "earnings"
                         and event.get("days") is not None and event["days"] >= 0),
                        key=lambda event: event["days"])
    recent_material = sorted((event for event in events if event.get("event_type") != "earnings"
                              and event.get("days") is not None and -10 <= event["days"] < 0),
                             key=lambda event: event["days"], reverse=True)
    unmodeled_actions = sorted(
        (event for event in events if event.get("event_type") in UNMODELED_PAPER_ACTIONS
         and event.get("days") is not None and event["days"] >= 0),
        key=lambda event: event["days"],
    )
    # A recent failed fetch still updates calendar_checked. EIT needs a
    # successful earnings lookup, not merely a fresh attempt timestamp.
    calendar_ok = db.get_setting(conn, f"calendar_ok:{ticker.upper()}") == "1"
    return {"calendar_status": risk.get("calendar_status"),
            "calendar_fresh": bool(risk.get("calendar_fresh") and calendar_ok),
            "earnings_date_verified": bool(earnings),
            "calendar_source_ok": calendar_ok,
            "corporate_actions_source_ok": db.get_setting(
                conn, f"calendar_actions_ok:{ticker.upper()}") == "1",
            "calendar_checked_at": risk.get("calendar_checked_at"),
            "hard_block": bool(risk.get("hard_block")),
            "next_earnings": earnings[0] if earnings else None,
            "days_until_earnings": earnings[0]["days"] if earnings else None,
            "next_material_milestone": milestones[0] if milestones else None,
            "next_unmodeled_paper_action": (unmodeled_actions[0]
                                             if unmodeled_actions else None),
            "recent_material_event": recent_material[0] if recent_material else None,
            "hold_through_earnings": False, "hold_through_binary_event": False,
            "source": "event_calendar.risk_for_ticker"}


def refresh_eit_calendar(cfg: Any, conn: Any, *, now: datetime | None = None,
                         tickers: list[str] | None = None) -> dict[str, Any]:
    """Refresh only active EIT names through the existing bounded calendar."""
    point = _now(now)
    if tickers is None:
        tickers = [row[0] for row in conn.execute(
            """SELECT ticker FROM eit_candidates
               WHERE status IN ('VALIDATION_PENDING','VALIDATED_WATCH','ARMED',
                                'ENTRY_READY','OPEN','PARTIAL','EXIT_PENDING')
               ORDER BY updated_at DESC LIMIT 12"""
        )]
    names = list(dict.fromkeys(str(ticker).upper() for ticker in tickers if ticker))[:12]
    if not names:
        return {"status": "NO_CANDIDATES", "checked": 0, "tickers": []}
    outcome = event_calendar.refresh(cfg, conn, names, priority_tickers=names,
                                     now=point.astimezone(ZoneInfo("America/New_York")),
                                     lookahead_days=int((_settings(cfg).get(
                                         "paper_pilot") or {}).get("event_lookahead_days", 98)))
    return {**outcome, "tickers": names}


def construct_setup(cfg: Any, *, ticker: str, quote: Any,
                    bars: pd.DataFrame | None, event: dict[str, Any],
                    now: datetime | None = None) -> tuple[dict[str, Any] | None, str]:
    """Long structure first, then reward/risk against observed supply."""
    point = _now(now)
    policy = _settings(cfg).get("setup") or {}
    if str(policy.get("four_hour_policy", "OPTIONAL")).upper() != "OPTIONAL":
        return None, "UNSUPPORTED_4H_POLICY"
    if not _fresh_quote(quote, point, policy):
        return None, "QUOTE_UNVERIFIED"
    if bars is None or len(bars) < int(policy.get("min_history_bars", 60)):
        return None, "DAILY_HISTORY_INSUFFICIENT"
    frame = bars.copy().sort_index()
    frame = frame[pd.to_datetime(frame.index, utc=True) < pd.Timestamp(point)]
    if _regular_session(point):
        today_et = point.astimezone(ZoneInfo("America/New_York")).date()
        frame = frame[pd.to_datetime(frame.index).date < today_et]
    if len(frame) < int(policy.get("min_history_bars", 60)):
        return None, "CLOSED_BAR_HISTORY_INSUFFICIENT"
    last_bar = pd.to_datetime(frame.index[-1], utc=True)
    if (point.date() - last_bar.date()).days > 5:
        return None, "DAILY_HISTORY_STALE"
    if event.get("hard_block") or not event.get("calendar_fresh"):
        return None, "EVENT_CALENDAR_BLOCKED_OR_STALE"
    price = float(quote.price)
    close = frame["close"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    weekly_close = close.resample("W-FRI").last().dropna()
    if len(weekly_close) < 12:
        return None, "WEEKLY_HISTORY_INSUFFICIENT"
    weekly_ma10 = float(weekly_close.tail(10).mean())
    ma20 = float(close.tail(20).mean())
    ma50 = float(close.tail(50).mean())
    last20_high = float(high.tail(20).max())
    recent_low = float(low.tail(15).min())
    base_width = (last20_high - recent_low) / last20_high if last20_high else math.inf
    prior_close = float(close.iloc[-1])
    event_date = (event.get("recent_material_event") or {}).get("event_date")
    if event_date and 0 <= (point.date() - datetime.fromisoformat(event_date).date()).days <= 10:
        family = "POST_EVENT_CONTINUATION" if price >= ma20 else None
    elif price > ma50 and ma20 > ma50 and 0.93 * ma20 <= price <= 1.03 * ma20:
        family = "PULLBACK_IN_UPTREND"
    elif base_width < 0.15 and price <= 1.02 * last20_high and price > ma50:
        family = "BASE_BREAKOUT"
    elif prior_close < ma50 and price >= ma50 and price > ma20:
        family = "TREND_RECLAIM"
    else:
        family = None
    if not family:
        return None, "NO_SUPPORTED_STRUCTURE"
    if family in {"PULLBACK_IN_UPTREND", "BASE_BREAKOUT"} and price < weekly_ma10:
        return None, "WEEKLY_TREND_NOT_SUPPORTIVE"
    atr = float(getattr(quote, "atr", None) or 0)
    if atr <= 0:
        ranges = (high - low).tail(20)
        atr = float(ranges.mean())
    if atr <= 0:
        return None, "ATR_UNAVAILABLE"
    support = recent_low if family != "TREND_RECLAIM" else min(recent_low, ma50)
    stop = round(support - 0.15 * atr, 4)
    trigger = round(max(price, last20_high) if family == "BASE_BREAKOUT"
                    else max(price, ma20), 4)
    entry_low = round(max(stop + atr, trigger - 0.35 * atr), 4)
    entry_high = round(trigger + 0.15 * atr, 4)
    no_chase = round(trigger + 0.75 * atr, 4)
    risk = entry_high - stop
    if risk <= 0 or stop <= 0 or entry_low <= stop:
        return None, "NO_STRUCTURAL_RISK_ROOM"
    # Historical supply is an observed level, not a multiple of desired R.
    supply = sorted({float(x) for x in high.tail(252)
                     if float(x) > entry_high + 0.01 * atr})
    tp1 = next((x for x in supply if x >= entry_high + risk), None)
    tp2 = max(supply, default=None)
    if tp1 is None or tp2 is None or tp2 <= tp1:
        return None, "OPPOSING_SUPPLY_INSUFFICIENT"
    gross_rr = (tp2 - entry_high) / risk
    if gross_rr < float(policy.get("minimum_gross_rr", 2.5)):
        return None, "STRUCTURAL_REWARD_RISK_BELOW_FLOOR"
    expiry = point + timedelta(days=int(policy.get("expiry_days", 15)))
    earnings = event.get("next_earnings") or {}
    if earnings.get("event_date"):
        earnings_time = _time(earnings["event_date"] + "T00:00:00+00:00")
        if earnings_time and earnings_time <= expiry:
            expiry = earnings_time - timedelta(days=1)
    if expiry <= point:
        return None, "EARNINGS_WITHIN_SETUP_WINDOW"
    return {
        "ticker": ticker, "family": family,
        "horizon_days": int(policy.get("horizon_days", 84)),
        "reference_market_as_of": quote.market_as_of,
        "reference_price": price, "entry_low": entry_low,
        "entry_high": entry_high, "trigger_price": trigger,
        "no_chase_price": no_chase, "invalidation_price": stop,
        "stop_price": stop, "tp1": round(tp1, 4), "tp2": round(tp2, 4),
        "gross_rr": round(gross_rr, 3), "net_rr": None,
        "expiry_at": expiry.isoformat(),
        "earnings_date": earnings.get("event_date"),
        "hold_earnings": 0, "hold_binary_event": 0,
        "source": getattr(quote, "source", None),
        "closed_bar_as_of": last_bar.isoformat(),
        "quote_adjustment": getattr(quote, "price_adjustment", None),
        "closed_bars": [
            {"at": pd.Timestamp(stamp).isoformat(),
             **{field: float(bar[field]) for field in ("open", "high", "low", "close")
                if field in bar and pd.notna(bar[field])}}
            for stamp, bar in frame.tail(252).iterrows()
        ],
        "weekly_ma10": round(weekly_ma10, 4), "daily_ma20": round(ma20, 4),
        "daily_ma50": round(ma50, 4),
    }, "STRUCTURE_FOUND"


def _save_candidate(conn: Any, source: dict[str, Any], validation: dict[str, Any],
                    *, run_id: int | None, now: datetime,
                    decision_snapshot_id: int | None = None) -> tuple[int, str]:
    candidate = source["candidate"]
    symbol = candidate["ticker"]
    previous = conn.execute("SELECT id,status,source_as_of FROM eit_candidates WHERE ticker=?", (symbol,)).fetchone()
    status = ("VALIDATED_WATCH" if validation["status"] == "VALIDATED" else
              "INVALIDATED" if validation["status"] == "REJECTED" else
              "VALIDATION_PENDING")
    if previous and previous["status"] in {"ARMED", "ENTRY_READY", "OPEN", "PARTIAL"}:
        status = previous["status"]
    elif (previous and previous["status"] == "INVALIDATED" and status != "INVALIDATED"
          and (_time(candidate["updated_at"]) or now) <=
          (_time(previous["source_as_of"]) or now)):
        status = "INVALIDATED"
    elif previous and status != previous["status"] and status in TRANSITIONS.get(previous["status"], set()):
        _record_state(conn, symbol, previous["status"], status, "EIT validation", now=now)
    elif previous and status != previous["status"]:
        status = previous["status"]
    elif not previous:
        _record_state(conn, symbol, None, "RESEARCH_QUEUE", "EBD intake", now=now)
        _record_state(conn, symbol, "RESEARCH_QUEUE", status, "EIT validation", now=now)
    analyst = candidate.get("analyst_review") or {}
    clusters = classify_clusters(candidate)
    conn.execute(
        """INSERT INTO eit_candidates(ticker,issuer_id,ebd_candidate_id,ebd_run_id,
           ebd_version,ebd_thesis_fingerprint,source_as_of,intake_at,status,
           business_thesis,inflection_type,business_score,evidence_confidence,
           expectations_score,survivability_score,validation_json,risk_flags_json,
           clusters_json,updated_at,decision_snapshot_id)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(ticker) DO UPDATE SET
           ebd_candidate_id=excluded.ebd_candidate_id,ebd_run_id=excluded.ebd_run_id,
           ebd_version=excluded.ebd_version,
           ebd_thesis_fingerprint=excluded.ebd_thesis_fingerprint,
           source_as_of=excluded.source_as_of,status=excluded.status,
           business_thesis=excluded.business_thesis,
           inflection_type=excluded.inflection_type,business_score=excluded.business_score,
           evidence_confidence=excluded.evidence_confidence,
           expectations_score=excluded.expectations_score,
           survivability_score=excluded.survivability_score,
           validation_json=excluded.validation_json,risk_flags_json=excluded.risk_flags_json,
           clusters_json=excluded.clusters_json,updated_at=excluded.updated_at,
           decision_snapshot_id=COALESCE(excluded.decision_snapshot_id,
                                         eit_candidates.decision_snapshot_id)""",
        (symbol, candidate.get("issuer_id"), candidate["candidate_id"], run_id,
         (candidate.get("candidate_pack") or {}).get("version") or "UNKNOWN",
         candidate["thesis_fingerprint"], candidate["updated_at"], now.isoformat(),
         status, analyst.get("thesis"), analyst.get("idea_type"),
         candidate.get("business_discovery_score"), candidate.get("evidence_quality_score"),
         candidate.get("expectations_gap_score"), candidate.get("survivability_score"),
         _json(validation), _json(source.get("hard_blockers") or []),
         _json(clusters), now.isoformat(), decision_snapshot_id),
    )
    row = conn.execute("SELECT id FROM eit_candidates WHERE ticker=?", (symbol,)).fetchone()
    return int(row["id"]), status


def _record_rejection(cfg: Any, conn: Any, source: dict[str, Any],
                      reasons: list[str], now: datetime, *,
                      stage: str = "INTAKE", provider: Any | None = None) -> None:
    candidate = source.get("candidate") or {}
    if not candidate:
        return
    quote_data = (candidate.get("candidate_pack") or {}).get("quote") or {}
    quote = SimpleNamespace(**quote_data)
    verified = _fresh_quote(quote, now, _settings(cfg).get("setup") or {})
    if not verified and provider is not None:
        try:
            quote = provider.get_quote(candidate["ticker"], use_cache=False,
                                       include_metadata=False)
            verified = _fresh_quote(quote, now, _settings(cfg).get("setup") or {})
        except Exception:
            verified = False
    horizon = int((_settings(cfg).get("setup") or {}).get("horizon_days", 84))
    fingerprint = _fingerprint(candidate["ticker"], candidate.get("thesis_fingerprint"),
                               sorted(set(reasons)), stage,
                               (source.get("screening") or {}).get("run_id"))
    scores = {key: candidate.get(key) for key in (
        "business_discovery_score", "evidence_quality_score", "survivability_score",
        "expectations_gap_score", "expectations_gap_score_v2")}
    evidence = {"evidence_ids": candidate.get("evidence_ids") or [],
                "screening": source.get("screening"),
                "discovery_review": candidate.get("discovery_review"),
                "candidate_as_of": source.get("candidate_as_of")}
    conn.execute(
        """INSERT OR IGNORE INTO eit_rejections
           (fingerprint,ticker,ebd_candidate_id,thesis_fingerprint,reasons_json,
            observed_at,horizon_days,due_at,reference_price,reference_market_as_of,
            reference_source,price_adjustment,status,rejection_stage,source_run_id,
            ebd_version,evidence_json,scores_json,hard_blocker_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (fingerprint, candidate["ticker"], candidate.get("candidate_id"),
         candidate.get("thesis_fingerprint"), _json(reasons), now.isoformat(),
         horizon, (now + timedelta(days=horizon)).isoformat(),
         float(quote.price) if verified else None,
         quote.market_as_of if verified else None,
         quote.source if verified else None,
         quote.price_adjustment if verified else None,
         "PENDING" if verified else "BASELINE_UNVERIFIED", stage,
         (source.get("screening") or {}).get("run_id"),
         (candidate.get("candidate_pack") or {}).get("version"),
         _json(evidence), _json(scores), _json(source.get("hard_blockers") or [])),
    )
    row = conn.execute("SELECT id FROM eit_rejections WHERE fingerprint=?", (fingerprint,)).fetchone()
    for days in (14, 42, 84):
        conn.execute(
            """INSERT OR IGNORE INTO eit_rejection_observations
               (rejection_id,horizon_days,due_at) VALUES (?,?,?)""",
            (row["id"], days, (now + timedelta(days=days)).isoformat()),
        )


def _record_full_screen_rejections(cfg: Any, conn: Any, provider: Any,
                                   now: datetime) -> dict[str, int]:
    """Capture every DROP in the latest completed EBD full-run without replaying it."""
    row = conn.execute(
        """SELECT id,as_of,stats_json FROM emerging_discovery_runs
           WHERE stage='full' AND dry_run=0 AND status IN ('ok','degraded')
             AND as_of<=? ORDER BY as_of DESC,id DESC LIMIT 1""",
        (now.isoformat(),),
    ).fetchone()
    if not row:
        return {"screen_rejections": 0, "baseline_verified": 0}
    decisions = [item for item in (json.loads(row["stats_json"] or "{}")
                 .get("candidate_decisions") or []) if item.get("decision") == "DROP"
                 and item.get("ticker")]
    pending = [item for item in decisions if not conn.execute(
        "SELECT 1 FROM eit_rejections WHERE fingerprint=?",
        (_fingerprint("EBD_SCREEN", row["id"], item["ticker"]),),
    ).fetchone()]
    quotes = {}
    if pending and hasattr(provider, "get_quotes"):
        try:
            quotes = provider.get_quotes(
                [item["ticker"] for item in pending], use_cache=False,
                include_metadata=False, deadline_seconds=30)
        except Exception:
            quotes = {}
    verified_count = 0
    for item in pending:
        ticker = str(item["ticker"]).upper()
        quote = quotes.get(ticker)
        verified = quote is not None and _fresh_quote(
            quote, now, _settings(cfg).get("setup") or {})
        verified_count += int(bool(verified))
        fingerprint = _fingerprint("EBD_SCREEN", row["id"], ticker)
        reasons = [str(item.get("reason") or item.get("semantic_status") or "EBD_DROP")]
        conn.execute(
            """INSERT OR IGNORE INTO eit_rejections
               (fingerprint,ticker,reasons_json,observed_at,horizon_days,due_at,
                reference_price,reference_market_as_of,reference_source,
                price_adjustment,status,rejection_stage,source_run_id,
                evidence_json,scores_json,hard_blocker_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (fingerprint, ticker, _json(reasons), now.isoformat(), 84,
             (now + timedelta(days=84)).isoformat(),
             float(quote.price) if verified else None,
             quote.market_as_of if verified else None,
             quote.source if verified else None,
             quote.price_adjustment if verified else None,
             "PENDING" if verified else "BASELINE_UNVERIFIED",
             "EBD_SCREEN", row["id"],
             _json({"screening": item, "source_run_as_of": row["as_of"]}),
             _json({}), _json(reasons)),
        )
        rejection_id = conn.execute(
            "SELECT id FROM eit_rejections WHERE fingerprint=?", (fingerprint,)
        ).fetchone()["id"]
        for days in (14, 42, 84):
            conn.execute(
                """INSERT OR IGNORE INTO eit_rejection_observations
                   (rejection_id,horizon_days,due_at) VALUES (?,?,?)""",
                (rejection_id, days, (now + timedelta(days=days)).isoformat()),
            )
    return {"screen_rejections": len(pending), "baseline_verified": verified_count}


def _save_setup(cfg: Any, conn: Any, source: dict[str, Any], candidate_id: int,
                setup: dict[str, Any], event: dict[str, Any], regime: dict[str, Any],
                risk: dict[str, Any], *, now: datetime,
                decision_snapshot_id: int | None = None) -> int:
    ebd = source["candidate"]
    settings = _settings(cfg)
    setup_policy = settings.get("setup") or {}
    management = settings.get("winner_management") or {}
    pilot_active = paper_pilot_active(cfg, conn)
    paper_version = ((settings.get("paper_pilot") or {}).get("version")
                     if pilot_active else None)
    paper_manifest_hash = None
    if pilot_active:
        from services.eit_paper_pilot import latest_activation
        paper_manifest_hash = latest_activation(conn)["manifest_hash"]
    fingerprint = _fingerprint(ebd["ticker"], ebd["thesis_fingerprint"],
                               setup["family"], setup["reference_market_as_of"],
                               setup["trigger_price"], setup["stop_price"])
    existing = conn.execute("SELECT id FROM eit_setups WHERE fingerprint=?", (fingerprint,)).fetchone()
    if existing:
        return int(existing["id"])
    fields = ["candidate_id", "fingerprint", "eit_version", "ebd_version",
              "source_ebd_candidate_id", "source_ebd_run_id", "source_thesis_fingerprint",
              "setup_policy_version", "regime_version", "family", "horizon_days",
              "created_at", "reference_market_as_of", "reference_price", "entry_low",
              "entry_high", "trigger_price", "no_chase_price", "invalidation_price",
              "stop_price", "tp1", "tp2", "gross_rr", "net_rr", "expiry_at",
              "earnings_date", "event_json", "hold_earnings", "hold_binary_event",
              "regime", "regime_multiplier", "planned_risk_pct", "planned_risk_usd",
              "planned_quantity", "planned_cash_usd", "cluster_heat_json", "status",
              "decision_snapshot_id", "technical_source_json", "cluster_snapshot_json",
              "execution_json", "data_quality_state"]
    values = [candidate_id, fingerprint, VERSION,
              (ebd.get("candidate_pack") or {}).get("version") or "UNKNOWN",
              ebd["candidate_id"], (source.get("screening") or {}).get("run_id"),
              ebd["thesis_fingerprint"], setup_policy.get("policy_version", "eit-structure-v0.1"),
              regime["version"], setup["family"], setup["horizon_days"], now.isoformat(),
              setup["reference_market_as_of"], setup["reference_price"],
              setup["entry_low"], setup["entry_high"], setup["trigger_price"],
              setup["no_chase_price"], setup["invalidation_price"], setup["stop_price"],
              setup["tp1"], setup["tp2"], setup["gross_rr"], setup["net_rr"],
              setup["expiry_at"], setup["earnings_date"], _json(event), 0, 0,
              regime["state"], regime["multiplier"], risk["shadow_risk_pct"],
              risk["shadow_risk_usd"], risk["shadow_quantity"], risk["shadow_cash_usd"],
              _json(risk), "ARMED", decision_snapshot_id,
              _json({"source": setup.get("source"), "market_as_of": setup["reference_market_as_of"],
                     "reference_price": setup["reference_price"],
                     "closed_bar_as_of": setup.get("closed_bar_as_of"),
                     "paper_policy_version": paper_version,
                     "paper_manifest_hash": paper_manifest_hash,
                     "setup": setup}),
              _json(classify_clusters(ebd)),
              _json({"type": "UNDERLYING_SHADOW_ONLY", "underlying": ebd["ticker"],
                     "status": "UNVERIFIED"}), regime.get("data_quality", "UNKNOWN")]
    cursor = conn.execute(
        f"INSERT INTO eit_setups({','.join(fields)}) VALUES ({','.join('?' for _ in fields)})",
        values,
    )
    setup_id = int(cursor.lastrowid)
    for policy in ("A", "B"):
        conn.execute(
            "INSERT INTO eit_policy_trials(setup_id,policy,policy_version) VALUES (?,?,?)",
            (setup_id, policy, management.get("version", "eit-winners-v0.1")),
        )
    _record_state(conn, ebd["ticker"], "VALIDATED_WATCH", "ARMED",
                  "prospective structure frozen", setup_id=setup_id, now=now)
    conn.execute("UPDATE eit_candidates SET status='ARMED',updated_at=? WHERE id=?",
                 (now.isoformat(), candidate_id))
    return setup_id


def _begin_run(conn: Any, kind: str, now: datetime) -> int:
    cursor = conn.execute(
        "INSERT INTO eit_runs(kind,started_at,status) VALUES (?,?,'RUNNING')",
        (kind, now.isoformat()),
    )
    conn.commit()
    return int(cursor.lastrowid)


def _finish_run(conn: Any, run_id: int, status: str, details: dict[str, Any]) -> None:
    conn.execute(
        "UPDATE eit_runs SET completed_at=?,status=?,details_json=? WHERE id=?",
        (_now().isoformat(), status, _json(details), run_id),
    )
    conn.commit()


def run_intake(cfg: Any, conn: Any, *, provider: Any | None = None,
               tickers: list[str] | None = None,
               now: datetime | None = None) -> dict[str, Any]:
    point = _now(now)
    if not _settings(cfg).get("enabled", False):
        return {"status": "DISABLED", "automatic_trades": 0}
    run_id = _begin_run(conn, "INTAKE", point)
    policy = _settings(cfg)
    intake = policy.get("intake") or {}
    maximum = int(intake.get("max_candidates_per_run", 12))
    full_screen_capture = tickers is None
    source_pool_count = None
    if tickers is None:
        cutoff = (point - timedelta(days=int(intake.get("max_source_age_days", 14)))).isoformat()
        source_pool_count = conn.execute(
            "SELECT COUNT(*) FROM emerging_candidates WHERE updated_at>=?",
            (cutoff,),
        ).fetchone()[0]
        tickers = [row["ticker"] for row in conn.execute(
            """SELECT ticker FROM emerging_candidates
               WHERE updated_at>=? ORDER BY updated_at DESC LIMIT ?""",
            (cutoff, maximum * 4),
        )]
    ranked_tickers = list(dict.fromkeys(symbol.upper() for symbol in tickers))
    capacity_deferred = [{"ticker": symbol, "reason": "CAPACITY_EIT_INTAKE_LIMIT"}
                         for symbol in ranked_tickers[maximum:]]
    tickers = ranked_tickers[:maximum]
    provider = provider or PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
    results = []
    research_sources = []
    try:
        regime = regime_state(conn, cfg, now=point)
        for symbol in tickers:
            source = emerging_current_state.get_current_ebd_candidate_state(
                conn, symbol, now=point,
                max_age_days=int(intake.get("max_source_age_days", 14)),
            )
            research_sources.append(source)
            accepted, reasons = intake_policy(cfg, source)
            snapshot_id = eit_shadow.freeze_decision(
                conn, run_id=run_id, source=source, validation=None,
                regime=regime, eit_version=VERSION, now=point)
            item: dict[str, Any] = {"ticker": symbol, "source_state": source["state"],
                                    "intake_reasons": reasons, "setup_id": None}
            if not accepted:
                item["status"] = "REJECTED_INTAKE"
                prior = conn.execute(
                    "SELECT status FROM eit_candidates WHERE ticker=?", (symbol,)
                ).fetchone()
                grounded_no = (source.get("candidate") and
                               ((source["candidate"].get("discovery_review") or {}).get(
                                   "grounding") or {}).get("status") == "PASS" and
                               (source["candidate"].get("discovery_review") or {}).get(
                                   "business_change") == "NO")
                if prior and prior["status"] in {"VALIDATION_PENDING", "VALIDATED_WATCH", "INVALIDATED"} and (
                        grounded_no or "EBD_DECISION_NOT_RESEARCHABLE" in reasons or
                        "BUSINESS_DISCOVERY_SCORE_BELOW_FLOOR" in reasons or
                        source.get("state") == "SUPERSEDED_DROP"):
                    validation = validate_inflection(source)
                    if grounded_no:
                        validation["research_decision"] = "REJECTED"
                        validation["blocker_type"] = "BUSINESS_CHANGE_NOT_CONFIRMED"
                        validation["next_review_condition"] = (
                            "NEW_QUARTERLY_PRIMARY_EVIDENCE_OF_BUSINESS_CHANGE")
                    else:
                        validation["research_decision"] = "REJECTED"
                        validation["blocker_type"] = "EIT_INTAKE_NO_LONGER_ELIGIBLE"
                        validation["next_review_condition"] = "NEW_AUTHORITATIVE_EBD_DECISION"
                    if prior["status"] != "INVALIDATED":
                        _record_state(conn, symbol, prior["status"], "INVALIDATED",
                                      validation["blocker_type"], now=point)
                    conn.execute(
                        """UPDATE eit_candidates SET status='INVALIDATED', validation_json=?,
                           source_as_of=?, business_score=?, evidence_confidence=?,
                           survivability_score=?, decision_snapshot_id=?, updated_at=?
                           WHERE ticker=?""",
                        (_json(validation), source["candidate"]["updated_at"],
                         source["candidate"].get("business_discovery_score"),
                         source["candidate"].get("evidence_quality_score"),
                         source["candidate"].get("survivability_score"),
                         snapshot_id, point.isoformat(), symbol),
                    )
                    item["status"] = "INVALIDATED"
                    item["research_decision"] = "REJECTED"
                    item["blocker_type"] = validation["blocker_type"]
                _record_rejection(cfg, conn, source, reasons, point, provider=provider)
                results.append(item)
                continue
            validation = validate_inflection(source)
            snapshot_id = eit_shadow.freeze_decision(
                conn, run_id=run_id, source=source, validation=validation,
                regime=regime, eit_version=VERSION, now=point)
            item["validation_status"] = validation["status"]
            item["validation_gaps"] = validation["missing"]
            candidate_id, state = _save_candidate(
                conn, source, validation,
                run_id=(source.get("screening") or {}).get("run_id"), now=point,
                decision_snapshot_id=snapshot_id,
            )
            item["status"] = state
            item["research_decision"] = validation["research_decision"]
            item["blocker_type"] = validation["blocker_type"]
            item["next_review_condition"] = validation["next_review_condition"]
            if validation["status"] == "REJECTED":
                _record_rejection(cfg, conn, source,
                                  [validation["blocker_type"]], point,
                                  stage="VALIDATION", provider=provider)
            if validation["status"] != "VALIDATED":
                results.append(item)
                continue
            if paper_policy_mismatch(cfg, conn):
                item["setup_reason"] = "PAPER_POLICY_MISMATCH"
                results.append(item)
                continue
            existing = conn.execute(
                """SELECT id FROM eit_setups WHERE candidate_id=?
                   AND status IN ('ARMED','ENTRY_READY','OPEN','PARTIAL') LIMIT 1""",
                (candidate_id,),
            ).fetchone()
            if existing:
                item["setup_id"] = existing["id"]
                results.append(item)
                continue
            if regime["multiplier"] <= 0:
                item["setup_reason"] = ("DATA_BLOCKED" if regime["state"] == "DATA_BLOCKED"
                                        else "REGIME_BLOCKED")
                results.append(item)
                continue
            quote = provider.get_quote(symbol, use_cache=False, include_metadata=False)
            bars = provider.get_ohlc_history(symbol, use_cache=True)
            if paper_pilot_active(cfg, conn):
                bars = completed_cash_daily_bars(bars, point)
            refresh_eit_calendar(cfg, conn, now=point, tickers=[symbol])
            event = event_context(cfg, conn, symbol, now=point)
            setup, reason = construct_setup(
                cfg, ticker=symbol, quote=quote, bars=bars, event=event, now=point
            )
            item["setup_reason"] = reason
            if setup:
                clusters = classify_clusters(source["candidate"])
                risk = risk_plan(cfg, conn, entry=setup["entry_high"],
                                 stop=setup["stop_price"], clusters=clusters,
                                 regime=regime)
                if risk["shadow_quantity"] > 0:
                    item["setup_id"] = _save_setup(
                        cfg, conn, source, candidate_id, setup, event, regime, risk,
                        now=point, decision_snapshot_id=snapshot_id,
                    )
                    item["status"] = "ARMED"
                else:
                    item["setup_reason"] = "SHADOW_HEAT_OR_REGIME_LIMIT"
            results.append(item)
        screen_ledger = (_record_full_screen_rejections(cfg, conn, provider, point)
                         if full_screen_capture else None)
        conn.commit()
        from services import eit_research_operational
        try:
            research_classification = (eit_research_operational.record_batch(
                Path(cfg.db_path).with_name("eit_research_operational.db"),
                research_sources, observed_at=point,
            ) if getattr(cfg, "db_path", None) else {"status": "NO_SIDECAR_PATH"})
        except (OSError, ValueError, sqlite3.Error) as exc:
            research_classification = {"status": "ERROR", "error": str(exc)[:300]}
        output = {"status": "PAPER_POLICY_MISMATCH" if paper_policy_mismatch(cfg, conn)
                  else "OK", "version": VERSION, "run_id": run_id,
                  "as_of": point.isoformat(), "regime": regime,
                  "paper_pilot_active": paper_pilot_active(cfg, conn),
                  "policy_fingerprint": _fingerprint(policy),
                  "policy_snapshot": policy,
                  "source_pool_count": source_pool_count,
                  "capacity_deferred": capacity_deferred,
                  "capacity_unenumerated_count": max(
                      (source_pool_count or 0) - len(ranked_tickers), 0),
                  "screen_rejection_ledger": screen_ledger,
                  "research_classification": research_classification,
                  "candidates": results, "automatic_trades": 0,
                  "capital_permission": "NONE", "telegram_sends": 0}
        _finish_run(conn, run_id, "OK", output)
        return output
    except Exception as exc:
        conn.rollback()
        _finish_run(conn, run_id, "ERROR", {"error": str(exc)})
        raise


def _cancel_setup(conn: Any, setup: Any, reason: str, now: datetime,
                  *, target: str = "CANCELLED") -> None:
    if setup["status"] not in {"ARMED", "ENTRY_READY"}:
        return
    _record_state(conn, setup["ticker"], setup["status"], target,
                  reason, setup_id=setup["id"], now=now)
    conn.execute(
        "UPDATE eit_setups SET status=?,invalidated_at=? WHERE id=?",
        (target, now.isoformat(), setup["id"]),
    )
    conn.execute(
        "UPDATE eit_policy_trials SET status=?,resolved_at=?,outcome_type=? WHERE setup_id=? AND status='ARMED'",
        (target, now.isoformat(), reason, setup["id"]),
    )
    conn.execute(
        "UPDATE eit_candidates SET status=?,updated_at=? WHERE id=?",
        (target, now.isoformat(), setup["candidate_id"]),
    )
    conn.execute(
        """UPDATE eit_shadow_positions SET status='CANCELLED',close_reason=?
           WHERE setup_id=? AND status='PENDING_FILL'""",
        (reason, setup["id"]),
    )


def _trial_on_daily_bars(cfg: Any, conn: Any, setup: Any,
                         bars: pd.DataFrame | None, now: datetime) -> None:
    if paper_pilot_active(cfg, conn):
        bars = completed_cash_daily_bars(bars, now)
    if bars is None or bars.empty:
        return
    management = _settings(cfg).get("winner_management") or {}
    entry_at = _time(setup["activated_at"])
    if not entry_at:
        return
    frame = bars.copy().sort_index()
    frame.index = pd.to_datetime(frame.index, utc=True)
    # A bar containing activation is ambiguous; only subsequent sessions count.
    frame = frame[frame.index.date > entry_at.date()]
    if frame.empty:
        return
    paper_active = paper_pilot_active(cfg, conn)
    horizon_at = entry_at + timedelta(days=int(setup["horizon_days"]))
    for trial in conn.execute(
        "SELECT * FROM eit_policy_trials WHERE setup_id=? AND status='OPEN'",
        (setup["id"],),
    ):
        entry = float(trial["virtual_entry_price"])
        unit_r = entry - float(setup["stop_price"])
        if unit_r <= 0:
            continue
        stop = max(float(setup["stop_price"]), float(trial["trail_stop"] or 0))
        mfe = float(trial["mfe_r"] or 0)
        mae = float(trial["mae_r"] or 0)
        partial = float(trial["partial_realized_r"] or 0)
        remaining = float(trial["remaining_fraction"])
        peak = float(trial["peak_r"] or 0)
        milestones = {1: trial["time_to_1r_at"], 2: trial["time_to_2r_at"],
                      3: trial["time_to_3r_at"]}
        last_done = _time(trial["resolved_at"])
        for stamp, bar in frame.iterrows():
            if last_done and stamp.to_pydatetime() <= last_done:
                continue
            high, low = float(bar["high"]), float(bar["low"])
            mae = min(mae, (low - entry) / unit_r)
            # OHLC gives no event ordering: stop wins on ambiguous bars.
            if low <= stop:
                if "open" not in bar or pd.isna(bar["open"]):
                    continue
                gap_open = float(bar["open"])
                exit_price = min(stop, gap_open)
                shadow = conn.execute(
                    "SELECT slippage_bps FROM eit_shadow_positions WHERE setup_id=?",
                    (setup["id"],),
                ).fetchone()
                bps = float(shadow["slippage_bps"]) if shadow else 0.0
                exit_price *= 1 - bps / 10000
                final = partial + remaining * ((exit_price - entry) / unit_r)
                exit_type = ("PRICE_INVALIDATION" if stop <= float(setup["stop_price"])
                             else "TRAILING_EXIT")
                conn.execute(
                    """UPDATE eit_policy_trials SET status='CLOSED',mfe_r=?,mae_r=?,
                       final_r=?,resolved_at=?,outcome_type=?,peak_r=?,giveback_r=?,
                       time_to_1r_at=?,time_to_2r_at=?,time_to_3r_at=?
                       WHERE setup_id=? AND policy=?""",
                    (mfe, mae, final, stamp.isoformat(), exit_type, peak,
                     max(0, peak - final), milestones[1], milestones[2], milestones[3],
                     setup["id"], trial["policy"]),
                )
                conn.execute(
                    """INSERT OR IGNORE INTO eit_outcomes
                       (setup_id,policy,outcome_type,result_r,mfe_r,mae_r,recorded_at)
                       VALUES (?,?,?,?,?,?,?)""",
                    (setup["id"], trial["policy"], exit_type, final, mfe, mae,
                     stamp.isoformat()),
                )
                break
            bar_peak = (high - entry) / unit_r
            mfe = max(mfe, bar_peak)
            peak = max(peak, bar_peak)
            for level in milestones:
                if milestones[level] is None and bar_peak >= level:
                    milestones[level] = stamp.isoformat()
            if trial["policy"] == "B" and remaining == 1 and high >= entry + unit_r * float(
                    management.get("policy_b_partial_at_r", 2)):
                fraction = float(management.get("policy_b_partial_fraction", 0.25))
                partial = fraction * float(management.get("policy_b_partial_at_r", 2))
                remaining = 1 - fraction
            lookback = int(management.get("trailing_lookback_days", 20))
            prior = frame.loc[frame.index < stamp].tail(lookback)
            if len(prior) >= lookback:
                stop = max(stop, float(prior["low"].min()))
            conn.execute(
                """UPDATE eit_policy_trials SET mfe_r=?,mae_r=?,partial_realized_r=?,
                   remaining_fraction=?,trail_stop=?,resolved_at=?,peak_r=?,
                   time_to_1r_at=?,time_to_2r_at=?,time_to_3r_at=?
                   WHERE setup_id=? AND policy=?""",
                (mfe, mae, partial, remaining, stop, stamp.isoformat(), peak,
                 milestones[1], milestones[2], milestones[3],
                 setup["id"], trial["policy"]),
            )
            if paper_active and stamp.date() >= horizon_at.date() and mfe < 3:
                import exchange_calendars as xcals

                closed_at = xcals.get_calendar("XNYS").session_close(
                    pd.Timestamp(stamp.date())).to_pydatetime().isoformat()
                final = partial + remaining * ((float(bar["close"]) - entry) / unit_r)
                conn.execute(
                    """UPDATE eit_policy_trials SET status='CLOSED',final_r=?,
                       resolved_at=?,outcome_type='TIME_STOP',giveback_r=?
                       WHERE setup_id=? AND policy=?""",
                    (final, closed_at, max(0, peak - final), setup["id"], trial["policy"]),
                )
                conn.execute(
                    """INSERT OR IGNORE INTO eit_outcomes
                       (setup_id,policy,outcome_type,result_r,mfe_r,mae_r,recorded_at)
                       VALUES (?,?,'TIME_STOP',?,?,?,?)""",
                    (setup["id"], trial["policy"], final, mfe, mae, closed_at),
                )
                break
        still_open = conn.execute(
            "SELECT status FROM eit_policy_trials WHERE setup_id=? AND policy=?",
            (setup["id"], trial["policy"]),
        ).fetchone()["status"] == "OPEN"
        if (not paper_active and still_open and now >= horizon_at and mfe < 3
                and (now.date() - frame.index[-1].date()).days <= 5):
            last = frame.iloc[-1]
            exit_price = float(last["close"])
            final = partial + remaining * ((exit_price - entry) / unit_r)
            conn.execute(
                """UPDATE eit_policy_trials SET status='CLOSED',final_r=?,
                   resolved_at=?,outcome_type='TIME_STOP',giveback_r=?
                   WHERE setup_id=? AND policy=?""",
                (final, now.isoformat(), max(0, peak - final), setup["id"], trial["policy"]),
            )
            conn.execute(
                """INSERT OR IGNORE INTO eit_outcomes
                   (setup_id,policy,outcome_type,result_r,mfe_r,mae_r,recorded_at)
                   VALUES (?,?,'TIME_STOP',?,?,?,?)""",
                (setup["id"], trial["policy"], final, mfe, mae, now.isoformat()),
            )


def _resolve_virtual_event_exit(conn: Any, setup: Any, quote: Any,
                                now: datetime, outcome_type: str) -> bool:
    shadow = conn.execute(
        "SELECT slippage_bps FROM eit_shadow_positions WHERE setup_id=?", (setup["id"],)
    ).fetchone()
    bps = float(shadow["slippage_bps"]) if shadow else 0.0
    price = float(quote.price) * (1 - bps / 10000)
    resolved = False
    for trial in conn.execute(
        "SELECT * FROM eit_policy_trials WHERE setup_id=? AND status='OPEN'",
        (setup["id"],),
    ):
        entry = float(trial["virtual_entry_price"])
        unit_r = entry - float(setup["stop_price"])
        if unit_r <= 0:
            continue
        final = (float(trial["partial_realized_r"])
                 + float(trial["remaining_fraction"]) * ((price - entry) / unit_r))
        conn.execute(
            """UPDATE eit_policy_trials SET status='CLOSED',final_r=?,
               resolved_at=?,outcome_type=?,giveback_r=?
               WHERE setup_id=? AND policy=?""",
            (final, now.isoformat(), outcome_type,
             max(0, float(trial["peak_r"] or 0) - final), setup["id"], trial["policy"]),
        )
        conn.execute(
            """INSERT OR IGNORE INTO eit_outcomes
               (setup_id,policy,outcome_type,result_r,mfe_r,mae_r,recorded_at)
               VALUES (?,?,?,?,?,?,?)""",
            (setup["id"], trial["policy"], outcome_type, final,
             trial["mfe_r"], trial["mae_r"],
             now.isoformat()),
        )
        resolved = True
    if resolved:
        eit_shadow.sync_shadow_close(conn, setup["id"], now)
    return resolved


def _request_manual_exit(conn: Any, setup: Any, now: datetime, reason: str) -> None:
    if setup["status"] not in {"OPEN", "PARTIAL"}:
        return
    _record_state(conn, setup["ticker"], setup["status"], "EXIT_PENDING",
                  reason, setup_id=setup["id"], now=now)
    conn.execute("UPDATE eit_setups SET status='EXIT_PENDING' WHERE id=?", (setup["id"],))
    conn.execute("UPDATE eit_candidates SET status='EXIT_PENDING' WHERE id=?",
                 (setup["candidate_id"],))


def run_watch_review(cfg: Any, conn: Any, *, provider: Any | None = None,
                     now: datetime | None = None,
                     armed_only: bool = False) -> dict[str, Any]:
    point = _now(now)
    run_id = _begin_run(conn, "ARMED_MONITOR" if armed_only else "DAILY_REVIEW", point)
    provider = provider or PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
    result: list[dict[str, Any]] = []
    try:
        regime = regime_state(conn, cfg, now=point)
        rows = conn.execute(
            """SELECT s.*,c.ticker,c.clusters_json,c.ebd_candidate_id
               FROM eit_setups s JOIN eit_candidates c ON c.id=s.candidate_id
               WHERE s.status IN ('ARMED','ENTRY_READY','OPEN','PARTIAL','EXIT_PENDING')
                  OR EXISTS (SELECT 1 FROM eit_policy_trials t
                             WHERE t.setup_id=s.id AND t.status='OPEN')
               ORDER BY s.id"""
        ).fetchall()
        frozen_mismatch = paper_policy_mismatch(cfg, conn)
        for setup in rows:
            ticker = setup["ticker"]
            item = {"ticker": ticker, "setup_id": setup["id"], "status": setup["status"]}
            if frozen_mismatch:
                item["review_flag"] = "PAPER_POLICY_MISMATCH"
                result.append(item)
                continue
            if setup["status"] in TERMINAL:
                if not armed_only:
                    if setup["status"] == "INVALIDATED":
                        quote = provider.get_quote(ticker, use_cache=False, include_metadata=False)
                        if _virtual_exit_quote_ready(cfg, conn, quote, point):
                            _resolve_virtual_event_exit(
                                conn, setup, quote, point, "THESIS_INVALIDATION")
                        else:
                            item["review_flag"] = "THESIS_EXIT_PRICE_UNVERIFIED"
                    else:
                        bars = provider.get_ohlc_history(ticker, use_cache=False)
                        _trial_on_daily_bars(cfg, conn, setup, bars, point)
                result.append(item)
                continue
            current = emerging_current_state.get_current_ebd_candidate_state(conn, ticker, now=point)
            if current["state"] in {"SUPERSEDED_DROP", "DROPPED"}:
                if setup["status"] in {"ARMED", "ENTRY_READY"}:
                    shadow_open = conn.execute(
                        "SELECT 1 FROM eit_shadow_positions WHERE setup_id=? AND status='OPEN'",
                        (setup["id"],),
                    ).fetchone()
                    if shadow_open:
                        quote = provider.get_quote(ticker, use_cache=False, include_metadata=False)
                        if _virtual_exit_quote_ready(cfg, conn, quote, point):
                            _resolve_virtual_event_exit(conn, setup, quote, point,
                                                        "THESIS_INVALIDATION")
                        else:
                            item["review_flag"] = "DATA_BLOCKED_THESIS_EXIT"
                    _cancel_setup(conn, setup, "new EBD rejection", point, target="INVALIDATED")
                    item["status"] = "INVALIDATED"
                else:
                    quote = provider.get_quote(ticker, use_cache=False, include_metadata=False)
                    if _virtual_exit_quote_ready(cfg, conn, quote, point):
                        _resolve_virtual_event_exit(
                            conn, setup, quote, point, "THESIS_INVALIDATION")
                    _request_manual_exit(conn, setup, point, "EBD thesis rejected")
                    item["status"] = "EXIT_PENDING"
                    item["review_flag"] = "THESIS_INVALIDATION_REQUIRES_USER_EXIT"
                result.append(item)
                continue
            validation = validate_inflection(current)
            if validation["status"] != "VALIDATED" and setup["status"] in {"ARMED", "ENTRY_READY"}:
                shadow_open = conn.execute(
                    "SELECT 1 FROM eit_shadow_positions WHERE setup_id=? AND status='OPEN'",
                    (setup["id"],),
                ).fetchone()
                if shadow_open:
                    quote = provider.get_quote(ticker, use_cache=False, include_metadata=False)
                    if _virtual_exit_quote_ready(cfg, conn, quote, point):
                        _resolve_virtual_event_exit(conn, setup, quote, point,
                                                    "THESIS_INVALIDATION")
                    else:
                        item["review_flag"] = "DATA_BLOCKED_THESIS_EXIT"
                _cancel_setup(conn, setup, "business thesis no longer validated", point,
                              target="INVALIDATED")
                item["status"] = "INVALIDATED"
                result.append(item)
                continue
            if validation["status"] != "VALIDATED" and setup["status"] in {"OPEN", "PARTIAL"}:
                quote = provider.get_quote(ticker, use_cache=False, include_metadata=False)
                if _virtual_exit_quote_ready(cfg, conn, quote, point):
                    _resolve_virtual_event_exit(
                        conn, setup, quote, point, "THESIS_INVALIDATION")
                _request_manual_exit(conn, setup, point, "business thesis unverified")
                item["status"] = "EXIT_PENDING"
                item["review_flag"] = "THESIS_INVALIDATION_REQUIRES_USER_EXIT"
                result.append(item)
                continue
            if setup["status"] in {"ARMED", "ENTRY_READY"} and point >= _time(setup["expiry_at"]):
                _cancel_setup(conn, setup, "prospective setup expired", point, target="EXPIRED")
                item["status"] = "EXPIRED"
                if not armed_only:
                    bars = provider.get_ohlc_history(ticker, use_cache=False)
                    _trial_on_daily_bars(cfg, conn, setup, bars, point)
                result.append(item)
                continue
            if (armed_only and setup["status"] != "ARMED" and not conn.execute(
                    "SELECT 1 FROM eit_shadow_positions WHERE setup_id=? AND status IN ('PENDING_FILL','OPEN')",
                    (setup["id"],)).fetchone()):
                continue
            quote = provider.get_quote(ticker, use_cache=False, include_metadata=False)
            if not _fresh_quote(quote, point, _settings(cfg).get("setup") or {}):
                item["review_flag"] = "DATA_BLOCKED_QUOTE_UNVERIFIED"
                result.append(item)
                continue
            price = float(quote.price)
            observed = _time(quote.market_as_of)
            shadow = conn.execute(
                "SELECT * FROM eit_shadow_positions WHERE setup_id=?", (setup["id"],)
            ).fetchone()
            if (shadow and shadow["status"] == "OPEN" and paper_pilot_active(cfg, conn)
                    and not _paper_observation_ready(
                        quote, point, _settings(cfg).get("setup") or {})):
                item["review_flag"] = "AWAITING_EXECUTABLE_CASH_OBSERVATION"
                result.append(item)
                continue
            if shadow and shadow["status"] == "PENDING_FILL" and observed:
                paper_active = paper_pilot_active(cfg, conn)
                risk_cap = None
                blocked = None
                if paper_active:
                    if not _paper_observation_ready(
                            quote, point, _settings(cfg).get("setup") or {}):
                        blocked = "AWAITING_EXECUTABLE_CASH_OBSERVATION"
                    elif regime["multiplier"] <= 0:
                        blocked = "REGIME_OR_DATA_BLOCKED"
                    else:
                        event = event_context(cfg, conn, ticker, now=point)
                        if not event["calendar_fresh"] or event["hard_block"]:
                            blocked = "EVENT_CALENDAR_BLOCKED_OR_STALE"
                        elif (event["days_until_earnings"] is not None
                              and event["days_until_earnings"] <= 1):
                            blocked = "EARNINGS_IMMINENT"
                        else:
                            execution, reason = paper_execution_snapshot(
                                cfg, current, quote, event, point)
                            allowed, gate_reason = eit_shadow.execution_gate(
                                execution, ticker, point)
                            if not allowed:
                                blocked = reason if execution is None else gate_reason
                            elif price <= float(setup["stop_price"]):
                                blocked = "GAP_THROUGH_STRUCTURAL_STOP"
                            else:
                                slippage = float(shadow["slippage_bps"] or 0)
                                planned_fill = price * (1 + slippage / 10000)
                                risk = risk_plan(
                                    cfg, conn, entry=planned_fill,
                                    stop=float(setup["stop_price"]),
                                    clusters=json.loads(setup["clusters_json"] or "[]")
                                    if "clusters_json" in setup.keys() else
                                    json.loads(setup["cluster_snapshot_json"] or "[]"),
                                    regime=regime,
                                )
                                risk_cap = risk["shadow_risk_usd"]
                                if risk_cap <= 0:
                                    blocked = "SHADOW_PORTFOLIO_HEAT_BLOCKED"
                if blocked:
                    item["shadow_fill"] = blocked
                else:
                    capital = float(_settings(cfg).get("shadow_reference_capital_usd") or 0)
                    item["shadow_fill"] = eit_shadow.fill_on_next_observation(
                        conn, setup, quote, observed, capital=capital,
                        cash_available=eit_shadow.available_cash(conn, capital),
                        risk_cap_usd=risk_cap)
                shadow = conn.execute(
                    "SELECT * FROM eit_shadow_positions WHERE setup_id=?", (setup["id"],)
                ).fetchone()
            if shadow and shadow["status"] == "OPEN" and observed:
                if paper_pilot_active(cfg, conn):
                    action = event_context(cfg, conn, ticker, now=point).get(
                        "next_unmodeled_paper_action")
                    if action and 0 <= action["days"] <= 3:
                        _resolve_virtual_event_exit(conn, setup, quote, point,
                                                    "CORPORATE_ACTION_EXIT")
                        item["shadow_exit"] = "CORPORATE_ACTION_EXIT"
                        result.append(item)
                        continue
                conn.execute(
                    "UPDATE eit_shadow_positions SET last_mark=?,last_mark_at=? WHERE setup_id=?",
                    (price, observed.isoformat(), setup["id"]),
                )
                if price <= float(setup["stop_price"]):
                    _resolve_virtual_event_exit(conn, setup, quote, point,
                                                "PRICE_INVALIDATION")
                    if setup["status"] in {"ARMED", "ENTRY_READY"}:
                        _cancel_setup(conn, setup, "structural price invalidation", point)
                        item["status"] = "CANCELLED"
                    item["shadow_exit"] = "PRICE_INVALIDATION"
                    result.append(item)
                    continue
                if not armed_only:
                    bars = provider.get_ohlc_history(ticker, use_cache=False)
                    _trial_on_daily_bars(cfg, conn, setup, bars, point)
                    eit_shadow.sync_shadow_close(conn, setup["id"], point)
            if (setup["status"] == "ENTRY_READY" and price <= float(setup["invalidation_price"])
                    and not conn.execute("SELECT 1 FROM eit_positions WHERE setup_id=?",
                                         (setup["id"],)).fetchone()):
                _cancel_setup(conn, setup, "price invalidated before confirmed entry", point)
                item["status"] = "CANCELLED"
                result.append(item)
                continue
            if setup["status"] in {"ENTRY_READY", "OPEN", "PARTIAL", "EXIT_PENDING"} or (
                    shadow and shadow["status"] == "OPEN"):
                try:
                    event = event_context(cfg, conn, ticker, now=point)
                except Exception:
                    event = {"calendar_fresh": False, "hard_block": False,
                             "days_until_earnings": None}
                if not event["calendar_fresh"]:
                    item["review_flag"] = "EVENT_CALENDAR_UNVERIFIED"
                elif (not setup["hold_earnings"] and event["days_until_earnings"] is not None
                      and event["days_until_earnings"] <= 1):
                    _resolve_virtual_event_exit(conn, setup, quote, point, "EVENT_EXIT")
                    if setup["status"] in {"ARMED", "ENTRY_READY"}:
                        _cancel_setup(conn, setup, "earnings before confirmed entry", point)
                        item["status"] = "CANCELLED"
                    elif setup["status"] in {"OPEN", "PARTIAL"}:
                        _request_manual_exit(conn, setup, point, "earnings require manual exit")
                        item["status"] = "EXIT_PENDING"
                    else:
                        item["status"] = "EXIT_PENDING"
                    item["review_flag"] = "EVENT_EXIT_REQUIRES_USER" if item["status"] == "EXIT_PENDING" else "EVENT_EXIT"
                    result.append(item)
                    continue
            if setup["status"] == "ARMED":
                try:
                    event = event_context(cfg, conn, ticker, now=point)
                except Exception:
                    event = {"hard_block": False, "calendar_fresh": False,
                             "days_until_earnings": None}
                if price <= float(setup["invalidation_price"]):
                    _cancel_setup(conn, setup, "price invalidated before entry", point)
                    item["status"] = "CANCELLED"
                elif event["hard_block"] or (
                        event["days_until_earnings"] is not None
                        and event["days_until_earnings"] <= 1):
                    _cancel_setup(conn, setup, "binary event before entry", point)
                    item["status"] = "CANCELLED"
                elif (not shadow and observed and observed > _time(setup["created_at"])
                      and price >= float(setup["trigger_price"])
                      and price <= float(setup["no_chase_price"])
                      and regime["multiplier"] > 0):
                    paper_active = paper_pilot_active(cfg, conn)
                    confirmation = (
                        _completed_daily_trigger(provider, ticker, setup, point)
                        if paper_active and _paper_observation_ready(
                            quote, point, _settings(cfg).get("setup") or {})
                        else None
                    )
                    if paper_active and not _paper_observation_ready(
                            quote, point, _settings(cfg).get("setup") or {}):
                        item["review_flag"] = "CASH_OBSERVATION_UNVERIFIED"
                    elif paper_active and (not confirmation or not confirmation[0]):
                        item["review_flag"] = (confirmation[1] if confirmation
                                               else "DAILY_TRIGGER_BAR_UNAVAILABLE")
                    elif event["hard_block"] or not event["calendar_fresh"]:
                        item["review_flag"] = "EVENT_UNVERIFIED"
                    elif event["days_until_earnings"] is not None and event["days_until_earnings"] <= 1:
                        item["review_flag"] = "EARNINGS_IMMINENT"
                    else:
                        fill_policy = _settings(cfg).get("shadow_fill") or {}
                        slippage = float(fill_policy.get("adverse_slippage_bps", 10))
                        execution = json.loads(setup["execution_json"] or "{}")
                        if paper_active:
                            execution, reason = paper_execution_snapshot(
                                cfg, current, quote, event, point)
                            if execution is not None:
                                item["paper_execution_snapshot"] = execution
                        else:
                            reason = "EXECUTION_MAPPING_UNVERIFIED"
                        permitted, gate_reason = eit_shadow.execution_gate(
                            execution, ticker, point)
                        if permitted:
                            if paper_active:
                                item["trigger_bar_completed_at"] = confirmation[2]
                            eit_shadow.signal_shadow(
                                conn, setup, observed_at=observed, expected_entry=price,
                                slippage_bps=slippage,
                                fill_rule_version=fill_policy.get("version") or eit_shadow.FILL_VERSION)
                            conn.execute("UPDATE eit_setups SET activated_at=? WHERE id=?",
                                         (observed.isoformat(), setup["id"]))
                            _record_state(conn, ticker, "ARMED", "ENTRY_READY",
                                          "frozen trigger and execution verified",
                                          setup_id=setup["id"], now=point)
                            conn.execute("UPDATE eit_setups SET status='ENTRY_READY' WHERE id=?",
                                         (setup["id"],))
                            conn.execute("UPDATE eit_candidates SET status='ENTRY_READY',updated_at=? WHERE id=?",
                                         (point.isoformat(), setup["candidate_id"]))
                            item["status"] = "ENTRY_READY"
                        else:
                            item["review_flag"] = reason if execution is None else gate_reason
                elif price > float(setup["no_chase_price"]):
                    item["review_flag"] = "NO_CHASE"
            if setup["status"] == "ENTRY_READY" and not armed_only:
                bars = provider.get_ohlc_history(ticker, use_cache=False)
                _trial_on_daily_bars(cfg, conn, setup, bars, point)
            result.append(item)
        conn.commit()
        capital = float(_settings(cfg).get("shadow_reference_capital_usd") or 0)
        shadow_portfolio = eit_shadow.portfolio_snapshot(
            conn, capital=capital, now=point,
            source_health=("DATA_BLOCKED" if any(
                str(item.get("review_flag") or "").startswith("DATA_BLOCKED") for item in result)
                else regime.get("data_quality", "UNKNOWN")), persist=True)
        conn.commit()
        output = {"status": "PAPER_POLICY_MISMATCH" if frozen_mismatch else "OK",
                  "run_id": run_id, "as_of": point.isoformat(),
                  "setups": result, "regime": regime, "automatic_trades": 0,
                  "paper_pilot_active": paper_pilot_active(cfg, conn),
                  "shadow_portfolio": shadow_portfolio,
                  "source_health": {"regime": regime.get("data_quality"),
                                    "quote_blocked": sum(str(item.get("review_flag") or "").startswith(
                                        "DATA_BLOCKED") for item in result)},
                  "version": VERSION,
                  "policy_fingerprint": _fingerprint(_settings(cfg)),
                  "policy_snapshot": _settings(cfg),
                  "capital_permission": "NONE", "telegram_sends": 0}
        _finish_run(conn, run_id, "OK", output)
        return output
    except Exception as exc:
        conn.rollback()
        _finish_run(conn, run_id, "ERROR", {"error": str(exc)})
        raise


def confirm_fill(cfg: Any, conn: Any, *, setup_id: int, price: float,
                 quantity: float, executed_at: str, user_statement: str) -> int:
    """Future live interface; impossible to call while shadow capital is locked."""
    if capital_locked(cfg):
        raise PermissionError("EIT real capital is disabled")
    when = _time(executed_at)
    if not when or price <= 0 or quantity <= 0 or not user_statement.strip():
        raise ValueError("explicit dated user fill, price and quantity required")
    setup = conn.execute(
        """SELECT s.*,c.ticker FROM eit_setups s JOIN eit_candidates c
           ON c.id=s.candidate_id WHERE s.id=?""", (setup_id,)
    ).fetchone()
    if not setup or setup["status"] != "ENTRY_READY":
        raise ValueError("only ENTRY_READY setup can receive a confirmed fill")
    permitted, reason = eit_shadow.execution_gate(
        json.loads(setup["execution_json"] or "{}"), setup["ticker"], when)
    if not permitted:
        raise PermissionError(reason)
    if not float(setup["entry_low"]) <= price <= float(setup["no_chase_price"]):
        raise ValueError("confirmed fill is outside frozen entry/no-chase bounds")
    cursor = conn.execute(
        """INSERT INTO eit_positions
           (setup_id,ticker,actual_entry_price,actual_quantity,actual_entry_at,user_confirmation)
           VALUES (?,?,?,?,?,?)""",
        (setup_id, setup["ticker"], price, quantity, when.isoformat(), user_statement),
    )
    conn.execute(
        "INSERT INTO eit_position_events(position_id,event_type,at,price,quantity,user_confirmation) VALUES (?,'USER_CONFIRMED_ENTRY',?,?,?,?)",
        (cursor.lastrowid, when.isoformat(), price, quantity, user_statement),
    )
    _record_state(conn, setup["ticker"], "ENTRY_READY", "OPEN",
                  "user confirmed fill", setup_id=setup_id, now=when)
    conn.execute("UPDATE eit_setups SET status='OPEN' WHERE id=?", (setup_id,))
    conn.execute("UPDATE eit_candidates SET status='OPEN' WHERE id=?", (setup["candidate_id"],))
    conn.commit()
    return int(cursor.lastrowid)


EXIT_TYPES = {"PRICE_INVALIDATION", "THESIS_INVALIDATION", "TIME_STOP",
              "EVENT_EXIT", "TRAILING_EXIT", "OPPORTUNITY_REPLACEMENT", "USER_EXIT"}


def record_confirmed_exit(conn: Any, *, position_id: int, price: float,
                          quantity: float, executed_at: str,
                          user_statement: str, reason: str = "USER_EXIT") -> str:
    """Log a user-confirmed sale; never infer a stop fill from a price touch."""
    when = _time(executed_at)
    if (not when or price <= 0 or quantity <= 0 or not user_statement.strip()
            or reason not in EXIT_TYPES):
        raise ValueError("explicit dated user exit, valid reason, price and quantity required")
    position = conn.execute(
        "SELECT * FROM eit_positions WHERE id=? AND status IN ('OPEN','PARTIAL')",
        (position_id,),
    ).fetchone()
    if not position:
        raise ValueError("open EIT position not found")
    sold = conn.execute(
        """SELECT COALESCE(SUM(quantity),0) FROM eit_position_events
           WHERE position_id=? AND event_type LIKE 'USER_CONFIRMED_EXIT:%'""",
        (position_id,),
    ).fetchone()[0]
    remaining = float(position["actual_quantity"]) - float(sold)
    if quantity > remaining + 1e-8:
        raise ValueError("confirmed sale exceeds remaining position")
    event_type = f"USER_CONFIRMED_EXIT:{reason}"
    prior = conn.execute(
        """SELECT id FROM eit_position_events WHERE position_id=? AND event_type=?
           AND at=? AND price=? AND quantity=? AND user_confirmation=?""",
        (position_id, event_type, when.isoformat(), price, quantity, user_statement),
    ).fetchone()
    if prior:
        return position["status"]
    target = "CLOSED" if abs(quantity - remaining) < 1e-8 else "PARTIAL"
    conn.execute(
        """INSERT INTO eit_position_events
           (position_id,event_type,at,price,quantity,user_confirmation)
           VALUES (?,?,?,?,?,?)""",
        (position_id, event_type, when.isoformat(), price, quantity, user_statement),
    )
    if target != position["status"]:
        setup = conn.execute("SELECT candidate_id,status FROM eit_setups WHERE id=?",
                             (position["setup_id"],)).fetchone()
        setup_target = ("EXIT_PENDING" if setup["status"] == "EXIT_PENDING"
                        and target == "PARTIAL" else target)
        _record_state(conn, position["ticker"], setup["status"], setup_target,
                      "user confirmed exit", setup_id=position["setup_id"], now=when)
        conn.execute("UPDATE eit_setups SET status=? WHERE id=?",
                     (setup_target, position["setup_id"]))
        conn.execute("UPDATE eit_candidates SET status=? WHERE id=?",
                     (setup_target, setup["candidate_id"]))
    conn.execute(
        """UPDATE eit_positions SET status=?,actual_exit_price=?,actual_exit_at=? WHERE id=?""",
        (target, price if target == "CLOSED" else None,
         when.isoformat() if target == "CLOSED" else None, position_id),
    )
    conn.commit()
    return target


def status(conn: Any) -> dict[str, Any]:
    candidates = [dict(row) for row in conn.execute(
        """SELECT ticker,status,business_score,evidence_confidence,
                  expectations_score,validation_json,clusters_json,source_as_of
           FROM eit_candidates ORDER BY updated_at DESC LIMIT 50"""
    )]
    for item in candidates:
        validation = json.loads(item.pop("validation_json") or "{}")
        item["validation_gaps"] = validation.get("missing") or []
        item["clusters"] = json.loads(item.pop("clusters_json") or "[]")
    setups = [dict(row) for row in conn.execute(
        """SELECT c.ticker,s.id,s.status,s.family,s.created_at,s.expiry_at,
                  s.entry_low,s.entry_high,s.trigger_price,s.stop_price,
                  s.no_chase_price,s.tp1,s.tp2,s.gross_rr,s.regime,
                  s.planned_risk_pct,s.earnings_date
           FROM eit_setups s JOIN eit_candidates c ON c.id=s.candidate_id
           ORDER BY s.id DESC LIMIT 50"""
    )]
    latest = conn.execute("SELECT * FROM eit_runs ORDER BY id DESC LIMIT 1").fetchone()
    return {"version": VERSION, "capital_permission": "NONE", "candidates": candidates,
            "setups": setups, "latest_run": dict(latest) if latest else None,
            "actual_positions": conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0]}


def _evaluate_rejections(cfg: Any, conn: Any, *, provider: Any | None = None,
                         now: datetime | None = None) -> dict[str, int]:
    point = _now(now)
    observations = conn.execute(
        """SELECT o.id,o.due_at,o.horizon_days,r.ticker,r.reference_price,
                  r.price_adjustment,r.id AS rejection_id
           FROM eit_rejection_observations o JOIN eit_rejections r ON r.id=o.rejection_id
           WHERE o.status='PENDING' AND o.due_at<=? ORDER BY o.due_at LIMIT 40""",
        (point.isoformat(),),
    ).fetchall()
    due = conn.execute(
        """SELECT * FROM eit_rejections WHERE status='PENDING' AND due_at<=?
           ORDER BY due_at LIMIT 20""", (point.isoformat(),)
    ).fetchall()
    if not due and not observations:
        return {"due": 0, "evaluated": 0, "quote_deferred": 0}
    provider = provider or PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
    evaluated = 0
    observed = 0
    for item in observations:
        if item["reference_price"] is None:
            conn.execute(
                "UPDATE eit_rejection_observations SET status='BASELINE_UNVERIFIED' WHERE id=?",
                (item["id"],),
            )
            continue
        quote = provider.get_quote(item["ticker"], use_cache=False,
                                   include_metadata=False)
        if (not _fresh_quote(quote, point, _settings(cfg).get("setup") or {})
                or quote.price_adjustment != item["price_adjustment"]):
            continue
        if (_time(quote.market_as_of) - _time(item["due_at"])).days > 7:
            conn.execute(
                "UPDATE eit_rejection_observations SET status='MISSED_HORIZON' WHERE id=?",
                (item["id"],),
            )
            continue
        change = (float(quote.price) / float(item["reference_price"]) - 1) * 100
        classification = ("POTENTIAL_FALSE_NEGATIVE_PRICE_MOVE" if change >= 30
                          else "NOT_QUALIFYING_PRICE_MOVE")
        conn.execute(
            """UPDATE eit_rejection_observations SET status='EVALUATED',observed_at=?,
               price=?,market_as_of=?,change_pct=?,classification=? WHERE id=?""",
            (point.isoformat(), float(quote.price), quote.market_as_of,
             round(change, 4), classification, item["id"]),
        )
        observed += 1
    for rejection in due:
        quote = provider.get_quote(rejection["ticker"], use_cache=False,
                                   include_metadata=False)
        if not _fresh_quote(quote, point, _settings(cfg).get("setup") or {}):
            continue
        if quote.price_adjustment != rejection["price_adjustment"]:
            continue
        change = (float(quote.price) / float(rejection["reference_price"]) - 1) * 100
        conn.execute(
            """UPDATE eit_rejections SET status='EVALUATED',outcome_price=?,
               outcome_market_as_of=?,price_change_pct=?,evaluated_at=? WHERE id=?""",
            (float(quote.price), quote.market_as_of, round(change, 4),
             point.isoformat(), rejection["id"]),
        )
        evaluated += 1
    conn.commit()
    return {"due": len(due), "evaluated": evaluated,
            "quote_deferred": len(due) - evaluated,
            "fixed_horizon_observations": observed}


def weekly_review(conn: Any, *, cfg: Any | None = None,
                  provider: Any | None = None,
                  now: datetime | None = None) -> dict[str, Any]:
    rejection_update = (_evaluate_rejections(cfg, conn, provider=provider, now=now)
                        if cfg is not None else None)
    outcomes = [dict(row) for row in conn.execute(
        """SELECT o.*,s.family,s.regime,s.activated_at,t.virtual_entry_at,
                  c.inflection_type,
                  c.evidence_confidence,c.expectations_score,c.clusters_json
           FROM eit_outcomes o JOIN eit_setups s ON s.id=o.setup_id
           JOIN eit_candidates c ON c.id=s.candidate_id
           JOIN eit_policy_trials t ON t.setup_id=o.setup_id AND t.policy=o.policy"""
    )]
    setup_counts = conn.execute(
        """SELECT COUNT(*),SUM(CASE WHEN activated_at IS NOT NULL THEN 1 ELSE 0 END),
                  SUM(CASE WHEN status IN ('CANCELLED','EXPIRED','INVALIDATED')
                           AND activated_at IS NULL THEN 1 ELSE 0 END)
           FROM eit_setups"""
    ).fetchone()
    by_policy = {}
    for policy in ("A", "B"):
        sample = [row for row in outcomes if row["policy"] == policy and row["result_r"] is not None]
        values = [float(row["result_r"]) for row in sample]
        hold_days = [(_time(row["recorded_at"]) - _time(row["virtual_entry_at"])).total_seconds() / 86400
                     for row in sample if _time(row["recorded_at"]) and _time(row["virtual_entry_at"])]
        by_policy[policy] = {
            "resolved": len(sample),
            "win_rate": sum(value > 0 for value in values) / len(values) if values else None,
            "expectancy_r": sum(values) / len(values) if values else None,
            "median_r": float(pd.Series(values).median()) if values else None,
            "average_winner_r": sum(x for x in values if x > 0) / sum(x > 0 for x in values)
                                if any(x > 0 for x in values) else None,
            "average_loser_r": sum(x for x in values if x <= 0) / sum(x <= 0 for x in values)
                               if any(x <= 0 for x in values) else None,
            "average_mfe_r": sum(float(x["mfe_r"] or 0) for x in sample) / len(sample)
                             if sample else None,
            "average_mae_r": sum(float(x["mae_r"] or 0) for x in sample) / len(sample)
                             if sample else None,
            "average_time_in_trade_days": sum(hold_days) / len(hold_days) if hold_days else None,
            "average_max_r_achieved": None,
            "average_giveback_r": None,
            "time_to_1r_count": None,
            "time_to_2r_count": None,
            "time_to_3r_count": None,
        }
        if sample:
            trial_rows = [conn.execute(
                "SELECT peak_r,giveback_r,time_to_1r_at,time_to_2r_at,time_to_3r_at "
                "FROM eit_policy_trials WHERE setup_id=? AND policy=?",
                (row["setup_id"], policy),
            ).fetchone() for row in sample]
            by_policy[policy]["average_max_r_achieved"] = sum(
                float(row["peak_r"] or 0) for row in trial_rows) / len(trial_rows)
            by_policy[policy]["average_giveback_r"] = sum(
                float(row["giveback_r"] or 0) for row in trial_rows) / len(trial_rows)
            for level in (1, 2, 3):
                by_policy[policy][f"time_to_{level}r_count"] = sum(
                    bool(row[f"time_to_{level}r_at"]) for row in trial_rows)
        grouped: dict[str, dict[str, list[float]]] = {}
        equity = peak = drawdown = 0.0
        for row in sorted(sample, key=lambda x: x["recorded_at"]):
            value = float(row["result_r"])
            equity += value
            peak = max(peak, equity)
            drawdown = min(drawdown, equity - peak)
            bucket = ("N/A" if row["expectations_score"] is None else
                      "HIGH" if row["expectations_score"] >= 70 else
                      "MID" if row["expectations_score"] >= 40 else "LOW")
            for key, labels in (
                ("setup_family", [row["family"]]),
                ("business_inflection", [row["inflection_type"] or "UNKNOWN"]),
                ("cluster", json.loads(row["clusters_json"] or "[]")),
                ("market_regime", [row["regime"]]),
                ("evidence_bucket", ["HIGH" if (row["evidence_confidence"] or 0) >= 80
                                     else "MID" if (row["evidence_confidence"] or 0) >= 60
                                     else "LOW"]),
                ("valuation_bucket", [bucket]),
            ):
                for label in labels:
                    grouped.setdefault(key, {}).setdefault(label, []).append(value)
        by_policy[policy]["max_drawdown_r"] = drawdown if sample else None
        by_policy[policy]["by_segment"] = {
            key: {label: {"count": len(v), "mean_r": sum(v) / len(v)}
                  for label, v in labels.items()}
            for key, labels in grouped.items()
        }
    total = int(setup_counts[0] or 0)
    activated = int(setup_counts[1] or 0)
    rejected = conn.execute(
        """SELECT COUNT(*) AS total,
                  SUM(CASE WHEN status='EVALUATED' THEN 1 ELSE 0 END) AS evaluated,
                  SUM(CASE WHEN status='BASELINE_UNVERIFIED' THEN 1 ELSE 0 END) AS unverified,
                  SUM(CASE WHEN status='EVALUATED' AND price_change_pct>=30 THEN 1 ELSE 0 END)
                      AS strong_outperformance
           FROM eit_rejections"""
    ).fetchone()
    return {"setups_created": total, "setups_activated": activated,
            "activation_rate": activated / total if total else None,
            "never_triggered_terminal": int(setup_counts[2] or 0),
            "error_classes": {
                "FALSE_POSITIVE_CONFIRMED": conn.execute(
                    "SELECT COUNT(DISTINCT setup_id) FROM eit_outcomes "
                    "WHERE outcome_type='THESIS_INVALIDATION'"
                ).fetchone()[0],
                "FALSE_NEGATIVE_CONFIRMED": None,
                "POTENTIAL_FALSE_NEGATIVE_PRICE_MOVE": conn.execute(
                    "SELECT COUNT(DISTINCT rejection_id) FROM eit_rejection_observations "
                    "WHERE classification='POTENTIAL_FALSE_NEGATIVE_PRICE_MOVE'"
                ).fetchone()[0],
                "NO_TRIGGER": int(setup_counts[2] or 0),
            },
            "policies": by_policy, "target_resolved_setups": "25-40",
            "ready_for_calibration": min(x["resolved"] for x in by_policy.values()) >= 25,
            "rejected_candidate_outperformance": {
                "total": int(rejected["total"] or 0),
                "evaluated": int(rejected["evaluated"] or 0),
                "baseline_unverified": int(rejected["unverified"] or 0),
                "strong_outperformance_30pct": int(rejected["strong_outperformance"] or 0),
                "updated_this_review": rejection_update,
            },
            "automatic_trades": 0}


def run_weekly_review(cfg: Any, conn: Any, *, provider: Any | None = None,
                      now: datetime | None = None) -> dict[str, Any]:
    point = _now(now)
    run_id = _begin_run(conn, "WEEKLY_REVIEW", point)
    try:
        result = weekly_review(conn, cfg=cfg, provider=provider, now=point)
        output = {**result, "run_id": run_id, "as_of": point.isoformat(),
                  "status": "OK", "version": VERSION, "capital_permission": "NONE"}
        _finish_run(conn, run_id, "OK", output)
        return output
    except Exception as exc:
        conn.rollback()
        _finish_run(conn, run_id, "ERROR", {"error": str(exc)})
        raise
