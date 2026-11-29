"""Read-only A/B/C routing experiment over one frozen EBD full-run roster.

Only the experiment receipt is persisted. An unresearched shadow issuer is
never called a validated discovery, EBD decision, or EIT intake candidate.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from services import emerging_limit_shadow, quality_queue


VERSION = "EBD-FUNNEL-ABC-v1.1"


def _time(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.astimezone(timezone.utc) if parsed.tzinfo else None
    except (TypeError, ValueError):
        return None


def _cap(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    except (TypeError, ValueError):
        return None


def cached_market_cap(provider: Any, ticker: str, *, cutoff: datetime,
                      max_age_hours: float) -> dict[str, Any]:
    """Read only the existing provider cache, never a current/future quote."""
    try:
        payload = provider._from_cache(ticker) if provider is not None else None
    except Exception as exc:
        return {"state": "API_FAILURE", "error": type(exc).__name__}
    if not payload:
        return {"state": "DATA_UNRESOLVED", "reason": "NO_FRESH_CACHE"}
    cap = _cap(payload.get("market_cap"))
    metadata_at = _time(payload.get("metadata_as_of"))
    fetched_at = _time(payload.get("fetched_at"))
    if cap is None or not payload.get("metadata_source") or metadata_at is None:
        return {"state": "DATA_UNRESOLVED", "reason": "CAP_OR_PROVENANCE_MISSING"}
    if (metadata_at > cutoff or fetched_at is None or fetched_at > cutoff
            or cutoff - metadata_at > timedelta(hours=max_age_hours)):
        return {"state": "DATA_UNRESOLVED", "reason": "FUTURE_OR_STALE_METADATA"}
    return {"state": "RESOLVED", "market_cap": cap,
            "source": payload["metadata_source"],
            "market_cap_as_of": metadata_at.isoformat(),
            "quote_as_of": payload.get("market_as_of"),
            "shares_outstanding_basis": None, "lookup_cost_usd": 0.0,
            "confidence": "PROVIDER_REPORTED"}


def preflight(cfg: Any, conn: Any, provider: Any) -> dict[str, Any]:
    """Optional bounded metadata prefetch before the authoritative full run.

    Only ranks outside CONTROL are fetched; the experiment cannot consume an
    additional external call unless a separate explicit approval flag is set.
    """
    from services import emerging_discovery

    settings = cfg.emerging_discovery_cfg
    policy = settings.get("funnel_experiment", {}) or {}
    budget = max(0, int(policy.get("incremental_market_data_calls", 0)))
    if not budget or not policy.get("approved_external_calls", False):
        return {"status": "CACHE_ONLY", "market_data_calls": 0}
    started = time.monotonic()
    maximum_seconds = max(1.0, float(policy.get("preflight_max_seconds", 120)))
    as_of = datetime.now(timezone.utc)
    control_slots = (int(settings.get("full_candidate_limit", 20)) *
                     int(settings.get("full_source_oversample_factor", 3)))
    _, diagnostics = emerging_discovery._candidate_sources(
        cfg, conn, ticker=None, as_of=as_of, limit=control_slots,
        full_universe=True,
    )
    roster = diagnostics.get("capacity_roster") or []
    frozen = emerging_limit_shadow.snapshot(
        as_of=as_of.isoformat(timespec="seconds"),
        observed_at=as_of.isoformat(timespec="seconds"),
        roster=roster, processed=[],
        control={"source_slots": control_slots,
                 "research_slots": int(settings.get("full_candidate_limit", 20)),
                 "semantic_slots": int(settings.get("semantic_candidate_limit_full", 20)),
                 "web_slots": int(settings.get("web_top_n", 8))},
    )
    seen = {str(row.get("issuer_id") or row.get("canonical_id") or row["ticker"])
            for row in frozen["ranked_sources"][:control_slots]}
    results = []
    calls = 0
    consecutive_failures = 0
    stop_reason = None
    cutoff = as_of
    for row in frozen["ranked_sources"][control_slots:]:
        identity = str(row.get("issuer_id") or row.get("canonical_id") or row["ticker"])
        if identity in seen:
            continue
        seen.add(identity)
        if time.monotonic() - started >= maximum_seconds or calls >= budget:
            break
        ticker = row["ticker"]
        cached = cached_market_cap(provider, ticker, cutoff=cutoff,
                                   max_age_hours=float(policy.get("cap_cache_max_age_hours", 12)))
        if cached["state"] == "RESOLVED":
            results.append({"ticker": ticker, "rank": row["rank"],
                            "state": "CACHE_HIT", "source": cached.get("source")})
            continue
        calls += 1
        try:
            quote = provider.get_quote(ticker, use_cache=True, include_metadata=True)
            cap = _cap(getattr(quote, "market_cap", None))
            state = ("API_FAILURE" if not getattr(quote, "ok", cap is not None)
                     else "RESOLVED" if cap is not None else "DATA_UNRESOLVED")
            consecutive_failures = consecutive_failures + 1 if state == "API_FAILURE" else 0
            results.append({"ticker": ticker, "rank": row["rank"],
                            "state": state,
                            "source": getattr(quote, "metadata_source", None),
                            "metadata_as_of": getattr(quote, "metadata_as_of", None),
                            "quote_as_of": getattr(quote, "market_as_of", None),
                            "cost_usd": None})
        except Exception as exc:
            consecutive_failures += 1
            limited = "429" in str(exc) or "rate limit" in str(exc).lower()
            results.append({"ticker": ticker, "rank": row["rank"],
                            "state": "API_FAILURE", "error": type(exc).__name__,
                            "rate_limited": limited})
            if limited:
                stop_reason = "RATE_LIMITED"
                break
        if consecutive_failures >= 2:
            stop_reason = "PROVIDER_DEGRADED"
            break
    return {"status": stop_reason or ("OK" if calls < budget else "BUDGET_EXHAUSTED"),
            "as_of": as_of.isoformat(timespec="seconds"),
            "source_fingerprint": frozen["ranked_source_fingerprint"],
            "market_data_calls": calls, "results": results,
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "vendor_cost_usd": None}


def compare(snapshot: dict[str, Any], *, cached: dict[str, dict[str, Any]],
            cap_min: float, cap_max: float,
            evidence_cutoff: datetime | None = None,
            issuer_limit: int = 240) -> dict[str, Any]:
    """Apply the unchanged eligibility band before C's final 60 slots."""
    rows = snapshot.get("ranked_sources") or []
    cutoff = evidence_cutoff or _time(snapshot.get("as_of"))
    control_slots = int(snapshot["variants"]["CONTROL"]["limits"]["source_slots"])
    seen_issuers: set[str] = set()
    canonical: list[dict[str, Any]] = []
    duplicates = []
    for row in rows[:issuer_limit]:
        key = str(row.get("issuer_id") or row.get("canonical_id") or row["ticker"])
        if key in seen_issuers:
            duplicates.append({"ticker": row["ticker"], "rank": row["rank"],
                               "issuer_key": key})
            continue
        seen_issuers.add(key)
        canonical.append(row)
    resolutions = []
    eligible = []
    for row in canonical:
        ticker = row["ticker"]
        cap = _cap(row.get("market_cap"))
        metadata_at = _time(row.get("metadata_as_of"))
        observed = bool(row.get("decision") is not None and cap is not None
                        and cutoff is not None and metadata_at is not None
                        and metadata_at <= cutoff
                        and (row.get("metadata_source") or row.get("quote_source")))
        detail = ({"state": "RESOLVED", "market_cap": cap,
                   "source": row.get("metadata_source") or row.get("quote_source"),
                   "market_cap_as_of": row.get("metadata_as_of"),
                   "quote_as_of": row.get("quote_market_as_of"),
                   "shares_outstanding_basis": None, "lookup_cost_usd": 0.0,
                   "confidence": "PRODUCTION_OBSERVED"}
                  if observed else cached.get(ticker) or
                  {"state": "DATA_UNRESOLVED", "reason": "NO_FRESH_CACHE"})
        if not row.get("issuer_id") and not row.get("canonical_id"):
            state = "IDENTITY_UNRESOLVED"
        elif row.get("security_type") and row["security_type"].lower() != "equity":
            state = "ELIGIBILITY_REJECT"
        elif row.get("exchange") and row["exchange"].upper() not in {
                "NYSE", "NASDAQ", "NYSE_AMERICAN"}:
            state = "ELIGIBILITY_REJECT"
        elif detail["state"] != "RESOLVED":
            state = detail["state"]
        elif not cap_min <= detail["market_cap"] <= cap_max:
            state = "OUTSIDE_MARKET_CAP_BAND"
        else:
            state = "ELIGIBLE"
            if len(eligible) < emerging_limit_shadow.ELIGIBILITY_FIRST["eligible_slots"]:
                eligible.append(ticker)
        resolutions.append({"ticker": ticker, "rank": row["rank"],
                            "issuer_id": row.get("issuer_id"),
                            "identity_status": "RESOLVED" if row.get("issuer_id")
                            else "TICKER_ONLY", **detail, "state": state})
    by_ticker = {row["ticker"]: row for row in rows}
    control = {row["ticker"] for row in canonical if row["rank"] <= control_slots}
    expanded = {row["ticker"] for row in canonical
                if row["rank"] <= emerging_limit_shadow.EXPANDED["source_slots"]}
    differences = []
    for arm, symbols in (("EXPANDED", expanded),
                         ("ELIGIBILITY_FIRST", set(eligible))):
        for ticker in sorted(symbols - control, key=lambda t: by_ticker[t]["rank"]):
            row = by_ticker[ticker]
            resolution = next(item for item in resolutions if item["ticker"] == ticker)
            eligibility = resolution["state"]
            classification = (
                "NOT_ACTUALLY_ELIGIBLE" if eligibility in {
                    "OUTSIDE_MARKET_CAP_BAND", "ELIGIBILITY_REJECT"}
                else "MISSED_DUE_TO_DATA" if eligibility in {
                    "DATA_UNRESOLVED", "IDENTITY_UNRESOLVED", "API_FAILURE"}
                else "MISSED_DUE_TO_ELIGIBILITY_ORDER" if arm == "ELIGIBILITY_FIRST"
                else "MISSED_DUE_TO_CAPACITY"
            )
            differences.append({"variant": arm, "ticker": ticker,
                                "issuer_id": row.get("issuer_id"),
                                "control_rank": row["rank"],
                                "reason_control_missed": "CAPACITY_SHORTLIST",
                                "difference_class": classification,
                                "eligibility_state": eligibility,
                                "market_cap": resolution.get("market_cap"),
                                "market_cap_source": resolution.get("source"),
                                "market_cap_as_of": resolution.get("market_cap_as_of"),
                                "source_evidence_ids": row.get("source_evidence_ids") or [],
                                "source_evidence_fingerprint": row.get(
                                    "source_evidence_fingerprint"),
                                "evidence_quality": row.get("evidence_quality_score"),
                                "organic_acquired_growth": None,
                                "cash_flow_survivability": None,
                                "valuation_expectations": None,
                                "catalyst_quality": None,
                                "business_inflection": None,
                                "research_status": "RESEARCH_INCOMPLETE",
                                "new_eligible_issuer": eligibility == "ELIGIBLE",
                                "new_research_complete": False,
                                "new_business_inflection": False,
                                "new_eit_validated_candidate": False,
                                "eit_intake_decision": None,
                                "incremental_research_cost_usd": None})
    observed = {row["ticker"] for row in rows if row.get("decision") is not None}
    def arm(symbols: set[str], pool_considered: int) -> dict[str, Any]:
        selected = [row for row in rows if row["ticker"] in symbols]
        eligible_symbols = {item["ticker"] for item in resolutions
                            if item["ticker"] in symbols and item["state"] == "ELIGIBLE"}
        researched = {ticker for ticker in symbols & observed
                      if by_ticker[ticker].get("semantic_status") != "INELIGIBLE"}
        return {"source_candidates": len(selected),
                "pool_considered": pool_considered,
                "raw_hits_considered": pool_considered,
                "unique_issuers": len({str(row.get("issuer_id") or row.get("canonical_id")
                                           or row["ticker"]) for row in selected}),
                "eligibility_resolved": sum(
                    item["state"] in {"ELIGIBLE", "OUTSIDE_MARKET_CAP_BAND"}
                    for item in resolutions if item["ticker"] in symbols),
                "eligible_issuers": sum(item["state"] == "ELIGIBLE"
                                        for item in resolutions if item["ticker"] in symbols),
                "eligibility_unresolved": sum(
                    item["state"] in {"DATA_UNRESOLVED", "IDENTITY_UNRESOLVED",
                                      "API_FAILURE", "CAPACITY_NOT_REACHED"}
                    for item in resolutions if item["ticker"] in symbols),
                "research_observed": len(researched),
                "research_unfinished_eligible": len(eligible_symbols - researched),
                "semantic_complete": sum(by_ticker[t]["semantic_status"] == "COMPLETE"
                                         for t in researched),
                "web_enriched_observed_min": sum(bool(by_ticker[t].get("web_status"))
                                                 for t in researched),
                "semantic_complete_no_recorded_gaps": sum(
                    by_ticker[t].get("semantic_status") == "COMPLETE"
                    and not by_ticker[t].get("research_gaps") for t in researched),
                "business_change_confirmed_observed": sum(
                    bool(by_ticker[t].get("business_change_confirmed")) for t in researched),
                "theme_validated_observed": sum(
                    bool(by_ticker[t].get("theme_validated")) for t in researched),
                "validated_watch_observed": sum(
                    by_ticker[t].get("decision") == "WATCH"
                    and by_ticker[t].get("semantic_status") == "COMPLETE"
                    for t in researched),
                "validated_watch_incremental": None,
                "eit_intake_incremental": None}
    variants = {"CONTROL": arm(control, min(control_slots, len(canonical))),
                "EXPANDED": arm(expanded, min(
                    emerging_limit_shadow.EXPANDED["source_slots"], len(canonical))),
                "ELIGIBILITY_FIRST": arm(set(eligible), len(canonical))}
    unresolved_states = {"DATA_UNRESOLVED", "IDENTITY_UNRESOLVED",
                         "API_FAILURE", "CAPACITY_NOT_REACHED"}
    by_resolution = {item["ticker"]: item for item in resolutions}
    last_eligible_rank = next((item["rank"] for item in reversed(resolutions)
                               if item["ticker"] == eligible[-1]), None) if eligible else None
    needed_for_c = (canonical if len(eligible) <
                    emerging_limit_shadow.ELIGIBILITY_FIRST["eligible_slots"]
                    else [row for row in canonical if row["rank"] <= last_eligible_rank])
    needed_for_b = [row for row in canonical if row["rank"] <=
                    emerging_limit_shadow.EXPANDED["source_slots"]]
    unresolved_needed = {row["ticker"] for row in needed_for_b + needed_for_c
                         if by_resolution[row["ticker"]]["state"] in unresolved_states}
    return {"version": VERSION, "as_of": snapshot["as_of"],
            "source_fingerprint": snapshot["ranked_source_fingerprint"],
            "variants": variants, "eligibility_first_symbols": eligible,
            "market_cap_resolutions": resolutions, "duplicate_issuers": duplicates,
            "incremental_candidates": differences,
            "research_equivalence": "INCOMPLETE",
            "comparison_mode": "ROUTING_ONLY_COMPARISON",
            "routing_coverage": {
                "window_issuers": len(canonical),
                "cap_or_hard_eligibility_resolved": len(canonical) - sum(
                    item["state"] in unresolved_states for item in resolutions),
                "unresolved_needed_for_comparison": len(unresolved_needed),
                "eligibility_first_filled": len(eligible)},
            "status": ("ROUTING_ONLY_COMPARABLE" if not unresolved_needed else
                       "ROUTING_ONLY_PARTIAL_COVERAGE")}


def record(cfg: Any, conn: Any, provider: Any, ebd_result: dict[str, Any],
           *, preflight_result: dict[str, Any] | None = None,
           invocation_source: str = "DIRECT") -> dict[str, Any]:
    """Persist one idempotent scheduled comparison without touching EBD/EIT."""
    run_id = ebd_result.get("run_id")
    snapshot = (ebd_result.get("stats") or {}).get("limit_shadow")
    if not run_id or not snapshot:
        return {"status": "NO_FULL_RUN_SNAPSHOT"}
    existing = conn.execute(
        "SELECT result_json FROM ebd_funnel_experiment_runs WHERE ebd_run_id=?",
        (run_id,),
    ).fetchone()
    if existing:
        return json.loads(existing[0])
    cutoff = _time(snapshot.get("as_of"))
    if (cutoff is None or cutoff > datetime.now(timezone.utc) + timedelta(seconds=5)
            or not snapshot.get("prospective_clock_verified")):
        return {"status": "NOT_PROSPECTIVE", "ebd_run_id": run_id}
    run_time = conn.execute(
        "SELECT created_at,completed_at FROM emerging_discovery_runs WHERE id=?",
        (run_id,),
    ).fetchone()
    evidence_cutoff = _time(run_time["completed_at"]) if run_time else None
    if evidence_cutoff is None or evidence_cutoff < cutoff or (
            evidence_cutoff > datetime.now(timezone.utc) + timedelta(seconds=5)):
        return {"status": "INCOMPLETE_RUN_TIMESTAMPS", "ebd_run_id": run_id}
    settings = cfg.emerging_discovery_cfg
    experiment = settings.get("funnel_experiment", {}) or {}
    cache_age = max(0.0, float(experiment.get("cap_cache_max_age_hours", 12)))
    cached = {}
    attempted = {row["ticker"]: row for row in
                 (preflight_result or {}).get("results") or []}
    for row in snapshot.get("ranked_sources") or []:
        if row.get("decision") is None:
            value = cached_market_cap(
                provider, row["ticker"], cutoff=evidence_cutoff,
                max_age_hours=cache_age,
            )
            if value.get("reason") == "NO_FRESH_CACHE":
                attempt = attempted.get(row["ticker"])
                if attempt and attempt.get("state") == "API_FAILURE":
                    value = {"state": "API_FAILURE", "reason": "PREFLIGHT_API_FAILURE"}
                elif attempt and attempt.get("state") == "DATA_UNRESOLVED":
                    value = {"state": "DATA_UNRESOLVED", "reason": "PROVIDER_NO_MARKET_CAP"}
                else:
                    value = {"state": "CAPACITY_NOT_REACHED", "reason": "LOOKUP_BUDGET"}
            cached[row["ticker"]] = value
        elif row.get("eligibility") == "market-cap unverified":
            cached[row["ticker"]] = {
                "state": "DATA_UNRESOLVED", "reason": "PRODUCTION_MARKET_CAP_UNVERIFIED"}
    result = compare(snapshot, cached=cached,
                     cap_min=float(settings["market_cap_min"]),
                     cap_max=float(settings["market_cap_max"]),
                     evidence_cutoff=evidence_cutoff,
                     issuer_limit=max(1, int(experiment.get("issuer_window_max", 240))))
    result["source_universe_cutoff"] = cutoff.isoformat()
    result["comparison_evidence_cutoff"] = evidence_cutoff.isoformat()
    result["ebd_run_id"] = run_id
    result["invocation_source"] = invocation_source
    result["source_pool_complete"] = bool(snapshot.get("source_pool_complete"))
    result["source_snapshot_id"] = snapshot["ranked_source_fingerprint"]
    result["ebd_version"] = settings.get("version")
    result["eit_version"] = getattr(cfg, "emerging_inflection_trading_cfg", {}).get("version")
    late_metadata = [row["ticker"] for row in snapshot.get("ranked_sources") or []
                     if row.get("decision") is not None
                     and _time(row.get("metadata_as_of")) is not None
                     and _time(row["metadata_as_of"]) > evidence_cutoff]
    unknown_metadata_time = [row["ticker"] for row in snapshot.get("ranked_sources") or []
                             if row.get("decision") is not None
                             and _cap(row.get("market_cap")) is not None
                             and _time(row.get("metadata_as_of")) is None]
    result["control_metadata_after_source_cutoff"] = late_metadata
    result["control_metadata_timestamp_unknown"] = unknown_metadata_time
    result["time_alignment"] = ("PARTIAL" if late_metadata or unknown_metadata_time
                                else "SOURCE_CUTOFF_OK")
    prior = preflight_result or {"status": "CACHE_ONLY", "market_data_calls": 0}
    if prior.get("source_fingerprint") and (
            prior["source_fingerprint"] != snapshot["ranked_source_fingerprint"]):
        result["status"] = "SOURCE_DRIFT_NOT_COMPARABLE"
    elif result["time_alignment"] != "SOURCE_CUTOFF_OK":
        result["status"] = "POINT_IN_TIME_PARTIAL_NOT_COMPARABLE"
    result["preflight"] = prior
    result["budgets"] = {"incremental_market_data_calls": prior.get("market_data_calls", 0),
                         "incremental_web_candidates": 0,
                         "incremental_agent_calls": 0,
                         "incremental_spend_usd": (prior.get("vendor_cost_usd")
                                                   if prior.get("market_data_calls", 0)
                                                   else 0.0),
                         "reason": "Web and LLM incremental research remain disabled."}
    result["control_cost_usd"] = ebd_result.get("cost_usd")
    result["control_agent_calls"] = ebd_result.get("agent_calls")
    result["control_web_calls"] = ebd_result.get("web_calls")
    stats = ebd_result.get("stats") or {}
    result["control_elapsed_ms"] = stats.get("elapsed_ms")
    result["control_web_candidates"] = sum(
        int(value) for value in (stats.get("web_statuses") or {}).values()
    )
    if run_time and _time(run_time["created_at"]) and _time(run_time["completed_at"]):
        local_start = _time(run_time["created_at"]).astimezone().replace(
            tzinfo=None).isoformat(timespec="seconds")
        local_end = _time(run_time["completed_at"]).astimezone().replace(
            tzinfo=None).isoformat(timespec="seconds")
        usage = conn.execute(
            """SELECT COUNT(*),COALESCE(SUM(prompt_tokens),0),
                      COALESCE(SUM(completion_tokens),0),
                      COALESCE(SUM(CASE WHEN retry_index>0 THEN 1 ELSE 0 END),0),
                      COALESCE(SUM(CASE WHEN status NOT IN ('ok','success') THEN 1 ELSE 0 END),0)
                 FROM llm_usage_logs WHERE job_name='emerging_discovery_full'
                  AND created_at BETWEEN ? AND ?""",
            (local_start, local_end),
        ).fetchone()
        result["control_llm_usage"] = {
            "attempts": usage[0], "input_tokens": usage[1],
            "output_tokens": usage[2], "retries": usage[3],
            "failed_attempts": usage[4],
        }
        web = conn.execute(
            """SELECT COUNT(*),COALESCE(SUM(search_calls),0),
                      COALESCE(SUM(fetch_calls),0),COALESCE(SUM(cache_hits),0),
                      COALESCE(SUM(estimated_cost),0)
                 FROM web_research_requests WHERE mode='EMERGING_DISCOVERY'
                  AND created_at BETWEEN ? AND ?""",
            (run_time["created_at"], run_time["completed_at"]),
        ).fetchone()
        result["control_web_usage"] = {
            "requests": web[0], "search_calls": web[1],
            "fetch_calls": web[2], "cache_hits": web[3],
            "recorded_estimated_cost": web[4],
            "vendor_cost_verified": False,
        }
    result["quality_cases_created"] = 0
    conn.execute(
        """INSERT INTO ebd_funnel_experiment_runs
           (ebd_run_id,version,source_as_of,completed_at,status,snapshot_json,result_json)
           VALUES (?,?,?,?,?,?,?) ON CONFLICT(ebd_run_id) DO NOTHING""",
        (run_id, VERSION, snapshot["as_of"],
         datetime.now(timezone.utc).isoformat(timespec="seconds"), result["status"],
         json.dumps(snapshot, sort_keys=True, ensure_ascii=False),
         json.dumps(result, sort_keys=True, ensure_ascii=False)),
    )
    conn.commit()
    return result


def record_failure(conn: Any, ebd_result: dict[str, Any], error: Exception,
                   *, invocation_source: str = "DIRECT") -> None:
    run_id = ebd_result.get("run_id")
    snapshot = (ebd_result.get("stats") or {}).get("limit_shadow")
    if not run_id or not snapshot:
        return
    payload = {"version": VERSION, "ebd_run_id": run_id,
               "status": "ERROR", "invocation_source": invocation_source,
               "error_type": type(error).__name__,
               "source_fingerprint": snapshot.get("ranked_source_fingerprint")}
    conn.execute(
        """INSERT INTO ebd_funnel_experiment_runs
           (ebd_run_id,version,source_as_of,completed_at,status,snapshot_json,result_json,error)
           VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(ebd_run_id) DO NOTHING""",
        (run_id, VERSION, snapshot["as_of"],
         datetime.now(timezone.utc).isoformat(timespec="seconds"), "ERROR",
         json.dumps(snapshot, sort_keys=True, ensure_ascii=False),
         json.dumps(payload, sort_keys=True), str(error)[:400]),
    )
    conn.commit()


def status(cfg: Any, conn: Any) -> dict[str, Any]:
    total_runs = conn.execute(
        "SELECT COUNT(*) FROM ebd_funnel_experiment_runs"
    ).fetchone()[0]
    comparable_runs = conn.execute(
        """SELECT COUNT(*) FROM ebd_funnel_experiment_runs
           WHERE status IN ('ROUTING_ONLY_COMPARABLE','FULL_RESEARCH_COMPARABLE')
             AND json_extract(result_json,'$.invocation_source')='SCHEDULED'"""
    ).fetchone()[0]
    natural_routing_runs = conn.execute(
        """SELECT COUNT(*) FROM ebd_funnel_experiment_runs
           WHERE status IN ('ROUTING_ONLY_COMPARABLE','ROUTING_ONLY_PARTIAL_COVERAGE',
                            'FULL_RESEARCH_COMPARABLE')
             AND json_extract(result_json,'$.invocation_source')='SCHEDULED'"""
    ).fetchone()[0]
    full_research_runs = conn.execute(
        """SELECT COUNT(*) FROM ebd_funnel_experiment_runs
           WHERE status='FULL_RESEARCH_COMPARABLE'
             AND json_extract(result_json,'$.invocation_source')='SCHEDULED'"""
    ).fetchone()[0]
    rows = conn.execute(
        "SELECT ebd_run_id,completed_at,status,result_json FROM ebd_funnel_experiment_runs "
        "ORDER BY id DESC LIMIT 10"
    ).fetchall()
    runs = [json.loads(row["result_json"]) for row in rows]
    quality = quality_queue.health(cfg, conn)
    tz = ZoneInfo(str((cfg.emerging_discovery_cfg.get("schedules") or {}).get(
        "timezone", "America/New_York")))
    now = datetime.now(tz)
    h, m = map(int, str((cfg.emerging_discovery_cfg.get("schedules") or {}).get(
        "nightly_full", {}).get("time", "19:10")).split(":"))
    next_run = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if next_run <= now:
        next_run += timedelta(days=1)
    while next_run.weekday() >= 5:
        next_run += timedelta(days=1)
    latest = runs[0] if runs else None
    latest_summary = None
    if latest:
        states = {}
        for row in latest.get("market_cap_resolutions") or []:
            states[row["state"]] = states.get(row["state"], 0) + 1
        latest_summary = {
            "ebd_run_id": latest.get("ebd_run_id"),
            "source_as_of": latest.get("as_of"),
            "status": latest.get("status"),
            "comparison_mode": latest.get("comparison_mode"),
            "invocation_source": latest.get("invocation_source"),
            "source_pool_complete": latest.get("source_pool_complete"),
            "source_fingerprint": latest.get("source_fingerprint"),
            "source_snapshot_id": latest.get("source_snapshot_id"),
            "ebd_version": latest.get("ebd_version"),
            "eit_version": latest.get("eit_version"),
            "time_alignment": latest.get("time_alignment"),
            "control_metadata_after_source_cutoff_count": len(
                latest.get("control_metadata_after_source_cutoff") or []),
            "control_metadata_timestamp_unknown_count": len(
                latest.get("control_metadata_timestamp_unknown") or []),
            "variants": latest.get("variants"),
            "routing_coverage": latest.get("routing_coverage"),
            "market_cap_states": states,
            "routing_difference_rows": len(latest.get("incremental_candidates") or []),
            "additional_eligible_unique_issuers": len({
                row.get("issuer_id") or row.get("ticker")
                for row in latest.get("incremental_candidates") or []
                if row.get("new_eligible_issuer")}),
            "incremental_candidate_sample": (latest.get("incremental_candidates") or [])[:10],
            "additional_verified_inflections": None,
            "additional_eit_validated_candidates": None,
            "control_cost_usd": latest.get("control_cost_usd"),
            "control_llm_usage": latest.get("control_llm_usage"),
            "control_web_usage": latest.get("control_web_usage"),
            "control_elapsed_ms": latest.get("control_elapsed_ms"),
            "incremental_cost_usd": latest.get("budgets", {}).get("incremental_spend_usd"),
            "preflight": {key: value for key, value in (latest.get("preflight") or {}).items()
                          if key != "results"},
        }
    unknown_incremental_cost = any(
        r.get("budgets", {}).get("incremental_spend_usd") is None and
        r.get("budgets", {}).get("incremental_market_data_calls", 0) > 0
        for r in runs)
    queue = quality.get("queue") or {}
    throughput = quality.get("throughput") or {}
    local_cut = (datetime.now() - timedelta(hours=24)).isoformat(timespec="seconds")
    quality_cost = conn.execute(
        """SELECT COALESCE(SUM(COALESCE(actual_cost_usd,estimated_cost_usd,0)),0)
           FROM llm_usage_logs WHERE job_name LIKE 'quality_emerging%'
             AND created_at>=?""", (local_cut,),
    ).fetchone()[0]
    quality_summary = {
        "operational_status": quality.get("operational_status"),
        "health_reason": quality.get("operational_reason"),
        "last_success": quality.get("last_success"),
        "last_actual_run": quality.get("last_actual_run"),
        "last_error": quality.get("last_error"),
        "latest_report_status": quality.get("latest_report_status"),
        "raw_unresolved": queue.get("raw_unresolved"),
        "actionable_pending": queue.get("actionable_review_pending"),
        "must_review_pending": queue.get("must_review_pending"),
        "selected_sample_pending": queue.get("sample_review_selected"),
        "deferred_sample_pending": queue.get("sample_review_deferred"),
        "archived_legacy": queue.get("archived_legacy"),
        "in_progress": queue.get("in_progress"),
        "claimable_now": queue.get("claimable_now"),
        "oldest_actionable_age_hours": queue.get("oldest_actionable_age_hours"),
        "created_24h": throughput.get("created_24h"),
        "completed_24h": throughput.get("completed_24h"),
        "net_actionable_change_24h": queue.get("actionable_net_queue_change_24h"),
        "observed_llm_cost_24h_usd": round(float(quality_cost or 0), 6),
    }
    overall = ("EXPERIMENT_DEGRADED" if latest and latest.get("status") == "ERROR"
               else "EXPERIMENT_RUNNING_INSUFFICIENT_PROSPECTIVE_SAMPLE"
               if comparable_runs < 5 else "ROUTING_CHECKPOINT_DUE"
               if comparable_runs < 10 else "TEN_RUN_ROUTING_REVIEW_DUE")
    return {"version": VERSION,
            "status": overall,
            "experiment_mode": "FULL_RESEARCH" if full_research_runs else "ROUTING_ONLY",
            "completed_comparable_runs": comparable_runs,
            "completed_natural_routing_observations": natural_routing_runs,
            "completed_full_research_runs": full_research_runs,
            "fully_researched_verified": {"CONTROL": None, "EXPANDED": None,
                                           "ELIGIBILITY_FIRST": None},
            "additional_verified_inflections": None,
            "additional_eit_validated_candidates": None,
            "scheduled_receipts": total_runs,
            "next_expected_run": next_run.isoformat(),
            "latest": latest_summary,
            "control_cost_usd_10_runs": round(sum(float(r.get("control_cost_usd") or 0)
                                                  for r in runs), 6),
            "incremental_cost_usd_10_runs": None if unknown_incremental_cost else 0.0,
            "quality_auditor": quality_summary,
            "safety": {"core": "UNCHANGED_BY_EXPERIMENT",
                       "production_ebd_filters": "UNCHANGED_BY_EXPERIMENT",
                       "eit_real_capital": "DISABLED" if not cfg.emerging_inflection_trading_cfg.get(
                           "eit_capital_enabled", False) else "ENABLED_UNEXPECTEDLY"},
            "real_capital_enabled": bool(cfg.emerging_inflection_trading_cfg.get(
                "eit_capital_enabled", False))}
