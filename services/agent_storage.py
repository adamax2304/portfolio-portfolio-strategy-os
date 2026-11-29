"""SQLite helpers for LLM usage, agent runs, briefs and decision audit."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from typing import Any


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def normalize_confidence(value: Any) -> tuple[float | None, float | None, str]:
    """Normalize legacy probability fractions to the canonical 0-100 scale."""
    try:
        raw = float(value) if value is not None else None
    except (TypeError, ValueError):
        return None, None, "UNAVAILABLE"
    if raw is None or raw < 0 or raw > 100:
        return None, raw, "INVALID"
    if 0 < raw <= 1:
        return round(raw * 100.0, 2), raw, "FRACTION_NORMALIZED"
    return round(raw, 2), raw, "PERCENT"


def normalize_output_confidences(output_data: dict[str, Any]) -> dict[str, Any]:
    """Normalize all common agent confidence fields after schema validation."""
    output = dict(output_data or {})
    contract: dict[str, dict[str, Any]] = {}
    for key in ("confidence", "adjusted_confidence"):
        if output.get(key) is None:
            continue
        normalized, raw, scale = normalize_confidence(output.get(key))
        if normalized is not None:
            output[key] = normalized
        contract[key] = {"raw": raw, "normalized_percent": normalized, "scale": scale}
    decisions = output.get("decisions")
    if isinstance(decisions, list):
        normalized_decisions = []
        for index, item in enumerate(decisions):
            row = dict(item) if isinstance(item, dict) else item
            if isinstance(row, dict) and row.get("adjusted_confidence") is not None:
                normalized, raw, scale = normalize_confidence(row.get("adjusted_confidence"))
                if normalized is not None:
                    row["adjusted_confidence"] = normalized
                contract[f"decisions[{index}].adjusted_confidence"] = {
                    "raw": raw, "normalized_percent": normalized, "scale": scale,
                }
            normalized_decisions.append(row)
        output["decisions"] = normalized_decisions
    if contract:
        output["_confidence_contract"] = contract
    return output


def log_llm_usage(conn, *, run_id: int | None, job_name: str | None,
                  agent_name: str, model: str, model_role: str | None = None,
                  prompt_tokens: int = 0,
                  completion_tokens: int = 0, reasoning_tokens: int = 0,
                  estimated_cost_usd: float = 0.0,
                  actual_cost_usd: float | None = None, status: str,
                  error: str | None = None, request_hash: str | None = None,
                  response_id: str | None = None,
                  finish_reason: str | None = None,
                  request_id: str | None = None,
                  selected_tier: str | None = None,
                  task_type: str | None = None,
                  retry_index: int = 0,
                  is_review: bool = False,
                  is_shadow: bool = False,
                  latency_ms: float | None = None) -> int:
    cur = conn.execute(
        """INSERT INTO llm_usage_logs
           (created_at, run_id, job_name, agent_name, model, model_role, provider,
            prompt_tokens, completion_tokens, reasoning_tokens, total_tokens,
            estimated_cost_usd, actual_cost_usd, status, error, request_hash,
            response_id, finish_reason, request_id, selected_tier, task_type,
            retry_index, is_review, is_shadow, latency_ms)
           VALUES (?,?,?,?,?,?,'openrouter',?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), run_id, job_name, agent_name, model, model_role, int(prompt_tokens),
         int(completion_tokens), int(reasoning_tokens),
         int(prompt_tokens) + int(completion_tokens) + int(reasoning_tokens),
         float(estimated_cost_usd), actual_cost_usd, status, error,
         request_hash, response_id, finish_reason, request_id, selected_tier,
         task_type, int(retry_index), int(bool(is_review)), int(bool(is_shadow)),
         latency_ms),
    )
    conn.commit()
    return int(cur.lastrowid)


def start_llm_routing_request(
        conn, *, request_id: str, run_id: int | None, job_name: str | None,
        agent_name: str, task_type: str, selected_tier: str, selected_model: str,
        routing_reason: str, escalation_reason: str | None, metadata: dict[str, Any],
        ticker: str | None, mode: str | None, independent_review_required: bool,
        review_model: str | None = None, parent_request_id: str | None = None,
        is_shadow: bool = False) -> int:
    cur = conn.execute(
        """INSERT INTO llm_routing_requests
           (request_id,parent_request_id,created_at,run_id,job_name,agent_name,
            task_type,selected_tier,selected_model,routing_reason,escalation_reason,
            metadata_json,ticker,mode,is_shadow,independent_review_required,
            review_model,status)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'routing')""",
        (request_id, parent_request_id, _now(), run_id, job_name, agent_name,
         task_type, selected_tier, selected_model, routing_reason,
         escalation_reason, _json(metadata), ticker, mode, int(bool(is_shadow)),
         int(bool(independent_review_required)), review_model),
    )
    conn.commit()
    return int(cur.lastrowid)


def finish_llm_routing_request(
        conn, request_id: str, *, status: str, prompt_tokens: int = 0,
        completion_tokens: int = 0, cost_usd: float = 0.0,
        latency_ms: float | None = None, tool_calls: int = 0,
        structured_output_valid: bool = False, retry_count: int = 0,
        confidence: float | None = None, review_status: str | None = None,
        model_disagreement: bool = False,
        final_downstream_action: str | None = None,
        escalation_reason: str | None = None,
        independent_review_required: bool | None = None) -> None:
    conn.execute(
        """UPDATE llm_routing_requests
           SET completed_at=?, status=?, prompt_tokens=?, completion_tokens=?,
               cost_usd=?, latency_ms=?, tool_calls=?, structured_output_valid=?,
               retry_count=?, confidence=?, review_status=?, model_disagreement=?,
               final_downstream_action=?,
               escalation_reason=COALESCE(?, escalation_reason),
               independent_review_required=COALESCE(?, independent_review_required)
           WHERE request_id=?""",
        (_now(), status, int(prompt_tokens), int(completion_tokens), float(cost_usd),
         latency_ms, int(tool_calls), int(bool(structured_output_valid)),
         int(retry_count), confidence, review_status, int(bool(model_disagreement)),
         final_downstream_action, escalation_reason,
         None if independent_review_required is None else int(independent_review_required),
         request_id),
    )
    conn.commit()


def save_llm_shadow_evaluation(
        conn, *, parent_request_id: str, selected_tier: str, selected_model: str,
        status: str, schema_valid: bool, output_data: dict[str, Any] | None,
        error: str | None, prompt_tokens: int, completion_tokens: int,
        cost_usd: float, latency_ms: float | None) -> int:
    cur = conn.execute(
        """INSERT INTO llm_shadow_evaluations
           (created_at,parent_request_id,selected_tier,selected_model,status,
            schema_valid,output_json,error,prompt_tokens,completion_tokens,cost_usd,
            latency_ms)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), parent_request_id, selected_tier, selected_model, status,
         int(bool(schema_valid)), _json(output_data), error, int(prompt_tokens),
         int(completion_tokens), float(cost_usd), latency_ms),
    )
    conn.commit()
    return int(cur.lastrowid)


def llm_routing_metrics(conn, *, since_iso: str) -> dict[str, Any]:
    """Aggregate logical requests; shadow evaluations are reported separately."""
    total = conn.execute(
        """SELECT COUNT(*) AS calls, COALESCE(SUM(cost_usd),0) AS cost,
                  COALESCE(AVG(latency_ms),0) AS latency,
                  COALESCE(SUM(independent_review_required),0) AS reviews
           FROM llm_routing_requests WHERE created_at>=? AND is_shadow=0""",
        (since_iso,),
    ).fetchone()
    calls = int(total["calls"] or 0)
    tier_rows = conn.execute(
        """SELECT selected_tier AS tier, COUNT(*) AS calls,
                  COALESCE(SUM(COALESCE(actual_cost_usd,estimated_cost_usd)),0) AS cost_usd
           FROM llm_usage_logs
           WHERE created_at>=? AND is_shadow=0 AND selected_tier IS NOT NULL
           GROUP BY selected_tier ORDER BY calls DESC""",
        (since_iso,),
    ).fetchall()
    tiers = [dict(row) for row in tier_rows]
    inference_calls = sum(int(row["calls"] or 0) for row in tiers)
    primary_tiers = [dict(row) for row in conn.execute(
        """SELECT selected_tier AS tier, COUNT(*) AS calls
           FROM llm_routing_requests
           WHERE created_at>=? AND is_shadow=0
           GROUP BY selected_tier ORDER BY calls DESC""",
        (since_iso,),
    ).fetchall()]
    agents = [dict(row) for row in conn.execute(
        """SELECT agent_name, task_type, COUNT(*) AS calls,
                  COALESCE(SUM(cost_usd),0) AS cost_usd,
                  COALESCE(AVG(latency_ms),0) AS avg_latency_ms
           FROM llm_routing_requests
           WHERE created_at>=? AND is_shadow=0
           GROUP BY agent_name,task_type ORDER BY cost_usd DESC""",
        (since_iso,),
    ).fetchall()]
    for row in tiers:
        row["pct"] = round(
            100.0 * int(row["calls"]) / inference_calls, 2
        ) if inference_calls else 0.0
    review_calls_row = conn.execute(
        """SELECT COUNT(DISTINCT request_id) AS calls FROM llm_usage_logs
           WHERE created_at>=? AND is_shadow=0 AND is_review=1""", (since_iso,),
    ).fetchone()
    review_calls = int(review_calls_row["calls"] or 0)
    shadow_rows = [dict(row) for row in conn.execute(
        """SELECT selected_tier AS tier, COUNT(*) AS calls,
                  COALESCE(SUM(cost_usd),0) AS cost_usd,
                  COALESCE(SUM(schema_valid),0) AS valid_calls
           FROM llm_shadow_evaluations WHERE created_at>=?
           GROUP BY selected_tier ORDER BY calls DESC""", (since_iso,),
    ).fetchall()]
    shadow_calls = sum(int(row["calls"] or 0) for row in shadow_rows)
    shadow_cost = sum(float(row["cost_usd"] or 0.0) for row in shadow_rows)
    for row in shadow_rows:
        row["pct"] = round(
            100.0 * int(row["calls"] or 0) / shadow_calls, 2
        ) if shadow_calls else 0.0
    return {
        "calls": calls,
        "inference_calls": inference_calls,
        "cost_usd": round(float(total["cost"] or 0.0), 6),
        "average_cost_usd": round(float(total["cost"] or 0.0) / calls, 6) if calls else 0.0,
        "average_latency_ms": round(float(total["latency"] or 0.0), 1),
        "independent_review_count": review_calls,
        "independent_review_rate_pct": round(
            100.0 * review_calls / calls, 2
        ) if calls else 0.0,
        "tiers": tiers,
        "primary_tiers": primary_tiers,
        "agents": agents,
        "shadow_calls": shadow_calls,
        "shadow_cost_usd": round(shadow_cost, 6),
        "shadow_tiers": shadow_rows,
    }


def llm_routing_warnings(conn, *, since_iso: str,
                         review_rate_warn_pct: float = 5.0,
                         minimum_calls: int = 10,
                         distribution_shift_warn_pct: float = 20.0) -> list[str]:
    metrics = llm_routing_metrics(conn, since_iso=since_iso)
    warnings: list[str] = []
    if (metrics["calls"] >= minimum_calls
            and metrics["independent_review_rate_pct"] > review_rate_warn_pct):
        warnings.append(
            "independent review rate is abnormal: "
            f"{metrics['independent_review_rate_pct']:.2f}% > {review_rate_warn_pct:.2f}%"
        )
    review_tier = next(
        (row for row in metrics["tiers"] if row.get("tier") == "review"), None
    )
    if (review_tier and metrics["calls"] >= minimum_calls
            and float(review_tier.get("pct") or 0.0) > review_rate_warn_pct):
        warnings.append(
            f"review-tier inference rate is abnormal: {float(review_tier['pct']):.2f}%"
        )
    try:
        current_start = datetime.fromisoformat(since_iso)
        baseline_start = (current_start - timedelta(days=7)).isoformat(timespec="seconds")
        baseline_rows = conn.execute(
            """SELECT selected_tier AS tier, COUNT(*) AS calls
               FROM llm_usage_logs
               WHERE created_at>=? AND created_at<? AND is_shadow=0
                 AND selected_tier IS NOT NULL
               GROUP BY selected_tier""",
            (baseline_start, since_iso),
        ).fetchall()
        baseline_total = sum(int(row["calls"] or 0) for row in baseline_rows)
        if metrics["inference_calls"] >= minimum_calls and baseline_total >= minimum_calls:
            current_pct = {str(row["tier"]): float(row["pct"] or 0.0)
                           for row in metrics["tiers"]}
            baseline_pct = {
                str(row["tier"]): 100.0 * int(row["calls"] or 0) / baseline_total
                for row in baseline_rows
            }
            for tier in sorted(set(current_pct) | set(baseline_pct)):
                shift = current_pct.get(tier, 0.0) - baseline_pct.get(tier, 0.0)
                if abs(shift) >= distribution_shift_warn_pct:
                    warnings.append(
                        f"{tier} tier mix shifted {shift:+.1f}pp versus prior 7-day baseline"
                    )
    except (TypeError, ValueError):
        pass
    return warnings


def usage_total_since(conn, since_iso: str, model_role: str | None = None) -> float:
    sql = """SELECT COALESCE(SUM(COALESCE(actual_cost_usd, estimated_cost_usd)), 0) AS total
             FROM llm_usage_logs WHERE created_at >= ?"""
    params: list[Any] = [since_iso]
    if model_role:
        sql += " AND model_role=?"
        params.append(model_role)
    row = conn.execute(sql, params).fetchone()
    return float(row["total"] or 0.0)


def daily_usage_total(conn, on_date: date | None = None) -> float:
    d = on_date or date.today()
    return usage_total_since(conn, datetime.combine(d, datetime.min.time()).isoformat())


def monthly_usage_total(conn, on_date: date | None = None) -> float:
    d = (on_date or date.today()).replace(day=1)
    return usage_total_since(conn, datetime.combine(d, datetime.min.time()).isoformat())


def daily_usage_total_for_role(conn, model_role: str,
                               on_date: date | None = None) -> float:
    d = on_date or date.today()
    return usage_total_since(
        conn, datetime.combine(d, datetime.min.time()).isoformat(), model_role=model_role
    )


def monthly_usage_total_for_role(conn, model_role: str,
                                 on_date: date | None = None) -> float:
    d = (on_date or date.today()).replace(day=1)
    return usage_total_since(
        conn, datetime.combine(d, datetime.min.time()).isoformat(), model_role=model_role
    )


def routine_call_count(conn, run_id: int | None) -> int:
    if run_id is None:
        return 0
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM llm_usage_logs WHERE run_id=? AND status NOT IN ('budget_exceeded','missing_api_key','disabled')",
        (run_id,),
    ).fetchone()
    return int(row["n"] or 0)


def agent_call_count_today(conn, agent_name: str) -> int:
    start = datetime.combine(date.today(), datetime.min.time()).isoformat()
    row = conn.execute(
        """SELECT COUNT(*) AS n FROM llm_usage_logs
           WHERE agent_name=? AND created_at>=?
             AND status NOT IN ('budget_exceeded','missing_api_key','disabled')""",
        (agent_name, start),
    ).fetchone()
    return int(row["n"] or 0)


def agent_usage_since(conn, agent_name: str, since_iso: str) -> float:
    row = conn.execute(
        """SELECT COALESCE(SUM(COALESCE(actual_cost_usd, estimated_cost_usd)), 0) AS total
           FROM llm_usage_logs WHERE agent_name=? AND created_at>=?""",
        (agent_name, since_iso),
    ).fetchone()
    return float(row["total"] or 0.0)


def agents_usage_since(conn, agent_names: list[str] | tuple[str, ...] | set[str],
                       since_iso: str) -> float:
    names = sorted({str(name) for name in agent_names if str(name)})
    if not names:
        return 0.0
    placeholders = ",".join("?" for _ in names)
    row = conn.execute(
        f"""SELECT COALESCE(SUM(COALESCE(actual_cost_usd, estimated_cost_usd)), 0) AS total
               FROM llm_usage_logs WHERE created_at>=?
                AND agent_name IN ({placeholders})""",
        [since_iso, *names],
    ).fetchone()
    return float(row["total"] or 0.0)


def agents_call_count_since(conn, agent_names: list[str] | tuple[str, ...] | set[str],
                            since_iso: str) -> int:
    names = sorted({str(name) for name in agent_names if str(name)})
    if not names:
        return 0
    placeholders = ",".join("?" for _ in names)
    row = conn.execute(
        f"""SELECT COUNT(*) AS n FROM llm_usage_logs
               WHERE created_at>=? AND agent_name IN ({placeholders})
                 AND status NOT IN ('budget_exceeded','missing_api_key','disabled')""",
        [since_iso, *names],
    ).fetchone()
    return int(row["n"] or 0)


def save_agent_run(conn, *, run_id: int | None, job_name: str | None,
                   agent_name: str, model: str, status: str,
                   input_data: dict[str, Any], output_data: dict[str, Any] | None,
                   schema_valid: bool, fallback_used: bool,
                   ticker: str | None = None, mode: str | None = None,
                   error: str | None = None, cost_usd: float = 0.0,
                   latency_ms: float | None = None, input_tokens: int = 0,
                   output_tokens: int = 0, cache_hit: bool = False,
                   decision_before: str | None = None,
                   decision_after: str | None = None,
                   amount_before: float | None = None,
                   amount_after: float | None = None,
                   confidence_before: float | None = None,
                   confidence_after: float | None = None,
                   impact_type: str | None = None) -> int:
    # Preserve a contract already attached by AgentRunner before the
    # idempotent normalization below replaces its display value with 0-100.
    original_confidence_contract = dict((output_data or {}).get("_confidence_contract") or {})
    output_data = normalize_output_confidences(output_data) if output_data else None
    verdict = None
    confidence = None
    confidence_raw = None
    confidence_scale = "UNAVAILABLE"
    if output_data:
        verdict = (output_data.get("verdict") or output_data.get("decision_support")
                   or output_data.get("recommended_signal_state")
                   or output_data.get("position_status")
                   or output_data.get("thesis_status")
                   or output_data.get("portfolio_effect")
                   or output_data.get("status"))
        confidence, confidence_raw, confidence_scale = normalize_confidence(
            output_data.get("confidence")
        )
        # AgentRunner normalizes once before a result reaches storage. Preserve
        # that original fractional value instead of treating the normalized
        # percentage as the source value a second time.
        persisted_contract = original_confidence_contract.get("confidence") or (
            output_data.get("_confidence_contract") or {}
        ).get("confidence")
        if isinstance(persisted_contract, dict):
            confidence_raw = persisted_contract.get("raw", confidence_raw)
            confidence_scale = str(persisted_contract.get("scale") or confidence_scale)
    cur = conn.execute(
        """INSERT INTO agent_runs
           (created_at, run_id, job_name, agent_name, ticker, mode, model, status,
            verdict, confidence, confidence_raw, confidence_scale, input_json, output_json, schema_valid,
            fallback_used, error, cost_usd,latency_ms,input_tokens,output_tokens,
            cache_hit,decision_before,decision_after,amount_before,amount_after,
            confidence_before,confidence_after,impact_type)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), run_id, job_name, agent_name, ticker, mode, model, status,
         verdict, confidence, confidence_raw, confidence_scale, _json(input_data), _json(output_data),
         int(schema_valid), int(fallback_used), error, float(cost_usd), latency_ms,
         int(input_tokens), int(output_tokens), int(bool(cache_hit)), decision_before,
         decision_after, amount_before, amount_after, confidence_before,
         confidence_after, impact_type),
    )
    conn.commit()
    return int(cur.lastrowid)


def save_cached_agent_use(conn, *, run_id: int | None, job_name: str | None,
                          agent_name: str, ticker: str, mode: str,
                          input_data: dict[str, Any], output_data: dict[str, Any],
                          decision_before: str | None = None,
                          decision_after: str | None = None,
                          amount_before: float | None = None,
                          amount_after: float | None = None) -> int:
    """Persist observability for a reused result without counting an API call."""
    return save_agent_run(
        conn, run_id=run_id, job_name=job_name, agent_name=agent_name,
        model="cache", status="cached", input_data=input_data,
        output_data=output_data, schema_valid=True, fallback_used=False,
        ticker=ticker, mode=mode, cost_usd=0.0, latency_ms=0.0,
        input_tokens=0, output_tokens=0, cache_hit=True,
        decision_before=decision_before, decision_after=decision_after,
        amount_before=amount_before, amount_after=amount_after,
        impact_type="NO_IMPACT",
    )


def save_research_brief(conn, brief: dict[str, Any], *, run_id: int | None,
                        source_agent_run_id: int, ttl_hours: float,
                        context_version: int = 2) -> int:
    now = datetime.now()
    cur = conn.execute(
        """INSERT INTO research_briefs
           (created_at, valid_until, run_id, ticker, mode, summary,
             bull_case_json, bear_case_json, catalysts_json, risks_json,
             what_changed, decision_support, confidence, source_agent_run_id,
             context_version)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (now.isoformat(timespec="seconds"),
         (now + timedelta(hours=ttl_hours)).isoformat(timespec="seconds"),
         run_id, brief["ticker"].upper(), brief["mode"], brief["summary"],
         _json(brief["bull_case"]), _json(brief["bear_case"]),
         _json(brief["catalysts"]), _json(brief["risks"]), brief["what_changed"],
          brief["decision_support"], float(brief["confidence"]), source_agent_run_id,
          int(context_version)),
    )
    conn.commit()
    return int(cur.lastrowid)


def cached_research_brief(conn, ticker: str, mode: str,
                          context_version: int = 2) -> dict[str, Any] | None:
    row = conn.execute(
        """SELECT * FROM research_briefs
           WHERE ticker=? AND mode=? AND valid_until>=? AND context_version=?
           ORDER BY id DESC LIMIT 1""",
        (ticker.upper(), mode, _now(), int(context_version)),
    ).fetchone()
    if not row:
        return None
    return {
        "ticker": row["ticker"], "mode": row["mode"], "summary": row["summary"],
        "bull_case": json.loads(row["bull_case_json"] or "[]"),
        "bear_case": json.loads(row["bear_case_json"] or "[]"),
        "catalysts": json.loads(row["catalysts_json"] or "[]"),
        "risks": json.loads(row["risks_json"] or "[]"),
        "what_changed": row["what_changed"], "decision_support": row["decision_support"],
        "confidence": row["confidence"], "cached": True,
        "created_at": row["created_at"],
    }


def save_news_review(conn, source_item: dict[str, Any], review: dict[str, Any],
                     source_agent_run_id: int) -> int:
    cur = conn.execute(
        """INSERT INTO news_event_reviews
            (created_at, ticker, headline, url, source, source_tier, ingest_provider,
             published_at, event_type,
             event_strength, sentiment, catalyst_quality, already_priced_in,
             affected_modes_json, summary, red_flags_json, source_agent_run_id)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), review.get("ticker", source_item.get("ticker", "")).upper(),
          review["headline"], source_item.get("url"), source_item.get("source"),
          source_item.get("source_tier"), source_item.get("ingest_provider"),
          source_item.get("published_at"), review["event_type"],
         review["event_strength"], review["sentiment"], review["catalyst_quality"],
         review["already_priced_in"], _json(review["affected_modes"]),
         review["summary"], _json(review["red_flags"]), source_agent_run_id),
    )
    conn.commit()
    return int(cur.lastrowid)


def cached_news_review(conn, ticker: str, headline: str, ttl_hours: float) -> dict[str, Any] | None:
    since = (datetime.now() - timedelta(hours=ttl_hours)).isoformat(timespec="seconds")
    row = conn.execute(
        """SELECT * FROM news_event_reviews
           WHERE ticker=? AND headline=? AND created_at>=?
             AND source_tier IS NOT NULL
           ORDER BY id DESC LIMIT 1""",
        (ticker.upper(), headline, since),
    ).fetchone()
    if not row:
        return None
    out = dict(row)
    out["affected_modes"] = json.loads(out.get("affected_modes_json") or "[]")
    out["red_flags"] = json.loads(out.get("red_flags_json") or "[]")
    out["cached"] = True
    return out


def save_discovery_scout_candidate(
    conn, candidate: dict[str, Any], *, run_id: int | None,
    job_name: str | None, source_agent_run_id: int | None,
    ttl_hours: float,
) -> int:
    now = datetime.now()
    valid_until = now + timedelta(hours=max(float(ttl_hours), 0.0))
    values = (
        now.isoformat(timespec="seconds"), now.isoformat(timespec="seconds"),
        valid_until.isoformat(timespec="seconds"), run_id, job_name,
        str(candidate["ticker"]).upper(), candidate.get("analysis_ticker"),
        candidate["recommended_mode"], candidate["decision"], candidate["status"],
        float(candidate.get("priority_score") or 0.0),
        float(candidate.get("deterministic_score") or 0.0),
        float(candidate.get("confidence") or 0.0), candidate.get("event_type"),
        candidate.get("source"), candidate.get("source_tier"),
        candidate.get("headline"), candidate.get("url"), candidate.get("published_at"),
        candidate.get("freshness_status"), int(bool(candidate.get("verified_catalyst"))),
        int(bool(candidate.get("requires_opening_confirmation"))),
        _json(candidate.get("evidence")), _json(candidate.get("output")),
        source_agent_run_id, candidate["fingerprint"],
    )
    cur = conn.execute(
        """INSERT INTO discovery_scout_candidates
           (created_at, last_seen_at, valid_until, run_id, job_name, ticker,
            analysis_ticker, recommended_mode, decision, status, priority_score,
            deterministic_score, confidence, event_type, source, source_tier,
            headline, url, published_at, freshness_status, verified_catalyst,
            requires_opening_confirmation, evidence_json, output_json,
            source_agent_run_id, fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(fingerprint) DO UPDATE SET
             last_seen_at=excluded.last_seen_at,
             valid_until=excluded.valid_until,
             run_id=excluded.run_id,
             job_name=excluded.job_name,
             decision=excluded.decision,
             status=excluded.status,
             priority_score=excluded.priority_score,
             deterministic_score=excluded.deterministic_score,
             confidence=excluded.confidence,
             freshness_status=excluded.freshness_status,
             verified_catalyst=excluded.verified_catalyst,
             requires_opening_confirmation=excluded.requires_opening_confirmation,
             evidence_json=excluded.evidence_json,
             output_json=excluded.output_json,
             source_agent_run_id=excluded.source_agent_run_id""",
        values,
    )
    conn.commit()
    row = conn.execute(
        "SELECT id FROM discovery_scout_candidates WHERE fingerprint=?",
        (candidate["fingerprint"],),
    ).fetchone()
    return int(row["id"]) if row else 0


def recent_discovery_scout_candidates(conn, *, limit: int = 30,
                                      active_only: bool = False) -> list[dict[str, Any]]:
    where = "WHERE valid_until>=?" if active_only else ""
    params: list[Any] = [_now()] if active_only else []
    params.append(max(int(limit), 1))
    rows = conn.execute(
        f"""SELECT * FROM discovery_scout_candidates {where}
            ORDER BY last_seen_at DESC, priority_score DESC LIMIT ?""",
        params,
    ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["evidence"] = json.loads(item.get("evidence_json") or "{}")
        item["output"] = json.loads(item.get("output_json") or "{}")
        out.append(item)
    return out


def with_verified_release_context(conn, agent_name: str, ticker: str | None,
                                  payload: dict[str, Any]) -> dict[str, Any]:
    """Reserve citable space for verified release facts in compact EBD prompts."""
    if agent_name not in {
        "emerging_discovery_analyst", "emerging_business_analyst", "emerging_theme_mapper",
    } or not ticker:
        return payload
    pack = payload.get("candidate_pack") or {}
    issuer = pack.get("issuer_id")
    selected = payload.get("evidence_registry")
    if (not issuer or ticker.upper() != pack.get("ticker")
            or not isinstance(selected, list)):
        return payload
    try:
        point = datetime.fromisoformat(str(pack.get("as_of"))).astimezone(timezone.utc)
    except ValueError:
        return payload
    from services import db

    release = {}
    for row in db.opportunity_evidence(
        conn, ticker, as_of=point.isoformat(timespec="seconds"),
    ):
        metric = row["metric"]
        if (metric not in {"orders_growth", "guidance"} or metric in release
                or row.get("issuer_id") != issuer or row.get("scope") != "company"
                or row.get("extraction_method") != "issuer_release_context_v1"
                or row.get("field_state") != "AVAILABLE" or row.get("source_tier") != "TIER_1"
                or row.get("provenance_status") != "VERIFIED"):
            continue
        try:
            published = datetime.fromisoformat(row["source_timestamp"])
        except (TypeError, ValueError):
            continue
        if published.tzinfo is None or not timedelta(0) <= point - published <= timedelta(days=120):
            continue
        release[metric] = {key: row[key] for key in (
            "evidence_id", "metric", "scope", "value", "unit", "period", "field_state",
            "source_type", "source_document", "source_timestamp", "confidence",
            "source_tier", "provenance_status",
        )}
        release[metric]["source_span"] = str(row.get("source_span") or "")[:240]
        release[metric]["metadata"] = {"metric_definition": str(
            (row.get("metadata") or {}).get("metric_definition") or "")[:180]}
    if not release:
        return payload
    ids = {fact["evidence_id"] for fact in release.values()}
    if payload.get("verified_release_context_ids") == sorted(ids):
        return payload
    evidence = [*release.values(), *(r for r in selected if r.get("evidence_id") not in ids)]
    summary = {**(pack.get("evidence_summary") or {})}
    out = {**payload, "evidence_registry": evidence, "candidate_pack": {
        **pack, "evidence_summary": summary,
    }, "verified_release_context_ids": sorted(ids)}
    limit = max(12_000, len(_json(payload)))
    while True:
        summary["selected_count"] = len(evidence)
        summary["payload_chars"] = len(_json(out))
        if len(_json(out)) <= limit or len(evidence) <= len(release):
            return out
        evidence.pop()


def cached_agent_output(conn, agent_name: str, ticker: str, mode: str,
                        ttl_hours: float, input_data: dict[str, Any]) -> dict[str, Any] | None:
    """Return a valid cached review when complete or stable semantic input matches.

    Live price/timestamp fields intentionally change between scans. Callers may
    provide a `_semantic_cache_key` built only from the setup and evidence that
    can alter the analysis. The current deterministic execution geometry is
    still recalculated after this cache is read.
    """
    if ttl_hours <= 0:
        return None
    from services import core_strategy_context
    input_data = core_strategy_context.agent_payload(
        conn, input_data, agent_name=agent_name, mode=mode, ticker=ticker)
    from services import core_output_quality
    if core_output_quality.applies(agent_name, mode, input_data):
        input_data = {**input_data, "core_output_contract_version": core_output_quality.VERSION}
    if mode == "emerging_discovery":
        input_data = with_verified_release_context(conn, agent_name, ticker, input_data)
    since = (datetime.now() - timedelta(hours=ttl_hours)).isoformat(timespec="seconds")
    rows = conn.execute(
        """SELECT input_json, output_json FROM agent_runs
           WHERE agent_name=? AND ticker=? AND mode=? AND status='ok'
             AND schema_valid=1 AND created_at>=?
           ORDER BY id DESC LIMIT 5""",
        (agent_name, ticker.upper(), mode, since),
    ).fetchall()
    semantic_key = input_data.get("_semantic_cache_key")
    for row in rows:
        try:
            prior_input = json.loads(row["input_json"] or "null")
            exact_match = prior_input == input_data
            semantic_match = bool(
                semantic_key and isinstance(prior_input, dict)
                and prior_input.get("_semantic_cache_key") == semantic_key
                and prior_input.get("core_strategy_context_sha256") == input_data.get("core_strategy_context_sha256")
                and prior_input.get("core_output_contract_version") == input_data.get("core_output_contract_version")
                and (not input_data.get("agent_prompt_sha256") or
                     prior_input.get("agent_prompt_sha256") ==
                     input_data["agent_prompt_sha256"])
            )
            if exact_match or semantic_match:
                output = json.loads(row["output_json"] or "null")
                if isinstance(output, dict):
                    if agent_name == "emerging_discovery_analyst":
                        from services.agent_grounding import reconcile_revenue_acceleration
                        output = reconcile_revenue_acceleration(output, input_data)
                    output["cached"] = True
                    if semantic_match and not exact_match:
                        output["semantic_cache_hit"] = True
                    return output
        except (TypeError, json.JSONDecodeError):
            continue
    return None


def recent_news_reviews(conn, ticker: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
    if ticker:
        rows = conn.execute(
            "SELECT * FROM news_event_reviews WHERE ticker=? ORDER BY id DESC LIMIT ?",
            (ticker.upper(), limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM news_event_reviews ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    output: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["affected_modes"] = json.loads(item.get("affected_modes_json") or "[]")
        except (TypeError, json.JSONDecodeError):
            item["affected_modes"] = []
        try:
            item["red_flags"] = json.loads(item.get("red_flags_json") or "[]")
        except (TypeError, json.JSONDecodeError):
            item["red_flags"] = []
        output.append(item)
    return output


def save_decision_audit(conn, *, run_id: int | None, job_name: str | None,
                        signal, final_action: str, agent_verdict: str | None = None,
                        agent_confidence: float | None = None,
                        rejected_reason: str | None = None,
                        context: dict[str, Any] | None = None) -> int:
    context = context or {}
    cur = conn.execute(
        """INSERT INTO decision_audit
           (created_at, run_id, job_name, ticker, mode, lane, candidate_score,
            passed_hard_gates, rejected_reason, price_at_decision, rsi,
            drawdown_pct, valuation_state, macro_state, agent_verdict,
            agent_confidence, final_action)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), run_id, job_name, signal.ticker, signal.mode, signal.mode,
         float(signal.score), 1, rejected_reason, context.get("price_at_decision"),
         context.get("rsi"), context.get("drawdown_pct"),
         context.get("valuation_state"), context.get("macro_state"),
         agent_verdict, agent_confidence, final_action),
    )
    conn.commit()
    return int(cur.lastrowid)


def save_rule_decision_audit(conn, *, run_id: int | None, job_name: str | None,
                             record: dict[str, Any]) -> int:
    """Persist a rule-rejected or non-selected candidate for calibration."""
    cur = conn.execute(
        """INSERT INTO decision_audit
           (created_at, run_id, job_name, ticker, mode, lane, candidate_score,
            passed_hard_gates, rejected_reason, price_at_decision, rsi,
            drawdown_pct, valuation_state, macro_state, final_action)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), run_id, job_name, record["ticker"], record["mode"], record["mode"],
         record.get("candidate_score"), int(bool(record.get("passed_hard_gates"))),
         record.get("rejected_reason"), record.get("price_at_decision"),
         record.get("rsi"), record.get("drawdown_pct"),
         record.get("valuation_state"), record.get("macro_state"), "rule_reject"),
    )
    conn.commit()
    return int(cur.lastrowid)


def save_decision_attribution(conn, *, run_id: int | None, job_name: str | None,
                              ticker: str, mode: str, sequence_order: int,
                              agent_name: str, score_before: float | None,
                              score_after: float | None,
                              confidence_before: float | None = None,
                              confidence_after: float | None = None,
                              decision_before: str | None = None,
                              decision_after: str | None = None,
                              amount_before: float | None = None,
                              amount_after: float | None = None,
                              impact_type: str | None = None,
                              decision_effect: str | None = None,
                              reason: str | None = None) -> int:
    score_impact = (round(score_after - score_before, 2)
                    if score_before is not None and score_after is not None else None)
    confidence_impact = (round(confidence_after - confidence_before, 2)
                         if confidence_before is not None and confidence_after is not None
                         else None)
    cur = conn.execute(
        """INSERT INTO decision_attribution
           (created_at, run_id, job_name, ticker, mode, sequence_order, agent_name,
             score_before, score_after, score_impact, confidence_before,
             confidence_after, confidence_impact, decision_effect, reason,
             decision_before,decision_after,amount_before,amount_after,impact_type)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), run_id, job_name, ticker.upper(), mode, int(sequence_order), agent_name,
         score_before, score_after, score_impact, confidence_before,
         confidence_after, confidence_impact, decision_effect, reason,
         decision_before, decision_after, amount_before, amount_after,
         str(impact_type or "NONE").upper()),
    )
    conn.commit()
    return int(cur.lastrowid)


def attribution_trail(conn, ticker: str, mode: str,
                      run_id: int | None = None, limit: int = 20) -> list[dict[str, Any]]:
    """Ordered per-stage attribution rows for one signal (the 'why' behind
    its final score). Pins to one run if run_id is given (int, since
    run_id is nullable on the table itself — ad-hoc CLI calls like
    signal-now can run with run_id=None, so filtering `run_id=None` would
    incorrectly merge rows from every such call ever made). Without a
    run_id, rows are written sequentially within a single
    review_candidates() call, so the most recent id-ordered batch IS one
    run — re-sorted into stage order for display."""
    if run_id is not None:
        rows = conn.execute(
            """SELECT * FROM decision_attribution WHERE ticker=? AND mode=? AND run_id=?
               ORDER BY sequence_order ASC LIMIT ?""",
            (ticker.upper(), mode, run_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]
    # No run_id: a fresh run always starts a new sequence_order at 1, and ids
    # rise monotonically with sequence_order within a run (review_candidates()
    # writes stages strictly in order) — so the newest sequence_order=1 row
    # marks where the latest run began; everything from its id onward is
    # exactly that run, whatever its actual stage count.
    start = conn.execute(
        """SELECT id FROM decision_attribution WHERE ticker=? AND mode=? AND sequence_order=1
           ORDER BY id DESC LIMIT 1""",
        (ticker.upper(), mode),
    ).fetchone()
    if start is None:
        return []
    rows = conn.execute(
        """SELECT * FROM decision_attribution WHERE ticker=? AND mode=? AND id>=?
           ORDER BY sequence_order ASC LIMIT ?""",
        (ticker.upper(), mode, start["id"], limit),
    ).fetchall()
    return [dict(row) for row in rows]


def recent_agent_runs(conn, limit: int = 20) -> list[Any]:
    return conn.execute("SELECT * FROM agent_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()


def cost_breakdown(conn, days: int = 7) -> list[Any]:
    since = (datetime.now() - timedelta(days=max(days, 1))).isoformat(timespec="seconds")
    return conn.execute(
        """SELECT agent_name, model, COUNT(*) AS calls,
                  SUM(prompt_tokens) AS prompt_tokens,
                  SUM(completion_tokens) AS completion_tokens,
                  SUM(COALESCE(actual_cost_usd, estimated_cost_usd)) AS cost_usd
           FROM llm_usage_logs WHERE created_at>=?
           GROUP BY agent_name, model ORDER BY cost_usd DESC""",
        (since,),
    ).fetchall()


def save_speculative_position_review(conn, review: dict[str, Any],
                                     source_agent_run_id: int) -> int:
    cur = conn.execute(
        """INSERT INTO speculative_position_reviews
           (created_at, ticker, position_status, catalyst_status, momentum_status,
            recommended_action, days_held, reason, red_flags_json, source_agent_run_id)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (_now(), review["ticker"].upper(), review["position_status"],
         review["catalyst_status"], review["momentum_status"],
         review["recommended_action"], int(review["days_held"]), review["reason"],
         _json(review["red_flags"]), source_agent_run_id),
    )
    conn.commit()
    return int(cur.lastrowid)


def recent_speculative_position_reviews(conn, ticker: str | None = None,
                                        limit: int = 20) -> list[dict[str, Any]]:
    if ticker:
        rows = conn.execute(
            """SELECT * FROM speculative_position_reviews WHERE ticker=?
               ORDER BY id DESC LIMIT ?""", (ticker.upper(), limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM speculative_position_reviews ORDER BY id DESC LIMIT ?", (limit,),
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["red_flags"] = json.loads(item.get("red_flags_json") or "[]")
        out.append(item)
    return out


def save_post_mortem(conn, data: dict[str, Any], *, source_agent_run_id: int | None) -> int:
    """Persist a services/agents/speculative_post_mortem.py verdict — the
    trade journal entry. Previously this data existed only as a Telegram
    message (see telegram_bot.py::_run_post_mortem)."""
    cur = conn.execute(
        """INSERT INTO speculative_post_mortems
           (created_at, ticker, outcome_summary, entry_quality, catalyst_assessment,
            exit_quality, lessons_json, filter_improvement_suggestions_json,
            module_failed, confidence, source_agent_run_id)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), data["ticker"].upper(), data.get("outcome_summary"),
         data.get("entry_quality"), data.get("catalyst_assessment"),
         data.get("exit_quality"), _json(data.get("lessons")),
         _json(data.get("filter_improvement_suggestions")),
         data.get("module_failed"),
         data.get("confidence"), source_agent_run_id),
    )
    conn.commit()
    return int(cur.lastrowid)


def recent_post_mortems(conn, ticker: str | None = None,
                        limit: int = 20) -> list[dict[str, Any]]:
    if ticker:
        rows = conn.execute(
            """SELECT * FROM speculative_post_mortems WHERE ticker=?
               ORDER BY id DESC LIMIT ?""", (ticker.upper(), limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM speculative_post_mortems ORDER BY id DESC LIMIT ?", (limit,),
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["lessons"] = json.loads(item.get("lessons_json") or "[]")
        item["filter_improvement_suggestions"] = json.loads(
            item.get("filter_improvement_suggestions_json") or "[]")
        out.append(item)
    return out


def save_calibration_report(conn, report: dict[str, Any],
                            source_agent_run_id: int) -> int:
    cur = conn.execute(
        """INSERT INTO agent_calibration_reports
           (created_at, period_start, period_end, summary, recommendations_json,
            rejected_winners_json, false_positives_json,
            threshold_suggestions_json, source_agent_run_id)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (_now(), report["period_start"], report["period_end"], report["summary"],
         _json(report["recommendations"]), _json(report["rejected_winners"]),
         _json(report["false_positives"]), _json(report["threshold_suggestions"]),
         source_agent_run_id),
    )
    conn.commit()
    return int(cur.lastrowid)


def latest_calibration_report(conn) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT * FROM agent_calibration_reports ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if not row:
        return None
    out = dict(row)
    for field in ("recommendations", "rejected_winners", "false_positives",
                  "threshold_suggestions"):
        out[field] = json.loads(out.get(f"{field}_json") or "[]")
    return out


def agent_value_metrics(conn, since: str | None = None) -> list[dict[str, Any]]:
    """Aggregate cost and actual decision impact without inferring value."""
    run_where = "WHERE created_at>=?" if since else ""
    impact_where = "WHERE created_at>=?" if since else ""
    params = (since,) if since else ()
    runs = {
        str(row["agent_name"]): dict(row) for row in conn.execute(
            f"""SELECT agent_name, COUNT(*) AS calls,
                       COALESCE(SUM(cost_usd),0) AS cost_usd,
                       SUM(CASE WHEN status NOT IN ('ok','success','completed') THEN 1 ELSE 0 END) AS error_count
                FROM agent_runs {run_where} GROUP BY agent_name""",
            params,
        ).fetchall()
    }
    impacts = {
        str(row["agent_name"]): dict(row) for row in conn.execute(
            f"""SELECT agent_name,
                       SUM(CASE WHEN impact_type NOT IN ('NONE','CONTEXT_ONLY') THEN 1 ELSE 0 END) AS decision_impact_count,
                       SUM(CASE WHEN impact_type='VETO' THEN 1 ELSE 0 END) AS veto_count,
                       SUM(CASE WHEN impact_type='SIZE_REDUCTION' THEN 1 ELSE 0 END) AS size_reduction_count,
                       SUM(CASE WHEN impact_type='CONTEXT_ONLY' THEN 1 ELSE 0 END) AS context_only_count
                FROM decision_attribution {impact_where} GROUP BY agent_name""",
            params,
        ).fetchall()
    }
    names = sorted(set(runs) | set(impacts))
    return [{
        "agent": name,
        "calls": int(runs.get(name, {}).get("calls") or 0),
        "cost_usd": round(float(runs.get(name, {}).get("cost_usd") or 0.0), 6),
        "decision_impact_count": int(impacts.get(name, {}).get("decision_impact_count") or 0),
        "veto_count": int(impacts.get(name, {}).get("veto_count") or 0),
        "size_reduction_count": int(impacts.get(name, {}).get("size_reduction_count") or 0),
        "context_only_count": int(impacts.get(name, {}).get("context_only_count") or 0),
        "error_count": int(runs.get(name, {}).get("error_count") or 0),
    } for name in names]
