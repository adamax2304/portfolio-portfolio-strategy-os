"""Shared bounded runner for Emerging Discovery semantic agents."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from services import agent_storage


_EVIDENCE_FIELDS = (
    "evidence_id", "metric", "scope", "entity",
    "value", "unit", "period", "field_state", "source_type",
    "source_document", "source_section", "source_span", "source_timestamp",
    "freshness_status", "confidence", "source_tier", "provenance_status",
)
_AGENT_EVIDENCE_METADATA_FIELDS = {
    "period_start", "period_end", "period_kind", "raw_unit",
    "metric_definition", "reconciliation_status", "transformation",
    "comparison_basis", "prior_period_end", "prior_period_value_usd",
    "yoy_change_usd", "ytd_current_usd", "ytd_prior_usd", "ytd_change_usd",
    "organic_status", "acquired_business", "organic_growth_subtraction_not_performed",
    "share_count_basis", "financial_institution_basis", "obligation_class",
    "facility", "committed_credit", "included_in_balance_sheet_broker_payables",
    "not_added_to_reported_debt", "funded_remainder_not_inferred",
    "backlog_definition", "contract_scope", "conversion_year",
    "horizon_is_not_12_months", "unexercised_options_excluded",
    "unconsolidated_jv_contracts_excluded", "mix_not_customer_concentration",
}


def _bounded_value(value: Any, *, text_limit: int = 700) -> Any:
    if isinstance(value, str):
        return value[:text_limit]
    if isinstance(value, list):
        return [_bounded_value(item, text_limit=text_limit) for item in value[:12]]
    if isinstance(value, dict):
        return {
            str(key): _bounded_value(item, text_limit=text_limit)
            for key, item in list(value.items())[:24]
        }
    return value


def _critical_evidence_ids(pack: dict[str, Any]) -> set[str]:
    identifiers: set[str] = set()

    def visit(value: Any, key: str = "") -> None:
        if isinstance(value, dict):
            for child_key, child in value.items():
                visit(child, str(child_key))
        elif isinstance(value, list):
            for child in value:
                visit(child, key)
        elif value and key in {"evidence_id", "evidence_ids", "counterevidence_ids"}:
            identifiers.add(str(value))

    visit(pack.get("deterministic") or {})
    return identifiers


def _evidence_fingerprint(rows: list[dict[str, Any]]) -> str:
    state = [{
        "evidence_id": row.get("evidence_id"),
        "metric": row.get("metric"),
        "scope": row.get("scope"),
        "entity": row.get("entity"),
        "field_state": row.get("field_state"),
        "period": row.get("period"),
        "source_timestamp": row.get("source_timestamp"),
        "source_document": row.get("source_document"),
        "value": row.get("value"),
        "metadata": {
            key: value for key, value in (row.get("metadata") or {}).items()
            if key in _AGENT_EVIDENCE_METADATA_FIELDS
        } if isinstance(row.get("metadata"), dict) else {},
    } for row in rows]
    return hashlib.sha256(json.dumps(
        state, sort_keys=True, ensure_ascii=True, default=str,
    ).encode("utf-8")).hexdigest()


def _available_by_cutoff(row: dict[str, Any], cutoff: Any) -> bool:
    stamp = row.get("source_timestamp")
    if not stamp or not cutoff:
        return False
    try:
        source = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        point = datetime.fromisoformat(str(cutoff).replace("Z", "+00:00"))
        source = source.replace(tzinfo=timezone.utc) if source.tzinfo is None else source
        point = point.replace(tzinfo=timezone.utc) if point.tzinfo is None else point
        return source <= point
    except (TypeError, ValueError):
        return False


def _compact_trigger(row: dict[str, Any]) -> dict[str, Any]:
    state = row.get("state") if isinstance(row.get("state"), dict) else {}
    return {
        key: value for key, value in {
            "id": row.get("id"),
            "type": row.get("type") or row.get("event_type"),
            "timestamp": row.get("timestamp") or row.get("occurred_at"),
            "source": row.get("source"),
            "headline": _bounded_value(row.get("headline"), text_limit=500),
            "trigger_reason": _bounded_value(row.get("trigger_reason"), text_limit=500),
            "decision": state.get("decision"),
            "discovery_priority": state.get("discovery_priority"),
            "discovery_stage": state.get("discovery_stage"),
            "business_change_score": state.get("business_change_score"),
            "data_gaps": list(state.get("data_gaps") or [])[:20],
        }.items() if value is not None and value != "" and value != []
    }


def _analysis_view(value: Any, *, key: str = "") -> Any:
    """Remove duplicated raw series while preserving decision-relevant facts.

    The complete deterministic pack remains in storage and its fingerprint is
    sent separately. Semantic agents need the latest comparable claims and
    gap states, not every XBRL observation repeated inside multiple sections.
    """
    if isinstance(value, dict):
        output = {}
        for child_key, child in value.items():
            if child_key in {"observations", "growth_records", "rejected_growth_claims"}:
                continue
            output[str(child_key)] = _analysis_view(child, key=str(child_key))
        return output
    if isinstance(value, list):
        limit = 16 if key in {"gap_audit", "links"} else 10
        return [_analysis_view(item, key=key) for item in value[:limit]]
    return _bounded_value(value, text_limit=500)


def _minimal_deterministic_view(deterministic: dict[str, Any]) -> dict[str, Any]:
    dossier = deterministic.get("deep_research_dossier") or {}
    change = deterministic.get("change_detector") or {}
    features = {}
    for name, feature in (change.get("features") or {}).items():
        if not isinstance(feature, dict):
            continue
        features[name] = {key: _analysis_view(feature.get(key), key=key) for key in (
            "status", "primary", "supplemental_qoq", "prior_same_basis",
            "acceleration_pct_points", "seasonality_checked",
        ) if feature.get(key) is not None}
    compact_dossier = {key: _analysis_view(dossier.get(key), key=key) for key in (
        "business_description", "revenue_mix", "what_changed", "margin_trend",
        "demand_and_backlog", "cash_flow", "capital_structure",
        "customer_platform_concentration", "causal_thesis", "current_expectations",
        "valuation_and_peers", "catalysts", "thesis_invalidation",
        "operating_scenarios", "next_research_milestone", "accounting_quality",
        "operating_leverage", "business_maturity", "evidence_quality",
        "required_output_contract", "promotion_ready", "gap_audit",
    ) if dossier.get(key) is not None}
    keep = {
        key: deterministic.get(key) for key in (
            "scale_mismatch", "customer_validation", "government_validation",
            "tam_accessibility", "management_credibility", "ownership_validation",
            "acquisition_optionality", "milestone_graph", "contradiction",
            "financing_and_dilution", "anti_shitco", "expectations_gap", "freshness",
            "market_awareness", "evidence_quality", "survivability_score",
            "portfolio_fit_score", "hard_blockers", "business_maturity",
        ) if deterministic.get(key) is not None
    }
    return {
        **_analysis_view(keep),
        "change_detector": {
            "score": change.get("score"), "status": change.get("status"),
            "growth_statement_contract": change.get("growth_statement_contract"),
            "qualitative_change_count": change.get("qualitative_change_count"),
            "evidence_ids": list(change.get("evidence_ids") or [])[:12],
            "features": features,
        },
        "deep_research_dossier": compact_dossier,
    }


def research_payload(cfg: Any, candidate_pack: dict[str, Any],
                     **context: Any) -> dict[str, Any]:
    """Create a token-bounded semantic view without changing stored evidence.

    The full Candidate Evidence Pack remains in the registry and candidate
    record. Agents receive the strongest grounded subset plus a fingerprint of
    the complete state, so cache invalidation still observes every fact.
    """
    settings = cfg.emerging_discovery_cfg
    max_chars = max(int(settings.get("agent_payload_max_chars", 36000)), 12000)
    evidence_limit = max(int(settings.get("agent_evidence_limit", 40)), 8)
    rows = [dict(row) for row in candidate_pack.get("evidence_registry") or []]
    critical = _critical_evidence_ids(candidate_pack)
    critical.update(_critical_evidence_ids({"deterministic": context}))

    def rank(row: dict[str, Any]) -> tuple[int, int, int, str]:
        evidence_id = str(row.get("evidence_id") or "")
        available = str(row.get("field_state") or "").upper() == "AVAILABLE"
        tier = str(row.get("source_tier") or "").upper()
        confidence = str(row.get("confidence") or "").upper()
        return (
            0 if evidence_id in critical else 1,
            0 if available else 1,
            0 if tier == "TIER_1" else 1 if tier == "TIER_2" else 2,
            "0" if confidence == "HIGH" else "1" if confidence == "MEDIUM" else "2",
        )

    from services.emerging_research_integrity import issuer_binding_usable
    excluded_binding = [str(row.get("evidence_id") or "") for row in rows
                        if not issuer_binding_usable(row)]
    ranked = sorted((row for row in rows if issuer_binding_usable(row)
                     and (row.get("metric") != "post_period_capital_event"
                          or _available_by_cutoff(row, candidate_pack.get("as_of")))),
                    key=rank)
    capital_events = sorted(
        (row for row in ranked
         if row.get("metric") == "post_period_capital_event"
         and row.get("field_state") == "AVAILABLE"
         and _available_by_cutoff(row, candidate_pack.get("as_of"))),
        key=lambda row: str(row.get("source_timestamp") or ""), reverse=True,
    )[:4]
    ordered: list[dict[str, Any]] = list(capital_events)
    seen_ids: set[str] = {str(row.get("evidence_id") or "") for row in ordered}
    metric_periods: dict[str, set[str]] = {}
    comparison_metrics = {
        "revenue", "revenue_growth", "annual_recurring_revenue", "arr",
        "backlog_current", "free_cash_flow", "operating_cash_flow",
    }
    # Give the model distinct metrics and comparable periods before sending
    # repeated values from one filing. Referenced evidence remains first.
    for pass_number in (0, 1, 2, 3):
        for row in ranked:
            evidence_id = str(row.get("evidence_id") or "")
            if evidence_id in seen_ids:
                continue
            metric = str(row.get("metric") or "UNKNOWN")
            period = str(row.get("period") or "UNKNOWN")
            periods = metric_periods.setdefault(metric, set())
            if pass_number == 0 and (metric not in comparison_metrics or len(periods) >= 2
                                     or period in periods):
                continue
            if pass_number == 1 and periods:
                continue
            if pass_number == 2 and (not periods or len(periods) >= 2 or period in periods):
                continue
            ordered.append(row)
            seen_ids.add(evidence_id)
            periods.add(period)
            if len(ordered) >= evidence_limit:
                break
        if len(ordered) >= evidence_limit:
            break

    selected = []
    for row in ordered:
        compact = {
            key: _bounded_value(row.get(key), text_limit=(
                150 if key == "source_span" else
                220 if key == "source_document" else 100))
            for key in _EVIDENCE_FIELDS if row.get(key) is not None
        }
        metadata = row.get("metadata")
        if isinstance(metadata, dict):
            compact_metadata = {
                key: _bounded_value(value, text_limit=180)
                for key, value in metadata.items()
                if key in _AGENT_EVIDENCE_METADATA_FIELDS
            }
            if compact_metadata:
                compact["metadata"] = compact_metadata
        selected.append(compact)

    identity = candidate_pack.get("identity") or {}
    resolved_security = identity.get("resolved_security") or {}
    issuer = identity.get("issuer") or {}
    universe = candidate_pack.get("universe") or {}
    quote = candidate_pack.get("quote") or {}
    compact_pack = {
        "version": candidate_pack.get("version"),
        "as_of": candidate_pack.get("as_of"),
        "candidate_id": candidate_pack.get("candidate_id"),
        "ticker": candidate_pack.get("ticker"),
        "issuer_id": candidate_pack.get("issuer_id"),
        "security_id": candidate_pack.get("security_id"),
        "identity": {
            "status": identity.get("status"),
            "identity_valid": identity.get("identity_valid"),
            "requested_symbol": identity.get("requested_symbol"),
            "resolved_symbol": identity.get("resolved_symbol"),
            "resolution_reason": identity.get("resolution_reason"),
            "legal_name": issuer.get("legal_name"),
            "common_name": issuer.get("common_name"),
            "country": issuer.get("country"),
            "security_type": resolved_security.get("security_type"),
            "exchange": resolved_security.get("exchange"),
        },
        "universe": {key: universe.get(key) for key in (
            "ticker", "company_name", "exchange", "country", "security_type",
            "market_cap", "avg_dollar_volume", "eligibility_status",
            "eligibility_reason",
        ) if universe.get(key) is not None},
        "classification": {key: (candidate_pack.get("classification") or {}).get(key)
                           for key in ("sector", "industry", "status", "primary_theme",
                                       "economic_cluster")
                           if (candidate_pack.get("classification") or {}).get(key) is not None},
        "quote": {key: quote.get(key) for key in (
            "price", "market_as_of", "as_of", "high_52w", "low_52w", "rsi",
            "ma20", "ma50", "ma200", "drawdown_pct", "return_20d_pct",
            "return_3m_pct", "return_6m_pct", "return_1y_pct",
            "volume_ratio", "avg_dollar_volume", "industry", "business_description",
        ) if quote.get(key) is not None},
        "triggers": [_compact_trigger(row) for row in
                     (candidate_pack.get("triggers") or [])[:4]],
        "deterministic": _analysis_view(candidate_pack.get("deterministic") or {}),
        "playbook": candidate_pack.get("playbook") or {},
        "research_completeness": candidate_pack.get("research_completeness") or {},
        "missing_information": list(candidate_pack.get("missing_information") or [])[:30],
        "web_research": {key: (candidate_pack.get("web_research") or {}).get(key)
                         for key in ("status", "source_count", "evidence_ids",
                                     "missing_fields", "error")
                         if (candidate_pack.get("web_research") or {}).get(key) is not None},
        "evidence_summary": {
            "full_count": len(rows),
            "available_count": sum(
                str(row.get("field_state") or "").upper() == "AVAILABLE" for row in rows
            ),
            "selected_count": len(selected),
            "excluded_issuer_binding_ids": excluded_binding[:8],
            "full_state_fingerprint": _evidence_fingerprint(rows),
        },
        "capital_permission": "NONE",
        "automatic_trades": 0,
    }
    payload = {
        "candidate_pack": compact_pack,
        "evidence_registry": selected,
        "grounding_required": True,
        "capital_permission": "NONE",
        **context,
    }
    compact_pack["evidence_summary"]["payload_chars"] = 0
    if len(json.dumps(payload, ensure_ascii=False, default=str)) > max_chars:
        compact_pack["deterministic"] = _minimal_deterministic_view(
            candidate_pack.get("deterministic") or {}
        )
    if len(json.dumps(payload, ensure_ascii=False, default=str)) > max_chars:
        # Preserve grounding facts by shrinking repeated analytics before
        # removing the evidence the agent needs to cite.
        dossier = (candidate_pack.get("deterministic") or {}).get(
            "deep_research_dossier", {}
        )
        compact_pack["deterministic"] = {
            "change_detector": _minimal_deterministic_view(
                candidate_pack.get("deterministic") or {}
            ).get("change_detector"),
            "expectations_gap": _analysis_view(
                (candidate_pack.get("deterministic") or {}).get("expectations_gap") or {}
            ),
            "evidence_quality": _analysis_view(
                (candidate_pack.get("deterministic") or {}).get("evidence_quality") or {}
            ),
            "hard_blockers": list(
                (candidate_pack.get("deterministic") or {}).get("hard_blockers") or []
            )[:12],
            "deep_research_dossier": {
                key: _analysis_view(dossier.get(key), key=key) for key in (
                    "business_maturity", "revenue_mix", "current_expectations",
                    "causal_thesis", "thesis_invalidation", "next_research_milestone",
                    "required_output_contract", "promotion_ready", "gap_audit",
                ) if dossier.get(key) is not None
            },
        }
    if len(json.dumps(payload, ensure_ascii=False, default=str)) > max_chars:
        # The web excerpts and gap audit already have primary-source entries
        # in the registry. Keep their decisions, not duplicate prose that can
        # crowd every citable fact out of the agent request.
        completeness = candidate_pack.get("research_completeness") or {}
        compact_pack["research_completeness"] = {
            key: completeness.get(key) for key in ("score", "confidence")
            if completeness.get(key) is not None
        }
        compact_pack["research_completeness"]["gap_audit"] = [
            {key: item.get(key) for key in ("field", "metric", "gap_class",
                                              "required_for_deep_research_signal")
             if item.get(key) is not None}
            for item in (completeness.get("gap_audit") or [])[:16]
        ]
        web = candidate_pack.get("web_research") or {}
        compact_pack["web_research"] = {
            key: web.get(key) for key in ("status", "source_count", "evidence_ids",
                                          "missing_fields", "error")
            if web.get(key) is not None
        }
        description = compact_pack["quote"].get("business_description")
        if isinstance(description, str):
            compact_pack["quote"]["business_description"] = description[:400]
    if len(json.dumps(payload, ensure_ascii=False, default=str)) > max_chars:
        compact_pack["deterministic"] = {
            "change_detector": _minimal_deterministic_view(
                candidate_pack.get("deterministic") or {}
            ).get("change_detector"),
            "deep_research_dossier": {
                key: _analysis_view((candidate_pack.get("deterministic") or {}).get(
                    "deep_research_dossier", {}
                ).get(key), key=key)
                for key in ("required_output_contract", "promotion_ready",
                            "current_expectations", "causal_thesis")
            },
            "hard_blockers": list((candidate_pack.get("deterministic") or {}).get(
                "hard_blockers") or []),
        }
    while selected and len(json.dumps(payload, ensure_ascii=False, default=str)) > max_chars:
        selected.pop()
        compact_pack["evidence_summary"]["selected_count"] = len(selected)
    compact_pack["evidence_summary"]["payload_chars"] = len(json.dumps(
        payload, ensure_ascii=False, default=str,
    ))
    # The decimal representation of payload_chars itself can add a few bytes.
    while selected and len(json.dumps(payload, ensure_ascii=False, default=str)) > max_chars:
        selected.pop()
        compact_pack["evidence_summary"]["selected_count"] = len(selected)
        compact_pack["evidence_summary"]["payload_chars"] = len(json.dumps(
            payload, ensure_ascii=False, default=str,
        ))
    return payload


def run_cached(cfg: Any, conn: Any, runner: Any, *, agent_name: str,
               prompt_file: str, schema_model: Any, ticker: str,
               payload: dict[str, Any], task_type: str, max_tokens: int,
               ttl_hours: float) -> dict[str, Any]:
    prompt_path = Path(__file__).resolve().parents[2] / prompt_file
    payload = {**payload, "agent_prompt_sha256": hashlib.sha256(
        prompt_path.read_bytes()).hexdigest()}
    cached = agent_storage.cached_agent_output(
        conn, agent_name, ticker, "emerging_discovery", ttl_hours, payload
    )
    if cached is not None:
        agent_storage.save_cached_agent_use(
            conn, run_id=getattr(runner, "run_id", None),
            job_name=getattr(runner, "job_name", None), agent_name=agent_name,
            ticker=ticker, mode="emerging_discovery", input_data=payload,
            output_data=cached,
        )
        return {"status": "cached", "output": cached, "calls": 0, "cost_usd": 0.0}
    settings = cfg.emerging_discovery_cfg

    def invoke(current_payload: dict[str, Any], *, timeout: float, provider_retry: bool):
        return runner.run(
            agent_name=agent_name, task_type=task_type, prompt_file=prompt_file,
            payload=current_payload, schema_model=schema_model, max_tokens=max_tokens,
            ticker=ticker, mode="emerging_discovery", request_timeout_seconds=timeout,
            allow_provider_retry=provider_retry,
        )

    result = invoke(
        payload,
        timeout=float(settings.get("agent_request_timeout_seconds", 45)),
        provider_retry=bool(settings.get("agent_provider_retry_enabled", False)),
    )
    calls = 1
    first_cost = float(result.cost_usd or 0.0)
    recovery_statuses = {"timeout", "truncated", "invalid_json", "schema_error"}
    recovery_attempts = max(int(settings.get("agent_recovery_attempts", 1)), 0)
    if result.status in recovery_statuses and recovery_attempts:
        # One smaller retry catches transient provider latency and output
        # truncation without converting a scheduler pass into an agent loop.
        compact = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
        compact["evidence_registry"] = list(compact.get("evidence_registry") or [])[:8]
        candidate = compact.get("candidate_pack") or {}
        candidate["triggers"] = list(candidate.get("triggers") or [])[:4]
        candidate["missing_information"] = list(candidate.get("missing_information") or [])[:12]
        compact["candidate_pack"] = candidate
        recovered = invoke(
            compact,
            timeout=float(settings.get("agent_recovery_timeout_seconds", 25)),
            provider_retry=bool(settings.get("agent_recovery_provider_retry_enabled", True)),
        )
        calls += 1
        if recovered.ok and recovered.data is not None:
            return {
                "status": "recovered", "output": recovered.data, "calls": calls,
                "cost_usd": first_cost + float(recovered.cost_usd or 0.0),
                "agent_run_id": recovered.agent_run_id, "error": result.error,
                "recovered_from": result.status,
            }
        result = recovered
    return {
        "status": result.status, "output": result.data,
        "calls": calls,
        "cost_usd": first_cost + float(result.cost_usd or 0.0) if calls > 1 else first_cost,
        "agent_run_id": result.agent_run_id, "error": result.error,
    }
