"""Shared evidence-grounded Opportunity research bundle.

Automatic discovery and manual ``opportunity-consult`` use this module. It
does not call an LLM and never creates a trade or transaction.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from typing import Any

from services import (business_change, company_ir, core_ig_qs, db, event_calendar, expectation_change, global_market_risk,
                      issuer_identity,
                      opportunity_capital_safety, opportunity_classification,
                      opportunity_evidence, opportunity_research_completeness,
                      public_narrative, rerating_diagnostics,
                      web_research_gateway,
                      portfolio, sec_companyfacts, trade_signals, valuation_context)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "as_dict"):
        return value.as_dict()
    return dict(vars(value)) if hasattr(value, "__dict__") else {}


_SHARED_VALUATION_METRICS = {
    "cash": "cash", "debt": "debt", "total_debt": "debt",
    "net_debt": "net_debt", "market_cap": "market_cap",
    "enterprise_value": "enterprise_value", "ebitda": "ebitda",
    "free_cash_flow": "free_cash_flow", "revenue": "total_revenue",
    "total_revenue": "total_revenue", "revenue_growth": "revenue_growth",
    "gross_margin": "gross_margin", "operating_margin": "operating_margin",
    "forward_pe": "forward_pe", "ev_to_ebitda": "ev_to_ebitda",
    "price_to_sales": "price_to_sales", "fcf_yield": "fcf_yield",
    "ev_to_sales": "ev_to_sales", "capital_expenditures": "capital_expenditures",
}


def _valuation_with_shared_evidence(valuation: dict[str, Any],
                                    evidence: list[dict[str, Any]]) -> dict[str, Any]:
    output = dict(valuation or {})
    metrics = dict(output.get("metrics") or {})
    metric_provenance = dict(output.get("metric_provenance") or {})
    evidence_used = False
    # Point-in-time balance-sheet fields from a dated primary filing are more
    # reliable than an undated provider snapshot.  Do not apply this override
    # to flow metrics such as FCF/revenue, whose TTM and quarterly definitions
    # are intentionally different.
    primary_balance_rows: dict[str, dict[str, Any]] = {}
    for row in evidence:
        if (str(row.get("field_state") or "").upper() != "AVAILABLE"
                or str(row.get("source_type") or "") not in {
                    "sec_filing", "company_release", "company_ir", "regulatory_filing"
                }
                or str(row.get("scope") or "") != "company"
                or not str(row.get("source_timestamp") or "")
                or str(row.get("source_document") or "") == "unknown_document"):
            continue
        target = _SHARED_VALUATION_METRICS.get(str(row.get("metric") or ""))
        if target not in {"cash", "debt"} or _number(row.get("value")) is None:
            continue
        previous = primary_balance_rows.get(target)
        if previous is None or str(row.get("source_timestamp")) > str(previous.get("source_timestamp")):
            primary_balance_rows[target] = row
    for target, row in primary_balance_rows.items():
        metrics[target] = _number(row.get("value"))
        metric_provenance[target] = {
            "source_document": row.get("source_document"),
            "source_timestamp": row.get("source_timestamp"),
            "source_type": row.get("source_type"),
        }
        evidence_used = True
    for row in evidence:
        if (str(row.get("field_state") or "").upper() != "AVAILABLE"
                or str(row.get("freshness_status") or "FRESH").upper() in {"STALE", "HISTORICAL"}):
            continue
        target = _SHARED_VALUATION_METRICS.get(str(row.get("metric") or ""))
        value = _number(row.get("value"))
        if not target or value is None or _number(metrics.get(target)) is not None:
            continue
        metrics[target] = value
        metric_provenance.setdefault(target, {
            "source_document": row.get("source_document"),
            "source_timestamp": row.get("source_timestamp"),
            "source_type": row.get("source_type"),
        })
        evidence_used = True
    cash, debt = _number(metrics.get("cash")), _number(metrics.get("debt"))
    if cash is not None and debt is not None and (
            _number(metrics.get("net_debt")) is None or primary_balance_rows):
        metrics["net_debt"] = debt - cash
        metric_provenance["net_debt"] = {
            "source_document": "derived:cash-minus-debt",
            "source_timestamp": max(
                str((metric_provenance.get("cash") or {}).get("source_timestamp") or ""),
                str((metric_provenance.get("debt") or {}).get("source_timestamp") or ""),
            ),
            "source_type": "derived",
        }
    market_cap, fcf = _number(metrics.get("market_cap")), _number(metrics.get("free_cash_flow"))
    if _number(metrics.get("fcf_yield")) is None and market_cap and fcf is not None:
        metrics["fcf_yield"] = fcf / market_cap
    enterprise_value = _number(metrics.get("enterprise_value"))
    revenue = _number(metrics.get("total_revenue"))
    if _number(metrics.get("ev_to_sales")) is None and enterprise_value and revenue:
        metrics["ev_to_sales"] = enterprise_value / revenue
    ebitda = _number(metrics.get("ebitda"))
    if _number(metrics.get("net_debt_to_ebitda")) is None and ebitda and ebitda > 0 \
            and _number(metrics.get("net_debt")) is not None:
        metrics["net_debt_to_ebitda"] = float(metrics["net_debt"]) / ebitda
    output["metrics"] = {key: value for key, value in metrics.items() if value is not None}
    output["metric_provenance"] = metric_provenance
    if evidence_used:
        sources = [value.strip() for value in str(output.get("valuation_source") or "").split(",")
                   if value.strip()]
        if "evidence_registry" not in sources:
            sources.append("evidence_registry")
        output["valuation_source"] = ", ".join(sources)
        decision_metrics = {
            "forward_pe", "ev_to_ebitda", "price_to_sales", "ev_to_sales",
            "free_cash_flow", "fcf_yield", "net_debt_to_ebitda",
        }
        if any(_number(output["metrics"].get(key)) is not None for key in decision_metrics):
            output["valuation_status"] = "AVAILABLE"
            output["valuation_reason"] = None
        elif output["metrics"] and output.get("valuation_status") == "UNAVAILABLE":
            output["valuation_status"] = "PARTIAL"
    return output


def _persist_shared_research_context(conn: Any, ticker: str, *, issuer_id: str | None,
                                     valuation: dict[str, Any], classification: dict[str, Any],
                                     current: datetime) -> list[str]:
    """Persist normalized provider facts and taxonomy so every mode reuses them."""
    saved: list[str] = []
    timestamp = current.isoformat(timespec="seconds")
    source = str(valuation.get("valuation_source") or "structured_provider")
    source_document = f"provider:{source}:{ticker.upper()}"
    mixed_or_aggregated = any(
        name in source for name in ("yfinance_info", "finnhub", "quote_snapshot")
    )
    confidence = "MEDIUM" if mixed_or_aggregated else \
        "HIGH" if "sec_company_facts" in source else "MEDIUM"
    tier = "TIER_3" if mixed_or_aggregated else \
        "TIER_1" if "sec_company_facts" in source else "TIER_3"
    for key, value in (valuation.get("metrics") or {}).items():
        metric = _SHARED_VALUATION_METRICS.get(str(key))
        number = _number(value)
        if not metric or number is None:
            continue
        row = opportunity_evidence.make_evidence(
            ticker=ticker, issuer_id=issuer_id, metric=metric, scope="company",
            value=number, source_document=source_document, source_timestamp=timestamp,
            source_type="structured_provider", source_section="normalized provider field",
            source_span=f"{source} structured field {key}={number}",
            confidence=confidence, extraction_method="normalized_provider_adapter",
            now=current,
        )
        row.update(source_tier=tier, evidence_kind="FACT")
        saved_id, _ = db.save_opportunity_evidence(conn, row)
        saved.append(saved_id)
    if classification.get("status") == "AVAILABLE" and classification.get("sector"):
        classification_value = {
            key: classification.get(key) for key in (
                "sector", "industry", "cluster", "primary_theme", "secondary_themes",
                "matched_terms",
            )
        }
        row = opportunity_evidence.make_evidence(
            ticker=ticker, issuer_id=issuer_id, metric="issuer_classification",
            scope="company", value=classification_value,
            source_document=source_document, source_timestamp=timestamp,
            source_type="derived", source_section="existing portfolio taxonomy",
            source_span=("taxonomy mapping from normalized company description; matched terms: "
                         + ", ".join(classification.get("matched_terms") or [])),
            confidence=(
                "MEDIUM" if tier == "TIER_3"
                else str(classification.get("confidence") or "MEDIUM")
            ),
            extraction_method="issuer_classification_service", now=current,
        )
        row.update(
            source_tier=tier, evidence_kind="INFERENCE",
            metadata={"supporting_evidence_ids": classification.get("evidence_ids") or []},
        )
        saved_id, _ = db.save_opportunity_evidence(conn, row)
        saved.append(saved_id)
    return saved


def _event_from_evidence(evidence: list[dict[str, Any]], current: datetime) -> dict[str, Any]:
    for row in evidence:
        if row.get("field_state") != "AVAILABLE" or row.get("metric") != "event_type":
            continue
        value = row.get("value") if isinstance(row.get("value"), dict) else {}
        event_at = value.get("event_at")
        try:
            stamp = datetime.fromisoformat(str(event_at).replace("Z", "+00:00"))
            stamp = stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None \
                else stamp.astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        now_utc = current.replace(tzinfo=timezone.utc) if current.tzinfo is None \
            else current.astimezone(timezone.utc)
        status = "EVENT_PENDING" if stamp > now_utc else (
            "POST_EVENT_DATA_PENDING" if now_utc - stamp <= timedelta(days=2)
            else "EVENT_OCCURRED"
        )
        return {
            "status": status, "event_type": value.get("type"),
            "event_at": stamp.isoformat(timespec="seconds"),
            "reason": "material company event requires a fresh post-event research check",
            "sources": [row.get("source_document")],
        }
    return {"status": "NO_KNOWN_MATERIAL_EVENT"}


def event_context_from_calendar(risk: dict[str, Any] | None) -> dict[str, Any]:
    risk = risk or {}
    calendar_status = str(risk.get("calendar_status") or "UNAVAILABLE").upper()
    events = list(risk.get("events") or [])
    policy = dict(risk.get("event_policy") or {})
    earnings = next((row for row in sorted(
        (row for row in events if str(row.get("event_type") or "").lower() == "earnings"),
        key=lambda row: (abs(int(row.get("trading_days") or 10**6)),
                         abs(int(row.get("days") or 10**6))),
    )), None)
    if risk.get("hard_block") or policy.get("event_block"):
        status = "EVENT_PENDING"
    elif earnings and int(earnings.get("days") or -1) >= 0:
        status = "EARNINGS_SCHEDULED"
    elif calendar_status == "AVAILABLE":
        status = "EVENT_CHECKED"
    else:
        status = "DATA_DEGRADED"
    earnings_days = earnings.get("days") if earnings else None
    trading_days = earnings.get("trading_days") if earnings else None
    earnings_source = str((earnings or {}).get("source") or "")
    official_sources = {"company_ir", "official_company_ir", "company_release", "sec_filing"}
    if earnings:
        earnings_status = (
            "EARNINGS_DATE_OFFICIAL" if earnings_source.lower() in official_sources
            else "EARNINGS_DATE_ESTIMATED"
        )
    elif risk.get("official_ir_checked") and calendar_status == "AVAILABLE":
        earnings_status = "EARNINGS_DATE_NOT_YET_ANNOUNCED"
    else:
        earnings_status = "EARNINGS_DATE_SOURCE_UNAVAILABLE"
    if earnings_days is not None and int(earnings_days) >= 0:
        certainty = "OFFICIAL" if earnings_status == "EARNINGS_DATE_OFFICIAL" else "ESTIMATED"
        earnings_label = (f"{certainty} EARNINGS IN {earnings_days} DAYS "
                          f"({trading_days} trading session(s))")
    elif earnings_status == "EARNINGS_DATE_NOT_YET_ANNOUNCED":
        earnings_label = "EARNINGS DATE NOT YET OFFICIALLY ANNOUNCED"
    else:
        earnings_label = "EARNINGS DATE SOURCE UNAVAILABLE"
    reason = risk.get("reason") or (
        earnings_label + (f" - {policy.get('event_tradability')}" if policy.get("event_tradability") else "")
        if status != "EVENT_CHECKED" else "structured event calendar checked; " + earnings_label
    )
    return {
        "status": status, "reason": reason,
        "sources": ["event_calendar"] if calendar_status == "AVAILABLE" else [],
        "events": events, "calendar_fresh": risk.get("calendar_fresh"),
        "earnings_at": earnings.get("event_date") if earnings else None,
        "earnings_status": earnings_status,
        "earnings_source": earnings_source or None,
        "earnings_confidence": (earnings or {}).get("confidence"),
        "earnings_retrieved_at": (earnings or {}).get("retrieved_at")
                                 or risk.get("calendar_checked_at"),
        "earnings_in_days": earnings_days,
        "earnings_in_trading_days": trading_days,
        "earnings_label": earnings_label,
        "event_policy": policy,
        "actionable_timing_cap": policy.get("readiness_cap"),
        "capital_policy": (
            "POST_EARNINGS_REVIEW" if policy.get("event_block") else
            "PRE_EARNINGS_CAP" if policy.get("readiness_cap") not in {None, 100, 100.0}
            else "CLEAR"
        ),
    }


def _refresh_timing_state(cfg: Any, expectation_state: dict[str, Any], quote: Any,
                          business_state: dict[str, Any] | None = None):
    prior_inputs = expectation_state.get("timing_inputs")
    prior_price = _number(prior_inputs.get("price")) if isinstance(prior_inputs, dict) else None
    observed_price = _number(getattr(quote, "price", None))
    reset = bool(expectation_state.get("fundamental_reset") or
                 expectation_state.get("timing_decision") == "POST_EVENT_BASE_REQUIRED" or
                 (business_state or {}).get("negative_reset"))
    reset_not_applied = reset and expectation_state.get("timing_decision") != "POST_EVENT_BASE_REQUIRED"
    prior_score = _number(expectation_state.get("raw_entry_timing"))
    if prior_score is None:
        prior_score = _number(expectation_state.get("current_entry_timing"))
    if (observed_price is None or (prior_price is None and prior_score is None and not reset)
            or (not reset_not_applied and prior_price is not None and math.isclose(
                prior_price, observed_price, rel_tol=1e-6, abs_tol=1e-8))):
        return expectation_state, None
    settings = getattr(cfg, "opportunity_v2_cfg", None)
    if not isinstance(settings, dict):
        settings = (getattr(cfg, "strategy", {}) or {}).get("opportunity_v2", {})
    refreshed = expectation_change.current_entry_timing(
        quote,
        fundamental_reset=reset,
        cfg=(settings or {}).get("timing") or {},
    )
    return ({**expectation_state,
             "raw_entry_timing": refreshed.get("raw_score"),
             "current_entry_timing": refreshed.get("score"),
             "timing_confidence": refreshed.get("confidence"),
             "timing_inputs": refreshed.get("inputs"),
             "timing_missing_inputs": refreshed.get("missing_inputs"),
             "timing_decision": refreshed.get("decision")},
            {"reason": ("fundamental_reset_not_applied" if reset_not_applied
                        else "quote_changed_after_timing_calculation"),
             "previous_price": prior_price, "current_price": observed_price})


def _timing_view(expectation_state: dict[str, Any], event_context: dict[str, Any],
                 *, price_verified: bool = True) -> dict[str, Any]:
    """Expose raw timing separately from its confidence and event-safe score."""
    raw = _number(expectation_state.get("raw_entry_timing"))
    if raw is None:
        raw = _number(expectation_state.get("current_entry_timing"))
    confidence = str(expectation_state.get("timing_confidence") or "UNAVAILABLE").upper()
    inputs = dict(expectation_state.get("timing_inputs") or {})
    missing = list(expectation_state.get("timing_missing_inputs") or [])
    if confidence == "LOW" and not missing:
        expected = ("price", "rsi", "weekly_rsi", "ma20", "ma50", "ma200", "atr", "high_52w", "volume_ratio")
        missing = [name for name in expected if inputs.get(name) is None]
    confidence_cap = 55.0 if confidence not in {"HIGH", "MEDIUM"} or not price_verified else 100.0
    event_policy = dict(event_context.get("event_policy") or {})
    event_status = str(event_context.get("status") or "").upper()
    material_event_pending = event_status in {
        "EVENT_PENDING", "POST_EVENT_DATA_PENDING", "POST_EVENT_RESEARCH_REQUIRED",
        "DATA_DEGRADED",
    }
    event_cap = _number(event_context.get("actionable_timing_cap"))
    caps = [value for value in (confidence_cap, event_cap) if value is not None]
    if event_policy.get("event_block") or material_event_pending:
        caps.append(0.0)
    cap = min(caps) if caps else None
    actionable = min(raw, cap) if raw is not None and cap is not None else raw
    actionable = round(actionable, 1) if actionable is not None else None
    raw = round(raw, 1) if raw is not None else None
    penalty = round(max((raw or 0.0) - (actionable or 0.0), 0.0), 1)
    is_actionable = (
        confidence in {"HIGH", "MEDIUM"} and actionable is not None and price_verified
        and not bool(event_policy.get("event_block"))
        and not material_event_pending
    )
    if event_policy.get("event_block"):
        decision = "POST_EARNINGS_REVIEW"
    elif material_event_pending:
        decision = "POST_EVENT_REVIEW"
    elif not is_actionable:
        decision = "TIMING_UNVERIFIED" if not price_verified else "WAIT"
    elif actionable is None:
        decision = expectation_state.get("timing_decision")
    else:
        decision = "BUY_NOW" if actionable >= 72 else "PARTIAL" if actionable >= 58 else "WAIT"
    return {
        "score": actionable, "raw_score": raw, "actionable_score": actionable,
        "confidence_penalty": penalty, "decision": decision,
        "confidence": "LOW" if not price_verified else confidence,
        "is_actionable": is_actionable,
        "actionability_status": (
            "POST_EVENT_REVIEW" if event_policy.get("event_block") or material_event_pending else
            "TIMING_UNVERIFIED" if not price_verified else
            "BLOCKED_LOW_CONFIDENCE" if confidence not in {"HIGH", "MEDIUM"}
            or actionable is None else "ACTIONABLE"
        ),
        "inputs": inputs, "missing_inputs": missing,
        "event_cap": event_cap, "event_policy": event_context.get("capital_policy"),
    }


def _timing_assessment(timing: dict[str, Any], *, quote: Any, business_state: dict[str, Any],
                       expectation_state: dict[str, Any], valuation: dict[str, Any],
                       event_context: dict[str, Any]) -> dict[str, Any]:
    """Explain whether a technical timing score is safe to use as an entry input."""
    inputs = dict(timing.get("inputs") or {})
    drawdown = getattr(quote, "drawdown_pct", None)
    event_policy = dict(event_context.get("event_policy") or {})
    negative_reset = bool(business_state.get("negative_reset") or
                          business_state.get("decision") == "RISK_REVIEW")
    valuation_metrics = dict(valuation.get("metrics") or {})
    has_valuation = any(valuation_metrics.get(key) is not None for key in (
        "forward_pe", "trailing_pe", "ev_to_ebitda", "price_to_sales",
        "fcf_yield", "market_cap",
    ))
    price = _number(inputs.get("price"))
    ma20 = _number(inputs.get("ma20"))
    ma50 = _number(inputs.get("ma50"))
    ma200 = _number(inputs.get("ma200"))
    if price is None:
        support_status = "UNAVAILABLE"
    elif ma50 is not None and ma200 is not None and price >= ma50 and price >= ma200:
        support_status = "ABOVE_MEDIUM_AND_LONG_TERM_SUPPORT"
    elif ma50 is not None and price >= ma50:
        support_status = "ABOVE_MEDIUM_TERM_SUPPORT"
    elif ma200 is not None and price >= ma200:
        support_status = "ABOVE_LONG_TERM_SUPPORT"
    elif ma20 is not None and price >= ma20:
        support_status = "ABOVE_SHORT_TERM_SUPPORT_ONLY"
    else:
        support_status = "BELOW_AVAILABLE_MOVING_AVERAGE_SUPPORT"
    return {
        "price_dislocation": {
            "drawdown_pct": drawdown,
            "speed_20d_return_pct": _number(getattr(quote, "return_20d_pct", None)),
            "status": "AVAILABLE" if drawdown is not None else "UNAVAILABLE",
            "can_create_actionable_entry_alone": False,
        },
        # An event-calendar status explains that we looked for a catalyst; it is
        # not an explanation of a drawdown.  Preserve uncertainty explicitly.
        "drawdown_cause": event_context.get("drawdown_cause") or "UNVERIFIED",
        "thesis_status": "NEGATIVE_RESET" if negative_reset else (
            "SUPPORTED" if business_state.get("triggers") else "UNCONFIRMED"
        ),
        "technical_structure": {
            key: inputs.get(key) for key in (
                "price", "rsi", "weekly_rsi", "ma20", "ma50", "ma200", "atr", "volume_ratio",
            )
        } | {"support_status": support_status},
        "valuation_after_drawdown": "AVAILABLE" if has_valuation else "UNAVAILABLE",
        "catalyst_revision_state": {
            "expectation_momentum": expectation_state.get("expectation_momentum"),
            "revision_confidence": expectation_state.get("revision_confidence"),
            "event_status": event_context.get("status"),
            "event_block": bool(event_policy.get("event_block")),
        },
        "actionable": bool(timing.get("is_actionable")),
        "blocker": None if timing.get("is_actionable") else timing.get("actionability_status"),
    }


def valuation_profile(ticker: str, sector: str | None, subtype: str | None,
                      valuation: dict[str, Any], *, security_type: str | None = None) -> str:
    sector_key = str(sector or "").lower()
    subtype_key = str(subtype or "").upper()
    if str(security_type or "").casefold() in {"etf", "fund"}:
        return "ETF"
    if subtype_key == "TURNAROUND":
        return "TURNAROUND"
    if subtype_key == "SPECIAL_SITUATION" and (valuation.get("normalization") or {}).get(
            "status") != "NOT_REQUIRED":
        return "M&A_TRANSFORMATION"
    if any(word in sector_key for word in (
            "mineral", "material", "mining", "copper", "uranium")):
        return "COMMODITY_MINER"
    if any(word in sector_key for word in (
            "energy", "grid", "datacenter", "industrial", "automation")):
        return "CYCLICAL"
    if "financial" in sector_key:
        return "FINANCIAL"
    metrics = valuation.get("metrics") or {}
    if metrics.get("forward_pe") is None and metrics.get("price_to_sales") is not None:
        return "HIGH_GROWTH_UNPROFITABLE"
    if metrics.get("earnings_growth") is not None or metrics.get("forward_pe") is not None:
        return "PROFITABLE_GROWTH"
    if any(metrics.get(key) is not None for key in (
            "ev_to_ebitda", "free_cash_flow", "fcf_yield")):
        return "MATURE_QUALITY"
    return "UNCLASSIFIED"


def _asset_cluster(cfg: Any, ticker: str) -> str | None:
    target = ticker.upper()
    clusters = (getattr(cfg, "correlation_guardrail", {}) or {}).get("asset_clusters", {})
    for name, spec in clusters.items():
        members = {str(value).upper() for value in (spec or {}).get("members", [])}
        if target in members:
            return str(name)
    return None


def _max_add(current_value: float, total_value: float, cap_pct: float) -> float:
    cap = min(max(cap_pct / 100.0, 0.0), 0.99)
    return max((cap * total_value - current_value) / max(1.0 - cap, 0.01), 0.0)


def build_portfolio_context(cfg: Any, conn: Any, ticker: str, *,
                            state: Any | None, proposed_amount: float = 0.0,
                            sector: str | None = None,
                            cluster: str | None = None,
                            issuer_id: str | None = None,
                            economic_clusters: list[str] | None = None,
                            classification_version: str | None = None) -> dict[str, Any]:
    ticker = ticker.upper()
    safety = (getattr(cfg, "opportunity_discovery_v3_cfg", {}) or {}).get(
        "portfolio_safety", {}
    )
    if state is None or _number(getattr(state, "total_portfolio_value", None)) is None:
        return {
            "status": "DATA_GAP", "existing_ticker_value": None,
            "projected_exposure_available": False, "max_safe_amount_usd": 0.0,
            "block_reason": "portfolio denominator unavailable",
        }
    total = float(state.total_portfolio_value or 0.0)
    if total <= 0:
        return {
            "status": "DATA_GAP", "existing_ticker_value": 0.0,
            "projected_exposure_available": False, "max_safe_amount_usd": 0.0,
            "block_reason": "portfolio denominator is zero",
        }
    resolution = issuer_identity.resolve(conn, ticker, cfg=cfg)
    issuer_id = issuer_id or resolution.get("issuer_id")
    canonical = db.issuer_classification(conn, str(issuer_id)) if issuer_id else None
    canonical_confidence = str((canonical or {}).get("confidence") or "UNAVAILABLE").upper()
    canonical_status = str((canonical or {}).get("status") or "UNAVAILABLE").upper()
    confidence_rank = {"UNAVAILABLE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}
    canonical_reliable = (
        not canonical
        or (
            canonical_status == "AVAILABLE"
            and confidence_rank.get(canonical_confidence, 0) >= confidence_rank["MEDIUM"]
        )
    )
    sector = sector or (canonical or {}).get("sector")
    sector_known = bool(sector) and canonical_reliable
    economic_clusters = list(economic_clusters or (canonical or {}).get(
        "economic_clusters") or ([cluster] if cluster else []))
    cluster = cluster or (economic_clusters[0] if economic_clusters else None) \
        or _asset_cluster(cfg, ticker)
    if cluster and cluster not in economic_clusters:
        economic_clusters.insert(0, cluster)

    security_value = 0.0
    issuer_value = 0.0
    sector_value = 0.0
    cluster_values = {name: 0.0 for name in economic_clusters}
    for position in state.positions:
        if not position.priced:
            continue
        symbol = position.ticker.upper()
        value = float(position.market_value or 0.0)
        if symbol == ticker:
            security_value += value
        held_security = db.security(conn, symbol)
        held_issuer_id = (held_security or {}).get("issuer_id")
        held_classification = (
            db.issuer_classification(conn, str(held_issuer_id))
            if held_issuer_id else None
        )
        if issuer_id and held_issuer_id == issuer_id:
            issuer_value += value
        elif not issuer_id and symbol == ticker:
            issuer_value += value
        held_sector = (held_classification or {}).get("sector") or position.sector
        if sector_known and held_sector == sector:
            sector_value += value
        held_clusters = set((held_classification or {}).get("economic_clusters") or [])
        static_cluster = _asset_cluster(cfg, symbol)
        if static_cluster:
            held_clusters.add(static_cluster)
        for name in cluster_values:
            if name in held_clusters:
                cluster_values[name] += value
    cluster_value = max(cluster_values.values(), default=0.0)
    ticker_cap = float(safety.get("max_ticker_pct", 5))
    sector_cap = float(safety.get("max_sector_pct", 20))
    cluster_cap = float(safety.get("max_cluster_pct", 30))
    caps = {
        "ticker": _max_add(issuer_value, total, ticker_cap),
        "sector": _max_add(sector_value, total, sector_cap),
        "cluster": (_max_add(cluster_value, total, cluster_cap)
                    if economic_clusters else float("inf")),
    }
    max_safe = max(min(caps.values()), 0.0)
    proposed = max(float(proposed_amount or 0.0), 0.0)
    projected_total = total + proposed
    def pct(value: float) -> float:
        return round(value / projected_total * 100.0, 2) if projected_total else 0.0
    opportunity_positions = [position for position in state.positions
                             if position.mode == "opportunity" and position.priced]
    classification_block = None
    if not sector_known:
        classification_block = (
            "portfolio classification confidence below capital threshold"
            if sector else "portfolio sector unavailable"
        )
    return {
        "status": "AVAILABLE" if sector_known else "PARTIAL",
        "projected_exposure_available": True, "sector_exposure_available": sector_known,
        "classification_confidence": canonical_confidence if canonical else None,
        "classification_status": canonical_status if canonical else None,
        "classification_block_reason": classification_block,
        "total_portfolio_value": round(total, 2), "sector": sector,
        "ticker_weight_denominator": "TOTAL_PORTFOLIO_NAV",
        "sector_weight_denominator": "TOTAL_PORTFOLIO_NAV",
        "cluster_weight_denominator": "TOTAL_PORTFOLIO_NAV",
        "current_denominator_usd": round(total, 2),
        "projected_denominator_usd": round(projected_total, 2),
        "issuer_id": issuer_id, "resolved_security": resolution.get("resolved_symbol"),
        "classification_version": classification_version
                                  or (canonical or {}).get("classification_version"),
        "cluster": cluster, "economic_clusters": economic_clusters,
        "existing_security_value": round(security_value, 2),
        "existing_issuer_value": round(issuer_value, 2),
        "existing_ticker_value": round(issuer_value, 2),
        "existing_opportunity_position": round(issuer_value, 2),
        "opportunity_value": round(float(state.opportunity_value or 0.0), 2),
        "open_opportunity_count": len(opportunity_positions),
        "opportunity_budget_remaining": round(trade_signals.remaining_opportunity_budget(cfg, conn), 2),
        "current_ticker_pct": round(issuer_value / total * 100.0, 2),
        "projected_ticker_pct": pct(issuer_value + proposed),
        "current_sector_pct": round(sector_value / total * 100.0, 2),
        "projected_sector_pct": pct(sector_value + proposed),
        "current_cluster_pct": round(cluster_value / total * 100.0, 2),
        "projected_cluster_pct": pct(cluster_value + proposed),
        "cluster_exposures": {
            name: {
                "current_pct": round(value / total * 100.0, 2),
                "projected_pct": pct(value + proposed),
            }
            for name, value in cluster_values.items()
        },
        "limits_pct": {"ticker": ticker_cap, "sector": sector_cap, "cluster": cluster_cap},
        "max_safe_amount_usd": round(max_safe, 2),
        "proposed_amount_usd": round(proposed, 2),
        "projected_caps_pass": proposed <= max_safe + 0.005,
        "block_reason": None if sector_known else "sector classification unavailable",
    }


def assemble_bundle(cfg: Any, conn: Any, ticker: str, *, quote: Any,
                    business_state: dict[str, Any], expectation_state: dict[str, Any],
                    valuation: dict[str, Any], state: Any | None,
                    as_of: datetime | None = None, proposed_amount: float = 0.0,
                    universe_row: dict[str, Any] | None = None,
                    global_risk_snapshot: dict[str, Any] | None = None,
                    classification: dict[str, Any] | None = None,
                    provider_status: dict[str, Any] | None = None,
                    event_context: dict[str, Any] | None = None,
                    narrative_context: dict[str, Any] | None = None,
                    additional_evidence: list[dict[str, Any]] | None = None,
                    sec_fundamentals: dict[str, Any] | None = None,
                    web_research: dict[str, Any] | None = None,
                    identity_resolution: dict[str, Any] | None = None) -> dict[str, Any]:
    current = as_of or datetime.now(timezone.utc)
    ticker = ticker.upper()
    identity_resolution = identity_resolution or issuer_identity.resolve(conn, ticker, cfg=cfg)
    issuer_id = identity_resolution.get("issuer_id")
    # The SQLite registry stores retrieval timestamps in UTC and compares them
    # as text. Translate an exchange-local cutoff before applying that filter.
    evidence_point = (current if current.tzinfo else current.replace(tzinfo=timezone.utc))
    evidence_as_of = evidence_point.astimezone(timezone.utc).isoformat(timespec="seconds")
    evidence = issuer_identity.issuer_evidence(
        conn, str(issuer_id), as_of=evidence_as_of
    ) if issuer_id else db.opportunity_evidence(
        conn, ticker, as_of=evidence_as_of, limit=250
    )
    # Use locally ingested SEC Company Facts before any browser fallback.  They
    # are issuer-level Tier-1 facts and can close balance-sheet gaps even when
    # a document parser has not extracted a visually complex 10-Q table.
    evidence.extend(opportunity_evidence.companyfacts_evidence(
        ticker, sec_fundamentals, issuer_id=issuer_id, now=current,
    ))
    evidence.extend((business_state.get("latest_snapshot") or {}).get("evidence") or [])
    evidence.extend(
        fact for snapshot in business_state.get("_source_snapshots") or []
        for fact in snapshot.get("evidence") or []
        if fact.get("metric") in {
            "stock_split", "room_nights_growth", "gross_bookings_growth",
            "adjusted_eps_growth", "adjusted_ebitda_growth", "free_cash_flow_growth",
        }
    )
    evidence.extend(additional_evidence or [])
    evidence = list({row.get("evidence_id") or row.get("fingerprint"): row
                     for row in evidence if row.get("evidence_id") or row.get("fingerprint")}.values())
    evidence.sort(key=lambda row: (
        str(row.get("field_state")) == "AVAILABLE",
        str(row.get("metric") or "") in business_change.MATERIAL_EVIDENCE_METRICS,
        str(row.get("source_type") or "") in {"sec_filing", "company_release"},
        str(row.get("source_timestamp") or ""),
    ), reverse=True)
    valuation = _valuation_with_shared_evidence(valuation, evidence)
    available_ids = [row["evidence_id"] for row in evidence
                     if row.get("field_state") == "AVAILABLE"]
    gaps = sorted(
        {str(row.get("metric")) for row in evidence
         if row.get("field_state") != "AVAILABLE"}
        | {str(value) for value in business_state.get("data_gaps") or []}
    )
    material_evidence = [
        row for row in evidence
        if row.get("field_state") == "AVAILABLE"
        and str(row.get("metric") or "") in business_change.MATERIAL_EVIDENCE_METRICS
    ]
    evidence_event_context = _event_from_evidence(evidence, current)
    resolved_event_context = (
        evidence_event_context
        if evidence_event_context.get("status") in {
            "EVENT_PENDING", "POST_EVENT_DATA_PENDING", "POST_EVENT_RESEARCH_REQUIRED"
        }
        else event_context or evidence_event_context
    )
    price_response = {
        "price": getattr(quote, "price", None),
        "drawdown_pct": getattr(quote, "drawdown_pct", None),
        "as_of": getattr(quote, "market_as_of", None) or getattr(quote, "as_of", None),
        "market_as_of": getattr(quote, "market_as_of", None),
        "source_checked_at": getattr(quote, "source_checked_at", None)
                             or getattr(quote, "as_of", None),
        "data_age_minutes": getattr(quote, "data_age_minutes", None),
        "source": getattr(quote, "source", None),
        "feed": getattr(quote, "feed", None),
        "market_session": getattr(quote, "market_session", None),
        "price_adjustment": getattr(quote, "price_adjustment", None),
    }
    price_check = opportunity_capital_safety.validate_price(
        cfg, price_response, as_of=current,
    )
    timing_state, recalculation = _refresh_timing_state(
        cfg, expectation_state, quote, business_state=business_state,
    )
    timing = _timing_view(timing_state, resolved_event_context,
                          price_verified=price_check["valid"])
    if recalculation:
        timing["recalculation"] = recalculation
    timing["assessment"] = _timing_assessment(
        timing, quote=quote, business_state=business_state,
        expectation_state=expectation_state, valuation=valuation,
        event_context=resolved_event_context,
    )
    risk = global_risk_snapshot or global_market_risk.latest_policy(conn, cfg)
    classification = classification or opportunity_classification.classify(
        cfg, ticker, universe_row=universe_row,
        metadata=(valuation.get("company_metadata") or {}),
        evidence=evidence, conn=conn, issuer_id=issuer_id,
    )
    sector = classification.get("sector")
    portfolio_context = build_portfolio_context(
        cfg, conn, ticker, state=state, proposed_amount=proposed_amount, sector=sector,
        cluster=classification.get("cluster"), issuer_id=issuer_id,
        economic_clusters=classification.get("economic_clusters") or [],
        classification_version=classification.get("classification_version"),
    )
    quality = _number(expectation_state.get("opportunity_quality")) or 0.0
    discovery = _number(business_state.get("discovery_priority")) or 0.0
    timing_score = _number(timing.get("score")) or 0.0
    negative = bool(business_state.get("negative_reset") or
                    business_state.get("decision") == "RISK_REVIEW")
    summary = business_state.get("triggers") or []
    hard_gates = []
    if not getattr(quote, "ok", False):
        hard_gates.append("PRICE_UNAVAILABLE")
    if not identity_resolution.get("identity_valid"):
        hard_gates.append("SECURITY_IDENTITY_UNRESOLVED")
    if negative:
        hard_gates.append("NEGATIVE_RESET")
    if risk.get("status") == "GLOBAL_RISK_UNKNOWN":
        hard_gates.append("GLOBAL_RISK_UNKNOWN")
    if not portfolio_context.get("projected_exposure_available"):
        hard_gates.append("PORTFOLIO_DENOMINATOR_UNAVAILABLE")
    if not portfolio_context.get("sector_exposure_available"):
        hard_gates.append("SECTOR_EXPOSURE_UNAVAILABLE")
    if not material_evidence and not summary:
        hard_gates.append("BUSINESS_EVIDENCE_INCOMPLETE")
    if not portfolio_context.get("projected_caps_pass", True):
        hard_gates.append("PROJECTED_EXPOSURE_CAP")
    if negative:
        floor = "RISK_REVIEW"
    elif discovery >= float(cfg.opportunity_discovery_v3_cfg.get("research_priority_min", 58)) \
            and quality < float(cfg.opportunity_v2_cfg.get("signal_review_quality_min", 60)):
        floor = "RESEARCH_NOW"
    elif hard_gates or quality < float(cfg.opportunity_v2_cfg.get("signal_review_quality_min", 60)):
        floor = "WATCH"
    elif timing_score < 58:
        floor = "WATCH"
    else:
        floor = "PARTIAL" if timing_score < 72 else "SEND"
    bundle = {
        "schema_version": "opportunity_research_bundle_v3.1",
        "ticker": ticker, "company": (universe_row or {}).get("company_name") or ticker,
        "as_of": current.isoformat(timespec="seconds"),
        "auto_discovery_eligible": bool(universe_row and universe_row.get("eligibility_status")
                                        in {"ELIGIBLE", "PENDING_MARKET_DATA",
                                            "EVENT_FEED_ELIGIBLE"}),
        "universe": universe_row or {"status": "NOT_FOUND"},
        "discovery_stage": business_state.get("discovery_stage"),
        "discovery_priority": discovery,
        "discovery_confidence": business_state.get("discovery_confidence"),
        "business_change_summary": {
            "decision": business_state.get("decision"),
            "primary_trigger": business_state.get("primary_trigger"),
            "latest_reported_period": business_state.get("latest_reported_period"),
            "revenue_growth_trend": business_state.get("revenue_growth_trend"),
            "triggers": summary[:12],
            "data_gaps": business_state.get("data_gaps") or [],
            "negative_reset": negative,
        },
        "expectation_change_summary": {
            key: expectation_state.get(key) for key in (
                "decision", "subtype", "expectation_momentum", "analyst_revision_breadth",
                "estimate_revisions", "revision_history_days", "revision_confidence",
                "target_context", "data_quality", "reasons", "expectation_confidence",
                "expectation_raw_score", "expectation_confidence_cap", "revision_components",
            )
        } | {"fundamental_inflection_score": (expectation_state.get("components") or {}).get(
            "fundamental_inflection")},
        "price_response": price_response,
        "corporate_actions": expectation_state.get("corporate_actions") or {},
        "valuation_context": {**valuation, "profile": valuation_profile(
            ticker, sector, expectation_state.get("subtype"), valuation,
            security_type=classification.get("security_type"),
        )},
        "opportunity_quality": quality, "entry_timing": timing,
        "portfolio_context": portfolio_context, "global_risk": risk,
        "evidence_registry": evidence, "available_evidence_ids": available_ids,
        "data_gaps": gaps, "hard_gates": hard_gates,
        "classification": classification,
        "identity": issuer_identity.identity_block(identity_resolution, classification),
        "provider_status": provider_status or {},
        "event_context": resolved_event_context,
        "narrative_context": narrative_context or {},
        "deterministic_floor": floor, "manual_confirmation_required": True,
        "automatic_trades": 0, "external_llm_api_calls": 0,
    }
    official_splits = [row for row in evidence
                       if row.get("metric") == "stock_split"
                       and row.get("field_state") == "AVAILABLE"
                       and row.get("source_type") in {"sec_filing", "company_release", "company_ir"}
                       and isinstance(row.get("value"), dict)]
    if official_splits:
        latest_official = max(official_splits, key=lambda row: str(
            row["value"].get("legal_effective_date") or ""
        ))
        official_factor = _number(latest_official["value"].get("factor"))
        market_factor = _number(bundle["corporate_actions"].get("split_factor"))
        if official_factor and market_factor and abs(official_factor - market_factor) < 0.001:
            bundle["corporate_actions"].update({
                "split_date": latest_official["value"].get("legal_effective_date"),
                "legal_effective_date": latest_official["value"].get("legal_effective_date"),
                "official_source": latest_official.get("source_document"),
                "official_date_reconciled": True,
            })
    growth_observations = (bundle["business_change_summary"].get("revenue_growth_trend")
                           or {}).get("observations") or []
    historical_acceleration = (
        len(growth_observations) >= 3
        and growth_observations[1]["growth_value"]
        > growth_observations[2]["growth_value"] + 2
    )
    bundle["discovery_trigger"] = (
        business_state.get("primary_trigger")
        or ("HISTORICAL_REVENUE_ACCELERATION" if historical_acceleration else None)
        or ("ANALYST_SCREEN" if expectation_state.get("analyst_actions") else None)
        or ("PRICE_DISLOCATION" if (price_response.get("drawdown_pct") or 0) <= -15 else None)
    )
    bundle["forward_fundamentals"] = rerating_diagnostics.forward_context(bundle)
    bundle["rerating_diagnostics"] = rerating_diagnostics.assess(bundle)
    bundle["validated_thesis"] = rerating_diagnostics.validated_thesis(bundle)
    bundle["why_now"] = rerating_diagnostics.why_now(bundle)
    profile = opportunity_classification.research_profile(
        classification, bundle["valuation_context"]["profile"],
    )
    bundle["valuation_context"]["research_profile"] = profile
    bundle["research_completeness"] = opportunity_research_completeness.assess(
        bundle, classification=classification, profile=profile,
        provider_status=provider_status, event_context=bundle["event_context"],
    )
    if web_research is not None:
        bundle["web_research"] = {
            key: value for key, value in web_research.items()
            if key != "_business_documents" and key != "evidence"
        }
        bundle["web_research"]["evidence_added"] = len(web_research.get("evidence") or [])
        unresolved_conflicts = [row for row in web_research.get("conflicts") or []
                                if row.get("resolution") == "UNRESOLVED"]
        if unresolved_conflicts:
            completeness = bundle["research_completeness"]
            completeness["capital_complete"] = False
            completeness["confidence"] = "LOW"
            completeness["score"] = min(float(completeness.get("score") or 0), 60.0)
            issue = ("CONFLICTING_EVIDENCE" if any(
                row.get("status") == "CONFLICTING_EVIDENCE" for row in unresolved_conflicts
            ) else "UNVERIFIED_EVIDENCE_COMPARABILITY")
            completeness["critical_failures"] = list(dict.fromkeys([
                *(completeness.get("critical_failures") or []), issue,
            ]))
    safety_candidate = {
        "subtype": expectation_state.get("subtype"),
        "type": expectation_state.get("subtype"),
        "drawdown_pct": getattr(quote, "drawdown_pct", None),
        "opportunity_quality": quality,
        "current_entry_timing": timing.get("score"),
        "timing_confidence": timing.get("confidence"),
        "news_triggered": bool(expectation_state.get("news_triggered")),
        "post_earnings_assessment": expectation_state.get("post_earnings_assessment"),
        "institutional": bool(expectation_state.get("institutional")),
    }
    bundle["capital_safety"] = opportunity_capital_safety.assess(
        cfg, bundle, candidate=safety_candidate, proposed_amount=proposed_amount,
    )
    if not bundle["capital_safety"]["can_allocate_capital"]:
        fallback = str(bundle["capital_safety"]["fallback_action"]).upper()
        if floor in {"PARTIAL", "SEND", "ARMED_WATCH"} or fallback in {
                "RESEARCH_REQUIRED", "RISK_REVIEW", "DATA_BLOCKED"}:
            floor = fallback
            bundle["deterministic_floor"] = floor
    material = json.dumps({
        "ticker": ticker,
        "business": {key: value for key, value in business_state.items()
                     if not str(key).startswith("_")},
        "expectation": expectation_state,
        "valuation": valuation, "price": bundle["price_response"], "risk": risk,
        "classification": classification, "event": bundle.get("event_context"),
        "narrative": bundle.get("narrative_context"),
        "identity": bundle.get("identity"),
        "research_completeness": bundle.get("research_completeness"),
        "evidence": [
            {key: row.get(key) for key in (
                "evidence_id", "metric", "scope", "value", "field_state",
                "source_document", "source_timestamp", "freshness_status", "confidence",
            )}
            for row in evidence
        ],
    }, sort_keys=True, default=str)
    bundle["bundle_fingerprint"] = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return bundle


def _bounded_agent_value(value: Any, *, depth: int = 0) -> Any:
    """Recursively bound provider payloads before they reach an LLM prompt."""
    if depth >= 4:
        return str(value)[:300]
    if isinstance(value, dict):
        return {
            str(key): _bounded_agent_value(item, depth=depth + 1)
            for key, item in list(value.items())[:20]
        }
    if isinstance(value, list):
        return [_bounded_agent_value(item, depth=depth + 1) for item in value[:10]]
    if isinstance(value, str):
        return value[:600]
    return value


def compact_bundle(bundle: dict[str, Any], *, review: bool = False) -> dict[str, Any]:
    """Bounded context for agents; raw evidence stays in the registry."""
    evidence_limit = 4 if review else 10
    rows = list(bundle.get("evidence_registry") or [])
    accounting = next((row for row in rows
                       if row.get("metric") == "upfront_license_revenue"
                       and row.get("field_state") == "AVAILABLE"
                       and row.get("source_tier") == "TIER_1"
                       and row.get("provenance_status") == "VERIFIED"), None)
    if accounting:
        rows = [accounting, *(row for row in rows if row is not accounting)]
    evidence = []
    for row in rows[:evidence_limit]:
        compact_row = {key: row.get(key) for key in (
            "evidence_id", "metric", "scope", "entity", "value", "unit", "period",
            "field_state", "source_type", "source_document", "source_span",
            "source_timestamp", "freshness_status", "confidence",
        ) if row.get(key) is not None}
        if row is accounting:
            compact_row["metric_definition"] = str(
                (row.get("metadata") or {}).get("metric_definition") or ""
            )[:240]
        for text_key, limit in (
            ("source_document", 180 if review else 300),
            ("source_span", 320 if review else 500),
        ):
            if compact_row.get(text_key) is not None:
                compact_row[text_key] = str(compact_row[text_key])[:limit]
        evidence.append(compact_row)
    business = dict(bundle.get("business_change_summary") or {})
    business["triggers"] = (business.get("triggers") or [])[:5 if review else 12]
    expectation = dict(bundle.get("expectation_change_summary") or {})
    quality = dict(expectation.get("data_quality") or {})
    providers = {}
    for name, spec in list((quality.get("providers") or {}).items())[:8]:
        if not isinstance(spec, dict):
            providers[name] = spec
            continue
        providers[name] = {key: spec.get(key) for key in (
            "status", "capability", "source", "timestamp", "freshness",
            "freshness_status", "error",
        ) if spec.get(key) is not None}
    expectation["data_quality"] = {
        key: quality.get(key) for key in (
            "analyst_revision_feed", "estimate_revision_feed",
            "target_revision_feed", "critical_degraded",
        ) if quality.get(key) is not None
    } | {"providers": providers}
    expectation["reasons"] = (expectation.get("reasons") or [])[:5 if review else 10]
    if review:
        def fields(name: str, keys: tuple[str, ...]) -> dict[str, Any]:
            value = bundle.get(name) or {}
            if not isinstance(value, dict):
                return {}
            return _bounded_agent_value({
                key: value.get(key) for key in keys if value.get(key) is not None
            })

        # Final Review needs the decision state and its evidence, not the full
        # research workspace repeated for every candidate. Keeping this packet
        # small prevents hidden model reasoning from exhausting the response
        # allowance before it can return its structured decisions.
        return {
            key: _bounded_agent_value(bundle.get(key)) for key in (
                "schema_version", "ticker", "company", "as_of",
                "auto_discovery_eligible", "discovery_stage",
                "discovery_priority", "discovery_confidence",
                "opportunity_quality", "deterministic_floor",
                "bundle_fingerprint", "discovery_trigger", "validated_thesis",
            )
        } | {
            "entry_timing": fields("entry_timing", (
                "score", "raw_score", "actionable_score", "confidence_penalty",
                "decision", "confidence", "is_actionable", "actionability_status",
                "missing_inputs", "event_cap", "event_policy", "assessment",
            )),
            "price_response": fields("price_response", (
                "price", "price_timestamp", "source", "drawdown_pct",
                "rsi", "near_52w_high", "data_freshness",
            )),
            "valuation_context": fields("valuation_context", (
                "valuation_status", "valuation_source", "valuation_timestamp",
                "valuation_reason", "metrics", "normalization",
            )),
            "portfolio_context": fields("portfolio_context", (
                "status", "projected_exposure_available", "sector_exposure_available",
                "classification_confidence", "sector", "cluster",
                "opportunity_budget_remaining", "current_ticker_pct",
                "projected_ticker_pct", "current_sector_pct", "projected_sector_pct",
                "max_safe_amount_usd", "proposed_amount_usd",
                "projected_caps_pass", "block_reason",
            )),
            "global_risk": fields("global_risk", (
                "global_risk_score", "structural_risk_score", "tactical_risk_score",
                "tactical_regime", "market_regime", "data_quality", "status",
            )),
            "data_gaps": _bounded_agent_value((bundle.get("data_gaps") or [])[:12]),
            "hard_gates": _bounded_agent_value(bundle.get("hard_gates") or {}),
            "capital_safety": fields("capital_safety", (
                "can_allocate_capital", "fallback_action", "lifecycle_stage",
                "manual_confirmation_required", "security_identity_status",
                "price_data_valid", "price_freshness", "material_evidence_count",
                "valuation_sufficient", "fundamental_reset_status", "timing_score",
                "timing_confidence", "timing_actionable", "timing_sufficient",
                "earnings_event_block", "portfolio_context_sufficient",
                "global_risk_sufficient", "quality_score",
                "confidence_adjusted_quality_score", "research_completeness_score",
                "research_completeness_confidence", "research_completeness_sufficient",
                "opportunity_quality_state", "opportunity_quality_confidence",
                "expectation_confidence", "overall_opportunity_confidence",
                "missing_requirements", "deterministic_max_amount_usd",
            )),
            "classification": fields("classification", (
                "status", "confidence", "sector", "industry", "primary_theme",
                "economic_clusters", "security_type", "source", "conflicts",
            )),
            "event_context": fields("event_context", (
                "status", "reason", "earnings_at", "earnings_status",
                "earnings_source", "earnings_confidence", "earnings_in_days",
                "earnings_label", "event_policy", "actionable_timing_cap",
                "capital_policy",
            )),
            "research_completeness": fields("research_completeness", (
                "version", "profile", "score", "confidence", "capital_complete",
                "critical_failures", "gap_audit",
            )),
            "forward_fundamentals": fields("forward_fundamentals", (
                "fields", "missing", "consensus_source", "revision_confidence",
            )),
            "rerating_diagnostics": fields("rerating_diagnostics", (
                "status", "material_drawdown", "derating_cause", "derating_severity",
                "temporary_or_structural", "evidence_confidence", "missing",
            )),
            "why_now": fields("why_now", (
                "positive", "negative", "what_changed_recently",
                "what_market_appears_to_price", "next_confirmation_or_invalidation",
            )),
            "corporate_actions": fields("corporate_actions", (
                "split_source_status", "split_factor", "split_date",
                "price_adjusted", "eps_adjusted", "analyst_target_adjusted",
                "consensus_series_adjusted", "unverified_target_jumps",
            )),
            "business_change_summary": _bounded_agent_value({
                key: business.get(key) for key in (
                    "decision", "primary_trigger", "latest_reported_period",
                    "revenue_growth_trend", "data_gaps", "negative_reset",
                ) if business.get(key) is not None
            } | {
                "triggers": [{
                    key: trigger.get(key) for key in (
                        "class", "direction", "strength", "score", "status",
                        "fiscal_period", "filing_date", "source_type",
                    ) if trigger.get(key) is not None
                } for trigger in (business.get("triggers") or [])[:3]
                if isinstance(trigger, dict)]
            }),
            "expectation_change_summary": _bounded_agent_value({
                key: expectation.get(key) for key in (
                    "decision", "subtype", "expectation_momentum",
                    "analyst_revision_breadth",
                    "revision_confidence", "target_context", "data_quality", "reasons",
                    "expectation_confidence", "expectation_raw_score",
                    "expectation_confidence_cap", "revision_components",
                    "fundamental_inflection_score",
                ) if expectation.get(key) is not None
            } | ({
                "estimate_revisions": {
                    "current": (expectation.get("estimate_revisions") or {}).get("current")
                }
            } if isinstance(expectation.get("estimate_revisions"), dict) else {})),
            "evidence_registry": evidence,
        }
    return {
        key: _bounded_agent_value(bundle.get(key)) for key in (
            "schema_version", "ticker", "company", "as_of", "auto_discovery_eligible",
            "discovery_stage", "discovery_priority", "discovery_confidence",
            "opportunity_quality", "entry_timing", "price_response", "valuation_context",
            "portfolio_context", "global_risk", "data_gaps", "hard_gates",
            "deterministic_floor", "capital_safety", "bundle_fingerprint", "universe",
            "classification", "provider_status", "event_context",
            "identity", "narrative_context",
            "research_completeness", "web_research", "discovery_trigger",
            "validated_thesis", "forward_fundamentals", "rerating_diagnostics",
            "why_now", "corporate_actions",
        )
    } | {
        "business_change_summary": _bounded_agent_value(business),
        "expectation_change_summary": _bounded_agent_value(expectation),
        "evidence_registry": evidence,
    }


def build_manual_bundle(cfg: Any, conn: Any, provider: Any, ticker: str, *,
                        as_of: datetime | None = None, persist: bool = False,
                        deep: bool = False) -> dict[str, Any]:
    live_persist = bool(persist and as_of is None)
    current = as_of or datetime.now(timezone.utc)
    requested_ticker = ticker.upper()
    resolution = issuer_identity.resolve(conn, requested_ticker, cfg=cfg)
    ticker = str(resolution.get("resolved_symbol") or requested_ticker).upper()
    quote = provider.get_quote(ticker, use_cache=False)
    if as_of is None:
        current = datetime.now(timezone.utc)
    holdings = core_ig_qs.active_portfolio_holdings(cfg, conn)
    holding_tickers = [str(row["ticker"]).upper() for row in holdings]
    holding_quotes = provider.get_quotes(holding_tickers, use_cache=True)
    holding_quotes[ticker] = quote
    state = portfolio.build_state(
        holdings, holding_quotes, cfg.target_allocations,
        cash_balance=(0.0 if core_ig_qs.enabled(cfg) else db.cash_balance(conn)),
    )
    official = company_ir.refresh_triggered(
        cfg, conn, [ticker], as_of=current,
        persist=live_persist, include_sec=True,
    )
    documents = list(official.get("documents") or [])
    provider_result = (official.get("results") or {}).get(ticker) or {}
    if live_persist and cfg.is_sec_ready():
        try:
            sec_companyfacts.refresh(cfg, conn, [ticker], now=current.replace(tzinfo=None))
        except Exception:
            pass
    business = business_change.scan_universe(
        cfg, conn, [ticker], {ticker: quote}, documents=documents, now=current,
        persist=live_persist,
    ).get(ticker) or {}
    expectation = expectation_change.scan_universe(
        cfg, conn, [ticker], {ticker: quote}, business_by_ticker={ticker: business},
        now=current, persist=live_persist, use_live_providers=as_of is None,
    ).get(ticker) or {}
    business = business_change.rescore_with_expectations(
        cfg, conn, {ticker: business}, {ticker: expectation}, {ticker: quote},
        now=current, persist=live_persist,
    ).get(ticker) or business
    fundamentals = sec_companyfacts.context_for(conn, [ticker]).get(ticker) or {}
    valuation = valuation_context.resolve(
        cfg, ticker, known_forward_pe=getattr(quote, "forward_pe", None),
        sec_fundamentals=fundamentals,
    )
    try:
        event_calendar.refresh(
            cfg, conn, [ticker], priority_tickers=[ticker],
            now=current.replace(tzinfo=None),
        )
    except Exception:
        pass
    calendar_context = event_context_from_calendar(event_calendar.risk_for_ticker(
        cfg, conn, ticker, "opportunity", now=current.replace(tzinfo=None),
        opportunity_type=expectation.get("subtype"),
    ))
    universe_row = db.global_discovery_security(conn, ticker)
    classification = opportunity_classification.classify(
        cfg, ticker, universe_row=universe_row,
        metadata=valuation.get("company_metadata") or {},
        conn=conn, issuer_id=resolution.get("issuer_id"),
    )
    valuation["identity_normalization"] = issuer_identity.valuation_normalization(
        resolution, valuation
    )
    provider_status = {
        "sec": provider_result.get("sec", "NOT_VERIFIED"),
        "company_ir": provider_result.get("ir", "NOT_VERIFIED"),
    }
    narrative_context = public_narrative.velocity_snapshot(
        conn, ticker, cfg.public_narrative_cfg,
        now=current.astimezone().replace(tzinfo=None), persist=False,
    )
    if not (narrative_context.get("accelerating")
            and narrative_context.get("direction") == "positive"):
        narrative_context = {}
    bundle = assemble_bundle(
        cfg, conn, ticker, quote=quote, business_state=business,
        expectation_state=expectation, valuation=valuation, state=state,
        as_of=current, universe_row=universe_row, classification=classification,
        provider_status=provider_status, event_context=calendar_context,
        narrative_context=narrative_context,
        sec_fundamentals=fundamentals,
        identity_resolution=resolution,
    )
    if deep:
        web = web_research_gateway.gateway(cfg, conn).enrich(
            ticker, bundle, as_of=current, mode="OPPORTUNITY_MANUAL_DEEP",
            persist=live_persist, requester="opportunity-consult --deep",
        )
        web_documents = list(web.get("_business_documents") or [])
        if web_documents:
            business = business_change.scan_universe(
                cfg, conn, [ticker], {ticker: quote},
                documents=[*documents, *web_documents],
                expectations={ticker: expectation}, now=current, persist=live_persist,
            ).get(ticker) or business
            # Web facts can materially change the fundamental inflection. Re-run
            # the bounded expectation layer before the final bundle so that a
            # fresh filing/release cannot remain paired with stale zero scores.
            expectation = expectation_change.scan_universe(
                cfg, conn, [ticker], {ticker: quote},
                business_by_ticker={ticker: business}, now=current,
                persist=live_persist, use_live_providers=as_of is None,
            ).get(ticker) or expectation
            business = business_change.rescore_with_expectations(
                cfg, conn, {ticker: business}, {ticker: expectation}, {ticker: quote},
                now=current, persist=live_persist,
            ).get(ticker) or business
        classification = opportunity_classification.classify(
            cfg, ticker, universe_row=universe_row,
            metadata=valuation.get("company_metadata") or {},
            evidence=[*(bundle.get("evidence_registry") or []), *(web.get("evidence") or [])],
            conn=conn, issuer_id=resolution.get("issuer_id"),
            force_refresh=True,
        )
        if live_persist:
            _persist_shared_research_context(
                conn, ticker, issuer_id=resolution.get("issuer_id")
                or (universe_row or {}).get("issuer_id"),
                valuation=valuation, classification=classification, current=current,
            )
        bundle = assemble_bundle(
            cfg, conn, ticker, quote=quote, business_state=business,
            expectation_state=expectation, valuation=valuation, state=state,
            as_of=current, universe_row=universe_row, classification=classification,
            provider_status=provider_status,
            event_context=web.get("event_context") or calendar_context,
            narrative_context=narrative_context,
            additional_evidence=list(web.get("evidence") or []), web_research=web,
            sec_fundamentals=fundamentals,
            identity_resolution=resolution,
        )
        bundle["external_llm_api_calls"] = int(web.get("llm_calls") or 0)
    else:
        bundle["web_research"] = {
            "mode": "DISABLED_NORMAL_CONSULT", "web_research_calls": 0,
            "pages_reviewed": 0, "llm_calls": 0, "cost_usd": 0.0,
        }
    return bundle
