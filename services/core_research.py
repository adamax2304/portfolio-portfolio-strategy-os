"""Manual CORE research using the shared evidence and web gateway.

This module does not place orders or change strategic weights. It translates a
shared issuer research bundle into the existing deterministic CORE vocabulary.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from services import (core_ai_cycle, core_capital_safety, core_portfolio_manager,
                      core_strategy, db, global_market_risk, opportunity_classification,
                      opportunity_research, opportunity_research_completeness,
                      portfolio, risk_manager, web_research_gateway)


def _security_kind(bundle: dict[str, Any]) -> str:
    value = str((bundle.get("universe") or {}).get("security_type") or
                (bundle.get("classification") or {}).get("security_type") or "equity")
    return "etf" if value.casefold() in {"etf", "fund"} else value.casefold()


def _reassess(cfg: Any, conn: Any, bundle: dict[str, Any]) -> None:
    classification = opportunity_classification.classify(
        cfg, bundle["ticker"], universe_row=bundle.get("universe") or {},
        metadata=(bundle.get("valuation_context") or {}).get("company_metadata") or {},
        evidence=bundle.get("evidence_registry") or [],
        conn=conn, issuer_id=(bundle.get("identity") or {}).get("issuer_id"),
        force_refresh=True,
    )
    bundle["classification"] = classification
    profile = opportunity_classification.research_profile(
        classification, str((bundle.get("valuation_context") or {}).get("profile") or ""),
    )
    bundle["research_completeness"] = opportunity_research_completeness.assess(
        bundle, classification=classification, profile=profile,
        provider_status=bundle.get("provider_status") or {},
        event_context=bundle.get("event_context") or {},
    )


def _native_core_portfolio_context(
    cfg: Any, conn: Any, provider: Any, shared: dict[str, Any], *,
    sector: str | None, asset_kind: str, role: str, thesis: dict[str, Any],
    now: datetime,
) -> dict[str, Any]:
    """Build a live CORE-only capital context for a manual CORE consult.

    The shared Opportunity bundle intentionally applies Opportunity sleeve
    caps.  Reusing it for CORE caused diversified funds such as XLV to inherit
    an unrelated five-percent single-security ceiling.  This helper mirrors
    the production CORE manager using fresh CORE holdings, CORE NAV, the
    current global-risk policy, and the cash-reserve prerequisite.
    """
    ticker = str(shared["ticker"]).upper()
    if not sector:
        return {
            "status": "UNAVAILABLE", "capital_permitted": False,
            "reason": "canonical CORE sector is unresolved",
            "capital_safety_source": "CORE_CAPITAL_SAFETY_V3.1",
        }

    from services import core_ig_qs
    if core_ig_qs.enabled(cfg):
        known = next((row for row in core_ig_qs.active_core_holdings(cfg, conn)
                      if row["ticker"] == ticker), None)
        quote = provider.get_quote(ticker, use_cache=False)
        return {
            "status": "UNAVAILABLE", "capital_permitted": False,
            "reason": "IG-QS v1.4 is the sole active CORE capital-review route; "
                      "legacy core-consult cannot issue accumulation signals",
            "active_position": known,
            "current_price": getattr(quote, "price", None),
            "broker_cash_known": False,
            "capital_safety_source": "IG_QS_V1_4",
        }

    holdings = db.rows_to_dicts(db.get_holdings(conn, include_zero=False))
    tickers = sorted({str(row.get("ticker") or "").upper() for row in holdings if row.get("ticker")} | {ticker})
    quotes = provider.get_quotes(tickers, use_cache=False) if tickers else {}
    quote = quotes.get(ticker) or provider.get_quote(ticker, use_cache=False)
    quotes[ticker] = quote
    state = portfolio.build_state(
        holdings, quotes, cfg.target_allocations,
        cash_balance=db.cash_balance(conn),
    )
    sector_weight = state.sector_map().get(str(sector))
    if sector_weight is None:
        return {
            "status": "UNAVAILABLE", "capital_permitted": False,
            "reason": "CORE target sector is not configured",
            "capital_safety_source": "CORE_CAPITAL_SAFETY_V3.1",
        }

    global_policy = global_market_risk.latest_policy(conn, cfg)
    correlation_cfg = getattr(cfg, "correlation_guardrail", {}) or {}
    guardrail = risk_manager.correlation_guardrail(state.sector_weights, correlation_cfg)
    core_nav = max(float(getattr(state, "core_nav", 0.0) or 0.0), 0.0)
    core_positions = [
        position for position in state.positions
        if str(getattr(position, "mode", "") or "").lower() == "core" and position.priced
    ]
    current_by_ticker = {
        str(position.ticker).upper(): float(position.market_value or 0.0)
        for position in core_positions
    }
    current_conviction = sum(
        float(position.market_value or 0.0) for position in core_positions
        if position.sector == sector and core_strategy.asset_role(
            cfg, position.ticker, sector
        ) == core_strategy.CONVICTION_UPGRADE
    )
    asset_cluster_values = {
        str(name): sum(
            float(position.market_value or 0.0) for position in core_positions
            if str(position.ticker).upper() in {
                str(value).upper() for value in (cluster.get("members") or [])
            }
        )
        for name, cluster in (correlation_cfg.get("asset_clusters") or {}).items()
    }
    overlay = core_ai_cycle.portfolio_overlay(cfg, state, conn)
    candidate_cycle = core_ai_cycle.candidate_context(cfg, ticker, sector, conn)
    candidate = core_portfolio_manager._quote_candidate(
        {}, quote,
        float(core_portfolio_manager.settings(cfg).get("max_core_daily_bar_age_hours", 96) or 96),
    )
    valuation_status = str((shared.get("valuation_context") or {}).get("valuation_status") or "").upper()
    candidate.update({
        "ticker": ticker, "sector": sector, "asset_kind": asset_kind,
        "core_policy_role": role, "thesis_status": thesis.get("status"),
        "thesis_assessment": thesis, "actual_pct": sector_weight.actual_pct,
        "core_ticker_market_value": current_by_ticker.get(ticker, 0.0),
        "core_book_market_value": core_nav,
        "core_conviction_sector_market_value": current_conviction,
        "core_asset_cluster_market_values": asset_cluster_values,
        "valuation": "neutral" if asset_kind == "etf" else (
            "passed" if valuation_status in {"AVAILABLE", "ATTRACTIVE", "FAIR"} else "unavailable"
        ),
        "event_days": core_portfolio_manager._event_days(conn, ticker, now.replace(tzinfo=None)),
        "score": 8 if role == core_strategy.CORE_DEFAULT else 7,
        "ai_cycle_overlay": overlay,
        "candidate_ai_cycle": candidate_cycle,
        "ai_capex_sensitivity": candidate_cycle["ai_capex_sensitivity"],
    })
    candidate["event_block"] = (
        candidate["event_days"] is not None and candidate["event_days"] <= 3
    )
    reserve_policy = (global_policy.get("policy") or {}).get("minimum_cash_reserve_pct")
    candidate["cash_reserve"] = core_capital_safety.cash_reserve_status(
        cash_balance_usd=db.cash_balance(conn),
        core_nav_usd=core_nav,
        minimum_cash_reserve_pct=(None if reserve_policy is None else float(reserve_policy)),
        ledger_configured=bool(db.cash_ledger_recent(conn, limit=1)),
    )
    candidate["ai_cycle_new_capital_priority"] = core_ai_cycle.new_capital_priority(
        cfg, sector, overlay, actual_pct=sector_weight.actual_pct,
        target_pct=sector_weight.target_pct,
    )

    month_start = now.date().replace(day=1).isoformat()
    monthly_budget = float(
        getattr(cfg, "trade_budgets_cfg", {}).get("core_monthly_usd")
        or getattr(cfg, "budgeting_cfg", {}).get("monthly_core_budget_usd") or 0.0
    )
    monthly_remaining = max(monthly_budget - db.core_buy_total_since(conn, month_start), 0.0)
    required_topup = max(core_nav * float(sector_weight.target_pct) / 100.0 - float(sector_weight.market_value), 0.0)
    queue = conn.execute(
        "SELECT * FROM core_accumulation_queue WHERE sector=? ORDER BY updated_at DESC LIMIT 1",
        (str(sector),),
    ).fetchone()
    queued_intent = max(
        float(queue["capital_intent_usd"] or 0.0) if queue else 0.0,
        float(queue["queued_amount_usd"] or queue["queued_tranche_usd"] or 0.0) if queue else 0.0,
    )
    nominal = monthly_budget * float(sector_weight.target_pct) / 100.0
    planned = min(
        queued_intent if queued_intent > 0 else nominal,
        required_topup, monthly_remaining,
    )
    plan = {
        "sector": sector, "ticker": ticker,
        "strategic_tier": core_strategy.strategic_tier(cfg, str(sector)) or 4,
        "target_pct": sector_weight.target_pct,
        "final_target_value_usd": core_nav * float(sector_weight.target_pct) / 100.0,
        "current_market_value_usd": sector_weight.market_value,
        "required_topup_usd": required_topup,
        "nominal_monthly_tranche_usd": nominal,
        "cycle_tranche_usd": planned,
        "monthly_remaining_budget_usd": monthly_remaining,
    }
    context = core_portfolio_manager.build_context(
        cfg, candidate, plan, guardrail, queued_amount_usd=queued_intent,
        global_policy=global_policy, thesis_status=str(thesis.get("status") or "UNKNOWN"),
    )
    context.update({
        "status": "AVAILABLE",
        "capital_safety_source": "CORE_CAPITAL_SAFETY_V3.1",
        "opportunity_sleeve_excluded_usd": round(float(getattr(state, "opportunity_value", 0.0) or 0.0), 2),
    })
    return context


def build_manual_bundle(cfg: Any, conn: Any, provider: Any, ticker: str, *,
                        deep: bool = False, as_of: datetime | None = None) -> dict[str, Any]:
    current = as_of or datetime.now(timezone.utc)
    shared = opportunity_research.build_manual_bundle(
        cfg, conn, provider, ticker, persist=False, as_of=as_of, deep=False,
    )
    web: dict[str, Any] = {
        "status": "DISABLED_FAST_CONSULT", "web_research_calls": 0,
        "page_requests": 0, "pages_reviewed": 0, "llm_calls": 0, "cost_usd": 0.0,
    }
    if deep:
        web = web_research_gateway.gateway(cfg, conn).enrich(
            shared["ticker"], shared, mode="CORE_MANUAL_DEEP", as_of=current,
            persist=as_of is None, requester="core-consult --deep",
        )
        combined = {
            row.get("evidence_id") or row.get("fingerprint"): row
            for row in [*(shared.get("evidence_registry") or []), *(web.get("evidence") or [])]
            if row.get("evidence_id") or row.get("fingerprint")
        }
        shared["evidence_registry"] = list(combined.values())
        _reassess(cfg, conn, shared)
    classification = shared.get("classification") or {}
    sector = classification.get("sector")
    asset_kind = _security_kind(shared)
    role = core_strategy.asset_role(cfg, shared["ticker"], sector, asset_kind)
    eligible = bool(sector and core_strategy.core_asset_allowed(
        cfg, shared["ticker"], str(sector), asset_kind,
    ))
    thesis = core_capital_safety.resolve_thesis_status(
        conn, cfg, shared["ticker"], sector=sector, asset_kind=asset_kind,
        role=role, now=current.replace(tzinfo=None),
    )
    thesis_policy = core_capital_safety.thesis_gate(thesis.get("status"), role, cfg)
    completeness = shared.get("research_completeness") or {}
    timing = shared.get("entry_timing") or {}
    valuation = shared.get("valuation_context") or {}
    tier_c_overlay = core_strategy.research_overlay(cfg, shared["ticker"], sector)
    tier_c_role = core_strategy.candidate_role(cfg, shared["ticker"], sector)
    core_context = _native_core_portfolio_context(
        cfg, conn, provider, shared, sector=sector, asset_kind=asset_kind,
        role=role, thesis=thesis, now=current,
    )
    if not eligible:
        action, reason = "NO_ADD", "security is outside the configured CORE roles"
    elif not core_context.get("capital_permitted", False):
        action, reason = "WAIT", str(
            core_context.get("capital_block_reason")
            or core_context.get("reason")
            or "CORE capital safety blocks additional capital"
        )
    elif not thesis_policy.get("allowed"):
        action, reason = "WAIT", str(thesis_policy.get("reason"))
    elif not completeness.get("capital_complete"):
        action, reason = "WAIT", "capital-critical research gaps remain"
    elif str(valuation.get("valuation_status") or "").upper() not in {"AVAILABLE", "ATTRACTIVE", "FAIR"}:
        action, reason = "WAIT", "valuation context is incomplete"
    elif str(timing.get("decision") or "").upper() in {"BUY_NOW", "SEND"}:
        action, reason = "ADD_REVIEW", "research and current CORE entry checks support manual review"
    elif str(timing.get("decision") or "").upper() == "PARTIAL":
        action, reason = "PARTIAL_REVIEW", "research is sufficient; timing supports only a partial review"
    else:
        action, reason = "WAIT", "CORE thesis may be valid but current timing is not ready"
    return {
        "schema_version": "core_research_bundle_v1",
        "ticker": shared["ticker"], "company": shared.get("company"),
        "as_of": shared.get("as_of"), "core_eligible": eligible,
        "strategic_sector": sector, "core_role": role,
        "tier_c_role": tier_c_role,
        "ai_productivity_overlay": tier_c_overlay,
        "portfolio_diversification_impact": (
            "POSITIVE_AI_CYCLE_DIVERSIFICATION"
            if sector == "ai_productivity_tier_c" else "STANDARD_SECTOR_EFFECT"
        ),
        "classification": classification, "business_quality": {
            "thesis_status": thesis.get("status"), "thesis_reason": thesis.get("reason"),
            "business_evidence_count": len(shared.get("available_evidence_ids") or []),
        },
        "identity": shared.get("identity") or {},
        "latest_evidence": (shared.get("evidence_registry") or [])[:40],
        "valuation": valuation, "entry_timing": timing,
        "portfolio_context": core_context,
        "global_risk": shared.get("global_risk") or {},
        "research_completeness": completeness, "web_research": {
            key: value for key, value in web.items()
            if key not in {"evidence", "_business_documents"}
        },
        "deterministic_action": action, "decision_reason": reason,
        "capital_readiness": {
            "research_complete": bool(completeness.get("capital_complete")),
            "valuation_ready": str(valuation.get("valuation_status") or "").upper()
                              in {"AVAILABLE", "ATTRACTIVE", "FAIR"},
            "timing_decision": timing.get("decision"),
            "capital_permitted": action in {"ADD_REVIEW", "PARTIAL_REVIEW"}
                                 and bool(core_context.get("capital_permitted")),
        },
        "suggested_tranche_usd": 0.0,
        "strategy_mutations": {"target_weights_changed": False,
                               "monthly_budget_changed": False,
                               "sector_caps_changed": False},
        "manual_confirmation_required": True, "automatic_trades": 0,
        "external_llm_api_calls": int(web.get("llm_calls") or 0),
    }
