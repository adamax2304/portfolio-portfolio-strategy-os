"""Bounded LLM coordination layer for the existing deterministic CORE system.

The Steward can prioritise research and manual review.  It cannot calculate a
position size, alter the strategy, create a CORE recommendation, or execute an
order.  Every capital-bearing path still starts in the normal CORE rules.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
from typing import Any

from services import (agent_storage, core_capital_safety, core_strategy, db,
                      digest, global_market_risk, web_research_gateway)
from services.agent_context import compact_news
from services.agent_runner import AgentRunner
from services.agent_schemas import CorePortfolioStewardOutput
from services.agents.core_thesis_monitor import _compact_evidence


AGENT_NAME = "core_portfolio_steward"
PROMPT = "prompts/agents/core_portfolio_steward.md"
_PORTFOLIO_TICKER = "__PORTFOLIO__"
_MAX_EVIDENCE_PER_TICKER = 4
_MATERIAL_ACTIONS = {"CORE_ADD_REVIEW", "PAUSE_DCA", "THESIS_REVIEW"}


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _event_days(conn, ticker: str, today: date) -> int | None:
    row = conn.execute(
        """SELECT event_date FROM corporate_calendar_events
           WHERE ticker=? AND event_type='earnings' AND event_date>=?
           ORDER BY event_date ASC LIMIT 1""",
        (ticker.upper(), today.isoformat()),
    ).fetchone()
    if row is None:
        return None
    try:
        return max((date.fromisoformat(str(row["event_date"])[:10]) - today).days, 0)
    except ValueError:
        return None


def _quote_fields(quote: Any) -> dict[str, Any]:
    return {
        key: (quote.get(key) if isinstance(quote, dict) else getattr(quote, key, None))
        for key in ("price", "drawdown_pct", "rsi", "weekly_rsi", "ma20", "ma50",
                    "ma200", "atr", "forward_pe", "return_20d_pct", "data_age_minutes")
    }


def _alert_rows(conn, limit: int = 20) -> list[dict[str, Any]]:
    # Steward output is an observation, never an input. Reading its own open
    # alerts would make a previous advisory message look like fresh evidence.
    # Fetch beyond the public limit first: otherwise its own new alerts could
    # crowd a still-open Guardian alert out of the input window.
    rows = [row for row in db.recent_portfolio_alerts(conn, limit=max(limit * 4, 80))
            if str(row["category"] or "").upper() != "CORE_STEWARD"][:limit]
    return [{
        key: row[key] for key in ("category", "ticker", "sector", "severity", "title",
                                  "action", "created_at", "fingerprint", "status")
        if row[key] is not None
    } for row in rows]


def _guardian_run_state(conn, now: datetime, *, required: bool) -> dict[str, Any]:
    """Expose whether scheduled coordination is based on today's fresh health pass."""
    row = conn.execute(
        """SELECT last_success_at,last_failure_at,last_error
           FROM scheduler_job_health WHERE job_name='portfolio_guardian_daily'"""
    ).fetchone()
    if row is None or not row["last_success_at"]:
        return {"status": "MISSING", "capital_adds_allowed": not required}

    def parse(value: Any) -> datetime | None:
        try:
            parsed = datetime.fromisoformat(str(value))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            return None

    success = parse(row["last_success_at"])
    failure = parse(row["last_failure_at"])
    current = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    fresh = success is not None and 0 <= (current - success).total_seconds() <= 6 * 3600
    failed_after_success = bool(failure and (success is None or failure > success))
    ready = fresh and not failed_after_success
    return {
        "status": "CURRENT" if ready else "STALE_OR_FAILED",
        "last_success_at": row["last_success_at"],
        "last_failure_at": row["last_failure_at"],
        "capital_adds_allowed": ready or not required,
    }


def _candidate_precheck(cfg, conn, candidate: dict[str, Any], plan: dict[str, Any] | None,
                        today: date) -> dict[str, Any]:
    """Explain whether normal CORE review remains possible; never produces capital."""
    ticker = str(candidate.get("ticker") or "").upper()
    sector = str(candidate.get("sector") or "")
    role = core_strategy.asset_role(cfg, ticker, sector, candidate.get("asset_kind"))
    thesis = core_capital_safety.resolve_thesis_status(
        conn, cfg, ticker, sector=sector, asset_kind=candidate.get("asset_kind"), role=role,
    )
    thesis_gate = core_capital_safety.thesis_gate(thesis.get("status"), role, cfg)
    earnings_days = _event_days(conn, ticker, today)
    blockers: list[str] = []
    if plan is None:
        blockers.append("no deterministic sector pacing plan")
    elif plan.get("blocked_reason"):
        blockers.append(str(plan["blocked_reason"]))
    elif _number(plan.get("cycle_tranche_usd")) <= 0:
        blockers.append("no CORE tranche is due this cycle")
    if candidate.get("price_ok") is False or str(candidate.get("data_freshness") or "").upper() != "FRESH":
        blockers.append("fresh market data is unavailable")
    if str(candidate.get("valuation") or "neutral").lower() == "failed":
        blockers.append("valuation gate failed")
    if not thesis_gate.get("allowed"):
        blockers.append(str(thesis_gate.get("reason") or "thesis gate blocked"))
    if earnings_days is not None and earnings_days <= 5:
        blockers.append(f"earnings in {earnings_days} day(s)")
    return {
        "status": "ELIGIBLE_FOR_REVIEW" if not blockers else "WATCH_ONLY",
        "blockers": blockers,
        "ticker": ticker,
        "sector": sector,
        "thesis_status": thesis.get("status"),
        "earnings_days": earnings_days,
        "capital_action_remains_deterministic": True,
        "proposed_amount_usd": 0.0,
    }


def build_snapshot(cfg, conn, provider, *, now: datetime | None = None,
                   require_guardian_fresh: bool = False) -> dict[str, Any]:
    """Build one compact shared picture from existing CORE sources of truth."""
    current = now or datetime.now()
    report = digest.build_digest(cfg, conn, provider, use_cache=True, use_valuation=True)
    plans = {
        str(row.get("sector") or ""): dict(row)
        for row in (report.get("core_pacing") or {}).get("sectors") or []
    }
    sector_rows = [dict(row) for row in report.get("sector_weights") or []]
    quotes = provider.get_quotes([
        str(item.get("ticker") or "").upper()
        for item in (report.get("portfolio") or {}).get("positions") or []
        if item.get("ticker")
    ], use_cache=True)
    holdings: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    allowed_tickers: set[str] = set()
    risk_tickers: set[str] = set()
    diversified_funds = {str(ticker).upper() for ticker in cfg.etf_tickers()}
    for position in (report.get("portfolio") or {}).get("positions") or []:
        if str(position.get("mode") or "") != "core":
            continue
        ticker = str(position.get("ticker") or "").upper()
        if not ticker:
            continue
        allowed_tickers.add(ticker)
        sector = str(position.get("sector") or "")
        is_diversified_fund = ticker in diversified_funds
        role = core_strategy.asset_role(cfg, ticker, sector)
        thesis = core_capital_safety.resolve_thesis_status(
            conn, cfg, ticker, sector=sector, role=role, now=current,
        )
        event_days = _event_days(conn, ticker, current.date())
        recent_reviews = compact_news([
            item for item in agent_storage.recent_news_reviews(conn, ticker, 8)
            if item.get("event_strength") == "high"
        ])
        evidence = _compact_evidence(db.opportunity_evidence(conn, ticker, limit=80))
        evidence_rows.extend(evidence[:_MAX_EVIDENCE_PER_TICKER])
        quote = quotes.get(ticker)
        material_risk = (
            # Fund/ETF holdings are still monitored for drawdown, concentration,
            # market regime and material news by Guardian. They must not become a
            # false company-thesis risk simply because no issuer thesis exists.
            (not is_diversified_fund
             and str(thesis.get("status") or "UNKNOWN").upper()
             in {"DAMAGED", "BROKEN", "UNKNOWN"})
            or bool(recent_reviews)
            or (event_days is not None and event_days <= 5)
        )
        if material_risk:
            risk_tickers.add(ticker)
        holdings.append({
            "ticker": ticker, "sector": sector, "role": role,
            "security_type": "FUND" if is_diversified_fund else "OPERATING_COMPANY",
            "market_value": position.get("market_value"),
            "unrealized_pnl_pct": position.get("unrealized_pnl_pct"),
            "quote": _quote_fields(quote) if quote is not None else {},
            "thesis_status": thesis.get("status"),
            "thesis_reason": thesis.get("reason"),
            "earnings_days": event_days,
            "high_strength_news": recent_reviews,
            "material_review_required": material_risk,
        })

    candidates: list[dict[str, Any]] = []
    for raw in report.get("core_pacing_candidates") or []:
        candidate = dict(raw)
        ticker = str(candidate.get("ticker") or "").upper()
        if not ticker:
            continue
        allowed_tickers.add(ticker)
        sector = str(candidate.get("sector") or "")
        plan = plans.get(sector)
        precheck = _candidate_precheck(cfg, conn, candidate, plan, current.date())
        evidence = _compact_evidence(db.opportunity_evidence(conn, ticker, limit=40))
        evidence_rows.extend(evidence[:_MAX_EVIDENCE_PER_TICKER])
        candidates.append({
            key: candidate.get(key) for key in (
                "ticker", "sector", "asset_kind", "core_policy_role", "score", "target_pct",
                "actual_pct", "delta", "price", "drawdown_pct", "rsi", "weekly_rsi", "ma20",
                "ma50", "ma200", "atr", "volume_ratio", "valuation", "forward_pe",
                "return_20d_pct", "data_freshness", "reason",
            )
        } | {"deterministic_precheck": precheck,
             "pacing": {key: (plan or {}).get(key) for key in (
                 "target_value_path_usd", "current_market_value_usd", "required_topup_usd",
                 "cycle_tranche_usd", "tranche_type", "ahead_of_target_path", "blocked_reason",
             )}})

    unique_evidence = {
        str(row.get("evidence_id")): row for row in evidence_rows if row.get("evidence_id")
    }
    global_policy = global_market_risk.latest_policy(conn, cfg)
    guardian_run = _guardian_run_state(conn, current, required=require_guardian_fresh)
    sector_snapshot = [{
        "sector": row.get("sector"), "target_pct": row.get("target_pct"),
        "actual_pct": row.get("actual_pct"), "delta_pct": row.get("delta"),
        "status": row.get("status"), "market_value": row.get("market_value"),
        "pacing": {key: (plans.get(str(row.get("sector") or "")) or {}).get(key) for key in (
            "required_topup_usd", "cycle_tranche_usd", "tranche_type",
            "ahead_of_target_path", "blocked_reason",
        )},
    } for row in sector_rows]
    payload = {
        "schema_version": "core_portfolio_steward_v1",
        "as_of_date": current.date().isoformat(),
        "manual_confirmation_required": True,
        "automatic_trades": 0,
        "capital_authority": "DETERMINISTIC_CORE_ONLY",
        "portfolio": {
            key: (report.get("portfolio") or {}).get(key) for key in (
                "long_term_book_value", "cash_balance", "total_pnl_core", "total_pnl_pct_core",
            )
        },
        "sectors": sector_snapshot,
        "holdings": holdings,
        "candidates": candidates,
        "do_not_buy": list(report.get("do_not_buy") or []),
        "guardian_alerts": _alert_rows(conn),
        "guardian_run": guardian_run,
        "global_risk": global_policy,
        "ai_cycle_overlay": report.get("ai_cycle_overlay") or {},
        "evidence_registry": list(unique_evidence.values())[:48],
        "allowed_sectors": sorted({str(row.get("sector") or "") for row in sector_snapshot}),
        "allowed_tickers": sorted(allowed_tickers),
        "risk_tickers": sorted(risk_tickers),
    }
    payload["snapshot_fingerprint"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str, ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:20]
    payload["grounding_required"] = True
    return payload


def _candidate_map(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("ticker") or "").upper(): row for row in snapshot.get("candidates") or []}


def _holding_map(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("ticker") or "").upper(): row for row in snapshot.get("holdings") or []}


def _guardian_blocks_add(snapshot: dict[str, Any], ticker: str | None) -> list[str]:
    """Return active deterministic risk controls that override an advisory add."""
    if not ticker:
        return []
    blocked_actions = {"PAUSE_DCA", "THESIS_REVIEW", "REBALANCE_REVIEW"}
    blocked_categories = {"THESIS_RISK", "PORTFOLIO_ALERT", "CORRELATION_RISK"}
    reasons: list[str] = []
    for alert in snapshot.get("guardian_alerts") or []:
        if str(alert.get("ticker") or "").upper() != ticker:
            continue
        if str(alert.get("status") or "OPEN").upper() != "OPEN":
            continue
        action = str(alert.get("action") or "").upper().replace(" ", "_")
        category = str(alert.get("category") or "").upper()
        severity = str(alert.get("severity") or "").upper()
        if action in blocked_actions or (category in blocked_categories and severity == "HIGH"):
            reasons.append(f"open Guardian risk control: {action or category}")
    return list(dict.fromkeys(reasons))


def _validate_actions(snapshot: dict[str, Any], output: dict[str, Any]) -> list[dict[str, Any]]:
    """The LLM can only lose authority here; never gain it."""
    known_evidence = {
        str(row.get("evidence_id")) for row in snapshot.get("evidence_registry") or []
        if row.get("evidence_id")
    }
    allowed_sectors = set(snapshot.get("allowed_sectors") or [])
    candidates = _candidate_map(snapshot)
    holdings = _holding_map(snapshot)
    global_multiplier = _number((snapshot.get("global_risk") or {}).get("policy", {}).get(
        "core_dca_multiplier"), 1.0)
    accepted: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    priority_rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
    for raw in output.get("actions") or []:
        row = dict(raw)
        sector = str(row.get("sector") or "")
        ticker = str(row.get("ticker") or "").upper() or None
        action = str(row.get("action") or "NO_ACTION")
        if sector not in allowed_sectors:
            continue
        if ticker and ticker not in set(snapshot.get("allowed_tickers") or []):
            continue
        blockers = list(row.get("blockers") or [])
        invalid_evidence = [str(value) for value in row.get("evidence_ids") or []
                            if str(value) not in known_evidence]
        if invalid_evidence:
            blockers.append("unsupported evidence references")
            if action in _MATERIAL_ACTIONS:
                action = "CORE_WATCH"
        candidate = candidates.get(ticker or "")
        holding = holdings.get(ticker or "")
        if action == "CORE_ADD_REVIEW":
            status = str((candidate or {}).get("deterministic_precheck", {}).get("status") or "")
            guardian_blockers = _guardian_blocks_add(snapshot, ticker)
            guardian_ready = bool((snapshot.get("guardian_run") or {}).get(
                "capital_adds_allowed", True
            ))
            if (status != "ELIGIBLE_FOR_REVIEW" or global_multiplier <= 0
                    or guardian_blockers or not guardian_ready):
                blockers.extend((candidate or {}).get("deterministic_precheck", {}).get("blockers") or [])
                if global_multiplier <= 0:
                    blockers.append("global risk blocks new CORE capital")
                blockers.extend(guardian_blockers)
                if not guardian_ready:
                    blockers.append("fresh Guardian health pass is required before add review")
                action = "CORE_WATCH"
        elif action == "THESIS_REVIEW":
            if holding is None or not holding.get("material_review_required"):
                blockers.append("no deterministic material review trigger")
                action = "CORE_WATCH"
        elif action == "PAUSE_DCA":
            plan = next((row.get("pacing") or {} for row in snapshot.get("sectors") or []
                         if row.get("sector") == sector), {})
            thesis_status = str((holding or {}).get("thesis_status") or "").upper()
            guardian_pause = bool(_guardian_blocks_add(snapshot, ticker))
            if not (plan.get("ahead_of_target_path")
                    or thesis_status in {"DAMAGED", "BROKEN", "UNKNOWN"}
                    or ticker in set(snapshot.get("risk_tickers") or [])
                    or guardian_pause):
                blockers.append("no deterministic pause trigger")
                action = "CORE_WATCH"
        row["ticker"] = ticker
        row["action"] = action
        row["blockers"] = list(dict.fromkeys(str(value)[:220] for value in blockers))[:5]
        row["validation"] = {
            "status": "PASS" if not invalid_evidence else "DOWNGRADED_UNSUPPORTED_EVIDENCE",
            "automatic_trades": 0,
            "amount_usd": 0.0,
        }
        key = (sector, ticker or "", action)
        previous = next((item for item in accepted if (
            item["sector"], item.get("ticker") or "", item["action"]
        ) == key), None)
        if previous is None:
            accepted.append(row)
        elif priority_rank.get(str(row.get("priority") or "LOW"), 0) > priority_rank.get(
                str(previous.get("priority") or "LOW"), 0):
            accepted[accepted.index(previous)] = row
    return accepted


def _resolve_research(cfg, conn, snapshot: dict[str, Any], requests: list[dict[str, Any]]) -> dict[str, Any]:
    accepted: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    allowed = set(snapshot.get("allowed_tickers") or [])
    for raw in requests[:3]:
        request = dict(raw)
        ticker = str(request.pop("ticker", "")).upper()
        if ticker not in allowed:
            continue
        bundle = {
            "ticker": ticker, "company": ticker,
            "universe": db.global_discovery_security(conn, ticker) or {},
            "valuation_context": {"company_metadata": {}},
            "evidence_registry": db.opportunity_evidence(conn, ticker, limit=80),
            "research_completeness": {"gap_audit": []},
            "deterministic_floor": "RESEARCH_REQUIRED",
        }
        result = web_research_gateway.gateway(cfg, conn).resolve_agent_requests(
            ticker, bundle, mode="CORE_AUTO", requests_=[request], requester=AGENT_NAME,
        )
        new_rows = list(result.get("evidence") or [])
        accepted.append({
            "ticker": ticker, "question": request.get("question"), "status": result.get("status"),
            "evidence_ids": [row.get("evidence_id") for row in new_rows if row.get("evidence_id")],
        })
        evidence.extend(new_rows)
    return {"requests": accepted, "evidence": evidence}


def _open_alert(conn, fingerprint: str):
    return conn.execute(
        """SELECT id,sent_to_telegram FROM portfolio_alerts
           WHERE fingerprint=? AND status='OPEN' ORDER BY id DESC LIMIT 1""",
        (fingerprint,),
    ).fetchone()


def _render_action(action: dict[str, Any]) -> str:
    ticker = action.get("ticker") or "SECTOR"
    blockers = action.get("blockers") or []
    lines = [
        "CORE PORTFOLIO STEWARD",
        f"Action: {str(action.get('action') or '').replace('_', ' ')}",
        f"Sector: {action.get('sector')}",
        f"Ticker: {ticker}",
        f"Reason: {action.get('reason')}",
    ]
    if blockers:
        lines.append("Blockers: " + "; ".join(str(value) for value in blockers))
    lines += ["Capital decision: deterministic CORE review required.",
              "Manual confirmation required. No automatic trade was placed."]
    return "\n".join(lines)


def _persist_material_actions(cfg, conn, actions: list[dict[str, Any]], *, send: bool) -> int:
    sent = 0
    for action in actions:
        if action.get("action") not in _MATERIAL_ACTIONS:
            continue
        state = hashlib.sha256(json.dumps({
            "action": action.get("action"), "sector": action.get("sector"),
            "ticker": action.get("ticker"), "blockers": action.get("blockers"),
            "evidence": sorted(action.get("evidence_ids") or []),
        }, sort_keys=True).encode("utf-8")).hexdigest()[:18]
        fingerprint = f"core_steward:{state}"
        existing = _open_alert(conn, fingerprint)
        if existing is not None:
            # A manual no-send diagnostic may have persisted the review state.
            # Let the first scheduled run deliver that same still-open state;
            # never create a duplicate or resend an already delivered one.
            if send and not bool(existing["sent_to_telegram"]):
                if digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id,
                                           _render_action(action)):
                    db.mark_portfolio_alert_sent(conn, int(existing["id"]))
                    sent += 1
            continue
        alert = {
            "category": "CORE_STEWARD", "ticker": action.get("ticker"),
            "sector": action.get("sector"), "severity": action.get("priority", "MEDIUM"),
            "title": str(action.get("action") or "CORE_WATCH").replace("_", " ").title(),
            "message": _render_action(action), "action": "Manual CORE review",
            "fingerprint": fingerprint,
        }
        alert_id, is_new = db.add_portfolio_alert(conn, alert)
        if is_new and send and cfg.is_telegram_ready():
            if digest.send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, alert["message"]):
                db.mark_portfolio_alert_sent(conn, alert_id)
                sent += 1
    return sent


def run(cfg, conn, provider, *, send: bool = False, now: datetime | None = None,
        client=None, require_guardian_fresh: bool = False) -> dict[str, Any]:
    """Run one bounded, advisory-only portfolio coordination cycle."""
    from services import agents, core_ig_qs
    if core_ig_qs.enabled(cfg) or not agents.active(cfg, AGENT_NAME):
        return {"status": "disabled", "actions": [], "sent": 0, "automatic_trades": 0}
    snapshot = build_snapshot(
        cfg, conn, provider, now=now, require_guardian_fresh=require_guardian_fresh,
    )
    ttl = float(cfg.agent_system_cfg.get("cache_ttl_hours", {}).get(AGENT_NAME, 6) or 0)
    cached = agent_storage.cached_agent_output(
        conn, AGENT_NAME, _PORTFOLIO_TICKER, "core", ttl, snapshot,
    )
    runner = AgentRunner(cfg, conn, job_name="core_portfolio_steward", client=client)
    calls = 0
    cost = 0.0
    if cached is not None:
        agent_storage.save_cached_agent_use(
            conn, run_id=runner.run_id, job_name="core_portfolio_steward",
            agent_name=AGENT_NAME, ticker=_PORTFOLIO_TICKER, mode="core",
            input_data=snapshot, output_data=cached,
        )
        data = cached
        status = "cached"
    else:
        result = runner.run(
            agent_name=AGENT_NAME, task_type="core_portfolio_coordination", prompt_file=PROMPT,
            payload=snapshot, schema_model=CorePortfolioStewardOutput, max_tokens=6000,
            ticker=_PORTFOLIO_TICKER, mode="core",
        )
        calls += 1
        cost += result.cost_usd
        if not result.ok or not result.data:
            return {"status": "fallback_rules", "error": result.error, "actions": [],
                    "sent": 0, "calls": calls, "cost_usd": round(cost, 6),
                    "automatic_trades": 0, "snapshot_fingerprint": snapshot["snapshot_fingerprint"]}
        data = result.data
        status = "ok"

    research = {"requests": [], "evidence": []}
    requests = list(data.get("research_requests") or [])
    if requests and status != "cached":
        research = _resolve_research(cfg, conn, snapshot, requests)
        if research["evidence"]:
            refreshed = dict(snapshot)
            combined = {
                str(row.get("evidence_id")): row
                for row in [*(snapshot.get("evidence_registry") or []), *research["evidence"]]
                if row.get("evidence_id")
            }
            refreshed["evidence_registry"] = list(combined.values())[:64]
            refreshed["research_round"] = {
                "round": 1, "resolved": research["requests"], "no_more_research_rounds": True,
            }
            rerun = runner.run(
                agent_name=AGENT_NAME, task_type="core_portfolio_coordination", prompt_file=PROMPT,
                payload=refreshed, schema_model=CorePortfolioStewardOutput, max_tokens=6000,
                ticker=_PORTFOLIO_TICKER, mode="core",
            )
            calls += 1
            cost += rerun.cost_usd
            if rerun.ok and rerun.data:
                data = rerun.data
                snapshot = refreshed
                status = "ok"

    actions = _validate_actions(snapshot, data)
    sent = _persist_material_actions(cfg, conn, actions, send=send)
    return {
        "status": status, "summary": data.get("summary"),
        "portfolio_posture": data.get("portfolio_posture"), "confidence": data.get("confidence"),
        "actions": actions, "research": {key: value for key, value in research.items() if key != "evidence"},
        "calls": calls, "cost_usd": round(cost, 6), "sent": sent,
        "snapshot_fingerprint": snapshot["snapshot_fingerprint"],
        "manual_confirmation_required": True, "automatic_trades": 0,
        "guardian_run": snapshot.get("guardian_run"),
    }
