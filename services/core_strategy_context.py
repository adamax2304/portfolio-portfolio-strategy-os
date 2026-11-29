"""Current user strategy context, distinct from legacy calculation settings."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime, timezone

from services import db

KEY = "core_current_strategy_context"
OBSERVATION_KEY = "core_current_value_observation"
ACCOUNT_KEY = "core_current_account_reconciliation"
CORE_ROLES = {
    "core_ig_qs_assessment", "core_ig_qs_research_planner", "portfolio_copilot",
    "core_quality_auditor", "core_thesis_monitor", "core_allocation_review",
    "core_portfolio_steward", "daily_portfolio_analyst", "global_market_risk_agent",
    "system_improvement_coordinator",
}
BLOCK_REASON = "CORE_STRATEGY_RECONCILIATION_PENDING"
ACCOUNT_BLOCK_REASON = "CORE_ACCOUNT_RECONCILIATION_PENDING"


def weights_complete(context):
    return bool(context and context.get("status") == "APPROVED_TARGETS_ACCOUNT_PENDING"
                and context.get("unassigned_thematic_weight_pct") == 0)


def block_reason(conn, *, now=None):
    if not weights_complete(current(conn)):
        return BLOCK_REASON
    return "CORE_ACCOUNT_RECONCILED" if account_status(conn, now=now)["ready"] else ACCOUNT_BLOCK_REASON


def _valid(context):
    if not isinstance(context, dict):
        return False
    blocks = context.get("block_weights_pct")
    known = context.get("confirmed_instrument_weights_pct")
    if not isinstance(blocks, dict) or not isinstance(known, dict):
        return False
    weights = [*blocks.values(), *known.values()]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) and 0 <= v <= 100 for v in weights):
        return False
    pending = (context.get("status") == "PENDING_THEMATIC_RECONCILIATION"
               and context.get("allocation_permission") == "RESEARCH_ONLY"
               and sum(known.values()) == 75 and context.get("unassigned_thematic_weight_pct") == 25
               and context.get("thematic_instrument_weights_pct") is None)
    themes = context.get("thematic_instrument_weights_pct")
    complete = (weights_complete(context) and context.get("allocation_permission") == "CONDITIONAL_ADVICE_ONLY"
                and isinstance(themes, dict) and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) and v > 0 for v in themes.values())
                and len(known) == 17 and sum(known.values()) == 100
                and sum(themes.values()) == 25 and all(known.get(t) == w for t, w in themes.items())
                and {t: w for t, w in known.items() if t not in themes} == {
                    "IVV": 18, "VEA": 12, "VTV": 10, "GLDM": 8, "SGOV": 7, "VGIT": 5, "DBMF": 8, "KMLM": 7}
                and context.get("source_provenance") and context.get("legacy_targets_authoritative") is False)
    return ((pending or complete)
            and context.get("legacy_targets_authoritative") is False
            and isinstance(context.get("version"), str)
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) and 0 <= v <= 100 for v in weights)
            and blocks == {"BASE": 60, "THEMATIC": 25, "MANAGED_FUTURES": 15}
            )


def fingerprint(context):
    return hashlib.sha256(json.dumps(context, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def current(conn):
    if not isinstance(conn, sqlite3.Connection):
        return None
    try:
        raw = db.get_setting(conn, KEY)
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return None
        raise
    if raw is None:
        return None
    try:
        context = json.loads(raw)
        if not _valid(context):
            raise ValueError("incomplete or inconsistent current strategy context")
        return context
    except (ValueError, TypeError, KeyError):
        return {"version": "INVALID_CURRENT_STRATEGY_CONTEXT", "status": "INVALID_CONTEXT",
                "allocation_permission": "RESEARCH_ONLY", "legacy_targets_authoritative": False}


def install(conn, context):
    """Keep an immutable context revision before changing the current pointer."""
    if not _valid(context):
        raise ValueError("invalid current strategy context")
    data = json.dumps(context, sort_keys=True, ensure_ascii=True)
    revision = KEY + ":" + fingerprint(context)
    with conn:
        conn.execute("INSERT OR IGNORE INTO settings(key,value,updated_at) VALUES(?,?,datetime('now'))", (revision, data))
        conn.execute("INSERT INTO settings(key,value,updated_at) VALUES(?,?,datetime('now')) "
                     "ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at", (KEY, data))
    return fingerprint(context)


def blocked(conn, *, now=None):
    context = current(conn)
    return context is not None and (not weights_complete(context) or not account_status(conn, now=now)["ready"])


def reconciliation_record(conn):
    try:
        value = json.loads(db.get_setting(conn, ACCOUNT_KEY) or "null")
        if (not isinstance(value, dict) or value.get("version") != "CORE-ACCOUNT-v1"
                or value.get("quantity_basis") != "USER_CONFIRMED_QUANTITIES"
                or value.get("context_sha256") != fingerprint(current(conn))
                or value.get("observation_sha256") != fingerprint(observation(conn))):
            return None
        quantities = value.get("position_quantities")
        if (not isinstance(quantities, dict) or set(quantities) != set(current(conn)["observed_tickers_from_user_photos"])
                or any(isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(q) or q < 0 for q in quantities.values())
                or json.loads(db.get_setting(conn, ACCOUNT_KEY + ":" + value["operation_id"]) or "null") != value):
            return None
        return value
    except (KeyError, ValueError, TypeError, sqlite3.OperationalError):
        return None


def absorbed_purchase(conn, purchase_id):
    record = reconciliation_record(conn)
    captured = set((record or {}).get("captured_purchase_ids") or [])
    for _ in range(64):
        if purchase_id in captured:
            return True
        row = conn.execute("SELECT corrected_from FROM core_budget_purchases WHERE id=?", (purchase_id,)).fetchone()
        if not row or not row[0]:
            return False
        purchase_id = row[0]
    raise ValueError("Purchase correction chain cannot be reconciled")


def account_status(conn, *, now=None):
    """A verified reconciliation receipt, never the mere presence of a context."""
    record = reconciliation_record(conn)
    if not record:
        return {"ready": False, "reason": "CONFIRMED_QUANTITIES_AND_CASH_NOT_RECONCILED"}
    current_time = now or datetime.now(timezone.utc)
    try:
        point = datetime.fromisoformat(record["as_of"])
        if point.tzinfo is None or point > current_time:
            raise ValueError("Invalid reconciliation clock")
        quantities = record["position_quantities"]
        expected = dict(quantities)
        fills = conn.execute("SELECT source_id,recorded_at,result_json FROM core_ig_qs_manual_fills WHERE recorded_at>=?",
                             (record["as_of"],)).fetchall()
        for fill in fills:
            if absorbed_purchase(conn, fill["source_id"]):
                continue
            payload = json.loads(fill["result_json"])
            ticker = payload["ticker"]
            if ticker not in expected or "confirmed_ledger_quantity_delta" not in payload:
                raise ValueError("Unreconciled manual position change")
            expected[ticker] += float(payload["confirmed_ledger_quantity_delta"])
        rows = {r["ticker"]: dict(r) for r in conn.execute("SELECT * FROM core_ig_qs_ledger")}
        if any(t not in rows or not math.isfinite(float(rows[t]["quantity"]))
               or float(rows[t]["quantity"]) < 0 or abs(float(rows[t]["quantity"]) - q) > 1e-8
               for t, q in expected.items()):
            raise ValueError("Position quantities changed outside the confirmed ledger")
        from services import core_budget
        cash = core_budget.cash_snapshot(conn, now=current_time)
        if not cash:
            return {"ready": False, "reason": "USER_CONFIRMED_CASH_STALE_OR_MISSING"}
        return {"ready": True, "reason": "CORE_ACCOUNT_RECONCILED", "receipt_id": record["operation_id"],
                "as_of": record["as_of"], "cash": cash, "positions": {t: rows[t] for t in expected},
                "broker_api_verified": False}
    except (KeyError, TypeError, ValueError, sqlite3.OperationalError):
        return {"ready": False, "reason": "RECONCILIATION_PROOF_INVALID_OR_POSITION_CHANGE_UNEXPLAINED"}


def reconcile_account(conn, payload, *, operation_id, now=None):
    """Explicit full user reconciliation, not a purchase or an estimated import."""
    if not isinstance(payload, dict):
        raise ValueError("A complete user-confirmed account object is required")
    context = current(conn); photo = observation(conn)
    quantities = payload.get("position_quantities") or {}
    amount = payload.get("cash_usd")
    point = datetime.fromisoformat(str(payload.get("as_of") or ""))
    current_time = now or datetime.now(timezone.utc)
    if (not weights_complete(context) or not photo or not isinstance(operation_id, str) or not operation_id
            or not isinstance(payload.get("source"), str) or not payload["source"].strip()
            or payload.get("quantity_basis") != "USER_CONFIRMED_QUANTITIES"
            or payload.get("scope") != "CORE" or payload.get("positions_complete") is not True
            or not isinstance(quantities, dict)
            or set(quantities) != set(context["observed_tickers_from_user_photos"])
            or any(isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(q) or q < 0 for q in quantities.values())
            or isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount < 0
            or point.tzinfo is None or point > current_time or (current_time - point).total_seconds() > 7 * 86400
            or point.date().isoformat() < photo["received_date"]):
        raise ValueError("Complete current user-confirmed quantities/cash required; estimates are not reconciliation")
    from services import core_budget
    core_budget.ensure_schema(conn)
    request = {**payload, "as_of": point.astimezone(timezone.utc).isoformat()}
    def action(c):
        revision = ACCOUNT_KEY + ":" + operation_id
        old = db.get_setting(c, revision)
        if old:
            record = json.loads(old)
            if record["request"] != request:
                raise ValueError("Reconciliation ID reused for different data")
            return record
        active = reconciliation_record(c)
        if active and datetime.fromisoformat(active["as_of"]) > point:
            raise ValueError("Cannot replace a newer reconciliation with an older snapshot")
        if c.execute("SELECT 1 FROM core_ig_qs_manual_fills WHERE recorded_at>? LIMIT 1", (request["as_of"],)).fetchone():
            raise ValueError("Snapshot predates a recorded purchase; provide a later complete snapshot")
        prior = [dict(r) for r in c.execute("SELECT * FROM core_ig_qs_ledger ORDER BY ticker")]
        captured = [r[0] for r in c.execute("SELECT id FROM core_budget_purchases")]
        record = {"version": "CORE-ACCOUNT-v1", "operation_id": operation_id, "as_of": request["as_of"],
                  "quantity_basis": "USER_CONFIRMED_QUANTITIES", "position_quantities": quantities,
                  "context_sha256": fingerprint(context), "observation_sha256": fingerprint(photo),
                  "captured_purchase_ids": captured, "prior_ledger": prior, "request": request}
        cash_id = "CORE-RECONCILIATION-CASH:" + operation_id
        cash_payload = {"cash_cents": core_budget.cents(amount), "source": payload["source"],
                        "positions_complete": True, "scope": "CORE", "basis": "USER_CONFIRMED", "broker_api_verified": False}
        c.execute("INSERT INTO core_budget_events VALUES(?,?,?,?,?,?)", (cash_id, core_budget.month_of(point),
                  "CASH_OBSERVATION", 0, request["as_of"], json.dumps(cash_payload)))
        for ticker, qty in quantities.items():
            c.execute("INSERT INTO core_ig_qs_ledger VALUES(?,?,?,?,?) ON CONFLICT(ticker) DO UPDATE SET "
                      "quantity=excluded.quantity,avg_price=excluded.avg_price,source=excluded.source,reconciled_at=excluded.reconciled_at",
                      (ticker, qty, 0, "USER_RECONCILED_QUANTITY_ONLY:" + operation_id, request["as_of"]))
        data = json.dumps(record, sort_keys=True)
        for key in (revision, ACCOUNT_KEY):
            c.execute("INSERT INTO settings(key,value,updated_at) VALUES(?,?,datetime('now')) ON CONFLICT(key) "
                      "DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at", (key, data))
        return record
    record = core_budget._atomic(conn, action)
    return {"receipt_id": record["operation_id"], **account_status(conn, now=current_time)}


def position_observation(cfg, conn, quotes, *, now=None):
    """Current source-backed values plus separate, non-authoritative estimates."""
    from services import core_ig_qs, core_budget
    context = current(conn); photo = observation(conn)
    status = account_status(conn, now=now)
    current_time = now or datetime.now(timezone.utc)
    current_cfg = core_ig_qs.current_config(cfg, conn)
    values = (photo or {}).get("market_values_usd") or {}
    book = core_budget.position_view(conn) if status["ready"] else {}
    positions = []
    for ticker in (context or {}).get("observed_tickers_from_user_photos") or []:
        raw = quotes.get(ticker)
        quote = raw.as_dict() if hasattr(raw, "as_dict") else dict(raw or {})
        price = quote.get("price"); as_of = quote.get("market_as_of") or quote.get("price_as_of")
        try:
            clock = datetime.fromisoformat(str(as_of).replace("Z", "+00:00"))
            fresh = clock.tzinfo is not None and 0 <= (current_time - clock).total_seconds() <= float(core_ig_qs.settings(cfg)["max_price_age_hours"]) * 3600
        except (ValueError, TypeError):
            fresh = False
        valid = (fresh and isinstance(price, (int, float)) and not isinstance(price, bool)
                 and math.isfinite(price) and price > 0 and quote.get("ok") is not False
                 and bool(quote.get("source"))
                 and (not quote.get("ticker") or quote["ticker"] == ticker)
                 and not any(t in str(quote.get("source") or "").lower() for t in ("mexc", "perpetual", "tokenized")))
        quantity = book.get(ticker, {}).get("quantity") if status["ready"] else None
        observed_value = values.get(ticker)
        value = quantity * price if quantity is not None and valid else observed_value if not status["ready"] else None
        positions.append({"ticker": ticker, "mode": "core", "sector": core_ig_qs.research_definition(current_cfg, ticker).get("sector"),
            "quantity": quantity, "estimated_quantity": observed_value / price if observed_value is not None and valid and quantity is None else None,
            "quantity_status": book.get(ticker, {}).get("quantity_status", "USER_RECONCILED") if quantity is not None else "ESTIMATE_ONLY_NOT_BROKER_QUANTITY",
            "price": price if valid else None, "price_as_of": as_of, "price_source": quote.get("source"),
            "market_value": value, "observed_market_value": observed_value, "avg_price": None, "cost_basis": None,
            "unrealized_pnl": None, "unrealized_pnl_pct": None, "priced": quantity is not None and valid,
            "value_basis": "CURRENT_QUOTE_TIMES_RECONCILED_QUANTITY" if status["ready"] else "USER_SCREENSHOT_VALUE_NOT_CURRENT_MARK",
            "value_as_of": as_of if status["ready"] else (photo or {}).get("screenshot_capture_timestamp") or (photo or {}).get("received_date"),
            "estimate_basis": "SCREENSHOT_VALUE_DIVIDED_BY_REFERENCE_PRICE; TIMESTAMPS_NOT_PROVEN_EQUAL" if quantity is None else None})
    total = sum(p["market_value"] or 0 for p in positions)
    for p in positions:
        p["known_positions_weight_pct"] = 100 * (p["market_value"] or 0) / total if total else None
        p["weight_basis"] = "WITHIN_OBSERVED_POSITIONS_NOT_ACCOUNT_NAV"
    return {"positions": positions, "known_positions_value": total, "reconciliation": status,
            "cash": status.get("cash", {}).get("cash_usd"), "broker_nav": None,
            "estimated_quantities_grant_permission": False, "full_target_universe_reconciled": weights_complete(context)}


def research_universe(conn, tickers):
    """Restrict current research without changing historical strategy anchors."""
    context = current(conn)
    if context is None:
        return list(tickers)
    allowed = set(context.get("observed_tickers_from_user_photos") or [])
    return [ticker for ticker in tickers if ticker in allowed]


def _valid_observation(observation):
    if not isinstance(observation, dict):
        return False
    values = observation.get("market_values_usd")
    if not isinstance(values, dict):
        return False
    return not (observation.get("basis") != "USER_PROVIDED_CURRENT_PORTFOLIO_SCREENSHOTS"
            or observation.get("not_a_holdings_or_transaction_import") is not True
            or not values or len(values) > 64
            or any(not isinstance(t, str) or not re.fullmatch(r"[A-Z0-9.-]{1,10}", t) for t in values)
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or v < 0 for v in values.values())
            or sum(values.values()) <= 0
            or any(observation.get(k) is not False for k in (
                "broker_cash_verified", "broker_quantities_verified", "total_account_nav_verified")))


def install_observation(conn, observation):
    if not _valid_observation(observation):
        raise ValueError("invalid value-only user observation")
    data = json.dumps(observation, sort_keys=True, ensure_ascii=True)
    revision = OBSERVATION_KEY + ":" + fingerprint(observation)
    with conn:
        conn.execute("INSERT OR IGNORE INTO settings(key,value,updated_at) VALUES(?,?,datetime('now'))", (revision, data))
        conn.execute("INSERT INTO settings(key,value,updated_at) VALUES(?,?,datetime('now')) "
                     "ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at", (OBSERVATION_KEY, data))
    return fingerprint(observation)


def observation(conn):
    if not isinstance(conn, sqlite3.Connection):
        return None
    raw = db.get_setting(conn, OBSERVATION_KEY)
    if not raw:
        return None
    try:
        value = json.loads(raw)
        if not _valid_observation(value):
            return None
        return value
    except (TypeError, ValueError, KeyError):
        return None


def agent_payload(conn, payload, *, agent_name, mode=None, ticker=None):
    if mode and str(mode).lower() not in {"core", "core_ig_qs"}:
        return payload
    if agent_name not in CORE_ROLES and str(mode or "").lower() not in {"core", "core_ig_qs"}:
        return payload
    context = current(conn)
    if context is None:
        return payload
    # Keep authority context ahead of large evidence packs so bounded repair
    # prompts retain it even when lower-priority fields are compacted.
    out = {"current_core_strategy_context": context,
           "core_strategy_context_sha256": fingerprint(context),
           **{k: v for k, v in payload.items()
              if k not in {"current_core_strategy_context", "core_strategy_context_sha256"}}}
    # Historical cases retain their original assumptions; current strategy is
    # separate metadata, never a replacement for their point-in-time record.
    if payload.get("historical_replay") or payload.get("point_in_time") or "quality_auditor" in agent_name:
        out["current_core_context_is_not_historical_evidence"] = True
        return out
    out["core_accumulation_contract"] = {
        "method": "NEW_CONTRIBUTIONS_ONLY_NO_AUTOMATIC_SALES",
        "purpose": "Gradually restore desired portfolio weights using confirmed new contributions",
        "underweight_alone_authorizes_purchase": False,
        "prefer_eligible_underweights": True,
        "valuation_thesis_and_hard_risk_gates_remain_authoritative": True,
        "no_chase": "Defer corroborated extreme extension, not every 52-week high",
        "no_chase_boolean": "MA20_EXTENSION AND (ATR_EXTENSION OR RSI_OVERHEAT), not all three required",
        "budget_is_not_broker_cash": True,
        "agents_do_not_size_or_execute_orders": True,
        "daily_price_checks_do_not_require_repeating_deep_research": True,
    }
    photo = observation(conn)
    if photo:
        out["current_user_value_observation"] = photo
        out["portfolio_reconciliation_pending"] = blocked(conn)
        if "portfolio" in out:
            confirmed = account_status(conn)
            out["portfolio"] = ([{"ticker": t, "quantity": r["quantity"], "basis": "USER_RECONCILED_QUANTITIES"}
                                  for t, r in confirmed["positions"].items()] if confirmed["ready"] else
                                 [{"ticker": t, "market_value_usd": v, "quantity": None,
                                  "basis": "USER_SCREENSHOT_VALUE_ONLY"}
                                 for t, v in photo["market_values_usd"].items()])
    known = context.get("confirmed_instrument_weights_pct") or {}
    complete = weights_complete(context)
    if "approved_strategy" in out:
        out["approved_strategy"] = {"context_version": context["version"],
            "target_pct": known.get(str(ticker or "").upper()), "full_allocation_reconciled": complete,
            "automatic_trades": False, "legacy_targets_authoritative": False}
    if "target_allocations" in out:
        out["target_allocations"] = dict(known)
        out["target_allocations_are_partial"] = not complete
    if "active_core_strategy" in out:
        out["active_core_strategy"] = context["version"]
    if isinstance(out.get("portfolio_context"), dict):
        portfolio = dict(out["portfolio_context"])
        if photo:
            state = account_status(conn)
            symbol = str(ticker or payload.get("ticker") or "").upper()
            position = state.get("positions", {}).get(symbol) if state["ready"] else None
            portfolio["reported_position"] = {"broker_ticker": symbol,
                "shares": position["quantity"] if position else None, "average_cost_usd": None,
                "screenshot_market_value_usd": photo["market_values_usd"].get(symbol),
                "quantity_reconciled": state["ready"], "basis": "USER_RECONCILED" if state["ready"] else "CURRENT_USER_VALUE_OBSERVATION"}
            portfolio["known_observed_holdings_usd"] = sum(photo["market_values_usd"].values())
            portfolio["approved_position_snapshot_complete"] = state["ready"]
            portfolio["full_portfolio_weights_available"] = False
            portfolio["cash_balance_known"] = state["ready"]
        for field in ("strategic_target_pct", "current_desired_pct", "desired_weight_pct"):
            if field in portfolio:
                portfolio[field] = known.get(str(ticker or "").upper()) if field == "strategic_target_pct" else None
        portfolio["allocation_status"] = block_reason(conn)
        out["portfolio_context"] = portfolio
    if "latest_core_decisions" in out:
        out["latest_core_decisions"] = [{**r, "historical_strategy_not_current_authority": True}
                                        for r in out["latest_core_decisions"]]
    return out


def constrain_result(conn, result, *, now=None):
    context = current(conn)
    if context is None:
        return result
    account_ready = not blocked(conn, now=now)
    known = context.get("confirmed_instrument_weights_pct") or {}
    calculation_current = (result.get("calculation_context_sha256") == fingerprint(context)
                           and result.get("policy_version") == "CORE-INTELLIGENCE-v1.0"
                           and {r.get("ticker") for r in result.get("decisions") or []} == set(known)
                           and all(r.get("strategic_target_pct") == known.get(r.get("ticker")) for r in result.get("decisions") or []))
    if account_ready and calculation_current:
        return {**result, "current_core_strategy_context": context,
                "core_strategy_context_sha256": fingerprint(context), "allocation_status": "CORE_ACCOUNT_RECONCILED",
                "decisions": [{**r, "core_strategy_context_sha256": fingerprint(context)} for r in result["decisions"]]}
    complete = weights_complete(context)
    reason = "CORE_CALCULATION_CONTEXT_MISMATCH" if account_ready else block_reason(conn)
    message = ("Approved 17-target weights are reconciled; current screenshot values do not reconcile shares/cash. Conditional contribution advice only."
               if complete else "New CORE structure is 60/25/15; exact thematic targets are pending. Legacy targets cannot authorize purchases.")
    if account_ready:
        message = "Account reconciled, but this calculation did not use the current complete approved CORE engine/context. No purchase authority."
    out = {**result, "state": "ACTIVE_RESEARCH", "current_core_strategy_context": context,
           "core_strategy_context_sha256": fingerprint(context), "allocation_status": reason,
           "dynamic_allocation": {}, "unallocated_usd": result.get("available_usd", 0),
           "nav_usd": None, "nav_basis": "LATEST_USER_PORTFOLIO_UNRECONCILED"}
    out["decisions"] = []
    for original in result.get("decisions") or []:
        if complete and original.get("ticker") not in known:
            continue
        row = {**original, "action": "WATCH", "proposed_tranche_usd": 0.0,
               "strategic_target_pct": known.get(original.get("ticker")), "current_desired_pct": None,
               "current_actual_pct": None, "post_trade_pct": None,
               "shadow_candidate": None, "opportunistic_over_target": False,
               "sector_decision": {}, "allocation_hold_code": reason,
               "core_strategy_context_sha256": out["core_strategy_context_sha256"],
               "why_now": message}
        row["blocking_data_gaps"] = list(dict.fromkeys([*(row.get("blocking_data_gaps") or []), reason]))
        row["decision_explanation"] = {"categories": [reason], "reason": row["why_now"]}
        out["decisions"].append(row)
    return out


def render_notice(context):
    if weights_complete(context):
        return ("CORE | " + context["version"] + "\nApproved targets: 17 instruments, 100%; BASE 60% / THEMATIC 25% / MANAGED FUTURES 15%.\n"
                "All target weights recovered from the dated project history. GLD is a gold proxy; XAR is legacy monitoring, not a new target.\n"
                "Research and conditional contribution comparisons are available. Screenshot values do not verify shares, cash or broker NAV.\n"
                "No order, holding change or automatic sale. Manual execution only.")
    return ("CORE | " + str(context.get("version", "CURRENT CONTEXT")) + "\n"
            "Current structure: BASE 60% / THEMATIC 25% / MANAGED FUTURES 15%.\n"
            "Exact thematic instrument weights are not reconciled. Old 22-target "
            "settings are not current purchase authority. Research continues; "
            "new allocation recommendations are paused pending reconciliation.\n"
            "Latest screenshot values do not verify quantities, account cash or NAV. "
            "No holdings changed. Manual orders only.")


PROMPT_NOTICE = (
    "CURRENT CORE STRATEGY NOTICE: current_core_strategy_context supersedes legacy "
    "22-asset target assumptions for current recommendations. The approved blocks "
    "are 60% base, 25% thematic and 15% managed futures. Use the context's explicit "
    "full_allocation_reconciled status; account quantities/cash remain separate. Do not invent them or recommend "
    "purchases using old targets. Research may continue. Preserve original "
    "assumptions when auditing historical decisions; current context is not "
    "point-in-time financial evidence. All real orders remain manual."
)
