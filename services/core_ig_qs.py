"""Isolated, fail-closed IG-QS v1.4 CORE accumulation research.

The legacy holdings table remains an audit record. Only explicit reconciliation
can populate this strategy's ledger, and this module never places an order.
"""
from __future__ import annotations

import hashlib
import json
import copy
import math
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from services import db

STRATEGY_ID = "IG_QS_V1_4"
THESIS_STATES = {
    "THESIS_STRENGTHENING", "THESIS_INTACT", "THESIS_WATCH",
    "THESIS_WEAKENING", "THESIS_BROKEN",
}
ADD_ACTIONS = {"SMALL ADD", "ADD", "STRONG ADD", "ACCUMULATE"}
ETF_LOOKTHROUGH = {"RSST", "VEA", "IVV", "VTV", "CIBR", "XLV", "XAR", "GLDM", "SGOV", "DBMF"}
RESEARCH_ONLY_EXTENSIONS = {
    "VGIT": {"role": "Intermediate US Treasury duration and diversification", "sector": "treasury_duration", "fund": True},
    "KMLM": {"role": "Non-equity managed futures across commodities, currencies and government bonds", "sector": "managed_futures", "fund": True},
    "GLD": {"role": "Existing separately identified physical gold trust exposure", "sector": "gold", "fund": True},
    "HUBB": {"role": "Electrical grid components and utility infrastructure", "sector": "power_grid", "fund": False},
}
ETF_LOOKTHROUGH.update(t for t, asset in RESEARCH_ONLY_EXTENSIONS.items() if asset["fund"])
WRAPPERS = {"RSST", "DBMF"}
EXPOSURE_PROXIES = {"GLD": "GLDM"}
BASE_DCA_ETFS = {"VEA", "IVV", "VTV"}
BASE_DCA_ADVISORY_GAPS = {
    "assessment_not_ready",
    "fund_specific_valuation_and_forward_return",
    "grounded_forward_return",
    "stale_forward_return",
}
COMPANY_DCA_ADVISORY_GAPS = {
    "assessment_not_ready",
    "grounded_forward_return",
}


def _company_dca_advisory_only(gaps: list[str]) -> bool:
    for gap in gaps:
        if gap in COMPANY_DCA_ADVISORY_GAPS:
            continue
        text = gap.casefold()
        if any(token in text for token in (
                "five-year", "5-year", "forward return", "terminal multiple",
                "scenario model", "scenario return")):
            continue
        return False
    return True


def _bounded_company_timing_rationale(assessment: dict[str, Any],
                                      quote: dict[str, Any]) -> str | None:
    """Policy inference for a rare deep-pullback case; not an agent claim."""
    if assessment.get("why_not_wait"):
        return str(assessment["why_not_wait"])
    if not (
        assessment.get("thesis_status") == "THESIS_STRENGTHENING"
        and assessment.get("valuation_state") == "ATTRACTIVE"
        and assessment.get("revisions") == "IMPROVING"
        and assessment.get("fundamental_change_verified") is True
        and float(assessment.get("confidence") or 0) >= 80
        and assessment.get("key_risk") and assessment.get("invalidation")
        and assessment.get("validated_evidence_ids")
        and isinstance(quote.get("drawdown_pct"), (int, float))
        and float(quote["drawdown_pct"]) <= -20
        and _company_dca_advisory_only(list(assessment.get("data_gaps") or []))
    ):
        return None
    return (
        "Verified business improvement and a deep price pullback make a small "
        "manual add worth reviewing now; the long-range return case remains open."
    )

# Conservative economic-factor approximations for the approved sleeves. These
# are allocation guardrails, not return forecasts. Fund-specific holdings still
# have to be reviewed by the research layer before capital can be suggested.
FACTOR_EXPOSURES = {
    "RSST": {"managed_futures": 1.0},
    "VEA": {"taiwan": 0.15},
    "IVV": {}, "VTV": {},
    "GEV": {"physical_ai_power": 1.0},
    "ETN": {"physical_ai_power": 1.0},
    "PWR": {"physical_ai_power": 1.0},
    "AVGO": {"ai_compute_semiconductors": 1.0},
    "TSM": {"ai_compute_semiconductors": 1.0, "taiwan": 1.0},
    "ANET": {"ai_compute_semiconductors": 0.7},
    "MU": {"ai_compute_semiconductors": 1.0},
    "BWXT": {"physical_ai_power": 0.4, "defense": 0.6},
    "WMB": {"physical_ai_power": 0.4},
    "KKR": {},
    "ISRG": {"healthcare": 1.0},
    "EQIX": {"physical_ai_power": 0.5},
    "XLV": {"healthcare": 1.0},
    "CIBR": {},
    "XAR": {"defense": 1.0},
    "GLDM": {},
    "SGOV": {},
    "DBMF": {"managed_futures": 1.0},
    "KMLM": {"managed_futures": 1.0}, "VGIT": {}, "GLD": {},
    "HUBB": {"physical_ai_power": 1.0},
}


def research_definition(cfg, ticker):
    """Asset research metadata is not an addition to approved allocation targets."""
    targets = validate(cfg)
    if ticker in targets:
        return targets[ticker]
    legacy = settings(cfg).get("legacy_targets") or {}
    if ticker in legacy:
        return {**legacy[ticker], "target": None, "band": None, "research_only": True}
    if ticker not in RESEARCH_ONLY_EXTENSIONS:
        raise ValueError("unregistered CORE research instrument")
    return {**RESEARCH_ONLY_EXTENSIONS[ticker], "target": None, "band": None, "research_only": True}


def research_tickers(cfg, conn):
    from services import core_strategy_context
    if core_strategy_context.current(conn) is None:
        return list(validate(cfg))
    return core_strategy_context.research_universe(conn, dict.fromkeys([*validate(cfg), *(settings(cfg).get("legacy_targets") or {}), *RESEARCH_ONLY_EXTENSIONS]))


def current_config(cfg, conn):
    """Consume recovered targets in CORE only; never edit YAML or account state."""
    from services import core_strategy_context as context
    current = context.current(conn)
    if not context.weights_complete(current):
        return cfg
    if settings(cfg).get("current_strategy_context") == current:
        updated = copy.copy(cfg); updated.strategy = copy.deepcopy(cfg.strategy)
        updated.strategy["core_ig_qs"]["position_snapshot_complete"] = context.account_status(conn)["ready"]
        return updated
    updated = copy.copy(cfg); updated.strategy = copy.deepcopy(cfg.strategy)
    original = dict(validate(cfg))
    definitions = {t: research_definition(cfg, t) for t in current["confirmed_instrument_weights_pct"]}
    policy = updated.strategy["core_ig_qs"]
    policy["legacy_targets"] = original
    policy["targets"] = {t: {**definitions[t], "target": w, "band": [0, w], "research_only": False}
                         for t, w in current["confirmed_instrument_weights_pct"].items()}
    policy["current_strategy_context"] = current
    policy["position_snapshot_complete"] = context.account_status(conn)["ready"]
    return updated


def settings(cfg) -> dict[str, Any]:
    return dict(getattr(cfg, "strategy", {}).get("core_ig_qs") or {})


def enabled(cfg) -> bool:
    return settings(cfg).get("strategy_id") == STRATEGY_ID


def validate(cfg) -> dict[str, dict[str, Any]]:
    policy = settings(cfg)
    if not enabled(cfg) or policy.get("state") not in {"SHADOW", "ACTIVE_RESEARCH", "ACTIVE_PILOT"}:
        raise ValueError("IG-QS configuration or state is invalid")
    targets = policy.get("targets") or {}
    context = policy.get("current_strategy_context")
    if context:
        from services import core_strategy_context
        if (not core_strategy_context._valid(context) or not core_strategy_context.weights_complete(context)
                or {t: v["target"] for t, v in targets.items()} != context["confirmed_instrument_weights_pct"]):
            raise ValueError("CORE targets do not match the verified current context")
    if len(targets) != (17 if context else 22) or abs(sum(float(v["target"]) for v in targets.values()) - 100) > 1e-9:
        raise ValueError("IG-QS requires exactly 22 targets summing to 100%")
    for ticker, item in targets.items():
        lo, hi = item["band"]
        if not (0 <= float(lo) <= float(item["target"]) <= float(hi) <= 100):
            raise ValueError(f"invalid operating band for {ticker}")
    weights = policy.get("ranking_weights") or {}
    if sum(float(v) for v in weights.values()) != 100:
        raise ValueError("opportunity ranking weights must sum to 100")
    if (float(policy.get("monthly_contribution_usd") or 0) < 0
            or policy.get("monthly_reserve_fallback") != "CASH"):
        raise ValueError("invalid IG-QS monthly contribution policy")
    if abs(float(policy["monthly_contribution_usd"])
           - float(cfg.budgeting_cfg.get("monthly_core_budget_usd") or 0)) > 1e-9:
        raise ValueError("IG-QS and shared CORE monthly budgets must match")
    if (float(policy.get("minimum_manual_review_usd", 0)) <= 0
            or int(policy.get("forward_contribution_months", 0)) < 0
            or float(policy.get("opportunistic_target_multiple", 0)) < 1):
        raise ValueError("invalid IG-QS opportunity sizing policy")
    return targets


def ensure_schema(conn) -> None:
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name='core_ig_qs_legacy_alert_archive'"
    ).fetchone():
        return
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS core_ig_qs_ledger (
          ticker TEXT PRIMARY KEY, quantity REAL NOT NULL, avg_price REAL NOT NULL,
          source TEXT NOT NULL, reconciled_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS core_ig_qs_journal (
          id INTEGER PRIMARY KEY AUTOINCREMENT, strategy_id TEXT NOT NULL,
          created_at TEXT NOT NULL, ticker TEXT NOT NULL, action TEXT NOT NULL,
          fingerprint TEXT NOT NULL UNIQUE, decision_json TEXT NOT NULL,
          qa_status TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS core_ig_qs_migration (
          strategy_id TEXT PRIMARY KEY, migrated_at TEXT NOT NULL,
          legacy_queue_cancelled INTEGER NOT NULL,
          legacy_recommendations_expired INTEGER NOT NULL,
          legacy_signals_expired INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS core_ig_qs_observed_values (
          ticker TEXT PRIMARY KEY, market_value_usd REAL NOT NULL,
          observed_at TEXT NOT NULL, source TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS core_ig_qs_assessments (
          ticker TEXT PRIMARY KEY, assessed_at TEXT NOT NULL,
          status TEXT NOT NULL, assessment_json TEXT NOT NULL,
          agent_run_id INTEGER
        );
        CREATE TABLE IF NOT EXISTS core_ig_qs_purchase_reconciliations (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          strategy_id TEXT NOT NULL,
          month TEXT NOT NULL,
          reconciled_at TEXT NOT NULL,
          ticker TEXT NOT NULL,
          quantity_delta REAL NOT NULL,
          estimated_cost_usd REAL NOT NULL,
          source TEXT NOT NULL,
          fingerprint TEXT NOT NULL UNIQUE
        );
        CREATE INDEX IF NOT EXISTS idx_core_ig_qs_purchases_month
          ON core_ig_qs_purchase_reconciliations(strategy_id,month);
        CREATE TABLE IF NOT EXISTS core_ig_qs_manual_fills (
          source_id TEXT PRIMARY KEY, ticker TEXT NOT NULL,
          recorded_at TEXT NOT NULL, result_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS core_ig_qs_legacy_alert_archive (
          source_table TEXT NOT NULL, source_id INTEGER NOT NULL,
          archived_at TEXT NOT NULL, reason TEXT NOT NULL,
          original_record_json TEXT NOT NULL,
          PRIMARY KEY(source_table, source_id)
        );
    """)
    conn.commit()


def save_assessment(conn, ticker: str, assessment: dict[str, Any], *,
                    agent_run_id: int | None = None,
                    assessed_at: str | None = None) -> None:
    ensure_schema(conn)
    symbol = ticker.upper()
    payload = json.dumps(assessment, sort_keys=True, ensure_ascii=True, default=str)
    point = assessed_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    from services import core_intelligence
    previous = conn.execute(
        "SELECT * FROM core_ig_qs_assessments WHERE ticker=?", (symbol,)
    ).fetchone()
    if previous:
        core_intelligence.archive_assessment(
            conn, symbol, json.loads(previous["assessment_json"]),
            assessed_at=previous["assessed_at"], agent_run_id=previous["agent_run_id"],
        )
    core_intelligence.archive_assessment(
        conn, symbol, assessment, assessed_at=point, agent_run_id=agent_run_id,
    )
    with conn:
        conn.execute(
            "INSERT INTO core_ig_qs_assessments VALUES (?,?,?,?,?) "
            "ON CONFLICT(ticker) DO UPDATE SET assessed_at=excluded.assessed_at, "
            "status=excluded.status, assessment_json=excluded.assessment_json, "
            "agent_run_id=excluded.agent_run_id",
            (symbol, point, str(assessment.get("capital_readiness") or "WATCH"),
             payload, agent_run_id),
        )


def latest_assessments(conn, *, max_age_days: float,
                       now: datetime | None = None) -> dict[str, dict[str, Any]]:
    ensure_schema(conn)
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    output: dict[str, dict[str, Any]] = {}
    for row in conn.execute("SELECT * FROM core_ig_qs_assessments"):
        age = _age_hours(row["assessed_at"], current)
        if age is None or age < 0 or age > 24 * max_age_days:
            continue
        try:
            item = json.loads(row["assessment_json"])
        except (TypeError, json.JSONDecodeError):
            continue
        item["assessment_as_of"] = row["assessed_at"]
        output[str(row["ticker"]).upper()] = item
    return output


def deprecate_legacy(cfg, conn) -> dict[str, Any]:
    """Close old advisory intents, never holdings or executed transactions."""
    validate(cfg)
    ensure_schema(conn)
    archived = archive_legacy_core_alerts(cfg, conn)
    existing = conn.execute(
        "SELECT * FROM core_ig_qs_migration WHERE strategy_id=?", (STRATEGY_ID,)
    ).fetchone()
    if existing:
        return {**dict(existing), **archived}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with conn:
        queue = conn.execute(
            "UPDATE core_accumulation_queue SET status='CANCELLED', "
            "decision='DEPRECATED_FOR_NEW_BUYS', updated_at=? "
            "WHERE status IN ('READY','WAITING')", (now,)
        ).rowcount
        recs = conn.execute(
            "UPDATE core_recommendations SET status='EXPIRED' "
            "WHERE status='RECOMMENDED'"
        ).rowcount
        signals = conn.execute(
            "UPDATE trade_signals SET status='expired', status_updated_at=? "
            "WHERE mode='core' AND status='pending'", (now,)
        ).rowcount
        alerts = conn.execute(
            "UPDATE portfolio_alerts SET status='RESOLVED' WHERE status='OPEN' "
            "AND category IN ('ADD_FROM_QUEUE','ADD_REVIEW','QUEUE_READY',"
            "'QUEUE_PENDING_REVIEW','REBALANCE_REVIEW','PAUSE_DCA','CORE_STEWARD')"
        ).rowcount
        conn.execute(
            "INSERT INTO core_ig_qs_migration VALUES (?,?,?,?,?)",
            (STRATEGY_ID, now, queue, recs, signals),
        )
    return {"strategy_id": STRATEGY_ID, "migrated_at": now,
            "legacy_queue_cancelled": queue,
            "legacy_recommendations_expired": recs,
            "legacy_signals_expired": signals,
            "legacy_allocation_alerts_resolved": alerts, **archived}


def archive_legacy_core_alerts(cfg, conn) -> dict[str, int]:
    """Retire old CORE alerts from active views while preserving each record."""
    if not enabled(cfg):
        return {"legacy_alerts_archived": 0, "legacy_portfolio_alerts_archived": 0}
    validate(cfg)
    ensure_schema(conn)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    reason = "retired legacy CORE alert after IG-QS became the sole active CORE policy"
    archived_alerts = archived_portfolio_alerts = 0

    with conn:
        rows = conn.execute(
            "SELECT * FROM alerts WHERE lower(coalesce(mode,''))='core' "
            "AND outcome='pending'"
        ).fetchall()
        for row in rows:
            payload = dict(row)
            saved = conn.execute(
                "INSERT OR IGNORE INTO core_ig_qs_legacy_alert_archive "
                "(source_table,source_id,archived_at,reason,original_record_json) "
                "VALUES ('alerts',?,?,?,?)",
                (int(row["id"]), now, reason,
                 json.dumps(payload, sort_keys=True, default=str)),
            ).rowcount
            if saved:
                conn.execute(
                    "UPDATE alerts SET outcome='ignored',outcome_updated_at=? "
                    "WHERE id=? AND outcome='pending'", (now, int(row["id"])),
                )
                archived_alerts += 1

        portfolio_rows = conn.execute(
            "SELECT * FROM portfolio_alerts WHERE status='OPEN' AND category IN "
            "('ADD_FROM_QUEUE','ADD_REVIEW','QUEUE_READY',"
            "'QUEUE_PENDING_REVIEW','REBALANCE_REVIEW','PAUSE_DCA','CORE_STEWARD',"
            "'THESIS_REVIEW','PORTFOLIO_ALERT')"
        ).fetchall()
        for row in portfolio_rows:
            payload = dict(row)
            saved = conn.execute(
                "INSERT OR IGNORE INTO core_ig_qs_legacy_alert_archive "
                "(source_table,source_id,archived_at,reason,original_record_json) "
                "VALUES ('portfolio_alerts',?,?,?,?)",
                (int(row["id"]), now, reason,
                 json.dumps(payload, sort_keys=True, default=str)),
            ).rowcount
            if saved:
                conn.execute(
                    "UPDATE portfolio_alerts SET status='RESOLVED' "
                    "WHERE id=? AND status='OPEN'", (int(row["id"]),),
                )
                archived_portfolio_alerts += 1
    return {
        "legacy_alerts_archived": archived_alerts,
        "legacy_portfolio_alerts_archived": archived_portfolio_alerts,
    }


def mark_position_snapshot_baseline(conn, *, observed_at: str | None = None) -> None:
    """Mark the approved position snapshot after its initial quantities are loaded."""
    ensure_schema(conn)
    point = observed_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    with conn:
        db.set_setting(conn, "core_ig_qs_position_baseline_at", point)


def monthly_budget_status(cfg, conn, *, now: datetime | None = None) -> dict[str, Any]:
    """Return the approved contribution less screenshot-reconciled purchases."""
    ensure_schema(conn)
    from services import core_budget
    if core_budget.configured(conn):
        return core_budget.status(conn, now=now)
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    month = current.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m")
    approved = round(float(settings(cfg).get("monthly_contribution_usd", 0) or 0), 2)
    row = conn.execute(
        "SELECT COALESCE(SUM(estimated_cost_usd),0) FROM "
        "core_ig_qs_purchase_reconciliations WHERE strategy_id=? AND month=?",
        (STRATEGY_ID, month),
    ).fetchone()
    spent = round(max(float(row[0] or 0), 0), 2)
    return {
        "month": month,
        "approved_usd": approved,
        "reconciled_spent_usd": spent,
        "remaining_usd": round(max(approved - spent, 0), 2),
        "overspent_usd": round(max(spent - approved, 0), 2),
        "basis": "SCREENSHOT_RECONCILED_PURCHASE_COST",
    }


def reconcile_position(cfg, conn, ticker: str, quantity: float, avg_price: float,
                       source: str, *, reconciled_at: str | None = None,
                       record_purchase: bool | None = None) -> dict[str, Any]:
    """Reconcile a manual screenshot and record only an explicit position increase."""
    targets = validate(cfg)
    ticker = ticker.upper()
    if (ticker not in targets and ticker not in EXPOSURE_PROXIES
            or quantity < 0 or avg_price < 0 or not source.strip()):
        raise ValueError("invalid explicit IG-QS position reconciliation")
    ensure_schema(conn)
    stamp = reconciled_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        point = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("reconciled_at must be a dated timestamp") from exc
    if point.tzinfo is None:
        raise ValueError("reconciled_at must include timezone")
    month = point.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m")
    previous = conn.execute(
        "SELECT quantity,avg_price FROM core_ig_qs_ledger WHERE ticker=?", (ticker,)
    ).fetchone()
    baseline_exists = bool(db.get_setting(conn, "core_ig_qs_position_baseline_at"))
    should_record = baseline_exists if record_purchase is None else bool(record_purchase)
    old_quantity = float(previous["quantity"]) if previous else 0.0
    old_cost = old_quantity * float(previous["avg_price"]) if previous else 0.0
    new_cost = float(quantity) * float(avg_price)
    quantity_delta = max(float(quantity) - old_quantity, 0.0)
    estimated_cost = round(max(new_cost - old_cost, 0.0), 2)
    purchase_recorded = False
    with conn:
        conn.execute(
            "INSERT INTO core_ig_qs_ledger VALUES (?,?,?,?,?) "
            "ON CONFLICT(ticker) DO UPDATE SET quantity=excluded.quantity, "
            "avg_price=excluded.avg_price, source=excluded.source, "
            "reconciled_at=excluded.reconciled_at",
            (ticker, quantity, avg_price, source, stamp),
        )
        if should_record and quantity_delta > 1e-10 and estimated_cost > 0:
            identity = json.dumps({
                "ticker": ticker,
                "old_quantity": round(old_quantity, 12),
                "new_quantity": round(float(quantity), 12),
                "old_cost": round(old_cost, 6),
                "new_cost": round(new_cost, 6),
                "month": month,
            }, sort_keys=True)
            fingerprint = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            cursor = conn.execute(
                "INSERT OR IGNORE INTO core_ig_qs_purchase_reconciliations "
                "(strategy_id,month,reconciled_at,ticker,quantity_delta,"
                "estimated_cost_usd,source,fingerprint) VALUES (?,?,?,?,?,?,?,?)",
                (STRATEGY_ID, month, stamp, ticker, quantity_delta,
                 estimated_cost, source, fingerprint),
            )
            purchase_recorded = cursor.rowcount > 0
    return {
        "ticker": ticker,
        "quantity": float(quantity),
        "average_cost_usd": float(avg_price),
        "quantity_delta": round(quantity_delta, 12),
        "estimated_purchase_cost_usd": estimated_cost if purchase_recorded else 0.0,
        "purchase_recorded": purchase_recorded,
        "monthly_budget": monthly_budget_status(cfg, conn, now=point),
    }


def record_manual_fill(cfg, conn, ticker: str, price: float, amount: float,
                       source_id: str) -> dict[str, Any]:
    """Record a user-reported executed CORE buy, never an inferred broker fill."""
    from services import core_budget
    if core_budget.configured(conn):
        raise ValueError("Use the CORE budget confirmation workflow with the actual execution date")
    targets = validate(cfg)
    symbol = ticker.upper()
    if (symbol not in targets and symbol not in EXPOSURE_PROXIES
            or not source_id.strip()
            or not all(math.isfinite(value) and value > 0 for value in (price, amount))):
        raise ValueError("invalid explicit CORE fill")
    if round(amount, 2) != amount:
        raise ValueError("amount must be in dollars and cents")
    ensure_schema(conn)
    existing = conn.execute(
        "SELECT result_json FROM core_ig_qs_manual_fills WHERE source_id=?",
        (source_id,),
    ).fetchone()
    if existing:
        return {**json.loads(existing[0]), "duplicate": True,
                "monthly_budget": monthly_budget_status(cfg, conn)}
    old = conn.execute(
        "SELECT quantity,avg_price FROM core_ig_qs_ledger WHERE ticker=?", (symbol,)
    ).fetchone()
    old_quantity = float(old["quantity"]) if old else 0.0
    old_cost = old_quantity * float(old["avg_price"]) if old else 0.0
    quantity = old_quantity + amount / price
    avg_price = (old_cost + amount) / quantity
    result = reconcile_position(
        cfg, conn, symbol, quantity, avg_price, source_id, record_purchase=True,
    )
    if not result["purchase_recorded"]:
        raise RuntimeError("CORE fill was not added to the monthly budget ledger")
    with conn:
        conn.execute(
            "INSERT INTO core_ig_qs_manual_fills VALUES (?,?,?,?)",
            (source_id, symbol, datetime.now(timezone.utc).isoformat(timespec="seconds"),
             json.dumps(result, sort_keys=True)),
        )
    return {**result, "duplicate": False}


def record_observed_values(cfg, conn, values: dict[str, float], *,
                           observed_at: str, source: str) -> dict[str, Any]:
    """Store screenshot market values; quantities are reconciled separately."""
    targets = validate(cfg)
    if not source.strip() or not values or set(values) - set(targets) - set(EXPOSURE_PROXIES):
        raise ValueError("observed values must name IG-QS tickers or approved proxies")
    try:
        point = datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("observed_at must be a dated timestamp") from exc
    if point.tzinfo is None:
        raise ValueError("observed_at must include timezone")
    if any(not isinstance(value, (int, float)) or value < 0 for value in values.values()):
        raise ValueError("observed market values must be nonnegative numbers")
    ensure_schema(conn)
    with conn:
        conn.execute("DELETE FROM core_ig_qs_observed_values")
        conn.executemany(
            "INSERT INTO core_ig_qs_observed_values VALUES (?,?,?,?)",
            [(ticker, float(value), observed_at, source) for ticker, value in values.items()],
        )
    return observed_summary(conn, targets)


def observed_summary(conn, targets: dict[str, Any]) -> dict[str, Any]:
    ensure_schema(conn)
    ledger = {row["ticker"]: dict(row) for row in conn.execute(
        "SELECT * FROM core_ig_qs_ledger"
    )}
    rows = [dict(row) for row in conn.execute(
        "SELECT * FROM core_ig_qs_observed_values ORDER BY ticker"
    ) if row["ticker"] in targets or row["ticker"] in EXPOSURE_PROXIES]
    for row in rows:
        row["target_sleeve"] = EXPOSURE_PROXIES.get(row["ticker"], row["ticker"])
        row["exposure_type"] = ("CURRENT_PROXY" if row["ticker"] in EXPOSURE_PROXIES
                                else "EXACT_TARGET")
        position = ledger.get(row["ticker"])
        row["quantity"] = position["quantity"] if position else None
        row["average_cost_usd"] = position["avg_price"] if position else None
        row["position_source"] = position["source"] if position else None
        row["quantity_reconciled"] = position is not None
    total = round(sum(row["market_value_usd"] for row in rows), 2)
    direct = round(sum(row["market_value_usd"] for row in rows
                       if row["exposure_type"] == "EXACT_TARGET"), 2)
    proxies = round(total - direct, 2)
    reconciled_count = sum(bool(row["quantity_reconciled"]) for row in rows)
    return {
        "status": ("SCREENSHOT_POSITIONS_RECONCILED_CASH_UNKNOWN"
                   if rows and reconciled_count == len(rows)
                   else "PARTIAL_POSITION_RECONCILIATION_CASH_UNKNOWN"),
        "observed_target_holdings_usd": total,
        "direct_target_holdings_usd": direct,
        "existing_proxy_exposure_usd": proxies,
        "quantity_reconciliation_count": reconciled_count,
        "cash_balance_known": False,
        "positions": rows,
        "not_shown": sorted(set(targets) - {row["target_sleeve"] for row in rows}),
        "not_shown_exact_ticker": sorted(set(targets) - {row["ticker"] for row in rows}),
        "actual_target_weights_available": False,
    }


def active_core_holdings(cfg, conn) -> list[dict[str, Any]]:
    """Return the active CORE book, never the retired v3 holdings table.

    IG-QS is deliberately reconciled from the separate screenshot ledger. An
    empty IG-QS ledger is an empty/unknown active book, not permission to fall
    back to the historical holdings table.
    """
    if not enabled(cfg):
        return [dict(row) for row in db.get_holdings(
            conn, mode="core", include_zero=False,
        )]
    from services import core_strategy_context
    if core_strategy_context.current(conn) is not None:
        if not core_strategy_context.account_status(conn)["ready"]:
            return []
        from services import core_budget
        return [{**r, "mode": "core", "status": "USER_RECONCILED", "strategy_tag": STRATEGY_ID,
                 "sector": getattr(cfg, "sector_of", lambda t: None)(t)}
                for t, r in core_budget.position_view(conn).items() if float(r.get("quantity") or 0) > 0]
    targets = validate(cfg)
    ensure_schema(conn)
    rows = conn.execute(
        "SELECT ticker, quantity, avg_price, source, reconciled_at "
        "FROM core_ig_qs_ledger WHERE quantity>0 ORDER BY ticker"
    ).fetchall()
    active_symbols = set(targets) | set(EXPOSURE_PROXIES)
    positions = []
    for row in rows:
        ticker = str(row["ticker"]).upper()
        if ticker not in active_symbols:
            continue
        sector = None
        sector_lookup = getattr(cfg, "sector_of", None)
        if callable(sector_lookup):
            sector = sector_lookup(ticker)
        positions.append({
            "ticker": ticker,
            "sector": sector or ("cash_gold_reserve" if ticker == "GLD" else None),
            "mode": "core",
            "quantity": float(row["quantity"]),
            "avg_price": float(row["avg_price"]),
            "status": "confirmed_bought",
            "strategy_tag": STRATEGY_ID,
            "position_source": row["source"],
            "reconciled_at": row["reconciled_at"],
        })
    return positions


def active_portfolio_holdings(cfg, conn) -> list[dict[str, Any]]:
    """Active CORE positions plus separately tracked Opportunity/Spec positions."""
    if not enabled(cfg):
        return [dict(row) for row in db.get_holdings(conn, include_zero=False)]
    rows = active_core_holdings(cfg, conn)
    rows.extend(dict(row) for row in db.get_holdings(conn, include_zero=False)
                if str(row["mode"] or "core").lower() != "core")
    return rows


def research_portfolio_context(conn, targets: dict[str, Any],
                               ticker: str, *,
                               position_snapshot_complete: bool = False) -> dict[str, Any]:
    """Give the source planner known position context without inventing weights."""
    symbol = ticker.upper()
    observation = observed_summary(conn, targets)
    position = next((row for row in observation["positions"]
                     if row["target_sleeve"] == symbol), None)
    complete = bool(
        position_snapshot_complete
        and observation["positions"]
        and observation["quantity_reconciliation_count"] == len(observation["positions"])
    )
    return {
        "ticker": symbol,
        "strategic_target_pct": float(targets[symbol]["target"]) if symbol in targets else None,
        "reported_position": ({
            "broker_ticker": position["ticker"],
            "shares": position["quantity"],
            "average_cost_usd": position["average_cost_usd"],
            "screenshot_market_value_usd": position["market_value_usd"],
            "quantity_reconciled": position["quantity_reconciled"],
            "source": position["source"],
            "recorded_at": position["observed_at"],
        } if position else None),
        "known_observed_holdings_usd": observation["observed_target_holdings_usd"],
        "cash_balance_known": False,
        "screenshot_prices_are_live": False,
        "full_portfolio_weights_available": False,
        "approved_position_snapshot_complete": complete,
        "unshown_target_tickers": observation["not_shown"],
        "instruction": (
            "The user approved this as the complete IG-QS position snapshot. "
            "Unshown target tickers currently have no recorded position. Broker cash "
            "is still unknown; use only the separately approved monthly contribution "
            "when evaluating new capital, and never infer fills."
            if complete else
            "Partial screenshot holdings only; never infer zero for unshown assets, "
            "current weights, cash, fills, or portfolio concentration."
        ),
    }


def _notification_excerpt(value: Any, limit: int = 180) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[:limit - 3].rsplit(" ", 1)[0] + "..."


def render_research_watch(ticker: str, decision: dict[str, Any],
                          research: dict[str, Any],
                          observation: dict[str, Any]) -> str | None:
    """Render a qualified thesis watch or bounded add review; never an order."""
    evidence_ids = [str(item) for item in research.get("evidence_ids") or [] if item]
    if (not decision.get("price") or not decision.get("price_as_of")
            or "fresh_price" in (decision.get("data_gaps") or [])):
        return None
    assessment = research.get("assessment") or {}
    thesis_status = str(assessment.get("thesis_status") or "UNKNOWN").upper()
    actionable = decision.get("action") in ADD_ACTIONS
    material_watch = thesis_status in {
        "THESIS_STRENGTHENING", "THESIS_WATCH", "THESIS_WEAKENING", "THESIS_BROKEN",
    }
    if not actionable and not material_watch:
        return None
    documents = [row for row in research.get("documents") or []
                 if row.get("evidence_count") and row.get("url")]
    verified = bool(evidence_ids)
    observed = next((row for row in observation.get("positions") or []
                     if row.get("target_sleeve", row["ticker"]) == ticker), None)
    target = decision.get("strategic_target_pct")
    target_text = f"target {target:g}%" if target is not None else "target pending reconciliation"
    lines = [
        ("CORE ADD REVIEW" if actionable else "CORE THESIS WATCH") + " | IG-QS v1.4",
        f"{ticker} · {float(decision['price']):.2f} USD · "
        f"quote as of {decision['price_as_of']} · {target_text}",
        (f"Evidence: {len(evidence_ids)} verified item(s)."
         if verified else "No new document evidence verified today."),
    ]
    confidence = assessment.get("confidence")
    if not actionable:
        if confidence is not None:
            lines.append(f"Thesis status: {thesis_status.replace('_', ' ')} · confidence "
                         f"{float(confidence):.0f}/100.")
        reason = (assessment.get("key_risk") or assessment.get("why_not_wait")
                  or assessment.get("fundamental_change"))
        if reason:
            lines.append("Why watch: " + _notification_excerpt(reason) + ".")
        if assessment.get("invalidation"):
            lines.append("Thesis invalidation: "
                         + _notification_excerpt(assessment["invalidation"]) + ".")
    if observed:
        if observed.get("quantity_reconciled"):
            lines.append(
                f"Recorded: {float(observed['quantity']):.8f} {observed['ticker']} "
                f"shares · avg cost ${float(observed['average_cost_usd']):.2f}."
            )
        lines.append(f"Screenshot position value: ${observed['market_value_usd']:.2f} "
                     "(not a live quote or full-portfolio weight).")
    if documents:
        source = documents[0]
        source_context = " · ".join(str(value) for value in (
            source.get("source_type"), str(source.get("source_timestamp") or "")[:10],
        ) if value)
        lines.append(f"Source{f' · {source_context}' if source_context else ''}: {source['url']}")
    elif decision.get("notification_sources"):
        source = decision["notification_sources"][0]
        source_context = " · ".join(str(value) for value in (
            source.get("label"), str(source.get("timestamp") or "")[:10],
        ) if value)
        lines.append(f"Source{f' · {source_context}' if source_context else ''}: {source.get('url')}")
    gaps = list(decision.get("data_gaps") or [])[:2]
    if gaps:
        lines.append("Open checks: " + ", ".join(gaps) + ".")
    if actionable:
        lines.append(f"Review up to ${float(decision.get('proposed_tranche_usd') or 0):.2f} · "
                     f"{_notification_excerpt(decision.get('why_now') or 'CORE entry checks passed')}.")
        lines.append("Manual review only · confirm quote and broker cash; no fill is inferred.")
    else:
        lines.append("Research only. No buy/amount is approved · manual execution only.")
    return "\n".join(lines)


def monthly_deployment_plan(cfg, result: dict[str, Any], *,
                            now: datetime | None = None) -> dict[str, Any]:
    """Plan a contribution; never mistake an advisory amount for a broker fill."""
    policy = settings(cfg)
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    month = current.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m")
    budget = round(float(policy["monthly_contribution_usd"]), 2)
    budget_status = result.get("monthly_budget_status") or {}
    available_budget = round(float(
        budget_status.get("remaining_usd", result.get("available_usd", budget))
    ), 2)
    spent = round(float(budget_status.get("reconciled_spent_usd", 0) or 0), 2)
    candidates = [item for item in result["decisions"]
                  if item.get("action") in ADD_ACTIONS
                  and not item.get("blocking_data_gaps", item.get("data_gaps") or [])
                  and float(item.get("proposed_tranche_usd") or 0)
                  >= float(policy["minimum_manual_review_usd"])]
    candidates.sort(key=lambda item: (-float(item.get("opportunity_score") or 0),
                                      item["ticker"]))
    allocations = []
    candidate_details = {}
    remaining = available_budget
    for item in candidates:
        amount = round(min(remaining, float(item["proposed_tranche_usd"]),
                           float(policy["max_single_equity_tranche_usd"])), 2)
        if amount >= float(policy["minimum_manual_review_usd"]):
            allocations.append({"ticker": item["ticker"], "amount_usd": amount,
                                "status": "MANUAL_EQUITY_CANDIDATE"})
            candidate_details[item["ticker"]] = {
                "price": item.get("price"),
                "quote_source": item.get("quote_source"),
                "price_as_of": item.get("price_as_of"),
                "why_now": _notification_excerpt(item.get("why_now")),
                "sources": item.get("notification_sources") or [],
            }
            remaining = round(remaining - amount, 2)
    if remaining > 0:
        allocations.append({"ticker": "CASH", "amount_usd": remaining,
                            "status": "CASH_RESERVE"})
        remaining = 0.0
    has_equity = any(item["status"] == "MANUAL_EQUITY_CANDIDATE"
                     for item in allocations)
    return {
        "month": month, "strategy_id": STRATEGY_ID,
        "monthly_budget_usd": budget,
        "reconciled_spent_usd": spent,
        "remaining_budget_usd": available_budget,
        "manual_execution_only": True,
        "broker_cash_and_fills_unreconciled": True,
        "allocations": allocations,
        "candidate_details": candidate_details,
        "unallocated_pending_verification_usd": remaining,
        "status": ("MANUAL_PLAN_WITH_CASH_RESERVE" if has_equity
                   else "CASH_RESERVE_ONLY"),
    }


def _readable_core_gaps(gaps: list[str]) -> str:
    labels = {
        "fund_holdings_not_supplied": "current fund holdings",
        "dated_issuer_holdings": "dated fund holdings",
        "fund_specific_valuation_and_forward_return": "five-year scenario not yet validated",
        "grounded_forward_return": "five-year scenario not yet validated",
        "dated forward scenario missing": "five-year scenario not yet validated",
        "fundamental_kpis": "verified company results",
        "current_company_facts": "current company results",
        "revisions": "earnings or guidance revisions",
        "fresh_price": "fresh quote",
        "liquidity_spread": "trading liquidity",
        "assessment_not_ready": "final research assessment",
        "action_rationale": "risks and invalidation",
    }
    specific = [gap for gap in gaps if gap not in {"assessment_not_ready", "action_rationale"}]
    def label(gap: str) -> str:
        if gap in labels:
            return labels[gap]
        lowered = gap.casefold()
        if any(term in lowered for term in (
                "five-year", "5-year", "scenario model", "terminal multiple")):
            return "five-year scenario not yet validated"
        if any(term in lowered for term in (
                "consensus", "estimate revision", "forward earnings guidance")):
            return "forward estimates and revisions"
        if "cash flow" in lowered:
            return "latest cash-flow statement"
        return _notification_excerpt(gap, limit=90)

    selected = specific or gaps
    return ", ".join(list(dict.fromkeys(
        label(gap) for gap in selected
    ))[:2])


def render_monthly_deployment_plan(plan: dict[str, Any]) -> str:
    lines = [f"CORE MONTHLY PLAN · {plan['month']} · IG-QS v1.4",
             f"Budget ${plan['monthly_budget_usd']:.2f} · "
             f"reconciled spend ${plan.get('reconciled_spent_usd', 0):.2f} · "
             f"remaining ${plan.get('remaining_budget_usd', plan['monthly_budget_usd']):.2f}"]
    for item in plan["allocations"]:
        if item["status"] == "CASH_RESERVE":
            lines.append(f"💵 CASH RESERVE · ${item['amount_usd']:.2f}; "
                         "no bond or ETF purchase is proposed for the reserve.")
        else:
            lines.append(f"🎯 {item['ticker']} · up to ${item['amount_usd']:.2f} after manual review")
            detail = (plan.get("candidate_details") or {}).get(item["ticker"]) or {}
            if detail.get("price") is not None:
                lines.append(f"Reference quote: ${float(detail['price']):.2f} · "
                             f"{detail.get('quote_source') or 'source unavailable'} · "
                             f"{detail.get('price_as_of') or 'time unavailable'}")
            if detail.get("why_now"):
                lines.append(f"Why: {_notification_excerpt(detail['why_now'])}")
            for source in (detail.get("sources") or [])[:2]:
                if source.get("url"):
                    context = " · ".join(str(value) for value in (
                        source.get("label"), str(source.get("timestamp") or "")[:10],
                    ) if value)
                    lines.append(f"Source{f' · {context}' if context else ''}: {source['url']}")
    if plan["unallocated_pending_verification_usd"]:
        lines.append(f"No verified allocation for ${plan['unallocated_pending_verification_usd']:.2f}; "
                     "leave it in cash until a qualifying equity setup appears.")
    lines += [
        "Do not buy an asset just to spend the monthly budget.",
        "This is a budget plan, not proof of deposit or purchase.",
        "Manual execution only · verify live quote, spread and broker cash.",
    ]
    return "\n".join(lines)


def render_daily_accumulation_status(cfg, result: dict[str, Any], *,
                                     now: datetime | None = None) -> str:
    """Render one useful trading-day CORE status, including an explicit no-add."""
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if result.get("current_core_strategy_context"):
        from services import core_strategy_context
        return core_strategy_context.render_notice(result["current_core_strategy_context"])
    if result.get("policy_version"):
        from services import core_intelligence
        candidates = [r for r in result.get("decisions") or [] if r.get("proposed_tranche_usd")]
        lines = [
            f"CORE | {current.date().isoformat()} | {result['policy_version']}",
            f"Reviewed {len(result.get('decisions') or [])} approved assets | candidates {len(candidates)}",
        ]
        if result.get("allocation_basis") == "USER_CONFIRMED_CORE_ACCOUNT":
            lines.append(f"User-confirmed cash ${float(result.get('account_cash_usd') or 0):.2f}; "
                         "not broker-API-verified. Manual orders only.")
        else:
            lines.append(f"Contribution scenario ${float(result.get('available_usd') or 0):.2f}; "
                         "broker cash/NAV must be confirmed.")
        if candidates:
            lines.extend(core_intelligence.render_signal(r) for r in sorted(
                candidates, key=lambda r: -r["opportunity_score"])[:3])
        else:
            lines.append("No new allocation. See the reasons for each instrument below.")
        labels = {
            "RESEARCH_OR_DATA_INCOMPLETE": "нужно завершить исследование/данные",
            "THESIS_REVIEW": "проверка фундаментального тезиса",
            "VALUATION_UNATTRACTIVE": "непривлекательная оценка по текущей модели",
            "PROVEN_FACTOR_LIMIT_BREACH": "подтверждённое превышение риск-лимита",
            "FACTOR_EXPOSURE_UNCERTAINTY": "нужно уточнить факторную экспозицию",
            "FACTOR_RISK_REVIEW": "риск-лимит/неопределённость экспозиции",
            "MANDATORY_RISK_OR_PERMISSION_CHECK": "обязательная проверка риска/разрешений",
            "ACCUMULATION_CANDIDATE": "кандидат на покупку вручную",
            "LIQUIDITY_RESERVE": "резерв ликвидности",
            "SUFFICIENT_CURRENT_ALLOCATION": "текущая доля уже достаточна для этого взноса",
            "LOWER_PRIORITY_FOR_THIS_CONTRIBUTION": "есть более приоритетная покупка",
            "NO_CONTRIBUTION_AVAILABLE": "доступный взнос меньше минимального транша",
            "NO_PORTFOLIO_DENOMINATOR": "нет стоимости портфеля для расчёта размера покупки",
        }
        lines.append("Все решения (отсутствие покупки не означает отсутствие анализа):")
        for row in result.get("decisions") or []:
            explanation = core_intelligence.explain_decision(row)
            reasons = [labels.get(c, str(row.get("why_now") or "причина не сохранена")[:100])
                       for c in explanation["categories"]]
            lines.append(f"{row['ticker']}: " + "; ".join(reasons))
        return "\n".join(lines)
    market_day = current.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    budget = float(settings(cfg).get("monthly_contribution_usd", 0) or 0)
    budget_status = result.get("monthly_budget_status") or {}
    remaining_budget = float(budget_status.get("remaining_usd", result.get("available_usd", budget)))
    reconciled_spent = float(budget_status.get("reconciled_spent_usd", 0) or 0)
    decisions = list(result.get("decisions") or [])
    candidates = sorted(
        [item for item in decisions
         if item.get("action") in ADD_ACTIONS
         and float(item.get("proposed_tranche_usd") or 0)
         >= float(settings(cfg)["minimum_manual_review_usd"])],
        key=lambda item: (-float(item.get("opportunity_score") or 0), item["ticker"]),
    )
    lines = [
        f"CORE ACCUMULATION · {market_day} · IG-QS v1.4",
        f"Monthly allowance ${budget:.2f} · recorded purchases ${reconciled_spent:.2f} · "
        f"uncommitted allowance ${remaining_budget:.2f} · manual only",
    ]
    if decisions:
        no_add = [item for item in decisions if item not in candidates]
        lines.append(
            f"Reviewed {len(decisions)} approved targets: "
            f"{len(candidates)} qualified for manual add, {len(no_add)} did not."
        )
        if no_add:
            incomplete = sum(bool(item.get("blocking_data_gaps")) for item in no_add)
            expensive = sum(item.get("valuation_state") == "EXPENSIVE"
                            for item in no_add)
            near_high = sum(str(item.get("why_now") or "").startswith(
                "near 52-week high") for item in no_add)
            lines.append(
                f"No-add factors (can overlap): evidence gaps {incomplete}, "
                f"expensive valuation {expensive}, near 52-week high {near_high}."
            )
    market = result.get("market_context") or {}
    if market.get("regime"):
        multiplier = float(market.get("core_dca_multiplier", 1))
        lines.append(f"Market: {market['regime']}" + (
            f" · sizing {multiplier:.2f}x" if multiplier < 1 else ""
        ))
    if candidates:
        lines.append("QUALIFIED REVIEW")
        for item in candidates[:3]:
            quote = (f"${float(item['price']):.2f}" if item.get("price") is not None
                     else "quote unavailable")
            lines.append(f"🎯 {item['ticker']} · up to ${float(item['proposed_tranche_usd']):.2f} · {quote}")
            if item.get("quote_source") or item.get("price_as_of"):
                lines.append(f"Quote: {item.get('quote_source') or 'source unavailable'} · "
                             f"{item.get('price_as_of') or 'time unavailable'}")
            if item.get("why_now"):
                lines.append(f"Why: {_notification_excerpt(item['why_now'])}")
            for source in (item.get("notification_sources") or [])[:2]:
                if source.get("url"):
                    context = " · ".join(str(value) for value in (
                        source.get("label"), str(source.get("timestamp") or "")[:10],
                    ) if value)
                    lines.append(f"Source{f' · {context}' if context else ''}: {source['url']}")
            advisory = list(item.get("data_gaps") or [])
            if advisory:
                lines.append("Open checks: " + _readable_core_gaps(advisory))
    else:
        lines.append("No CORE buy clears the entry rules today · keep the contribution in cash.")
    underweights = sorted(
        [item for item in decisions
         if isinstance(item.get("current_actual_pct"), (int, float))
         and float(item["current_actual_pct"]) < float(item["strategic_target_pct"])
         and item not in candidates],
        key=lambda item: (
            -(float(item["strategic_target_pct"]) - float(item["current_actual_pct"])),
            item["ticker"],
        ),
    )
    if underweights:
        lines.append("WATCHING")
        for item in underweights[:3]:
            gaps = item.get("blocking_data_gaps") or []
            reason = str(item.get("why_now") or "")
            if reason.startswith(("valuation unattractive", "near 52-week high")):
                blocker = _notification_excerpt(reason)
                if gaps:
                    blocker += "; checks: " + _readable_core_gaps(gaps)
            else:
                blocker = ("pending: " + _readable_core_gaps(gaps)
                           if gaps else _notification_excerpt(reason or "research incomplete"))
            lines.append(
                f"👀 {item['ticker']} · {float(item['current_actual_pct']):.1f}% / "
                f"{float(item['strategic_target_pct']):.1f}% target · "
                f"{blocker}"
            )
    lines.append("Allowance is not verified broker cash · no order or fill inferred.")
    return "\n".join(lines)


def _age_hours(value: Any, now: datetime) -> float | None:
    if not value:
        return None
    try:
        point = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if point.tzinfo is None:
            return None
        age = (now - point.astimezone(timezone.utc)).total_seconds() / 3600
        return age if age >= -0.25 else None
    except (TypeError, ValueError):
        return None


def _price_age_hours(value: Any, now: datetime) -> float | None:
    text = str(value or "")
    if len(text) == 10:
        try:
            close = datetime.fromisoformat(text).replace(
                hour=16, tzinfo=ZoneInfo("America/New_York")
            ).astimezone(timezone.utc)
        except ValueError:
            return None
        if now < close:
            return None
        return (now - close).total_seconds() / 3600
    return _age_hours(value, now)


def _actual_weights(targets: dict, ledger: dict[str, dict], prices: dict[str, float],
                    reserve_usd: float) -> tuple[dict[str, float], float]:
    nav = max(float(reserve_usd), 0.0)
    values = {}
    for ticker in targets:
        row = ledger.get(ticker) or {}
        value = max(float(row.get("quantity") or 0), 0) * max(float(prices.get(ticker) or 0), 0)
        for proxy, sleeve in EXPOSURE_PROXIES.items():
            if sleeve == ticker:
                proxy_row = ledger.get(proxy) or {}
                value += (max(float(proxy_row.get("quantity") or 0), 0)
                          * max(float(prices.get(proxy) or 0), 0))
        values[ticker] = value
        nav += value
    return ({ticker: 100 * value / nav if nav else 0.0
             for ticker, value in values.items()}, nav)


def _factor_after(ticker: str, proposed_pct: float, actual_pct: float,
                  evidence: dict[str, Any], exposures: dict[str, dict[str, float]],
                  other_exposure: dict[str, float], caps: dict[str, float],
                  weights: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    before = dict(other_exposure)
    missing = [name for name, weight in weights.items()
               if weight > 0 and name not in exposures]
    for name, weight in weights.items():
        for factor, beta in exposures.get(name, {}).items():
            before[factor] = before.get(factor, 0.0) + weight * beta
    candidate = evidence.get("factor_exposures") or {}
    after = dict(before)
    for factor, beta in candidate.items():
        after[factor] = after.get(factor, 0.0) + (proposed_pct - actual_pct) * float(beta)
    breaches = [factor for factor, cap in caps.items()
                if after.get(factor, 0.0) > float(cap) + 1e-9
                and after.get(factor, 0.0) > before.get(factor, 0.0) + 1e-9]
    return {"before": before, "after": after}, missing + breaches


def evaluate(cfg, evidence_by_ticker: dict[str, dict[str, Any]],
             ledger: dict[str, dict[str, Any]], *, available_usd: float,
             other_factor_exposure: dict[str, float] | None,
             now: datetime | None = None) -> dict[str, Any]:
    """Deterministic manual-only engine with bounded CORE accumulation paths."""
    targets = validate(cfg)
    policy = settings(cfg)
    if available_usd < 0:
        raise ValueError("available_usd cannot be negative")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must include a timezone")
    now = now.astimezone(timezone.utc)
    prices = {ticker: float(row["price"])
              for ticker, row in evidence_by_ticker.items()
              if row.get("price") is not None and float(row["price"]) > 0}
    weights, nav = _actual_weights(targets, ledger, prices, available_usd)
    unpriced_holdings = [ticker for ticker, item in ledger.items()
                         if float(item.get("quantity") or 0) > 0 and ticker not in prices]
    exposures = {ticker: row["factor_exposures"]
                 for ticker, row in evidence_by_ticker.items()
                 if isinstance(row.get("factor_exposures"), dict)}
    decisions = []
    for ticker, target in targets.items():
        row = evidence_by_ticker.get(ticker) or {}
        strategic = float(target["target"])
        actual = round(weights[ticker], 4)
        status = str(row.get("thesis_status") or "UNKNOWN").upper()
        gaps = []
        price_age = _price_age_hours(row.get("price_as_of"), now)
        if ticker not in prices or price_age is None or price_age > float(policy["max_price_age_hours"]):
            gaps.append("fresh_price")
        high_52w = row.get("high_52w")
        if ticker != "SGOV" and (not isinstance(high_52w, (int, float))
                                 or float(high_52w) <= 0):
            gaps.append("52w_price_location")
        if status not in THESIS_STATES or (_age_hours(row.get("thesis_as_of"), now) is None
                                           or _age_hours(row.get("thesis_as_of"), now) > 24 * float(policy["max_research_age_days"])):
            gaps.append("current_thesis")
        if row.get("valuation_state") not in {"ATTRACTIVE", "FAIR", "EXPENSIVE"}:
            gaps.append("valuation")
        forward = row.get("forward_return") or {}
        if not (isinstance(forward, dict) and isinstance(forward.get("base_5y_pct"), (int, float))
                and isinstance(forward.get("bear_5y_pct"), (int, float))
                and isinstance(forward.get("bull_5y_pct"), (int, float))
                and forward.get("assumptions") and forward.get("source_as_of")):
            gaps.append("grounded_forward_return")
        elif (_age_hours(forward["source_as_of"], now) is None
              or _age_hours(forward["source_as_of"], now) > 24 * float(policy["max_research_age_days"])):
            gaps.append("stale_forward_return")
        if row.get("revisions") not in {
            "IMPROVING", "STABLE", "WEAKENING", "NOT_APPLICABLE",
        }:
            gaps.append("revisions")
        if not isinstance(row.get("factor_exposures"), dict) or other_factor_exposure is None:
            gaps.append("portfolio_factor_lookthrough")
        if ticker in ETF_LOOKTHROUGH and not row.get("holdings_fee_reviewed"):
            gaps.append("etf_holdings_fees")
        if ticker in WRAPPERS and not row.get("wrapper_exposure_reviewed"):
            gaps.append("managed_futures_wrapper")
        if row.get("liquidity_ok") is not True:
            gaps.append("liquidity_spread")
        if ticker not in ETF_LOOKTHROUGH and row.get("fundamental_change_verified") is not True:
            gaps.append("fundamental_kpis")
        if not row.get("sources"):
            gaps.append("source_provenance")
        if unpriced_holdings:
            gaps.append("unpriced_ig_qs_holding")
        if not row.get("key_risk") or not row.get("invalidation") or not row.get("why_not_wait"):
            gaps.append("action_rationale")
        if not isinstance(row.get("confidence"), (int, float)):
            gaps.append("confidence")
        gaps.extend(str(value) for value in row.get("assessment_data_gaps") or [])
        if row.get("capital_readiness") not in {None, "READY"}:
            gaps.append("assessment_not_ready")

        gaps = sorted(set(gaps))
        base_dca = bool(
            ticker in BASE_DCA_ETFS
            and status in {"THESIS_INTACT", "THESIS_STRENGTHENING"}
            and row.get("valuation_state") in {"ATTRACTIVE", "FAIR"}
            and row.get("revisions") == "NOT_APPLICABLE"
            and row.get("holdings_fee_reviewed") is True
            and float(row.get("confidence") or 0) >= float(
                policy.get("base_dca_min_confidence", 75)
            )
            and actual < strategic
            and isinstance(row.get("drawdown_pct"), (int, float))
            and float(row["drawdown_pct"]) <= -float(
                policy.get("base_dca_min_drawdown_pct", 3)
            )
            and set(gaps).issubset(BASE_DCA_ADVISORY_GAPS)
        )
        company_dca = bool(
            ticker not in ETF_LOOKTHROUGH
            and status in {"THESIS_INTACT", "THESIS_STRENGTHENING"}
            and row.get("valuation_state") in {"ATTRACTIVE", "FAIR"}
            and row.get("revisions") in {"IMPROVING", "STABLE"}
            and row.get("fundamental_change_verified") is True
            and float(row.get("confidence") or 0) >= float(
                policy.get("company_dca_min_confidence", 75)
            )
            and actual < strategic
            and isinstance(row.get("drawdown_pct"), (int, float))
            and float(row["drawdown_pct"]) <= -float(
                policy.get("company_dca_min_drawdown_pct", 15)
            )
            and _company_dca_advisory_only(gaps)
        )
        opportunistic_company_dca = bool(
            ticker not in ETF_LOOKTHROUGH
            and status == "THESIS_STRENGTHENING"
            and row.get("valuation_state") == "ATTRACTIVE"
            and row.get("revisions") == "IMPROVING"
            and row.get("fundamental_change_verified") is True
            and float(row.get("confidence") or 0) >= max(
                80, float(policy.get("company_dca_min_confidence", 75)))
            and actual < min(
                strategic * float(policy["opportunistic_target_multiple"]),
                float(target["band"][1]))
            and isinstance(row.get("drawdown_pct"), (int, float))
            and float(row["drawdown_pct"]) <= -max(
                20, float(policy.get("company_dca_min_drawdown_pct", 15)))
            and "grounded_forward_return" in gaps
            and _company_dca_advisory_only(gaps)
        )
        bounded_dca = base_dca or company_dca or opportunistic_company_dca
        blocking_gaps = [] if bounded_dca else gaps
        action = "WATCH" if blocking_gaps else "HOLD"
        desired = None
        score = None
        tranche = 0.0
        factor_impact: dict[str, Any] = {"status": "UNAVAILABLE"}
        reason = "insufficient verified data" if blocking_gaps else "no capital action justified"
        decision_method = "STRICT_RESEARCH"
        if status == "THESIS_BROKEN":
            action, reason = "THESIS REVIEW", "material thesis break; additions disabled"
        elif status == "THESIS_WEAKENING":
            action, reason = "PAUSE BUYING", "thesis weakening; formal review required"
        elif status == "THESIS_WATCH":
            action, reason = "WATCH", "thesis under review; no new capital"
        elif (blocking_gaps and "fresh_price" not in gaps
              and row.get("valuation_state") == "EXPENSIVE"):
            reason = "valuation unattractive; keep cash while remaining research is completed"
        elif (blocking_gaps and "fresh_price" not in gaps
              and "52w_price_location" not in gaps and ticker != "SGOV"
              and float(row["price"]) >= float(high_52w)
              * (1 - float(policy["near_52w_high_pct"]) / 100)):
            reason = "near 52-week high; wait for a better entry and complete research"
        elif not blocking_gaps:
            if base_dca:
                decision_method = "BOUNDED_BROAD_ETF_DCA"
                score = round(
                    (100 if status == "THESIS_STRENGTHENING" else 80) * .30
                    + {"ATTRACTIVE": 100, "FAIR": 70}[row["valuation_state"]] * .25
                    + min(max(float(row.get("diversification_score") or 0), 0), 100) * .20
                    + min(max(float(row.get("implementation_score") or 0), 0), 100) * .15
                    + min(abs(float(row["drawdown_pct"])) * 5, 100) * .10,
                    1,
                )
            elif company_dca or opportunistic_company_dca:
                decision_method = (
                    "BOUNDED_COMPANY_OPPORTUNISTIC_DCA" if opportunistic_company_dca
                    else "BOUNDED_COMPANY_DCA"
                )
                score = round(
                    (100 if status == "THESIS_STRENGTHENING" else 80) * .30
                    + {"ATTRACTIVE": 100, "FAIR": 70}[row["valuation_state"]] * .25
                    + {"IMPROVING": 100, "STABLE": 65}[row["revisions"]] * .20
                    + min(abs(float(row["drawdown_pct"])) * 5, 100) * .15
                    + min(max(float(row.get("diversification_score") or 0), 0), 100) * .05
                    + min(max(float(row.get("implementation_score") or 0), 0), 100) * .05,
                    1,
                )
            else:
                score = round(
                    (100 if status == "THESIS_STRENGTHENING" else 80) * .25
                    + min(max((float(forward["base_5y_pct"]) - 4) * 10, 0), 100) * .25
                    + {"ATTRACTIVE": 100, "FAIR": 55, "EXPENSIVE": 0}[row["valuation_state"]] * .20
                    + {"IMPROVING": 100, "STABLE": 55, "NOT_APPLICABLE": 55,
                       "WEAKENING": 0}[row["revisions"]] * .15
                    + min(max(float(row.get("diversification_score") or 0), 0), 100) * .10
                    + min(max(float(row.get("implementation_score") or 0), 0), 100) * .05, 1)
            lo, hi = map(float, target["band"])
            opportunistic = bool(
                not bounded_dca
                and score >= float(policy["opportunistic_min_score"])
                and float(row.get("confidence") or 0) >= float(
                    policy["opportunistic_min_confidence"])
                and row["valuation_state"] == "ATTRACTIVE"
                and status == "THESIS_STRENGTHENING"
                and row["revisions"] in {"IMPROVING", "NOT_APPLICABLE"}
                and (ticker in ETF_LOOKTHROUGH or row.get("fundamental_change_verified") is True)
            )
            modifier = (float(policy["opportunistic_target_multiple"])
                        if opportunistic or opportunistic_company_dca
                        else 1.0 if bounded_dca
                        else 1.15 if score >= 80 else 0.85 if score < 60 else 1.0)
            desired = round(min(max(strategic * modifier, lo), hi), 4)
            gap_usd = max(0, (desired - actual) * nav / 100)
            tranche_cap = float(
                policy.get("base_dca_max_tranche_usd", 40) if base_dca
                else policy.get("company_dca_max_tranche_usd", 40)
                if company_dca or opportunistic_company_dca
                else policy["max_single_equity_tranche_usd"]
            )
            tranche = round(min(gap_usd, available_usd * (.20 if bounded_dca else .25),
                                tranche_cap), 2)
            prospective = actual + 100 * tranche / nav if nav else actual
            factor_impact, factor_blocks = _factor_after(
                ticker, prospective, actual, row, exposures,
                other_factor_exposure or {}, policy.get("factor_caps") or {}, weights)
            if factor_blocks:
                action, reason, tranche = "WATCH", "factor data/cap blocks: " + ", ".join(factor_blocks), 0.0
            elif (ticker != "SGOV" and float(high_52w) > 0
                  and float(row["price"]) >= float(high_52w) *
                  (1 - float(policy["near_52w_high_pct"]) / 100)):
                reason, tranche = "near 52-week high; do not force a calendar-driven purchase", 0.0
            elif row["valuation_state"] == "EXPENSIVE":
                reason, tranche = "valuation unattractive; preserve dry powder", 0.0
            elif row["revisions"] == "WEAKENING":
                reason, tranche = "negative revisions; wait for evidence", 0.0
            elif tranche < float(policy["minimum_manual_review_usd"]):
                reason, tranche = "available position headroom is too small for a useful manual add", 0.0
            elif base_dca and score >= 70:
                action = "SMALL ADD"
                reason = (
                    "underweight broad-market sleeve, fair valuation and acceptable "
                    "pullback; bounded DCA while the long-range scenario remains advisory"
                )
            elif opportunistic_company_dca and score >= 75:
                action = "SMALL ADD"
                reason = (
                    "verified business improvement and a deep pullback support a "
                    "small manual add; it may exceed target within band and factor caps. "
                    "Five-year scenario pending"
                )
            elif company_dca and score >= 75:
                action = "SMALL ADD"
                reason = (
                    "underweight approved company with an intact thesis, acceptable "
                    "valuation and a deep pullback; bounded DCA while the long-range "
                    "scenario remains advisory"
                )
            elif (score >= 70
                  and isinstance(forward.get("base_5y_pct"), (int, float))
                  and float(forward["base_5y_pct"]) > 7):
                action = "SMALL ADD" if score < 85 else "ADD"
                reason = (
                    "verified improving business and attractive entry justify a temporary "
                    "weight above target, within the operating band and factor caps"
                    if opportunistic and actual >= strategic else
                    "healthy thesis, grounded return/valuation and factor headroom"
                )
            else:
                reason, tranche = "opportunity below quality or return bar", 0.0
        if policy["state"] != "ACTIVE_PILOT" and action in ADD_ACTIONS:
            proposed_action = action
            action = "WATCH"
            reason = f"RESEARCH candidate {proposed_action}; no capital alert or trade"
        else:
            proposed_action = None
        decisions.append({
            "ticker": ticker, "strategy_id": STRATEGY_ID,
            "action": action, "shadow_candidate": proposed_action,
            "price": row.get("price"), "price_as_of": row.get("price_as_of"),
            "high_52w": high_52w,
            "drawdown_pct": row.get("drawdown_pct"),
            "strategic_target_pct": strategic, "operating_band_pct": target["band"],
            "current_actual_pct": actual, "current_desired_pct": desired,
            "opportunistic_over_target": bool(
                (opportunistic_company_dca or not bounded_dca)
                and desired is not None and desired > strategic
                and nav and actual + 100 * tranche / nav > strategic
                and action in ADD_ACTIONS
            ),
            "proposed_tranche_usd": (
                tranche if proposed_action or action in ADD_ACTIONS else 0.0
            ),
            "post_trade_pct": (
                round(actual + 100 * tranche / nav, 4)
                if (proposed_action or action in ADD_ACTIONS) and nav else actual
            ),
            "thesis_status": status, "valuation_state": row.get("valuation_state"),
            "forward_return": forward or None, "opportunity_score": score,
            "factor_impact": factor_impact,
            "key_fundamental_change": row.get("fundamental_change"),
            "key_risk": row.get("key_risk"), "invalidation": row.get("invalidation"),
            "why_now": reason, "why_not_wait": row.get("why_not_wait"),
            "confidence": row.get("confidence"),
            "data_gaps": gaps, "blocking_data_gaps": blocking_gaps,
            "decision_method": decision_method,
            "evidence_sources": row.get("sources") or [],
            "decision_at": now.isoformat(timespec="seconds"),
        })
    remaining = available_usd
    effective_weights = dict(weights)
    for decision in sorted(
        [item for item in decisions
         if item["shadow_candidate"] or item["action"] in ADD_ACTIONS],
        key=lambda item: (-float(item["opportunity_score"] or 0), item["ticker"]),
    ):
        ticker = decision["ticker"]
        tranche = min(float(decision["proposed_tranche_usd"]), remaining)
        if tranche < float(policy["minimum_manual_review_usd"]):
            if decision["action"] in ADD_ACTIONS:
                decision["action"] = "WATCH"
            decision.update(shadow_candidate=None, proposed_tranche_usd=0.0,
                            why_now="remaining monthly allowance is below the minimum useful add")
            continue
        proposed_pct = effective_weights[ticker] + 100 * tranche / nav if nav else 0
        impact, blocks = _factor_after(
            ticker, proposed_pct, effective_weights[ticker], evidence_by_ticker[ticker],
            exposures, other_factor_exposure or {}, policy.get("factor_caps") or {},
            effective_weights,
        )
        if blocks:
            if decision["action"] in ADD_ACTIONS:
                decision["action"] = "WATCH"
            decision.update(shadow_candidate=None, proposed_tranche_usd=0.0,
                            why_now="joint factor gate: " + ", ".join(blocks),
                            factor_impact=impact)
            continue
        decision["proposed_tranche_usd"] = round(tranche, 2)
        decision["post_trade_pct"] = round(proposed_pct, 4)
        decision["factor_impact"] = impact
        effective_weights[ticker] = proposed_pct
        remaining -= tranche
    return {"strategy_id": STRATEGY_ID, "state": policy["state"],
            "legacy_model": policy["legacy_model"], "nav_usd": round(nav, 2),
            "available_usd": available_usd, "unallocated_usd": round(remaining, 2),
            "forward_contribution_context": {
                "months_after_current": int(policy["forward_contribution_months"]),
                "future_approved_usd": round(
                    float(policy["monthly_contribution_usd"])
                    * int(policy["forward_contribution_months"]), 2),
                "spendable_now_usd": 0.0,
            },
            "decisions": decisions,
            "automatic_trades": 0, "manual_confirmation_required": True}


def journal(conn, result: dict[str, Any]) -> int:
    ensure_schema(conn)
    count = 0
    with conn:
        for decision in result["decisions"]:
            payload = json.dumps(decision, sort_keys=True, ensure_ascii=True, default=str)
            fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            conn.execute(
                "INSERT OR IGNORE INTO core_ig_qs_journal "
                "(strategy_id,created_at,ticker,action,fingerprint,decision_json,qa_status) "
                "VALUES (?,?,?,?,?,?,'PENDING')",
                (STRATEGY_ID, decision["decision_at"], decision["ticker"],
                 decision["action"], fingerprint, payload),
            )
            readback = conn.execute(
                "SELECT decision_json FROM core_ig_qs_journal WHERE fingerprint=?",
                (fingerprint,),
            ).fetchone()
            if not readback or readback[0] != payload:
                raise RuntimeError("CORE journal readback QA failed")
            conn.execute(
                "UPDATE core_ig_qs_journal SET qa_status='PASS' WHERE fingerprint=?",
                (fingerprint,),
            )
            count += 1
    return count


def run_shadow(cfg, conn, provider, *, persist: bool = True,
               research: bool = False, refresh_sec: bool = False,
               available_usd: float = 0) -> dict[str, Any]:
    """Observe live data without producing an actionable alert or order."""
    targets = validate(cfg)
    ensure_schema(conn)
    from services import core_intelligence
    if core_intelligence.enabled(cfg):
        research_result = None
        if research:
            from services import core_ig_qs_research
            research_result = core_ig_qs_research.collect(
                cfg, conn, list(targets), refresh_sec=refresh_sec,
            )
        result = core_intelligence.daily_cycle(
            cfg, conn, provider, contribution_usd=available_usd,
            records=research_result["records"] if research_result else None, persist=persist,
        )
        if research_result:
            result["research"] = research_result
        return result
    quotes = provider.get_quotes([*targets, *EXPOSURE_PROXIES], use_cache=False)
    evidence = {}
    for ticker in [*targets, *EXPOSURE_PROXIES]:
        quote = quotes.get(ticker)
        if quote is None:
            continue
        evidence[ticker] = {
            "price": quote.price if quote.ok else None,
            "price_as_of": quote.market_as_of,
            "drawdown_pct": quote.drawdown_pct,
            "high_52w": getattr(quote, "high_52w", None),
            "forward_pe": getattr(quote, "forward_pe", None),
            "avg_dollar_volume": getattr(quote, "avg_dollar_volume", None),
            "volume_ratio": getattr(quote, "volume_ratio", None),
            "sources": [{"type": "market_price", "source": quote.source,
                          "timestamp": quote.market_as_of, "feed": quote.feed}],
            # The approved sleeve-to-factor map is deterministic strategy
            # metadata and must not disappear merely because an LLM assessment
            # has not yet reached this ticker.
            "factor_exposures": FACTOR_EXPOSURES.get(ticker, {}),
        }
    research_result = None
    if research:
        from services import core_ig_qs_research
        research_result = core_ig_qs_research.collect(
            cfg, conn, list(targets), refresh_sec=refresh_sec,
        )
        for ticker, item in research_result["records"].items():
            if ticker in evidence:
                evidence[ticker]["sources"].extend(item["sources"])
            if ticker in BASE_DCA_ETFS:
                item["broad_fund_assessment"] = core_ig_qs_research.assess_broad_fund_from_issuer(
                    cfg, conn, ticker, item,
                )
    assessments = latest_assessments(
        conn, max_age_days=float(settings(cfg)["max_research_age_days"]),
    )
    execution_only_gaps = {
        "broker_cash_balance_unknown", "broker_cash_unknown",
        "cash_balance_unknown", "broker_cash_not_verified",
    }
    approved_budget_context = bool(
        settings(cfg).get("position_snapshot_complete")
        and float(settings(cfg).get("monthly_contribution_usd", 0) or 0) > 0
    )
    for ticker, assessment in assessments.items():
        if ticker not in evidence:
            continue
        evidence[ticker].update({
            key: assessment.get(key) for key in (
                "thesis_status", "valuation_state", "revisions", "forward_return",
                "diversification_score", "implementation_score",
                "fundamental_change_verified", "holdings_fee_reviewed",
                "wrapper_exposure_reviewed", "fundamental_change", "key_risk",
                "invalidation", "why_not_wait", "confidence", "capital_readiness",
            )
        })
        evidence[ticker]["thesis_as_of"] = assessment.get("assessment_as_of")
        assessment_gaps = [
            str(value) for value in (assessment.get("data_gaps") or []) if value
        ]
        if approved_budget_context:
            assessment_gaps = [
                value for value in assessment_gaps if value not in execution_only_gaps
            ]
        evidence[ticker]["assessment_data_gaps"] = assessment_gaps
        evidence[ticker]["why_not_wait"] = _bounded_company_timing_rationale(
            assessment, evidence[ticker],
        )
        evidence[ticker]["factor_exposures"] = FACTOR_EXPOSURES.get(ticker)
        evidence[ticker]["liquidity_ok"] = bool(
            isinstance(evidence[ticker].get("avg_dollar_volume"), (int, float))
            and float(evidence[ticker]["avg_dollar_volume"]) >= 1_000_000
        )
        evidence[ticker]["sources"].extend(
            {"type": "assessment_evidence", "evidence_id": evidence_id,
             "timestamp": assessment.get("assessment_as_of")}
            for evidence_id in assessment.get("validated_evidence_ids") or []
        )
    ledger = {row["ticker"]: dict(row) for row in conn.execute(
        "SELECT * FROM core_ig_qs_ledger"
    )}
    result = evaluate(
        cfg, evidence, ledger, available_usd=available_usd,
        other_factor_exposure={},
    )
    try:
        risk_row = conn.execute(
            "SELECT created_at,regime,policy_json,data_quality_json "
            "FROM global_market_risk_snapshots ORDER BY id DESC LIMIT 1"
        ).fetchone()
    except Exception:
        risk_row = None
    if risk_row:
        try:
            risk_policy = json.loads(risk_row["policy_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            risk_policy = {}
        multiplier = min(max(float(risk_policy.get("core_dca_multiplier", 1) or 0), 0), 1)
        result["market_context"] = {
            "as_of": risk_row["created_at"], "regime": risk_row["regime"],
            "core_dca_multiplier": multiplier,
            "data_quality": risk_row["data_quality_json"],
        }
        for decision in result["decisions"]:
            if decision["action"] not in ADD_ACTIONS:
                continue
            original = float(decision.get("proposed_tranche_usd") or 0)
            adjusted = round(original * multiplier, 2)
            if adjusted < float(settings(cfg)["minimum_manual_review_usd"]):
                decision.update(
                    action="WATCH", proposed_tranche_usd=0.0,
                    post_trade_pct=decision.get("current_actual_pct"),
                    why_now=(f"market regime {risk_row['regime']} leaves less than "
                             "the minimum useful manual add"),
                    opportunistic_over_target=False,
                )
            elif adjusted < original:
                decision["proposed_tranche_usd"] = adjusted
                if result.get("nav_usd") and decision.get("current_actual_pct") is not None:
                    decision["post_trade_pct"] = round(
                        float(decision["current_actual_pct"])
                        + 100 * adjusted / float(result["nav_usd"]), 4,
                    )
                decision["why_now"] += f"; size reduced by {risk_row['regime']} market policy"
        result["unallocated_usd"] = round(
            max(available_usd - sum(
                float(item.get("proposed_tranche_usd") or 0)
                for item in result["decisions"] if item["action"] in ADD_ACTIONS
            ), 0), 2,
        )
    else:
        result["market_context"] = {
            "as_of": None, "regime": "UNAVAILABLE", "core_dca_multiplier": 1.0,
            "data_quality": None,
        }
    observation = observed_summary(conn, targets)
    result["broker_observation"] = observation
    authoritative_snapshot = bool(settings(cfg).get("position_snapshot_complete"))
    fully_reconciled = bool(
        observation["positions"]
        and observation["quantity_reconciliation_count"] == len(observation["positions"])
    )
    if observation["positions"] and not (authoritative_snapshot and fully_reconciled):
        result["nav_usd"] = None
        result["nav_basis"] = "UNKNOWN_BROKER_CASH_AND_UNSHOWN_HOLDINGS"
        for decision in result["decisions"]:
            decision["current_actual_pct"] = None
            decision["post_trade_pct"] = None
            decision["shadow_candidate"] = None
            decision["proposed_tranche_usd"] = 0.0
            decision["data_gaps"] = sorted(set(decision["data_gaps"])
                                           | {"broker_cash_or_unshown_positions_unreconciled"})
    elif authoritative_snapshot and fully_reconciled:
        result["nav_basis"] = "USER_APPROVED_POSITIONS_PLUS_MONTHLY_BUDGET"
        result["broker_observation"]["actual_target_weights_available"] = True
        # available_usd is the approved contribution budget, not a broker cash scrape.
        result["broker_observation"]["cash_balance_known"] = False
    result["price_coverage"] = {
        ticker: {"available": bool(quotes.get(ticker) and quotes[ticker].ok),
                 "source": quotes[ticker].source if quotes.get(ticker) else None,
                 "market_as_of": quotes[ticker].market_as_of if quotes.get(ticker) else None}
        for ticker in targets
    }
    for decision in result["decisions"]:
        ticker = str(decision.get("ticker") or "").upper()
        quote = quotes.get(ticker)
        if quote and quote.ok:
            decision["quote_source"] = quote.source
            decision["price_as_of"] = quote.market_as_of
        assessment = assessments.get(ticker) or {}
        selected_ids = {
            str(value) for value in assessment.get("validated_evidence_ids") or []
            if value
        }
        sources = []
        if selected_ids:
            try:
                for row in db.opportunity_evidence(conn, ticker, limit=250):
                    url = str(row.get("source_document") or "").strip()
                    if (row.get("evidence_id") in selected_ids
                            and url.lower().startswith(("https://", "http://"))
                            and url not in [source["url"] for source in sources]):
                        sources.append({
                            "url": url,
                            "label": {
                                "company_ir": "Official issuer",
                                "sec_filing": "SEC filing",
                            }.get(str(row.get("source_type") or ""), "Verified source"),
                            "timestamp": row.get("source_timestamp"),
                        })
                    if len(sources) >= 2:
                        break
            except Exception:
                sources = []
        for url in assessment.get("issuer_sources") or []:
            if (isinstance(url, str) and url.startswith("https://")
                    and url not in [source["url"] for source in sources]):
                sources.append({"url": url, "label": "official issuer",
                                "timestamp": assessment.get("holdings_as_of")})
        decision["notification_sources"] = sources
    result["proxy_price_coverage"] = {
        ticker: {"available": bool(quotes.get(ticker) and quotes[ticker].ok),
                 "source": quotes[ticker].source if quotes.get(ticker) else None,
                 "market_as_of": quotes[ticker].market_as_of if quotes.get(ticker) else None}
        for ticker in EXPOSURE_PROXIES
    }
    result["archived_legacy_holding_count"] = int(conn.execute(
        "SELECT COUNT(*) FROM holdings WHERE mode='core' AND quantity>0"
    ).fetchone()[0])
    if research_result is not None:
        result["research"] = research_result
    if available_usd:
        result["budget_basis"] = "APPROVED_MONTHLY_CONTRIBUTION_NOT_BROKER_FILL"
    from services import core_strategy_context
    result = core_strategy_context.constrain_result(conn, result)
    if persist:
        result["journal_qa_count"] = journal(conn, result)
    return result
