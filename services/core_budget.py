"""User-confirmed planning budget, not broker cash; atomic manual reconciliation."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo

from services import core_ig_qs

LOCAL = ZoneInfo("Asia/Nicosia")


def stamp(now=None):
    return (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")


def month_of(now=None):
    return (now or datetime.now(timezone.utc)).astimezone(LOCAL).strftime("%Y-%m")


def cents(value, *, positive=False):
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Invalid dollar amount") from exc
    if not amount.is_finite() or amount < 0 or amount != amount.quantize(Decimal(".01")):
        raise ValueError("Use a finite nonnegative dollar amount with at most two decimals")
    if positive and amount <= 0:
        raise ValueError("Amount must be positive")
    return int(amount * 100)


def ensure_schema(conn):
    core_ig_qs.ensure_schema(conn)
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='core_budget_events'").fetchone():
        if not all(conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone()
                   for table in ('core_recommendation_reviews', 'core_telegram_invalidations')):
            if conn.in_transaction:
                raise RuntimeError("Recommendation safety migration requires a clean connection")
            conn.executescript("""
              CREATE TABLE IF NOT EXISTS core_recommendation_reviews(
                id INTEGER PRIMARY KEY AUTOINCREMENT,recommendation_id TEXT NOT NULL,
                checked_at TEXT NOT NULL,status TEXT NOT NULL,details_json TEXT NOT NULL);
              CREATE TABLE IF NOT EXISTS core_telegram_invalidations(
                recommendation_id TEXT PRIMARY KEY,created_at TEXT NOT NULL,reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',attempts INTEGER NOT NULL DEFAULT 0,
                last_attempt_at TEXT,error TEXT);
            """)
        return
    if conn.in_transaction:
        raise RuntimeError("Budget schema requires a clean connection")
    conn.executescript("""
      CREATE TABLE core_budget_months(
        month TEXT PRIMARY KEY,currency TEXT NOT NULL,confirmed_at TEXT NOT NULL,
        source TEXT NOT NULL,legacy_fill_cutoff TEXT);
      CREATE TABLE core_budget_events(
        operation_id TEXT PRIMARY KEY,month TEXT NOT NULL,kind TEXT NOT NULL,
        delta_cents INTEGER NOT NULL,created_at TEXT NOT NULL,payload_json TEXT NOT NULL);
      CREATE TABLE core_budget_recommendations(
        id TEXT PRIMARY KEY,month TEXT NOT NULL,ticker TEXT NOT NULL,
        amount_cents INTEGER NOT NULL,status TEXT NOT NULL,created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL,decision_json TEXT NOT NULL);
      CREATE TABLE core_budget_purchases(
        id TEXT PRIMARY KEY,month TEXT NOT NULL,ticker TEXT NOT NULL,
        execution_key TEXT NOT NULL UNIQUE,amount_cents INTEGER NOT NULL,
        fee_cents INTEGER NOT NULL,price REAL NOT NULL,quantity REAL NOT NULL,
        execution_date TEXT NOT NULL,recommendation_id TEXT,recorded_at TEXT NOT NULL,
        corrected_from TEXT,source_json TEXT NOT NULL);
      CREATE TABLE core_budget_month_notices(month TEXT PRIMARY KEY,created_at TEXT NOT NULL);
    """)
    ensure_schema(conn)


def configured(conn):
    exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name='core_budget_months'").fetchone()
    return bool(exists and conn.execute("SELECT 1 FROM core_budget_months LIMIT 1").fetchone())


def _balance(conn, month):
    return int(conn.execute("SELECT COALESCE(SUM(delta_cents),0) FROM core_budget_events WHERE month=?",
                            (month,)).fetchone()[0])


def _expire(conn, now):
    expired = conn.execute("SELECT id,month FROM core_budget_recommendations WHERE status='PENDING' AND expires_at<=?", (stamp(now),)).fetchall()
    for row in expired:
        conn.execute("INSERT OR IGNORE INTO core_budget_events VALUES(?,?,?,?,?,?)",
                     ("EXPIRE:" + row["id"], row["month"], "RECOMMENDATION_EXPIRED", 0, stamp(now), json.dumps({"recommendation_id": row["id"]})))
        conn.execute("INSERT OR IGNORE INTO core_telegram_invalidations(recommendation_id,created_at,reason) VALUES(?,?,?)",
                     (row["id"], stamp(now), "EXPIRED"))
    conn.execute("UPDATE core_budget_recommendations SET status='EXPIRED' WHERE status='PENDING' AND expires_at<=?",
                 (stamp(now),))


def status(conn, *, month=None, now=None):
    ensure_schema(conn)
    current = now or datetime.now(timezone.utc)
    month = month or month_of(current)
    row = conn.execute("SELECT * FROM core_budget_months WHERE month=?", (month,)).fetchone()
    balance = _balance(conn, month)
    pending = int(conn.execute("SELECT COALESCE(SUM(amount_cents),0) FROM core_budget_recommendations "
                              "WHERE month=? AND status='PENDING' AND expires_at>?", (month, stamp(current))).fetchone()[0])
    spent = -int(conn.execute("SELECT COALESCE(SUM(delta_cents),0) FROM core_budget_events "
                              "WHERE month=? AND kind IN ('PURCHASE','PURCHASE_CORRECTION')", (month,)).fetchone()[0])
    added = int(conn.execute("SELECT COALESCE(SUM(delta_cents),0) FROM core_budget_events "
                            "WHERE month=? AND kind='ADD_CONTRIBUTION'", (month,)).fetchone()[0])
    return {"month": month, "currency": "USD", "status": "CONFIRMED" if row else "NEEDS_USER_CONFIRMATION",
            "basis": "USER_CONFIRMED_CONTRIBUTION_BUDGET", "broker_cash_verified": False,
            "confirmed_remaining_usd": balance / 100, "pending_recommendations_usd": pending / 100,
            "uncommitted_usd": max(balance - pending, 0) / 100,
            "remaining_usd": max(balance - pending, 0) / 100,
            "approved_usd": (balance + spent) / 100, "reconciled_spent_usd": spent / 100,
            "confirmed_additional_contributions_usd": added / 100,
            "last_user_confirmation_at": row["confirmed_at"] if row else None,
            "automatic_rollover": False}


def _atomic(conn, fn):
    from services.core_intelligence import write
    return write(conn, fn)


def confirm_cash(conn, amount, operation_id, *, source, positions_complete, now=None):
    """A dated user cash observation, not a deposit or contribution increase."""
    ensure_schema(conn)
    value = cents(amount)
    if not operation_id or not source or positions_complete is not True:
        raise ValueError("Explicit cash and complete CORE-position confirmation required")
    payload = {"cash_cents": value, "source": source, "positions_complete": True,
               "scope": "CORE", "basis": "USER_CONFIRMED", "broker_api_verified": False}
    def action(c):
        old = c.execute("SELECT kind,payload_json FROM core_budget_events WHERE operation_id=?",
                        (operation_id,)).fetchone()
        if old:
            if old["kind"] != "CASH_OBSERVATION" or json.loads(old["payload_json"]) != payload:
                raise ValueError("Cash observation ID already used for different details")
            return
        c.execute("INSERT INTO core_budget_events VALUES(?,?,?,?,?,?)",
                  (operation_id, month_of(now), "CASH_OBSERVATION", 0, stamp(now), json.dumps(payload)))
    _atomic(conn, action)
    return cash_snapshot(conn, now=now)


def cash_snapshot(conn, *, now=None):
    """Roll forward reported cash; a planning-budget change is not a deposit."""
    if not configured(conn):
        return None
    current = now or datetime.now(timezone.utc)
    row = conn.execute("SELECT rowid,* FROM core_budget_events WHERE kind='CASH_OBSERVATION' "
                       "AND created_at<=? ORDER BY rowid DESC LIMIT 1", (stamp(current),)).fetchone()
    if not row:
        return None
    payload = json.loads(row["payload_json"])
    try:
        point = datetime.fromisoformat(row["created_at"])
        if point.tzinfo is None:
            point = point.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None
    if not 0 <= (current - point).total_seconds() <= 7 * 86400:
        return None
    if payload.get("scope") != "CORE" or payload.get("positions_complete") is not True:
        return None
    delta = 0
    events = conn.execute("SELECT operation_id,delta_cents FROM core_budget_events "
                          "WHERE rowid>? AND created_at<=? AND kind IN ('PURCHASE','PURCHASE_CORRECTION')",
                          (row["rowid"], stamp(current))).fetchall()
    for event in events:
        purchase = conn.execute('SELECT id,corrected_from FROM core_budget_purchases WHERE id=?',
                                (event['operation_id'],)).fetchone()
        for _ in range(64):
            if not purchase or not purchase['corrected_from']:
                break
            purchase = conn.execute('SELECT id,corrected_from FROM core_budget_purchases WHERE id=?',
                                    (purchase['corrected_from'],)).fetchone()
        if not purchase or purchase['corrected_from']:
            raise ValueError('Cannot reconcile cash against purchase correction history')
        original = conn.execute('SELECT rowid FROM core_budget_events WHERE operation_id=?', (purchase['id'],)).fetchone()
        if original and original['rowid'] > row['rowid']:
            delta += event['delta_cents']
    balance = payload["cash_cents"] + delta
    if balance < 0:
        raise ValueError('Confirmed CORE cash rollforward is negative; reconcile cash before new recommendations')
    return {"cash_usd": balance / 100, "as_of": row["created_at"],
            "observation_id": row["operation_id"], "basis": "USER_CONFIRMED_CORE_ACCOUNT",
            "positions_complete": True, "broker_api_verified": False,
            "rollforward_purchase_delta_usd": int(delta) / 100}


def _identity(month):
    if len(month) != 7:
        raise ValueError("Budget month must be YYYY-MM")
    datetime.strptime(month, "%Y-%m")


def set_remaining(conn, month, amount, operation_id, *, source, now=None):
    ensure_schema(conn); _identity(month)
    target = cents(amount)
    if not operation_id or not source:
        raise ValueError("User confirmation and idempotency ID required")
    def action(c):
        existing = c.execute("SELECT payload_json FROM core_budget_events WHERE operation_id=?", (operation_id,)).fetchone()
        if existing:
            payload = json.loads(existing[0])
            if payload.get("target_cents") != target or payload.get("month") != month:
                raise ValueError("Operation ID already used for different budget details")
            return
        _expire(c, now)
        reserved = c.execute("SELECT COALESCE(SUM(amount_cents),0) FROM core_budget_recommendations "
                             "WHERE month=? AND status='PENDING'", (month,)).fetchone()[0]
        if target < reserved:
            raise ValueError("Cancel pending recommendations before reducing budget below earmarks")
        cutoff = c.execute("SELECT MAX(recorded_at) FROM core_ig_qs_manual_fills").fetchone()[0]
        c.execute("INSERT INTO core_budget_months VALUES(?,?,?,?,?) ON CONFLICT(month) DO UPDATE SET "
                  "confirmed_at=excluded.confirmed_at,source=excluded.source",
                  (month, "USD", stamp(now), source, cutoff))
        c.execute("INSERT INTO core_budget_events VALUES(?,?,?,?,?,?)",
                  (operation_id, month, "SET_REMAINING", target - _balance(c, month), stamp(now),
                   json.dumps({"target_cents": target, "month": month, "source": source,
                               "interpretation": "authoritative remaining allocation, not a deposit"})))
    _atomic(conn, action)
    return status(conn, month=month, now=now)


def add_contribution(conn, amount, operation_id, *, month=None, source, now=None):
    ensure_schema(conn); month = month or month_of(now)
    value = cents(amount, positive=True)
    def action(c):
        if not c.execute("SELECT 1 FROM core_budget_months WHERE month=?", (month,)).fetchone():
            raise ValueError("Confirm this month's baseline with /core_budget set first")
        old = c.execute("SELECT month,delta_cents FROM core_budget_events WHERE operation_id=?", (operation_id,)).fetchone()
        if old:
            if old["month"] != month or old["delta_cents"] != value:
                raise ValueError("Operation ID already used")
            return
        c.execute("INSERT INTO core_budget_events VALUES(?,?,?,?,?,?)",
                  (operation_id, month, "ADD_CONTRIBUTION", value, stamp(now), json.dumps({"source": source})))
        c.execute("UPDATE core_budget_months SET confirmed_at=?,source=? WHERE month=?", (stamp(now), source, month))
    _atomic(conn, action)
    return status(conn, month=month, now=now)


def reserve(conn, recommendation_id, decision, *, now=None):
    from services import core_strategy_context
    if core_strategy_context.blocked(conn, now=now):
        raise ValueError(core_strategy_context.block_reason(conn, now=now))
    context = core_strategy_context.current(conn)
    if context and (decision.get("core_strategy_context_sha256") != core_strategy_context.fingerprint(context)
                    or decision.get("ticker") not in context["confirmed_instrument_weights_pct"]
                    or decision.get("strategic_target_pct") != context["confirmed_instrument_weights_pct"].get(decision.get("ticker"))
                    or decision.get("policy_version") != "CORE-INTELLIGENCE-v1.0"):
        raise ValueError("Current CORE calculation proof required before reservation")
    ensure_schema(conn)
    current = now or datetime.now(timezone.utc); month = month_of(current)
    value = cents(decision.get("proposed_tranche_usd", 0), positive=True)
    if decision.get("action") not in core_ig_qs.ADD_ACTIONS or decision.get("blocking_data_gaps"):
        raise ValueError("Only an eligible deterministic accumulation decision may be earmarked")
    def action(c):
        if context and core_strategy_context.blocked(c, now=current):
            raise ValueError("Account changed before reservation; recalculate")
        _expire(c, current)
        old = c.execute("SELECT * FROM core_budget_recommendations WHERE id=?", (recommendation_id,)).fetchone()
        if old:
            if old["ticker"] != decision["ticker"] or old["amount_cents"] != value:
                raise ValueError("Recommendation ID reused with different details")
            return old["status"] == "PENDING"
        budget = status(c, month=month, now=current)
        if budget["status"] != "CONFIRMED" or value > cents(budget["uncommitted_usd"]):
            return False
        c.execute("INSERT INTO core_budget_recommendations VALUES(?,?,?,?,?,?,?,?)",
                  (recommendation_id, month, decision["ticker"], value, "PENDING", stamp(current),
                   stamp(current + timedelta(hours=48)), json.dumps(decision, default=str)))
        return True
    return _atomic(conn, action)


def cancel(conn, recommendation_id, *, reason="USER_SKIP", now=None, revoked=False):
    ensure_schema(conn)
    def action(c):
        row = c.execute("SELECT month,status FROM core_budget_recommendations WHERE id=?", (recommendation_id,)).fetchone()
        if not row:
            raise ValueError("Unknown recommendation ID")
        if row and row["status"] == "PENDING":
            c.execute("INSERT OR IGNORE INTO core_budget_events VALUES(?,?,?,?,?,?)",
                      ("CANCEL:" + recommendation_id, row["month"], "RECOMMENDATION_CANCELLED", 0, stamp(now), json.dumps({"reason": reason, "recommendation_id": recommendation_id})))
            c.execute("INSERT OR IGNORE INTO core_telegram_invalidations(recommendation_id,created_at,reason) VALUES(?,?,?)",
                       (recommendation_id, stamp(now), reason))
        c.execute("UPDATE core_budget_recommendations SET status=? WHERE id=? AND status='PENDING'",
                  ("EXPIRED" if reason == "EXPIRED" else "REVOKED" if revoked else "CANCELLED", recommendation_id))
    _atomic(conn, action)
    return status(conn, now=now)


def cancel_ticker(conn, ticker, *, except_id=None):
    ensure_schema(conn)
    rows = conn.execute("SELECT id FROM core_budget_recommendations WHERE ticker=? AND status='PENDING' AND id<>?", (ticker, except_id or "")).fetchall()
    for row in rows:
        cancel(conn, row["id"], reason="CURRENT_DECISION_CHANGED")


def confirm_purchase(cfg, conn, ticker, amount, price, execution_date, operation_id, *,
                     fees=None, quantity=None, recommendation_id=None, trade_reference=None,
                     correction_of=None, now=None, provisional=False, strict_recommendation=False,
                     expected_state=None):
    cfg = core_ig_qs.current_config(cfg, conn)
    ensure_schema(conn)
    if not operation_id:
        raise ValueError("Confirmation operation ID is required")
    symbol = ticker.upper()
    if symbol not in core_ig_qs.validate(cfg) and symbol not in core_ig_qs.EXPOSURE_PROXIES:
        raise ValueError("Ticker is not in the approved CORE universe or an explicit proxy")
    principal, fee = cents(amount, positive=True), cents(0 if fees is None else fees)
    price = float(price)
    if not math.isfinite(float(price)) or price <= 0:
        raise ValueError("Actual execution price must be positive")
    day = datetime.strptime(execution_date, "%Y-%m-%d").date()
    if day > (now or datetime.now(timezone.utc)).astimezone(LOCAL).date():
        raise ValueError("A future planned execution is not a confirmed purchase")
    month = day.strftime("%Y-%m")
    qty = float(quantity) if quantity is not None else principal / 100 / float(price)
    if not math.isfinite(qty) or qty <= 0 or abs(qty * price - principal / 100) > max(.02, principal / 100 * .002):
        raise ValueError("Reported quantity, price and principal do not reconcile")
    key = hashlib.sha256(json.dumps([symbol, principal, fee, price, qty, execution_date,
                                    trade_reference or recommendation_id or "MANUAL", correction_of], default=str).encode()).hexdigest()
    payload = {"basis": "USER_CONFIRMED", "broker_verified": False, "execution_date_precision": "DATE_ONLY",
               "amount_usd": principal / 100, "fees_usd": fee / 100, "quantity": qty,
               "fee_status": "NOT_REPORTED" if fees is None else "USER_REPORTED",
               "quantity_basis": "USER_REPORTED" if quantity is not None else "REPORTED_PRINCIPAL_DIVIDED_BY_REPORTED_PRICE",
               "price": price, "execution_date": execution_date, "trade_reference": trade_reference}
    payload.update({"provisional": bool(provisional),
                    "price_status": "REFERENCE_ESTIMATE" if provisional else "USER_REPORTED_ACTUAL",
                    "execution_date_precision": "DECLARATION_DATE_NOT_BROKER_EXECUTION" if provisional else "DATE_ONLY"})
    if provisional:
        payload["basis"] = "USER_CONFIRMED_PURCHASE_WITH_ESTIMATED_EXECUTION_PRICE"
        payload["quantity_basis"] = "PROVISIONAL_REFERENCE_PRICE"
    def action(c):
        old = c.execute("SELECT * FROM core_budget_purchases WHERE id=? OR execution_key=?",
                        (operation_id, key)).fetchone()
        if old:
            if old["execution_key"] != key:
                raise ValueError("Confirmation ID reused for a different execution")
            return {"purchase_id": old["id"], "duplicate": True}
        if not c.execute("SELECT 1 FROM core_budget_months WHERE month=?", (month,)).fetchone():
            raise ValueError("Confirm the execution month's planning budget first")
        previous = c.execute("SELECT * FROM core_budget_purchases WHERE id=?", (correction_of,)).fetchone() if correction_of else None
        if correction_of and (not previous or previous["ticker"] != symbol or previous["month"] != month):
            raise ValueError("Correction must identify this ticker's original purchase in the same month")
        if previous and c.execute("SELECT 1 FROM core_budget_purchases WHERE corrected_from=?", (correction_of,)).fetchone():
            raise ValueError("Correct the latest correction ID, not an already superseded purchase")
        rec = c.execute("SELECT * FROM core_budget_recommendations WHERE id=?", (recommendation_id,)).fetchone() if recommendation_id else None
        if recommendation_id and (not rec or rec["ticker"] != symbol or rec["month"] != month):
            raise ValueError("Recommendation does not match this execution")
        if strict_recommendation and (not rec or rec["status"] != "PENDING" or rec["expires_at"] <= stamp(now)):
            raise ValueError("Recommendation canceled, expired or already confirmed; use explicit manual reconciliation")
        if strict_recommendation:
            from services import core_intelligence as ci
            if not expected_state or ci.recommendation_state_hash(cfg, c) != expected_state:
                raise ValueError("Portfolio/evidence changed during confirmation; retry the current recommendation")
        if rec and rec["status"] == "CONFIRMED":
            raise ValueError("Recommendation already confirmed; use /core_correct for a correction or /core_bought with a distinct trade reference")
        old_expense = (previous["amount_cents"] + previous["fee_cents"]) if previous else 0
        expense_delta = principal + fee - old_expense
        if expense_delta > _balance(c, month):
            raise ValueError("Actual expense exceeds confirmed planning budget; explicitly adjust it first")
        delta_qty = qty - (previous["quantity"] if previous else 0)
        previous_provisional = bool(previous and json.loads(previous["source_json"]).get("provisional"))
        ledger_delta_qty = 0 if provisional else qty - (previous["quantity"] if previous and not previous_provisional else 0)
        ledger_delta_cost = 0 if provisional else (principal + fee - (old_expense if previous and not previous_provisional else 0)) / 100
        from services import core_strategy_context
        if previous and core_strategy_context.absorbed_purchase(c, previous["id"]):
            # The later full broker snapshot already includes this historical lot.
            ledger_delta_qty = 0
            ledger_delta_cost = 0
        old_position = c.execute("SELECT quantity,avg_price FROM core_ig_qs_ledger WHERE ticker=?", (symbol,)).fetchone()
        new_qty = (old_position["quantity"] if old_position else 0) + ledger_delta_qty
        new_cost = (old_position["quantity"] * old_position["avg_price"] if old_position else 0) + ledger_delta_cost
        if new_qty < -1e-10 or new_cost < -.01:
            raise ValueError("Correction conflicts with current holdings; manual reconciliation required")
        c.execute("INSERT INTO core_budget_purchases VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (operation_id, month, symbol, key, principal, fee, price, qty, execution_date,
                   recommendation_id, stamp(now), correction_of, json.dumps(payload)))
        # Existing canonical CORE ledger and manual-fill trail; no legacy broker transaction is rewritten.
        if not provisional:
            c.execute("INSERT INTO core_ig_qs_ledger VALUES(?,?,?,?,?) ON CONFLICT(ticker) DO UPDATE SET "
                      "quantity=excluded.quantity,avg_price=excluded.avg_price,source=excluded.source,reconciled_at=excluded.reconciled_at",
                      (symbol, max(0, new_qty), new_cost / new_qty if new_qty > 0 else 0, "USER_CONFIRMED:" + operation_id, stamp(now)))
        result = {"ticker": symbol, "quantity_delta": delta_qty,
                  "estimated_purchase_cost_usd": expense_delta / 100,
                  "purchase_id": operation_id, "duplicate": False,
                  "confirmed_ledger_quantity_delta": ledger_delta_qty, **payload}
        c.execute("INSERT INTO core_ig_qs_manual_fills VALUES(?,?,?,?)", (operation_id, symbol, stamp(now), json.dumps(result)))
        c.execute("INSERT INTO core_ig_qs_purchase_reconciliations "
                  "(strategy_id,month,reconciled_at,ticker,quantity_delta,estimated_cost_usd,source,fingerprint) VALUES(?,?,?,?,?,?,?,?)",
                  (core_ig_qs.STRATEGY_ID, month, stamp(now), symbol, delta_qty, expense_delta / 100,
                   "USER_CONFIRMED:" + operation_id, key))
        c.execute("INSERT INTO core_budget_events VALUES(?,?,?,?,?,?)",
                  (operation_id, month, "PURCHASE_CORRECTION" if previous else "PURCHASE",
                   -expense_delta, stamp(now), json.dumps(payload)))
        if rec:
            c.execute("UPDATE core_budget_recommendations SET status='CONFIRMED' WHERE id=?", (recommendation_id,))
        # Other jointly budgeted recommendations remain confirmable. The next
        # allocation cycle cancels any whose thesis/risk admission has changed.
        return result
    result = _atomic(conn, action)
    result["monthly_budget"] = status(conn, month=month, now=now)
    return result


def latest_purchase(conn, purchase_id):
    row = conn.execute("SELECT * FROM core_budget_purchases WHERE id=?", (purchase_id,)).fetchone()
    for _ in range(64):
        if not row:
            raise ValueError("Unknown purchase")
        child = conn.execute("SELECT * FROM core_budget_purchases WHERE corrected_from=?", (row["id"],)).fetchone()
        if not child:
            return dict(row)
        row = child
    raise ValueError("Correction chain exceeds safety limit")


def one_click_purchase(cfg, conn, recommendation_id, *, now=None):
    """Authenticated caller declares a manual purchase; no broker execution inferred."""
    ensure_schema(conn)
    old = conn.execute("SELECT id FROM core_budget_purchases WHERE recommendation_id=? AND corrected_from IS NULL",
                       (recommendation_id,)).fetchone()
    if old:
        purchase = latest_purchase(conn, old[0])
        return {"purchase_id": purchase["id"], "duplicate": True, "ticker": purchase["ticker"],
                **json.loads(purchase["source_json"]), "monthly_budget": status(conn, month=purchase["month"], now=now)}
    rec = conn.execute("SELECT * FROM core_budget_recommendations WHERE id=?", (recommendation_id,)).fetchone()
    if not rec:
        raise ValueError("Unknown recommendation")
    if rec['status'] != 'PENDING' or rec['expires_at'] <= stamp(now):
        raise ValueError("Recommendation canceled, expired or already confirmed; use explicit manual reconciliation")
    from services import core_intelligence as ci
    try:
        expected_state = ci.prepare_recommendation_confirmation(cfg, conn, recommendation_id, now=now)
    except ValueError:
        if conn.execute('SELECT 1 FROM core_budget_purchases WHERE recommendation_id=? AND corrected_from IS NULL',
                        (recommendation_id,)).fetchone():
            return one_click_purchase(cfg, conn, recommendation_id, now=now)
        raise
    decision = json.loads(rec["decision_json"])
    price = decision.get("price")
    if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
        raise ValueError("A verified recommendation reference price is required")
    return confirm_purchase(cfg, conn, rec["ticker"], rec["amount_cents"] / 100, price,
        (now or datetime.now(timezone.utc)).astimezone(LOCAL).date().isoformat(), "CORE-TAP:" + recommendation_id,
        recommendation_id=recommendation_id, now=now, provisional=True, strict_recommendation=True,
        expected_state=expected_state)


def position_view(conn, *, conservative=False):
    """Derived user-confirmed view; provisional lots never overwrite verified base rows."""
    ensure_schema(conn)
    rows = {r["ticker"]: dict(r) for r in conn.execute("SELECT * FROM core_ig_qs_ledger")}
    from services import core_strategy_context
    context = core_strategy_context.current(conn)
    record = core_strategy_context.reconciliation_record(conn) if context else None
    if context:
        if record is None:
            return {}
        rows = {t: r for t, r in rows.items() if t in record["position_quantities"]}
    purchases = conn.execute("SELECT * FROM core_budget_purchases WHERE id NOT IN "
        "(SELECT corrected_from FROM core_budget_purchases WHERE corrected_from IS NOT NULL)").fetchall()
    for purchase in purchases:
        if record and core_strategy_context.absorbed_purchase(conn, purchase["id"]):
            continue
        if not json.loads(purchase["source_json"]).get("provisional"):
            continue
        ticker = purchase["ticker"]
        row = rows.setdefault(ticker, {"ticker": ticker, "quantity": 0.0, "avg_price": 0.0, "source": "USER_CONFIRMED_ESTIMATE"})
        base_qty = float(row["quantity"])
        added = purchase["quantity"] / .9 if conservative else purchase["quantity"]
        cost = base_qty * float(row.get("avg_price") or 0) + (purchase["amount_cents"] + purchase["fee_cents"]) / 100
        row["quantity"] = base_qty + added
        row["avg_price"] = cost / row["quantity"]
        row["provisional_quantity"] = row.get("provisional_quantity", 0) + purchase["quantity"]
        row["quantity_status"] = "INCLUDES_USER_CONFIRMED_REFERENCE_ESTIMATES"
        row["risk_quantity_basis"] = "REFERENCE_PRICE_MINUS_10PCT_BOUND" if conservative else "PLANNING_VIEW"
    return rows


def render_status(budget):
    return (f"CORE budget {budget['month']} | USD | {budget['status']}\n"
            f"User-confirmed remaining: ${budget['confirmed_remaining_usd']:.2f}\n"
            f"Pending recommendations: ${budget['pending_recommendations_usd']:.2f}\n"
            f"Uncommitted: ${budget['uncommitted_usd']:.2f}\n"
            "Planning budget, NOT broker-verified cash. No automatic rollover.")


def render_portfolio(cfg, conn):
    """Cheap current Telegram view; no quote/model call or estimated import."""
    from services import core_strategy_context
    context = core_strategy_context.current(conn)
    if context:
        account = core_strategy_context.account_status(conn)
        if not account["ready"]:
            photo = core_strategy_context.observation(conn) or {}
            values = photo.get("market_values_usd") or {}
            budget = status(conn)
            return ("CORE | текущий пользовательский снимок\n"
                    "Количество долей и кэш пока не сверены. Старые количества не используются.\n"
                    + "\n".join(f"{ticker}: ${value:.2f} по снимку; количество не подтверждено" for ticker, value in values.items())
                    + f"\nИтого по снимку: ${sum(values.values()):.2f}, не текущий NAV."
                    + f"\nПлановый бюджет: ${budget['confirmed_remaining_usd']:.2f}, не деньги у брокера."
                    + "\nОценки количества из стоимости/цены не являются подтверждёнными позициями.")
        rows = position_view(conn)
        return ("CORE | пользовательская сверка; не независимое подтверждение брокера\n"
                + "\n".join(f"{t}: {r['quantity']:.8f} доли" + (" [предварительная оценка новой покупки]" if r.get('provisional_quantity') else "")
                            for t, r in sorted(rows.items()) if r['quantity'] > 0)
                + f"\nДенежный остаток по пользовательским данным: ${account['cash']['cash_usd']:.2f}."
                + "\nСебестоимость не выдумывается. Сделки выполняются вручную.")
    rows = position_view(conn)
    return "CORE: пользовательский учет; NAV и деньги у брокера НЕ ПОДТВЕРЖДЕНЫ.\n" + "\n".join(
        f"{t}: {r['quantity']:.8f} акции; средняя учтенная стоимость ${r['avg_price']:.2f}"
        + (" [включает предварительное количество по цене рекомендации]" if r.get('provisional_quantity') else "")
        for t, r in sorted(rows.items()) if r['quantity'] > 0)


def queue_month_end_notice(conn, *, now=None):
    """Ask once; never transfer or reset a balance automatically."""
    ensure_schema(conn)
    from services import core_intelligence as ci
    ci.ensure_schema(conn)
    current = now or datetime.now(timezone.utc)
    local = current.astimezone(LOCAL)
    latest = conn.execute("SELECT month FROM core_budget_months WHERE month<=? ORDER BY month DESC LIMIT 1", (month_of(current),)).fetchone()
    if not latest:
        return False
    month = latest["month"]
    next_weekday = local + timedelta(days=3 if local.weekday() == 4 else 1)
    if month == month_of(current) and (local + timedelta(days=1)).month == local.month and next_weekday.month == local.month:
        return False
    def action(c):
        if c.execute("SELECT 1 FROM core_budget_month_notices WHERE month=?", (month,)).fetchone():
            return False
        remaining = _balance(c, month) / 100
        identity = "CORE_BUDGET_MONTH_END:" + month
        message = (f"CORE budget {month}: ${remaining:.2f} unspent planning budget.\n"
                   "Should it carry to next month? Nothing is transferred/reset automatically.\n"
                   "Confirm the next month's remaining allocation with /core_budget set AMOUNT month=YYYY-MM.\n"
                   "This is not broker-verified cash.")
        c.execute("INSERT INTO core_budget_month_notices VALUES(?,?)", (month, stamp(current)))
        c.execute("INSERT OR IGNORE INTO core_intelligence_notifications "
                  "(delivery_id,ticker,created_at,state_signature,status,message) VALUES(?,?,?,?,?,?)",
                  (identity, "__BUDGET__", stamp(current), identity, "PENDING", message))
        return True
    return _atomic(conn, action)
