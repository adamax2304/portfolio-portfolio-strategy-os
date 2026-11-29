"""Create a new demo database or an empty owner account; never overwrite state."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.portfolio import account
from services import core_budget, core_ig_qs, core_intelligence, core_strategy_context, db


def initialize(path, *, mode="demo", monthly=500, initial=1000):
    path = Path(path)
    result = account(initial_capital=initial, monthly_contribution=monthly)
    context = json.loads((ROOT / "examples/portfolio_targets.json").read_text(encoding="utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb"):
        pass
    conn = db.connect(str(path))
    try:
        db.init_db(conn)
        core_intelligence.ensure_schema(conn)
        core_ig_qs.ensure_schema(conn)
        core_strategy_context.install(conn, context)
        now = datetime.now(timezone.utc).isoformat()
        if mode == "demo":
            with conn:
                for row in result["positions"]:
                    conn.execute("INSERT INTO core_ig_qs_ledger VALUES(?,?,?,?,?)",
                        (row["ticker"], row["illustrative_quantity"], row["synthetic_reference_price_usd"],
                         "SYNTHETIC_INITIAL_ALLOCATION_NOT_REAL", now))
                conn.execute("INSERT INTO settings(key,value,updated_at) VALUES(?,?,?)",
                    ("educational_demo_account", json.dumps(result), now))
        core_budget.set_remaining(conn, core_budget.month_of(), monthly,
            "EXAMPLE-FIRST-MONTH-PLANNING", source="EDUCATIONAL_PLANNING_DEFAULT_NOT_BROKER_CASH")
        assert conn.execute("SELECT COUNT(*) FROM holdings").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        return {"dataset": result["dataset"] if mode == "demo" else "NEW_OWNER_EMPTY_ACCOUNT",
            "initial_demo_capital_usd": initial if mode == "demo" else None,
            "monthly_planning_budget_usd": monthly, "synthetic_positions": 17 if mode == "demo" else 0,
            "actual_holdings": 0, "transactions": 0, "broker_verified": False,
            "account_admission": "PENDING_REAL_RECONCILIATION", "real_orders": 0,
            "paper_activated": False, "integrity": "ok"}
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-example-strategy", action="store_true", required=True)
    parser.add_argument("--mode", choices=("demo", "owner"), default="demo")
    parser.add_argument("--monthly-budget", type=float, default=500)
    parser.add_argument("--initial-capital", type=float, default=1000)
    parser.add_argument("--database", type=Path)
    args = parser.parse_args()
    target = args.database or ROOT / "data" / ("demo_portfolio.db" if args.mode == "demo" else "portfolio.db")
    try:
        result = initialize(target, mode=args.mode, monthly=args.monthly_budget, initial=args.initial_capital)
    except FileExistsError:
        parser.error("Database already exists; no account/history will be overwritten")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({"database": str(target), **result}, indent=2))


if __name__ == "__main__":
    main()
