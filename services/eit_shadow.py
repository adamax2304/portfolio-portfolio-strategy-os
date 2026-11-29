"""Point-in-time EIT audit and virtual accounting. Never touches a broker or CORE."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any


FILL_VERSION = "eit-next-observation-adverse-v1"
REQUIRED_SYNTHETIC = {
    "contract", "underlying", "mapping_verified_at", "tracking_verified_at",
    "specification", "funding", "dividend_method", "split_method",
    "merger_method", "special_distribution_method", "delisting_method",
    "trading_hours", "suspension_method", "liquidity_verified_at",
}


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)


def _at(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        point = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return point.replace(tzinfo=timezone.utc) if point.tzinfo is None else point.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def execution_gate(snapshot: dict[str, Any] | None, ticker: str,
                   now: datetime) -> tuple[bool, str]:
    """A research quote is not proof that an execution instrument is safe."""
    if not snapshot or snapshot.get("status") != "VERIFIED":
        return False, "EXECUTION_MAPPING_UNVERIFIED"
    if snapshot.get("underlying") != ticker:
        return False, "EXECUTION_UNDERLYING_MISMATCH"
    kind = snapshot.get("type")
    required = REQUIRED_SYNTHETIC if kind == "EQUITY_PERPETUAL" else {
        "underlying", "venue", "trading_hours", "liquidity_verified_at",
        "corporate_actions_verified_at",
    } if kind == "UNDERLYING_EQUITY" else set()
    if not required or any(snapshot.get(key) in (None, "", "UNKNOWN") for key in required):
        return False, "EXECUTION_SPEC_INCOMPLETE"
    for key in ("liquidity_verified_at", "mapping_verified_at", "tracking_verified_at",
                "corporate_actions_verified_at"):
        if key in required:
            stamp = _at(snapshot.get(key))
            if stamp is None or not 0 <= (now - stamp).total_seconds() <= 86400:
                return False, "EXECUTION_VERIFICATION_STALE"
    return True, "VERIFIED"


def freeze_decision(conn: Any, *, run_id: int, source: dict[str, Any],
                    validation: dict[str, Any] | None, regime: dict[str, Any],
                    eit_version: str, now: datetime) -> int:
    candidate = source.get("candidate") or {}
    screening = source.get("screening") or {}
    payload = {"source": source, "validation": validation, "regime": regime,
               "observed_at": now.isoformat()}
    fingerprint = hashlib.sha256(_dump((run_id, candidate.get("ticker"), payload)).encode()).hexdigest()
    conn.execute(
        """INSERT OR IGNORE INTO eit_decision_snapshots
           (run_id,ticker,source_candidate_id,source_run_id,observed_at,source_as_of,
            eit_version,ebd_version,payload_json,fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (run_id, candidate.get("ticker") or source["ticker"], candidate.get("candidate_id"),
         screening.get("run_id"), now.isoformat(), source.get("source_as_of"),
         eit_version, (candidate.get("candidate_pack") or {}).get("version"),
         _dump(payload), fingerprint),
    )
    return int(conn.execute(
        "SELECT id FROM eit_decision_snapshots WHERE fingerprint=?", (fingerprint,)
    ).fetchone()[0])


def signal_shadow(conn: Any, setup: Any, *, observed_at: datetime,
                  expected_entry: float, slippage_bps: float,
                  fill_rule_version: str = FILL_VERSION) -> None:
    conn.execute(
        """INSERT OR IGNORE INTO eit_shadow_positions
           (setup_id,status,signal_at,expected_entry,fill_rule_version,slippage_bps)
           VALUES (?,'PENDING_FILL',?,?,?,?)""",
        (setup["id"], observed_at.isoformat(), expected_entry, fill_rule_version,
         slippage_bps),
    )


def fill_on_next_observation(conn: Any, setup: Any, quote: Any,
                             observed_at: datetime, *, capital: float,
                             cash_available: float,
                             risk_cap_usd: float | None = None) -> str:
    from services import emerging_inflection_trading as eit

    row = conn.execute(
        "SELECT * FROM eit_shadow_positions WHERE setup_id=?", (setup["id"],)
    ).fetchone()
    if not row or row["status"] != "PENDING_FILL":
        return "NO_PENDING_SHADOW_FILL"
    if observed_at <= _at(row["signal_at"]):
        return "AWAITING_NEXT_OBSERVATION"
    fill = float(quote.price) * (1 + float(row["slippage_bps"]) / 10000)
    if fill > float(setup["no_chase_price"]) or fill <= float(setup["stop_price"]):
        changed = conn.execute(
            "UPDATE eit_shadow_positions SET status='CANCELLED',close_reason=? WHERE setup_id=? AND status='PENDING_FILL'",
            ("NO_CHASE_OR_INVALIDATION", setup["id"]),
        )
        return "SHADOW_FILL_CANCELLED" if changed.rowcount else "NO_PENDING_SHADOW_FILL"
    planned_risk = float(setup["planned_risk_usd"] or 0)
    if risk_cap_usd is not None:
        planned_risk = min(planned_risk, max(0.0, risk_cap_usd))
    quantity = min(float(setup["planned_quantity"] or 0),
                   planned_risk / (fill - float(setup["stop_price"]))
                   if fill > float(setup["stop_price"]) else 0,
                   max(0, cash_available) / fill)
    if quantity <= 0 or capital <= 0:
        return "SHADOW_CASH_OR_RISK_BLOCKED"
    risk = quantity * (fill - float(setup["stop_price"]))
    changed = conn.execute(
        """UPDATE eit_shadow_positions SET status='OPEN',filled_at=?,simulated_fill=?,
           quantity=?,initial_risk_usd=?,cash_used_usd=?,last_mark=?,last_mark_at=?
           WHERE setup_id=? AND status='PENDING_FILL'""",
        (observed_at.isoformat(), fill, quantity, risk, quantity * fill,
         float(quote.price), observed_at.isoformat(), setup["id"]),
    )
    if changed.rowcount != 1:
        return "NO_PENDING_SHADOW_FILL"
    conn.execute(
        """UPDATE eit_policy_trials SET status='OPEN',virtual_entry_at=?,
           virtual_entry_price=?,trail_stop=?
           WHERE setup_id=? AND status='ARMED'""",
        (observed_at.isoformat(), fill, setup["stop_price"], setup["id"]),
    )
    return "SHADOW_FILLED"


def sync_shadow_close(conn: Any, setup_id: int, now: datetime) -> bool:
    row = conn.execute(
        "SELECT status FROM eit_shadow_positions WHERE setup_id=?", (setup_id,)
    ).fetchone()
    if not row or row["status"] != "OPEN":
        return False
    trials = list(conn.execute(
        "SELECT policy,status,final_r FROM eit_policy_trials WHERE setup_id=?", (setup_id,)
    ))
    if len(trials) != 2 or any(row["status"] != "CLOSED" for row in trials):
        return False
    values = {row["policy"]: float(row["final_r"]) for row in trials}
    conn.execute(
        """UPDATE eit_shadow_positions SET status='CLOSED',closed_at=?,
           closed_r_a=?,closed_r_b=?,close_reason='POLICY_RESOLVED'
           WHERE setup_id=?""",
        (now.isoformat(), values["A"], values["B"], setup_id),
    )
    return True


def available_cash(conn: Any, capital: float) -> float:
    used = conn.execute(
        "SELECT COALESCE(SUM(cash_used_usd),0) FROM eit_shadow_positions WHERE status='OPEN'"
    ).fetchone()[0]
    realized = conn.execute(
        """SELECT COALESCE(SUM(closed_r_a*initial_risk_usd),0),
                  COALESCE(SUM(closed_r_b*initial_risk_usd),0)
           FROM eit_shadow_positions WHERE status='CLOSED'"""
    ).fetchone()
    return max(0.0, capital + min(float(realized[0]), float(realized[1]))
               - float(used or 0))


def portfolio_snapshot(conn: Any, *, capital: float, now: datetime,
                       source_health: str, persist: bool = False) -> dict[str, Any]:
    rows = list(conn.execute(
        """SELECT p.*,c.ticker,c.clusters_json FROM eit_shadow_positions p
           JOIN eit_setups s ON s.id=p.setup_id
           JOIN eit_candidates c ON c.id=s.candidate_id"""
    ))
    open_rows = [row for row in rows if row["status"] == "OPEN"]
    available = available_cash(conn, capital)
    heat: dict[str, float] = {}
    total_heat = 0.0
    for row in open_rows:
        risk_pct = float(row["initial_risk_usd"] or 0) / capital * 100 if capital else 0
        total_heat += risk_pct
        for cluster in json.loads(row["clusters_json"] or "[]"):
            heat[cluster] = heat.get(cluster, 0) + risk_pct
    trials = {(row["setup_id"], row["policy"]): row for row in conn.execute(
        "SELECT setup_id,policy,remaining_fraction,partial_realized_r FROM eit_policy_trials"
    )}
    cash = {}
    equity = {}
    for policy in ("A", "B"):
        settled = sum(float(row[f"closed_r_{policy.lower()}"] or 0)
                      * float(row["initial_risk_usd"] or 0)
                      for row in rows if row["status"] == "CLOSED")
        cash[policy] = capital + settled
        equity[policy] = capital + settled
        for row in open_rows:
            trial = trials.get((row["setup_id"], policy))
            remaining = float(trial["remaining_fraction"]) if trial else 1.0
            partial = float(trial["partial_realized_r"]) if trial else 0.0
            entry = float(row["simulated_fill"])
            mark = float(row["last_mark"] or entry)
            quantity = float(row["quantity"])
            risk = float(row["initial_risk_usd"])
            cash[policy] += partial * risk - remaining * quantity * entry
            equity[policy] += partial * risk + remaining * quantity * (mark - entry)
    historic = list(conn.execute("SELECT equity_a_usd,equity_b_usd FROM eit_shadow_equity"))
    peaks = {"A": max([capital, equity["A"]] + [float(row[0]) for row in historic]),
             "B": max([capital, equity["B"]] + [float(row[1]) for row in historic])}
    drawdown = {policy: (equity[policy] / peaks[policy] - 1) * 100
                for policy in ("A", "B")}
    result = {"starting_capital_usd": capital, "available_cash_usd": available,
              "cash_a_usd": round(cash["A"], 2), "cash_b_usd": round(cash["B"], 2),
              "planned_positions": sum(row["status"] == "PENDING_FILL" for row in rows),
              "shadow_open": len(open_rows), "closed": sum(row["status"] == "CLOSED" for row in rows),
              "current_heat_pct": round(total_heat, 4),
              "cluster_heat_pct": {key: round(value, 4) for key, value in heat.items()},
              "equity_a_usd": round(equity["A"], 2), "equity_b_usd": round(equity["B"], 2),
              "drawdown_a_pct": round(drawdown["A"], 4),
              "drawdown_b_pct": round(drawdown["B"], 4),
              "source_health": source_health, "real_capital_reserved": 0}
    if persist:
        conn.execute(
            """INSERT OR IGNORE INTO eit_shadow_equity
               (as_of,cash_a_usd,cash_b_usd,equity_a_usd,equity_b_usd,
                drawdown_a_pct,drawdown_b_pct,source_health,details_json)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (now.isoformat(), cash["A"], cash["B"],
             equity["A"], equity["B"], drawdown["A"], drawdown["B"],
             source_health, _dump(result)),
        )
    return result
