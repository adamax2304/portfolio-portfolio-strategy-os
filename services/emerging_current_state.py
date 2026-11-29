"""Canonical, point-in-time EBD state for downstream research consumers."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from services import db


def _at(value: Any) -> datetime | None:
    try:
        point = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return point.replace(tzinfo=timezone.utc) if point.tzinfo is None else point.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def get_current_ebd_candidate_state(conn: Any, ticker: str, *,
                                    now: datetime | None = None,
                                    max_age_days: int = 14) -> dict[str, Any]:
    """A later authoritative DROP supersedes a persisted older WATCH.

    Run summaries contain eligibility failures that EBD intentionally does not
    store as candidate rows. A triage WATCH cannot clear a full-run DROP.
    """
    point = now or datetime.now(timezone.utc)
    point = point.astimezone(timezone.utc)
    symbol = ticker.upper()
    candidate = db.emerging_candidate(conn, symbol)
    if candidate and (_at(candidate.get("updated_at")) or point) > point:
        candidate = None
    business = conn.execute(
        "SELECT * FROM business_change_state WHERE ticker=?", (symbol,)
    ).fetchone()
    business = (dict(business) if business and
                (_at(business["updated_at"]) or point) <= point else None)
    selected = None
    for run in conn.execute(
        """SELECT id,stage,as_of,status,stats_json FROM emerging_discovery_runs
           WHERE dry_run=0 AND as_of<=? ORDER BY as_of DESC,id DESC LIMIT 150""",
        (point.isoformat(),),
    ):
        if run["status"] not in {"ok", "degraded"}:
            continue
        decisions = (json.loads(run["stats_json"] or "{}")
                     .get("candidate_decisions") or [])
        match = next((row for row in decisions
                      if str(row.get("ticker") or "").upper() == symbol), None)
        if match:
            selected = {"run_id": run["id"], "stage": run["stage"],
                        "as_of": run["as_of"], **match}
            break
    pack = (candidate or {}).get("candidate_pack") or {}
    det = pack.get("deterministic") or {}
    blockers = list(det.get("hard_blockers") or [])
    candidate_at = _at((candidate or {}).get("updated_at"))
    run_at = _at((selected or {}).get("as_of"))
    latest_at = max((x for x in (candidate_at, run_at) if x), default=None)
    # A fresh screen does not refresh an older research dossier.
    candidate_stale = (candidate_at is None or
                       (point - candidate_at).total_seconds() > max_age_days * 86400)
    screen_stale = bool(run_at and (point - run_at).total_seconds() > max_age_days * 86400)
    superseded = bool(candidate_at and run_at and run_at > candidate_at
                      and selected["decision"] == "DROP"
                      and (selected["stage"] == "full" or selected.get("reason")
                           or selected.get("semantic_status") == "INELIGIBLE"))
    # An older full scan that rejected eligibility is authoritative until a
    # newer completed full research row proves the issuer is eligible again.
    if not superseded and candidate_at:
        for run in conn.execute(
            """SELECT id,as_of,stats_json FROM emerging_discovery_runs
               WHERE stage='full' AND dry_run=0 AND as_of>? AND as_of<=?
               ORDER BY as_of DESC,id DESC LIMIT 30""",
            ((candidate or {}).get("updated_at"), point.isoformat()),
        ):
            match = next((row for row in
                          (json.loads(run["stats_json"] or "{}")
                           .get("candidate_decisions") or [])
                          if str(row.get("ticker") or "").upper() == symbol), None)
            if match and match.get("decision") == "DROP":
                superseded = True
                selected = {"run_id": run["id"], "stage": "full",
                            "as_of": run["as_of"], **match}
                break
    state = "NOT_FOUND" if not candidate else (
        "SUPERSEDED_DROP" if superseded else
        "STALE" if candidate_stale else
        "DROPPED" if candidate.get("decision") == "DROP" or blockers else
        "CURRENT"
    )
    return {
        "ticker": symbol, "state": state, "candidate": candidate,
        "screening": selected, "business_change_state": business,
        "hard_blockers": blockers, "source_as_of": latest_at.isoformat() if latest_at else None,
        "candidate_as_of": candidate_at.isoformat() if candidate_at else None,
        "screen_as_of": run_at.isoformat() if run_at else None,
        "candidate_fresh": not candidate_stale, "screen_fresh": not screen_stale,
        "intake_allowed": state == "CURRENT",
    }
