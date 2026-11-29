"""Point-in-time, non-LLM disposition of Emerging quality review work.

The source cases and their statuses are never changed here. A disposition is an
auditable routing decision, not an opinion about investment or audit quality.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import sqlite3
from typing import Any


VERSION = "EBD-QUALITY-RATIONALIZATION-v1"
CLASSES = (
    "MUST_REVIEW", "SAMPLE_REVIEW", "DUPLICATE_NO_LLM",
    "SUPERSEDED_NO_LLM", "ARCHIVED_LEGACY", "REVIEW_BLOCKED",
)
LARGE_MOVE_RESEARCH_THRESHOLD_PCT = 30.0


def _json(value: str | None) -> dict[str, Any]:
    try:
        result = json.loads(value or "{}")
        return result if isinstance(result, dict) else {}
    except (TypeError, ValueError):
        return {}


def _obj(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _valid_payload(value: str | None) -> bool:
    try:
        return isinstance(json.loads(value or ""), dict)
    except (TypeError, ValueError):
        return False


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str,
                                     separators=(",", ":")).encode()).hexdigest()


def _time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return result.astimezone(timezone.utc) if result.tzinfo else result.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _case_version(row: sqlite3.Row) -> str:
    return str(_obj(_json(row["evidence_json"]).get("candidate_pack")).get("version") or "UNKNOWN")


def _evidence_ids(row: sqlite3.Row) -> tuple[str, ...]:
    evidence = _json(row["evidence_json"])
    return tuple(sorted(str(value) for value in evidence.get("evidence_ids") or []
                        if isinstance(value, str) and value.startswith("ev_")))


def _duplicate_key(row: sqlite3.Row) -> tuple[Any, ...]:
    # Raw compacted payloads are retained in this key. Ignoring even a quote,
    # score, agent trace, or evidence change could merge different checkpoints.
    return (row["entity_id"], row["ticker"], row["case_type"],
            row["classification"], _case_version(row), row["severity"],
            row["metrics_json"], row["evidence_json"], row["agent_trace_json"])


def _same_question(first: sqlite3.Row, later: sqlite3.Row) -> bool:
    if (first["entity_id"] != later["entity_id"] or
            first["case_type"] != "DISCOVERY_PROCESS" or
            later["case_type"] != "DISCOVERY_PROCESS" or
            first["classification"] != "WATCH" or
            later["classification"] != "DROP" or
            (later["source_as_of"] or "") <= (first["source_as_of"] or "")):
        return False
    before = _json(first["evidence_json"])
    after = _json(later["evidence_json"])
    return (before.get("idea_type") == after.get("idea_type") and
            before.get("primary_theme_id") == after.get("primary_theme_id") and
            bool(_evidence_ids(later)) and
            _case_version(later) != "UNKNOWN")


def _sample_size(population: int) -> int:
    """Finite-population 95% estimate with +/-20 percentage-point precision.

    This measures process-error prevalence, not investment returns. The wide
    interval deliberately limits cost for exploratory historical review.
    """
    if not population:
        return 0
    z2p = 1.96 ** 2 * 0.25
    return min(population, math.ceil(population * z2p /
                                     (0.20 ** 2 * (population - 1) + z2p)))


def _stratum(row: sqlite3.Row) -> str:
    n = len(_evidence_ids(row))
    bucket = "NONE" if n == 0 else "1_3" if n < 4 else "4_PLUS"
    return f"{_case_version(row)}|{row['classification']}|{bucket}"


def _select_sample(rows: list[sqlite3.Row]) -> set[str]:
    if not rows:
        return set()
    groups: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        groups[_stratum(row)].append(row)
    target = max(_sample_size(len(rows)), len(groups))
    target = min(target, len(rows))
    quotas = {name: 1 for name in groups}
    remaining = target - len(groups)
    while remaining > 0:
        candidates = [name for name in groups if quotas[name] < len(groups[name])]
        if not candidates:
            break
        name = max(candidates, key=lambda key: (
            len(groups[key]) / quotas[key], key))
        quotas[name] += 1
        remaining -= 1
    selected = set()
    for name, members in groups.items():
        ranked = sorted(members, key=lambda row: (_hash([VERSION, name, row["case_id"]]),
                                                  row["case_id"]))
        selected.update(row["case_id"] for row in ranked[:quotas[name]])
    return selected


def census(conn: sqlite3.Connection, *, now: datetime | None = None,
           older_than_days: int | None = None) -> dict[str, Any]:
    """Classify all currently unresolved Emerging cases without model/network use."""
    point = now or datetime.now(timezone.utc)
    point = point.astimezone(timezone.utc) if point.tzinfo else point.replace(tzinfo=timezone.utc)
    all_rows = conn.execute(
        "SELECT * FROM quality_evaluation_cases WHERE mode='EMERGING' "
        "AND status IN ('PENDING','RETRY','REVIEW_BLOCKED') "
        "ORDER BY created_at,case_id"
    ).fetchall()
    cutoff = (point - timedelta(days=older_than_days)).isoformat() if older_than_days is not None else None
    rows = [row for row in all_rows if cutoff is None or row["created_at"] <= cutoff]
    pending = [row for row in rows if row["status"] in {"PENDING", "RETRY"}]
    source_hash = hashlib.sha256("\n".join(
        "|".join(str(row[key]) for key in ("case_id", "source_fingerprint", "created_at"))
        for row in pending).encode()).hexdigest()
    by_entity: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in all_rows:
        by_entity[row["entity_id"]].append(row)
    existing_reviews = {row[0] for row in conn.execute(
        "SELECT case_id FROM quality_case_reviews")}
    attribution_baselines = {(row["candidate_id"], row["discovery_as_of"])
                             for row in conn.execute(
                                 "SELECT candidate_id,discovery_as_of FROM emerging_attribution "
                                 "WHERE status='EVALUATED'")}
    integrity = {row[0] for row in conn.execute(
        "SELECT source_case_id FROM quality_integrity_alerts "
        "WHERE mode='EMERGING' AND status='OPEN' AND source_case_id IS NOT NULL")}
    later_full_drops: dict[str, str] = {}
    for run in conn.execute(
        """SELECT as_of,stats_json FROM emerging_discovery_runs
           WHERE dry_run=0 AND stage='full' AND status IN ('ok','degraded')
             AND as_of<=? ORDER BY as_of,id""", (point.isoformat(),),
    ):
        for decision in (_json(run["stats_json"]).get("candidate_decisions") or []):
            if isinstance(decision, dict) and decision.get("decision") == "DROP":
                ticker = str(decision.get("ticker") or "").upper()
                if ticker:
                    later_full_drops[ticker] = run["as_of"]
    decisions: dict[str, dict[str, Any]] = {}
    duplicate_seen: dict[tuple[Any, ...], sqlite3.Row] = {}
    for row in rows:
        case_id = row["case_id"]
        if case_id in existing_reviews:
            # An attested case never belongs to an unreviewed classification.
            continue
        evidence = _json(row["evidence_json"])
        metrics = _json(row["metrics_json"])
        pack = _obj(evidence.get("candidate_pack"))
        version = _case_version(row)
        info: dict[str, Any] = {
            "case_id": case_id, "ticker": row["ticker"],
            "source_fingerprint": row["source_fingerprint"],
            "version": version, "source_as_of": row["source_as_of"],
            "classification": row["classification"],
            "disposition": "SAMPLE_REVIEW", "reason": "historical low-severity checkpoint",
            "canonical_case_id": None, "superseded_by": None,
            "sample_selected": False, "sample_stratum": None,
            "false_negative_research_priority": False,
        }
        if row["status"] == "REVIEW_BLOCKED":
            info.update(disposition="REVIEW_BLOCKED", reason=row["last_error"] or "case-specific review block")
        elif row["claimed_by"] and (row["lease_until"] or "") > point.isoformat():
            info.update(disposition="MUST_REVIEW", reason="active auditor lease; do not reroute in-flight case")
        elif not all(_valid_payload(row[name]) for name in
                     ("metrics_json", "evidence_json", "agent_trace_json")):
            info.update(disposition="REVIEW_BLOCKED", reason="malformed quality payload")
        elif (row["case_type"] == "DISCOVERY_PROCESS" and
              "candidate_pack" in evidence and not isinstance(
                  evidence["candidate_pack"], dict)):
            info.update(disposition="REVIEW_BLOCKED", reason="malformed candidate_pack")
        else:
            duplicate = duplicate_seen.get(_duplicate_key(row))
            if duplicate and _time(row["source_as_of"]) and _time(duplicate["source_as_of"]):
                delta = abs((_time(row["source_as_of"]) - _time(duplicate["source_as_of"])).total_seconds())
                if delta <= 86400:
                    info.update(disposition="DUPLICATE_NO_LLM",
                                reason="identical decision, version, metrics, evidence and agent trace within 24h",
                                canonical_case_id=duplicate["case_id"])
            duplicate_seen.setdefault(_duplicate_key(row), row)
            outcome = row["case_type"] == "ATTRIBUTION" or (
                row["entity_id"], row["source_as_of"]) in attribution_baselines
            agent = _obj(evidence.get("analyst_review"))
            discovery = _obj(evidence.get("discovery_review"))
            contradiction = bool(
                (agent.get("decision") and agent.get("decision") != row["classification"])
                or (discovery.get("business_change") == "NO" and row["classification"] == "PROMOTE")
            )
            blocker_codes = _obj(pack.get("deterministic")).get("hard_blockers") or []
            if not isinstance(blocker_codes, list):
                blocker_codes = []
            financial_blocker = any(any(token in str(code).upper() for token in (
                "FINANC", "SURVIV", "CASH_RUNWAY", "INSOLVEN", "DILUT",
                "GOING_CONCERN", "BALANCE_SHEET", "DEBT_COVENANT",
            )) for code in blocker_codes)
            must_reason = next((reason for condition, reason in (
                (outcome, "measured attribution or matching outcome baseline"),
                (row["severity"] in {"HIGH", "CRITICAL"}, "high or critical severity"),
                (case_id in integrity, "open integrity contradiction"),
                (row["case_type"] == "DISCOVERY_PROCESS" and
                 row["classification"] == "WATCH" and
                 later_full_drops.get(str(row["ticker"] or "").upper(), "") >
                 (row["source_as_of"] or ""),
                 "later authoritative full-run DROP conflicts with WATCH"),
                (row["classification"] in {"DROP", "PROMOTE", "PROMOTE_TO_OPPORTUNITY"},
                 "rejection or promotion decision"),
                (contradiction, "agent/deterministic decision contradiction"),
                (financial_blocker, "financing or survivability blocker"),
                (version == "2.2", "current EBD decision version"),
            ) if condition), None)
            if info["disposition"] != "DUPLICATE_NO_LLM" and must_reason:
                info.update(disposition="MUST_REVIEW", reason=must_reason)
            elif info["disposition"] != "DUPLICATE_NO_LLM":
                later_drops = [other for other in by_entity[row["entity_id"]]
                               if _same_question(row, other)]
                if later_drops and not outcome:
                    later = min(later_drops, key=lambda other: (other["source_as_of"], other["case_id"]))
                    info.update(disposition="SUPERSEDED_NO_LLM",
                                reason="later DROP for same candidate, idea and theme with evidence",
                                superseded_by=later["case_id"])
                elif (version in {"1.0", "1.1"} and not _evidence_ids(row) and not outcome
                      and (_time(row["source_as_of"]) or point) <= point.replace(
                          hour=0, minute=0, second=0, microsecond=0)
                      and any(other["case_type"] == "DISCOVERY_PROCESS" and
                              (other["source_as_of"] or "") > (row["source_as_of"] or "") and
                              _case_version(other) in {"2.0", "2.1", "2.2"} and
                              bool(_evidence_ids(other))
                              for other in by_entity[row["entity_id"]])):
                    info.update(disposition="ARCHIVED_LEGACY",
                                reason="old 1.x snapshot lacks direct evidence IDs; newer evidenced checkpoint exists")
            if row["case_type"] == "ATTRIBUTION" and (
                    evidence.get("original_decision") == "DROP" and
                    isinstance(metrics.get("price_change_pct"), (int, float)) and
                    metrics["price_change_pct"] >= LARGE_MOVE_RESEARCH_THRESHOLD_PCT):
                info["false_negative_research_priority"] = True
        decisions[case_id] = info
    for canonical_id in {info["canonical_case_id"] for info in decisions.values()
                         if info["disposition"] == "DUPLICATE_NO_LLM"}:
        canonical = decisions.get(canonical_id)
        if canonical and canonical["disposition"] not in {"MUST_REVIEW", "REVIEW_BLOCKED"}:
            canonical.update(disposition="MUST_REVIEW",
                             reason="canonical review for an equivalent duplicate group",
                             superseded_by=None)
    sample_rows = [row for row in rows if decisions.get(row["case_id"], {}).get(
        "disposition") == "SAMPLE_REVIEW"]
    selected = _select_sample(sample_rows)
    for row in sample_rows:
        info = decisions[row["case_id"]]
        info["sample_selected"] = row["case_id"] in selected
        info["sample_stratum"] = _stratum(row)
    classes = Counter(info["disposition"] for info in decisions.values())
    ages = Counter()
    for row in pending:
        created = _time(row["created_at"])
        hours = (point - created).total_seconds() / 3600 if created else 0
        bucket = next((label for limit, label in ((24, "<24h"), (72, "1-3d"),
                     (168, "3-7d"), (336, "7-14d"), (720, "14-30d"))
                     if hours < limit), ">30d")
        ages[bucket] += 1
    return {
        "as_of": point.isoformat(), "version": VERSION, "schema_version": conn.execute(
            "PRAGMA user_version").fetchone()[0], "source_hash": source_hash,
        "total_emerging": conn.execute("SELECT COUNT(*) FROM quality_evaluation_cases "
                                       "WHERE mode='EMERGING'").fetchone()[0],
        "pending_total": len(pending), "historical_analyzed": conn.execute(
            "SELECT COUNT(*) FROM quality_evaluation_cases WHERE mode='EMERGING' "
            "AND status='ANALYZED'").fetchone()[0],
        "audited_attested": conn.execute(
            """SELECT COUNT(*) FROM quality_case_reviews r
               JOIN quality_evaluation_cases c ON c.case_id=r.case_id
               WHERE c.mode='EMERGING' AND c.status='ANALYZED'""").fetchone()[0],
        "unique_tickers": len({row["ticker"] for row in pending if row["ticker"]}),
        "unique_decision_snapshots": len({row["source_fingerprint"] for row in pending
                                          if row["case_type"] == "DISCOVERY_PROCESS"}),
        "unique_quality_snapshots": len({row["source_fingerprint"] for row in pending}),
        "unique_entity_time_type_keys": len({(row["entity_id"], row["source_as_of"], row["case_type"])
                                             for row in pending}),
        "age_buckets": dict(ages),
        "case_types": dict(Counter(row["case_type"] for row in pending)),
        "severities": dict(Counter(row["severity"] for row in pending)),
        "versions": dict(Counter(_case_version(row) for row in pending)),
        "dispositions": {name: classes[name] for name in CLASSES},
        "sample_population": len(sample_rows), "sample_selected": len(selected),
        "actionable_review_pending": classes["MUST_REVIEW"] + len(selected),
        "false_negative_research_priority": sum(bool(info["false_negative_research_priority"])
                                                for info in decisions.values()),
        "cases": decisions,
    }


def apply(conn: sqlite3.Connection, *, now: datetime | None = None,
          expected_source_hash: str | None = None,
          older_than_days: int | None = None) -> dict[str, Any]:
    """Persist a census atomically; existing dispositions remain immutable."""
    conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        result = census(conn, now=now, older_than_days=older_than_days)
        if expected_source_hash and result["source_hash"] != expected_source_hash:
            raise ValueError("quality backlog changed since dry-run census")
        existing = {row[0] for row in conn.execute(
            "SELECT case_id FROM quality_case_dispositions")}
        new_items = [info for case_id, info in result["cases"].items() if case_id not in existing]
        if not new_items:
            conn.commit()
            return {**result, "inserted": 0}
        run_id = "qrz_" + _hash([VERSION, result["source_hash"], result["as_of"]])[:24]
        summary = {key: value for key, value in result.items() if key != "cases"}
        conn.execute(
            "INSERT INTO quality_rationalization_runs "
            "(run_id,created_at,rule_version,source_count,source_hash,sample_population,"
            "sample_selected,summary_json) VALUES (?,?,?,?,?,?,?,?)",
            (run_id, result["as_of"], VERSION, len(new_items), result["source_hash"],
             result["sample_population"], result["sample_selected"],
             json.dumps(summary, sort_keys=True)),
        )
        for item in new_items:
            conn.execute(
                "INSERT INTO quality_case_dispositions "
                "(case_id,run_id,disposition,reason,canonical_case_id,superseded_by,"
                "sample_selected,sample_stratum,false_negative_research_priority,"
                "source_fingerprint,rationalization_version,rationalized_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (item["case_id"], run_id, item["disposition"], item["reason"],
                 item["canonical_case_id"], item["superseded_by"],
                 int(item["sample_selected"]), item["sample_stratum"],
                 int(item["false_negative_research_priority"]),
                 item["source_fingerprint"], VERSION, result["as_of"]),
            )
            conn.execute(
                "INSERT INTO quality_case_disposition_events "
                "(case_id,changed_at,previous_disposition,new_disposition,reason) "
                "VALUES (?,?,NULL,?,?)",
                (item["case_id"], result["as_of"], item["disposition"], item["reason"]),
            )
        conn.commit()
        return {**result, "inserted": len(new_items), "run_id": run_id}
    except Exception:
        conn.rollback()
        raise


def reopen(conn: sqlite3.Connection, case_id: str, reason: str,
           *, now: datetime | None = None) -> None:
    """Manual, audited override of an unreviewed NO_LLM disposition."""
    if not reason.strip():
        raise ValueError("a reason is required to reopen a quality case")
    stamp = (now or datetime.now(timezone.utc)).isoformat()
    conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute(
            """SELECT c.status,d.disposition FROM quality_evaluation_cases c
               JOIN quality_case_dispositions d ON d.case_id=c.case_id
               WHERE c.case_id=? AND c.mode='EMERGING'""", (case_id,),
        ).fetchone()
        if row is None or row["status"] not in {"PENDING", "RETRY"}:
            raise ValueError("case is not a pending classified EBD quality case")
        if row["disposition"] == "MUST_REVIEW":
            conn.commit()
            return
        conn.execute(
            """UPDATE quality_case_dispositions SET disposition='MUST_REVIEW',
               reason=?,sample_selected=0 WHERE case_id=?""",
            ("manual reopen: " + reason.strip(), case_id),
        )
        conn.execute(
            """INSERT INTO quality_case_disposition_events
               (case_id,changed_at,previous_disposition,new_disposition,reason)
               VALUES (?,? ,?,'MUST_REVIEW',?)""",
            (case_id, stamp, row["disposition"], reason.strip()),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def promote_new_priorities(conn: sqlite3.Connection, *,
                           now: datetime | None = None) -> int:
    """Escalate frozen low-value dispositions when new audit evidence arrives."""
    current = census(conn, now=now)
    stored = {row["case_id"]: row["disposition"] for row in conn.execute(
        "SELECT case_id,disposition FROM quality_case_dispositions")}
    count = 0
    for case_id, info in current["cases"].items():
        if info["disposition"] == "MUST_REVIEW" and stored.get(case_id) not in {
                None, "MUST_REVIEW"}:
            reopen(conn, case_id, "new priority evidence: " + info["reason"], now=now)
            count += 1
    return count
