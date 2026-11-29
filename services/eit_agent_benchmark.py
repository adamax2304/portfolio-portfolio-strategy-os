"""Bounded, non-trading paired evaluation of Emerging agent prompts."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any

from app.config import PROJECT_ROOT
from services import agent_grounding, db, llm_router
from services.agent_schemas import (
    EmergingBusinessAnalystOutput, EmergingDiscoveryAnalystOutput,
)
from services.agents.emerging_common import research_payload
from services.llm_budget import estimate_cost, estimate_tokens
from services.llm_openrouter import complete_json


VERSION = "EIT-AGENT-BENCHMARK-v1"
TICKERS = ("BWXT", "DIOD", "KRMN", "CECO", "FIGR", "LUNR", "S", "PIPR", "MTRN")
PROMPTS = {
    "emerging_discovery_analyst": (
        "prompts/agents/archive/emerging_discovery_analyst_v2_1.md",
        "prompts/agents/emerging_discovery_analyst.md",
        EmergingDiscoveryAnalystOutput, "emerging_business_change_analysis", 1800,
    ),
    "emerging_business_analyst": (
        "prompts/agents/archive/emerging_business_analyst_v2_1.md",
        "prompts/agents/emerging_business_analyst.md",
        EmergingBusinessAnalystOutput, "emerging_business_thesis", 3200,
    ),
}
CURRENT_PROMPT_VERSIONS = {
    "emerging_discovery_analyst": "v2.2",
    "emerging_business_analyst": "v2.3",
}
# Fixed before model evaluation. These are narrowly testable guardrails, not
# comprehensive investment labels or retroactive price-outcome judgments.
ANSWER_KEYS = {
    "S": {"discovery_allowed": ["NO", "UNCLEAR"],
          "risk": "Flat revenue growth and slower ARR do not prove acceleration"},
    "DIOD": {"risk": "Do not treat June debt as post-convert/post-ElevATE debt"},
    "CECO": {"risk": "Reported and adjusted FCF are distinct"},
    "KRMN": {"risk": "Unused credit availability is not unrestricted cash"},
    "BWXT": {"risk": "Backlog is not uniformly funded or guaranteed revenue"},
    "FIGR": {"risk": "Lending-platform funding liabilities are not ordinary free cash"},
    "LUNR": {"risk": "Do not describe acquisition growth as verified organic growth"},
    "PIPR": {"risk": "Broker economics need an industry-specific cash-flow interpretation"},
    "MTRN": {"risk": "Source-period comparisons and cash conversion remain material"},
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, default=str)


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _store_path(cfg: Any) -> Path:
    return Path(cfg.db_path).with_name("eit_agent_benchmark.db")


def _open_store(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS frozen_cases (
          case_id TEXT PRIMARY KEY, benchmark_version TEXT NOT NULL,
          agent_name TEXT NOT NULL, ticker TEXT NOT NULL,
          source_as_of TEXT NOT NULL, source_candidate_id TEXT,
          source_pack_sha256 TEXT NOT NULL, payload_sha256 TEXT NOT NULL,
          payload_json TEXT NOT NULL, answer_key_json TEXT NOT NULL,
          captured_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS paired_results (
          case_id TEXT NOT NULL, prompt_version TEXT NOT NULL,
          prompt_sha256 TEXT NOT NULL, called_at TEXT NOT NULL,
          status TEXT NOT NULL, model TEXT, schema_valid INTEGER NOT NULL,
          grounded INTEGER NOT NULL, expected_classification_ok INTEGER,
          output_json TEXT, error TEXT, input_tokens INTEGER NOT NULL,
          output_tokens INTEGER NOT NULL, cost_usd REAL NOT NULL,
          PRIMARY KEY(case_id,prompt_version),
          FOREIGN KEY(case_id) REFERENCES frozen_cases(case_id));
    """)
    return conn


def _point(value: Any) -> datetime:
    point = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return point.replace(tzinfo=timezone.utc) if point.tzinfo is None else point.astimezone(timezone.utc)


def _no_future_evidence(pack: dict[str, Any]) -> bool:
    cutoff = _point(pack["as_of"])
    for row in pack.get("evidence_registry") or []:
        stamp = row.get("source_timestamp")
        if stamp:
            try:
                if _point(stamp) > cutoff:
                    return False
            except (TypeError, ValueError):
                return False
    return True


def freeze(cfg: Any, *, tickers: tuple[str, ...] = TICKERS) -> dict[str, Any]:
    """Snapshot only evidence already stored at each candidate's own as-of."""
    source = sqlite3.connect(f"file:{Path(cfg.db_path).as_posix()}?mode=ro", uri=True)
    source.row_factory = sqlite3.Row
    store = _open_store(_store_path(cfg))
    created, skipped = [], {}
    try:
        for ticker in tickers:
            row = source.execute("SELECT * FROM emerging_candidates WHERE ticker=?", (ticker,)).fetchone()
            if row is None:
                skipped[ticker] = "NO_CANDIDATE"
                continue
            pack = json.loads(row["candidate_pack_json"] or "{}")
            if not pack.get("as_of") or not _no_future_evidence(pack):
                skipped[ticker] = "MISSING_CUTOFF_OR_FUTURE_EVIDENCE"
                continue
            for agent_name in PROMPTS:
                context = {}
                if agent_name == "emerging_business_analyst":
                    context = {
                        "business_change_review": json.loads(row["discovery_review_json"] or "{}"),
                        "theme_graph_review": json.loads(row["theme_review_json"] or "{}"),
                        "allowed_decisions": ["DROP", "WATCH", "DEEP_RESEARCH",
                                              "PROMOTE_TO_OPPORTUNITY"],
                        "automatic_trades": 0,
                    }
                payload = research_payload(cfg, pack, **context)
                case_id = _hash({"version": VERSION, "ticker": ticker,
                                 "agent": agent_name, "payload": payload})[:32]
                store.execute("""INSERT OR IGNORE INTO frozen_cases VALUES
                    (?,?,?,?,?,?,?,?,?,?,?)""", (
                        case_id, VERSION, agent_name, ticker, pack["as_of"],
                        row["candidate_id"], _hash(pack), _hash(payload),
                        _json(payload), _json(ANSWER_KEYS[ticker]), _now(),
                    ))
                created.append({"ticker": ticker, "agent": agent_name,
                                "case_id": case_id, "as_of": pack["as_of"]})
        store.commit()
        return {"version": VERSION, "frozen": created, "skipped": skipped,
                "source_state_unchanged": True}
    finally:
        store.close()
        source.close()


def _assess(agent_name: str, ticker: str, output: dict[str, Any],
            payload: dict[str, Any], answer_key: dict[str, Any]) -> tuple[dict[str, Any], bool, bool | None]:
    grounded = agent_grounding.enforce(output, payload, agent_name=agent_name)
    grounding_ok = grounded.get("grounding", {}).get("status") == "PASS"
    allowed = answer_key.get("discovery_allowed")
    expected_ok = (str(grounded.get("business_change")) in allowed
                   if agent_name == "emerging_discovery_analyst" and allowed else None)
    return grounded, grounding_ok, expected_ok


def run(cfg: Any, *, agent_name: str, tickers: tuple[str, ...],
        max_pairs: int = 4, max_cost_usd: float = 0.15) -> dict[str, Any]:
    """Direct structured transport; no retries, no downstream decision writes."""
    if agent_name not in PROMPTS:
        raise ValueError("unsupported benchmark agent")
    if not cfg.openrouter_api_key:
        return {"status": "NO_API_KEY", "pairs": 0, "cost_usd": 0.0}
    if not (0 < max_cost_usd <= 0.25 and 0 < max_pairs <= 9):
        raise ValueError("benchmark limits exceed local safety ceiling")
    baseline_file, revised_file, schema, task_type, max_tokens = PROMPTS[agent_name]
    store = _open_store(_store_path(cfg))
    source = db.connect(cfg.db_path)
    spent, completed, errors = 0.0, [], []
    try:
        db.init_db(source)
        for ticker in tickers:
            if len(completed) >= max_pairs:
                break
            case = store.execute(
                "SELECT * FROM frozen_cases WHERE ticker=? AND agent_name=? "
                "ORDER BY captured_at DESC, rowid DESC LIMIT 1",
                (ticker, agent_name),
            ).fetchone()
            if case is None:
                errors.append({"ticker": ticker, "status": "NOT_FROZEN"})
                continue
            payload = json.loads(case["payload_json"])
            answer_key = json.loads(case["answer_key_json"])
            for version, prompt_file in (("v2.1", baseline_file),
                                         (CURRENT_PROMPT_VERSIONS[agent_name], revised_file)):
                existing = store.execute(
                    "SELECT 1 FROM paired_results WHERE case_id=? AND prompt_version=?",
                    (case["case_id"], version),
                ).fetchone()
                if existing:
                    continue
                prompt = (PROJECT_ROOT / prompt_file).read_text(encoding="utf-8")
                context = llm_router.with_runtime_metadata(
                    llm_router.task_context(agent_name, task_type),
                    context_length=estimate_tokens(prompt + _json(payload)),
                    source_count=llm_router.infer_source_count(payload),
                    evidence_conflict=llm_router.infer_evidence_conflict(payload),
                )
                route = llm_router.select_route(context)
                estimated_max = estimate_cost(
                    cfg, route.selected_model,
                    estimate_tokens(prompt + _json(payload)), max_tokens,
                )
                if spent + estimated_max * 1.5 > max_cost_usd:
                    return {"status": "LOCAL_COST_CAP", "pairs": completed,
                            "cost_usd": round(spent, 6), "errors": errors}
                result = complete_json(
                    cfg, conn=source, agent_name=agent_name,
                    selected_tier=route.primary_tier.value,
                    selected_model=route.selected_model, system_prompt=prompt,
                    user_payload=payload, json_schema=schema.model_json_schema(),
                    max_tokens=max_tokens, run_id=None,
                    job_name="eit_agent_benchmark", allow_provider_retry=False,
                    timeout_seconds=45, task_type=task_type,
                )
                cost = float(result.actual_cost_usd if result.actual_cost_usd is not None
                             else result.estimated_cost_usd)
                spent += cost
                output, schema_valid, grounding_ok, expected_ok = None, False, False, None
                error = result.error
                if result.ok and result.data is not None:
                    try:
                        validated = schema.model_validate(result.data).model_dump()
                        output, grounding_ok, expected_ok = _assess(
                            agent_name, ticker, validated, payload, answer_key)
                        schema_valid = True
                    except Exception as exc:
                        error = f"local_schema_or_grounding_error: {exc}"[:500]
                store.execute("""INSERT INTO paired_results VALUES
                    (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                        case["case_id"], version,
                        hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                        _now(), result.status, result.model, int(schema_valid),
                        int(grounding_ok), None if expected_ok is None else int(expected_ok),
                        _json(output) if output is not None else None,
                        error, int(result.prompt_tokens), int(result.completion_tokens), cost,
                    ))
                store.commit()
                if not result.ok:
                    errors.append({"ticker": ticker, "version": version,
                                   "status": result.status, "error": error})
            completed.append(ticker)
        return {"status": "OK" if not errors else "PARTIAL", "pairs": completed,
                "cost_usd": round(spent, 6), "errors": errors,
                "production_permission": "NONE"}
    finally:
        source.close()
        store.close()


def status(cfg: Any) -> dict[str, Any]:
    path = _store_path(cfg)
    if not path.exists():
        return {"version": VERSION, "frozen_cases": 0, "results": 0}
    conn = _open_store(path)
    try:
        rows = conn.execute("""SELECT c.ticker,c.agent_name,r.prompt_version,r.status,
                   r.schema_valid,r.grounded,r.expected_classification_ok,
                   r.input_tokens,r.output_tokens,r.cost_usd,r.called_at,r.error
                   FROM paired_results r JOIN frozen_cases c USING(case_id)
                   ORDER BY c.agent_name,c.ticker,r.prompt_version""").fetchall()
        return {"version": VERSION,
                "frozen_cases": conn.execute("SELECT COUNT(*) FROM frozen_cases").fetchone()[0],
                "results": [dict(row) for row in rows],
                "cost_usd": round(sum(float(row["cost_usd"]) for row in rows), 6),
                "production_permission": "NONE"}
    finally:
        conn.close()
