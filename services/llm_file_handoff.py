"""File-handoff LLM provider (`ai_reasoning.provider = "file_handoff"`) — a
TEST-mode second opinion that needs no API key. A routine job (pre_market /
mid_session / signal_now) writes a request+prompt to disk and, by default
(`wait_for_response_seconds: 0`), does NOT block waiting for an answer — it
makes ONE check for an already-fresh response and falls back to the
unmodified rule-based ranking if none exists (`fallback_to_rules`, same
contract as services/ai_reasoning.py's Anthropic path). A separately
scheduled agent (a Claude "routine" task, or a human) can fulfil a request by
writing `responses/<request_id>.json` — see
data/routine_llm/CLAUDE_ROUTINE_PROMPT.md for its standing instructions.

Same hard-gate contract as the Anthropic path, enforced here in code, not
trusted from the file: every candidate already passed every rule-based hard
gate before this module ever sees it; a response can only REJECT/WATCH/
CANCEL a candidate or SHRINK its amount — never invent a ticker, never grow
an amount past what the rule-based lane already computed, never resurrect
something that failed a hard gate (it was never in the candidate list to
begin with).
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from services import db
from services.trade_signals import TradeSignal

log = logging.getLogger("llm_file_handoff")

DECISION_KEEP = {"send", "upgrade"}
DECISION_DROP = {"watch", "reject", "cancel"}
VALID_DECISIONS = DECISION_KEEP | DECISION_DROP
VALID_MODES = {"core", "opportunity", "speculative"}

_REQUIRED_TOP_KEYS = {"request_id", "job_name", "decisions"}
_REQUIRED_DECISION_KEYS = {"ticker", "mode", "decision"}

_SUBDIRS = ("requests", "prompts", "responses", "processed", "errors")


# --- paths -------------------------------------------------------------------
def _fh_cfg(cfg) -> dict[str, Any]:
    return cfg.ai_reasoning_cfg.get("file_handoff", {})


def base_dir(cfg) -> Path:
    rel = _fh_cfg(cfg).get("base_dir", "data/routine_llm")
    return Path(cfg.root) / rel


def ensure_dirs(cfg) -> None:
    base = base_dir(cfg)
    for sub in _SUBDIRS:
        (base / sub).mkdir(parents=True, exist_ok=True)


def request_id_for(job_name: str, when: datetime | None = None) -> str:
    when = when or datetime.now()
    return f"{job_name}_{when.strftime('%Y-%m-%dT%H%M%S')}"


def request_path(cfg, request_id: str) -> Path:
    return base_dir(cfg) / "requests" / f"{request_id}.json"


def prompt_path(cfg, request_id: str) -> Path:
    return base_dir(cfg) / "prompts" / f"{request_id}.md"


def response_path(cfg, request_id: str) -> Path:
    return base_dir(cfg) / "responses" / f"{request_id}.json"


# --- writing the request + prompt --------------------------------------------
def render_prompt(request_id: str, job_name: str, snapshot: dict[str, Any]) -> str:
    candidates = snapshot.get("candidates", [])
    lines = [
        "# Portfolio Strategy OS — routine signal review",
        "",
        f"request_id: {request_id}",
        f"job_name: {job_name}",
        f"generated_at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Your task",
        "Review the trade-signal candidates below — every one of them ALREADY",
        "passed every rule-based hard gate (valuation, macro kill-switch, budget",
        "limits, speculative sleeve limits) and already has a rule-computed dollar",
        "amount. Decide send / watch / reject / upgrade / cancel for each. Full",
        "instructions, output contract and JSON schema:",
        "data/routine_llm/CLAUDE_ROUTINE_PROMPT.md",
        "",
        f"Write your answer to: data/routine_llm/responses/{request_id}.json",
        "Do not write markdown. Do not modify any code. Do not send Telegram.",
        "",
        "## Portfolio / market snapshot",
        "```json",
        json.dumps({k: v for k, v in snapshot.items() if k != "candidates"},
                  ensure_ascii=False, indent=2),
        "```",
        "",
        "## Candidates to review",
        "```json",
        json.dumps(candidates, ensure_ascii=False, indent=2),
        "```",
    ]
    return "\n".join(lines)


def write_request(cfg, request_id: str, job_name: str, snapshot: dict[str, Any]) -> Path:
    ensure_dirs(cfg)
    payload = {
        "request_id": request_id, "job_name": job_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "routing": "external_file_handoff_no_model_selected",
        "snapshot": snapshot,
    }
    path = request_path(cfg, request_id)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_prompt(cfg, request_id: str, job_name: str, snapshot: dict[str, Any]) -> Path | None:
    if not cfg.ai_reasoning_cfg.get("store_prompt_files", True):
        return None
    ensure_dirs(cfg)
    path = prompt_path(cfg, request_id)
    path.write_text(render_prompt(request_id, job_name, snapshot), encoding="utf-8")
    return path


# --- reading requests back (CLI: llm-request) --------------------------------
def load_request(cfg, request_id: str | None) -> dict[str, Any] | None:
    """request_id=None -> the most recently WRITTEN request (any job_name)."""
    if request_id is not None:
        path = request_path(cfg, request_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    files = sorted((base_dir(cfg) / "requests").glob("*.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True) \
        if (base_dir(cfg) / "requests").exists() else []
    if not files:
        return None
    return json.loads(files[0].read_text(encoding="utf-8"))


def list_requests(cfg, limit: int = 20, conn=None) -> list[dict[str, Any]]:
    """`conn`, if given, additionally resolves `applied` via routine_runs'
    auto_apply_* columns — needed because a real (non-dry-run) auto-apply
    with `store_response_files: false` DELETES the response file rather than
    archiving it to processed/, so file-location alone can't always tell
    "was this applied" apart from "was this never answered". Without `conn`,
    `applied` falls back to the file-location signal only (same as
    `processed`)."""
    reqs_dir = base_dir(cfg) / "requests"
    if not reqs_dir.exists():
        return []
    files = sorted(reqs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    out = []
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        rid = data.get("request_id", f.stem)
        is_processed = (base_dir(cfg) / "processed" / f"{rid}.json").exists()
        out.append({
            "request_id": rid, "job_name": data.get("job_name"),
            "created_at": data.get("created_at"),
            "candidates": len(data.get("snapshot", {}).get("candidates", [])),
            "has_response": response_exists(cfg, rid),
            "processed": is_processed,
            "applied": is_processed,   # refined below if conn given
        })
    if conn is not None and out:
        applied_ids = db.auto_applied_request_ids(conn, [e["request_id"] for e in out])
        for e in out:
            e["applied"] = e["applied"] or e["request_id"] in applied_ids
    return out


def response_exists(cfg, request_id: str) -> bool:
    return (response_path(cfg, request_id).exists()
           or (base_dir(cfg) / "processed" / f"{request_id}.json").exists())


# --- schema validation ---------------------------------------------------------
def _validate_schema(data: Any) -> str | None:
    if not isinstance(data, dict):
        return "response is not a JSON object"
    missing = _REQUIRED_TOP_KEYS - set(data)
    if missing:
        return f"missing top-level keys: {sorted(missing)}"
    if not isinstance(data["decisions"], list):
        return "decisions must be a list"
    for i, d in enumerate(data["decisions"]):
        if not isinstance(d, dict):
            return f"decisions[{i}] is not an object"
        missing_d = _REQUIRED_DECISION_KEYS - set(d)
        if missing_d:
            return f"decisions[{i}] missing keys: {sorted(missing_d)}"
        if d["decision"] not in VALID_DECISIONS:
            return f"decisions[{i}].decision invalid: {d['decision']!r}"
    return None


# --- finding + applying a response --------------------------------------------
def _newest_matching(cfg, job_name: str | None, request_id: str | None) -> Path | None:
    if request_id is not None:
        path = response_path(cfg, request_id)
        return path if path.exists() else None
    resp_dir = base_dir(cfg) / "responses"
    if not resp_dir.exists():
        return None
    files = list(resp_dir.glob("*.json"))
    if job_name is not None:
        files = [f for f in files if f.stem.startswith(f"{job_name}_")]
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_mtime)


def find_response(cfg, job_name: str | None = None, request_id: str | None = None,
                  wait_seconds: float | None = None,
                  max_age_minutes: float | None = None) -> tuple[Path | None, dict | None, str]:
    """Returns (path, parsed_json_or_None, reason). reason is one of:
    'ok', 'no_response', 'stale', 'invalid_json', 'schema_error'.

    Non-blocking by default (`wait_for_response_seconds: 0`): a single
    immediate check. A configured positive wait polls in short steps up to
    that many seconds — bounded by a deadline, so it can never hang forever;
    this is a per-job-run detail and does not affect the scheduler's own cron
    timing (services/scheduler.py schedules the NEXT run regardless).

    `max_age_minutes` overrides the staleness window for this call only
    (default: `accept_latest_response_minutes`, used by review()'s own
    single-check). The auto-apply path (services/routine.py) passes its own
    `file_handoff.max_response_age_minutes` here — a separate, explicit knob
    since auto-apply can trigger a real Telegram send, unlike review()'s
    passive pickup."""
    if wait_seconds is None:
        wait_seconds = float(_fh_cfg(cfg).get("wait_for_response_seconds", 0) or 0)
    deadline = time.time() + max(0.0, wait_seconds)
    max_age_min = (float(max_age_minutes) if max_age_minutes is not None
                   else float(_fh_cfg(cfg).get("accept_latest_response_minutes", 90)))

    while True:
        path = _newest_matching(cfg, job_name, request_id)
        if path is not None:
            age_min = (time.time() - path.stat().st_mtime) / 60.0
            if age_min > max_age_min:
                return path, None, "stale"
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                log.warning("file_handoff: invalid JSON in %s: %s", path, exc)
                return path, None, "invalid_json"
            err = _validate_schema(data)
            if err:
                log.warning("file_handoff: schema error in %s: %s", path, err)
                return path, None, "schema_error"
            return path, data, "ok"
        if time.time() >= deadline:
            return None, None, "no_response"
        time.sleep(min(1.0, max(0.0, deadline - time.time())))


def apply_response(conn, candidates: list[TradeSignal],
                   response: dict[str, Any], *,
                   apply_cancel_side_effects: bool = True) -> tuple[list[TradeSignal], list[str]]:
    """hard_gates_override_model, file-handoff edition: a decision may only
    drop (watch/reject/cancel) or shrink-and-keep (send/upgrade, amount can
    only go down) a candidate that already passed every rule-based gate — a
    ticker/mode not in `candidates` is ignored outright (can't invent a
    signal). Candidates the response never mentions are kept unchanged (the
    reviewer's silence isn't a veto — same philosophy as the Anthropic path).
    `cancel` additionally expires any existing PENDING trade_signal row for
    that (ticker, mode) in the DB. Returns (final_candidates, notes)."""
    by_key = {(c.ticker.upper(), c.mode): c for c in candidates}
    dropped: set[tuple[str, str]] = set()
    notes: list[str] = []

    for d in response.get("decisions", []):
        key = (str(d.get("ticker", "")).upper(), d.get("mode"))
        cand = by_key.get(key)
        if cand is None:
            notes.append(f"ignored: {key[0]}/{key[1]} not in candidate list")
            continue
        decision = d.get("decision")

        if decision == "cancel":
            if apply_cancel_side_effects:
                _expire_pending_signal(conn, key[0], key[1])
            dropped.add(key)
            action = "expired pending" if apply_cancel_side_effects else "would expire pending"
            notes.append(f"cancel: {action} {key[0]}/{key[1]}")
            continue
        if decision in ("watch", "reject"):
            dropped.add(key)
            notes.append(f"{decision}: {key[0]}/{key[1]} not sent")
            continue
        if decision in DECISION_KEEP:
            amt = d.get("amount_usd")
            if isinstance(amt, (int, float)) and 0 < amt <= cand.amount_usd:
                cand.amount_usd = round(float(amt), 2)
            conf = d.get("confidence")
            if isinstance(conf, (int, float)) and 0 <= conf <= 100:
                cand.confidence = float(conf)
            if d.get("horizon"):
                cand.horizon = str(d["horizon"])
            if d.get("urgency"):
                cand.urgency = str(d["urgency"]).capitalize()
            if d.get("reason"):
                cand.thesis = [str(r) for r in d["reason"]] if isinstance(d["reason"], list) else [str(d["reason"])]
            if d.get("risks"):
                cand.risks = [str(r) for r in d["risks"]] if isinstance(d["risks"], list) else [str(d["risks"])]
            if d.get("tradingview_url"):
                cand.tradingview_url = str(d["tradingview_url"])

    out = [c for key, c in by_key.items() if key not in dropped]
    return out, notes


def _expire_pending_signal(conn, ticker: str, mode: str) -> None:
    row = conn.execute(
        "SELECT id FROM trade_signals WHERE ticker=? AND mode=? AND status='pending' "
        "ORDER BY id DESC LIMIT 1",
        (ticker, mode),
    ).fetchone()
    if row is not None:
        db.set_trade_signal_status(conn, row["id"], "expired")


def move_response(cfg, path: Path, target: str) -> Path | None:
    """target: 'processed' (successfully applied) or 'errors' (invalid/schema
    error). `store_response_files=False` deletes rather than archives a
    processed response; error files are always kept — they're rare and
    diagnostically useful."""
    if not path.exists():
        return None
    if target == "processed" and not cfg.ai_reasoning_cfg.get("store_response_files", True):
        path.unlink(missing_ok=True)
        return None
    ensure_dirs(cfg)
    dest = base_dir(cfg) / target / path.name
    path.replace(dest)
    return dest


# --- top-level entry point, matches ai_reasoning's contract -------------------
def review(cfg, conn, candidates: list[TradeSignal], snapshot: dict[str, Any],
          job_name: str) -> tuple[list[TradeSignal], dict[str, Any]]:
    """Always writes a fresh request+prompt (so an external agent has
    something to work from next time it runs), then makes ONE
    non-blocking-by-default check for an existing fresh response for THIS
    job_name and applies it if found. Never raises — any failure degrades to
    returning `candidates` unchanged with an informative status."""
    rid = request_id_for(job_name)
    try:
        write_request(cfg, rid, job_name, snapshot)
        prm_path = write_prompt(cfg, rid, job_name, snapshot)
    except Exception as exc:
        log.exception("file_handoff: failed to write request/prompt")
        return candidates, {
            "provider": "file_handoff", "status": "error", "request_id": rid,
            "prompt_path": None, "response_path": None, "error": str(exc),
        }

    status: dict[str, Any] = {
        "provider": "file_handoff", "request_id": rid,
        "prompt_path": str(prm_path) if prm_path else None, "response_path": None,
    }
    resp_path, response, reason = find_response(cfg, job_name=job_name)
    if response is None:
        if reason == "stale":
            status["status"] = "fallback_rules"
        elif reason in ("invalid_json", "schema_error"):
            status["status"] = "error"
            if resp_path is not None:
                moved = move_response(cfg, resp_path, "errors")
                status["response_path"] = str(moved) if moved else str(resp_path)
        else:  # no_response
            status["status"] = "pending_response"
        return candidates, status

    applied, notes = apply_response(conn, candidates, response)
    moved = move_response(cfg, resp_path, "processed")
    status["status"] = "applied"
    status["response_path"] = str(moved) if moved else str(resp_path)
    status["notes"] = notes
    return applied, status
