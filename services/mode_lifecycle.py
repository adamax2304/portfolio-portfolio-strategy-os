"""Fail-closed lifecycle guards for archived research modes."""
from __future__ import annotations

from typing import Any, Iterable


ARCHIVED = "ARCHIVED"


def status(cfg: Any, mode: str) -> str:
    checker = getattr(cfg, "mode_status", None)
    if callable(checker):
        return str(checker(mode) or "ACTIVE").upper()
    normalized = str(mode or "").strip().lower()
    if normalized == "speculative":
        normalized = "momentum"
    strategy = getattr(cfg, "strategy", {}) or {}
    value = (strategy.get("mode_lifecycle", {}) or {}).get(normalized, {})
    if isinstance(value, str):
        return value.strip().upper() or "ACTIVE"
    if isinstance(value, dict):
        return str(value.get("status") or "ACTIVE").strip().upper()
    return "ACTIVE"


def is_archived(cfg: Any, mode: str) -> bool:
    return status(cfg, mode) == ARCHIVED


def archived_modes(cfg: Any) -> set[str]:
    return {
        mode.upper() for mode in ("momentum", "swing")
        if is_archived(cfg, mode)
    }


def filter_runtime_modes(cfg: Any, modes: Iterable[str]) -> set[str]:
    """Drop archived strategy lanes from a shared routine/event request."""
    active: set[str] = set()
    for mode in modes:
        normalized = str(mode or "").strip().lower()
        lifecycle_mode = "momentum" if normalized == "speculative" else normalized
        if not is_archived(cfg, lifecycle_mode):
            active.add(normalized)
    return active


def archived_result(mode: str, *, job_name: str | None = None) -> dict[str, Any]:
    return {
        "status": "archived",
        "mode": mode.upper(),
        "job_name": job_name,
        "ok": True,
        "error": None,
        "reason": "mode archived by user; history retained, runtime disabled",
        "tickers_scanned": 0,
        "candidates_built": 0,
        "candidates": [],
        "sent": [],
        "ai_used": False,
        "ai_status": {"status": "archived", "agent_calls": 0},
        "source_results": {},
        "watched": [],
        "warm_watched": [],
        "research_pending": [],
        "rejected": [],
        "deferred_review": [],
        "outbound_suppressed": [],
        "triggered": [],
        "waiting": [],
        "blocked": [],
        "quarantined": [],
        "checked": 0,
        "calls": 0,
        "agent_calls": 0,
        "web_research_calls": 0,
        "llm_api_calls": 0,
        "telegram_sends": 0,
        "automatic_trades": 0,
    }
