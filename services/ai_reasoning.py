"""Legacy second-opinion layer routed through the central LLM router.

This remains a SECOND opinion on
top of the rule-based trade_signals lanes, never the only source of truth.

Every candidate this module ever sees has ALREADY cleared every hard gate in
services/trade_signals.py (valuation, macro kill-switch, budget, speculative
limits) and already has a rule-computed amount_usd. The model's only powers
are: reject a candidate outright, shrink its amount (never grow it), or
adjust the displayed confidence. It cannot introduce a new ticker, flip a
rejected candidate to approved, or raise a trade above the rule-computed cap
— ai_reasoning.hard_gates_override_model is enforced here in code, not left
to the model's good behavior.

Same graceful-degradation contract as services/llm_analyzer.py: no API key,
a network error, or invalid JSON all fall back to the unmodified rule-based
ranking (fallback_to_rules) — a Telegram signal is never blocked by an LLM
outage.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, ConfigDict

log = logging.getLogger("ai_reasoning")

_DECISION = {
    "type": "object",
    "properties": {
        "ticker": {"type": "string"},
        "mode": {"type": "string"},
        "send": {"type": "boolean"},
        "reason": {"type": "string"},
        "adjusted_amount_usd": {"type": ["number", "null"]},
        "adjusted_confidence": {"type": ["number", "null"]},
    },
    "required": ["ticker", "mode", "send", "reason", "adjusted_amount_usd", "adjusted_confidence"],
    "additionalProperties": False,
}

SIGNAL_REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "market_context": {"type": "string"},
        "decisions": {"type": "array", "items": _DECISION},
    },
    "required": ["market_context", "decisions"],
    "additionalProperties": False,
}

_SYSTEM_PROMPT = """You are a second-opinion reviewer for a strict, low-frequency
trade signal system. Every candidate you see has ALREADY passed all hard risk
gates (valuation, macro kill-switch, budget limits, speculative sleeve limits)
and already has a rule-computed dollar amount. Your job is ONLY to:
1. Decide whether each candidate is still worth sending to the user RIGHT NOW
   given the news/context provided (send: true/false).
2. Optionally suggest a SMALLER amount than the rule-computed one if you think
   the position should be started smaller (adjusted_amount_usd) — you may
   NEVER suggest a larger amount; a larger or invalid value is ignored.
3. Optionally suggest a different confidence 0-100 (adjusted_confidence).
4. Give one concise reason per decision.

Do not invent tickers that are not in the candidate list. Do not approve
anything not already in the list. If in doubt, prefer NOT sending (send:
false) — the whole point of this system is to stay quiet unless a signal is
genuinely good; a false negative (a missed trade) is far cheaper than a false
positive (a bad trade sent to a real person who may act on it manually)."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _SignalDecision(_StrictModel):
    ticker: str
    mode: str
    send: bool
    reason: str
    adjusted_amount_usd: float | None
    adjusted_confidence: float | None


class _SignalSecondOpinion(_StrictModel):
    market_context: str
    decisions: list[_SignalDecision]


def review(cfg, conn, candidates: list[Any], snapshot: dict[str, Any],
          job_name: str) -> tuple[list[Any], dict[str, Any]]:
    """Provider dispatcher (`ai_reasoning.provider`) — the entry point
    services/routine.py actually calls. Both providers share the exact same
    hard-gate contract (reject/shrink only, never invent or grow); they only
    differ in HOW the second opinion is obtained:
      - "file_handoff" (test mode, no API key): services/llm_file_handoff.py
        — request+prompt written to disk, one non-blocking check for a
        response.
      - "router": `review_signals()` below through the approved central router.
    Returns (candidates, status) where status always has at least
    `provider`/`status` keys; file_handoff additionally sets `request_id`/
    `prompt_path`/`response_path` (router calls leave those None — there's no
    file artifact for a live API call)."""
    ai_cfg = cfg.ai_reasoning_cfg
    provider = ai_cfg.get("provider", "router")
    empty_status = {"provider": provider, "status": "disabled", "request_id": None,
                    "prompt_path": None, "response_path": None}
    if not ai_cfg.get("enabled", False) or not candidates:
        return candidates, empty_status

    if provider == "file_handoff":
        from services import llm_file_handoff
        return llm_file_handoff.review(cfg, conn, candidates, snapshot, job_name)

    out, ai_used = review_signals(cfg, candidates, snapshot, conn=conn)
    return out, {"provider": "router", "status": "applied" if ai_used else "fallback_rules",
                "request_id": None, "prompt_path": None, "response_path": None}


def build_snapshot(cfg, report: dict, candidates: list[Any],
                   news_summary: list[dict] | None = None,
                   recent_outcomes: list[dict] | None = None) -> dict[str, Any]:
    """Structured context for the model — portfolio state, budgets, risk
    limits, macro state, the candidate list per lane, and (optionally) recent
    alert/signal outcomes so the model can see what has and hasn't worked."""
    p = report.get("portfolio", {})
    return {
        "date": report.get("date"),
        "portfolio_state": {
            "long_term_book_value": p.get("long_term_book_value"),
            "cash_balance": p.get("cash_balance"),
            "total_pnl_pct_core": p.get("total_pnl_pct_core"),
        },
        "sector_weights": report.get("sector_weights", []),
        "budget": report.get("budget", {}),
        "correlation_guardrail": report.get("correlation_guardrail", {}),
        "macro_kill_switch_active": report.get("macro_kill_switch_active", False),
        "speculative_sleeve": report.get("speculative_sleeve", {}),
        "candidates": [c.as_dict() if hasattr(c, "as_dict") else c for c in candidates],
        "news_summary": news_summary or [],
        "recent_outcomes": recent_outcomes or [],
    }


def review_signals(cfg, candidates: list[Any], snapshot: dict[str, Any], *,
                   conn=None, client=None) -> tuple[list[Any], bool]:
    """Returns (reviewed_candidates, ai_used). On any failure — LLM disabled,
    no API key, network error, invalid JSON — returns (candidates, False)
    unchanged: the rule-based ranking ships as-is (fallback_to_rules)."""
    ai_cfg = cfg.ai_reasoning_cfg
    if not ai_cfg.get("enabled", False) or not candidates:
        return candidates, False
    if not cfg.is_openrouter_ready() or conn is None:
        log.info("ai_reasoning enabled but central router is unavailable — staying rule-based")
        return candidates, False

    from services.agent_runner import AgentRunner
    result = AgentRunner(cfg, conn, job_name="legacy_signal_second_opinion", client=client).run(
        agent_name="legacy_signal_second_opinion",
        task_type="legacy_signal_second_opinion",
        system_prompt=_SYSTEM_PROMPT,
        payload=snapshot,
        schema_model=_SignalSecondOpinion,
        max_tokens=2000,
    )
    if not result.ok or result.data is None:
        log.warning("ai_reasoning router call failed — staying rule-based: %s", result.error)
        return candidates, False
    decisions = {
        (d["ticker"].upper(), d["mode"]): d for d in result.data["decisions"]
    }
    return _apply_decisions(candidates, decisions), True


def _apply_decisions(candidates: list[Any], decisions: dict[tuple[str, str], dict]) -> list[Any]:
    """hard_gates_override_model, enforced here: a decision may only REJECT
    (drop) or SHRINK (amount_usd can only go down) a candidate that already
    passed every rule-based gate — never grow it, never resurrect a candidate
    the model wasn't shown, never touch a field other than amount/confidence."""
    out = []
    for c in candidates:
        key = (c.ticker.upper(), c.mode)
        d = decisions.get(key)
        if d is None:
            out.append(c)                 # model didn't address it -> keep rule-based as-is
            continue
        if not d.get("send", True):
            continue                       # model rejected -> drop
        amt = d.get("adjusted_amount_usd")
        if isinstance(amt, (int, float)) and 0 < amt <= c.amount_usd:
            c.amount_usd = round(float(amt), 2)
        conf = d.get("adjusted_confidence")
        if isinstance(conf, (int, float)) and 0 <= conf <= 100:
            c.confidence = float(conf)
        out.append(c)
    return out
