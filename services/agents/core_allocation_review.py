"""Read-only diversification review for rule-approved CORE candidates."""
from __future__ import annotations

from typing import Any

from services import agent_storage
from services.agent_context import compact_research_brief, signal_dict
from services.agent_schemas import CoreAllocationOutput

AGENT_NAME = "core_allocation_review"
PROMPT = "prompts/agents/core_allocation_review.md"


def review(cfg, runner, candidates: list[Any], report: dict[str, Any],
           briefs: dict[tuple[str, str], dict[str, Any]] | None = None) -> dict[str, Any]:
    briefs = briefs or {}
    outcomes: dict[tuple[str, str], dict[str, Any]] = {}
    calls = 0
    cost = 0.0
    for signal in [s for s in candidates if s.mode == "core"][:3]:
        payload = {
            "candidate": signal_dict(signal),
            "target_allocations": cfg.target_allocations,
            "sector_weights": report.get("sector_weights", []),
            "portfolio": report.get("portfolio", {}),
            "correlation_guardrail": cfg.strategy.get("correlation_guardrail", {}),
            "hard_gate_status": "already_passed_rule_engine",
            "research_brief": compact_research_brief(
                briefs.get((signal.ticker.upper(), signal.mode))
            ),
        }
        ttl = float(getattr(cfg, "agent_system_cfg", {}).get(
            "cache_ttl_hours", {}).get(AGENT_NAME, 168))
        conn = getattr(runner, "conn", None)
        review_data = (agent_storage.cached_agent_output(
            conn, AGENT_NAME, signal.ticker, signal.mode, ttl, payload
        ) if conn is not None else None)
        if review_data is None:
            result = runner.run(
                agent_name=AGENT_NAME, task_type="core_allocation_check", prompt_file=PROMPT,
                payload=payload, schema_model=CoreAllocationOutput, max_tokens=700,
                ticker=signal.ticker, mode=signal.mode,
            )
            calls += 1
            cost += result.cost_usd
            if not result.ok or not result.data:
                continue
            review_data = result.data
        outcomes[(signal.ticker.upper(), signal.mode)] = review_data
        signal.ai_review_details["core_allocation"] = review_data
        if review_data["concentration_risk"] == "high":
            signal.ai_red_flags = list(dict.fromkeys(
                signal.ai_red_flags + ["AI allocation review: high concentration risk"]
            ))
    return {"outcomes": outcomes, "calls": calls, "cost_usd": round(cost, 6)}
