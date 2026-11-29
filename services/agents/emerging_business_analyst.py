"""Falsifiable pre-Opportunity mini-thesis; output is research-only."""
from __future__ import annotations

from typing import Any

from services.agent_schemas import EmergingBusinessAnalystOutput
from services.agents.emerging_common import research_payload, run_cached

AGENT_NAME = "emerging_business_analyst"
PROMPT = "prompts/agents/emerging_business_analyst.md"


def review(cfg: Any, conn: Any, runner: Any, ticker: str,
           candidate_pack: dict[str, Any], business_review: dict[str, Any],
           theme_review: dict[str, Any]) -> dict[str, Any]:
    payload = research_payload(
        cfg, candidate_pack,
        business_change_review=business_review,
        theme_graph_review=theme_review,
        allowed_decisions=[
            "DROP", "WATCH", "DEEP_RESEARCH", "PROMOTE_TO_OPPORTUNITY",
        ],
        automatic_trades=0,
    )
    ttl = float(cfg.agent_system_cfg.get("cache_ttl_hours", {}).get(AGENT_NAME, 12))
    return run_cached(
        cfg, conn, runner, agent_name=AGENT_NAME, prompt_file=PROMPT,
        schema_model=EmergingBusinessAnalystOutput, ticker=ticker, payload=payload,
        task_type="emerging_business_thesis", max_tokens=3200, ttl_hours=ttl,
    )
