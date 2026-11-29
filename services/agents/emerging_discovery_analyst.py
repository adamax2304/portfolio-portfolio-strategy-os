"""Semantic material-business-change classifier; never an investment decision."""
from __future__ import annotations

from typing import Any

from services.agent_schemas import EmergingDiscoveryAnalystOutput
from services.agents.emerging_common import research_payload, run_cached

AGENT_NAME = "emerging_discovery_analyst"
PROMPT = "prompts/agents/emerging_discovery_analyst.md"


def review(cfg: Any, conn: Any, runner: Any, ticker: str,
           candidate_pack: dict[str, Any]) -> dict[str, Any]:
    payload = research_payload(cfg, candidate_pack)
    ttl = float(cfg.agent_system_cfg.get("cache_ttl_hours", {}).get(AGENT_NAME, 12))
    return run_cached(
        cfg, conn, runner, agent_name=AGENT_NAME, prompt_file=PROMPT,
        schema_model=EmergingDiscoveryAnalystOutput, ticker=ticker, payload=payload,
        task_type="emerging_business_change_analysis", max_tokens=1800, ttl_hours=ttl,
    )
