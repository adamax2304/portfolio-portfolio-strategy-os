"""Grounded company/theme causal mapper for the persistent Theme Graph."""
from __future__ import annotations

from typing import Any

from services.agent_schemas import EmergingThemeMapperOutput
from services.agents.emerging_common import research_payload, run_cached

AGENT_NAME = "emerging_theme_mapper"
PROMPT = "prompts/agents/emerging_theme_mapper.md"


def review(cfg: Any, conn: Any, runner: Any, ticker: str,
           candidate_pack: dict[str, Any], business_review: dict[str, Any]) -> dict[str, Any]:
    payload = research_payload(
        cfg, candidate_pack, business_change_review=business_review,
    )
    ttl = float(cfg.agent_system_cfg.get("cache_ttl_hours", {}).get(AGENT_NAME, 72))
    return run_cached(
        cfg, conn, runner, agent_name=AGENT_NAME, prompt_file=PROMPT,
        schema_model=EmergingThemeMapperOutput, ticker=ticker, payload=payload,
        task_type="emerging_theme_causal_analysis", max_tokens=3000, ttl_hours=ttl,
    )
