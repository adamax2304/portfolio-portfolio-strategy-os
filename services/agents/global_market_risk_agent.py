"""Conditional explanation layer for deterministic global-risk snapshots."""
from __future__ import annotations

from typing import Any

from services.agent_runner import AgentRunner
from services.agent_schemas import GlobalMarketRiskReviewOutput

AGENT_NAME = "global_market_risk_agent"
PROMPT = "prompts/agents/global_market_risk_agent.md"


def review(cfg, conn, snapshot: dict[str, Any], *, client=None) -> dict[str, Any]:
    runner = AgentRunner(
        cfg, conn, job_name=f"global_risk_{snapshot.get('report_type', 'manual')}",
        client=client,
    )
    payload = {
        "deterministic_regime": snapshot.get("regime"),
        "global_risk_score": snapshot.get("global_score"),
        "structural_risk_score": snapshot.get("structural_score"),
        "structural_status": snapshot.get("structural_status"),
        "tactical_risk_score": snapshot.get("tactical_score"),
        "tactical_regime": snapshot.get("tactical_regime"),
        "blended_raw_regime": snapshot.get("blended_raw_regime"),
        "previous_regime": snapshot.get("previous_regime"),
        "previous_score": snapshot.get("previous_score"),
        "score_change": snapshot.get("score_change"),
        "change_reasons": snapshot.get("change_reasons"),
        "risk_blocks": snapshot.get("blocks"),
        "portfolio_vulnerability": snapshot.get("portfolio_risk"),
        "deterministic_policy_hard_ceiling": snapshot.get("policy"),
        "data_quality": snapshot.get("data_quality"),
        "market_metrics": snapshot.get("metrics"),
    }
    settings = getattr(cfg, "global_market_risk_cfg", {}) or {}
    llm_cfg = settings.get("llm", {})
    result = runner.run(
        agent_name=AGENT_NAME,
        task_type="global_market_risk_analysis",
        prompt_file=PROMPT,
        payload=payload,
        schema_model=GlobalMarketRiskReviewOutput,
        max_tokens=int(llm_cfg.get("max_tokens", 2000)),
    )
    return {
        "ok": result.ok,
        "status": result.status,
        "data": result.data,
        "agent_run_id": result.agent_run_id,
        "model": result.model,
        "cost_usd": result.cost_usd,
        "error": result.error,
    }
