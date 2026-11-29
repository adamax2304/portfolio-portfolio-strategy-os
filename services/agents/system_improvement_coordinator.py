"""Turns recurring, evidenced quality findings into human-review proposals."""
from __future__ import annotations

from typing import Any

from services.agent_runner import AgentRunner
from services.agent_schemas import SystemImprovementCoordinatorOutput

AGENT_NAME = "system_improvement_coordinator"
PROMPT = "prompts/agents/system_improvement_coordinator.md"


def run(cfg, conn, payload: dict[str, Any], *, client=None,
        run_id: int | None = None, job_name: str | None = None) -> dict[str, Any]:
    settings = cfg.quality_oversight_cfg.get("llm", {}) or {}
    result = AgentRunner(
        cfg, conn, run_id=run_id,
        job_name=job_name or "quality_coordinator", client=client,
    ).run(
        agent_name=AGENT_NAME, task_type="system_improvement_analysis", prompt_file=PROMPT,
        payload=payload, schema_model=SystemImprovementCoordinatorOutput,
        max_tokens=int(settings.get("coordinator_max_tokens", 1800)),
        mode="quality", max_repair_attempts=0,
        request_timeout_seconds=float(settings.get("timeout_seconds", 45)),
    )
    if not result.ok or not result.data:
        return {
            "status": result.status, "calls": 1, "cost_usd": result.cost_usd,
            "agent_run_id": result.agent_run_id, "error": result.error,
        }
    data = dict(result.data)
    data["do_not_auto_apply"] = True
    for proposal in data.get("proposals") or []:
        proposal["do_not_auto_apply"] = True
    return {
        **data, "calls": 1, "cost_usd": result.cost_usd,
        "agent_run_id": result.agent_run_id,
    }
