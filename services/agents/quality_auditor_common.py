"""Shared runner for report-only mode quality auditors."""
from __future__ import annotations

from typing import Any

from services.agent_runner import AgentRunner
from services.agent_schemas import QualityAuditorOutput


MODE_AGENTS = {
    "OPPORTUNITY": (
        "opportunity_quality_auditor",
        "prompts/agents/opportunity_quality_auditor.md",
    ),
    "EMERGING": (
        "emerging_discovery_quality_auditor",
        "prompts/agents/emerging_discovery_quality_auditor.md",
    ),
    "MOMENTUM": (
        "momentum_quality_auditor",
        "prompts/agents/momentum_quality_auditor.md",
    ),
    "SWING": (
        "swing_quality_auditor",
        "prompts/agents/swing_quality_auditor.md",
    ),
    "CORE": (
        "core_quality_auditor",
        "prompts/agents/core_quality_auditor.md",
    ),
}


def run_mode(cfg, conn, mode: str, payload: dict[str, Any], *, client=None,
             run_id: int | None = None, job_name: str | None = None,
             recovery: bool = False) -> dict[str, Any]:
    normalized = mode.upper()
    if normalized not in MODE_AGENTS:
        raise ValueError(f"unsupported quality mode: {mode}")
    agent_name, prompt_file = MODE_AGENTS[normalized]
    runner = AgentRunner(
        cfg, conn, run_id=run_id,
        job_name=job_name or f"quality_{normalized.lower()}", client=client,
    )
    settings = cfg.quality_oversight_cfg.get("llm", {}) or {}
    token_key = "core_auditor_max_tokens" if normalized == "CORE" else "auditor_max_tokens"
    tokens_by_mode = settings.get("max_tokens_by_mode", {}) or {}
    timeouts_by_mode = settings.get("timeout_seconds_by_mode", {}) or {}
    max_tokens = int(tokens_by_mode.get(
        normalized.lower(), settings.get(token_key, 2000 if normalized == "CORE" else 1800)
    ))
    timeout_seconds = float(timeouts_by_mode.get(
        normalized.lower(), settings.get("timeout_seconds", 45)
    ))
    if recovery:
        recovery_tokens = int(settings.get("recovery_max_tokens", max_tokens))
        max_tokens = max(max_tokens, recovery_tokens) if normalized == "EMERGING" else recovery_tokens
        timeout_seconds = float(settings.get("recovery_timeout_seconds", timeout_seconds))
    result = runner.run(
        # Router policy maps this report-only, supplied-data audit to the
        # routine structured model. Gemini rejects this intentionally rich
        # schema as "too many states"; this route avoids a failed call.
        agent_name=agent_name, task_type="quality_audit", prompt_file=prompt_file,
        payload=payload, schema_model=QualityAuditorOutput,
        max_tokens=max_tokens,
        mode=normalized.lower(), max_repair_attempts=0,
        allow_provider_retry=False,
        request_timeout_seconds=timeout_seconds,
    )
    if not result.ok or not result.data:
        return {
            "status": result.status, "mode": normalized, "calls": 1,
            "cost_usd": result.cost_usd, "agent_run_id": result.agent_run_id,
            "error": result.error,
        }
    data = dict(result.data)
    if data.get("mode") != normalized:
        return {
            "status": "mode_mismatch", "mode": normalized, "calls": 1,
            "cost_usd": result.cost_usd, "agent_run_id": result.agent_run_id,
        }
    data["do_not_auto_apply"] = True
    return {
        **data, "calls": 1, "cost_usd": result.cost_usd,
        "agent_run_id": result.agent_run_id,
    }
