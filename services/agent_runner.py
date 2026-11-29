"""Common prompt, budget, API, validation and persistence runner for agents."""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from app.config import PROJECT_ROOT
from services import agent_storage, llm_router
from services.llm_budget import estimate_tokens
from services.llm_openrouter import LLMResult, complete_json

SchemaT = TypeVar("SchemaT", bound=BaseModel)
log = logging.getLogger("agent_runner")


def _compact_recovery_context(value: Any, *, depth: int = 0) -> Any:
    """Keep decision evidence while shrinking a retry after output truncation."""
    if depth >= 4:
        return "[nested context omitted]"
    if isinstance(value, str):
        return value if len(value) <= 1200 else value[:1200] + "... [truncated]"
    if isinstance(value, dict):
        items = list(value.items())
        compact = {
            str(key): _compact_recovery_context(item, depth=depth + 1)
            for key, item in items[:30]
        }
        if len(items) > 30:
            compact["_omitted_fields"] = len(items) - 30
        return compact
    if isinstance(value, (list, tuple)):
        compact = [
            _compact_recovery_context(item, depth=depth + 1)
            for item in list(value)[:10]
        ]
        if len(value) > 10:
            compact.append({"_omitted_items": len(value) - 10})
        return compact
    return value


@dataclass
class AgentRunResult:
    ok: bool
    status: str
    data: dict[str, Any] | None
    agent_run_id: int
    model: str
    cost_usd: float
    error: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    request_id: str | None = None
    selected_tier: str | None = None
    routing_reason: str | None = None
    review_model: str | None = None
    model_disagreement: bool = False


class AgentRunner:
    def __init__(self, cfg, conn, *, run_id: int | None = None,
                 job_name: str | None = None, client=None) -> None:
        self.cfg = cfg
        self.conn = conn
        self.run_id = run_id
        self.job_name = job_name
        self.client = client

    def run(self, *, agent_name: str, task_type: str, prompt_file: str | None = None,
            system_prompt: str | None = None,
            payload: dict[str, Any], schema_model: type[SchemaT], max_tokens: int,
            ticker: str | None = None, mode: str | None = None,
            max_repair_attempts: int | None = None,
            allow_provider_retry: bool = True,
            request_timeout_seconds: float | None = None,
            task_metadata: dict[str, Any] | llm_router.LLMTaskContext | None = None,
            shadow_tiers: list[str] | tuple[str, ...] | None = None) -> AgentRunResult:
        started = time.perf_counter()
        if isinstance(task_metadata, llm_router.LLMTaskContext):
            context = task_metadata
            if context.agent_name != agent_name or context.task_type != task_type:
                raise ValueError("task metadata must match agent_name and task_type")
        else:
            context = llm_router.task_context(
                agent_name, task_type, **dict(task_metadata or {})
            )
        request_id = str(uuid4())
        try:
            if system_prompt is not None:
                prompt = str(system_prompt)
            elif prompt_file:
                prompt = (PROJECT_ROOT / prompt_file).read_text(encoding="utf-8")
            else:
                raise ValueError("prompt_file or system_prompt is required")
        except Exception as exc:
            error = f"prompt_load_error: {exc}"
            review_cfg = self.cfg.llm_router_cfg.get("independent_review", {})
            route = llm_router.select_route(
                context,
                low_confidence_threshold=float(
                    review_cfg.get("low_confidence_threshold", 45.0)
                ),
            )
            agent_storage.start_llm_routing_request(
                self.conn, request_id=request_id, run_id=self.run_id,
                job_name=self.job_name, agent_name=agent_name, task_type=task_type,
                selected_tier=route.primary_tier.value,
                selected_model=route.selected_model,
                routing_reason=route.routing_reason,
                escalation_reason=route.escalation_reason,
                metadata=context.as_dict(), ticker=ticker, mode=mode,
                independent_review_required=route.independent_review,
                review_model=route.review_model,
            )
            agent_storage.finish_llm_routing_request(
                self.conn, request_id, status="prompt_error", latency_ms=round(
                    (time.perf_counter() - started) * 1000, 1
                ), final_downstream_action="NO_ACTION",
            )
            run_id = agent_storage.save_agent_run(
                self.conn, run_id=self.run_id, job_name=self.job_name,
                agent_name=agent_name, model=route.selected_model, status="prompt_error",
                input_data=payload, output_data=None, schema_valid=False,
                fallback_used=True, ticker=ticker, mode=mode, error=error,
            )
            return AgentRunResult(
                False, "prompt_error", None, run_id, route.selected_model, 0.0,
                error, round((time.perf_counter() - started) * 1000, 1),
                request_id=request_id, selected_tier=route.primary_tier.value,
                routing_reason=route.routing_reason,
            )

        if mode == "emerging_discovery":
            payload = agent_storage.with_verified_release_context(
                self.conn, agent_name, ticker, payload
            )
        from services import core_strategy_context
        payload = core_strategy_context.agent_payload(
            self.conn, payload, agent_name=agent_name, mode=mode, ticker=ticker)
        if payload.get("current_core_strategy_context"):
            prompt += "\n\n" + core_strategy_context.PROMPT_NOTICE
        from services import core_output_quality
        check_core_output = core_output_quality.applies(agent_name, mode, payload)
        if check_core_output:
            payload = {**payload, "core_output_contract_version": core_output_quality.VERSION}
            prompt += "\n\n" + core_output_quality.PROMPT_NOTICE
        if self.client is None:
            try:
                from services import agent_gap_research
                payload = agent_gap_research.enrich(
                    self.cfg, self.conn, payload, ticker=ticker, mode=mode,
                    agent_name=agent_name,
                )
                if not ticker or ticker == "__batch__":
                    payload = agent_gap_research.enrich_batch(
                        self.cfg, self.conn, payload, agent_name=agent_name,
                    )
            except Exception as exc:
                log.warning("%s gap research unavailable: %s", agent_name, type(exc).__name__)
                payload = {**payload, "agent_web_research": {"status": "UNAVAILABLE"}}
        serialized_payload = json.dumps(payload, ensure_ascii=False, default=str)
        context = llm_router.with_runtime_metadata(
            context,
            context_length=estimate_tokens(prompt + "\n" + serialized_payload),
            source_count=llm_router.infer_source_count(payload),
            evidence_conflict=llm_router.infer_evidence_conflict(payload),
        )
        review_cfg = self.cfg.llm_router_cfg.get("independent_review", {})
        route = llm_router.select_route(
            context,
            low_confidence_threshold=float(
                review_cfg.get("low_confidence_threshold", 45.0)
            ),
        )
        model = route.selected_model
        agent_storage.start_llm_routing_request(
            self.conn, request_id=request_id, run_id=self.run_id,
            job_name=self.job_name, agent_name=agent_name, task_type=task_type,
            selected_tier=route.primary_tier.value, selected_model=model,
            routing_reason=route.routing_reason,
            escalation_reason=route.escalation_reason,
            metadata=context.as_dict(), ticker=ticker, mode=mode,
            independent_review_required=route.independent_review,
            review_model=route.review_model,
        )

        repair_attempts = (
            int(max_repair_attempts) if max_repair_attempts is not None else
            int(self.cfg.agent_system_cfg.get("max_repair_attempts", 1))
        )
        attempts = 1 + max(0, repair_attempts)
        current_payload = payload
        total_cost = 0.0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_retries = 0
        last: LLMResult | None = None
        validation_error: str | None = None
        for attempt in range(attempts):
            last = complete_json(
                self.cfg, conn=self.conn, agent_name=agent_name,
                selected_tier=route.primary_tier.value, selected_model=model,
                system_prompt=prompt, user_payload=current_payload,
                json_schema=schema_model.model_json_schema(), max_tokens=max_tokens,
                run_id=self.run_id, job_name=self.job_name, client=self.client,
                allow_provider_retry=allow_provider_retry,
                timeout_seconds=request_timeout_seconds,
                request_id=request_id, task_type=task_type,
            )
            total_cost += float(last.actual_cost_usd
                                if last.actual_cost_usd is not None
                                else last.estimated_cost_usd)
            total_prompt_tokens += int(last.prompt_tokens)
            total_completion_tokens += int(last.completion_tokens)
            total_retries += int(last.retry_count) + (1 if attempt > 0 else 0)
            if last.ok and last.data is not None:
                try:
                    validated = schema_model.model_validate(last.data).model_dump()
                    from services import agent_grounding
                    validated = agent_grounding.enforce(
                        validated, payload, agent_name=agent_name
                    )
                    if check_core_output:
                        validated = core_output_quality.review(validated)
                    validated = agent_storage.normalize_output_confidences(validated)
                    latency_ms = round((time.perf_counter() - started) * 1000, 1)
                    before, amount_before, confidence_before = _decision_context(payload)
                    after = _output_decision(validated)
                    amount_after = _output_amount(validated, amount_before)
                    confidence_after = _output_confidence(validated, confidence_before)

                    output_review, output_review_reason = llm_router.should_review_after_output(
                        context, confidence_after,
                        low_confidence_threshold=float(
                            review_cfg.get("low_confidence_threshold", 45.0)
                        ),
                    )
                    review_required = bool(route.independent_review or output_review)
                    review_status: str | None = None
                    review_model: str | None = None
                    disagreement = False
                    if review_required:
                        review_model = llm_router.model_for_tier(llm_router.LLMTier.REVIEW)
                        review_prompt = (
                            "Independently analyze the original evidence package. "
                            "Do not assume, endorse, or rebut another model's conclusion; "
                            "return your own result under the same schema.\n\n" + prompt
                        )
                        review = complete_json(
                            self.cfg, conn=self.conn, agent_name=agent_name,
                            selected_tier=llm_router.LLMTier.REVIEW.value,
                            selected_model=review_model, system_prompt=review_prompt,
                            user_payload=payload,
                            json_schema=schema_model.model_json_schema(),
                            max_tokens=max_tokens, run_id=self.run_id,
                            job_name=self.job_name, client=self.client,
                            allow_provider_retry=allow_provider_retry,
                            timeout_seconds=request_timeout_seconds,
                            request_id=request_id, task_type=task_type, is_review=True,
                        )
                        total_cost += float(
                            review.actual_cost_usd if review.actual_cost_usd is not None
                            else review.estimated_cost_usd
                        )
                        total_prompt_tokens += int(review.prompt_tokens)
                        total_completion_tokens += int(review.completion_tokens)
                        total_retries += int(review.retry_count)
                        if not review.ok or review.data is None:
                            review_status = f"unavailable:{review.status}"
                            validation_error = review.error or review.status
                            latency_ms = round((time.perf_counter() - started) * 1000, 1)
                            agent_run_id = agent_storage.save_agent_run(
                                self.conn, run_id=self.run_id, job_name=self.job_name,
                                agent_name=agent_name, model=model,
                                status="review_unavailable", input_data=payload,
                                output_data={"primary": validated}, schema_valid=True,
                                fallback_used=bool(total_retries), ticker=ticker, mode=mode,
                                error=validation_error, cost_usd=total_cost,
                                latency_ms=latency_ms, input_tokens=total_prompt_tokens,
                                output_tokens=total_completion_tokens,
                            )
                            agent_storage.finish_llm_routing_request(
                                self.conn, request_id, status="review_unavailable",
                                prompt_tokens=total_prompt_tokens,
                                completion_tokens=total_completion_tokens,
                                cost_usd=total_cost, latency_ms=latency_ms,
                                structured_output_valid=True, retry_count=total_retries,
                                confidence=confidence_after, review_status=review_status,
                                final_downstream_action="NO_ACTION",
                                escalation_reason=(output_review_reason
                                                   or route.escalation_reason),
                                independent_review_required=True,
                            )
                            return AgentRunResult(
                                False, "review_unavailable", None, agent_run_id, model,
                                total_cost, validation_error, latency_ms,
                                total_prompt_tokens, total_completion_tokens,
                                request_id, route.primary_tier.value,
                                route.routing_reason, review_model, False,
                            )
                        try:
                            independent = schema_model.model_validate(review.data).model_dump()
                            from services import agent_grounding
                            independent = agent_grounding.enforce(
                                independent, payload, agent_name=agent_name
                            )
                            if check_core_output:
                                independent = core_output_quality.review(independent)
                            independent = agent_storage.normalize_output_confidences(independent)
                        except ValidationError as exc:
                            review_status = "schema_error"
                            validation_error = str(exc)[:2000]
                            latency_ms = round((time.perf_counter() - started) * 1000, 1)
                            agent_run_id = agent_storage.save_agent_run(
                                self.conn, run_id=self.run_id, job_name=self.job_name,
                                agent_name=agent_name, model=model,
                                status="review_unavailable", input_data=payload,
                                output_data={"primary": validated}, schema_valid=True,
                                fallback_used=bool(total_retries), ticker=ticker, mode=mode,
                                error=validation_error, cost_usd=total_cost,
                                latency_ms=latency_ms, input_tokens=total_prompt_tokens,
                                output_tokens=total_completion_tokens,
                            )
                            agent_storage.finish_llm_routing_request(
                                self.conn, request_id, status="review_unavailable",
                                prompt_tokens=total_prompt_tokens,
                                completion_tokens=total_completion_tokens,
                                cost_usd=total_cost, latency_ms=latency_ms,
                                structured_output_valid=True, retry_count=total_retries,
                                confidence=confidence_after, review_status=review_status,
                                final_downstream_action="NO_ACTION",
                                escalation_reason=(output_review_reason
                                                   or route.escalation_reason),
                                independent_review_required=True,
                            )
                            return AgentRunResult(
                                False, "review_unavailable", None, agent_run_id, model,
                                total_cost, validation_error, latency_ms,
                                total_prompt_tokens, total_completion_tokens,
                                request_id, route.primary_tier.value,
                                route.routing_reason, review_model, False,
                            )
                        disagreement = llm_router.materially_disagrees(validated, independent)
                        review_status = "disagreed" if disagreement else "agreed"
                        if disagreement:
                            latency_ms = round((time.perf_counter() - started) * 1000, 1)
                            agent_run_id = agent_storage.save_agent_run(
                                self.conn, run_id=self.run_id, job_name=self.job_name,
                                agent_name=agent_name, model=model,
                                status="model_disagreement", input_data=payload,
                                output_data={
                                    "primary": validated, "independent_review": independent,
                                    "MODEL_DISAGREEMENT": True,
                                }, schema_valid=True, fallback_used=bool(total_retries),
                                ticker=ticker, mode=mode, cost_usd=total_cost,
                                latency_ms=latency_ms, input_tokens=total_prompt_tokens,
                                output_tokens=total_completion_tokens,
                            )
                            agent_storage.finish_llm_routing_request(
                                self.conn, request_id, status="model_disagreement",
                                prompt_tokens=total_prompt_tokens,
                                completion_tokens=total_completion_tokens,
                                cost_usd=total_cost, latency_ms=latency_ms,
                                structured_output_valid=True, retry_count=total_retries,
                                confidence=confidence_after, review_status=review_status,
                                model_disagreement=True,
                                final_downstream_action="MODEL_DISAGREEMENT",
                                escalation_reason=(output_review_reason
                                                   or route.escalation_reason),
                                independent_review_required=True,
                            )
                            return AgentRunResult(
                                False, "model_disagreement", None, agent_run_id, model,
                                total_cost, "independent analyses materially disagree",
                                latency_ms, total_prompt_tokens, total_completion_tokens,
                                request_id, route.primary_tier.value,
                                route.routing_reason, review_model, True,
                            )

                    agent_run_id = agent_storage.save_agent_run(
                        self.conn, run_id=self.run_id, job_name=self.job_name,
                        agent_name=agent_name, model=last.model, status="ok",
                        input_data=payload, output_data=validated, schema_valid=True,
                        fallback_used=bool(total_retries), ticker=ticker, mode=mode,
                        cost_usd=total_cost, latency_ms=latency_ms,
                        input_tokens=total_prompt_tokens,
                        output_tokens=total_completion_tokens,
                        decision_before=before, decision_after=after,
                        amount_before=amount_before, amount_after=amount_after,
                        confidence_before=confidence_before,
                        confidence_after=confidence_after,
                        impact_type=_impact_type(before, after, amount_before, amount_after,
                                                 confidence_before, confidence_after),
                    )
                    agent_storage.finish_llm_routing_request(
                        self.conn, request_id, status="ok",
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        cost_usd=total_cost, latency_ms=latency_ms,
                        structured_output_valid=True, retry_count=total_retries,
                        confidence=confidence_after, review_status=review_status,
                        model_disagreement=False,
                        final_downstream_action=after,
                        escalation_reason=(output_review_reason or route.escalation_reason),
                        independent_review_required=review_required,
                    )
                    self._run_shadows(
                        parent_request_id=request_id, agent_name=agent_name,
                        task_type=task_type, prompt=prompt, payload=payload,
                        schema_model=schema_model, max_tokens=max_tokens,
                        primary_tier=route.primary_tier.value,
                        timeout_seconds=request_timeout_seconds,
                        shadow_tiers=shadow_tiers,
                    )
                    return AgentRunResult(
                        True, "ok", validated, agent_run_id, model, total_cost,
                        latency_ms=latency_ms, prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        request_id=request_id, selected_tier=route.primary_tier.value,
                        routing_reason=route.routing_reason, review_model=review_model,
                        model_disagreement=False,
                    )
                except ValidationError as exc:
                    validation_error = str(exc)[:2000]
            else:
                validation_error = last.error

            if attempt + 1 < attempts and last.status in {"invalid_json", "ok", "truncated"}:
                if last.status == "truncated":
                    current_payload = {
                        "original_context": _compact_recovery_context(payload),
                        "repair_instruction": (
                            "The prior response hit the output limit. Return concise JSON only, "
                            "matching every required schema field without prose or repetition."
                        ),
                        "validation_error": validation_error,
                    }
                else:
                    current_payload = {
                        "original_context": payload,
                        "repair_instruction": "Return only valid JSON matching the supplied schema.",
                        "invalid_output": (last.raw_text or "")[:4000],
                        "validation_error": validation_error,
                    }
                continue
            break

        status = "schema_error" if last and last.status == "ok" else (last.status if last else "error")
        raw_output = None
        if (last and last.raw_text
                and self.cfg.agent_system_cfg.get("save_raw_llm_responses", True)):
            raw_output = {"raw_text": last.raw_text[:12000]}
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        agent_run_id = agent_storage.save_agent_run(
            self.conn, run_id=self.run_id, job_name=self.job_name,
            agent_name=agent_name, model=(last.model if last else model), status=status,
            input_data=payload, output_data=raw_output, schema_valid=False,
            fallback_used=bool(total_retries), ticker=ticker, mode=mode,
            error=validation_error, cost_usd=total_cost, latency_ms=latency_ms,
            input_tokens=total_prompt_tokens,
            output_tokens=total_completion_tokens,
        )
        agent_storage.finish_llm_routing_request(
            self.conn, request_id, status=status,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            cost_usd=total_cost, latency_ms=latency_ms,
            structured_output_valid=False, retry_count=total_retries,
            final_downstream_action="NO_ACTION",
        )
        return AgentRunResult(
            False, status, None, agent_run_id, model, total_cost, validation_error,
            latency_ms=latency_ms, prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens, request_id=request_id,
            selected_tier=route.primary_tier.value,
            routing_reason=route.routing_reason,
        )

    def _run_shadows(self, *, parent_request_id: str, agent_name: str,
                     task_type: str, prompt: str, payload: dict[str, Any],
                     schema_model: type[SchemaT], max_tokens: int,
                     primary_tier: str, timeout_seconds: float | None,
                     shadow_tiers: list[str] | tuple[str, ...] | None) -> None:
        shadow_cfg = self.cfg.llm_router_cfg.get("shadow", {})
        configured = shadow_cfg.get("tiers", []) if shadow_cfg.get("enabled", False) else []
        requested = list(shadow_tiers) if shadow_tiers is not None else list(configured)
        for tier_value in dict.fromkeys(str(value).lower() for value in requested):
            if tier_value == primary_tier:
                continue
            try:
                tier = llm_router.LLMTier(tier_value)
                model = llm_router.model_for_tier(tier)
            except (ValueError, llm_router.ModelNotApprovedError):
                continue
            started = time.perf_counter()
            result = complete_json(
                self.cfg, conn=self.conn, agent_name=agent_name,
                selected_tier=tier.value, selected_model=model,
                system_prompt=(
                    "SHADOW EVALUATION: analyze independently. This output is recorded "
                    "for evaluation and must not affect any downstream action.\n\n" + prompt
                ),
                user_payload=payload, json_schema=schema_model.model_json_schema(),
                max_tokens=max_tokens, run_id=self.run_id, job_name=self.job_name,
                client=self.client, allow_provider_retry=False,
                timeout_seconds=timeout_seconds, request_id=parent_request_id,
                task_type=task_type, is_shadow=True,
            )
            output: dict[str, Any] | None = None
            valid = False
            error = result.error
            if result.ok and result.data is not None:
                try:
                    output = schema_model.model_validate(result.data).model_dump()
                    valid = True
                except ValidationError as exc:
                    error = str(exc)[:2000]
            agent_storage.save_llm_shadow_evaluation(
                self.conn, parent_request_id=parent_request_id,
                selected_tier=tier.value, selected_model=model,
                status="ok" if valid else result.status,
                schema_valid=valid, output_data=output, error=error,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                cost_usd=float(
                    result.actual_cost_usd if result.actual_cost_usd is not None
                    else result.estimated_cost_usd
                ),
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
            )


def _decision_context(payload: dict[str, Any]) -> tuple[str | None, float | None, float | None]:
    candidate = payload.get("candidate") or {}
    if not candidate and isinstance(payload.get("candidates"), list) and len(payload["candidates"]) == 1:
        candidate = payload["candidates"][0]
    return (
        candidate.get("action") or candidate.get("decision"),
        _float(candidate.get("amount_usd")),
        _confidence_percent(candidate.get("confidence")),
    )


def _output_decision(output: dict[str, Any]) -> str | None:
    return (output.get("verdict") or output.get("decision_support")
            or output.get("recommended_signal_state") or output.get("decision"))


def _output_amount(output: dict[str, Any], fallback: float | None) -> float | None:
    if isinstance(output.get("decisions"), list) and len(output["decisions"]) == 1:
        output = output["decisions"][0]
    value = _float(output.get("adjusted_amount_usd"))
    return fallback if value is None else value


def _output_confidence(output: dict[str, Any], fallback: float | None) -> float | None:
    if isinstance(output.get("decisions"), list) and len(output["decisions"]) == 1:
        return _confidence_percent(output["decisions"][0].get("adjusted_confidence")) or fallback
    return _confidence_percent(output.get("confidence")) or fallback


def _float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _confidence_percent(value: Any) -> float | None:
    return agent_storage.normalize_confidence(value)[0]


def _impact_type(before: str | None, after: str | None,
                 amount_before: float | None, amount_after: float | None,
                 confidence_before: float | None,
                 confidence_after: float | None) -> str:
    if after in {"reject", "REJECT", "weakens"}:
        return "VETO" if after in {"reject", "REJECT"} else "DOWNGRADE"
    if before and after and before.casefold() != after.casefold():
        return "DOWNGRADE"
    if amount_before is not None and amount_after is not None and amount_after < amount_before:
        return "SIZE_REDUCTION"
    if (confidence_before is not None and confidence_after is not None
            and confidence_after < confidence_before):
        return "CONFIDENCE_REDUCTION"
    return "CONTEXT_ONLY" if after else "NO_IMPACT"
