"""OpenRouter structured-output client. No agent may call OpenRouter directly."""
from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import queue
import time
from dataclasses import dataclass
from typing import Any

from services import agent_storage, llm_router
from services.llm_budget import BudgetManager, estimate_cost, estimate_tokens

log = logging.getLogger("llm_openrouter")


@dataclass
class LLMResult:
    ok: bool
    status: str
    data: dict[str, Any] | None
    raw_text: str | None
    model: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    actual_cost_usd: float | None
    error: str | None
    response_id: str | None
    finish_reason: str | None = None
    retry_count: int = 0


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(_field(part, "text") or "") for part in content)
    return str(content or "")


def _provider_compatible_schema(schema: dict[str, Any], *, model: str) -> dict[str, Any]:
    """Remove provider-only schema hints while retaining local validation.

    Google structured output intermittently rejects otherwise valid nested
    schemas containing string/array size keywords with ``INVALID_ARGUMENT``.
    Pydantic still validates the original schema after the response, so these
    presentation hints can be omitted from the provider request without
    weakening the application's contract.
    """
    model_name = str(model).lower()
    if model_name.startswith("meta/"):
        def require_all_properties(value: Any) -> Any:
            if isinstance(value, list):
                return [require_all_properties(item) for item in value]
            if not isinstance(value, dict):
                return value
            result = {key: require_all_properties(item) for key, item in value.items()}
            properties = result.get("properties")
            if isinstance(properties, dict):
                result["required"] = list(properties)
            return result

        return require_all_properties(schema)
    if not model_name.startswith("google/"):
        return schema
    unsupported_hints = {"maxLength", "minLength", "maxItems", "minItems"}

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: clean(item)
                for key, item in value.items()
                if key not in unsupported_hints
            }
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    return clean(schema)


def _create_client(api_key: str, *, timeout_seconds: float = 45.0):
    from openai import OpenAI
    return OpenAI(
        base_url="https://openrouter.ai/api/v1", api_key=api_key,
        timeout=max(float(timeout_seconds), 1.0), max_retries=0,
    )


class OpenRouterWallTimeout(TimeoutError):
    pass


def _serializable_response(response: Any) -> dict[str, Any]:
    usage = _field(response, "usage")
    completion_details = _field(usage, "completion_tokens_details")
    actual_cost = _field(usage, "cost")
    if actual_cost is None and hasattr(usage, "model_extra"):
        actual_cost = (getattr(usage, "model_extra", None) or {}).get("cost")
    choices = _field(response, "choices", []) or []
    choice = choices[0] if choices else None
    message = _field(choice, "message")
    return {
        "id": _field(response, "id"),
        "model": _field(response, "model"),
        "usage": {
            "prompt_tokens": int(_field(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(_field(usage, "completion_tokens", 0) or 0),
            "cost": actual_cost,
            "completion_tokens_details": {
                "reasoning_tokens": int(
                    _field(completion_details, "reasoning_tokens", 0) or 0
                ),
            },
        },
        "choices": [{
            "finish_reason": _field(choice, "finish_reason"),
            "message": {"content": _content_text(_field(message, "content"))},
        }] if choice is not None else [],
    }


def _openrouter_worker(result_queue: Any, api_key: str, socket_timeout: float,
                       request_kwargs: dict[str, Any]) -> None:
    try:
        api = _create_client(api_key, timeout_seconds=socket_timeout)
        response = api.chat.completions.create(**request_kwargs)
        result_queue.put({"ok": True, "response": _serializable_response(response)})
    except BaseException as exc:
        result_queue.put({"ok": False, "error": str(exc)[:1000]})


def _bounded_openrouter_request(api_key: str, *, timeout_seconds: float,
                                request_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Enforce a wall-clock deadline, including providers that stream heartbeats."""
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue(maxsize=1)
    process = context.Process(
        target=_openrouter_worker,
        args=(result_queue, api_key, max(float(timeout_seconds), 1.0), request_kwargs),
        daemon=True,
    )
    process.start()
    process.join(max(float(timeout_seconds), 1.0))
    if process.is_alive():
        process.terminate()
        process.join(5)
        raise OpenRouterWallTimeout(
            f"OpenRouter wall-clock timeout after {float(timeout_seconds):.1f}s"
        )
    try:
        outcome = result_queue.get(timeout=1)
    except queue.Empty as exc:
        raise RuntimeError(
            f"OpenRouter worker exited without a response (exit={process.exitcode})"
        ) from exc
    finally:
        result_queue.close()
    if not outcome.get("ok"):
        raise RuntimeError(str(outcome.get("error") or "OpenRouter worker failed"))
    return dict(outcome["response"])


def _complete_json_once(cfg, *, conn, agent_name: str, selected_tier: str, model: str,
                        system_prompt: str, user_payload: dict[str, Any],
                        json_schema: dict[str, Any], max_tokens: int,
                        temperature: float, run_id: int | None,
                        job_name: str | None, client=None,
                        timeout_seconds: float | None = None,
                        request_id: str | None = None,
                        task_type: str | None = None,
                        retry_index: int = 0,
                        is_review: bool = False,
                        is_shadow: bool = False) -> LLMResult:
    started = time.perf_counter()

    def elapsed_ms() -> float:
        return round((time.perf_counter() - started) * 1000, 1)

    serialized = json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))
    prompt_text = system_prompt + "\n" + serialized
    prompt_tokens = estimate_tokens(prompt_text)
    request_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    default_completion_cap = int(
        cfg.llm_budget_cfg.get("max_completion_tokens_per_call", 2000)
    )
    task_completion_caps = cfg.llm_budget_cfg.get(
        "max_completion_tokens_by_task", {}
    ) or {}
    completion_cap = int(task_completion_caps.get(
        str(task_type or ""), default_completion_cap
    ))
    max_tokens = min(int(max_tokens), completion_cap)

    try:
        llm_router.validate_model(model)
        expected_tier = llm_router.tier_for_model(model).value
        if expected_tier != selected_tier:
            raise llm_router.ModelNotApprovedError(
                f"model/tier mismatch: {model} is {expected_tier}, requested {selected_tier}"
            )
    except llm_router.ModelNotApprovedError as exc:
        error = str(exc)
        agent_storage.log_llm_usage(
            conn, run_id=run_id, job_name=job_name, agent_name=agent_name,
            model=model, model_role=selected_tier, status="prohibited_model",
            error=error, request_hash=request_hash, actual_cost_usd=0.0,
            request_id=request_id, selected_tier=selected_tier, task_type=task_type,
            retry_index=retry_index, is_review=is_review, is_shadow=is_shadow,
            latency_ms=elapsed_ms(),
        )
        return LLMResult(False, "prohibited_model", None, None, model, 0, 0,
                         0.0, 0.0, error, None, retry_count=retry_index)

    if not cfg.openrouter_api_key:
        agent_storage.log_llm_usage(
            conn, run_id=run_id, job_name=job_name, agent_name=agent_name,
            model=model, model_role=selected_tier, prompt_tokens=0, completion_tokens=0,
            estimated_cost_usd=0.0, actual_cost_usd=0.0,
            status="missing_api_key", error="OPENROUTER_API_KEY is not set",
            request_hash=request_hash,
            request_id=request_id, selected_tier=selected_tier, task_type=task_type,
            retry_index=retry_index, is_review=is_review, is_shadow=is_shadow,
            latency_ms=elapsed_ms(),
        )
        return LLMResult(False, "missing_api_key", None, None, model, 0, 0,
                         0.0, 0.0, "OPENROUTER_API_KEY is not set", None,
                         retry_count=retry_index)

    manager = BudgetManager(cfg, conn)
    budget = manager.reserve_spend(
        model=model, model_role=selected_tier, agent_name=agent_name,
        prompt_tokens=prompt_tokens, max_completion_tokens=max_tokens,
        run_id=run_id, job_name=job_name,
    )
    if not budget.allowed:
        agent_storage.log_llm_usage(
            conn, run_id=run_id, job_name=job_name, agent_name=agent_name,
            model=model, model_role=selected_tier,
            estimated_cost_usd=budget.estimated_max_cost_usd,
            actual_cost_usd=0.0, status="budget_exceeded", error=budget.reason,
            request_hash=request_hash,
            request_id=request_id, selected_tier=selected_tier, task_type=task_type,
            retry_index=retry_index, is_review=is_review, is_shadow=is_shadow,
            latency_ms=elapsed_ms(),
        )
        return LLMResult(False, "budget_exceeded", None, None, model, 0, 0,
                         budget.estimated_max_cost_usd, 0.0, budget.reason, None,
                         retry_count=retry_index)

    socket_timeout = (
        float(timeout_seconds) if timeout_seconds is not None else
        float(cfg.llm_router_cfg.get("request_timeout_seconds", 45))
    )
    try:
        api = client or (
            None if timeout_seconds is not None else
            _create_client(cfg.openrouter_api_key, timeout_seconds=socket_timeout)
        )
    except Exception as exc:
        error = f"OpenRouter client unavailable: {exc}"
        agent_storage.log_llm_usage(
            conn, run_id=run_id, job_name=job_name, agent_name=agent_name,
            model=model, model_role=selected_tier, status="client_unavailable", error=error,
            request_hash=request_hash, actual_cost_usd=0.0,
            request_id=request_id, selected_tier=selected_tier, task_type=task_type,
            retry_index=retry_index, is_review=is_review, is_shadow=is_shadow,
            latency_ms=elapsed_ms(),
        )
        manager.release_reservation(budget.reservation_id, "client_error")
        return LLMResult(False, "client_unavailable", None, None, model, 0, 0,
                         0.0, 0.0, error, None, retry_count=retry_index)

    schema_name = "".join(c if c.isalnum() or c == "_" else "_" for c in agent_name)
    reasoning_cfg = llm_router.reasoning_for_tier(
        selected_tier, cfg.llm_router_cfg.get("reasoning", {}),
        task_type=task_type,
    )
    provider_schema = _provider_compatible_schema(json_schema, model=model)
    request_kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": serialized},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name, "strict": True, "schema": provider_schema,
            },
        },
        "temperature": temperature,
        "max_tokens": max_tokens,
        "extra_headers": {
            "HTTP-Referer": "https://local.portfolio-strategy-os",
            "X-Title": "Portfolio Strategy OS",
        },
        "extra_body": {
            "provider": {"require_parameters": True},
            "reasoning": reasoning_cfg,
        },
    }
    try:
        response = (
            _bounded_openrouter_request(
                cfg.openrouter_api_key,
                timeout_seconds=float(timeout_seconds),
                request_kwargs=request_kwargs,
            )
            if api is None else api.chat.completions.create(**request_kwargs)
        )
    except OpenRouterWallTimeout as exc:
        error = str(exc)
        log.warning("%s OpenRouter bounded call timed out via %s: %s", agent_name, model, error)
        agent_storage.log_llm_usage(
            conn, run_id=run_id, job_name=job_name, agent_name=agent_name,
            model=model, model_role=selected_tier, status="timeout", error=error,
            request_hash=request_hash, actual_cost_usd=0.0,
            request_id=request_id, selected_tier=selected_tier, task_type=task_type,
            retry_index=retry_index, is_review=is_review, is_shadow=is_shadow,
            latency_ms=elapsed_ms(),
        )
        manager.release_reservation(budget.reservation_id, "timeout")
        return LLMResult(False, "timeout", None, None, model, 0, 0,
                         0.0, 0.0, error, None, retry_count=retry_index)
    except Exception as exc:
        error = str(exc)[:1000]
        log.warning("%s OpenRouter call failed via %s: %s", agent_name, model, error)
        agent_storage.log_llm_usage(
            conn, run_id=run_id, job_name=job_name, agent_name=agent_name,
            model=model, model_role=selected_tier, status="api_error", error=error,
            request_hash=request_hash, actual_cost_usd=0.0,
            request_id=request_id, selected_tier=selected_tier, task_type=task_type,
            retry_index=retry_index, is_review=is_review, is_shadow=is_shadow,
            latency_ms=elapsed_ms(),
        )
        manager.release_reservation(budget.reservation_id, "api_error")
        return LLMResult(False, "api_error", None, None, model, 0, 0,
                         0.0, 0.0, error, None, retry_count=retry_index)

    usage = _field(response, "usage")
    used_prompt = int(_field(usage, "prompt_tokens", 0) or 0)
    used_completion = int(_field(usage, "completion_tokens", 0) or 0)
    completion_details = _field(usage, "completion_tokens_details")
    reasoning_tokens = int(_field(completion_details, "reasoning_tokens", 0) or 0)
    estimated = estimate_cost(cfg, model, used_prompt, used_completion + reasoning_tokens)
    actual = _field(usage, "cost")
    if actual is None and hasattr(usage, "model_extra"):
        actual = (getattr(usage, "model_extra", None) or {}).get("cost")
    actual = float(actual) if actual is not None else None
    response_id = _field(response, "id")
    choices = _field(response, "choices", []) or []
    choice = choices[0] if choices else None
    finish_reason = str(_field(choice, "finish_reason") or "") or None
    message = _field(choice, "message")
    raw_text = _content_text(_field(message, "content"))

    if finish_reason == "length":
        data = None
        status, ok, error = "truncated", False, "model reached its output-token limit"
    else:
        try:
            data = json.loads(raw_text)
            if not isinstance(data, dict):
                raise ValueError("top-level JSON must be an object")
            status, ok, error = "ok", True, None
        except Exception as exc:
            data = None
            status, ok, error = "invalid_json", False, str(exc)

    agent_storage.log_llm_usage(
        conn, run_id=run_id, job_name=job_name, agent_name=agent_name,
        model=model, model_role=selected_tier,
        prompt_tokens=used_prompt, completion_tokens=used_completion,
        reasoning_tokens=reasoning_tokens,
        estimated_cost_usd=estimated, actual_cost_usd=actual,
        status=status, error=error, request_hash=request_hash,
        response_id=response_id, finish_reason=finish_reason,
        request_id=request_id, selected_tier=selected_tier, task_type=task_type,
        retry_index=retry_index, is_review=is_review, is_shadow=is_shadow,
        latency_ms=elapsed_ms(),
    )
    manager.release_reservation(budget.reservation_id, "completed")
    return LLMResult(ok, status, data, raw_text, model, used_prompt,
                     used_completion, estimated, actual, error, response_id, finish_reason,
                     retry_count=retry_index)


def complete_json(cfg, *, conn, agent_name: str, selected_tier: str,
                  selected_model: str,
                  system_prompt: str, user_payload: dict[str, Any],
                  json_schema: dict[str, Any], max_tokens: int,
                  temperature: float = 0.0, run_id: int | None = None,
                  job_name: str | None = None, client=None,
                  allow_provider_retry: bool = True,
                  timeout_seconds: float | None = None,
                  request_id: str | None = None,
                  task_type: str | None = None,
                  is_review: bool = False,
                  is_shadow: bool = False) -> LLMResult:
    """Call exactly one routed model; outages may retry only that same model."""
    max_attempts = 2 if allow_provider_retry else 1
    last: LLMResult | None = None
    for retry_index in range(max_attempts):
        last = _complete_json_once(
            cfg, conn=conn, agent_name=agent_name, selected_tier=selected_tier,
            model=selected_model, system_prompt=system_prompt,
            user_payload=user_payload, json_schema=json_schema,
            max_tokens=max_tokens, temperature=temperature, run_id=run_id,
            job_name=job_name, client=client, timeout_seconds=timeout_seconds,
            request_id=request_id, task_type=task_type, retry_index=retry_index,
            is_review=is_review, is_shadow=is_shadow,
        )
        if last.status not in {"api_error", "timeout", "client_unavailable"}:
            return last
    assert last is not None
    return last
