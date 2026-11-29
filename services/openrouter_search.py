"""Budgeted OpenRouter web search returning URLs, never investment facts."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from typing import Any

import requests

from services import agent_storage, llm_router
from services.llm_budget import BudgetManager


class OpenRouterSearchProvider:
    name = "openrouter_web_search_parallel"
    status = "AVAILABLE"

    def __init__(self, cfg: Any, conn: Any, *, session: Any = requests):
        self.cfg, self.conn, self.session = cfg, conn, session
        self.calls = 0
        self.cost_usd = 0.0

    def search(self, query: str, *, limit: int, timeout: float, as_of: datetime):
        # Import lazily to avoid a circular dependency on the gateway types.
        from services.web_research_gateway import NormalizedSearchResult, domain_of, safe_public_url

        if not getattr(self.cfg, "openrouter_api_key", ""):
            raise RuntimeError("OpenRouter API key unavailable")
        manager = BudgetManager(self.cfg, self.conn)
        model = llm_router.model_for_tier(llm_router.LLMTier.ROUTINE)
        llm_router.validate_model(model)
        # Parallel basic is $0.005 per search for <=10 results. Bound server
        # calls to one and reserve token plus search cost before network I/O.
        reservation = manager.reserve_spend(
            model=model, model_role="routine", agent_name="web_search_gateway",
            prompt_tokens=4000, max_completion_tokens=500, run_id=None,
            job_name="shared_web_research", additional_cost_usd=0.005,
        )
        if not reservation.allowed:
            raise RuntimeError("OpenRouter search budget blocked: " + reservation.reason)

        prompt = ("Search the web for the following research question. Return only "
                  "a short list of reliable source titles and links with citations; "
                  "do not infer prices or facts. " + query[:900] +
                  "\nEvidence cutoff: " + as_of.isoformat())
        body = {
            "model": model, "input": prompt, "max_output_tokens": 500,
            "tools": [{"type": "openrouter:web_search", "parameters": {
                "engine": "parallel", "mode": "basic", "max_uses": 1,
                "max_results": min(max(int(limit), 1), 5), "max_total_results": 5,
            }}],
            "max_tool_calls": 1,
        }
        status, actual, usage, response_id = "api_error", None, {}, None
        try:
            self.calls += 1
            response = self.session.post(
                "https://openrouter.ai/api/v1/responses",
                headers={"Authorization": "Bearer " + self.cfg.openrouter_api_key,
                         "Content-Type": "application/json"},
                json=body, timeout=max(float(timeout), 1.0),
            )
            response.raise_for_status()
            payload = response.json()
            usage = payload.get("usage") or {}
            response_id = payload.get("id")
            reported_cost = usage.get("cost")
            actual = float(reported_cost) if reported_cost is not None else None
            found: list[NormalizedSearchResult] = []
            for item in payload.get("output") or []:
                for part in item.get("content") or []:
                    if not isinstance(part, dict):
                        continue
                    for annotation in part.get("annotations") or []:
                        if not isinstance(annotation, dict) or (
                            annotation.get("type") != "url_citation"
                            and "url_citation" not in annotation
                        ):
                            continue
                        citation = annotation.get("url_citation", annotation)
                        if not isinstance(citation, dict):
                            continue
                        url = str(citation.get("url") or "")
                        if not safe_public_url(url) or any(row.url == url for row in found):
                            continue
                        found.append(NormalizedSearchResult(
                            title=str(citation.get("title") or domain_of(url)), url=url,
                            domain=domain_of(url), provider=self.name,
                            retrieved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        ))
                        if len(found) >= max(int(limit), 1):
                            break
            status = "ok" if found else "no_citations"
            if not found:
                raise RuntimeError("OpenRouter search returned no verifiable citations")
            return found
        finally:
            # A timeout may still be billable. Conservatively charge the full
            # reservation locally if OpenRouter did not return actual usage.
            accounted = actual if actual is not None else reservation.estimated_max_cost_usd
            self.cost_usd += accounted
            agent_storage.log_llm_usage(
                self.conn, run_id=None, job_name="shared_web_research",
                agent_name="web_search_gateway", model=model, model_role="routine",
                prompt_tokens=int(usage.get("input_tokens") or 0),
                completion_tokens=int(usage.get("output_tokens") or 0),
                estimated_cost_usd=reservation.estimated_max_cost_usd,
                actual_cost_usd=actual, status=status,
                request_hash=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                response_id=response_id, task_type="web_search",
            )
            manager.release_reservation(reservation.reservation_id, "completed")
