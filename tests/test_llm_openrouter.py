import json
from types import SimpleNamespace

from app.config import Config
from services import db, llm_router
from services.agent_schemas import OpportunityCatalystValuationOutput
from services.llm_openrouter import (
    OpenRouterWallTimeout, _provider_compatible_schema, complete_json,
)


class _Client:
    def __init__(self, content, *, cost=None):
        self.content = content
        self.cost = cost
        self.calls = 0
        self.kwargs = None
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, cost=self.cost)
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(id="gen-1", model=kwargs["model"], usage=usage,
                               choices=[SimpleNamespace(message=message)])


class _FailThenClient(_Client):
    def create(self, **kwargs):
        if self.calls == 0:
            self.calls += 1
            raise RuntimeError("primary provider failed")
        return super().create(**kwargs)


class _TimeoutThenClient(_Client):
    def create(self, **kwargs):
        if self.calls == 0:
            self.calls += 1
            raise OpenRouterWallTimeout("simulated bounded timeout")
        return super().create(**kwargs)


class _LengthClient(_Client):
    def create(self, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        usage = SimpleNamespace(
            prompt_tokens=100, completion_tokens=50,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=25), cost=0.0002,
        )
        return SimpleNamespace(
            id="gen-length", model=kwargs["model"], usage=usage,
            choices=[SimpleNamespace(
                finish_reason="length", message=SimpleNamespace(content='{"ok":')
            )],
        )


def _setup(key=True):
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "test-key" if key else ""
    conn = db.connect(":memory:")
    db.init_db(conn)
    return cfg, conn


def _route(tier=llm_router.LLMTier.ROUTINE):
    return {"selected_tier": tier.value, "selected_model": llm_router.model_for_tier(tier)}


def test_complete_json_uses_strict_schema_and_logs_usage():
    cfg, conn = _setup()
    client = _Client('{"ok":true}', cost=0.0002)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}},
              "required": ["ok"], "additionalProperties": False}
    result = complete_json(
        cfg, conn=conn, agent_name="test_agent", **_route(),
        system_prompt="Return JSON", user_payload={"x": 1}, json_schema=schema,
        max_tokens=50, client=client,
    )
    assert result.ok is True and result.data == {"ok": True}
    assert client.kwargs["response_format"]["type"] == "json_schema"
    assert client.kwargs["response_format"]["json_schema"]["strict"] is True
    assert client.kwargs["extra_body"]["reasoning"] == {
        "enabled": False, "exclude": True,
    }
    row = conn.execute("SELECT * FROM llm_usage_logs").fetchone()
    assert row["status"] == "ok" and row["actual_cost_usd"] == 0.0002
    conn.close()


def test_analyst_tier_enables_required_reasoning_capability():
    cfg, conn = _setup()
    client = _Client('{"ok":true}', cost=0.0002)
    result = complete_json(
        cfg, conn=conn, agent_name="test_agent",
        **_route(llm_router.LLMTier.ANALYST),
        system_prompt="Return JSON", user_payload={"x": 1},
        json_schema={
            "type": "object", "properties": {"ok": {"type": "boolean"}}
        },
        max_tokens=50, client=client,
    )
    assert result.ok is True
    assert client.kwargs["extra_body"]["reasoning"] == {
        "enabled": True, "effort": "medium", "exclude": True,
    }
    conn.close()


def test_google_schema_drops_unsupported_size_hints_but_keeps_local_contract():
    cfg, conn = _setup()
    client = _Client('{"items":["ok"]}', cost=0.0002)
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array", "maxItems": 2,
                "items": {"type": "string", "maxLength": 10},
            },
        },
        "required": ["items"],
    }
    result = complete_json(
        cfg, conn=conn, agent_name="test_agent",
        **_route(llm_router.LLMTier.ANALYST),
        system_prompt="Return JSON", user_payload={}, json_schema=schema,
        max_tokens=50, client=client,
    )
    assert result.ok is True
    sent = client.kwargs["response_format"]["json_schema"]["schema"]
    assert "maxItems" not in sent["properties"]["items"]
    assert "maxLength" not in sent["properties"]["items"]["items"]
    assert schema["properties"]["items"]["maxItems"] == 2
    conn.close()


def test_meta_schema_requires_every_property_without_changing_local_schema():
    schema = OpportunityCatalystValuationOutput.model_json_schema()
    sent = _provider_compatible_schema(schema, model="meta/muse-spark-1.1")
    assert set(sent["required"]) == set(sent["properties"])
    assert "claims" in sent["required"]
    assert "research_requests" in sent["required"]
    for definition in sent.get("$defs", {}).values():
        if "properties" in definition:
            assert set(definition["required"]) == set(definition["properties"])
    assert "claims" not in schema["required"]
    assert "research_requests" not in schema["required"]


def test_task_specific_completion_cap_does_not_raise_other_calls():
    cfg, conn = _setup()
    client = _Client('{"ok":true}', cost=0.0002)
    complete_json(
        cfg, conn=conn, agent_name="research_agent",
        **_route(llm_router.LLMTier.ANALYST),
        system_prompt="Return JSON", user_payload={},
        json_schema={"type": "object"}, max_tokens=5000, client=client,
        task_type="financial_research_synthesis",
    )
    assert client.kwargs["max_tokens"] == 3200

    ordinary = _Client('{"ok":true}', cost=0.0002)
    complete_json(
        cfg, conn=conn, agent_name="signal_review_agent",
        **_route(llm_router.LLMTier.ANALYST),
        system_prompt="Return JSON", user_payload={},
        json_schema={"type": "object"}, max_tokens=5000, client=ordinary,
        task_type="trade_signal_review",
    )
    assert ordinary.kwargs["max_tokens"] == 2400
    conn.close()


def test_missing_key_never_calls_client():
    cfg, conn = _setup(key=False)
    client = _Client('{}')
    result = complete_json(
        cfg, conn=conn, agent_name="test_agent", **_route(),
        system_prompt="x", user_payload={}, json_schema={"type": "object"},
        max_tokens=10, client=client,
    )
    assert result.status == "missing_api_key"
    assert client.calls == 0
    assert conn.execute("SELECT status FROM llm_usage_logs").fetchone()[0] == "missing_api_key"
    conn.close()


def test_budget_exceeded_never_calls_client():
    cfg, conn = _setup()
    cfg.strategy["llm_budget"]["daily_budget_usd"] = 0.0
    client = _Client('{}')
    result = complete_json(
        cfg, conn=conn, agent_name="test_agent", **_route(),
        system_prompt="x", user_payload={}, json_schema={"type": "object"},
        max_tokens=10, client=client,
    )
    assert result.status == "budget_exceeded"
    assert client.calls == 0
    conn.close()


def test_invalid_json_is_logged_and_falls_back():
    cfg, conn = _setup()
    result = complete_json(
        cfg, conn=conn, agent_name="test_agent", **_route(),
        system_prompt="x", user_payload={}, json_schema={"type": "object"},
        max_tokens=10, client=_Client("not-json"),
    )
    assert result.ok is False and result.status == "invalid_json"
    assert conn.execute("SELECT status FROM llm_usage_logs").fetchone()[0] == "invalid_json"
    conn.close()


def test_provider_error_retries_the_same_routed_model():
    cfg, conn = _setup()
    client = _FailThenClient('{"ok":true}')
    result = complete_json(
        cfg, conn=conn, agent_name="test_agent", **_route(llm_router.LLMTier.ANALYST),
        system_prompt="x", user_payload={}, json_schema={"type": "object"},
        max_tokens=10, client=client,
    )
    assert result.ok is True
    assert result.model == llm_router.model_for_tier(llm_router.LLMTier.ANALYST)
    assert client.calls == 2
    rows = conn.execute("SELECT model, status FROM llm_usage_logs ORDER BY id").fetchall()
    assert [(r["model"], r["status"]) for r in rows] == [
        (llm_router.model_for_tier(llm_router.LLMTier.ANALYST), "api_error"),
        (llm_router.model_for_tier(llm_router.LLMTier.ANALYST), "ok"),
    ]
    conn.close()


def test_timeout_retries_the_same_routed_model():
    cfg, conn = _setup()
    client = _TimeoutThenClient('{"ok":true}')
    result = complete_json(
        cfg, conn=conn, agent_name="test_agent", **_route(llm_router.LLMTier.ANALYST),
        system_prompt="x", user_payload={}, json_schema={"type": "object"},
        max_tokens=10, client=client,
    )
    assert result.ok is True
    assert result.model == llm_router.model_for_tier(llm_router.LLMTier.ANALYST)
    rows = conn.execute("SELECT model, status FROM llm_usage_logs ORDER BY id").fetchall()
    assert [(r["model"], r["status"]) for r in rows] == [
        (llm_router.model_for_tier(llm_router.LLMTier.ANALYST), "timeout"),
        (llm_router.model_for_tier(llm_router.LLMTier.ANALYST), "ok"),
    ]
    conn.close()


def test_length_finish_reason_is_logged_as_truncated_without_json_repair():
    cfg, conn = _setup()
    result = complete_json(
        cfg, conn=conn, agent_name="test_agent", **_route(),
        system_prompt="x", user_payload={}, json_schema={"type": "object"},
        max_tokens=10, client=_LengthClient('{"ok":'),
    )
    assert result.ok is False and result.status == "truncated"
    row = conn.execute(
        "SELECT status, finish_reason, reasoning_tokens FROM llm_usage_logs"
    ).fetchone()
    assert row["status"] == "truncated"
    assert row["finish_reason"] == "length"
    assert row["reasoning_tokens"] == 25
    conn.close()


def test_default_openrouter_client_has_hard_timeout_and_no_sdk_retries(monkeypatch):
    import openai
    from services import llm_openrouter

    captured = {}
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: captured.update(kwargs) or object())
    llm_openrouter._create_client("key", timeout_seconds=17)

    assert captured["timeout"] == 17
    assert captured["max_retries"] == 0
