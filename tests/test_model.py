from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from openai import APIConnectionError

import agent_eval.model as model_module
from agent_eval.model import ModelAdapter, ModelError
from agent_eval.schemas import ToolSpec


class _FakeClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def _response(finish_reason="tool_calls", usage=True):
    tool_call = SimpleNamespace(
        id="call-1",
        type="function",
        function=SimpleNamespace(name="lookup_contacts", arguments='{"query":"林可"}'),
    )
    message = SimpleNamespace(content=None, tool_calls=[tool_call])
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    token_usage = SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5) if usage else None
    return SimpleNamespace(choices=[choice], usage=token_usage, model="route-a1-qwen3-vl-8b", _request_id="req-1")


def test_client_disables_implicit_retries(monkeypatch) -> None:
    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(model_module, "OpenAI", fake_openai)
    ModelAdapter("http://127.0.0.1:18028/v1", "alias", "secret", 10, 0.0)
    assert captured["max_retries"] == 0


def test_chat_completion_parses_standard_tool_calls_and_usage() -> None:
    client = _FakeClient(_response())
    adapter = ModelAdapter("http://localhost/v1", "alias", "secret", 10, 0.0, client=client)
    spec = ToolSpec("lookup_contacts", "lookup", {"type": "object"})
    result = adapter.complete([{"role": "user", "content": "hi"}], [spec], 20, 7)
    assert result.tool_calls[0].call_id == "call-1"
    assert result.tool_calls[0].name == "lookup_contacts"
    assert result.usage.total_tokens == 5
    assert client.kwargs["stream"] is False
    assert client.kwargs["max_tokens"] == 20


def test_api_connection_error_is_safe_and_not_retried() -> None:
    client = _FakeClient(error=APIConnectionError(request=None))
    adapter = ModelAdapter("http://localhost/v1", "alias", "secret", 10, 0.0, client=client)
    with pytest.raises(ModelError) as caught:
        adapter.complete([], [], 10, 1)
    assert caught.value.category == "model_connection_error"
    assert "secret" not in str(caught.value)


def test_missing_usage_remains_unknown() -> None:
    client = _FakeClient(_response(usage=False))
    adapter = ModelAdapter("http://localhost/v1", "alias", "secret", 10, 0.0, client=client)
    result = adapter.complete([], [], 10, 1)
    assert result.usage is None


def test_model_alias_is_checked_against_models_endpoint() -> None:
    client = _FakeClient()
    client.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id="route-a1-qwen3-vl-8b")]))
    adapter = ModelAdapter("http://localhost/v1", "route-a1-qwen3-vl-8b", "secret", 10, 0.0, client=client)
    assert adapter.check_connection()["alias"] == "route-a1-qwen3-vl-8b"

    adapter.model_alias = "missing-alias"
    with pytest.raises(ModelError) as caught:
        adapter.check_connection()
    assert caught.value.category == "model_unavailable"


def test_token_preflight_uses_exact_chat_payload_without_retry(monkeypatch) -> None:
    seen = {}

    class FakeHttpResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"input_tokens":17}'

    def fake_urlopen(request, timeout):
        seen["request"] = request
        seen["timeout"] = timeout
        return FakeHttpResponse()

    monkeypatch.setattr(model_module, "urlopen", fake_urlopen)
    adapter = ModelAdapter("http://localhost/v1", "alias", "sentinel-secret", 9, 0.0)
    messages = [{"role": "user", "content": "hello"}]
    tools = [ToolSpec("lookup_contacts", "lookup", {"type": "object"})]
    assert adapter.count_input_tokens(messages, tools, 7) == 17
    request = seen["request"]
    assert request.full_url == "http://localhost/v1/chat/completions/input_tokens"
    assert request.get_header("Authorization") == "Bearer sentinel-secret"
    body = json.loads(request.data.decode("utf-8"))
    assert body["messages"] == messages
    assert body["tools"] == [tools[0].as_openai_tool()]
    assert "sentinel-secret" not in request.data.decode("utf-8")
    assert seen["timeout"] == 9
