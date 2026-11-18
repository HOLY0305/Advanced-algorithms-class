from __future__ import annotations

import json
from typing import Any, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, OpenAI

from agent_eval.schemas import ModelResponse, ModelUsage, ToolCall, ToolSpec


class ModelError(RuntimeError):
    def __init__(
        self,
        category: str,
        message: str,
        *,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.safe_message = message
        self.status_code = status_code
        self.request_id = request_id

    def as_json(self, phase: str) -> dict[str, Any]:
        result: dict[str, Any] = {"category": self.category, "phase": phase, "message": self.safe_message}
        if self.status_code is not None:
            result["status_code"] = self.status_code
        if self.request_id:
            result["request_id"] = self.request_id
        return result


class TokenCountError(ModelError):
    pass


class ModelAdapter:
    def __init__(
        self,
        base_url: str,
        model_alias: str,
        api_key: str,
        timeout_seconds: float,
        temperature: float,
        *,
        client: OpenAI | Any | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_alias = model_alias
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.client = client or OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=timeout_seconds,
            max_retries=0,
        )

    def check_connection(self) -> dict[str, Any]:
        try:
            models = self.client.models.list()
        except APITimeoutError as exc:
            raise ModelError("model_timeout", "model service check timed out") from exc
        except APIConnectionError as exc:
            raise ModelError("model_connection_error", "cannot connect to model service") from exc
        except APIStatusError as exc:
            category = "model_auth_error" if exc.status_code in {401, 403} else "model_http_error"
            raise ModelError(
                category,
                f"model service check failed with HTTP {exc.status_code}",
                status_code=exc.status_code,
                request_id=getattr(exc, "request_id", None),
            ) from exc

        available = {getattr(item, "id", None) for item in getattr(models, "data", [])}
        if self.model_alias not in available:
            raise ModelError("model_unavailable", "configured model alias was not returned by the service")
        return {"alias": self.model_alias, "base_url": self.base_url}

    def count_input_tokens(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolSpec],
        seed: int,
        *,
        tool_choice: str = "auto",
        parallel_tool_calls: bool | None = None,
    ) -> int:
        url = f"{self.base_url}/chat/completions/input_tokens"
        payload = {
            "model": self.model_alias,
            "messages": list(messages),
            "tool_choice": tool_choice,
            "seed": seed,
        }
        if tools:
            payload["tools"] = [tool.as_openai_tool() for tool in tools]
        if parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = parallel_tool_calls
        request = Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            raise TokenCountError(
                "token_preflight_unavailable",
                f"token preflight returned HTTP {exc.code}",
                status_code=exc.code,
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise TokenCountError("token_preflight_unavailable", "token preflight request failed") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TokenCountError("token_preflight_invalid_response", "token preflight returned invalid JSON") from exc

        count = data.get("input_tokens") if isinstance(data, dict) else None
        if type(count) is not int or count < 0:
            raise TokenCountError(
                "token_preflight_invalid_response",
                "token preflight response did not contain a non-negative input_tokens integer",
            )
        return count

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolSpec],
        max_output_tokens: int,
        seed: int,
        *,
        tool_choice: str = "auto",
        parallel_tool_calls: bool | None = None,
    ) -> ModelResponse:
        try:
            payload: dict[str, Any] = dict(
                model=self.model_alias,
                messages=list(messages),
                tool_choice=tool_choice,
                max_tokens=max_output_tokens,
                temperature=self.temperature,
                seed=seed,
                stream=False,
            )
            if tools:
                payload["tools"] = [tool.as_openai_tool() for tool in tools]
            if parallel_tool_calls is not None:
                payload["parallel_tool_calls"] = parallel_tool_calls
            response = self.client.chat.completions.create(**payload)
        except APITimeoutError as exc:
            raise ModelError("model_timeout", "model completion request timed out") from exc
        except APIConnectionError as exc:
            raise ModelError("model_connection_error", "model completion request could not connect") from exc
        except APIStatusError as exc:
            category = "model_auth_error" if exc.status_code in {401, 403} else "model_http_error"
            raise ModelError(
                category,
                f"model completion request failed with HTTP {exc.status_code}",
                status_code=exc.status_code,
                request_id=getattr(exc, "request_id", None),
            ) from exc
        except APIError as exc:
            # Avoid exposing raw SDK text, which may include request details.
            raise ModelError("model_api_error", "model completion request failed") from exc

        try:
            if not response.choices:
                raise ValueError("completion has no choices")
            choice = response.choices[0]
            message = choice.message
            raw_calls = getattr(message, "tool_calls", None) or []
            calls = tuple(
                ToolCall(
                    call_id=str(call.id) if call.id is not None else "",
                    call_type=str(call.type) if call.type is not None else "",
                    name=str(call.function.name) if call.function.name is not None else "",
                    arguments_raw=str(call.function.arguments) if call.function.arguments is not None else "",
                )
                for call in raw_calls
            )
            raw_usage = getattr(response, "usage", None)
            usage = None
            if raw_usage is not None:
                usage = ModelUsage(
                    input_tokens=getattr(raw_usage, "prompt_tokens", None),
                    output_tokens=getattr(raw_usage, "completion_tokens", None),
                    total_tokens=getattr(raw_usage, "total_tokens", None),
                )
            content = getattr(message, "content", None)
            if content is not None and not isinstance(content, str):
                raise ValueError("assistant content is not text")
            return ModelResponse(
                content=content,
                finish_reason=getattr(choice, "finish_reason", None),
                tool_calls=calls,
                usage=usage,
                model=getattr(response, "model", None),
                request_id=getattr(response, "_request_id", None),
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise ModelError("invalid_model_response", "model service returned an invalid Chat Completions response") from exc
