"""One typed decision from an OpenAI-compatible vision chat completion."""

import asyncio
import base64
import json
import math
from collections.abc import Sequence
from typing import Any

import httpx
from pydantic import ValidationError

from .config import MAX_PULSE_MS, ConfigurationError, parse_http_url, validate_token
from .models import Action, ActionRecord, FinishAction, MoveAction, Observation, ObserveAction


_HISTORY_LIMIT = 8
_RESPONSE_LIMIT = 64 * 1024
_INSTRUCTIONS = (
    "Use the supplied image, rover status, and recent actions to work on the goal. "
    "Choose exactly one action per response. Use observe to request a new image or finish "
    "to complete the task. Plain text completes the task. Request move only when "
    "motion.motion_enabled is true and the move tool is available. "
    "Linear and angular are normalized commands in [-1, 1], and duration_ms is an integer "
    "in milliseconds. The absolute values of both wheel commands (linear - angular and "
    "linear + angular) must be at most motion.max_wheel_command. Requested duration_ms "
    "must be at most motion.max_pulse_ms. The executor checks both wheels, duration, "
    "motion permission, and telemetry. History's action is the request, and "
    "acknowledged_move reports the firmware-acknowledged command when present. "
    "Motor fields and acknowledgments describe commands only. Move only when the image "
    "supports a clear path."
)
_ACTION_MODELS = {"move": MoveAction, "observe": ObserveAction, "finish": FinishAction}


def _tool(name: str, description: str, properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False,
            },
        },
    }


def _tools(motion_enabled: bool, max_wheel_command: float, max_pulse_ms: int) -> list[dict]:
    tools = [
        _tool("observe", "Request one new observation", {}),
        _tool("finish", "Complete the task with a short message", {"message": {"type": "string"}}),
    ]
    if motion_enabled:
        axis = {"type": "number", "minimum": -max_wheel_command, "maximum": max_wheel_command}
        tools.insert(0, _tool("move", "Request one timed movement pulse", {
            "linear": axis,
            "angular": axis,
            "duration_ms": {"type": "integer", "minimum": 1, "maximum": max_pulse_ms},
        }))
    return tools


class ProviderError(RuntimeError):
    """Provider failure with a public message independent of the remote payload."""

    code = "provider_error"


class ProviderHTTPError(ProviderError):
    code = "provider_http"

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"Model provider returned HTTP {status_code}")


class ProviderTransportError(ProviderError):
    code = "provider_transport"


class ProviderTimeoutError(ProviderTransportError):
    code = "provider_timeout"


class ProviderResponseError(ProviderError):
    code = "provider_response"


def _unique_members(pairs: list[tuple[str, Any]]) -> dict:
    value = {}
    for key, member in pairs:
        if key in value:
            raise ValueError("duplicate member")
        value[key] = member
    return value


def _finite_number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite number")
    return number


def _parse_object(data: str | bytes) -> dict:
    value = json.loads(
        data, object_pairs_hook=_unique_members, parse_float=_finite_number,
        parse_constant=_finite_number,
    )
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _decision(data: bytes) -> Action:
    try:
        response = _parse_object(data)
        choices = response.get("choices")
        if "error" in response or not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("expected exactly one completion")
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("finish_reason") in ("length", "content_filter"):
            raise ValueError("invalid or incomplete choice")
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
            raise ValueError("invalid assistant message")
        if message.get("function_call") is not None or message.get("refusal") is not None:
            raise ValueError("unsupported assistant message")

        calls = message.get("tool_calls")
        if calls is None or calls == []:
            if choice.get("finish_reason") in ("tool_calls", "function_call"):
                raise ValueError("missing declared function call")
            return FinishAction.model_validate({"message": message.get("content")})
        if not isinstance(calls, list) or len(calls) != 1:
            raise ValueError("expected one tool call")
        call = calls[0]
        if not isinstance(call, dict) or call.get("type") != "function":
            raise ValueError("invalid function call")
        function = call.get("function")
        if not isinstance(function, dict):
            raise ValueError("missing function")
        name, arguments = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or name not in _ACTION_MODELS or not isinstance(arguments, str):
            raise ValueError("invalid function name or arguments")
        params = _parse_object(arguments)
        if "kind" in params:
            raise ValueError("invalid tool argument")
        return _ACTION_MODELS[name].model_validate(params)
    except (ValidationError, ValueError, RecursionError):
        raise ProviderResponseError("Model provider returned an invalid decision") from None


class ChatCompletionProvider:
    """Uses the caller's AsyncClient and the configured provider origin only."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        motion_enabled: bool = True,
        max_wheel_command: float = 1.0,
        max_pulse_ms: int = MAX_PULSE_MS,
    ) -> None:
        try:
            base = parse_http_url(base_url)
            if api_key is not None:
                validate_token(api_key)
        except ValueError:
            raise ConfigurationError("Invalid model provider URL or API key") from None
        if not isinstance(model, str) or not 1 <= len(model.strip()) <= 256:
            raise ConfigurationError("Model provider requires a model name")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ConfigurationError("Model provider timeout must be positive and finite")
        if (
            type(motion_enabled) is not bool
            or type(max_wheel_command) not in (int, float)
            or not 0 < max_wheel_command <= 1
            or type(max_pulse_ms) is not int
            or not 1 <= max_pulse_ms <= MAX_PULSE_MS
        ):
            raise ConfigurationError("Invalid model provider motion constraints")
        self._client = client
        self._url = str(base).rstrip("/") + "/chat/completions"
        self._model = model.strip()
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._motion = {
            "motion_enabled": motion_enabled,
            "max_wheel_command": max_wheel_command,
            "max_pulse_ms": max_pulse_ms,
        }
        self._tools = _tools(motion_enabled, max_wheel_command, max_pulse_ms)

    async def decide(self, goal: str, observation: Observation, history: Sequence[ActionRecord]) -> Action:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._timeout_s
        context = {
            "goal": goal,
            "status": observation.status.model_dump(mode="json", exclude_none=True),
            "history": [entry.model_dump(mode="json", exclude_none=True) for entry in history[-_HISTORY_LIMIT:]],
            "motion": self._motion,
        }
        image = base64.b64encode(observation.frame.jpeg).decode("ascii")
        payload = {
            "model": self._model,
            "stream": False,
            "messages": [
                {"role": "system", "content": _INSTRUCTIONS},
                {"role": "user", "content": [
                    {"type": "text", "text": json.dumps(context, separators=(",", ":"))},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
                ]},
            ],
            "tools": self._tools,
        }
        headers = {"Accept": "application/json", "Accept-Encoding": "identity"}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = httpx.Request(
            "POST", self._url, headers=headers, json=payload,
            extensions={"timeout": httpx.Timeout(self._timeout_s).as_dict()},
        )
        try:
            async with asyncio.timeout_at(deadline):
                if loop.time() >= deadline:
                    raise TimeoutError
                response = await self._client.send(request, stream=True, auth=None, follow_redirects=False)
                try:
                    if not response.is_success:
                        raise ProviderHTTPError(response.status_code)
                    if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
                        raise ProviderResponseError("Model provider returned an unsupported content encoding")
                    data = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(data) + len(chunk) > _RESPONSE_LIMIT:
                            raise ProviderResponseError("Model provider response exceeded its size limit")
                        data.extend(chunk)
                finally:
                    await response.aclose()
                if loop.time() >= deadline:
                    raise TimeoutError
                action = _decision(bytes(data))
                if loop.time() >= deadline:
                    raise TimeoutError
        except (TimeoutError, httpx.TimeoutException):
            raise ProviderTimeoutError("Model provider request timed out") from None
        except httpx.RequestError:
            raise ProviderTransportError("Model provider transport failed") from None
        return action
