"""HTTP adapters for the Wave Rover and M5Camera firmware."""

import asyncio
import itertools
import json
import math
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from pydantic import ValidationError

from .config import MAX_IMAGE_BYTES, parse_http_url, same_origin, validate_token
from .models import CapturedFrame, MoveAcknowledgment, MoveAction, RoverStatus


_MAX_MCP_RESPONSE_BYTES = 256 * 1024
JsonObject = dict[str, Any]


class DeviceError(RuntimeError):
    """Device failure with a public message independent of remote content."""

    code = "device_error"


class DeviceTransportError(DeviceError):
    code = "device_transport"


class DeviceTimeoutError(DeviceTransportError):
    code = "device_timeout"


class DeviceHTTPError(DeviceError):
    code = "device_http"

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"Device returned HTTP {status_code}")


class DeviceProtocolError(DeviceError):
    code = "device_protocol"


class DeviceRPCError(DeviceProtocolError):
    code = "device_rpc"


class DevicePayloadError(DeviceProtocolError):
    code = "device_payload"


class DeviceToolError(DeviceProtocolError):
    code = "device_tool"


class DeviceMCPError(DeviceToolError):
    code = "device_mcp"


class DeviceRejectedError(DeviceToolError):
    code = "device_rejected"


def parse_move_acknowledgment(payload: object) -> MoveAcknowledgment:
    """Validate the move completion envelope and extract only command telemetry."""
    if not isinstance(payload, dict) or payload.get("ok") is not True or payload.get("action") != "move_complete":
        raise DevicePayloadError("Rover did not confirm a completed movement")
    try:
        return MoveAcknowledgment.model_validate(payload)
    except ValidationError:
        raise DevicePayloadError("Rover returned invalid movement telemetry") from None


def _unique_members(pairs: list[tuple[str, Any]]) -> JsonObject:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object member")
        result[key] = value
    return result


def _finite_number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("invalid JSON number")
    return number


def _json_object(data: str | bytes) -> JsonObject:
    try:
        value = json.loads(
            data, object_pairs_hook=_unique_members, parse_float=_finite_number,
            parse_constant=_finite_number,
        )
    except (ValueError, RecursionError):
        raise DevicePayloadError("Device returned invalid JSON") from None
    if not isinstance(value, dict):
        raise DevicePayloadError("Device returned a non-object JSON payload")
    return value


async def _read_limited(response: httpx.Response, limit: int) -> bytes:
    if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
        raise DevicePayloadError("Device returned an unsupported content encoding")
    content_length = response.headers.get("content-length")
    declared_size = None
    if content_length is not None:
        if not content_length.isascii() or not content_length.isdecimal():
            raise DevicePayloadError("Device returned an invalid Content-Length")
        significant_digits = content_length.lstrip("0")
        if len(significant_digits) > len(str(limit)):
            raise DevicePayloadError("Device response exceeded its size limit")
        declared_size = int(significant_digits or "0")
        if declared_size > limit:
            raise DevicePayloadError("Device response exceeded its size limit")
    data = bytearray()
    async for chunk in response.aiter_bytes():
        if len(data) + len(chunk) > limit:
            raise DevicePayloadError("Device response exceeded its size limit")
        data.extend(chunk)
    if declared_size is not None and len(data) != declared_size:
        raise DevicePayloadError("Device response did not match its Content-Length")
    return bytes(data)


class _MCPClient:
    """Uses the caller's AsyncClient for the devices' POST-only JSON-RPC subset."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        mcp_url: str,
        *,
        token: str | None = None,
        timeout_s: float = 3,
    ) -> None:
        self._client = client
        self._mcp_url = parse_http_url(mcp_url)
        if token is not None:
            validate_token(token)
        self._token = token
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Device timeout must be positive and finite")
        self._timeout_s = timeout_s
        self._ids = itertools.count(1)

    @asynccontextmanager
    async def _response(
        self,
        method: str,
        url: httpx.URL,
        *,
        accept: str,
        payload: JsonObject | None = None,
    ) -> AsyncIterator[httpx.Response]:
        headers = {"Accept": accept, "Accept-Encoding": "identity"}
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token}"
        # An explicit request keeps client-wide auth headers, cookies, and query parameters out.
        request = httpx.Request(
            method,
            url,
            headers=headers,
            json=payload,
            extensions={"timeout": httpx.Timeout(self._timeout_s).as_dict()},
        )
        try:
            async with asyncio.timeout(self._timeout_s):
                response = await self._client.send(
                    request, stream=True, auth=None, follow_redirects=False,
                )
                try:
                    if not response.is_success:
                        raise DeviceHTTPError(response.status_code)
                    yield response
                finally:
                    await response.aclose()
        except (TimeoutError, httpx.TimeoutException):
            raise DeviceTimeoutError("Device request timed out") from None
        except httpx.RequestError:
            raise DeviceTransportError("Device transport failed") from None

    async def _rpc(self, method: str, params: JsonObject) -> JsonObject:
        request_id = next(self._ids)
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        async with self._response("POST", self._mcp_url, accept="application/json", payload=payload) as response:
            data = await _read_limited(response, _MAX_MCP_RESPONSE_BYTES)

        envelope = _json_object(data)
        actual_id = envelope.get("id")
        if envelope.get("jsonrpc") != "2.0" or type(actual_id) is not int or actual_id != request_id:
            raise DeviceRPCError("Device returned an invalid JSON-RPC version or request ID")
        if "error" in envelope:
            error = envelope["error"]
            if (
                "result" in envelope
                or not isinstance(error, dict)
                or type(error.get("code")) is not int
                or not isinstance(error.get("message"), str)
            ):
                raise DeviceRPCError("Device returned a malformed JSON-RPC error")
            raise DeviceRPCError("Device returned a JSON-RPC error")

        result = envelope.get("result")
        if not isinstance(result, dict):
            raise DeviceRPCError("Device returned an invalid JSON-RPC result")
        is_error = result.get("isError", False)
        if type(is_error) is not bool:
            raise DevicePayloadError("Device returned an invalid MCP error flag")
        if is_error:
            raise DeviceMCPError("Device reported an MCP tool failure")
        return result

    async def list_tools(self) -> list[JsonObject]:
        result = await self._rpc("tools/list", {})
        tools = result.get("tools")
        if not isinstance(tools, list):
            raise DevicePayloadError("Device returned an invalid MCP tool list")
        names = set()
        for tool in tools:
            if (
                not isinstance(tool, dict)
                or not isinstance(tool.get("name"), str)
                or not tool["name"]
                or not isinstance(tool.get("inputSchema"), dict)
                or tool["name"] in names
            ):
                raise DevicePayloadError("Device returned an invalid MCP tool descriptor")
            names.add(tool["name"])
        return tools

    async def _call_tool(self, name: str, arguments: JsonObject) -> JsonObject:
        result = await self._rpc("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content")
        if (
            "structuredContent" in result
            or not isinstance(content, list)
            or len(content) != 1
            or not isinstance(content[0], dict)
            or content[0].get("type") != "text"
            or not isinstance(content[0].get("text"), str)
        ):
            raise DevicePayloadError("Device returned an invalid MCP text payload")
        payload = _json_object(content[0]["text"])
        if payload.get("ok") is False:
            raise DeviceRejectedError("Device rejected the tool call")
        if payload.get("ok") is not True:
            raise DevicePayloadError("Device did not acknowledge the tool call")
        return payload


class RoverClient(_MCPClient):
    """Uses the caller-owned transport to issue individual Wave Rover commands."""

    async def get_status(self) -> RoverStatus:
        payload = await self._call_tool("rover.get_status", {})
        try:
            return RoverStatus.model_validate(payload)
        except ValidationError:
            raise DevicePayloadError("Rover returned invalid status telemetry") from None

    async def move(self, action: MoveAction) -> JsonObject:
        payload = await self._call_tool("rover.move", action.model_dump(exclude={"kind"}))
        acknowledgment = parse_move_acknowledgment(payload)
        return {"ok": True, "action": "move_complete", **acknowledgment.model_dump()}

    async def stop(self) -> None:
        payload = await self._call_tool("rover.stop", {})
        if payload.get("action") != "stopped":
            raise DevicePayloadError("Rover did not acknowledge the stop request")


class CameraClient(_MCPClient):
    """Uses the caller-owned transport for M5Camera status and image capture."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        mcp_url: str,
        capture_url: str,
        *,
        token: str | None = None,
        timeout_s: float = 3,
        max_image_bytes: int = 2 * 1024 * 1024,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(client, mcp_url, token=token, timeout_s=timeout_s)
        self._capture_url = parse_http_url(capture_url)
        if not same_origin(self._mcp_url, self._capture_url):
            raise ValueError("Camera MCP and capture URLs must share an origin")
        if type(max_image_bytes) is not int or not 1 <= max_image_bytes <= MAX_IMAGE_BYTES:
            raise ValueError("Camera image byte limit is out of range")
        self._max_image_bytes = max_image_bytes
        self._clock = clock

    async def get_status(self) -> JsonObject:
        return await self._call_tool("camera_status", {})

    async def capture(self) -> CapturedFrame:
        request_started_at = self._clock()
        async with self._response("GET", self._capture_url, accept="image/jpeg") as response:
            if response.status_code != 200:
                raise DeviceHTTPError(response.status_code)
            mime_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
            if mime_type != "image/jpeg":
                raise DevicePayloadError("Camera returned an unexpected image MIME type")
            jpeg = await _read_limited(response, self._max_image_bytes)
            received_at = self._clock()
        if len(jpeg) < 5 or not jpeg.startswith(b"\xff\xd8\xff") or not jpeg.endswith(b"\xff\xd9"):
            raise DevicePayloadError("Camera returned an invalid JPEG signature")
        return CapturedFrame(jpeg=jpeg, request_started_at=request_started_at, received_at=received_at)
