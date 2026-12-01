"""Client composition shared by the standalone CLI and the local service."""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass

import httpx
from pydantic import SecretStr

from .config import ConfigurationError, Settings
from .devices import CameraClient, DeviceError, RoverClient
from .provider import ChatCompletionProvider, ProviderError
from .runtime import RoverRuntime, RunError


@dataclass(frozen=True)
class RuntimeComponents:
    rover: RoverClient
    camera: CameraClient
    runtime: RoverRuntime


def _secret(value: SecretStr | None) -> str | None:
    return value.get_secret_value() if value is not None else None


@asynccontextmanager
async def open_runtime(
    settings: Settings,
    *,
    device_client: httpx.AsyncClient | None = None,
    provider_client: httpx.AsyncClient | None = None,
) -> AsyncIterator[RuntimeComponents]:
    """Close the clients created here and leave injected clients with their caller."""
    async with AsyncExitStack() as stack:
        if device_client is None:
            device_client = await stack.enter_async_context(httpx.AsyncClient(trust_env=False))
        rover = RoverClient(
            device_client, settings.rover_mcp_url,
            token=_secret(settings.rover_token), timeout_s=settings.device_timeout_s,
        )
        camera = CameraClient(
            device_client, settings.camera_mcp_url, settings.camera_capture_url,
            token=_secret(settings.camera_token), timeout_s=settings.device_timeout_s,
            max_image_bytes=settings.max_image_bytes,
        )
        provider = None
        if settings.provider_base_url is not None and settings.provider_model is not None:
            if provider_client is None:
                provider_client = await stack.enter_async_context(httpx.AsyncClient())
            provider = ChatCompletionProvider(
                provider_client, settings.provider_base_url, settings.provider_model,
                api_key=_secret(settings.provider_api_key), timeout_s=settings.model_timeout_s,
                motion_enabled=settings.motion_enabled, max_wheel_command=settings.max_wheel_command,
                max_pulse_ms=settings.max_pulse_ms,
            )
        yield RuntimeComponents(rover, camera, RoverRuntime(settings, rover, camera, provider))


def error_code(error: BaseException) -> str:
    """Expose the error category and omit external exception messages and payloads."""
    if isinstance(error, ConfigurationError):
        return "configuration"
    if isinstance(error, (DeviceError, ProviderError, RunError)):
        return type(error).code
    return "internal_error"
