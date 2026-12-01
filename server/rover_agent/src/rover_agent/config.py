"""Validated, explicitly loaded operator configuration."""

import os
from collections.abc import Mapping
from typing import Annotated
from urllib.parse import urlsplit

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)


ENV_PREFIX = "ROVER_AGENT_"
MAX_PULSE_MS = 3000
MAX_DECISIONS = 64
MAX_IMAGE_BYTES = 8 * 1024 * 1024


class ConfigurationError(ValueError):
    """Invalid operator configuration, with raw inputs omitted."""


def parse_http_url(value: str) -> httpx.URL:
    """Parse a credential-free URL using the same URL type as the transport."""
    if not value or "\\" in value or any(char.isspace() or ord(char) < 33 or ord(char) == 127 for char in value):
        raise ValueError("use an absolute HTTP(S) URL")
    if "?" in value or "#" in value:
        raise ValueError("URL queries and fragments are not supported")
    try:
        parts = urlsplit(value)
        url = httpx.URL(value)
        if (
            url.scheme in {"http", "https"}
            and url.host
            and "@" not in parts.netloc
            and not parts.netloc.endswith(":")
            and parts.port != 0
        ):
            return url
    except (ValueError, httpx.InvalidURL):
        pass
    raise ValueError("use an absolute HTTP(S) URL without credentials")


def same_origin(first: httpx.URL, second: httpx.URL) -> bool:
    if (first.scheme, first.host) != (second.scheme, second.host):
        return False
    # HTTPX may retain explicit default ports when the scheme mixes case.
    default_port = {"http": 80, "https": 443}.get(first.scheme)
    first_port = default_port if first.port is None else first.port
    second_port = default_port if second.port is None else second.port
    return first_port == second_port


def validate_token(token: str) -> str:
    if not token or any(not 33 <= ord(char) <= 126 for char in token):
        raise ValueError("use a non-empty bearer token without whitespace")
    return token


def _env_bool(value: str) -> bool:
    value = value.strip().lower()
    if value in {"true", "1", "yes", "on"}:
        return True
    if value in {"false", "0", "no", "off"}:
        return False
    raise ValueError("use a boolean")


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", hide_input_in_errors=True)

    rover_mcp_url: str = "http://wave-rover.local/mcp"
    camera_mcp_url: str = "http://m5camera.local/mcp"
    camera_capture_url: str = "http://m5camera.local/capture.jpg"
    rover_token: SecretStr | None = Field(default=None, exclude=True, repr=False)
    camera_token: SecretStr | None = Field(default=None, exclude=True, repr=False)
    provider_base_url: str | None = None
    provider_model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)] | None = None
    provider_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)

    motion_enabled: bool = False
    max_wheel_command: float = Field(default=0.25, gt=0, le=1, allow_inf_nan=False)
    max_pulse_ms: int = Field(default=250, ge=1, le=MAX_PULSE_MS)
    max_decisions: int = Field(default=8, ge=1, le=MAX_DECISIONS)
    task_timeout_s: float = Field(default=120.0, gt=0, le=3600, allow_inf_nan=False)
    model_timeout_s: float = Field(default=30.0, gt=0, le=300, allow_inf_nan=False)
    observation_max_age_s: float = Field(default=15.0, gt=0, le=3600, allow_inf_nan=False)
    device_timeout_s: float = Field(default=3.0, gt=0, le=300, allow_inf_nan=False)
    max_image_bytes: int = Field(default=2 * 1024 * 1024, ge=1, le=MAX_IMAGE_BYTES)

    @field_validator("rover_mcp_url", "camera_mcp_url", "camera_capture_url", "provider_base_url")
    @classmethod
    def _url(cls, value: str | None) -> str | None:
        if value is not None:
            parse_http_url(value)
        return value

    @field_validator("rover_token", "camera_token", "provider_api_key")
    @classmethod
    def _token(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None:
            validate_token(value.get_secret_value())
        return value

    @model_validator(mode="after")
    def _camera_origin(self) -> "Settings":
        if not same_origin(parse_http_url(self.camera_mcp_url), parse_http_url(self.camera_capture_url)):
            raise ValueError("camera MCP and capture URLs must share an origin")
        return self

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        """Read only prefixed fields from the supplied mapping or the process environment."""
        source = os.environ if environ is None else environ
        values = {}
        converters = {bool: _env_bool, int: int, float: float}
        for field, info in cls.model_fields.items():
            name = ENV_PREFIX + field.upper()
            if name not in source:
                continue
            raw = source[name]
            converter = converters.get(info.annotation, str)
            converted = None
            try:
                if raw != "" or info.default is not None:
                    converted = converter(raw)
            except ValueError:
                raise ConfigurationError(f"Invalid value for {name}") from None
            values[field] = converted
        try:
            return cls.model_validate(values)
        except ValidationError as error:
            locations = [item["loc"] for item in error.errors(include_input=False)]
            if () in locations:
                raise ConfigurationError(
                    "ROVER_AGENT_CAMERA_MCP_URL and ROVER_AGENT_CAMERA_CAPTURE_URL must share an origin"
                ) from None
            names = ", ".join(ENV_PREFIX + str(location[0]).upper() for location in locations)
            raise ConfigurationError(f"Invalid value for {names}") from None
