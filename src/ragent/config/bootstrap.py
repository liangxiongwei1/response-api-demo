"""Bootstrap the openai-agents SDK with our Settings.

Must be called exactly once at process startup, before any Agent/Runner usage.
"""

from __future__ import annotations

import os

import httpx
from openai import AsyncOpenAI

from ragent.config.compat import build_usage_normalizing_transport
from ragent.config.settings import Settings, get_settings
from ragent.logging import configure_logging, get_logger


def bootstrap(settings: Settings | None = None) -> Settings:
    """Configure the openai-agents SDK global state.

    - Points the SDK's default OpenAI client at OpenAI or a LiteLLM gateway.
    - Selects Responses API vs Chat Completions mode.
    - Injects custom HTTP headers (for private gateways).
    - Installs a transport-level compatibility shim to normalize legacy
      usage field names returned by some LiteLLM deployments.
    - Toggles tracing according to configuration.
    - Configures structlog to write to `<ragent_home>/ragent.log`.
    - When `RAGENT_WIRE_LOG=1`, dumps request/response to
      `<ragent_home>/wire.log` for gateway debugging.

    Returns the resolved Settings for downstream use.
    """
    from agents import (
        set_default_openai_api,
        set_default_openai_client,
        set_tracing_disabled,
    )

    settings = settings or get_settings()

    configure_logging(log_path=settings.log_path())
    log = get_logger("ragent.bootstrap")

    wire_log_path = None
    if os.environ.get("RAGENT_WIRE_LOG") == "1":
        wire_log_path = settings.ragent_home / "wire.log"

    extra_headers = settings.parse_extra_headers()
    client_kwargs: dict = {
        "api_key": settings.openai_api_key or "sk-placeholder",
        "base_url": settings.openai_base_url or None,
        "http_client": httpx.AsyncClient(
            transport=build_usage_normalizing_transport(wire_log_path=wire_log_path),
            timeout=httpx.Timeout(60.0, connect=10.0),
        ),
    }
    if extra_headers:
        client_kwargs["default_headers"] = extra_headers

    client = AsyncOpenAI(**client_kwargs)
    # `use_for_tracing=False` prevents the SDK from attempting to POST traces
    # to a LiteLLM gateway that doesn't implement OpenAI's tracing endpoints.
    set_default_openai_client(client, use_for_tracing=False)
    set_default_openai_api(settings.openai_api_mode)

    if settings.ragent_tracing == "disabled":
        set_tracing_disabled(True)

    log.info(
        "bootstrap.ready",
        model=settings.ragent_model,
        base_url=settings.openai_base_url or "openai-direct",
        api_mode=settings.openai_api_mode,
        wire_log=bool(wire_log_path),
    )

    return settings
