"""Adapter registry and `<provider:model_id>` parser."""

from __future__ import annotations

from typing import Any

from twin_litmus.adapters.anthropic import AnthropicAdapter
from twin_litmus.adapters.base import AdapterResponse, BaseAdapter, ConversationTurn, DiskCache
from twin_litmus.adapters.google import GoogleAdapter
from twin_litmus.adapters.openai import OpenAIAdapter
from twin_litmus.adapters.openai_compat import DEFAULT_LOCAL_BASE_URL, OpenAICompatAdapter

__all__ = [
    "AdapterResponse",
    "AnthropicAdapter",
    "BaseAdapter",
    "ConversationTurn",
    "DiskCache",
    "GoogleAdapter",
    "OpenAIAdapter",
    "OpenAICompatAdapter",
    "create_adapter",
    "parse_model_spec",
]


def parse_model_spec(model_spec: str) -> tuple[str, str]:
    """Split `<provider:model_id>` into `(provider, model_id)`."""
    if ":" not in model_spec:
        raise ValueError(
            f"Invalid model spec '{model_spec}'. Expected '<provider>:<model_id>' "
            "(e.g., 'anthropic:claude-opus-5-5', 'local:gemma-3-4b-it')."
        )
    provider, model_id = model_spec.split(":", 1)
    provider = provider.strip().lower()
    model_id = model_id.strip()
    if not provider or not model_id:
        raise ValueError(f"Invalid model spec '{model_spec}': provider and model_id must be non-empty.")
    return provider, model_id


def create_adapter(
    model_spec: str,
    *,
    cache: DiskCache | None = None,
    base_url: str | None = None,
    api_key_env: str = "OPENAI_COMPAT_API_KEY",
    **kwargs: Any,
) -> BaseAdapter:
    """Instantiate the appropriate thin httpx adapter from `<provider:model_id>`."""
    provider, model_id = parse_model_spec(model_spec)
    if provider == "anthropic":
        return AnthropicAdapter(model_id, cache=cache, **kwargs)
    if provider == "openai":
        return OpenAIAdapter(model_id, cache=cache, **kwargs)
    if provider == "google":
        return GoogleAdapter(model_id, cache=cache, **kwargs)
    if provider in {"local", "openai-compat"}:
        return OpenAICompatAdapter(
            model_id,
            provider_prefix=provider,
            base_url=base_url or DEFAULT_LOCAL_BASE_URL,
            api_key_env=api_key_env,
            cache=cache,
            **kwargs,
        )
    raise ValueError(
        f"Unknown provider '{provider}'. Supported providers: anthropic, openai, google, local, openai-compat."
    )
