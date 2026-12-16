"""Generic OpenAI-compatible /chat/completions adapter (MLX, Ollama, OpenRouter, vLLM)."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse

import httpx

from twin_litmus.adapters.base import (
    DEFAULT_TIMEOUT_SECONDS,
    AdapterResponse,
    BaseAdapter,
    ConversationTurn,
    DiskCache,
)
from twin_litmus.pricing import estimate_cost_usd
from twin_litmus.schemas import TokenUsage

DEFAULT_LOCAL_BASE_URL = "http://localhost:11434/v1"


class OpenAICompatAdapter(BaseAdapter):
    """Thin httpx adapter for any OpenAI-compatible /chat/completions server."""

    def __init__(
        self,
        model_id: str,
        *,
        provider_prefix: str = "local",
        base_url: str = DEFAULT_LOCAL_BASE_URL,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_COMPAT_API_KEY",
        cache: DiskCache | None = None,
        client: httpx.Client | None = None,
        **kwargs: Any,
    ) -> None:
        self.provider = provider_prefix
        self.base_url = base_url.rstrip("/")
        if client is None and urlparse(self.base_url).hostname in {"localhost", "127.0.0.1", "::1"}:
            timeout = kwargs.get("timeout", DEFAULT_TIMEOUT_SECONDS)
            client = httpx.Client(timeout=timeout, trust_env=False)
            super().__init__(model_id, cache=cache, client=client, **kwargs)
            self._owns_client = True
        else:
            super().__init__(model_id, cache=cache, client=client, **kwargs)
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env, "")

    def generate_turn(
        self,
        *,
        system_prompt: str,
        corpus_context: str,
        history: list[ConversationTurn],
        user_message: str,
        reasoning_effort: str = "low",
        trial_index: int = 0,
    ) -> AdapterResponse:
        system_content = f"{system_prompt}\n\n{corpus_context}" if corpus_context else system_prompt
        messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
        for turn in history:
            messages.append({"role": turn.role, "content": turn.text})
        messages.append({"role": "user", "content": user_message})

        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
        }

        cache_key = self.cache.compute_key(
            model=self.model_spec,
            messages=messages,
            params={"base_url": self.base_url, "reasoning_effort": reasoning_effort},
            trial_index=trial_index,
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            return self._deserialize_cached(cached)

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        endpoint = f"{self.base_url}/chat/completions"
        raw, latency_ms = self._post_with_retry(endpoint, headers=headers, json_body=body)

        choices = raw.get("choices", [])
        assistant_text = ""
        if choices and isinstance(choices[0], dict):
            content = choices[0].get("message", {}).get("content", "")
            if isinstance(content, str):
                assistant_text = content.strip()

        raw_usage = raw.get("usage", {})
        input_tokens = int(raw_usage.get("prompt_tokens", raw_usage.get("input_tokens", 0)) or 0)
        cached_tokens = int(
            (raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        )
        output_tokens = int(
            raw_usage.get("completion_tokens", raw_usage.get("output_tokens", 0)) or 0
        )

        usage = TokenUsage(
            input_tokens=input_tokens,
            cached_input_tokens=cached_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimate_cost_usd(
                self.model_spec,
                input_tokens=input_tokens,
                cached_input_tokens=cached_tokens,
                output_tokens=output_tokens,
            ),
        )
        result = AdapterResponse(
            text=assistant_text,
            latency_ms=latency_ms,
            usage=usage,
            raw_response=raw,
            assistant_turn_payload=assistant_text,
        )
        self.cache.set(cache_key, self._serialize_for_cache(result))
        return result
