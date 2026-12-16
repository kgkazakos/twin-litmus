"""Direct httpx adapter for the Anthropic Messages API (2026-10-21)."""

from __future__ import annotations

import os
from typing import Any

import httpx

from twin_litmus.adapters.base import AdapterResponse, BaseAdapter, ConversationTurn, DiskCache
from twin_litmus.pricing import estimate_cost_usd
from twin_litmus.schemas import TokenUsage

ANTHROPIC_ENDPOINT = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2026-10-21"
DEFAULT_MAX_TOKENS = 4096


class AnthropicAdapter(BaseAdapter):
    """Thin httpx adapter for Anthropic Messages API with late-2026 guardrails."""

    provider = "anthropic"

    def __init__(
        self,
        model_id: str,
        *,
        api_key: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        cache: DiskCache | None = None,
        client: httpx.Client | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_id, cache=cache, client=client, **kwargs)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.max_tokens = max_tokens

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
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")

        effort = reasoning_effort.lower()
        if effort not in {"low", "medium"}:
            raise ValueError(f"Unsupported Anthropic effort '{reasoning_effort}'; use 'low' or 'medium'.")

        static_prefix = f"{system_prompt}\n\n{corpus_context}" if corpus_context else system_prompt
        system_blocks = [
            {
                "type": "text",
                "text": static_prefix,
                "cache_control": {"type": "ephemeral"},
            }
        ]

        messages: list[dict[str, Any]] = []
        for turn in history:
            if turn.role == "assistant" and turn.raw_assistant_payload is not None:
                # Preserve raw assistant content blocks (including thinking blocks) across turns
                messages.append({"role": "assistant", "content": turn.raw_assistant_payload})
            else:
                messages.append({"role": turn.role, "content": turn.text})
        messages.append({"role": "user", "content": user_message})

        # Strictly omit deprecated non-default sampling params (temperature, top_p, top_k)
        body: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": self.max_tokens,
            "system": system_blocks,
            "messages": messages,
            "output_config": {"effort": effort},
        }

        cache_key = self.cache.compute_key(
            model=self.model_spec,
            messages={"system": system_blocks, "messages": messages},
            params={"max_tokens": self.max_tokens, "effort": effort, "version": ANTHROPIC_VERSION},
            trial_index=trial_index,
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            return self._deserialize_cached(cached)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        raw, latency_ms = self._post_with_retry(ANTHROPIC_ENDPOINT, headers=headers, json_body=body)

        content_blocks = raw.get("content", [])
        # Extract strictly type == "text" blocks (adaptive thinking precedes text blocks)
        text_parts = [
            block.get("text", "")
            for block in content_blocks
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        assistant_text = "\n".join(part for part in text_parts if part).strip()

        raw_usage = raw.get("usage", {})
        cached_read = int(raw_usage.get("cache_read_input_tokens", 0) or 0)
        cache_creation = int(raw_usage.get("cache_creation_input_tokens", 0) or 0)
        base_input = int(raw_usage.get("input_tokens", 0) or 0)
        total_input = base_input + cached_read + cache_creation
        output_tokens = int(raw_usage.get("output_tokens", 0) or 0)

        usage = TokenUsage(
            input_tokens=total_input,
            cached_input_tokens=cached_read,
            output_tokens=output_tokens,
            estimated_cost_usd=estimate_cost_usd(
                self.model_spec,
                input_tokens=total_input,
                cached_input_tokens=cached_read,
                output_tokens=output_tokens,
            ),
        )
        result = AdapterResponse(
            text=assistant_text,
            latency_ms=latency_ms,
            usage=usage,
            raw_response=raw,
            assistant_turn_payload=content_blocks,
        )
        self.cache.set(cache_key, self._serialize_for_cache(result))
        return result
