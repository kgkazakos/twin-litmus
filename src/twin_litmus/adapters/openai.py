"""Direct httpx adapter for the OpenAI Responses API (with Chat Completions fallback)."""

from __future__ import annotations

import os
from typing import Any

import httpx

from twin_litmus.adapters.base import AdapterResponse, BaseAdapter, ConversationTurn, DiskCache
from twin_litmus.pricing import estimate_cost_usd
from twin_litmus.schemas import TokenUsage

OPENAI_RESPONSES_ENDPOINT = "https://api.openai.com/v1/responses"
DEFAULT_MAX_OUTPUT_TOKENS = 4096


class OpenAIAdapter(BaseAdapter):
    """Thin httpx adapter for OpenAI Responses API with byte-identical prefix caching."""

    provider = "openai"

    def __init__(
        self,
        model_id: str,
        *,
        api_key: str | None = None,
        endpoint: str = OPENAI_RESPONSES_ENDPOINT,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        cache: DiskCache | None = None,
        client: httpx.Client | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_id, cache=cache, client=client, **kwargs)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.endpoint = endpoint
        self.max_output_tokens = max_output_tokens

    @staticmethod
    def _extract_response_text(raw: dict[str, Any]) -> str:
        """Extract assistant text from OpenAI Responses API output payload."""
        if isinstance(raw.get("output_text"), str) and raw["output_text"].strip():
            return raw["output_text"].strip()

        parts: list[str] = []
        for item in raw.get("output", []):
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            for block in item.get("content", []):
                if isinstance(block, dict) and block.get("type") in {"output_text", "text"}:
                    txt = block.get("text", "")
                    if txt:
                        parts.append(txt)
        if parts:
            return "\n".join(parts).strip()

        # Fallback if a chat/completions style response is returned
        choices = raw.get("choices")
        if isinstance(choices, list) and choices:
            content = choices[0].get("message", {}).get("content", "")
            if isinstance(content, str):
                return content.strip()
        return ""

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
            raise RuntimeError("OPENAI_API_KEY is not set.")

        effort = reasoning_effort.lower()
        if effort not in {"low", "medium"}:
            raise ValueError(f"Unsupported OpenAI reasoning effort '{reasoning_effort}'; use 'low' or 'medium'.")

        # Keep system+corpus prefix strictly byte-identical across probes/trials for automatic caching
        instructions = f"{system_prompt}\n\n{corpus_context}" if corpus_context else system_prompt

        input_messages: list[dict[str, Any]] = []
        for turn in history:
            input_messages.append({"role": turn.role, "content": turn.text})
        input_messages.append({"role": "user", "content": user_message})

        body: dict[str, Any] = {
            "model": self.model_id,
            "instructions": instructions,
            "input": input_messages,
            "reasoning": {"effort": effort},
            "max_output_tokens": self.max_output_tokens,
        }

        cache_key = self.cache.compute_key(
            model=self.model_spec,
            messages={"instructions": instructions, "input": input_messages},
            params={"reasoning_effort": effort, "max_output_tokens": self.max_output_tokens},
            trial_index=trial_index,
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            return self._deserialize_cached(cached)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        raw, latency_ms = self._post_with_retry(self.endpoint, headers=headers, json_body=body)
        assistant_text = self._extract_response_text(raw)

        raw_usage = raw.get("usage", {})
        input_tokens = int(raw_usage.get("input_tokens", raw_usage.get("prompt_tokens", 0)) or 0)
        cached_tokens = int(
            (raw_usage.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
        )
        output_tokens = int(
            raw_usage.get("output_tokens", raw_usage.get("completion_tokens", 0)) or 0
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
