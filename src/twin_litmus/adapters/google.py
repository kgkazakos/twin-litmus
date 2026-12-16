"""Direct httpx adapter for the Google Gemini API (v1beta generateContent)."""

from __future__ import annotations

import os
from typing import Any

import httpx

from twin_litmus.adapters.base import AdapterResponse, BaseAdapter, ConversationTurn, DiskCache
from twin_litmus.pricing import estimate_cost_usd
from twin_litmus.schemas import TokenUsage

GOOGLE_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
)


class GoogleAdapter(BaseAdapter):
    """Thin httpx adapter for Google Gemini API with Gemini 4 thinking guardrails."""

    provider = "google"

    def __init__(
        self,
        model_id: str,
        *,
        api_key: str | None = None,
        cache: DiskCache | None = None,
        client: httpx.Client | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_id, cache=cache, client=client, **kwargs)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")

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
            raise RuntimeError("GEMINI_API_KEY is not set.")

        thinking_level = reasoning_effort.upper()
        if thinking_level not in {"LOW", "MEDIUM"}:
            raise ValueError(
                f"Unsupported Google thinkingLevel '{reasoning_effort}'; use 'low' or 'medium'."
            )

        static_prefix = f"{system_prompt}\n\n{corpus_context}" if corpus_context else system_prompt
        system_instruction = {"parts": [{"text": static_prefix}]}

        contents: list[dict[str, Any]] = []
        for turn in history:
            if turn.role == "assistant":
                # Preserve raw returned parts (including thoughtSignature) across multi-turn prompts
                parts = (
                    turn.raw_assistant_payload
                    if isinstance(turn.raw_assistant_payload, list)
                    else [{"text": turn.text}]
                )
                contents.append({"role": "model", "parts": parts})
            else:
                contents.append({"role": "user", "parts": [{"text": turn.text}]})
        contents.append({"role": "user", "parts": [{"text": user_message}]})

        # Strictly omit temperature, top_p/topP, and top_k/topK on Gemini 4
        body: dict[str, Any] = {
            "systemInstruction": system_instruction,
            "contents": contents,
            "generationConfig": {
                "thinkingConfig": {
                    "thinkingLevel": thinking_level,
                }
            },
        }

        cache_key = self.cache.compute_key(
            model=self.model_spec,
            messages={"systemInstruction": system_instruction, "contents": contents},
            params={"thinkingLevel": thinking_level},
            trial_index=trial_index,
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            return self._deserialize_cached(cached)

        url = GOOGLE_ENDPOINT_TEMPLATE.format(model_id=self.model_id)
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        raw, latency_ms = self._post_with_retry(url, headers=headers, json_body=body)

        candidates = raw.get("candidates", [])
        raw_parts: list[dict[str, Any]] = []
        if candidates and isinstance(candidates[0], dict):
            raw_parts = candidates[0].get("content", {}).get("parts", []) or []

        # Explicitly filter out internal thought summary parts ("thought": true)
        visible_texts = [
            part["text"]
            for part in raw_parts
            if isinstance(part, dict) and not part.get("thought", False) and "text" in part
        ]
        assistant_text = "\n".join(t for t in visible_texts if t).strip()

        meta = raw.get("usageMetadata", {})
        input_tokens = int(meta.get("promptTokenCount", 0) or 0)
        cached_tokens = int(meta.get("cachedContentTokenCount", 0) or 0)
        output_tokens = int(meta.get("candidatesTokenCount", 0) or 0)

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
            assistant_turn_payload=raw_parts,
        )
        self.cache.set(cache_key, self._serialize_for_cache(result))
        return result
