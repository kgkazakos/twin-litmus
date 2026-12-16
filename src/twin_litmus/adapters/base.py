"""Abstract base adapter, shared httpx retry logic, and trial-aware disk cache."""

from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from twin_litmus.schemas import TokenUsage

DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_CACHE_DIR = Path("runs/.cache")


@dataclass
class ConversationTurn:
    """Provider-agnostic multi-turn history item preserving raw assistant payloads."""

    role: str  # "user" | "assistant"
    text: str
    raw_assistant_payload: Any = None


@dataclass
class AdapterResponse:
    """Normalized provider response returned by any adapter."""

    text: str
    latency_ms: int
    usage: TokenUsage
    raw_response: dict[str, Any]
    assistant_turn_payload: Any = None
    from_cache: bool = False


class DiskCache:
    """Local JSON disk cache keyed by SHA-256 of (model, messages, params, trial_index)."""

    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR, *, enabled: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled

    @staticmethod
    def compute_key(
        *,
        model: str,
        messages: Any,
        params: dict[str, Any],
        trial_index: int,
    ) -> str:
        """Compute deterministic SHA-256 cache key including trial_index."""
        payload = {
            "model": model,
            "messages": messages,
            "params": params,
            "trial_index": trial_index,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        """Load cached response JSON if caching is enabled and key exists."""
        if not self.enabled:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, key: str, value: dict[str, Any]) -> None:
        """Persist response JSON to disk if caching is enabled."""
        if not self.enabled:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


class BaseAdapter(ABC):
    """Base class for thin direct httpx model adapters."""

    provider: str = ""

    def __init__(
        self,
        model_id: str,
        *,
        cache: DiskCache | None = None,
        client: httpx.Client | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model_id = model_id
        self.model_spec = f"{self.provider}:{model_id}"
        self.cache = cache if cache is not None else DiskCache()
        self._owns_client = client is None
        self.client = client if client is not None else httpx.Client(timeout=timeout)
        self.max_retries = max_retries
        self._sleep = sleep_fn

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> BaseAdapter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _post_with_retry(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json_body: dict[str, Any],
    ) -> tuple[dict[str, Any], int]:
        """POST JSON with exponential backoff on HTTP 429 / 5xx and transient transport errors."""
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                response = self.client.post(url, headers=headers, json=json_body)
                latency_ms = int((time.perf_counter() - t0) * 1000)
                if response.status_code == 429 or 500 <= response.status_code < 600:
                    if attempt < self.max_retries:
                        self._sleep(float(2**attempt))
                        continue
                    response.raise_for_status()
                response.raise_for_status()
                return response.json(), latency_ms
            except httpx.TransportError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    self._sleep(float(2**attempt))
                    continue
                raise
            except httpx.HTTPStatusError:
                raise

        if last_error is not None:
            raise last_error
        raise RuntimeError(f"Unexpected retry termination for {self.model_spec}")

    def _deserialize_cached(self, cached: dict[str, Any]) -> AdapterResponse:
        usage = TokenUsage.model_validate(cached["usage"])
        return AdapterResponse(
            text=cached["text"],
            latency_ms=int(cached.get("latency_ms", 0)),
            usage=usage,
            raw_response=cached.get("raw_response", {}),
            assistant_turn_payload=cached.get("assistant_turn_payload"),
            from_cache=True,
        )

    def _serialize_for_cache(self, result: AdapterResponse) -> dict[str, Any]:
        return {
            "text": result.text,
            "latency_ms": result.latency_ms,
            "usage": result.usage.model_dump(),
            "raw_response": result.raw_response,
            "assistant_turn_payload": result.assistant_turn_payload,
        }

    @abstractmethod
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
        """Execute one model turn, preserving provider-specific multi-turn payloads."""
