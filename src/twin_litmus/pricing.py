"""Configurable USD token cost estimator for benchmark telemetry."""

from __future__ import annotations

import warnings
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    """USD per 1M tokens for uncached input, cached input, and output tokens."""

    input_per_m: float
    cached_input_per_m: float
    output_per_m: float


# Configurable USD per 1M token table (approximate late-2026 list rates; editable for custom tiers).
DEFAULT_PRICING: dict[str, ModelPricing] = {
    "anthropic:claude-opus-5-5": ModelPricing(
        input_per_m=15.0,
        cached_input_per_m=1.5,
        output_per_m=75.0,
    ),
    "anthropic:claude-sonnet-5-5": ModelPricing(
        input_per_m=3.0,
        cached_input_per_m=0.3,
        output_per_m=15.0,
    ),
    "openai:gpt-6.2-sol": ModelPricing(
        input_per_m=2.5,
        cached_input_per_m=0.25,
        output_per_m=10.0,
    ),
    "google:gemini-4-neon": ModelPricing(
        input_per_m=1.25,
        cached_input_per_m=0.125,
        output_per_m=5.0,
    ),
}

_WARNED_UNKNOWN_MODELS: set[str] = set()


def estimate_cost_usd(
    model_spec: str,
    *,
    input_tokens: int,
    cached_input_tokens: int = 0,
    output_tokens: int = 0,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> float:
    """Estimate USD cost for a single call, accounting for cached vs uncached input tokens."""
    if model_spec.startswith("local:"):
        return 0.0

    table = pricing_table if pricing_table is not None else DEFAULT_PRICING
    rates = table.get(model_spec)
    if rates is None:
        if model_spec not in _WARNED_UNKNOWN_MODELS:
            _WARNED_UNKNOWN_MODELS.add(model_spec)
            warnings.warn(
                f"No pricing entry configured for '{model_spec}'; defaulting estimated_cost_usd to 0.0.",
                UserWarning,
                stacklevel=2,
            )
        return 0.0

    uncached_input = max(0, input_tokens - cached_input_tokens)
    cost = (
        (uncached_input * rates.input_per_m)
        + (max(0, cached_input_tokens) * rates.cached_input_per_m)
        + (max(0, output_tokens) * rates.output_per_m)
    ) / 1_000_000.0
    return round(cost, 6)
