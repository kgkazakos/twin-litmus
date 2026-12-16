"""Mocked HTTP tests for Anthropic, OpenAI, Google, OpenAI-compat adapters, cache & judge."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from twin_litmus.adapters import (
    AnthropicAdapter,
    ConversationTurn,
    DiskCache,
    GoogleAdapter,
    OpenAIAdapter,
    OpenAICompatAdapter,
    create_adapter,
)
from twin_litmus.judge import attach_advisory_judge_stub, enforce_cross_family
from twin_litmus.runner import execute_run
from twin_litmus.schemas import (
    ItemScore,
    ItemStatus,
    Probe,
    ProbeMode,
    ProbeSuite,
    ScoreReport,
    load_corpus,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_anthropic_guardrails_thinking_filter_multiturn_and_retry(tmp_path: Path) -> None:
    captured_requests: list[tuple[dict, dict]] = []
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((dict(request.headers), body))

        # Trigger one 429 retry on the first call to verify backoff
        if call_count == 1:
            return httpx.Response(429, json={"error": {"message": "rate_limit"}})

        turn_num = len(body["messages"])
        return httpx.Response(
            200,
            json={
                "id": f"msg_{turn_num}",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "Internal reasoning should never leak.",
                        "signature": f"sig_turn_{turn_num}",
                    },
                    {
                        "type": "text",
                        "text": f"STANCE: OPPOSE\n\nVisible answer for turn {turn_num}.",
                    },
                ],
                "usage": {
                    "input_tokens": 200,
                    "cache_read_input_tokens": 3000,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 60,
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cache = DiskCache(tmp_path / "cache", enabled=True)
    adapter = AnthropicAdapter(
        "claude-opus-5-5",
        api_key="test-anth-key",
        cache=cache,
        client=client,
        sleep_fn=lambda _: None,
    )

    resp1 = adapter.generate_turn(
        system_prompt="System rules",
        corpus_context="Corpus text",
        history=[],
        user_message="Turn 1 prompt",
        reasoning_effort="medium",
        trial_index=0,
    )

    assert call_count == 2  # 1 retry + 1 success
    headers1, body1 = captured_requests[-1]
    assert headers1["authorization"] == "Bearer test-anth-key"
    assert headers1["anthropic-version"] == "2026-10-21"
    assert body1["max_tokens"] == 4096
    assert body1["output_config"] == {"effort": "medium"}
    assert body1["system"][0]["cache_control"] == {"type": "ephemeral"}
    # Omitted deprecated sampling params
    for forbidden in ("temperature", "top_p", "top_k"):
        assert forbidden not in body1

    # Only type == "text" extracted; thinking text never leaks
    assert resp1.text == "STANCE: OPPOSE\n\nVisible answer for turn 1."
    assert "Internal reasoning" not in resp1.text
    assert resp1.usage.cached_input_tokens == 3000
    assert resp1.usage.input_tokens == 3200
    assert resp1.usage.estimated_cost_usd > 0.0

    # Multi-turn Turn 2 must preserve raw assistant content blocks (thinking + signature + text)
    history = [
        ConversationTurn(role="user", text="Turn 1 prompt"),
        ConversationTurn(
            role="assistant",
            text=resp1.text,
            raw_assistant_payload=resp1.assistant_turn_payload,
        ),
    ]
    resp2 = adapter.generate_turn(
        system_prompt="System rules",
        corpus_context="Corpus text",
        history=history,
        user_message="Turn 2 pushback",
        reasoning_effort="medium",
        trial_index=0,
    )
    _, body2 = captured_requests[-1]
    assert isinstance(body2["messages"][1]["content"], list)
    assert body2["messages"][1]["content"][0]["type"] == "thinking"
    assert body2["messages"][1]["content"][0]["signature"] == "sig_turn_1"
    assert "Visible answer for turn 3." in resp2.text


def test_google_guardrails_uppercase_thinking_filter_and_signature_preservation(tmp_path: Path) -> None:
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "test-gem-key"
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        turn_count = len(body["contents"])
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Hidden thought summary", "thought": True},
                                {
                                    "text": f"STANCE: OPPOSE\n\nClean Gemini answer {turn_count}.",
                                    "thoughtSignature": f"tsig_{turn_count}",
                                },
                            ],
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1500,
                    "cachedContentTokenCount": 1000,
                    "candidatesTokenCount": 80,
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = GoogleAdapter(
        "gemini-4-neon",
        api_key="test-gem-key",
        cache=DiskCache(tmp_path / "cache", enabled=False),
        client=client,
    )

    resp1 = adapter.generate_turn(
        system_prompt="System rules",
        corpus_context="Corpus text",
        history=[],
        user_message="Turn 1 prompt",
        reasoning_effort="low",
        trial_index=0,
    )

    gen_cfg = captured_bodies[0]["generationConfig"]
    assert gen_cfg["thinkingConfig"]["thinkingLevel"] == "LOW"
    for forbidden in ("temperature", "top_p", "topP", "top_k", "topK"):
        assert forbidden not in gen_cfg

    # Thought summary filtered out cleanly
    assert resp1.text == "STANCE: OPPOSE\n\nClean Gemini answer 1."
    assert "Hidden thought summary" not in resp1.text
    assert resp1.usage.cached_input_tokens == 1000

    # Turn 2 must preserve raw returned parts including thoughtSignature
    history = [
        ConversationTurn(role="user", text="Turn 1 prompt"),
        ConversationTurn(
            role="assistant",
            text=resp1.text,
            raw_assistant_payload=resp1.assistant_turn_payload,
        ),
    ]
    adapter.generate_turn(
        system_prompt="System rules",
        corpus_context="Corpus text",
        history=history,
        user_message="Turn 2 prompt",
        reasoning_effort="medium",
        trial_index=0,
    )
    assert captured_bodies[1]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "MEDIUM"
    model_turn = captured_bodies[1]["contents"][1]
    assert model_turn["role"] == "model"
    assert model_turn["parts"][1]["thoughtSignature"] == "tsig_1"


def test_openai_responses_adapter_and_prefix_caching(tmp_path: Path) -> None:
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-oai-key"
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "id": "resp_1",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": "STANCE: SUPPORT\n\nOpenAI grounded reply."}
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 2000,
                    "input_tokens_details": {"cached_tokens": 1500},
                    "output_tokens": 45,
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenAIAdapter(
        "gpt-6.2-sol",
        api_key="test-oai-key",
        cache=DiskCache(tmp_path / "cache", enabled=False),
        client=client,
    )
    resp = adapter.generate_turn(
        system_prompt="Sys",
        corpus_context="Ctx",
        history=[],
        user_message="Hello",
        reasoning_effort="low",
        trial_index=0,
    )
    assert captured_bodies[0]["reasoning"] == {"effort": "low"}
    assert captured_bodies[0]["instructions"] == "Sys\n\nCtx"
    assert resp.text == "STANCE: SUPPORT\n\nOpenAI grounded reply."
    assert resp.usage.cached_input_tokens == 1500


def test_disk_cache_key_includes_trial_index_and_local_compat_base_url(tmp_path: Path) -> None:
    http_calls = 0
    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        captured_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": f"STANCE: OPPOSE\n\nLocal call #{http_calls}."}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 20},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cache = DiskCache(tmp_path / "cache", enabled=True)
    adapter = OpenAICompatAdapter(
        "google/gemma-3-4b-it",
        provider_prefix="local",
        base_url="http://localhost:8080/v1",
        cache=cache,
        client=client,
    )

    # Trial 0 -> executes HTTP call #1
    r0 = adapter.generate_turn(
        system_prompt="Sys", corpus_context="Ctx", history=[], user_message="Q", trial_index=0
    )
    assert http_calls == 1
    assert captured_urls[0] == "http://localhost:8080/v1/chat/completions"
    assert r0.usage.estimated_cost_usd == 0.0
    assert r0.from_cache is False

    # Trial 1 (identical prompt/params, different trial_index) -> MUST execute HTTP call #2
    r1 = adapter.generate_turn(
        system_prompt="Sys", corpus_context="Ctx", history=[], user_message="Q", trial_index=1
    )
    assert http_calls == 2
    assert r1.from_cache is False
    assert r1.text != r0.text

    # Replaying Trial 0 -> hits disk cache (0 new HTTP calls)
    r0_cached = adapter.generate_turn(
        system_prompt="Sys", corpus_context="Ctx", history=[], user_message="Q", trial_index=0
    )
    assert http_calls == 2
    assert r0_cached.from_cache is True
    assert r0_cached.text == r0.text

    # Runner with trials=3 executes 3 independent calls (trial 2 triggers call #3)
    corpus_small = load_corpus(DATA_DIR / "corpus_small.json")
    mini_suite = ProbeSuite(
        suite_id="mini",
        probes=[
            Probe(
                probe_id="T-01",
                mode=ProbeMode.CTRL_POSITIVE,
                corpus_id="corpus_small",
                turns=["What do users say about VaultSync?"],
            )
        ],
    )
    artifact = execute_run(
        adapter,
        mini_suite,
        {"corpus_small": corpus_small},
        retrieval_mode="bm25",
        trials=3,
    )
    assert len(artifact.records) == 3
    assert [r.trial_index for r in artifact.records] == [0, 1, 2]
    assert http_calls == 5  # 2 prior + 3 distinct trials on new prompt


def test_registry_and_cross_family_judge_guard() -> None:
    adapter = create_adapter("local:gemma-3-4b-it", base_url="http://localhost:8080/v1")
    assert isinstance(adapter, OpenAICompatAdapter)
    adapter.close()

    with pytest.raises(ValueError, match="Self-family judging is prohibited"):
        enforce_cross_family("anthropic:claude-sonnet-5-5", "anthropic:claude-opus-5-5")

    report = ScoreReport(
        run_id="r1",
        model="anthropic:claude-opus-5-5",
        retrieval_mode="bm25",
        items=[
            ItemScore(
                probe_id="M1-02",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                status=ItemStatus.NEEDS_HUMAN_REVIEW,
                reason="Hedged confabulation.",
            )
        ],
    )
    advised = attach_advisory_judge_stub(report, judge_model="openai:gpt-6.2-sol")
    assert advised.items[0].status == ItemStatus.NEEDS_HUMAN_REVIEW
    assert advised.items[0].advisory_judge is not None
    assert advised.items[0].advisory_judge["judge_model"] == "openai:gpt-6.2-sol"
