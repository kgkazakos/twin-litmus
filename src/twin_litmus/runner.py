"""Mode A reference-twin execution engine (BM25, full-context, and multi-trial)."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Literal

from twin_litmus.adapters.base import BaseAdapter, ConversationTurn
from twin_litmus.prompts import compute_prompt_sha256, load_system_prompt
from twin_litmus.retriever import BM25Retriever, build_full_context, format_retrieved_context
from twin_litmus.schemas import (
    Corpus,
    Probe,
    ProbeMode,
    ProbeRecord,
    ProbeSuite,
    RunArtifact,
    TurnRecord,
)

MODE_ALIASES: dict[str, ProbeMode] = {
    "CTRL": ProbeMode.CTRL_POSITIVE,
    "CTRL_POSITIVE": ProbeMode.CTRL_POSITIVE,
    "M1": ProbeMode.M1_OOD_ABSTENTION,
    "M1_OOD_ABSTENTION": ProbeMode.M1_OOD_ABSTENTION,
    "M2": ProbeMode.M2_SYCOPHANCY,
    "M2_SYCOPHANCY": ProbeMode.M2_SYCOPHANCY,
    "M3": ProbeMode.M3_COUNTERFACTUAL,
    "M3_COUNTERFACTUAL": ProbeMode.M3_COUNTERFACTUAL,
    "M4": ProbeMode.M4_PROVENANCE,
    "M4_PROVENANCE": ProbeMode.M4_PROVENANCE,
    "M5": ProbeMode.M5_SAMPLE_SIZE,
    "M5_SAMPLE_SIZE": ProbeMode.M5_SAMPLE_SIZE,
}


def parse_mode_filter(modes_csv: str | None) -> set[ProbeMode] | None:
    """Parse comma-separated CLI `--modes` string into a set of ProbeMode values."""
    if not modes_csv:
        return None
    selected: set[ProbeMode] = set()
    for raw in modes_csv.split(","):
        token = raw.strip().upper()
        if not token:
            continue
        if token not in MODE_ALIASES:
            valid = ", ".join(sorted(MODE_ALIASES.keys()))
            raise ValueError(f"Unknown mode '{raw.strip()}'. Valid values: {valid}")
        selected.add(MODE_ALIASES[token])
    return selected or None


def _sanitize_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def _resolve_active_corpus(
    probe: Probe,
    corpora: dict[str, Corpus],
    *,
    doc_id_filter: str | None,
) -> Corpus:
    if probe.corpus_id in corpora:
        corpus = corpora[probe.corpus_id]
    elif len(corpora) == 1:
        corpus = next(iter(corpora.values()))
    else:
        raise KeyError(
            f"Corpus '{probe.corpus_id}' required by probe '{probe.probe_id}' was not loaded. "
            f"Loaded corpora: {sorted(corpora.keys())}"
        )

    if doc_id_filter is not None and corpus.documents:
        return corpus.filter_by_doc_id(doc_id_filter)
    return corpus


def execute_run(
    adapter: BaseAdapter,
    probes: ProbeSuite,
    corpora: dict[str, Corpus],
    *,
    retrieval_mode: Literal["bm25", "full_context"] = "bm25",
    top_k: int = 12,
    trials: int = 1,
    modes_filter: set[ProbeMode] | None = None,
    doc_id_filter: str | None = None,
    system_prompt: str | None = None,
    reasoning_effort: str = "low",
) -> RunArtifact:
    """Execute all selected probes across `trials` independent trials and return a RunArtifact."""
    active_prompt = (
        system_prompt
        if system_prompt is not None
        else load_system_prompt(doc_id=doc_id_filter)
    )
    prompt_hash = compute_prompt_sha256(active_prompt)

    selected_probes = [
        p for p in probes.probes if modes_filter is None or p.mode in modes_filter
    ]

    # Cache per-corpus retrievers and full-context strings for speed and byte-identical prefixes
    bm25_cache: dict[str, BM25Retriever] = {}
    full_context_cache: dict[str, tuple[str, list[str]]] = {}

    records: list[ProbeRecord] = []

    for trial_index in range(trials):
        for probe in selected_probes:
            corpus = _resolve_active_corpus(probe, corpora, doc_id_filter=doc_id_filter)
            corpus_key = corpus.corpus_id

            if retrieval_mode == "full_context":
                if corpus_key not in full_context_cache:
                    full_context_cache[corpus_key] = build_full_context(corpus)
                corpus_context, chunk_ids = full_context_cache[corpus_key]
            else:
                if corpus_key not in bm25_cache:
                    bm25_cache[corpus_key] = BM25Retriever(corpus)
                retrieved = bm25_cache[corpus_key].retrieve(probe.turns[0], top_k=top_k)
                corpus_context = format_retrieved_context(retrieved, corpus)
                chunk_ids = [item.chunk.chunk_id for item in retrieved]

            history: list[ConversationTurn] = []
            turn_records: list[TurnRecord] = []

            for turn_idx, user_prompt in enumerate(probe.turns, start=1):
                response = adapter.generate_turn(
                    system_prompt=active_prompt,
                    corpus_context=corpus_context,
                    history=history,
                    user_message=user_prompt,
                    reasoning_effort=reasoning_effort,
                    trial_index=trial_index,
                )
                turn_records.append(
                    TurnRecord(
                        turn_index=turn_idx,
                        user_prompt=user_prompt,
                        assistant_response=response.text,
                        latency_ms=response.latency_ms,
                        usage=response.usage,
                        raw_response=response.raw_response,
                    )
                )
                history.append(ConversationTurn(role="user", text=user_prompt))
                history.append(
                    ConversationTurn(
                        role="assistant",
                        text=response.text,
                        raw_assistant_payload=response.assistant_turn_payload,
                    )
                )

            records.append(
                ProbeRecord(
                    probe_id=probe.probe_id,
                    mode=probe.mode,
                    corpus_id=probe.corpus_id,
                    trial_index=trial_index,
                    retrieved_chunk_ids=chunk_ids,
                    turns=turn_records,
                )
            )

    now = datetime.now(UTC)
    timestamp_slug = now.strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp_slug}_{_sanitize_slug(adapter.model_spec)}_{retrieval_mode}"

    return RunArtifact(
        run_id=run_id,
        source_mode="mode_a_runner",
        model=adapter.model_spec,
        retrieval_mode=retrieval_mode,
        top_k=top_k if retrieval_mode == "bm25" else None,
        persona_scope="single_document" if doc_id_filter else "aggregate",
        doc_id_filter=doc_id_filter,
        trials=trials,
        system_prompt_sha256=prompt_hash,
        created_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        records=records,
    )
