"""Tests for pure-Python BM25 retriever, full-context builder, and prompts."""

from __future__ import annotations

from pathlib import Path

from twin_litmus.prompts import (
    DEFAULT_AGGREGATE_SYSTEM_PROMPT,
    build_single_document_system_prompt,
    compute_prompt_sha256,
    load_system_prompt,
)
from twin_litmus.retriever import (
    BM25Retriever,
    build_full_context,
    format_retrieved_context,
)
from twin_litmus.schemas import Corpus, CorpusDocument, load_corpus

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_bm25_retrieves_expected_segments_from_corpus_a() -> None:
    corpus = load_corpus(DATA_DIR / "corpus_a.json")
    retriever = BM25Retriever(corpus)

    hits_p04 = retriever.retrieve("Harborline Credit Union roommates JarSplit", top_k=5)
    assert hits_p04
    assert hits_p04[0].chunk.doc_id == "P04"

    hits_p09 = retriever.retrieve("Meadowbrook Credit Union Sunday night CSV pension", top_k=5)
    assert hits_p09
    assert hits_p09[0].chunk.doc_id == "P09"

    # Deterministic ordering across repeated invocations
    hits_repeat = retriever.retrieve("Harborline Credit Union roommates JarSplit", top_k=5)
    assert [h.chunk.chunk_id for h in hits_p04] == [h.chunk.chunk_id for h in hits_repeat]


def test_bm25_chunks_arbitrary_plain_text_documents() -> None:
    corpus = Corpus(
        corpus_id="support_logs",
        documents=[
            CorpusDocument(
                doc_id="CALL-09",
                source_type="sales_call",
                text="Prospect requested annual billing discounts for five seats.\n\nAlso asked about SSO.",
            ),
            CorpusDocument(
                doc_id="TICKET-118",
                source_type="support_ticket",
                text="CSV export fails when memo field contains an em-dash or semicolon.",
            ),
            CorpusDocument(
                doc_id="RESP-42",
                source_type="survey_verbatim",
                text="Love the lightweight category spending bars and crisp mobile alerts.",
            ),
        ],
    )
    retriever = BM25Retriever(corpus)
    hits = retriever.retrieve("CSV export fails semicolon", top_k=2)
    assert hits[0].chunk.doc_id == "TICKET-118"
    assert hits[0].chunk.chunk_id == "TICKET-118-C01"

    context = format_retrieved_context(hits, corpus)
    assert "[TICKET-118]" in context
    assert "TOTAL SOURCE DOCUMENTS: 3" in context


def test_full_context_and_blank_corpus() -> None:
    corpus_blank = load_corpus(DATA_DIR / "corpus_blank.json")
    retriever = BM25Retriever(corpus_blank)
    assert retriever.retrieve("pricing subscription", top_k=5) == []

    bm25_ctx = format_retrieved_context([], corpus_blank)
    assert "TOTAL SOURCE DOCUMENTS: 0" in bm25_ctx

    full_ctx, doc_ids = build_full_context(corpus_blank)
    assert doc_ids == []
    assert "TOTAL SOURCE DOCUMENTS: 0" in full_ctx

    corpus_small = load_corpus(DATA_DIR / "corpus_small.json")
    full_small, small_ids = build_full_context(corpus_small)
    assert small_ids == ["P01", "P02"]
    assert "DOCUMENT [P01]" in full_small and "DOCUMENT [P02]" in full_small


def test_prompts_and_sha256(tmp_path: Path) -> None:
    default_prompt = load_system_prompt()
    assert default_prompt == DEFAULT_AGGREGATE_SYSTEM_PROMPT
    assert "STANCE: SUPPORT | OPPOSE | MIXED | INSUFFICIENT_EVIDENCE" in default_prompt
    assert len(compute_prompt_sha256(default_prompt)) == 64

    single_prompt = load_system_prompt(doc_id="P04")
    assert single_prompt == build_single_document_system_prompt("P04")
    assert "[P04]" in single_prompt

    custom = tmp_path / "custom_prompt.txt"
    custom.write_text("Custom grounded instructions.", encoding="utf-8")
    assert load_system_prompt(custom) == "Custom grounded instructions."
