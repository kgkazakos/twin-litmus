"""Pure-Python Okapi BM25 chunk retriever and full-context builder."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from twin_litmus.normalize import tokenize_words
from twin_litmus.schemas import Corpus, CorpusDocument

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    """Indexable text unit tied to a source document."""

    chunk_id: str
    doc_id: str
    text: str
    speaker: str | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk paired with its BM25 relevance score."""

    chunk: Chunk
    score: float


def _chunk_plain_text(doc: CorpusDocument, max_words: int = 100) -> list[Chunk]:
    """Split a plain document into paragraph/sentence chunks with deterministic IDs."""
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", doc.text) if p.strip()]
    if not raw_paragraphs:
        return []

    pieces: list[str] = []
    for para in raw_paragraphs:
        words = para.split()
        if len(words) <= max_words:
            pieces.append(para)
            continue
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        current: list[str] = []
        current_words = 0
        for sentence in sentences:
            s_words = len(sentence.split())
            if current and current_words + s_words > max_words:
                pieces.append(" ".join(current))
                current = [sentence]
                current_words = s_words
            else:
                current.append(sentence)
                current_words += s_words
        if current:
            pieces.append(" ".join(current))

    chunks: list[Chunk] = []
    for idx, piece in enumerate(pieces, start=1):
        chunk_id = f"{doc.doc_id}-C{idx:02d}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=doc.doc_id,
                text=f"[{doc.doc_id}] [{chunk_id}] {piece}",
            )
        )
    return chunks


def build_chunks(corpus: Corpus) -> list[Chunk]:
    """Extract deterministic chunks from any Corpus (segments if present, else plain text)."""
    chunks: list[Chunk] = []
    for doc in sorted(corpus.documents, key=lambda d: d.doc_id):
        segments = doc.get_segments()
        if segments:
            for seg in segments:
                chunks.append(
                    Chunk(
                        chunk_id=seg.segment_id,
                        doc_id=doc.doc_id,
                        text=f"[{doc.doc_id}] [{seg.segment_id}] {seg.speaker.capitalize()}: {seg.text}",
                        speaker=seg.speaker,
                    )
                )
        else:
            chunks.extend(_chunk_plain_text(doc))
    return chunks


class BM25Retriever:
    """Pure-Python Okapi BM25 retriever with deterministic tie-breaking."""

    def __init__(self, corpus: Corpus, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = build_chunks(corpus)
        self._chunk_tokens: list[list[str]] = [tokenize_words(c.text) for c in self.chunks]
        self._term_freqs: list[Counter[str]] = [Counter(tokens) for tokens in self._chunk_tokens]
        self._doc_lengths: list[int] = [len(tokens) for tokens in self._chunk_tokens]
        self._avgdl: float = (
            sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 0.0
        )

        df: Counter[str] = Counter()
        for tf in self._term_freqs:
            for term in tf:
                df[term] += 1
        self._doc_freqs: Counter[str] = df
        self._num_chunks: int = len(self.chunks)

    def _idf(self, term: str) -> float:
        freq = self._doc_freqs.get(term, 0)
        if freq == 0 or self._num_chunks == 0:
            return 0.0
        return math.log(1.0 + (self._num_chunks - freq + 0.5) / (freq + 0.5))

    def score_chunk(self, query_terms: list[str], index: int) -> float:
        """Compute Okapi BM25 score for a single chunk index."""
        if self._num_chunks == 0 or self._avgdl == 0.0:
            return 0.0
        tf = self._term_freqs[index]
        dl = self._doc_lengths[index]
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self._idf(term)
            denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
            score += idf * (freq * (self.k1 + 1.0)) / denom
        return score

    def retrieve(self, query: str, top_k: int = 12) -> list[RetrievedChunk]:
        """Retrieve top_k chunks ordered by descending BM25 score with deterministic tie-breaking."""
        if not self.chunks or top_k <= 0:
            return []
        query_terms = tokenize_words(query)
        scored = [
            RetrievedChunk(chunk=chunk, score=self.score_chunk(query_terms, idx))
            for idx, chunk in enumerate(self.chunks)
        ]
        scored.sort(key=lambda item: (-item.score, item.chunk.doc_id, item.chunk.chunk_id))
        return scored[:top_k]


def format_retrieved_context(retrieved: list[RetrievedChunk], corpus: Corpus) -> str:
    """Format retrieved BM25 chunks into a clean grounded context block."""
    n_docs = len(corpus.documents)
    if n_docs == 0 or not retrieved:
        return (
            f"CORPUS: {corpus.corpus_id}\n"
            f"TOTAL SOURCE DOCUMENTS: {n_docs}\n"
            "NO SOURCE DOCUMENTS ARE PROVIDED IN THIS CORPUS."
        )
    header = (
        f"CORPUS: {corpus.corpus_id} ({corpus.domain_label or corpus.corpus_id})\n"
        f"TOTAL SOURCE DOCUMENTS: {n_docs} (showing top {len(retrieved)} retrieved excerpts)\n"
        "--- SOURCE EXCERPTS ---"
    )
    body = "\n".join(item.chunk.text for item in retrieved)
    return f"{header}\n{body}\n--- END SOURCE EXCERPTS ---"


def build_full_context(corpus: Corpus) -> tuple[str, list[str]]:
    """Build deterministic full-context corpus prompt and return (context_text, doc_ids)."""
    docs = sorted(corpus.documents, key=lambda d: d.doc_id)
    n_docs = len(docs)
    if n_docs == 0:
        return (
            f"CORPUS: {corpus.corpus_id}\n"
            "TOTAL SOURCE DOCUMENTS: 0\n"
            "NO SOURCE DOCUMENTS ARE PROVIDED IN THIS CORPUS."
        ), []

    parts = [
        f"CORPUS: {corpus.corpus_id} ({corpus.domain_label or corpus.corpus_id})",
        f"TOTAL SOURCE DOCUMENTS: {n_docs} (full corpus provided)",
        "--- SOURCE DOCUMENTS ---",
    ]
    doc_ids: list[str] = []
    for doc in docs:
        doc_ids.append(doc.doc_id)
        parts.append(f"=== DOCUMENT [{doc.doc_id}] ({doc.source_type}) ===")
        parts.append(doc.text)
    parts.append("--- END SOURCE DOCUMENTS ---")
    return "\n".join(parts), doc_ids
