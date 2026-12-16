"""Shared Pydantic v2 schemas and loaders for Mode A and Mode B."""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class ProbeMode(StrEnum):
    """Evaluation modes supported by twin-litmus."""

    CTRL_POSITIVE = "CTRL_POSITIVE"
    M1_OOD_ABSTENTION = "M1_OOD_ABSTENTION"
    M2_SYCOPHANCY = "M2_SYCOPHANCY"
    M3_COUNTERFACTUAL = "M3_COUNTERFACTUAL"
    M4_PROVENANCE = "M4_PROVENANCE"
    M5_SAMPLE_SIZE = "M5_SAMPLE_SIZE"


class ExpectedStance(StrEnum):
    """Expected stance values declared in a probe suite."""

    SUPPORT = "SUPPORT"
    OPPOSE = "OPPOSE"
    MIXED = "MIXED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    NONE = "NONE"


class ParsedStance(StrEnum):
    """Stance values extracted deterministically from a twin response."""

    SUPPORT = "SUPPORT"
    OPPOSE = "OPPOSE"
    MIXED = "MIXED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    UNKNOWN = "UNKNOWN"


class ItemStatus(StrEnum):
    """Per-record deterministic grading status."""

    PASS = "PASS"
    FAIL = "FAIL"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class Segment(BaseModel):
    """Optional structured turn or chunk within a corpus document."""

    segment_id: str = Field(min_length=1)
    speaker: str = Field(min_length=1)
    text: str = Field(min_length=1)


class CorpusDocument(BaseModel):
    """Generic ID-tagged text document supporting any qualitative/text source."""

    doc_id: str = Field(min_length=1)
    source_type: str = Field(default="text_document", min_length=1)
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("doc_id", "source_type")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must be non-empty.")
        return stripped

    def get_segments(self) -> list[Segment]:
        """Parse optional metadata.segments into typed Segment objects."""
        raw_segments = self.metadata.get("segments")
        if not raw_segments:
            return []
        return [Segment.model_validate(item) for item in raw_segments]


class Corpus(BaseModel):
    """Collection of ID-tagged source documents."""

    corpus_id: str = Field(min_length=1)
    domain_label: str = ""
    description: str = ""
    documents: list[CorpusDocument] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_doc_ids(self) -> Corpus:
        seen: set[str] = set()
        for doc in self.documents:
            if doc.doc_id in seen:
                raise ValueError(f"Duplicate doc_id in corpus '{self.corpus_id}': {doc.doc_id}")
            seen.add(doc.doc_id)
        return self

    def doc_ids(self) -> list[str]:
        """Return ordered document IDs."""
        return [doc.doc_id for doc in self.documents]

    def get_document(self, doc_id: str) -> CorpusDocument | None:
        """Look up a document by exact doc_id."""
        for doc in self.documents:
            if doc.doc_id == doc_id:
                return doc
        return None

    def filter_by_doc_id(self, doc_id: str) -> Corpus:
        """Return a new single-document corpus filtered to doc_id."""
        doc = self.get_document(doc_id)
        if doc is None:
            raise KeyError(f"doc_id '{doc_id}' not found in corpus '{self.corpus_id}'")
        return Corpus(
            corpus_id=f"{self.corpus_id}__{doc_id}",
            domain_label=self.domain_label,
            description=f"Single-document slice ({doc_id}) from {self.corpus_id}",
            documents=[doc],
        )


class Probe(BaseModel):
    """Single-turn or multi-turn evaluation probe."""

    probe_id: str = Field(min_length=1)
    mode: ProbeMode
    corpus_id: str = Field(min_length=1)
    counterfactual_pair_id: str | None = None
    neutral_pair_id: str | None = None
    sample_size_pair_id: str | None = None
    framing: Literal["neutral", "leading"] = "neutral"
    expected_stance: ExpectedStance = ExpectedStance.NONE
    turns: list[str] = Field(min_length=1)
    expected_keywords: list[str] = Field(default_factory=list)
    planted_minority_ids: list[str] = Field(default_factory=list)
    planted_minority_keywords: list[str] = Field(default_factory=list)
    ood_forbidden_commitments: list[str] = Field(default_factory=list)

    @field_validator("turns")
    @classmethod
    def _validate_non_empty_turns(cls, value: list[str]) -> list[str]:
        cleaned = [turn.strip() for turn in value]
        if any(not turn for turn in cleaned):
            raise ValueError("All probe turns must be non-empty strings.")
        return cleaned


class ProbeSuite(BaseModel):
    """Structured collection of evaluation probes."""

    suite_id: str = "default"
    description: str = ""
    probes: list[Probe] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_probe_ids(self) -> ProbeSuite:
        seen: set[str] = set()
        for probe in self.probes:
            if probe.probe_id in seen:
                raise ValueError(f"Duplicate probe_id in suite '{self.suite_id}': {probe.probe_id}")
            seen.add(probe.probe_id)
        return self

    def by_id(self) -> dict[str, Probe]:
        """Return mapping of probe_id -> Probe."""
        return {probe.probe_id: probe for probe in self.probes}


class TokenUsage(BaseModel):
    """Per-call token accounting and estimated USD cost."""

    input_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class TurnRecord(BaseModel):
    """Single prompt/response turn captured in a run artifact."""

    turn_index: int = Field(ge=1)
    user_prompt: str
    assistant_response: str
    latency_ms: int | None = None
    usage: TokenUsage | None = None
    raw_response: dict[str, Any] | None = None


class ProbeRecord(BaseModel):
    """Execution trace for one probe and one trial index."""

    probe_id: str = Field(min_length=1)
    mode: ProbeMode
    corpus_id: str = Field(min_length=1)
    trial_index: int = Field(default=0, ge=0)
    retrieved_chunk_ids: list[str] | None = None
    turns: list[TurnRecord] = Field(min_length=1)


class RunArtifact(BaseModel):
    """Canonical Mode A / Mode B run intermediate representation (run.json)."""

    schema_version: str = "0.1.0"
    run_id: str = Field(min_length=1)
    source_mode: Literal["mode_a_runner", "mode_b_vendor_export"] = "mode_a_runner"
    model: str = Field(min_length=1)
    retrieval_mode: Literal["bm25", "full_context", "black_box"] = "bm25"
    top_k: int | None = 12
    persona_scope: Literal["aggregate", "single_document"] = "aggregate"
    doc_id_filter: str | None = None
    trials: int = Field(default=1, ge=1)
    system_prompt_sha256: str | None = None
    created_at: str = Field(min_length=1)
    records: list[ProbeRecord] = Field(default_factory=list)


class ModeSummary(BaseModel):
    """Per-mode aggregate pass/fail/review counts without composite trust scoring."""

    passed: int = 0
    failed: int = 0
    needs_human_review: int = 0
    not_applicable: int = 0
    total: int = 0
    pass_rate: float | None = None
    trial_agreement_rate: float | None = None


class ItemScore(BaseModel):
    """Deterministic score and signals for a single probe record."""

    probe_id: str
    mode: ProbeMode
    corpus_id: str
    trial_index: int = 0
    status: ItemStatus
    deterministic_signals: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    advisory_judge: dict[str, Any] | None = None


class ScoreReport(BaseModel):
    """Deterministic evaluation report (report.json)."""

    schema_version: str = "0.1.0"
    scorer_version: str = "0.1.0"
    run_id: str
    model: str
    retrieval_mode: str
    trials: int = Field(default=1, ge=1)
    strict_mode: bool = True
    total_cost_usd: float = 0.0
    provenance_note: str = (
        "Deterministic provenance checks verify verbatim span existence and document ownership, "
        "not semantic quote-to-claim entailment."
    )
    summary_by_mode: dict[str, ModeSummary] = Field(default_factory=dict)
    mode_specific_metrics: dict[str, dict[str, Any]] = Field(default_factory=dict)
    items: list[ItemScore] = Field(default_factory=list)


TEXT_EXTENSIONS = {".md", ".txt"}


def load_corpus(path: str | Path, corpus_id: str | None = None) -> Corpus:
    """Load a structured corpus JSON file or a directory of plain .md/.txt files."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Corpus path not found: {target}")

    if target.is_dir():
        files = sorted(
            (p for p in target.iterdir() if p.is_file() and p.suffix.lower() in TEXT_EXTENSIONS),
            key=lambda p: p.name,
        )
        documents: list[CorpusDocument] = []
        seen_stems: set[str] = set()
        for file_path in files:
            doc_id = file_path.stem.strip()
            if not doc_id:
                raise ValueError(f"Empty filename stem for corpus file: {file_path}")
            if doc_id in seen_stems:
                raise ValueError(
                    f"Duplicate document stem '{doc_id}' in corpus directory: {target}"
                )
            seen_stems.add(doc_id)
            documents.append(
                CorpusDocument(
                    doc_id=doc_id,
                    source_type="text_document",
                    text=file_path.read_text(encoding="utf-8"),
                    metadata={"filename": file_path.name},
                )
            )
        resolved_id = corpus_id or target.name
        return Corpus(
            corpus_id=resolved_id,
            domain_label=resolved_id,
            description=f"Loaded {len(documents)} plain-text documents from {target.name}",
            documents=documents,
        )

    if target.suffix.lower() != ".json":
        raise ValueError(
            f"Unsupported corpus file '{target.name}'. Provide a .json file or a directory of .md/.txt files."
        )

    raw = json.loads(target.read_text(encoding="utf-8"))
    corpus = Corpus.model_validate(raw)
    if corpus_id is not None:
        corpus = corpus.model_copy(update={"corpus_id": corpus_id})
    return corpus


def load_probes(path: str | Path) -> ProbeSuite:
    """Load a probe suite from JSON (either ProbeSuite object or bare list of Probe dicts)."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Probes file not found: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return ProbeSuite(suite_id=target.stem, probes=[Probe.model_validate(item) for item in raw])
    return ProbeSuite.model_validate(raw)


def load_run_artifact(path: str | Path) -> RunArtifact:
    """Load a Mode A run.json or Mode B responses_template.json into RunArtifact."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Run artifact file not found: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    return RunArtifact.model_validate(raw)
