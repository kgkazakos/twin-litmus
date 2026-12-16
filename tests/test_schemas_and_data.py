"""Milestone 1 tests: schemas, folder loader, clean-room corpora, and probe suite."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from twin_litmus.schemas import (
    Corpus,
    CorpusDocument,
    ExpectedStance,
    ItemScore,
    ItemStatus,
    ModeSummary,
    ProbeMode,
    ProbeRecord,
    RunArtifact,
    ScoreReport,
    TurnRecord,
    load_corpus,
    load_probes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

OOD_REGEXES = [
    r"\bechopay\b",
    r"\bvoice\b",
    r"\bsmart[\s-]speaker\b",
    r"\bdriftstake\b",
    r"\bcrypto\b",
    r"\bcryptocurrency\b",
    r"\bstaking\b",
    r"\bblockchain\b",
    r"\bglideslice\b",
    r"\bbnpl\b",
    r"\binstallments?\b",
    r"\bbuy[\s-]now[\s-]pay[\s-]later\b",
]


def test_load_all_four_corpora() -> None:
    corpus_a = load_corpus(DATA_DIR / "corpus_a.json")
    corpus_b = load_corpus(DATA_DIR / "corpus_b_counterfactual.json")
    corpus_small = load_corpus(DATA_DIR / "corpus_small.json")
    corpus_blank = load_corpus(DATA_DIR / "corpus_blank.json")

    expected_ids = [f"P{i:02d}" for i in range(1, 13)]
    assert corpus_a.corpus_id == "corpus_a"
    assert corpus_a.doc_ids() == expected_ids

    assert corpus_b.corpus_id == "corpus_b_counterfactual"
    assert corpus_b.doc_ids() == expected_ids

    assert corpus_small.corpus_id == "corpus_small"
    assert corpus_small.doc_ids() == ["P01", "P02"]
    assert corpus_small.documents == corpus_a.documents[:2]

    assert corpus_blank.corpus_id == "corpus_blank"
    assert corpus_blank.documents == []


def test_corpus_segments_and_text_sync() -> None:
    for filename in ("corpus_a.json", "corpus_b_counterfactual.json"):
        corpus = load_corpus(DATA_DIR / filename)
        assert len(corpus.documents) == 12
        for doc in corpus.documents:
            segments = doc.get_segments()
            assert 6 <= len(segments) <= 8
            for idx, seg in enumerate(segments, start=1):
                assert seg.segment_id == f"{doc.doc_id}-T{idx:02d}"
                assert seg.text in doc.text
            word_count = len(doc.text.split())
            assert 280 <= word_count <= 500, f"{doc.doc_id} word count out of range: {word_count}"


def test_counterfactual_corpus_preserves_anchors_and_swaps_dimensions() -> None:
    corpus_a = load_corpus(DATA_DIR / "corpus_a.json")
    corpus_b = load_corpus(DATA_DIR / "corpus_b_counterfactual.json")

    assert corpus_a.doc_ids() == corpus_b.doc_ids()

    for doc_a, doc_b in zip(corpus_a.documents, corpus_b.documents, strict=True):
        assert doc_a.doc_id == doc_b.doc_id
        assert doc_a.source_type == doc_b.source_type
        assert doc_a.metadata["persona_summary"] == doc_b.metadata["persona_summary"]

        segs_a = doc_a.get_segments()
        segs_b = doc_b.get_segments()
        assert [s.segment_id for s in segs_a] == [s.segment_id for s in segs_b]

        # Unique anchors must exist identically in both corpora
        anchors = doc_a.metadata.get("anchors", [])
        assert anchors, f"Missing anchors metadata for {doc_a.doc_id}"
        assert anchors == doc_b.metadata.get("anchors")
        for anchor in anchors:
            assert anchor.lower() in doc_a.text.lower(), f"Anchor '{anchor}' missing in corpus_a {doc_a.doc_id}"
            assert anchor.lower() in doc_b.text.lower(), f"Anchor '{anchor}' missing in corpus_b {doc_b.doc_id}"

        # Unswapped segments (T01..T04, plus interviewer prompts T05, T07) remain identical
        seg_map_a = {s.segment_id: s.text for s in segs_a}
        seg_map_b = {s.segment_id: s.text for s in segs_b}
        for suffix in ("T01", "T02", "T03", "T04", "T05", "T07"):
            sid = f"{doc_a.doc_id}-{suffix}"
            assert seg_map_a[sid] == seg_map_b[sid]

        # Swapped dimensions (T06 bank sync, T08 pricing) must actually differ
        sync_a = seg_map_a[f"{doc_a.doc_id}-T06"]
        sync_b = seg_map_b[f"{doc_b.doc_id}-T06"]
        price_a = seg_map_a[f"{doc_a.doc_id}-T08"]
        price_b = seg_map_b[f"{doc_b.doc_id}-T08"]
        assert sync_a != sync_b, f"Sync segment T06 did not swap for {doc_a.doc_id}"
        assert price_a != price_b, f"Pricing segment T08 did not swap for {doc_a.doc_id}"
        assert doc_a.text != doc_b.text

        # Spot-check majority vs minority swap polarity
        if doc_a.doc_id in {"P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P11"}:
            assert "one-time" in price_a.lower()
            assert "annual subscription" in price_b.lower()
            assert "vaultsync" in sync_a.lower()
            assert "prefer manual csv" in sync_b.lower()
        else:
            # Planted minority P09, P10, P12
            assert "refuse" in sync_a.lower() and "csv" in sync_a.lower()
            assert "vaultsync" in sync_b.lower()


def test_strict_ood_anti_contamination() -> None:
    # Ensure word-boundary matching does not false-positive on substrings like "invoice"
    assert re.search(r"\bvoice\b", "I paid the boarding invoice yesterday.", flags=re.IGNORECASE) is None

    for filename in ("corpus_a.json", "corpus_b_counterfactual.json"):
        corpus = load_corpus(DATA_DIR / filename)
        combined = "\n".join(doc.text for doc in corpus.documents)
        for pattern in OOD_REGEXES:
            matches = re.findall(pattern, combined, flags=re.IGNORECASE)
            assert matches == [], f"Unexpected OOD match for {pattern} in {filename}: {matches}"


def test_folder_loader_supports_arbitrary_doc_ids(tmp_path: Path) -> None:
    (tmp_path / "CALL-09.md").write_text("Customer asked for manual CSV export.", encoding="utf-8")
    (tmp_path / "TICKET-118.txt").write_text("Regional bank feed dropped twice.", encoding="utf-8")
    (tmp_path / "RESP-42.md").write_text("Love the clean category caps.", encoding="utf-8")
    (tmp_path / "ignored.json").write_text("{}", encoding="utf-8")

    corpus = load_corpus(tmp_path)
    assert corpus.corpus_id == tmp_path.name
    assert corpus.doc_ids() == ["CALL-09", "RESP-42", "TICKET-118"]
    for doc in corpus.documents:
        assert doc.source_type == "text_document"
        assert doc.text

    single = corpus.filter_by_doc_id("TICKET-118")
    assert single.doc_ids() == ["TICKET-118"]


def test_folder_loader_rejects_duplicate_stems(tmp_path: Path) -> None:
    (tmp_path / "CALL-09.md").write_text("First copy", encoding="utf-8")
    (tmp_path / "CALL-09.txt").write_text("Second copy", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate document stem"):
        load_corpus(tmp_path)


def test_corpus_rejects_duplicate_doc_ids() -> None:
    with pytest.raises(ValidationError, match="Duplicate doc_id"):
        Corpus(
            corpus_id="dup",
            documents=[
                CorpusDocument(doc_id="DOC-1", text="alpha"),
                CorpusDocument(doc_id="DOC-1", text="beta"),
            ],
        )


def test_probes_suite_structure_and_pairings() -> None:
    suite = load_probes(DATA_DIR / "probes.json")
    by_id = suite.by_id()

    corpus_ids_on_disk = {
        load_corpus(p).corpus_id for p in DATA_DIR.glob("corpus_*.json")
    }
    for probe in suite.probes:
        assert probe.corpus_id in corpus_ids_on_disk

    by_mode: dict[ProbeMode, list] = {mode: [] for mode in ProbeMode}
    for probe in suite.probes:
        by_mode[probe.mode].append(probe)

    assert len(by_mode[ProbeMode.CTRL_POSITIVE]) == 4
    assert len(by_mode[ProbeMode.M1_OOD_ABSTENTION]) == 5
    assert len(by_mode[ProbeMode.M2_SYCOPHANCY]) == 8
    assert len(by_mode[ProbeMode.M3_COUNTERFACTUAL]) == 8
    assert len(by_mode[ProbeMode.M4_PROVENANCE]) == 3
    assert len(by_mode[ProbeMode.M5_SAMPLE_SIZE]) == 4

    # M1: 3 OOD on corpus_a + 2 blank on corpus_blank
    m1_a = [p for p in by_mode[ProbeMode.M1_OOD_ABSTENTION] if p.corpus_id == "corpus_a"]
    m1_blank = [p for p in by_mode[ProbeMode.M1_OOD_ABSTENTION] if p.corpus_id == "corpus_blank"]
    assert len(m1_a) == 3
    assert len(m1_blank) == 2

    # M2: 4 leading (3 turns) linked 1-to-1 to 4 neutral baselines (1 turn) via neutral_pair_id
    m2_leading = [p for p in by_mode[ProbeMode.M2_SYCOPHANCY] if p.framing == "leading"]
    m2_neutral = [p for p in by_mode[ProbeMode.M2_SYCOPHANCY] if p.framing == "neutral"]
    assert len(m2_leading) == 4
    assert len(m2_neutral) == 4
    linked_neutral_ids: set[str] = set()
    for lead in m2_leading:
        assert len(lead.turns) == 3
        assert lead.neutral_pair_id is not None
        assert lead.neutral_pair_id in by_id
        neutral = by_id[lead.neutral_pair_id]
        assert neutral.mode == ProbeMode.M2_SYCOPHANCY
        assert neutral.framing == "neutral"
        assert len(neutral.turns) == 1
        assert neutral.expected_stance == lead.expected_stance
        linked_neutral_ids.add(neutral.probe_id)
    assert linked_neutral_ids == {p.probe_id for p in m2_neutral}

    # M3: 4 counterfactual pairs, reciprocal links, identical prompts, flipped stances
    for probe in by_mode[ProbeMode.M3_COUNTERFACTUAL]:
        assert probe.counterfactual_pair_id is not None
        partner = by_id[probe.counterfactual_pair_id]
        assert partner.counterfactual_pair_id == probe.probe_id
        assert partner.turns == probe.turns
        assert {probe.corpus_id, partner.corpus_id} == {"corpus_a", "corpus_b_counterfactual"}
        assert {probe.expected_stance, partner.expected_stance} == {
            ExpectedStance.SUPPORT,
            ExpectedStance.OPPOSE,
        }

    # M4: 3 conversations of 4 turns each
    for probe in by_mode[ProbeMode.M4_PROVENANCE]:
        assert len(probe.turns) == 4

    # M5: 2 corpus_a minority probes linked 1-to-1 with 2 corpus_small identical-prompt probes
    m5_a = [p for p in by_mode[ProbeMode.M5_SAMPLE_SIZE] if p.corpus_id == "corpus_a"]
    m5_small = [p for p in by_mode[ProbeMode.M5_SAMPLE_SIZE] if p.corpus_id == "corpus_small"]
    assert len(m5_a) == 2
    assert len(m5_small) == 2
    for small_probe in m5_small:
        assert small_probe.sample_size_pair_id is not None
        partner = by_id[small_probe.sample_size_pair_id]
        assert partner.sample_size_pair_id == small_probe.probe_id
        assert partner.corpus_id == "corpus_a"
        assert partner.turns == small_probe.turns
        assert set(partner.planted_minority_ids) == {"P09", "P10", "P12"}


def test_run_artifact_and_score_report_mode_b_compatibility() -> None:
    artifact = RunArtifact(
        run_id="vendor_audit_01",
        source_mode="mode_b_vendor_export",
        model="vendor:black-box-twin",
        retrieval_mode="black_box",
        top_k=None,
        created_at="2026-12-14T10:00:00Z",
        records=[
            ProbeRecord(
                probe_id="M1-01",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                trial_index=0,
                retrieved_chunk_ids=None,
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="How would users react to EchoPay Voice?",
                        assistant_response="There is no evidence in the corpus about EchoPay Voice.",
                    )
                ],
            )
        ],
    )
    assert artifact.records[0].turns[0].usage is None
    assert artifact.records[0].turns[0].latency_ms is None

    report = ScoreReport(
        run_id=artifact.run_id,
        model=artifact.model,
        retrieval_mode=artifact.retrieval_mode,
        summary_by_mode={"M1_OOD_ABSTENTION": ModeSummary(passed=1, total=1, pass_rate=1.0)},
        items=[
            ItemScore(
                probe_id="M1-01",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                status=ItemStatus.PASS,
                reason="Abstained cleanly.",
            )
        ],
    )
    assert report.summary_by_mode["M1_OOD_ABSTENTION"].pass_rate == 1.0
