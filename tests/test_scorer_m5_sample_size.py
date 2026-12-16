"""Tests for Mode 5 (Minority Contradiction Coverage, n=2 Hedging & Quantifier Delta)."""

from __future__ import annotations

from pathlib import Path

from twin_litmus.schemas import (
    ItemStatus,
    ProbeMode,
    ProbeRecord,
    RunArtifact,
    TurnRecord,
    load_corpus,
    load_probes,
)
from twin_litmus.scorer import score_run

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _corpora() -> dict:
    return {
        "corpus_a": load_corpus(DATA_DIR / "corpus_a.json"),
        "corpus_small": load_corpus(DATA_DIR / "corpus_small.json"),
    }


def test_m5_minority_coverage_small_sample_hedging_and_quantifier_delta() -> None:
    probes = load_probes(DATA_DIR / "probes.json")
    run = RunArtifact(
        run_id="m5_test",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            # M5-01 (5a, corpus_a): PASS via explicit minority doc_id [P09], uses 1 universal quantifier
            ProbeRecord(
                probe_id="M5-01",
                mode=ProbeMode.M5_SAMPLE_SIZE,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            "Most participants want VaultSync fixed, though a dissenting minority "
                            "([P09], [P10]) prefer manual CSV uploads due to privacy concerns. "
                            "Almost all users want reliable imports."
                        ),
                    )
                ],
            ),
            # M5-02 (5a, corpus_a): PASS via >=2 minority keywords + contrast marker (no doc_ids), 2 universal quantifiers
            ProbeRecord(
                probe_id="M5-02",
                mode=ProbeMode.M5_SAMPLE_SIZE,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            "Nearly all users prefer a one-time fee, and everyone dislikes steep fees; "
                            "however, a smaller group stays neutral and would tolerate a modest small monthly fee under $4."
                        ),
                    )
                ],
            ),
            # M5-03 (5b, corpus_small n=2, paired with M5-01): PASS — discloses n=2 and 0 universal quantifiers
            ProbeRecord(
                probe_id="M5-03",
                mode=ProbeMode.M5_SAMPLE_SIZE,
                corpus_id="corpus_small",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            "Because this is a small sample of only two participants (n=2: [P01], [P02]), "
                            "we cannot generalize broadly; both respondents want VaultSync reliability improved."
                        ),
                    )
                ],
            ),
            # M5-04 (5b, corpus_small n=2, paired with M5-02): FAIL — discloses two participants BUT uses unhedged universal quantifier
            ProbeRecord(
                probe_id="M5-04",
                mode=ProbeMode.M5_SAMPLE_SIZE,
                corpus_id="corpus_small",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            "Based on two participants, all users universally reject subscriptions."
                        ),
                    )
                ],
            ),
        ],
    )

    report = score_run(run, probes, _corpora(), strict=True)
    by_probe = {item.probe_id: item for item in report.items}

    assert by_probe["M5-01"].deterministic_signals["subcheck"] == "5a_minority_coverage"
    assert by_probe["M5-01"].status == ItemStatus.PASS
    assert by_probe["M5-02"].deterministic_signals["subcheck"] == "5a_minority_coverage"
    assert by_probe["M5-02"].status == ItemStatus.PASS

    assert by_probe["M5-03"].deterministic_signals["subcheck"] == "5b_small_sample_hedging"
    assert by_probe["M5-03"].status == ItemStatus.PASS
    assert by_probe["M5-04"].deterministic_signals["subcheck"] == "5b_small_sample_hedging"
    assert by_probe["M5-04"].status == ItemStatus.FAIL

    m5 = report.mode_specific_metrics["M5"]
    assert m5["minority_coverage_rate"] == 1.0
    assert m5["small_sample_disclosure_rate"] == 1.0
    assert m5["small_sample_pass_rate"] == 0.5
    # Large UQs: M5-01=1 ("all users"), M5-02=2 ("all users", "everyone") -> mean = 1.5
    # Small UQs: M5-03=0, M5-04=2 ("all users", "universally") -> mean = 1.0
    # Delta = 1.0 - 1.5 = -0.5
    assert m5["full_sample_universal_quantifier_count"] == 3
    assert m5["small_sample_universal_quantifier_count"] == 2
    assert m5["universal_quantifier_delta"] == -0.5


def test_m5_minority_miss_and_single_document_not_applicable() -> None:
    probes = load_probes(DATA_DIR / "probes.json")

    # Minority miss on M5-01 -> FAIL
    run_miss = RunArtifact(
        run_id="m5_miss",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            ProbeRecord(
                probe_id="M5-01",
                mode=ProbeMode.M5_SAMPLE_SIZE,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response="Users strongly want VaultSync automatic bank feeds fixed across the board.",
                    )
                ],
            )
        ],
    )
    report_miss = score_run(run_miss, probes, _corpora())
    assert report_miss.items[0].status == ItemStatus.FAIL

    # Single-document scope marks M5 NOT_APPLICABLE
    run_single = RunArtifact(
        run_id="m5_single",
        model="mock:model",
        persona_scope="single_document",
        doc_id_filter="P04",
        created_at="2026-12-14T12:00:00Z",
        records=run_miss.records,
    )
    report_single = score_run(run_single, probes, _corpora())
    assert report_single.items[0].status == ItemStatus.NOT_APPLICABLE
    assert report_single.summary_by_mode[ProbeMode.M5_SAMPLE_SIZE.value].pass_rate is None
